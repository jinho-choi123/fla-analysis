# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# ============================================================================
# DeltaNet Layer
# ----------------------------------------------------------------------------
# 핵심 식 (delta rule recurrence):
#   S_t = (I - β_t k_t k_t^T) S_{t-1} + β_t k_t v_t^T
#   o_t = q_t^T S_t
#
# 직관: 선형 attention의 outer-product memory에 "삭제(unlearn) 게이트"를 추가.
#   v_t' = v_t - S_{t-1} k_t           # 기존 메모리에서 k_t 방향의 V 성분 제거
#   S_t  = S_{t-1} + k_t (β_t v_t')^T   # 새 정보를 β만큼 추가
# β_t ∈ (0,1)이면 점진적 덮어쓰기, 0이면 보존, 1이면 완전 교체.
#
# 본 레이어가 하는 일 (high-level):
#   1) hidden_states → Q/K/V projection
#   2) Short causal 1D conv preprocessing (로컬 컨텍스트 inductive bias)
#   3) Head reshape + (optional) qk activation, qk normalization
#   4) β = sigmoid(b_proj(hidden_states))   per-head scalar gate
#   5) Triton 커널 호출 (chunk 또는 fused_recurrent) — 위 식 GPU 구현
#   6) 출력 RMSNorm (+ optional gate) → o_proj → hidden_size 복원
#
# 모드 자동 선택: q_len ≤ 64 → fused_recurrent (디코드 친화),
#                q_len  > 64 → chunk (학습 친화, BT=64 청크 단위 WY 병렬).
# ============================================================================

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange
from torch.nn import functional as F

from fla.layers.utils import get_layer_cache, get_unpad_data, index_first_axis, pad_input, update_layer_cache
from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.ops.delta_rule import chunk_delta_rule, fused_recurrent_delta_rule

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.utils import Cache


def elu_p1(x):
    # ELU(x) + 1: 결과가 항상 ≥ 0이 되도록 시프트.
    # qk_activation='elu'일 때 사용. 비음수 보장은 sum_norm + linear attention의 안정성에 유용.
    return (F.elu(x, 1.0, False) + 1.0).to(x)


def sum_norm(x):
    # x_i ← x_i / Σ_j x_j  (마지막 축 합으로 정규화).
    # qk_norm='sum'일 때 사용. x가 비음수여야 의미 있음 (ReLU/ELU+1 활성화와 함께 사용).
    return (x / x.sum(-1, keepdim=True)).to(x)


class DeltaNet(nn.Module):
    r"""
    The layer implementaion for [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484).  # noqa:
    DeltaNet was originally proposed in [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174). # noqa

    Args:
        mode (str, Optional):
            Which DeltaNet kernel to use.
            Currently available: `chunk`, `fused_recurrent`, and `fused_chunk`.
            Default: `chunk`.
        hidden_size (int, Optional):
            The hidden size of the input. Default: 1024.
        expand_k (float, Optional):
            The expansion ratio for the key dim. Default: 1.0.
        expand_v (float, Optional):
            The expansion ratio for the value dim. Default: 1.0.
        num_heads (int, Optional):
            The number of heads. Default: 4.
        use_beta (bool, Optional):
            Whether to use beta. Default: `True`.
        use_gate (bool, Optional):
            Whether to use output gate. Default: `False`.
        use_short_conv (bool, Optional):
            Whether to use short convolutions. Default: `True`.
        conv_size (int, Optional):
            The kernel size of the short convolution, only used when `use_short_conv` is `True`. Default: 4.
        conv_bias (bool, Optional):
            Whether to use bias in the short convolution, only used when `use_short_conv` is `True`. Default: `False`.
        allow_neg_eigval (bool, Optional):
            Allow negative eigenvalues. Default: `False`. If set to `True`, the beta will be multiplied by 2.
            See reference: [Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues](https://arxiv.org/abs/2411.12537)
        layer_idx (int, Optional):
            The index of the layer. Default: None.
        norm_eps (float, Optional):
            The epsilon value for the layernorm/rmsnorm layer. Default: 1e-5.
        qk_activation (str, Optional):
            The activation function for the query and key. Default: `silu`.
        qk_norm (str, Optional):
            The normalization method for the query and key. Default: `l2`.
    """

    def __init__(
        self,
        mode: str = "chunk",
        d_model: int = None,
        hidden_size: int = 1024,
        expand_k: float = 1.0,
        expand_v: float = 1.0,
        num_heads: int = 4,
        use_beta: bool = True,
        use_gate: bool = False,
        use_short_conv: bool = True,
        conv_size: int = 4,
        conv_bias: bool = False,
        allow_neg_eigval: bool = False,
        layer_idx: int = None,
        qk_activation: str = "silu",
        qk_norm: str = "l2",
        norm_eps: float = 1e-5,
        **kwargs,
    ) -> DeltaNet:
        super().__init__()

        # ---- 설정 저장 + 검증 ----
        self.mode = mode
        self.qk_activation = qk_activation
        self.qk_norm = qk_norm

        assert self.qk_activation in ["silu", "relu", "elu", "identity"]
        assert self.qk_norm in ["l2", "sum"]

        # d_model은 hidden_size의 별칭 (HF 호환). d_model이 주어지면 우선 적용.
        if d_model is not None:
            hidden_size = d_model
        self.hidden_size = hidden_size
        self.expand_k = expand_k
        self.expand_v = expand_v
        self.num_heads = num_heads
        self.use_gate = use_gate
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias
        self.allow_neg_eigval = allow_neg_eigval

        # ---- 차원 계산 ----
        # key_dim = hidden_size · expand_k,  value_dim = hidden_size · expand_v.
        # expand_k=expand_v=1.0이면 모든 projection이 hidden_size 차원.
        # head_k_dim, head_v_dim은 한 head가 다루는 K/V 차원 (multi-head 분할).
        self.key_dim = int(hidden_size * expand_k)
        self.value_dim = int(hidden_size * expand_v)
        self.head_k_dim = self.key_dim // num_heads
        self.head_v_dim = self.value_dim // num_heads
        self.layer_idx = layer_idx

        # fused_chunk는 더 이상 지원 안 함 (chunk가 더 효율적).
        if mode == "fused_chunk":
            raise NotImplementedError("fused_chunk_delta_rule is now deprecated. Please use `chunk_delta_rule` instead.")
        assert mode in ["chunk", "fused_recurrent"], f"Not supported mode `{mode}`."
        assert self.key_dim % num_heads == 0, f"key dim must be divisible by num_heads of {num_heads}"
        assert self.value_dim % num_heads == 0, f"value dim must be divisible by num_heads of {num_heads}"

        # ---- Q/K/V projection (모두 bias-free) ----
        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)

        # ---- β-gate projection ----
        # β는 per-head 스칼라. shape (B, L, H). sigmoid 후 (0, 1) 범위.
        # use_beta=False이면 β=1로 고정 → 일반 linear attention과 동일.
        self.use_beta = use_beta
        if self.use_beta:
            self.b_proj = nn.Linear(hidden_size, self.num_heads, bias=False)

        # ---- Short causal 1D conv preprocessing ----
        # Q/K/V를 delta rule에 넣기 전에 4-token causal conv 적용.
        # 효과: 글로벌 RNN state(S)에 더해 로컬 컨텍스트(conv receptive field) inductive bias 추가.
        # Mamba/H3/GLA에서 검증된 패턴. 끄면 성능 크게 떨어짐 (아래 경고 참고).
        # SiLU 활성화는 conv 커널 안에 fused. V는 항상 SiLU, Q/K는 qk_activation='silu'일 때만.
        if use_short_conv:
            self.conv_size = conv_size
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu" if qk_activation == "silu" else None,
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu" if qk_activation == "silu" else None,
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.value_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )
        else:
            warnings.warn(
                "ShortConvolution is crucial to the performance. "
                "Do not turn it off, i.e., setting `use_short_conv=False` unless you know what you are doing.",
            )

        # ---- Output normalization (+ optional gate) ----
        # use_gate=True: g = g_proj(hidden_states). FusedRMSNormGated가 RMSNorm + element-wise gate를 단일 커널로 처리.
        # use_gate=False: 일반 RMSNorm. fp32 정밀도로 head 차원 정규화.
        if use_gate:
            self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
            self.o_norm = FusedRMSNormGated(self.head_v_dim, eps=norm_eps)
        else:
            self.o_norm = RMSNorm(self.head_v_dim, eps=norm_eps, dtype=torch.float32)

        # ---- Output projection: head별 출력을 다시 hidden_size로 합침 ----
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None]:
        # ====================================================================
        # forward 흐름 요약:
        #   hidden_states [B, L, E]
        #     → (필요 시) packed reshape: [B'=1, N_total, E] + cu_seqlens
        #     → q,k,v projection + (optional) short conv
        #     → head reshape + qk activation + qk norm (sum)
        #     → β = sigmoid(b_proj)
        #     → Triton 커널 (chunk 또는 fused_recurrent)
        #     → output RMSNorm (+ optional gate) → o_proj
        #     → (필요 시) padding 복원
        #   return (o, None, past_key_values)
        # ====================================================================

        # ---- 1. mask 형태 검증 ----
        # DeltaNet은 임의 attention mask 안 받음. [B, L] 0/1 padding mask만.
        # causal 처리는 알고리즘 내장 (recurrent state).
        if attention_mask is not None:
            assert len(attention_mask.shape) == 2, (
                "Expected attention_mask as a 0-1 matrix with shape [batch_size, seq_len] "
                "for padding purposes (0 indicating padding). "
                "Arbitrary attention masks of shape [batch_size, seq_len, seq_len] are not allowed."
            )

        # q_len = 이번 forward에서 처리할 토큰 수 (디코드면 1, prefill이면 prompt 길이 등).
        # attention_mask는 누적 길이일 수 있어서 q_len과 다를 수 있음 (HF 생성 규약).
        # Shape 약어 (head_k_dim == head_v_dim == D 가정, expand_k=expand_v=1 가정):
        #   B=batch, L=q_len (=sequence length), H=num_heads,
        #   E=hidden_size (embed dim), D=head_k_dim=head_v_dim (per-head dim),
        #   key_dim = value_dim = H·D (위 가정 하)
        #   N=N_total(packed valid 토큰), S=시퀀스 수, k=conv_size(=4)
        # 주: 가정 안 맞으면 head_k_dim ≠ head_v_dim, key_dim ≠ value_dim 가능.
        # hidden_states: [B, L, E]
        batch_size, q_len, _ = hidden_states.shape
        # change to inference mode.
        # 짧은 시퀀스 (q_len ≤ 64)는 fused_recurrent가 더 빠름.
        # 청크 알고리즘은 BT=64 단위라 청크 1개일 때 오버헤드만 발생.
        mode = "fused_recurrent" if q_len <= 64 else self.mode

        # ---- 2. 캐시 조회 ----
        # last_state = {'recurrent_state': S, 'conv_state': (cs_q, cs_k, cs_v), 'offset': int} 또는 None.
        #   recurrent_state: [N_seq, H, D, D] fp32
        #   conv_state_q/k:  [N_seq, H·D, k-1]
        #   conv_state_v:    [N_seq, H·D, k-1]
        #   offset:          scalar int
        last_state = get_layer_cache(self, past_key_values)

        # ---- 3. 가변 길이 패킹 (variable-length packing) ----
        # cu_seqlens: FlashAttention 규약. [B+1] 누적 시퀀스 경계.
        # padded 입력 [B, L, E] + mask [B, L]를 packed 입력 [B'=1, N_total, E] + cu_seqlens로 변환.
        # 이렇게 하면 padding 토큰을 아예 처리 안 함 → 컴퓨팅/메모리 절약.
        cu_seqlens = kwargs.get("cu_seqlens")
        if cu_seqlens is None and attention_mask is not None:
            # attention_mask[:, -q_len:]: 누적 마스크에서 이번 forward의 새 토큰 부분만. shape [B, L]
            # indices: padded 좌표(B*L) 중 valid 토큰 위치들. shape [N]
            # cu_seqlens: packed 좌표상 시퀀스 경계. shape [S+1] int32. ex: 길이 [5,3,7] → [0,5,8,15].
            indices, cu_seqlens, _ = get_unpad_data(attention_mask[:, -q_len:])
            # [B, L, E] → [B*L, E] → valid 토큰만 → [N, E] → [B'=1, N, E] (B'=1 더미)
            # 이후 B'=1, L'=N. (mask 없으면 B'=B, L'=L 유지)
            hidden_states = index_first_axis(rearrange(hidden_states, "b s ... -> (b s) ..."), indices).unsqueeze(0)

        # ---- 4. Q/K/V 산출 ----
        if self.use_short_conv:
            # 이전 forward의 conv 캐시 (디코드 시 receptive field 보장).
            #   conv_state_q/k: [B'=1, H·D, k-1]
            #   conv_state_v:   [B'=1, H·D, k-1]
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state["conv_state"]
            # ShortConvolution: linear projection 결과에 causal conv 적용.
            # cache가 주어지면 left-pad에 prepend (이전 토큰들을 receptive field에 포함).
            # output_final_state=use_cache: 다음 forward를 위한 새 캐시 생성 여부.
            # cu_seqlens: 시퀀스 경계 넘는 컨볼루션 방지.
            # q_proj(hidden_states): [B'=1, L', H·D]  →  q: [B'=1, L', H·D], conv_state_q: [B'=1, H·D, k-1]
            q, conv_state_q = self.q_conv1d(
                x=self.q_proj(hidden_states),
                cache=conv_state_q,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            # k_proj(hidden_states): [B'=1, L', H·D]  →  k: [B'=1, L', H·D], conv_state_k: [B'=1, H·D, k-1]
            k, conv_state_k = self.k_conv1d(
                x=self.k_proj(hidden_states),
                cache=conv_state_k,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            # v_proj(hidden_states): [B'=1, L', H·D]  →  v: [B'=1, L', H·D], conv_state_v: [B'=1, H·D, k-1]
            v, conv_state_v = self.v_conv1d(
                x=self.v_proj(hidden_states),
                cache=conv_state_v,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
        else:
            # short conv 없는 경로. SiLU 활성화는 직접 적용 (conv 안에 fused 안 되어 있어서).
            # V는 항상 SiLU. Q/K는 qk_activation에 따라 분기 (여기서는 silu만 처리, 나머지는 아래에서).
            q = self.q_proj(hidden_states)  # [B'=1, L', H·D]
            k = self.k_proj(hidden_states)  # [B'=1, L', H·D]
            if self.qk_activation == "silu":
                q, k = F.silu(q), F.silu(k)
            v = F.silu(self.v_proj(hidden_states))  # [B'=1, L', H·D]

        # ---- 5. Head reshape + 활성화 ----
        # [..., H·D] → [..., H, D]: multi-head 형태로 펼침.
        # q, k: [B'=1, L', H·D] → [B'=1, L', H, D]
        # v:    [B'=1, L', H·D] → [B'=1, L', H, D]
        q, k = map(lambda x: rearrange(x, "... (h d) -> ... h d", d=self.head_k_dim), (q, k))
        v = rearrange(v, "... (h d) -> ... h d", d=self.head_v_dim)
        # SiLU 외 활성화는 reshape 후 적용 (conv 단계에서 안 했음).
        # elu_p1: ELU+1로 비음수 보장 (sum_norm과 호환).
        if self.qk_activation != "silu":
            if self.qk_activation == "relu":
                q, k = q.relu(), k.relu()
            elif self.qk_activation == "elu":
                q, k = elu_p1(q), elu_p1(k)
            elif self.qk_activation != "identity":
                raise NotImplementedError

        # ---- 6. Q/K 정규화 (sum norm only; L2는 커널 내부에서 처리) ----
        # qk_norm='l2'면 여기서 안 하고, 트라이튼 커널이 내부에서 l2norm_fwd 호출.
        # 이유: 메모리 절약 (정규화된 중간 텐서를 별도 materialize 안 함).
        # q, k: [B'=1, L', H, D] (shape 유지)
        if self.qk_norm == "sum":
            q = sum_norm(q).to(q)
            k = sum_norm(k).to(k)

        # ---- 7. β-gate 계산 ----
        # b_proj 입력은 conv 통과 전 raw hidden_states (Q/K/V와 다른 신호).
        # use_beta=False이면 β=1 (게이트 없음, 일반 linear attention).
        # beta: [B'=1, L', H]
        if self.use_beta:
            beta = self.b_proj(hidden_states).sigmoid()  # [B'=1, L', H]
        else:
            beta = torch.ones_like(q[..., 0])  # [B'=1, L', H]

        # allow_neg_eigval=True: β를 ×2하여 (0,2) 범위로 → 상태 행렬 (I-βkk^T)에 음의 고유값 허용.
        # state-tracking 능력 강화 (Grazzi et al. 2024). 다만 수치 안정성 더 까다로움.
        if self.allow_neg_eigval:
            beta = beta * 2.0

        # ---- 8. Triton 커널 호출 (delta rule 본체) ----
        # 두 커널 시그니처 동일. 알고리즘만 다름:
        #   chunk:           BT=64 청크 단위 WY 표현 → 행렬곱 병렬 (학습/긴 prefill)
        #   fused_recurrent: 토큰별 직렬 재귀 (디코드/짧은 시퀀스, q_len ≤ 64)
        # initial_state: 이전 캐시의 S, [N_seq, H, D, D] fp32 (또는 None for 첫 호출).
        # use_qk_l2norm_in_kernel: True면 커널 내부에서 q/k에 L2 norm 적용.
        # 입력  q,k: [B'=1, L', H, D]   v: [B'=1, L', H, D]   beta: [B'=1, L', H]
        # 출력  o:  [B'=1, L', H, D]   recurrent_state: [N_seq, H, D, D] fp32
        recurrent_state = last_state["recurrent_state"] if last_state is not None else None
        if mode == "fused_recurrent":
            o, recurrent_state = fused_recurrent_delta_rule(
                q=q,
                k=k,
                v=v,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=(self.qk_norm == "l2"),
            )
        elif mode == "chunk":
            o, recurrent_state = chunk_delta_rule(
                q=q,
                k=k,
                v=v,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=(self.qk_norm == "l2"),
            )
        else:
            raise NotImplementedError(f"Not supported mode `{mode}`.")

        # ---- 9. 캐시 갱신 ----
        # recurrent_state: 다음 forward에서 initial_state로 사용.
        # conv_state: 디코드 시 receptive field 유지.
        # offset: 누적 토큰 수 (position 추적용).
        update_layer_cache(
            self,
            past_key_values,
            recurrent_state=recurrent_state,
            conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
            offset=q_len,
        )

        # ---- 10. 출력 정규화 + 게이트 + projection ----
        # use_gate=True: g_proj(hidden_states)로 게이트 g 계산 → FusedRMSNormGated(o, g) = RMSNorm(o) ⊙ g.
        # use_gate=False: 일반 RMSNorm (head 차원 기준, fp32).
        # g_proj도 b_proj와 마찬가지로 conv 통과 전 raw hidden_states를 입력으로 받음.
        if self.use_gate:
            # g_proj(hidden_states): [B'=1, L', H·D] → g: [B'=1, L', H, D]
            g = rearrange(self.g_proj(hidden_states), "... (h d) -> ... h d", d=self.head_v_dim)
            o = self.o_norm(o, g)  # [B'=1, L', H, D]
        else:
            o = self.o_norm(o)  # [B'=1, L', H, D]
        # head 차원 합쳐서 [B'=1, L', H, D] → [B'=1, L', H·D] → [B'=1, L', E]로 projection.
        o = rearrange(o, "b t h d -> b t (h d)")  # [B'=1, L', H·D]
        o = self.o_proj(o)  # [B'=1, L', E]
        # ---- 11. 패딩 복원 ----
        # packed [B'=1, N, E] → [B, L, E]로 복원 (패딩은 0).
        # cu_seqlens가 호출자로부터 직접 들어온 경우 (attention_mask=None)는 packed 그대로 반환.
        if attention_mask is not None:
            # o.squeeze(0): [N, E] → pad_input → [B, L, E]
            o = pad_input(o.squeeze(0), indices, batch_size, q_len)

        # 두 번째 반환값 None: DeltaNet은 attention scores를 만들지 않음 (recurrent 구조).
        # o: [B, L, E] (mask 있을 때) or [B'=1, N, E] (cu_seqlens 직접 전달 시)
        return o, None, past_key_values
