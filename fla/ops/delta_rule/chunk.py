# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
from fla.ops.delta_rule.wy_fast import prepare_wy_repr_bwd, prepare_wy_repr_fwd, recompute_w_u_fwd
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard


# B: batch size, L: sequence length, H: number of heads
# D: per-head dimension. 코드 이해를 위해 head_k_dim == head_v_dim == D 가정.
#    (실제로는 expand_k, expand_v 별도 설정 가능 → head_k_dim != head_v_dim 일 수 있음)
# BT: block size in time/length axis (chunk size, default 64). NT: number of chunks (= L / BT).
#    BT/NT 명칭은 kernel 측 관습으로 'T' (time) 표기 유지.
# N: number of variable-length sequences (varlen 모드). N+1 = len(cu_seqlens).
def chunk_delta_rule_fwd(
    q: torch.Tensor,  # [B, L, H, D]
    k: torch.Tensor,  # [B, L, H, D]
    v: torch.Tensor,  # [B, L, H, D]
    beta: torch.Tensor,  # [B, L, H]
    scale: float,
    initial_state: torch.Tensor,  # [N, H, D, D] fp32 or None
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,  # [N+1]
    chunk_indices: torch.LongTensor | None = None,
):
    # =====================================================================
    # Chunkwise DeltaNet 알고리즘 (BT=64 단위)
    #
    # Delta rule 본체:
    #   S_t = S_{t-1} + β_t · (v_t - S_{t-1} k_t) · k_t^T
    #   o_t = S_t q_t
    # 토큰별 직렬은 chunk 단위 병렬화 어려움.
    # → "WY 표현"으로 청크 내부를 행렬곱으로 변환:
    #   chunk 내 update를 Householder-like 누적으로 (W, u) 두 행렬에 압축.
    #   청크 간은 recurrent state로 연결.
    #
    # 3단계 파이프라인:
    #   1) prepare_wy_repr_fwd: chunk 내부에서 (k, v, β) → (w, u, A)
    #      A: [B, H, NT, BT, BT] 청크별 lower-triangular 보조 행렬 (역행렬 캐시)
    #      w: [B, L, H, D]       chunk 내부 업데이트 누적 (k와 동일 shape)
    #      u: [B, L, H, D]       new v (= β·v - β·S_prev·k 같은 항)
    #   2) chunk_gated_delta_rule_fwd_h: chunk 간 state propagation
    #      h: [B, NT, H, D, D]   각 청크 시작 시점의 상태 (block-D tiling, K dim = V dim 가정)
    #      v_new: [B, L, H, D]    새로 갱신된 v (output 계산에 재사용)
    #      final_state: [N, H, D, D] fp32
    #   3) chunk_fwd_o: 출력 계산  o = q · (h + intra_chunk_correction)
    #      o: [B, L, H, D]
    # =====================================================================
    # obtain WY representation. u is actually the new v.
    # w, u, A 형태:
    #   w: [B, L, H, D]   u: [B, L, H, D]   A: [B, H, NT, BT, BT]
    w, u, A = prepare_wy_repr_fwd(
        k=k,
        v=v,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    # h: 각 청크 시작점의 상태 [B, NT, H, D, D]
    # v_new: 청크 내부 갱신된 v [B, L, H, D] (output 계산에 사용)
    # final_state: [N, H, D, D] fp32
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=None,  # gated 변형 아님 → g=None
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )

    # o_t = q_t · S_t 를 청크 단위로 병렬 계산
    # o: [B, L, H, D]
    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=None,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    return o, A, final_state  # A는 backward에서 W 재계산에 사용


def chunk_delta_rule_bwd(
    q: torch.Tensor,  # [B, L, H, D]
    k: torch.Tensor,  # [B, L, H, D]
    v: torch.Tensor,  # [B, L, H, D]
    beta: torch.Tensor,  # [B, L, H]
    A: torch.Tensor,  # [B, H, NT, BT, BT]  forward에서 저장된 보조 행렬
    scale: float,
    initial_state: torch.Tensor,  # [N, H, D, D] fp32
    do: torch.Tensor,  # [B, L, H, D]  d/do
    dht: torch.Tensor,  # [N, H, D, D]  d/d(final_state) or None
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
):
    # =====================================================================
    # Backward: A를 재사용하여 (w, u) 재계산 → state h 재구성 → gradient 역전파
    # 메모리 절약: forward에서 h, v_new는 저장 안 하고, A만 저장 후 재계산.
    # =====================================================================
    # A로부터 (w, u) 재계산 (forward 결과 재현). w: [B,L,H,D], u: [B,L,H,D]
    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    # 청크 시작점 state h 재계산. h: [B, NT, H, D, D]
    h, v_new, _ = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=None,
        initial_state=initial_state,
        output_final_state=False,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    # 청크 로컬 dv (intra-chunk attention 부분 gradient). dv: [B, L, H, D]
    dv = chunk_bwd_dv_local(
        q=q,
        k=k,
        do=do,
        g=None,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    # state gradient 역방향 전파. dh: [B, NT, H, D, D], dh0: [N, H, D, D] fp32
    dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu(
        q=q,
        k=k,
        w=w,
        g=None,
        h0=initial_state,
        dht=dht,
        do=do,
        dv=dv,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    # dq, dk, dw 한 번에. dq, dk, dw: [B, L, H, D]
    dq, dk, dw, _ = chunk_bwd_dqkwg(
        q=q,
        k=k,
        v=v_new,
        h=h,
        w=w,
        dv=dv,
        do=do,
        dh=dh,
        g=None,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    # WY 표현 backward. dk2: [B,L,H,D], dv: [B,L,H,D], db: [B,L,H]
    dk2, dv, db = prepare_wy_repr_bwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        dw=dw,
        du=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    dk.add_(dk2)  # dk += dk2 (chunk_bwd_dqkwg + WY contribution)
    return dq, dk, dv, db, dh0


class ChunkDeltaRuleFunction(torch.autograd.Function):
    # Custom autograd Function. forward에서 A를 ctx에 저장 → backward에서 (w,u,h) 재계산.
    # 메모리/속도 트레이드오프: 큰 텐서(h, w, u) 안 저장하고 작은 A만 저장.

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,  # [B, L, H, D]
        k: torch.Tensor,  # [B, L, H, D]
        v: torch.Tensor,  # [B, L, H, D]
        beta: torch.Tensor,  # [B, L, H]
        scale: float,
        initial_state: torch.Tensor,  # [N, H, D, D] fp32 or None
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool = False,
        cu_seqlens: torch.LongTensor | None = None,  # [N+1]
        cu_seqlens_cpu: torch.LongTensor | None = None,
    ):
        # qk L2 norm: 커널 내부 fused → 별도 normalized 텐서 materialize 안 함.
        # rstd: 1/RMS, backward에서 그래디언트 계산용.
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
        else:
            q_rstd, k_rstd = None, None

        # variable-length 입력일 때 청크 경계 인덱스 미리 계산 (BT=64).
        # chunk_indices: [총_chunk_수, 2]  (시퀀스_id, 청크_offset_within_seq)
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu) if cu_seqlens is not None else None
        )
        # o: [B, L, H, D], A: [B, H, NT, BT, BT], final_state: [N, H, D, D] fp32 or None
        o, A, final_state = chunk_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        ctx.save_for_backward(q, q_rstd, k, k_rstd, v, beta, A, initial_state, cu_seqlens, chunk_indices)
        ctx.scale = scale
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(
        ctx,
        do: torch.Tensor,
        dht: torch.Tensor,
    ):
        q, q_rstd, k, k_rstd, v, beta, A, initial_state, cu_seqlens, chunk_indices = ctx.saved_tensors

        dq, dk, dv, db, dh0 = chunk_delta_rule_bwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            A=A,
            scale=ctx.scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), db.to(beta.dtype), None, dh0, None, None, None, None


@torch.compiler.disable
def chunk_delta_rule(
    q: torch.Tensor,  # [B, L, H, D]  queries
    k: torch.Tensor,  # [B, L, H, D]  keys
    v: torch.Tensor,  # [B, L, H, D]  values
    beta: torch.Tensor,  # [B, L, H]     delta rule gate
    scale: float | None = None,  # default = 1/√D
    initial_state: torch.Tensor | None = None,  # [N, H, D, D] fp32
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,  # [N+1]  varlen 경계
    cu_seqlens_cpu: torch.LongTensor | None = None,
    **kwargs,
):
    # =====================================================================
    # 공개 entry point: chunkwise DeltaNet (BT=64 chunk size).
    #
    # 학습/긴 prefill에 적합. L ≥ 64 일 때만 의미 있음 (작으면 fused_recurrent).
    #
    # 알고리즘 요약:
    #   S_t = S_{t-1} + β_t (v_t - S_{t-1} k_t) k_t^T   ← delta rule
    # 청크 단위로 (W, u, A) WY 표현 분해 → 청크 내부는 행렬곱, 청크 간은 RNN.
    #
    # Returns:
    #   o:           [B, L, H, D]
    #   final_state: [N, H, D, D] fp32 (output_final_state=True인 경우만)
    # =====================================================================
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, L, H, D]`.
        k (torch.Tensor):
            keys of shape `[B, L, H, D]`.
        v (torch.Tensor):
            values of shape `[B, L, H, D]`.
        beta (torch.Tensor):
            betas of shape `[B, L, H]`.
        scale (Optional[float]):
            Scale factor for the attention scores.
            If not provided, it will default to `1 / sqrt(D)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, H, D, D]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, D, D]`. Default: `False`.
        use_qk_l2norm_in_kernel (Optional[bool]):
            Whether to use qk l2norm within the kernel for saving GPU memory.
            Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        cu_seqlens_cpu (torch.LongTensor):
            CPU copy of `cu_seqlens` to avoid unnecessary device synchronization. Default: `None`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, L, H, D]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, D, D]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.delta_rule import chunk_delta_rule
        # inputs with equal lengths
        # 주: 아래 예시는 head_k_dim == head_v_dim == D 가정 (K dim = V dim 통일).
        >>> B, L, H, D = 4, 2048, 4, 512
        >>> q = torch.randn(B, L, H, D, dtype=torch.bfloat16, device='cuda')
        >>> k = F.normalize(torch.randn(B, L, H, D, dtype=torch.bfloat16, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, L, H, D, dtype=torch.bfloat16, device='cuda')
        >>> beta = torch.rand(B, L, H, dtype=torch.bfloat16, device='cuda').sigmoid()
        >>> h0 = torch.randn(B, H, D, D, dtype=torch.bfloat16, device='cuda')
        >>> o, ht = chunk_delta_rule(
            q, k, v, beta,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, beta = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, beta))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o, ht = chunk_delta_rule(
            q, k, v, beta,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    assert q.dtype == k.dtype == v.dtype
    assert q.dtype != torch.float32, "ChunkDeltaRuleFunction does not support float32. Please use bfloat16."
    assert len(beta.shape) == 3, "beta must be of shape (batch size, num of head, seq len)."

    if "head_first" in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`. "
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    scale = k.shape[-1] ** -0.5 if scale is None else scale
    o, final_state = ChunkDeltaRuleFunction.apply(
        q,
        k,
        v,
        beta,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        cu_seqlens,
        cu_seqlens_cpu,
    )
    return o, final_state
