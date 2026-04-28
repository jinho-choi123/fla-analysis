# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
from fla.utils import input_guard


# =====================================================================
# 표기 규약 (주석/shape annotation):
#   B: batch size, L: sequence length, H: number of heads
#   D: per-head dimension. 코드 이해를 위해 head_k_dim == head_v_dim == D 가정.
#      (실제로는 expand_k, expand_v 별도 → head_k_dim != head_v_dim 가능)
#   N: number of variable-length sequences (varlen 모드). N+1 = len(cu_seqlens).
#   NK, NV: K/V 축 분할 program 수.   BK, BV: per-program block size.
# 주: Triton kernel 인자 K, V, T 식별자는 그대로 유지 (kernel-side 관습).
#     주석상 shape annotation에서는 D, L 사용 — 동일 대상.
# =====================================================================

# =====================================================================
# Forward Triton kernel: token-by-token recurrent delta rule
#
# Delta rule (per token):
#   v'_t = v_t - S_{t-1} k_t              # 현재 key로 이전 state에서 예측한 v
#   u_t  = v'_t                           # 저장 (backward에서 재사용)
#   v_t  ← β_t · v'_t                     # gate 적용
#   S_t  = S_{t-1} + v_t k_t^T            # state outer-product update
#   o_t  = S_t q_t                        # output
#
# Tensor 모양 (kernel 외부 관점):
#   q, k:  [B, L, H, D]    v: [B, L, H, D]
#   beta:  [B, L, H]  (스칼라) or [B, L, H, D]  (벡터, IS_BETA_HEADWISE)
#   h0/ht: [N, H, D, D] fp32
#   o:     [NK, B, L, H, D]  (NK 차원은 K 분할 결과 합산 전, NK=1 보장)
#   u:     [B, L, H, D]      (= v - S_{t-1} k_t, backward 재사용)
#
# Grid: (NV, NK, N*H)
#   i_v: V축 블록 인덱스 (0..NV-1)
#   i_k: K축 블록 인덱스 (NK=1이라 항상 0)
#   i_nh: 시퀀스×헤드 인덱스 → (i_n, i_h)
#
# Block tile: 각 program이 BV×BK 크기의 state 슬라이스 처리.
#   BK = next_pow2(K) (K 통째)   BV = min(next_pow2(V), 8)
# =====================================================================
@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def fused_recurrent_delta_rule_fwd_kernel(
    q,           # [B, L, H, D]
    k,           # [B, L, H, D]
    v,           # [B, L, H, D]
    u,           # [B, L, H, D]  (출력: v - S k)
    beta,        # [B, L, H] or [B, L, H, D]
    o,           # [NK, B, L, H, D]
    h0,          # [N, H, D, D] fp32 or None
    ht,          # [N, H, D, D] fp32 or None
    cu_seqlens,  # [N+1] or None
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    # ---- 1. Program ID 분해 ----
    i_v, i_k, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_h = i_nh // H, i_nh % H    # i_n: 시퀀스 idx, i_h: head idx
    # varlen이면 cu_seqlens로 시퀀스 경계 조회. 아니면 균등 길이 가정.
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        all = T
        T = eos - bos     # 이 시퀀스 길이
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    # ---- 2. 포인터 초기화 (시퀀스 시작 + head/tile offset) ----
    # stride: K축 element-wise → +H*K per token (각 token은 H heads × K dim 차지)
    p_q = q + (bos * H + i_h) * K + i_k * BK + tl.arange(0, BK)        # [BK]
    p_k = k + (bos * H + i_h) * K + i_k * BK + tl.arange(0, BK)        # [BK]
    p_v = v + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV)        # [BV]
    p_u = u + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV)        # [BV]
    if IS_BETA_HEADWISE:
        p_beta = beta + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV)  # [BV]
    else:
        p_beta = beta + bos * H + i_h                                       # scalar
    p_o = o + ((i_k * all + bos) * H + i_h) * V + i_v * BV + tl.arange(0, BV)  # [BV]

    # ---- 3. Boundary mask (K, V가 BK, BV의 배수가 아닐 때) ----
    mask_k = (i_k * BK + tl.arange(0, BK)) < K
    mask_v = (i_v * BV + tl.arange(0, BV)) < V
    mask_h = mask_k[None, :] & mask_v[:, None]    # [BV, BK]

    # ---- 4. State 초기화 ----
    # b_h: 이 program의 state 타일 [BV, BK] fp32 누적기.
    # 전체 state S ∈ [D, D] (V축×K축)를 V축으로만 BV씩 분할 (NK=1이라 K축은 통째).
    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        # h0 layout: [N, H, D, D] → 이 시퀀스+헤드의 K×V 평면에서 BK×BV 타일 로드.
        p_h0 = h0 + i_nh * K * V + (i_k * BK + tl.arange(0, BK)[None, :]) * V + (i_v * BV + tl.arange(0, BV)[:, None])
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)    # [BV, BK]

    # ---- 5. 토큰별 직렬 재귀 (T 스텝) ----
    for _ in range(0, T):
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)              # [BK]
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)              # [BV]
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32) * scale      # [BK] (×1/√D)

        # delta rule 핵심: v_t에서 이전 state로 예측한 부분 빼기
        # v_minus[v] = Σ_k S[v,k] · k_t[k]   (state 예측치)
        b_v_minus = tl.sum(b_h * b_k[None, :], axis=1)    # [BV]
        b_v -= b_v_minus                                   # v' = v - S k

        # β 로드 (scalar or vector)
        if IS_BETA_HEADWISE:
            b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)    # [BV]
        else:
            b_beta = tl.load(p_beta).to(tl.float32)                          # scalar

        # u 저장 (backward에서 v 재구성에 사용). u_t = v' (β 곱하기 전)
        tl.store(p_u, b_v.to(p_v.dtype.element_ty), mask=mask_v)
        b_v *= b_beta    # gate 적용

        # State outer-product update: S += v · k^T
        # b_v[BV, None] * b_k[None, BK] → [BV, BK]
        b_h += b_k[None, :] * b_v[:, None]

        # Output: o_t = S q_t  (per-tile partial)
        # b_h[BV, BK] * b_q[None, BK] → reduce over K → [BV]
        b_o = b_h * b_q[None, :]
        b_o = tl.sum(b_o, axis=1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        # 다음 토큰으로 포인터 전진 (interleaved B,L,H,D layout: stride = H·D)
        p_q += H*K
        p_k += H*K
        p_o += H*V
        p_v += H*V
        p_u += H*V
        p_beta += H * (V if IS_BETA_HEADWISE else 1)

    # ---- 6. Final state 저장 (디코드 캐시용) ----
    if STORE_FINAL_STATE:
        p_ht = ht + i_nh * K * V + (i_k * BK + tl.arange(0, BK)[None, :]) * V + (i_v * BV + tl.arange(0, BV)[:, None])
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


# =====================================================================
# Backward Triton kernel: 두 패스 구조
#   PASS 1 (역방향 t=T-1 → 0): dh 누적, dk/dv/db 계산
#     b_dh += q_t · do_t^T               # state gradient 누적
#     dk_t  = b_dh · (β·v)_t            # query 분포 통한 chain
#     dv_t  = b_dh^T · k_t              # value gradient
#     b_dh -= k_t · dv_t^T              # state 역방향 unroll (delta 항)
#   PASS 2 (정방향 t=0 → T-1): forward state h 재현 + dq, dk 보정
#     dk_t -= dv_t · b_h                # state-side k 의존성 수정
#     b_h  += k_t · (β·v)_t             # forward state 재구성
#     dq_t  = b_h · do_t · scale         # query gradient
#
# Tensor 모양 (kernel 외부 관점):
#   v: 실제로는 forward의 u (= v - S_{t-1} k) 받음. backward 식 단순화 위함.
#   dq, dk, dv, db: NV/NK 분할 차원 포함 (외부에서 sum(0))
#     dq: [NV, B, L, H, D]   dk: [NV, B, L, H, D]   dv: [NK, B, L, H, D]
#     db: [NV, NK, B, L, H, D] (vec) or [NV, B, L, H] (scalar)
#   h0/dh0/dht: [N, H, D, D] fp32
# =====================================================================
@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def fused_recurrent_delta_rule_bwd_kernel(
    q,           # [B, L, H, D]
    k,           # [B, L, H, D]
    v,           # [B, L, H, D]   (= forward의 u)
    beta,        # [B, L, H] or [B, L, H, D]
    h0,          # [N, H, D, D] fp32 or None
    dh0,         # [N, H, D, D] fp32 or None  (output)
    dht,         # [N, H, D, D] fp32 or None
    do,          # [B, L, H, D]
    dq,          # [NV, B, L, H, D]  (output)
    dk,          # [NV, B, L, H, D]  (output)
    dv,          # [NK, B, L, H, D]  (output)
    db,          # [NV, NK, B, L, H, D] or [NV, B, L, H]  (output)
    cu_seqlens,
    scale,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NK: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,  # beta가 headwise 벡터(True) or scalar(False)
    USE_INITIAL_STATE: tl.constexpr,  # dh0 출력 여부
    USE_FINAL_STATE_GRADIENT: tl.constexpr,  # dht 입력 여부
    IS_VARLEN: tl.constexpr,
):
    i_v, i_k, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    mask_k = i_k * BK + tl.arange(0, BK) < K
    mask_v = i_v * BV + tl.arange(0, BV) < V

    p_q = q + (bos * H + i_h) * K + i_k * BK + tl.arange(0, BK) + (T - 1) * H*K
    p_k = k + (bos * H + i_h) * K + i_k * BK + tl.arange(0, BK) + (T - 1) * H*K
    p_v = v + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV) + (T - 1) * H*V
    p_do = do + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV) + (T - 1) * H*V
    p_dk = dk + ((i_v * all + bos) * H + i_h) * K + i_k * BK + tl.arange(0, BK) + (T - 1) * H*K
    p_dv = dv + ((i_k * all + bos) * H + i_h) * V + i_v * BV + tl.arange(0, BV) + (T - 1) * H*V
    if IS_BETA_HEADWISE:
        p_beta = beta + (bos + T - 1) * H*V + i_h * V + i_v * BV + tl.arange(0, BV)
        p_dbeta = db + ((i_v * NK + i_k) * all + bos + T - 1) * H*V + i_h * V + tl.arange(0, BV)
    else:
        p_beta = beta + (bos + T - 1) * H + i_h
        p_dbeta = db + (i_v * all + bos + T - 1) * H + i_h

    b_dh = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_FINAL_STATE_GRADIENT:
        p_ht = dht + i_nh * K * V + (i_k * BK + tl.arange(0, BK)[:, None]) * V + (i_v * BV + tl.arange(0, BV)[None, :])
        b_dh += tl.load(p_ht, mask=mask_k[:, None] & mask_v[None, :], other=0).to(tl.float32)

    for _ in range(T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32) * scale
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_do = tl.load(p_do, mask=mask_v, other=0).to(tl.float32)
        if IS_BETA_HEADWISE:
            b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)
        else:
            b_beta = tl.load(p_beta).to(tl.float32)
        b_dh += b_q[:, None] * b_do[None, :]
        b_dk = tl.sum(b_dh * (b_v * b_beta)[None, :], axis=1)
        b_dv = tl.sum(b_dh * b_k[:, None], axis=0)

        b_db = b_dv * b_v if IS_BETA_HEADWISE else tl.sum(b_dv * b_v)
        b_dv = b_dv * b_beta

        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=mask_k)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=mask_v)
        if IS_BETA_HEADWISE:
            tl.store(p_dbeta, b_db.to(p_dbeta.dtype.element_ty), mask=mask_v)
        else:
            tl.store(p_dbeta, b_db.to(p_dbeta.dtype.element_ty))

        b_dh -= b_k[:, None] * b_dv[None, :]

        p_q -= H*K
        p_k -= H*K
        p_v -= H*V
        p_do -= H*V
        p_dk -= H*K
        p_dv -= H*V
        p_dbeta -= H * (V if IS_BETA_HEADWISE else 1)
        p_beta -= H * (V if IS_BETA_HEADWISE else 1)

    if USE_INITIAL_STATE:
        p_dh0 = dh0 + i_nh * K * V + (i_k * BK + tl.arange(0, BK)[:, None]) * V + (i_v * BV + tl.arange(0, BV)[None, :])
        tl.store(p_dh0, b_dh.to(p_dh0.dtype.element_ty), mask=mask_k[:, None] & mask_v[None, :])

    tl.debug_barrier()

    b_h = tl.zeros([BK, BV], dtype=tl.float32)

    p_q = q + (bos * H + i_h) * K + i_k * BK + tl.arange(0, BK)
    p_k = k + (bos * H + i_h) * K + i_k * BK + tl.arange(0, BK)
    p_v = v + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV)
    if IS_BETA_HEADWISE:
        p_beta = beta + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV)
    else:
        p_beta = beta + bos * H + i_h
    p_do = do + (bos * H + i_h) * V + i_v * BV + tl.arange(0, BV)
    p_dq = dq + ((i_v * all + bos) * H + i_h) * K + i_k * BK + tl.arange(0, BK)
    p_dk = dk + ((i_v * all + bos) * H + i_h) * K + i_k * BK + tl.arange(0, BK)
    p_dv = dv + ((i_k * all + bos) * H + i_h) * V + i_v * BV + tl.arange(0, BV)

    if USE_INITIAL_STATE:
        mask_h = mask_k[:, None] & mask_v[None, :]
        p_h0 = h0 + i_nh * K * V + (i_k * BK + tl.arange(0, BK)[:, None]) * V + (i_v * BV + tl.arange(0, BV)[None, :])
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for _ in range(0, T):
        b_dk = tl.load(p_dk, mask=mask_k, other=0).to(tl.float32)
        b_dv = tl.load(p_dv, mask=mask_v, other=0).to(tl.float32)
        b_dk -= tl.sum(b_dv[None, :] * b_h, axis=1)
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=mask_k)

        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_do = tl.load(p_do, mask=mask_v, other=0).to(tl.float32)
        if IS_BETA_HEADWISE:
            b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)
        else:
            b_beta = tl.load(p_beta).to(tl.float32)
        b_v *= b_beta

        b_h += b_k[:, None] * b_v[None, :]
        b_dq = b_h * b_do[None, :]
        d_q = tl.sum(b_dq, axis=1) * scale
        tl.store(p_dq, d_q.to(p_dq.dtype.element_ty), mask=mask_k)

        p_k += H*K
        p_v += H*V
        p_do += H*V
        p_dq += H*K
        p_dk += H*K
        p_dv += H*V
        p_beta += H * (V if IS_BETA_HEADWISE else 1)


def fused_recurrent_delta_rule_fwd(
    q: torch.Tensor,            # [B, L, H, D]
    k: torch.Tensor,            # [B, L, H, D]
    v: torch.Tensor,            # [B, L, H, D]
    beta: torch.Tensor,         # [B, L, H] or [B, L, H, D]
    scale: float,
    initial_state: torch.Tensor,    # [N, H, D, D] fp32 or None
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,    # [N+1]
) -> tuple[torch.Tensor, torch.Tensor]:
    # =====================================================================
    # Python wrapper: 그리드 계산 + 출력 텐서 할당 + Triton 커널 launch.
    # =====================================================================
    # 변수명 K, V는 Python 로컬 (= head_k_dim, head_v_dim). 주석 D 가정시 K == V == D.
    B, T, H, K, V = *k.shape, v.shape[-1]    # T=L (kernel-side 명칭), K/V=D
    N = B if cu_seqlens is None else len(cu_seqlens) - 1     # 시퀀스 수
    # D(K)는 통째로(BK = D), D(V)는 BV=8 단위로 분할 → state [D, D]를 V축으로 NV개 program
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 8)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"     # K축 분할은 미지원
    num_stages = 1
    num_warps = 1

    # o: [NK, B, L, H, D] (NK=1이라 squeeze 후 [B,L,H,D]로 됨)
    o = q.new_empty(NK, *v.shape)
    if output_final_state:
        final_state = q.new_empty(N, H, K, V, dtype=torch.float32)    # [N,H,D,D] fp32
    else:
        final_state = None

    grid = (NV, NK, N * H)    # (V축 블록, K축 블록, 시퀀스×헤드)
    u = torch.empty_like(v)    # [B, L, H, D]  delta-rule 중간값 (backward 재사용)
    fused_recurrent_delta_rule_fwd_kernel[grid](
        q,
        k,
        v,
        u,
        beta,
        o,
        initial_state,
        final_state,
        cu_seqlens,
        scale,
        T=T,
        B=B,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        IS_BETA_HEADWISE=beta.ndim == v.ndim,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    o = o.squeeze(0)
    return o, u, final_state


def fused_recurrent_delta_rule_bwd(
    q: torch.Tensor,            # [B, L, H, D]
    k: torch.Tensor,            # [B, L, H, D]
    v: torch.Tensor,            # [B, L, H, D]   ← forward의 u (= v - S_{t-1} k) 받음
    beta: torch.Tensor,         # [B, L, H] or [B, L, H, D]
    dht: torch.Tensor,          # [N, H, D, D]   d/d(final_state) or None
    do: torch.Tensor,           # [B, L, H, D]   d/do
    scale: float,
    initial_state: torch.Tensor,    # [N, H, D, D] fp32 or None
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # =====================================================================
    # Backward: 두 패스 (역방향 dh 누적 → 정방향 forward 재현 + dq 계산)
    # =====================================================================
    # K, V는 Python 로컬 (= head_k_dim, head_v_dim). D 가정시 K == V == D.
    B, T, H, K, V = *k.shape, v.shape[-1]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    # backward는 BV=32까지 (forward는 8). dq/dk/dv가 더 큰 work item 처리.
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 32)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"
    num_stages = 1
    num_warps = 2

    beta_vector = beta.ndim == v.ndim

    # 출력 텐서 (NV/NK 차원은 V/K 분할 결과 합산 전)
    dq = q.new_empty(NV, *q.shape)    # [NV, B, L, H, D]
    dk = q.new_empty(NV, *k.shape)    # [NV, B, L, H, D]
    dv = q.new_empty(NK, *v.shape)    # [NK, B, L, H, D]
    if beta_vector:
        db = q.new_empty(NV, NK, B, T, H, V)    # [NV, NK, B, L, H, D]
    else:
        db = q.new_empty(NV, B, T, H)            # [NV, B, L, H]
    grid = (NV, NK, N * H)

    if initial_state is not None and initial_state.requires_grad:
        dh0 = torch.empty_like(initial_state, dtype=torch.float32)
    else:
        dh0 = None

    fused_recurrent_delta_rule_bwd_kernel[grid](
        q,
        k,
        v,
        beta,
        initial_state,
        dh0,
        dht,
        do,
        dq,
        dk,
        dv,
        db,
        cu_seqlens,
        scale,
        T=T,
        B=B,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        NK=NK,
        IS_BETA_HEADWISE=beta_vector,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    # NV/NK 분할 차원 합산 → 최종 gradient
    dq = dq.sum(0)    # [B, L, H, D]
    dk = dk.sum(0)    # [B, L, H, D]
    dv = dv.sum(0)    # [B, L, H, D]
    db = db.sum((0, 1)) if beta_vector else db.sum(0)    # [B,L,H,D] or [B,L,H]

    return dq, dk, dv, db, dh0    # dh0: [N,H,D,D] fp32 or None


class FusedRecurrentFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
    ):
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
        else:
            q_rstd, k_rstd = None, None

        o, u, final_state = fused_recurrent_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
        )

        ctx.save_for_backward(q, q_rstd, k, k_rstd, u, beta, initial_state)
        ctx.scale = scale
        ctx.cu_seqlens = cu_seqlens
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        return o, final_state

    @staticmethod
    @input_guard
    def backward(ctx, do, dht):
        q, q_rstd, k, k_rstd, v, beta, initial_state = ctx.saved_tensors
        dq, dk, dv, db, dh0 = fused_recurrent_delta_rule_bwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            dht=dht,
            do=do,
            scale=ctx.scale,
            initial_state=initial_state,
            cu_seqlens=ctx.cu_seqlens,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        return dq.to(q), dk.to(k), dv.to(v), db.to(beta), None, dh0, None, None, None


@torch.compiler.disable
def fused_recurrent_delta_rule(
    q: torch.Tensor,                # [B, L, H, D]  queries
    k: torch.Tensor,                # [B, L, H, D]  keys
    v: torch.Tensor,                # [B, L, H, D]  values
    beta: torch.Tensor = None,      # [B, L, H] or [B, L, H, D]
    scale: float = None,            # default = 1/√D
    initial_state: torch.Tensor = None,    # [N, H, D, D] fp32 or None
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,    # [N+1]
) -> tuple[torch.Tensor, torch.Tensor]:
    # =====================================================================
    # 공개 entry point: token-by-token recurrent DeltaNet (단일 Triton kernel)
    #
    # 디코드/짧은 시퀀스(L ≤ 64)에 적합. L 큰 학습은 chunk_delta_rule 추천.
    #
    # 알고리즘 (per-token):
    #   v'_t = v_t - S_{t-1} k_t
    #   S_t  = S_{t-1} + β_t v'_t k_t^T          ← state outer-product update
    #   o_t  = S_t q_t · scale
    #
    # 단일 kernel에 모든 step 직렬 실행 → launch overhead 1번. L 작을수록 유리.
    #
    # Returns:
    #   o:           [B, L, H, D]
    #   final_state: [N, H, D, D] fp32 (output_final_state=True)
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
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(D)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, H, D, D]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, D, D]`. Default: `False`.
        use_qk_l2norm_in_kernel (Optional[bool]):
            Whether to use L2 normalization in the kernel. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, L, H, D]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, D, D]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.delta_rule import fused_recurrent_delta_rule
        # inputs with equal lengths
        # 주: 아래 예시는 head_k_dim == head_v_dim == D 가정 (K dim = V dim 통일).
        >>> B, L, H, D = 4, 2048, 4, 512
        >>> q = torch.randn(B, L, H, D, device='cuda')
        >>> k = F.normalize(torch.randn(B, L, H, D, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, L, H, D, device='cuda')
        >>> beta = torch.rand(B, L, H, device='cuda').sigmoid()
        >>> h0 = torch.randn(B, H, D, D, device='cuda')
        >>> o, ht = fused_recurrent_delta_rule(
            q, k, v, beta,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, beta = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, beta))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o, ht = fused_recurrent_delta_rule(
            q, k, v, beta,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    else:
        assert scale > 0, "scale must be positive"
    if beta is None:
        beta = torch.ones_like(q[..., 0])
    o, final_state = FusedRecurrentFunction.apply(
        q,
        k,
        v,
        beta,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        cu_seqlens,
    )
    return o, final_state
