# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.backends import dispatch
from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp, exp2
from fla.utils import IS_NVIDIA_HOPPER, USE_CUDA_GRAPH, autotune_cache_kwargs, check_shared_mem

# =============================================================================
# Chunkwise DeltaNet (gated 변형 포함) state propagation 커널
# -----------------------------------------------------------------------------
# 역할: chunk 단위로 hidden state h_t (K×V 행렬)를 시퀀스 따라 전파.
#        각 청크 시작점의 state를 외부 텐서 h에 저장 → output 계산에서 재사용.
#        (output 계산 자체는 chunk_fwd_o가 담당, 이 파일은 state만)
#
# 입력 (외부 wrapper 관점):
#   k: [B, L, H, K]     keys
#   w: [B, L, HV, K]    WY 표현 weight (chunk 내부 update를 행렬곱으로 압축한 것)
#   u: [B, L, HV, V]    "new v" — β·v - β·S_prev·k 가 미리 계산된 값
#   g: [B, L, HV] or None        gate (스칼라 per-token)
#   gk: [B, L, HV, K] or None    head-wise gate per K-feature
#   h0: [N, HV, K, V] fp32 or None     initial state
#   ht: [N, HV, K, V] fp32 or None     final state output
#
# 출력:
#   h: [B, N_CHUNKS, HV, K, V]    각 청크 시작 state (block-K tiling 형태로 저장)
#   v_new: [B, L, HV, V] or None    chunk 내부에서 갱신된 v (output 계산에 재사용)
#   final_state: [N, HV, K, V] or None
#
# 표기 규약:
#   B: batch size, L: sequence length (kernel 측에서는 T)
#   H: query/key head 수, HV: value head 수 (HV ≥ H, GQA-style 그룹화 지원)
#   K: head_k_dim (key/query head 당 차원)
#   V: head_v_dim (value head 당 차원)
#   BT: chunk size (default 64). N_CHUNKS = ceil(L / BT) = chunk 개수.
#   BV: V축 program 당 block size (32 또는 64).
#   N: 시퀀스 수. cu_seqlens 있으면 len(cu_seqlens)-1, 없으면 B.
#   HV/H: group ratio. v-head HV개가 k-head H개에 (HV/H) : 1 매핑.
#   *DeltaNet 단순 가정 시: H=HV, K=V=D, g=gk=None.
#
# Block-K tiling (K ≤ 256 지원):
#   K축을 64-크기 블록으로 쪼개서 b_h1, b_h2, b_h3, b_h4 (최대 4개) state 누적기 사용.
#   K ≤ 64면 b_h1만, K ≤ 128이면 b_h1+b_h2, ..., K ≤ 256이면 4개 모두.
#   각 b_hX shape: [64, BV] (또는 TRANSPOSE_STATE면 [BV, 64]).
# =============================================================================

NUM_WARPS = [2, 4] if IS_NVIDIA_HOPPER else [2, 4, 8, 16]


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_NEW_VALUE": lambda args: args["v_new"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@fla_cache_autotune(
    configs=[
        triton.Config({"BV": BV}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in ([2, 3, 4] if check_shared_mem("ampere") else [2, 1])
        for BV in ([32, 64] if check_shared_mem("ada") else [32])
    ],
    key=["H", "HV", "K", "V", "BT", "USE_EXP2", "TRANSPOSE_STATE"],
    use_cuda_graph=USE_CUDA_GRAPH,
    **autotune_cache_kwargs,
)
# =============================================================================
# Forward Triton kernel: chunkwise state propagation
# -----------------------------------------------------------------------------
# [Triton SPMD 모델]
# Triton kernel = SPMD program (Single Program Multiple Data).
# 같은 코드를 여러 program이 동시 실행, program_id로 자기 작업 식별.
# 각 program → 1 Triton block (1 SM warp group) 매핑. GPU SM이 program 분배.
#
# [Grid 구조]
# def grid(meta): return (triton.cdiv(V, meta['BV']), N*HV)
#                         ^^^^^^^^^^^^^^^^^^^^^^^^^   ^^^^
#                         axis 0: NV blocks            axis 1: N*HV blocks
# 총 program 수 = NV × N × HV. 예: NV=2, N=4, HV=16 → 128개 program.
#
#   i_v: V축 block 인덱스 (0..NV-1)
#   i_nh: (sequence, v-head) flatten 인덱스 → (i_n, i_h) decompose
#         i_n = i_nh // HV    (sequence 인덱스)
#         i_h = i_nh % HV     (v-head 인덱스)
#
# [차원별 분할 전략]
#   분할 차원 (program 간 병렬, 독립):
#     • N (sequences) — 시퀀스 간 state 독립
#     • HV (v-heads)  — head 간 state 독립
#     • V (head_v_dim, BV 단위) — state matrix [K,V]의 V축 row 독립
#   직렬 차원 (program 내부, 의존):
#     • L (chunk 루프 NT번) — RNN 의존성 S_{t+1}=f(S_t), 직렬 필수
#     • K (block-K tiling, 64 단위) — 같은 program이 K 전체 처리
#                                     (state row 공유, register 부담 분산용)
#
# 1 program = (i_v, i_n, i_h) 처리 = sequence i_n의 v-head i_h,
#             V[i_v*BV : (i_v+1)*BV] 슬라이스, chunk NT번 직렬, K 전체 (block-K tile).
#
# [Grid 시각화]
#                V축 (BV=32 또는 64 단위)
#               ┌─────┬─────┬───┬─────┐
#               │  0  │  1  │...│NV-1 │  ← i_v
#               └─────┴─────┴───┴─────┘
#       (i_n, i_h) plane: N × HV 평면 → axis 1에서 N*HV 평면화
#       총 grid = NV × N*HV.
#
# 알고리즘 (per (i_n, i_h, V축 block)):
#   1. State 누적기 b_h1..b_h4 초기화 (block-K tiling, 각 [64, BV] fp32)
#      USE_INITIAL_STATE → h0에서 로드
#   2. for i_t in 0..N_CHUNKS-1:
#        a. h[i_t] ← b_h{1..4} 저장 (현재 청크 시작 state)
#        b. v_intra = w · h            ← chunk 내부 update에서 빠질 부분 (WY 누적치)
#        c. b_v = v - v_intra          ← 새로운 v ("v_new")
#        d. SAVE_NEW_VALUE → v_new에 저장 (output 단계에서 재사용)
#        e. (optional) gating: USE_G면 b_h *= exp(g_last); USE_GK면 b_h *= exp(gk_last)
#        f. b_h += k^T · v_new         ← state outer-product update
#   3. STORE_FINAL_STATE → ht에 마지막 state 저장
# =============================================================================
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,  # [B, L, H, K]            keys (q와 share, GQA면 H heads)
    v,  # [B, L, HV, V]           values (= u, "new v" 후보)
    w,  # [B, L, HV, K]           WY 표현 weight (chunk 내부 update 누적)
    v_new,  # [B, L, HV, V] or None   output: chunk 내부에서 갱신된 v
    g,  # [B, L, HV] or None      scalar gate per token
    gk,  # [B, L, HV, K] or None   per-K-feature gate
    h,  # [B, N_CHUNKS, HV, K, V]       output: 각 청크 시작 state
    h0,  # [N, HV, K, V] fp32 or None    initial state
    ht,  # [N, HV, K, V] fp32 or None    output: final state
    cu_seqlens,  # [N+1] or None
    chunk_offsets,  # [N] or None             각 시퀀스의 chunk offset (h 텐서 인덱싱용)
    T,  # int — sequence length (varlen이면 max, kernel에서 재계산)
    H: tl.constexpr,  # query/key head 수
    HV: tl.constexpr,  # value head 수 (HV ≥ H)
    K: tl.constexpr,  # head_k_dim (≤ 256)
    V: tl.constexpr,  # head_v_dim
    BT: tl.constexpr,  # chunk size (= 64)
    BV: tl.constexpr,  # V축 block size (32 또는 64, autotune)
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    USE_EXP2: tl.constexpr,  # gate exp 함수 base 2 vs e
    TRANSPOSE_STATE: tl.constexpr,  # state layout: [K,V] (False) vs [V,K] (True)
    IS_VARLEN: tl.constexpr,
):
    # ---- 1. Program ID 분해 ----
    # SPMD 모델: 이 program은 grid (NV, N*HV) 중 자기 좌표를 program_id로 받음.
    #   i_v: V축 block 인덱스 (0..NV-1) — V[i_v*BV : (i_v+1)*BV] 슬라이스 담당
    #   i_nh: (sequence, v-head) 평면 인덱스 (0..N*HV-1)
    # 이 program은 (i_v, i_n, i_h) trio 1개 처리. 다른 trio는 다른 program이 동시 처리.
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    # 평면 인덱스 → (sequence, head) 디코딩. encoding은 grid 정의에서 i_nh = i_n*HV + i_h.
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        # varlen: 이 시퀀스의 토큰 범위 [bos, eos), 청크 수 N_CHUNKS, h 텐서 내 청크 시작 offset boh
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        N_CHUNKS = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        # 균등 길이: 시퀀스 i_n의 토큰은 [i_n*T, (i_n+1)*T). h는 N_CHUNKS 단위 직선 배치.
        bos, eos = i_n * T, i_n * T + T
        N_CHUNKS = tl.cdiv(T, BT)
        boh = i_n * N_CHUNKS

    # ---- 2. State 누적기 초기화 (block-K tiling) ----
    # K축을 64 단위로 쪼개서 최대 4개 누적기 사용 (K ≤ 256 보장).
    # 각 누적기 shape: [64, BV] (K-major) 또는 [BV, 64] (TRANSPOSE_STATE).
    # fp32로 누적 (수치 안정성).
    if TRANSPOSE_STATE:
        b_h1 = tl.zeros([BV, 64], dtype=tl.float32)  # K[0:64]   × V[i_v*BV : i_v*BV+BV]
        if K > 64:
            b_h2 = tl.zeros([BV, 64], dtype=tl.float32)  # K[64:128]
        if K > 128:
            b_h3 = tl.zeros([BV, 64], dtype=tl.float32)  # K[128:192]
        if K > 192:
            b_h4 = tl.zeros([BV, 64], dtype=tl.float32)  # K[192:256]
    else:
        b_h1 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 128:
            b_h3 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 192:
            b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    # ---- 3. 포인터 base offset 계산 ----
    # 각 텐서의 시작 포인터를 (sequence, head) 위치로 옮김. 이후 i_t 루프에서 청크별 offset 추가.
    # h: [B, N_CHUNKS, HV, K, V] → 시퀀스 i_n의 청크들은 boh부터 N_CHUNKS개 → (boh + i_t) * HV*K*V 가 청크별 시작.
    h += (boh * HV + i_h).to(tl.int64) * K * V
    # v: [B, L, HV, V] → (bos*HV + i_h) * V offset
    v += (bos * HV + i_h).to(tl.int64) * V
    # k: [B, L, H, K] → v보다 head 차원 작음 (HV/H 비율로 그룹). i_h // (HV//H) = 대응되는 k-head.
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * HV + i_h).to(tl.int64) * V

    # h0/ht: [N, HV, K, V] → (i_n*HV + i_h)*K*V = i_nh*K*V offset
    if USE_INITIAL_STATE:
        h0 = h0 + i_nh * K * V
    if STORE_FINAL_STATE:
        ht = ht + i_nh * K * V

    # ---- 4. Initial state 로드 (있으면) ----
    # h0의 K×V 평면에서 K축 64 단위 슬라이스 + V축 BV 단위 슬라이스 로드 → b_h{1..4}로 누적.
    if USE_INITIAL_STATE:
        if TRANSPOSE_STATE:
            p_h0_1 = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
        else:
            p_h0_1 = tl.make_block_ptr(h0, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        b_h1 += tl.load(p_h0_1, boundary_check=(0, 1)).to(tl.float32)
        if K > 64:
            if TRANSPOSE_STATE:
                p_h0_2 = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0))
            else:
                p_h0_2 = tl.make_block_ptr(h0, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            b_h2 += tl.load(p_h0_2, boundary_check=(0, 1)).to(tl.float32)
        if K > 128:
            if TRANSPOSE_STATE:
                p_h0_3 = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0))
            else:
                p_h0_3 = tl.make_block_ptr(h0, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            b_h3 += tl.load(p_h0_3, boundary_check=(0, 1)).to(tl.float32)
        if K > 192:
            if TRANSPOSE_STATE:
                p_h0_4 = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0))
            else:
                p_h0_4 = tl.make_block_ptr(h0, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            b_h4 += tl.load(p_h0_4, boundary_check=(0, 1)).to(tl.float32)

    # ---- 5. 메인 재귀 루프 (chunk별) ----
    # 각 청크 t에 대해:
    #   (a) 현재 누적된 b_h를 h[t]에 저장 (output state)
    #   (b) v_new[t] = v[t] - w[t] · b_h        ← chunk 내부 update에서 빠질 부분 제거
    #   (c) gating: b_h *= exp(g_last) (USE_G), b_h *= exp(gk_last) (USE_GK)
    #   (d) b_h += k[t]^T · v_new[t]            ← state outer-product update
    for i_t in range(N_CHUNKS):
        i_t_int64 = i_t.to(tl.int64)
        # ---- 5(a). 현재 state b_h를 h[i_t]에 저장 ----
        # h[i_t]: [HV, K, V] → 이 (i_v 블록, i_h 헤드) 슬라이스에 b_h 4조각 저장.
        if TRANSPOSE_STATE:
            p_h1 = tl.make_block_ptr(h + i_t_int64 * HV * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
        else:
            p_h1 = tl.make_block_ptr(h + i_t_int64 * HV * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            if TRANSPOSE_STATE:
                p_h2 = tl.make_block_ptr(h + i_t_int64 * HV * K * V, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0))
            else:
                p_h2 = tl.make_block_ptr(h + i_t_int64 * HV * K * V, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            if TRANSPOSE_STATE:
                p_h3 = tl.make_block_ptr(h + i_t_int64 * HV * K * V, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0))
            else:
                p_h3 = tl.make_block_ptr(h + i_t_int64 * HV * K * V, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            if TRANSPOSE_STATE:
                p_h4 = tl.make_block_ptr(h + i_t_int64 * HV * K * V, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0))
            else:
                p_h4 = tl.make_block_ptr(h + i_t_int64 * HV * K * V, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), boundary_check=(0, 1))

        # ---- 5(b). v_new = v - w · b_h 계산 ----
        # w: [BT, K] (chunk t의 WY weight), b_h: [K, V]. 결과 b_v_intra: [BT, V]
        # b_v += w[K0:K1] · b_h{X} 를 K축으로 누적 (block-K tiling 합산).
        p_w = tl.make_block_ptr(w, (T, K), (HV * K, 1), (i_t * BT, 0), (BT, 64), (1, 0))  # [BT, 64]
        b_w = tl.load(p_w, boundary_check=(0, 1))
        if TRANSPOSE_STATE:
            b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))  # [BT, BV]
        else:
            b_v = tl.dot(b_w, b_h1.to(b_w.dtype))  # [BT, BV]
        if K > 64:
            p_w = tl.make_block_ptr(w, (T, K), (HV * K, 1), (i_t * BT, 64), (BT, 64), (1, 0))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            if TRANSPOSE_STATE:
                b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
            else:
                b_v += tl.dot(b_w, b_h2.to(b_w.dtype))
        if K > 128:
            p_w = tl.make_block_ptr(w, (T, K), (HV * K, 1), (i_t * BT, 128), (BT, 64), (1, 0))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            if TRANSPOSE_STATE:
                b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
            else:
                b_v += tl.dot(b_w, b_h3.to(b_w.dtype))
        if K > 192:
            p_w = tl.make_block_ptr(w, (T, K), (HV * K, 1), (i_t * BT, 192), (BT, 64), (1, 0))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            if TRANSPOSE_STATE:
                b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))
            else:
                b_v += tl.dot(b_w, b_h4.to(b_w.dtype))
        # u 로드 후 차분: v_new = u - w·h_c
        # 주의: kernel 인자명은 'v'지만, wrapper에서 v=u 로 바인딩됨 (chunk_gated_delta_rule_fwd_h 참조).
        #       즉 여기 'v' 텐서는 실제로 u (= A·βV, prepare_wy_repr_fwd 결과) 보유.
        # 수식: v_new = u - w·h_c = A·(βV_c) - A·(βK_c)·h_c
        #       = chunk-local WY correction(u) - chunk-inter delta correction(w·h_c)
        # 블로그의 토큰별 'v - S k' 식이 chunkwise 행렬 형태로 펼쳐진 것.
        p_v = tl.make_block_ptr(v, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))  # [BT, BV]
        b_v = tl.load(p_v, boundary_check=(0, 1)) - b_v  # b_v ← v_new (= u - w·h_c)

        # ---- 5(c). v_new 저장 (output 단계에서 재사용) ----
        if SAVE_NEW_VALUE:
            p_v = tl.make_block_ptr(v_new, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
            tl.store(p_v, b_v.to(p_v.dtype.element_ty), boundary_check=(0, 1))

        # ---- 5(d). Gating (USE_G / USE_GK) ----
        # 청크 마지막 토큰의 g/gk 값을 state에 multiplicative gate로 적용.
        # last_idx: 청크 t의 마지막 valid 토큰 index (varlen padding 고려).
        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            # USE_G: scalar gate per token. state 전체에 exp(g_last) 곱 → forgetting.
            m_t = (i_t * BT + tl.arange(0, BT)) < T
            b_g_last = tl.load(g + (bos * HV + last_idx * HV + i_h).to(tl.int64)).to(tl.float32)
            p_g = tl.make_block_ptr(g + (bos * HV + i_h).to(tl.int64), (T,), (HV,), (i_t * BT,), (BT,), (0,))
            b_g = tl.load(p_g, boundary_check=(0,)).to(tl.float32)
            if USE_EXP2:
                b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
                b_g_last = exp2(b_g_last)
            else:
                b_v = b_v * tl.where(m_t, exp(b_g_last - b_g), 0)[:, None]
                b_g_last = exp(b_g_last)
            b_h1 *= b_g_last
            if K > 64:
                b_h2 *= b_g_last
            if K > 128:
                b_h3 *= b_g_last
            if K > 192:
                b_h4 *= b_g_last

        if USE_GK:
            # USE_GK: per-K-feature gate. state의 K 차원에 row-wise (또는 col-wise if TRANSPOSE) 곱.
            # b_gk_last{X}: K[X*64 : (X+1)*64] 구간의 gate 값. shape [64].
            o_k1 = tl.arange(0, 64)
            b_gk_last1 = tl.load(gk + (bos + last_idx) * HV * K + i_h * K + o_k1, mask=(o_k1 < K), other=0.0).to(tl.float32)
            if TRANSPOSE_STATE:
                if USE_EXP2:
                    b_h1 *= exp2(b_gk_last1)[None, :]
                else:
                    b_h1 *= exp(b_gk_last1)[None, :]
            else:
                if USE_EXP2:
                    b_h1 *= exp2(b_gk_last1)[:, None]
                else:
                    b_h1 *= exp(b_gk_last1)[:, None]
            if K > 64:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(gk + (bos + last_idx) * HV * K + i_h * K + o_k2, mask=(o_k2 < K), other=0.0).to(
                    tl.float32
                )
                if TRANSPOSE_STATE:
                    if USE_EXP2:
                        b_h2 *= exp2(b_gk_last2)[None, :]
                    else:
                        b_h2 *= exp(b_gk_last2)[None, :]
                else:
                    if USE_EXP2:
                        b_h2 *= exp2(b_gk_last2)[:, None]
                    else:
                        b_h2 *= exp(b_gk_last2)[:, None]
            if K > 128:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(gk + (bos + last_idx) * HV * K + i_h * K + o_k3, mask=(o_k3 < K), other=0.0).to(
                    tl.float32
                )
                if TRANSPOSE_STATE:
                    if USE_EXP2:
                        b_h3 *= exp2(b_gk_last3)[None, :]
                    else:
                        b_h3 *= exp(b_gk_last3)[None, :]
                else:
                    if USE_EXP2:
                        b_h3 *= exp2(b_gk_last3)[:, None]
                    else:
                        b_h3 *= exp(b_gk_last3)[:, None]
            if K > 192:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(gk + (bos + last_idx) * HV * K + i_h * K + o_k4, mask=(o_k4 < K), other=0.0).to(
                    tl.float32
                )
                if TRANSPOSE_STATE:
                    if USE_EXP2:
                        b_h4 *= exp2(b_gk_last4)[None, :]
                    else:
                        b_h4 *= exp(b_gk_last4)[None, :]
                else:
                    if USE_EXP2:
                        b_h4 *= exp2(b_gk_last4)[:, None]
                    else:
                        b_h4 *= exp(b_gk_last4)[:, None]

        # ---- 5(e). State outer-product update: b_h += k^T · v_new ----
        # b_v: [BT, BV], k: K-축 64-block 단위로 K[X*64:(X+1)*64], shape [64, BT] (transposed load).
        # 결과 [64, BV] (또는 TRANSPOSE면 [BV, 64])를 b_h{X}에 누적.
        b_v = b_v.to(k.dtype.element_ty)

        p_k = tl.make_block_ptr(k, (K, T), (1, H * K), (0, i_t * BT), (64, BT), (0, 1))  # [64, BT]
        b_k = tl.load(p_k, boundary_check=(0, 1))
        if TRANSPOSE_STATE:
            b_h1 += tl.trans(tl.dot(b_k, b_v))  # [BV, 64]
        else:
            b_h1 += tl.dot(b_k, b_v)  # [64, BV]
        if K > 64:
            p_k = tl.make_block_ptr(k, (K, T), (1, H * K), (64, i_t * BT), (64, BT), (0, 1))
            b_k = tl.load(p_k, boundary_check=(0, 1))
            if TRANSPOSE_STATE:
                b_h2 += tl.trans(tl.dot(b_k, b_v))
            else:
                b_h2 += tl.dot(b_k, b_v)
        if K > 128:
            p_k = tl.make_block_ptr(k, (K, T), (1, H * K), (128, i_t * BT), (64, BT), (0, 1))
            b_k = tl.load(p_k, boundary_check=(0, 1))
            if TRANSPOSE_STATE:
                b_h3 += tl.trans(tl.dot(b_k, b_v))
            else:
                b_h3 += tl.dot(b_k, b_v)
        if K > 192:
            p_k = tl.make_block_ptr(k, (K, T), (1, H * K), (192, i_t * BT), (64, BT), (0, 1))
            b_k = tl.load(p_k, boundary_check=(0, 1))
            if TRANSPOSE_STATE:
                b_h4 += tl.trans(tl.dot(b_k, b_v))
            else:
                b_h4 += tl.dot(b_k, b_v)

    # ---- 6. Final state 저장 (디코드 캐시용) ----
    # N_CHUNKS개 청크 모두 처리 후 누적된 b_h{1..4}를 ht의 K×V 평면에 저장.
    # 디코드 시 다음 forward의 initial_state로 사용됨.
    if STORE_FINAL_STATE:
        if TRANSPOSE_STATE:
            p_ht = tl.make_block_ptr(ht, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
        else:
            p_ht = tl.make_block_ptr(ht, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            if TRANSPOSE_STATE:
                p_ht = tl.make_block_ptr(ht, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0))
            else:
                p_ht = tl.make_block_ptr(ht, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            if TRANSPOSE_STATE:
                p_ht = tl.make_block_ptr(ht, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0))
            else:
                p_ht = tl.make_block_ptr(ht, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            if TRANSPOSE_STATE:
                p_ht = tl.make_block_ptr(ht, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0))
            else:
                p_ht = tl.make_block_ptr(ht, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), boundary_check=(0, 1))


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_INITIAL_STATE": lambda args: args["dh0"] is not None,
        "USE_FINAL_STATE_GRADIENT": lambda args: args["dht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@fla_cache_autotune(
    configs=[
        triton.Config({"BV": BV}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in ([2, 3, 4] if check_shared_mem("ampere") else [1])
        for BV in ([32, 64] if check_shared_mem("ada") else [32])
    ],
    key=["H", "HV", "K", "V", "BT", "BV", "USE_G", "USE_EXP2", "TRANSPOSE_STATE"],
    use_cuda_graph=USE_CUDA_GRAPH,
    **autotune_cache_kwargs,
)
# =============================================================================
# Backward Triton kernel: state gradient propagation (역방향)
# -----------------------------------------------------------------------------
# Forward의 dual: state h_t의 gradient dh_t를 시퀀스 끝 → 시작 방향으로 전파.
#
# 역방향 recurrence (per chunk, N_CHUNKS-1 → 0):
#   dh[t] ← b_dh                         # 현재 누적 gradient를 dh[t]에 저장
#   dv[t] = k[t] · b_dh                  # value gradient (chunk 간 부분)
#   gating: b_dh *= exp(g_last) (USE_G), b_dh *= exp(gk_last) (USE_GK)
#   b_dh += q[t]^T · do[t] · scale - w[t]^T · dv[t]    # state gradient 누적
#
# 입력 (외부):
#   q: [B, L, H, K]      do: [B, L, HV, V]    dh: output [B, N_CHUNKS, HV, K, V]
#   k: [B, L, H, K]      dv: input [B, L, HV, V]   dv2: output (gating 반영된 dv)
#   w: [B, L, HV, K]     dht: [N, HV, K, V] or None    dh0: [N, HV, K, V] or None
# =============================================================================
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64(
    q,  # [B, L, H, K]            queries
    k,  # [B, L, H, K]            keys
    w,  # [B, L, HV, K]           WY weight
    g,  # [B, L, HV] or None      scalar gate
    gk,  # [B, L, HV, K] or None   per-K gate
    dht,  # [N, HV, K, V] or None   d/d(final_state)
    dh0,  # [N, HV, K, V] or None   output: d/d(initial_state)
    do,  # [B, L, HV, V]           d/do
    dh,  # [B, N_CHUNKS, HV, K, V]       output: 각 청크별 state gradient
    dv,  # [B, L, HV, V]           input: chunk-local dv
    dv2,  # [B, L, HV, V]           output: gating 반영된 dv
    cu_seqlens,  # [N+1] or None
    chunk_offsets,  # [N] or None
    scale,  # float — q scale
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    USE_EXP2: tl.constexpr,
    TRANSPOSE_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    # ---- 1. Program ID 분해 (forward와 동일) ----
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        N_CHUNKS = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        N_CHUNKS = tl.cdiv(T, BT)
        boh = i_n * N_CHUNKS

    # ---- 2. dh 누적기 초기화 (block-K tiling, fp32) ----
    # 시퀀스 끝에서 시작 → t = N_CHUNKS-1, N_CHUNKS-2, ..., 0 역순으로 dh 누적.
    if TRANSPOSE_STATE:
        b_dh1 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 64:
            b_dh2 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 128:
            b_dh3 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 192:
            b_dh4 = tl.zeros([BV, 64], dtype=tl.float32)
    else:
        b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 64:
            b_dh2 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 128:
            b_dh3 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 192:
            b_dh4 = tl.zeros([64, BV], dtype=tl.float32)

    # ---- 3. 포인터 base offset (forward와 동일 패턴) ----
    q += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    do += (bos * HV + i_h).to(tl.int64) * V
    dv += (bos * HV + i_h).to(tl.int64) * V
    dv2 += (bos * HV + i_h).to(tl.int64) * V
    dh += (boh * HV + i_h).to(tl.int64) * K * V
    if USE_GK:
        gk += (bos * HV + i_h).to(tl.int64) * K

    if USE_INITIAL_STATE:
        dh0 += i_nh * K * V
    if USE_FINAL_STATE_GRADIENT:
        dht += i_nh * K * V

    # ---- 4. Final state gradient 로드 (있으면, 시퀀스 끝 boundary condition) ----
    if USE_FINAL_STATE_GRADIENT:
        if TRANSPOSE_STATE:
            p_dht1 = tl.make_block_ptr(dht, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
        else:
            p_dht1 = tl.make_block_ptr(dht, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        b_dh1 += tl.load(p_dht1, boundary_check=(0, 1))
        if K > 64:
            if TRANSPOSE_STATE:
                p_dht2 = tl.make_block_ptr(dht, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0))
            else:
                p_dht2 = tl.make_block_ptr(dht, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            b_dh2 += tl.load(p_dht2, boundary_check=(0, 1))
        if K > 128:
            if TRANSPOSE_STATE:
                p_dht3 = tl.make_block_ptr(dht, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0))
            else:
                p_dht3 = tl.make_block_ptr(dht, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            b_dh3 += tl.load(p_dht3, boundary_check=(0, 1))
        if K > 192:
            if TRANSPOSE_STATE:
                p_dht4 = tl.make_block_ptr(dht, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0))
            else:
                p_dht4 = tl.make_block_ptr(dht, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            b_dh4 += tl.load(p_dht4, boundary_check=(0, 1))

    # ---- 5. 메인 역방향 루프 (chunk별, N_CHUNKS-1 → 0) ----
    # 각 청크 t에 대해:
    #   (a) 현재 누적된 b_dh를 dh[t]에 저장
    #   (b) dv[t] = k[t] · b_dh                ← chunk 간 part
    #   (c) gating 적용 (USE_G/USE_GK), b_q에도 g 곱
    #   (d) b_dh += q[t]^T · do[t] · scale - w[t]^T · dv[t]    ← state grad 누적
    for i_t in range(N_CHUNKS - 1, -1, -1):
        i_t_int64 = i_t.to(tl.int64)
        # ---- 5(a). dh[i_t] ← b_dh 저장 ----
        if TRANSPOSE_STATE:
            p_dh1 = tl.make_block_ptr(dh + i_t_int64 * HV * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
        else:
            p_dh1 = tl.make_block_ptr(dh + i_t_int64 * HV * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            if TRANSPOSE_STATE:
                p_dh2 = tl.make_block_ptr(dh + i_t_int64 * HV * K * V, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0))
            else:
                p_dh2 = tl.make_block_ptr(dh + i_t_int64 * HV * K * V, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            if TRANSPOSE_STATE:
                p_dh3 = tl.make_block_ptr(dh + i_t_int64 * HV * K * V, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0))
            else:
                p_dh3 = tl.make_block_ptr(dh + i_t_int64 * HV * K * V, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            if TRANSPOSE_STATE:
                p_dh4 = tl.make_block_ptr(dh + i_t_int64 * HV * K * V, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0))
            else:
                p_dh4 = tl.make_block_ptr(dh + i_t_int64 * HV * K * V, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), boundary_check=(0, 1))

        # ---- 5(b). gate 값 prefetch (USE_G일 때) ----
        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            # bg_last: 청크 마지막 토큰의 g 값 (state-side gate factor)
            # b_g: 청크 전체 토큰의 g 값 [BT] (token-wise factor)
            bg_last = tl.load(g + (bos + last_idx) * HV + i_h).to(tl.float32)
            p_g = tl.make_block_ptr(g + bos * HV + i_h, (T,), (HV,), (i_t * BT,), (BT,), (0,))
            b_g = tl.load(p_g, boundary_check=(0,)).to(tl.float32)
            if USE_EXP2:
                bg_last_exp = exp2(bg_last)
                b_g_exp = exp2(b_g)
            else:
                bg_last_exp = exp(bg_last)
                b_g_exp = exp(b_g)

        # ---- 5(c). dv 업데이트 (chunk 간 contribution): dv += k · b_dh ----
        # dv: 입력 (chunk-local part 이미 들어옴), dv2: 출력 (gating 반영 + chunk-inter 합산).
        p_dv = tl.make_block_ptr(dv, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_dv2 = tl.make_block_ptr(dv2, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_do = tl.make_block_ptr(do, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))

        b_do = tl.load(p_do, boundary_check=(0, 1))  # [BT, BV]

        # b_dv = Σ_K k[K0:K1] · b_dh{X} (block-K tiling 합산) → [BT, BV]
        p_k = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_t * BT, 0), (BT, 64), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        if USE_GK:
            o_k1 = tl.arange(0, 64)
            b_gk_last1 = tl.load(gk + last_idx * HV * K + o_k1, mask=(o_k1 < K), other=0.0).to(tl.float32)
        if TRANSPOSE_STATE:
            b_dv = tl.dot(b_k, tl.trans(b_dh1).to(b_k.dtype))
        else:
            b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))

        if K > 64:
            p_k = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_t * BT, 64), (BT, 64), (1, 0))
            b_k = tl.load(p_k, boundary_check=(0, 1))
            if USE_GK:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(gk + last_idx * HV * K + o_k2, mask=(o_k2 < K), other=0.0).to(tl.float32)
            if TRANSPOSE_STATE:
                b_dv += tl.dot(b_k, tl.trans(b_dh2).to(b_k.dtype))
            else:
                b_dv += tl.dot(b_k, b_dh2.to(b_k.dtype))

        if K > 128:
            p_k = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_t * BT, 128), (BT, 64), (1, 0))
            b_k = tl.load(p_k, boundary_check=(0, 1))
            if USE_GK:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(gk + last_idx * HV * K + o_k3, mask=(o_k3 < K), other=0.0).to(tl.float32)
            if TRANSPOSE_STATE:
                b_dv += tl.dot(b_k, tl.trans(b_dh3).to(b_k.dtype))
            else:
                b_dv += tl.dot(b_k, b_dh3.to(b_k.dtype))

        if K > 192:
            p_k = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_t * BT, 192), (BT, 64), (1, 0))
            b_k = tl.load(p_k, boundary_check=(0, 1))
            if USE_GK:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(gk + last_idx * HV * K + o_k4, mask=(o_k4 < K), other=0.0).to(tl.float32)
            if TRANSPOSE_STATE:
                b_dv += tl.dot(b_k, tl.trans(b_dh4).to(b_k.dtype))
            else:
                b_dv += tl.dot(b_k, b_dh4.to(b_k.dtype))

        # b_dv에 gate factor 적용: exp(g_last - g_t) (causal 마스킹 m_t로 padding 차단)
        if USE_G:
            m_t = (i_t * BT + tl.arange(0, BT)) < T
            if USE_EXP2:
                b_dv *= tl.where(m_t, exp2(bg_last - b_g), 0)[:, None]
            else:
                b_dv *= tl.where(m_t, exp(bg_last - b_g), 0)[:, None]
        # chunk-local dv 더함 (외부에서 미리 계산된 부분)
        b_dv += tl.load(p_dv, boundary_check=(0, 1))

        tl.store(p_dv2, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))
        # ---- 5(d). dh 업데이트: b_dh = b_dh*gate + q^T · do · scale - w^T · dv ----
        # state grad recurrence (역방향): forward의 b_h += k·v_new 의 dual.
        p_w = tl.make_block_ptr(w, (K, T), (1, HV * K), (0, i_t * BT), (64, BT), (0, 1))  # [64, BT]
        p_q = tl.make_block_ptr(q, (K, T), (1, H * K), (0, i_t * BT), (64, BT), (0, 1))  # [64, BT]
        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_q = tl.load(p_q, boundary_check=(0, 1))
        if USE_G:
            b_dh1 *= bg_last_exp
            b_q = b_q * b_g_exp[None, :]
        if USE_GK:
            if TRANSPOSE_STATE:
                if USE_EXP2:
                    b_dh1 *= exp2(b_gk_last1)[None, :]
                else:
                    b_dh1 *= exp(b_gk_last1)[None, :]
            else:
                if USE_EXP2:
                    b_dh1 *= exp2(b_gk_last1[:, None])
                else:
                    b_dh1 *= exp(b_gk_last1[:, None])
        if TRANSPOSE_STATE:
            b_dh1 += tl.trans(tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype)))
        else:
            b_dh1 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))
        if K > 64:
            p_q = tl.make_block_ptr(q, (K, T), (1, H * K), (64, i_t * BT), (64, BT), (0, 1))
            p_w = tl.make_block_ptr(w, (K, T), (1, HV * K), (64, i_t * BT), (64, BT), (0, 1))
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            if USE_G:
                b_dh2 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                if TRANSPOSE_STATE:
                    if USE_EXP2:
                        b_dh2 *= exp2(b_gk_last2)[None, :]
                    else:
                        b_dh2 *= exp(b_gk_last2)[None, :]
                else:
                    if USE_EXP2:
                        b_dh2 *= exp2(b_gk_last2[:, None])
                    else:
                        b_dh2 *= exp(b_gk_last2[:, None])
            if TRANSPOSE_STATE:
                b_dh2 += tl.trans(tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype)))
            else:
                b_dh2 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))
        if K > 128:
            p_q = tl.make_block_ptr(q, (K, T), (1, H * K), (128, i_t * BT), (64, BT), (0, 1))
            p_w = tl.make_block_ptr(w, (K, T), (1, HV * K), (128, i_t * BT), (64, BT), (0, 1))
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            if USE_G:
                b_dh3 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                if TRANSPOSE_STATE:
                    if USE_EXP2:
                        b_dh3 *= exp2(b_gk_last3)[None, :]
                    else:
                        b_dh3 *= exp(b_gk_last3)[None, :]
                else:
                    if USE_EXP2:
                        b_dh3 *= exp2(b_gk_last3[:, None])
                    else:
                        b_dh3 *= exp(b_gk_last3[:, None])
            if TRANSPOSE_STATE:
                b_dh3 += tl.trans(tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype)))
            else:
                b_dh3 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))
        if K > 192:
            p_q = tl.make_block_ptr(q, (K, T), (1, H * K), (192, i_t * BT), (64, BT), (0, 1))
            p_w = tl.make_block_ptr(w, (K, T), (1, HV * K), (192, i_t * BT), (64, BT), (0, 1))
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            if USE_G:
                b_dh4 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                if TRANSPOSE_STATE:
                    if USE_EXP2:
                        b_dh4 *= exp2(b_gk_last4)[None, :]
                    else:
                        b_dh4 *= exp(b_gk_last4)[None, :]
                else:
                    if USE_EXP2:
                        b_dh4 *= exp2(b_gk_last4[:, None])
                    else:
                        b_dh4 *= exp(b_gk_last4[:, None])
            if TRANSPOSE_STATE:
                b_dh4 += tl.trans(tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype)))
            else:
                b_dh4 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

    # ---- 6. dh0 (initial_state gradient) 저장 ----
    # 모든 청크 역전파 후 남은 b_dh가 dh0 (= d/d(initial_state)).
    # 외부에서 다음 chain (예: prev forward의 final_state)으로 전달됨.
    if USE_INITIAL_STATE:
        if TRANSPOSE_STATE:
            p_dh0 = tl.make_block_ptr(dh0, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
        else:
            p_dh0 = tl.make_block_ptr(dh0, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            if TRANSPOSE_STATE:
                p_dh1 = tl.make_block_ptr(dh0, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0))
            else:
                p_dh1 = tl.make_block_ptr(dh0, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh1, b_dh2.to(p_dh1.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            if TRANSPOSE_STATE:
                p_dh2 = tl.make_block_ptr(dh0, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0))
            else:
                p_dh2 = tl.make_block_ptr(dh0, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh2, b_dh3.to(p_dh2.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            if TRANSPOSE_STATE:
                p_dh3 = tl.make_block_ptr(dh0, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0))
            else:
                p_dh3 = tl.make_block_ptr(dh0, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh3, b_dh4.to(p_dh3.dtype.element_ty), boundary_check=(0, 1))


@dispatch("common")
def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,  # [B, L, H, K]    keys
    w: torch.Tensor,  # [B, L, HV, K]   WY weight
    u: torch.Tensor,  # [B, L, HV, V]   "new v" (= β·v - β·S_prev·k 등)
    g: torch.Tensor | None = None,  # [B, L, HV] or None    scalar gate
    gk: torch.Tensor | None = None,  # [B, L, HV, K] or None  per-K gate
    initial_state: torch.Tensor | None = None,  # [N, HV, K, V] fp32 or None
    output_final_state: bool = False,
    chunk_size: int = 64,  # BT (default 64)
    save_new_value: bool = True,  # v_new를 출력으로 저장할지
    cu_seqlens: torch.LongTensor | None = None,  # [N+1] varlen 경계
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    use_exp2: bool = False,  # gating exp base
    transpose_state_layout: bool = False,  # state [K,V] vs [V,K]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    # =========================================================================
    # Python wrapper: chunkwise state propagation kernel launch.
    #
    # 동작:
    #   1) shape 추출 + chunk 메타데이터 (N_CHUNKS, chunk_offsets) 계산
    #   2) 출력 텐서 h, v_new, final_state 할당
    #   3) Triton kernel launch (grid: NV × N*HV)
    #
    # Returns:
    #   h: [B, N_CHUNKS, HV, K, V]            각 청크 시작 state
    #   v_new: [B, L, HV, V] or None    chunk 내부 갱신 v
    #   final_state: [N, HV, K, V] fp32 or None
    # =========================================================================
    B, T, H, K, V, HV = *k.shape, u.shape[-1], u.shape[2]
    # k.shape = [B, T, H, K] → B, T, H, K. u.shape[-1] = V. u.shape[2] = HV.
    # T는 wrapper 시점의 시퀀스 길이 (varlen이면 packed 1차원 길이).
    BT = chunk_size

    # varlen 모드: 청크 인덱스 미리 계산 (각 청크 → (시퀀스_id, 청크_offset_within_seq))
    # Ex. cu_seqlens = [0, 150, 290] # 2 시퀀스 (길이 150, 140) packed
    # → chunk_indices = [(0,0), (0,1), (0,2), (1,0), (1,1), (1,2), (1,3)]
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    # N: the actual number of sequences in the batch with either equal or variable lengths
    # equal-length: N = B (배치 내 모든 시퀀스 같은 길이)
    # varlen: N = len(cu_seqlens) - 1 (실제 시퀀스 개수)
    if cu_seqlens is None:
        N, N_CHUNKS, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        # chunk_offsets: 각 시퀀스가 h 텐서 내에서 시작하는 chunk 인덱스
        # chunk_offsets: 시퀀스가 어떤 chunk index부터 시작하는지 나타내는 tensor
        # chunk_offsets = [0, 3, 6] # 시퀀스 0은 chunk 0~2, 시퀀스 1은 chunk 3~5
        N, N_CHUNKS, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    # =========================================================================
    # h tensor 역할 (DeltaNet 알고리즘 내 위치)
    # -------------------------------------------------------------------------
    # h[b, t] = 청크 t **시작 시점**의 recurrent state S_t.
    #
    #   S_0 → [chunk 0] → S_1 → [chunk 1] → S_2 → ... → S_NT (= final_state)
    #          │                  │                  │
    #          h[0]               h[1]               h[2]
    #
    # Chunkwise = 2단계 분해:
    #   • chunk 간 (RNN, 직렬):  S_{t+1} = update(S_t, k[t], v[t], β)
    #     → h가 boundary state 보관 책임.
    #   • chunk 내 (parallel):   WY 표현으로 행렬곱 병렬 처리 (w, u, A 사용)
    #     → GPU SM 활용.
    #
    # Output 계산 (chunk_fwd_o, 별도 파일)에서 사용:
    #   o[t] = q[t] · h[t]              ← chunk 시작 state contribution (chunk-inter)
    #        + intra_chunk_attn(q,k,v)  ← chunk 내부 토큰 contribution (chunk-intra)
    #   h[t] 없으면 chunk-inter 부분 못 계산 → output 불완전.
    #
    # 왜 NT개 boundary state 모두 저장? (단순 "다음 청크 넘길 것" 아님)
    #   - 만약 "다음 청크로 넘기기"만 목적이면 register 1개면 충분.
    #   - 실제 이유: output 계산 단계가 NT개 청크 **병렬** 처리:
    #       for t in parallel(NT):
    #           o[t] = q[t] · h[t] + intra_attn(...)[t]
    #     → 모든 t의 h[t]가 미리 있어야 병렬화 가능.
    #     → 직렬 RNN으로 하나씩 흘리면 chunk-inter parallel 불가.
    #   - h = chunk-inter 병렬화 활성화하는 **boundary cache** (단일 next-state 아님).
    #
    # 단계 분리:
    #   1) 이 파일 (state pass): 직렬 — chunk 따라 h[0] → h[1] → ... → h[NT-1] write.
    #   2) chunk_fwd_o (output): 병렬 — 각 청크 독립 read해서 o[t] 계산.
    #
    # final_state = h_final (NT번째 청크 끝). decode cache로 다음 forward의 initial_state 주입.
    #
    # Layout 두 종류:
    #   • [B, N_CHUNKS, HV, K, V] (default, K-major) — input feature 행 순
    #   • [B, N_CHUNKS, HV, V, K] (transpose)        — V-major access pattern 매칭
    #     (일부 downstream kernel이 V-major 선호할 때)
    #
    # 메모리 비용: B·NT·HV·K·V (bf16). 예: B=4, NT=32, HV=16, K=V=128 → 32MB.
    # backward 시 chunk_delta_rule은 h 저장 안 하고 A만 저장 → backward에서 h 재계산.
    # =========================================================================
    if transpose_state_layout:
        h = k.new_empty(B, N_CHUNKS, HV, V, K)
        final_state = k.new_zeros(N, HV, V, K, dtype=torch.float32) if output_final_state else None
    else:
        h = k.new_empty(B, N_CHUNKS, HV, K, V)
        final_state = k.new_zeros(N, HV, K, V, dtype=torch.float32) if output_final_state else None

    # v_new: kernel 내에서 v - w·h 계산 결과 (output 단계에서 재사용 → 메모리 vs 재계산 트레이드오프)
    v_new = torch.empty_like(u) if save_new_value else None

    # Grid: (V축 블록 수, sequence × v-head 조합 수)
    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), N * HV)

    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,
        v=u,  # kernel은 v 인자명 사용 — 실제로는 u (= "new v" 후보) 전달
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        USE_EXP2=use_exp2,
        TRANSPOSE_STATE=transpose_state_layout,
    )
    return h, v_new, final_state


def chunk_gated_delta_rule_bwd_dhu(
    q: torch.Tensor,  # [B, L, H, K]
    k: torch.Tensor,  # [B, L, H, K]
    w: torch.Tensor,  # [B, L, HV, K]
    do: torch.Tensor,  # [B, L, HV, V]   d/do
    dv: torch.Tensor,  # [B, L, HV, V]   chunk-local dv (외부 계산)
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    h0: torch.Tensor | None = None,  # [N, HV, K, V] fp32 or None
    dht: torch.Tensor | None = None,  # [N, HV, K, V] or None  d/d(final_state)
    scale: float | None = None,  # q scale (보통 1/√K)
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    use_exp2: bool = False,
    transpose_state_layout: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # =========================================================================
    # Python wrapper: backward state gradient propagation kernel launch.
    #
    # 입력 dv는 chunk-local 부분 (chunk 내부 attention 기여)만 들어옴.
    # kernel이 chunk 간 contribution (k · dh)을 누적하여 dv2에 출력.
    #
    # Returns:
    #   dh:  [B, N_CHUNKS, HV, K, V]    각 청크별 state gradient
    #   dh0: [N, HV, K, V] fp32 or None   d/d(initial_state)
    #   dv2: [B, L, HV, V]        gating 반영된 dv (chunk-inter + chunk-local)
    # =========================================================================
    B, T, H, K, V, HV = *q.shape, do.shape[-1], do.shape[2]
    # N: the actual number of sequences in the batch with either equal or variable lengths
    BT = 64
    assert K <= 256, "current kernel does not support head dimension being larger than 256."

    # chunk 메타데이터 (forward와 동일 패턴)
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    if cu_seqlens is None:
        N, N_CHUNKS, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, N_CHUNKS, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)

    # 출력 텐서 할당
    if transpose_state_layout:
        dh = q.new_empty(B, N_CHUNKS, HV, V, K)
    else:
        dh = q.new_empty(B, N_CHUNKS, HV, K, V)
    dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
    dv2 = torch.empty_like(dv)  # gating 반영된 dv

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), N * HV)

    chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64[grid](
        q=q,
        k=k,
        w=w,
        g=g,
        gk=gk,
        dht=dht,
        dh0=dh0,
        do=do,
        dh=dh,
        dv=dv,
        dv2=dv2,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        USE_EXP2=use_exp2,
        TRANSPOSE_STATE=transpose_state_layout,
    )
    return dh, dh0, dv2
