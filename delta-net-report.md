# DeltaNet Code Analysis Report — `flash-linear-attention`

작성일: 2026-04-27
대상 저장소: `/workspace/flash-linear-attention` (`fla` 패키지)
대상 모델/연산: DeltaNet ([Yang et al., 2024](https://arxiv.org/abs/2406.06484))

> 본 보고서는 이론(델타 룰, WY 표현, 청크 병렬화)을 이미 숙지한 독자(블로그 [delta-net](https://ball-blog.vercel.app/posts/ai/delta-net/) 저자)를 전제로, **fla 저장소 내부의 실제 구현 디테일**(레이어 모듈, 트라이튼 커널, 오토그라드 함수, 변수 길이 처리, 메모리 레이아웃, 수치 안정화, 모드 디스패치 등)을 코드 라인 단위로 분해한다.

---

## 0. 디렉토리 맵

| 경로 | 역할 |
|---|---|
| `fla/layers/delta_net.py` | `DeltaNet` `nn.Module` (proj, conv, β-gate, kernel dispatch, output norm) |
| `fla/models/delta_net/configuration_delta_net.py` | `DeltaNetConfig` (HF 호환 PretrainedConfig) |
| `fla/models/delta_net/modeling_delta_net.py` | `DeltaNetBlock`, `DeltaNetModel`, `DeltaNetForCausalLM` |
| `fla/ops/delta_rule/__init__.py` | 공개 API: `chunk_delta_rule`, `fused_chunk_delta_rule`(stub), `fused_recurrent_delta_rule` |
| `fla/ops/delta_rule/README.md` | 청크 형태 병렬화 수학 유도 (Appendix B 확장) |
| `fla/ops/delta_rule/naive.py` | PyTorch 레퍼런스 구현 3종 (recurrence / chunkwise / parallel) — 검증용 |
| `fla/ops/delta_rule/wy_fast.py` | WY 표현 forward + backward 트라이튼 커널 (`recompute_w_u_fwd_kernel`, `prepare_wy_repr_bwd_kernel`) |
| `fla/ops/delta_rule/chunk.py` | 청크 단위 forward/backward (`ChunkDeltaRuleFunction`, public `chunk_delta_rule`) |
| `fla/ops/delta_rule/fused_recurrent.py` | 토큰별 재귀 forward/backward (디코드/짧은 시퀀스용) |
| `fla/ops/delta_rule/fused_chunk.py` | **deprecated stub** (NotImplementedError) |
| `fla/ops/delta_rule/parallel.py` | 청크-병렬 reference 커널 (forward 전용, `__init__`에 미노출) |

공통 의존성:
- `fla/ops/common/chunk_delta_h.py` — 청크 간 상태(h) 누적 forward/backward 커널
- `fla/ops/common/chunk_o.py` — `chunk_fwd_o`, `chunk_bwd_dqkwg`, `chunk_bwd_dv_local`
- `fla/ops/common/chunk_scaled_dot_kkt.py` — `A := -tril(diag(β) K K^T, -1)` 계산
- `fla/ops/utils/solve_tril.py` — 블록 단위 forward substitution으로 `(I+A)^{-1}` 계산
- `fla/modules/l2norm.py` — `l2norm_fwd`, `l2norm_bwd` (커널 내장 L2 정규화)
- `fla/modules/conv/causal_conv1d.py` — `ShortConvolution` (causal short conv preprocessing)
- `fla/modules/{RMSNorm, FusedRMSNormGated}` — output normalization

---

## 1. 수학적 배경 요약 (구현 매핑용)

저자가 이미 숙지하고 있으므로 식만 기록한다. README의 표기를 따른다.

```
S_t = (I − β_t k_t k_t^T) S_{t−1} + β_t k_t v_t^T          (token recurrence)
P^r = ∏_{i=1}^r (I − β^i k^i k^{iT})                       (cumulative Householder)
P^r = I − K^T W,         H^r = K^T U                       (WY representation)
T   = (I + tril(diag(β) K K^T, −1))^{−1} diag(β)            ∈ R^{C×C}
W   = T K,    U = T V
S   = S^0 + K^T (U − W S^0)
O   = Q S^0 + (Q K^T ⊙ M) (U − W S^0)                       (chunk output)
```

여기서 청크 크기 `C = 64` (`chunk.py`에서 `prepare_chunk_indices(..., 64)`, `wy_fast.py`에서 `BT = 64`)이다.

---

## 2. Layer 모듈 — `fla/layers/delta_net.py`

### 2.1 클래스 시그니처와 구성 인자 (`__init__`, L77–168)

```python
def __init__(
    self,
    mode: str = 'chunk',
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
    qk_activation: str = 'silu',
    qk_norm: str = 'l2',
    norm_eps: float = 1e-5,
    **kwargs,
) -> DeltaNet:
```

| 인자 | 의미 |
|---|---|
| `mode` | 커널 디스패치. `chunk` / `fused_recurrent`만 허용. `fused_chunk`는 L124–125에서 `NotImplementedError`. |
| `d_model` | `hidden_size`의 별칭. L106–107에서 `d_model is not None`이면 덮어씀. |
| `expand_k`, `expand_v` | `key_dim = hidden_size·expand_k`, `value_dim = hidden_size·expand_v` (L118–119). |
| `num_heads` | 헤드 수. `head_k_dim = key_dim/H`, `head_v_dim = value_dim/H` (L120–121). 둘 다 정수 분할 보장(L127–128). |
| `use_beta` | β-gate 활성화. True면 `b_proj: Linear(hidden_size, num_heads, bias=False)` 추가(L135–136). |
| `use_gate` | 출력 게이트. True면 `g_proj: Linear(hidden_size, value_dim)`와 `FusedRMSNormGated` 사용(L162–164). |
| `use_short_conv` | causal short conv preprocessing (L137–156). False면 경고만 발생(L158–161). |
| `conv_size` | short conv kernel 크기. 기본 4. |
| `conv_bias` | conv bias 여부. 기본 False. |
| `allow_neg_eigval` | True면 β를 sigmoid 후 2배(`beta = beta * 2.`, L245–246) → 상태 행렬에 음의 고유값 허용 ([Grazzi et al. 2024](https://arxiv.org/abs/2411.12537)). |
| `qk_activation` | `silu` / `relu` / `elu` / `identity` (L103). SiLU는 `ShortConvolution`에 빌트인되어 있어 conv 내부에서 적용됨(L143, L149). |
| `qk_norm` | `l2` / `sum` (L104). **L2는 커널에 위임**(`use_qk_l2norm_in_kernel`), sum은 layer에서 적용(L236–238). |
| `norm_eps` | RMSNorm epsilon. 기본 `1e-5`. |

### 2.2 프로젝션 / conv / β-projection 레이아웃 (L130–168)

```python
self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)

if self.use_beta:
    self.b_proj = nn.Linear(hidden_size, self.num_heads, bias=False)

if use_short_conv:
    self.q_conv1d = ShortConvolution(hidden_size=self.key_dim, kernel_size=conv_size,
                                     bias=conv_bias,
                                     activation='silu' if qk_activation == 'silu' else None)
    self.k_conv1d = ShortConvolution(...)  # 동일 시그니처
    self.v_conv1d = ShortConvolution(hidden_size=self.value_dim, kernel_size=conv_size,
                                     bias=conv_bias, activation='silu')  # V는 무조건 SiLU

if use_gate:
    self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
    self.o_norm = FusedRMSNormGated(self.head_v_dim, eps=norm_eps)
else:
    self.o_norm = RMSNorm(self.head_v_dim, eps=norm_eps, dtype=torch.float32)

self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)
```

핵심 디테일:
- 모든 projection은 **bias=False**.
- β는 **per-head scalar**(per-token). 즉 `b_proj`의 출력 차원이 `num_heads`이며 sigmoid 후 shape `(B, T, H)`.
- short conv의 SiLU 활성화는 V는 항상 적용, Q/K는 `qk_activation == 'silu'`일 때만 conv 내부에서 적용. `relu`/`elu`는 conv 후 forward 본체에서 따로 적용(L228–234).
- output norm은 default `RMSNorm(self.head_v_dim, dtype=torch.float32)` — 헤드 차원 기준이며 fp32로 운용.

### 2.3 forward 흐름 (L170–292)

```python
batch_size, q_len, _ = hidden_states.shape
mode = 'fused_recurrent' if q_len <= 64 else self.mode    # L188
last_state = get_layer_cache(self, past_key_values)        # L190
cu_seqlens = kwargs.get('cu_seqlens')
if cu_seqlens is None and attention_mask is not None:
    indices, cu_seqlens, _ = get_unpad_data(attention_mask[:, -q_len:])
    hidden_states = index_first_axis(rearrange(hidden_states, "b s ... -> (b s) ..."), indices).unsqueeze(0)
```

단계별 동작:

1. **모드 자동 전환** (L188): `q_len <= 64`이면 `fused_recurrent`. 디코드(T=1)나 짧은 prefill 시 청크 오버헤드 제거.
2. **mask → cu_seqlens 변환** (L192–195): 2D 패딩 마스크가 있으면 `get_unpad_data`로 `(indices, cu_seqlens, max_seqlen)`을 추출하고 `hidden_states`를 packed 1D 시퀀스로 reshape (`B*T → 1×N` 형태). 이후 모든 커널은 `cu_seqlens` 모드로 동작.
3. **Q/K/V 산출** (L197–224): short conv 사용 시 `q_proj → q_conv1d`로 stateful conv를 거치고 `conv_state`를 받음. conv state는 캐시에 별도 저장. 비활성화 시 단순 linear + (optional) SiLU.
4. **head reshape & deferred activation** (L226–234): `(... (h d) → ... h d)` 후 `qk_activation`이 SiLU가 아니면 여기서 ReLU/ELU+1/identity 적용. `elu_p1(x) = F.elu(x, 1., False) + 1` (L28–29) — ELU의 비음수 변형.
5. **sum normalization** (L236–238): `qk_norm == 'sum'`이면 `x / x.sum(-1, keepdim=True)` (L32–33). L2는 여기서 안 함.
6. **β 계산** (L240–246):
   ```python
   beta = self.b_proj(hidden_states).sigmoid() if self.use_beta else torch.ones_like(q[..., 0])
   if self.allow_neg_eigval:
       beta = beta * 2.
   ```
7. **커널 디스패치** (L248–272):
   ```python
   recurrent_state = last_state['recurrent_state'] if last_state is not None else None
   if mode == 'fused_recurrent':
       o, recurrent_state = fused_recurrent_delta_rule(
           q=q, k=k, v=v, beta=beta,
           initial_state=recurrent_state, output_final_state=use_cache,
           cu_seqlens=cu_seqlens,
           use_qk_l2norm_in_kernel=(self.qk_norm == 'l2'),
       )
   elif mode == 'chunk':
       o, recurrent_state = chunk_delta_rule(...)  # 동일 시그니처
   ```
8. **캐시 업데이트** (L274–280): `update_layer_cache`로 `recurrent_state`(`[N, H, K, V]`)와 `conv_state`(3-tuple)를 `past_key_values`에 저장. `offset=q_len`은 cache에 토큰 수 누적용.
9. **출력 정규화 + 게이트 + projection** (L282–290):
   ```python
   if self.use_gate:
       g = rearrange(self.g_proj(hidden_states), '... (h d) -> ... h d', d=self.head_v_dim)
       o = self.o_norm(o, g)         # FusedRMSNormGated: RMSNorm + element-wise gate
   else:
       o = self.o_norm(o)            # 일반 RMSNorm (head 단위)
   o = rearrange(o, 'b t h d -> b t (h d)')
   o = self.o_proj(o)
   if attention_mask is not None:
       o = pad_input(o.squeeze(0), indices, batch_size, q_len)   # 패딩 복원
   ```
10. **반환**: `(o, None, past_key_values)` — 두 번째 슬롯은 attention scores용으로 항상 `None` (DeltaNet은 attention map을 반환하지 않음).

### 2.4 L2 정규화 위치

`use_qk_l2norm_in_kernel=True`일 때 layer 단계에서는 정규화하지 않고, 트라이튼 측 autograd 함수(`ChunkDeltaRuleFunction.forward` L160–164, `FusedRecurrentFunction.forward` L394–398)가 `l2norm_fwd(q)`, `l2norm_fwd(k)`로 처리한다. 출력 `q_rstd`, `k_rstd`는 backward에서 grad 보정용(`l2norm_bwd`)으로 ctx에 저장된다(L179, L411). 중간 텐서 추가 메모리/대역폭 절약 목적.

---

## 3. Model 계층 — `fla/models/delta_net/modeling_delta_net.py`

### 3.1 `DeltaNetBlock` (L40–117)

Pre-norm 트랜스포머 블록:

```python
self.attn_norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(config.hidden_size, eps=config.norm_eps)
if config.attn is not None and layer_idx in config.attn['layers']:
    self.attn = Attention(...)          # 하이브리드: 일부 레이어만 표준 attention
else:
    self.attn = DeltaNet(mode=config.attn_mode, ...)
self.mlp_norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(config.hidden_size, eps=config.norm_eps)
self.mlp = DeltaNetMLP(  # = GatedMLP
    hidden_size=config.hidden_size,
    hidden_ratio=config.hidden_ratio,
    intermediate_size=config.intermediate_size,
    hidden_act=config.hidden_act,
    fuse_swiglu=config.fuse_swiglu,
)
```

forward (L87–117):

```python
residual = hidden_states
hidden_states = self.attn_norm(hidden_states)
hidden_states, attentions, past_key_values = self.attn(...)

if self.config.fuse_norm:
    hidden_states, residual = self.mlp_norm(hidden_states, residual, True)  # fused: residual add + RMSNorm
else:
    hidden_states = residual + hidden_states
    residual = hidden_states
    hidden_states = self.mlp_norm(hidden_states)

hidden_states = self.mlp(hidden_states, **kwargs)
hidden_states = residual + hidden_states
```

특이점:
- `fuse_norm=True`일 때 `mlp_norm(x, residual, True)`이 단일 커널로 `residual_add + RMSNorm`을 처리하고 `(out, new_residual)`을 반환 — backward 메모리 절약.
- `attn`이 `DeltaNet`일 때 `attentions`는 항상 `None`.
- 위치 임베딩(절대/RoPE)은 DeltaNet 경로에는 **없음**. 하이브리드 `Attention` 경로만 RoPE 사용(`rope_theta`, L56).

### 3.2 `DeltaNetModel` (L175–260)

표준 HF 디코더 모델:
- `embeddings = nn.Embedding(vocab_size, hidden_size, padding_idx)`
- `layers = nn.ModuleList([DeltaNetBlock(config, i) for i in range(num_hidden_layers)])`
- 최종 `norm = RMSNorm(hidden_size, eps)`
- `output_attentions=True` 요청 시 경고 후 강제 False (L208–210) — 청크 커널은 attention map을 만들지 않음.
- `past_key_values`는 `Cache` 객체 (legacy tuple도 자동 변환, L226–227).

### 3.3 `DeltaNetForCausalLM` (L263–376)

- LM head: `nn.Linear(hidden_size, vocab_size, bias=False)`. `tie_word_embeddings`는 default False (config L44).
- loss 분기 (L346–364):
  - `fuse_linear_cross_entropy`: `FusedLinearCrossEntropyLoss(use_l2warp=...)` — hidden state와 lm_head weight를 직접 받아 logits materialization 회피.
  - `fuse_cross_entropy`: `FusedCrossEntropyLoss(inplace_backward=True)`.
  - 평소: `nn.CrossEntropyLoss`.
- shifted-target 처리: `labels = torch.cat((labels[..., 1:], full_like(labels[:, :1], ignore_index)), 1)` (L359) — causal LM 표준.
- `use_l2warp=True`면 logit norm regularization (`l2_warp(loss, logits)`, L364) 적용.

### 3.4 `_init_weights` (L131–172)

```python
if isinstance(module, (nn.Linear, nn.Conv1d)):
    nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)  # 0.02 default
    if module.bias is not None: nn.init.zeros_(module.bias)
elif isinstance(module, nn.Embedding):
    nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
elif hasattr(module, 'reset_parameters'):
    module.reset_parameters()

if prenorm_residual_strategy == 'rescale':
    p = module.o_proj.weight or module.down_proj.weight
    nn.init.kaiming_uniform_(p, a=math.sqrt(5))
    p /= math.sqrt(num_residuals_per_layer * self.config.num_hidden_layers)  # GPT-2 1/sqrt(2N) scaling
```

---

## 4. Configuration — `fla/models/delta_net/configuration_delta_net.py`

전체 인자 (L18–52):

```python
DeltaNetConfig(
    attn_mode: str = "chunk",
    hidden_size: int = 2048,
    expand_k: float = 1.0,
    expand_v: float = 1.0,
    use_gate: bool = False,
    use_short_conv: bool = True,
    allow_neg_eigval: bool = False,
    conv_size: int = 4,
    use_beta: bool = True,
    use_output_norm: bool = True,
    num_heads: int = 16,
    qk_norm: str = 'l2',
    qk_activation: str = 'silu',
    max_position_embeddings: int = 2048,
    hidden_ratio: int | None = 4,
    intermediate_size: int | None = None,
    hidden_act: str = "swish",
    num_hidden_layers: int = 24,
    norm_eps: float = 1e-6,
    attn: dict | None = None,
    use_cache: bool = True,
    pad_token_id, bos_token_id=1, eos_token_id=2,
    tie_word_embeddings: bool = False,
    initializer_range: float = 0.02,
    fuse_norm: bool = True,
    fuse_swiglu: bool = True,
    fuse_cross_entropy: bool = True,
    fuse_linear_cross_entropy: bool = False,
    use_l2warp: bool = False,
    vocab_size: int = 32000,
)
```

특이 사항:
- `attn` dict 검증 (L95–105): `layers`, `num_heads` 필수, `num_kv_heads`/`qkv_bias`/`window_size`/`rope_theta` 기본값 보충.
- `fuse_cross_entropy ∧ fuse_linear_cross_entropy`는 동시 True 불가 (L84–87).
- 기본 head_dim = `hidden_size·expand_k / num_heads = 2048/16 = 128`.

---

## 5. ops/delta_rule — Triton 커널 분석

### 5.1 `naive.py` — PyTorch 레퍼런스 3종 (L1–125)

세 함수 모두 **forward only** (정확성 검증/테스트용).

#### 5.1.1 `delta_rule_recurrence` (L12–37) — 토큰 단위 루프

```python
S = torch.zeros(b, h, d_k, d_v).to(v)
q = q * (d_k ** -0.5)
for i in range(l):
    _k, _q = k[:, :, i], q[:, :, i]
    _v = v[:, :, i].clone()
    beta_i = beta[:, :, i]
    _v = _v - (S.clone() * _k[..., None]).sum(-2)   # _v ← v_i - S^T k_i
    _v = _v * beta_i                                  # u_i = β(v_i - S^T k_i)
    S = S.clone() + _k.unsqueeze(-1) * _v.unsqueeze(-2)   # S += k u^T
    o[:, :, i] = torch.einsum('bhd,bhdm->bhm', _q, S)     # o = q^T S
```

→ `S_t = (I − β k k^T)S_{t-1} + β k v^T`를 토큰 단위로 그대로 풀어쓴 형태. backward는 없음.

#### 5.1.2 `delta_rule_chunkwise` (L40–70) — WY 청크 형태

```python
# (1) T = (I + tril(diag(β) K K^T, -1))^{-1} 의 명시적 계산 (forward sub.)
attn = -(k_beta @ k.transpose(-1, -2)).masked_fill(triu(diagonal=0), 0)     # -tril(β K K^T, -1)
for i in range(1, chunk_size):
    attn[..., i, :i] = attn[..., i, :i] + (attn[..., i, :, None] * attn[..., :, :i]).sum(-2)
attn = attn + torch.eye(chunk_size)                                          # T

u = attn @ v          # U = T V (단, v는 이미 v*β로 곱해졌음)
w = attn @ k_beta     # W = T (β K)

# (2) 청크 간 재귀
for i in range(0, l // chunk_size):
    attn = (q_i @ k_i.transpose(-1, -2)).masked_fill_(triu(diagonal=1), 0)   # Q K^T ⊙ M
    u_i = u[:, :, i] - w[:, :, i] @ S                                         # U − W S^0
    o[:, :, i] = q_i @ S + attn @ u_i                                         # O = Q S^0 + (Q K^T ⊙ M)(U − WS^0)
    S = S + k_i.transpose(-1, -2) @ u_i                                       # S = S^0 + K^T(U − WS^0)
```

이 함수가 트라이튼 `chunk_delta_rule`이 구현해야 하는 정답이다.

#### 5.1.3 `delta_rule_parallel` (L73–125)

청크 내(`BN=32`) WY로 처리한 뒤 청크 간을 `BM=128` 블록 단위로 **right-to-left 스캔** — `parallel.py` 트라이튼 커널의 PyTorch 쌍둥이.

### 5.2 `wy_fast.py` — WY 표현 트라이튼 커널

#### 5.2.1 `prepare_wy_repr_fwd` (L184–213)

3단계 파이프라인:

```python
A = chunk_scaled_dot_kkt_fwd(k=k, beta=beta, cu_seqlens=cu_seqlens,
                             chunk_size=64, output_dtype=torch.float32,
                             chunk_indices=chunk_indices)            # A := -tril(β K K^T, -1)
A = solve_tril(A=A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
               output_dtype=k.dtype)                                  # A := (I + A)^{-1}  via blockwise forward sub.
w, u = recompute_w_u_fwd(k, v, beta, A, cu_seqlens, chunk_indices)   # W = A·(βK), U = A·(βV)
return w, u, A
```

- `A`는 `[B, T, H, BT=64]`로 배치. 마지막 차원이 BT×BT 청크 행렬의 한 행을 담당하는 구조.
- `solve_tril`은 16×16 블록 단위 forward substitution → 32×32 / 64×64 합성 (별도 커널들). 명시적 행렬 역수 없음. 수치 안정 + 속도 둘 다 고려.

#### 5.2.2 `recompute_w_u_fwd_kernel` (L33–80)

```python
@triton.heuristics({'IS_VARLEN': lambda args: args['cu_seqlens'] is not None})
@triton.autotune(configs=[triton.Config({}, num_warps=nw, num_stages=ns)
                          for nw in [2,4,8] for ns in [2,3,4]],
                 key=['H','K','V','BT','BK','BV','IS_VARLEN'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['T'])
def recompute_w_u_fwd_kernel(k, v, beta, w, u, A, cu_seqlens, chunk_indices, T,
                             H, K, V, BT, BK, BV, IS_VARLEN):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h  = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t*2), tl.load(chunk_indices + i_t*2+1)
        bos, eos = tl.load(cu_seqlens + i_n), tl.load(cu_seqlens + i_n + 1)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T
    p_beta = tl.make_block_ptr(beta + bos*H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
    p_A    = tl.make_block_ptr(A + (bos*H + i_h)*BT, (T, BT), (H*BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    b_beta = tl.load(p_beta, boundary_check=(0,))
    b_A    = tl.load(p_A,    boundary_check=(0, 1))
    for i_v in range(tl.cdiv(V, BV)):
        b_v  = tl.load(p_v, boundary_check=(0, 1))
        b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
        b_u  = tl.dot(b_A.to(b_vb.dtype), b_vb, allow_tf32=False)
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), boundary_check=(0, 1))
    for i_k in range(tl.cdiv(K, BK)):
        b_k  = tl.load(p_k, boundary_check=(0, 1))
        b_kb = (b_k * b_beta[:, None]).to(b_k.dtype)
        b_w  = tl.dot(b_A.to(b_kb.dtype), b_kb, allow_tf32=False)
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), boundary_check=(0, 1))
```

핵심 디테일:
- 그리드 `(NT, B*H)` — 청크당 1 program × (batch×head) 한 쌍. 헤드 간 완전 독립.
- 메모리 레이아웃: `(T, K)` shape, strides `(H*K, 1)` — **interleaved heads** (`b t h d` 텐서를 head 차원과 batch가 섞인 형태로 펼침).
- `allow_tf32=False`: WY 행렬 곱은 IEEE 정밀도 필수 (역행렬 안정성).
- BT=64, BK/BV는 `recompute_w_u_fwd` (L225–228)에서 결정:
  ```python
  BT = 64
  CONST_TILING = 64 if check_shared_mem() else 32
  BK = min(max(triton.next_power_of_2(K), 16), CONST_TILING)
  BV = min(max(triton.next_power_of_2(V), 16), CONST_TILING)
  ```
- VARLEN: `chunk_indices`는 `[2*NT_total]` 정수 배열로 `(seq_idx, chunk_idx_within_seq)` 쌍 저장. `prepare_chunk_indices(cu_seqlens, BT)` (`fla/ops/utils/index.py`)로 사전 계산.

#### 5.2.3 `prepare_wy_repr_bwd_kernel` (L95–181)

upstream `dW`, `dU`로부터 `dK`, `dV`, `dβ`를 산출:

```python
b_dbeta = tl.zeros([BT], dtype=tl.float32)
b_dA    = tl.zeros([BT, BT], dtype=tl.float32)

# (a) V branch: U = A (β V)
for i_v in ...:
    b_v_beta = b_v * b_beta[:, None]
    b_du     = tl.load(p_du)
    b_dA    += tl.dot(b_du, tl.trans(b_v_beta), allow_tf32=False)         # dA += dU (βV)^T
    b_dv_beta = tl.dot(b_A, b_du, allow_tf32=False)                       # d(βV) = A^T dU
    b_dv      = b_dv_beta * b_beta[:, None]                               # dV = β · d(βV)
    b_dbeta  += tl.sum(b_dv_beta * b_v, 1)                                # dβ += sum_v d(βV)·V
    tl.store(p_dv, b_dv, ...)

# (b) K branch: W = A (β K)
for i_k in ...:
    b_k_beta  = b_k * b_beta[:, None]
    b_dw      = tl.load(p_dw)
    b_dA     += tl.dot(b_dw, tl.trans(b_k_beta), allow_tf32=False)
    b_dk_beta = tl.dot(b_A, b_dw, allow_tf32=False)
    b_dk      = b_dk_beta * b_beta[:, None]
    b_dbeta  += tl.sum(b_dk_beta * b_k, 1)
    tl.store(p_dk, b_dk, ...)

# (c) Backprop through (I+A_raw)^{-1}: A_new = -A^T dA A on strictly lower triangular
b_dA = tl.where(tl.arange(0,BT)[:,None] > tl.arange(0,BT)[None,:], b_dA, 0)   # strict lower
b_dA = tl.dot(b_dA.to(b_A.dtype), b_A)
b_dA = tl.dot(b_A, b_dA.to(b_A.dtype))
b_dA = tl.where(tl.arange(0,BT)[:,None] > tl.arange(0,BT)[None,:], -b_dA, 0).to(k.dtype.element_ty)

# (d) dA → dK, dβ (since A_raw = -tril(β K K^T, -1))
for i_k in ...:
    b_dk_beta = tl.dot(b_dA, b_k, allow_tf32=False)
    b_dbeta  += tl.sum(b_dk_beta * b_k, 1)
    b_dk     += tl.dot(tl.trans(b_dA), b_k_beta, allow_tf32=False)
    b_dk     += b_dk_beta * b_beta[:, None]
    tl.store(p_dk, b_dk, ...)
tl.store(p_dbeta, b_dbeta, ...)
```

수학적 핵심: `A_solved = (I + A_raw)^{-1}`이므로 `dA_raw = -A_solved^T · dA_solved · A_solved` (행렬 역의 미분 공식). 거기에 strict-lower-triangular masking이 두 번 들어가는 이유는 `A_raw` 자체가 strict lower이기 때문.

L116에 버그처럼 보이는 `i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)` 줄이 있는데 — 우변 튜플 길이가 좌변보다 길지만 Triton에서 좌변 unpack은 첫 두 개만 사용 (실제로는 `i_t = pid(0)`, `i_bh = pid(1)`). 그리드는 `(NT, B*H)`이므로 program_id(2)는 의미 없는 호출이고 사실상 무시된다. 다만 코드 가독성 측면에서 잠재적 정리 대상.

#### 5.2.4 별칭 (L302–306)

```python
fwd_prepare_wy_repr = prepare_wy_repr_fwd
bwd_prepare_wy_repr = prepare_wy_repr_bwd
fwd_recompute_w_u   = recompute_w_u_fwd
```

`parallel.py`가 사용하는 `fwd_prepare_T`는 동일 모듈의 다른 함수(같은 디렉토리에 정의되어 있을 것; `from fla.ops.delta_rule.wy_fast import fwd_prepare_T` L13). **단, 본 보고서가 본 `wy_fast.py` 페이로드에는 `fwd_prepare_T` 정의가 보이지 않으므로 — 이 함수는 commit 차이로 인한 미스매치이거나 다른 위치에 정의된 helper로 추정**(`parallel.py`에서만 호출되는 deprecated 경로).

### 5.3 `chunk.py` — Public chunk forward/backward

#### 5.3.1 `chunk_delta_rule_fwd` (L18–58) — 3단 파이프라인

```python
def chunk_delta_rule_fwd(q, k, v, beta, scale, initial_state, output_final_state,
                        cu_seqlens=None, chunk_indices=None):
    w, u, A = prepare_wy_repr_fwd(k=k, v=v, beta=beta, cu_seqlens=..., chunk_indices=...)
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=None, initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=..., chunk_indices=...,
    )
    o = chunk_fwd_o(q=q, k=k, v=v_new, h=h, g=None, scale=scale, ...)
    return o, A, final_state
```

세 단계:
1. **WY 준비** → `(W, U, A)` — `A`는 backward에서 재사용용으로 별도 보관(forward에 한 번만 계산).
2. **청크 간 상태 누적** `chunk_gated_delta_rule_fwd_h` (`fla/ops/common/chunk_delta_h.py`):
   - 입력: `K`, `W`, `U`, optional `g`(gated DeltaNet용; 여기서는 `None`), `initial_state`.
   - 출력: 청크별 시작 상태 `h ∈ R^{NT × dk × dv}`, `v_new = U − W S^{0}` (chunk별로 적용된 새 V), `final_state`.
   - `g=None`이면 게이트가 없는 순수 DeltaNet 경로 — 동일 커널을 `gated_deltanet`이 공유하기 때문에 인자가 남아 있음.
3. **출력 계산** `chunk_fwd_o` (`fla/ops/common/chunk_o.py`):
   - 입력: `Q`, `K`, `v_new` (= `U − W S^{0}`), `h` (각 청크 시작 상태), `scale`.
   - 출력 식: `O_chunk = Q h_chunk + (Q K^T ⊙ M) v_new`. 여기서 `M`은 strict-causal mask within chunk.
   - causal masking을 inline에서 처리(밤위 비교 `o_i[:,None] >= o_j[None,:]`).

#### 5.3.2 `chunk_delta_rule_bwd` (L61–139)

```python
def chunk_delta_rule_bwd(q, k, v, beta, A, scale, initial_state, do, dht, ...):
    w, u = recompute_w_u_fwd(k, v, beta, A, ...)                            # 재계산: A는 saved
    h, v_new, _ = chunk_gated_delta_rule_fwd_h(k=k, w=w, u=u, g=None, ...)   # 청크 시작 상태 복구
    dv = chunk_bwd_dv_local(q, k, do, g=None, scale=scale, ...)             # local dv
    dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu(
        q, k, w, g=None, h0=initial_state, dht=dht, do=do, dv=dv, scale=scale, ...)
    dq, dk, dw, _ = chunk_bwd_dqkwg(
        q, k, v=v_new, h=h, w=w, dv=dv, do=do, dh=dh, g=None, scale=scale, ...)
    dk2, dv, db = prepare_wy_repr_bwd(
        k=k, v=v, beta=beta, A=A, dw=dw, du=dv, ...)
    dk.add_(dk2)
    return dq, dk, dv, db, dh0
```

backward 5단계:
1. `w, u` 재계산 — saved `A`로부터.
2. `h, v_new` 재계산 — `dh` 누적 시 필요한 forward 활성화.
3. `dv_local` (chunk 내부 attention term 미분).
4. `dh, dh0, dv` — 청크 간 상태 미분 + 초기 상태 미분 + dv 갱신.
5. `dq, dk, dw` — Q/K/W에 대한 미분.
6. `dk2, dv, db` — WY 표현을 통한 K/V/β 미분 → `dk`에 누적.

`dk`가 두 경로(상태 미분 + WY 미분)에서 들어오므로 마지막에 `dk.add_(dk2)`. dV도 `chunk_bwd_dv_local` → `bwd_dhu` → `prepare_wy_repr_bwd` 순으로 in-place 갱신된다.

#### 5.3.3 `ChunkDeltaRuleFunction` autograd 함수 (L142–210)

```python
class ChunkDeltaRuleFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, q, k, v, beta, scale, initial_state, output_final_state,
                use_qk_l2norm_in_kernel=False, cu_seqlens=None, cu_seqlens_cpu=None):
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
        else:
            q_rstd = k_rstd = None
        chunk_indices = prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu) \
                        if cu_seqlens is not None else None
        o, A, final_state = chunk_delta_rule_fwd(q, k, v, beta, scale,
                                                 initial_state, output_final_state,
                                                 cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
        ctx.save_for_backward(q, q_rstd, k, k_rstd, v, beta, A,
                              initial_state, cu_seqlens, chunk_indices)
        ctx.scale = scale
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dht):
        q, q_rstd, k, k_rstd, v, beta, A, initial_state, cu_seqlens, chunk_indices = ctx.saved_tensors
        dq, dk, dv, db, dh0 = chunk_delta_rule_bwd(q, k, v, beta, A, ctx.scale,
                                                   initial_state, do, dht,
                                                   cu_seqlens, chunk_indices)
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), db.to(beta.dtype), \
               None, dh0, None, None, None, None
```

저장 텐서 핵심:
- `q, q_rstd, k, k_rstd`: L2 정규화된 Q/K (forward 결과)와 그 잔차표준편차. backward에서 `l2norm_bwd`로 grad를 사전 정규화 좌표계로 되돌릴 때 필요.
- `A`: WY 의 solved 형태 — 가장 비싼 중간값. backward에서 `prepare_wy_repr_bwd`와 `recompute_w_u_fwd` 모두에 재사용.
- `chunk_indices`: VARLEN의 청크 슬라이싱 인덱스. forward에서 한 번 계산 후 backward에서도 동일.

데코레이터:
- `@input_guard`: 비어있는 텐서·NaN·dtype 검증.
- `@autocast_custom_fwd`/`@autocast_custom_bwd`: torch.amp 호환을 위한 커스텀 캐스팅 처리.

#### 5.3.4 Public `chunk_delta_rule` (L213–321)

```python
@torch.compiler.disable
def chunk_delta_rule(q, k, v, beta, scale=None, initial_state=None,
                     output_final_state=False, use_qk_l2norm_in_kernel=False,
                     cu_seqlens=None, cu_seqlens_cpu=None, **kwargs):
    assert q.dtype == k.dtype == v.dtype
    assert q.dtype != torch.float32, "ChunkDeltaRuleFunction does not support float32. Please use bfloat16."
    assert len(beta.shape) == 3, "beta must be of shape (batch size, num of head, seq len)."
    if 'head_first' in kwargs:
        raise DeprecationWarning("head_first has been removed. Inputs must be in `[B, T, H, ...]` format.")
    if cu_seqlens is not None:
        if q.shape[0] != 1: raise ValueError(...)
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(...)
    scale = k.shape[-1] ** -0.5 if scale is None else scale
    o, final_state = ChunkDeltaRuleFunction.apply(q, k, v, beta, scale, initial_state,
                                                   output_final_state, use_qk_l2norm_in_kernel,
                                                   cu_seqlens, cu_seqlens_cpu)
    return o, final_state
```

특이점:
- `@torch.compiler.disable`: torch.compile 트레이싱 비활성. Triton 커널은 dynamo가 트레이스할 필요 없음.
- `q.dtype != torch.float32` 강제 — fp32는 `allow_tf32=False`와 결합 시 너무 느려지고, 청크 내부 누적은 어차피 fp32로 진행됨.
- `cu_seqlens`가 있으면 `B==1` 강제 (packed 시퀀스 규약, FlashAttention과 동일).
- `cu_seqlens_cpu`: CPU 사본을 미리 줘서 GPU↔CPU sync 회피 (autograd 흐름 중 host에서 길이를 읽어야 chunk 인덱스를 만들 때 사용).

### 5.4 `fused_recurrent.py` — 토큰별 재귀 커널

#### 5.4.1 forward 커널 (L22–100)

```python
@triton.heuristics({'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
                    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
                    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None})
@triton.jit(do_not_specialize=['T'])
def fused_recurrent_delta_rule_fwd_kernel(q, k, v, u, beta, o, h0, ht, cu_seqlens, scale,
                                           T, B, H, K, V, BK, BV,
                                           USE_INITIAL_STATE, STORE_FINAL_STATE,
                                           IS_BETA_HEADWISE, IS_VARLEN):
    i_v, i_k, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        all = T;  T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T;  all = B * T
    p_q = q + (bos*H + i_h)*K + i_k*BK + tl.arange(0, BK)
    p_k = k + ...
    p_v = v + (bos*H + i_h)*V + i_v*BV + tl.arange(0, BV)
    p_u = u + ...
    p_beta = beta + ((bos*H + i_h)*V + i_v*BV + tl.arange(0, BV)) if IS_BETA_HEADWISE else (bos*H + i_h)
    p_o = o + ((i_k*all + bos)*H + i_h)*V + i_v*BV + tl.arange(0, BV)
    mask_k = (i_k*BK + tl.arange(0, BK)) < K
    mask_v = (i_v*BV + tl.arange(0, BV)) < V
    mask_h = mask_k[None, :] & mask_v[:, None]

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for _ in range(0, T):
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32) * scale
        b_v_minus = tl.sum(b_h * b_k[None, :], axis=1)         # = (S k)_v
        b_v -= b_v_minus                                        # v − S k
        b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32) if IS_BETA_HEADWISE \
                 else tl.load(p_beta).to(tl.float32)
        tl.store(p_u, b_v.to(p_v.dtype.element_ty), mask=mask_v)  # save u = (v − Sk) for backward
        b_v *= b_beta                                            # β(v − Sk)
        b_h += b_k[None, :] * b_v[:, None]                       # S += k · (β(v − Sk))^T
        b_o = b_h * b_q[None, :];  b_o = tl.sum(b_o, axis=1)     # o = q^T S
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
        p_q += H*K; p_k += H*K; p_o += H*V; p_v += H*V; p_u += H*V
        p_beta += H * (V if IS_BETA_HEADWISE else 1)

    if STORE_FINAL_STATE:
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
```

분석:
- 그리드 `(NV, NK, N*H)` (L280) — V는 블록으로 나누고(`BV ≤ 8`, L268), K는 단일 블록 강제(`assert NK == 1`, L270), batch×head가 z축. 즉 한 program이 시간 축을 직렬로 처리.
- `b_h ∈ [BV, BK]` — 상태를 **레지스터에 상주** (BV=8, BK=`next_pow2(K)` 즉 K가 64면 BK=64 → 8×64=512 fp32 = 2KB/programmer). HBM 스필 없음.
- 재귀 식의 트라이튼 표현:
  ```
  b_v_minus = Σ_k S[v,k] * k[k]              # 1차원 벡터, shape [BV]
  b_v       = v − b_v_minus
  store(u   = b_v)                            # backward용 u = v − S k
  b_v       = β · b_v
  S        += k ⊗ b_v                         # rank-1 업데이트: shape [BV, BK]
  o         = (S · q) summed over BK          # shape [BV]
  ```
- 별도 출력 `u`(`fused_recurrent_delta_rule_fwd` L281의 `u = torch.empty_like(v)`) 저장 이유: backward에서 dV 산출에 `u`가 필요(v − Sk 재계산 회피).
- 출력 `o`는 `q.new_empty(NK, *v.shape)`로 NK 차원이 prepended되어 있고 `o.squeeze(0)`(L304)로 NK=1을 제거해 반환. 만약 NK>1이라면 NK 축 합산이 필요하지만 현재는 미지원.
- num_warps=1, num_stages=1 (L271–272) — 시간 축 직렬 의존 때문에 파이프라이닝 불가.
- `IS_BETA_HEADWISE`: β의 shape이 `(B, T, H, V)`(=v.ndim)인 경우 (= 헤드별 벡터 게이트). 현재 layer는 `(B, T, H)`만 사용하므로 항상 False.

#### 5.4.2 backward 커널 (L109–253) — 2-pass

**1패스 (L150–204): 시간 역순으로 dh, dk, dv, db 계산**

```python
b_dh = tl.zeros([BK, BV], dtype=tl.float32)
if USE_FINAL_STATE_GRADIENT:
    b_dh += dht (loaded)
for _ in range(T):              # t = T-1 .. 0
    b_q  = q_t * scale;  b_k = k_t;  b_v = v_t;  b_do = do_t;  b_beta = β_t
    b_dh += b_q[:, None] * b_do[None, :]                         # ∂L/∂S += q ⊗ do
    b_dk = tl.sum(b_dh * (b_v * b_beta)[None, :], axis=1)        # ∂L/∂k_t
    b_dv = tl.sum(b_dh * b_k[:, None], axis=0)                   # ∂L/∂(βv − βSk)
    b_db = (b_dv * b_v) if IS_BETA_HEADWISE else tl.sum(b_dv * b_v)   # ∂L/∂β
    b_dv = b_dv * b_beta                                          # ∂L/∂v
    store(dk, dv, dβ)
    b_dh -= b_k[:, None] * b_dv[None, :]                          # 청산: state grad에서 현재 토큰 제거
    pointers -= H*K (or H*V)
if USE_INITIAL_STATE:
    store(dh0, b_dh)
```

**2패스 (L208–253): 시간 정순으로 dq + dk 보정**

```python
b_h = (initial_state if any else 0)
for _ in range(T):
    b_dk = load(dk_t)
    b_dv = load(dv_t)
    b_dk -= tl.sum(b_dv[None, :] * b_h, axis=1)                   # dk -= dv · S^{t-1}
    store(dk_t, b_dk)                                             # dK 보정
    b_v *= β
    b_h += b_k[:, None] * b_v[None, :]                            # forward S 재계산
    b_dq = tl.sum(b_h * b_do[None, :], axis=1) * scale
    store(dq_t, b_dq)
```

이유: dK는 두 가지 경로로 들어온다 — (i) 현재 토큰의 `S k` 항 (1패스에서 계산), (ii) 미래 토큰들의 `S k_t = (Σ_{i≤t} k_i β_i (v_i − S^{i-1} k_i)) k_t` 항 중 `S^{t-1}` 미분 부분 (2패스에서 보정). dq는 `o = q^T S_t` → `dq = dl/do * S_t`이므로 **현재 시점의 forward S**가 필요해서 직접 정순 재구성.

`tl.debug_barrier()` (L206) — 1패스의 dk/dv 저장이 2패스 로딩 전에 visible 보장.

backward 출력 buffer (`fused_recurrent_delta_rule_bwd` L329–335):
```python
dq = q.new_empty(NV, *q.shape)
dk = q.new_empty(NV, *k.shape)
dv = q.new_empty(NK, *v.shape)
db = q.new_empty(NV, NK, B, T, H, V) if beta_vector else q.new_empty(NV, B, T, H)
```
NV/NK 축이 추가되는 이유는 V 블록별로 별도 grad를 누적한 뒤 host에서 `.sum(0)`으로 합치기 위함(L370–373) — race-free 누적.

#### 5.4.3 `FusedRecurrentFunction` (L378–435)

`ctx.save_for_backward(q, q_rstd, k, k_rstd, u, beta, initial_state)` (L411).
- 주의: V 대신 **u**(=`v − Sk`)를 저장 — backward 1패스에서 `b_v`를 그대로 dh에 사용하기 위함 (forward에서 이미 계산해 둠). 메모리는 동일하지만 backward 재계산 회피.
- 단점: `dv` 게산 시 forward의 raw V가 필요한 부분이 있다면 영향 — 현재 구현은 `b_v`(=u)만 쓰므로 OK.
- L2 정규화: forward에서 `l2norm_fwd(q)` 후 ctx에 저장한 q는 정규화된 q. backward에서 `l2norm_bwd(q, q_rstd, dq)`로 grad 변환 (L432–434).

#### 5.4.4 Public `fused_recurrent_delta_rule` (L438–537)

```python
@torch.compiler.disable
def fused_recurrent_delta_rule(q, k, v, beta=None, scale=None,
                                initial_state=None, output_final_state=False,
                                use_qk_l2norm_in_kernel=False, cu_seqlens=None):
    if cu_seqlens is not None:
        assert q.shape[0] == 1
        ...
    if scale is None: scale = k.shape[-1] ** -0.5
    if beta is None:  beta = torch.ones_like(q[..., 0])
    o, final_state = FusedRecurrentFunction.apply(q, k, v, beta, scale,
                                                   initial_state, output_final_state,
                                                   use_qk_l2norm_in_kernel, cu_seqlens)
    return o, final_state
```

`chunk_delta_rule`과 다르게 dtype 제한이 없으며(예제 L487–492에서는 default fp32 텐서로 호출), `beta=None`이면 자동 ones.

### 5.5 `parallel.py` — Reference 청크-병렬 forward (L1–342)

이 파일은 `__init__.py`에 노출되지 않으며(L8–16에서 export 안 됨) backward는 NotImplementedError(L301–302). 즉 reference 검증 / output_attentions 시각화 용도. 실제 학습/추론 경로 아님.

#### 5.5.1 `chunk_transform_qk_fwd_kernel` (L26–82) — 청크 내 WY 적용

```python
b_q = q * scale
b_k, b_v = load
b_T = load(A)                            # T = (I + tril(β KK^T,-1))^{-1} (이미 solve된 A)
m_t  = (i ≥ j)                            # causal incl. diag
b_qk = tril(Q K^T, diag) ⊙ M             # [BT, BT]
m_t  = (i > j)                            # strict causal
b_kk = tril(K K^T, strict)
b_k_beta = β · K
b_qkT = b_qk · T                         # [BT, BT]   (Q K^T ⊙ M) T
if OUTPUT_ATTENTIONS:
    A_local := b_qkT
b_kkT = b_kk · T                         # [BT, BT]   (K K^T ⊙ M) T
o      := b_qkT · V                      # 청크 내 출력
q_new  := b_q − b_qkT · k_β              # Q' = Q − (Q K^T ⊙ M) T β K  (청크 외부에 보낼 Q)
k_new  := K − b_kkT^T · k_β              # K' = K − T^T(K K^T ⊙ M)^T β K (청크 외부에 보낼 K)
```

여기서 `Q'`, `K'`는 **청크 안에서의 forward Householder 누적이 적용된 표현** — 즉 각 청크의 마지막 시점 기준 Q와 처음 시점 기준 K로, 청크 간 attention을 단순 dot으로 환원할 수 있도록 변환.

#### 5.5.2 `parallel_delta_rule_fwd_kernel` (L150–234) — right-to-left 청크 스캔

```python
b_q ← Q'[i_t]   # 변형된 Q를 SRAM에 상주
b_o ← o[i_t]    # 청크 내부 출력으로 초기화

# overlap 영역 (Q 청크와 K 청크가 같은 BT 안에서 겹치는 부분)
for offset in range((i_t+1)*BT − 2*BS,  i_t*BT − BS, −BS):
    b_k  = K' [offset : offset+BS]^T   # [BK, BS]
    b_v  = V  [offset : offset+BS]
    b_β  = β  [offset : offset+BS]
    m_s  = (arange(BT) ≥ offset − i_t*BT + BS)
    b_s  = b_q · b_k                   # [BT, BS]
    b_s  = where(m_s, b_s, 0)          # causal mask
    b_o += b_s · b_v
    b_k2 = (K[offset:offset+BS] · β)
    b_q -= b_s · b_k2                  # Q를 갱신: Q ← Q − (QK^T) (β K)

# 비overlap 영역 (Q 뒤쪽 + K 앞쪽)
for offset in range(i_t*BT − BS, −BS, −BS):
    동일 로직 (마스크 불필요)

store(o_new[i_t], b_o)
```

주요 디테일:
- **right-to-left** 스캔: causal 제약이 `j ≤ i`이므로, 가장 가까운 K부터 처리하고 점차 과거로. Q는 SRAM에 상주하면서 매 KV 블록마다 in-place로 갱신(`b_q -= b_s · b_k2`). 이는 `Q^{(j)} = Q^{(j+1)} (I − β k_j k_j^T)` 의 점진적 적용에 해당 — DeltaNet의 forward Householder cumulative product를 RTL 스캔으로 풀어쓴 것.
- BT=128, BS=32, `BT % BS == 0`. 즉 청크가 4개 BS-블록.
- `K ≤ 128` 제약 (L244, **note: 주석은 "sequence length"라고 적혀있지만 코드는 head dim 검사 — 주석 오류**).
- 헤드 차원 layout: `q + i_bh * T*K`로 `[B*H, T, K]` 평탄화. `chunk.py`(`[B,T,H,K]`)와 다른 레이아웃이며 — 현 production 경로(`__init__.py`에 미노출)와 호환되지 않는 reference 코드 표시.

#### 5.5.3 `naive_delta_rule_parallel` (L344–395)

`naive.py`의 동명 함수와 동일한 PyTorch 레퍼런스 (검증용). 알고리즘 구조 동일.

### 5.6 `fused_chunk.py` (L1–11)

```python
def fused_chunk_delta_rule(**kwargs):
    raise NotImplementedError("fused_chunk_delta_rule is deprecated. Please use chunk_delta_rule instead.")
```

stub. layer는 `mode='fused_chunk'`를 만나면 `__init__`에서 즉시 `NotImplementedError` (L124–125, `delta_net.py`).

---

## 6. 모드 디스패치 / 변수 길이 / 캐시 흐름

### 6.1 디스패치 결정 트리

```
forward(hidden_states, attention_mask, past_key_values, use_cache, **kwargs):
    # delta_net.py L188
    mode = 'fused_recurrent' if hidden_states.shape[1] <= 64 else self.mode

    # cu_seqlens 자동 산출 (L192–195)
    if cu_seqlens is None and attention_mask is not None:
        indices, cu_seqlens, _ = get_unpad_data(attention_mask[:, -q_len:])
        hidden_states = unpack(hidden_states, indices)             # B*T → 1×N

    # 커널 호출
    if mode == 'fused_recurrent': fused_recurrent_delta_rule(...)
    elif mode == 'chunk':         chunk_delta_rule(...)
```

| 시나리오 | 선택되는 커널 |
|---|---|
| `q_len ≤ 64` (예: 디코드 토큰 1개, prefill 짧음) | `fused_recurrent_delta_rule` |
| `q_len > 64` 학습/긴 prefill | `chunk_delta_rule` |
| `mode='fused_chunk'`(legacy) | `__init__` 에서 거부 |
| 패딩 마스크만 제공 | 자동으로 `cu_seqlens`로 변환 후 packed 처리 |

### 6.2 cu_seqlens 흐름

1. `DeltaNet.forward`에서 패킹/언패킹.
2. `chunk_delta_rule` → `ChunkDeltaRuleFunction.forward` → `prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu)` 호출 (chunk.py L166–167).
3. `chunk_indices ∈ Z^{2·NT_total}`은 `(seq_idx, chunk_idx_within_seq)` 쌍을 BT 청크별로 저장.
4. 각 트라이튼 커널이 `IS_VARLEN`이면 (`@triton.heuristics`) 시작점에서:
   ```python
   i_n, i_t = tl.load(chunk_indices + i_t*2), tl.load(chunk_indices + i_t*2 + 1)
   bos, eos = tl.load(cu_seqlens + i_n), tl.load(cu_seqlens + i_n + 1)
   T = eos - bos
   ```
   로 시퀀스 경계 안의 청크 좌표를 복원 (예: `wy_fast.py` L53–56, `chunk_delta_rule_fwd`에서 호출되는 모든 자식 커널).
5. `fused_recurrent`는 `cu_seqlens`를 직접 사용 (chunk_indices 불필요): `bos = cu_seqlens[i_n]; eos = cu_seqlens[i_n+1]; T = eos − bos`. 시퀀스마다 한 program이 처음부터 끝까지 직렬 처리.

### 6.3 캐시 (`Cache`) 구조

`fla.models.utils.Cache` (HF 호환):
- `layer_cache[layer_idx] = {'recurrent_state': S ∈ R^{N×H×K×V}, 'conv_state': (cs_q, cs_k, cs_v), 'offset': int}`.
- `recurrent_state`는 fp32 (`fused_recurrent_delta_rule_fwd` L276 `dtype=torch.float32`로 할당).
- conv_state는 `ShortConvolution`이 internally 관리하는 `[B, H, conv_size-1]` 길이의 left-pad buffer.
- `update_layer_cache(self, past_key_values, recurrent_state=..., conv_state=..., offset=q_len)` (delta_net.py L274–280)에서 매 forward 마다 갱신.

---

## 7. 핵심 구현 디테일 정리

### 7.1 수치 안정화

| 위치 | 트릭 |
|---|---|
| `recompute_w_u_fwd_kernel` (L70, 78) | `tl.dot(..., allow_tf32=False)` — WY 곱은 IEEE 정밀도 |
| `prepare_wy_repr_bwd_kernel` (L141, 142, 155, 156, 174, 176) | 동일 (`allow_tf32=False`) |
| `solve_tril` (별도 모듈) | 명시적 inverse 대신 16×16 forward substitution + 32/64 합성 |
| `chunk_delta_rule` Public | `q.dtype != float32` 강제 (bf16) — 청크 내 누적은 fp32 |
| `fused_recurrent_delta_rule_fwd_kernel` (L75–77) | load 시 `.to(tl.float32)`, store 시 `.to(p_*.dtype.element_ty)` |
| `fused_recurrent_delta_rule_fwd` (L276) | `final_state` 항상 fp32로 할당 |
| `RMSNorm` (delta_net.py L166) | `dtype=torch.float32` — head 차원 정규화는 fp32 |
| `q_rstd, k_rstd` 저장 | `l2norm_bwd`에서 backward grad를 정확히 변환 |

### 7.2 메모리 레이아웃

- **레이어 입력/출력**: `(B, T, H, D)` (`[batch, seq, head, dim]`). `head_first` 인자는 deprecated (chunk.py L293–296).
- **트라이튼 내부**: `bos*H + i_h` 오프셋으로 head-batch interleaved 평탄화. 즉 `index = (batch_offset_in_seqs * H + head) * dim + dim_offset`.
- **상태 텐서 `[N, H, K, V]`**: `N = B`(packed가 아님) 또는 `len(cu_seqlens)-1`(packed).
- **`A` 텐서**: `[B, T, H, BT]` — 한 토큰당 BT 길이 row. `BT = 64`. solve_tril 결과를 그대로 보존.
- **`o` 출력 임시 버퍼**: `fused_recurrent`에서 `(NK, B, T, H, V)`로 들어가고 squeeze 후 `(B, T, H, V)`. backward의 `dq, dk, dv`는 NV/NK 축 prepend 후 host `.sum(0)`.

### 7.3 Autotune 정책

| 커널 | num_warps | num_stages | key |
|---|---|---|---|
| `recompute_w_u_fwd_kernel` | `[2,4,8]` | `[2,3,4]` | `H,K,V,BT,BK,BV,IS_VARLEN` |
| `prepare_wy_repr_bwd_kernel` | `[2,4]` (Hopper) / `[2,4,8]` | `[2,3,4]` | 동일 |
| `chunk_transform_qk_fwd_kernel` (parallel) | `[1,2,4]` | default | `BT, K, V` |
| `parallel_delta_rule_fwd_kernel` | 4 (fixed) | `3 if K≤64 else 2` | — (no autotune) |
| `fused_recurrent_*_kernel` | 1 (fwd) / 2 (bwd) | 1 | — (no autotune) |

`fused_recurrent`이 autotune을 안 하는 이유: 시간 직렬 의존 때문에 파이프라이닝이 본질적으로 불가능, 블록도 최소이므로 튜닝 여지가 없음.

### 7.4 헤드 단위 독립성

모든 트라이튼 커널의 그리드는 head 축을 z(또는 x*H)로 분리한다. 따라서 한 head의 forward/backward는 다른 head와 완전 독립 — 헤드 간 통신이 없으므로 multi-head 확장 비용이 선형이고 메모리 동기화 부담이 없다.

### 7.5 backward의 forward 재계산 전략

`chunk_delta_rule_bwd`에서 `w, u`와 `h, v_new`를 saved 안 하고 재계산하는 이유:
- `h`(전 청크 상태): `[B, NT, H, K, V]` — 큰 텐서. 메모리 절약을 위해 backward에서 `chunk_gated_delta_rule_fwd_h`를 다시 호출.
- `w, u`: `recompute_w_u_fwd`로 saved `A`를 이용해 두 번째 호출. solve_tril은 다시 안 함 (이미 solved A를 ctx에 저장).
- `v_new`: `h`와 함께 산출됨.

저장은 `q, q_rstd, k, k_rstd, v, beta, A, initial_state, cu_seqlens, chunk_indices` (10개). 이 중 진짜 큰 건 `q, k, v`(원본 입력) + `A`(solved WY).

### 7.6 ShortConvolution과의 인터랙션

`ShortConvolution(activation='silu')`은 conv 결과에 SiLU를 빌트인하므로 `q_proj → q_conv1d`만 호출하면 SiLU까지 한 번에 처리. conv kernel size 4면 receptive field는 4-token. cache는 `(B, conv_size-1, key_dim)` 길이의 left-pad buffer로, 매 forward 끝에 `[-(conv_size-1):]`로 갱신.

추론 디코드(`q_len=1`)에서 conv는 cache의 마지막 3 토큰 + 현재 1 토큰 = 4-token window를 봐서 정확한 causal 출력을 만듦.

### 7.7 `b_proj`의 가중치 형태

```python
self.b_proj = nn.Linear(hidden_size, self.num_heads, bias=False)  # delta_net.py L136
beta = self.b_proj(hidden_states).sigmoid()                       # (B, T, H)
```

- `bias=False` ⇒ β의 sigmoid 입력이 0 근처(초기값)이면 β ≈ 0.5. `allow_neg_eigval=True`면 β ≈ 1.0 (×2).
- 헤드별 1차원이므로 head-wise scalar gate (NOT head-wise vector). 트라이튼 커널 측 `IS_BETA_HEADWISE=False` 분기로 처리.
- 만약 향후 per-V-channel β가 필요하면 `b_proj`를 `Linear(hidden_size, value_dim)`로 바꾸고 layer에서 reshape, 커널에 `IS_BETA_HEADWISE=True`로 넘기면 됨 — 커널 자체는 이미 양 케이스 분기를 갖고 있음 (fused_recurrent L59–62, L80–83).

### 7.8 `o.to(q.dtype)` 캐스팅

`ChunkDeltaRuleFunction.forward` 마지막 줄(L182): `return o.to(q.dtype), final_state`. 이유는 `chunk_fwd_o`가 어떤 정밀도로 반환하든 layer는 `q.dtype`(보통 bf16)을 기대하기 때문. `final_state`는 fp32 그대로 (캐시에 저장됨).

`fused_recurrent_delta_rule_fwd`도 동일 (`o = o.squeeze(0)` 후 dtype 그대로 반환, but FusedRecurrentFunction는 캐스팅 안 함 — `o`가 이미 `q.new_empty`로 q.dtype).

### 7.9 `head_first` 제거

이전 버전 fla는 `[B, H, T, D]` (head_first) 레이아웃을 지원했으나, 현 버전은 `[B, T, H, D]`만 받음. `head_first=...`를 kwargs로 넘기면 `chunk_delta_rule`(L293–296)과 `parallel_delta_rule`(L336–339)에서 `DeprecationWarning` raise.

---

## 8. 비교 표 — 4가지 변종

| 항목 | `chunk_delta_rule` | `fused_recurrent_delta_rule` | `parallel_delta_rule` (private) | `fused_chunk_delta_rule` |
|---|---|---|---|---|
| 시간 복잡도 | O(T·BT) for state + O(T·BT·V) for output | O(T·K·V) sequential | O(T²/BT + T·BT²) | — |
| 학습/추론 | 학습 권장 | 디코드/T≤64 | reference only | — |
| backward | ✅ | ✅ | ❌ NotImplementedError | — |
| `__init__` 노출 | ✅ | ✅ | ❌ | ✅ (stub) |
| 입력 dtype | bf16 only | any (default fp32 OK) | any | — |
| BT (chunk) | 64 | n/a | 128 (BT) / 32 (BS) | — |
| autotune | yes (warps×stages) | no | partial | — |
| varlen `cu_seqlens` | ✅ | ✅ | ❌ (head-flat layout만) | — |
| L2 norm in kernel | ✅ | ✅ | ❌ | — |
| layer 자동 선택 | `q_len > 64` | `q_len ≤ 64` | 호출 안 됨 | 거부 |

---

## 9. 식과 코드의 매핑 표

| 수식 | 코드 위치 |
|---|---|
| `S_t = (I − β k k^T) S_{t-1} + β k v^T` | `naive.py` L27–35; `fused_recurrent.py` L74–96 |
| `T = (I + tril(βKK^T,-1))^{-1} diag(β)` | `chunk_scaled_dot_kkt.py` (`A := -tril(...)`)→`solve_tril` (`A := (I+A)^{-1}`) |
| `W = T K`, `U = T V` (β 흡수) | `wy_fast.py:recompute_w_u_fwd_kernel` L65–79 |
| `S = S^0 + K^T (U − W S^0)` | `chunk_gated_delta_rule_fwd_h` (별도 모듈) |
| `O = Q S^0 + (Q K^T ⊙ M)(U − W S^0)` | `chunk_fwd_o` (별도 모듈), inline causal mask |
| `dA_raw = -A^T dA_solved A` | `wy_fast.py` L162–165 |
| `(I − β_t k_t k_t^T) S_{t-1}` 의 RTL forward Householder | `parallel.py:parallel_delta_rule_fwd_kernel` L184–227 |

---

## 10. 잠재적 정리/주의 포인트

1. **`prepare_wy_repr_bwd_kernel` L116**: `i_t, i_bh = pid(0), pid(1), pid(2)` — 우변 길이 불일치, program_id(2)가 의미 없음. 그리드는 `(NT, B*H)`이므로 안전하나, 가독성/정적 검사 측면에서 `i_t, i_bh = tl.program_id(0), tl.program_id(1)`로 정리 가능.
2. **`parallel.py` L244 주석**: "The maximum supported sequence length is 128"이지만 실제 검사는 `q.shape[-1] <= 128` (head dim). 주석 오류.
3. **`fused_chunk_delta_rule`**: deprecated stub만 남아있고 layer init에서도 `NotImplementedError`. `__init__.py`의 `__all__`에서 제거 검토 가능 (현 v버전은 backward compat 차원으로 유지 추정).
4. **`use_output_norm` config 인자**: `DeltaNetConfig`에 존재하지만 (L29, L62) `DeltaNet.__init__`은 `use_output_norm`을 받지 않으며 (L77–96 시그니처 참조) `kwargs`로 흡수되어 사실상 무시됨. layer가 항상 output norm을 적용하므로 의도와 일치하나, config 노브로 노출되는 것은 misleading — 추후 설계 정리 또는 옵션 활성화 검토 필요.
5. **`fused_recurrent` 의 `o`가 `(NK, B, T, H, V)`로 할당된 뒤 `o.squeeze(0)`** (L274, L304): NK는 항상 1로 강제되므로 사실상 무의미한 prepend. 향후 K 분할 지원 확장 가능성을 위한 설계 잔재.
6. **`b_proj.bias=False`**: β 초기 평균이 0.5(또는 ×2 시 1.0). 학습 초기 상태에서 적당한 망각률을 만들지만, `bias=True`로 두고 `bias` 초기값을 음수로 두면 상태 누적 우선 행동 가능 — 실험적 변경 여지.

---

## 11. 종합

- DeltaNet의 fla 구현은 **수학(WY 청크 표현)과 GPU 친화 커널 설계**를 한 줄씩 매핑할 수 있을 정도로 정직하다. README의 식이 그대로 `prepare_wy_repr_fwd → chunk_gated_delta_rule_fwd_h → chunk_fwd_o`로 환원된다.
- 공개 진입점 `chunk_delta_rule`(학습), `fused_recurrent_delta_rule`(디코드)이 production 경로이고, `parallel.py`는 reference, `fused_chunk.py`는 deprecated.
- 핵심 최적화 포인트:
  1. **WY 명시적 행렬 역수 회피** (solve_tril로 forward sub).
  2. **A 보존 → backward 재사용** (re-solve 없음).
  3. **L2 norm 커널 내장** (메모리 절약).
  4. **레지스터 상주 상태**(fused_recurrent), **`A` 청크 캐시**(chunk).
  5. **VARLEN packed sequence** 지원 (FlashAttention 호환 `cu_seqlens` 인터페이스).
  6. **bf16 입출력 + fp32 누적** + `allow_tf32=False`로 WY 정확도 보장.
- 모델 구조는 표준 pre-norm Transformer (RoPE 없음, 짧은 conv preprocessing, 옵션 게이트, RMSNorm 출력) + DeltaNet attn 또는 하이브리드 표준 Attn 선택.
- β-게이트는 head-scalar 기본, `allow_neg_eigval`로 ×2 확장. backward 단계에서 V/K 두 분기 모두에서 dβ를 누적.

추가로 깊이 보고 싶은 부분(예: `chunk_gated_delta_rule_fwd_h`의 청크 간 상태 전파 커널, `chunk_fwd_o`의 causal masking 트릭, `solve_tril`의 16×16 → 64×64 합성)은 본 보고서에서 인터페이스만 다뤘으니 후속 보고서로 분리해 추적하는 것이 적절하다.
