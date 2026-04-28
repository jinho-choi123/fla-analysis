# FLA Analysis — DeltaNet Study Fork

이 저장소는 [`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) 의 분석용 포크입니다.
**FLA 라이브러리 실행/사용보다는 DeltaNet 내부 동작과 커널 구현을 학습·분석**하는 데 초점을 맞춥니다.

---

## 분석 노트

### 📄 종합 리포트
- [delta-net-report.md](./delta-net-report.md) — DeltaNet 아키텍처, WY 표현, 청크 알고리즘, 재귀/청크/병렬 커널 비교 정리

### 🧩 주석 추가된 소스 파일
원본 코드에 한국어 상세 주석을 추가한 파일들:

| 파일 | 역할 |
|------|------|
| [fla/layers/delta_net.py](./fla/layers/delta_net.py) | DeltaNet Layer — Q/K/V projection, ShortConv, packed sequence 처리, forward 파이프라인 |
| [fla/ops/delta_rule/chunk.py](./fla/ops/delta_rule/chunk.py) | 청크 단위 forward/backward — WY prep → state recurrence → output, autograd 함수 포함 |
| [fla/ops/delta_rule/fused_recurrent.py](./fla/ops/delta_rule/fused_recurrent.py) | 토큰 단위 fused recurrent Triton 커널 — 짧은 시퀀스/디코딩용 |
| [fla/ops/common/chunk_delta_h.py](./fla/ops/common/chunk_delta_h.py) | 청크 간 hidden state 전파 Triton 커널 — WY 압축 update, gated 변형(g/gk) 포함, SPMD grid 분할 설명 |

차원 표기는 학습 편의를 위해 `[B, L, H, D]` 표기법으로 통일했습니다 (B=batch, L=sequence length, H=heads, D=per-head dim).

### 🔍 추가 참고 코드 (주석 미추가)
| 파일 | 내용 |
|------|------|
| [fla/ops/delta_rule/naive.py](./fla/ops/delta_rule/naive.py) | 레퍼런스 구현 3종 (재귀/청크/순수 PyTorch) |
| [fla/ops/delta_rule/wy_fast.py](./fla/ops/delta_rule/wy_fast.py) | WY 표현 forward/backward Triton 커널 |
| [fla/ops/delta_rule/parallel.py](./fla/ops/delta_rule/parallel.py) | 실험적 병렬 forward (backward 없음, export 안됨) |
| [fla/ops/delta_rule/fused_chunk.py](./fla/ops/delta_rule/fused_chunk.py) | Deprecated 스텁 |

---

## 원본 라이브러리

전체 모델 카탈로그, 설치, 사용법, 벤치마크는 원본 저장소를 참조하세요:
👉 https://github.com/fla-org/flash-linear-attention

## License

MIT — 원본 프로젝트와 동일.
