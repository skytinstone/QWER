# QWER 실험 현황 — `qwen3-4b_diag`

마지막 갱신: 11-09 23:57 KST. 논문 원고는 `main.tex`, 아직 결과가 없는 자리는 TBD 로 표시됨.

| 단계 | 상태 | 소요 | 완료 시각 |
|---|---|---|---|
| 환경 점검 (`env`) | ✅ 완료 | 0분 | 11-09 19:31 |
| GPTQ W3 재생성 (`ptq`) | ✅ 완료 | 9분 | 11-09 19:54 |
| BF16 vs GPTQ AIME25 (`evaluate`) | ✅ 완료 | 211분 | 11-09 23:57 |

## 환경 점검

**Hardware and software used for all experiments.**

| Component | Version / spec |
|---|---|
| GPU | NVIDIA L4 x1 |
| GPU memory | 23034 MiB |
| Driver | 580.82.07 |
| PyTorch | 2.14.0+cu130 |
| CUDA | 13.0 |
| vllm | 0.33.0 |
| transformers | 5.20.2 |
| gptqmodel | 7.6.0 |



## BF16 vs GPTQ AIME25

**BF16 against GPTQ W3.**

| Method | Benchmark | Acc. (%) | Mean tok. | P90 tok. | Trunc. (%) | Tokens / solved |
|---|---|---|---|---|---|---|
| bf16 | aime25 | 77.5 | 20652.6 | 32768 | 18.3 | 26648.5 |
| gptq | aime25 | 55.0 | 21300.3 | 32768 | 16.7 | 38727.9 |


