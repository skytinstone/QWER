# QWER 실험 현황 — `qwen3-4b_v2`

마지막 갱신: 11-10 21:03 KST. 논문 원고는 `main.tex`, 아직 결과가 없는 자리는 TBD 로 표시됨.

| 단계 | 상태 | 소요 | 완료 시각 |
|---|---|---|---|
| 환경 점검 (`env`) | ✅ 완료 | 0분 | 11-10 15:32 |
| QWER-BT(KL) 학습·평가 (`bt_kl`) | ✅ 완료 | 173분 | 11-10 19:08 |
| BT(균일) 학습·평가 (`bt_uniform`) | ⏳ 보류 | 0분 | - |
| QWER-CL(KL) 평가 (`cl_kl`) | ✅ 완료 | 114분 | 11-10 21:03 |
| 비교표 (`report`) | ✅ 완료 | 0분 | 11-10 21:03 |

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



## 비교표

**AIME 2025, 30 problems with four samples each. BF16 and GPTQ are reused from the diagnosis run.**

| Method | Benchmark | Acc. (%) | Mean tok. | Trunc. (%) | Tokens / solved |
|---|---|---|---|---|---|
| BF16 | aime25 | 77.5 | 20652.6 | 18.3 | 26648.5 |
| GPTQ W3 | aime25 | 55.0 | 21300.3 | 16.7 | 38727.9 |
| QWER-CL (KL) W3 | aime25 | 61.7 | 22458.6 | 20.8 | 36419.3 |
| QWER-BT (KL) W3 | aime25 | 38.3 | 25502.6 | 51.7 | 66528.5 |


**Paired bootstrap over problems.**

| Comparison | Benchmark | Acc. diff (pt) | 95% CI | Tokens diff | 95% CI  |
|---|---|---|---|---|---|
| QWER-CL (KL) W3 vs GPTQ W3 | aime25 | 6.7 | [-2.5, 16.7] | 1158.2 | [28, 2333] |
| QWER-BT (KL) W3 vs GPTQ W3 | aime25 | -16.7 | [-26.7, -7.5] | 4202.2 | [2886, 5537] |


