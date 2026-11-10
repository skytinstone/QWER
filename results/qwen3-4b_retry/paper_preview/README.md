# QWER 실험 현황 — `qwen3-4b_retry`

마지막 갱신: 11-10 13:37 KST. 논문 원고는 `main.tex`, 아직 결과가 없는 자리는 TBD 로 표시됨.

| 단계 | 상태 | 소요 | 완료 시각 |
|---|---|---|---|
| 환경 점검 (`env`) | ✅ 완료 | 0분 | 11-10 12:41 |
| GPTQ·변형 3개 양자화 (`ptq`) | ✅ 완료 | 46분 | 11-10 13:28 |
| 개발용 선택·시험용 판정 (`gate`) | ✅ 완료 | 9분 | 11-10 13:37 |

## 환경 점검

**Hardware and software used for all experiments.**

| Component | Version / spec |
|---|---|
| GPU | NVIDIA A100-SXM4-40GB x1 |
| GPU memory | 40960 MiB |
| Driver | 580.82.07 |
| PyTorch | 2.14.0+cu130 |
| CUDA | 13.0 |
| vllm | 0.33.0 |
| transformers | 5.20.2 |
| gptqmodel | 7.6.0 |



## 개발용 선택·시험용 판정

**Retry against GPTQ. The variant is selected on dev; pass/fail is decided on test.**

| Variant | Split | Traces | KL reduction (%) | KL CI low | BKL reduction (%) |
|---|---|---|---|---|---|
| cap | dev | fp | 6.64 | 2.87e-03 | 7.30 |
| cap | dev | q | 5.80 | 2.03e-03 | 4.16 |
| cap | test | fp | 4.94 | 1.69e-03 | 21.42 |
| cap | test | q | 5.98 | 2.32e-03 | 4.32 |
| kl | dev | fp | 7.95 | 3.54e-03 | -7.56 |
| kl | dev | q | 7.28 | 3.45e-03 | 11.46 |
| kl | test | fp | 6.70 | 2.77e-03 | 25.85 |
| kl | test | q | 7.31 | 3.17e-03 | 12.46 |
| uniform | dev | fp | 0.15 | -3.11e-03 | -21.30 |
| uniform | dev | q | 0.16 | -1.61e-03 | 6.85 |
| uniform | test | fp | -1.75 | -3.45e-03 | 8.83 |
| uniform | test | q | -2.78 | -4.37e-03 | -6.11 |


