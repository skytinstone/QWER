# QWER 실험 현황 — `qwen3-4b_retry`

마지막 갱신: 11-10 13:28 KST. 논문 원고는 `main.tex`, 아직 결과가 없는 자리는 TBD 로 표시됨.

| 단계 | 상태 | 소요 | 완료 시각 |
|---|---|---|---|
| 환경 점검 (`env`) | ✅ 완료 | 0분 | 11-10 12:41 |
| GPTQ·변형 3개 양자화 (`ptq`) | ✅ 완료 | 46분 | 11-10 13:28 |
| 개발용 선택·시험용 판정 (`gate`) | ⏳ 대기 | 0분 | - |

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


