# QWER 실험 현황 — `qwen3-4b_v2`

마지막 갱신: 11-10 19:08 KST. 논문 원고는 `main.tex`, 아직 결과가 없는 자리는 TBD 로 표시됨.

| 단계 | 상태 | 소요 | 완료 시각 |
|---|---|---|---|
| 환경 점검 (`env`) | ✅ 완료 | 0분 | 11-10 15:32 |
| QWER-BT(KL) 학습·평가 (`bt_kl`) | ✅ 완료 | 173분 | 11-10 19:08 |
| BT(균일) 학습·평가 (`bt_uniform`) | ⏳ 선행 단계 대기 | 0분 | - |
| QWER-CL(KL) 평가 (`cl_kl`) | ⏳ 중단됨(재개 대기) | 0분 | - |
| 비교표 (`report`) | ⏳ 대기 | 0분 | - |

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


