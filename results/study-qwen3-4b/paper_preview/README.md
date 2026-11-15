# QWER 실험 현황 — `study-qwen3-4b`

마지막 갱신: 11-16 00:50 KST. 논문 원고는 `main.tex`, 아직 결과가 없는 자리는 TBD 로 표시됨.

| 단계 | 상태 | 소요 | 완료 시각 |
|---|---|---|---|
| 환경 점검 (`env`) | ✅ 완료 | 0분 | 11-14 22:20 |
| calibration 창 (`calib`) | ✅ 완료 | 1분 | 11-14 22:22 |
| 셀 bf16 (`c_bf16`) | ✅ 완료 | 338분 | 11-15 04:30 |
| 셀 gptq_w3 (`c_gptq_w3`) | ✅ 완료 | 247분 | 11-15 08:38 |
| 셀 cl_kl_w3 (`c_cl_kl_w3`) | ✅ 완료 | 288분 | 11-15 13:26 |
| 셀 cl_uniform_w3 (`c_cl_uniform_w3`) | ✅ 완료 | 256분 | 11-15 17:43 |
| 셀 gptq_w3_penalty (`c_gptq_w3_penalty`) | ✅ 완료 | 212분 | 11-15 21:15 |
| 셀 gptq_w4 (`c_gptq_w4`) | ⏳ 중단됨(재개 대기) | 215분 | - |
| 셀 awq_w3 (`c_awq_w3`) | ⏳ 대기 | 0분 | - |
| 셀 gptq_w3_generic (`c_gptq_w3_generic`) | ⏳ 대기 | 0분 | - |
| 셀 awq_w4 (`c_awq_w4`) | ⏳ 대기 | 0분 | - |
| 셀 rtn_w3 (`c_rtn_w3`) | ⏳ 대기 | 0분 | - |
| 셀 rtn_w4 (`c_rtn_w4`) | ⏳ 대기 | 0분 | - |
| 셀 gptq_w3_s1 (`c_gptq_w3_s1`) | ⏳ 대기 | 0분 | - |
| 종합 (짝 비교·비용 분해·대비) (`report`) | ⏳ 대기 | 0분 | - |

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


