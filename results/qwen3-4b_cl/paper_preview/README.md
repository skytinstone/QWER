# QWER 실험 현황 — `qwen3-4b_cl`

마지막 갱신: 11-09 18:53 KST. 논문 원고는 `main.tex`, 아직 결과가 없는 자리는 TBD 로 표시됨.

| 단계 | 상태 | 소요 | 완료 시각 |
|---|---|---|---|
| 환경 점검 (`env`) | ✅ 완료 | 0분 | 11-09 16:17 |
| BF16 궤적·창 (`fp_traces`) | ✅ 완료 | 70분 | 11-09 17:27 |
| GPTQ W3 (`ptq_gptq`) | ✅ 완료 | 11분 | 11-09 17:39 |
| GPTQ 자기 궤적 (`q_traces`) | ✅ 완료 | 59분 | 11-09 18:38 |
| 토큰별 괴리 측정 (`divergence`) | ✅ 완료 | 0분 | 11-09 18:39 |
| QWER-CL 재양자화 (`ptq_cl`) | ✅ 완료 | 11분 | 11-09 18:51 |
| holdout 관문 (H1) (`gate`) | ⏳ 보류 | 2분 | - |
| AIME 평가 (H2·H3) (`evaluate`) | ⏳ 선행 단계 대기 | 0분 | - |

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



## holdout 관문 (H1)

**Holdout divergence reduction of QWER-CL against GPTQ (paired window bootstrap).**

| Traces | Metric | Reduction vs GPTQ (%) | CI low | CI high |
|---|---|---|---|---|
| fp | kl | 0.99 | -1.69e-03 | 3.30e-03 |
| fp | bkl | -5.56 | -2.38e-04 | 8.45e-05 |
| q | kl | 5.96 | 1.68e-03 | 7.77e-03 |
| q | bkl | 11.77 | -4.97e-05 | 3.94e-04 |


