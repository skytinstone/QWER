# QWER 실험 현황 — `smoke`

마지막 갱신: 11-08 01:21 KST. 논문 원고는 `main.tex`, 아직 결과가 없는 자리는 TBD 로 표시됨.

| 단계 | 상태 | 소요 | 완료 시각 |
|---|---|---|---|
| 환경 점검 (`env`) | ✅ 완료 | 0분 | 11-08 01:02 |
| BF16 기준 평가 (`bf16_eval`) | ✅ 완료 | 4분 | 11-08 01:07 |
| calibration 트레이스 생성 (`calib_traces`) | ✅ 완료 | 2분 | 11-08 01:10 |
| PTQ: RTN·GPTQ·QWER-PTQ (`ptq`) | ✅ 완료 | 10분 | 11-08 01:21 |
| QWER-BT 블록 튜닝 (`qwer_bt`) | ⏳ 대기 | 0분 | - |
| QWER-E2E W2 자기증류 (`qwer_e2e`) | ⏳ 대기 | 0분 | - |
| 양자화 모델 평가 (`quant_eval`) | ⏳ 대기 | 0분 | - |
| 효율·CPS (`efficiency`) | ⏳ 대기 | 0분 | - |

## 환경 점검

**Hardware and software used for all experiments.**

| Component | Version / spec |
|---|---|
| GPU | NVIDIA A100-SXM4-80GB x1 |
| GPU memory | 81920 MiB |
| Driver | 580.82.07 |
| PyTorch | 2.14.0+cu130 |
| CUDA | 13.0 |
| vllm | 0.33.0 |
| transformers | 5.20.2 |
| gptqmodel | 7.6.0 |



## BF16 기준 평가

**BF16 reference of DeepSeek-R1-Distill-Qwen-1.5B (pass@1, sampled).**

| Benchmark | Acc. (%) | Mean tok. | Median tok. | P90 tok. | Trunc. (%) |
|---|---|---|---|---|---|
| math500 | 65.0 | 2998.1 | 2881.0 | 4096 | 40.0 |


**Output-length distribution of the BF16 model.**

![bf16_eval_length_hist](figures/bf16_eval_length_hist.png)


## calibration 트레이스 생성

**Length of self-generated calibration traces.**

![calib_traces_trace_len](figures/calib_traces_trace_len.png)

Calibration uses 16 windows of 1024 tokens sampled uniformly over 60,666 tokens of self-generated traces on 16 openr1_math problems (BF16 solves 18.8\%, mean trace length 3701 tokens, 75.0\% truncated).


## PTQ: RTN·GPTQ·QWER-PTQ

**Quantization cost and mean layer-wise relative reconstruction error.**

| Setting | Bits | Group | Time (min) | Mean rel. error |
|---|---|---|---|---|
| gptq_w4g128 | 4 | 128 | 2.63 | 0.00273 |
| gptq_w3g128 | 3 | 128 | 2.7 | 0.0132 |
| qwer_ptq_w4g128 | 4 | 128 | 2.56 | 0.00269 |
| qwer_ptq_w3g128 | 3 | 128 | 2.72 | 0.013 |


**Layer-wise relative reconstruction error at W3 (Hessian-weighted; QWER-PTQ uses the entropy-weighted Hessian).**

![ptq_layer_error](figures/ptq_layer_error.png)

