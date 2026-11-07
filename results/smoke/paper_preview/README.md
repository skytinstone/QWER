# QWER 실험 현황 — `smoke`

마지막 갱신: 11-08 01:53 KST. 논문 원고는 `main.tex`, 아직 결과가 없는 자리는 TBD 로 표시됨.

| 단계 | 상태 | 소요 | 완료 시각 |
|---|---|---|---|
| 환경 점검 (`env`) | ✅ 완료 | 0분 | 11-08 01:02 |
| BF16 기준 평가 (`bf16_eval`) | ✅ 완료 | 4분 | 11-08 01:07 |
| calibration 트레이스 생성 (`calib_traces`) | ✅ 완료 | 2분 | 11-08 01:10 |
| PTQ: RTN·GPTQ·QWER-PTQ (`ptq`) | ✅ 완료 | 10분 | 11-08 01:21 |
| 양자화 모델 평가 (`quant_eval`) | ✅ 완료 | 8분 | 11-08 01:29 |
| QWER-BT 블록 튜닝 (`qwer_bt`) | ⏳ 실패 | 2분 | - |
| QWER-E2E W2 자기증류 (`qwer_e2e`) | ⏳ 보류 | 0분 | - |
| 효율·CPS (`efficiency`) | ✅ 완료 | 1분 | 11-08 01:53 |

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


## 양자화 모델 평가

**Accuracy (pass@1, \%) of weight-only quantized models. All methods share the same self-generated reasoning calibration data.**

| Method | math500 | Avg. |
|---|---|---|
| BF16 | 65.0 | 65.0 |
| GPTQ W4 | 65.0 | 65.0 |
| GPTQ W3 | 65.0 | 65.0 |
| QWER-PTQ W4 | 60.0 | 60.0 |
| QWER-PTQ W3 | 55.0 | 55.0 |


**Output length on math500. CTIR is the relative increase of mean CoT length over BF16.**

| Method | Mean tok. | Median | P90 | Trunc. (%) | CTIR (%) | Mean tok. (correct) |
|---|---|---|---|---|---|---|
| BF16 | 2998.1 | 2881.0 | 4096 | 40.0 | 0.0 | 2406.8 |
| GPTQ W4 | 2814.4 | 2388.5 | 4096 | 40.0 | -6.1 | 2124.4 |
| GPTQ W3 | 2997.2 | 3123.0 | 4096 | 40.0 | -0.0 | 2491.5 |
| QWER-PTQ W4 | 3041.2 | 3472.0 | 4096 | 45.0 | 1.4 | 2338.1 |
| QWER-PTQ W3 | 3042.8 | 3102.5 | 4096 | 40.0 | 1.5 | 2366.2 |


**Average accuracy versus weight bit-width.**

![quant_eval_acc_vs_bits](figures/quant_eval_acc_vs_bits.png)

**Output-length CDF on math500 at W3. Mass at the right edge is truncation.**

![quant_eval_length_cdf](figures/quant_eval_length_cdf.png)

On math500, CTIR ranges from -6\% to 1\%; the most accurate quantized setting is GPTQ W4.


## 효율·CPS

**Decoding speed on the experiment GPU (vLLM, 512 generated tokens). n/a: vLLM has no kernel for this GPTQ configuration.**

| Format | Weights (GiB) | tok/s (batch 1) | tok/s (batch 32) |
|---|---|---|---|
| bf16 | -- | 254.5 | 7761.7 |
| w4g128 | 1.5 | 372.8 | 9388.8 |
| w3g128 | 1.4 | n/a | n/a |


**End-to-end cost per solved problem, pooled over all benchmarks (batch-1 latency; weight memory only).**

| Method | Acc. (%) | Tokens / solved | Seconds / solved | GiB·s / solved |
|---|---|---|---|---|
| BF16 | 65.0 | 4612.4 | 18.1 | -- |
| gptq_w4g128 | 65.0 | 4329.9 | 11.6 | 17.5 |
| qwer_ptq_w4g128 | 60.0 | 5068.8 | 13.6 | 20.5 |


**Accuracy versus cost per solved problem. Lower-right is worse; quantization that inflates CoT length moves points to the right.**

![efficiency_pareto](figures/efficiency_pareto.png)

