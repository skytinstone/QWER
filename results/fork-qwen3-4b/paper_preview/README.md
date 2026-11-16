# QWER 실험 현황 — `fork-qwen3-4b`

마지막 갱신: 11-16 10:41 KST. 논문 원고는 `main.tex`, 아직 결과가 없는 자리는 TBD 로 표시됨.

| 단계 | 상태 | 소요 | 완료 시각 |
|---|---|---|---|
| 환경 점검 (`env`) | ✅ 완료 | 0분 | 11-15 23:27 |
| 기준선 결과 재사용 (`reuse`) | ✅ 완료 | 0분 | 11-15 23:27 |
| TurboQuant 지원 점검 (`kv_probe`) | ✅ 완료 | 9분 | 11-15 23:37 |
| GPTQ W3 학생 (`student`) | ✅ 완료 | 11분 | 11-15 23:48 |
| KV 층별 민감도 (`kv_sens`) | ✅ 완료 | 3분 | 11-15 23:52 |
| 분기 토큰 복원 학습 (fork) (`t_fork`) | ✅ 완료 | 9분 | 11-16 00:02 |
| 파일럿 fork_w3 · aime25 (`p_fork_w3`) | ✅ 완료 | 114분 | 11-16 01:56 |
| 1단계 판정 (`gate`) | ✅ 완료 | 0분 | 11-16 01:56 |
| 프로필 kv8 · aime25 (`p_kv8`) | ⏳ 보류 | 0분 | - |
| 프로필 kv3_boundary · aime25 (`p_kv3_boundary`) | ✅ 완료 | 267분 | 11-16 06:24 |
| 프로필 kv3_fork · aime25 (`p_kv3_fork`) | ✅ 완료 | 256분 | 11-16 10:40 |
| 프로필 kv3_alltok · aime25 (`p_kv3_alltok`) | ⏳ 보류 | 0분 | - |
| 학습 uniform (`t_uniform`) | ⏳ 보류 | 0분 | - |
| 학습 forkkv (`t_forkkv`) | ⏳ 보류 | 0분 | - |
| 학습 fork_s1 (`t_fork_s1`) | ⏳ 보류 | 0분 | - |
| 본 평가 fork_w3 (`f_fork_w3`) | ⏳ 보류 | 0분 | - |
| 본 평가 kv3_boundary (`f_kv3_boundary`) | ⏳ 보류 | 0분 | - |
| 본 평가 kv3_fork (`f_kv3_fork`) | ⏳ 보류 | 0분 | - |
| 본 평가 uniform_w3 (`f_uniform_w3`) | ⏳ 선행 단계 대기 | 0분 | - |
| 본 평가 forkkv_kv3_fork (`f_forkkv_kv3_fork`) | ⏳ 선행 단계 대기 | 0분 | - |
| 본 평가 fork_w3_s1 (`f_fork_w3_s1`) | ⏳ 선행 단계 대기 | 0분 | - |
| 종합 (짝 비교·대비·메모리) (`report`) | ✅ 완료 | 0분 | 11-16 10:41 |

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



## TurboQuant 지원 점검

**TurboQuant KV-cache support on this GPU and vLLM build (16 sequences, 256 tokens).**

| KV cache | Runs | Throughput (tok/s) | Note |
|---|---|---|---|
| bf16_kv | yes | 1824.1 |  |
| turboquant_k8v4 | yes | 1665.9 |  |
| turboquant_3bit_nc | yes | 1439.9 |  |
| override | yes | 1413.8 |  |



## KV 층별 민감도

**Increase in KL to BF16 when only one layer's KV cache is quantized (turboquant_3bit_nc), on fork tokens and on all tokens. Holdout windows: 32.**

![kv_sens_sensitivity](figures/kv_sens_sensitivity.png)

**Layers excluded from KV compression (same count, same memory).**

| Rule | Layers kept in BF16 |
|---|---|
| boundary | [0, 1, 34, 35] |
| fork sensitivity | [0, 12, 14, 16] |
| all-token sensitivity | [0, 5, 10, 14] |



## 1단계 판정

**Pilot gate on aime25: pass if the fork-recovered model gains at least 5.0 points over GPTQ W3.**

| Model | Benchmark | Acc. (%) | Mean tok. | Trunc. (%) |
|---|---|---|---|---|
| gptq_w3 | aime25 | 60.8 | 20788.1 | 9.2 |
| fork_w3 | aime25 | 58.3 | 23293.3 | 34.2 |



## 종합 (짝 비교·대비·메모리)

**All cells, paired bootstrap over problems (2,000 resamples).**

| Cell | Set | Acc. (%) | Mean tok. | Trunc. (%) | dAcc vs GPTQ W3 | dAcc vs BF16 |
|---|---|---|---|---|---|---|
| bf16 | aime25 | 80.8 | 20593.2 | 15.8 | +20.0 [8.3, 32.5] | -- |
| bf16 | hard | 69.7 | 21496.4 | 20.6 | +14.7 [8.6, 21.1] | -- |
| gptq_w3 | aime25 | 60.8 | 20788.1 | 9.2 | -- | -20.0 [-32.5, -8.3] |
| gptq_w3 | hard | 55.0 | 20075.8 | 9.4 | -- | -14.7 [-21.1, -8.6] |
| fork_w3 | aime25 | 58.3 | 23293.3 | 34.2 | -2.5 [-10.8, 5.8] | -22.5 [-35.8, -10.8] |
| kv3_boundary | aime25 | 24.2 | 21629.8 | 13.3 | -36.7 [-49.2, -24.2] | -56.7 [-71.7, -41.7] |
| kv3_fork | aime25 | 40.8 | 21273.2 | 10.8 | -20.0 [-30.0, -10.0] | -40.0 [-54.2, -25.8] |


**Pre-registered contrasts on the pilot benchmark only (descriptive, not corrected).**

| Contrast | Set | dAcc (pt) | p | dTok |
|---|---|---|---|---|
| fork_w3 vs gptq_w3 | aime25 | -2.5 [-10.8, 5.8] | 0.637 | +2505 [1192, 3855] |
| kv3_fork vs kv3_boundary | aime25 | +16.7 [7.5, 26.7] | 0.000 | -357 [-1434, 693] |


**Analytic memory per sequence of 32,768 tokens. LoRA factors are counted in BF16.**

| Cell | Weights (GiB) | KV @32k (GiB) | Total (GiB) |
|---|---|---|---|
| bf16 | 7.49 | 4.50 | 11.99 |
| gptq_w3 | 2.06 | 4.50 | 6.56 |
| fork_w3 | 2.12 | 4.50 | 6.62 |
| kv3_boundary | 2.06 | 1.30 | 3.35 |
| kv3_fork | 2.06 | 1.30 | 3.35 |


Pilot gate (aime25): 60.8% (GPTQ W3) to 58.3% (-2.5 pt); not passed at 5.0 pt.

