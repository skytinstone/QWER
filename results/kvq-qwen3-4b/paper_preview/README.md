# QWER 실험 현황 — `kvq-qwen3-4b`

마지막 갱신: 11-20 09:12 KST. 논문 원고는 `main.tex`, 아직 결과가 없는 자리는 TBD 로 표시됨.

| 단계 | 상태 | 소요 | 완료 시각 |
|---|---|---|---|
| 환경 점검 (`env`) | ✅ 완료 | 0분 | 11-18 15:50 |
| KV 지원·플러그인 점검 (`probe`) | ✅ 완료 | 19분 | 11-18 16:10 |
| calibration 창 (`calib`) | ✅ 완료 | 0분 | 11-18 16:10 |
| KV 프로필 bf16/reasoning (`prof_bf16_reasoning`) | ✅ 완료 | 3분 | 11-18 16:40 |
| 층 선택·분석 (`select`) | ✅ 완료 | 0분 | 11-18 16:47 |
| 셀 bf16__bf16kv (`c_bf16__bf16kv`) | ✅ 완료 | 289분 | 11-18 21:36 |
| 셀 bf16__fp8 (`c_bf16__fp8`) | ✅ 완료 | 170분 | 11-19 00:27 |
| 셀 bf16__3bit__fork-4 (`c_bf16__3bit__fork-4`) | ✅ 완료 | 293분 | 11-19 21:10 |
| 셀 bf16__3bit__boundary-4 (`c_bf16__3bit__boundary-4`) | ✅ 완료 | 271분 | 11-20 01:41 |
| 셀 bf16__3bit__rand-4-s0 (`c_bf16__3bit__rand-4-s0`) | ✅ 완료 | 450분 | 11-20 09:12 |
| 종합 (표·대비·Pareto·효율) (`report`) | ✅ 완료 | 0분 | 11-20 09:12 |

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



## KV 지원·플러그인 점검

**KV-cache configurations on this GPU and vLLM build (16 sequences, 256 tokens).**

| KV cache | Runs | Throughput (tok/s) | Layers kept (logged) |
|---|---|---|---|
| bf16_kv | yes | 2115.6 | - |
| fp8 | yes | 2143.7 | - |
| turboquant_k8v4 | yes | 1881.4 | ['0', '1', '34', '35'] |
| turboquant_4bit_nc | yes | 1631.2 | ['0', '1', '34', '35'] |
| turboquant_k3v4_nc | yes | 1610.0 | ['0', '1', '34', '35'] |
| turboquant_3bit_nc | yes | 1601.7 | ['0', '1', '34', '35'] |
| override_mp | yes | 1571.0 | ['0', '1'] |
| override_none | yes | 1207.1 | [] |



## 층 선택·분석

**Layers excluded from KV compression per rule.**

| Weights | Rule | Layers kept in BF16 |
|---|---|---|
| bf16 | default | vLLM default |
| bf16 | none | [] |
| bf16 | boundary:4 | [0, 1, 34, 35] |
| bf16 | random:4:0 | [2, 16, 24, 26] |
| bf16 | random:4:1 | [4, 7, 8, 16] |
| bf16 | random:4:2 | [3, 5, 10, 23] |
| bf16 | alltok:4 | [0, 5, 10, 11] |
| bf16 | entropy:4 | [0, 5, 10, 11] |
| bf16 | fork:4 | [0, 5, 10, 11] |
| bf16 | boundary:2 | [0, 35] |
| bf16 | alltok:2 | [0, 10] |
| bf16 | fork:2 | [0, 10] |
| bf16 | boundary:8 | [0, 1, 2, 3, 32, 33, 34, 35] |
| bf16 | alltok:8 | [0, 5, 8, 10, 11, 12, 14, 23] |
| bf16 | fork:8 | [0, 5, 8, 10, 11, 12, 14, 23] |
| bf16 | fork_r01:4 | [0, 5, 10, 11] |
| bf16 | fork_r05:4 | [0, 5, 10, 11] |
| bf16 | fork_r25:4 | [0, 5, 10, 11] |
| bf16 | fork_tv:4 | [0, 5, 10, 11] |
| bf16 | fork_n8:4 | [0, 5, 10, 11] |
| bf16 | fork_generic:4 | [0, 1, 5, 10] |
| gptq_w4 | boundary:4 | [0, 1, 34, 35] |
| gptq_w4 | fork:4 | [0, 10, 11, 14] |
| gptq_w3 | boundary:4 | [0, 1, 34, 35] |
| gptq_w3 | fork:4 | [0, 5, 10, 11] |
| gptq_w3 | fork_w:4 | [0, 11, 12, 14] |


**Per-layer KV-quantisation sensitivity (turboquant_3bit_nc, weights bf16).**

![select_profile_bf16](figures/select_profile_bf16.png)

**Rank correlation of layer scores.**

| Score | Spearman vs fork |
|---|---|
| alltok | 1.00 |
| entropy | 1.00 |
| fork_r01 | 0.96 |
| fork_r05 | 1.00 |
| fork_r25 | 1.00 |
| fork_tv | 1.00 |


**Stability of the selected layers when calibration windows are resampled.**

| Score | Top-4 Jaccard (window bootstrap) |
|---|---|
| fork | 0.99 |
| alltok | 0.99 |
| entropy | 1.00 |


**Most frequent next tokens at fork positions.**

| Token | Count | Share of forks (%) | Lift vs all tokens |
|---|---|---|---|
| , | 226 | 3.45 | 0.65 |
|   | 167 | 2.55 | 0.50 |
| 1 | 157 | 2.40 | 0.50 |
|  ( | 153 | 2.33 | 1.41 |
| 2 | 137 | 2.09 | 0.50 |
|  the | 122 | 1.86 | 1.17 |
|  a | 104 | 1.59 | 1.10 |
| 0 | 104 | 1.59 | 0.44 |
| . | 98 | 1.50 | 0.99 |
|  + | 83 | 1.27 | 0.67 |
|  = | 83 | 1.27 | 0.57 |
| 4 | 73 | 1.11 | 0.79 |
| 3 | 73 | 1.11 | 0.69 |
|  is | 71 | 1.08 | 1.03 |
|  for | 67 | 1.02 | 2.13 |
|  so | 66 | 1.01 | 1.10 |
| 5 | 64 | 0.98 | 0.85 |
| .\n\n | 60 | 0.92 | 1.13 |
|  and | 59 | 0.90 | 1.59 |
| ). | 58 | 0.88 | 2.56 |
| ), | 56 | 0.85 | 1.24 |
|  that | 55 | 0.84 | 2.26 |
| ) | 54 | 0.82 | 0.55 |
|  we | 52 | 0.79 | 1.65 |
|  - | 47 | 0.72 | 0.52 |


**Per-layer KV-quantisation sensitivity (turboquant_3bit_nc, weights gptq_w3).**

![select_profile_gptq_w3](figures/select_profile_gptq_w3.png)

**Rank correlation of layer scores.**

| Score | Spearman vs fork |
|---|---|
| alltok | 0.98 |
| entropy | 0.95 |
| fork_r01 | 0.64 |
| fork_r05 | 0.98 |
| fork_r25 | 0.99 |
| fork_tv | 0.98 |
| fork_w | 0.92 |


**Stability of the selected layers when calibration windows are resampled.**

| Score | Top-4 Jaccard (window bootstrap) |
|---|---|
| fork | 0.87 |
| alltok | 0.82 |
| entropy | 0.87 |


**Per-layer KV-quantisation sensitivity (turboquant_3bit_nc, weights gptq_w4).**

![select_profile_gptq_w4](figures/select_profile_gptq_w4.png)

**Rank correlation of layer scores.**

| Score | Spearman vs fork |
|---|---|
| alltok | 0.99 |
| entropy | 0.98 |
| fork_r01 | 0.87 |
| fork_r05 | 0.99 |
| fork_r25 | 0.99 |
| fork_tv | 0.98 |
| fork_w | 0.98 |


**Stability of the selected layers when calibration windows are resampled.**

| Score | Top-4 Jaccard (window bootstrap) |
|---|---|
| fork | 0.84 |
| alltok | 0.93 |
| entropy | 0.87 |



## 종합 (표·대비·Pareto·효율)

**Accuracy (%) on the core set; Average is the mean over benchmarks. KV memory per 32k-token sequence.**

| Cell | aime25 | hmmt25 | Average | KV GiB @32k |
|---|---|---|---|---|
| bf16__bf16kv | 74.2 | 53.3 | 63.7 | 4.5 |
| bf16__fp8 | 72.5 | 48.3 | 60.4 | 2.2 |
| bf16__3bit__fork-4 | 53.3 | 40.0 | 46.7 | 1.3 |
| bf16__3bit__boundary-4 | 50.0 | 45.0 | 47.5 | 1.3 |
| bf16__3bit__rand-4-s0 | 11.7 | 3.3 | 7.5 | 1.3 |


**Pre-registered contrasts: benchmark-stratified paired bootstrap of the average, Holm-corrected.**

| Contrast | dAvg (pt) | p | p (Holm) |
|---|---|---|---|
| bf16__3bit__fork-4 vs bf16__3bit__boundary-4 [core] | -0.8 [-7.5, 6.7] | 0.926 | 0.926 |
| bf16__3bit__fork-4 vs bf16__3bit__rand-4 [core] | +39.2 [27.5, 50.8] | 0.000 | 0.000 |


