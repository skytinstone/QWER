# QWER 실험 현황 — `kvq-qwen3-4b`

마지막 갱신: 11-19 05:58 KST. 논문 원고는 `main.tex`, 아직 결과가 없는 자리는 TBD 로 표시됨.

| 단계 | 상태 | 소요 | 완료 시각 |
|---|---|---|---|
| 환경 점검 (`env`) | ✅ 완료 | 0분 | 11-18 15:50 |
| KV 지원·플러그인 점검 (`probe`) | ✅ 완료 | 19분 | 11-18 16:10 |
| calibration 창 (`calib`) | ✅ 완료 | 0분 | 11-18 16:10 |
| 가중치 gptq_w3 (`w_gptq_w3`) | ✅ 완료 | 11분 | 11-18 16:22 |
| 가중치 gptq_w4 (`w_gptq_w4`) | ✅ 완료 | 11분 | 11-18 16:34 |
| KV 프로필 bf16/generic (`prof_bf16_generic`) | ✅ 완료 | 3분 | 11-18 16:37 |
| KV 프로필 bf16/reasoning (`prof_bf16_reasoning`) | ✅ 완료 | 3분 | 11-18 16:40 |
| KV 프로필 gptq_w3/reasoning (`prof_gptq_w3_reasoning`) | ✅ 완료 | 3분 | 11-18 16:44 |
| KV 프로필 gptq_w4/reasoning (`prof_gptq_w4_reasoning`) | ✅ 완료 | 3분 | 11-18 16:47 |
| 층 선택·분석 (`select`) | ✅ 완료 | 0분 | 11-18 16:47 |
| 셀 bf16__bf16kv (`c_bf16__bf16kv`) | ✅ 완료 | 289분 | 11-18 21:36 |
| 셀 bf16__fp8 (`c_bf16__fp8`) | ✅ 완료 | 170분 | 11-19 00:27 |
| 셀 bf16__k8v4__def (`c_bf16__k8v4__def`) | ✅ 완료 | 331분 | 11-19 05:58 |
| 셀 bf16__4bit__def (`c_bf16__4bit__def`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__k3v4__def (`c_bf16__k3v4__def`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__none (`c_bf16__3bit__none`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__boundary-4 (`c_bf16__3bit__boundary-4`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__rand-4-s0 (`c_bf16__3bit__rand-4-s0`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__rand-4-s1 (`c_bf16__3bit__rand-4-s1`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__rand-4-s2 (`c_bf16__3bit__rand-4-s2`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__alltok-4 (`c_bf16__3bit__alltok-4`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__entropy-4 (`c_bf16__3bit__entropy-4`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__fork-4 (`c_bf16__3bit__fork-4`) | ⏳ 대기 | 0분 | - |
| 용량·처리량 (`capacity`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__boundary-2 (`c_bf16__3bit__boundary-2`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__alltok-2 (`c_bf16__3bit__alltok-2`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__fork-2 (`c_bf16__3bit__fork-2`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__boundary-8 (`c_bf16__3bit__boundary-8`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__alltok-8 (`c_bf16__3bit__alltok-8`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__fork-8 (`c_bf16__3bit__fork-8`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__k3v4__fork-4 (`c_bf16__k3v4__fork-4`) | ⏳ 대기 | 0분 | - |
| 셀 gptq_w4__bf16kv (`c_gptq_w4__bf16kv`) | ⏳ 대기 | 0분 | - |
| 셀 gptq_w3__bf16kv (`c_gptq_w3__bf16kv`) | ⏳ 대기 | 0분 | - |
| 셀 gptq_w4__3bit__boundary-4 (`c_gptq_w4__3bit__boundary-4`) | ⏳ 대기 | 0분 | - |
| 셀 gptq_w4__3bit__fork-4 (`c_gptq_w4__3bit__fork-4`) | ⏳ 대기 | 0분 | - |
| 셀 gptq_w3__3bit__boundary-4 (`c_gptq_w3__3bit__boundary-4`) | ⏳ 대기 | 0분 | - |
| 셀 gptq_w3__3bit__fork-4 (`c_gptq_w3__3bit__fork-4`) | ⏳ 대기 | 0분 | - |
| 셀 gptq_w3__3bit__fork_w-4 (`c_gptq_w3__3bit__fork_w-4`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__fork_r01-4 (`c_bf16__3bit__fork_r01-4`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__fork_r05-4 (`c_bf16__3bit__fork_r05-4`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__fork_r25-4 (`c_bf16__3bit__fork_r25-4`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__fork_tv-4 (`c_bf16__3bit__fork_tv-4`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__fork_n8-4 (`c_bf16__3bit__fork_n8-4`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__3bit__fork_generic-4 (`c_bf16__3bit__fork_generic-4`) | ⏳ 대기 | 0분 | - |
| 종합 (표·대비·Pareto·효율) (`report`) | ⏳ 대기 | 0분 | - |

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


