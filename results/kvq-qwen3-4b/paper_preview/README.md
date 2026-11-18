# QWER 실험 현황 — `kvq-qwen3-4b`

마지막 갱신: 11-18 16:47 KST. 논문 원고는 `main.tex`, 아직 결과가 없는 자리는 TBD 로 표시됨.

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
| 층 선택·분석 (`select`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__bf16kv (`c_bf16__bf16kv`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__fp8 (`c_bf16__fp8`) | ⏳ 대기 | 0분 | - |
| 셀 bf16__k8v4__def (`c_bf16__k8v4__def`) | ⏳ 대기 | 0분 | - |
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


