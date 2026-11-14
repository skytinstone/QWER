# 확장 연구 설계서 (study) — SCIE 투고용 실험

작성 2026-11-12. 상태: **설계 확정 전 (예산 미정)**. 실행 전에 이 문서의 3절(사전 규칙)을 고정하고, 실행 뒤에 바꾸는 것은 9절 변경 기록에 덧붙인다.

## 1. 목표

preprint v2 는 모델 1개(Qwen3-4B-Thinking-2507), 벤치마크 1개(AIME 2025, 30문제)라서 결론의 일반성과 검정력이 부족하다.
이 연구는 같은 진단 틀(짝 부트스트랩, 잘린 출력은 오답, `</think>` 뒤의 답만 채점)을 여러 모델·양자화 방법·비트·벤치마크로 넓혀
**분석 논문**으로 만든다. QWER-CL 은 부가 실험으로 둔다(효과가 약해도 논문 전체가 흔들리지 않게).

가제: *Wrong, Not Longer? A Paired Diagnosis of Low-Bit Weight Quantization in Reasoning Models*

## 2. 연구 질문과 가설

| | 질문 | 사전 가설 | 검정 (config 의 `contrasts`) |
|---|---|---|---|
| RQ1 | 저비트 양자화의 손상은 정확도 손실인가, 출력 길이 증가인가? | W3 에서 해결 문제당 토큰 증가의 대부분은 정확도 몫이다(길이 몫 < 50%) | `gptq_w3 vs bf16`, `gptq_w4 vs bf16` |
| RQ2 | 손상은 양자화 방법·비트·난이도에 따라 어떻게 달라지는가? | W4 는 BF16 과 구별되지 않고, W3 손상은 어려운 문제에 몰린다 | `awq_w3 vs gptq_w3` + MATH 난이도별 기술 통계 |
| RQ3 | calibration 데이터(추론 궤적 vs 일반 텍스트)가 결과를 바꾸는가? | 추론 궤적 calibration 이 더 낫다 | `gptq_w3 vs gptq_w3_generic` |
| RQ4 | 측정한 토큰 괴리로 가중한 calibration(QWER-CL)이 정확도를 회복하는가? 길이 제어가 대안인가? (4B 만) | QWER-CL > GPTQ, 그리고 그 효과는 가중치 덕분이다(> 균일 가중) | `cl_kl_w3 vs gptq_w3`, `cl_kl_w3 vs cl_uniform_w3`, `gptq_w3_penalty vs gptq_w3` |

## 3. 사전 규칙 (실행 전에 고정)

1. **지표 정의.** 정확도 = 맞힌 샘플 비율. 잘린 출력(32,768 토큰 도달)은 오답. 답은 마지막 `</think>` 뒤의 마지막 `\boxed{}`.
   해결 문제당 토큰 C = 샘플당 평균 토큰 T / 정확도 a. 비용 분해: ln(C_q/C_b) = ln(T_q/T_b) [길이 몫] + ln(a_b/a_q) [정확도 몫].
2. **주 분석 집합.** 어려운 집합 = AIME 2024 + AIME 2025 + HMMT Feb 2025 (90문제, 문제당 4샘플)을 합친 것. MATH-500 은 별도 보고.
3. **검정.** `contrasts` 에 적힌 비교만 가설 검정으로 보고한다. 지표는 어려운 집합의 정확도 차이, 문제 단위 짝 부트스트랩(2,000회, seed 0)
   95% 구간과 양측 p. 모델(실행)별로 Holm 보정. 나머지 비교는 모두 기술 통계로만 쓴다.
4. **붕괴 규칙.** 셀마다 MATH-500 을 먼저 돌리고, 정확도 < 20% 면 나머지 벤치마크는 돌리지 않고 "붕괴"로 보고한다.
5. **샘플링.** temperature 0.6, top-p 0.95, Qwen3 계열 top-k 20(모델 카드 권장), DeepSeek-R1-Distill·Phi 는 top-k 없음.
   요청마다 문제 ID 로 seed 를 고정한다(같은 문제는 셀이 달라도 같은 seed).
6. **양자화.** weight-only, 비대칭, 그룹 128. GPTQ damp 0.01. calibration 128창 × 2,048토큰.
   추론 궤적 = 그 모델의 BF16 이 OpenR1-Math 256문제를 푼 궤적(16k 상한), 일반 텍스트 = WikiText-2 train.
   4B 의 seed 0 창은 preprint 와 같은 파일(`results/qwen3-4b_cl/fp_traces/fp_train.pt`)을 쓴다.
7. **AWQ.** 우리 재구현(`qwer/quant.py: awq`): 채널 스케일 s = mean|x|^α, α ∈ {0, 0.05, …, 1} 중 출력 재구성 오차 최소.
   원 구현과 달리 선형층마다 따로 탐색하고 클리핑 탐색은 없다. 논문에 이 차이를 적는다.
8. **중단과 재개.** 실행은 `max_gpu_hours` 마다 멈추고, 결과를 본 뒤 상한을 올려 이어 간다. 이때 셀 목록·규칙은 바꾸지 않는다.
   바꿔야 하면 9절에 이유와 함께 기록하고, 바뀐 뒤의 셀은 논문에 탐색적(exploratory)으로 표시한다.

## 4. 실험 격자

| 실행 (`RUN`) | 모델 | 계열 | 셀 |
|---|---|---|---|
| `study-4b` | Qwen3-4B-Thinking-2507 | Qwen3 | 공통 8 + QWER-CL(KL), CL 균일 대조군, GPTQ+logit 패널티, GPTQ calibration seed 1 = 12 |
| `study-1.7b` | Qwen3-1.7B (thinking) | Qwen3 | 공통 8 |
| `study-phi4-mini` | Phi-4-mini-reasoning | Phi | 공통 8 |
| `study-r1-llama-8b` | DeepSeek-R1-Distill-Llama-8B | Llama | 공통 8 |
| `study-8b` | Qwen3-8B (thinking) | Qwen3 | 공통 8 |

공통 8셀: `bf16`, `gptq_w3`, `awq_w3`, `rtn_w3`, `gptq_w4`, `awq_w4`, `rtn_w4`, `gptq_w3_generic`.

벤치마크(셀마다): MATH-500 500문제 × 1샘플, AIME 2024·AIME 2025·HMMT Feb 2025 각 30문제 × 4샘플, 생성 상한 32,768토큰.

검정력 참고: 30문제에서 정확도 차이의 95% 구간 반폭은 약 9.6pt 였다(v2). 90문제면 대략 √3 배 좁아져 약 5.5pt 다.

## 5. 분석 산출물 (`report` 단계, `qwer/analysis.py`)

- 셀 × 집합(MATH-500, 각 대회, 어려운 집합): 정확도, 평균 토큰, 절단률, 해결 문제당 토큰, BF16 대비 짝 차이(정확도·토큰·절단)와 95% 구간
- 비용 분해: 해결 문제당 토큰 증가율과 길이 몫(구간 포함). 예: preprint 4B GPTQ W3(AIME25)은 +45% 중 길이 몫 약 8%
- MATH-500 난이도(1~5)별 정확도·길이
- 사전 대비: 차이, 구간, p, Holm 보정 p
- 논문 그림(모델 간 종합): 비트별 정확도 손실, 비용 분해 막대, 난이도별 손실 곡선 — 실행이 끝난 뒤 `tools/` 에 종합 스크립트를 추가한다

## 6. 비용과 단계

`python tools/estimate_study.py` 의 상한 추정(붕괴로 생략되는 셀을 빼지 않음). **A100 처리량은 가정값**(L4 실측 400 tok/s 의 2.5배)이고
단가도 가정(시간당 11.8단위)이다. 파일럿 뒤 `--measured results/study-qwen3-4b` 로 다시 계산한다.

**파일럿 실측(2026-11-15, A100 40GB):** BF16 MATH-500 85분(약 640 tok/s), AIME24 85분(약 460 tok/s, 긴 출력이라 동시 처리 수가 줄어듦).
셀 하나 ≈ 6시간, Colab 단가는 실측 시간당 약 6.7단위 → `study-4b` 12셀 ≈ 72시간 ≈ 480단위(붕괴 셀 생략 전). 아래 표는 가정값 기준이라 시간은 약 2배, 단위는 약 1.15배로 읽는다.

| 단계 | 실행 | GPU 시간 | 단위 | 누적 단위 | 얻는 것 |
|---|---|---:|---:|---:|---|
| 0 파일럿 | `study-4b` 첫 3시간 (config 상한 3) | 3 | ~35 | ~35 | A100 처리량 실측, 비용 재추정, 파이프라인 점검 |
| 1 핵심 | `study-4b` 나머지 | 32 | ~383 | ~418 | RQ1~4 의 4B 결과 전부 |
| 2 크기 | `study-1.7b` | 12 | ~147 | ~565 | 같은 계열 크기 추세 |
| 3 다른 계열 | `study-phi4-mini` | 24 | ~277 | ~842 | 계열 일반성 (최소선) |
| 3' 다른 계열(강화) | `study-r1-llama-8b` | 49 | ~580 | ~1,420 | 두 번째 계열, 8B 규모 |
| 4 선택 | `study-8b` | 50 | ~592 | ~2,014 | Qwen3 크기 3점 |

권장: **단계 0~3 (약 840단위)** 을 중상위권 SCIE 의 최소 구성으로, 3' 까지(약 1,420단위)를 강화 구성으로 본다.

줄이는 방법(효과 순): 4B 외 모델에서 `rtn_w4` 제외(셀 1/8), 4B 외 모델의 어려운 집합 샘플 4→2(어려운 집합 토큰 절반, 검정력 감소),
HMMT 제외(셀당 약 26%). 어느 것을 쓰든 실행 전에 정하고 3절에 적는다.

## 7. 실행 방법

1. Colab 에서 `QWER.ipynb` → ① 설정에서 `RUN = "study-4b"` → 런타임 A100 → 모두 실행.
2. 3시간 상한에서 멈추면 `python tools/estimate_study.py --measured results/study-qwen3-4b` 로 비용을 다시 보고 다음 단계를 정한다.
3. 이어 가려면 ① 의 `CONFIGS["study-4b"]["max_gpu_hours"]` 를 올리고 다시 모두 실행(끝난 문제부터 재개).
4. 셀마다 `results/<run>/c_<셀>/` 에 jsonl·DONE 이 push 되고, 마지막 `report` 가 표와 `metrics.json` 을 만든다.

로컬 시험: `PYTHONPATH=. python -m pytest -q tests` (CPU, 가짜 생성기로 셀 실행·붕괴 규칙·모델 공유와 삭제·재개까지 확인).

## 8. 위험과 대응

| 위험 | 대응 |
|---|---|
| A100 처리량이 가정보다 낮음 | 단계 0 에서 실측, 단계 1 전에 재추정 |
| AWQ 재구현이 원 구현보다 약함 | 3절 7항을 논문에 명시. α 분포를 `awq_alpha.json` 으로 남김. 필요하면 공식 구현과 W4 한 셀 비교 |
| 모델별 채팅 템플릿·`</think>` 형식 차이 | 각 실행의 `bf16` MATH-500 정확도를 모델 카드 보고값과 대조(파일럿 점검 항목) |
| HMMT 답 형식(식·분수) | math-verify 채점, 오답 표본을 손으로 확인 |
| preprint 결과와의 재현성 | preprint 의 AIME25 평가도 A100 이었다(아래 9절). 4B `bf16`·`gptq_w3` AIME25 를 preprint 와 비교해 재실행 재현성(seed 고정 전후)으로 보고 |
| Colab 디스크(8B 셀당 16GB) | 셀이 끝나면 다음 사용자가 없는 양자화 모델을 지움(`keep_models: false`) |

## 9. 변경 기록

- 2026-11-12: 초안.
- 2026-11-15 (파일럿 뒤, 셀 결과를 보기 전): 셀·대비·규칙은 그대로 두고 **실행 순서만** 바꿈 — `bf16 → gptq_w3 → cl_kl_w3 → cl_uniform_w3 → gptq_w3_penalty → gptq_w4 → awq_w3 → gptq_w3_generic → awq_w4 → rtn_w3 → rtn_w4 → gptq_w3_s1`.
  이유: 셀당 비용이 가정의 약 2배라, 예산이 중간에 끝나도 RQ1·RQ4 대비가 먼저 확보되게. 상한 `max_gpu_hours` 3 → 26 (bf16 나머지 + 다음 3셀).
- 2026-11-15: 하드웨어 기록 정정. `diag`·`v2` 의 `env` 표는 첫 세션 GPU(L4)만 기록했으나, vLLM 작업자 로그(39.49 GiB)로 보면 AIME25 평가는 모두 A100 40GB 였다. L4 에서 돈 것은 `diag` 첫 세션의 GPTQ 시작(중단)과 `v2` QWER-BT 의 Block-AP 단계뿐.
