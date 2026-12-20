# QWER → ACL 2027 진단 논문 재구성 분석

작성 2026-12-18. 읽은 파일(수정 없음):
- arXiv v1 원고: `scratchpad/paper/arxiv_v1_main.tex` (이하 **v1:줄번호**)
- v2 원고: `scratchpad/paper/v2_main.tex` (이하 **v2:줄번호**)
- 참고문헌: `scratchpad/paper/references.bib`, `scratchpad/paper/verified_refs.bib` (레포 `paper/references.bib`, `docs/verified_refs.bib` 와 바이트 단위로 같음)
- 설계: `docs/preregistration_acl.md` (이하 **PR:줄**), `docs/acl_assumptions.md` (**AS:줄**), `configs/acl/plan.yaml`, `configs/acl/axes.yaml`, `docs/decision_log.md`, `docs/overlap_report.md`, `docs/literature_survey.md`
- 결과: `results/qwen3-4b_diag`, `results/qwen3-4b_cl`, `results/qwen3-4b_retry`, `results/qwen3-4b_v2`, `results/study-qwen3-4b`, `results/acl/{calib,pilot}`
- 분석 코드: `analysis/acl_report.py`, `analysis/acl_figures.py`, `analysis/acl_risk.py`

원칙: 새 통계는 계산하지 않았다. 아래 숫자는 모두 원고나 결과 파일에 이미 있는 값이다(백분율 비율처럼 두 저장 값의 단순 나눗셈은 그렇다고 표시).

---

## 0. 먼저 알아야 할 핵심 위험 7가지

1. **v1 이 인용하는 문헌 3개가 두 bib 파일에 없다.** v1:112–117 의 `sung2025rsq`, `kim2025guidedquant`, `bao2026ratio` 는 `references.bib`·`verified_refs.bib` 둘 다에 없다. `origin/arxiv-v1` 브랜치의 `paper/arxiv/references.bib`(252–277행)에만 있다. ACL 원고의 bib 를 만들 때 그 파일에서 가져와야 하고, `verified_refs.bib` 검증 목록(38개 arXiv ID)에는 들어 있지 않으므로 **needs verification**.
2. **q4b 쪽 H0 예측은 독립 데이터가 아니다.** "Qwen3-4B 에서는 증가 없음"(PR:7)은 v1 의 AIME 2025 결과(v1:25–27)에서 나온 가설이다. ACL 의 `aime` 집합은 AIME 2024 + **AIME 2025**(PR:35)이고, q4b W3-self 는 v1 과 **같은 calibration 창**(`results/qwen3-4b_cl/fp_traces/fp_train.pt`, AS:54, AS:76)을 쓴다. 따라서 q4b 쪽 판정의 절반(AIME 2025 30문제)은 가설을 만든 데이터와 같은 문제다(샘플 seed 는 다름, AS:80). 논문에 명시해야 하고, 부록에 AIME 2024 만으로 낸 L 을 기술 통계로 함께 보이는 것을 권한다(사전 등록 밖이므로 "exploratory" 로 표시).
3. **주 지표 L 은 잘린 출력을 볼 수 없다.** L 은 "정답 샘플"의 평균 길이만 쓰고(PR:13–15), 잘린 출력은 무조건 오답이다(PR:30). 문헌의 토큰 증가는 예산까지 달리는 출력의 형태로 나타나는 일이 많다(v2:325–327 의 QWER-BT: 잘림 51.7%). 그러면 L 은 0 에 가깝게 나오고 잘림 비율만 커질 수 있다. 본문에서 L 과 잘림 비율(보조 지표, PR:17)을 **항상 나란히** 보고하고, "증가 없음" 판정이 "정답 출력은 길어지지 않았다"는 뜻일 뿐임을 지표 정의 절과 Limitations 에 적어야 한다.
4. **같은 조건의 두 번의 실행이 다른 값을 냈다.** BF16·GPTQ W3(자기 궤적 창) AIME 2025 정확도가 `qwen3-4b_diag` 에서 77.5 / 55.0(`evaluate/metrics.json: acc.bf16, acc.gptq`), `study-qwen3-4b` 에서 80.8 / 60.8(`c_bf16/metrics.json`, `c_gptq_w3/metrics.json: summary.aime25.acc`)이다. 원인은 확인하지 않았다. v1 의 단일 실행 수치는 본문 주장 근거로 쓰지 말고 부록의 "예비 관찰"로만 두는 것이 안전하다.
5. **study-4b GPTQ W4 셀은 미완료**다: `c_gptq_w4/` 에 `metrics.json`·`DONE.json` 이 없고 `hmmt25.jsonl` 이 2/30행, `status.json` 상태 `interrupted`. 이 셀이 들어간 "hard" 합동 수치(메모리의 −2.9 [−8.3, 2.9])는 파일에 저장된 값이 아니고, `study.collect` 의 hard 합동 버그(파일이 비어 있지 않으면 합침) 영향권이다. **쓰지 않는다.** ACL 의 `q4b__w4__self__*` 셀이 대체한다. README:16 의 "GPTQ W3 hard set −14.7pt" 는 bf16·gptq_w3 세 벤치마크 파일이 모두 30행이라 버그 조건에는 걸리지 않지만, 어느 metrics 파일에도 저장된 값이 아니다(`study-qwen3-4b/report` 단계 `pending`) → 쓰려면 jsonl 에서 다시 계산.
6. **익명성.** v1:9–11(이름·소속·이메일), v1:304–311(Acknowledgments, GitHub URL `skytinstone/QWER`)과 제목의 "QWER" 는 공개 arXiv 원고와 바로 연결된다. ARR 은 투고 원고 익명화를 요구한다(사전 공개 정책은 ACL 2027 CFP 에서 다시 확인 필요). 자기 인용은 3인칭으로, 코드 링크는 익명 저장소로.
7. **H3 번호가 비어 있다**(PR:7–10: H0, H1, H2, H4). 논문에서 번호를 바꾸면 사전 등록 문서와 대조가 어려워지므로 번호는 유지하고 "H3 was not registered" 각주를 단다(또는 등록 문서의 번호를 괄호로 병기).

---

## 1. 제목

### 현재 제목의 문제
`QWER: Quantized Weights and Errors in Reasoning at Three Bits` (v1:8, v2:8)

- **방법 이름을 내세운다.** "QWER" 는 QWER-CL 방법의 이름이었다(v1:56). 새 논문에서 QWER-CL 은 기여가 아니라 9개 P0 셀 중 하나(`q4b__w3__cl__samp__aime`)다. 방법 이름이 제목에 있으면 심사자는 방법 논문으로 읽고 "방법이 실패했다"를 주된 결과로 받아들인다.
- **질문이 없다.** 새 연구의 중심 질문("토큰 증가가 모델·calibration·디코딩 중 무엇에 달렸나", PR:7–9)이 제목에 드러나지 않는다.
- **"Errors" 가 모호하다.** 양자화 오차(weight error)인지 오답(wrong answer)인지 구분되지 않는다.
- **익명성.** 공개 arXiv 제목과 같아 바로 저자가 드러난다.
- **약어가 풀리지 않는다**(QWER 의 각 글자 의미가 본문에 정의되지 않음).

### 제목 후보 (결과를 예단하지 않는 것)

| # | 후보 | 장점 | 약점 |
|---|---|---|---|
| T1 | **Token Inflation under 3-Bit Weight Quantization: Model, Calibration Data, or Decoding?** | 연구 질문 세 축을 그대로 담음. 결과 방향을 말하지 않음 | "Token inflation" 이 존재한다고 전제하는 것처럼 읽힐 수 있음(물음표로 완화) |
| T2 | Does 3-Bit Quantization Make Reasoning Models Think Longer? A Pre-Registered Study of Models, Calibration Data, and Decoding | 질문형, 사전 등록을 강조 | 길다. "think longer" 는 Lotfi et al. 제목과 비슷해 차별성이 약함 |
| T3 | When Does Low-Bit Weight Quantization Lengthen Reasoning? A Controlled Study on Two Reasoning Models | "언제"로 조건 의존성을 표현 | "Lengthen" 이 결과를 암시. "Controlled" 는 두 모델이 크기·학습법이 다르므로 과장 위험 |
| T4 | Longer or Just Wrong? Separating Length and Accuracy Effects of 3-Bit GPTQ in Reasoning Models | v1 의 핵심 관찰(정확도 손실 vs 길이)을 살림 | H1·H2(calibration·디코딩)가 빠짐. GPTQ 한정이 드러나는 것은 장점이자 범위 축소 |
| T5 | Is Quantization-Induced Token Inflation a Property of the Model? A Pre-Registered Test with Self-Trace, WikiText, and NuminaMath Calibration | H0 를 정면으로 | 너무 길고 세부적 |
| T6 | Measuring Token Inflation in Quantized Reasoning Models: A Pre-Registered Comparison of Model, Calibration, and Decoding Effects | "측정" 논문임을 분명히 | "Measuring" 이 지표 제안 논문처럼 읽힐 수 있음 |

### 추천: **T1**
"Token Inflation under 3-Bit Weight Quantization: Model, Calibration Data, or Decoding?"

이유:
1. 사전 등록된 세 요인(H0 모델, H1 calibration, H2 디코딩; PR:7–9)과 1:1로 대응한다. 어느 가설이 지지되든 제목을 바꿀 필요가 없다.
2. "Token inflation" 은 Lian et al. (2026) 제목(`lian2026quantizationinflates`)과 같은 용어라 관련 문헌과 바로 연결된다.
3. 방법 이름, 결과 방향, 인과 표현("causes", "leads to")이 없다.
4. 공개 v1 제목과 겹치지 않는다.

결과가 나온 뒤의 선택지: 결과가 분명하면(예: H0 지지) 부제를 붙일 수 있지만 이는 판정 후에 정한다. "Pre-Registered" 를 넣고 싶으면 T1 뒤에 "A Pre-Registered Study" 를 부제로 붙이되, 사전 등록 커밋(`034fcdb`, PR:53)을 익명 저장소에서 심사자가 확인할 수 있게 해야 한다. 5절 보조 분석은 같은 날 GPU 실행 전에 추가됐지만 사전 등록 커밋 **뒤**에 추가됐으므로(PR:55–59, decision_log:8) 본문에서 "registered before any GPU run, after the main preregistration commit" 로 구분해 적어야 한다.

---

## 2. 주장 감사 (v1)

판정: **KEEP**(그대로) / **REVISE**(고쳐서 유지) / **DROP**(본문에서 뺌; 부록 이동 포함).
"PR-H*" = 사전 등록이 이제 가설로 검정하는 내용이므로 결과 전에는 주장으로 쓸 수 없음.

### 2.1 초록 (v1:21–37)

| # | 줄 | 인용 | 판정 | 이유 |
|---|---|---|---|---|
| A1 | 22–23 | "Three-bit weight quantization is attractive for reasoning models, whose inference cost is dominated by long chains of thought" | REVISE | "dominated" 근거 인용이 없음. "grows with the length of the reasoning trace" 로 |
| A2 | 23–24 | "recent work reports that low-bit models both lose accuracy and generate longer outputs" | KEEP | 인용 있음(v1:45–46). 다만 Liu et al. 2025 는 평균 길이 증가를 보고하지 않았다는 메모가 있다(`docs/literature_survey.md:22`, needs verification) → "some recent work" |
| A3 | 24–25 | "We examine which of these two effects dominates when a three-bit GPTQ model of Qwen3-4B-Thinking is calibrated on the model's own reasoning traces." | REVISE | 새 질문은 "길이 효과가 모델·calibration·디코딩에 달렸는가"(PR:7–9) |
| A4 | 25–27 | "accuracy falls from 77.5% to 55.0%, a drop of 22.5 points (95% bootstrap interval 10.8 to 35.0), while mean output length changes by only +3.1%, with an interval that contains zero" | REVISE (PR-H0) | 파일 근거 있음(4절). 그러나 (a) q4b "증가 없음"은 이제 H0 의 한 갈래로 검정 대상, (b) 지표가 다름(전체 평균 vs L), (c) AIME 2025 만, (d) 재실행에서 80.8/60.8(위험 4). 초록에서는 빼고 서론 동기 또는 부록 예비 관찰로 |
| A5 | 27–28 | "The cost per correct answer still rises by 45% in tokens, almost entirely because fewer problems are solved." | REVISE | 산술적으로 맞음(토큰/정답 = 총토큰/정답수; 평균 길이 변화가 작음). "almost entirely" 는 정량 표현으로 바꾸거나 빼기. 새 논문에서는 보조 지표 "정답당 토큰"(PR:17)으로 재계산 |
| A6 | 28–30 | "We then test whether reweighting the GPTQ Hessian ... repairs this damage." | DROP | 방법 기여가 아님. QWER-CL 은 한 조건(w3_cl, KL-only; AS:78–79)으로만 등장 |
| A7 | 30–31 | "The first design did not pass a pre-specified holdout test, and we show that its weights were concentrated on about 3% of the calibration tokens." | DROP (부록) | "about 3%" 는 유효 표본 크기 2.7%(v1:225)의 느슨한 바꿔 말하기. 그 수치도 파일에 저장되지 않음(4절) |
| A8 | 33–35 | "A single retry that weights tokens by KL alone ... reduced the holdout KL against GPTQ by 6.7% and 7.3%" | DROP (부록) | 파일 근거 있음. 새 논문 질문과 무관 |
| A9 | 35–36 | "whereas mixed traces with uniform weights gave no reduction" | DROP (부록) | 위와 같음 |
| A10 | 36 | "Whether this smaller divergence recovers AIME accuracy has not been tested." | DROP | 이미 낡음: v2 가 AIME 2025 에서 61.7%(v2:33–34), study-4b 가 64.2%(`c_cl_kl_w3`). 새 논문의 `q4b__w3__cl__samp__aime` 셀이 대체 |
| A11 | 36–37 | "This is a single-model, single-benchmark study, which we report as a diagnosis together with negative and partial results." | REVISE | 이제 두 모델, AIME 60문제 + MATH-500. "pre-registered diagnostic study" 로 |

### 2.2 서론 (v1:42–62)

| # | 줄 | 인용 | 판정 | 이유 |
|---|---|---|---|---|
| I1 | 42–43 | "its serving cost is dominated by autoregressive decoding~\citep{deepseek2025r1,yang2025qwen3}" | REVISE | 두 모델 보고서는 비용 지배를 뒷받침하는 문헌이 아님. 인용을 바꾸거나(needs verification) 주장을 약하게 |
| I2 | 43–45 | "Weight-only quantization reduces the memory read per token~\citep{frantar2025marlin}" | KEEP | v1:44 주석대로 vLLM 인용은 빼둔 상태 유지 |
| I3 | 45–46 | "Below four bits ... sharp accuracy loss~\citep{liu2025quantizationhurts} and longer chains of thought~\citep{lotfi...,lian...}" | REVISE | "sharp" 대신 원 논문의 수치로. Liu et al. 가 길이에 대해 다른 결론이라는 메모(survey:22)를 확인해, 문헌 간 긴장을 오히려 동기로 사용(H0 의 근거) |
| I4 | 47–48 | "The two effects have different remedies. If quantization mainly lengthens outputs, it is natural to control commitment and hesitation; if it mainly produces wrong answers, reducing length will not recover them." | REVISE | 동기로는 좋지만 단정형. "may call for different remedies" 로. 뒤 문장은 검정되지 않음 |
| I5 | 50 | "We separate the two effects for a three-bit GPTQ model calibrated on self-generated reasoning traces" | REVISE | 새 논문은 calibration 을 요인(H1)으로 바꿈 |
| I6 | 51 | "a setting in which calibration data is already favourable~\citep{wang2026ayot,choi2026laquant}" | REVISE (PR-H1) | 자기 궤적 calibration 이 유리하다는 전제는 이제 H1 이 길이에 대해 검정. "reported to improve accuracy" 로 한정 |
| I7 | 51 | "Our contributions are modest and empirical:" | DROP | ACL 문체에 맞지 않음. 기여를 구체적으로 나열 |
| I8 | 53–55 | "A paired diagnosis. On AIME 2025, three-bit GPTQ loses 22.5 points of accuracy against BF16 with no clear change in output length ... On a separate, easier set of 320 OpenR1-Math problems with a smaller token budget, the same model shows no inflation." | REVISE / DROP | 앞 문장은 예비 관찰로 강등(PR-H0). 뒤 문장: calibration 문제(표본 내), 16,384 예산, 1샘플, 파일에 저장된 값 없음 → DROP |
| I9 | 56–59 | "A test of closed-loop token weighting (QWER-CL) ... a single retry with KL-only weights passed a gate fixed in advance, and the measured divergence, not the change of calibration data, accounts for the reduction" | DROP (부록) | 방법 기여 아님. 끝 구절은 인과 표현 → 부록에서도 "a uniform-weight control on the same windows did not reduce holdout KL" 로 |
| I10 | 60–61 | "A reporting protocol. Paired problem-level bootstrap intervals, truncated outputs counted as wrong, answers read only after the end of the reasoning span, and a pass criterion fixed before the variant results are seen." | REVISE | 개별 요소는 관행. 새 기여는 "사전 등록된 판정 규칙(L, 10% 임계, 증가 있음/없음/판정 불가)과 공개 코드". 단, 최종 답 규칙이 이제 "`</think>` 가 없으면 전체 텍스트의 마지막 `\boxed{}`"(PR:29)로 바뀌었으므로 "answers read only after the end of the reasoning span" 은 틀린 서술이 됨 |

### 2.3 관련 연구 (v1:86–117)

| # | 줄 | 인용 | 판정 | 이유 |
|---|---|---|---|---|
| R1 | 94–95 | "Three-bit weights have been found harmful, with harder tasks degrading more" | KEEP | 확인 필요(liu2025) |
| R2 | 95–97 | "quantization can lengthen chains of thought ... an inference-time logit penalty on hesitation markers reduces the length" | KEEP | H0·H2 동기 |
| R3 | 99–100 | "\citet{lian2026quantizationinflates} also compare calibration sources for Qwen3-4B under three-bit GPTQ, including reasoning traces generated by the full-precision model" | KEEP + 확장 | **H1 의 새로움에 직접 영향.** Lian et al. 가 calibration 원천별 길이 결과를 이미 냈다면 H1 은 "두 번째 모델에서의 재현 + 사전 등록 판정"으로 포지셔닝해야 함. 원문 표 확인 필요 |
| R4 | 102 | "Our work is closest in its measurements, but we change the weights rather than the generation process." | DROP | 방법을 제안하지 않음 |
| R5 | 104–105 | "Calibrating on reasoning traces substantially improves low-bit models" | REVISE | 수치로 한정(예: AYOT, LAQuant 의 보고값; needs verification) |
| R6 | 111–117 | Token-weighted calibration 문단 | DROP (부록) | w3_cl 정의와 함께 부록 B 로 |

### 2.4 배경·방법·설정 (v1:120–167)

| # | 줄 | 인용 | 판정 | 이유 |
|---|---|---|---|---|
| B1 | 123–129 | GPTQ 목적식, "uniform asymmetric weight quantization at three bits with one scale and zero point per group of 128", "fake-quantized weights in BF16" | KEEP | AS:10, AS:18 과 일치. W4 도 group 128 추가 |
| M1 | 135–148 | QWER-CL 정의, 식 (eq:weight) | DROP (부록) | ACL 의 w3_cl 은 β=0(AS:78–79, decision_log:10) → 부록에서 식을 β=0 으로 명시 |
| S1 | 154–156 | calibration: OpenR1-Math, 16,384 토큰, temp 0.6, top-p 0.95, no top-k, 128×2,048, 256 문제, 64 holdout | REVISE | 이제 calibration 원천 3종(self/OpenR1 궤적, WikiText-2, NuminaMath-1.5). holdout 64 문제는 새 설계에 쓰지 않음 |
| S2 | 158–161 | AIME 2025, 4 samples, top-k 20, 32,768, last boxed after `</think>` | REVISE | AIME 24+25 60문제, MATH-500, greedy, r1q7 은 top-k 없음(PR:50), 답 추출 규칙 확장(PR:29) |
| S3 | 163–164 | "Intervals are 95% percentile bootstraps with problems as the resampling unit" | REVISE | 10,000회, seed 0, P* 단위, 차이 CI 규칙(PR:16, PR:38–44) |
| S4 | 166–167 | "NVIDIA A100 with 40 GB of memory, vLLM 0.33.0, Transformers 5.20.2" | REVISE | ACL 실행은 A100-SXM4-80GB(`results/acl/pilot/pilot_NVIDIA_A100-SXM4-80GB.json: gpu`), 버전은 같음(AS:105) |

### 2.5 결과·논의·결론 (v1:173–301)

| # | 줄 | 인용 | 판정 | 이유 |
|---|---|---|---|---|
| D1 | 176–178 | "Accuracy falls by 22.5 points. The increase in mean length is +3.1%, and its interval contains zero. Tokens per correct answer rise by 45%, which is mostly a consequence of the smaller number of correct answers." | REVISE (부록) | 예비 관찰 표로 |
| D2 | 178–180 | "the loss is concentrated: on six problems BF16 is correct in every sample while GPTQ W3 is correct in at most one of four" | REVISE (PR-H4) | 이 관찰이 H4 의 출처. 문제 선택이 같은 샘플로 이뤄져 평균 회귀 편향(v2:322–323 이 이미 지적). H4 (c)(상위 20% 문제의 오답 비율, PR:46)로 대체 |
| D3 | 180–181 | "nearly overlapping length distributions and similar mass at the budget" | REVISE | 그림 B(길이 CDF)로 대체. 정량화: 중앙값 20,253.5 vs 21,087.5(`qwen3-4b_v2/report/metrics.json: results.*.median`) |
| D4 | 196–198 | OpenR1 320: "53.4% against 51.9% ... 9,119 against 9,865 tokens ... 18.4% against 26.6% truncated ... it shows that inflation is not a uniform property of this model at three bits" | DROP | calibration 표본 내 데이터, 예산 다름, 1샘플, 저장된 필드 없음. "shows" 는 과장 |
| D5 | 203–206 | 첫 QWER-CL 관문 실패 | DROP (부록) | 파일 근거 있음 |
| D6 | 224 | "Figure~\ref{fig:weights} shows a likely cause." | REVISE (부록) | "is consistent with" |
| D7 | 225–226 | "The weighted Hessian is therefore determined by very few positions." | REVISE (부록) | "dominated by" |
| D8 | 247–248 | "Mixing traces with uniform weights did not reduce KL, which separates the effect of the measured weights from the change in calibration data." | REVISE (부록) | 인과 과장. 단일 대조 |
| D9 | 273–275 | "It is a necessary condition for the method ... we leave to a follow-up version together with a comparison with an inference-time logit penalty." | DROP | "necessary condition" 은 입증되지 않음. 후속 예고는 낡음 |
| D10 | 281–282 | "In this setting the primary damage of three-bit GPTQ on hard problems is wrong answers rather than longer outputs." | REVISE (PR-H0) | 이제 H0 의 q4b 갈래. 결과 전에는 주장 불가 |
| D11 | 282–283 | "This does not contradict reports of inflation elsewhere, since those depend on the model, quantizer, calibration data and budget." | REVISE → **새 논문의 질문** | 이 문장이 바로 H0–H2 의 가설. 논의가 아니라 서론의 연구 질문으로 승격 |
| D12 | 283 | "It suggests that length control alone would not recover the lost accuracy here." | DROP 또는 REVISE | 검정 안 됨. 참고: study-4b 로짓 패널티 셀은 AIME 2025 에서 59.2%(GPTQ W3 60.8%) — 파일 근거 있음(`c_gptq_w3_penalty/metrics.json`)이지만 사전 등록 밖, 쓰려면 부록 exploratory |
| L1 | 285–295 | Limitations (i)–(viii) | REVISE | (i) 일부 해소, (ii) GPTQ 위주 유지(+RTN P2 셀), (iii) LAQuant 수치 비교 유지 여부 결정(외부 수치 재확인 필요), (iv) 유지(calibration 은 여전히 top-k 없음, axes.yaml `calib_sources`), (v)(vii)(viii) 부록으로, (vi) 유지 |
| C1 | 298–300 | "the AIME 2025 damage is mainly an accuracy loss on a subset of problems, with no clear increase in output length" | REVISE | 결과 후 다시 씀 |
| C2 | 300–301 | "A first attempt to repair it ... passed. Whether this recovers accuracy is the next question." | DROP | |
| X1 | 304–306 | Acknowledgments(단독 저자, Colab, Claude 사용) | REVISE | 심사본에서는 익명화. AI 사용은 ACL Responsible NLP 체크리스트의 AI 보조 항목에 기재. 실행 환경은 RunPod |
| X2 | 309–311 | GitHub URL | REVISE | 익명 저장소 링크로 |

### 2.6 v2 에만 있는 주장 (참고)
| 줄 | 인용 | 판정 |
|---|---|---|
| v2:33–36 | "On AIME 2025 the selected model reaches 61.7%, 6.7 points above GPTQ, but the interval (−2.5 to 16.7) contains zero ... A short training variant ... (QWER-BT) instead lost 16.7 points" | QWER-CL 수치는 부록(예비). QWER-BT 는 새 설계에 없음 → DROP. 단 "가중치 변경 자체가 예산까지 달리는 출력을 만들 수 있다"(v2:340–344)는 지표 L 의 한계(위험 3)를 설명하는 데 유용 → 부록 exploratory 한 줄 |
| v2:59–61 | "The selected QWER-CL model recovers about 30% of the GPTQ accuracy gap" | DROP. "30%" 는 6.7/22.5 이며 구간이 0 을 포함 |

---

## 3. 절별 대응

| v1 절 (줄) | 새 논문에서 | 처리 |
|---|---|---|
| 초록 (21–37) | 초록 | 전면 재작성: 질문(3요인) → 설계(2모델 × 정밀도/calibration × 디코딩, 사전 등록) → 지표 L·판정 → 결과(판정 후 기입) |
| 1 서론 (40–62) | §1 | 첫 문단(42–48) 재사용·완화. 연구 질문은 v1:282–283 문장을 승격. 기여 3개로: (1) 사전 등록된 3요인 설계와 판정 규칙, (2) 두 모델에서의 판정 결과, (3) 오답 구조(H4)와 답 단위 손실 위험(보조) |
| 표 1 (64–83) | 부록 A | "Preliminary single-run observation (AIME 2025 only)" 로 |
| 2 관련 연구 (86–117) | §2 | 양자화 일반은 압축(GPTQ, AWQ, RTN). 양자화 추론 모델·토큰 증가 문단 확장. calibration 데이터 문단(H1 근거). **새 문단: 디코딩(greedy vs sampling)과 반복 루프**(H2 근거). **새 문단: 답 단위 위험·사전 등록 평가**(Redline). token-weighted 문단 → 부록 B |
| 3 배경 (120–129) | §3.2 (조건) 안 한 문단 | GPTQ 식 1개만 |
| 4 QWER-CL (132–148) | 부록 B | β=0 정의, 창·가중치 파일 출처(AS:54) |
| 5 설정 (151–167) | §4 | 두 모델, 세 calibration, 세 디코딩(samp/greedy/samp8), 벤치마크, 프롬프트(AS:26–28, AS:81–83), 답 추출(PR:29–30), seed 규칙(AS:80), 하드웨어 |
| 6.1 진단 (173–198) | 부록 A + §5 의 동기 | OpenR1 320 문단 삭제 |
| 6.2 첫 CL (200–233) | 부록 B | 그림 `weight_concentration` 은 부록 또는 삭제 |
| 6.3 재시도 (235–275) | 부록 B | 표 retry 유지 가능 |
| 7 논의·한계 (278–295) | §6 논의, Limitations 절(필수, 쪽수 제외) | |
| 8 결론 (297–301) | §7 | 재작성 |

### 새로 들어가는 것
| 항목 | 출처 | 위치 |
|---|---|---|
| H0 (모델 의존), H1 (WikiText vs self), H2 (greedy vs samp) | PR:7–9, 판정 PR:23–24, 운영 PR:36–41 | §3.1 |
| H4 (중간 정답 후 최종 오답, 오답 집중도) | PR:10, PR:25, PR:46–47 | §3.1, §5.5 |
| 길이 지표 L 과 P* | PR:13–16 | §3.3 (식 1개) |
| 판정 규칙(증가 있음/없음/판정 불가, 10% 임계, 엄격 부등호) | PR:20–22, PR:42–45 | §3.3 |
| R1-7B 붕괴 규칙과 대체 셀 | PR:26, PR:36, plan.yaml `P1_fallback` | §3.3 끝 한 문장 + 결과에서 발동 여부 |
| 보조 지표(전체 평균, 잘림, 정답당 토큰, 정확도 짝 비교) | PR:17, PR:48 | §3.3, 표 2 |
| 두 번째 모델 DeepSeek-R1-Distill-Qwen-7B | axes.yaml `models.r1q7`, 프롬프트 BOS 처리 AS:81–83 | §4 |
| WikiText-2 calibration | axes.yaml `w3/wiki`, AS:15, AS:77 | §4 |
| NuminaMath-1.5 calibration (r1q7 만) | axes.yaml `w3/numina`, AS:84–85, decision_log:11 | §4 + 부록. Lotfi et al. 규칙을 따르지 않았다고 명시 |
| greedy vs sampling, samp8 | axes.yaml `decoding`, PR:50 | §4 |
| 데이터 중복 검사 | PR:75–78, `docs/overlap_report.md` | §4 한 문장 + 부록 E |
| Redline 보조 분석(MATH-500 위험 상한, Holm, 반분할; AIME 문제별 손실) | PR:57–74, AS:94–98 | §5.6 (짧게) + 부록 |
| RTN W3 (P2) | plan.yaml P2 | 부록 C |
| W4-self | plan.yaml P0, P1 | §5.1 표 2 |

---

## 4. 재사용 가능한 이전 결과

### 4.1 파일로 뒷받침되는 v1/v2 수치

| 원고 위치 | 수치 | 파일 | 필드 |
|---|---|---|---|
| v1:25, 75; v2:25, 296–297 | BF16 77.5%, GPTQ W3 55.0% | `results/qwen3-4b_diag/evaluate/metrics.json` | `acc.bf16`, `acc.gptq` (또 `results.csv` "Acc. (%)", `qwen3-4b_v2/report/metrics.json: results."BF16/aime25".acc`, `"GPTQ W3/aime25".acc`) |
| v1:25–26, 75–76 | −22.5 [−35.0, −10.8] | 같은 파일 | `acc_drop` = 22.5; `paired.aime25.ok` = [−0.225, −0.35, −0.1083] |
| v1:26, 177 | +3.1% | 같은 파일 | `ctir` = 3.136 |
| v1:77 | 20,653 / 21,300 | `qwen3-4b_diag/evaluate/results.csv` | "Mean tok." 20652.6 / 21300.3 |
| v1:77–78 | +648 [−1128, +2473] | `evaluate/metrics.json` | `paired.aime25.ntok` = [647.7, −1128.4, 2473.3] |
| v1:79 | 잘림 18.3 / 16.7 | `results.csv` | "Trunc. (%)" |
| v1:80; 27 | 26,648 / 38,728, +45% | `results.csv` | "Tokens / solved" 26648.5 / 38727.9 (+45% 는 두 값의 비) |
| v1:192 | 방법당 120 샘플 | `qwen3-4b_v2/report/metrics.json` | `results.*.n` = 120 |
| v1:203, 216–219 | 관문 감소율 +1.0, −5.6, +6.0, +11.8, 하한>0 여부 | `qwen3-4b_cl/gate/metrics.json` | `gate.{fp,q}.{kl,bkl}.gain_pct`, `.lo` (q.kl 만 lo>0), `passed: false`, `threshold: 5.0` (또 `gate/holdout.csv`) |
| v1:212 | 32 windows per trace type | `configs/qwen3_4b_cl.json` | `n_holdout_windows: 32` (`n_holdout: 64`) |
| v1:244–247, 262–268 | KL-only dev 7.9/7.3, test 6.7/7.3, cap 6.6/5.8/4.9/6.0, uniform 0.2/0.2/−1.8/−2.8 | `qwen3-4b_retry/gate/metrics.json` | `report.{kl,cap,uniform}.{dev,test}.{fp,q}.kl.gain_pct`; `selected: "kl"`, `passed: true` (또 `gate/retry.csv`) |
| v1:264 | [2.8, 7.3], [3.2, 7.2] (×10⁻³) | 같은 파일 | `report.kl.test.fp.kl.{lo,hi}` = 0.00277/0.00730, `report.kl.test.q.kl.{lo,hi}` = 0.00317/0.00717 |
| v1:166 | A100 40GB | `qwen3-4b_cl/env/metrics.json` | `gpus` = "NVIDIA A100-SXM4-40GB" |
| v1:166–167 | vLLM 0.33.0, Transformers 5.20.2 | `qwen3-4b_cl/paper_preview/README.md` (env 표) | — |
| v2:33, 298 | QWER-CL 61.7%, mean 22,459, trunc 20.8, tok/corr 36,419 | `qwen3-4b_v2/report/metrics.json` | `results."QWER-CL (KL) W3/aime25".{acc, mean, trunc}`, `total_tok/n_correct` (또 `report/results.csv`) |
| v2:35, 299 | QWER-BT 38.3%, 25,503, 51.7, 66,529, 중앙값 = 예산 | 같은 파일 | `results."QWER-BT (KL) W3/aime25".{acc, mean, trunc, median=32768}` |
| v2:34, 308–311 | +6.7 [−2.5, 16.7]; −16.7 [−26.7, −7.5]; +1158 [28, 2333]; +4202 [2886, 5537] | 같은 파일 | `paired."... vs GPTQ W3/aime25".{acc, ntok}` (또 `report/paired.csv`) |
| v2:320–321 | +5.4% 길이, 정답당 토큰 −6.0% | 같은 파일 | `mean`, `total_tok/n_correct` 의 비 |

### 4.2 파일 필드로 뒷받침되지 않는 v1/v2 수치 (빼거나 다시 계산)

| 원고 위치 | 수치 | 상태 |
|---|---|---|
| v1:178–179 | "six problems" (BF16 4/4, GPTQ ≤1/4) | 저장 필드 없음. `qwen3-4b_diag/evaluate/{bf16,gptq}/aime25.jsonl` 에서 재계산 가능. H4 (c)로 대체 권장 |
| v1:196–197 | OpenR1 320: 53.4/51.9%, 9,119/9,865, 18.4/26.6% | 저장 필드 없음. `qwen3-4b_cl/fp_traces/fp.jsonl`, `q_traces/q.jsonl`(각 320행)에서 재계산 가능. **삭제 권장** |
| v1:224–225 | BKL 중앙값 0, 상위 1% 에 94.9%, ESS 2.7%, 최대 3,156, 중앙값 1.03 | 저장 필드 없음. `qwen3-4b_cl/divergence/div_train.pt`, `ptq_cl/weights_qwer_cl.pt` 에서 재계산(`tools/make_preprint_figures.py:66–67` 이 같은 파일을 읽지만 값을 출력하지 않음) |
| v1:248–249 | KL-only ESS 24.2%, 최대 264 | 저장 필드 없음. `qwen3-4b_retry/ptq/weights_kl.pt` 에서 재계산 |
| v1:288–290; v2:349–351 | LAQuant 12.8%, 51.2%, 63.8%, 64 samples | 외부 논문 수치. 결과 파일과 무관. 원문 재확인(needs verification) |
| v2:312–313 | 잘림 차 +4.2 [−9.2, 15.8], +35.0 [22.5, 47.5] | `report/metrics.json`·`paired.csv` 에 잘림 CI 없음 → 재계산 필요 |
| v2:319 | QWER-CL − BF16 = −15.8 [−27.5, −5.8] | 점추정은 필드 차(61.7 − 77.5)지만 CI 는 저장되지 않음 |
| v2:319–320 | 7 better / 3 worse / 20 equal | 저장 안 됨 |
| v2:321–322 | 6문제에서 11/24 vs 3 | 저장 안 됨 |
| v2:326 | QWER-BT 15 worse / 1 better | 저장 안 됨 |
| v2:327–328 | 46/58 (79.3%), 66/100 (66.0%) | 저장 안 됨 |

### 4.3 원고에 없지만 파일에 있는 관련 값 (부록 exploratory 후보, 사전 등록 밖)
- `study-qwen3-4b/c_{bf16, gptq_w3, gptq_w3_penalty, cl_kl_w3, cl_uniform_w3}/metrics.json` `summary.{aime24, aime25, hmmt25, math500}.{acc, mean_tok, trunc, tok_per_correct, mean_tok_correct}` — 5개 셀 모두 `DONE.json` 있음, jsonl 30/30/30/500행. 예: AIME 2025 `acc` = 80.8 (bf16), 60.8 (gptq_w3), 59.2 (penalty), 64.2 (cl_kl), 60.8 (cl_uniform).
- `qwen3-4b_v2/report/metrics.json: results.*.mean_correct` (정답 샘플 평균 길이: BF16 17,472, GPTQ W3 17,028) — L 과 같은 지표는 아니다(P* 제한 없음).
- `study-qwen3-4b` 의 `c_gptq_w3_generic`(WikiText calibration)은 `pending` → **이전 WikiText 평가 결과는 없다.** H1 은 완전히 새 데이터다.
- `c_gptq_w4`: 미완료(위험 5). 사용 금지.
- ACL 파일럿: `results/acl/pilot/pilot_NVIDIA_A100-SXM4-80GB.json: tok_s` = 400.0 (10요청, q4b BF16) — 체크리스트의 계산량 보고용으로만.

---

## 5. 관련 연구: 인용 현황과 공백

### 5.1 bib 에 있고 새 논문에 필요한 것
| 주제 | 키 | 파일 | 비고 |
|---|---|---|---|
| 양자화 추론 모델: 정확도 손실 | `liu2025quantizationhurts` | 둘 다 | COLM 2025. 길이 결론 확인 필요(survey:22) |
| 토큰 증가 | `lotfi2026quantizedthinklonger`, `lian2026quantizationinflates` | 둘 다 | 핵심 선행. arXiv only(verified_refs 헤더). survey:22 의 "NeurIPS 2026 oral" 은 bib 에 없음 → 쓰려면 확인 |
| 수학 추론 저비트 | `li2025quantizationmeetsreasoning` | 둘 다 | v1 미인용, 추가 권장 |
| 추론 calibration | `wang2026ayot`, `choi2026laquant`, `ruan2026recap` | 둘 다 | H1 동기 |
| 추론 QAT | `lv2026lowbitqatreasoning` | 둘 다 | 범위 밖 언급용 |
| 메모리/스케일 | `kim2025notallbits` | 둘 다 | 선택 |
| 저비트 + 실패 모드 | `alimaskina2026targeted` | references.bib **만** | verified_refs 에 없음 → needs verification. 반복 루프 언급은 H2 와 직결 |
| ParoQuant | `liang2026paroquant` | 둘 다 | Limitations |
| Overthinking | `chen2025overthinking`, `sui2025stopoverthinking` | 둘 다 | H4 ("정답 도달 후 계속 생각") 맥락. v1 미인용 |
| 테스트 시간 계산 | `snell2025scaling` | 둘 다 | 선택 |
| 모델 | `deepseek2025r1` (R1-Distill 포함), `yang2025qwen3` | 둘 다 | R1-Distill-Qwen-7B 는 R1 보고서로 인용 |
| 벤치마크 | `maa_aime`, `hendrycks2021math`, `lightman2024verify` (MATH-500 부분집합) | 둘 다 | maa_aime URL 수동 확인 필요(verified_refs 헤더) |
| 도구 | `mathverify`, `openr1`, `kwon2023vllm`, `wolf2020transformers` | wolf 는 references.bib 만 | |
| 양자화 일반 | `frantar2023gptq`, `lin2024awq`, `frantar2022obc`, `hassibi1993obs`(references 만), `frantar2025marlin`, `li2025gptaq` | | GPTQ·AWQ 외는 압축 |
| Token-weighted | `sung2025rsq`, `kim2025guidedquant`, `bao2026ratio` | **어느 bib 에도 없음**, `origin/arxiv-v1:paper/arxiv/references.bib` 에만 | 부록 B 에서 쓰면 가져오고 needs verification |

### 5.2 필요한데 bib 에 없는 것 (모두 needs verification, 서지 정보 지어내지 않음)
| 주제 | 필요 이유 | 현재 근거 |
|---|---|---|
| **Redline** (Lee et al., 2026, arXiv:2609.33887) | §5.6 보조 분석의 지표·절차 | PR:61, AS:94 (GitHub `js-lee-AI/Redline` CITATION 과 ID 일치 확인). 제목·저자 목록은 bib 미작성 |
| **NuminaMath-1.5** 데이터셋 | calibration 원천 | `AI-MO/NuminaMath-1.5` HF ID 만 있음(AS:84). 데이터셋 기술 문서 인용 필요 |
| **Lotfi et al. 의 NuminaMath calibration 프로토콜** | w3_numina 셀의 근거 | AS:84, decision_log:11: "선택 규칙은 확인하지 못했고 따르지 않음". 논문에는 "inspired by, not a reproduction of" 로 써야 함. 해당 프로토콜이 `lotfi2026quantizedthinklonger` 에 실제로 있는지 확인 필요 |
| **WikiText-2** | calibration 원천 | `Salesforce/wikitext` HF ID 만(AS:15). 원 논문 인용 필요 |
| **OpenR1-Math-220k** | self 궤적 문제 원천 | `openr1` misc 항목 있음(데이터셋 카드 수준) |
| **부트스트랩 / Clopper–Pearson / Holm** | 통계 절차 | 없음. 고전 문헌 인용 권장 |
| **NLP 유의성 검정·사전 등록** | 사전 등록 설계 정당화 | 없음 |
| **디코딩: greedy 의 반복 루프** | H2 동기 | survey:98 이 Qwen3 모델 카드가 greedy 를 권하지 않는다고 적음(모델 카드는 문헌이 아님, URL 각주로). R1 보고서의 권장 temperature 도 확인 필요 |
| **AIME 2024 데이터셋 출처** | 벤치마크 | `HuggingFaceH4/aime_2024`(AS:24). `maa_aime` 로 충분한지 결정 |
| **데이터 오염**(AIME 2024/2025 vs 모델 학습 시점) | Limitations | 없음 |
| **RTN** | P2 셀 | 별도 인용 관례 없음, GPTQ 논문의 기준선 설명으로 충분할 수 있음 |
| **CTIR 정의** | v1 의 `ctir` 필드, `\CTIR` 매크로(v1:17, 본문 미사용) | Lian et al. 의 지표(survey:22). L 과의 차이 설명에 필요 |

---

## 6. 문장 수준 수정 (v1)

| # | 줄 | 원문 | 문제 | 제안 |
|---|---|---|---|---|
| 1 | 22–23 | "whose inference cost is dominated by long chains of thought" | 근거 없는 정량 표현 | "whose inference cost grows with the length of the reasoning they generate" |
| 2 | 24–25 | "We examine which of these two effects dominates when ..." | 새 질문과 다름 | "We ask whether the length effect of 3-bit GPTQ depends on the model, the calibration data, or the decoding strategy, and fix the hypotheses, metric and decision rules before running any experiment." |
| 3 | 27–28 | "almost entirely because fewer problems are solved" | 모호한 정량어 | "Because mean length is nearly unchanged, the rise follows from the smaller number of correct answers." |
| 4 | 28–30 | "We then test whether reweighting ... repairs this damage." | "repairs" 는 결과를 함축, 방법 논문 틀 | (본문에서 삭제) 부록: "We also evaluate one token-weighted GPTQ variant from earlier exploratory work as an additional calibration condition." |
| 5 | 30–31 | "its weights were concentrated on about 3% of the calibration tokens" | ESS 를 부정확하게 바꿔 말함 | "the effective sample size of its token weights was 2.7% of the calibration tokens" (값은 재계산 후) |
| 6 | 36–37 | "This is a single-model, single-benchmark study, which we report as a diagnosis together with negative and partial results." | 범위 변경, 자기 평가형 | "We evaluate two reasoning models on AIME 2024/2025 and MATH-500 under a pre-registered protocol." |
| 7 | 42–43 | "so its serving cost is dominated by autoregressive decoding~\citep{deepseek2025r1,yang2025qwen3}" | 인용이 주장을 뒷받침하지 않음 | "so most of its generation time is spent decoding the reasoning trace token by token." (인용은 지원 문헌을 찾은 뒤) |
| 8 | 45–46 | "studies of reasoning models report sharp accuracy loss" | "sharp" 주관적 | "studies of reasoning models report accuracy losses of X points at 3 bits (Liu et al., 2025)" (원문 값 확인 후) |
| 9 | 47–48 | "it is natural to control commitment and hesitation; if it mainly produces wrong answers, reducing length will not recover them." | 검정 안 된 단정 | "length-oriented interventions such as penalising hesitation markers (Lotfi et al., 2026) are a plausible remedy only if quantization mainly lengthens correct reasoning." |
| 10 | 51 | "Our contributions are modest and empirical:" | ACL 문체 아님 | "Our contributions are:" |
| 11 | 51 | "a setting in which calibration data is already favourable" | 전제를 H1 이 검정 | "a calibration choice that prior work reports to improve low-bit accuracy (Wang et al., 2026; Choi et al., 2026)" |
| 12 | 54–55 | "the same model shows no inflation" | calibration 표본, 다른 예산 | (삭제) |
| 13 | 58–59 | "the measured divergence, not the change of calibration data, accounts for the reduction" | 단일 대조로 인과 단정 | "a uniform-weight control on the same windows did not reduce holdout KL (−1.8% and −2.8%)" |
| 14 | 60–61 | "answers read only after the end of the reasoning span" | 새 규칙과 불일치(PR:29) | "the final answer is the last \boxed{} after </think>, or in the whole output if </think> is absent; truncated outputs are wrong" |
| 15 | 102 | "Our work is closest in its measurements, but we change the weights rather than the generation process." | 방법 논문 틀 | "We do not propose a method; we test under which conditions the length effect reported by these works appears." |
| 16 | 104 | "Calibrating on reasoning traces substantially improves low-bit models" | 모호 | "Calibrating on reasoning traces has been reported to improve low-bit accuracy on math benchmarks (…)" (수치는 원문 확인 후) |
| 17 | 128 | "We use uniform asymmetric weight quantization at three bits" | W4 추가됨 | "We use asymmetric uniform weight quantization at 3 or 4 bits with group size 128" |
| 18 | 176–177 | "The increase in mean length is +3.1%, and its interval contains zero." | 백분율 CI 가 아니라 토큰 차 CI | "Mean length increases by 648 tokens (+3.1%; 95% CI −1,128 to +2,473 tokens)." |
| 19 | 178–179 | "Figure shows that the loss is concentrated: on six problems ..." | 같은 샘플로 문제를 골라 평균 회귀 | "Losses are uneven across problems (Figure X); because the problems are selected with the same samples, we treat this as descriptive." |
| 20 | 180–181 | "nearly overlapping length distributions" | 정량 없음 | "the medians differ by 834 tokens (20,254 vs 21,088) and the truncation rates by 1.7 points" (중앙값은 `qwen3-4b_v2/report/metrics.json`) |
| 21 | 198 | "it shows that inflation is not a uniform property of this model at three bits" | "shows" 과장 | (삭제) |
| 22 | 224 | "Figure~\ref{fig:weights} shows a likely cause." | 인과 추정 | "Figure X is consistent with one explanation: the weights are highly concentrated." |
| 23 | 225–226 | "The weighted Hessian is therefore determined by very few positions." | 과장 | "The weighted Hessian is therefore dominated by a small fraction of positions." |
| 24 | 247–248 | "which separates the effect of the measured weights from the change in calibration data" | 인과 과장 | "so the change of windows alone does not explain the reduction" |
| 25 | 273 | "It is a necessary condition for the method" | 입증 안 됨 | "We used it as a gate before any AIME evaluation; it is not evidence that accuracy is recovered." |
| 26 | 281–282 | "the primary damage of three-bit GPTQ on hard problems is wrong answers rather than longer outputs" | 일반화 + 결과 전 H0 | "On AIME 2025 the accuracy loss was large, while the change in mean length could not be distinguished from zero." |
| 27 | 283 | "It suggests that length control alone would not recover the lost accuracy here." | 검정 안 됨 | (삭제, 또는 부록 exploratory 로 로짓 패널티 셀 값 제시) |
| 28 | 297–301 | 결론 전체 | 방법 중심 | 판정 결과 요약(가설별 지지/비지지/판정 불가) + 보고 권고(L 과 잘림을 함께) |

문체·형식(ACL 템플릿):
- `\qwerfront`, `\affiliation`, `\contact`, `\keywords`(v1:9–13, 21)는 `acl.sty` 에 없음 → `\begin{abstract}`, 익명 저자 블록.
- `\bibliographystyle{plainnat}`(v1:313) → ACL 템플릿의 `acl_natbib`.
- `width=0.9\linewidth`(v1:184 등): 2단에서 단 폭 그림은 `\columnwidth`, 두 모델 나란한 그림은 `figure*`.
- 철자 통일: "favourable"(v1:51)·"behaviour"(v1:116) 영국식 → 한쪽으로.
- Limitations 절은 ACL 필수(쪽수 제외). Acknowledgments 는 심사본에서 제거.

---

## 7. ACL long paper 구성안 (본문 8쪽)

| 절 | 쪽 | 내용 | 표·그림 |
|---|---|---|---|
| Abstract | — | 질문, 설계(2모델 × {BF16, W3-self, W3-wiki, W4-self, (W3-numina r1q7, W3-cl q4b)} × {samp, greedy}), 지표 L·판정, 결과(판정 후) | |
| 1 Introduction | 1.0 | 동기(v1:42–48 완화), 문헌 간 긴장(Liu vs Lotfi/Lian), 질문(v1:282–283 승격), 기여 3개 | (선택) 그림 A 를 첫 쪽 teaser 로 |
| 2 Related Work | 0.75 | 양자화 추론 모델과 토큰 증가 / 추론 calibration / 디코딩과 반복 / 답 단위 위험 평가(Redline) | |
| 3 Study Design | 1.5 | 3.1 가설 H0, H1, H2, H4 (등록 문구 그대로, 커밋 해시는 익명 저장소로) · 3.2 조건과 셀(표 1: plan.yaml 등급별 셀) · 3.3 길이 지표 L, P*, 판정 규칙, R1-7B 붕괴 규칙 · 3.4 통계(부트스트랩 10,000, seed 0, 차이 CI) | **표 1**: 설계 격자 (직접 작성, 0.3쪽) |
| 4 Experimental Setup | 0.75 | 모델·프롬프트(BOS 처리, `<think>` 강제), calibration 원천 3종과 창(128×2,048), 중복 검사 결과 한 문장, 디코딩 설정(PR:50), 답 추출, 하드웨어·소프트웨어 | |
| 5 Results | 2.75 | 5.1 셀별 정확도·길이 (**표 2** = `results/tables/acl_all_cells.tex`, `table*`; **그림 A** = `results/figures/acl_figA_all.pdf`) · 5.2 H0 · 5.3 H1 · 5.4 H2 (**표 3** = `results/tables/acl_all_hypotheses.tex`) · 5.5 오답 구조 H4 + **그림 B** = `results/figures/acl_figB_all.pdf` · 5.6 보조: 답 단위 손실 위험 (**표 4** = `results/tables/risk_math500.tex`; `risk_aime.tex` 는 본문 또는 부록) | 표 2–4, 그림 A–B |
| 6 Discussion | 0.75 | Lotfi/Lian 과의 차이 해석(모델·calibration·디코딩·예산), L 이 잘림을 못 보는 점, 보고 권고 | |
| 7 Conclusion | 0.25 | | |
| (쪽수 밖) Limitations | — | 두 모델(크기·학습법 동시 차이로 "모델" 요인이 교락), GPTQ 중심, AIME 60문제의 검정력, q4b 쪽 데이터 비독립(위험 2), 오염 가능성, 속도 미측정(fake-quant), calibration 궤적 top-k 없음, greedy 1샘플, NuminaMath 선택 규칙 차이 | |
| (쪽수 밖) Ethics / Responsible NLP checklist | — | 계산량(파일럿 400 tok/s, 예상 시간은 `docs/runpod_timing.md`), AI 보조 사용 | |
| Appendix | — | A 예비 관찰(v1 표 1, v2 QWER-CL 행) · B QWER-CL KL-only 정의와 재시도 관문(표 retry) · C MATH-500, samp8, RTN 셀 · D 프롬프트 템플릿 · E 중복 검사 · F decision log(사전 등록 이후 변경 4건) · G Redline 반분할(`risk_split.tex`) · H AIME 2024 만의 L (exploratory, 위험 2) | |

배치 주의:
- `acl_report.py` 는 `--stage` 별로 `acl_<stage>_cells.tex`, `acl_<stage>_hypotheses.tex` 를 쓴다(193–221행). 논문은 `--stage all` 출력 하나를 쓰고, 미완료 셀이 "미완료"로 남지 않았는지 확인(PR:49).
- 표 2 는 7열(모델, 조건, 정확도, 평균 토큰, exp(L)−1 [CI], |P*|, 판정) × 최대 29+1행 → `table*` 와 `\small`; MATH-500·samp8·RTN 행은 부록 C 로 빼서 본문은 AIME samp/greedy 만(약 15행).
- 그림 A·B 는 `figsize=(4.6 × 모델 수, 2.8)` + 축 밖 범례(`acl_figures.py:38, 53–54`) → 두 모델이면 약 9.2인치 폭이라 ACL 본문 폭(약 6.3인치)으로 줄어 범례 글꼴 5.5pt 가 약 3.8pt 가 된다. `figure*` 로 넣고, 범례를 아래로 옮기거나 글꼴을 키우는 수정이 필요. 그림 B 는 `bench="aime"` 의 모든 셀(samp8·RTN 포함)을 한 패널에 그리므로 본문용은 samp/greedy 의 BF16·W3-self·W3-wiki 로 줄이는 것을 권함.
- 그림 A 의 점선 1.1 은 판정 임계(exp(L)−1 ≥ 0.10)와 같다 — 캡션에 명시.
