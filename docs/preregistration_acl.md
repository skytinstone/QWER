# 사전 등록: 3비트 양자화의 토큰 증가 진단 (ACL 2027, ARR 1월 사이클)

작성 2026-12-18. 이 문서는 GPU 실험 전에 고정한다. 이 문서의 커밋 이후 기준을 바꾸면 `docs/decision_log.md` 에 날짜와 이유를 남긴다.
1–3절은 작업 지시서 3절을 그대로 옮긴 것이고, 4절은 구현이 결과를 보기 전에 정해야 하는 운영 세부다.

## 1. 가설
- H0(주): 같은 프로토콜에서 W3 토큰 증가가 DeepSeek-R1-Distill-Qwen-7B에서는 나타나고 Qwen3-4B-Thinking-2507에서는 나타나지 않는다.
- H1: WikiText calibration이 자기 trace calibration보다 토큰 증가가 크다(두 모델).
- H2: greedy 디코딩이 권장 샘플링보다 토큰 증가가 크다(두 모델).
- H4: W3 오답이 일부 문제에 몰린다. "중간 정답 도달 후 최종 오답" 비율을 측정한다.

## 2. 주 길이 지표
- 문제 p마다 조건 c의 정답 샘플 평균 토큰 T_c(p)를 구한다.
- BF16과 비교 조건 모두 정답 샘플이 1개 이상인 문제 집합 P*에서
  L = log( mean_{p∈P*} T_cond(p) / mean_{p∈P*} T_BF16(p) ).
- 95% CI: P*의 문제를 단위로 한 대응 부트스트랩 10,000회, 시드 0.
- 보조 지표: 전체 평균 토큰, 잘림 비율, 정답당 토큰, 정확도(문제 단위 대응 부트스트랩).

## 3. 판정
- "증가 있음": L의 CI가 0을 제외하고 exp(L) − 1 ≥ 0.10.
- "증가 없음": L의 CI가 0을 포함하고 CI 상한의 exp(·) − 1 < 0.10.
- 그 외: "판정 불가".
- H0 지지: R1-7B "증가 있음", Qwen3-4B "증가 없음", 두 모델 L 차이의 CI(모델별 독립 부트스트랩의 차)가 0을 제외.
- H1, H2 지지: 해당 요인 사이 L 차이의 CI가 0을 제외.
- H4 정의: 추론 구간(</think> 이전, </think>가 없으면 전체)의 모든 \boxed{...}와 "answer is X" 패턴 후보 중 하나라도 math-verify로 정답과 같은데 최종 답은 오답인 샘플의 비율.
- R1-7B 붕괴 규칙: R1-7B W3-self의 AIME 정확도가 BF16의 절반 미만이면 R1-7B의 주 비교를 W4-self로 바꾸고 decision_log에 기록한다.

### 추가 규칙 (작업 지시 6.4)
- 최종 답 추출: `</think>` 가 있으면 그 뒤에서, 없으면 전체 텍스트에서 마지막 `\boxed{}` 를 읽는다(두 모델 공통, v1 `grading.final_answer` 와 같은 규칙).
  r1q7 은 `</think>` 없이 끝나는 출력이 있어 이 규칙을 명시한다. 잘린 출력(`finish_reason == "length"`)은 답과 무관하게 오답이다.

## 4. 운영 세부 (구현 규칙, 결과 전에 고정)

1. **비교 쌍**: 조건 셀 `<m>__<prec>__<calib>__<dec>__<bench>` 의 기준은 같은 모델·디코딩·벤치마크의 `<m>__bf16__none__<dec>__<bench>` 다.
   주 판정(H0–H2)은 벤치마크 `aime`(AIME 2024 30문제 + AIME 2025 30문제를 한 집합으로)에서 한다. MATH-500 은 보조 결과다.
2. **H0 의 조건**: 각 모델의 W3-self × samp × aime. R1-7B 붕괴 규칙이 발동하면 R1-7B 쪽만 W4-self × samp × aime 로 바꾼다(이때 `plan.yaml` 의 `P1_fallback` 셀을 돌린다).
   붕괴 판정의 정확도는 샘플 단위 평균 정확도(셀의 모든 샘플 중 정답 비율)다.
3. **H0 의 차이 CI**: d = L(R1-7B) − L(Qwen3-4B). 생성기 하나(`numpy.random.default_rng(0)`)에서 Qwen3-4B 의 P* 재표본 10,000개를 먼저, 이어서 R1-7B 의 10,000개를 뽑아 서로 독립인 두 부트스트랩 분포를 만들고, 같은 반복 번호끼리 뺀 차의 백분위 구간을 쓴다. 방향: d > 0 이어야 지지.
4. **H1·H2 의 차이 CI**: 모델마다 ΔL = L(A) − L(B) 를 계산한다. H1: A = W3-wiki × samp, B = W3-self × samp. H2: A = W3-self × greedy, B = W3-self × samp.
   각 L 은 같은 디코딩의 BF16 을 기준으로 한다. ΔL 은 관련된 네 셀(H1: BF16-samp, self-samp, wiki-samp / H2: BF16-samp, self-samp, BF16-greedy, self-greedy) 모두에서 정답 샘플이 1개 이상인 문제의 공통 집합에서 계산하고, 그 집합을 단위로 한 대응 부트스트랩(10,000회, 시드 0)으로 구간을 낸다.
   지지 = 두 모델 모두에서 ΔL 의 CI 가 0을 제외하고 ΔL > 0. 한 모델만 만족하면 "한 모델에서만 지지"로 따로 적는다.
5. **백분위 구간**: 부트스트랩 값 B=10,000개를 정렬해 2.5% 점 = 250번째(0부터 셈), 97.5% 점 = 9,749번째 값.
   "0을 제외" = 하한 > 0 또는 상한 < 0 (엄격한 부등호). 하한이나 상한이 정확히 0이면 0을 포함한 것으로 본다.
   "exp(L) − 1 ≥ 0.10" 은 점추정 L 로 판단한다(정확히 0.10 이면 만족). "증가 없음"의 상한 조건은 엄격한 부등호(exp(상한) − 1 < 0.10).
6. **P* 가 비거나 문제가 5개 미만**이면 L 을 계산하지 않고 "판정 불가(P* 부족)"로 적는다.
7. **H4**: 셀마다 (a) 모든 샘플 중 "추론 구간 후보 정답 & 최종 오답" 비율, (b) 오답 샘플 중 같은 비율, (c) 문제별 정확도 분포(오답이 가장 많은 상위 20% 문제가 차지하는 오답 비율)를 보고한다.
   H4 는 기술 통계이며 지지·기각 판정을 하지 않는다. 후보 추출: 추론 구간의 모든 `\boxed{…}`/`\fbox{…}`(중첩 괄호 처리), 정규식 `answer is[:\s]*` 뒤의 `$…$`, `\(…\)`, 또는 줄·마침표·쉼표 전까지의 문자열. 각 후보를 최종 답과 같은 `is_correct`(math-verify) 로 채점한다.
8. **정확도 짝 비교**: 문제별 샘플 평균 정확도의 차를 문제 단위 대응 부트스트랩(10,000회, 시드 0)으로.
9. **결과 데이터**: 모든 지표는 `results/acl/<model>/<cell>.jsonl` 에서만 계산한다. 셀의 예정 샘플이 다 차지 않았으면 보고서에 "미완료"로 표시하고 판정하지 않는다.
10. **디코딩 설정**: samp — q4b temperature 0.6, top-p 0.95, top-k 20 / r1q7 temperature 0.6, top-p 0.95, top-k 없음. AIME 4샘플, MATH-500 1샘플. greedy — temperature 0, 1샘플. samp8 — samp 와 같고 AIME 8샘플. 최대 생성 32,768 토큰.

---
사전 등록 커밋: `034fcdb27dd5cdebbfbae0e8dd0d4cf066935b0e` (2026-12-18). 이 아래로는 기준을 바꾸지 않는다. 변경은 `docs/decision_log.md` 에.

---

## 5. 보조 분석: 답 단위 손실 위험 (가설·게이트 아님)

2026-12-18 GPU 실행 전에 추가했다(`docs/decision_log.md`). 이 절의 결과로 위 H0–H4 판정이나 실행 순서를 바꾸지 않는다.

- **지표**: reference-relative risk (Lee et al., 2026, arXiv:2609.33887, "Redline"). 기준 = 같은 모델·디코딩·벤치마크의 bf16 셀.
  손실 = 기준 정답 & 후보 오답. 반대 방향(기준 오답 & 후보 정답, "이득")도 함께 보고한다.
- **MATH-500** (samp, 1샘플, 문제 단위 쌍):
  - 후보 집합 = 모델별로 samp × math500 셀이 있는 모든 양자화 구성. 현재 plan: q4b {W3-self, W3-cl, W4-self}, r1q7 {W3-self, W3-numina, W4-self}.
  - 구성별 V = 손실 문제 수, n = 500 (기준과 모든 후보에 공통으로 있는 문제 수. 완료된 셀이면 500).
    위험 점추정 V/n, Clopper-Pearson **단측** 95% 상한 = Beta(0.95; V+1, n−V) 분위수 (V = n 이면 1).
  - α ∈ {0.05, 0.10}마다 p = P[Bin(n, α) ≤ V]를 구성별로 계산하고 Holm 단계 하강(δ = 0.10)으로 통과 여부를 판정:
    p 를 오름차순(같으면 plan 순서)으로 놓고 i 번째(1부터)가 p ≤ δ/(m − i + 1) 인 동안 통과, 처음 실패에서 멈춘다.
  - 반분할 1,000회(시드 0): 생성기 `numpy.random.default_rng(0)` 하나에서 매회 `permutation(n)` 을 뽑아 앞 ⌊n/2⌋ 문제(선택 절반)와 나머지(검증 절반)로 나눈다.
    선택 절반에서 위 절차(그 절반의 n)로 통과한 구성 중 비트 수가 가장 작은 구성을 고른다(같으면 선택 절반의 V 가 작은 쪽, 그다음 plan 순서).
    검증 절반에서 고른 구성의 실제 위험(V/검증 문제 수)이 α 를 넘는 빈도를 보고한다. 통과 구성이 없는 회차 수도 따로 보고하고,
    빈도는 (a) 선택이 있었던 회차 기준, (b) 전체 1,000회 기준(선택 없음 = 기준 모델 사용 = 위반 없음) 두 가지로 적는다.
- **AIME** (samp, 60문제 × 4샘플): 보장 검정 없음. 양자화 samp × aime 셀마다 문제별 a_ref(p)·(1 − a_cand(p))의 평균과
  문제 단위 부트스트랩(10,000회, 시드 0) 95% 백분위 구간만 보고한다. 반대 방향 (1 − a_ref(p))·a_cand(p) 도 같이 적는다.
- **데이터 중복 검사**: calibration 문제(OpenR1-Math 256, NuminaMath-1.5 256)와 평가 문제(MATH-500, AIME 2024/2025)를
  정규화(소문자, `$` 제거, `\dfrac`·`\tfrac`→`\frac`, `\left`·`\right`·`\displaystyle`·간격 명령 제거, 공백 제거) 후 완전 일치, 또는
  문자 13-gram 겹침(짧은 쪽 13-gram 수 기준) ≥ 50% 로 검사한다. 걸린 calibration 문제는 빼고 같은 seed-0 순열에서 다음 문제로 채운다
  (`scripts/check_overlap.py`, 결과 `docs/overlap_report.md`).

---

## 6. Deviation 1 (2026-12-18): 주 주장 재정의

**시점.** 이 절은 영향받는 셀(q4b MATH-500 2×2, 잡음 기준선, 새 모델 셀)을 하나도 실행하기 전에 커밋한다.
이때까지 끝난 셀은 `q4b__bf16__none__samp__aime`, `q4b__bf16__none__greedy__aime` 둘뿐이며, 이 셀들의 정확도·길이는 계산하거나 열어보지 않았다.
이 절의 근거는 공개 문헌과 이전 연구(v1)뿐이다. 이 절과 1–5절이 충돌하면 이 절을 따른다. 1–5절의 H0–H4 정의는 기록으로 남기고 아래처럼 강등한다.

### 6.1 주 주장과 확증 검정
- **주 주장**: 같은 체크포인트(q4b = Qwen3-4B-Thinking-2507)에서 W3 토큰 증가는 디코딩(greedy vs 권장 샘플링)과
  calibration(자기 trace vs WikiText)에 따라 달라진다.
- **확증 검정** (q4b, MATH-500, 문제당 1샘플; 각 L 은 같은 디코딩의 BF16 셀 기준, 2절의 L):
  1. 디코딩 주효과 D = L(self, greedy) − L(self, samp)
  2. calibration 주효과 C = L(wiki, samp) − L(self, samp)
  3. 상호작용 I = [L(wiki, greedy) − L(wiki, samp)] − [L(self, greedy) − L(self, samp)]
- **문제 집합.** 기본은 6셀(BF16 samp, BF16 greedy, self samp, self greedy, wiki samp, wiki greedy) 모두에서 정답 샘플이 있는 공통 집합.
  그 크기를 보고한다. 200문제 미만이면 대비별 쌍 집합(D: BF16 samp·greedy와 self samp·greedy 4셀, C: BF16 samp와 self·wiki samp 3셀, I: 6셀)으로도 계산해
  **둘 다 확증 결과로** 보고하고, 두 방식의 결론이 다르면 그대로 적는다. 5문제 미만이면 계산하지 않는다.
- **구간과 p.** 그 집합의 문제를 단위로 한 대응 부트스트랩 10,000회(`numpy.random.default_rng(0)`, 대비마다 새로 시드), 95% 백분위 구간(정렬 후 0부터 센 250, 9,749번째).
  양측 p = min(1, 2·min(#{b≤0}+1, #{b≥0}+1)/(B+1)) (절댓값 1e-12 이하의 부트스트랩 값은 0으로 본다).
- **다중 비교.** 한 방식 안의 세 p 에 Holm 단계 하강(α = 0.05, 같은 p 는 D, C, I 순). "효과 있음" = Holm 기각.
- **주 길이 벤치마크는 MATH-500**, AIME 는 보조다.

### 6.2 판정 규칙 변경 (모든 셀의 L)
- "증가 있음": 3절과 같다(95% CI 가 0을 제외하고 exp(L) − 1 ≥ 0.10, 점추정 기준).
- **"증가 없음" = TOST**: L 의 90% 부트스트랩 구간(B=10,000 을 정렬해 0부터 센 인덱스 499와 9,499, 즉 5%·95% 분위수)이
  닫힌 구간 [−log 1.1, log 1.1] 안. 그 외는 "판정 불가".
- 코드: `qwer/acl/stats.py` 의 `ci90`, `tost_no_inflation`, `verdict_dev1`, `boot_p`, `holm`, `contrast`, `confirmatory`.

### 6.3 근거 (원문 확인 2026-12-18; 학회명은 이 문서에 쓰지 않는다)
- Lian et al. (arXiv:2606.25519): Qwen3-4B-Thinking-2507, GPTQ INT3(group 128), temperature 0 에서 CTIR +48.7%(여러 벤치마크 평균; AIME25 +19.2%).
  calibration 은 원문 7.2절 기준 "OpenR1-Math-220k 문제에 대해 대상 BF16 모델이 스스로 생성한 trace"(self-generated by the target BF16 model)다.
  calibration 샘플 수·길이는 원문에 없다. 따라서 (self, greedy) 셀은 Lian 설정의 재현(calibration 크기는 다를 수 있음)이다.
- v1(이전 단일 모델 연구): 같은 모델, 자기 trace calibration, T = 0.6 에서 AIME 2025 평균 토큰 +3.1%(95% CI 가 0 포함).
  Lian 과 v1 은 모델과 calibration 종류가 같고 디코딩이 다르다 → 디코딩 주효과 D 의 근거.
- RATIO (arXiv:2609.39801): 원본 Qwen3-4B(thinking 모드), GPTQ WikiText-2 calibration, T = 0.6. 표의 평균 길이 7.15k(BF16) → 16.61k(GPTQ-W3)
  (비율은 우리가 표 값에서 계산한 것이다). TempQuant (arXiv:2611.22128): Qwen3-4B GPTQ3(외부 체크포인트, calibration 미상), T = 0.6 에서
  길이 한도 도달 비율 2.6% → 83.7%. 이 둘은 모델 버전(원본 Qwen3-4B)과 calibration(WikiText 또는 미상)이 함께 다르다
  → (wiki, samp) 셀과 q4h 셀이 이 설정에 가깝다.

### 6.4 강등과 탐색적 표기
- 이전 H0(모델 의존)는 모델 간 이질성의 **기술**로, 이전 H1·H2 는 위 확증 검정에 흡수(AIME·r1q7 쪽은 탐색적)한다.
  H4 는 Lotfi et al.(arXiv:2606.00206) 의 "중간 정답 후 확정 실패" 비율과의 비교로 기술한다. "RL vs 증류" 해석은 쓰지 않는다.
- R1-7B 붕괴 규칙은 탐색적 기술에서만 쓴다.
- 6.1 의 세 검정 밖의 **모든 분석은 탐색적**으로 표기한다(5절 Redline 보조 분석 포함).
- 5절 Redline 후보 규칙("samp × math500 셀이 있는 모든 양자화 구성")은 그대로다. 이 절로 q4b W3-wiki samp MATH-500 셀이 생겨 q4b 후보가 4개가 된다.

### 6.5 셀 (`configs/acl/plan.yaml`)
- P0 (18): q4b MATH-500 2×2(6셀), q4b 잡음 기준선(BF16 samp2, greedy2), q4b Redline 보조(W3-cl, W4-self samp), r1q7 MATH-500
  (BF16·W3-self × samp·greedy, W3-numina samp, W4-self samp), r1q7 잡음 기준선(BF16 samp2, greedy2).
- P1 (20, 탐색적): r1q7 AIME 7셀, q4h(원본 Qwen3-4B, thinking 모드, T 0.6/top-p 0.95/top-k 20) BF16·W3-wiki·W3-self samp MATH-500,
  q4b 온도 스윕(BF16·W3-self × T 0.3·1.0, top-p 0.95, top-k 20, 1샘플), r1q1(R1-Distill-Qwen-1.5B) BF16·W3-numina samp MATH-500("증가 예상" 탐색 셀),
  q3r1(R1-0528-Qwen3-8B) BF16·W3-self × samp·greedy MATH-500(예산이 남을 때만).
- P2 (9): q4b AIME. 텍스트 저장 이전에 끝난 셀은 재실행하지 않고 "루프 지표 없음"으로 표기한다. 끝나지 않았던 셀의 레코드는
  `results/acl/_pre_text/` 로 옮겨 보존하고 P2 에서 처음부터 다시 돈다.
- P3 (실행 안 함): samp8 4셀, W3-RTN.
- samp2 = samp 와 같은 설정(셀 ID 가 달라 시드 집합이 다름). greedy2 = greedy 와 같은 설정에 vLLM `max_num_seqs` 를 같은 조건 greedy 셀의 절반으로.

### 6.6 보조 지표 (탐색적; `analysis/acl_dev1.py`)
1. CTIR 식 비율 = 문제별 전체 샘플 평균 토큰의 평균 비율 − 1 (Lian 비교용), 문제 단위 부트스트랩 95% CI.
2. 문제별 전체 샘플 평균 토큰의 log 비율의 평균. (지시서의 "제한 평균 min(T, 32768)"은 생성 상한이 32,768 이라 일반 평균과 같으므로 이 정의로 대신한다.)
3. 잘림(비종료)률과 그 차이(문제 단위 대응 부트스트랩).
4. Kaplan–Meier 중앙값(잘린 샘플을 그 길이에서 censored). 생존 함수가 0.5 이하로 내려가지 않으면 "≥ 32,768".
5. 문제별 (조건 샘플 중앙값 / 기준 샘플 중앙값)의 문제 간 중앙값.
6. 반복 루프: 출력 마지막 4,096 토큰 안에서 같은 64토큰 연속열이 겹치지 않게(시작 위치가 64 이상 떨어져) 3번 이상 나오면 loop = 1.
   생성 시점에 토큰 ID 로 계산해 레코드에 넣는다(`qwer/acl/loops.py`). 루프율 보고.
7. 루프 분해: CTIR 을 (a) 전체 샘플, (b) loop = 0 이고 잘리지 않은 샘플로 다시 계산하고 몫 = (CTIR_a − CTIR_b)/CTIR_a (CTIR_a > 0 일 때)를 보고.
   L 은 정답 샘플만 쓰므로 분해 대상이 아니다.
8. 잡음 기준선: BF16 vs BF16 rep2(samp2, greedy2)의 L, CTIR, 정확도 차, Redline 손실·이득을 모든 표에 "noise floor" 행으로.
9. 온도 스윕 곡선: T ∈ {0.3, 0.6, 1.0} 별 L, CTIR, 루프율 (Fig C).
10. TOST 판정(6.2)과 확증 검정의 Holm 결과.

### 6.7 greedy 결정성
vLLM 0.33.0 에 `VLLM_BATCH_INVARIANT` 가 있으면 temperature 0 셀(greedy, greedy2)에서 켠다(엔진 생성이 실패하면 끄고 기록).
없으면 기본 설정 그대로 두고 요청 순서(문제 순서)를 고정한다. 셀마다 `batch_invariant`, `max_num_seqs` 를 레코드에 남긴다.
어느 경우든 greedy2 로 잡음을 측정한다. 텍스트 저장 이전에 끝난 `q4b__bf16__none__greedy__aime` 은 이 옵션 없이 생성되었다(AIME 는 보조).

### 6.8 출력 보존
이 절 이후 생성되는 샘플은 텍스트를 `$ACL_WORK/texts/<model>/<cell>.jsonl.gz` 에 저장한다(git 밖, 끝난 뒤 HF 비공개 dataset 으로 올린다).

Deviation 1 커밋: `d76e356a82c4c16be99b514ba11f70ef4056f496` (2026-12-18). 구현은 그 뒤 커밋(텍스트 저장·루프·셀·지표)에 있다.

## 7. Deviation 2 (2026-12-18): 담당자 결정, 결과 확인 전

확증 셀(q4b MATH-500 2×2)은 아직 하나도 실행되지 않았다. 이 절은 재시작 전 검토 4건(수식·파이프라인·설계·정밀성)에 대한 담당자 결정이다.
구현은 이 커밋 뒤의 커밋에 있다(`qwer/acl/stats.py` judgement, `analysis/acl_dev1.py`).

### 7.1 핵심 2차 지표 (B1)
같은 D, C, I 를 CTIR 척도(전체 샘플 평균 토큰의 log 비, 루프·잘림 포함)로 계산하고, L 과 별도의 Holm 가족(3개, α=0.05)으로 검정한다.
이유: L 의 최소 검출 효과(D 약 +24%)가 Lian et al. AIME25 greedy +19.2% 보다 크고, 선행 연구 지표와 비교할 수 있어야 하며, 오답·잘림 효과는 CTIR 에서만 보인다.

### 7.2 효과 인정과 해석 (B2, B6)
- 효과 인정(척도별, 대비별): (a) Holm 후 유의, (b) |점추정| > 잡음 바닥, (c) 공통 6셀 집합에서 유의.
  잡음 바닥 = 같은 디코딩의 |L(BF16 rep2 대 BF16)| (CTIR 은 |log(1+CTIR)|). C 는 samp 바닥, D·I 는 두 디코딩이 모두 들어가므로 max(samp, greedy) 바닥.
- 집합 일치: 공통 6셀 집합이 우선이다. 대비별 집합(D 4셀, C 3셀)은 항상 계산하고, Holm 결론이나 부호가 다르면 "불일치"로 보고하며 주장하지 않는다(6.1 의 "공통 집합 < 200 일 때만" 조건을 대체).
- 지표 일치: L 과 CTIR 이 같은 부호로 둘 다 인정 → 강한 주장, 하나만 → 지표를 명시한 약한 주장, 부호 반대 → "불일치", 주장 안 함.
- 해석표: D 만 양(+)으로 주장 → 디코딩 주도 / C 만 → calibration 주도 / 둘 다 → 둘 다 기여(I 가 주장되면 상호작용 서술) /
  둘 다 아님 → 검출 불가, 그리고 q4b W3-self samp 의 L 이 TOST 동등(6.2)이면 "q4b 권장 프로토콜에서 증가 없음"으로 범위를 한정한다.
  음(−)으로 인정된 대비는 해석표 밖으로 그대로 보고한다.
- I 비유의를 "상호작용 없음"으로 쓰지 않는다.

### 7.3 잡음 기준선 (B3)
greedy2 의 max_num_seqs = 16 (greedy 256). BF16 greedy 대 greedy2 의 텍스트 일치(완전 일치 비율, 첫 분기 위치)를 함께 보고한다.

### 7.4 calibration 반복 (B4, 조건부)
q4b `w3__self_s1`, `w3__wiki_s1` × samp × MATH-500 (calibration 시드 1: self 는 궤적 샘플링 시드 crc32(id)+1 로 새 궤적과 창 시드 1, wiki 는 창 시드 1). 탐색적.
반복은 새 구성이 아니므로 5절 Redline 후보에 넣지 않는다.

### 7.5 표기 (B5)
Lian et al. 설정은 "근접 설정", r1q1 은 "소형 모델 탐색", 강등된 H0–H2 는 부록의 탐색 결과로 보고한다.

### 7.6 절단 순서 (B7)
예산 상한에 닿으면 먼저 자르는 순서: q3r1 → q4b AIME w4/cl → r1q7 AIME wiki → r1q1 → T=0.3 → 7.4 시드 반복 → T=1.0 (`plan.yaml cut_order`, `ACL_CUT_LEVEL`).
실행 순서도 이 우선순위를 따른다(각 셀의 calibration·양자화를 그 셀 평가 직전에 한다).

### 7.7 새 모델 스모크 (B9)
q4h, r1q1, q3r1 은 본 셀 전에 BF16 samp 설정으로 MATH-500 앞 10문제를 생성한다. 형식 오류율(잘리지 않았는데 `</think>` 가 없거나 그 뒤에 `\boxed{}` 가 없는 비율)이 5% 를 넘으면 그 모델 셀을 중단하고 보고한다.
잘림은 형식 오류로 세지 않고 따로 보고한다(길이 상한은 형식 문제가 아님). 스모크 결과에는 정답 여부를 기록하지 않는다.

### 7.8 기타
greedy batch-invariant 기본 끔, max_num_seqs 고정, 두 Pod A100 80GB 통일(6.7 변경, decision_log). 텍스트는 일반 jsonl(6.8 의 `.gz` 변경).
