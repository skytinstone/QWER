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

## 8. Deviation 3 (2026-12-20): 2차 확증 실험, 출력 생성 전 고정

맹검 해제(2026-12-19) 뒤에 정했지만, 아래 다섯 셀은 이 커밋 시점에 하나도 생성되지 않았다. 따라서 이 절의 검정은
새 데이터에 대한 확증 검정이다. 1차 확증 검정(7절)의 판정은 바꾸지 않는다. 동기: 사후 분석(decision_log 2026-12-20)에서
본 보정 데이터 효과·반성 구간 패턴이 다른 모델 계열과 보정 데이터의 중간 비율에서도 성립하는지.

### 8.1 셀 (`configs/acl/plan.yaml` P5; MATH-500, 권장 샘플링, 1샘플, 32k 예산; 다른 설정은 1차와 같음)
- `r1q7__w3__wiki__samp__math500` (R1-7B, WikiText 보정, 시드 0 창)
- `q4b__w3__mix25|mix50|mix75__samp__math500`: 128개 창 중 WikiText 창 32/64/96개(시드 0 WikiText 창의 앞부분) +
  self 창 96/64/32개(시드 0 self 창의 앞부분). 두 창 집합은 이미 무작위 추출이고 GPTQ 는 창 순서와 무관하다.
- `q4b__w3__rtn__samp__math500` (보정 없는 반올림, 기술 통계만)
기준(BF16 samp, W3-self, W3-wiki 시드 0)은 이미 있는 셀을 쓴다.

### 8.2 검정 (`analysis/acl_study2.py`)
- **T1 (보정 효과 재현, 두 번째 모델 계열):** R1-7B 에서 C' = L(W3-wiki) − L(W3-self), BF16·self·wiki 세 셀의 공통 P*.
- **T2 (용량-반응):** Qwen3-4B-Thinking 에서 WikiText 비율 f = 0, .25, .5, .75, 1 (self, mix25, mix50, mix75, wiki)에 대한
  L 의 최소제곱 기울기 Σ c_f L_f, c = (−0.8, −0.4, 0, 0.4, 0.8). 여섯 셀(BF16 포함) 공통 P*.
- **T3 (반성 구간):** 새 다섯 셀 중 기존 판정 규칙(6절)으로 '증가 있음'인 셀마다 구간 수 항 L_seg (사후 분석과 같은
  표지 목록·구간 정의, `qwer/acl/textfeat.py`; 바꾸지 않는다). 교집합-합집합: 추정 = 최소값, p = 최대 p.
  그런 셀이 없으면 T3 은 '해당 없음'이고 Holm 은 T1, T2 로만 한다.
- p 는 대응 부트스트랩 양측 p(B = 10,000, 시드 0), 계산된 검정들에 Holm(α = 0.05). **주장 = Holm 기각 + 추정 > 0.**
  잡음 바닥·두 척도 규칙은 이 절에 적용하지 않는다(사전에 정한 단순 규칙). 기각되지 않은 검정은 효과 없음의 증거가 아니다.
- 셀 하나라도 끝나지 않으면 그 셀을 쓰는 검정은 보고하지 않고 이유를 적는다(부분 결과로 대체하지 않는다).

### 8.3 기술 (검정 밖)
RTN 셀의 L·정확도, 새 설정들의 teacher-forced KL 과 WikiText PPL(사후 분석 (M)과 같은 절차), 새 셀의 분해(그림 H 형식).

## 9. Deviation 4 (2026-12-28): 보정 성질 분리와 벤치마크 확장, 출력 생성 전 고정

맹검 해제(2026-12-19) 뒤에 정했지만, 아래 셀은 이 커밋 시점에 하나도 생성되지 않았다(보정 창·양자화 모델도 없음). 따라서 이 절의
검정은 새 데이터에 대한 확증 검정이다. 1차(7절)·2차(8절) 확증 판정은 바꾸지 않는다. 동기: 내부 검토(2026-12-27)의 공통 지적
두 가지. (a) 보정 데이터는 형식(chat 템플릿·`<think>`)·내용(수학)·작성자(자기 모델)의 묶음이라 무엇이 길이를 바꾸는지 모른다.
(b) 확증 결과가 MATH-500 하나에만 있다. 모델은 모두 Qwen3-4B-Thinking-2507, 그 밖의 설정(GPTQ W3/W4 g128, damp 0.01,
128×2048 창, vLLM 0.33, 32k 예산, 권장 샘플링)은 1차와 같다.

### 9.1 셀 (`configs/acl/plan.yaml` P6·P7·P8, 실행 `runpod/dev4.sh`)
- **P6 (E1 draw 0 + E2):** `q4b__w3__{r1trace, wikithink, human, selfchat}__samp__math500`, `q4b__w4__wiki__samp__math500`.
- **P7 (벤치마크 확장):** GSM8K(openai/gsm8k main test 1,319문제)와 GPQA-Diamond(198문제, 보기 4개를 문제 ID 로 섞은 객관식,
  `qwer/grading._gpqa`) 각각 BF16·W3-self·W3-wiki × samp·greedy 2×2. 문제당 샘플: GSM8K samp 1, GPQA samp 4(AIME 와 같은 이유),
  greedy 는 둘 다 1. 양자화 모델은 MATH-500 셀과 같은 것(`q4b__w3__self`, `q4b__w3__wiki`)을 쓴다.
  GPQA 문제 원문과 생성 텍스트는 git 에 올리지 않는다(데이터셋 요청). 결과 jsonl 에는 보기 글자만 남는다.
- **P8 (E1 draw 1):** `q4b__w3__{r1trace, wikithink, human, selfchat}_s1__samp__math500`.
- 기준 셀은 이미 있는 것을 쓴다: BF16 samp, W3-self·W3-wiki draw 0–4(MATH-500 samp), W4-self.

### 9.2 E1 보정 소스 (`qwer/acl/calib4.py`, `configs/acl/axes.yaml` calib_sources)
| 소스 | 형식 | 내용 | 작성자 | 정의 |
|---|---|---|---|---|
| wiki (기존) | 평문 | 일반 | 사람 | WikiText-2 train |
| **human** | 평문 | 수학 | 사람(참고 해설) | OpenR1-Math-220k(openr1 부분집합과 같은 revision)의 `solution`(NuminaMath-1.5 참고 해설). "문제\n\n해설" |
| **wikithink** | 템플릿 + `<think>` | 일반 | 사람 | self 와 같은 문제·같은 q4b 프롬프트, 응답 자리에 WikiText 토큰. 문제별 길이 = v1 self 궤적 길이, 잘리지 않은 궤적은 90% 지점에 `\n</think>\n\n` |
| **r1trace** | 템플릿 + `<think>` | 수학 추론 | DeepSeek-R1 | 같은 데이터셋의 `generations[0]`, self 와 같은 문제 순서·같은 q4b 프롬프트(맨 앞 `<think>` 제거) |
| self (기존) | 템플릿 + `<think>` | 수학 추론 | 자기 모델 | v1 창 |
| **selfchat** | 템플릿 + `<think>` | 일반 대화 | 자기 모델 | UltraChat 첫 턴 프롬프트 1,024개(`configs/subsets/ultrachat_1024.json`, 수학·코드 표지 제외 규칙은 `tools/make_ultrachat_subset.py`)에 대한 q4b 궤적. 생성 설정은 openr1 궤적과 같음, 프롬프트 접미사 없음 |
- 창: 항목(토큰 + eos)을 정해진 순서로 이어 붙이되 **항목 ≥ 256 이고 스트림 ≥ 1,000,000 토큰**이 될 때까지(openr1 부분집합
  256문제가 먼저, 모자라면 같은 seed-0 순열의 다음 문제). 그 스트림에서 기존과 같은 128 × 2,048 무작위 창(시드 0 + draw).
  참고: v1 self 스트림 약 2.56M, WikiText 약 2.4M 토큰. 128 창 = 262k 토큰이라 1M 이상이면 창 겹침이 작다. 쓴 항목 목록과
  스트림 길이는 `results/acl/calib/q4b_<source>.json` 에 남는다.
- draw 1: 창 시드 1. selfchat 은 궤적 샘플링 시드도 crc32(id) + 1(self 반복과 같은 규칙), wikithink 는 WikiText 시작 위치를
  1,000,003 토큰 옮긴다. r1trace·human 은 같은 텍스트에서 창만 바뀐다.

### 9.3 검정 (`analysis/acl_dev4.py`, 합성 데이터 시험 `tests/acl/test_dev4.py`)
L 은 2절 정의(같은 디코딩 BF16 대비, P* 위 정답 샘플 평균 토큰 비의 로그). 대비마다 그 대비에 들어가는 셀 전부(BF16 포함)의
공통 P*, 문제 단위 대응 부트스트랩(B = 10,000, 시드 0, `stats.boot_p` 양측 p).

**(B) 벤치마크 확장, 검정 네 개에 Holm(α = 0.05).**
- C_b = L(W3-wiki) − L(W3-self) (samp; BF16 samp·self samp·wiki samp 공통 P*), b ∈ {GSM8K, GPQA}. **주장 = 기각 + 추정 > 0.**
- D_b = L(W3-self greedy, BF16 greedy 대비) − L(W3-self samp, BF16 samp 대비) (네 셀 공통 P*). **주장 = 기각**(부호를 함께 보고).
- 상호작용 I 와 CTIR 은 기술.

**(E) 보정 성질, 검정 다섯 개에 Holm(α = 0.05).** 여러 draw 가 있는 설정은 L 의 draw 평균(같은 공통 P* 위).
- E_F 형식 = L(wikithink) − L(wiki); E_K 내용 = L(human) − L(wiki); E_A 작성자 = L(r1trace) − L(self);
  E_S 비수학 self 생성 = L(selfchat) − L(self); E_W4 = L(W4-wiki) − L(W4-self).
- self·wiki 는 draw 0–4(다섯 개), arm 은 draw 0, W4 는 각 하나.
- **draw 규칙:** 2026-12-31 12:00 KST 까지 P8 네 셀이 모두 끝나면 arm = draw 0·1 평균, 하나라도 못 끝나면 네 arm 모두 draw 0 만.
  최종 분석은 P6–P8 이 모두 끝난 때와 이 시각 중 이른 때에 한 번 돌린다(`--draws auto`).
- **주장 = Holm 기각 + |추정| > δ.** 부트스트랩은 문제 표본만 반영하고 보정 draw 간 변동은 반영하지 않으므로,
  δ = 1.96 · σ · √(1/n_a + 1/n_r) 를 둔다(n = 두 항의 draw 수). σ = 0.0778 은 출력 전에 고정한 값으로, 기존 MATH-500 samp
  draw 0–4 의 L(각 셀 자기 P*): self −0.086, +0.117, −0.033, +0.064, +0.108 (SD 0.0897), wiki +0.536, +0.623, +0.514,
  +0.510, +0.447 (SD 0.0636) 의 합동 SD. 따라서 δ = 0.167 (arm 1 draw 대 기준 5 draw), 0.128 (2 대 5), 0.216 (W4, 1 대 1).
- 기각되지 않았거나 δ 를 넘지 못한 대비는 효과 없음의 증거가 아니다(동등성 주장은 하지 않는다).

### 9.4 기술 (검정 밖)
- 위치 π_a = (L_a − L_self)/(L_wiki − L_self) (E1 셀 전부의 공통 P*, draw 평균, 부트스트랩 구간). 이름은 π < 1/3 "self 쪽",
  > 2/3 "wiki 쪽", 그 사이 "중간"(기술용 이름이며 주장이 아니다).
- 다른 작성자 네 설정의 형식 × 내용 2×2: 형식 주효과 ½[(wikithink − wiki) + (r1trace − human)], 내용 주효과
  ½[(human − wiki) + (r1trace − wikithink)], 상호작용 (r1trace − human) − (wikithink − wiki).
- 셀별 정확도·Δacc·CTIR·잘림, 보정 스트림 정보, 새 설정의 teacher-forced KL·WikiText PPL(사후 분석 (M)과 같은 절차, probe.sh).
  M1(KL 이 L 을 예측)의 표본 밖 점검으로 새 설정의 KL–L 순위를 기술한다(n 이 작아 검정하지 않음).

### 9.5 해석 (결과 전에 정한 대응)
| 결과 | 원고에 쓸 해석 |
|---|---|
| E_A 주장 없음, r1trace 가 self 쪽 | 자기 생성은 필요 없다. 강한 추론 모델의 궤적이면 된다 |
| E_A 주장, 추정 > 0 | 자기 생성이 중요하다(자기 궤적 보정의 길이 차원) |
| E_F 주장, 추정 < 0 | 템플릿·`<think>` 형식만으로 증가가 준다. wikithink 가 self 쪽이면 형식으로 충분하다 |
| E_F 주장 없음 | 형식만으로는 부족하다 |
| E_K 주장, 추정 < 0 | 추론 형식 없는 수학 텍스트로도 증가가 준다 |
| E_K 주장 없음 | 도메인 텍스트만으로는 부족하다 |
| E_S 주장, 추정 > 0 | 자기 생성이어도 수학 내용이 필요하다 |
| E_S 주장 없음, selfchat 이 self 쪽 | 자기 생성이면 도메인과 무관하다 |
| E_W4 주장, 추정 > 0 | 배포 비트폭(4비트)에서도 보정 데이터가 길이를 바꾼다 |
| E_W4 주장 없음 | 효과를 3비트 범위로 한정해 쓴다 |
| C_b 주장 (b 별) | 보정 효과가 그 벤치마크에서 재현된다. 주장 없는 벤치마크는 그대로 적는다 |
| D_b 주장 (b 별) | 디코딩 효과를 부호와 함께 그 벤치마크 범위로 적는다(MATH-500 결론의 범위를 벤치마크별로 한정) |

### 9.6 운영
- 셀이 덜 끝나면 그 셀을 쓰는 검정은 보고하지 않고 이유를 적는다(부분 결과로 대체하지 않는다).
- 시간이 모자라면 빼는 순서: P8 전체 → GPQA greedy → GSM8K greedy → GPQA samp → selfchat. 빠진 셀의 검정은 "계산 안 됨".
- 기존 분석(`analysis/acl_mech.py` 등)의 표·그림에는 이 절의 셀을 넣지 않는다(`is_dev4`). 이 절의 결과는 `acl_dev4.py` 산출물에만.
- 보충(2026-12-28, 이 절의 출력 생성 전): 예외는 두 표뿐이다. 본문 주 결과 표(`analysis/acl_main_table.py` → `main_results.tex`)와 선행 보고 대조 표(`analysis/acl_reanalysis.py` → `lian_reconcile.tex`)에는 완료된 셀의 정확도와 BF16 대비 길이 변화(구간 포함)를 서술 통계로만 싣는다. 검정·Holm·주장 판정은 `acl_dev4.py` 산출물에서만 하며, 두 표의 수치로 (B)·(E) 의 주장을 대신하지 않는다.
- 기존 양자화 모델(`q4b__w3__self`, `q4b__w3__wiki`, `q4b__w4__self`)이 볼륨에 없으면 git 의 같은 창으로 다시 만들고 결정 기록에 적는다.

## 10. Deviation 5 (2026-12-28): 양자화기 일반성, draw 수준 디코딩, R1-7B draw 1, 메커니즘, 출력 생성 전 고정

이 절의 셀은 이 커밋 시점에 하나도 생성되지 않았다(AWQ 양자화 모델·R1-7B draw 1 궤적도 없음). Deviation 4(9절)의 셀도
아직 생성 전이며, 두 절은 한 번에 실행한다. 1차(7절)·2차(8절)·Deviation 4(9절)의 판정은 바꾸지 않는다.
동기: 내부 검토(2026-12-27)에서 9절이 다루지 않은 요청. (a) 결과가 GPTQ 에만 해당하는지(리뷰어 A 1순위, C),
(b) 디코딩·상호작용 판정이 draw 0 하나에서 나왔다(B), (c) 2차 확증 T1(R1-7B)이 draw 하나다(C), (d) 보정 데이터가
길이를 바꾸는 경로(C), (e) 서빙 비용 수치가 없다(A, B, C). 그 밖의 설정(32k 예산, 권장 샘플링, vLLM 0.33, A100 80GB)은 1차와 같다.

### 10.1 셀 (`configs/acl/plan.yaml` P9·P10·P11, 실행 `runpod/dev4.sh`)
- **P9 (양자화기):** `q4b__a3__self__samp__math500`, `q4b__a3__wiki__samp__math500`. precision `a3` = AWQ W3 g128(10.2).
  창은 GPTQ draw 0 과 같은 것(self = v1 창, wiki = WikiText 시드 0 창).
- **P10 (draw 수준 디코딩):** `q4b__w3__{self, wiki}_s{1, 2}__greedy__math500`. 양자화 모델은 MATH-500 samp draw 1·2 와 같은
  설정이다. 볼륨에서 지워졌으면 git 의 같은 창으로 다시 만든다(GPTQ 는 창이 같으면 부동소수점 합 순서 차이 말고는 같다;
  다시 만들었는지는 결과에 남는다). draw 0 의 greedy 셀은 1차 확증 셀이다.
- **P11 (R1-7B draw 1):** `r1q7__w3__{self, wiki}_s1__samp__math500`. 규칙은 q4b draw 1 과 같다: self 는 같은 256문제에서
  궤적 시드 crc32(id) + 1 로 새 궤적을 만들고 창 시드 1, wiki 는 창 시드 1.
- 기준 셀은 이미 있는 것: q4b BF16 samp·greedy, W3-self·W3-wiki draw 0–4(samp), draw 0(greedy), R1-7B BF16·W3-self·W3-wiki draw 0.

### 10.2 AWQ 정의 (`qwer/quant.awq`, `awq_clip`)
- 스케일 탐색(Lin et al., 2024): 입력 채널 스케일 s = mean|x|^a / √(max·min), a ∈ {0, 0.05, …, 1}. Q = RTN(W·diag(s))·diag(s)⁻¹
  (비대칭 g128). 목적 함수는 출력 재구성 오차 tr(D H Dᵀ), H = 보정 입력의 2차 모멘트.
- 클리핑 탐색(AutoAWQ auto_clip 과 같은 격자): 고른 스케일에서 (행, 그룹)마다 최대 절대값을 (1 − i/20) 배, i = 0..9 로 줄여 자르고
  RTN, 그 그룹의 출력 오차 d_g H'_gg d_gᵀ (H' = diag(1/s) H diag(1/s)) 가 가장 작은 i. q_proj·k_proj 는 클리핑하지 않는다.
- 원 구현과의 차이(기록): 입력을 공유하는 선형층(q/k/v 등)도 따로 탐색한다. 앞 층을 양자화한 상태로 다음 층 입력을 만든다
  (GPTQ 와 같은 순차 방식). 가짜 양자화(역양자화 값을 BF16 로 저장)이고 라이브러리(AutoAWQ)가 아닌 자체 구현이다.
  보정 창 수·길이(128 × 2,048)는 GPTQ 와 같게 둔다(원 논문 기본값 128 × 512 와 다르다).

### 10.3 검정 (`analysis/acl_dev5.py`, 합성 데이터 시험 `tests/acl/test_dev5.py`)
L·공통 P*·부트스트랩은 9.3 과 같다(B = 10,000, 시드 0). 검정 다섯 개에 **Holm(α = 0.05)**. σ = 0.0778(9.3 에서 고정).
| 검정 | 정의 | 주장 |
|---|---|---|
| Q_C | L(AWQ-wiki) − L(AWQ-self) | 기각 + 추정 > δ(1,1) = 0.216 |
| Q_dC | Q_C − C̄_GPTQ, C̄_GPTQ = draw 0–4 의 L(wiki_d) − L(self_d) 평균 (셀 12개 공통 P*) | 기각 + \|추정\| > δ_Q = 1.96σ√(1 + 1 + 1/5 + 1/5) = 0.236 |
| G_D | ⅓ Σ_{d=0,1,2} [L_greedy(self_d) − L_samp(self_d)] (같은 디코딩 BF16 대비) | 기각 + 모든 draw 의 추정 부호 같음 |
| G_I | ⅓ Σ_d [(L_g − L_s)(wiki_d) − (L_g − L_s)(self_d)] | 기각 + 모든 draw 의 추정 부호 같음 |
| R_C | ½ Σ_{d=0,1} [L(wiki_d) − L(self_d)] (R1-7B, MATH-500 samp) | 기각 + 추정 > δ(2,2) = 0.152 |
- G_D·G_I: draw 2 의 셀이 마감까지 끝나지 않으면 draw 0·1 의 평균으로(규칙 같음). draw 1 이 없으면 계산하지 않는다.
  주장이 없을 때 90% 구간이 [−log 1.1, log 1.1] 안이면 "draw 평균 ±10% 안"이라고 적는다(Deviation 1 TOST 와 같은 여유).
- R_C 의 δ 는 q4b 에서 잰 σ 를 쓴다(R1-7B 의 draw 간 SD 는 모른다; 이 가정을 본문에 적는다).
- 주장이 없는 검정은 효과 없음의 증거가 아니다(G 의 ±10% 기술만 예외).

### 10.4 기술 (검정 밖)
- AWQ 셀: 정확도·Δacc·CTIR·잘림, teacher-forced KL·WikiText PPL(사후 분석 M, probe.sh), 층별 고른 스케일 지수(QUANT_DONE).
- draw 별 D_d·I_d·greedy C_d, R1-7B draw 별 C_d.
- **메커니즘 측정 v2** (`qwer/acl/probe.run_v2`, results/acl/probe2): 사후 분석 M 과 같은 BF16 추적 64개(16,384 토큰까지)를
  teacher forcing. 응답 토큰마다 BF16 다음 토큰 엔트로피 H_b 를 구간(낮음 < 0.1 ≤ 중간 < 1.0 ≤ 높음, nats)으로 나눠
  (i) KL(BF16‖Q) 중 높은 엔트로피 위치의 몫, (ii) 경계 위치(직전 토큰에 줄바꿈이 있거나 . ? ! 로 끝남)에서 재검토 첫 토큰
  집합(디코딩하면 공백·대소문자 무시하고 wait, hmm, hmmm, alternatively)에 주는 확률 질량의 로그 비 log(p_Q/p_BF16),
  (iii) 같은 로그 비를 경계 중 높은 엔트로피 위치에서. 64개 추적의 모든 응답 토큰을 모은 합(토큰 가중).
  대상과 순서(사전 고정): q4b W3 self, wiki, r1trace, wikithink, human, selfchat, AWQ self·wiki, W4 self·wiki, 혼합 25·50·75%,
  RTN, R1-7B W3 self·wiki, Qwen3-4B-H W3 self·wiki. q4b 설정 안에서 각 지표와 L(MATH-500 samp) 의 Spearman ρ 를 기술한다
  (n 이 작아 검정하지 않는다). 1차 사후 분석 M1(KL 이 L 을 예측)의 표본 밖 점검을 겸한다.
- **첫 정답 후보 뒤 추론** (`qwer/acl/textfeat.run_v2`, results/acl/textstats2): 추론 구간의 답 후보(\boxed{}·"answer is X",
  scoring 과 같은 규칙)를 등장 순서로 보고 정답인 첫 후보의 끝 위치. BF16 과 그 설정이 모두 맞힌 문제의 sample 0 에서
  추론 글자 수를 첫 정답 전·후로 나누고, BF16 대비 늘어난 추론 중 첫 정답 뒤에서 늘어난 몫을 기술한다.
- **서빙 비용 모델**: 바이트/정답 = Σ_샘플 [n·W/배치 + KV·n(n+1)/2] / 정답 샘플 수. n = 생성 토큰, W = 가중치 바이트
  (BF16 16비트, W3·AWQ-W3 3.25비트, W4 4.25비트 = g128 의 scale·zero 포함, 묶인 임베딩은 BF16), KV = 2·층·KV 머리·머리 차원·2바이트
  (Qwen3-4B: 147,456 바이트/토큰), 프롬프트 길이 0(디코딩 하한). 배치 1·256, BF16 = 1 로 나눈 값. 기존 셀(BF16·W3-self·W3-wiki·
  W4-self, samp·greedy)에도 같은 식을 쓴다.

### 10.5 해석 (결과 전에 정한 대응)
| 결과 | 원고에 쓸 해석 |
|---|---|
| Q_C 주장, Q_dC 주장 없음 | 보정 데이터 효과가 AWQ 에서도 비슷한 크기로 나타난다(양자화기 일반성) |
| Q_C 주장, Q_dC 주장(추정 < 0) | AWQ 에서도 나타나지만 GPTQ 보다 작다 |
| Q_C 주장 없음, Q_dC 주장(추정 < 0) | AWQ 는 보정 데이터에 덜 민감하다: GPTQ 의 오차 보정이 보정 분포를 따라가는 것이 원인 후보 |
| 둘 다 주장 없음 | 판정 불가로 적는다 |
| G_D 주장 | 디코딩 효과가 draw 에 걸쳐 같은 방향이다(부호와 함께). MATH-500 의 "디코딩 효과 없음" 서술을 고친다 |
| G_D 주장 없음, ±10% 안 | draw 평균으로도 MATH-500 디코딩 효과가 ±10% 안이다 |
| G_I 주장 | 상호작용이 draw 에 걸쳐 같은 방향이다 |
| R_C 주장 | R1-7B 의 보정 효과가 draw 두 개 평균으로도 draw 간 여유를 넘는다 |
| R_C 주장 없음 | T1 결과를 draw 하나의 결과로 한정해 쓴다 |

### 10.6 운영
- 셀이 덜 끝나면 그 셀을 쓰는 검정은 보고하지 않고 이유를 적는다(부분 결과로 대체하지 않는다). 최종 분석은 P6–P11 이 모두
  끝난 때와 2026-12-31 12:00 KST 중 이른 때에 한 번 돌린다(9절과 같은 시각).
- 시간이 모자라면 빼는 순서: P11 → P10 draw 2 → 메커니즘 v2 의 뒤쪽(혼합·RTN·다른 모델) → P10 draw 1. P9 는 빼지 않는다.
- 기존 분석(`analysis/acl_mech.py`, `acl_reanalysis.py`)의 표·그림에는 P6 이후 등급에만 있는 셀·설정을 넣지 않는다
  (`is_late_cell`, `is_late_prefix`). 이 절의 결과는 `acl_dev5.py` 산출물에만 쓴다.
- 디스크: P10 양자화 모델 네 개는 그 셀이 끝나고 사후 측정(M)이 있으면 지운다(`run_acl.py prune P10`).

## 11. Deviation 6 (2026-12-28): AIME 디코딩 효과의 draw 반복, 출력 생성 전 고정

이 절의 셀(P12)은 이 커밋 시점에 하나도 생성되지 않았다. 1차(7절)·2차(8절)·Deviation 4(9절)·Deviation 5(10절)의 판정은
바꾸지 않는다. 동기: AIME 에서 greedy 가 W3-self 를 늘린다는 결과(원 H2 충족, 탐색)는 draw 0 하나에서 나왔다. 이 대비 D 는
같은 가중치를 두 디코딩으로 비교하므로 draw 의 주효과는 상쇄되지만, draw 와 디코딩의 상호작용은 모른다. 9·10절은 AIME 의
draw 반복을 다루지 않는다(10절 G_D 는 MATH-500). 그 밖의 설정(32k 예산, 권장 샘플링, vLLM 0.33, A100 80GB)은 1차와 같다.

### 11.1 셀 (`configs/acl/plan.yaml` P12, 실행 `runpod/dev4.sh`)
- **P12:** `q4b__w3__self_s{1, 2}__{greedy, samp}__aime` (AIME 2024 + 2025, 60문제; samp 문제당 4샘플, greedy 1샘플).
  양자화 모델은 MATH-500 samp draw 1·2 및 P10 과 같은 것(`q4b__w3__self_s1`, `q4b__w3__self_s2`; 창은 git).
  P12 가 끝날 때까지 `run_acl.py prune` 은 이 두 모델을 지우지 않는다(계획 셀이 남아 있으면 지우지 않는 규칙).
- 기준 셀은 이미 있는 것: q4b BF16 AIME samp·greedy, W3-self draw 0 AIME samp·greedy.

### 11.2 검정 (단일, α = 0.05)
- **A_D** = ½ Σ_{d=1,2} [L_greedy(self_d) − L_samp(self_d)] (각 L 은 같은 디코딩의 BF16 대비). P12 네 셀과 BF16 두 셀,
  여섯 셀 공통 P*, 문제 대응 부트스트랩(B = 10,000, 시드 0), 양측 p 는 9.3 과 같은 식.
- **주장** = 기각 + draw 1·2 의 추정(각 draw 의 L_greedy − L_samp) 부호가 같음.
- draw 0 은 이미 보고된 탐색 결과이므로 검정에 넣지 않는다. draw 0·1·2 의 평균과 draw 별 값은 기술로만 보고한다.
- 주장이 없을 때 90% 구간이 [−log 1.1, log 1.1] 안이면 "새 draw 평균으로 ±10% 안"이라고 적는다.
  주장이 없는 검정은 효과 없음의 증거가 아니다(이 ±10% 기술만 예외). 같은 대비의 CTIR 척도는 기술.
- draw 2 의 두 셀이 최종 분석 시각까지 끝나지 않으면 A_D 를 계산하지 않는다(draw 1 만으로 대체하지 않는다).

### 11.3 해석 (결과 전에 정한 대응)
| 결과 | 원고에 쓸 해석 |
|---|---|
| A_D 주장 | AIME 에서 greedy 가 W3-self 를 늘리는 효과가 새 draw 두 개에서 같은 방향으로 나타난다(Qwen3-4B-T, AIME 범위) |
| A_D 주장 없음, ±10% 안 | AIME 디코딩 결과를 draw 0 하나의 탐색 결과로 한정하고, 새 draw 평균으로는 ±10% 안이라고 적는다 |
| A_D 주장 없음, ±10% 밖 | AIME 디코딩 결과를 draw 0 하나의 탐색 결과로 한정하고 판정 불가로 적는다 |

### 11.4 운영
- 실행 장소·순서: RunPod Pod B 에서 P10, P8 다음. 시간이 모자라면 9·10절의 빼는 순서보다 앞서 이 절 전체를 가장 먼저 뺀다.
- 최종 분석은 9·10절과 같은 시각(관련 셀이 모두 끝난 때와 2026-12-31 12:00 KST 중 이른 때)에 한 번 돌린다.
- 기존 분석(`analysis/acl_mech.py`, `acl_reanalysis.py`)의 표·그림에는 P12 셀을 넣지 않는다(10.6 과 같은 원칙).
- 생성 텍스트는 git 밖(10절과 같음). P12 가 끝나면 두 양자화 모델은 `run_acl.py prune P12` 로 지울 수 있다.

## 14. Deviation 9 (2026-12-28): E1 소스의 GSM8K 기술, 출력 생성 전 고정

번호: 12·13절은 아직 커밋하지 않은 Deviation 7·8 초안 자리로 비워 둔다(커밋하면 그 자리에 넣는다). 맹검 해제 뒤에 정했지만
이 절의 셀은 커밋 시점에 하나도 생성되지 않았다. E1(9절)의 MATH-500 셀(P6·P8)과 GSM8K 셀(P7)의 값도 열지 않은 상태에서
고정한다(결과 가림: 2026-12-31 12:00 KST 또는 P6–P11 완료 전에는 열지 않음). 동기: 원고 표 재구성 검토(2026-12-28)에서
E1 표에 GSM8K 열을 둘지 물었다. 9절 동기 (b)(확증 결과가 MATH-500 하나에만 있다)를 E1 소스에도 기술로 넓힌다. 저자 승인.

### 14.1 셀 (`configs/acl/plan.yaml` P15, 실행 `bash runpod/dev4.sh P15 q4b`)
- `q4b__w3__{r1trace, wikithink, human, selfchat}__samp__gsm8k`: GSM8K(9.1 과 같은 1,319문제), 문제당 1샘플, 권장 샘플링,
  32k 예산, 채점은 P7 GSM8K 와 같다.
- 양자화 모델은 P6 의 draw 0(`q4b__w3__<소스>`, 같은 창·같은 가중치)을 쓰고 새로 양자화하지 않는다. 볼륨에 없으면 git 의
  같은 창으로 다시 만들고 결정 기록에 적는다(9.6 마지막 항과 같은 규칙).
- 기준 셀은 P7 의 BF16·W3-self·W3-wiki GSM8K samp(draw 0)다.

### 14.2 기술 (검정 없음)
- 문제 집합: BF16, W3-self, W3-wiki(GSM8K samp, draw 0)와 네 소스가 모두 맞힌 문제(공통 P*).
- 소스마다 정확도(전체 문제), 2절의 L(BF16 대비, 공통 P*), 잘림 비율(전체 샘플)을 방향·크기와 관계없이 모두 보고한다
  (원고 E1 표의 GSM8K 열). 공통 P* 가 20문제보다 작으면 길이는 보고하지 않고 "--" 로 둔다.
- 검정과 Holm 가족은 더하지 않는다. 9.3 의 (B)·(E) 검정과 다른 모든 가족은 그대로이며 (E)는 MATH-500 만 쓴다. 이 절의
  값으로 (E)의 주장을 대신하거나 보강하지 않는다. 9.5 해석표는 MATH-500 검정에만 적용하고, 이 절의 결과는 "GSM8K 에서 각
  소스의 L 이 self 와 wiki 사이 어디에 있는가"를 기술하는 데만 쓴다.
- 계산은 E1 표를 만드는 스크립트가 한다(원고 재구성본과 함께 커밋한다). 정의는 이 절이 우선한다.

### 14.3 운영
- 실행: P6–P11 이 끝난 뒤 같은 볼륨의 Pod 하나에서. P12 와는 양자화 모델이 겹치지 않는다.
- 시간이 모자라면 9·10·11절의 빼는 순서보다 앞서 이 절 전체를 가장 먼저 뺀다. 덜 끝난 셀은 보고하지 않고 이유를 적는다.
- 기존 분석(`analysis/acl_mech.py`, `acl_reanalysis.py`)의 표·그림에는 P15 셀을 넣지 않는다(`is_dev4`, `LATE_TIERS`).
- 생성 텍스트는 git 밖(9절과 같음).
