# calibration ↔ 평가 문제 중복 검사 / Overlap check

`scripts/check_overlap.py` 결과. 평가: MATH-500 500, AIME 2024 30, AIME 2025 30 (총 560). 기준: 정규화 후 완전 일치 또는 문자 13-gram 겹침(짧은 쪽 기준) ≥ 0.5.

## openr1 (open-r1/OpenR1-Math-220k@e4e141ec)

- 검사한 calibration 문제: 256
- 중복: 0

## numina (AI-MO/NuminaMath-1.5@1b05109f)

- 검사한 calibration 문제: 256
- 중복: 1
  - `numina15-175` (row 879792) ↔ `math500-test/algebra/1265.json`: 13gram, score 0.52
- 재추출(seed 0 순열 계속): 기존 255개 유지, 1개 교체

**configs/subsets/ 갱신함**: numina

## 해석 / Note

- `numina15-175` 건은 "Express your answer as a common fraction." 상투 문구가 짧은 MATH-500 문제(`What power of 4 is equal to 8?`)의 13-gram 절반을 넘긴 것으로, 실제로 같은 문제는 아니다(NuminaMath 문제는 1–15 정수 확률 문제). 사전 등록 규칙대로 교체했다. 기록: `docs/decision_log.md`.
