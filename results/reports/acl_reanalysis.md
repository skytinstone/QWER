# 사후 재분석 (3차 리뷰 대응) / post hoc reanalysis

생성 2026-12-28 10:22 · 모두 맹검 해제 후 사후 기술, 확증 판정 불변

## (1) draw 평균 보정 효과 (q4b MATH-500 samp, BF16 + self·wiki draw 0–4 공통 P)

- n = 313
- C_i (draw 0–4): +0.703, +0.570, +0.607, +0.479, +0.409
- L_self: -0.166, +0.043, -0.099, +0.024, +0.051
- L_wiki: +0.538, +0.613, +0.508, +0.503, +0.460
- C̄ = +0.553 (exp−1 = +73.9%)
- 2단계 부트스트랩 95% (draw 독립 추출, 주): [+0.444, +0.673] = [+55.9%, +96.0%]
- 비교: draw 짝 추출 [+0.439, +0.669]; 이전 임시 계산 [+0.443, +0.671]
- draw 간 SD: self 0.0974, wiki 0.0569; 셀 하나 부트스트랩 SE: self 0.0272, wiki 0.0423

## (2) 잡음 바닥 |L|: samp 0.014612719774641356, greedy 0.0017721777452812239

## (3) AIME 디코딩 (W3-self, BF16 같은 디코딩 대비)

| 범위 | CTIR greedy [95%] | CTIR samp [95%] | D_CTIR [95%] (n, p) | D_L [95%] (n) |
|---|---|---|---|---|
| aime25 | +11.5% [+0.5, +23.1] | -2.5% [-10.8, +6.4] | +0.134 [+0.044, +0.219] (30, 0.0026) | +0.181 [+0.076, +0.281] (18) |
| aime24 | -2.8% [-12.8, +8.3] | -9.6% [-15.7, -3.2] | +0.073 [-0.014, +0.162] (30, 0.1042) | +0.151 [+0.027, +0.264] (20) |
| aime | +4.4% [-3.3, +12.4] | -6.0% [-11.2, -0.4] | +0.104 [+0.039, +0.168] (60, 0.0016) | +0.165 [+0.085, +0.240] (38) |

## (4) Lian 대조 (우리 W3-self CTIR)

- aime25: greedy +11.5% [+0.5, +23.1] (n=30), samp -2.5% [-10.8, +6.4] (n=30)
- gsm8k: greedy –, samp –
- gpqa: greedy –, samp –
- bbh: 측정 안 함
- lcb: 측정 안 함
- mbpp: 측정 안 함
- math500: greedy -9.4% [-13.4, -5.2] (n=500), samp -7.5% [-11.6, -3.2] (n=500)

## (5) 정확도 게이트 (위험 인증 α = 0.1)

- 통과 `q4b__w3__self__samp__math500`: exp(L)−1 = -8.2%
- 통과 `q4b__w3__cl__samp__math500`: exp(L)−1 = +1.1%
- 통과 `q4b__w4__self__samp__math500`: exp(L)−1 = +7.9%
- 통과 `r1q7__w3__self__samp__math500`: exp(L)−1 = +3.2%
- 통과 `r1q7__w3__numina__samp__math500`: exp(L)−1 = +15.5%
- 통과 `r1q7__w4__self__samp__math500`: exp(L)−1 = -0.8%
- 통과 `q4h__w3__self__samp__math500`: exp(L)−1 = +3.0%
- 실패 `q4b__w3__wiki__samp__math500`: exp(L)−1 = +70.9%
- 실패 `q4h__w3__wiki__samp__math500`: exp(L)−1 = +150.5%
- 실패 `r1q1__w3__numina__samp__math500`: exp(L)−1 = +7.1%
- 실패 `q3r1__w3__self__samp__math500`: exp(L)−1 = +45.1%
- 길이 +25% 초과 3개 중 인증 실패 3개
- Spearman ρ(Δacc, L), MATH-500 samp 양자화 설정 24개: -0.77
  - `q4b__w3__rtn__samp__math500`: Δacc -41.6 pt, exp(L)−1 +135.6%
  - `q4h__w3__wiki__samp__math500`: Δacc -27.0 pt, exp(L)−1 +150.5%
  - `q4b__w3__wiki__samp__math500`: Δacc -19.4 pt, exp(L)−1 +70.9%
  - `q4b__w3__wiki_s1__samp__math500`: Δacc -19.0 pt, exp(L)−1 +86.5%
  - `q4b__w3__wiki_s3__samp__math500`: Δacc -18.2 pt, exp(L)−1 +66.5%
  - `q4b__w3__wiki_s4__samp__math500`: Δacc -17.4 pt, exp(L)−1 +56.4%
  - `q4b__w3__wiki_s2__samp__math500`: Δacc -17.0 pt, exp(L)−1 +67.2%
  - `r1q1__w3__numina__samp__math500`: Δacc -14.0 pt, exp(L)−1 +7.1%
  - `q3r1__w3__self__samp__math500`: Δacc -9.4 pt, exp(L)−1 +45.1%
  - `r1q7__w3__wiki__samp__math500`: Δacc -5.4 pt, exp(L)−1 +28.9%
  - `q4b__w3__mix25__samp__math500`: Δacc -2.4 pt, exp(L)−1 +3.7%
  - `q4b__w3__mix50__samp__math500`: Δacc -2.2 pt, exp(L)−1 +4.1%
  - `q4b__w3__mix75__samp__math500`: Δacc -2.2 pt, exp(L)−1 -7.1%
  - `q4b__w3__self_s3__samp__math500`: Δacc -2.0 pt, exp(L)−1 +6.6%
  - `q4b__w3__self_s4__samp__math500`: Δacc -1.8 pt, exp(L)−1 +11.4%
  - `q4b__w3__self__samp__math500`: Δacc -1.4 pt, exp(L)−1 -8.2%
  - `q4b__w4__self__samp__math500`: Δacc -1.4 pt, exp(L)−1 +7.9%
  - `q4b__w3__cl__samp__math500`: Δacc -1.2 pt, exp(L)−1 +1.1%
  - `q4b__w3__self_s1__samp__math500`: Δacc -1.2 pt, exp(L)−1 +12.5%
  - `q4b__w3__self_s2__samp__math500`: Δacc -1.2 pt, exp(L)−1 -3.3%
  - `q4h__w3__self__samp__math500`: Δacc -1.0 pt, exp(L)−1 +3.0%
  - `r1q7__w3__numina__samp__math500`: Δacc -1.0 pt, exp(L)−1 +15.5%
  - `r1q7__w3__self__samp__math500`: Δacc +0.4 pt, exp(L)−1 +3.2%
  - `r1q7__w4__self__samp__math500`: Δacc +0.6 pt, exp(L)−1 -0.8%

## (3b) MATH-500 level 4–5 D_L: {'est': -0.013978025939744357, 'lo': -0.07637175436302292, 'hi': 0.052038133267884285, 'p': 0.6481351864813518, 'n': 232}

## BF16 샘플링 평균 출력 토큰: {'bfTokMath': 6400.676, 'bfTokAime': 20574.0125}
