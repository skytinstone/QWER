# 보조 분석: 답 단위 손실 위험 / Answer-level regression risk (Redline)

생성 / generated: 2026-12-20 22:21 · 기준 / criteria: docs/preregistration_acl.md 5절 (가설·게이트 아님 / auxiliary, not a hypothesis or gate) · 지표 / metric: reference-relative risk (Lee et al., 2026, arXiv:2609.33887)

> **주의 / Warning**: `--allow-incomplete` — 미완료 셀 포함. Incomplete cells included.

## MATH-500 (samp, 1 sample)

### q4b (기준 / reference `q4b__bf16__none__samp__math500`, n = 500)

| 구성 / config | 비트 / bits | 손실 V / losses | 이득 / gains | 위험 V/n / risk | CP 95% 상한 / upper | p (α=0.05) | Holm δ=0.10 (α=0.05) | p (α=0.10) | Holm δ=0.10 (α=0.10) |
|---|---|---|---|---|---|---|---|---|---|
| w3_self | 3 | 12 | 5 | 2.4% | 3.9% | 0.00261 | 통과 / pass | 2.66e-11 | 통과 / pass |
| w3_wiki | 3 | 97 | 0 | 19.4% | 22.5% | 1 | 불통과 / fail | 1 | 불통과 / fail |
| w3_cl | 3 | 11 | 5 | 2.2% | 3.6% | 0.00114 | 통과 / pass | 5.75e-12 | 통과 / pass |
| w4_self | 4 | 9 | 2 | 1.8% | 3.1% | 0.000168 | 통과 / pass | 2.04e-13 | 통과 / pass |

반분할 1,000회 (시드 0) / split-half, 1,000 reps (seed 0):

| α | 선택 회차 / selected | 선택 없음 / none | 검증 위험 > α (선택 기준) / rate among selected | (전체 기준) / rate over all reps | 평균 검증 위험 / mean held-out risk | 선택 분포 / chosen |
|---|---|---|---|---|---|---|
| 0.05 | 867 | 133 | 0.0% | 0.0% | 2.7% | w3_self 381, w3_cl 380, w4_self 106 |
| 0.10 | 1000 | 0 | 0.0% | 0.0% | 2.6% | w3_self 522, w3_cl 478 |

### r1q7 (기준 / reference `r1q7__bf16__none__samp__math500`, n = 500)

| 구성 / config | 비트 / bits | 손실 V / losses | 이득 / gains | 위험 V/n / risk | CP 95% 상한 / upper | p (α=0.05) | Holm δ=0.10 (α=0.05) | p (α=0.10) | Holm δ=0.10 (α=0.10) |
|---|---|---|---|---|---|---|---|---|---|
| w3_self | 3 | 18 | 20 | 3.6% | 5.3% | 0.0865 | 불통과 / fail | 5.72e-08 | 통과 / pass |
| w3_numina | 3 | 19 | 14 | 3.8% | 5.5% | 0.127 | 불통과 / fail | 1.66e-07 | 통과 / pass |
| w4_self | 4 | 11 | 14 | 2.2% | 3.6% | 0.00114 | 통과 / pass | 5.75e-12 | 통과 / pass |

반분할 1,000회 (시드 0) / split-half, 1,000 reps (seed 0):

| α | 선택 회차 / selected | 선택 없음 / none | 검증 위험 > α (선택 기준) / rate among selected | (전체 기준) / rate over all reps | 평균 검증 위험 / mean held-out risk | 선택 분포 / chosen |
|---|---|---|---|---|---|---|
| 0.05 | 741 | 259 | 12.4% | 9.2% | 3.0% | w3_self 93, w3_numina 61, w4_self 587 |
| 0.10 | 1000 | 0 | 0.0% | 0.0% | 4.0% | w3_self 688, w3_numina 312 |

### q4h (기준 / reference `q4h__bf16__none__samp__math500`, n = 500)

| 구성 / config | 비트 / bits | 손실 V / losses | 이득 / gains | 위험 V/n / risk | CP 95% 상한 / upper | p (α=0.05) | Holm δ=0.10 (α=0.05) | p (α=0.10) | Holm δ=0.10 (α=0.10) |
|---|---|---|---|---|---|---|---|---|---|
| w3_wiki | 3 | 136 | 1 | 27.2% | 30.7% | 1 | 불통과 / fail | 1 | 불통과 / fail |
| w3_self | 3 | 12 | 7 | 2.4% | 3.9% | 0.00261 | 통과 / pass | 2.66e-11 | 통과 / pass |

반분할 1,000회 (시드 0) / split-half, 1,000 reps (seed 0):

| α | 선택 회차 / selected | 선택 없음 / none | 검증 위험 > α (선택 기준) / rate among selected | (전체 기준) / rate over all reps | 평균 검증 위험 / mean held-out risk | 선택 분포 / chosen |
|---|---|---|---|---|---|---|
| 0.05 | 648 | 352 | 0.0% | 0.0% | 2.9% | w3_self 648 |
| 0.10 | 1000 | 0 | 0.0% | 0.0% | 2.5% | w3_self 1000 |

### r1q1 (기준 / reference `r1q1__bf16__none__samp__math500`, n = 500)

| 구성 / config | 비트 / bits | 손실 V / losses | 이득 / gains | 위험 V/n / risk | CP 95% 상한 / upper | p (α=0.05) | Holm δ=0.10 (α=0.05) | p (α=0.10) | Holm δ=0.10 (α=0.10) |
|---|---|---|---|---|---|---|---|---|---|
| w3_numina | 3 | 85 | 15 | 17.0% | 20.0% | 1 | 불통과 / fail | 1 | 불통과 / fail |

반분할 1,000회 (시드 0) / split-half, 1,000 reps (seed 0):

| α | 선택 회차 / selected | 선택 없음 / none | 검증 위험 > α (선택 기준) / rate among selected | (전체 기준) / rate over all reps | 평균 검증 위험 / mean held-out risk | 선택 분포 / chosen |
|---|---|---|---|---|---|---|
| 0.05 | 0 | 1000 | – | 0.0% | – | – |
| 0.10 | 0 | 1000 | – | 0.0% | – | – |

### q3r1 (기준 / reference `q3r1__bf16__none__samp__math500`, n = 500)

| 구성 / config | 비트 / bits | 손실 V / losses | 이득 / gains | 위험 V/n / risk | CP 95% 상한 / upper | p (α=0.05) | Holm δ=0.10 (α=0.05) | p (α=0.10) | Holm δ=0.10 (α=0.10) |
|---|---|---|---|---|---|---|---|---|---|
| w3_self | 3 | 57 | 10 | 11.4% | 14.0% | 1 | 불통과 / fail | 0.867 | 불통과 / fail |

반분할 1,000회 (시드 0) / split-half, 1,000 reps (seed 0):

| α | 선택 회차 / selected | 선택 없음 / none | 검증 위험 > α (선택 기준) / rate among selected | (전체 기준) / rate over all reps | 평균 검증 위험 / mean held-out risk | 선택 분포 / chosen |
|---|---|---|---|---|---|---|
| 0.05 | 0 | 1000 | – | 0.0% | – | – |
| 0.10 | 2 | 998 | 100.0% | 0.2% | 15.8% | w3_self 2 |

## AIME (samp, 60 × 4) — 보장 검정 없음 / no guarantee test

| 셀 / cell | 문제 / problems | 손실 mean a_ref·(1−a_cand) [95% CI] | 이득 mean (1−a_ref)·a_cand [95% CI] |
|---|---|---|---|
| `q4b__w3__self__samp__aime` | 60 | 17.0% [10.5%, 24.4%] | 2.8% [0.8%, 5.4%] |
| `q4b__w3__wiki__samp__aime` | 60 | 65.0% [54.6%, 74.6%] | 0.4% [0.0%, 1.2%] |
| `q4b__w4__self__samp__aime` | 60 | 7.4% [3.9%, 11.5%] | 5.3% [2.5%, 8.9%] |
| `q4b__w3__cl__samp__aime` | 60 | 15.7% [9.6%, 22.4%] | 3.2% [1.4%, 5.5%] |
| `r1q7__w3__self__samp__aime` | 60 | 15.7% [10.0%, 21.9%] | 8.2% [4.6%, 12.6%] |
| `r1q7__w3__numina__samp__aime` | 60 | 14.3% [9.1%, 20.0%] | 6.8% [3.9%, 10.0%] |
| `r1q7__w3__wiki__samp__aime` | 60 | 20.2% [13.8%, 27.1%] | 3.1% [1.4%, 5.1%] |
