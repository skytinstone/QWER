# Deviation 10: R1-Distill-Llama-8B 보정 효과 (docs/preregistration_acl.md 15절)

셀: r1l8__bf16__none__samp__math500 완료, r1l8__w3__self__samp__math500 완료, r1l8__w3__wiki__samp__math500 완료, r1l8__w3__self_s1__samp__math500 완료, r1l8__w3__wiki_s1__samp__math500 완료

- L_C: 셀이 다 끝나지 않아(또는 공통 문제 < 5) 계산 안 함

draw 별 C_d (기술): d0 – [–, –], d1 +69.8% [+4.1%, +226.7%]

| 셀 | BF16 대비 L | n | CTIR | acc | Δacc | 잘림 |
|---|---|---|---|---|---|---|
| r1l8__w3__self__samp__math500 | +7.1% [-4.2%, +19.6%] | 238 | +57.7% | 51.8 | -22.8 | 49 |
| r1l8__w3__wiki__samp__math500 | – [–, –] | 0 | +674.9% | 0.0 | -74.6 | 495 |
| r1l8__w3__self_s1__samp__math500 | -4.3% [-15.4%, +7.6%] | 219 | +33.8% | 46.4 | -28.2 | 44 |
| r1l8__w3__wiki_s1__samp__math500 | -9.8% [-36.9%, +29.2%] | 8 | +109.7% | 1.6 | -73.0 | 118 |

참고(같은 증류 데이터, Qwen2.5 바탕): R1-7B R_C +13.8% [+8.3%, +19.4%], 주장 False
