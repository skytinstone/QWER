# 정확도 변화 대 길이 변화 (MATH-500 샘플링, 사후 기술)

설정 24개 (Deviation 4·5 셀 제외 안 함). 길이 = exp(L) − 1, 각 설정 자기 P*.

| 설정 | Δacc (점) | 길이 (%) [95%] |
|---|---|---|
| q3r1__w3__self__samp__math500 | -9.4 | +45.1 [+38.7, +52.0] |
| q4b__w3__rtn__samp__math500 | -41.6 | +135.6 [+113.0, +159.4] |
| q4b__w3__wiki__samp__math500 | -19.4 | +70.9 [+59.2, +83.3] |
| q4b__w3__wiki_s1__samp__math500 | -19.0 | +86.5 [+74.1, +99.8] |
| q4b__w3__wiki_s3__samp__math500 | -18.2 | +66.5 [+55.1, +79.6] |
| q4b__w3__wiki_s4__samp__math500 | -17.4 | +56.4 [+45.7, +67.8] |
| q4b__w3__wiki_s2__samp__math500 | -17.0 | +67.2 [+56.1, +79.1] |
| q4b__w3__mix25__samp__math500 | -2.4 | +3.7 [-0.4, +8.0] |
| q4b__w3__mix50__samp__math500 | -2.2 | +4.1 [+0.3, +7.9] |
| q4b__w3__mix75__samp__math500 | -2.2 | -7.1 [-11.1, -2.6] |
| q4b__w3__self_s3__samp__math500 | -2.0 | +6.6 [+2.1, +11.4] |
| q4b__w3__self_s4__samp__math500 | -1.8 | +11.4 [+7.3, +15.7] |
| q4b__w3__self__samp__math500 | -1.4 | -8.2 [-12.1, -4.1] |
| q4b__w4__self__samp__math500 | -1.4 | +7.9 [+4.3, +11.7] |
| q4b__w3__cl__samp__math500 | -1.2 | +1.1 [-2.8, +5.2] |
| q4b__w3__self_s1__samp__math500 | -1.2 | +12.5 [+8.2, +17.1] |
| q4b__w3__self_s2__samp__math500 | -1.2 | -3.3 [-7.2, +0.7] |
| q4h__w3__wiki__samp__math500 | -27.0 | +150.5 [+131.6, +169.9] |
| q4h__w3__self__samp__math500 | -1.0 | +3.0 [-2.0, +8.2] |
| r1q1__w3__numina__samp__math500 | -14.0 | +7.1 [-4.5, +18.9] |
| r1q7__w3__wiki__samp__math500 | -5.4 | +28.9 [+21.5, +36.7] |
| r1q7__w3__numina__samp__math500 | -1.0 | +15.5 [+8.7, +23.3] |
| r1q7__w3__self__samp__math500 | +0.4 | +3.2 [-2.4, +9.0] |
| r1q7__w4__self__samp__math500 | +0.6 | -0.8 [-5.4, +4.2] |

## 같은 모델에서 정확도 변화가 2점 이내인데 길이가 다른 쌍
길이 차이 = L(a) − L(b), 세 셀(BF16, a, b) 공통 P*, 문제 부트스트랩 B = 10,000, 시드 0, 95% 구간이 0 을 벗어나는 쌍.

| a | b | Δacc a / b | n | exp(차이) − 1 [95%] |
|---|---|---|---|---|
| q4b__w3__self__samp__math500 | q4b__w3__self_s1__samp__math500 | -1.4 / -1.2 | 468 | -18.6% [-21.9, -15.1] |
| q4b__w3__mix75__samp__math500 | q4b__w3__self_s1__samp__math500 | -2.2 / -1.2 | 468 | -17.3% [-20.6, -13.9] |
| q4b__w3__mix75__samp__math500 | q4b__w3__self_s4__samp__math500 | -2.2 / -1.8 | 471 | -17.1% [-20.9, -13.3] |
| q4b__w3__self__samp__math500 | q4b__w3__self_s4__samp__math500 | -1.4 / -1.8 | 470 | -17.0% [-20.3, -13.2] |
| q4b__w3__self__samp__math500 | q4b__w4__self__samp__math500 | -1.4 / -1.4 | 471 | -16.4% [-19.7, -13.1] |
| q4b__w3__wiki_s1__samp__math500 | q4b__w3__wiki_s4__samp__math500 | -19.0 / -17.4 | 362 | +18.5% [+13.7, +23.5] |
| q4b__w3__mix75__samp__math500 | q4b__w4__self__samp__math500 | -2.2 / -1.4 | 468 | -14.5% [-18.5, -10.5] |
| r1q7__w3__numina__samp__math500 | r1q7__w4__self__samp__math500 | -1.0 / +0.6 | 435 | +16.9% [+10.4, +24.3] |
| q4b__w3__self_s1__samp__math500 | q4b__w3__self_s2__samp__math500 | -1.2 / -1.2 | 471 | +16.7% [+12.3, +21.2] |
| q4b__w3__self__samp__math500 | q4b__w3__self_s3__samp__math500 | -1.4 / -2.0 | 470 | -13.7% [-17.4, -9.6] |
| q4b__w3__mix75__samp__math500 | q4b__w3__self_s3__samp__math500 | -2.2 / -2.0 | 470 | -13.5% [-17.3, -9.3] |
| q4b__w3__self_s2__samp__math500 | q4b__w3__self_s4__samp__math500 | -1.2 / -1.8 | 473 | -12.9% [-16.3, -9.5] |
| r1q7__w3__numina__samp__math500 | r1q7__w3__self__samp__math500 | -1.0 / +0.4 | 432 | +13.8% [+6.6, +21.7] |
| q4b__w3__mix25__samp__math500 | q4b__w3__self__samp__math500 | -2.4 / -1.4 | 468 | +13.0% [+7.9, +18.2] |
| q4b__w3__self_s2__samp__math500 | q4b__w4__self__samp__math500 | -1.2 / -1.4 | 471 | -11.0% [-14.6, -7.3] |
| q4b__w3__mix50__samp__math500 | q4b__w3__self__samp__math500 | -2.2 / -1.4 | 469 | +12.0% [+7.4, +16.7] |
| q4b__w3__mix25__samp__math500 | q4b__w3__mix75__samp__math500 | -2.4 / -2.2 | 466 | +11.7% [+6.8, +16.9] |
| q4b__w3__mix50__samp__math500 | q4b__w3__mix75__samp__math500 | -2.2 / -2.2 | 468 | +11.6% [+7.2, +16.2] |
| q4b__w3__cl__samp__math500 | q4b__w3__self_s4__samp__math500 | -1.2 / -1.8 | 469 | -9.5% [-13.2, -5.8] |
| q4b__w3__cl__samp__math500 | q4b__w3__self_s1__samp__math500 | -1.2 / -1.2 | 469 | -9.5% [-13.4, -5.4] |
| q4b__w3__self_s2__samp__math500 | q4b__w3__self_s3__samp__math500 | -1.2 / -2.0 | 473 | -9.2% [-12.9, -5.4] |
| q4b__w3__wiki_s1__samp__math500 | q4b__w3__wiki_s3__samp__math500 | -19.0 / -18.2 | 363 | +10.1% [+5.8, +14.6] |
| q4b__w3__cl__samp__math500 | q4b__w3__self__samp__math500 | -1.2 / -1.4 | 471 | +9.6% [+4.7, +14.4] |
| q4b__w3__cl__samp__math500 | q4b__w3__mix75__samp__math500 | -1.2 / -2.2 | 469 | +9.5% [+4.7, +14.2] |
| q4b__w3__wiki__samp__math500 | q4b__w3__wiki_s1__samp__math500 | -19.4 / -19.0 | 359 | -7.8% [-11.6, -3.8] |
| q4b__w3__mix50__samp__math500 | q4b__w3__self_s1__samp__math500 | -2.2 / -1.2 | 469 | -7.8% [-11.0, -4.5] |
| q4b__w3__wiki__samp__math500 | q4b__w3__wiki_s4__samp__math500 | -19.4 / -17.4 | 361 | +8.2% [+3.0, +13.5] |
| q4b__w3__mix25__samp__math500 | q4b__w3__self_s1__samp__math500 | -2.4 / -1.2 | 467 | -7.5% [-11.2, -3.6] |
| q4b__w3__mix25__samp__math500 | q4b__w3__self_s2__samp__math500 | -2.4 / -1.2 | 469 | +7.8% [+3.5, +12.2] |
| q4b__w3__cl__samp__math500 | q4b__w4__self__samp__math500 | -1.2 / -1.4 | 472 | -7.2% [-11.0, -3.5] |
| q4b__w3__mix50__samp__math500 | q4b__w3__self_s4__samp__math500 | -2.2 / -1.8 | 470 | -6.9% [-10.4, -3.3] |
| q4b__w3__mix50__samp__math500 | q4b__w3__self_s2__samp__math500 | -2.2 / -1.2 | 471 | +7.0% [+3.1, +11.0] |
| q4b__w3__mix25__samp__math500 | q4b__w3__self_s4__samp__math500 | -2.4 / -1.8 | 468 | -6.2% [-10.2, -2.1] |
| q4b__w3__wiki_s2__samp__math500 | q4b__w3__wiki_s4__samp__math500 | -17.0 / -17.4 | 362 | +6.3% [+1.4, +11.4] |
| q4b__w3__cl__samp__math500 | q4b__w3__self_s3__samp__math500 | -1.2 / -2.0 | 470 | -5.2% [-9.3, -0.9] |
| q4b__w3__self__samp__math500 | q4b__w3__self_s2__samp__math500 | -1.4 / -1.2 | 472 | -5.2% [-8.9, -1.1] |
| q4b__w3__mix75__samp__math500 | q4b__w3__self_s2__samp__math500 | -2.2 / -1.2 | 471 | -4.7% [-8.4, -0.7] |
| q4b__w3__wiki_s3__samp__math500 | q4b__w3__wiki_s4__samp__math500 | -18.2 / -17.4 | 364 | +4.8% [+0.4, +9.6] |
| q4b__w3__mix25__samp__math500 | q4b__w4__self__samp__math500 | -2.4 / -1.4 | 469 | -4.6% [-8.5, -0.5] |
| q4b__w3__self_s1__samp__math500 | q4b__w3__self_s3__samp__math500 | -1.2 / -2.0 | 468 | +4.8% [+0.8, +9.1] |
| q4b__w3__mix50__samp__math500 | q4b__w4__self__samp__math500 | -2.2 / -1.4 | 467 | -4.4% [-8.0, -0.8] |
| q4b__w3__cl__samp__math500 | q4b__w3__self_s2__samp__math500 | -1.2 / -1.2 | 473 | +4.2% [+0.0, +8.8] |
| q4b__w3__self_s3__samp__math500 | q4b__w3__self_s4__samp__math500 | -2.0 / -1.8 | 471 | -4.0% [-7.7, -0.0] |
