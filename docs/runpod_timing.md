# RunPod 처리량 파일럿

`runpod/timing_pilot.sh` 가 실행마다 아래에 한 절씩 추가한다. q4b BF16, AIME 10문제 × 1샘플, samp 설정.

## 2026-12-18 07:17 · NVIDIA A100-SXM4-80GB

- 처리량 400 tok/s (생성 178,493 토큰 / 446초), 평균 17849 토큰/샘플
- vLLM 0.33.0, transformers 5.20.2, commit <commit withheld>
- 보수적 예상(파일럿 처리량 기준, 실제는 동시 요청이 많아 더 빠름): P0 17.8h, P1 63.7h, P2 26.8h

| 셀 | 예상(h) |
|---|---|
| `q4b__bf16__none__samp__aime` | 2.97 |
| `q4b__bf16__none__greedy__aime` | 0.74 |
| `q4b__w3__self__samp__aime` | 2.97 |
| `q4b__w3__self__greedy__aime` | 0.74 |
| `q4b__w3__wiki__samp__aime` | 2.97 |
| `q4b__w3__wiki__greedy__aime` | 0.74 |
| `q4b__w4__self__samp__aime` | 2.97 |
| `q4b__w4__self__greedy__aime` | 0.74 |
| `q4b__w3__cl__samp__aime` | 2.97 |
| `r1q7__bf16__none__samp__aime` | 2.97 |
| `r1q7__bf16__none__greedy__aime` | 0.74 |
| `r1q7__w3__self__samp__aime` | 2.97 |
| `r1q7__w3__self__greedy__aime` | 0.74 |
| `r1q7__w3__wiki__samp__aime` | 2.97 |
| `r1q7__w3__wiki__greedy__aime` | 0.74 |
| `r1q7__w3__numina__samp__aime` | 2.97 |
| `r1q7__w3__numina__samp__math500` | 6.20 |
| `q4b__bf16__none__samp__math500` | 6.20 |
| `q4b__w3__self__samp__math500` | 6.20 |
| `r1q7__bf16__none__samp__math500` | 6.20 |
| `r1q7__w3__self__samp__math500` | 6.20 |
| `q4b__w3__cl__samp__math500` | 6.20 |
| `q4b__w4__self__samp__math500` | 6.20 |
| `r1q7__w4__self__samp__math500` | 6.20 |
| `q4b__w3__rtn__samp__aime` | 2.97 |
| `q4b__bf16__none__samp8__aime` | 5.95 |
| `q4b__w3__self__samp8__aime` | 5.95 |
| `r1q7__bf16__none__samp8__aime` | 5.95 |
| `r1q7__w3__self__samp8__aime` | 5.95 |
