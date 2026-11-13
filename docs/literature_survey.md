> **2026-11-13 추가 (읽기 전에).** 이 조사는 실험 전에 쓴 것이고, 결론("손상은 정확도보다 출력 길이로 먼저 드러난다")은
> 우리 실험에서 확인되지 않았다. Qwen3-4B-Thinking-2507 을 자기 추론 궤적으로 calibration 한 GPTQ W3 는 AIME 2025 에서
> 정확도가 22.5pt 떨어졌지만 평균 길이 변화는 +3.1%(구간이 0 포함)였다(`results/qwen3-4b_diag`, preprint v1 이후).
> 그래서 논문은 길이 목적함수 방법이 아니라 진단 논문으로 바뀌었다. 아래 본문은 당시 기록으로 남겨 두며 고치지 않는다.

# QWER는 출력 길이를 목적함수에 넣어야 이긴다

이 노트들에서 나오는 결론은 하나다. 추론 LLM의 3-bit 이하 가중치 양자화에서 손상은 정확도보다 먼저 **출력 길이(CoT 토큰 수)가 늘어나는 모습**으로 나타난다. 그런데 2026년 11월 기준으로 이 길이 문제를 **가중치 양자화 목적함수 자체에서 다룬 방법은 아직 없다**. 지금까지 나온 방법은 길이를 추론 시점 패치로 누르거나(2606.00206의 logit penalty), 길이를 진단 지표로만 쓴다(2606.25519의 CTIR). 반대로 자기생성(self-generated) 추론 트레이스로 캘리브레이션하는 방식은 이미 AYOT, RECAP, LAQuant, 2504.04823이 모두 쓰는 표준이다. 따라서 QWER는 이것을 기여로 내세울 수 없고 모든 baseline에 공평하게 줘야 한다. 그래서 QWER의 축을 세 가지로 제안한다. (1) 고엔트로피 분기 토큰에 가중치를 두고, 종료(commit) 토큰과 망설임(hesitation) 토큰의 확률 질량을 맞추는 **length-aware 자기증류 목적함수**. (2) 양자화 모델 자신이 생성한 긴 prefix 위에서 학습해 **긴 CoT 오차 누적을 직접 겨냥하는 on-policy 창(window) 학습**. (3) 정확도와 함께 **해결한 문제당 비용(Cost per Solved Problem, CPS)**을 주 효율 지표로 쓰는 평가 체계. 실험의 중심 설정은 가장 가까운 경쟁자 LAQuant와 같은 **Qwen3-4B W3G128**에 R1-Distill-Qwen 1.5B~32B를 더한 것이다. 비트는 W4/W3/W2이고, 커널 호환을 위해 스칼라 INT group 형식을 주 트랙으로 둔다. 다만 목적함수는 형식에 묶이지 않으므로 QTIP 같은 trellis 형식 위에서도 보여 주는 것이 리뷰 방어에 유리하다. 아래 내용에는 근거의 확신도를 따로 표시했다. 특히 경쟁 논문의 세부 표(LAQuant의 다른 모델 결과, Reasoning-QAT의 2/3-bit 수치)는 아직 원문 표로 확인하지 못했으므로, 투고 전에 반드시 다시 읽어야 한다.

## 확신도 표기와 근거 지형

이 보고서는 확신도를 네 단계로 표시한다. **[V]**는 리서치 노트 작성자가 arXiv HTML 본문이나 표를 직접 읽고 확인한 수치다. **[초록]**은 초록이나 목록 페이지만 확인한 주장이다. **[스니펫]**은 검색 결과 요약이나 2차 출처에만 근거한 주장으로, 인용 전에 원문을 다시 확인해야 한다. **[K]**는 널리 알려진 메커니즘을 설명한 것으로, 이번 조사에서 표를 다시 열어 보지 않았다. 여기에 더해 이 보고서가 직접 설계한 내용은 **[제안]**으로 표시했다. 핵심 경험 연구 네 편(2504.04823, 2606.00206, 2606.25519, RECAP 2610.15259)과 AYOT(2608.01078)는 본문 표 수준까지 확인했다. 반면 가장 가까운 경쟁자 두 편은 근거 수준이 고르지 않다. LAQuant(2605.08755)는 초록과 HTML 일부만, Reasoning-QAT(2601.14888)는 초록과 실험 설정만 확인했다. 이 비대칭이 이 보고서의 가장 큰 불확실성이다.

## 저비트 추론 붕괴는 정확도보다 길이로 먼저 드러난다

### 4-bit는 안전하고 3-bit부터 무너진다

2025~2026년 연구들이 합의하는 위험 순서는 다음과 같다. **W8A8 ≈ W4A16(G128)은 거의 무손실이고, KV3 ≈ W3A16은 위험하며, W2 이하는 전용 기법 없이는 붕괴한다**. "Quantization Hurts Reasoning?"(COLM 2025) 결과를 보면, R1-Distill-Qwen 1.5B/7B/14B/32B에서 W4G128 AWQ의 평균 손실은 −2.1/−2.1/−1.1/−0.4pt에 그친다. 그러나 W3G128 AWQ에서는 **−18.6**/−6.3/−6.2/−3.9pt로 급락한다. Qwen3-8B는 W3에서 AWQ −13.0, GPTQ −14.5pt로 R1-distill 계열보다 더 취약하다 [V] ([arXiv 2504.04823](https://arxiv.org/html/2504.04823)). 같은 논문에서 32B FlatQuant W4A4KV4의 하락폭은 AIME-120 −3.9, MATH-500 −1.2, GSM8K 0.0이다. 즉 **어려운 과제일수록 손상이 크다**. RL로 학습한 QwQ-32B가 SFT 증류 모델보다 덜 손상된다는 점도 확인됐다 [V] (같은 출처). 일반 LLM 양자화 문헌에서도 Llama-3-8B가 Llama-2보다 3-bit에 훨씬 약하다(GPTQ 3/g128 PPL 6.14→9.58) [V] ([arXiv 2407.11062](https://arxiv.org/html/2407.11062v3)). 이로 미루어 Qwen2.5/Llama-3 기반 reasoning 모델도 3-bit 이하에서 취약할 것으로 본다.

### 길이 논쟁: 실패한 샘플이 길게 늘어진다

2025년의 첫 체계적 연구는 "양자화 모델이 더 긴 출력을 내지 않는다"고 결론 냈다 [V] ([arXiv 2504.04823](https://arxiv.org/abs/2504.04823)). 2026년 연구들은 이를 정면으로 뒤집었다. Meta의 2606.00206(NeurIPS 2026 oral)에 따르면 R1-Distill-Qwen-1.5B의 MATH-500 결과가 BF16에서는 85.6%·5.2K 토큰인데, **AWQ-3bit에서는 47.0%·23.4K 토큰으로 4.5배 길어졌다**. 28개 모델×양자화 조합에서 정확도 손실과 CoT 증가의 상관은 Spearman ρ=−0.73이었다. "중간에 정답에 도달하고도 확정하지 못한" overthinking 오류는 BF16에서 26%였지만 AWQ-3bit에서는 **52%**였다 [V] ([arXiv 2606.00206](https://arxiv.org/html/2606.00206)). 2606.25519는 CTIR(CoT Token Inflation Ratio)이라는 지표를 제안했다. 이 지표로 보면 Qwen3-4B-Thinking INT3에서 AWQ는 **+276%**, HQQ는 **+292%**, GPTQ는 +48.7%, ParoQuant는 +24.5%였다. 정확도가 유지되는 INT4에서도 AWQ +8.2%, GPTQ +12.0%, RTN +42.5%로 길이가 늘었다 [V] ([arXiv 2606.25519](https://arxiv.org/html/2606.25519v1)). 두 결과는 이렇게 조화된다. 2504.04823은 평균 토큰만 봤고, 길이 증가가 실패 샘플에 몰려 있어서 평균에서는 잘 보이지 않았다. RECAP에서도 FlatQuant 기준 MATH500에서 정답→오답으로 바뀐 101문항 중 96문항이 더 길어졌다 [V] ([arXiv 2610.15259](https://arxiv.org/html/2610.15259)). 따라서 QWER 논문은 길이를 **평균이 아니라 분포(중앙값, p90, 32K 절단율)와 정답 여부별로** 보고해야 한다.

### 길이 증가를 실제 비용으로 환산하면

길이 증가는 실제 비용이 된다. Qwen3-30B-A3B를 H100·batch 64로 서빙할 때 CTIR이 1.1배만 돼도 p90 첫 가시 토큰 시간이 1050초에서 1400초로 33% 늘었다. BBH에서는 커널이 1.2~1.4배 빨라졌는데도 총 시간이 BF16 285초, INT4 292초로 오히려 늘었다 [V] ([arXiv 2606.25519](https://arxiv.org/html/2606.25519v1)). "Not All Bits Are Equal"(ICLR 2026)의 14B 예시도 같은 이야기다. 16-bit는 6k 토큰에 137.7초, 4-bit는 10k 토큰에 130.1초가 걸렸다. 토큰당 속도 이득이 토큰 수 증가에 거의 다 먹혔다. 이 논문은 **4-bit가 지연/처리량 Pareto 프론티어에 한 번도 올라가지 못했다**고 보고한다 [V] ([arXiv 2510.10964](https://arxiv.org/html/2510.10964v1)). "Efficient Reasoning"을 제목에 내건 논문이라면 tok/s만으로는 효율을 주장할 수 없다.

### 오차는 분기점과 KV 경로에 집중된다

QWER 목적함수 설계의 직접 근거가 되는 메커니즘은 셋이다. 첫째, 양자화 모델과 FP 모델의 토큰 단위 KL은 "Wait/But/Alternatively" 같은 망설임·분기 표지에서 가장 크고, 수식과 서식 토큰에서 가장 작다. 위치별 KL은 다음 토큰 엔트로피와 **Spearman ρ=0.92**로 상관한다. 고엔트로피 위치에서는 overthinking 표지가 top-20에 2~4배 더 자주 들어온다 [V] ([arXiv 2606.00206](https://arxiv.org/html/2606.00206)). 둘째, 뒤쪽 추론 단계는 긴 KV 이력을 읽으므로 오차가 시퀀스를 따라 누적된다. 그런데 짧은 구간으로 캘리브레이션하면 뒤 단계가 참조하는 앞 문맥을 놓친다 [V] ([arXiv 2610.15259](https://arxiv.org/html/2610.15259)). LAQuant는 gradient 방향 분석으로 두 원인을 지목했다. E2E 감독이 softmax Fisher 계량을 통해 KV 충실도를 약화시키는 문제와, 캘리브레이션 분포가 배포 분포와 Hessian 부분공간에서 어긋나는 문제다. 그 결과 PPL과 짧은 디코딩은 멀쩡한데 긴 추론만 깨진다고 설명한다 [초록] ([arXiv 2605.08755](https://arxiv.org/abs/2605.08755)). 셋째, PTQ는 개념 오류보다 방법·실행 오류를 크게 늘리고, 첫 오류 단계가 최종 답까지 연쇄된다 [초록] ([arXiv 2505.11574](https://arxiv.org/abs/2505.11574v4)).

여기서 나오는 설계 함의는 이렇다. weight-only 양자화라도 K/V projection 가중치의 오차가 KV 캐시를 바꾸므로, 오차는 KV 경로를 따라 누적된다. 그러니 QWER처럼 weight-only 범위에서도 **긴 지평(long-horizon) 목적함수가 정당화된다** [제안]. 다만 weight-only 오차와 KV-only 오차의 위치별 누적 곡선을 직접 비교한 연구는 찾지 못했다. 이 공백은 QWER의 분석 절(analysis section)이 채울 수 있다.

## 경쟁 논문 지형: 남은 빈자리는 "가중치에 새긴 길이 제어"다

### 경쟁 논문별 차이

아래 표는 가장 가까운 경쟁 논문들이 무엇을 했는지, QWER가 어디서 달라야 하는지를 정리한 것이다.

| 논문 | 설정 | 핵심 기법 | 길이 처리 | 확인된 핵심 수치 | QWER와의 차이 |
|---|---|---|---|---|---|
| **LAQuant** (2605.08755, SNU) | weight-only W3G128, Qwen3 1.7B/4B/8B, R1-Llama-8B | 층 단위 QAT(EfficientQAT 코드), 1-layer lookahead 손실, OpenR1-Math 4,096×2048 캘리브레이션 | 명시적 길이 목적 없음 | Qwen3-4B W3 AIME25: LAQuant 54.69, ParoQuant++ 52.76, ParoQuant 39.58, R-QAT 35.31. 디코딩 3.42×(A6000) [V/초록] ([arXiv 2605.08755](https://arxiv.org/html/2605.08755)) | **가장 직접적 경쟁자**. QWER는 층 단위 대신 출력 분포 단위 목적, 길이·종료 보존, on-policy prefix로 차별화 |
| **Reasoning-QAT** (2601.14888, Huawei) | 2~4-bit QAT, R1-Qwen-1.5B, Qwen3-0.6B/4B | KD(FP 교사 KL) + PTQ 초기화 + GRPO RL, OpenR1-Math 94k | 길이 목적 없음 | Qwen3-0.6B MATH-500 GPTQ 대비 +44.53%(절대/상대 불명) [초록] ([arXiv 2601.14888](https://arxiv.org/abs/2601.14888)). 학습 설정 6,000 step, GRPO 250 step [V] ([arXiv 2601.14888](https://arxiv.org/html/2601.14888)) | QWER는 KD를 기본으로 받아들이되, 토큰 가중·표지 질량 정합으로 KD의 "균일 토큰 KL"을 개선 |
| **2606.00206** (Meta) | W3/W4 GPTQ/AWQ, W4A4KV4 FlatQuant | 진단 + 추론 시점 overthinking 표지 50개 logit penalty(λ 0.5~4) | 사후 패치, 학습 없음 | CoT −12~23%, AWQ-3bit +6.2pt, overthinking 오류 139→58 [V] ([arXiv 2606.00206](https://arxiv.org/html/2606.00206)) | QWER는 같은 현상을 **가중치에 고정**. 둘을 결합해 상보성도 보여야 함 |
| **2606.25519** (UIUC 외) | INT4/INT3 RTN/GPTQ/AWQ/HQQ/ParoQuant, Qwen3-4B/30B-A3B, Phi-4-RP | 진단, CTIR 지표, 완화책 비교 | 지표만 제안. 반복 penalty·간결 프롬프트는 정확도 손실 | 완화책 중 DiscQuant(QAT)만 정확도와 길이를 함께 개선(68%·9.5k vs BF16 73%·8.5k) [V] ([arXiv 2606.25519](https://arxiv.org/html/2606.25519v1)) | 100문항·temperature 0의 한계를 QWER 프로토콜이 보완. CTIR을 넘어 CPS 제시 |
| **RECAP** (2610.15259) | W4A4KV4, W4A8KV4 (FlatQuant 기반) | 현재 양자화기로 재생성한 긴 prefix에 대한 dynamic-prefix 캘리브레이션, prefix read-geometry KV 가중 손실 | 부수효과로 길이 11~14% 감소 | FlatQuant 대비 +6.3/+4.8/+6.1(R1-1.5B/7B/Qwen3-4B) [V] ([arXiv 2610.15259](https://arxiv.org/html/2610.15259)) | weight-only W3/W2 실험 없음. QWER의 on-policy prefix가 아이디어상 가장 가까우므로 **선행 기법으로 명시 인용하고 weight-only·KD 결합으로 위치 지정** |
| **AYOT** (2608.01078, Intel) | W1.58~W4A16, Qwen3 1.7B~235B-A22B | FP 모델 자기 트레이스를 캘리브레이션 문맥으로 사용, CAT-Q와 결합 | 없음 | Qwen3-4B W1.58: C4 캘리브레이션은 Math-500 0.00, AYOT는 58.40. W2 1.40→60.20. 16M 토큰까지 포화 없음 [V] ([arXiv 2608.01078](https://arxiv.org/html/2608.01078v1)) | 자기생성 캘리브레이션은 **QWER의 기여가 아니라 baseline**. AIME/GPQA 미평가 |
| **ParoQuant** (2511.10645) | weight-only, reasoning 중심 | 회전 기반 PTQ | 없음 | AWQ보다 약 10% 느리고 QTIP보다 15~30% 빠름 [V] ([arXiv 2511.10645](https://arxiv.org/html/2511.10645v2)) | LAQuant와 2606.25519가 모두 쓰는 **필수 PTQ baseline** |

### 표가 보여 주는 세 가지 빈자리

이 표에서 세 가지가 분명해진다. 첫째, **길이·overthinking을 양자화 목적함수에 직접 넣은 방법이 없다**. 길이 제어는 모두 추론 시점 방법이다(logit penalty, BitCal-TTS의 정지 제어기). BitCal-TTS는 비추론 모델에 N=54/35 샘플로만 평가돼 근거가 약하다 [초록] ([arXiv 2605.05561](https://arxiv.org/abs/2605.05561)). 둘째, **weight-only W3/W2에서 긴 지평 오차를 겨냥한 방법은 LAQuant(층 단위 1-layer lookahead)뿐이다**. 시퀀스 단위의 on-policy 보정은 RECAP이 W4A4KV4에서만 했다. 셋째, QTIP·PV-Tuning·EfficientQAT·SliM-LLM 같은 2~3-bit 최상위 방법을 긴 CoT로 평가한 공개 결과가 없다 [V, 공백 자체가 발견] ([arXiv 2406.11235](https://arxiv.org/html/2406.11235v4)). 반면 "자기생성 추론 캘리브레이션"과 "긴 시퀀스 캘리브레이션"은 이미 선점된 영역이다. 캘리브레이션 효과가 워낙 커서(GPTQ 기준 R1-1.5B +9.8pt [V] ([arXiv 2504.04823](https://arxiv.org/html/2504.04823)), Qwen3-1.7B AIME25 0.00%→22.55% [V] ([arXiv 2605.08755](https://arxiv.org/html/2605.08755))), **모든 baseline에 같은 추론 캘리브레이션을 주지 않으면 리뷰에서 비교가 무효 처리될 것**이다.

### 아직 경쟁자가 아닌 연구

RL 학습용 양자화(QeRL, FlashRL, QuRL)는 목표가 다르다. 롤아웃 가속이 목적이고 추론용 모델 압축이 아니다. 그래서 경쟁자라기보다 관련 연구에 해당한다. 그래도 QeRL이 보고한 "양자화 노이즈가 정책 엔트로피를 높여 탐색을 돕는다"는 관찰은 기억해 둘 만하다 ([ICLR 2026](https://iclr.cc/virtual/2026/poster/10006405)). QWER의 정반대 문제, 즉 엔트로피 상승이 overthinking으로 이어지는 문제와 같은 현상의 다른 얼굴이기 때문이다. QuRL의 세부 내용은 [스니펫] 수준이다 ([papernotes](https://en.papernotes.org/ICLR2026/reinforcement_learning/qurl_efficient_reinforcement_learning_with_quantized_rollout/)).

## QWER 방법 설계안: 세 단계 예산, 하나의 목적함수

### 형식 선택: 스칼라 INT를 주 트랙으로, trellis는 보조 트랙으로

2-bit 정확도만 보면 순서는 **QTIP ≈ PV-Tuning > AQLM ≈ QuIP# ≫ 스칼라 g128 PTQ**다. Llama-2-70B 2-bit Wiki2 PPL(ctx 4096)이 QTIP 3.70, PV-Tuning 3.78, AQLM 3.83, QuIP# 3.91이다(FP16 3.12) [V] ([arXiv 2406.11235](https://arxiv.org/html/2406.11235v4), [arXiv 2405.14852](https://arxiv.org/html/2405.14852v2)). 그러나 속도 쪽에서는 사정이 반대다. ParoQuant의 동일 조건 비교(batch 1, A6000)에서 Qwen3-4B 디코딩 속도는 FP16 78, **AWQ 176**, QTIP 117 tok/s였다 [V] ([arXiv 2511.10645](https://arxiv.org/html/2511.10645v2)). AQLM 1×16은 Llama-3.1-8B에서 오히려 FP16보다 느리다는 보고도 있다 [스니펫] ([CodeGEMM notes](https://en.papernotes.org/NeurIPS2025/model_compression/codegemm_a_codebook-centric_approach_to_efficient_gemm_in_quantized_llms/)). "Efficient"를 주장하는 논문이라면 **주 트랙은 스칼라 uniform INT group 형식**(W4G128, W3G128, W2G64)이어야 한다. 이 형식은 Marlin/Machete(W4)와 BitBLAS(INT2), FLUTE(3/4-bit) 커널을 바로 쓸 수 있다 [V] ([arXiv 2408.11743](https://arxiv.org/html/2408.11743v1), [BitBLAS](https://github.com/microsoft/BitBLAS), [arXiv 2407.10960](https://arxiv.org/pdf/2407.10960)). 2-bit group size는 g64로 잡는다. EfficientQAT 2-bit에서 g64와 g128의 L3-8B PPL이 9.41 대 9.80으로 차이가 확인됐다 [V] ([arXiv 2407.11062](https://arxiv.org/html/2407.11062v3)). 보조 트랙으로는 QWER 목적함수를 QTIP의 fine-tuning 단계에 이식해 **"목적함수는 형식에 묶이지 않는다"**는 주장을 뒷받침한다 [제안]. ParetoQ는 3-bit 이상에서는 fine-tuned 모델이 원래 분포 근처에서 보정되고, 2-bit 이하에서는 표현이 재구성된다고 보고했다 [V] ([arXiv 2502.02631](https://arxiv.org/abs/2502.02631)). 이를 근거로 W3은 PTQ와 가벼운 보정으로, W2는 E2E 증류로 다루는 예산 계층을 설계한다.

### 구성 요소와 목적함수 [제안]

QWER 파이프라인은 세 예산 등급(QWER-PTQ, QWER-BT, QWER-E2E)으로 나뉜다. 모든 등급이 같은 데이터와 같은 "분기 가중" 원리를 공유한다.

**(0) 데이터: 전 위치 창 샘플링.** BF16 대상 모델이 OpenR1-Math/NuminaMath 문제에 대해 스스로 생성한 `<think>` 트레이스를 쓴다(32K 한도). 기존 관행은 2,048 토큰으로 잘라 **앞부분만** 쓴다 [V] ([arXiv 2605.08755](https://arxiv.org/html/2605.08755)). QWER는 트레이스 전 구간에서 길이 2,048의 창을 임의 위치(0~32K)로 뽑는다. 창 앞의 prefix는 KV로 미리 계산한다(gradient 없음). 이 부분은 RECAP의 dynamic prefix와 같은 계보이므로 그렇게 명시해야 한다. 차이는 weight-only에 적용하고 위치 분포를 ablation한다는 점이다. AYOT에서 캘리브레이션 길이를 2048에서 4096으로 늘리자 Math-500이 58.40에서 68.60으로 올랐다 [V] ([arXiv 2608.01078](https://arxiv.org/html/2608.01078v1)). 문맥 길이 효과가 크다는 근거다.

**(1) QWER-PTQ: 엔트로피 가중 Hessian.** GPTQ/GPTAQ의 층별 Hessian H = Σ_t x_t x_tᵀ를 **H_w = Σ_t w_t · x_t x_tᵀ**로 바꾼다. 여기서 w_t = 1 + α·norm(H_FP(t))이고, H_FP(t)는 FP 모델의 다음 토큰 엔트로피다. KL과 엔트로피의 상관이 ρ=0.92라는 관찰 [V] ([arXiv 2606.00206](https://arxiv.org/html/2606.00206))에 따르면, 오차가 가장 큰 분기점 토큰의 입력 공간을 우선 보존하라는 신호가 된다. 보상 알고리즘으로는 GPTAQ의 asymmetric 보정을 쓴다. GPTAQ는 각 층의 양자화 출력을 FP 모델 출력에 맞춰 앞 층에서 누적된 오차를 줄인다 [V] ([arXiv 2504.02692](https://arxiv.org/abs/2504.02692)). 이 등급은 학습이 없고 비용은 GPTQ 수준이다. GPTQ가 캘리브레이션 도메인에 가장 민감한 방법이므로(+9.8pt) Hessian 가중의 효과도 가장 크게 나타날 것으로 예상한다.

**(2) QWER-BT: 블록 튜닝 + 표지 질량 정합.** EfficientQAT의 Block-AP 구조를 따른다. 블록 단위로 가중치와 양자화 파라미터를 학습하고, 이어서 step size만 E2E로 학습한다. 7B 기준 4.8 GPU-시간이다 [V] ([arXiv 2407.11062](https://arxiv.org/html/2407.11062v3)). 블록 재구성 손실은 위와 같은 w_t로 토큰 가중한다. E2E 단계에서는 다음 손실을 쓴다.

L = Σ_t w_t · KL(p_FP(·|x_<t) ‖ p_Q(·|x_<t)) + λ_c · Σ_t [ BKL(π_FP^C(t) ‖ π_Q^C(t)) + BKL(π_FP^M(t) ‖ π_Q^M(t)) ]

여기서 π^C(t)는 **종료·확정 토큰 집합** C = {`</think>`, EOS, `\boxed`의 첫 토큰, "Final answer" 계열}의 확률 질량이고, π^M(t)는 **망설임 표지 집합** M = {Wait, But, Alternatively, Hmm 등, 2606.00206의 50개 목록}의 질량이다. BKL은 Bernoulli KL이다. 전체 어휘에 대한 KL은 수만 개 토큰에 걸쳐 희석된다. 반면 이 항은 "언제 멈출지"와 "언제 되돌아갈지"라는 두 이진 결정의 **위험률(hazard)**을 FP 모델과 맞춘다. 2606.00206의 사후 penalty는 BF16 모델의 길이까지 5.6~10% 줄였다 [V] ([arXiv 2606.00206](https://arxiv.org/html/2606.00206)). 즉 원래 모델의 행동을 바꾼다. QWER의 정합 항은 반대로 **원래 모델의 길이 분포를 보존**하도록 설계됐다. 이 대비를 논문의 개념적 차별점으로 써야 한다.

**(3) QWER-E2E: on-policy prefix 자기증류 (W2 전용 권장).** 학습 창의 prefix 중 일부(비율 ρ_on)는 **현재 양자화 모델이 생성한 롤아웃**에서 가져온다. 롤아웃은 K step마다 갱신한다. 그 위에서 FP 교사의 분포를 따르도록 KL을 건다. off-policy KD(FP 트레이스 위의 KL)는 양자화 모델이 실제로 스스로 만든 오류 prefix, 예컨대 "Wait" 이후의 반복 루프에서 어떻게 복구하는지를 학습시키지 못한다. on-policy KD는 이 노출 편향(exposure bias)을 직접 겨냥한다. Reasoning-QAT는 KD가 견고한 목적이고, 콜드스타트만 되면 RL이 추가 이득을 준다고 보고했다 [초록] ([arXiv 2601.14888](https://arxiv.org/abs/2601.14888)). 따라서 GRPO를 붙인 변형은 선택적 상한(upper bound) 실험으로 둔다. 학습 데이터는 OpenR1-Math-220k(Apache-2.0)를 기본으로 한다. 코드·과학 일반화를 보려면 OpenThoughts3나 codeforces-cots를 섞는다 [V] ([HF OpenR1-Math](https://hf.co/datasets/open-r1/OpenR1-Math-220k), [HF OpenThoughts3](https://hf.co/datasets/open-thoughts/OpenThoughts3-1.2M)). AM-DeepSeek-R1-Distilled는 CC-BY-NC-4.0이라 피한다 [V] ([HF](https://hf.co/datasets/a-m-team/AM-DeepSeek-R1-Distilled-1.4M)).

**(4) 선택 요소: 긴 CoT KL 기반 혼합 정밀도.** 층·group별 민감도를 PPL이 아니라 **긴 추론 트레이스 위의 토큰 가중 KL**로 측정한다. 그런 다음 평균 2.5 또는 3.0 bit 예산 아래에서 HIGGS식 동적계획법으로 비트를 할당한다. HIGGS의 linearity theorem은 층별 ℓ2 오차와 PPL 증가를 선형으로 연결한다 [V] ([arXiv 2411.17525](https://arxiv.org/abs/2411.17525)). SliM-LLM은 group 단위 salience 할당으로 GPTQ 대비 2-bit PPL을 크게 줄였다 [V] ([arXiv 2405.14917](https://arxiv.org/abs/2405.14917)). 커널 복잡도가 늘어나므로 본문 주 결과는 균일 비트로 내고, 이 요소는 확장 절로 두는 것이 안전하다.

### 검증할 가설 [제안]

이 설계는 네 가지 검증 가능한 가설로 정리된다. **H1**: 엔트로피 가중 Hessian은 같은 데이터·같은 비트에서 GPTQ보다 CTIR과 overthinking 오류율을 낮춘다. **H2**: 표지 질량 정합 항은 정확도를 유지하면서 길이 분포의 오른쪽 꼬리(p90, 32K 절단율)를 줄인다. 이 효과는 BF16 모델의 길이를 줄이는 사후 penalty와 질적으로 다르다. **H3**: on-policy prefix의 이득은 생성 위치가 뒤로 갈수록, 그리고 W2에서 W3보다 커진다. **H4**: QWER는 같은 메모리 예산에서 해결한 문제당 비용을 낮춰 "큰 모델의 저비트"를 "작은 모델의 BF16"보다 Pareto 우위에 놓는다. 2504.04823은 이미 3-bit 32B(~14.5GB)가 BF16 7B를 LiveCodeBench에서 약 17pt 앞선다고 보고했다 [V] ([arXiv 2504.04823](https://arxiv.org/html/2504.04823)).

## 모델·데이터·평가 프로토콜은 선행연구와 숫자를 맞대야 한다

### 모델: 선행연구 비교군, RL형 최신 모델, 비Qwen 계열

모델은 세 층으로 구성한다. **필수 비교군**은 DeepSeek-R1-Distill-Qwen 1.5B/7B/14B/32B와 QwQ-32B다. 2504.04823, 2606.00206, 2601.14888과 숫자를 바로 대조할 수 있는 모델들이다 [V] ([arXiv 2504.04823](https://arxiv.org/html/2504.04823v2), [arXiv 2606.00206](https://arxiv.org/html/2606.00206v1)). **RL형 최신 모델**로는 Qwen3-1.7B/4B/8B(thinking)와 Qwen3-4B-Thinking-2507, MoE인 Qwen3-30B-A3B-Thinking-2507을 쓴다. LAQuant와 2606.25519의 기준점이다. 특히 **Qwen3-4B W3G128은 LAQuant의 대표 설정이므로 반드시 같은 조건으로 재현**해야 한다 [V] ([arXiv 2605.08755](https://arxiv.org/html/2605.08755), [arXiv 2606.25519](https://arxiv.org/html/2606.25519)). **계열 다양성**을 위해 Phi-4-reasoning-plus(14.7B, MIT)나 R1-Distill-Llama-8B를 넣는다 [V] ([HF Phi-4-RP](https://hf.co/microsoft/Phi-4-reasoning-plus)). 2026년 최신성을 보이려면 Qwen3.5-4B/9B/27B를 선택적으로 넣는다. 이 모델은 Gated DeltaNet과 full attention을 약 3:1로 섞은 하이브리드 구조다 [V] ([HF 블로그](https://huggingface.co/blog/mlabonne/qwen35)). 다만 체크포인트가 image-text-to-text 멀티모달이라 GPTQ/AWQ 구현이 지원하는지 먼저 확인해야 한다 [V] ([HF Qwen3.5-9B](https://hf.co/Qwen/Qwen3.5-9B)). gpt-oss-20b는 MoE 가중치가 처음부터 MXFP4라 "BF16→저비트"라는 기준점이 성립하지 않는다 [V] ([NVIDIA NIM](https://docs.api.nvidia.com/nim/reference/openai-gpt-oss-20b)). 넣는다면 별도 표로 다룬다. 2026년 7~11월에 새 오픈 추론 모델이 나왔는지는 확인하지 못했다.

### 벤치마크: 어려운 과제를 중심에 둔다

**수학**은 AIME 2024+2025(+2026), 선행연구 호환용 AIME-120, MATH-500으로 구성한다. 쉬운 대조군으로 GSM8K를 넣는다. **과학**은 GPQA-Diamond, **코드**는 날짜 창을 명시한 LiveCodeBench v6, **일반 능력**은 MMLU-Pro로 본다 [V] ([arXiv 2605.08755](https://arxiv.org/html/2605.08755), [LiveCodeBench](https://arxiv.org/html/2403.07974v2)). 어려운 과제의 손상이 가장 크므로 AIME 계열이 주 결과여야 한다. AIME 2026처럼 모델 공개 이후의 문제를 넣으면 오염 지적에 대응하기 쉽다(추론). 다만 AIME 2026 시행일과 각 모델 학습 컷오프의 선후는 확인하지 못했다. 에이전트 일반화를 보려면 2606.25519가 쓴 BFCLv4 multi-turn을 선택적으로 넣는다. 이 벤치마크에서 Qwen3-4B INT4 GPTQ의 CoT가 13.3% 늘었다 [V] ([arXiv 2606.25519](https://arxiv.org/html/2606.25519v1)).

### 프로토콜: 샘플링, 반복, 길이 보고

하니스는 **LightEval + vLLM**을 쓴다. 샘플링은 모델 카드 권장값을 따른다. R1-distill은 T=0.6, top-p 0.95이고, Qwen3는 top-k 20과 min-p 0을 더한다. 최대 생성은 32,768 토큰(Qwen3 경시대회는 38,912)이다. 시스템 프롬프트는 쓰지 않고, 수학에는 `\boxed{}` 프롬프트를 쓴다 [V] ([arXiv 2504.04823](https://arxiv.org/html/2504.04823v2), [HF Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [HF R1-Distill](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B)). **greedy 디코딩은 쓰지 않는다**. Qwen3 카드가 반복 루프 위험을 들어 명시적으로 권하지 않기 때문이다. 2606.25519가 temperature 0·100문항으로 평가한 것은 그 논문 스스로 밝힌 약점이다 [V] (같은 출처들). 반복 횟수는 AIME류는 문항당 n=32의 avg@32, 나머지는 3 seed 평균에 4~8 샘플로 잡는다. 신뢰구간은 문항 단위 쌍체 bootstrap 95%로 표기한다. 이는 기존 논문들이 신뢰구간 있는 길이 통계를 내지 않았다는 공백을 메운다 [제안].

길이 보고 항목은 다음과 같다. 평균, 중앙값, p90 CoT 토큰(think 구간과 답변 구간 분리), BF16 대비 CTIR(정답 여부별), 32K 절단율, overthinking 오류율, n-gram 반복 루프율이다. overthinking 오류는 2606.00206의 정의대로 "트레이스 중간에 정답이 나타났지만 최종 답이 틀린 경우"로 센다. 반복 루프율은 일관되게 보고된 적이 없는 지표다 [V, 공백] ([arXiv 2606.00206](https://arxiv.org/html/2606.00206)). PPL은 핵심 선행연구 두 편이 보고하지 않으므로 필수는 아니다. 그래도 양자화 커뮤니티를 위해 WikiText2/C4 PPL을 부록에 넣는다. LAQuant는 ctx 8192에서 이를 보고했다 [V] ([arXiv 2605.08755](https://arxiv.org/html/2605.08755)). "PPL은 비슷한데 AIME는 크게 다르다"는 대비 자체가 PPL 무용론의 근거가 된다.

### 캘리브레이션 공정성: 모든 방법에 같은 추론 데이터를

기본 캘리브레이션은 BF16 대상 모델의 자기생성 트레이스 128×2048이다. LAQuant와 맞추기 위해 OpenR1-Math 4,096×2048 설정도 함께 돌린다. AWQ, ParoQuant, EfficientQAT, LAQuant를 포함한 **모든 baseline에 같은 추론 데이터와 같은 토큰 예산**을 준다. LAQuant가 쓴 "matched calibration" 원칙이다 [V] ([arXiv 2605.08755](https://arxiv.org/html/2605.08755)). 2606.25519의 "Qwen3-4B INT3 GPTQ 정확도 28%→65%, CoT 30k→12k" 수치는 한 노트에서는 본문으로, 다른 노트에서는 검색 스니펫으로 확인됐다. 확신도는 **[중간]**이므로 인용 전에 표를 다시 확인해야 한다 ([arXiv 2606.25519](https://arxiv.org/html/2606.25519v1)). "자기생성 트레이스 대 외부 R1 트레이스" 비교는 체계적으로 다룬 논문이 드물다. Reasoning-QAT도 하지 않았다 [V] ([arXiv 2601.14888](https://arxiv.org/html/2601.14888)). 그러니 QWER ablation에 넣으면 부수적 기여가 된다.

## 실험 표와 ablation: 리뷰어 질문에 하나씩 답하는 구성

### 효율 지표: tok/s에서 해결한 문제당 비용으로

효율 지표는 메모리, 지연, 총 토큰 비용을 한 체계로 묶는다. 정의는 다음과 같다 [제안, 근거는 아래 인용]. 문제 i에 쓴 비용 C_i는 벽시계 시간 × GPU 단가, 또는 GPU-초(선택적으로 NVML로 적분한 에너지 J)다. **CPS(Cost per Solved Problem) = Σ_i C_i / Σ_i 정답_i**로 정의한다. 짝 지표인 **TPS(Tokens per Solved Problem) = Σ_i T_i / Σ_i 정답_i**는 "정답 1개당 1k 토큰" 효율 E₀ = 1000·P(성공)/E[T]의 역수에 해당한다. 비율-합 추정은 2602.09805의 방식이다 ([arXiv 2602.09805](https://arxiv.org/html/2602.09805v1)). 하드웨어 없이 계산하는 해석적 대리 지표로는 bit-token 비용 ≈ (bits/weight × N + KV bytes/token × T̄/2) × T̄를 쓴다. 메모리 대역폭에 묶인 디코딩 모델에서 "가중치 바이트 × 토큰 수"가 비용을 결정한다는 직관을 수식으로 옮긴 것이다. 메모리 예산 M = M_weights + M_kv(T, G)라는 전례가 "Not All Bits Are Equal"에 있다 [V] ([arXiv 2510.10964](https://arxiv.org/html/2510.10964v1)). 32K 한도에 걸려 실패한 샘플은 전체 예산을 소비한 것으로 계산해야 한다. 그래야 길이 증가의 비용이 숨지 않는다. 노트 조사 범위 안에서는 양자화 모델에 대해 이런 "문제당 메모리×시간" 지표를 정의한 논문을 찾지 못했다. 다만 신규성을 주장하기 전에 표적 검색을 한 번 더 해야 한다.

KV 메모리 분해도 반드시 보여야 한다. Qwen3-4B는 4-bit 가중치가 약 2.49GB인데 30k 토큰 생성의 KV는 약 4.12GB다. 긴 CoT에서는 **KV가 가중치보다 크다** [V] ([arXiv 2510.10964](https://arxiv.org/html/2510.10964v1)). 따라서 weight-only 양자화의 메모리 이득은 짧은 생성에서 과대평가된다. QWER가 길이를 줄이면 KV 메모리도 함께 준다. 이것은 길이 보존 목적함수가 메모리 지표에서도 이득이라는 논거가 된다. 속도는 배치에 따라 달라진다. Marlin W4는 batch 16~32에서 약 3.9배지만 batch 128에서는 약 1.5배로 줄어든다 [V] ([arXiv 2408.11743](https://arxiv.org/html/2408.11743v1)). 그래서 batch 1/8/32/max를 모두 보고한다. 측정 방식은 ParoQuant 방식을 따른다. 같은 프레임워크(HF + torch.compile + CUDA Graphs)에서 dequant 부분만 바꿔 batch 1 디코딩 속도를 재고, vLLM 서빙 처리량을 함께 잰다 [V] ([arXiv 2511.10645](https://arxiv.org/html/2511.10645v2)). 하드웨어는 batch 1용 RTX 4090/A6000, 서빙용 A100/H100, 선택적으로 FP4 비교용 Blackwell을 쓴다. 4-bit 영역에서는 NVFP4/MXFP4 결과를 함께 넣는 것이 2026년 리뷰어 기대에 맞다. MR-GPTQ는 MXFP4를 NVFP4 대비 1~2% 이내로 끌어올렸다 [V, 저자 측정 속도] ([arXiv 2509.23202](https://arxiv.org/pdf/2509.23202)).

### 본문 표 구성 [제안]

| 표 | 내용 | 행 | 열 | 답하는 질문 |
|---|---|---|---|---|
| **T1 주 결과** | 정확도 | 모델 {R1-Qwen 1.5B/7B/14B/32B, Qwen3-4B/8B, Qwen3-30B-A3B, Phi-4-RP} × 비트 {W4G128, W3G128, W2G64} × 방법 {RTN, GPTQ, GPTAQ, AWQ, HQQ, ParoQuant, EfficientQAT, LAQuant, Reasoning-QAT(KD), QWER-PTQ/BT/E2E}, W2에는 QTIP·AYOT 추가 | AIME24/25/26, AIME-120, MATH-500, GPQA-D, LCB-v6, 평균 ± 95% CI | QWER가 같은 데이터·같은 비트에서 이기는가 |
| **T2 길이·행동** | 길이 분포 | T1의 핵심 행(Qwen3-4B, R1-1.5B/7B) | 평균·중앙·p90 토큰, CTIR(정답/오답별), 32K 절단율, overthinking 오류율, 반복 루프율 | 길이 증가를 가중치 수준에서 막았는가 |
| **T3 효율** | 시스템 비용 | Qwen3-4B, R1-7B, R1-32B × {BF16, W4, W3, W2} | 가중치 GB(scale 포함), 피크 메모리(KV 포함, 8k/16k/32k), batch-1 tok/s, vLLM 처리량(b=1/8/32/max), 문제당 E2E 지연, TPS, **CPS** | tok/s 이득이 토큰 증가로 상쇄되지 않는가 |
| **T4 동일 예산 프론티어** | compute-optimal | Qwen3 {1.7B, 4B, 8B, 14B, 32B} × {BF16, W4, W3, W2} | 같은 메모리·같은 CPS에서의 정확도(그림 + 표) | 큰 모델의 저비트가 작은 모델의 BF16을 이기는가(H4) |
| **T5 상보성** | 추론 시점 기법과 결합 | GPTQ, AWQ, QWER × {없음, 2606.00206 logit penalty} | 정확도, CTIR | QWER와 사후 penalty는 대체재인가 보완재인가 |
| **T6 일반 능력** | 부작용 | 주요 방법 | WikiText2/C4 PPL(ctx 8192), MMLU-Pro, ARC/HellaSwag zero-shot | 추론 특화 목적이 일반 능력을 해치는가 |
| **T7 양자화 비용** | 제작 비용 | 모든 방법 | GPU-시간, 피크 메모리, 데이터 토큰 수 | QWER-PTQ/BT가 QAT 대비 비용 우위인가 |

T1의 주 비교는 **Qwen3-4B W3G128의 AIME25**다. LAQuant가 같은 설정에서 54.69를 보고했다 [V] ([arXiv 2605.08755](https://arxiv.org/html/2605.08755)). QWER-BT(블록 튜닝 등급)가 이 수치를 비슷한 비용으로 넘거나, QWER-PTQ(학습 없음)가 근접하는 것이 가장 강한 서사다. 다만 LAQuant 숫자를 그대로 가져오면 하니스와 샘플 수가 달라 비교가 어긋난다. LAQuant의 n과 최대 길이는 본문 절단으로 확인하지 못했다. 공개 코드가 있다면 같은 하니스로 재현하고, 없다면 보고 수치와 재현 수치를 함께 쓴다.

### Ablation 목록 [제안]

| 번호 | 축 | 변형 | 고정 조건 | 확인할 것 |
|---|---|---|---|---|
| A1 | 토큰 가중 | w_t = 1 / 엔트로피 / FP-Q KL / 표지 토큰만 / 무작위 가중(통제) | Qwen3-4B W3, QWER-PTQ | H1. 2606.00206의 "저KL 토큰 penalty는 역효과" 통제와 같은 논리 |
| A2 | 표지 정합 항 | λ_c ∈ {0, 0.1, 0.3, 1}. C만 / M만 / C+M | QWER-BT | H2. 정확도와 p90 길이의 trade-off |
| A3 | 표지 집합 | 수작업 50개 목록 vs 데이터로 고른 고KL 상위 k개 | QWER-BT | 수작업 목록 의존성 제거 |
| A4 | 창 위치 | 앞부분만(0~2K) / 균등 전 구간 / 뒤쪽 편중 | QWER-PTQ, BT | 긴 지평 오차 겨냥 효과 |
| A5 | prefix 출처 | FP 트레이스만(off-policy) / 양자화 롤아웃 ρ_on ∈ {0.25, 0.5, 1} / 갱신 주기 K | QWER-E2E, W2 | H3. RECAP dynamic prefix의 weight-only 판 |
| A6 | 캘리브레이션 원천 | WikiText2 / C4 / 외부 R1 트레이스(OpenR1-Math) / 자기생성 / 코드 CoT / 혼합 | 모든 방법 | 자기생성 대 외부 교사(미개척 비교) |
| A7 | 데이터 규모 | {128, 512, 4096} 샘플 × {2048, 4096} 길이 | QWER-PTQ | AYOT의 "16M 토큰까지 포화 없음"과 비교 |
| A8 | 보상 알고리즘 | RTN / GPTQ / GPTAQ (모두 가중 Hessian) | W3 | 기여 분리 |
| A9 | 형식 | INT g128 / g64 / 블록 Hadamard + INT / QTIP 위 QWER 목적 | W2, W3 | 형식 비의존성 |
| A10 | 혼합 정밀도 | 균일 / 긴 CoT-KL 기반 DP / PPL 기반 DP | 평균 2.5·3.0 bit | 민감도 측정 지표가 PPL이어도 되는가 |
| A11 | 학습 등급 | PTQ → BT → E2E → E2E+GRPO | Qwen3-4B W2 | 비용 대비 이득 곡선 |
| A12 | 오차 위치 분석 | 토큰 위치별 FP-Q KL 곡선. weight-only vs KV4-only vs W+KV | R1-7B | weight 오차의 KV 경로 누적(분석 공백 채우기) |
| A13 | 병렬 스케일링 | majority@k, best-of-N에서 양자화 오차의 샘플 간 상관 | W3 | 아무도 보지 않은 test-time scaling × 양자화 |

A12와 A13은 노트에서 확인된 **분석상의 공백**을 직접 채운다. weight-only와 KV-only 오차의 위치별 누적 비교, 그리고 병렬 스케일링에서의 오차 상관이다. 방법 성능과 별개로 논문의 과학적 기여를 받쳐 준다.

## 위험 요소와 투고 전 확인할 것

### 설계상의 위험

가장 큰 설계 위험은 표지 질량 정합 항이 **표지 목록 선택에 과적합**한다는 비판이다. 2606.00206에서 저KL 토큰을 penalty하면 길이가 최대 41% 늘고 정확도가 9.5pt 떨어졌다. 표지를 오히려 강화하면 길이가 445% 늘고 정확도가 34pt 떨어졌다 [V] ([arXiv 2606.00206](https://arxiv.org/html/2606.00206)). 목록 선택이 결과를 크게 좌우한다는 뜻이다. 그러니 A3의 데이터 기반 목록이 수작업 목록과 비슷한 성능을 내야 방법의 일반성이 선다. 두 번째 위험은 반대 입장(steelman)이다. "길이 증가는 원인이 아니라 증상이므로, 분포 KL만 충분히 줄이면 길이는 저절로 돌아온다." 실제로 DiscQuant(QAT)만으로도 정확도와 길이가 함께 개선됐다 [V] ([arXiv 2606.25519](https://arxiv.org/html/2606.25519v1)). QWER는 A2에서 λ_c=0(순수 토큰 가중 KD)과 비교해, **같은 KL에서 길이 꼬리가 추가로 줄어드는지**를 보여야 이 반론을 넘을 수 있다. 세 번째 위험은 효율 주장의 근거다. 2/3-bit 이득은 전용 커널이 없으면 지연이 아니라 **메모리**에서 나온다. 그러니 CPS 개선이 "토큰 감소" 때문인지 "커널" 때문인지를 분리해 보고해야 한다.

### 근거상 확인할 것

근거 쪽에서 투고 전에 확인할 항목은 다음과 같다. LAQuant의 다른 모델(Qwen3-1.7B/8B, R1-Llama-8B) 표와 길이 효과, Reasoning-QAT의 2/3-bit 수치(특히 +44.53%가 절대인지 상대인지), Ascend NPU 연구(2602.17693)의 표. 이 연구의 3-bit GPTQ 5~13pt 손실은 **[스니펫]**이다 ([arXiv 2602.17693](https://arxiv.org/pdf/2602.17693)). 2606.25519의 캘리브레이션 샘플 수도 미공개라 확인이 필요하다. 2026년 10~11월에 RECAP 이후 새로 나온 weight-only 추론 양자화 논문이 있는지도 조사 범위상 놓쳤을 수 있다. 제출 직전에 arXiv를 다시 검색해야 하는 이유다.

## 결론

이 노트들을 종합하면 문제를 다르게 정의해야 한다. "저비트 가중치가 추론 정확도를 떨어뜨린다"는 틀은 2025년의 것이다. 2026년의 증거는 **양자화가 모델의 멈추는 결정과 되돌아가는 결정을 교란하고, 그 결과가 토큰 비용으로 청구된다**는 쪽을 가리킨다. 이 관점에서 보면 길이는 부작용 지표가 아니라 최적화 대상이다. QWER의 설계는 FP 모델과 양자화 모델이 정답을 맞히는지만 비교하는 데서 그치지 않는다. 같은 문제를 같은 시점에 끝내는지까지 맞추게 하고, 그 결과를 해결한 문제당 비용으로 정산한다. 그렇게 하면 경쟁 논문들이 각각 따로 다룬 세 조각을 하나의 기여로 묶을 수 있다. LAQuant의 weight-only 긴 지평 보정, 2606.00206의 분기 토큰 진단, 2606.25519의 비용 문제 제기다.

실행 우선순위는 분명하다. 처음 2~3주는 Qwen3-4B W3G128 한 설정에 집중한다. 공정한 추론 캘리브레이션으로 GPTQ, ParoQuant, LAQuant baseline을 재현하고, QWER-PTQ의 엔트로피 가중 Hessian(A1)과 QWER-BT의 표지 정합 항(A2)이 CTIR과 p90 길이를 움직이는지부터 확인한다. 이 두 신호가 나오지 않으면 on-policy E2E와 혼합 정밀도를 확장해도 논문의 중심이 서지 않는다. 신호가 나오면 W2와 모델 확장, 그리고 CPS 프론티어(T4)가 논문의 "Efficient"를 증명하는 마지막 조각이 된다.
