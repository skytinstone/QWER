# 2차 독립 리뷰 종합 (ARR 형식, 리뷰어 10명)

작성 2026-12-20. 대상: 익명판 `paper/ACL.pdf` (커밋 bbff7be).

리뷰어는 10명이고, 서로의 결과를 보지 않고 독립적으로 평가했다.
- 각 리뷰어가 받은 자료는 익명판 PDF와 ACL 채택 단독 저자 논문 3편이다: Buder-Gröndahl 2024 short, Bird 2024 long, Mohammad 2022 long.
- 재현성 리뷰어(R5)만 레포를 읽기 전용으로 열람했다.
- 개별 리뷰 원문은 `reviews_round2/R*.md`에 있다.

## 1. 점수

| 리뷰어 (관점) | Soundness | Excitement | Overall | 재현성 | 권고 |
|---|---|---|---|---|---|
| R1 통계·사전등록 | 3.5 | 3 | **3.5** | 4 | Main (경계선) |
| R2 양자화 | 3.5 | 2.5 | 3 | 5 | Findings |
| R3 추론 모델 | 3.5 | 3 | 3 | 5 | Findings |
| R4 Area Chair (해석·분석 트랙) | 3.5 | 2.5 | 3 | 5 | Findings |
| R5 재현성 | 3.5 | 3 | 3 | 4 | Findings |
| R6 새로움 회의론 | 3.5 | 2.5 | 3 | 4 | Findings |
| R7 글쓰기·구성 | 3.5 | 3 | 3 | 4 | Findings |
| R8 사후 메커니즘 회의론 | 3.5 | 3 | 3 | 5 | Findings |
| R9 실무 배포 | 3.5 | 3 | 3 | 5 | Findings |
| R10 일반 + ARR 규정 | 3.5 | 2.5 | 3 | 4 | Findings |
| **평균** | **3.5** | **2.8** | **3.05** | 4.5 | **Findings 9 / Main 1** |

R1, R3, R7, R8, R10은 "제목과 초록의 과장을 고치면 Overall이 3.5(Main 경계선)로 오른다"고 명시했다. 이 중 R1은 이미 3.5를 줬고, 그 조건으로 제목과 초록을 좁힐 것을 걸었다.

## 2. 강점 (거의 모든 리뷰어가 공통으로 꼽은 것)

1. **사전등록된 2×2 확증 설계.** Holm 보정, TOST, BF16 반복 실행에서 잰 잡음 기준, 두 척도(풀린 문제 대 전체 샘플)와 두 문제 집합에서 결정이 일치해야 한다는 규칙이 있다. 10명 모두 "분석 논문으로서는 보기 드문 엄밀함"이라고 평가했다.
2. **보정 효과 C = +0.69가 크고 견고하다.** 두 척도와 잡음 기준을 모두 통과했고, R1-7B에서도 재현됐다(T1).
3. **풀린 문제 길이와 전체 샘플 길이를 분리했다.** 정확도 하락이 길이 증가처럼 보이는 교란을 피했다. R1-1.5B 사례(풀린 문제 길이는 그대로인데 잘림과 루프가 늘어남)가 이를 잘 보여준다.
4. **투명성.** 결정 기록, Deviation, 사후 표시가 빠짐없이 있다. R5가 jsonl에서 C, D, I, T1, T2, ρ, 루프율, 잘림률, AIME 정확도를 독립적으로 다시 계산했고, **모두 정확히 일치했다**.
5. **실무적 가치.** 선행 보고들이 서로 다른 이유가 보정 데이터에 있다는 설명(표 1)과 체크리스트가 쓸모 있다.

## 3. 약점 (지적한 리뷰어 수 순서)

| # | 약점 | 지적 | 제출 전 수정 |
|---|---|---|---|
| W1 | **제목과 초록이 과장한다.** "Not Decoding"은 기각하지 못한 결과를 '효과 없음'으로 쓴 것이다(최소 검출 효과 약 0.21, CTIR 상호작용 I, AIME D=+0.10). "Perplexity Misses It"은 사후 분석이고 거의 순환논리다(WikiText로 보정한 모델을 WikiText PPL로 평가). "Reasoning Models"는 복수인데 확증 대상은 체크포인트 1개이고, R1-8B는 self 보정에서도 +45% 늘었다. "resolve the disagreement"도 Lian의 +48.7%를 설명하지 못한 채 쓴 표현이다. | 10/10 | 가능 (문장) |
| W2 | **T2를 용량-반응으로 볼 수 없다.** 새 셀(25/50/75%)은 +4/+4/−7%로 문턱 형태이고, 기울기는 이미 맹검 해제된 양 끝점(f=0, 1)에서 나온다(R5: 끝점의 기여 +0.537, 새 셀의 기여 −0.057). 초록의 "confirms that length rises with the share"와 "outputs did not exist"는 끝점 셀에 대해서는 사실이 아니다. | 9/10 | 가능 (문장) |
| W3 | **길이 증가가 전반적 손상과 섞여 있다.** 길이가 는 셀은 모두 정확도가 크게 떨어졌다(W3-wiki −19~21pt, RTN −42pt, R1-8B −9pt). "보정 때문"인지 "손상된 모델이 길게 쓰기 때문"인지 구분하지 못한다. 손상 수준을 맞춘 비교가 없다. | 6/10 | 일부 (서술·한계, 사후 분석 추가) |
| W4 | **KL 상관(M1)은 두 군집에서 나온다.** 보정원 라벨만으로도 ρ=0.86이다(R5). draws 2–4를 더한 뒤에야 유의해졌고(이전 n=6은 p=0.07), **부록 A에는 "draws 2–4를 검정에서 뺐다"는 틀린 문장이 있다.** | 6/10 | 가능 (사실 오류 수정 필수) |
| W5 | **새로움과 선행연구 위치가 약하다.** Williams & Aletras (ACL 2024), Self-calibration (NAACL 2025), Liu et al. 2025a §4.2(GPTQ 보정 도메인 효과)가 빠져 있거나 논의되지 않았다. **Liu et al.의 결과를 "no longer outputs"라고 쓴 것은 부정확하다.** 초록은 그렇게 말하지만 §4.1은 W3G128의 작은 모델에서 출력이 길어진다고 보고한다(원문 확인함). | 5/10 | 가능 (인용·서술) |
| W6 | **"보정 데이터"가 여러 요인의 묶음이다.** self와 WikiText는 도메인, 형식, 생성자가 모두 다르다. 같은 도메인이지만 self가 아닌 수학 텍스트(다른 모델의 궤적, 참조 해답)로 보정한 대조군이 없다. NuminaMath(+15.5%, R1-7B)와 R1-8B 결과는 'self'가 핵심 요인이 아닐 수 있음을 시사한다. | 4/10 | 일부 (서술·한계, 실험 추가는 선택) |
| W7 | **본문만으로 읽히지 않는다.** 셀별 표, 잡음 기준 표, 예시가 모두 부록에 있다. draws 2–4는 어느 표에도 없다. | 5/10 | 가능 (부록 표에 draws 추가; 본문 압축 표는 쪽수 문제) |
| W8 | **T3에 대조가 없다.** 길이가 늘지 않은 셀(mix25, W4)도 구간 수가 늘었으므로, "늘어난 셀에서 구간이 많다"는 것만으로는 약하다. | 3/10 | 가능 (서술) |
| W9 | **익명성 위험(중간).** 원고에 "the windows of Shin (2026)", "come from Shin (2026)", Limitations의 "Overlap with the earlier report" 같은 표현이 있어 저자를 추정할 수 있다. | 2/10 | 가능 (서술) |
| W10 | **D에 대해 더 강하게 말할 수 있다.** 관측 CI [−0.08, +0.03]가 이미 0.09보다 큰 효과를 배제한다. 최소 검출 효과 0.21보다 이 구간을 쓰면 "큰 디코딩 효과는 없다"를 주장할 수 있다. | 2/10 | 가능 (오히려 강점이 됨) |
| W11 | **기타.** 그림 1의 self −14%는 공통 집합 값이라 표 5의 −8.2%와 다르다(캡션 설명 필요). 그림 8과 본문의 루프 수치 정의가 다르게 보인다. 데이터·모델 라이선스가 적혀 있지 않다. bib 형식이 중복된다. §3.5에 동사가 빠진 문장이 있다. W3-self가 유의하게 짧은데도 판정이 "inconclusive"인 것은 판정 규칙에 '짧아짐' 범주가 없어서다. 반올림이 두 곳에서 다르다(+12.4 대 12.5, −7 대 −7.5). | 1–3 | 가능 |
| W12 | **비용 계산이 없다.** 가짜 양자화라 처리량과 메모리를 잴 수 없다. 정답당 토큰, KV 캐시, W4-self와의 비교도 없다. | 1/10 | 일부 (정답당 토큰은 이미 있는 데이터로 가능) |

### 확인한 사실관계
- **부록 A 오류 (W4): 사실이다.** M1의 n=12에는 draws 2–4가 들어 있다. 검정에서 뺀 것은 Deviation 3 설정뿐이다. 반드시 고친다.
- **Liu et al. (W5): 부분적으로 사실이다.** arXiv v2의 초록은 "quantized models do not exhibit increased output lengths"라고 쓴다. 그러나 §4.1은 "under more aggressive low-bit quantization (e.g., W3G128 and W4A4KV4), LLMs tend to produce longer outputs … particularly pronounced in smaller models"라고 쓴다. §4.2에는 GPTQ 보정을 WikiText2에서 NuminaMath로 바꾸면 R1-1.5B의 평균 정확도가 +9.8 오른다는 결과가 있다.
- **추가할 인용(서지 확인 완료):**
  - Williams & Aletras, ACL 2024 (2024.acl-long.544)
  - Williams, Chrysostomou & Aletras, NAACL 2025 (2025.naacl-long.509)
  - Dutta et al., NeurIPS 2024 ("Accuracy is Not All You Need", KL과 정답 뒤집힘)
  - Jaiswal et al., ICLR 2024 (퍼플렉시티가 압축 손상을 놓친다는 선행 근거)
  - Zhang et al., ICLR 2026 (arXiv 2504.02010)
- **루프 수치 (W11):** 본문의 "loops from 0.4% to 31.2%"는 jsonl 기준으로 맞다. 그림 8은 '잘림'과 '잘리지 않은 루프'를 나눠 그리기 때문에 숫자가 달라 보인다. 캡션에 설명을 넣는다.

## 4. 제목

**10명 모두 "수정"으로 판정했다(R10은 "교체에 가까운 수정").** 공통 이유는 다음과 같다.
- "and Perplexity Misses It"을 빼야 한다: 10/10. 사후 분석이고 순환적이다.
- "Not Decoding"을 완화해야 한다: 9/10. 효과가 없다는 주장이 아니라 검출하지 못한 것이다.
- "3-Bit Reasoning Models"를 좁혀야 한다: 8/10. 확증 대상은 체크포인트 하나다.
- 17단어로 길다: R7.

리뷰어들이 낸 대안은 두 가지로 모인다.
- **의문문형** (R3, R6, R9, R1, R10, R4, R8):
  - "Why Do 3-Bit Reasoning Models Think Longer? A Preregistered Test of Calibration Data and Decoding"
  - "Does 3-Bit Quantization Make Reasoning Models Think Longer? It Depends on the Calibration Data"
- **단수·범위 한정형** (R1, R2, R5, R7, R8):
  - "Calibration Data, Not Decoding, Drives Token Inflation in a 3-Bit GPTQ Reasoning Model: A Preregistered 2×2 Study"

### 권고
1. **(추천) Does Three-Bit Quantization Make Reasoning Models Think Longer? It Depends on the Calibration Data**
   - 질문은 일반적으로 던지고, 답은 확증된 범위(보정 데이터)만 말한다.
   - 디코딩이나 퍼플렉시티에 대한 과장이 없다.
   - 선행 보고들 사이의 불일치를 풀어 주는 논문이라는 성격이 잘 드러난다.
2. Why Do Three-Bit Reasoning Models Think Longer? A Preregistered Test of Calibration Data and Decoding
   - 설계와 사전등록을 앞세우는 안이다. 엄밀함이 강점이라는 평가와 맞는다.

## 5. 수정 계획 (제출 전, 우선순위 순)

| 순위 | 작업 | 대응 약점 | 성격 |
|---|---|---|---|
| 1 | 제목 교체, 초록 재작성. "no decoding effect detected; the interval excludes effects larger than about 9%"로 쓰고, T2는 문턱 효과로, 퍼플렉시티는 본문 사후 분석에만 남긴다. | W1, W2, W10 | 문장 |
| 2 | 부록 A의 draws 2–4 문장을 바로잡고, n=6 결과(p=0.07)와 보정원 라벨만으로 얻은 ρ를 함께 보고한다. | W4 | 사실 오류 |
| 3 | Liu et al. 서술을 바로잡고, Williams & Aletras 2024 / 2025, Dutta, Jaiswal을 인용한다. 관련연구에 "무엇이 새로운가"를 명시한다(길이로 나타나는 손상, 디코딩 대 보정의 분리, 풀린 문제 길이, 반성 구간). | W5 | 문장·인용 |
| 4 | 손상과 길이의 관계를 사후 분석으로 덧붙인다: 정확도 손실을 통제한 비교, KL–길이 그림에 RTN 표시. 한계 절에 "보정 데이터는 여러 요인의 묶음"을 적는다. | W3, W6 | 사후 분석·한계 |
| 5 | T3 서술을 고친다(길이가 늘지 않은 셀도 구간이 늘었음). D 구간을 근거로 쓴다. | W8, W10 | 문장 |
| 6 | 익명성 문장을 정리한다("the windows of Shin (2026)" → "released calibration windows of Shin (2026)" 등). | W9 | 문장 |
| 7 | 부록 표 5에 draws 2–4를 추가하고, 그림 1과 그림 8의 캡션을 고치고, 라이선스·bib·오탈자·반올림을 정리한다. | W7, W11 | 정리 |
| 8 | (선택) 정답당 토큰과 W4-self 비교 문장을 추가한다. | W12 | 문장 |

추가 실험은 이번 계획에 넣지 않았다. 손상 수준을 맞춘 셀, 다른 모델의 궤적으로 보정한 셀, 다른 양자화기(AWQ) 셀이 여기에 해당한다. 마감(1/4)과 Pod 비용을 고려해 결정해야 한다.
