# ACL 2027 결정 기록

`docs/preregistration_acl.md` 를 고정한 뒤 기준·설계를 바꾸면 날짜, 바꾼 내용, 이유, 결과를 보기 전인지 후인지를 적는다.

| 날짜 | 내용 | 이유 | 결과 확인 전/후 |
|---|---|---|---|
| 2026-12-18 | 사전 등록 고정 (해시는 preregistration_acl.md 끝) | — | 전 (GPU 실행 없음) |
| 2026-12-18 | GPU 실행 전 보조 분석 추가 (사전 등록 5절): Redline 답 단위 손실 위험, MATH-500 셀 3개 추가(q4b W3-cl, q4b W4-self, r1q7 W4-self → P1 15셀), 데이터 중복 검사 | Redline 지표 도입 | 전 (GPU 실행 없음) |
| 2026-12-18 | 중복 검사 결과 NuminaMath-1.5 부분집합에서 `numina15-175` 를 빼고 `numina15-257` 로 교체 (MATH-500 `test/algebra/1265.json` 과 13-gram 0.52; 겹친 부분은 "Express your answer as a common fraction." 상투 문구라 실제 같은 문제는 아니지만 규칙대로 적용). OpenR1 부분집합은 중복 없음(v1 창 그대로 유효) | 사전 등록 5절 중복 규칙 | 전 |
| 2026-12-18 | w3_cl = QWER-CL KL-only(α=1, β=0, `retry/ptq/weights_kl.pt`) 로 확정 (사용자 결정) | preprint v1 의 α=β=1 과 다르다는 확인 질문에 대한 답 | 전 |
| 2026-12-18 | NuminaMath-1.5 부분집합은 현재 방식(seed-0 순열 앞에서부터 답이 있는 256문제, 중복 1건 교체)으로 확정. Lotfi et al. 의 선택 규칙은 따르지 않음 (사용자 결정) | 원 프로토콜 세부를 확인하지 못함 | 전 |
| 2026-12-18 | 진행 중이던 q4b P0(구 계획)을 멈춤. 생성 텍스트·토큰 ID 를 저장하지 않아 루프 지표를 계산할 수 없음을 발견 | 출력 보존 누락 | 전 (끝난 2셀은 열어보지 않음) |
| 2026-12-18 | **Deviation 1** (사전 등록 6절, 커밋 d76e356): 주 주장을 q4b MATH-500 2×2(디코딩·calibration·상호작용, Holm)로, "증가 없음"을 TOST 로, AIME 를 보조로. 셀 재구성(P0 18 / P1 20 / P2 9 / P3 실행 안 함) | 추가 지시 2(최종판)+보완 H. 근거는 Lian et al.(greedy, 자기 trace) 대 v1(T=0.6, 자기 trace)의 대비와 RATIO·TempQuant | 전 |
| 2026-12-18 | 텍스트 저장 이전 기록 처리: 완료 셀(q4b BF16 samp/greedy AIME)은 유지·재실행 안 함·"루프 지표 없음". 미완료였던 셀은 `results/acl/_pre_text/` 로 옮기고 P2 에서 다시 | 보완 H.4 | 전 |
| 2026-12-18 | 지시서의 "제한 평균 min(T,32768)"을 문제별 log 비율 평균으로 대체(상한 때문에 일반 평균과 같아짐), 루프 분해를 L 대신 CTIR 에 적용(L 은 정답 샘플만 씀) | 정의상 문제 | 전 |
| 2026-12-18 | Redline 후보에 q4b W3-wiki samp MATH-500 이 규칙대로 들어감(q4b 후보 3 → 4, Holm m 증가) | 사전 등록 5절 규칙 그대로 적용 | 전 |
| 2026-12-18 | Pod 커밋 작성자를 레포 소유자 noreply 주소로(setup.sh 기본값) | GitHub 기여 그래프 | 무관 |
