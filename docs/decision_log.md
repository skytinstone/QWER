# ACL 2027 결정 기록

`docs/preregistration_acl.md` 를 고정한 뒤 기준·설계를 바꾸면 날짜, 바꾼 내용, 이유, 결과를 보기 전인지 후인지를 적는다.

| 날짜 | 내용 | 이유 | 결과 확인 전/후 |
|---|---|---|---|
| 2026-12-18 | 사전 등록 고정 (해시는 preregistration_acl.md 끝) | — | 전 (GPU 실행 없음) |
| 2026-12-18 | GPU 실행 전 보조 분석 추가 (사전 등록 5절): Redline 답 단위 손실 위험, MATH-500 셀 3개 추가(q4b W3-cl, q4b W4-self, r1q7 W4-self → P1 15셀), 데이터 중복 검사 | Redline 지표 도입 | 전 (GPU 실행 없음) |
| 2026-12-18 | 중복 검사 결과 NuminaMath-1.5 부분집합에서 `numina15-175` 를 빼고 `numina15-257` 로 교체 (MATH-500 `test/algebra/1265.json` 과 13-gram 0.52; 겹친 부분은 "Express your answer as a common fraction." 상투 문구라 실제 같은 문제는 아니지만 규칙대로 적용). OpenR1 부분집합은 중복 없음(v1 창 그대로 유효) | 사전 등록 5절 중복 규칙 | 전 |
| 2026-12-18 | w3_cl = QWER-CL KL-only(α=1, β=0, `retry/ptq/weights_kl.pt`) 로 확정 (사용자 결정) | preprint v1 의 α=β=1 과 다르다는 확인 질문에 대한 답 | 전 |
| 2026-12-18 | NuminaMath-1.5 부분집합은 현재 방식(seed-0 순열 앞에서부터 답이 있는 256문제, 중복 1건 교체)으로 확정. Lotfi et al. 의 선택 규칙은 따르지 않음 (사용자 결정) | 원 프로토콜 세부를 확인하지 못함 | 전 |
