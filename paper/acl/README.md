# ACL 2027 원고 (ARR 2027년 1월 사이클) — 익명 심사판 + arXiv 실명판

한 소스(`main.tex`)에서 두 판을 만든다. 기준 문서는 `docs/preregistration_acl.md` 6절(Deviation 1)이다.

| 파일 | 내용 |
|---|---|
| `main.tex` | 본문. 맨 위 `\ifanon` 스위치: `\ARXIV` 가 정의되지 않으면 익명 심사판(`\usepackage[review]{acl}`), 정의되면 실명판(`\usepackage[preprint]{acl}`) |
| `acl_review.tex` | 익명 심사판 래퍼 (`\input{main}`) → `paper/ACL.pdf` |
| `arxiv.tex` | 실명판 래퍼 (`\def\ARXIV{1}\input{main}`) → `paper/arXiv.pdf` |
| `references.bib` | 검증된 bib. Lian et al. 은 EMNLP 2026 판, TempQuant 추가 |
| `acl.sty`, `acl_natbib.bst` | acl-style-files commit d5adc82 (2026-06-29). `preprint` 옵션 지원 |
| (이동) | 내부 검토 기록은 `docs/reviews/` 로 옮김 |

두 판의 차이 (모두 `\ifanon` 안):
- 저자: "Anonymous ACL submission" / Minseok Shin, Horcrux Technologies (arxiv-v1 의 저자 블록).
- pilot: "a pilot run"(인용 없음) / "our earlier report" + 부록 "History of this Project"(QWER-CL 경위, 실명판에만).
- 커밋 해시(사전 등록 `034fcdb`, Deviation 1 `d76e356`)와 GitHub 링크는 실명판에만. 익명판은 익명 저장소 링크 자리(`\todo`).
- 줄 번호는 심사판에만.

## 수치 규칙
결과 표와 그림은 손으로 쓰지 않는다. `\restable{dev1_confirm.tex}{...}` 처럼 `results/tables/*.tex`, `results/figures/*.pdf` 를
읽고, 파일이 없으면 빨간 자리표시자를 찍는다. 생성 스크립트:
- `analysis/acl_dev1.py` → `dev1_confirm.tex`(확증 검정, 본문 표), `dev1_metrics.tex`, `dev1_noise.tex`, `figures/acl_figC_temp.pdf`
- `analysis/acl_report.py --stage all` → `acl_all_cells.tex`, `acl_all_hypotheses.tex` (부록, 탐색적; 판정 열은 원래 규칙)
- `analysis/acl_risk.py` → `risk_math500.tex`, `risk_split.tex`, `risk_aime.tex` (부록, 탐색적)
- `analysis/acl_figures.py --stage all` → `figures/acl_figA_all.pdf`, `acl_figB_all.pdf` (부록)

본문의 `\todo{...}` 는 결과가 나온 뒤에 쓴다. 서론의 수치는 인용 문헌의 값이다(사전 등록 6.3절과 같음).

## 빌드
```bash
cd paper/acl
for j in acl_review arxiv; do pdflatex $j && bibtex $j && pdflatex $j && pdflatex $j; done
cp acl_review.pdf ../ACL.pdf     # 익명 심사판 (ARR 제출용)
cp arxiv.pdf ../arXiv.pdf        # 실명판 (arXiv)
```
필요 패키지(TinyTeX 기준): times, inconsolata, microtype, booktabs, array, natbib, lineno, xcolor, graphics, amsmath.

## 제출 전 확인
- 본문(결론까지) 8쪽 이내. Limitations 필수, 참고문헌·부록은 분량 제외.
- 익명성: `pdftotext ../ACL.pdf - | grep -i -E "qwer|horcrux|minseok|skytinstone|034fcdb|d76e356|b720e7e|our earlier"` 에서
  나오는 것은 3인칭 인용 "Shin (2026)" 과 그 참고문헌 항목(arXiv:2612.01177)뿐이어야 한다(담당자 결정 B8, 2026-12-18)
  ("github" 는 참고문헌의 Hugging Face 저장소 URL 에서만 나온다). 코드 링크는 익명 저장소(예: anonymous.4open.science)로.
- OpenReview: Responsible NLP checklist(E1 AI 보조 사용 공개), 저자 전원 프로필, 심사 봉사자(reviewer) 지정.

## arXiv 업로드
`bash tools/make_arxiv_bundle.sh` → `dist/arxiv/arxiv_source.tar.gz`(업로드용 소스) + `arxiv_check.pdf`(같은 소스로 빌드한 확인용).
묶음은 `arxiv.tex` 를 펼친 `main.tex` 하나, `main.bbl`, 스타일 파일, 실제로 읽힌 표·그림만 담는다.
이전 preprint 는 `shin2026qwer` = arXiv:2612.01177**v1** 로 고정 인용한다(같은 번호에 새 판을 올려도 인용이 가리키는 판이 바뀌지 않게).
업로드 시점과 방식(새 제출 대 v2 교체)은 ARR 의 preprint 선택과 함께 결정한다(docs/decision_log.md 2026-12-20).
