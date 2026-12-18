# ACL 2027 원고 (ARR 2027년 1월 사이클, 익명 심사판)

- `main.tex` — 본문. `\usepackage[review]{acl}` (acl-style-files commit d5adc82, 2026-06-29의 `acl.sty`, `acl_natbib.bst`).
- `references.bib` — 이전에 검증한 bib(`verified_refs.bib`, arxiv-v1 bib)에서 가져온 항목 + 고전 통계 문헌 6개(WikiText, NuminaMath-1.5, Redline, Holm, Clopper–Pearson, Efron).
- `revision_analysis.md` — v1/v2 원고 대비 제목·주장·문장 수정 분석, 재사용 가능한 수치와 그 출처 파일.

## 수치 규칙
결과 표와 그림은 손으로 쓰지 않는다. `\restable{acl_all_cells.tex}{...}` 처럼 `results/tables/*.tex`, `results/figures/*.pdf` 를
읽고, 파일이 없으면 빨간 자리표시자를 찍는다. 이 파일들은 `analysis/acl_report.py --stage all`, `analysis/acl_risk.py`,
`analysis/acl_figures.py --stage all` 이 `results/acl/**/*.jsonl` 에서 만든다. 본문의 `\todo{...}` 는 결과가 나온 뒤에 쓴다.

## 빌드
```bash
cd paper/acl
pdflatex main && bibtex main && pdflatex main && pdflatex main
cp main.pdf ../ACL.pdf
```
필요 패키지(TinyTeX 기준): times, inconsolata, microtype, booktabs, natbib, lineno, xcolor, graphics, amsmath.

## 제출 전 확인
- 본문(결론까지) 8쪽 이내. Limitations 필수, 참고문헌·부록은 분량 제외.
- 익명성: 저자·소속·GitHub 링크·"QWER" 이름 없음. 코드 링크는 익명 저장소(예: anonymous.4open.science)로.
- OpenReview: Responsible NLP checklist(E1 AI 보조 사용 공개), 저자 전원 프로필, 심사 봉사자(reviewer) 지정.
