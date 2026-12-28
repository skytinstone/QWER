# ACL 2027 원고 — 익명 심사판 + arXiv 실명판

한 소스(`main.tex`)에서 두 판을 만든다. 결과 수치는 모두 `results/` 의 생성 파일을 `\input` 한다.

| 파일 | 내용 |
|---|---|
| `main.tex` | 본문. 맨 위 `\ifanon` 스위치: `\ARXIV` 가 없으면 익명 심사판, 있으면 실명판 |
| `acl_review.tex` | 익명 심사판 래퍼 → `paper/ACL.pdf`. `\usepackage[review]{acl}`, 11pt, 저자 연도 인용, 줄 번호 |
| `arxiv.tex` | 실명판 래퍼 (`\def\ARXIV{1}\input{main}`) → `paper/arXiv.pdf`. `qwer.sty`(이전 보고서 서식): 제목 위 4pt·아래 1pt 줄, 전폭 초록·Keywords, 2단 본문, 번호 인용(plainnat), 부록은 1단 |
| `references.bib` | 검증된 bib. 이전 보고서는 `shin2026qwer` = arXiv:2612.01177v1 로 판을 고정해 인용 |
| `acl.sty`, `acl_natbib.bst` | acl-style-files commit d5adc82 (심사판 전용) |
| `qwer.sty` | `paper/qwer.sty` 사본 (실명판 전용) |
| `fig_overview.tex` | 그림 1 (TikZ) |

두 판의 차이 (모두 `\ifanon` 안):
- 저자: "Anonymous ACL submission" / Minseok Shin, Horcrux Technologies.
- 이전 보고서: 익명판은 3인칭 "Shin (2026)", 실명판은 "our earlier report" + 부록 "History of this Project".
- 커밋 해시(사전 등록 `034fcdb`, Deviation `d76e356`·`b720e7e`·`b472739`)와 GitHub 링크는 실명판에만. 익명판은 익명 저장소 https://anonymous.4open.science/r/calib-token-inflation.
- 부록 배치: 심사판은 ACL 2단 그대로, 실명판은 1단에 그림·표를 `!htbp` 로 두어 빈 공간을 줄인다.

## 수치 규칙
결과 표와 그림은 손으로 쓰지 않는다. `\restable{...}`·`\resfig{...}` 가 `results/tables/*.tex`, `results/figures/*.pdf` 를 읽는다.
생성: `analysis/acl_dev1.py`, `acl_report.py --stage all`, `acl_risk.py`, `acl_figures.py --stage all`, `python -m analysis.acl_study2`,
`python -m analysis.acl_mech`, `python -m qwer.acl.examples`, `python analysis/acl_main_table.py`(본문 Table 2: 주 결과,
Deviation 4 셀은 완료되면 자동으로 채워지고 그 전에는 "--"), `python analysis/acl_reanalysis.py`(사후 재분석: draw 평균 C,
변동 원천 표, Lian 대조 표, 본문 수치 매크로 `results/tables/reanalysis_macros.tex`). 모두 `results/acl/**.jsonl` 에서 계산한다.
본문에 인용하는 수치는 표의 값이거나 `reanalysis_macros.tex` 의 매크로다. Deviation 4 결과가 들어갈 자리는 `% TODO(dev4)` 주석.

## 빌드
```bash
cd paper/acl
for j in acl_review arxiv; do pdflatex $j && bibtex $j && pdflatex $j && pdflatex $j; done
cp acl_review.pdf ../ACL.pdf; cp arxiv.pdf ../arXiv.pdf
bash ../../tools/make_arxiv_bundle.sh   # arXiv 업로드 소스 → dist/arxiv/arxiv_source.tar.gz (+ arxiv_check.pdf)
```
실명판은 newtx, titlesec, enumitem, algorithm2e, adjustbox, caption 등 `qwer.sty` 의 패키지가 필요하다.

## 제출 전 확인
- 심사판: 결론이 8쪽 안 (Limitations 가 8쪽 안에서 시작해도 된다: `pdftotext -f 8 -l 8 acl_review.pdf - | grep -n "Conclusion\|Limitations"`,
  9쪽 첫 줄에는 Conclusion 문장이 없어야 한다). Limitations 필수.
- 표 글자: 표는 제 크기(본문 \footnotesize = 9pt, 부록 큰 표 \scriptsize = 8pt)로 들어가야 한다. 단보다 넓으면 `\restable` 이 줄이고
  로그에 `RESTABLE SHRUNK` 를 남긴다 (`grep "RESTABLE SHRUNK" acl_review.log`; 예시 그림 examples.tex 의 0.6% 축소만 허용).
- 익명성: `pdftotext ../ACL.pdf - | grep -i -E "qwer|horcrux|minseok|skytinstone|034fcdb|d76e356|b720e7e|b472739|our earlier"`
  결과는 참고문헌의 3인칭 항목 "Minseok Shin. 2026. QWER: …" 하나뿐이어야 한다.
- arXiv 검사기는 `\resultsdir` 매크로를 풀지 못해 `tables/`·`figures/` 를 "Not used" 로 표시한다. Review Files 에서 **Keep All**.
- OpenReview: `docs/arr_checklist.md` 답안, 저자 프로필, 리뷰어 등록.
