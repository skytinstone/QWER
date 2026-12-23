# ARR Responsible NLP Research checklist — answers (ARR January 2027 cycle)

Questions as listed at https://aclrollingreview.org/responsibleNLPresearch/ (read 2026-12-20). Rules from that page:
- If you answer **Yes**, name the section(s) of the paper.
- If you answer **No**, give a justification.
- If a submission systematically gives neither, it can be desk-rejected.

Section numbers follow the anonymous build `paper/ACL.pdf` (commit after 9900a9f). The appendices are:
- A: Preregistration, Deviation and Decision Log
- B: Overlap Check
- C: Prompts
- D: Auxiliary Metrics and Full Confirmatory Table
- E: Earlier Hypotheses
- F: Additional Exploratory Results

Paste the English text into the OpenReview form. The Korean notes (한국어 메모) are for you only.

---

## A. For every submission

**A1. Did you describe the limitations of your work?** — **Yes**
Section: Limitations (unnumbered section after §7).

**A2. Did you discuss any potential risks of your work?** — **Yes**
Section: Ethics Statement, Limitations.
Justification: Quantized models can fail on inputs that their full-precision versions handle. The answer-level risk
analysis (§3.5, §5.4, Appendix F) is meant to make such losses measurable before deployment. The checklist in Figure 4
(§6) states which practices our evidence does and does not support. The work studies inference efficiency on public
math benchmarks and creates no new capability.

## B. Did you use or create scientific artifacts? — **Yes**

**B1. Did you cite the creators of artifacts you used?** — **Yes**
Sections: §3.1, §3.5 and §4 cite the models, datasets and software:
- models: Qwen3, DeepSeek-R1 and its distilled models, R1-0528-Qwen3-8B;
- data: MATH-500 / MATH, AIME, OpenR1-Math, NuminaMath-1.5, WikiText-2;
- methods: GPTQ;
- software: vLLM, Transformers, math-verify, and the answer-level risk certification of Lee et al. (2026).

**B2. Did you discuss the license or terms for use and/or distribution of any artifacts?** — **Yes**
Section: Ethics Statement.
- The Qwen3 models, OpenR1-Math and NuminaMath-1.5 are released under Apache-2.0.
- The DeepSeek-R1 distilled models are released under MIT, and WikiText under CC BY-SA 3.0.
- The dataset cards of MATH-500 and of the AIME sets we use state no license.
- We release our code and per-sample outputs in the paper's repository.

**B3. Did you discuss if your use of existing artifacts was consistent with their intended use?** — **Yes**
Section: Ethics Statement.
- All models and datasets are used for non-commercial research evaluation, consistent with their release terms.
- Our released artifacts (code, preregistration, per-sample outputs) are intended for research reproduction.

**B4. Did you discuss the steps taken to check whether the data contains personally identifying information or offensive content?** — **No**
Justification:
- We use public mathematics benchmarks (MATH-500, AIME), public math problem sets (OpenR1-Math, NuminaMath-1.5) and
  WikiText-2, a corpus of verified Wikipedia articles. None of them is collected from individuals.
- The only text we create is model outputs on mathematics problems.
- We did not run a separate screen for personal information or offensive content.

**B5. Did you provide documentation of the artifacts?** — **Yes**
Sections: §3.1 (models, calibration data, benchmarks), Appendix B (overlap check between calibration and evaluation
problems), Appendix C (prompts), and the repository README (file formats of the released outputs). All text is in
English and in the mathematics domain.

**B6. Did you report relevant statistics like the number of examples and details of splits?** — **Yes**
Sections and the numbers they report:
- §3.1: calibration uses 128 windows of 2,048 tokens. Self traces come from 256 OpenR1-Math problems.
- §3.1, §3.5: MATH-500 has 500 problems; AIME has 60 problems (2024 and 2025).
- §5.1: 347 problems in the common six-cell set.
- Appendix B: zero overlap between calibration and evaluation problems.
- Appendix D: per-cell sample counts.
- We train no model, so there are no train/dev splits.

## C. Did you run computational experiments? — **Yes**

**C1. Did you report the number of parameters in the models used, the total computational budget, and computing infrastructure?** — **Yes**
Sections: §3.5 and §4, Appendix A.
- Model sizes (1.5B–8B parameters) are given by the model names in §3.5.
- All runs use one NVIDIA A100 80 GB GPU per run (§4).
- Total budget is about 92 A100 GPU-hours, with a breakdown in Appendix A.

**C2. Did you discuss the experimental setup, including hyperparameter search and best-found hyperparameter values?** — **Yes**
Sections: §3.1 and §4.
- §3.1 gives the GPTQ settings: group size 128, damping 0.01, the Cholesky fallback rule, the calibration sizes and the
  decoding settings. The decoding settings are the temperature, top-p and top-k recommended for each model.
- §4 gives the software versions, the context limit and the token budget.
- No hyperparameter search was performed. All settings were fixed in the preregistration before outputs were generated
  (Appendix A).

**C3. Did you report descriptive statistics about your results, and is it transparent whether you are reporting the max, mean, or a single run?** — **Yes**
Sections: §3.2–§3.3, §5, Appendix D.
- All length effects come with 95% paired bootstrap intervals over problems.
- Confirmatory tests report p-values with Holm correction, and noise floors come from repeated BF16 runs (Table 7).
- Each cell is one sample per problem from one calibration draw, as stated in Limitations ("Sample size", "One
  calibration draw").
- Five calibration draws are reported for the main configuration (§5.4).

**C4. If you used existing packages, did you report the implementation, model, and parameter settings used?** — **Yes**
Sections: §3.1, §3.2 and §4.
- §4: vLLM 0.33.0, Transformers 5.20.2 and our own GPTQ implementation in PyTorch.
- §3.1: math-verify for grading, with a fallback rule.
- §3.2: the paired percentile bootstrap uses 10,000 resamples with seed 0.
- §3.5, Appendices D and F: the answer-level risk certification of Lee et al. (2026), with the parameters given there.

## D. Did you use human annotators (e.g., crowdworkers) or research with human participants? — **No**
D1–D5: not applicable. No human annotators or participants were involved. All grading is automatic.

## E. Did you use AI assistants (e.g., ChatGPT, Copilot) in your research, coding, or writing? — **Yes**

**E1. If you used any AI assistants, did you include information about your use?** — **Yes**
Section: Ethics Statement.
- AI assistants were used for coding support and for editing the text.
- The authors checked all experimental design decisions, analyses and claims.
- Every number in the results is computed by scripts from the released per-sample outputs.

---

## 한국어 메모 (폼 입력 시 확인)

- 폼의 섹션 번호는 최종 PDF 기준이다. 제출 직전에 PDF를 다시 빌드했다면 §와 부록 글자가 그대로인지 확인한다. 특히 Figure 4(체크리스트)와 Table 7(잡음 바닥) 번호를 본다.
- B4는 **No + 사유**가 정직한 답이다. PII 점검을 실제로 하지 않았기 때문이다. 공개 수학 문제와 위키 문서라는 사유면 감점 사유가 아니다.
- C1의 모델 크기는 이름(4B, 7B, 1.5B, 8B)으로만 나온다. 더 명확히 하려면 §3.5에 파라미터 수를 한 줄 넣을 수 있다. 다만 8쪽 여유가 없다.
- 제출 폼의 다른 항목:
  - preprint 여부 선택. 아래 arXiv 시점 판단과 연결된다.
  - 저자 전원의 OpenReview 프로필.
  - 리뷰어 봉사 등록. 2027-01-06까지.
  - 익명 저장소 링크: https://anonymous.4open.science/r/calib-token-inflation
