# ACL 2027 (ARR 2027년 1월) 원고 검토: `paper/acl/main.tex`

검토일 2026-12-18. 읽기 전용으로 검토했고 레포 파일은 하나도 고치지 않았다.
대조한 기준: `docs/preregistration_acl.md`, `docs/decision_log.md`, `docs/acl_assumptions.md`, `docs/overlap_report.md`, `configs/acl/{axes,plan}.yaml`,
`qwer/acl/{prompts,scoring,stats,quantize,calib,generate,cells}.py`, `qwer/quant.py`, `qwer/grading.py`, `analysis/acl_{risk,report}.py`, `requirements-acl.txt`, `runpod/README_runpod.md`,
인용 주장 확인용 `docs/literature_survey.md`.
결과 자리표시자(`\restable`, `\resfig`, `\todo`)는 의도된 것이므로 문제로 보지 않았다.

빌드 상태: `main.pdf` 는 9쪽(A4)이다. 본문은 4쪽 남짓, Limitations/Ethics 는 5쪽, 참고문헌은 5–7쪽, 부록은 8–9쪽이다. 정의되지 않은 참조는 없다.
PDF 메타데이터의 Author/Title 은 비어 있다. Limitations → Ethics → References → Appendix 순서는 ACL 규정에 맞다.

---

## 0. 요약 판정

| 점검 항목 | 결과 |
|---|---|
| 셀 29개 (P0 9 + P1 15 + P2 5), 조건부 1개 | **일치**. Table 1 의 행을 세면 12+2+1+2+6+1+1+4 = 29 |
| 샘플 수 (AIME samp 4 / greedy 1 / samp8 8, MATH 1) | 일치 |
| 디코딩 (T 0.6, top-p 0.95, top-k 20 은 Qwen 만, greedy T 0) | 일치 |
| 예산 32,768, `max_model_len` 34,816 | 일치 |
| calibration 128×2,048, seed 0 | 일치. CL 창도 (128, 2048)임을 텐서로 확인함 |
| damping 0.01, group 128 | 일치 (damping 은 평균 Hessian 대각의 1%) |
| 양자화 대상 층 | **확인**. 아래 1.1절 참고 |
| 최종 답 추출 | 규칙은 일치. 다만 "math-verify 로 채점" 은 **불완전한 서술** (M7) |
| 판정 부등호 | 일치. 다만 점추정 기준이라는 점, 유의한 감소는 판정 불가로 분류된다는 점이 빠짐 (S1) |
| P\* < 5 규칙 | 일치 |
| H1/H2 공통 문제 집합, H0 독립 부트스트랩 | 일치. H0 에서 "\qwen{} does not" 표현과 d>0 조건 누락은 **불일치** (M1) |
| 붕괴 규칙 | 일치 (샘플 단위 정확도라는 점이 빠짐, nit) |
| 위험 분석 (단측 CP, Holm δ=0.10, 반분할 1,000, AIME 손실/이득) | 일치. 귀무가설 방향과 Redline 대비 차이를 명시해야 함 (S4) |
| 식 (1): 합 대 평균 | **동치 확인**. 아래 6절 참고 |
| 익명성 | 문자열 누출(QWER, GitHub, Horcrux)은 없다. **CL 변형과 "earlier exploratory run" 이 공개 preprint 와 저자를 연결함** (M4) |

---

## 1. 설계 사실 대조 (항목 1, 6)

### 1.1 양자화 대상 층: 서술 확인, 표현은 보강 권장
`qwer/quant.py:quantize_model` 은 `model.model.layers`(디코더 블록)를 순회하고, `_linears(layer)` 로 블록 안의 모든 `nn.Linear` 만 양자화한다.
대상은 q/k/v/o_proj 와 gate/up/down_proj 다. `embed_tokens`, `lm_head`, norm 은 `layers` 밖에 있거나 Linear 가 아니므로 BF16 그대로다.
R1-Distill(Qwen2 구조)의 q/k/v bias 도 건드리지 않는다. 따라서 147–154행의 서술은 **맞다**.
추가로 확인한 사항:
- 층은 앞에서부터 순차 양자화한다. 다음 층의 입력은 이미 양자화된 앞 층으로 만든다(표준 GPTQ).
- scale/zero 는 행별 min–max 로 정하며 범위에 0 을 포함한다. act-order 는 쓰지 않고 block 은 128 이다.
- damping 은 `damp * mean(diag(H))` 다.
- 역양자화 값은 `.to(m.weight.dtype)` 로 BF16 반올림된다. 따라서 packed 3비트 모델과 비트 단위로 같지는 않다(nit N9).

### 1.2 그 밖의 대조 결과
- 169행 시드: `cells.sample_seed` = sha256("cell|problem|idx") 앞 4바이트(31비트). 서술과 일치한다.
- 161–162행 Self 궤적: 256문제, 16,384 토큰, T 0.6, top-p 0.95 는 맞다. **top-k 는 쓰지 않는다**(`top_k: -1`). 평가 샘플링(Qwen top-k 20)과 다르므로 적어 둘 만하다(N7).
- q4b 의 self 창과 wiki 창은 v1 파일을 재사용한다. 이는 Limitations 375–378행에 공개되어 있다.
- 164–165행, 409–415행 중복 검사: prereg 5절, `overlap_report.md` 와 일치한다(0.52, `numina15-175`→`numina15-257`).
- 270–271행 버전(vLLM 0.33.0, Transformers 5.20.2): `requirements-acl.txt` 와 일치한다. **A100 은 확정이 아니다**(M8).
- 401–403행 decision log 요약: **한 항목이 빠졌다**(M6).

---

## 2. Must-fix (제출 전 반드시)

### M1. H0 판정 조건이 prereg 보다 느슨하게 적혀 있다 (226–227행)
> `\paragraph{H0 (model).} Under W3-self, sampling and AIME, \rone{} shows inflation and \qwen{} does not, and the difference`
> `$d=\Lm_{\rone}-\Lm_{\qwen}$ has an interval that excludes zero (independent bootstraps per model).`

prereg 3절과 `stats.h0_supported` 는 Qwen 쪽 판정이 정확히 **"증가 없음"** 일 것을 요구한다(판정 불가는 불충분). 또 `d > 0` 도 요구한다.
지금의 "does not [show inflation]" 은 판정 불가도 포함하는 것으로 읽힌다. 이 표현은 바로 "inconclusive = no inflation" 이라는 오독을 부른다.
교체안:
> `\paragraph{H0 (model).} Under W3-self, sampling and AIME, H0 is supported if \rone{} receives the verdict \emph{inflation}, \qwen{} receives the verdict \emph{no inflation} (an \emph{inconclusive} verdict does not count), and $d=\Lm_{\rone}-\Lm_{\qwen}>0$ with a 95\% interval that excludes zero. The interval of $d$ is formed from two independent bootstraps, one per model, differenced replicate by replicate.`

### M2. 초록이 말하는 "선행 연구 간 불일치" 를 본문이 뒷받침하지 않는다 (56–57행, 76–79행)
> `Recent studies disagree on whether low-bit reasoning models also \emph{think longer}: some report`
> `substantial token inflation, others report that accuracy loss is the main cost.`

본문(76–79행, 118–119행)은 Liu et al. 을 정확도 손실의 근거로만 인용하고, "길이가 늘지 않는다" 쪽을 보고한 연구는 하나도 인용하지 않는다.
`docs/literature_survey.md` 에 따르면 \citet{liu2025quantizationhurts} 는 "양자화 모델이 더 긴 출력을 내지 않는다" 고 결론 냈다(survey 에서 [V] 로 표시). 이것이 불일치의 반대편이다.
인용 전에 원문 해당 절을 다시 확인할 것. 교체안(76–79행):
> `Two kinds of cost are reported for quantized reasoning models, and the reports disagree on the second. Three-bit models lose much of their accuracy on hard problems~\citep{liu2025quantizationhurts,li2025quantizationmeetsreasoning}, and \citet{liu2025quantizationhurts} find no systematic increase in output length. More recent studies, in contrast, report that quantized models write longer chains of thought, which can cancel part of the saving per token~\citep{lotfi2026quantizedthinklonger,lian2026quantizationinflates}.`

### M3. Limitations 의 모델 계열 서술이 틀렸다 (356–357행)
> `\paragraph{Scope.} We study two models of four and seven billion parameters, both from the Qwen2.5/Qwen3 family of`
> `architectures, one quantization method (GPTQ) with one group size, and mathematical problems with checkable answers.`

R1-Distill-Qwen-7B 는 Qwen2.5-Math-7B(Qwen2 구조)를 증류한 모델이고, Qwen3-4B-Thinking-2507 은 Qwen3 구조다. "both from the Qwen2.5/Qwen3 family" 는 두 모델이 같은 계열에 속한다고 읽히므로 부정확하다.
또 H0 의 "model" 요인에는 크기, 학습법(증류 대 RL), 토크나이저, 프롬프트, top-k 가 함께 섞여 있다. 이 혼재가 Limitations 에 없다(S6 과 함께 고칠 것).
교체안:
> `\paragraph{Scope.} We study two models, \qwen{} (Qwen3 architecture) and \rone{} (distilled into Qwen2.5-Math-7B), one main quantization method (GPTQ, with RTN as a control) at a single group size of 128, and mathematical problems with checkable answers. The two models differ in size, training recipe, tokenizer, prompt and recommended sampling settings, so a model difference under H0 cannot be attributed to any one of these properties. The conclusions may not hold for larger models, other quantizers, activation or KV-cache quantization, or tasks without a single correct answer.`

### M4. 익명성과 인용: CL 변형과 "earlier exploratory run" (155–158행, 375–379행)
> `which uses no calibration data, and, for \qwen, a GPTQ variant whose Hessian weights calibration tokens by the KL`
> `divergence between the full-precision and a first quantized model (\textsc{cl}); this variant is not part of any`

> `\paragraph{Overlap with earlier exploratory runs.} H0 was motivated by an earlier exploratory run on \qwen{} with`
> `AIME 2025, and the present AIME set contains those 30 problems. For \qwen{} the self-calibration windows were also reused`
> `from that run, and the \textsc{cl} variant reuses token weights computed there.`

문제는 두 가지다.
(a) CL 변형은 저자들의 공개 preprint(QWER-CL, preprint v1/v1.x)에서 나온 방법이다. 원고는 이를 인용 없이 소개한다.
(b) Limitations 는 같은 실행의 산출물(창, 토큰 가중치)을 "재사용했다" 고 쓴다. 이 서술은 저자와 해당 preprint 를 연결한다.

ACL 규정상 자기 선행연구는 3인칭으로 인용해야 하고, 자기 식별 서술은 피해야 한다. 또 공개된 방법을 인용 없이 쓰면 별개의 문제가 된다. 권장안:
- 155–158행: `... and, for \qwen, the KL-weighted GPTQ variant of \citet{<preprint key>} (\textsc{cl}): each calibration token's contribution to the Hessian is weighted by $1+\mathrm{KL}_t/\overline{\mathrm{KL}}$, where $\mathrm{KL}_t$ is the token-level KL divergence between the BF16 model and a W3 GPTQ model, and its 128 calibration windows are half BF16 traces and half traces of that W3 model. This variant is not part of any hypothesis.`
  (창 구성은 `qwer/stages/cl.py` 113–114행에서 확인했다. 현재 원고는 CL 이 **다른 calibration 데이터**를 쓴다는 점을 빠뜨렸는데, 이는 사실 누락이다.)
- 375–379행: 리뷰 버전에서는 preprint 와 연결하지 말 것.
  `\paragraph{Overlap with a pilot run.} H0 was motivated by a pilot run on \qwen{} with AIME 2025 made before the preregistration, and the present AIME set contains those 30 problems. The \qwen{} self-calibration windows and the \textsc{cl} token weights also come from that pilot. The \qwen{} side of H0 is therefore not independent of the observation that motivated it. All outputs reported here were generated anew under the preregistered protocol, and AIME 2024, which the pilot did not use, gives a check that is independent of it; because this split is not preregistered, we report it as exploratory.`
- preprint 를 인용할지, 인용한다면 3인칭으로 쓸지는 저자가 결정할 문제다. 다만 "인용 없이 쓰고 Limitations 에서 '그 실행' 을 언급하는" 현재 조합이 가장 나쁘다.

### M5. "before any quantized output was generated" 가 공개된 pilot 과 모순된다 (62행, 96–97행, 244–245행, 398행)
> `problems are solved, and every claim is decided by a verdict rule fixed before any quantized output was generated.`
> `decoding rule (H2), are decided by verdict rules that were committed before any quantized output was generated; a`
> `\paragraph{Preregistration.} The hypotheses, metric, verdict rules and the collapse rule were committed to the`
> `repository before any quantized output was generated; all later changes are recorded with their dates in a decision`

Limitations(375행)가 밝히듯, 사전 등록 이전에 이미 Qwen W3 양자화 출력(AIME 2025 pilot)과 CL 에 쓴 양자화 모델 궤적이 있었다. "any quantized output" 은 글자 그대로 거짓이므로 리뷰어가 바로 지적할 것이다.
"every claim" 도 과장이다. 위험 분석과 H4 는 판정 규칙이 없다. 교체안:
- 62행: `... and each hypothesis is decided by a verdict rule fixed before any of the outputs reported here were generated.`
- 96행: `... are decided by verdict rules committed before any evaluation output of this study was generated;`
- 244–247행: `\paragraph{Preregistration.} The hypotheses, metric, verdict rules and the collapse rule were committed before any evaluation output of this study was generated (a pilot run that motivated H0 is described in the Limitations). All later changes are recorded with their dates in a decision log (Appendix~\ref{app:prereg}). The secondary risk analysis of \S\ref{sec:risk} was added on the same day, before any evaluation output was generated.`

### M6. 부록 A 의 변경 목록이 decision log 와 다르다 (400–403행)
> `camera-ready version to preserve anonymity. Changes recorded after that commit, all made before any generation:`
> `(i) the secondary risk analysis of \S\ref{sec:risk} and three MATH-500 cells it needs (W3-\textsc{cl} and W4-self for`
> `\qwen, W4-self for \rone); (ii) one NuminaMath calibration problem replaced after the overlap check`
> `(Appendix~\ref{app:overlap}); (iii) the \textsc{cl} variant fixed to KL-only token weights.`

`decision_log.md` 의 사전 등록 이후 항목은 4개다. 다섯 번째 행이 빠졌다. 그 행은 NuminaMath-1.5 부분집합 규칙을 확정한 것으로, 내용은 seed-0 순열 앞에서부터 답이 있는 256문제를 쓰고 Lotfi et al. 의 선택 규칙은 따르지 않는다는 것이다.
목록이 전부인 것처럼 쓰여 있으므로 누락은 사실 오류다. 또 "before any generation" 은 M5 와 같은 문제다. 교체안:
> `Changes recorded after that commit, all made before any evaluation output was generated: (i) ...; (ii) ...; (iii) the \textsc{cl} variant fixed to KL-only token weights; (iv) the NuminaMath-1.5 subset fixed as the first 256 problems with a reference answer in a seed-0 permutation, rather than the selection rule of \citet{lotfi2026quantizedthinklonger}, which we could not reproduce.`
(Lotfi 가 NuminaMath 를 calibration 에 썼는지는 원문 확인이 필요하다. 확인되지 않으면 마지막 절은 빼고 "a fixed seed-0 permutation" 까지만 쓸 것.)

### M7. 채점은 math-verify 만이 아니다 (173–174행)
> `span, or in the whole output if the span is not closed, and is graded with math-verify~\citep{mathverify}.`

`grading.is_correct` 는 math-verify 가 실패하거나 False 를 내면 정규화한 문자열 비교로, 그다음 상대오차 1e-6 이내의 수치 비교로 넘어간다. 교체안:
> `..., and is graded with math-verify~\citep{mathverify}, falling back to normalised string and numeric comparison when math-verify fails to parse or match; a truncated output is graded as wrong.`

### M8. GPU 서술이 확정되지 않았다 (272행)
> `of GPTQ in PyTorch; no custom kernels are used. All runs use one NVIDIA A100 80\,GB GPU.`

`runpod/README_runpod.md` 는 A100 80GB **또는 H100 PCIe 80GB** 를 허용한다. 지금 확인되는 것은 타이밍 파일럿 1회(A100-SXM4-80GB)뿐이다.
실행 후 실제 GPU 를 셀별 로그에서 확인하기 전에는 이 문장을 쓸 수 없다. 교체안(초안 단계):
> `Each run uses a single 80\,GB GPU (\todo{A100 or H100 per cell, from the per-cell log}). Because GPU kernels are not bitwise deterministic, regenerating a cell need not reproduce its outputs exactly; all reported numbers come from the released per-sample outputs.`

### M9. Lian et al. 이 "calibration sources" 에 걸쳐 측정했다는 서술은 확인이 필요하다 (121–122행)
> `hesitation and reduce it with an inference-time penalty, and \citet{lian2026quantizationinflates} measure inflation`
> `across bit widths and calibration sources.`

survey([V])에 따르면 Lian et al. 은 INT4/INT3 비트폭과 여러 양자화 방법(RTN/GPTQ/AWQ/HQQ/ParoQuant)을 비교했다. calibration source 를 바꾼 기록은 없다.
calibration source 를 이미 바꿨다면 H1 의 새로움이 줄어들고, 바꾸지 않았다면 이 문장은 틀린 서술이다. 어느 경우든 원문 확인이 필요하다(**needs verification**). 확인되지 않으면 교체안:
> `\citet{lian2026quantizationinflates} measure inflation across bit widths and quantization methods, including on \qwen{} under greedy decoding.`
(Lian 이 Qwen3-4B-Thinking INT3 GPTQ 에서 temperature 0 으로 +48.7% 를 보고했다면, 이 결과는 H0(Qwen 쪽 증가 없음 예측)와 H2(greedy)를 직접 동기화한다. 수치도 원문 확인 후 쓸 것. S9 참고.)

---

## 3. Should-fix

### S1. 판정 규칙: 점추정 기준이라는 점과 "유의한 감소" 의 분류를 명시 (221–224행)
> `\paragraph{Verdicts.} A condition shows \emph{inflation} if the interval of $\Lm$ excludes zero and`
> `$\exp(\Lm)-1\ge 0.10$; \emph{no inflation} if the interval contains zero and the exponentiated upper bound is below`
> `$+10\%$; otherwise the result is \emph{inconclusive}.`

prereg 4.5 에 따르면 `≥ 0.10` 은 **점추정** 으로 판단한다. "0을 제외" 는 엄격한 부등호이고, 경계가 정확히 0이면 0을 포함한 것으로 본다.
또 구간이 0 아래에 있는 경우(유의한 감소)는 "no inflation" 이 아니라 "inconclusive" 로 분류된다. 이 점을 밝히지 않으면 독자가 잘못 읽는다. 교체안:
> `\paragraph{Verdicts.} A condition shows \emph{inflation} if the 95\% interval of $\Lm$ lies strictly above zero and the point estimate satisfies $\exp(\Lm)-1\ge 0.10$; \emph{no inflation} if the interval contains zero and $\exp(\text{upper bound})-1<0.10$; otherwise the verdict is \emph{inconclusive}. An inconclusive verdict means that the data cannot rule out an increase of 10\% or more; it is not evidence of no inflation. A length \emph{decrease} whose interval excludes zero is also classified as inconclusive under this rule and is reported as such. The 10\% margin was fixed in the preregistration as the smallest change we consider relevant for serving cost.`

### S2. H1/H2 의 ΔL 은 Table 1 의 L 차이와 다르다 (234–235행)
ΔL 은 관련 셀 3개(H1) 또는 4개(H2)의 공통 문제 집합에서 다시 계산한다. 따라서 Table~\ref{tab:main} 의 두 L 값을 빼도 Table~\ref{tab:hyp} 의 ΔL 이 나오지 않는다. 리뷰어가 이 불일치를 오류로 볼 수 있다. 235행 뒤에 다음을 추가할 것:
> `Because this common set is smaller than either $\Pstar$, $\Delta\Lm$ is in general not the difference of the two $\Lm$ values in Table~\ref{tab:main}. If only one model satisfies the criterion we report H1 or H2 as supported in that model only.`

### S3. P\* 제한은 혼재를 "제거" 하지 않는다 (210–212행)
> `so that $\exp(\Lm_c)-1$ is the relative change in length. Restricting to $\Pstar$ removes two confounds of the plain mean:`
> `a model that solves fewer problems is measured on a different, usually harder, set, and failed samples that run to the`

정답 샘플만으로 조건화하면 선택 편향이 남는다. 예를 들어 양자화 모델이 짧게 끝난 운 좋은 샘플에서만 정답을 내면 L 은 아래로 편향된다. 214행의 잘림 논의가 이 편향의 한 사례다.
또 "measured on a different, usually harder, set" 은 평균을 전체 샘플로 낼 때가 아니라 정답 샘플의 평균을 짝 없이 비교할 때의 문제다. 교체안:
> `Restricting to $\Pstar$ reduces two confounds: unpaired comparisons of correct-sample length compare different sets of problems, and failed samples that run to the budget add length that is not reasoning about a solved problem. It does not remove selection on correctness within a problem: if quantization makes long attempts fail, $\Lm$ is biased towards zero.`

### S4. 위험 분석: 귀무가설 방향, 출처, 단일 샘플 잡음 (254–264행)
> `95\% Clopper--Pearson upper bound~\citep{clopper1934}. For each tolerance $\alpha\in\{0.05,0.10\}$ we test`
> `$H_\alpha$: risk $>\alpha$ with the exact binomial $p$-value $P[\mathrm{Bin}(n,\alpha)\le V]$, and correct for the`

- "we test $H_\alpha$: risk $>\alpha$" 는 이것이 귀무가설이고 기각하면 인증이라는 점이 드러나지 않는다.
- `lee2026redline` 의 제목은 "Faster Block-Diffusion Serving with Distribution-Free Risk Guarantees" 다. 원래 맥락이 블록 확산 서빙 구성 선택이므로 "adapt" 라고 써야 한다.
- `acl_assumptions.md` 14번에 적힌 차이 두 가지도 밝혀야 한다. Redline 의 선택은 기준 구성을 포함해 가장 빠른 구성을 고르지만 여기서는 양자화 구성만 후보로 두고 가장 낮은 비트를 고른다. 또 여기서는 단측 CP 를 쓴다.
- MATH-500 은 기준과 후보가 각각 **샘플링 1회** 다. 따라서 "손실" 에는 같은 모델끼리 비교해도 나오는 샘플링 잡음이 섞인다. 이 한계가 Limitations 에 없다.

교체안:
> `Following the reference-relative risk of \citet{lee2026redline}, which was proposed for selecting serving configurations, we define ... For each tolerance $\alpha\in\{0.05,0.10\}$ we test the null hypothesis that the risk exceeds $\alpha$ with the exact binomial $p$-value $P[\mathrm{Bin}(n,\alpha)\le V]$; rejecting it certifies risk $\le\alpha$. We control the family-wise error over the quantized configurations of a model with Holm's step-down procedure~\citep{holm1979} at $\delta=0.10$. Unlike \citet{lee2026redline}, the candidate set contains only quantized configurations, and selection picks the lowest bit width. To check how the certification transfers to held-out problems, we split the 500 problems in half 1,000 times (seed 0), ...`

Limitations 에 추가:
> `On MATH-500 the reference and each quantized model contribute one sampled output per problem, so a loss includes sampling noise that would occur even between two runs of the same model; the risk estimates are upper-biased accordingly.`

### S5. "inconclusive" 오독 방지를 결과 표 수준에서도 (279–280행, 293행)
`acl_report.py` 의 가설 표는 "supported / not supported" 만 쓴다. "not supported" 가 "반증됨" 으로 읽히지 않도록 Table~\ref{tab:hyp} 캡션에 다음을 넣을 것:
> `\caption{Preregistered hypotheses. H0: $d=\Lm_{\rone}-\Lm_{\qwen}$; H1 and H2: $\Delta\Lm$ per model. ``Not supported'' means that the preregistered criterion was not met; it does not mean that the opposite was shown.}`

### S6. 혼재 요인이 Limitations 에 없다 (H0 의 model 요인, 디코딩)
M3 의 교체안에 반영했다. samp 디코딩은 모델마다 top-k 가 다르다(Qwen 20, R1 없음). 따라서 H0 의 "model" 에는 디코딩 차이도 포함된다는 점을 Decoding 단락(167–168행)이나 H0 단락에 한 문장으로 적을 것:
> `Because the recommended settings differ between the models, the model factor of H0 includes this difference in top-$k$.`

### S7. 초록의 "earlier studies vary together" 는 입증되지 않았다 (57–58행)
> `from three factors that earlier studies vary together: the model, the calibration data used by the quantizer, and the`

교체안:
> `We argue that this disagreement may come from three factors that differ across earlier studies: the model, the calibration data used by the quantizer, and the decoding rule.`

### S8. QuIP# 의 코드북 서술이 틀렸다 (112–113행)
> `use vector or trellis codebooks~\citep{tseng2024quipsharp,egiazarian2024aqlm}, or correct the asymmetry between`

bib 제목에 따르면 QuIP# 는 Hadamard incoherence 와 **lattice** codebook 을 쓴다. trellis 는 QTIP 이다. 교체안:
> `use lattice or additive vector codebooks~\citep{tseng2024quipsharp,egiazarian2024aqlm}, or correct the asymmetry between`

### S9. 관련연구: 직접 관련된 결과를 더 인용
- `ruan2026recap`(RECAP, "Calibrating Low-Bit Reasoning Models on the History They Read")은 bib 에 있지만 인용되지 않았다. calibration 단락(127–131행)의 가장 직접적인 선행연구다. 추가안: `... improves low-bit reasoning models~\citep{wang2026ayot,choi2026laquant,ruan2026recap}`.
- Lotfi et al. 은 "중간에 정답에 도달하고도 확정하지 못한" 오류가 BF16 대비 늘었다고 보고했다(survey [V]). H4 정의(237–239행)는 이 관찰을 계승하므로 인용할 것: `... (cf.\ the overthinking errors of \citealp{lotfi2026quantizedthinklonger})`.
- M9 의 Lian/Qwen3-4B greedy 결과(확인 후).

### S10. 사전 등록을 리뷰어가 확인할 수 없다
"committed to the repository" 는 익명 리뷰 단계에서 검증할 수 없다. ARR 은 익명화된 링크를 허용하므로, 해시가 남는 익명 사본(예: anonymous.4open.science 의 익명 레포 또는 OSF 익명 view-only 링크)을 각주로 다는 것을 권한다.
> `\footnote{An anonymised copy of the preregistration and decision log, with commit timestamps, is available at \url{<anonymous link>}.}`

### S11. 부록과 Results 의 "before any generation" 계열 표현
M5 와 같은 문제다. 246–247행과 398–400행도 "evaluation output" 으로 바꿔 표현을 통일할 것.

---

## 4. Nits

- N1 (96–97행) 가설 번호에 H3 가 없다. `a fourth (H4)` 뒤에 각주로 `Numbering follows the preregistration, in which H3 was dropped before registration.` 를 달 것. 실제 이유는 저자가 확인할 것.
- N2 (110행) `an efficient form of optimal brain surgery` → `an efficient instance of the Optimal Brain Surgeon framework~\citep{hassibi1993obs,frantar2022obc}`.
- N3 (73–74행) 서빙 비용이 디코딩에 지배된다는 주장을 모델 보고서(R1, Qwen3)로 뒷받침하는 것은 약하다. 인용을 빼고 "Reasoning models produce thousands of tokens before they answer, so serving them is dominated by autoregressive decoding." 로 쓰거나, 서빙 측정 연구(예: `kim2025notallbits`, bib 에 있음. 내용은 needs verification)를 인용할 것.
- N4 (130행) `the default calibration text of many quantization libraries` → `a common calibration text in the quantization literature`. "default" 는 C4 를 쓰는 라이브러리도 있어 반박당하기 쉽다.
- N5 (134–135행) 두 번째 문장이 앞 문장에서 이어지지 않는다. `Because length depends strongly on problem difficulty, comparisons of length are sensitive to which problems are solved, which motivates ...`
- N6 (129행) `bao2026ratio`(RATIO, "Token-level Inference Optimization") 는 제목으로 보면 추론 시점 방법일 수 있다. "weight calibration tokens" 의 근거로 쓸 수 있는지 **needs verification**. `choi2026laquant` 는 층 단위 lookahead 손실을 쓰는 QAT 계열이므로 "Calibrating on reasoning traces ... improves" 의 근거로는 부분적이다(OpenR1-Math 로 calibration 한다는 점은 survey 에 있음).
- N7 (161–162행) `(at most 16,384 tokens, temperature 0.6, top-$p$ 0.95)` → `(at most 16,384 tokens, temperature 0.6, top-$p$ 0.95, no top-$k$)`.
- N8 (162–163행) Numina 도 R1-7B 자신의 궤적이다. 독자가 "self" 와 대비되는 외부 텍스트로 오해하지 않도록 `\emph{Numina}: traces generated by \rone{} itself on 256 NuminaMath-1.5 problems, i.e.\ self-generated traces on a second math corpus.` 로 쓸 것.
- N9 (154–155행) `Weights are fake-quantized and stored in BF16` → `Weights are fake-quantized: the dequantized values are rounded to BF16 and stored, so the inference engine and kernels are identical across cells.`
- N10 (152–153행) damping 을 `damping of 1\% of the mean Hessian diagonal, no activation reordering` 로 구체화할 것.
- N11 (241–242행) 붕괴 규칙: `If the sample-level accuracy of W3-self \rone{} on AIME under sampling is less than half that of its BF16 reference, the \rone{} side of H0 uses W4-self instead (H1 and H2 are unchanged), since ...`
- N12 (237–239행) H4: 잘린 샘플도 "wrong final answer" 에 포함된다는 점, 오답 샘플 중 비율(b)도 보고한다는 점, 후보에 `\fbox` 가 포함된다는 점을 한 문장으로 추가할 것.
- N13 (150행, 418행) 부록 C(Prompts)가 본문에서 참조되지 않는다. 150행 끝에 `(Appendix~\ref{app:prompts})` 를 추가할 것.
- N14 (423–424행) 일치 검사는 고정된 probe 문제 하나로 한다(`verify_against_tokenizer`). `the prompt rendered for a fixed probe problem is compared ...`
- N15 (253행) `a deployed quantized model is judged by how often ...` → `one practical criterion for a quantized model is how often ...`
- N16 (260행) `on unseen problems` → `on held-out problems` (S4 에 반영).
- N17 bib 중복: 참고문헌에 `Preprint, arXiv:2606.02011. ArXiv:2606.02011.` 처럼 `journal`/`eprint` 와 `note` 가 같은 arXiv 번호를 두 번 찍는다. arXiv 항목들의 `note` 를 지울 것.
- N18 (171행) AIME 의 실제 출처는 HF 데이터셋(`HuggingFaceH4/aime_2024`, `yentinglin/aime_2025`)이다. 재현성을 위해 부록에 적을 것.
- N19 Responsible NLP checklist: 데이터와 모델 라이선스(OpenR1-Math, NuminaMath-1.5, MATH, AIME, 두 모델)를 부록이나 checklist 에 적을 것. Ethics 의 AI 보조 도구 문장은 규정에 맞다.
- N20 (1–8행 등) 소스 주석과 `\todo` 에 레포 경로(`docs/runpod\_timing.md` 등)가 있다. PDF 에 찍히는 것은 `\todo` 뿐이고 제출 전에 사라지지만, 소스를 arXiv 에 올릴 때는 주석을 지울 것.

---

## 5. 출처를 확인할 수 없는 수치 (항목 2)

prereg, configs, 코드, overlap report 에서 확인되지 않는 수치는 다음뿐이다.
- 272행 "A100 80 GB": 확정되지 않았다(M8).
- 223–224행 "The 10% margin is the smallest change we consider relevant for serving cost": 수치(10%)는 prereg 에 있지만 근거 문장은 prereg 에 없다. S1 교체안처럼 "fixed in the preregistration" 으로 쓰는 편이 안전하다.
- 356행 "four and seven billion parameters": 모델 이름과 맞다(R1-Distill-Qwen-7B 는 실제로 약 7.6B).

그 밖의 수치(29, 60, 4/1/8, 0.6/0.95/20, 32,768, 34,816, 128, 2,048, 0, 0.01, 256, 16,384, 13-gram, 50%, 0.52, 10,000, 5, 0.10, 0.05, 20%, 1,000, δ=0.10, 버전 번호)는 모두 출처와 일치한다.

---

## 6. 식 (1): 합과 평균은 동치다 (항목 6)

prereg 의 식은 L = log( mean_{P\*} T_cond / mean_{P\*} T_BF16 ) 이고, 원고(207행)는 `\log\frac{\sum_{p\in\Pstar}T_c(p)}{\sum_{p\in\Pstar}T_{\mathrm{BF16}}(p)}` 다.
분자와 분모가 같은 집합 P\* 위의 합이므로 둘 다 |P\*| 로 나누면 평균의 비가 된다. 따라서 **동치다**.
부트스트랩에서도 각 재표본은 크기 |P\*| 인 같은 인덱스 벡터를 분자와 분모에 함께 쓴다(`stats._L`, `T[0][idx]`, `T[1][idx]`). 그러므로 재표본마다 역시 동치다. ΔL 도 같다.
고칠 필요는 없다. 다만 prereg 와 글자까지 맞추고 싶다면 `\frac{1}{|\Pstar|}` 를 쓰거나, 식 뒤에 `(equivalently, the log-ratio of the means over $\Pstar$)` 를 붙이면 된다.

---

## 7. 인용 점검표 (항목 3)

| 키 | 원고 용도 | 판단 |
|---|---|---|
| deepseek2025r1, yang2025qwen3 | 모델 출처 | 적절. 74행의 서빙 비용 주장에 쓰는 것은 약함(N3) |
| frantar2023gptq, frantar2025marlin | GPTQ, 디코딩 메모리 트래픽 | 적절 |
| liu2025quantizationhurts | 3비트 정확도 손실, 어려운 과제일수록 큼 | 적절. "길이 증가 없음" 결론도 인용해야 함(M2) |
| li2025quantizationmeetsreasoning | 수학 추론 성능 저하 | 적절 |
| lotfi2026quantizedthinklonger | 망설임 귀인, 추론 시점 penalty | survey 와 일치(logit penalty). "hesitation" 표현은 원문 확인 권장 |
| lian2026quantizationinflates | 비트폭과 calibration source 에 걸친 측정 | **calibration source 부분은 needs verification**(M9) |
| alimaskina2026targeted | 2비트 loop, FP fallback | 제목과는 부합. 세부는 **needs verification** |
| hassibi1993obs, frantar2022obc | OBS | 적절(N2) |
| lin2024awq, shao2024omniquant, ashkboos2024quarot, liu2025spinquant | PTQ 계열 | 적절 |
| tseng2024quipsharp, egiazarian2024aqlm | 코드북 | **"trellis" 는 틀림**(S8) |
| li2025gptaq | 비대칭 calibration | 적절 |
| wang2026ayot | 추론 궤적 calibration | 적절(survey [V]) |
| choi2026laquant | 위와 같음 | 부분적으로만 적절(N6) |
| sung2025rsq, kim2025guidedquant | 토큰 중요도 가중 | 적절 |
| bao2026ratio | 위와 같음 | **needs verification**(N6) |
| merity2017wikitext, openr1, numinamath15, maa_aime, hendrycks2021math, lightman2024verify, mathverify | 데이터와 도구 | 적절 |
| chen2025overthinking, sui2025stopoverthinking | overthinking | 적절 |
| lee2026redline | reference-relative risk | 적절하지만 원래 맥락이 블록 확산 서빙이므로 "adapt" 로 쓸 것(S4) |
| clopper1934, holm1979, efron1979, kwon2023vllm, wolf2020transformers | 방법과 도구 | 적절 |
| (미인용) ruan2026recap, lv2026lowbitqatreasoning, kim2025notallbits | — | RECAP 은 인용 권장(S9) |

bib 의 서지 정보(arXiv 번호, 2026년 발표 여부, 저자 목록)는 이 검토에서 외부 확인을 하지 않았다. 특히 2026년 arXiv 항목 전부(lotfi, lian, alimaskina, bao, choi, wang, ruan, lv, lee)는 제출 전에 원문 페이지와 대조할 것.
