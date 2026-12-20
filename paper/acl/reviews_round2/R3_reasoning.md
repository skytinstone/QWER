# ARR Review — R3 (reasoning models / test-time compute)

Submission: "Calibration Data, Not Decoding, Drives Token Inflation in 3-Bit Reasoning Models, and Perplexity Misses It"

Reviewer focus: reasoning language models and test-time compute (CoT length, overthinking, reflection tokens, efficiency metrics, truncation and budgets, MATH-500/AIME evaluation practice).

---

## 1. Paper summary

Published reports on whether 3-bit GPTQ makes Qwen3-4B reason longer range from no change to more than double the output length (Table 1), and they differ in both decoding rule and calibration data. The paper crosses these two factors (greedy vs. recommended sampling × self-generated reasoning traces vs. WikiText-2) on one checkpoint, Qwen3-4B-Thinking-2507, on MATH-500. It uses a preregistered (and twice amended) decision rule, a length metric restricted to problems both models solve (L, Eq. 1), and a second all-sample (CTIR) family. The calibration contrast is large (C = +0.69 log, i.e. about 2x for WikiText vs. self traces). No decoding main effect is detected. Greedy decoding adds a small interaction on the all-sample scale, through loops and truncation. A second confirmatory study, fixed after unblinding, reproduces a smaller calibration effect on R1-Distill-Qwen-7B (+0.22), fits a positive slope over the WikiText share, and finds that inflated cells have more reflection segments. Post hoc, the authors report that teacher-forced KL on BF16 traces tracks inflation (ρ = +0.69, 12 configurations), while WikiText perplexity ranks the same models in reverse.

## 2. Summary of strengths

1. **A clean factorial design for a real disagreement.** Table 1 shows that earlier reports differ on more than one factor at once. The 2×2 of §3.3 (Eq. 2) tests the two candidate factors on a single checkpoint with fixed kernels, a fixed concurrency setting and fixed GPU type. Few papers on quantized reasoning models disentangle factors this way; most report a single ablation.
2. **Length measurement that takes the accuracy confound seriously.** Restricting L to P\* (§3.2) is the right primary measure for "do solved problems take longer". Pairing it with CTIR, truncation, Kaplan–Meier medians with censoring at the budget (Fig. 7) and a loop rate (Fig. 8) follows good practice. The R1-1.5B example (§5.4: L +7.1% but CTIR +40.8%) and the "Longer reasoning or failure?" paragraph (§6) show in concrete terms why one all-sample ratio such as CTIR is ambiguous. Other work on reasoning efficiency could reuse this.
3. **An empirical noise floor that includes batch nondeterminism.** The samp2/greedy2 repeats (Table 6) show that greedy decoding is not reproducible in practice. Only 1.8% of Qwen3-4B-Thinking greedy2 outputs are identical to the original, and R1-7B greedy2 alone shifts length by +6.1%. Most "greedy vs. sampling" comparisons in the overthinking literature ignore this. Making the noise floor part of the decision rule (§3.3(b)) is a real methodological contribution.
4. **Transparent about what is confirmatory, what is exploratory and what is post hoc.** §3.6 and Appendix A document deviations, unanalysed cells and implementation fixes, and Table 8 reports the superseded hypotheses. Non-rejections are explicitly not read as absence (§5.1, l. 456–459), and the MDE (~0.21 log) is reported. These limits are stated more openly than is usual at ACL.
5. **Calibration-draw replicates (§5.4, Fig. 2).** Five draws show that self-trace calibration moves length by −8% to +12%, with an unstable sign. This is useful for practitioners and partly explains why single-run reports disagree.
6. **A testable mechanistic hypothesis about reflection.** The segment-count/segment-length decomposition (Eq. 4, Fig. 3) splits "thinking longer" into "reconsidering more often" and "taking longer steps". The post hoc finding (more, shorter segments) was then tested confirmatorily as T3 on new cells (Table 3). Turning a post hoc observation into a pre-specified test is good practice.
7. **Reproducibility assets.** Per-sample text and token IDs, prompts checked against the chat template (App. C), a contamination check (App. B) and the GPU-hour accounting (~92 A100-h) are all provided.

## 3. Summary of weaknesses (most serious first)

1. **Calibration source is confounded with how much damage quantization does, so "calibration drives inflation" may really be "damage drives inflation".**
   - W3-wiki is not merely differently calibrated. It is a much worse model: −19 to −21 accuracy points on MATH-500 (Table 5), 19.4% answer-level risk vs. 2.4% (Table 9), and −64.6 points on AIME.
   - Round-to-nearest, which has no calibration at all, inflates by +136% at −42 points (Table 3). W3-self on R1-8B inflates by +45% at −9.4 points.
   - The post hoc KL result (Fig. 2) points the same way: inflation tracks divergence from BF16, and calibration source is one lever on that divergence.
   - The data therefore fit a simpler account: degradation causes more reconsideration, and WikiText calibration degrades this model more. This is consistent with the overthinking literature, where weaker or less confident models emit more "wait" tokens.
   - The paper never separates the two accounts. It needs at least one of: (a) length change regressed on accuracy loss or KL across all configurations, with calibration source as a covariate; (b) a damage-matched comparison, e.g. W3-wiki vs. a lower-bit or smaller-group self-calibrated model with similar accuracy loss; (c) a calibration source that is generic but in-domain (non-self math text, or another model's traces) to separate "self" from "math/reasoning domain".
   - The Numina cells are also self traces, so they do not resolve this.
   - *Partly fixable*: (a) needs no new runs. (b) and (c) need a few new cells. The causal wording would need softening in any case.
2. **"Not Decoding" is a claim of a null effect that the study cannot establish.**
   - The MDE for D is ~0.21 log, i.e. about 23% (Limitations, l. 654–660). A decoding-driven change as large as many effects in Table 1 could go undetected.
   - The data also contain positive signals for decoding effects:
     - I is rejected on the CTIR scale.
     - On AIME, D = +0.10 [+0.04, +0.17] on all samples (§6).
     - Table 8 H2 holds for Qwen3-4B-T (+0.165 [+0.085, +0.240]).
     - Qwen3-4B-T W3-self greedy on AIME is flagged "inflation" (+10.8%).
     - R1-7B W3-self greedy shows CTIR +28.2% with 15.6% loops.
   - The careful body text ("no decoding effect is detected") is fine. The title and abstract framing ("Not Decoding") is not.
   - The motivating puzzle, Lian et al.'s +48.7% under self-calibration and greedy decoding, is explicitly *not* explained (§6, l. 601–603). So the intro's "We resolve the disagreement" (l. 073) overclaims.
   - *Fixable* by rewording.
3. **MATH-500 at one sample per problem is a weak primary testbed for "thinking longer".**
   - For a 2025 thinking model, MATH-500 is near ceiling, sits in the overthinking regime, and rarely hits a 32k budget. BF16 truncation is about 1% (Fig. 8). That is exactly why L and CTIR agree in the confirmatory cells.
   - On harder problems, where test-time compute matters for serving, the pattern changes. On AIME, Qwen3-4B-T W3-wiki loses 64.6 points and mostly *stops early* with a wrong answer (App. E: truncation 3.3% vs. 18.3% in BF16). So "inflation" may reverse into under-thinking on hard problems.
   - AIME is evaluated with a 32k budget, but Qwen3-4B-Thinking-2507's model card recommends a much larger output budget (~80k) for competition math. BF16 truncation of 18.3% on AIME means the reference itself is censored, which biases AIME length comparisons.
   - One sample per problem makes per-problem T_c(p) a single draw. avg@k (k ≥ 4) is standard for sampled reasoning evaluation and would have been affordable within the reported 92 GPU-hours.
   - *Partly fixable*: re-running the six confirmatory cells with k = 4 and AIME (plus e.g. AIME 2026 / HMMT) at the recommended budget is feasible before camera-ready but would change what is confirmatory.
4. **The second confirmatory study is less blind and less supportive than the abstract says.**
   - T2's endpoints f = 0 and f = 1 are the draw-0 self and wiki cells, which had already been observed before Deviation 3. Only the three interior cells are new.
   - The interior points are +4%, +4% and −7% (Table 3). The response is a step at f = 1, not "length rises with the share of WikiText" (abstract l. 029–031). The OLS slope is driven by the known endpoint.
   - T1 on R1-7B was fixed after the exploratory R1-7B AIME W3-wiki cells (+26%) had been seen.
   - These tests are still informative, but the abstract should describe T2 as "inflation appears only when calibration is entirely WikiText". It should also say which points were new.
   - *Fixable* by rewording, and by adding a monotonicity test or a test on the interior points only.
5. **The reflection-segment analysis is lexicon-dependent and partly an identity.**
   - Eq. 4 is an accounting identity. Its explanatory content rests entirely on the marker lexicon ("wait", "hmm", "alternatively", …), which is not given in full. R1-8B had to be excluded because it uses almost none of the markers (l. 590). This is direct evidence that the decomposition measures a model's style lexicon, not reflection as such.
   - Several other explanations are not ruled out:
     - Repeated near-identical segments: Fig. 6 shows the Qwen3-4B-H W3-wiki example repeating "Alternatively, maybe someone could think that the question is asking for the d..." verbatim, which looks like degeneration rather than reconsideration.
     - Re-reading the problem statement, as the caption itself says.
     - Loops below the 64-token/3-repeat threshold.
   - "Reconsiders more often" therefore needs validation:
     - deduplicate segments with near-duplicate filtering;
     - report a segment-level repetition rate;
     - adopt established overthinking measures such as tokens after the first correct intermediate answer, or number of distinct solution attempts (outcome/process efficiency, Chen et al., 2025);
     - hand-label a small sample of segments as new attempt / verification / re-reading / repetition.
   - Characters (Eq. 4) and tokens (L) are mixed, and the reasoning span vs. the full output is not reconciled. Since L counts the post-</think> answer too, report how much of L lies inside the reasoning span.
   - *Fixable* (analysis-only, using released outputs).
6. **"Perplexity misses it" is post hoc, partly circular, and rests on n = 12 with a between-group split.**
   - WikiText-2 test perplexity naturally favours models calibrated on WikiText-2 train. The authors say so (l. 560–561), which makes the comparison close to a strawman.
   - KL on the model's own BF16 traces is essentially in-domain perplexity relative to the reference. The meaningful finding is "evaluate on in-domain reasoning text", not "perplexity fails".
   - The correlation comes from the split between calibration sources: within each source there is no ordering (l. 562–566).
   - The authors must either drop this from the title or add the obvious comparator, perplexity on reasoning traces or on held-out math. *Fixable.*
7. **Self-trace calibration is not shown to be reliably safe, so the checklist (Fig. 4) is stronger than the evidence.**
   - Draw-to-draw spread for W3-self is ~20 points, with three of five draws longer than BF16 and draw 1 flagged "inflation" at +12.5%.
   - R1-8B W3-self inflates +45%, and W3-self still costs 14 AIME points.
   - The confirmatory W3-self cell (−8.2%) is the most favourable of the five draws, and calibration-draw variance is not in the CIs (Limitations).
   - Recommending "calibrate on own traces" is reasonable. Presenting it as a fix for inflation is not.
   - *Fixable* by rewording, and by including draw variance in an aggregate estimate (e.g. mixed model over draws).
8. **Scope is narrow for the claims in the title.** The paper uses one confirmatory checkpoint (4B), one quantizer (GPTQ g128), weight-only quantization, models ≤ 8B, and math only. The title says "3-Bit Reasoning Models" in general. *Fixable* in the title; not fixable in substance without new work.
9. **Density and readability.** The paper packs a preregistered report, two studies, three deviations, 30+ cells, a risk analysis and post hoc probes into 8 pages. Many abbreviations are used (L, CTIR, P\*, W3-self, samp2, greedy2, Lseg, T1–T3, C′, Qwen3-4B-T/H), and the abstract carries more than ten numbers. The answer-level risk analysis (§5.4, App. F) is tangential to the length question and could be cut or moved, freeing space for weaknesses 1 and 5. *Fixable.*

## 4. Comments, suggestions and typos

- **Abstract / §1 l. 112–113 vs. abstract l. 018–019.** The abstract says WikiText "roughly doubles" length (C, relative to self). The findings paragraph says "about 70%" (relative to BF16). Both are right, but they use different baselines and read as inconsistent. State the baseline each time.
- **§1 l. 073 "We resolve the disagreement".** Lian et al.'s +48.7% remains unexplained (§6), so "We explain most of the disagreement" is more accurate.
- **§3.1 Decoding.** Justify greedy decoding for reasoning models. Both Qwen3 and DeepSeek-R1 model cards advise against it because it causes repetition, and the R1-7B BF16 greedy2 row has 10% loops (Table 6). Greedy is included to match Lian et al., which is fine, but practitioners should be told that D compares the recommended protocol with a discouraged one.
- **§3.1 Budget.** State the vendor-recommended max output length for each model and justify 32,768. For AIME, BF16 truncation of 18.3% (App. E) means the reference is censored. Consider reporting AIME at the recommended budget.
- **§3.2.** Since one sample per problem is used, T_c(p) is a single length, not a mean over correct samples. Say so explicitly for MATH-500.
- **§3.2 Selection effect.** You acknowledge that L underestimates when quantized models solve hard problems only with short paths. Please quantify it: report L on the subset of P\* that BF16 solves at short length (easy tercile) vs. the hardest tercile. Overthinking typically concentrates on easy problems, so stratifying by difficulty (MATH levels 1–5 are available) would add a lot to the reasoning-length story at no compute cost.
- **§3.3.** The p-value floor of 0.0002 (= 2/(B+1)) is reported as "p = 0.0002". Write "p < 0.001" or "p ≤ 2/(B+1)".
- **§3.4 Loop detector.** A 64-token span repeated three times in the last 4,096 tokens is strict. Report sensitivity at 32 tokens, or use an n-gram repetition rate. Fig. 6 suggests sub-threshold repetition matters.
- **§5.2.** Give f = 0 and f = 1 values in Table 3, mark which cells were new, and report a test that excludes the pre-observed endpoints.
- **§5.2 RTN.** RTN W3 is +136% with −41.6 accuracy. This cell is the strongest evidence for the damage account (W1), and it deserves discussion rather than one clause.
- **§5.5 Divergence.** KL is computed on 64 problems truncated at 16,384 tokens, while L uses all of P\*. Report the KL–length relationship with accuracy loss partialled out.
- **§5.5 "A weaker stop signal is not the general cause".** This is tested on one cell (Qwen3-4B-H W3-wiki). Report log p(</think>) for all inflated cells or soften the claim. It is also worth checking whether the probability of "Wait" at the positions where BF16 emits </think> rises. That would tie directly to "wait"-token budget-forcing work.
- **Fig. 3.** Add numeric labels, or a companion table with segment count and segment length ratios plus CIs. The text cites "2.2 times as many segments, each 22% shorter", but the figure cannot be read to that precision.
- **Fig. 6.** The truncated segment openings are hard to interpret. Show one full segment pair and indicate repeated segments.
- **Table 2 vs. Table 4.** Values match, but Table 2 rounds and Table 4 does not; use consistent precision.
- **Table 5.** Verdicts mix "inconclusive" for cells with negative significant L (e.g. W3-self −8.2% [−12.0, −4.1]). The TOST rule cannot express "significantly shorter". Add a "shorter" verdict or explain the label.
- **Table 7 caption.** "P0 18, P1 22, P2 9" is hard to parse; spell it out as cell counts.
- **App. D (vii).** The loop decomposition is zero by construction for single-sample cells. Consider dropping it from MATH-500 entirely rather than defining it there.
- **Related work.** Add the efficient-reasoning and budget-control literature that directly concerns reflection tokens: budget forcing / "wait" insertion (s1), the reflection-token suppression line, and overthinking metrics (Chen et al. 2025 is cited, but its outcome/process efficiency metrics are not used). Positioning the segment finding against this literature would strengthen §5.5.
- **Anonymity.** The paper depends heavily on Shin (2026), reusing its calibration windows and CL token weights and taking its AIME result as motivation. It is cited in the third person, which is acceptable, but the overlap paragraph (Limitations) should state precisely what is new, so that reviewers can judge incremental contribution without guessing at authorship.
- **Typos/style.** l. 309–311: the bootstrap p-value formula is garbled in extraction; check the PDF rendering. "Qwen3-4B-T" and "Qwen3-4B-Thinking" are used interchangeably; pick one. Ethics statement: "the authors" is fine.

## 5. Questions for the authors

1. If you regress L on accuracy loss (or on KL) across all quantized configurations, does calibration source still explain variance? Put differently, is there any configuration with W3-wiki-level accuracy loss that does *not* inflate?
2. Have you calibrated on in-domain text that is not self-generated, e.g. OpenR1 reference solutions, another model's traces, or plain MATH solutions? This would separate "own traces" from "math domain" and "reasoning format with <think> tags".
3. In the inflated cells, how many tokens come *after* the first correct intermediate answer within correct samples? Is the extra length verification of an answer already found, or search before finding it?
4. After removing near-duplicate segments (e.g. normalised-edit-distance < 0.2), does the segment-count increase survive?
5. Why was 32,768 chosen for AIME given the model-card recommendation for Qwen3-4B-Thinking-2507? How do AIME results change at the recommended budget?
6. For T2, what are the slope and test result if you use only the three new interior points, or test monotonicity rather than linearity?
7. What does Lian et al.'s setup differ in beyond what Table 1 lists (benchmarks averaged, budget, chat template, quantization library)? Do you have any hypothesis for the +48.7% vs. your −9.4%?
8. Does WikiText calibration include any chat-template or <think>-formatted text? If the Hessian never sees the reasoning-format tokens, the damage may concentrate there. Have you looked at per-token KL by token type (reflection markers vs. math tokens)?

## 6. Scores

- **Soundness: 3.5 / 5.** The confirmatory machinery is careful and the main contrast C is robust. However, the causal interpretation (calibration vs. damage) and the null on decoding are not supported at the strength claimed, and the post hoc mechanisms rest on a lexicon and n = 12.
- **Excitement: 3 / 5.** This is a useful corrective for a small but active sub-literature, and the methodology is exemplary. The insight "bad calibration damages the model, damaged models ramble" may feel unsurprising, and scope is one 4B checkpoint on an easy benchmark.
- **Overall Assessment: 3.0 / 5 (Findings).** It would move to 3.5 if W1 is addressed with the accuracy- or KL-controlled analysis and the title and abstract claims are toned down.
- **Reviewer Confidence: 4 / 5.**
- **Reproducibility: 5 / 5.** Code, preregistration, decision log, per-sample outputs and token IDs, seeds and hardware are all released. Fake quantization is clearly stated.
- **Venue recommendation: Findings.** The work is rigorous, honest and practically useful. The headline causal claim, the "not decoding" null and the perplexity claim go beyond what one confirmatory checkpoint on near-ceiling MATH-500 supports, and the central damage confound is not addressed.

## 7. Title assessment

**Verdict: modify.**

What is confirmatory, and how well the title matches it:
- **"Calibration Data … Drives Token Inflation".** Confirmatory on one checkpoint, and replicated with a smaller effect (+0.22) in a second study on R1-7B. "Drives" implies a mechanism that W1 leaves open (calibration as a lever on damage). "Matters more than" or "decides" would be safer.
- **"Not Decoding".** Not confirmatory. It is a non-rejection with an MDE of ~23%, and there are positive decoding signals (I on CTIR, AIME D = +0.10, H2). The title states a null as a finding, which ACL reviewers will flag.
- **"in 3-Bit Reasoning Models".** The plural overgeneralises from one confirmatory checkpoint plus one replication. R1-8B (self-calibrated, +45%) is a counterexample to the implied general rule.
- **"and Perplexity Misses It".** Post hoc, n = 12, driven by the between-source split, and partly circular (WikiText PPL on WikiText-calibrated models). It should not be in the title.

The title is also long (20 words, two claims), which hurts recall.

Alternatives:
1. *Calibration Data, More Than Decoding, Decides Whether 3-Bit Quantization Lengthens Reasoning: A Preregistered Study*
2. *Does 3-Bit Quantization Make Reasoning Models Think Longer? A Preregistered Test of Calibration and Decoding*

## 8. Comparison to the three reference ACL papers

- **Focus and narrative (worse).** Buder-Gröndahl (ACL 2024 short) asks one question about one method and organises results by linguistic phenomenon (§3.1–3.6) with a one-line take-away per subsection. Our paper answers one question but surrounds it with two studies, three deviations, a risk analysis and post hoc probes, so the main line is hard to follow. Bird (2024) and Mohammad (2022) carry a single thesis through every section in plain prose. Our prose is dense with abbreviations and numbers.
- **Rigor and transparency (better).** None of the reference papers has preregistration, a noise floor, multiplicity control or released per-sample outputs. On evidential standards our paper is clearly above what these accepted analysis/position papers show, and that is a selling point to emphasise.
- **Titles (worse).** All three references use short question- or concept-titles ("What does Parameter-free Probing Really Uncover?", "Must NLP be Extractive?", "Ethics Sheets for AI Tasks") and leave nuanced claims to the body. Ours compresses three claims, two of them non-confirmatory, into the title.
- **Practical take-away (comparable or better).** Mohammad offers a reusable template and Bird a design-pattern figure (Fig. 1). Our Fig. 4 checklist plays the same role well. It should label the strength of evidence for each item as clearly as it does now, but trim items supported only by exploratory or post hoc evidence.
