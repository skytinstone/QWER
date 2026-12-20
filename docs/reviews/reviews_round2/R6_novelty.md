# ARR Review — R6 (focus: novelty and significance)

**Submission:** "Calibration Data, Not Decoding, Drives Token Inflation in 3-Bit Reasoning Models, and Perplexity Misses It" (anonymous ACL 2027 submission)

**Reviewer focus:** I was asked to look hard at novelty and significance. My prior was that "calibration data matters for quantized models" is already known and that a study of one checkpoint is narrow. Below I separate what I think is new from what is not, and ask whether the rigor makes up for the narrow scope.

---

## 1. Paper summary

Published reports disagree on whether 3-bit GPTQ makes Qwen3-4B-family reasoning models produce longer outputs. Reported changes run from about 0% to more than +130%, and the reports differ in both calibration data and decoding rule (Table 1). The paper crosses calibration data (the model's own BF16 reasoning traces vs. WikiText-2) with decoding (greedy vs. recommended sampling) in a preregistered 2×2 design on one checkpoint, Qwen3-4B-Thinking-2507, evaluated on MATH-500. The primary metric is a log length ratio restricted to problems solved by both BF16 and W3 (L, Eq. 1), and an all-sample CTIR-style ratio is tested as a second family. The calibration contrast is large and significant (C = +0.69 on L, +0.55 on CTIR). The decoding contrast is not rejected, and the interaction is rejected only on the all-sample scale, through loops and truncation under greedy decoding. A second preregistered study, fixed after the first was unblinded, reproduces a smaller calibration effect on R1-Distill-Qwen-7B (+0.22), reports a positive slope in WikiText share, and finds that inflated models write more reflection segments. Post hoc analyses report that KL divergence on the model's own traces tracks inflation while WikiText perplexity ranks the models in reverse.

## 2. Summary of strengths

1. **Unusual methodological discipline for this subfield.** The paper has a preregistered confirmatory design, a decision rule fixed in advance (§3.3: Holm within family, a noise-floor exceedance requirement, and agreement between the common and per-contrast sets), a TOST equivalence rule for "no inflation" (§3.2), and an explicit deviation log (§3.6, Appendix A). Confirmatory, exploratory and post hoc results are kept apart throughout, including in the Figure 4 checklist. Few quantization papers do any of this, and it is the paper's strongest asset.
2. **A length metric that is not confounded with accuracy, plus checks around it.** Restricting to P\* (problems both models solve, §3.2) removes the "a failing model hits the token budget" confound. Reporting CTIR, truncation, Kaplan–Meier medians and the loop rate beside it (§3.4, Figures 7–8) is useful. The R1-1.5B example (+7% L but +41% CTIR, §5.4 and the "Longer reasoning or failure?" paragraph in §6) shows clearly why both scales are needed. Other work in this area can reuse this measurement.
3. **Noise floors and calibration-draw variation are quantified.** The BF16 repeat cells (Table 6), including the greedy run with different batching, show that "greedy" is not deterministic in practice (only 1.8% of outputs are identical, Limitations). Five calibration draws show that W3-self ranges from −8% to +12%, so the sign of the self-trace effect is not stable (§5.4). This is an honest and practically useful finding: single-draw claims of "no inflation" or "small inflation" in earlier reports may be within calibration noise.
4. **A clear, actionable result for practitioners.** The calibration effect is large (about 70% longer solved-problem reasoning vs. BF16, with about −19 points accuracy), consistent across both decoding rules (Figure 5), and recurs in exploratory form on Qwen3-4B-H (+150%) and R1-7B (+26–29%). The finding that 25% self traces in the calibration mix removes the inflation (Table 3) can be acted on directly.
5. **Strong reproducibility.** The paper releases code, the preregistration, the decision log and per-sample outputs. Fake quantization keeps kernels identical across cells, seeds are fixed per sample, the compute cost is about 92 A100-hours, and the overlap check is documented (Appendix B).
6. **Candid limitations.** The Limitations section states the minimum detectable effects (about 0.21 log for D), says that a non-rejected D is not evidence of absence, and admits that the +48.7% of Lian et al. (2026) remains unexplained (§6).

## 3. Summary of weaknesses (most serious first)

1. **Novelty is limited: the central finding is largely anticipated by prior work, and the paper does not position itself against it.**
   - That GPTQ is sensitive to calibration data, and that in-domain or self-generated calibration helps, is well established: Williams & Aletras (ACL 2024), Williams et al. (NAACL 2025, self-calibration), and, most directly, Liu et al. (2025a, COLM), whom the paper cites. Liu et al. (§4.2) show for R1-Distill-Qwen-1.5B that switching GPTQ calibration from WikiText2 to NuminaMath-1.5 raises average accuracy by about 9.8 points. They also state (§4.1) that aggressive quantization such as W3G128 leads to longer outputs, especially in small models.
   - Prior work also links longer reasoning to incorrect or damaged reasoning (Zhang et al. 2025, "When Reasoning Meets Compression"; Chen et al. 2025 on overthinking).
   - Taken together, this literature already predicts the main result: WikiText-calibrated 3-bit GPTQ is a much more damaged model (−19 to −21 points on MATH-500 and −64 points on AIME for W3-wiki, Table 5), and damaged reasoning models write longer chains.
   - What I find new is narrower: (a) a controlled decomposition showing that decoding contributes little *relative to* calibration on this checkpoint; (b) the solved-problem length measurement, under which the inflation persists even on problems the damaged model still solves; (c) the reflection-segment decomposition (more segments, not longer ones); (d) the observation that the 2026 disagreement in Table 1 lines up with calibration source.
   - These are useful, but they are a clarification of a known mechanism, not a new phenomenon. The paper should say so explicitly and discuss Liu et al.'s calibration ablation in Related Work.
   - *Fixable before camera-ready (writing and positioning).*

2. **"Calibration drives inflation" is not separated from "calibration drives damage, and damage drives inflation."**
   - Every inflated cell is also a heavily degraded cell: W3-wiki loses 19–21 accuracy points and 19% of problems, RTN loses 42 points and inflates by 136%, and R1-8B W3-self loses 9 points and inflates by 45%.
   - The paper's own post hoc analysis says the KL–length correlation "reflects the split between calibration sources, not the spread within one" (§5.5). That is consistent with length being a symptom of overall damage, not a specific consequence of calibration content.
   - The design cannot tell apart "WikiText calibration specifically induces reconsideration" from "any method of equal damage would". A damage-matched comparison would be needed: for example W3-self vs. a W3-wiki variant with less damage, W2/W3 at matched KL, or the RTN cell placed on the KL–length plot.
   - The framing that calibration "drives" or "decides" inflation therefore overstates the causal specificity.
   - *Partly fixable: the framing can be fixed now; a damage-matched analysis needs a few extra cells, which is feasible given the 92 GPU-hour budget.*

3. **The "Not Decoding" half of the title is an absence-of-evidence claim, and it is contradicted by results the paper itself reports.**
   - D is not rejected, but the planned MDE is about 0.21 log, roughly ±23%. No equivalence test is defined for the contrasts (§3.3). The interaction I is claimed on the all-sample scale (greedy makes the WikiText penalty about 9% larger).
   - On AIME, the exploratory 2×2 gives D = +0.10 [+0.04, +0.17] on all samples (§6).
   - In the preregistered H2, greedy inflates more than sampling on Qwen3-4B-Thinking AIME: +0.165 [+0.085, +0.240] (Table 8).
   - On R1-7B, greedy W3-self goes to 15.6% loops vs. 1.2% under sampling (Table 5).
   - The text is careful about all of this, but the title and abstract are not.
   - *Fixable (wording).*

4. **The paper does not resolve the disagreement that motivates it.**
   - The design was revised (Deviation 1) because Lian et al. (2026) and Shin (2026) use the same calibration type and differ mainly in decoding. The 2×2 then finds no decoding effect, and the closest cell is −9.4% against Lian et al.'s +48.7% (§6). So the motivating disagreement between the two self-trace reports remains unexplained.
   - What *is* explained (RATIO uses WikiText) is the least surprising part.
   - The claim that "calibration data accounts for most of the disagreement in Table 1" therefore rests mainly on Bao et al. (and on TempQuant, whose calibration is unknown).
   - *Not fixable by rewriting alone; the discussion should be more modest.*

5. **The second confirmatory study is weaker than presented.**
   - **T1.** R1-7B W3-self on MATH-500 had already been observed (exploratory, Table 5), and R1-7B W3-wiki on AIME (+26%) had already been unblinded. A positive T1 was therefore highly predictable when it was fixed.
   - **T2.** The slope regression includes the f = 0 and f = 1 endpoints from the already-unblinded first study. The three new points are +4%, +4% and −7%, so the positive slope comes almost entirely from the f = 1 endpoint. The paper's own words, "the response is not graded", contradict the abstract's "confirms that length rises with the share of WikiText". This is a threshold or endpoint effect, not a dose–response.
   - **T3** is close to a consequence of the definition: if the total length rises and the segment markers are frequent, the count term will typically be positive.
   - "A second confirmatory study, whose outputs did not exist when it was fixed" is technically true, but readers will infer more independence than the study has.
   - *Fixable (reframing T2 as a threshold result and noting what was known when T1–T3 were fixed).*

6. **"Perplexity misses it" is close to circular and is post hoc.**
   - WikiText-calibrated models minimize reconstruction error on WikiText-like activations, so they will naturally have the best WikiText perplexity. The reversed ranking (ρ = −0.66, n = 12, with configurations that are not independent: five draws of two sources) mostly restates that perplexity was measured in the calibration domain of one arm.
   - That perplexity is a poor proxy for compressed-model quality is already known: Jaiswal et al. (ICLR 2024), and Dutta et al. (NeurIPS 2024), who propose KL divergence and "flips" as the better fidelity measure.
   - KL on the model's own traces is a sensible diagnostic. However, the paper concedes that it does not order models within a calibration source, which is exactly where a practitioner would need it.
   - Placing a post hoc, essentially between-group correlation in the title is not justified.
   - *Fixable (title, abstract, related work).*

7. **Scope is narrow for a Main-track claim about "3-bit reasoning models".**
   - The confirmatory evidence covers one checkpoint, one quantizer (GPTQ g128), one benchmark (MATH-500), and one sample per problem.
   - The exploratory R1-8B result (W3-self inflates +45% and +54%) is a direct counterexample to "calibrate on own traces and you are safe". Self traces also cost 14 AIME points on Qwen3-4B-Thinking.
   - There is no AWQ, GPTQ variant with act-order, or rotation-based method, even though Liu et al. report that calibration sensitivity is GPTQ-specific.
   - Serving cost, the stated motivation, is never measured: fake quantization in BF16 gives no throughput numbers.
   - *Partly fixable (the scope can be stated in the title and abstract; adding a second quantizer is feasible).*

8. **Dependence on very recent, largely non-peer-reviewed preprints, and possible overlap with a prior report.**
   - Table 1 and the motivation rest on 2026 arXiv preprints (Shin; Bao et al.; Athmaram et al.; Lotfi et al.; Alimaskina et al.).
   - The confirmatory calibration windows and the CL token weights are taken from Shin (2026), and the AIME 2025 cells are "not independent of it" (Limitations).
   - Reviewers and ACs need to judge whether this paper extends Shin (2026) substantially enough. MATH-500 is new and the outputs are regenerated, but the calibration data and model are shared.
   - *Clarification fixable; the overlap itself is inherent.*

9. **Presentation is dense to the point of hurting impact.**
   - The reader must track L, CTIR, P\*, common6/pairwise sets, D/C/I, T1–T3, C′, Lseg, TOST verdicts, three deviations and three tiers.
   - Two different baselines are mixed in the headline numbers: "roughly doubles" is relative to W3-self, while "+70%" is relative to BF16. The abstract quotes +0.69 for C and ρ = +0.69 for KL, which is a confusing coincidence.
   - The Figure 1 grid (−14%/−12%, +72%/+76%) disagrees with the §5.3 text (−8.2%/−9.3%, +70.9%/+69.5%) without an explanation in the Figure 1 caption. The explanation is given only for Figure 5.
   - *Fixable.*

## 4. Comments, suggestions and typos

**Positioning and missing related work (important):**
- Williams & Aletras (2024), "On the Impact of Calibration Data in Post-training Quantization and Pruning", ACL 2024 — https://aclanthology.org/2024.acl-long.544 . Systematic evidence that calibration data substantially changes compressed-LLM downstream performance.
- Williams, Chrysostomou & Aletras (2025), "Self-calibration for Language Model Quantization and Pruning", NAACL 2025 — https://aclanthology.org/2025.naacl-long.509 . Calibrating on the model's own generations is competitive with or better than real data. This is the direct non-reasoning precedent for the paper's "self" arm.
- Paglieri et al. (2024), "Outliers and Calibration Sets have Diminishing Effect on Quantization of Modern LLMs" — https://arxiv.org/abs/2405.20835 . The opposite view (modern LLMs are robust to calibration sets). Citing it would sharpen the contribution: for *reasoning* models the robustness evidently breaks.
- Liu et al. (2025a), already cited — https://arxiv.org/abs/2504.04823 . Please discuss their §4.2 calibration-domain ablation (GPTQ WikiText2 → NuminaMath: +9.8 points on R1-1.5B) and correct the characterization in §1, line 49 ("find no longer outputs"). Their §4.1 reports longer outputs under W3G128 and W4A4KV4, especially for small models.
- Zhang et al. (2025), "When Reasoning Meets Compression: Understanding the Effects of LLMs Compression on Large Reasoning Models" (ICLR 2026 poster) — https://arxiv.org/abs/2504.02010 . Longer responses of compressed reasoning models signal incorrectness and involve more backtracking. This is close to the paper's §5.5 reflection-segment finding.
- Dutta et al. (2024), "Accuracy is Not All You Need", NeurIPS 2024 — https://arxiv.org/abs/2407.09141 . Proposes KL divergence and flips over accuracy and perplexity for compressed models. This is the natural precedent for the KL-on-own-traces diagnostic.
- Jaiswal et al. (2024), "Compressing LLMs: The Truth is Rarely Pure and Never Simple", ICLR 2024 — https://arxiv.org/abs/2310.01382 . Perplexity fails to capture capability loss of compressed LLMs. This is a precedent for "perplexity misses it".
- Self-generated calibration for pruning reasoning models: "Think Before You Prune: Selective Self-Generated Calibration for Pruning Large Reasoning Models" — https://arxiv.org/abs/2511.18864 . Related evidence that self-generated reasoning calibration matters for LRMs. I have only seen the title and abstract-level description, so please verify relevance.

**Specific comments:**
- **Abstract / §1.** State both baselines explicitly: "+0.69 log vs. self-calibration (≈ ×2); ≈ +70% vs. BF16". As written, "roughly doubles the length of solved problems" reads as relative to BF16.
- **Abstract.** "confirms that length rises with the share of WikiText" contradicts §5.2 ("the response is not graded"). Rephrase as "even 25% self traces suffices to prevent inflation; only fully generic calibration inflates".
- **§3.1, lines 221–226 vs. §5.4.** §3.1 says two exploratory replicate calibrations with seed 1 were run, but §5.4 reports five draws. Appendix A explains that draws 2–4 were added after unblinding. However, Table 5 lists only draw 1, so draws 2–4 have no table entry. Please add them.
- **§3.5, lines 384–386.** The "Answer-level risk" sentence is broken ("Following Lee et al. (2026), for each model (Appendix F); the hypotheses ..."). Also, Lee et al. (2026) is a block-diffusion serving paper, which is an unusual source for a Clopper–Pearson risk certificate. Consider citing the statistical method directly.
- **§5.4, line 513.** "(Figure 2)" for the calibration draws is a loose reference, since Figure 2 is the KL/PPL scatter. Point to the table that holds the draw numbers.
- **§5.5.** The KL test is described as "fixed before it was run", but the section is labelled post hoc. Clarify that it was specified after the first study was unblinded. Also report a within-source analysis or a mixed model that accounts for the non-independence of draws.
- **§5.5.** Place the RTN and second-study configurations on Figure 2. If KL tracks length across quantizers (RTN, W4, CL), that is a much stronger result than the between-calibration split.
- **§6, "The earlier reports".** Make clear that the Lian–Shin discrepancy, which motivated Deviation 1, remains open. Possible explanations worth listing: benchmark mix, CTIR averaged over benchmarks, sampling vs. greedy on AIME (where you do find D > 0), and calibration window construction.
- **§3.2.** The TOST verdict returns "no inflation" only about 56% of the time under a true null (Limitations). Every W3-self cell on MATH-500 under the main settings is therefore "inconclusive". Say plainly in the abstract that the paper does not establish that self-trace calibration avoids inflation; it establishes only that WikiText calibration causes much more of it.
- **Figure 1 caption.** Explain why the grid values (common six-cell set) differ from §5.3 and Table 5 (pairwise sets).
- **Figure 4 checklist.** "Calibrate on the model's own reasoning traces" should carry the R1-8B caveat inline, not only at the bottom.
- **Serving motivation (§1).** Without real low-bit kernels, the paper cannot claim that inflation "gives back part of the saving". Either add a rough tokens × per-token latency estimate with a real W3 kernel, or soften the claim.
- **Typos and minor:**
  - Abstract: "+0.69 on the log scale" and "Spearman ρ = +0.69" are adjacent; consider reporting C as ×2.0 to avoid confusion.
  - Line 62: "These reports vary several factors at once" — fine, but Table 1 should add a "benchmark" column, since the reports also differ in benchmark.
  - Table 3: "T3 Lseg (min)" — explain "(min)" in the caption (presumably the minimum over cells, for intersection–union).
  - Table 5 caption: "Qwen3-4B-T and -H" — define on first use in the body as well.
  - Appendix E/F headings are split across columns in the PDF ("Preregistration, Deviation and Decision / Log").

## 5. Questions for the authors

1. At matched damage (for example, W3-self and a lightly damaged W3-wiki variant, or configurations with similar KL or accuracy loss), does WikiText calibration still inflate length? Equivalently, does calibration source predict length *after* conditioning on KL or accuracy loss?
2. How do you reconcile your results with Liu et al. (2025a), who already report both a GPTQ calibration-domain effect for reasoning models and longer outputs under W3G128? What does your paper establish that theirs does not?
3. The motivating Lian vs. Shin discrepancy is not explained by decoding. What is your best current hypothesis, and could any of your existing cells test it (for example the benchmark mix, AIME25 greedy)?
4. For T2, what is the slope estimated on the three new cells only (f = ¼, ½, ¾)? Would you accept rewording the claim as a threshold effect?
5. Why does R1-8B inflate under self-trace calibration while Qwen3-4B-Thinking does not? Does the R1-8B prompt template (reasoning tag not forced, Appendix C) or its 32k truncation rate play a role?
6. Are the decoding conclusions robust to using batch-invariant kernels? Since greedy2 disagrees with greedy after about 170 tokens, is "greedy" in this study meaningfully different from low-temperature sampling?
7. Do the conclusions transfer to a quantizer whose calibration sensitivity is reported to be lower (for example AWQ or a rotation-based method)?

## 6. Scores

- **Soundness: 3.5 / 5.** The confirmatory analysis is executed carefully and transparently. The causal reading ("drives") and the "not decoding" and "perplexity misses it" claims go beyond what the design supports (weaknesses 2, 3 and 6). The second study's independence is overstated (weakness 5).
- **Excitement: 2.5 / 5.** The direction of the main effect is predictable from Liu et al. (2025a), Williams & Aletras (2024) and the self-calibration literature. The new value is in measurement hygiene and the decomposition, which are useful but incremental. The motivating disagreement remains partly open.
- **Overall Assessment: 3.0 / 5 (Findings).**
- **Reviewer Confidence: 4 / 5.** I know the quantization and calibration literature well. I did not re-run the released code.
- **Reproducibility: 4 / 5.** Code, preregistration and per-sample outputs are released and seeds are documented. The deductions are for calibration draws 2–4, whose per-cell numbers are not tabulated, and for the custom GPTQ implementation and the non-deterministic greedy runs.
- **Venue recommendation: Findings.** This is a rigorous, well-documented and practically useful diagnostic study of one checkpoint. Its headline finding is largely anticipated by prior calibration-data work, and its stronger title claims (causal "drives", "not decoding", "perplexity misses it") rest on absence of evidence or post hoc, near-circular comparisons. Main would need a damage-matched analysis, a second quantizer, and a positioning that engages directly with Liu et al. (2025a) and Williams & Aletras (2024, 2025).

## 7. Title assessment

Current title: *"Calibration Data, Not Decoding, Drives Token Inflation in 3-Bit Reasoning Models, and Perplexity Misses It"*

**Verdict: modify.**

The title has three problems:
- **"Not Decoding"** asserts a null that the paper itself says it cannot establish. D is not rejected, with an MDE of about 23%. The interaction is a claimed (weak) decoding-related effect, and AIME shows D > 0 on all samples. The paper's own conclusion says "no decoding effect is *detected*".
- **"3-Bit Reasoning Models"** generalizes from one confirmatory checkpoint, one quantizer and one benchmark. The second study adds one more model with a smaller effect, and one exploratory model (R1-8B) contradicts the prescription.
- **"Perplexity Misses It"** is a post hoc, largely between-group observation that follows almost mechanically from measuring perplexity on the calibration text of one arm. It should not be a headline claim.

The confirmatory core, that calibration source has a large effect on solved-problem length for 3-bit GPTQ, decoding does not detectably, and this holds on one checkpoint plus a second model, is what the title should carry. A question-form title or a "case study" framing would also signal the diagnostic, reconciliation nature of the paper, which suits it better than a general law.

**Alternatives:**
1. *"Calibration Data, Not Detectably Decoding, Decides Token Inflation in 3-Bit GPTQ: A Preregistered Study of a Reasoning Model"*
2. *"Why Do 3-Bit Reasoning Models Think Longer? A Preregistered 2×2 Study of Calibration Data and Decoding"*

## 8. Comparison to the three reference ACL papers

- **Clarity of the central thesis.** Buder-Gröndahl (ACL 2024 short) and Bird (ACL 2024 long) each state one thesis in the abstract and organise every section around it, with few symbols and terms the reader must keep track of. This submission carries about 15 technical labels (L, CTIR, P\*, D/C/I, T1–T3, C′, Lseg, TOST, common6/pairwise, three deviations) and splits its message across confirmatory, exploratory and post hoc layers. The rigor is higher than in the references, but the reader's cognitive load is much higher too. A single "headline" paragraph and a notation table would help.
- **Honesty about scope and limitations — better.** The Limitations section here is more specific and quantitative (MDEs, TOST power, non-independence from a prior report) than in any of the three references. The preregistration and deviation log is a level of transparency the references do not attempt, and that ARR reviewers increasingly reward.
- **Positioning in the literature — worse.** Mohammad (ACL 2022) positions Ethics Sheets explicitly against datasheets and model cards and explains what is new relative to them. This submission's Related Work lists works by category but never states what Liu et al. (2025a), Williams & Aletras (2024) or the self-calibration work already established, so the novelty is left for the reader to infer, and a skeptical reader will infer less.
- **Use of figures — mixed.** Figure 1 (design plus result grid) and Figure 4 (checklist) are strong, comparable to Bird's Figure 1 in conveying the paper's point at a glance. But the inconsistent numbers between Figure 1 and the text, and the dense appendix tables (Tables 5 and 9–11), read more like a lab report than the curated evidence in the reference papers.
