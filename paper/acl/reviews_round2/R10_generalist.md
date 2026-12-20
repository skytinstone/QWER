# ARR Review — R10 (generalist NLP reviewer + ARR policy compliance)

Submission: "Calibration Data, Not Decoding, Drives Token Inflation in 3-Bit Reasoning Models, and Perplexity Misses It" (anonymous, 8 pages + Limitations/Ethics + references + appendix, 19 pp. total)

---

## 1. Paper summary

Published reports on 3-bit GPTQ quantization of Qwen3-4B reasoning models disagree about whether quantization makes models "think longer". They range from no change to more than double the length (Table 1), and they differ in both decoding rule and calibration data. The paper runs a preregistered 2×2 study on one checkpoint (Qwen3-4B-Thinking-2507, MATH-500). It crosses greedy decoding with recommended sampling, and self-generated reasoning traces with WikiText-2 as GPTQ calibration data. Length is measured as a log ratio over problems solved by both BF16 and W3 (L, Eq. 1). A second family uses an all-sample (CTIR-style) scale, and a decision rule combining Holm correction, a noise floor and set robustness was fixed before any outputs were produced. Results:
- The calibration effect is large: C = +0.69 on the log scale, about 2× self-trace length. No decoding effect is detected.
- An interaction appears only on the all-sample scale and is driven by loops and truncation.
- A second confirmatory study (Deviation 3) reproduces the calibration effect on R1-Distill-Qwen-7B (+0.22) and tests a WikiText-share "dose–response".
- Post hoc analyses report three things. KL divergence from BF16 on the model's own traces correlates with inflation, while WikiText perplexity ranks the models in reverse. Inflated models produce more, shorter "reflection segments". A practitioner checklist is given (Fig. 4).

## 2. Summary of strengths

1. **A clear, useful question with a clean factorial design.** The introduction (§1, Table 1) shows that the published disagreement mixes at least two factors. The 2×2 design on a single checkpoint (Fig. 1, §3.3) separates them. This kind of "untangle the literature" analysis is valuable to ACL, and it is rare in the quantization literature.
2. **Unusually strong methodological hygiene for an NLP empirical paper.**
   - Preregistered contrasts and a decision rule written in advance (§3.3).
   - A transparent deviation log with reasons and timing (§3.6, App. A).
   - An explicit noise floor from repeated BF16 runs, including a batch-size–dependent greedy repeat (§3.1, Table 6).
   - TOST for "no inflation" rather than reading non-significance as absence (§3.2).
   - Repeated, explicit refusal to read non-rejected D or I as null (§5.1, Limitations).
   - A power analysis with minimum detectable effects (Limitations).

   This is better statistical practice than most accepted quantization or analysis papers.
3. **A length metric that is deliberately separated from accuracy (Eq. 1),** reported alongside an all-sample ratio, truncation, loops and Kaplan–Meier medians (§3.4, Figs. 7–8). The R1-1.5B case (§5.4, §6 "Longer reasoning or failure?") convincingly shows that the two scales can tell different stories. A single CTIR number would hide this, which is a useful methodological point for the field.
4. **The calibration effect is large and robust within the tested scope.** It holds on both scales, on both set definitions (Table 4), across five calibration draws with non-overlapping ranges (§5.4), on the hybrid Qwen3-4B, and on R1-7B (Table 3, Table 5). The per-cell intervals are tight.
5. **Honest reporting of what does not fit.**
   - Lian et al.'s +48.7% is explicitly *not* explained (§6).
   - Self-trace calibration inflates R1-8B by 45% (§5.4).
   - W3-self's sign flips across calibration draws.
   - The KL correlation is acknowledged to reflect the split between calibration sources rather than variation within a source (§5.5).
6. **Strong reproducibility package and artifact detail:** exact software versions, prompt handling (App. C), overlap check (App. B), GPU-hours (92 A100-h), per-sample outputs and decision log released through an anonymized repository (§4).
7. **Practical takeaway (Fig. 4).** The checklist ties each recommendation to the strength of its evidence (confirmatory / exploratory / post hoc). It is a good model for how analysis papers can communicate to practitioners.

## 3. Summary of weaknesses (most serious first)

1. **The title and abstract claim more than the confirmatory evidence supports.** *(Fixable before camera-ready: wording only.)*
   - **"Not Decoding."** D is not rejected, and the authors correctly say this is not evidence of absence (§5.1). The planned minimum detectable effect is about 0.21 log units (≈23%), so moderate decoding effects cannot be excluded. Decoding *does* matter on the all-sample scale through I (weak claim, +9%), and on AIME the 2×2 gives D = +0.10 [+0.04, +0.17] (§6). The title states as a finding what the paper's own decision rule treats as "not detected".
   - **"Drives Token Inflation in 3-Bit Reasoning Models."** The confirmatory claim covers one checkpoint, one quantizer (GPTQ g128) and one benchmark (Limitations, "One checkpoint"). Self-trace calibration *also* produces inflation in one draw (+12.5%) and on R1-8B (+45%). So calibration data is not the general driver; WikiText-vs-self is the confirmed contrast.
   - **"Perplexity Misses It."** This is a post hoc result (§5.5) on 12 configurations, and the authors themselves say it reflects the calibration-source split. It is also partly tautological: WikiText-calibrated models naturally score best on WikiText perplexity. Putting a post hoc, near-circular finding in the title alongside the confirmatory result blurs the confirmatory/post hoc distinction that the paper otherwise works hard to keep.
   - The introduction says "We resolve the disagreement" (l. 073). However, the Lian vs. Shin disagreement, which motivated Deviation 1, remains unexplained (§6).
2. **The "dose–response" test (T2) does not test a dose–response, and the abstract misreports it.** *(Fixable: reframe; ideally add f ∈ {0.875, 0.95}.)*
   - The abstract says the second study "confirms that length rises with the share of WikiText". But the per-cell values in Table 3 are flat or non-monotone: +4%, +4%, −7% for f = ¼, ½, ¾, with −8% at f = 0 and +71% at f = 1. A least-squares slope over {0, ¼, ½, ¾, 1} is significant almost entirely because of the f = 1 endpoint. Recomputing from Table 3/5 gives a slope ≈ 0.45 with the endpoint and ≈ 0 without it.
   - The authors acknowledge in §5.2 that "the response is not graded". The data show a threshold or step effect, which is arguably the more interesting finding (even 25% self traces suffice). A linear-slope test cannot distinguish a step from a gradient, so "confirms that length rises with the share" should go.
3. **The confirmatory status of the second study is weaker than presented.** *(Fixable: disclose and qualify.)*
   - Deviation 3 was written after the first study was unblinded. T1 (C′ on R1-7B) reuses the R1-7B BF16 and W3-self cells, which already existed and had been seen as exploratory results.
   - The direction of the WikiText effect on R1-7B had also already been observed on AIME (+26%, Table 5, P1 tier). Only the W3-wiki MATH-500 cell was new.
   - The repeated wording "whose outputs did not exist when it was fixed" (abstract, §1) is true of the new cells only. It should say which inputs to T1–T3 were already known.
4. **The preregistration cannot be verified at review time.** *(Partly fixable.)* The paper's main differentiator is its confirmatory design, but commit identifiers are withheld (§3.6). Reviewers therefore cannot check that the deviations preceded the affected runs. An anonymized, time-stamped registration (e.g. an anonymized OSF/AsPredicted entry, or an anonymized git history with signed timestamps in the 4open repo) would make the confirmatory claims checkable.
5. **Limited scope and modest novelty relative to the calibration literature.** *(Not fixable for this cycle; can be framed.)*
   - It is already known that reasoning-trace calibration beats generic text for low-bit reasoning models: Wang et al., 2026; Choi et al., 2026; Ruan et al., 2026 (§2). The confirmatory finding is therefore largely expected in direction.
   - The new part is attributing the *length* effect, and its size, under a careful design, on one 4B checkpoint, one quantizer, fake quantization and one sample per problem.
   - Because no real low-bit kernel latency or cost is measured (Limitations, "Fake quantization"), the serving-cost motivation in §1 is never closed. There is no estimate of the net throughput/cost trade-off for W3-wiki vs. W3-self vs. BF16.
6. **Inflation and model damage are confounded.** *(Fixable: discussion; possibly a matched-damage analysis.)*
   - W3-wiki loses about 19–21 accuracy points on MATH-500 and about 64 on AIME. Round-to-nearest W3 loses 42 points and inflates by +136% (Table 3).
   - Together with §5.5 (KL on own traces tracks length), the simplest reading is "more damaged quantized models reconsider more". Calibration data is then one of several ways to cause damage, not a specific length mechanism.
   - The paper should state this alternative explicitly. Ideally it should show whether WikiText and self-trace models with *matched* KL or accuracy differ in length; W3-CL, W4 and the draws give some spread.
7. **The selection effect on P\* is discussed in only one direction.** *(Fixable: add an analysis.)*
   - §3.2 says conditioning on correctness can *under*-estimate inflation. With one sample per problem and a damaged model, the opposite is also possible: problems the damaged model solves only on long, self-correcting trajectories would *inflate* L.
   - A sensitivity analysis would help, for example restricting to problems BF16 solves with high confidence, or using AIME's four samples per problem.
8. **The main text does not fully stand alone.** *(Fixable: re-balance.)* Key numbers the main text interprets live only in the appendix:
   - per-cell results, truncation, loops and verdicts: Table 5, cited about 8 times in §§5.1–6;
   - noise floors used *in the decision rule*: Table 6;
   - p-values: Table 4;
   - the mechanism for I: Figs. 7–8.

   See also §4 policy item P4.
9. **Readability.** The paper is very dense and notation-heavy. It uses cells, P\*, D/C/I, C′, T1–T3, CTIR, L_seg, "strong/weak claim", "inconclusive", TOST, greedy2/samp2 and three deviations. Many definitions appear once in passing. Tables 2–3 and Fig. 2 are set in very small type and are hard to read in print (p. 6–7). A non-quantization ACL reader would struggle with §3.3 and §5.2.

## 4. Comments, suggestions and typos

**ARR policy check**

- **P1 — Anonymity (identity leak risk, medium).**
  - No author names, affiliations or acknowledgements appear, and the repo link is anonymized (4open.science). PDF metadata Author/Title fields are empty.
  - However, the paper depends heavily on a single-author preprint, Shin (2026) ("QWER…", arXiv 2612.01177). It reuses that preprint's calibration windows and W3-CL token weights: "these are the windows of Shin (2026)" (l. 213–214), and "The … self-calibration windows and the W3-CL token weights come from Shin (2026)" (l. 719–722).
  - The Limitations paragraph is titled "Overlap with the earlier report", and Deviation 1 was motivated by Shin's results.
  - Third-person self-citation is allowed. Still, this phrasing combined with access to the artifacts lets a reader infer authorship easily.
  - Recommendation: (a) if those windows and weights are publicly released, say so and cite the public location. (b) Rename "Overlap with the earlier report" to "Relation to Shin (2026)". (c) Avoid wording that implies privileged access. (d) Declare the relationship in the ARR submission form, as ARR requires for overlapping prior work.
  - Minor: the PDF CreationDate carries a KST time zone. This is low risk, but it can be stripped.
- **P2 — Overlap / prior-publication disclosure.** If Shin (2026) is closely related prior work by the same authors and its AIME 2025 cells are "not independent of" this paper (l. 725–726), the submission form should describe the overlap and the differences. That preprint must not be under review elsewhere with substantially the same content.
- **P3 — Limitations section.** Present, substantive and after the conclusion (p. 9). **Compliant.** It does not count toward the 8 pages, which is correct.
- **P4 — Main text vs appendix balance.** The main text ends at the end of p. 8 (within the limit). However, reviewers are not obliged to read the appendix, and the decision rule (noise floor, Table 6), the per-cell evidence (Table 5) and the interaction mechanism (Figs. 7–8) are appendix-only. Move a compact version of Table 5 into the main text: the six confirmatory cells plus the key exploratory rows (Qwen3-4B-H, R1-7B, R1-8B), with the noise floor as a footer row. Space can come from shortening Fig. 1 or merging Tables 2–3.
- **P5 — Ethics statement.** Present. Brief but adequate for this topic (no human subjects; public benchmarks). It could add one sentence on the energy/compute footprint (92 A100-h is already reported in §4).
- **P6 — Disclosure of AI assistants.** Present: "coding support and editing the text" (l. 734–737). **Compliant** with the ACL policy. Make sure it is also ticked in the Responsible NLP checklist (E1).
- **P7 — Responsible NLP checklist readiness.**
  - Good: compute (C1), hyperparameters (C2), statistics with CIs and multiple-comparison correction (C3), software versions (C4).
  - Missing: **licenses / terms of use** for the artifacts used and released (B2/B3): MATH-500, AIME problems (MAA), OpenR1-Math, NuminaMath-1.5, WikiText-2, Qwen3 (Apache-2.0) and DeepSeek-R1 distills (MIT). Also missing: the license of the released outputs and code, and whether redistributing AIME problem text inside released outputs is permitted.
  - Parameter counts are implicit in model names only; state them.
- **P8 — Citation practice.**
  - Many citations are 2026 arXiv preprints, which is acceptable but worth checking for published versions.
  - The bibliography formatting is inconsistent:
    - duplicated "Preprint, arXiv:2606.02011. ArXiv:2606.02011." (Alimaskina et al.; also Bao et al., Li et al. 2025b, Ruan et al., Wang et al., Yang et al., Shin);
    - non-standard "(first version 2024)" notes;
    - an ICML proceedings "subtitle" note for Chen et al.
  - Lee et al. (2026), "Faster block-diffusion serving with distribution-free risk guarantees", is cited as the source of the answer-level risk procedure. Its relevance is not obvious from the title; add one clause explaining what is borrowed.
  - MATH-500 is correctly credited to Lightman et al.

**Specific comments**

- Abstract: "+0.69 on the log scale" (C) and "Spearman ρ = +0.69" share the same numeral, and a skimming reader will confuse them. Give C as "+100% vs. self traces" or ρ to two decimals with n.
- Abstract / §1 Findings (4): "a quarter of self traces prevents inflation" is descriptive (the paper labels it so in §5.2 and Fig. 4). Keep the "descriptively" qualifier in §1 as well; at l. 122–124 it is missing.
- Abstract: "Over five calibration draws" — draws 2–4 were added after unblinding (App. A). Label them as exploratory or post hoc in the abstract, as is done elsewhere.
- §3.1: the methods describe seed 0 and seed 1 replicates only; draws 2–4 are introduced only in App. A and §5.4. Mention them in §3.5 with their status.
- §3.2: discuss the opposite-direction selection effect (Weakness 7).
- §3.5, "Answer-level risk": the sentence "Following Lee et al. (2026), for each model (Appendix F); the hypotheses …" is missing a verb. It reads like a merge accident.
- §5.1: "+100% [+85, +116]" is the W3-wiki vs. W3-self ratio, while elsewhere "+70%" is W3-wiki vs. BF16. State the reference explicitly every time, including in the Conclusion ("roughly doubles … relative to self traces").
- §5.2 / Table 3: explain "(min)" in "T3 L_seg (min)". Presumably it is the intersection–union minimum over cells, but it is undefined in the caption.
- §5.3: "loops from 0.4% to 31.2%" under greedy. Table 5/Fig. 8 give 1.0% for BF16 greedy and 1.2% for W3-self greedy, so it is unclear which cell has 0.4%. Reconcile.
- §5.5: the reflection-segment split is lexical (marker list). Report how robust it is to the marker list, for example by dropping "wait". R1-8B is excluded because it has almost no markers, which suggests the measure is model-specific.
- §5.5: say that KL is computed on BF16 *samples* from 64 problems, and report whether the ranking holds with the full 500.
- §6, "The earlier reports": "Calibration data accounts for most of the disagreement in Table 1." This holds for RATIO vs. Shin, but the remaining row (Lian) is unexplained and TempQuant's calibration is unknown. "Most" is 1–2 of 3 comparisons; soften.
- Fig. 1: the "Result" grid values (−14%, −12%, +72%, +76%) are on the common six-cell set and differ from Table 5 (−9.3%, −8.2%, +69.5%, +70.9%). Add "common set, n = 347" next to the grid, not only in the Fig. 5 caption.
- Fig. 2: too small to read in print. The marker legend uses three encodings (colour, shape, fill); simplify. Also show the 12 Qwen3-4B-T points separately from the 20-point pooled set.
- Table 4: uses ASCII hyphen-minus ("[-0.082") rather than the minus sign used elsewhere.
- Table 5: very wide. Order rows by model, then benchmark, then decoding; right now the AIME Qwen3-4B-T rows are at the bottom after R1-8B.
- Table 7 caption: "P0 18, P1 22, P2 9" — say "cells".
- Limitations, "One calibration draw": "Two draws of W3-self differed by about 0.20". With five draws now available, report the range (−8% to +12.5%, ≈0.20 log) from all five.
- References: unify arXiv formatting (see P8).

## 5. Questions for the authors

1. What is the relationship between this submission and Shin (2026)? Specifically: are the calibration windows and W3-CL weights publicly available, and which results, if any, appear in both?
2. Can you provide an anonymized, time-stamped record of the original preregistration and Deviations 1–3 that reviewers can check now?
3. For T1, which R1-7B cells existed (and had been looked at) when Deviation 3 was committed? Was the R1-7B AIME W3-wiki result known at that time?
4. If T2 is refit without the f = 1 endpoint, or as a step model vs. a linear model, what do you get? Would you accept reframing T2 as a threshold result?
5. Can you match W3-wiki and W3-self configurations on divergence or accuracy (e.g. using the W4/CL/draw spread, or a lower-damage WikiText calibration such as more windows) and test whether calibration source still predicts length? Otherwise, how do you rule out "length tracks damage" as the full explanation?
6. What is the net serving effect? With real W3 kernels (e.g. Marlin-style), does W3-wiki's +70% length erase the decoding speed-up relative to BF16? A back-of-the-envelope estimate would close the motivation in §1.
7. Do you have any hypothesis for why the Lian et al. setting gives +48.7% while your closest cell gives −9.4%, for example a different GPTQ implementation (act-order, symmetric weights), a different group size or real-kernel numerics?
8. How sensitive is the reflection-segment decomposition to the marker list, and why does R1-8B inflate without producing markers?

## 6. Scores

- **Soundness: 3.5 / 5.** The confirmatory core is carefully designed and well executed. The headline wording, the dose–response framing and the partial unblinding of the second study need correction.
- **Excitement: 2.5 / 5.** The paper usefully clarifies a messy literature and is a methodological model for the area. But the main finding (generic calibration text hurts reasoning models) points in the expected direction, it rests on one checkpoint and quantizer, and it is not tied to actual serving cost.
- **Overall Assessment: 3.0 / 5 (Findings).**
- **Reviewer Confidence: 4 / 5.**
- **Reproducibility: 4 / 5.** Code, outputs and versions are released and anonymized; fake quantization and preregistration timestamps cannot yet be verified.
- **Venue recommendation: Findings.** The work is rigorous and honest and would be useful to practitioners. It is a careful narrow analysis with a largely expected confirmatory result, and the title and abstract claim more than the confirmatory scope supports. With the title fixed, T2 reframed, the damage confound addressed and Table 5 moved into the main text, it could reach borderline Main (3.5).

## 7. Title assessment

Current title: *"Calibration Data, Not Decoding, Drives Token Inflation in 3-Bit Reasoning Models, and Perplexity Misses It"*

**Verdict: MODIFY (close to replace).**

Reasons:
- **"Calibration Data … Drives."** The confirmed contrast is WikiText vs. self traces on one checkpoint, plus R1-7B. Calibration on self traces also inflates in some cases (R1-8B +45%; draw 1 +12.5%), and calibration is not shown to be *the* driver in general. "Generic calibration text" is the accurate subject.
- **"Not Decoding."** This is a non-rejection under a design powered only for |D| ≳ 0.21. The paper's own rule says it is "not detected", not "absent". Decoding also contributes to the all-sample inflation (I) and to AIME D.
- **"3-Bit Reasoning Models" (plural, general).** The confirmatory claim covers one checkpoint, one quantizer and one benchmark; the second study adds one more model. Scope words such as "a 3-bit GPTQ model" or "on Qwen3-4B-Thinking" would be accurate.
- **"Perplexity Misses It."** This is post hoc (§5.5), rests on 12 configurations, is driven by the calibration-source split, and is partly circular (WikiText perplexity favours WikiText calibration). It should not share the title with the confirmatory result.
- The title also omits the paper's actual differentiator: a preregistered factorial test that untangles conflicting reports.

Alternative titles:
1. **"Calibration Data or Decoding? A Preregistered Test of Token Inflation in a Three-Bit Reasoning Model"**
2. **"Generic Calibration Text, Not Greedy Decoding, Explains Conflicting Reports of Token Inflation in 3-Bit GPTQ Reasoning Models"** (keep "not greedy decoding" only if softened in the body to "no detectable decoding effect"; otherwise drop that clause)

## 8. Comparison to the three reference ACL papers

Reference papers: Buder-Gröndahl 2024, ACL short (parameter-free probing vs. UD); Bird 2024, ACL long (position essay); Mohammad 2022, ACL long (Ethics Sheets).

- **Better than the references: rigor and reproducibility.** None of the reference papers come near this paper's statistical apparatus: preregistration, noise floor, multiple-comparison control, TOST, power analysis and released per-sample outputs. Buder-Gröndahl's analysis is mostly qualitative or descriptive over discrepancy counts. Bird and Mohammad are argument-driven. On evidence quality the submission is clearly above the bar these papers set.
- **Worse: a single, readable thesis.** All three references open with one crisp question, keep notation minimal and build the narrative around it:
  - Buder-Gröndahl: "what does parameter-free probing really uncover?";
  - Bird: "must NLP be extractive?";
  - Mohammad: "what should an ethics sheet contain?".

  The submission front-loads design machinery (cells, families, decision rules, deviations) before the reader knows why it matters. Its introduction lists four contribution bullets and five findings that partly repeat each other (l. 078–128). A reader-first restructure (one-paragraph story → one figure → one table) would bring it closer to the clarity of the accepted papers.
- **Worse: claims matched to scope.** Buder-Gröndahl's title is a question and her claims are narrowly scoped to BERT and English UD, despite strong results. The submission's title and abstract overgeneralize from one checkpoint and mix confirmatory with post hoc claims. The accepted analysis papers calibrate their titles more conservatively than the evidence they present; this one does the reverse.
- **Comparable: self-contained main text and Limitations.** The references keep their key evidence in the main text. The submission pushes core evidence (Table 5, Table 6, Figs. 7–8) to the appendix. Its Limitations section, on the other hand, is more thorough than those of the reference papers.
