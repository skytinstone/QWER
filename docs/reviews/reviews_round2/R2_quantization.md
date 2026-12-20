# ARR Review — R2 (focus: LLM post-training quantization)

Submission: "Calibration Data, Not Decoding, Drives Token Inflation in 3-Bit Reasoning Models, and Perplexity Misses It"

## 1. Paper summary

The paper asks why published reports on 3-bit GPTQ versions of Qwen3-4B disagree about "token inflation", meaning longer reasoning outputs after quantization (Table 1). On one checkpoint (Qwen3-4B-Thinking-2507) and MATH-500, it runs a preregistered 2×2 design that crosses the calibration data (the model's own BF16 reasoning traces vs. WikiText-2) with the decoding rule (greedy vs. recommended sampling). The length metric is a log length ratio restricted to problems that both models solve (Eq. 1). An all-sample, CTIR-style ratio is a second test family, and a noise floor, Holm correction and a written decision rule complete the protocol (§3.2–3.3). WikiText calibration lengthens solved problems by about 2× relative to self-trace calibration (C = +0.69). No decoding effect is detected, and greedy decoding adds a small interaction on the all-sample scale, driven by loops. A second preregistered study (Deviation 3) repeats the calibration effect on R1-Distill-Qwen-7B (+0.22) and tests calibration sets that mix the two sources. Post hoc analyses report that inflated models write more, shorter reflection segments, and that KL to BF16 on the model's own traces tracks inflation while WikiText perplexity ranks the models in reverse.

## 2. Summary of strengths

1. **Unusually disciplined protocol for this subfield.** The paper has a preregistration and every deviation is logged with its timing (§3.6, App. A). Confirmatory, exploratory and post hoc analyses are separated explicitly. It reports the noise floor from repeated BF16 runs (Table 6) and the minimum detectable effects (Limitations), and it does not read a non-rejection of D as a null (§5.1). Quantization-for-reasoning papers rarely include these.
2. **The length metric reduces the confound with accuracy.** Measuring length on problems solved by both models (P\*), next to the all-sample ratio, truncation, Kaplan–Meier medians and loop rate (§3.2, §3.4, Figs. 7–8), removes the most common artefact in this literature: a failing model running into the budget. The R1-1.5B case (§5.4: +7% on solved problems vs. +41% on all samples) and the "Longer reasoning or failure?" paragraph (§6) show well why both scales are needed.
3. **The main calibration effect is large and robust within its scope.** C = +0.69 [0.61, 0.77] on 347 problems is far above the noise floor (Table 4, Table 6). Across five calibration draws the two ranges do not overlap (self −8% to +12%, wiki +56% to +87%; §5.4). The effect recurs on the hybrid Qwen3-4B, on R1-7B (AIME exploratory, and MATH in the second confirmatory study), and the R1-7B MATH test was fixed before its outputs existed.
4. **The quantization setup is clean and well documented.** Settings: asymmetric, group size 128, damping 0.01, all decoder linears quantized, embeddings and head in BF16. Fake quantization keeps kernels identical across cells. Cholesky fallbacks are logged (§3.1). Prompts are checked against the tokenizer chat template (App. C), and calibration problems are checked for overlap with the evaluation sets (App. B). Per-sample outputs and code are released.
5. **The paper is transparent about what it cannot explain.** It states that the +48.7% of Lian et al. is not reproduced in the closest setting (§6) and that self-trace calibration inflated R1-8B by 45% (§5.4, Fig. 4). It also states that the KL–length correlation reflects the split between calibration sources rather than variation within one source (§5.5).
6. **Practically useful outcome.** The checklist (Fig. 4) and the finding that roughly 25% self traces in a mixed calibration set suffice (Table 3) are actionable for people who serve quantized reasoning models.

## 3. Summary of weaknesses (most serious first)

1. **Novelty relative to known calibration-data sensitivity is understated, and key prior work is missing.**
   - It is well established that GPTQ-style, Hessian-based PTQ is sensitive to the calibration domain. Using in-domain or self-generated calibration data recovers downstream performance, and WikiText/C4 calibration overfits to the calibration domain.
   - The related-work section (§2, "Calibration data for reasoning") cites only 2026 reasoning-specific work. It does not engage with prior work such as:
     - Williams & Aletras (ACL 2024) on the impact of calibration data in PTQ and pruning;
     - self-calibration with model-generated text (Williams et al., 2025);
     - studies of calibration data for pruning (e.g., Ji et al., "Beware of calibration data…");
     - work arguing that perplexity/accuracy hide behavioural divergence and that KL/"flips" are better proxies (Dutta et al., 2024, "Accuracy is not all you need").
   - Given this literature, "self-trace calibration beats WikiText at 3 bits" is expected. The new part is narrower: the damage shows up as **length** on solved problems, and **decoding** contributes little. The paper should state this explicitly.
   - Fixable before camera-ready (related work and framing).
2. **"Perplexity misses it" is close to tautological, and KL is not shown to beat simpler proxies.**
   - Models calibrated on WikiText are, by construction, the ones that best preserve WikiText perplexity, so the reversed ranking in Fig. 2 (right) is expected. Self-calibrated models are fit to BF16 reasoning traces, and the KL is measured on BF16 reasoning traces, so the left panel also reflects in-distribution vs. out-of-distribution calibration. The authors concede this ("reflects the split between calibration sources", §5.5).
   - Within a calibration source neither metric orders the models. So the post hoc evidence does not show that KL is a useful diagnostic beyond "which data did you calibrate on".
   - A trivially available proxy does as well as KL. Using the paper's own Table 5 (MATH, sampling cells, including the second-study cells), I compute Spearman ρ between length change and accuracy loss of about +0.68 to +0.71. That is comparable to the KL ρ = +0.69 (n = 12) and better than ρ = +0.56 (n = 20).
   - The title elevates this post hoc and partly circular result to a headline. Fixable: demote it in the title and abstract, and add accuracy-drop and in-domain (math) perplexity baselines to Fig. 2.
3. **"Calibration drives inflation" vs. "calibration drives damage, and damage drives inflation".**
   - Every strongly inflated configuration is also badly degraded:
     - W3-wiki: −19 to −21 accuracy points;
     - Qwen3-4B-H W3-wiki: −27;
     - RTN: −42;
     - R1-8B W3-self: −9 to −10.
   - The RTN result (+136%, Table 3) uses no calibration data at all. It shows that inflation follows quantization error on the reasoning distribution in general, not WikiText specifically. The paper reports RTN as "descriptive only" and draws no interpretation from it. Read together with RTN, the data support "reasoning-distribution fidelity of the quantized model determines length; calibration data is one lever on that fidelity", which is weaker than the causal phrasing of the title.
   - Conditioning on P\* does not fully remove this. With a 20–40 point accuracy loss, P\* is a strongly selected easy subset, and the selection bias the authors themselves describe (§3.2) makes L conservative but also harder to interpret.
   - Partly fixable: reframe, and add an analysis that matches or controls for accuracy loss, e.g., length on the subset of problems where the quantized model's per-token KL is low vs. high. Otherwise it is a matter of claims.
4. **The dose–response claim is not supported as phrased in the abstract.**
   - The abstract says the second study "confirms that length rises with the share of WikiText". Table 3 shows +4%, +4% and −7% at 25%, 50% and 75% WikiText, then +70% at 100% (and −8% at 0%).
   - The positive least-squares slope (T2) is driven entirely by the f = 1 endpoint, and the 75% cell is significantly shorter than BF16. This is a threshold or "any in-domain data suffices" pattern, not a graded response. §5.2 says so ("not graded"), but the abstract and contribution list do not.
   - A linear slope was the wrong confirmatory test for this question. A test of f = 1 vs. f = 0.75 (or a monotone trend test) would have matched the hypothesis.
   - Mechanistic note: the GPTQ Hessian is a sum of XᵀX over calibration tokens, so a minority of in-domain windows can dominate the directions that matter. The authors should also report the share of Hessian **mass** (trace or energy) contributed by each source, not just the window share. Long-reasoning activations and WikiText activations may differ in norm.
   - Fixable (wording; optional extra analysis).
5. **The title and abstract say "Not Decoding", but the evidence is "no detected decoding effect at MDE ≈ 0.21".**
   - On the all-sample scale the paper *claims* an interaction: greedy decoding enlarges the WikiText penalty through loops (31% loop rate).
   - On AIME, D = +0.10 [+0.04, +0.17] on all samples (§6), and the original H2 holds on Qwen3-4B-T AIME (+0.165, Table 8).
   - A non-rejection with power only for ~23% effects cannot support "Not Decoding" in a title. The body text is careful; the title is not. Fixable.
6. **Scope of the confirmatory claim is narrow.**
   - The study covers one checkpoint, one quantizer (GPTQ g128 asymmetric), one bit width for the confirmatory test, and one benchmark with one sample per problem. The second study adds one model (R1-7B) with a single contrast.
   - No AWQ, no activation-ordered GPTQ variant (act-order/desc_act is not specified), no other group size and no rotation-based method (QuaRot/SpinQuant) is tested. These differ substantially in calibration sensitivity. AWQ, in particular, is reported to be less calibration-sensitive than GPTQ, so the central claim may be GPTQ-specific.
   - The title says "3-Bit Reasoning Models" in general. Partly fixable: scope the title and claims. Adding an AWQ 2×2 on the same checkpoint would be the single most valuable experiment, and is feasible given ~92 GPU-hours total.
7. **Calibration-draw variance is not in the confirmatory intervals.**
   - Self-trace calibration ranges −8% to +12% across draws, and draw 1 receives the verdict "inflation" (+12.5%, Table 5). The confirmatory C uses a single draw.
   - C is far larger than the between-draw spread, so the main claim survives. But the recommendation "self traces prevent inflation" (Fig. 4, Conclusion) is draw-dependent, and so is the "weak" interaction I. R1-7B W3-numina (self traces on a different problem pool) also inflates (+15.5%).
   - Partly fixable: report C over all five draws as a random-effects or draw-level bootstrap.
8. **The resolution of the motivating disagreement is incomplete.**
   - The introduction promises to "resolve the disagreement" (Table 1). The case that most motivated the decoding contrast, Lian et al. +48.7% with self traces and greedy decoding, is not explained: the closest cell gives −9.4%.
   - So the paper explains RATIO-style results (WikiText) but not the one with matching calibration. Candidate explanations (GPTQ implementation details such as act-order, static groups, true-sequential, damping defaults; window construction; chat-template tokens in the windows) are not explored.
   - Fixable as discussion; ideally one cell with a standard library (AutoGPTQ/GPTQModel/llm-compressor defaults) would show whether implementation explains the gap.
9. **Presentation density.**
   - The abstract is long and number-heavy (about a dozen numerical results), and the reader must track many cell names (W3-self, W3-wiki, W3-CL, W3-numina, draw k, samp2, greedy2, Qwen3-4B-T/-H, R1-1.5B/7B/8B).
   - Table 3 combines two tables with different column semantics. Key results for the claims sit in appendix tables (Table 4, 5, 6).
   - Fixable.

## 4. Comments, suggestions and typos

- **§3.1 Quantization:**
  - State whether act-order (desc_act), static groups and true-sequential quantization are used.
  - State whether damping is relative to the mean Hessian diagonal (GPTQ convention).
  - Say how windows are cut from long traces: random offsets? Do they include the chat template, `<think>` tokens and the problem text?
  - The template and special-token distribution is a plausible confound between "self" and "WikiText" that is separate from "reasoning content". A control with human-written math solutions (e.g., NuminaMath reference solutions, no `<think>`) would disentangle *domain* from *self-generated*.
- **§3.1 Calibration:** 128 × 2048 tokens is the GPTQ default. Since mixing shows that a small in-domain share suffices, a sensitivity check on the number of windows (e.g., 32 vs. 128 vs. 512) would help practitioners.
- **§5.2 / Table 3 (RTN):**
  - RTN is reported "descriptively" with only a perplexity remark. Please interpret it: it is the cleanest "no calibration" anchor, and it bears directly on weakness 3.
  - Report RTN's KL on own traces as well, so it can be placed in Fig. 2.
- **Fig. 2:**
  - Add (a) MATH accuracy drop and (b) in-domain perplexity (e.g., on held-out BF16 reasoning traces, or on a math corpus) as comparators. Without them, "KL tracks, perplexity misses" compares an in-domain metric to an out-of-domain one.
  - The caption says second-study configurations are excluded. Please show them as hollow markers.
- **§5.5 "Reflection segments":** the segmenter is a hand-crafted lexical marker list, and R1-8B is excluded because it uses none of the markers. Please report robustness to the marker list (e.g., leave-one-marker-out).
- **§6 "The earlier reports":** compare +170% all-sample (Qwen3-4B-H W3-wiki) with RATIO's +132% on a like-for-like metric, or state clearly that the metrics differ.
- **Table 2 / Table 4:** p = 0.0002 is the bootstrap floor (1/(B+1) ×2). Report it as "< 0.001" or "at the resolution floor" to avoid false precision.
- **Abstract, l. 29–31:** "confirms that length rises with the share of WikiText" should be reworded (see weakness 4).
- **Abstract, l. 35–39:** label the Spearman ρ as post hoc *and* computed across two calibration sources; ρ = +0.69 over n = 12 configurations that cluster in two groups is mostly a two-group contrast.
- **§1 contributions:** "Exploratory extensions" are listed as a contribution. Consider merging them into findings, so that contributions are claims rather than activities.
- **Fig. 4 checklist:** "Calibrate on the model's own reasoning traces" sits beside "inflated R1-8B by 45%". Please qualify the recommendation, or explain R1-8B (template does not open `<think>`; is the self-trace calibration of R1-8B in-format?).
- **§3.6 / App. A:** the note that the run monitor "may have shown running accuracy" of two BF16 AIME cells is commendably honest. Say explicitly that MATH-500 (the new primary benchmark) was never observed before Deviation 1.
- **Self-citation and anonymity:** Shin (2026) supplies the calibration windows and CL weights, and the "Overlap with the earlier report" paragraph discusses it in detail. This is acceptable third-person self-citation if it is the authors' own work, but the incremental contribution over Shin (2026) should be stated crisply in §1.
- **References:** many cited works are 2026 preprints. Wherever a peer-reviewed version exists, cite it.
- Minor: "W3-CL" is first introduced as "KL-weighted GPTQ variant". The name "CL" is not expanded.

## 5. Questions for the authors

1. Which GPTQ options were used (act-order, static groups, true-sequential, damping convention)? Did you try any standard library implementation to check whether implementation differences explain the gap to Lian et al. (−9.4% vs. +48.7%)?
2. Does the calibration effect hold under AWQ (or any non-Hessian method) on the same checkpoint? If not, is the finding specific to GPTQ's Hessian-weighted error compensation?
3. What is the Spearman correlation between L and the MATH accuracy drop across the same 12/20 configurations? Does KL add anything beyond accuracy drop, or beyond the binary indicator "calibrated in-domain"?
4. How do you interpret RTN's +136%? Does it not indicate that inflation follows overall reasoning-distribution damage rather than WikiText calibration per se?
5. In the mixed-calibration cells, what fraction of the Hessian trace comes from self-trace vs. WikiText windows? Is the 75% WikiText cell (−7%, significantly shorter than BF16) reproducible across draws?
6. Do the self-trace calibration windows include chat-template and `<think>` tokens? Have you tried human-written math text without reasoning format as a calibration source?
7. Can you report C with calibration-draw uncertainty included (five draws are available for both sources)?
8. Why does R1-8B inflate under self-trace calibration? Are its self traces in the same format as at evaluation, given that its template does not open the reasoning tag?

## 6. Scores

- **Soundness: 3.5 / 5.** The confirmatory machinery is excellent. The deductions are for interpretive overreach: "Not Decoding", "Perplexity Misses It", the dose–response wording, and calibration damage vs. inflation.
- **Excitement: 2.5 / 5.** The result is useful and carefully established, but largely expected from the known calibration-domain sensitivity of GPTQ. The scope is one checkpoint and one quantizer for the confirmatory claim.
- **Overall Assessment: 3 / 5 (Findings).**
- **Reviewer Confidence: 4 / 5.**
- **Reproducibility: 5 / 5.** Code, preregistration, decision log and per-sample outputs are released, and settings are fully specified apart from a few GPTQ flags.
- **Venue recommendation: Findings.** The paper is a methodologically exemplary, narrowly scoped diagnostic study with a practically useful message. For Main, its novelty over the established calibration-data literature (not cited) is too thin, its headline claims overreach the confirmatory evidence, and it covers one GPTQ configuration.

## 7. Title assessment

Verdict: **modify.**

- "Not Decoding" states a null claim. The paper itself declines to make it: D is "not detected" with MDE ≈ 0.21, an interaction with decoding is claimed on the all-sample scale, and AIME shows a decoding effect.
- "Perplexity Misses It" is a post hoc, descriptive finding, and partly tautological (WikiText-calibrated models preserve WikiText perplexity). It should not share billing with the confirmatory result.
- "3-Bit Reasoning Models" over-generalises from one confirmatory checkpoint, a second study on R1-7B, and one quantizer (GPTQ). "Drives" is defensible for the C contrast on the tested checkpoint.

Alternatives:

1. "Calibration Data, Not Decoding Rule, Explains Token Inflation in 3-Bit GPTQ Reasoning Models: A Preregistered Study"
2. "Generic Calibration Text Inflates Reasoning Length in 3-Bit GPTQ Models: A Preregistered 2×2 Study of Calibration and Decoding"

If "Not Decoding" is kept, alternative 1 at least narrows it to the decoding *rule* and the method. My preference is alternative 2, which names only the confirmatory finding.

## 8. Comparison to the three reference ACL papers

- **Better:** The submission is far more rigorous in inferential hygiene than all three references. The preregistration, noise floor, power analysis and labelled exploratory/post hoc analyses exceed the evidential standard of the Buder-Gröndahl short paper (a single-model probing comparison) and of the two position papers.
- **Worse:** The three accepted papers each carry **one** clearly stated thesis that is easy to remember: perturbed-masking parses diverge from UD; contact languages, not oral vernaculars, are the right target; ethics sheets for tasks. The submission carries five findings, three study tiers and over 20 cell names. Its main message is diluted by density, and its abstract reads as a results log rather than an argument.
- **Worse:** The references position themselves against a well-cited body of prior work before stating what is new (e.g., Buder-Gröndahl against Wu et al. and Niu et al.). The submission positions itself only against very recent 2026 preprints. It omits the established ACL/NAACL calibration-data literature, which a reviewer from the quantization community will notice first.
- **Comparable or better:** The Limitations section is candid and specific, matching the best practice of the reference papers. Fig. 1 and Fig. 4 do the "one picture, one takeaway" job that Bird's Fig. 1 does.
