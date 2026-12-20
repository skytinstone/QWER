# ARR Review R7: writing, structure, figures and tables (covers the whole paper)

**Submission:** "Calibration Data, Not Decoding, Drives Token Inflation in 3-Bit Reasoning Models, and Perplexity Misses It" (anonymous, long paper, 8 pp. + Limitations + appendices to p. 19)

I read the PDF, rendered pages 1–9 and 14–19, and the text extraction of everything.

---

## 1. Paper summary

Published reports disagree on whether 3-bit GPTQ makes Qwen3-4B-family reasoning models write longer outputs. Those reports differ in both decoding rule and calibration data. The paper crosses these two factors (greedy vs. recommended sampling; self-generated reasoning traces vs. WikiText-2 calibration) in a preregistered 2×2 design on a single checkpoint (Qwen3-4B-Thinking-2507) and a single benchmark (MATH-500). The primary metric is a log length ratio on problems solved by both BF16 and W3; a second family of tests uses the all-sample (CTIR) scale. A Holm-corrected decision rule with noise floors decides the claims. The calibration contrast is large and claimed on both scales (C = +0.69 log). The decoding contrast is not detected. The interaction is claimed on the all-sample scale only, and it comes from loops and truncation under greedy decoding. A second preregistered study (Deviation 3) finds a smaller calibration effect on R1-7B (+0.22), a positive slope in the WikiText share and more reflection segments in inflated cells. A post hoc analysis reports that teacher-forced KL on the model's own traces tracks inflation while WikiText-2 perplexity is anti-correlated. Exploratory cells on four further models, AIME, a temperature sweep and an answer-level risk analysis are in the appendices.

## 2. Summary of strengths

1. **A well-posed question with a useful framing table.** Table 1 sets the four conflicting reports side by side on model, calibration and decoding. It is one of the clearest motivation devices I have seen in a quantization paper, and a reader understands the confound in about 30 seconds. The narrowed question at l. 73–77 follows naturally from it.
2. **Unusual methodological transparency for ACL.** The paper has a preregistered decision rule (§3.3), an explicit taxonomy of confirmatory / exploratory / post hoc analyses, a full deviation log (§3.6, App. A) and noise-floor rows (Table 6). It reports the power analysis honestly (MDE ≈ 0.21 for D, l. 654–662), names a failure to explain one prior result (l. 601–603), and releases per-sample outputs. Few accepted ACL analysis papers are this careful about what is and is not claimed.
3. **A length metric that is not confounded with accuracy, reported with the all-sample scale.** The L-on-P\* metric (Eq. 1) is motivated clearly (l. 260–272), and the selection effect it introduces is stated. Pairing it with CTIR, truncation and loops pays off concretely in the R1-1.5B example (l. 524–529) and in "Longer reasoning or failure?" (l. 608–614).
4. **Good figures for the core result.** Figure 1 combines the study design and the 2×2 result in one strip, so a skimmer gets the main finding on page 2. Figure 5 (appendix) is a clean interaction plot with the noise-floor band. Figure 7 (Kaplan–Meier) and Figure 8 (truncation/loop bars) make the interaction mechanism visible.
5. **Actionable output.** The Figure 4 checklist ties each recommendation to its evidence level (confirmatory / second study / exploratory / post hoc). This is a good model for practitioner-facing analysis papers.
6. **The Eq. 4 decomposition is simple and exactly additive.** Figure 3 turns it into an informative picture: inflated cells have more, shorter reflection segments. Figure 6 gives qualitative support with a pre-specified selection rule for examples.

## 3. Summary of weaknesses (most serious first)

1. **The title and abstract claim more than the confirmatory evidence supports.** (Fixable before camera-ready.)
   - "Not Decoding" asserts a null. The paper itself says a non-rejected D "is not evidence that the effect is absent" (l. 316–317, 456–459), and the planned MDE is ≈ 0.21 log (~23%). On the all-sample scale, greedy decoding *does* enlarge the WikiText penalty (I claimed, weak). On AIME, D = +0.10 [+0.04, +0.17] (l. 619–620).
   - "Perplexity Misses It" rests on a post hoc analysis of 12 configurations (5 + 5 calibration draws + W3-CL + W4-self). By the paper's own account (l. 562–566), the correlation reflects the split between calibration sources, not variation within a source. The comparator is also nearly tautological: WikiText-2 test perplexity will favour WikiText-calibrated models (l. 560–561). A fairer comparator would be perplexity on held-out reasoning traces or on a third domain. As written, the claim is "in-distribution perplexity misleads when the calibration set matches the perplexity set", which is much narrower than the title.
   - In the abstract, "confirms that length rises with the share of WikiText" (l. 029–031) conflicts with §5.2: "the response is not graded… with 25–75% WikiText, length stays within 8%", and 75% WikiText gives −7%. T2 is a two-endpoint effect.
   - "Whose outputs did not exist when it was fixed" (l. 026–027) is inaccurate for T2: its f = 0 and f = 1 endpoints are the already-unblinded draw-0 cells of the first study (l. 470–472).
   - "We resolve the disagreement" (l. 073) is too strong given that the +48.7% of Lian et al. "is not explained" (l. 601).
2. **The main text is not self-contained. Key evidence lives only in the appendix.** (Fixable.) §5.3–§5.4 draw almost all their numbers from Table 5 (p. 17). §5.1 relies on Table 4 and Table 6. §5.3 and §5.5 refer to Figures 6, 7 and 8, all in appendices. The paper's own best result plot (Figure 5) is also in the appendix. ACL reviewers are not obliged to read appendices. A reader of pp. 1–8 cannot verify the per-cell numbers behind Findings (1)–(5). Values for calibration draws 2–4, which carry the "five draws" claim in the abstract and §5.4, appear in **no** table. They appear only as unlabeled points in Figure 2.
3. **One story is told in too many layers, with heavy notation.** (Partly fixable.) Eight pages hold a confirmatory 2×2, a second confirmatory study, exploratory extensions over five models and two benchmarks, a temperature sweep, calibration replicates, answer-level risk, post hoc KL/perplexity, a segment decomposition and three preregistration deviations (described in §3.6, Limitations and App. A).
   - Notation and labels the reader must hold include: L, L\_c, L\_{x,d}, P\*, D, C, I, C′, T1–T3, f, L\_seg, KL\_c, CTIR (never expanded), samp/samp2/greedy2, W3-self/-wiki/-numina/-CL, W4-self, Qwen3-4B-T/-H, R1-1.5B/7B/8B, common6/pairwise, P0–P2, H0/H1/H2/H4, "strong/weak claim", "inflation/no inflation/inconclusive".
   - The ordering also breaks the thread. §5.2 (the second study) sits between §5.1 and §5.3, which both describe the *first* study's cells.
   - The Introduction restates the results three times: abstract, contributions list, and a five-item Findings paragraph.
   - For a general ACL reader, the central message ("calibrate on in-domain reasoning traces; check divergence, not WikiText PPL") is buried under process.
4. **The headline numbers are reported inconsistently.** (Fixable.) For the same calibration effect, the reader meets:
   - "roughly doubles" (abstract);
   - "about 70%" (Findings, l. 112–113);
   - +72% / +76% (Figure 1 grid);
   - +100% [+85, +116] (§5.1), which is relative to self, not to BF16;
   - +70.9% / +69.5% (§5.3, pairwise sets).

   Self-trace calibration likewise appears as −12% / −14% (Figure 1, common set), −8.2% / −9.3% (Table 5) and "−8% to +12%" (abstract). The differences come from different reference points (vs. BF16 vs. vs. self) and problem sets (common six-cell vs. pairwise). The Figure 1 caption does not say which set it uses. The abstract also has two unrelated "+0.69"s (log effect C and Spearman ρ).
5. **Internal inconsistencies about what entered the post hoc test.** (Fixable; needs clarification.) App. A (l. 1090–1091) says draws 2–4 were "kept out of the test as fixed in advance". But §5.5 reports the test on "twelve configurations" of Qwen3-4B-Thinking, which can only be reached by *including* draws 2–4 (5 self + 5 wiki + CL + W4). Either the count or the appendix is wrong. This matters because the ρ is a title-level claim.
6. **Limited scope relative to the generality of the title and the practitioner framing.** (Not fixable without new experiments. It can be fixed by scoping the claims.)
   - There is one confirmatory checkpoint, one quantizer, one benchmark, and one sample per problem.
   - The second study's replication on R1-7B is a third of the effect size.
   - An exploratory model (R1-8B) inflates by 45% *under self-trace calibration*, which directly qualifies the checklist "calibrate on own traces" message.
   - The serving-cost motivation (l. 051–058) is never measured, because weights are fake-quantized.
   - None of this is disqualifying for an analysis paper, but the title should say "a 3-bit reasoning model" or name the scope.
7. **The verdict vocabulary misleads in places.** (Fixable.) Cells that are significantly *shorter* than BF16 (e.g., W3-self −8.2% [−12.0, −4.1]) receive the verdict "inconclusive" because the TOST band is ±10%. A general reader will read "inconclusive" as "we could not tell". A separate label such as "shorter" or "deflation", or a short footnote, would help.
8. **Possible anonymity concern.** (Ask the AC; may be fine.) The Qwen3-4B-Thinking self-calibration windows and W3-CL token weights "come from Shin (2026)" (l. 213–214, 719–721), and that report's AIME result motivated the decoding contrast. If these artefacts are not public, their reuse identifies the authors. If they are public, please say so explicitly with a pointer.

## 4. Comments, suggestions and typos

### Structure and presentation suggestions
- **Restructure §5:**
  - §5.1 first study, confirmatory (with the Table 5 rows for the six confirmatory cells *in the main text*).
  - §5.2 mechanism on the first study (truncation/loops, Figures 7–8 condensed into one panel).
  - §5.3 second confirmatory study.
  - §5.4 exploratory.
  - §5.5 post hoc.
- **Move Figure 5 into the main text** in place of, or merged with, the Figure 1 result grid. It is the best single picture of the 2×2.
- **Promote a 2–3-line excerpt of Figure 6 into the main text** (a small example box), e.g. BF16 vs. W3-wiki reflection segments for one problem. The accepted analysis papers used for comparison (see §8) all put concrete examples in the body. At present the qualitative evidence is entirely in the appendix.
- **Add a compact main-text table of the six confirmatory cells** (L, CTIR, truncation Δ, loop rate, Δacc) so §5.3 does not depend on the 31-row Table 5.
- **Add a table (appendix is fine) with all five calibration draws** for W3-self and W3-wiki: L, CTIR, KL, PPL ratio.
- **Shorten the Introduction:** keep the contributions *or* the Findings paragraph, not both. Order the bullets as follows: confirmatory 2×2 → second confirmatory study → post hoc → exploratory. The "Exploratory extensions" bullet currently precedes the second confirmatory study.
- **Collapse the preregistration story** into one place. §3.6 should be a 4–5-line summary, with App. A for detail. The Limitations paragraph "Deviations from the original preregistration" largely repeats §3.6.
- **Move pure implementation detail out of §3.2–§3.3 into an appendix:** zero-based bootstrap indices (l. 275–276, 282), the |b| ≤ 10⁻¹² rule (l. 312), Holm tie ordering, and Cholesky fallback details (l. 199–207).
- **Expand "CTIR"** at first use (Table 1 / l. 072) and say in one sentence how it differs from L.
- **Use one naming scheme throughout:** "Qwen3-4B-Thinking" (text) vs. "Qwen3-4B-T" (tables) vs. "Qwen3-4B-Thinking-2507"; "Qwen3-4B-H" vs. "Qwen3-4B (hybrid)" (Fig. 2) vs. "Qwen3-4B (hyb.)" (Fig. 3); "W3-CL" (small caps) vs. "W3-cl" (Fig. 3); "Wiki" vs. "WikiText" vs. "WikiText-2"; "samp2/greedy2" (text) vs. "samp. rep./greedy rep." (Table 6); "common six-cell set / per-contrast sets" (text) vs. "common6 / pairwise" (Table 4); "calibration seed 1" vs. "draw 1" vs. "replicate"; "3-Bit" (title) vs. "three-bit" (everywhere else).
- **Define the three evidence categories in one place, early:** confirmatory; exploratory (planned before unblinding); post hoc (planned after unblinding but before running). §5.5 says "the test fixed before it was run" while the section is titled "Post hoc", which is confusing without that definition.

### Figures
- **Figure 1:**
  - State in the caption that the grid values are on the common six-cell set (n = 347) and are relative to BF16. Otherwise they contradict the −8.2% / +70.9% quoted in the text.
  - The "Result" grid has no CIs.
  - The dashed post hoc band uses ~5 pt type.
- **Figure 2:**
  - At print size, the annotations ("ρ q4b +0.69 (n=12)", "ρ all"), the legend and the point labels ("R1-7B W4", "R1-1.5B", "R1-8B") are roughly 4–5 pt and partly overlap near the origin of both panels. Increase the font size.
  - Replace "q4b" with the model name.
  - Use distinct marker shapes rather than colour alone for model family.
  - The caption's "ranks the same models in reverse" overstates ρ = −0.66; use "ranks them in roughly the opposite order".
  - The caption says second-study configurations are excluded, yet §5.2 cites RTN's perplexity. Give the number.
- **Figure 3:**
  - The y-axis labels are tiny, and the grouping by model is only marked by thin rules. Add model group headers.
  - The caption says "black, 95% interval", but the legend calls the black marker "reasoning length (sum)". Harmonise.
  - Consider printing the numeric segment-count / segment-length factors at the bar ends.
- **Figure 4** is a text box, not a figure. That is acceptable, but "five self-trace draws spanned 20 points" needs a unit (percentage points of length change).
- **Figure 5** is good; move it to the main text (see above). The legend "BF16 noise floor" band is hard to see.
- **Figure 6:** the excerpts are cut mid-word ("magic s…", "g…"). Cut at word boundaries. Mark which segments were elided.
- **Figure 7:** the median ticks are barely visible. Use a marker or a vertical dashed line.
- **Figure 8:** say whether the bar total equals the union of truncated and loop samples. The 31.2% label coincides with the loop rate in Table 5, which suggests that all truncated samples loop. State this.

### Tables
- **Tables 2 and 3:**
  - Both are set at a very small size side by side on p. 6.
  - Table 3 mixes two different table types (tests; cells vs. BF16) under one caption. Split it, or add a clear midrule header.
  - "L_seg (min)" is used before Eq. 4 is introduced (p. 7); define it in the caption.
  - The RTN row should carry the perplexity change mentioned in §5.2.
- **Table 4:**
  - Mixed minus signs: "−0.026 [-0.082, …]" uses a typographic minus outside the brackets and a hyphen inside. The same holds in Table 5 ("-8.2 [-12.0, -4.1]").
  - p-values like 0.0002 are the bootstrap floor (1/(B+1) × 2). Write "≤ 0.0002" or "< 0.001" as in Table 3, for consistency.
- **Table 5:**
  - Rows are not grouped. Qwen3-4B-T AIME rows come after R1-8B, and the T = 1.0 row sits between Qwen3-4B-H and draw 1. Group by model → benchmark → decoding, and put the six confirmatory rows first and visually separated.
  - Draws 2–4 are missing.
- **Table 7:** "all other cells are exploratory" is not quite right. The noise-floor rows enter the decision rule (§3.3(b)).
- **Table 9:** mixed number formats (1, 0.0026, 2.7e-11). Use a consistent format, e.g. "<10⁻⁶".
- **Table 10:** the font is far smaller than in the other tables.

### Typos, wording and inconsistencies (with locations)
1. l. 384–386: "Answer-level risk. Following Lee et al. (2026), for each model (Appendix F); the hypotheses of …". The sentence has no verb; something was deleted.
2. l. 410–411: "Two deviations … govern this paper", followed by "A third …" (l. 417). l. 669–670 (Limitations): "Both deviations were committed before any affected cell was run". Three deviations exist; update both places.
3. l. 512: W3-self draw 1 is "+12.4%" in the text but +12.5 in Table 5 (and +12% in the abstract).
4. App. E / Table 8 / l. 1012–1018: the hypotheses are H0, H1, H2, H4, and there is no H3. Explain or renumber.
5. Table 7 caption: "was planned but is not run" should be "was not run".
6. l. 049: "Across models the picture is the same" is ambiguous. Did the authors mean "equally inconsistent"?
7. l. 448–450: "C and I = +0.085 (p = 0.008) are rejected" is awkward; rewrite as "C and I (+0.085, p = 0.008) are rejected".
8. l. 459: "the detectable effect at the planned power" should be "the minimum detectable effect at 80% power".
9. l. 681–683 (Limitations): "Two draws of W3-self differed by about 0.20". There are now five draws; restate as a range over five draws.
10. l. 602–603: "five calibration draws span only −7% to +13% on that scale". These CTIR values for draws 2–4 cannot be checked anywhere; Table 5 shows −7.5 and +12.3 for draws 0 and 1.
11. l. 029–031 (abstract) vs. l. 485–486 (§5.2): "length rises with the share" vs. "the response is not graded". Reconcile.
12. l. 026–027: "whose outputs did not exist when it was fixed" does not hold for T2's f ∈ {0, 1} endpoints.
13. l. 585–588: "A weaker stop signal is not the general cause". This is based on one cell (Qwen3-4B-H W3-wiki). "General" is too strong.
14. l. 370 and l. 377–378: large inter-word gaps ("Besides          Qwen3-4B-Thinking:", "Qwen3-4B-Thinking;        DeepSeek-R1-Distill-"). l. 130 ("Weight-only post-training quantization.") is the same. Rephrase or add `\-` hyphenation hints.
15. Abstract (259 words) is long for ACL (≈200 words recommended). It carries eight numbers and two different "+0.69"s.
16. P\* is defined per condition (l. 254–256) but is reused for the common six-cell set in figure captions ("on P\*", Fig. 3). Use distinct symbols.
17. References:
    - The arXiv ID is printed twice in Alimaskina et al., Bao et al., Li et al. 2025b, Ruan et al., Shin 2026, Wang et al. 2026 and Yang et al. 2025.
    - The "(first version 2024)" annotations are nonstandard.
    - The Chen et al. 2025 entry contains an editorial note ("ICML proceedings subtitle: …").
    - The OpenR1-Math dataset is cited via the Open R1 GitHub repository (Hugging Face 2025b); cite the dataset card.
    - Lee et al. (2026) concerns block-diffusion serving. Briefly justify why its risk certification is the right tool here.
18. l. 099: "(Lee et al., 2026) (§3.5)" has back-to-back parentheticals; merge them.
19. Fig. 2 legend: "calibration draw ≥ 1" is the only place where draws 2–4 are visually identified.

## 5. Questions for the authors

1. Does the twelve-configuration ρ = +0.69 include calibration draws 2–4? App. A says they were kept out of the test. If they were excluded, what are n and ρ?
2. What is the Spearman ρ between length and perplexity measured on held-out *self traces*, or on a domain neither calibration set covers (e.g., C4)? Without this, "perplexity misses it" may just reflect WikiText-calibrated models scoring well on WikiText.
3. For T2, what is the slope estimated only on the three new mixtures (f = ¼, ½, ¾)? Does the positive slope survive without the already-observed endpoints?
4. Are the Shin (2026) calibration windows and W3-CL token weights publicly released? If not, how should reviewers treat the anonymity of the submission?
5. R1-8B inflates by 45% under self-trace calibration. How do you reconcile this with the checklist's first item? Is there anything in its traces, such as the absence of reflection markers or the template not opening the reasoning tag, that suggests a prompt or format artefact rather than a quantization effect?
6. Why is the confirmatory D not also tested by TOST against a pre-stated margin? That would let the paper say "no decoding effect larger than X" rather than "not detected".
7. Can you report any real low-bit-kernel latency or tokens-per-second measurement, even for one cell, to connect the length effect to the serving-cost motivation?

## 6. Scores

- **Soundness: 3.5 / 5.** The confirmatory design and statistics are strong and transparent. Several headline claims in the title and abstract (null decoding effect, perplexity, graded dose–response, "outputs did not exist") go beyond the confirmatory evidence, and there is an internal inconsistency in the post hoc n.
- **Excitement: 3 / 5.** The paper usefully reconciles conflicting reports and gives practitioners guidance. However, the finding that reasoning-trace calibration beats WikiText for reasoning models is consistent with recent work (Wang et al., Choi et al., Ruan et al.), and the confirmatory scope is one checkpoint.
- **Overall Assessment: 3 / 5 (Findings).** It would move to 3.5 if the title and abstract were scoped and the main text made self-contained.
- **Reviewer Confidence: 4 / 5.**
- **Reproducibility: 4 / 5.** Code, preregistration, decision log and per-sample outputs are released, and the settings are given in full detail. Some per-draw numbers are only available in the repository.
- **Venue recommendation: Findings.** This is a careful, honest, well-instrumented analysis with a clear practical message. Its confirmatory scope is narrow (one checkpoint, one benchmark), the replication is a third of the effect size, and the current presentation overclaims in the title and abstract while hiding most evidence in appendices. These issues keep it below Main as written. A presentation-focused revision could make it a borderline Main paper.

## 7. Title assessment

**Verdict: modify.**

The title is too long: 17 words and two clauses joined by ", and". Three of its four assertions are not fully confirmatory:

- **"Calibration Data … Drives Token Inflation"** is the one confirmatory claim (C, strong). It is fine, but the confirmatory evidence covers *one* checkpoint plus a smaller-effect replication on R1-7B. The plural "Reasoning Models" overreaches, given that R1-8B inflates under self traces.
- **"Not Decoding"** states a null that the paper itself explicitly declines to claim (l. 316–317, 456–459). The MDE is ≈ 23%, a decoding-dependent interaction *is* claimed on the all-sample scale, and AIME shows D > 0. A careful reviewer will treat this as an inconsistency between title and text.
- **"Perplexity Misses It"** is a post hoc result on 12 configurations, driven by the between-source split. It compares against WikiText-2 perplexity for WikiText-calibrated models, which is close to circular. It should not be in the title.
- **"3-Bit"** is inconsistent with "three-bit" in the body. This is minor.

A shorter title that keeps the confirmatory finding and signals the design would be more defensible and more memorable:

1. **"Calibration Data Decides Token Inflation in a 3-Bit Reasoning Model: A Preregistered 2×2 Study"**
2. **"What Makes 3-Bit Reasoning Models Think Longer? Calibration Data, Not the Decoding Rule"** The question form signals scope. If the authors keep "not the decoding rule", the abstract must say "no decoding effect larger than ~23% on solved-problem length".

## 8. Comparison with three accepted ACL papers (Buder-Gröndahl 2024 short; Bird 2024 long; Mohammad 2022 long)

- **One question, told once (Buder-Gröndahl 2024).** Like this submission, it deliberately limits itself to one model, one method and one dataset, and says so plainly in Limitations. But its 4-page body tells a single story: method → findings organised by phenomenon (§3.1–3.6) → summary. Its *concrete examples* (dependency diagrams) are in the body, while the large tables go to the appendix only after the main-text tables have carried the argument. This submission crams two confirmatory studies, exploratory, post hoc and preregistration history into 8 pages. Its only concrete example (Figure 6) and most of its per-cell evidence (Tables 4–6, Figures 5–8) are in the appendix. **Worse** on self-containment and narrative focus.
- **Accessible to a general ACL reader (Bird 2024; Mohammad 2022).** Both papers lead with a clear "why the community should care", use conceptual figures (Bird's Fig. 1 design patterns) or a template, and keep notation near zero. This submission's motivation (Table 1, serving cost) is comparably crisp. But from §3 onward it needs about 30 symbols and labels and statistics jargon (TOST, Holm, intersection–union, percentile indices), which non-quantization readers will not follow. **Worse** on readability; a notation table or a plainer §3 would close much of the gap.
- **Explicit contributions and a reusable artefact (Mohammad 2022).** Mohammad gives a numbered contribution list and a template that readers can reuse. This submission's Figure 4 checklist, with an evidence level for each item, plays the same role and is a genuine strength. Its contributions list, however, is duplicated by the Findings paragraph and the abstract. **Comparable**, with redundancy to trim.
- **Rigour and transparency.** On evidential standards (preregistration, deviation log, noise floors, power analysis, released per-sample outputs, a clear separation of confirmatory from post hoc), the submission is **clearly better** than all three references. These are position and qualitative papers that make no comparable effort. The task is to make that rigour readable rather than letting it crowd out the story.
