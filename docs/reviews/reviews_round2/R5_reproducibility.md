# ARR Review — "Calibration Data, Not Decoding, Drives Token Inflation in 3-Bit Reasoning Models, and Perplexity Misses It"

Reviewer R5. Focus: reproducibility and whether the claims match the evidence. I read the whole paper and checked the released code and data in read-only mode: per-sample `results/acl/**.jsonl`, `results/reports/*.md`, `analysis/acl_*.py`, `docs/preregistration_acl.md` and `docs/decision_log.md`. I recomputed the headline numbers with my own scripts, written independently of the authors' `stats.py`.

---

## 1. Paper summary

Published reports disagree on whether 3-bit GPTQ makes Qwen3-4B reasoning models produce longer outputs. Their estimates range from no change to more than double the length, and they differ in both decoding rule and calibration data. The paper tests these two factors against each other in a preregistered 2×2 design (greedy vs. recommended sampling × self-trace vs. WikiText-2 calibration) on one checkpoint (Qwen3-4B-Thinking-2507) and MATH-500. The primary measure is a log length ratio on problems that both the BF16 and the quantized model solve. A Holm-corrected all-sample (CTIR-scale) family sits beside it, and a decision rule that includes a noise floor decides what counts as a claim. The calibration effect is large and robust: C = +0.69 on the log scale, so WikiText calibration roughly doubles the length of solved problems. No decoding effect is detected. On the all-sample scale only, a small interaction appears (+0.085), driven by loops under greedy decoding. A second preregistered study (R1-7B, a WikiText-share sweep, and a reflection-segment test) and several post hoc analyses follow. The post hoc analyses include teacher-forced KL against WikiText perplexity and a decomposition of length into reflection segments. The paper closes with a practitioner checklist.

## 2. Summary of strengths

1. **Unusually transparent confirmatory protocol (§3.2–3.3, §3.6, App. A).** The contrasts, the bootstrap details (down to the replicate indices used for the percentiles), Holm ordering, the two-scale decision rule, the noise-floor rule and the "non-rejected ≠ absent" reading are all fixed in advance. Every deviation is listed with its reason and its timing relative to the data. This is well above the norm for ACL empirical work. In the private history I was given, the ordering checks out. All six confirmatory MATH-500 cells were generated with code that descends from the Deviation 2 implementation commit (384ef90). The five Study-2 cells were generated with code that descends from the Deviation 3 commit (b472739).
2. **Headline numbers reproduce exactly from the per-sample records (Table 2, Table 4, Fig. 1).** My own recomputation of C (L scale, common six-cell set) gives +0.6919, with a bootstrap 95% CI of [+0.6127, +0.7724] and n = 347. This matches the paper to three decimals. The CTIR-scale interaction (+0.0854), T1 (+0.2156, n = 412) and T2 (+0.4795, n = 386) also reproduce. See the table in §4.
3. **Well-motivated length measure (§3.2, §6 "Longer reasoning or failure?").** Measuring solved-problem length on P\* and reporting the all-sample ratio, truncation, loops and accuracy beside it separates "reasons longer" from "fails at the budget". The R1-1.5B example (+7% on L vs. +41% CTIR) shows why both are needed. This is a methodological contribution of its own to the quantized-reasoning literature.
4. **Honest scoping in many places.** Examples: "close setting, not replication" for Lian et al.; the Lian et al. +48.7% figure is explicitly left unexplained (§6); I is limited to one calibration draw because draw-to-draw variation (about 0.20) exceeds it (Limitations); R1-8B self-trace inflation is reported even though it cuts against the main message; the noise floor is in every table.
5. **The calibration-draw replicates (§5.4, Fig. 2) are informative.** The sign of the self-trace effect flips across five draws (−8% to +12%). This is useful for practitioners and for anyone attempting a replication, and many quantization papers would not have reported it.
6. **Artifacts.** The code, preregistration, decision log, per-sample records (token counts, correctness, loop flags, seeds, software versions, GPU) and probe outputs are released. Every table in the paper can be regenerated from `results/acl/**.jsonl`.

## 3. Summary of weaknesses (most serious first)

1. **The title and abstract claim more than the confirmatory evidence supports (fixable).**
   - *"Not Decoding."* D is not rejected, and the paper itself says this is not evidence of absence (§3.3, §5.1). The defensible statement uses the observed interval. The L-scale CI for D is [−0.08, +0.03], which on this checkpoint and benchmark rules out a positive decoding effect larger than about 3%. The paper never makes that argument; instead it repeats a planned minimum detectable effect of 0.21 (§5.1, §6, Limitations), which is far wider than the precision actually achieved (CI half-width about 0.055). In addition, on AIME the exploratory 2×2 gives D = +0.10 [+0.04, +0.17] on all samples, and Qwen3-4B-T W3-self greedy on AIME is flagged "inflation" (+10.8%, Table 5). "Not decoding" is therefore supported on MATH-500 solved-problem length only.
   - *"in 3-Bit Reasoning Models" (plural).* The confirmatory claim covers one checkpoint, one quantizer and one benchmark. The second study adds one more model with a smaller effect (+0.22). R1-8B inflates by 45% under self-trace calibration (Table 5). This contradicts a general "calibration data drives it" message and shows that self traces are not sufficient to avoid inflation.
   - *"Drives Token Inflation."* The paper's own motivating discrepancy is Lian et al.'s +48.7% under self traces with greedy decoding, and it stays unexplained (closest cell −9.4%). So the paper does not resolve the disagreement in Table 1 that the introduction sets out to resolve; it shows that one factor (calibration data) can produce inflation of that size.
2. **"Perplexity Misses It" rests on a post hoc analysis that is close to circular, and it has a disclosure problem (§5.5, App. A; fixable, but the title should change).**
   - *The comparator.* WikiText-2 *test* perplexity is used against models calibrated on WikiText-2 *train*, so these models are expected to look best on it by construction. The perplexity that matters is perplexity on the model's own reasoning traces, and the paper's own ΔNLL on BF16 traces is exactly that. In `results/reports/acl_mech.md`, ΔNLL correlates with L at ρ = +0.72, slightly above KL. So perplexity on the right text does *not* miss it; only WikiText perplexity does.
   - *What the correlation measures.* With 12 configurations split 5 WikiText / 7 non-WikiText, a binary calibration-source indicator alone gives Spearman ρ = +0.86 with L (my computation), higher than KL's +0.69. Within a source, ρ(KL, L) is +0.10 for the self draws and −0.60 for the WikiText draws. The paper acknowledges the between-source point (§5.5), but the abstract and title present KL and perplexity as diagnostics.
   - *Disclosure.* An earlier version of this test on six configurations (draws 0–1, CL, W4) gave ρ = +0.71, p = 0.07, "short of significance". The text at commit c422126 says so, and the decision log notes "M1 은 n=6 미지지" (M1 not supported at n=6). The reported p = 0.008 comes after draws 2–4 were added. Draws 2–4 were themselves added post hoc, after the draw-0/1 results had been seen. The M1 wording ("within q4b configurations") arguably covered them. But Appendix A states the opposite of what was done: "with draws 2–4 and the second-study configurations kept out of the test as fixed in advance". The reported n = 12 *includes* draws 2–4 (`analysis/acl_mech.py` excludes only Deviation-3 configurations; the decision log's final M1 entry reads "시드 0–4 self·wiki, cl, W4-self", i.e. draws 0–4 for self and wiki, plus CL and W4-self). The decision log also records that the current title was the one planned "if M1 is supported". Taken together, the title depends on an interim-then-final look that the paper does not report and that its appendix misdescribes.
3. **The second confirmatory study confirms less than the abstract says (fixable by rewording).**
   - *T2.* The slope is fixed by weights (−0.8, −0.4, 0, 0.4, 0.8) on f ∈ {0, ¼, ½, ¾, 1}. The endpoints f = 0 and f = 1 are the draw-0 W3-self and W3-wiki cells, which were already unblinded and differ by about 0.67. Those two cells alone contribute +0.537 to the slope. The three *new* cells contribute −0.057, i.e. they pull the slope down (L values on the six-cell set: −0.129, −0.008, +0.032, −0.151, +0.542). T2's rejection was therefore nearly guaranteed before any new output existed. The response is a threshold or non-monotone pattern, not a dose–response. The abstract's "confirms that length rises with the share of WikiText in the calibration set" is not supported by the new data. "Only fully generic calibration inflates; any 25–75% mixture did not" would be accurate, and it is the more useful finding.
   - *T1.* Only one of its three cells (R1-7B W3-wiki) is new. Its direction was already suggested by the exploratory R1-7B W3-wiki AIME cells (+26%). This is legitimate, but "whose outputs did not exist when it was fixed" applies to one cell of T1 and to none of T2's endpoints.
   - *T3.* T3 tests that inflated cells have more segments. It does not test that they have more segments *rather than* longer ones, and it has no control condition. Non-inflated quantized cells also show significantly more segments: 25% wiki gives L_seg +0.16 [+0.10, +0.22] with no length change, and W4-self gives +0.13; W3-self draws 1, 3 and 4 show the same pattern (`acl_mech.md`, section T). Splitting into more, shorter segments looks like a general signature of quantization, not something specific to inflation. The wording "inflated models write more reflection segments rather than longer ones" (abstract, §5.5) needs that caveat.
   - *RTN.* RTN is called "descriptive only" in §5.2, yet it is one of the two cells in T3's intersection–union. This matches the preregistration, but the text should say so.
4. **Only part of the work can be checked from what a reviewer receives (partly fixable).**
   - The generated texts are not in the released snapshot; there are only per-sample token counts and flags, derived `textstats`, and two example excerpts. The loop flags, segment counts and grading cannot be re-derived, and the paper's "per-sample outputs" overstates what is available.
   - The anonymized repository is a single commit, and commit IDs are withheld. All "committed before" statements are therefore unverifiable at review time. A timestamped registry (OSF or AsPredicted) or a hash-chained export of the relevant commits would solve this.
   - KL and perplexity probes were run on re-quantized models for several configurations (the "re-quantized" column in `acl_mech.md`). GPU nondeterminism means these may not be bit-identical to the evaluated models. The paper does not disclose this.
5. **Scope and external validity (inherent; partly addressable in framing).** The study covers one main checkpoint, one benchmark with one sample per problem, GPTQ only, and fake quantization. The practitioner checklist (Fig. 4) gives advice such as "calibrate on the model's own traces" that R1-8B contradicts. In addition, self traces cost 14 AIME points on Qwen3-4B-T. The checklist should be framed as conditional.
6. **Readability (fixable).** The abstract is dense with procedure (Holm, families, TOST, scales) and reuses "+0.69" for two different quantities: C and Spearman ρ. Figure 1's grid (−14%/−12%, common set) and Table 5 (−8.2%/−9.3%, pairwise sets) show different numbers for the same cells, and the main text does not explain why. Much of the evidence is in Appendix F tables that reviewers are not required to read.

## 4. Comments, suggestions and typos

**Number spot-checks.** All recomputed from `/Users/minseok/Projects/QWER/results/acl/<model>/<cell>.jsonl` with scripts independent of the authors' `qwer/acl/stats.py`, unless noted otherwise.

| # | Paper statement (location) | Paper value | Recomputed / file value | File(s) | Match? |
|---|---|---|---|---|---|
| 1 | C on L, common six-cell set (Table 2/4, §5.1) | +0.692 [+0.613, +0.772], n = 347 | +0.6919 [+0.6127, +0.7724], n = 347 (B = 10,000, seed 0) | q4b/q4b__{bf16__none,w3__self,w3__wiki}__{samp,greedy}__math500.jsonl | Yes |
| 2 | D, I on L (Table 4) | −0.026, +0.005 | −0.0260, +0.0052 | same | Yes |
| 3 | I on CTIR scale (Table 2/4) | +0.085 | +0.0854 (n = 500) | same | Yes |
| 4 | Fig. 1 grid, common set (self g/s, wiki g/s) | −14%, −12%, +72%, +76% | −14.4%, −12.1%, +71.9%, +75.5% | same | Yes |
| 5 | W3-wiki samp vs. BF16 (Table 5) | +70.9% | +70.9% (n = 392) | q4b__w3__wiki__samp__math500.jsonl | Yes |
| 6 | W3-wiki greedy truncation / loops vs. BF16 greedy (§5.3) | 0.8%→7.8%; 0.4%→31.2% | 0.8%→7.8%; 0.4%→31.2% (all truncated samples also loop) | q4b__*__greedy__math500.jsonl | Yes |
| 7 | Qwen3-4B-T AIME accuracy BF16 / W3-self / W3-wiki (§5.4) | 76.7 / 62.5 / 12.1% | 76.7 / 62.5 / 12.1% (240 samples each) | q4b__*__samp__aime.jsonl | Yes |
| 8 | T1, C′ on R1-7B (Table 3) | +0.22 (report: +0.216, n = 412) | +0.2156, n = 412 | r1q7__{bf16__none,w3__self,w3__wiki}__samp__math500.jsonl | Yes |
| 9 | T2 slope (Table 3) | +0.48 | +0.4795, n = 386; the endpoints alone contribute +0.537 | q4b__w3__{self,mix25,mix50,mix75,wiki}__samp__math500.jsonl | Yes (see weakness 3) |
| 10 | ρ(KL, L), ρ(WikiPPL, L), n = 12 (§5.5) | +0.69, −0.66 | +0.692, −0.664 (recomputed from probe-derived values in results/reports/acl_mech.md); n = 6 subset: +0.714, −0.543 | results/acl/probe/*.json, acl_mech.md | Yes |
| 11 | W3-self range over five draws (§5.4) | −8.2% to **+12.4%** | −8.22% to **+12.46%**; Table 5 itself prints +12.5 for draw 1 | q4b__w3__self{,_s1..s4}__samp__math500.jsonl | **Minor mismatch** (rounding; text vs. Table 5) |
| 12 | W3-wiki range over five draws (§5.4) | +56.4% to +86.5% | +56.4% to +86.5% | q4b__w3__wiki{,_s1..s4}__samp__math500.jsonl | Yes |
| 13 | Self draws on CTIR scale (§6, "The earlier reports") | **−7% to +13%** | **−7.5% to +12.3%** | same as row 11 | **Minor mismatch** (both ends mis-rounded) |
| 14 | "KL 0.090–0.095" for the five self draws (§5.5) | 0.090–0.095 | 0.0900–0.0952 | acl_mech.md | Yes |

**Preregistration and decision-log claims.**

| Paper statement | Verdict |
|---|---|
| "Two deviations, each committed before any affected cell was run" (§3.6) | Supported. Deviation 1 is d76e356 and Deviation 2 is b720e7e/384ef90 (both 2026-12-18). The confirmatory outputs carry later code commits. |
| "Third [deviation] committed after unblinding but before any of its cells was run" | Supported. Deviation 3 is b472739; the mix and R1-7B-wiki outputs descend from it. |
| Two BF16 AIME cells finished before Deviation 1 and were not analysed | Disclosed consistently, including the possible exposure through the monitor screen. |
| Appendix A: post hoc test with "draws 2–4 … kept out of the test as fixed in advance" | **Not supported.** The test reported in §5.5 (n = 12) includes draws 2–4. An unreported interim look at n = 6 had found the test not significant (see weakness 2). |
| "the analyses of §5.5 … fixed after unblinding but before they were run" | Supported for the predictor definitions (decision log, 2026-12-20, commit 67c92a7). The set of configurations grew afterwards. |

**Other comments**

- §3.5, lines 384–386: the sentence "Answer-level risk. Following Lee et al. (2026), for each model (Appendix F); the hypotheses of …" is broken; a verb or clause is missing.
- §5.4: "(Figure 2)" is cited for the calibration-draw range, but Figure 2 is the KL/perplexity plot. The five-draw values appear in no table: Table 5 lists only draws 0 and 1. Please add draws 2–4 to Table 5, since the abstract quotes them.
- §5.1 and §6: replace "the detectable effect at the planned power was about 0.21" with what the data support: "the 95% CI excludes decoding effects larger than +3% / smaller than −8% on L". If no equivalence claim is intended, say so, but do not keep quoting a power figure that the realized precision contradicts.
- Abstract: avoid using "+0.69" for both C and ρ.
- Table 3: "+4% [0%, +8%]" for 25% wiki hides a lower bound of −0.5%. Print one decimal.
- Table 3 / §5.2: state that the T2 endpoints are first-study cells, and report the slope over the three new cells or a test of monotonicity.
- §5.5 / Fig. 3: add the non-inflated quantized cells (mix25, W4-self, self draws 1/3/4) to the segment decomposition as controls. Without them T3 cannot speak to specificity.
- §5.5: report ΔNLL on own traces (a trace perplexity) next to WikiText perplexity, and add a math-domain perplexity, e.g. on held-out OpenR1 traces. "Perplexity misses it" is otherwise misleading.
- §4: state that probe models were re-quantized where the originals had been deleted, and report that the Cholesky-fallback layers matched.
- Artifact: release the generated texts (the decision log mentions an HF dataset) or a hashed manifest, so that loops, segments and grading can be checked. Provide verifiable timestamps for the preregistration, e.g. an OSF mirror.
- Statistics: the bootstrap p-value as defined is a CI-inversion p from an uncentred percentile bootstrap. It is acceptable, but it floors at 2/10,001 ≈ 0.0002; say so (all rejections sit at that floor).
- §6, Fig. 4: make the first checklist item conditional ("for Qwen-family checkpoints tested here"), because R1-8B W3-self inflates by 45%.
- Anonymity policy (not about identity): the released code package and the paths in the snapshot share the acronym of a cited preprint whose calibration windows and CL weights the paper reuses (§3.1, Limitations). The authors may want to check this against ARR's anonymity rules.

## 5. Questions for the authors

1. Was the M1 configuration set ("q4b configurations") understood to include calibration draws 2–4 at the time it was fixed? Why does Appendix A say they were excluded? Would you report the n = 6 result (ρ = +0.71, p = 0.07) alongside n = 12?
2. Given that the T2 endpoints were already unblinded, what result would have made T2 fail? Would you consider a monotonicity test or a test restricted to the new cells?
3. Do non-inflated quantized cells also show positive L_seg? If so, what does T3 add beyond "quantization increases reflection-marker frequency"?
4. How does trace ΔNLL (a perplexity on BF16 reasoning traces) compare with KL as a predictor? Does it change the "perplexity misses it" message?
5. Can you explain the R1-8B self-trace inflation (+45%) within your account? Does it reflect a calibration-length mismatch, the template not opening the reasoning tag, or something else?
6. Would an equivalence bound for D (e.g. ±log 1.1 on L), computed from the existing bootstrap, be acceptable to you as an explicitly post hoc statement?
7. Will the generated texts be released with the camera-ready?

## 6. Scores

- **Soundness: 3.5 / 5.** The confirmatory core (C, and the absence of a detected D on L) is sound and reproduces exactly. The secondary confirmations (T2, T3) and the post hoc perplexity claim are weaker than presented, and one appendix statement about the analysis plan is inaccurate.
- **Excitement: 3 / 5.** The paper gives a clear, practically useful answer for one checkpoint, and the paired solved-problem/all-sample methodology is good practice. The scope is narrow, and the most surprising earlier number (Lian et al. +48.7%) is left unexplained.
- **Overall Assessment: 3.0 / 5 (Findings).**
- **Reviewer Confidence: 4 / 5.**
- **Reproducibility: 4 / 5.** Code, per-sample records and the analysis scripts are released, and every headline number I checked reproduces. The generated texts are missing, and the timestamps of the preregistration are unverifiable in the anonymized snapshot.
- **Venue recommendation: Findings.** This is a rigorous and transparent diagnostic study whose central confirmatory result is solid. Main would require claims scoped to what was tested (title, abstract, T2/T3 wording, perplexity claim) and either a second benchmark or checkpoint at confirmatory level, or a convincing account of the cases that do not fit (Lian et al., R1-8B).

## 7. Title assessment

**Verdict: modify.**

- "Calibration Data, Not Decoding, Drives …" is supported as an *estimate* for one checkpoint on MATH-500 solved-problem length. "Not decoding" relies on a non-rejection that the paper itself does not treat as evidence; it can be defended only if the paper adds an explicit precision or equivalence statement. The AIME exploratory D (+0.10) also cuts against it.
- "in 3-Bit Reasoning Models" (generic plural) overstates the scope: one confirmatory checkpoint, a second model with a much smaller effect, and one exploratory model (R1-8B) that inflates under self-trace calibration.
- "and Perplexity Misses It" should be dropped. It is post hoc. The comparator (WikiText perplexity on WikiText-calibrated models) is nearly circular. A trace perplexity (ΔNLL) does track inflation. The significance depended on adding post hoc draws after a non-significant interim look. This clause carries the least evidence and the most visibility.

Alternative titles:
1. *Calibration Data, Not Decoding: A Preregistered Test of Token Inflation in a 3-Bit Reasoning Model*
2. *Why Do 3-Bit Reasoning Models Think Longer? Calibration Data Matters More Than Decoding*

(Either can carry "Qwen3-4B-Thinking" in a subtitle if the venue tolerates long titles.)

## 8. Comparison with the three reference ACL papers

- **Better: evidential rigor and transparency.** Buder-Gröndahl (ACL 2024 short), Bird (ACL 2024 long) and Mohammad (ACL 2022 long) are interpretive, position or template papers. None preregisters, corrects for multiplicity, or releases per-sample records. This submission is far more checkable than any of them, and that should count in its favour.
- **Worse: a single thesis that is easy to read.** Each reference paper states one thesis in plain words in its title and abstract (e.g. "Must NLP be Extractive?", "What does Parameter-free Probing Really Uncover?") and develops it in prose with few numbers. This submission's abstract packs about fifteen numbers and procedural terms into one paragraph, and the title joins two claims of very different evidential status. Following the reference papers' model would mean one claim in the title and procedure moved out of the abstract.
- **Worse: proportion of main text to appendix.** The reference papers keep their argument self-contained in the main body. Here, Tables 4–11 and Figures 5–8 carry much of the evidence the main text relies on (draw ranges, noise floors, per-cell verdicts). Pulling a compact per-cell table into the main text would help.
- **Comparable: honest limitations.** Like Buder-Gröndahl's discussion of what perturbed masking cannot show, the Limitations section here is candid and specific. That is an established ACL norm, and the paper meets it well.
