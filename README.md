# Does Three-Bit Quantization Make Reasoning Models Think Longer? It Depends on the Calibration Data

**English** · [한국어](README.ko.md)

This repository holds the code, preregistration, decision log, per-sample outputs and paper source for a diagnostic
study of *token inflation*: do reasoning LLMs quantized to three bits with GPTQ write longer chains of thought?
The paper is being submitted to ACL Rolling Review, January 2027 cycle.

- Paper (named preprint build): [`paper/arXiv.pdf`](paper/arXiv.pdf)
- Earlier report, on which this study builds: [arXiv:2612.01177v1](https://arxiv.org/abs/2612.01177v1)

## Findings

On Qwen3-4B-Thinking-2507 and MATH-500, a 2×2 design crosses the decoding rule (recommended sampling vs. greedy) with
the calibration data (the model's own reasoning traces vs. WikiText-2). Three confirmatory tests were fixed before any
output was generated. Length is measured on problems that both the BF16 model and the quantized model solve, so a
drop in accuracy cannot pass for inflation.

| | Result |
|---|---|
| Calibration (C) | WikiText instead of self traces roughly doubles the length of solved problems: +0.69 on the log scale, Holm p = 0.0002, a **strong** claim. Over five calibration draws, W3-wiki ranges from +56.4% to +86.5% and W3-self from −8.2% to +12.5%. |
| Decoding (D) | No effect detected. The 95% interval excludes changes beyond −8% and +3%. |
| Interaction (I) | Greedy decoding enlarges the WikiText penalty only on the all-sample scale, through loops and truncation: a **weak** claim. |
| Second confirmatory study | The calibration effect recurs on DeepSeek-R1-Distill-Qwen-7B (+0.22). A quarter of self traces in the calibration set keeps length within 8% of BF16. |
| Post hoc | Inflated models write more reflection segments, not longer ones. Inflation appears on the easiest MATH levels too, with little accuracy loss. Divergence from BF16 on the model's own traces separates the two calibration sources; WikiText perplexity ranks them in reverse. |

**Practical upshot:**
- Calibrate GPTQ on the model's own reasoning traces, over more than one calibration draw.
- Report length on solved problems separately from all-sample length, truncation and loops.

## Repository layout

| Path | Contents |
|---|---|
| `paper/acl/` | Paper source. One `main.tex` builds the anonymous review version (`acl_review.tex` → `paper/ACL.pdf`) and the named version (`arxiv.tex` → `paper/arXiv.pdf`). |
| `docs/preregistration_acl.md` | Preregistration: the original plan (§1–5) and Deviations 1–3 (§6–8). |
| `docs/decision_log.md` | Every decision with its timing relative to unblinding (before / after / post hoc). |
| `docs/architecture.md` | How a cell becomes a number in a paper table (pipeline and code map). |
| `docs/arr_checklist.md` | Answers to the ARR Responsible NLP checklist. |
| `configs/acl/` | Cell axes and plan (`axes.yaml`, `plan.yaml`), MATH-500 difficulty levels. |
| `configs/subsets/` | Calibration problem subsets (OpenR1-Math, NuminaMath-1.5). |
| `qwer/acl/` | Study code: calibration, quantization, generation, scoring, loops, statistics, storage. |
| `qwer/quant.py`, `qwer/grading.py`, `qwer/stages/study.py` | GPTQ implementation, answer grading and window sampling, shared with the earlier report. |
| `scripts/run_acl.py` | Runs one cell, or a tier of cells. |
| `analysis/acl_*.py` | Confirmatory tests, reports, risk analysis, figures, post hoc analyses, second study. |
| `runpod/` | Scripts and procedure used on RunPod (A100 80 GB). |
| `results/acl/<model>/<cell>.jsonl` | Per-sample outputs: 60 cells over five models; one line per sample, including tokens, correctness, truncation and loop flags. |
| `results/tables`, `results/figures`, `results/reports` | Generated from the jsonl files; the paper `\input`s them. |
| `tests/acl/` | CPU tests for the study code. |
| `tools/` | `make_arxiv_bundle.sh` (arXiv source bundle) and `make_anon_snapshot.sh` (anonymous review snapshot). |

A cell ID reads `<model>__<precision>__<calibration>__<decoding>__<benchmark>`, for example
`q4b__w3__wiki__samp__math500`. The models are:
- `q4b`: Qwen3-4B-Thinking-2507
- `q4h`: Qwen3-4B, hybrid
- `r1q7`: R1-Distill-Qwen-7B
- `r1q1`: R1-Distill-Qwen-1.5B
- `q3r1`: R1-0528-Qwen3-8B

## Reproducing the numbers

Every number in the paper's results is computed from `results/acl/**.jsonl`. Re-running the analysis needs a CPU only:

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy scipy matplotlib pyyaml math-verify pytest
python -m pytest -q tests                      # CPU tests
python analysis/acl_dev1.py                    # confirmatory tests, metrics and noise tables
python analysis/acl_report.py --stage all      # per-cell report
python analysis/acl_risk.py                    # answer-level risk
python analysis/acl_figures.py --stage all     # figures
python -m analysis.acl_study2                  # second confirmatory study
python -m analysis.acl_mech                    # post hoc analyses (by level, segments, divergence)
```

Regenerating the outputs needs GPUs: vLLM 0.33.0 and Transformers 5.20.2, as pinned in `requirements-acl.txt`. The
study used about 92 A100 GPU-hours. Follow [`runpod/README_runpod.md`](runpod/README_runpod.md) (written in Korean)
and `scripts/run_acl.py`. Secrets (`HF_TOKEN`, `GH_TOKEN`) are read from environment variables only.

Building the paper:

```bash
cd paper/acl
for j in acl_review arxiv; do pdflatex $j && bibtex $j && pdflatex $j && pdflatex $j; done
bash ../../tools/make_arxiv_bundle.sh          # arXiv source bundle → dist/arxiv/
```

## History

The repository started as **QWER**, a calibration method that reweights GPTQ's Hessian by token-level divergence
(QWER-CL). That method was reported in the earlier preprint (arXiv:2612.01177v1; tags `preprint-v1`, `preprint-v1.1`,
`preprint-v1.2`; frozen sources in `paper/versions/`). Its runs are kept in `results/qwen3-4b_cl`, `_diag` and
`_retry`, because this study reuses their calibration windows and token weights.

The Colab pipeline of that phase is still in place: `QWER.ipynb`, `qwer/pipeline.py`, `qwer/stages/` and
`configs/*.json`. The new study reuses parts of it.

Further method attempts did not pass their preregistered tests:
- QWER-BT
- branch-token restoration (QWER-Fork)
- divergence-based KV layer allocation (QWER-KV)
- an extended model grid

Their results, plans and an unreleased second draft were removed from the main tree on 2026-12-20. They remain
available at tag `archive/pre-cleanup-2026-12-20`.

## Citation

```bibtex
@misc{shin2026calibration,
  title  = {Does Three-Bit Quantization Make Reasoning Models Think Longer? It Depends on the Calibration Data},
  author = {Shin, Minseok},
  year   = {2026},
  note   = {Preprint}
}
```
