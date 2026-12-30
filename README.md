# The Calibration Trap: WikiText Calibration Lengthens Reasoning in Three-Bit GPTQ — code and data

Anonymous snapshot for review.

- `docs/preregistration_acl.md` — preregistration and its deviations (sections 6–15; Deviations 1–10 there are
  Amendments 1–10 in the paper); `docs/decision_log.md` — every later decision with its date and whether it was made
  before or after results were seen. Both documents are written in Korean.
- `configs/acl/` — cell definitions (`axes.yaml`) and run tiers (`plan.yaml`).
- `calibinfl/acl/` — calibration windows, GPTQ quantization, generation, scoring, statistics, text features.
- `scripts/run_acl.py` — entry point (`calib`, `quant`, `eval`, `probe`, `textfeat`); `runpod/` — the run scripts.
- `analysis/acl_dev1.py` (confirmatory tests), `acl_study2.py` (second confirmatory study), `acl_mech.py` (post hoc),
  `acl_report.py`, `acl_risk.py`, `acl_figures.py`, `acl_dev4.py`, `acl_dev5.py`, `acl_dev7.py`, `acl_dev10.py`
  (registered tests of Amendments 4–10), `acl_restructure.py` and `acl_rs_names.py` (the tables, figures and in-text
  numbers of the paper) — every number and table of the paper is computed from `results/acl/**.jsonl` by these
  scripts.
- `results/` — per-sample outputs (`results/acl/`), generated tables, reports and figures.
- `tests/acl/` — CPU tests (`pytest -q tests/acl`).

Install: `pip install -r requirements-acl.txt`.
