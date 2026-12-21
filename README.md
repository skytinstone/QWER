# Calibration data, not decoding, drives token inflation in 3-bit reasoning models — code and data

Anonymous snapshot for review.

- `docs/preregistration_acl.md` — preregistration and its deviations (sections 6–8); `docs/decision_log.md` — every
  later decision with its date and whether it was made before or after results were seen.
- `configs/acl/` — cell definitions (`axes.yaml`) and run tiers (`plan.yaml`).
- `calibinfl/acl/` — calibration windows, GPTQ quantization, generation, scoring, statistics, text features.
- `scripts/run_acl.py` — entry point (`calib`, `quant`, `eval`, `probe`, `textfeat`); `runpod/` — the run scripts.
- `analysis/acl_dev1.py` (confirmatory tests), `acl_study2.py` (second confirmatory study), `acl_mech.py` (post hoc),
  `acl_report.py`, `acl_risk.py`, `acl_figures.py` — every number and table of the paper is computed from
  `results/acl/**.jsonl` by these scripts.
- `results/` — per-sample outputs (`results/acl/`), generated tables, reports and figures.
- `tests/acl/` — CPU tests (`pytest -q tests/acl`).

Install: `pip install -r requirements-acl.txt`.
