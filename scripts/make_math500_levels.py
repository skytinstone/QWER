"""MATH-500 문제별 난이도(level 1–5)를 configs/acl/math500_levels.json 으로 저장한다 (사후 분석용, 2026-12-20).

    python scripts/make_math500_levels.py   # HuggingFaceH4/MATH-500 test split, 문제 ID 는 셀 jsonl 과 같은 'math500-<unique_id>'
"""
import json
import sys
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]


def main():
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    levels = {f"math500-{r['unique_id']}": int(r["level"]) for r in ds}
    if len(levels) != 500:
        sys.exit(f"문제 수 {len(levels)} != 500")
    out = ROOT / "configs" / "acl" / "math500_levels.json"
    out.write_text(json.dumps(levels, indent=0, sort_keys=True) + "\n", encoding="utf-8")
    print(out, len(levels))


if __name__ == "__main__":
    main()
