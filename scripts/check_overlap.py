"""calibration 문제(OpenR1-Math 256, NuminaMath-1.5 256)와 평가 문제(MATH-500, AIME 2024/2025)의 중복 검사.

    python scripts/check_overlap.py            # 검사만 → docs/overlap_report.md
    python scripts/check_overlap.py --apply    # 중복이 있으면 그 문제를 빼고 같은 seed-0 순열에서 다음 문제로 채워 configs/subsets/ 갱신

판정(사전 등록 보조 절, docs/preregistration_acl.md):
  정규화(소문자, $ 제거, \\dfrac·\\tfrac→\\frac, \\left·\\right·\\displaystyle·간격 명령 제거, 모든 공백 제거) 후
  (1) 완전 일치, 또는 (2) 문자 13-gram 겹침 |A∩B| / min(|A|,|B|) ≥ 0.5.
데이터는 HF 허브 parquet 를 부분집합 파일에 적힌 revision 으로 직접 읽는다(datasets 없이 huggingface_hub + pyarrow).
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

N_GRAM, THRESHOLD = 13, 0.5
SUBSETS = {"openr1": ROOT / "configs/subsets/openr1_math_256.json",
           "numina": ROOT / "configs/subsets/numinamath15_256.json"}
ID_PREFIX = {"openr1": "openr1_math", "numina": "numina15"}
# 평가 문제 출처: calibinfl.grading.BENCHMARKS 와 같은 저장소·config
BENCH_FILES = {"math500": ("HuggingFaceH4/MATH-500", ["test.jsonl"]),
               "aime24": ("HuggingFaceH4/aime_2024", ["data/train-00000-of-00001.parquet"]),
               "aime25": ("yentinglin/aime_2025", ["data/train-00000-of-00001-243207c6c994e1bd.parquet"])}

_DROP = [r"\left", r"\right", r"\displaystyle", r"\!", r"\,", r"\;", r"\:", r"\quad", r"\qquad", "\\ "]


def normalize(s):
    s = s.lower().replace("$", "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    for d in _DROP:
        s = s.replace(d, "")
    return re.sub(r"\s+", "", s)


def grams(s, n=N_GRAM):
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def overlap(a, b):
    """정규화된 두 문자열의 13-gram 겹침 비율 (짧은 쪽 기준). 13자보다 짧으면 완전 일치만 본다."""
    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 1.0 if a == b else 0.0
    return len(ga & gb) / min(len(ga), len(gb))


class Index:
    """평가 문제의 정규화 문자열과 13-gram 역색인."""

    def __init__(self, bench):
        self.items = [(bid, normalize(t)) for bid, t in bench]
        self.sizes = [len(grams(s)) for _, s in self.items]
        self.exact = defaultdict(list)
        self.inv = defaultdict(set)
        for i, (_, s) in enumerate(self.items):
            self.exact[s].append(i)
            for g in grams(s):
                self.inv[g].add(i)

    def match(self, text):
        """가장 강한 중복 하나: (bench_id, kind, score) 또는 None."""
        s = normalize(text)
        if s in self.exact:
            return self.items[self.exact[s][0]][0], "exact", 1.0
        gs = grams(s)
        if not gs:
            return None
        hits = defaultdict(int)
        for g in gs:
            for i in self.inv.get(g, ()):
                hits[i] += 1
        best = None
        for i, h in hits.items():
            score = h / min(len(gs), self.sizes[i])
            if score >= THRESHOLD and (best is None or score > best[2]):
                best = (self.items[i][0], "13gram", score)
        return best


def _hf():
    from huggingface_hub import HfFileSystem, hf_hub_download

    return HfFileSystem(), hf_hub_download


def load_bench():
    import pyarrow.parquet as pq

    from calibinfl.grading import BENCHMARKS

    fs, dl = _hf()
    out = []
    for name, (repo, files) in BENCH_FILES.items():
        assert BENCHMARKS[name][0] == repo, f"{name}: 출처가 grading.BENCHMARKS 와 다름"
        rows = []
        for f in files:
            p = dl(repo, f, repo_type="dataset")
            rows += ([json.loads(l) for l in open(p, encoding="utf-8")] if f.endswith(".jsonl")
                     else pq.read_table(p).to_pylist())
        for i, r in enumerate(rows):
            rid = r.get("unique_id") or r.get("id") or i
            out.append((f"{name}-{rid}", r["problem"]))
    return out


def load_source_column(spec, cols=("problem", "answer")):
    import pyarrow.parquet as pq

    fs, _ = _hf()
    tabs = [pq.read_table(fs.open(f"datasets/{spec['dataset']}@{spec['revision']}/{f}"), columns=list(cols))
            for f in spec["data_files"]]
    data = {c: [v for t in tabs for v in t.column(c).to_pylist()] for c in cols}
    if len(data[cols[0]]) != spec["n_rows"]:
        raise RuntimeError(f"{spec['dataset']}: 행 수 {len(data[cols[0]])} != {spec['n_rows']}")
    return data


def redraw(spec, data, index, prefix, n=256, seed=0):
    """seed-0 순열 순서로, 답이 있고 평가 문제와 겹치지 않는 문제를 n 개. 반환: (items, excluded)."""
    import hashlib

    import numpy as np

    perm = np.random.default_rng(seed).permutation(spec["n_rows"])
    items, excluded = [], []
    for pos, row in enumerate(perm):
        row = int(row)
        ans = str(data["answer"][row]).strip()
        if not ans:
            continue
        m = index.match(data["problem"][row])
        if m:
            excluded.append({"id": f"{prefix}-{pos}", "row": row, "bench_id": m[0], "kind": m[1], "score": round(m[2], 3)})
            continue
        it = {"id": f"{prefix}-{pos}", "row": row, "answer": ans,
              "problem_sha1": hashlib.sha1(data["problem"][row].encode()).hexdigest()[:16]}
        for extra in ("uuid", "question_type", "source"):
            if extra in data:
                it[extra] = data[extra][row]
        items.append(it)
        if len(items) == n:
            return items, excluded
    raise RuntimeError("문제가 모자람")


def check(apply=False, report=ROOT / "docs/overlap_report.md", log=print):
    bench = load_bench()
    index = Index(bench)
    log(f"[overlap] 평가 문제 {len(bench)}개 색인")
    lines = ["# calibration ↔ 평가 문제 중복 검사 / Overlap check", "",
             f"`scripts/check_overlap.py` 결과. 평가: MATH-500 500, AIME 2024 30, AIME 2025 30 (총 {len(bench)}). "
             f"기준: 정규화 후 완전 일치 또는 문자 {N_GRAM}-gram 겹침(짧은 쪽 기준) ≥ {THRESHOLD}.", ""]
    changed = {}
    for source, path in SUBSETS.items():
        spec = json.loads(path.read_text(encoding="utf-8"))
        extra = ["uuid"] if source == "openr1" else ["question_type", "source"]
        data = load_source_column(spec, ("problem", "answer", *extra))
        hits = []
        for it in spec["items"]:
            m = index.match(data["problem"][it["row"]])
            if m:
                hits.append((it, m))
        lines += [f"## {source} ({spec['dataset']}@{spec['revision'][:8]})", "",
                  f"- 검사한 calibration 문제: {len(spec['items'])}",
                  f"- 중복: {len(hits)}"]
        for it, (bid, kind, score) in hits:
            lines.append(f"  - `{it['id']}` (row {it['row']}) ↔ `{bid}`: {kind}, score {score:.2f}")
        if hits:
            items, excluded = redraw(spec, data, index, ID_PREFIX[source])
            kept = {it["id"] for it in spec["items"]} & {it["id"] for it in items}
            lines.append(f"- 재추출(seed 0 순열 계속): 기존 {len(kept)}개 유지, {len(items) - len(kept)}개 교체")
            changed[source] = (path, spec, items, excluded)
        lines.append("")
        log(f"[overlap] {source}: 중복 {len(hits)}")
    if changed and apply:
        for source, (path, spec, items, excluded) in changed.items():
            spec["items"], spec["excluded_overlap"] = items, excluded
            spec["selection"] += (f" Overlap filter (scripts/check_overlap.py): rows whose problem matches MATH-500/AIME "
                                  f"(normalized exact or char {N_GRAM}-gram overlap >= {THRESHOLD}) are skipped.")
            path.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
        lines.append(f"**configs/subsets/ 갱신함**: {', '.join(changed)}")
    elif changed:
        lines.append("**중복 있음**: `--apply` 로 configs/subsets/ 를 갱신해야 한다.")
    else:
        lines.append("**중복 없음** → configs/subsets/ 변경 없음. / No overlap; subsets unchanged.")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return changed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--apply", action="store_true")
    a = p.parse_args()
    check(a.apply)


if __name__ == "__main__":
    main()
