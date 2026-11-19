"""kvq-qwen3-4b 중간 결과 정리: 표·대비(짝 부트스트랩)·그림. torch 없이 numpy·matplotlib 만 쓴다.

    python tools/kvq_interim.py            # results/kvq-qwen3-4b/interim/ 에 저장

입력: 완료된 셀(c_*/<bench>.jsonl)과 중간 결과(partial_c_*). 숫자는 결과 파일에서만 계산한다.
"""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qwer import analysis as A  # noqa: E402

RES = ROOT / "results" / "kvq-qwen3-4b"
OUT = RES / "interim"
BENCH = ["aime25", "hmmt25", "amc23", "gpqa_diamond", "math500"]
NAMES = {"aime25": "AIME25", "hmmt25": "HMMT25", "amc23": "AMC23", "gpqa_diamond": "GPQA-D", "math500": "MATH-500"}
CELLS = {  # 표 이름: (폴더, KV GiB/32k 시퀀스 설명)
    "BF16 KV": "c_bf16__bf16kv",
    "FP8 KV": "c_bf16__fp8",
    "TurboQuant 4bit (vLLM default)": "partial_c_bf16__4bit__def",
}
BASE = "BF16 KV"


def load_cells():
    out = {}
    for name, d in CELLS.items():
        recs = {b: A.load(RES / d / f"{b}.jsonl") for b in BENCH}
        out[name] = {b: r for b, r in recs.items() if r}
    return out


def acc_ci(recs, seed=0):
    """문제 단위 부트스트랩 95% 구간 (정확도 %)."""
    m = [statistics.mean(float(x["ok"]) for x in v) for v in recs.values()]
    boots = [statistics.mean(m[i] for i in idx) for idx in A._boot_idx(len(m), seed)]
    lo, hi = A._ci(boots)
    return 100 * statistics.mean(m), 100 * lo, 100 * hi


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    data = load_cells()
    stats = {"cells": {}, "contrasts": {}}

    # 1) 정확도 표 + 요약
    rows = []
    for name, recs in data.items():
        row = {"cell": name}
        stats["cells"][name] = {}
        for b in BENCH:
            if b in recs:
                s = A.summary(recs[b])
                a, lo, hi = acc_ci(recs[b])
                stats["cells"][name][b] = {**s, "acc_lo": lo, "acc_hi": hi}
                row[b] = f"{a:.1f}"
            else:
                row[b] = "–"
        rows.append(row)
    with open(OUT / "accuracy.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["cell"] + BENCH)
        w.writeheader()
        w.writerows(rows)

    # 2) 기준선 대비 짝 부트스트랩 (공통 벤치마크, 벤치마크 층화 평균)
    for name, recs in data.items():
        if name == BASE:
            continue
        common = [b for b in BENCH if b in recs and b in data[BASE]]
        per = {b: A.paired(recs[b], data[BASE][b]) for b in common}
        mac = A.paired_macro({b: recs[b] for b in common}, {b: data[BASE][b] for b in common})
        tr = {b: A.paired(recs[b], data[BASE][b], "trunc") for b in common}
        dec = {b: A.decompose(recs[b], data[BASE][b]) for b in common}
        stats["contrasts"][f"{name} - {BASE}"] = {"benchmarks": common, "macro": mac, "per_bench": per,
                                                  "trunc": tr, "cost_decomposition": dec}

    # 3) 잘리지 않은 답의 정확도: "길이(잘림) 때문인가, 판단 때문인가"
    nt = {}
    for name, recs in data.items():
        nt[name] = {}
        for b in ("aime25", "hmmt25"):
            s = [x for v in recs.get(b, {}).values() for x in v if not x["trunc"]]
            if s:
                nt[name][b] = {"n": len(s), "acc": 100 * sum(x["ok"] for x in s) / len(s),
                               "mean_tok": statistics.mean(x["ntok"] for x in s)}
    stats["accuracy_not_truncated"] = nt
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")

    # 그림 1: 벤치마크별 정확도와 95% 구간
    colors = {"BF16 KV": "#4C72B0", "FP8 KV": "#55A868", "TurboQuant 4bit (vLLM default)": "#C44E52"}
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    width = 0.26
    for i, (name, recs) in enumerate(data.items()):
        xs, ys, err = [], [], [[], []]
        for j, b in enumerate(BENCH):
            if b in recs:
                a, lo, hi = acc_ci(recs[b])
                xs.append(j + (i - 1) * width)
                ys.append(a)
                err[0].append(a - lo)
                err[1].append(hi - a)
        ax.bar(xs, ys, width, yerr=err, capsize=2, label=name, color=colors[name], error_kw={"lw": 0.8})
    ax.set_xticks(range(len(BENCH)), [NAMES[b] for b in BENCH])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_kv_accuracy.{ext}", dpi=200)
    plt.close(fig)

    # 그림 2: 응답 길이 분포(AIME25+HMMT25)와 정답 여부 — 4bit 는 더 짧게 끝내고 더 자주 틀린다
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for name, recs in data.items():
        s = sorted(x["ntok"] for b in ("aime25", "hmmt25") for v in recs.get(b, {}).values() for x in v)
        if not s:
            continue
        axes[0].plot(s, [(i + 1) / len(s) for i in range(len(s))], label=name, color=colors[name], lw=1.4)
    axes[0].axvline(32768, color="grey", ls=":", lw=0.8)
    axes[0].set_xlabel("Response length (tokens)")
    axes[0].set_ylabel("CDF")
    axes[0].legend(frameon=False, fontsize=7)
    bins = [0, 8192, 16384, 24576, 32768]
    for k, (name, recs) in enumerate(data.items()):
        s = [x for b in ("aime25", "hmmt25") for v in recs.get(b, {}).values() for x in v]
        acc = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            g = [x for x in s if lo < x["ntok"] <= hi]
            acc.append(100 * sum(x["ok"] for x in g) / len(g) if g else math.nan)
        axes[1].plot(range(len(acc)), acc, marker="o", label=name, color=colors[name], lw=1.4)
    axes[1].set_xticks(range(4), ["≤8k", "8–16k", "16–24k", "24–32k"])
    axes[1].set_xlabel("Response length bin")
    axes[1].set_ylabel("Accuracy in bin (%)")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_kv_length.{ext}", dpi=200)
    plt.close(fig)
    print(json.dumps({k: {kk: (round(vv["diff"] * 100, 1), round(vv["lo"] * 100, 1), round(vv["hi"] * 100, 1),
                                round(vv["p"], 4)) for kk, vv in [("macro", v["macro"])] + list(v["per_bench"].items())}
                      for k, v in stats["contrasts"].items()}, indent=1, ensure_ascii=False))
    print(json.dumps(nt, indent=1, ensure_ascii=False))
    for k, v in stats["contrasts"].items():
        print(k, "trunc", {b: round(t["diff"] * 100, 1) for b, t in v["trunc"].items()})
        print(k, "cost", {b: (round(d["cost_ratio"], 2), round(d["length_share"], 2) if d["length_share"] is not None else None)
                          for b, d in v["cost_decomposition"].items() if d})


if __name__ == "__main__":
    main()
