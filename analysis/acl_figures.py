"""ACL 2027 그림 (PDF, 그림 안 텍스트는 영어). results/acl/<model>/*.jsonl 에서만 계산한다.

    python analysis/acl_figures.py --stage all     # → results/figures/acl_figA_<stage>.pdf, acl_figB_<stage>.pdf

Fig A: 셀별 (정확도, exp(L)) 산점도, exp(L) 의 95% CI 막대. 기준선 y=1 과 y=1.1(사전 등록 10% 문턱).
Fig B: 모델별 출력 길이(n_gen_tokens) 경험적 CDF, AIME 셀마다 선 하나.
"""
import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import acl_report as R  # noqa: E402

MODEL_NAME = {"q4b": "Qwen3-4B-Thinking-2507", "r1q7": "R1-Distill-Qwen-7B"}
MARKER = {"samp": "o", "greedy": "s", "samp8": "^"}
COLOR = {"bf16": "#555555", "w3_self": "#2563eb", "w3_wiki": "#dc2626", "w4_self": "#16a34a", "w3_numina": "#9333ea",
         "w3_cl": "#ea580c", "w3_rtn": "#a16207"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    return plt


def fig_a(rows, path):
    plt = _plt()
    models = [m for m in MODEL_NAME if any(r["cell"].model == m for r in rows)] or ["q4b"]
    fig, axs = plt.subplots(1, len(models), figsize=(4.6 * len(models), 2.8), squeeze=False)
    for ax, m in zip(axs[0], models):
        for r in rows:
            c, Lr = r["cell"], r["L"]
            if c.model != m or not Lr or Lr["L"] is None:
                continue
            y, lo, hi = math.exp(Lr["L"]), math.exp(Lr["lo"]), math.exp(Lr["hi"])
            x = 100 * r["summary"]["acc"]
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=MARKER.get(c.decoding, "o"), ms=4, capsize=2,
                        color=COLOR.get(c.label, "black"), label=f"{c.label} · {c.decoding} · {c.bench}")
        ax.axhline(1.0, color="black", lw=0.6)
        ax.axhline(1.1, color="black", lw=0.6, ls="--")
        ax.set_title(MODEL_NAME[m])
        ax.set_xlabel("Accuracy (%)")
        ax.set_ylabel(r"Length ratio $\exp(L)$ vs BF16")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=5.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_b(loaded, path, bench="aime"):
    plt = _plt()
    models = [m for m in MODEL_NAME if any(d["cell"].model == m and d["n"] for d in loaded.values())] or ["q4b"]
    fig, axs = plt.subplots(1, len(models), figsize=(4.6 * len(models), 2.6), squeeze=False)
    for ax, m in zip(axs[0], models):
        for cid, d in loaded.items():
            c = d["cell"]
            if c.model != m or c.bench != bench or not d["n"]:
                continue
            toks = sorted(s["n_gen_tokens"] for v in d["data"].values() for s in v)
            ax.step(toks, [(i + 1) / len(toks) for i in range(len(toks))], where="post", lw=1,
                    color=COLOR.get(c.label, "black"), ls="-" if c.decoding != "greedy" else "--",
                    label=f"{c.label} · {c.decoding}")
        ax.set_title(MODEL_NAME[m])
        ax.set_xlabel("Generated tokens")
        ax.set_ylabel("CDF")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=5.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def run(stage="all", results_root=None, out_root=None, allow_incomplete=False):
    out_root = Path(out_root or ROOT / "results")
    cells = R.tier_cells(stage)
    loaded = R.load_cells(results_root, cells)
    allc = R.load_cells(results_root, R.tier_cells("all"))  # 기준(BF16)이 다른 등급에 있을 수 있음
    rows = [r for r in R.cell_rows(allc, allow_incomplete) if r["cell"].id in loaded]
    return (fig_a(rows, out_root / "figures" / f"acl_figA_{stage}.pdf"),
            fig_b(loaded, out_root / "figures" / f"acl_figB_{stage}.pdf"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all")
    p.add_argument("--results")
    p.add_argument("--out")
    p.add_argument("--allow-incomplete", action="store_true")
    a = p.parse_args()
    for f in run(a.stage, a.results, a.out, a.allow_incomplete):
        print(f)


if __name__ == "__main__":
    main()
