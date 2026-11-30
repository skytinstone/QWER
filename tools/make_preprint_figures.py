"""Preprint 그림 생성: results/ 의 실측값만 읽는다.  python tools/make_preprint_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "paper" / "figures"
BLUE, ORANGE, GREEN = "#2f6fb7", "#d9651f", "#8a5aa8"
INK, GRID = "#2b2b2b", "#e4e4e4"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9a9a",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def records(path):
    return {r["key"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


ev = RES / "qwen3-4b_diag" / "evaluate"
bf, gq = records(ev / "bf16" / "aime25.jsonl"), records(ev / "gptq" / "aime25.jsonl")
keys = sorted(bf, key=lambda k: int(k.split("-")[1]))
acc = lambda d, k: 100 * sum(s["ok"] for s in d[k]["samples"]) / len(d[k]["samples"])

# 문제별 정확도: BF16 과 GPTQ 의 차이를 잇는 선
order = sorted(keys, key=lambda k: (acc(gq, k) - acc(bf, k), acc(bf, k)))
fig, ax = plt.subplots(figsize=(3.4, 4.2))
for y, k in enumerate(order):
    ax.plot([acc(bf, k), acc(gq, k)], [y, y], color="#b9b9b9", lw=1.2, zorder=1)
ax.scatter([acc(gq, k) for k in order], range(len(order)), s=22, color=ORANGE, marker="s", label="GPTQ W3", zorder=3,
           edgecolor="white", linewidth=0.5)
ax.scatter([acc(bf, k) for k in order], range(len(order)), s=22, color=BLUE, marker="o", label="BF16", zorder=3,
           edgecolor="white", linewidth=0.5)
ax.set_yticks(range(len(order)), [k.split("-")[1] for k in order], fontsize=6)
ax.set_xlabel("Correct samples per problem (%)")
ax.set_ylabel("AIME 2025 problem index")
ax.set_xlim(-5, 105)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
save(fig, "aime25_per_problem")

# 출력 길이 CDF
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for d, c, ls, name in ((bf, BLUE, "-", "BF16"), (gq, ORANGE, "--", "GPTQ W3")):
    t = sorted(s["ntok"] for k in keys for s in d[k]["samples"])
    ax.step(t, [(i + 1) / len(t) for i in range(len(t))], where="post", color=c, ls=ls, lw=2, label=name)
ax.axvline(32768, color="#9a9a9a", lw=1, ls=":")
ax.text(32300, 0.06, "budget", rotation=90, ha="right", fontsize=7)
ax.set_xlabel("Generated tokens, AIME 2025")
ax.set_ylabel("CDF")
ax.legend(loc="upper left")
save(fig, "aime25_length_cdf")

# 가중치 쏠림: 상위 비율이 차지하는 총량
d = torch.load(RES / "qwen3-4b_cl" / "divergence" / "div_train.pt")
w = torch.load(RES / "qwen3-4b_cl" / "ptq_cl" / "weights_qwer_cl.pt").float().flatten()
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for x, c, ls, name in ((d["bkl"].float().flatten(), ORANGE, "--", "BKL"), (d["kl"].float().flatten(), BLUE, "-", "KL"),
                       (w, GREEN, ":", "Token weight")):
    s = x.sort(descending=True).values.cumsum(0)
    s = s / s[-1]
    n = len(s)
    idx = torch.unique(torch.logspace(0, torch.log10(torch.tensor(float(n))).item(), 300).long().clamp(1, n)) - 1
    ax.plot(100 * (idx + 1).float() / n, 100 * s[idx], color=c, ls=ls, lw=2, label=name)
ax.set_xscale("log")
ax.set_xlabel("Top fraction of calibration tokens (%, log scale)")
ax.set_ylabel("Share of total (%)")
ax.set_ylim(0, 102)
ax.legend(loc="upper left")
save(fig, "weight_concentration")
print("saved")
