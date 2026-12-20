"""사후 메커니즘 분석 보고서 (docs/decision_log.md 2026-12-20, 측정 전 고정). results/acl/ 아래 파일에서만 계산한다.

    python -m analysis.acl_mech
    → results/reports/acl_mech.md, results/tables/mech_{pred,text}.tex, results/figures/acl_figG_predict.pdf

(M) 예측: results/acl/probe/<prefix>.json 의 KL·NLL 차·WikiText PPL 비 ↔ 같은 prefix 의 MATH-500 samp L·CTIR·Δacc.
    M1 (주): q4b 설정들 안에서 Spearman(KL, L) > 0, 단측 순열 p (20,000회). M2: |ρ(KL,L)| − |ρ(Wiki,L)| 설정 부트스트랩.
    M3: 모델 통합 상관(기술).
(T) 텍스트: results/acl/textstats/ 의 특징 + 결과 jsonl 의 정답 여부. P* 정답 샘플에서
    log 추론 문자 비 = log 구간 수 비 + log 평균 구간 길이 비 (평균의 비로 정의해 정확히 더해진다).
모두 사후(post hoc) 탐색이다.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qwer.acl import stats as S  # noqa: E402
from qwer.acl import store  # noqa: E402
from qwer.acl.cells import parse  # noqa: E402

PROBE = ROOT / "results" / "acl" / "probe"
TEXT = ROOT / "results" / "acl" / "textstats"
PERM, BOOT, SEED = 20_000, 10_000, 0
PREDICTORS = (("kl", "trace KL"), ("dnll", "trace ΔNLL"), ("top1_disagree", "top-1 disagree"),
              ("wiki", "Wiki log PPL ratio"), ("d_lp_end", "Δ log p(</think>)"))
OUTCOMES = (("L", "L"), ("ctir", "CTIR"), ("dacc", "Δacc"))


# ---------------------------------------------------------------- 순위 상관
def ranks(x):
    """평균 순위 (동률은 평균)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def perm_p(x, y, n=PERM, seed=SEED):
    """단측(양의 상관) 순열 p = (1 + #{ρ_perm ≥ ρ}) / (1 + n)."""
    rho = spearman(x, y)
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    hits = sum(spearman(x, rng.permutation(y)) >= rho - 1e-12 for _ in range(n))
    return rho, (1 + hits) / (1 + n)


def boot_abs_diff(x1, x2, y, b=BOOT, seed=SEED):
    """|ρ(x1,y)| − |ρ(x2,y)| 와 설정 재표집 95% 구간."""
    x1, x2, y = map(lambda v: np.asarray(v, dtype=float), (x1, x2, y))
    est = abs(spearman(x1, y)) - abs(spearman(x2, y))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if len(set(i)) < 3:
            continue
        a, c = spearman(x1[i], y[i]), spearman(x2[i], y[i])
        if not (math.isnan(a) or math.isnan(c)):
            vals.append(abs(a) - abs(c))
    lo, hi = S.ci(vals)
    return est, lo, hi


# ---------------------------------------------------------------- (M) 예측
def _cell_data(cell_id):
    cell = parse(cell_id)
    recs = store.read(store.cell_path(cell))
    return S.group(recs) if recs else None


def outcomes(prefix):
    cond = _cell_data(f"{prefix}__samp__math500")
    base = _cell_data(f"{prefix.split('__')[0]}__bf16__none__samp__math500")
    if not cond or not base:
        return None
    L = S.length_L(cond, base, b=2000)
    c = S.ctir(cond, base, b=2000)
    acc = lambda d: np.mean([s["correct"] for v in d.values() for s in v])  # noqa: E731
    return {"L": L["L"], "ctir": c["ctir"], "dacc": float(acc(cond) - acc(base))}


def load_probe():
    rows = []
    for f in sorted(PROBE.glob("*.json")):
        r = json.loads(f.read_text())
        o = outcomes(r["prefix"])
        if o is None:
            continue
        a = r["agg"]
        rows.append({"prefix": r["prefix"], "model": r["model"], "kl": a["kl"], "dnll": a["dnll"],
                     "top1_disagree": a["top1_disagree"], "d_lp_end": a["d_lp_end"],
                     "wiki": r["wiki"]["log_ppl_ratio"], "requantized": r.get("requantized"),
                     "cholesky_match": r.get("cholesky_match"), **o})
    return rows


def predict(rows):
    out = {}
    for scope, sel in (("q4b", [r for r in rows if r["model"] == "q4b"]), ("all", rows)):
        res = {"n": len(sel)}
        if len(sel) >= 4:
            for pk, _ in PREDICTORS:
                for ok, _ in OUTCOMES:
                    pairs = [(r[pk], r[ok]) for r in sel if r[pk] is not None and r[ok] is not None]
                    if len(pairs) >= 4:
                        x, y = zip(*pairs)
                        res[(pk, ok)] = perm_p(x, y) + (len(pairs),)
            if all(r["kl"] is not None and r["wiki"] is not None and r["L"] is not None for r in sel):
                res["M2"] = boot_abs_diff([r["kl"] for r in sel], [r["wiki"] for r in sel], [r["L"] for r in sel])
        out[scope] = res
    return out


# ---------------------------------------------------------------- (T) 텍스트
def load_textstats(cell_id):
    model = cell_id.split("__")[0]
    f = TEXT / model / f"{cell_id}.jsonl"
    if not f.exists():
        return None
    feats = {(r["problem_id"], r["sample_idx"]): r for r in store.read(f)}
    data = _cell_data(cell_id)
    if not data:
        return None
    out = {}
    for p, samples in data.items():
        for s in samples:
            ft = feats.get((p, s["sample_idx"]))
            if ft is not None:
                out.setdefault(p, []).append({**s, **ft})
    return out


def _per_problem(d, key):
    return {p: np.mean([s[key] for s in v if s["correct"]]) for p, v in d.items() if any(s["correct"] for s in v)}


def decompose(cond, base, b=BOOT, seed=SEED):
    """P* 정답 샘플: L_chars = L_seg + L_seglen (평균의 비). 반환 dict(각 값과 95% 구간, n, 재검토 표지 밀도)."""
    cc, cb = _per_problem(cond, "think_chars"), _per_problem(base, "think_chars")
    sc, sb = _per_problem(cond, "n_seg"), _per_problem(base, "n_seg")
    probs = sorted(set(cc) & set(cb))
    if len(probs) < S.MIN_PROBLEMS:
        return None
    C = np.array([[cc[p] for p in probs], [cb[p] for p in probs]])
    G = np.array([[sc[p] for p in probs], [sb[p] for p in probs]])
    idx = S.boot_index(len(probs), np.random.default_rng(seed), b)
    lc = np.log(C[0][idx].mean(1) / C[1][idx].mean(1))
    ls = np.log(G[0][idx].mean(1) / G[1][idx].mean(1))
    est_c, est_s = float(np.log(C[0].mean() / C[1].mean())), float(np.log(G[0].mean() / G[1].mean()))

    def dens(d):
        s = [x for v in d.values() for x in v if x["correct"]]
        tc = sum(x["think_chars"] for x in s)
        return 1000 * sum(x["n_reflect"] for x in s) / tc if tc else None

    return {"n": len(probs), "L_chars": (est_c, *S.ci(lc)), "L_seg": (est_s, *S.ci(ls)),
            "L_seglen": (est_c - est_s, *S.ci(lc - ls)), "reflect_per_1k": (dens(cond), dens(base))}


def wrong_finished(cond, base):
    """잘리지 않은 오답(cond)과 BF16 정답(base)의 추론 문자 수·구간 수 평균 (기술)."""
    w = [x for v in cond.values() for x in v if not x["correct"] and not x["truncated"]]
    c = [x for v in base.values() for x in v if x["correct"]]
    if not w or not c:
        return None
    m = lambda s, k: float(np.mean([x[k] for x in s]))  # noqa: E731
    return {"n_wrong": len(w), "think_chars_wrong": m(w, "think_chars"), "n_seg_wrong": m(w, "n_seg"),
            "think_chars_base": m(c, "think_chars"), "n_seg_base": m(c, "n_seg")}


def text_rows():
    rows = []
    for f in sorted(TEXT.glob("*/*.jsonl")):
        if f.stem.count("__") != 4:   # 스모크 등 셀이 아닌 파일
            continue
        cell = parse(f.stem)
        if cell.is_bf16:
            continue
        base_cell = cell.baseline()
        cond, base = load_textstats(cell.id), load_textstats(base_cell.id)
        if not cond or not base:
            continue
        rows.append({"cell": cell.id, "base": base_cell.id, "dec": decompose(cond, base),
                     "wrong": wrong_finished(cond, base) if cell.bench == "aime" else None})
    return rows


# ---------------------------------------------------------------- 출력
def _f(x, d=3, sign=True):
    return "–" if x is None else (f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


def report(rows, pred, trows):
    L = [f"# 사후 메커니즘 분석 / post hoc mechanism analysis",
         f"생성 / generated: {time.strftime('%Y-%m-%d %H:%M')} · 기준: docs/decision_log.md 2026-12-20 (측정 전 고정) · 모두 사후 탐색", ""]
    L += ["## (M) 설정별 예측 변수와 결과", "",
          "| prefix | KL | ΔNLL | top-1 불일치 | Wiki log PPL 비 | Δ log p(</think>) | L | CTIR | Δacc | 재양자화 | Cholesky 일치 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["model"], r["prefix"])):
        L.append(f"| `{r['prefix']}` | {_f(r['kl'], 4, False)} | {_f(r['dnll'])} | {_f(r['top1_disagree'], 3, False)} | "
                 f"{_f(r['wiki'])} | {_f(r['d_lp_end'], 2)} | {_f(r['L'])} | {_f(r['ctir'])} | {_f(r['dacc'])} | "
                 f"{'예' if r['requantized'] else '아니오'} | {r['cholesky_match'] if r['requantized'] else '–'} |")
    for scope, title in (("q4b", "q4b 설정 안 (M1 주 분석)"), ("all", "모델 통합 (M3, 기술)")):
        res = pred.get(scope, {})
        L += ["", f"### Spearman ρ — {title}, 설정 n = {res.get('n', 0)}", "",
              "| 예측 변수 | " + " | ".join(n for _, n in OUTCOMES) + " |", "|---|" + "---|" * len(OUTCOMES)]
        for pk, pn in PREDICTORS:
            cells = []
            for ok, _ in OUTCOMES:
                v = res.get((pk, ok))
                cells.append("–" if v is None else f"{v[0]:+.2f} (p={v[1]:.4f}, n={v[2]})")
            L.append(f"| {pn} | " + " | ".join(cells) + " |")
        if "M2" in res:
            e, lo, hi = res["M2"]
            L.append(f"\nM2: |ρ(KL,L)| − |ρ(Wiki,L)| = {e:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        if scope == "q4b" and ("kl", "L") in res:
            rho, p, n = res[("kl", "L")]
            L.append(f"\n**M1**: ρ(KL, L) = {rho:+.2f}, 단측 순열 p = {p:.4f} (n={n}) → "
                     f"{'지지 / supported' if p < 0.05 and rho > 0 else '미지지 / not supported'}")
    L += ["", "## (T) 텍스트: 추론 길이 = 구간 수 × 구간 길이 (P* 정답 샘플, log 비, 95% CI)", "",
          "| 셀 | n | log 문자 비 | log 구간 수 비 | log 구간 길이 비 | 재검토 표지 /1k자 (Q / BF16) |", "|---|---|---|---|---|---|"]
    for t in trows:
        d = t["dec"]
        if d is None:
            continue
        ci = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"  # noqa: E731
        r1, r2 = d["reflect_per_1k"]
        L.append(f"| `{t['cell']}` | {d['n']} | {ci(d['L_chars'])} | {ci(d['L_seg'])} | {ci(d['L_seglen'])} | "
                 f"{_f(r1, 2, False)} / {_f(r2, 2, False)} |")
    L += ["", "### AIME: 잘리지 않은 오답 vs BF16 정답 (기술)", "",
          "| 셀 | 오답 수 | 추론 문자 (오답) | 구간 수 (오답) | 추론 문자 (BF16 정답) | 구간 수 (BF16 정답) |", "|---|---|---|---|---|---|"]
    for t in trows:
        w = t["wrong"]
        if w:
            L.append(f"| `{t['cell']}` | {w['n_wrong']} | {w['think_chars_wrong']:.0f} | {w['n_seg_wrong']:.1f} | "
                     f"{w['think_chars_base']:.0f} | {w['n_seg_base']:.1f} |")
    return "\n".join(L) + "\n"


def tex_pred(pred):
    res = pred.get("q4b", {})
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Predictor & $\rho$ with $\Lm$ & $\rho$ with CTIR & $\rho$ with $\Delta$acc \\",
             r"\midrule"]
    for pk, pn in PREDICTORS:
        vals = []
        for ok, _ in OUTCOMES:
            v = res.get((pk, ok))
            vals.append("--" if v is None else f"${v[0]:+.2f}$")
        lines.append(pn.replace("</think>", r"\texttt{</think>}").replace("Δ", r"$\Delta$") + " & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def tex_text(trows):
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Cell & $|P^*|$ & chars & segments & segment length \\", r"\midrule"]
    for t in trows:
        d = t["dec"]
        if d is None or "__samp__" not in t["cell"]:
            continue
        name = t["cell"].replace("__samp", "").replace("_", r"\_")
        f = lambda v: f"${v[0]:+.2f}$ [{v[1]:+.2f}, {v[2]:+.2f}]"  # noqa: E731
        lines.append(f"\\texttt{{{name}}} & {d['n']} & {f(d['L_chars'])} & {f(d['L_seg'])} & {f(d['L_seglen'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def figure(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = [r for r in rows if r["kl"] is not None and r["L"] is not None]
    if len(pts) < 3:
        return False
    colors = {"q4b": "#2a6fdb", "q4h": "#e07b39", "r1q7": "#3a9e5f", "r1q1": "#8e5ec8", "q3r1": "#c94a4a"}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, (pk, xl) in zip(axs, (("kl", "KL(BF16 ‖ quantized) on own traces"), ("wiki", "WikiText log PPL ratio"))):
        for m in sorted({r["model"] for r in pts}):
            s = [r for r in pts if r["model"] == m and r[pk] is not None]
            ax.scatter([r[pk] for r in s], [r["L"] for r in s], s=28, color=colors.get(m, "#555"), label=m,
                       edgecolor="white", linewidth=1.5, zorder=3)
        ax.axhline(0, color="#999", lw=0.8, zorder=1)
        ax.set_xlabel(xl, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("L on MATH-500 (log ratio)", fontsize=8)
    axs[1].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def main():
    rows, trows = load_probe(), text_rows()
    pred = predict(rows)
    (ROOT / "results" / "reports" / "acl_mech.md").write_text(report(rows, pred, trows))
    (ROOT / "results" / "tables" / "mech_pred.tex").write_text(tex_pred(pred))
    (ROOT / "results" / "tables" / "mech_text.tex").write_text(tex_text(trows))
    figure(rows, ROOT / "results" / "figures" / "acl_figG_predict.pdf")
    print(ROOT / "results" / "reports" / "acl_mech.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
