"""사후 메커니즘 분석 보고서 (docs/decision_log.md 2026-12-20, 측정 전 고정). results/acl/ 아래 파일에서만 계산한다.

    python -m analysis.acl_mech
    → results/reports/acl_mech.md, results/tables/mech_{pred,text}.tex, results/figures/acl_figG_predict.pdf, acl_figH_decomp.pdf

(M) 예측: results/acl/probe/<prefix>.json 의 KL·NLL 차·WikiText PPL 비 ↔ 같은 prefix 의 MATH-500 samp L·CTIR·Δacc.
    M1 (주): q4b 설정들 안에서 Spearman(KL, L) > 0, 단측 순열 p (20,000회). M2: |ρ(KL,L)| − |ρ(Wiki,L)| 설정 부트스트랩.
    M3: 모델 통합 상관(기술).
(T) 텍스트: results/acl/textstats/ 의 특징 + 결과 jsonl 의 정답 여부. P* 정답 샘플에서
    log 추론 문자 비 = log 구간 수 비 + log 평균 구간 길이 비 (평균의 비로 정의해 정확히 더해진다).
모두 사후(post hoc) 탐색이다.
"""
import json
from functools import lru_cache
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calibinfl.acl import stats as S  # noqa: E402
from calibinfl.acl import store  # noqa: E402
from calibinfl.acl.cells import parse  # noqa: E402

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
        if is_dev4(r["prefix"]) or is_late_prefix(r["prefix"]):
            continue
        o = outcomes(r["prefix"])
        if o is None:
            continue
        a = r["agg"]
        rows.append({"prefix": r["prefix"], "model": r["model"], "kl": a["kl"], "dnll": a["dnll"],
                     "top1_disagree": a["top1_disagree"], "d_lp_end": a["d_lp_end"],
                     "wiki": r["wiki"]["log_ppl_ratio"], "requantized": r.get("requantized"),
                     "cholesky_match": r.get("cholesky_match"), **o})
    return rows


# Deviation 3 (2026-12-20) 셀(혼합 보정, RTN)은 M1 을 정한 뒤 생긴 설정이라 M1·M2·M3 에 넣지 않는다(기술 범위 "all+" 에만).
DEV3_CALIB = ("mix25", "mix50", "mix75", "rtn")
# 2차 연구(Deviation 3)의 T1 셀: 양자화 모델 r1q7__w3__wiki 는 AIME(P1) 용으로 먼저 있었지만, 이 분석의 결과 변수인
# MATH-500 samp 셀은 Deviation 3 에서 처음 생겼다. 캡션·부록 A 의 "2차 연구 설정 제외"와 맞추려고 함께 뺀다
# (2026-12-28 수정 전에는 mix·RTN 만 빠져 '모델 통합' n 이 20 이었다; 수정 후 19. q4b 안의 M1(n=12)은 그대로).
DEV3_PREFIX = ("r1q7__w3__wiki",)


def is_dev3(prefix):
    return prefix.split("__")[2] in DEV3_CALIB or prefix in DEV3_PREFIX


# Deviation 4 (2026-12-28) 셀은 analysis/acl_dev4.py 에서만 쓴다. 이 파일의 표·그림(M 분석의 all+ 포함)에는 넣지 않아
# 새 결과가 들어와도 기존 산출물이 바뀌지 않게 한다.
DEV4_CALIB = ("r1trace", "wikithink", "human", "selfchat")
DEV4_PREFIX = ("q4b__w4__wiki",)
DEV4_BENCH = ("gsm8k", "gpqa")


def is_dev4(prefix, bench=None):
    calib = prefix.split("__")[2].split("_s")[0]
    return calib in DEV4_CALIB or prefix in DEV4_PREFIX or bench in DEV4_BENCH


# Deviation 5 (2026-12-28)도 같은 원칙: plan.yaml 의 P6 이후 등급에만 있는 셀·설정은 이 파일(과 acl_reanalysis)에 넣지 않는다.
# 셀 단위(greedy draw 1·2 처럼 기존 설정의 새 디코딩)와 설정 단위(AWQ, R1-7B draw 1 처럼 새 양자화 모델)를 나눠 본다.
LATE_TIERS = ("P6", "P7", "P8", "P9", "P10", "P11", "P12", "P15", "P16")   # P12 = Deviation 6 (11절), P15 = Deviation 9 (14절), P16 = Deviation 10 (15절)


@lru_cache(maxsize=None)
def _late_sets():
    from calibinfl.acl.cells import plan

    p = plan()
    groups = {**p["tiers"], **p.get("conditional", {})}
    early = {c for k, v in groups.items() if k not in LATE_TIERS for c in v}
    late = {c for k in LATE_TIERS for c in groups.get(k, [])} - early
    early_pre = {c.rsplit("__", 2)[0] for c in early}
    return frozenset(late), frozenset({c.rsplit("__", 2)[0] for c in late} - early_pre)


def is_late_cell(cell_id):
    return cell_id in _late_sets()[0]


def is_late_prefix(prefix):
    return prefix in _late_sets()[1]


def predict(rows):
    out = {}
    base = [r for r in rows if not is_dev3(r["prefix"])]
    for scope, sel in (("q4b", [r for r in base if r["model"] == "q4b"]), ("all", base), ("all+", rows)):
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
        if cell.is_bf16 or is_dev4(cell.prefix, cell.bench) or is_late_cell(cell.id):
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
    for scope, title in (("q4b", "q4b 설정 안 (M1 주 분석)"), ("all", "모델 통합 (M3, 기술)"),
                         ("all+", "Deviation 3 설정 포함 (기술)")):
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


MODEL_LABEL = {"q4b": "Qwen3-4B-T", "q4h": "Qwen3-4B-H", "r1q7": "R1-7B", "r1q1": "R1-1.5B", "q3r1": "R1-8B"}
MODEL_COLOR = {"q4b": "#257de0", "q4h": "#f47230"}            # dataviz 기본 슬롯 1·2; R1 계열은 회색 + 직접 라벨
CALIB_MARKER = {"self": "o", "wiki": "^", "numina": "D", "cl": "s"}
CALIB_LABEL = {"self": "self", "wiki": "WikiText", "numina": "NuminaMath", "cl": "self, KL-weighted"}
TEXT2 = "#666666"


def _signed(x, nd=2):
    return f"{x:+.{nd}f}".replace("-", "\u2212")


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "axes.edgecolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
    return plt


def _calib(prefix):
    """prefix → (보정 데이터, 시드, 정밀도). 예: q4b__w3__wiki_s1 → ("wiki", 1, "w3")."""
    _, prec, cal = prefix.split("__")
    name, _, seed = cal.partition("_s")
    return name, int(seed or 0), prec


def _pct_ticks(ax, lo, hi, ticks=(-0.1, 0.0, 0.25, 0.5, 1.0, 1.5)):
    import math

    keep = [t for t in ticks if lo <= math.log(1 + t) <= hi]
    ax.set_yticks([math.log(1 + t) for t in keep],
                  [f"{100 * t:+.0f}%".replace("-", "\u2212") if t else "0" for t in keep])


def figure(rows, path):
    """사후 (M): 설정별 L 대 두 예측 변수. 왼쪽 teacher-forced KL(BF16‖Q)(로그축), 오른쪽 WikiText log PPL 비.
    색 = 모델(q4b 파랑, q4h 주황, R1 계열 회색 + 직접 라벨), 모양 = 보정 데이터, 속 빈 기호 = 보정 시드 ≥ 1.
    같은 모델·시드의 self→wiki 를 가는 선으로 잇는다. 모서리에 Spearman ρ (q4b 안; 전체)."""
    pts = [r for r in rows if r["kl"] is not None and r["L"] is not None and r["wiki"] is not None
           and not is_dev3(r["prefix"])]  # Deviation 3 설정은 M 분석 밖 (2차 확증 표에서 따로 보고)
    if len(pts) < 3:
        return False
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(3.03, 2.45), sharey=True)   # ACL 단 폭(7.7 cm) 그대로: 축소 없이 글자 크기 유지
    ys = [r["L"] for r in pts]
    lo, hi = min(ys + [0]) - 0.08, max(ys) + 0.12
    for ax, pk, xl in ((axs[0], "kl", "KL(BF16 \u2016 quantized)\non own traces (log)"), (axs[1], "wiki", "WikiText-2\nlog PPL ratio")):
        ax.axhline(0, color="#9a9a9a", lw=0.7, zorder=0)
        by = {}
        for r in pts:
            cal, seed, prec = _calib(r["prefix"])
            by[(r["model"], cal, seed, prec)] = r
        for (m, cal, seed, prec), r in by.items():
            if cal == "self" and prec == "w3" and (m, "wiki", seed, prec) in by:
                w = by[(m, "wiki", seed, prec)]
                ax.plot([r[pk], w[pk]], [r["L"], w["L"]], color=MODEL_COLOR.get(m, "#b0b0b0"), lw=1.0, alpha=0.8,
                        zorder=1)
        for (m, cal, seed, prec), r in by.items():
            col = MODEL_COLOR.get(m, "#8c8c8c")
            ax.scatter([r[pk]], [r["L"]], marker=CALIB_MARKER.get(cal, "o"), s=22 if prec == "w3" else 14,
                       facecolor=col if seed == 0 else "white", edgecolor=col, linewidth=1.0, zorder=3)
            if pk == "wiki" and (prec == "w4" or (m not in MODEL_COLOR and cal != "numina" or m == "r1q1")):
                tag = (MODEL_LABEL[m] + " " if m not in MODEL_COLOR else "") + ("W4" if prec == "w4" else "")
                # R1-7B W4 는 R1-7B W3-self 라벨과 겹쳐서 가로선 아래에 쓴다
                below = m == "r1q7" and prec == "w4"
                ax.annotate(tag.strip(), (r[pk], r["L"]), xytext=(3, -5) if below else (4, 0), textcoords="offset points",
                            fontsize=6, color=TEXT2, va="top" if below else "center")
        if pk == "kl":
            ax.set_xscale("log")
        ax.set_xlabel(xl, color=TEXT2)
        q = [r for r in pts if r["model"] == "q4b" and not is_dev3(r["prefix"])]
        rq, ra = spearman([r[pk] for r in q], [r["L"] for r in q]), spearman([r[pk] for r in pts], [r["L"] for r in pts])
        # 패널 안 짧은 세 줄(n 은 캡션에): 긴 한 줄은 옆 패널과 겹쳤다
        # 오른쪽 패널은 좁아서 네 줄로 (한 줄짜리 'Qwen3-4B-T −0.66' 이 Qwen3-4B-H 점과 겹쳤다)
        txt = (f"Spearman \u03c1\nQwen3-4B-T {_signed(rq)}\nall {_signed(ra)}" if pk == "kl"
               else f"Spearman \u03c1\nQwen3-4B-T\n{_signed(rq)}\nall {_signed(ra)}")
        ax.text(0.03 if pk == "kl" else 0.97, 0.80 if pk == "kl" else 0.98, txt,
                transform=ax.transAxes, va="top", ha="left" if pk == "kl" else "right", fontsize=6.3, color="#191919",
                linespacing=1.15)
    axs[0].set_ylim(lo, hi)
    _pct_ticks(axs[0], lo, hi)
    axs[0].set_ylabel("L vs BF16 (MATH-500)", color=TEXT2)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", ms=4, mfc=c, mec=c) for c in MODEL_COLOR.values()]
    h += [Line2D([], [], ls="", marker="o", ms=4, mfc="#8c8c8c", mec="#8c8c8c")]
    lab = [MODEL_LABEL[m] for m in MODEL_COLOR] + ["R1 family"]
    h += [Line2D([], [], ls="", marker=CALIB_MARKER[c], ms=3.5, mfc="#4d4d4d", mec="#4d4d4d") for c in CALIB_MARKER]
    lab += [CALIB_LABEL[c] for c in CALIB_MARKER]
    h += [Line2D([], [], ls="", marker="o", ms=3.5, mfc="white", mec="#4d4d4d")]
    lab += ["calibration draw \u2265 1"]
    fig.legend(h, lab, frameon=False, fontsize=6.2, loc="upper center", ncol=3, handletextpad=0.2,
               columnspacing=0.8, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(pad=0.3, w_pad=0.5, rect=(0, 0, 1, 0.78))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return True


DECOMP_ROWS = [  # (셀, 표시 이름). R1-8B 는 재검토 표지가 없어 분해가 정의되지 않으므로 뺀다 (캡션에 밝힘).
    ("q4b__w4__self__samp__math500", "Qwen3-4B-T  W4-self"),
    ("q4b__w3__self__samp__math500", "W3-self"),
    ("q4b__w3__self_s1__samp__math500", "W3-self, draw 1"),
    ("q4b__w3__cl__samp__math500", "W3-cl"),
    ("q4b__w3__wiki__samp__math500", "W3-wiki"),
    ("q4b__w3__wiki_s1__samp__math500", "W3-wiki, draw 1"),
    ("q4b__w3__wiki__greedy__math500", "W3-wiki, greedy"),
    ("q4h__w3__self__samp__math500", "Qwen3-4B-H  W3-self"),
    ("q4h__w3__wiki__samp__math500", "W3-wiki"),
    ("r1q7__w3__self__samp__math500", "R1-7B  W3-self"),
    ("r1q7__w3__numina__samp__math500", "W3-numina"),
    ("r1q7__w3__wiki__samp__math500", "W3-wiki"),
    ("r1q1__w3__numina__samp__math500", "R1-1.5B  W3-numina"),
]


def figure_decomp(trows, path):
    """사후 (T): P* 정답 샘플의 추론 문자 수 log 비 = 구간 수 log 비 + 평균 구간 길이 log 비 (항등식).
    행마다 두 막대(구간 수 진회색, 구간 길이 연회색, 0 에서 시작)와 합 ◆ + 95% CI. x 는 배율 눈금."""
    import math

    by = {r["cell"]: r["dec"] for r in trows if r["dec"]}
    rows = [(c, n, by[c]) for c, n in DECOMP_ROWS if c in by]
    if len(rows) < 3:
        return False
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.03, 2.75))
    ys = list(range(len(rows)))[::-1]
    gap = {}
    for y, (c, n, d) in zip(ys, rows):
        ax.barh(y + 0.17, d["L_seg"][0], height=0.3, color="#4d4d4d", lw=0, label="segment count" if y == ys[0] else None)
        ax.barh(y - 0.17, d["L_seglen"][0], height=0.3, color="#c4c4c4", lw=0,
                label="mean segment length" if y == ys[0] else None)
        e, l, h = d["L_chars"]
        ax.errorbar([e], [y], xerr=[[e - l], [h - e]], fmt="D", ms=3.2, color="#191919",
                    mec="white", mew=0.5, elinewidth=0.9, capsize=0, zorder=3,
                    label="reasoning length (sum)" if y == ys[0] else None)
    for i in range(1, len(rows)):
        if rows[i][0].split("__")[0] != rows[i - 1][0].split("__")[0]:
            ax.axhline(ys[i] + 0.5, color="#e0e0e0", lw=0.6)
    ax.axvline(0, color="#9a9a9a", lw=0.7)
    ax.set_yticks(ys, [n for _, n, _ in rows], fontsize=6.5)
    ticks = [0.6, 1, 1.5, 2, 3, 4]
    vals = [v for _, _, d in rows for k in ("L_seg", "L_seglen", "L_chars") for v in d[k]]
    lo, hi = min(vals) - 0.05, max(vals) + 0.05
    keep = [t for t in ticks if lo <= math.log(t) <= hi]
    ax.set_xticks([math.log(t) for t in keep], [f"\u00d7{t:g}" for t in keep])
    ax.set_xlim(lo, hi)
    ax.set_xlabel("ratio vs BF16, solved problems (log)", color=TEXT2)
    h, lab = ax.get_legend_handles_labels()   # 그림 위 바깥에 (안에 두면 막대와 겹친다)
    fig.legend(h, lab, frameon=False, fontsize=6.3, loc="upper center", ncol=2, handlelength=1.2,
               bbox_to_anchor=(0.55, 1.0), columnspacing=1.0)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return True


# ---- 사후 (2026-12-20, 2차 리뷰 대응): 난이도별 길이 변화와 정확도 변화 ----
# 질문: 길이 증가가 '손상된 모델이 어려운 문제에서 헤매기 때문'인가? MATH-500 level(1–5)별로 L(P*)과 Δacc 를 본다.
# 정확도가 거의 그대로인 쉬운 level 에서도 길이가 같은 만큼 늘면, 증가는 손상 정도를 따라가지 않는다.
LEVEL_CELLS = [("q4b__w3__wiki__samp__math500", r"\qwen{} W3-wiki, samp."),
               ("q4b__w3__wiki__greedy__math500", r"\qwen{} W3-wiki, greedy"),
               ("q4b__w3__self__samp__math500", r"\qwen{} W3-self, samp."),
               ("q4h__w3__wiki__samp__math500", r"\qwenh{} W3-wiki, samp."),
               ("r1q7__w3__wiki__samp__math500", r"\rone{} W3-wiki, samp.")]


def _levels():
    f = ROOT / "configs" / "acl" / "math500_levels.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def by_level():
    lv = _levels()
    if lv is None:
        return []
    out = []
    for cid, name in LEVEL_CELLS:
        m, prec, cal, dec, bench = cid.split("__")
        q, b = _cell_data(cid), _cell_data(f"{m}__bf16__none__{dec}__{bench}")
        if not q or not b:
            continue
        row = {"cell": cid, "name": name, "levels": {}}
        for k in range(1, 6):
            qq = {p: v for p, v in q.items() if lv.get(p) == k}
            bb = {p: v for p, v in b.items() if lv.get(p) == k}
            acc = lambda d: float(np.mean([s["correct"] for v in d.values() for s in v]))  # noqa: E731
            r = S.length_L(qq, bb)
            row["levels"][k] = {"L": r.get("L"), "lo": r.get("lo"), "hi": r.get("hi"), "n": r.get("n"),
                                "acc_b": acc(bb), "acc_q": acc(qq)}
        out.append(row)
    return out


def label_rho(rows):
    """q4b M1 설정에서 '보정원이 WikiText 인가'(0/1) 하나만으로 얻는 Spearman ρ (KL 의 비교 기준)."""
    q = [r for r in rows if r["model"] == "q4b" and r["L"] is not None and r["kl"] is not None
         and not is_dev3(r["prefix"])]
    if len(q) < 3:
        return None
    lab = [1.0 if _calib(r["prefix"])[0] == "wiki" else 0.0 for r in q]
    return spearman(lab, [r["L"] for r in q]), len(q)


def tex_level(lrows):
    def pct(x):
        if x is None:
            return "--"
        v = round(100 * (math.exp(x) - 1))
        return f"$-${-v}" if v < 0 else f"+{v}"
    t = [r"% generated by analysis/acl_mech.py (by_level); do not edit", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r"MATH level & 1 & 2 & 3 & 4 & 5 \\", r"\midrule"]
    for r in lrows:
        t.append(r["name"] + " & " + " & ".join(
            f"{pct(r['levels'][k]['L'])} ({100 * (r['levels'][k]['acc_q'] - r['levels'][k]['acc_b']):+.0f})".replace("(-", "($-$")
            for k in range(1, 6)) + r" \\")
    t += [r"\midrule", r"Problems & " + " & ".join(
        str(sum(1 for v in (_levels() or {}).values() if v == k)) for k in range(1, 6)) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
    return "\n".join(t) + "\n"


def main():
    rows, trows = load_probe(), text_rows()
    pred = predict(rows)
    (ROOT / "results" / "reports" / "acl_mech.md").write_text(report(rows, pred, trows))
    (ROOT / "results" / "tables" / "mech_pred.tex").write_text(tex_pred(pred))
    (ROOT / "results" / "tables" / "mech_text.tex").write_text(tex_text(trows))
    lrows = by_level()
    if lrows:
        (ROOT / "results" / "tables" / "mech_level.tex").write_text(tex_level(lrows))
        with open(ROOT / "results" / "reports" / "acl_mech.md", "a", encoding="utf-8") as f:
            f.write("\n## 난이도별 (사후, 2차 리뷰 대응): exp(L)−1 [95% CI] (Δacc pt)\n\n| 셀 | L1 | L2 | L3 | L4 | L5 |\n|---|---|---|---|---|---|\n")
            for r in lrows:
                cells = []
                for k in range(1, 6):
                    x = r["levels"][k]
                    e = (lambda v: "–" if v is None else f"{100 * (math.exp(v) - 1):+.0f}%")  # noqa: E731
                    cells.append(f"{e(x['L'])} [{e(x['lo'])}, {e(x['hi'])}] ({100 * (x['acc_q'] - x['acc_b']):+.0f}), n={x['n']}")
                f.write(f"| `{r['cell']}` | " + " | ".join(cells) + " |\n")
            lr = label_rho(rows)
            if lr:
                f.write(f"\n보정원 라벨(WikiText=1)만으로 Spearman ρ(label, L) = {lr[0]:+.2f} (q4b 설정 n={lr[1]}).\n")
    figure(rows, ROOT / "results" / "figures" / "acl_figG_predict.pdf")
    figure_decomp(trows, ROOT / "results" / "figures" / "acl_figH_decomp.pdf")
    print(ROOT / "results" / "reports" / "acl_mech.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
