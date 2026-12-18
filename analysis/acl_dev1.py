"""Deviation 1 보고서 (docs/preregistration_acl.md 6절): results/acl/<model>/*.jsonl 에서만 계산한다.

    python analysis/acl_dev1.py [--allow-incomplete]
    → results/reports/acl_dev1.md, results/tables/dev1_{confirm,metrics,noise}.tex, results/figures/acl_figC_temp.pdf

확증 검정: q4b MATH-500 2×2 의 D(디코딩), C(calibration), I(상호작용), Holm(α=0.05).
그 밖의 모든 값은 탐색적이다. launch.sh 가 등급이 끝날 때마다 acl_report.py 와 함께 돈다.
"""
import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qwer.acl import stats as S  # noqa: E402
from qwer.acl.cells import Cell, tier_cells  # noqa: E402

sys.path.insert(0, str(ROOT / "analysis"))
from acl_report import load_cells  # noqa: E402

V_EN = S.VERDICT_EN
CONFIRM_CELLS = {"bf_s": ("bf16", "none", "samp"), "bf_g": ("bf16", "none", "greedy"),
                 "self_s": ("w3", "self", "samp"), "self_g": ("w3", "self", "greedy"),
                 "wiki_s": ("w3", "wiki", "samp"), "wiki_g": ("w3", "wiki", "greedy")}
NOISE = {"samp2": "samp", "greedy2": "greedy"}   # 잡음 기준선: rep2 디코딩 → 비교할 원래 디코딩
TEMPS = {"t03": 0.3, "samp": 0.6, "t10": 1.0}


def all_cells():
    seen, out = set(), []
    for t in ("P0", "P1", "P2", "P1_fallback"):
        for c in tier_cells(t):
            if c.id not in seen:
                seen.add(c.id)
                out.append(c)
    return out


def _data(loaded, cell, allow):
    d = loaded.get(cell.id)
    if d is None or d["n"] == 0 or not (d["complete"] or allow):
        return None
    return d["data"]


def reference(cell):
    """비교 기준: 잡음 기준선(rep2)은 같은 모델의 원래 디코딩 BF16, 그 밖은 같은 디코딩의 BF16."""
    if cell.is_bf16 and cell.decoding in NOISE:
        return Cell(cell.model, "bf16", "none", NOISE[cell.decoding], cell.bench)
    return None if cell.is_bf16 else cell.baseline()


def compare(cond, base, bench):
    """한 쌍(조건, 기준)의 모든 Deviation 1 지표."""
    L = S.length_L(cond, base)
    out = {"L": L, "verdict": S.verdict_dev1(L), "ctir": S.ctir(cond, base), "plr": S.problem_log_ratio(cond, base),
           "trunc": S.paired_rate_diff(cond, base, "truncated"), "trunc_c": S.rate(cond, "truncated"),
           "trunc_b": S.rate(base, "truncated"), "km_c": S.km_median(cond), "km_b": S.km_median(base),
           "med_ratio": S.problem_median_ratio(cond, base), "loop_c": S.rate(cond, "loop"), "loop_b": S.rate(base, "loop"),
           "loop_dec": S.loop_decomposition(cond, base), "acc": S.paired_accuracy(cond, base)}
    if L.get("boots") is not None:
        out["ci90"] = S.ci90(L["boots"])
    if bench == "math500":
        out["redline"] = S.redline_loss(cond, base)
    return out


def analyse(loaded, allow):
    res = {"confirm": None, "confirm_ctir": None, "pairs": [], "missing_confirm": []}
    cd = {}
    for k, (prec, cal, dec) in CONFIRM_CELLS.items():
        c = Cell("q4b", prec, cal, dec, "math500")
        cd[k] = _data(loaded, c, allow)
        if cd[k] is None:
            res["missing_confirm"].append(c.id)
    if not res["missing_confirm"]:
        res["confirm"] = S.confirmatory(cd)
        res["confirm_ctir"] = S.confirmatory_ctir(cd)   # 탐색적: 같은 대비를 CTIR(전체 샘플) 척도로
    for cid, d in loaded.items():
        c = d["cell"]
        ref = reference(c)
        if ref is None:
            continue
        cond, base = _data(loaded, c, allow), _data(loaded, ref, allow)
        if cond is None or base is None:
            continue
        res["pairs"].append({"cell": c, "ref": ref, "noise": c.is_bf16, "m": compare(cond, base, c.bench),
                             "no_text": not all(s.get("text_saved") for v in cond.values() for s in v)})
    return res


def _pct(x, nd=1):
    return "–" if x is None else f"{100 * x:+.{nd}f}%"


def _ci_pct(r, key):
    if not r or r.get(key) is None:
        return "–"
    return f"{100 * r[key]:+.1f}% [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]"


def _L_pct(L):
    if not L or L.get("L") is None:
        return "–"
    e = lambda x: 100 * (math.exp(x) - 1)  # noqa: E731
    return f"{e(L['L']):+.1f}% [{e(L['lo']):+.1f}, {e(L['hi']):+.1f}]"


def _km(x):
    return "≥32768" if x is None else f"{x:.0f}"


def _confirm_lines(conf):
    L = []
    for m in conf["methods"]:
        L.append(f"- 방식 / method `{m}`" + (f" (6셀 공통 정답 문제 {conf['n_common6']}개)" if m == "common6" else
                                            " (대비별 쌍 집합: D 4셀, C 3셀, I 6셀)"))
        for k, name in (("D", "디코딩 주효과 / decoding"), ("C", "calibration 주효과 / calibration"),
                        ("I", "상호작용 / interaction")):
            r = conf[m][k]
            if r["est"] is None:
                L.append(f"  - **{k}** {name}: 문제 부족(n={r['n']}) / too few problems")
                continue
            rej = r.get("holm_reject")
            hs = ("Holm 미실시(다른 대비 계산 불가) / Holm not run" if rej is None else
                  "기각 / reject H0" if rej else "기각 못 함 / not rejected")
            L.append(f"  - **{k}** {name}: {r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}], p={r['p']:.4f}, n={r['n']} → Holm: {hs}")
    if "agree" in conf:
        L.append(f"- 두 방식의 Holm 결론 {'일치' if conf['agree'] else '불일치 — 그대로 보고'} / "
                 f"methods {'agree' if conf['agree'] else 'disagree'}")
    return L


def write_markdown(res, path, allow):
    L = ["# Deviation 1 보고서 / Deviation 1 report", "",
         f"생성 / generated: {time.strftime('%Y-%m-%d %H:%M')} · 기준: docs/preregistration_acl.md 6절 · 원자료: results/acl/*/*.jsonl", ""]
    if allow:
        L += ["> **주의**: `--allow-incomplete` — 미완료 셀 포함, 확정 아님.", ""]
    L += ["## 확증 검정 / Confirmatory tests (q4b, MATH-500)", ""]
    if res["confirm"] is None:
        L.append("필요한 셀 미완료 / required cells incomplete: " + ", ".join(f"`{c}`" for c in res["missing_confirm"]))
    else:
        L += _confirm_lines(res["confirm"])
    if res.get("confirm_ctir"):
        L += ["", "### 같은 대비의 CTIR 척도 (탐색적, 따로 Holm) / Same contrasts on the CTIR scale (exploratory)", "",
              "L(정답 샘플)과 달리 루프·잘림이 포함된 전체 샘플 평균 토큰의 log 비. Lian et al. 의 CTIR 과 같은 척도.", ""]
        for k, name in (("D", "디코딩"), ("C", "calibration"), ("I", "상호작용")):
            r = res["confirm_ctir"][k]
            if r["est"] is None:
                L.append(f"- **{k}** {name}: 문제 부족(n={r['n']})")
                continue
            L.append(f"- **{k}** {name}: {r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}], p={r['p']:.4f}, n={r['n']} → "
                     f"Holm(탐색적): {'기각' if r['holm_reject'] else '기각 못 함'}")
    L += ["", "## 탐색적 지표 / Exploratory metrics", "",
          "noise floor 행 = BF16 반복(rep2) 대 BF16. 루프 지표가 '–' 인 셀은 텍스트 저장 이전 기록(루프 지표 없음).", "",
          "| 셀 / cell | 기준 / ref | exp(L)−1 [95%] | 판정(TOST) | CTIR [95%] | 문제별 log비 | 잘림 c/b (Δ) | KM 중앙값 c/b "
          "| 중앙값 비 | 루프 c/b | 루프·잘림 몫 | Δacc | 손실/이득 |", "|" + "---|" * 13]
    for p in sorted(res["pairs"], key=lambda x: (not x["noise"], x["cell"].model, x["cell"].bench, x["cell"].id)):
        m, c = p["m"], p["cell"]
        name = ("noise floor: " if p["noise"] else "") + f"`{c.id}`" + (" (루프 지표 없음)" if p["no_text"] else "")
        ld, rl, plr = m["loop_dec"], m.get("redline"), m["plr"]
        plr_s = "–" if plr["est"] is None else f"{plr['est']:+.3f}"
        med_s = "–" if m["med_ratio"] is None else f"{m['med_ratio']:.3f}"
        share_s = "–" if not ld or ld["share"] is None else f"{100 * ld['share']:.0f}%"
        rl_s = "–" if not rl or rl["loss"] is None else f"{100 * rl['loss']:.1f}/{100 * rl['gain']:.1f}%"
        L.append(f"| {name} | `{p['ref'].id}` | {_L_pct(m['L'])} | {m['verdict']} / {V_EN[m['verdict']]} | "
                 f"{_ci_pct(m['ctir'], 'ctir')} | {plr_s} | "
                 f"{_pct(m['trunc_c'])}/{_pct(m['trunc_b'])} ({_pct(m['trunc']['diff'])}) | {_km(m['km_c'])}/{_km(m['km_b'])} | "
                 f"{med_s} | {_pct(m['loop_c'])}/{_pct(m['loop_b'])} | {share_s} | {_ci_pct(m['acc'], 'diff')} | {rl_s} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def _tex(s):
    return s.replace("_", r"\_")


def write_tex(res, tdir):
    tdir.mkdir(parents=True, exist_ok=True)
    t = [r"\begin{tabular}{llrrrl}", r"\toprule", r"Set & Test & Estimate [95\% CI] & $p$ & $n$ & Holm \\", r"\midrule"]
    if res["confirm"]:
        for m in res["confirm"]["methods"]:
            for k, name in (("D", "decoding"), ("C", "calibration"), ("I", "interaction")):
                r = res["confirm"][m][k]
                if r["est"] is None:
                    t.append(f"{m} & {name} & -- & -- & {r['n']} & -- \\\\")
                    continue
                hr = r.get("holm_reject")
                t.append(f"{m} & {name} & ${r['est']:+.3f}$ [{r['lo']:+.3f}, {r['hi']:+.3f}] & {r['p']:.4f} & {r['n']} & "
                         f"{'--' if hr is None else 'reject' if hr else 'not rejected'} \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "dev1_confirm.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    for fname, noise in (("dev1_metrics.tex", False), ("dev1_noise.tex", True)):
        rows = [r"\begin{tabular}{lrrrrrrl}", r"\toprule",
                r"Cell & $\exp(L)-1$ [95\% CI] & CTIR (\%) & Trunc.\ $\Delta$ (pt) & Loop (\%) & $\Delta$acc (pt) "
                r"& Loss/Gain (\%) & Verdict \\",
                r"\midrule"]
        for p in res["pairs"]:
            if p["noise"] != noise:
                continue
            m = p["m"]
            L = m["L"]
            el = "--" if L.get("L") is None else (
                f"{100 * (math.exp(L['L']) - 1):+.1f} [{100 * (math.exp(L['lo']) - 1):+.1f}, {100 * (math.exp(L['hi']) - 1):+.1f}]")
            ct = "--" if m["ctir"]["ctir"] is None else f"{100 * m['ctir']['ctir']:+.1f}"
            tr = "--" if m["trunc"]["diff"] is None else f"{100 * m['trunc']['diff']:+.1f}"
            lp = "--" if m["loop_c"] is None else f"{100 * m['loop_c']:.1f}"
            ac = "--" if m["acc"]["diff"] is None else f"{100 * m['acc']['diff']:+.1f}"
            rl = m.get("redline")
            lg = "--" if not rl or rl["loss"] is None else f"{100 * rl['loss']:.1f}/{100 * rl['gain']:.1f}"
            rows.append(f"{_tex(p['cell'].id)} & {el} & {ct} & {tr} & {lp} & {ac} & {lg} & {V_EN[m['verdict']]} \\\\")
        rows += [r"\bottomrule", r"\end{tabular}"]
        (tdir / fname).write_text("\n".join(rows) + "\n", encoding="utf-8")


def fig_temp(res, path):
    """Fig C: q4b MATH-500 W3-self, 온도별 exp(L)-1, CTIR, 루프율."""
    pts = {}
    for p in res["pairs"]:
        c = p["cell"]
        if c.model == "q4b" and c.bench == "math500" and c.quant_key == "w3/self" and c.decoding in TEMPS:
            pts[TEMPS[c.decoding]] = p["m"]
    if len(pts) < 2:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = sorted(pts)
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.4))
    for key, lab in (("L", r"$\exp(L)-1$"), ("ctir", "CTIR")):
        ys, lo, hi = [], [], []
        for t in ts:
            r = pts[t][key]
            v = r.get("L") if key == "L" else r.get("ctir")
            f = (lambda x: 100 * (math.exp(x) - 1)) if key == "L" else (lambda x: 100 * x)
            ys.append(None if v is None else f(v))
            lo.append(None if v is None else f(v) - f(r["lo"]))
            hi.append(None if v is None else f(r["hi"]) - f(v))
        ok = [i for i, y in enumerate(ys) if y is not None]
        ax[0].errorbar([ts[i] for i in ok], [ys[i] for i in ok], yerr=[[lo[i] for i in ok], [hi[i] for i in ok]],
                       marker="o", capsize=3, label=lab)
    ax[0].axhline(0, color="0.6", lw=0.8)
    ax[0].set_xlabel("temperature")
    ax[0].set_ylabel("length change vs BF16 (%)")
    ax[0].legend(frameon=False, fontsize=8)
    lr = [(t, pts[t]["loop_c"]) for t in ts if pts[t]["loop_c"] is not None]
    if lr:
        ax[1].plot([t for t, _ in lr], [100 * v for _, v in lr], marker="o")
    ax[1].set_xlabel("temperature")
    ax[1].set_ylabel("loop rate, W3-self (%)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def run(results_root=None, out_root=None, allow_incomplete=False):
    out_root = Path(out_root or ROOT / "results")
    loaded = load_cells(results_root, all_cells())
    res = analyse(loaded, allow_incomplete)
    write_markdown(res, out_root / "reports" / "acl_dev1.md", allow_incomplete)
    write_tex(res, out_root / "tables")
    fig_temp(res, out_root / "figures" / "acl_figC_temp.pdf")
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results")
    p.add_argument("--out")
    p.add_argument("--allow-incomplete", action="store_true")
    a = p.parse_args()
    run(a.results, a.out, a.allow_incomplete)
    print(Path(a.out or ROOT / "results") / "reports" / "acl_dev1.md")


if __name__ == "__main__":
    main()
