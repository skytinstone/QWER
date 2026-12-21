"""2차 확증 실험 (Deviation 3, 2026-12-20, 출력 생성 전 고정). 정의: docs/preregistration_acl.md 7절.

    python -m analysis.acl_study2      → results/reports/acl_study2.md, results/tables/study2.tex

검정 (모두 MATH-500, 권장 샘플링, 1샘플, 각 셀은 같은 모델 BF16 samp 대비):
  T1 보정 효과 재현:  r1q7 에서 C' = L(W3-wiki) − L(W3-self), 세 셀(BF16, self, wiki) 공통 P*.
  T2 용량-반응:      q4b 에서 WikiText 창 비율 f ∈ {0, .25, .5, .75, 1} (self, mix25, mix50, mix75, wiki) 에 대한
                     L 의 최소제곱 기울기 = Σ c_f L_f, c = (−0.8, −0.4, 0, 0.4, 0.8). 여섯 셀 공통 P*.
  T3 반성 구간:      새 셀(r1q7 wiki, mix25/50/75, rtn) 중 '증가 있음'(기존 판정 규칙) 셀마다 구간 수 항
                     L_seg = log(S̄_c / S̄_BF16) (acl_mech.decompose 와 같은 정의). 교집합-합집합 검정: 추정 = 최소값,
                     p = 최대 p. 해당 셀이 없으면 T3 은 '해당 없음'이고 Holm 은 T1, T2 둘로 한다.
p 는 대응 부트스트랩 양측 p (B=10,000, 시드 0, stats.boot_p). 검정들에 Holm(α=0.05). 주장 = Holm 기각 + 추정 > 0.
RTN(W3, 보정 없음)은 기술 통계로만 보고한다.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]

from calibinfl.acl import stats as S  # noqa: E402

import acl_mech as M  # noqa: E402

B, SEED = 10_000, 0
SLOPE = (-0.8, -0.4, 0.0, 0.4, 0.8)
DOSE = ("self", "mix25", "mix50", "mix75", "wiki")
NEW = ("r1q7__w3__wiki", "q4b__w3__mix25", "q4b__w3__mix50", "q4b__w3__mix75", "q4b__w3__rtn")


def cell(prefix_or_model, prec="w3", calib=None):
    cid = (f"{prefix_or_model}__bf16__none" if calib is None else f"{prefix_or_model}__{prec}__{calib}") \
        + "__samp__math500"
    return M._cell_data(cid)


def t1(bf, self_, wiki):
    return S.contrast([bf, self_, wiki], [(1, 2, 0), (-1, 1, 0)], seed=SEED, b=B)


def t2(bf, dose):
    """dose = [self, mix25, mix50, mix75, wiki] (각 {pid: samples})."""
    return S.contrast([bf] + list(dose), [(c, k + 1, 0) for k, c in enumerate(SLOPE)], seed=SEED, b=B)


def seg_term(cond, base, b=B, seed=SEED):
    """L_seg 와 부트스트랩 (P* 정답 샘플의 문제별 평균 구간 수; acl_mech.decompose 와 같은 집합·정의)."""
    cc, cb = M._per_problem(cond, "think_chars"), M._per_problem(base, "think_chars")
    sc, sb = M._per_problem(cond, "n_seg"), M._per_problem(base, "n_seg")
    probs = sorted(set(cc) & set(cb))
    if len(probs) < S.MIN_PROBLEMS:
        return None
    G = np.array([[sc[p] for p in probs], [sb[p] for p in probs]])
    idx = S.boot_index(len(probs), np.random.default_rng(seed), b)
    boots = np.log(G[0][idx].mean(1) / G[1][idx].mean(1))
    lo, hi = S.ci(boots)
    return {"est": float(np.log(G[0].mean() / G[1].mean())), "lo": lo, "hi": hi, "p": S.boot_p(boots), "n": len(probs)}


def t3(per_cell):
    """per_cell = {prefix: (verdict, seg_term 결과 또는 None)}. '증가 있음' 셀만 대상."""
    q = {k: v[1] for k, v in per_cell.items() if v[0] == "증가 있음"}
    if not q:
        return {"applicable": False, "cells": []}
    if any(r is None for r in q.values()):
        return {"applicable": True, "cells": sorted(q), "est": None, "p": None}
    k_min = min(q, key=lambda k: q[k]["est"])
    return {"applicable": True, "cells": sorted(q), "est": q[k_min]["est"], "lo": q[k_min]["lo"], "hi": q[k_min]["hi"],
            "p": max(r["p"] for r in q.values()), "argmin": k_min}


def decide(tests):
    """tests = {name: dict(est, p)} (계산된 것만). Holm 후 주장 = 기각 + 추정 > 0."""
    names = [k for k, v in tests.items() if v.get("p") is not None]
    rej = S.holm([tests[k]["p"] for k in names]) if names else []
    for k, r in zip(names, rej):
        tests[k]["holm_reject"] = r
        tests[k]["claim"] = bool(r and tests[k]["est"] > 0)
    return tests


def analyse():
    out = {"cells": {}, "tests": {}}
    r_bf, r_self, r_wiki = cell("r1q7"), cell("r1q7", calib="self"), cell("r1q7", calib="wiki")
    if r_bf and r_self and r_wiki:
        out["tests"]["T1"] = t1(r_bf, r_self, r_wiki)
    q_bf = cell("q4b")
    dose = [cell("q4b", calib=c) for c in DOSE]
    if q_bf and all(dose):
        out["tests"]["T2"] = t2(q_bf, dose)
    per = {}
    for pre in NEW:
        m, prec, cal = pre.split("__")
        c, b = cell(m, prec, cal), cell(m)
        if not c or not b:
            continue
        L = S.length_L(c, b)
        v = S.verdict_dev1(L)
        ts, tb = M.load_textstats(f"{pre}__samp__math500"), M.load_textstats(f"{m}__bf16__none__samp__math500")
        seg = seg_term(ts, tb) if ts and tb else None
        acc = lambda d: float(np.mean([s["correct"] for v_ in d.values() for s in v_]))  # noqa: E731
        out["cells"][pre] = {"L": L["L"], "lo": L["lo"], "hi": L["hi"], "n": L["n"], "verdict": v,
                             "dacc": acc(c) - acc(b), "seg": seg}
        per[pre] = (v, seg)
    if len(per) == len(NEW):
        r3 = t3(per)
        if r3["applicable"]:
            out["tests"]["T3"] = r3
        out["T3_info"] = r3
    decide(out["tests"])
    out["complete"] = all(k in out["tests"] for k in ("T1", "T2")) and len(per) == len(NEW)
    return out


def _f(x, d=3):
    return "–" if x is None else f"{x:+.{d}f}"


def report(res):
    L = ["# 2차 확증 실험 (Deviation 3) / Study 2", "",
         f"완료 여부: {'완료' if res['complete'] else '미완료 (일부 셀 없음)'}", "", "## 검정 (Holm α=0.05, 주장 = 기각 + 추정 > 0)", "",
         "| 검정 | 추정 | 95% CI | p | n | Holm | 주장 |", "|---|---|---|---|---|---|---|"]
    for k in ("T1", "T2", "T3"):
        t = res["tests"].get(k)
        if not t:
            L.append(f"| {k} | 계산 안 됨 | | | | | |")
            continue
        ps = "–" if t.get("p") is None else f"{t['p']:.4f}"
        n = t.get("n", ", ".join(t.get("cells", [])))
        L.append(f"| {k} | {_f(t.get('est'))} | [{_f(t.get('lo'))}, {_f(t.get('hi'))}] | {ps} | {n} | "
                 f"{t.get('holm_reject', '–')} | {t.get('claim', '–')} |")
    if "T3_info" in res and not res["T3_info"]["applicable"]:
        L.append("\nT3: '증가 있음' 새 셀이 없어 해당 없음 (Holm 은 T1, T2).")
    L += ["", "## 새 셀 (각 셀 대 같은 모델 BF16 samp)", "", "| 셀 | exp(L)−1 [95%] | n | 판정 | Δacc | L_seg [95%] |",
          "|---|---|---|---|---|---|"]
    for pre, c in res["cells"].items():
        e = (lambda x: f"{100 * (np.exp(x) - 1):+.1f}%" if x is not None else "–")  # noqa: E731
        sg = c["seg"]
        sgs = "–" if not sg else f"{_f(sg['est'])} [{_f(sg['lo'])}, {_f(sg['hi'])}]"
        L.append(f"| `{pre}` | {e(c['L'])} [{e(c['lo'])}, {e(c['hi'])}] | {c['n']} | {c['verdict']} | "
                 f"{100 * c['dacc']:+.1f} pt | {sgs} |")
    return "\n".join(L) + "\n"


CELL_TEX = {"r1q7__w3__wiki": r"\rone{} W3-wiki", "q4b__w3__mix25": r"\qwen{} W3, 25\% wiki",
            "q4b__w3__mix50": r"\qwen{} W3, 50\% wiki", "q4b__w3__mix75": r"\qwen{} W3, 75\% wiki",
            "q4b__w3__rtn": r"\qwen{} W3 RTN"}
TEST_TEX = {"T1": r"T1 $C'$ on \rone{}", "T2": r"T2 slope in $f$", "T3": r"T3 $\Lm_{\mathrm{seg}}$ (min)"}


def _pct(x):
    if x is None:
        return "--"
    v = round(100 * (np.exp(x) - 1))
    return "0\\%" if v == 0 else (f"$-${-v}\\%" if v < 0 else f"+{v}\\%")


def _sx(x, d=2):
    return "--" if x is None else (f"$-${abs(x):.{d}f}" if x < 0 else f"+{x:.{d}f}")


def write_tex(res):
    """results/tables/study2.tex: 검정 표(T1--T3) + 새 셀 기술 표. 미완료 셀/검정은 '--'."""
    L = [r"% generated by analysis/acl_study2.py; do not edit", r"\begin{tabular}{@{}lrrc@{}}", r"\toprule",
         r"Test & Estimate [95\% CI] & $p$ & Claim \\", r"\midrule"]
    for k in ("T1", "T2", "T3"):
        t = res["tests"].get(k)
        if k == "T3" and "T3_info" in res and not res["T3_info"]["applicable"]:
            L.append(f"{TEST_TEX[k]} & \\multicolumn{{3}}{{c}}{{not applicable}} \\\\")
            continue
        if not t or t.get("p") is None:
            L.append(f"{TEST_TEX[k]} & -- & -- & -- \\\\")
            continue
        ps = "$<$0.001" if t["p"] < 1e-3 else f"{t['p']:.3f}"
        cl = "yes" if t.get("claim") else "no"
        L.append(f"{TEST_TEX[k]} & {_sx(t['est'])} [{_sx(t['lo'])}, {_sx(t['hi'])}] & {ps} & {cl} \\\\")
    L += [r"\midrule", r"Cell vs.\ BF16 & Length $e^{\Lm}-1$ [95\% CI] & $\Delta$acc & $\Lm_{\mathrm{seg}}$ \\",
          r"\midrule"]
    for pre in NEW:
        c = res["cells"].get(pre)
        if not c:
            L.append(f"{CELL_TEX[pre]} & -- & -- & -- \\\\")
            continue
        sg = _sx(c["seg"]["est"]) if c["seg"] else "--"
        L.append(f"{CELL_TEX[pre]} & {_pct(c['L'])} [{_pct(c['lo'])}, {_pct(c['hi'])}] & "
                 f"{_sx(100 * c['dacc'], 1)} & {sg} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def main():
    res = analyse()
    (ROOT / "results" / "reports" / "acl_study2.md").write_text(report(res), encoding="utf-8")
    (ROOT / "results" / "tables" / "study2.tex").write_text(write_tex(res), encoding="utf-8")
    print(ROOT / "results" / "reports" / "acl_study2.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
