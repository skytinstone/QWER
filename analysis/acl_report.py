"""ACL 2027 보고서: results/acl/<model>/*.jsonl 에서만 계산한다 (docs/preregistration_acl.md).

    python analysis/acl_report.py --stage P0          # → results/reports/acl_P0.md, results/tables/acl_P0_*.tex
    python analysis/acl_report.py --stage all

판정 문구는 사전 등록 3절 기준을 calibinfl.acl.stats 로 자동 적용한다. 예정 샘플이 다 차지 않은 셀은 "미완료"로 두고 판정하지 않는다
(--allow-incomplete 는 시험·중간 점검용이며, 보고서 머리에 그 사실을 적는다).
"""
import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calibinfl.acl import stats as S  # noqa: E402
from calibinfl.acl import store  # noqa: E402
from calibinfl.acl.cells import MODEL_NAME, Cell, axes, parse, tier_cells  # noqa: E402
from calibinfl.acl.data import EXPECTED  # noqa: E402

V_EN = S.VERDICT_EN


def expected_samples(cell):
    _, n = cell.sampling()
    return sum(EXPECTED[b] for b in axes()["benchmarks"][cell.bench]) * n


def load_cells(results_root, cells):
    """{cell_id: {"cell", "data" ({pid: samples}), "n", "expected", "complete"}} (파일이 없는 셀은 n=0)."""
    out = {}
    for c in cells:
        recs = [r for r in store.read(store.cell_path(c, results_root)) if r.get("cell") == c.id]
        uniq = {(r["problem_id"], r["sample_idx"]): r for r in recs}  # 같은 키가 두 번 있으면 마지막 것
        data = S.group(list(uniq.values()))
        exp = expected_samples(c)
        out[c.id] = {"cell": c, "data": data, "n": len(uniq), "expected": exp, "complete": len(uniq) >= exp}
    return out


def _usable(d, allow):
    return d is not None and d["n"] > 0 and (d["complete"] or allow)


def _get(loaded, cell, allow):
    d = loaded.get(cell.id)
    return d["data"] if _usable(d, allow) else None


def _fmt(x, nd=3, pct=False):
    if x is None:
        return "–"
    return f"{100 * x:.{max(nd - 2, 0)}f}" if pct else f"{x:.{nd}f}"


def cell_rows(loaded, allow):
    rows = []
    for cid, d in loaded.items():
        c = d["cell"]
        row = {"cell": c, "n": d["n"], "expected": d["expected"], "complete": d["complete"], "summary": None,
               "L": None, "verdict": None, "acc_diff": None, "h4": None}
        if not _usable(d, allow):
            rows.append(row)
            continue
        row["summary"] = S.summary(d["data"])
        row["h4"] = S.h4(d["data"])
        if not c.is_bf16:
            base = _get(loaded, c.baseline(), allow)
            if base is not None:
                row["L"] = S.length_L(d["data"], base)
                row["verdict"] = S.verdict_dev1(row["L"])  # Deviation 1 6.2: 모든 셀의 L 판정은 TOST 규칙
                row["acc_diff"] = S.paired_accuracy(d["data"], base)
        rows.append(row)
    return rows


def hypotheses(loaded, allow):
    """H0, H1, H2 판정과 붕괴 규칙. 필요한 셀이 없거나 미완료면 해당 항목은 None 과 이유."""
    g = lambda s: _get(loaded, parse(s), allow) if parse(s).id in loaded else None  # noqa: E731
    out = {"notes": []}
    # 붕괴 규칙
    r_self, r_bf = g("r1q7__w3__self__samp__aime"), g("r1q7__bf16__none__samp__aime")
    collapse = None
    if r_self is not None and r_bf is not None:
        a_self, a_bf = S.accuracy(r_self), S.accuracy(r_bf)
        collapse = a_self < 0.5 * a_bf
        out["collapse"] = {"acc_w3": a_self, "acc_bf16": a_bf, "triggered": collapse}
    r1_main = "r1q7__w4__self__samp__aime" if collapse else "r1q7__w3__self__samp__aime"
    if collapse:
        out["notes"].append("R1-7B 붕괴 규칙 발동: 주 비교를 W4-self 로 바꾼다 (decision_log 기록 필요). / "
                            "R1-7B collapse rule triggered: main comparison switches to W4-self (log in decision_log).")
    q_c, q_b = g("q4b__w3__self__samp__aime"), g("q4b__bf16__none__samp__aime")
    r_c = g(r1_main) if parse(r1_main).id in loaded else None
    if r_c is None and collapse:
        out["notes"].append(f"대체 셀 {r1_main} 결과 없음 → plan.yaml 의 P1_fallback 을 돌린다. / fallback cell missing.")
    if all(x is not None for x in (q_c, q_b, r_c, r_bf)):
        h0 = S.h0_difference(q_c, q_b, r_c, r_bf)
        out["H0"] = {"r1_cell": r1_main, "q4b": h0["q4b"], "r1q7": h0["r1q7"], "d": h0["d"], "lo": h0["lo"], "hi": h0["hi"],
                     "q4b_verdict": S.verdict_dev1(h0["q4b"]), "r1q7_verdict": S.verdict_dev1(h0["r1q7"]),
                     "supported": S.h0_supported(h0)}
    for h, (a, b) in {"H1": (("w3", "wiki", "samp"), ("w3", "self", "samp")),
                      "H2": (("w3", "self", "greedy"), ("w3", "self", "samp"))}.items():
        res = {}
        for m in ("q4b", "r1q7"):
            ca, cb = Cell(m, *a, "aime"), Cell(m, *b, "aime")
            if not all(x.id in loaded for x in (ca, cb, ca.baseline(), cb.baseline())):
                continue
            xs = [_get(loaded, x, allow) for x in (ca, ca.baseline(), cb, cb.baseline())]
            if any(x is None for x in xs):
                continue
            r = S.delta_L(*xs)
            r["supported"] = S.delta_supported(r)
            r["a"], r["b"] = ca.id, cb.id
            res[m] = r
        if res:
            both = len(res) == 2 and all(r["supported"] for r in res.values())
            one = [m for m, r in res.items() if r["supported"]]
            res["status"] = ("지지 / supported" if both else
                             f"한 모델에서만 지지 ({one[0]}) / supported in one model only" if len(one) == 1 else
                             "지지 안 됨 / not supported" if len(res) == 2 else "판정 보류(한 모델만 있음) / pending")
            out[h] = res
    return out


def _ci(r, key="L", exp=False):
    if r is None or r.get(key) is None:
        return "–"
    f = (lambda x: f"{math.exp(x) - 1:+.1%}") if exp else (lambda x: f"{x:+.3f}")
    return f"{f(r[key])} [{f(r['lo'])}, {f(r['hi'])}]"


def _acc_diff(ad):
    if not ad or ad["diff"] is None:
        return "–"
    return f"{100 * ad['diff']:+.1f}pt [{100 * ad['lo']:+.1f}, {100 * ad['hi']:+.1f}]"


def write_markdown(stage, rows, hyp, path, allow):
    L = [f"# ACL 진단 보고서 / Diagnostic report — {stage}", "",
         f"생성 / generated: {time.strftime('%Y-%m-%d %H:%M')} · 기준 / criteria: docs/preregistration_acl.md · "
         f"원자료 / source: results/acl/*/*.jsonl", ""]
    if allow:
        L += ["> **주의 / Warning**: `--allow-incomplete` — 미완료 셀도 계산했다. 판정은 확정이 아니다. "
              "Incomplete cells were included; verdicts are not final.", ""]
    L += ["## 셀 요약 / Cell summary", "",
          "| 셀 / cell | 샘플 / samples | 정확도 / acc | 평균 토큰 / mean tok | 잘림 / trunc | 정답당 토큰 / tok per correct "
          "| L [95% CI] | exp(L)−1 [CI] | \\|P*\\| | 판정 / verdict | Δacc vs BF16 [CI] | H4 flip (all / wrong) | top-20% 오답 몫 / error share |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c, s = r["cell"], r["summary"]
        state = f"{r['n']}/{r['expected']}" + ("" if r["complete"] else " 미완료/incomplete")
        if s is None:
            L.append(f"| `{c.id}` | {state} |" + " – |" * 11)
            continue
        Lr, ad, h4 = r["L"], r["acc_diff"], r["h4"]
        v = r["verdict"]
        L.append(f"| `{c.id}` | {state} | {100 * s['acc']:.1f}% | {s['mean_tok']:.0f} | {100 * s['trunc']:.1f}% | "
                 f"{_fmt(s['tok_per_correct'], 0)} | {_ci(Lr)} | {_ci(Lr, exp=True)} | {Lr['n'] if Lr else '–'} | "
                 f"{(v + ' / ' + V_EN[v]) if v else '–'} | "
                 f"{_acc_diff(ad)} | "
                 f"{100 * h4['flip_rate_all']:.1f}% / {_fmt(h4['flip_rate_wrong'], 3, pct=True)}% | {_fmt(h4['top20_error_share'], 3, pct=True)}% |")
    L += ["", "## 이전 가설 (탐색적) / Original hypotheses (exploratory since Deviation 1)", "",
          "> 사전 등록 6절(Deviation 1) 이후 H0–H2 는 탐색적 기술이다. 확증 검정은 `acl_dev1.md`. 판정 열은 6.2 절 규칙(TOST). / "
          "Since Deviation 1, H0–H2 are exploratory; confirmatory tests are in acl_dev1.md.", ""]
    if "collapse" in hyp:
        c = hyp["collapse"]
        L.append(f"- **R1-7B 붕괴 규칙 / collapse rule**: W3-self {100 * c['acc_w3']:.1f}% vs BF16 {100 * c['acc_bf16']:.1f}% → "
                 f"{'발동 / triggered' if c['triggered'] else '발동 안 함 / not triggered'}")
    if "H0" in hyp:
        h = hyp["H0"]
        L += [f"- **H0** (R1-7B: `{h['r1_cell']}`): Qwen3-4B {_ci(h['q4b'])} → {h['q4b_verdict']} / {V_EN[h['q4b_verdict']]}; "
              f"R1-7B {_ci(h['r1q7'])} → {h['r1q7_verdict']} / {V_EN[h['r1q7_verdict']]}; "
              f"d = L(R1) − L(Q4B) = {_ci(h, 'd')} → (탐색적 / exploratory) {'기준 충족 / criterion met' if h['supported'] else '기준 미충족 / criterion not met'}"]
    else:
        L.append("- **H0**: 필요한 셀 미완료 / required cells incomplete")
    for k, desc in (("H1", "WikiText − self (samp)"), ("H2", "greedy − samp (W3-self)")):
        if k not in hyp:
            L.append(f"- **{k}** ({desc}): 필요한 셀 미완료 / required cells incomplete")
            continue
        parts = [f"{m}: ΔL = {_ci(r, 'dL')} (n={r['n']})" for m, r in hyp[k].items() if m != "status"]
        L.append(f"- **{k}** ({desc}, 탐색적 / exploratory): " + "; ".join(parts) + f" → {hyp[k]['status']}")
    L += ["- **H4**: 기술 통계(판정 없음), 위 표의 H4 열과 오답 몫 / descriptive only, see H4 columns above.", ""]
    for n in hyp["notes"]:
        L.append(f"> {n}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def _tex_escape(s):
    return s.replace("_", r"\_")


def write_tables(stage, rows, hyp, tdir):
    tdir.mkdir(parents=True, exist_ok=True)
    lines = [r"\begin{tabular}{llrrrrl}", r"\toprule",
             r"Model & Condition & Acc. (\%) & Mean tok. & $\exp(L)-1$ [95\% CI] & $|P^*|$ & Verdict \\", r"\midrule"]
    for r in rows:
        c, s = r["cell"], r["summary"]
        if s is None:
            continue
        Lr = r["L"]
        infl = "--" if not Lr or Lr["L"] is None else (
            f"{100 * (math.exp(Lr['L']) - 1):+.1f} [{100 * (math.exp(Lr['lo']) - 1):+.1f}, {100 * (math.exp(Lr['hi']) - 1):+.1f}]")
        cond = _tex_escape(f"{c.label} / {c.decoding} / {c.bench}")
        lines.append(f"{c.model} & {cond} & {100 * s['acc']:.1f} & {s['mean_tok']:.0f} & {infl} & "
                     f"{Lr['n'] if Lr else '--'} & {V_EN[r['verdict']] if r['verdict'] else '--'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tdir / f"acl_{stage}_cells.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    h = [r"\begin{tabular}{lll}", r"\toprule", r"Hypothesis & Estimate [95\% CI] & Result \\", r"\midrule"]
    if "H0" in hyp:
        x = hyp["H0"]
        h.append(f"H0 (expl.) & $d={x['d']:+.3f}$ [{x['lo']:+.3f}, {x['hi']:+.3f}] & "
                 f"{'criterion met' if x['supported'] else 'criterion not met'} \\\\")
    for k in ("H1", "H2"):
        for m, r in hyp.get(k, {}).items():
            if m == "status" or r["dL"] is None:
                continue
            h.append(f"{k} ({MODEL_NAME.get(m, m)}, expl.) & $\\Delta L={r['dL']:+.3f}$ [{r['lo']:+.3f}, {r['hi']:+.3f}] & "
                     f"{'criterion met' if r['supported'] else 'criterion not met'} \\\\")
    h += [r"\bottomrule", r"\end{tabular}"]
    (tdir / f"acl_{stage}_hypotheses.tex").write_text("\n".join(h) + "\n", encoding="utf-8")


def run(stage="all", results_root=None, out_root=None, allow_incomplete=False):
    out_root = Path(out_root or ROOT / "results")
    cells = tier_cells(stage)
    if stage != "all":  # 가설 판정에는 다른 등급의 셀도 필요할 수 있다(예: P1 의 BF16) → 전체를 읽고 표에는 이 등급만
        extra = [c for c in tier_cells("all") + tier_cells("P1_fallback") if c.id not in {x.id for x in cells}]
    else:
        extra = tier_cells("P1_fallback")
    loaded = load_cells(results_root, cells + extra)
    rows = [r for r in cell_rows(loaded, allow_incomplete) if r["cell"].id in {c.id for c in cells}]
    hyp = hypotheses(loaded, allow_incomplete)
    md = out_root / "reports" / f"acl_{stage}.md"
    write_markdown(stage, rows, hyp, md, allow_incomplete)
    write_tables(stage, rows, hyp, out_root / "tables")
    return {"report": md, "rows": rows, "hyp": hyp}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all", help="P0 | P1 | P2 | all")
    p.add_argument("--results", help="결과 루트 (기본 results/acl)")
    p.add_argument("--out", help="출력 루트 (기본 results)")
    p.add_argument("--allow-incomplete", action="store_true")
    a = p.parse_args()
    r = run(a.stage, a.results, a.out, a.allow_incomplete)
    print(r["report"])


if __name__ == "__main__":
    main()
