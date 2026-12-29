"""Deviation 10 (2026-12-29, 출력 생성 전 고정). 정의: docs/preregistration_acl.md 15절.

    python -m analysis.acl_dev10        → results/reports/acl_dev10.md, results/reports/acl_dev10.json

Qwen 밖 계열에서 보정 효과: DeepSeek-R1-Distill-Llama-8B (r1l8), MATH-500 샘플링, 셀 다섯 개(P16).
    L_C  draw 평균 보정 효과 = ½ Σ_{d=0,1} [L(wiki_d) − L(self_d)]                주장 = p < 0.05 + 추정 > δ(2,2) = 0.152
         L·공통 P*(BF16 과 양자화 셀 네 개 모두 정답 샘플이 있는 문제)·문제 단위 대응 부트스트랩(B = 10,000, 시드 0)은
         R_C(10절)와 같다. 검정이 하나라 Holm 은 α = 0.05 그대로다. δ 는 q4b 에서 잰 σ = 0.0778 (9절)을 쓴다.
기술(검정 밖): draw 별 C_d, 셀별 BF16 대비 길이·CTIR·정확도·잘림, 같은 증류 데이터의 R1-7B 결과(R_C, 10절)와 나란히.
가림: 다섯 셀이 다 끝나기 전에는 값을 내지 않는다(셀 진행만 적는다). 마감(2026-12-31 12:00 KST)에 draw 1 짝이 없으면
      L_C 는 계산하지 않고, draw 0 의 C_0 만 기술로 적는다(ACL_DEV10_FINAL=1 일 때만, 15.5절).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]

import acl_dev4 as D4  # noqa: E402

B, SEED = D4.B, D4.SEED
MODEL = "r1l8"
DRAWS = ("", "_s1")
ALPHA = 0.05
TESTS = ("L_C",)


def cid(calib=None):
    return D4.cid(calib, model=MODEL)


def cell_ids():
    return [cid(None)] + [cid(c + d) for d in DRAWS for c in ("self", "wiki")]


def _clean(r):
    return {k: v for k, v in r.items() if k != "boots"}


def rule(t):
    return t["est"] > t["delta"]


def l_test(bf, sd, seed=SEED, b=B):
    """sd = {'self': [d0, d1], 'wiki': [d0, d1]} (완료 셀 또는 None)."""
    out, per = {}, {}
    for j, d in enumerate(DRAWS):
        if bf and sd["self"][j] and sd["wiki"][j]:
            per["d" + (d[2:] if d else "0")] = _clean(D4.mean_contrast(bf, [sd["wiki"][j]], [sd["self"][j]], seed, b))
    if bf and all(sd["self"]) and all(sd["wiki"]):
        r = D4.mean_contrast(bf, sd["wiki"], sd["self"], seed=seed, b=b)
        if r.get("p") is not None:
            r["delta"] = D4.delta(len(DRAWS), len(DRAWS))
            r["reject"] = bool(r["p"] < ALPHA)
            r["claim"] = bool(r["reject"] and rule(r))
            out["L_C"] = _clean(r)
    return out, per


def progress(loader=None):
    return {c: D4.load(c, loader) is not None for c in cell_ids()}


def r1q7_reference():
    """같은 증류 데이터의 R1-7B 결과(10절 R_C). acl_dev5.json 이 있을 때만."""
    p = ROOT / "results" / "reports" / "acl_dev5.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return {"R_C": d.get("F", {}).get("R_C"), "per_draw": d.get("per_draw_R")}


def analyse(loader=None, seed=SEED, b=B, final=None):
    final = bool(int(os.environ.get("ACL_DEV10_FINAL", "0"))) if final is None else final
    done = progress(loader)
    res = {"cells": done, "complete": all(done.values()), "final": final, "F": {}, "per_draw": {}, "describe": {},
           "notes": []}
    if not res["complete"] and not final:
        res["notes"].append("셀이 다 끝나지 않아 값을 내지 않음 (가림, 15.5절)")
        return res
    bf = D4.load(cid(None), loader)
    sd = {c: [D4.load(cid(c + d), loader) for d in DRAWS] for c in ("self", "wiki")}
    res["F"], res["per_draw"] = l_test(bf, sd, seed, b)
    if "L_C" not in res["F"]:
        res["notes"].append(f"L_C: 셀이 다 끝나지 않아(또는 공통 문제 < {D4.S.MIN_PROBLEMS}) 계산 안 함")
    for c in cell_ids()[1:]:
        res["describe"][c] = D4.describe(D4.load(c, loader), bf)
    res["r1q7"] = r1q7_reference()
    return res


def _pct(x):
    return "–" if x is None else f"{100 * (2.718281828459045 ** x - 1):+.1f}%"


def report(res):
    lines = ["# Deviation 10: R1-Distill-Llama-8B 보정 효과 (docs/preregistration_acl.md 15절)", ""]
    lines.append("셀: " + ", ".join(f"{c} {'완료' if v else '미완료'}" for c, v in res["cells"].items()))
    lines += [""] + [f"- {n}" for n in res["notes"]]
    t = res["F"].get("L_C")
    if t:
        lines += ["", "| 검정 | 추정 (log) | % | 95% | p | n | δ | 기각 | 주장 |", "|---|---|---|---|---|---|---|---|---|",
                  f"| L_C | {t['est']:+.3f} | {_pct(t['est'])} | [{_pct(t['lo'])}, {_pct(t['hi'])}] | {t['p']:.4f} | "
                  f"{t.get('n')} | {t['delta']:.3f} | {t['reject']} | {t['claim']} |"]
    if res["per_draw"]:
        lines += ["", "draw 별 C_d (기술): " + ", ".join(f"{k} {_pct(v['est'])} [{_pct(v['lo'])}, {_pct(v['hi'])}]"
                                                    for k, v in res["per_draw"].items())]
    if res["describe"]:
        lines += ["", "| 셀 | BF16 대비 L | n | CTIR | acc | Δacc | 잘림 |", "|---|---|---|---|---|---|---|"]
        for c, d in res["describe"].items():
            if d:
                ctir = "–" if d["ctir"] is None else f"{100 * d['ctir']:+.1f}%"
                lines.append(f"| {c} | {_pct(d['L'])} [{_pct(d['lo'])}, {_pct(d['hi'])}] | {d['n']} | {ctir} | "
                             f"{100 * d['acc']:.1f} | {100 * d['dacc']:+.1f} | {d['trunc']} |")
    ref = res.get("r1q7")
    if ref and ref.get("R_C"):
        r = ref["R_C"]
        lines += ["", f"참고(같은 증류 데이터, Qwen2.5 바탕): R1-7B R_C {_pct(r['est'])} [{_pct(r['lo'])}, {_pct(r['hi'])}], "
                      f"주장 {r.get('claim')}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    res = analyse()
    out = ROOT / "results" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "acl_dev10.md").write_text(report(res), encoding="utf-8")
    (out / "acl_dev10.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(out / "acl_dev10.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
