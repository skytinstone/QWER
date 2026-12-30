"""Deviation 1 보고서 (docs/preregistration_acl.md 6절): results/acl/<model>/*.jsonl 에서만 계산한다.

    python analysis/acl_dev1.py [--allow-incomplete]
    → results/reports/acl_dev1.md, results/tables/dev1_{confirm,metrics,noise}.tex, results/figures/acl_figC_temp.pdf

확증 검정: q4b MATH-500 2×2 의 D(디코딩), C(calibration), I(상호작용), Holm(α=0.05).
핵심 2차 지표(담당자 결정 B1): 같은 대비의 CTIR 척도, 따로 Holm. 판정 규칙(B2·B6): stats.judgement.
그 밖의 모든 값은 탐색적이다. launch.sh 가 등급이 끝날 때마다 acl_report.py 와 함께 돈다.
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
from calibinfl.acl.cells import Cell, cell_label, tier_cells  # noqa: E402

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
    for t in ("P0", "P1", "P2", "P1_fallback", "P4", "P5"):  # P4 시드 2–4, P5 2차 확증 셀은 표에만(확증 판정 밖)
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


def analyse(loaded, allow, texts=True):
    res = {"confirm": None, "confirm_ctir": None, "cells2x2": None, "pairs": [], "missing_confirm": [], "judgement": None,
           "floors": None, "greedy_agree": None, "smoke": smoke_results()}
    cd = {}
    for k, (prec, cal, dec) in CONFIRM_CELLS.items():
        c = Cell("q4b", prec, cal, dec, "math500")
        cd[k] = _data(loaded, c, allow)
        if cd[k] is None:
            res["missing_confirm"].append(c.id)
    if not res["missing_confirm"]:
        res["confirm"] = S.confirmatory(cd)
        res["confirm_ctir"] = S.confirmatory_ctir(cd)   # 핵심 2차(B1): 같은 대비를 CTIR(전체 샘플) 척도로
        res["cells2x2"] = S.cell_effects(cd)              # 2×2 상호작용 그림용(공통 6셀 집합)
        res["confirm_data"] = cd                          # KM·결과 비율 그림용(보고서에는 쓰지 않음)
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
    res["floors"] = q4b_floors(res["pairs"])
    if res["confirm"] is not None:
        self_s = next((p for p in res["pairs"] if p["cell"].id == "q4b__w3__self__samp__math500"), None)
        tost = self_s is not None and self_s["m"]["verdict"] == "증가 없음"
        res["judgement"] = S.judgement(res["confirm"], res["confirm_ctir"], res["floors"]["L"], res["floors"]["ctir"], tost)
    if texts:
        res["greedy_agree"] = greedy_agreement()
    return res


def q4b_floors(pairs):
    """B6: q4b MATH-500 잡음 바닥. samp = |L(samp2 vs samp)|, greedy = |L(greedy2 vs greedy)| (CTIR 은 |log(1+CTIR)|)."""
    out = {"L": {"samp": None, "greedy": None}, "ctir": {"samp": None, "greedy": None}}
    for p in pairs:
        c = p["cell"]
        if p["noise"] and c.model == "q4b" and c.bench == "math500" and c.decoding in NOISE:
            v = S.noise_floor_value(p["m"]["L"], p["m"]["ctir"])
            out["L"][NOISE[c.decoding]], out["ctir"][NOISE[c.decoding]] = v["L"], v["ctir"]
    return out


def greedy_agreement(models=("q4b", "r1q7")):
    """B3: BF16 greedy 대 greedy2(max_num_seqs 16) 텍스트 일치. 텍스트는 git 밖($ACL_TEXTS)에 있어 없으면 건너뛴다.
    토큰 위치는 transformers 토크나이저가 있으면 공통 접두어를 다시 토큰화해 근사한다."""
    out = {}
    for m in models:
        a, b = (Cell(m, "bf16", "none", d, "math500") for d in ("greedy", "greedy2"))
        ta, tb = store.read_texts(store.text_path(a)), store.read_texts(store.text_path(b))
        if not ta or not tb:
            continue
        tok = None
        try:
            from transformers import AutoTokenizer

            t = AutoTokenizer.from_pretrained(a.hf_id())
            tok = lambda x: t(x, add_special_tokens=False)["input_ids"]  # noqa: E731
        except Exception:  # noqa: BLE001
            pass
        out[m] = S.text_agreement(ta, tb, tok)
    return out or None


def smoke_results():
    import json

    d = store.results_dir() / "_smoke"
    out = {}
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            r = json.loads(f.read_text())
            out[f.stem] = {k: r.get(k) for k in ("n", "format_errors", "format_error_rate", "truncated", "passed")}
        except Exception:  # noqa: BLE001
            continue
    return out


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


def _confirm_lines(conf, common_what="6셀 공통 정답 문제"):
    L = []
    for m in conf["methods"]:
        L.append(f"- 방식 / method `{m}`" + (f" ({common_what} {conf['n_common6']}개)" if m == "common6" else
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


def _f(x):
    return "–" if x is None else f"{x:.3f}"


def judgement_lines(res):
    """B2·B6 판정 표와 해석, 잡음 바닥, greedy 일치, 스모크."""
    L = ["", "## 판정 (담당자 결정 B2·B6, 결과 전 확정) / Judgement", "",
         "효과 인정 = 공통 6셀 집합 Holm 유의 & |점추정| > 잡음 바닥 & 대비별 집합과 결론 일치. "
         "잡음 바닥: C 는 samp, D·I 는 max(samp, greedy). 지표 결합: 둘 다 인정·같은 부호 = 강함, 하나 = 약함, 부호 반대 = 불일치.", ""]
    fl = res.get("floors") or {}
    if fl:
        L.append(f"- 잡음 바닥 / noise floor (q4b MATH-500): L samp {_f(fl['L']['samp'])}, greedy {_f(fl['L']['greedy'])}; "
                 f"CTIR samp {_f(fl['ctir']['samp'])}, greedy {_f(fl['ctir']['greedy'])} (log)")
    j = res.get("judgement")
    if not j:
        L.append("- 확증 셀 미완료 → 판정 없음")
    else:
        L += ["", "| 대비 | L 점추정 | L 바닥 | L 상태 | CTIR 점추정 | CTIR 바닥 | CTIR 상태 | 결합 |", "|" + "---|" * 8]
        for k in ("D", "C", "I"):
            c = j["contrasts"][k]
            comb = c["claim"] + (f" ({c['metric']}, {'+' if c['sign'] > 0 else '−'})" if c["metric"] else "")
            L.append(f"| {k} | {_f(c['L']['est'])} | {_f(c['L']['floor'])} | {c['L']['status']} | {_f(c['ctir']['est'])} | "
                     f"{_f(c['ctir']['floor'])} | {c['ctir']['status']} | {comb} |")
        L += ["", f"**해석 / interpretation** (`{j['code']}`):"] + [f"- {n}" for n in j["notes"]]
    ga = res.get("greedy_agree")
    if ga:
        L += ["", "### greedy 반복 일치 (B3: greedy max_num_seqs 256 대 greedy2 16) / greedy replicate agreement", ""]
        for m, a in ga.items():
            L.append(f"- {m}: 공통 {a['n']}문제, 완전 일치 {_pct(a['identical']).lstrip('+')}, 분기 {a.get('n_diverged', 0)}개, "
                     f"첫 분기 위치 중앙값 문자 {a['div_char_median']} / 토큰(근사) {a['div_tok_median']} / 상대 {a['div_rel_median']}")
    if res.get("smoke"):
        L += ["", "### 새 모델 스모크 (B9: MATH-500 10문제, 형식 오류율 ≤ 5%)", ""]
        for m, r in res["smoke"].items():
            L.append(f"- {m}: 형식 오류 {r['format_errors']}/{r['n']}, 잘림 {r['truncated']} → {'통과' if r['passed'] else '실패(셀 중단)'}")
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
        L += ["", "## 핵심 2차 지표: 같은 대비의 CTIR 척도 (따로 Holm) / Key secondary: CTIR scale", "",
              "L(정답 샘플)과 달리 루프·잘림이 포함된 전체 샘플 평균 토큰의 log 비. Lian et al. 의 CTIR 과 같은 척도.", ""]
        L += _confirm_lines(res["confirm_ctir"], "6셀 모두 평균 토큰이 양수인 문제")
    if res["confirm"] and res["confirm"]["n_common6"] < S.COMMON_MIN:
        L += ["", f"> 공통 6셀 정답 집합 {res['confirm']['n_common6']}개 < {S.COMMON_MIN} (H.3)."]
    L += judgement_lines(res)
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


def write_grid(res, tdir):
    """개요도(그림 1)의 2×2 칸 값: 공통 6셀 집합의 L 을 exp(L)−1 백분율로. 매크로 \\ovL<calib><dec>."""
    c2 = (res.get("cells2x2") or {}).get("L")
    if not c2 or any(r["est"] is None for r in c2.values()):
        return None
    names = {"self_g": "SelfG", "self_s": "SelfS", "wiki_g": "WikiG", "wiki_s": "WikiS"}
    out = ["% generated by analysis/acl_dev1.py: L on the common six-cell set as exp(L)-1, percent"]
    for k, n in names.items():
        v = 100 * (math.exp(c2[k]["est"]) - 1)
        out.append(f"\\newcommand{{\\ovL{n}}}{{${v:+.0f}\\%$}}".replace("-", "{-}") if v < 0
                   else f"\\newcommand{{\\ovL{n}}}{{${v:+.0f}\\%$}}")
        out.append(f"\\newcommand{{\\ovV{n}}}{{{c2[k]['est']:.3f}}}")
    out.append(f"\\newcommand{{\\ovN}}{{{c2['self_s']['n']}}}")
    (tdir / "dev1_grid.tex").write_text("\n".join(out) + "\n")
    return tdir / "dev1_grid.tex"


CLAIM_EN = {"강함": "strong", "약함": "weak", "없음": "not claimed", "불일치(지표)": "inconsistent"}


def write_confirm_main(res, tdir):
    """본문용 압축 표: 공통 6셀 집합의 D, C, I × (L, CTIR 척도) 추정과 95% CI, Holm 기각(*), 결정 규칙의 판정."""
    j = res.get("judgement")
    fams = (res.get("confirm"), res.get("confirm_ctir"))
    if not j or not all(fams):
        return None

    def cell(r):
        if r["est"] is None:
            return "--"
        star = "$^{*}$" if r.get("holm_reject") else ""
        sg = lambda x: f"{x:+.2f}".replace("-", "$-$")  # noqa: E731
        return f"{sg(r['est'])}{star} [{sg(r['lo'])}, {sg(r['hi'])}]"

    t = [r"\begin{tabular}{llll}", r"\toprule", r"Contrast & $\Lm$ & CTIR scale & Claim \\", r"\midrule"]
    for k, name in (("D", "decoding"), ("C", "calibration"), ("I", "interaction")):
        c = j["contrasts"][k]
        claim = CLAIM_EN.get(c["claim"], c["claim"])
        if c["claim"] == "약함" and c["metric"]:
            claim += " (" + ("$\\Lm$" if c["metric"] == "L" else "CTIR") + ")"
        t.append(f"${k}$ {name} & {cell(fams[0]['common6'][k])} & {cell(fams[1]['common6'][k])} & {claim} \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "dev1_confirm_main.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    return tdir / "dev1_confirm_main.tex"


def write_tex(res, tdir):
    tdir.mkdir(parents=True, exist_ok=True)
    write_grid(res, tdir)
    t = [r"\begin{tabular}{lllrrrl}", r"\toprule", r"Scale & Set & Test & Estimate [95\% CI] & $p$ & $n$ & Holm \\",
         r"\midrule"]
    for scale, fam in (("$L$", res["confirm"]), ("CTIR", res.get("confirm_ctir"))):
        if not fam:
            continue
        for m in fam["methods"]:
            for k, name in (("D", "decoding"), ("C", "calibration"), ("I", "interaction")):
                r = fam[m][k]
                if r["est"] is None:
                    t.append(f"{scale} & {m} & {name} & -- & -- & {r['n']} & -- \\\\")
                    continue
                hr = r.get("holm_reject")
                # p 가 부트스트랩 해상도 하한(B=10,000 → 2/10,001 ≈ 0.0002) 근처이면 "<0.001" (원고 전체 같은 규칙, 리뷰 F9)
                ps = "$<$0.001" if r["p"] < 1e-3 else f"{r['p']:.3f}"
                t.append(f"{scale} & {m} & {name} & ${r['est']:+.3f}$ [${r['lo']:+.3f}$, ${r['hi']:+.3f}$] & {ps} & "
                         f"{r['n']} & {'--' if hr is None else 'reject' if hr else 'not rejected'} \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "dev1_confirm.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    write_confirm_main(res, tdir)
    write_metrics_tables(res, tdir)


# ---- 부록 지표 표 (2026-12-28 3차 리뷰 반영, 수치 불변): 확증 / 2차 연구 / 탐색 블록, 행마다 |P*|, 모델·벤치마크 묶음 머리줄.
SECOND_STUDY = {"r1q7__w3__wiki__samp__math500", "q4b__w3__mix25__samp__math500", "q4b__w3__mix50__samp__math500",
                "q4b__w3__mix75__samp__math500", "q4b__w3__rtn__samp__math500"}
CONFIRM_IDS = [f"q4b__w3__{c}__{d}__math500" for c in ("self", "wiki") for d in ("samp", "greedy")]
GROUP_ORDER = [("q4b", "math500"), ("q4b", "aime"), ("q4h", "math500"), ("r1q7", "math500"), ("r1q7", "aime"),
               ("r1q1", "math500"), ("q3r1", "math500")]
BENCH_LONG = {"math500": "MATH-500", "aime": "AIME 2024+2025"}
VERDICT_SHORT = {"inflation": "inflation", "no inflation": "no infl.", "inconclusive": "inconcl."}


def _m(x, fmt):
    """부호 있는 수를 LaTeX 빼기 기호로 (하이픈 대신)."""
    return format(x, fmt).replace("-", "$-$")


def _metric_row(label, m):
    L = m["L"]
    e = lambda x: 100 * (math.exp(x) - 1)  # noqa: E731
    el = "--" if L.get("L") is None else f"{_m(e(L['L']), '+.1f')} [{_m(e(L['lo']), '+.1f')}, {_m(e(L['hi']), '+.1f')}]"
    n = "--" if L.get("n") is None else str(L["n"])
    ct = "--" if m["ctir"]["ctir"] is None else _m(100 * m["ctir"]["ctir"], "+.1f")
    tr = "--" if m["trunc"]["diff"] is None else _m(100 * m["trunc"]["diff"], "+.1f")
    lp = "--" if m["loop_c"] is None else f"{100 * m['loop_c']:.1f}"
    ac = "--" if m["acc"]["diff"] is None else _m(100 * m["acc"]["diff"], "+.1f")
    rl = m.get("redline")
    lg = "--" if not rl or rl["loss"] is None else f"{100 * rl['loss']:.1f}/{100 * rl['gain']:.1f}"
    return f"{label} & {n} & {el} & {ct} & {tr} & {lp} & {ac} & {lg} & {VERDICT_SHORT[V_EN[m['verdict']]]} \\\\"


def _short(cell):
    """묶음 머리줄 아래 짧은 이름: 'W3-self, draw 1 (samp.)'."""
    from calibinfl.acl.cells import DEC_NAME, config_label

    return f"{config_label(cell.precision, cell.calib)} ({DEC_NAME.get(cell.decoding, cell.decoding)})"


def _block_head(text, ncol=9):
    return f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\emph{{{text}}}}} \\\\"


def write_metrics_tables(res, tdir):
    head = [r"\begin{tabular}{@{}lrrrrrrrl@{}}", r"\toprule",
            r"Cell & $|\Pstar|$ & $e^{\Lm}-1$ (\%) [95\% CI] & CTIR (\%) & Trunc.\ $\Delta$ & Loop (\%) & $\Delta$acc "
            r"& Loss/Gain (\%) & Verdict \\", r"\midrule"]
    pairs = {p["cell"].id: p for p in res["pairs"] if not p["noise"]}
    rows, used = list(head), set()
    from calibinfl.acl.cells import MODEL_NAME

    def emit(ids, sub=None):
        out = []
        for cid in ids:
            if cid in pairs and cid not in used:
                used.add(cid)
                c = pairs[cid]["cell"]
                lab = (f"{MODEL_NAME.get(c.model, c.model)} " if sub is None else "\\quad ") + _short(c)
                out.append(_metric_row(lab, pairs[cid]["m"]))
        return out

    blk = emit(CONFIRM_IDS, sub=True)
    if blk:
        rows += [_block_head("Confirmatory $2\\times2$: \\qwen{}, MATH-500")] + blk
    blk = emit(["r1q7__w3__wiki__samp__math500"]) + emit(sorted(SECOND_STUDY - {"r1q7__w3__wiki__samp__math500"}))
    if blk:
        rows += [r"\midrule", _block_head("Second confirmatory study: MATH-500, sampling")] + blk
    rest = [cid for cid in pairs if cid not in used]
    if rest:
        rows += [r"\midrule", _block_head("Exploratory")]
        for model, bench in GROUP_ORDER + sorted({(pairs[c]["cell"].model, pairs[c]["cell"].bench) for c in rest}
                                                 - set(GROUP_ORDER)):
            ids = [c for c in rest if pairs[c]["cell"].model == model and pairs[c]["cell"].bench == bench]
            # 정렬: 보정원(self, self draws, wiki, wiki draws, 그 밖) → 디코딩(samp, greedy, 온도)
            dec_ord = {"samp": 0, "greedy": 1, "t03": 2, "t10": 3}
            def key(c, cell=None):
                cell = pairs[c]["cell"]
                base = cell.calib.split("_s")[0]
                return (cell.precision, base != "self", base, cell.decoding in ("t03", "t10"), cell.calib,
                        dec_ord.get(cell.decoding, 9))
            ids.sort(key=key)
            if ids:
                rows.append(f"\\quad\\emph{{{MODEL_NAME.get(model, model)}, {BENCH_LONG.get(bench, bench)}}} & & & & & & & & \\\\")
                rows += emit(ids, sub=True)
    rows += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "dev1_metrics.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    nrows = list(head)
    for p in res["pairs"]:
        if p["noise"]:
            c = p["cell"]
            nrows.append(_metric_row(f"{MODEL_NAME.get(c.model, c.model)} BF16 ({DEC_NAME_NOISE.get(c.decoding, c.decoding)}, "
                                     f"{BENCH_LONG.get(c.bench, c.bench)})", p["m"]))
    nrows += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "dev1_noise.tex").write_text("\n".join(nrows) + "\n", encoding="utf-8")


DEC_NAME_NOISE = {"samp2": "samp.\\ rep.", "greedy2": "greedy rep."}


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

SERIES = {"greedy": ("#257de0", "s", "greedy"), "samp": ("#f47230", "o", "sampling, $T=0.6$")}  # dataviz 기본 슬롯 1·2
TEXT2 = "#666666"


def _signed(x, nd=2):
    """유니코드 빼기 기호로 부호를 붙인다 (하이픈 대신)."""
    return f"{x:+.{nd}f}".replace("-", "\u2212")


def fig_interaction(res, path):
    """2×2 상호작용 그림: x = calibration(self, WikiText), 선 = 디코딩, y = BF16(같은 디코딩) 대비 log 비와 95% CI.
    왼쪽 L(공통 6셀 집합의 정답 문제), 오른쪽 CTIR 척도(전체 샘플). 패널마다 D, C, I 와 95% CI, 잡음 바닥 띠.
    색 = 보정 데이터(W3-self 초록, W3-wiki 보라; figE·figF 와 같은 체계), 디코딩 = 표지·선 모양."""
    c2 = res.get("cells2x2")
    if not c2 or any(r["est"] is None for sc in c2.values() for r in sc.values()):
        return None   # 공통 집합이 너무 작으면(문제 < 5) 그리지 않는다
    plt = _plt_paper()
    fams = {"L": res["confirm"], "ctir": res["confirm_ctir"]}
    title = {"L": "Solved problems ($L$)", "ctir": "All samples (CTIR scale)"}
    floors = res.get("floors") or {}
    vals = [r[e] for sc in res["cells2x2"].values() for r in sc.values() for e in ("lo", "hi") if r[e] is not None]
    lo_y, hi_y = min(vals + [0.0]) - 0.06, max(vals + [0.0]) + 0.30
    fig, axs = plt.subplots(1, 2, figsize=(3.03, 2.6), sharey=True)   # ACL 단 폭 그대로(축소 없음)
    for ax, sc in zip(axs, ("L", "ctir")):
        cells = res["cells2x2"][sc]
        fl = max((floors.get(sc) or {}).values(), default=None)
        if fl:
            ax.axhspan(-fl, fl, color="#e6e6e6", lw=0, zorder=0)
        ax.axhline(0, color="#9a9a9a", lw=0.7, zorder=0)
        for dec in ("greedy", "samp"):
            mk, ls, lab = DEC_STYLE[dec]
            off = -0.06 if dec == "greedy" else 0.06
            xs = [0 + off, 1 + off]
            r = [cells[f"self_{dec[0]}"], cells[f"wiki_{dec[0]}"]]
            ys = [x["est"] for x in r]
            ax.plot(xs, ys, color="#4d4d4d", lw=1.0, ls=ls, zorder=2, label=lab)
            for x, y, rr, cond in zip(xs, ys, r, ("self", "wiki")):
                col = COND[cond][1]
                ax.errorbar([x], [y], yerr=[[y - rr["lo"]], [rr["hi"] - y]], fmt=mk, ms=4.5, color=col,
                            mec="white", mew=0.7, elinewidth=1, capsize=0, zorder=3)
        ax.set_xticks([0, 1], ["W3-self", "W3-wiki"])
        for t, cond in zip(ax.get_xticklabels(), ("self", "wiki")):
            t.set_color(COND[cond][1])
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(lo_y, hi_y)
        ax.set_xlabel("calibration data", color=TEXT2)
        ax.set_title(title[sc], fontsize=7.5)
        c6 = fams[sc]["common6"]
        lines = []
        for k in ("D", "C", "I"):
            mark = "*" if c6[k].get("holm_reject") else ""
            lines.append(f"{k} {_signed(c6[k]['est'])}{mark} [{_signed(c6[k]['lo'])}, {_signed(c6[k]['hi'])}]")
        ax.text(0.02, 0.99, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", fontsize=6.2,
                color="#191919", linespacing=1.25)
    ticks = [-0.1, 0.0, 0.25, 0.5, 0.75, 1.0]
    pct = [math.log(1 + t) for t in ticks if lo_y <= math.log(1 + t) <= hi_y]
    labs = [f"{100 * t:+.0f}%".replace("-", "\u2212") if t else "0" for t in ticks if lo_y <= math.log(1 + t) <= hi_y]
    axs[0].set_yticks(pct, labs)
    axs[0].set_ylabel("length vs BF16 (log scale)", color=TEXT2)
    h, lab = axs[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="#4d4d4d", lw=1.0, ls=DEC_STYLE[d][1], marker=DEC_STYLE[d][0], ms=4, mfc="#4d4d4d")
         for d in ("greedy", "samp")]
    h.append(plt.Rectangle((0, 0), 1, 1, color="#e6e6e6"))
    lab = [DEC_STYLE["greedy"][2], DEC_STYLE["samp"][2], "BF16 noise floor"]
    fig.legend(h, lab, frameon=False, fontsize=6.5, loc="upper center", ncol=3, handlelength=1.6,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.0)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


DEC_STYLE = {"greedy": ("s", (0, (3, 1.5)), "greedy"), "samp": ("o", "-", "sampling, $T=0.6$")}


COND = {"bf": ("BF16", "#8c8c8c", (0, (3, 2))), "self": ("W3-self", "#00b894", "-"), "wiki": ("W3-wiki", "#6a4ce2", "-")}
DEC_TITLE = {"g": "greedy", "s": "sampling, $T=0.6$"}


def _plt_paper():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "axes.edgecolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
    return plt


def fig_km(res, path, budget=32768):
    """확증 6셀의 Kaplan-Meier 곡선 (잘림 = budget 에서 censored). 패널 = 디코딩, 선 = BF16 / W3-self / W3-wiki."""
    cd = res.get("confirm_data")
    if not cd:
        return None
    plt = _plt_paper()
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.2), sharey=True)
    for ax, dec in zip(axs, ("g", "s")):
        for cond, (lab, col, ls) in COND.items():
            ts, ss = S.km_curve(cd[f"{cond}_{dec}"])
            ts, ss = ts + [budget], ss + [ss[-1]]
            ax.step([t / 1000 for t in ts], ss, where="post", color=col, ls=ls, lw=1.5, label=lab)
            med = S.km_median(cd[f"{cond}_{dec}"])
            if med is not None:
                ax.plot([med / 1000], [0.5], marker="|", ms=6, color=col)
        ax.axhline(0.5, color="#dddddd", lw=0.8, zorder=0)
        ax.set_xlim(0, budget / 1000)
        ax.set_ylim(0, 1.02)
        ax.set_title(DEC_TITLE[dec], fontsize=7.5)
        ax.set_xlabel("generated tokens (thousands)", color=TEXT2)
    axs[0].set_ylabel("share still generating", color=TEXT2)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=6.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0, 1, 0.9))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_outcomes(res, path):
    """확증 6셀의 샘플 비율: 잘림, 루프(잘리지 않음). 나머지는 정상 종료. 수평 누적 막대, 값 라벨."""
    cd = res.get("confirm_data")
    if not cd:
        return None
    rows = [(f"{COND[c][0]}, {DEC_TITLE[d].split(',')[0]}", S.outcome_shares(cd[f"{c}_{d}"]))
            for d in ("g", "s") for c in ("bf", "self", "wiki")]
    if any(r is None for _, r in rows):
        return None
    plt = _plt_paper()
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    parts = (("truncated", "truncated", "#4d4d4d", None), ("loop_only", "loop, not truncated", "#d0d0d0", "////"))
    ys = list(range(len(rows)))[::-1]
    for y, (name, r) in zip(ys, rows):
        left = 0.0
        for key, lab, col, hatch in parts:
            w = 100 * r[key]
            ax.barh(y, w, left=left, color=col, height=0.62, edgecolor="white", linewidth=1, hatch=hatch,
                    label=lab if y == ys[0] else None)
            left += w
        ax.text(left + 0.6, y, f"{left:.1f}%", va="center", fontsize=6, color="#191919")
    ax.set_yticks(ys, [n for n, _ in rows])
    for t, (n, _) in zip(ax.get_yticklabels(), rows):
        t.set_color(next(v[1] for v in COND.values() if n.startswith(v[0] + ",")))
    ax.set_xlabel("share of samples (%)", color=TEXT2)
    ax.set_xlim(0, max(100 * (r["truncated"] + r["loop_only"]) for _, r in rows) * 1.2 + 1)
    ax.legend(frameon=False, fontsize=6.3, loc="lower right")
    fig.tight_layout(pad=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path


def run(results_root=None, out_root=None, allow_incomplete=False, texts=True):
    out_root = Path(out_root or ROOT / "results")
    loaded = load_cells(results_root, all_cells())
    res = analyse(loaded, allow_incomplete, texts)
    write_markdown(res, out_root / "reports" / "acl_dev1.md", allow_incomplete)
    write_tex(res, out_root / "tables")
    fig_temp(res, out_root / "figures" / "acl_figC_temp.pdf")
    fig_interaction(res, out_root / "figures" / "acl_figD_interaction.pdf")
    fig_km(res, out_root / "figures" / "acl_figE_km.pdf")
    fig_outcomes(res, out_root / "figures" / "acl_figF_outcomes.pdf")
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
