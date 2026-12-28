"""사후 재분석 (3차 내부 리뷰 2026-12-27 대응, 2026-12-28). 모두 맹검 해제 후의 사후(post hoc) 기술이며 어떤 확증 판정도
바꾸지 않는다. results/acl/ 의 jsonl 에서만 계산한다.

    python -m analysis.acl_reanalysis
    → results/tables/reanalysis_macros.tex (본문 수치 매크로), lian_reconcile.tex (논의 절 표), var_components.tex (부록 표),
      results/reports/acl_reanalysis.md

(1) draw 평균 보정 효과. Qwen3-4B-Thinking MATH-500 samp 에서 BF16 과 W3-self·W3-wiki draw 0–4 (열 셀) 모두 정답 샘플이 있는
    공통 문제 집합 P. draw i 마다 C_i = L(wiki_i) − L(self_i) (P 위, 식 1), C̄ = mean_i C_i.
    2단계 부트스트랩(B = 10,000, 시드 0): 반복마다 (a) self draw 다섯과 wiki draw 다섯을 각각 독립 복원 추출하고
    (두 보정원의 같은 번호 draw 는 짝이 아니다: 서로 다른 풀에서 따로 뽑은 창), (b) P 의 문제를 복원 추출해
    C̄* = mean L(wiki*) − mean L(self*). 95% 백분위 구간. 비교용으로 draw 를 짝지어 뽑는 변형도 보고서에 적는다.
(2) 분산 성분(같은 P): draw 간 SD(L_self), SD(L_wiki); draw 0 셀 하나의 문제 부트스트랩 SE; 잡음 바닥(BF16 반복 대 BF16,
    각 쌍의 P*).
(3) AIME 디코딩. AIME 2025(30문제)만, AIME 2024 만, 전체 60문제에서 W3-self greedy·samp 의 CTIR(전체 샘플, Lian et al. 의
    척도: 문제별 평균 토큰의 평균 비 − 1)과 D_CTIR = log(1+CTIR_g) − log(1+CTIR_s) (네 셀 공통 문제, stats.contrast_ctir),
    D_L (stats.contrast, 정답 문제).
(4) Lian et al. 대조 표. 벤치마크별 Lian Table 2 의 INT3-GPTQ CTIR(원문 값을 상수로 둔다, 아래 LIAN), Shin (2026) 의 AIME 2025
    +3.1%, 우리 W3-self greedy·samp CTIR. GSM8K·GPQA-D 는 Deviation 4 셀(사전 등록 9절)이 모두 끝났을 때만 채우고
    (acl_dev4.load: 완료 셀만), 아니면 "--". MATH-500 은 Lian 이 재지 않았다.
(5) 정확도 게이트(기술). 답 단위 위험 인증(사전 등록 5절, acl_risk; α = 0.10, Holm δ = 0.10)을 통과한 MATH-500 samp 설정의
    길이 변화 범위, 길이가 25% 넘게 는 설정 중 인증 실패 수, 모든 MATH-500 samp 양자화 설정에서 Spearman ρ(Δacc, L)
    (Lotfi et al. 2026 의 28쌍 ρ = −0.73 과 같은 종류의 기술 통계).
Deviation 4 셀은 (4) 의 GSM8K·GPQA 칸 말고는 쓰지 않는다.
"""
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]

from qwer.acl import stats as S  # noqa: E402

import acl_dev4 as D4  # noqa: E402
import acl_mech as M  # noqa: E402

B, SEED = 10_000, 0
DRAWS = ("", "_s1", "_s2", "_s3", "_s4")

# Lian et al. (2026), arXiv 2606.25519v2, Table 2: Qwen3-4B-Thinking-2507 INT3 GPTQ, greedy, self Math-CoT calibration,
# CTIR (%) per benchmark (about 100 questions per benchmark, 30 for AIME25, no intervals). Their headline +48.7% is the
# plain mean of these six values; MATH-500 is not among them. Typed from the source (3차 리뷰 C 확인, 2026-12-27).
LIAN = (("aime25", "AIME 2025", 19.2), ("gsm8k", "GSM8K", 27.8), ("gpqa", "GPQA-Diamond", 14.3),
        ("bbh", "BBH", 47.6), ("lcb", "LiveCodeBench", 76.6), ("mbpp", "MBPP", 106.8))
LIAN_MEAN = 48.7
SHIN_AIME25 = 3.1   # Shin (2026, arXiv 2612.01177v1): mean tokens on AIME 2025, T = 0.6, self traces; 95% CI contains 0
GATE_ALPHA = 0.10   # acl_risk.ALPHAS 중 큰 값: 인증 통과 = 위험 ≥ α 귀무가설을 Holm δ=0.10 에서 기각
INFL_BIG = 0.25     # '크게 늘어난' 설정의 기술용 경계(exp(L) − 1 > 25%)


def cell(cid):
    return M._cell_data(cid)


# ---------------------------------------------------------------- (1)(2) draw 평균 C, 분산 성분

def draw_table():
    """(P, T) : T[0] = BF16, T[1..5] = self draw 0–4, T[6..10] = wiki draw 0–4 (P 위 문제별 정답 평균 토큰)."""
    bf = cell("q4b__bf16__none__samp__math500")
    selfs = [cell(f"q4b__w3__self{d}__samp__math500") for d in DRAWS]
    wikis = [cell(f"q4b__w3__wiki{d}__samp__math500") for d in DRAWS]
    if bf is None or not all(selfs) or not all(wikis):
        return None, None
    return S.t_table(bf, *selfs, *wikis)


def per_draw(T, k=5):
    ls = np.array([S._L(T[1 + i], T[0]) for i in range(k)])
    lw = np.array([S._L(T[1 + k + i], T[0]) for i in range(k)])
    return ls, lw


def two_stage(T, k=5, b=B, seed=SEED, paired=False):
    """2단계 부트스트랩 C̄* 값들. paired=True 면 self·wiki 를 같은 draw 번호로 함께 뽑는다(비교용)."""
    rng = np.random.default_rng(seed)
    n = T.shape[1]
    out = np.empty(b)
    for r in range(b):
        di = rng.integers(0, k, k)
        dj = di if paired else rng.integers(0, k, k)
        pi = rng.integers(0, n, n)
        base = T[0][pi].mean()
        lw = np.mean([math.log(T[1 + k + j][pi].mean() / base) for j in dj])
        ls = np.mean([math.log(T[1 + i][pi].mean() / base) for i in di])
        out[r] = lw - ls
    return out


def draw_analysis():
    P, T = draw_table()
    if P is None or len(P) < S.MIN_PROBLEMS:
        return None
    ls, lw = per_draw(T)
    C = lw - ls
    boots = two_stage(T)
    boots_p = two_stage(T, paired=True)
    # 셀 하나(draw 0)의 문제 부트스트랩 SE: 같은 P, 같은 생성기 규칙
    idx = S.boot_index(len(P), np.random.default_rng(SEED), B)
    se_self = float(np.std(S._L(T[1][idx], T[0][idx]), ddof=1))
    se_wiki = float(np.std(S._L(T[6][idx], T[0][idx]), ddof=1))
    return {"n": len(P), "L_self": ls.tolist(), "L_wiki": lw.tolist(), "C": C.tolist(), "C_mean": float(C.mean()),
            "ci": S.ci(boots), "ci_paired": S.ci(boots_p), "sd_self": float(np.std(ls, ddof=1)),
            "sd_wiki": float(np.std(lw, ddof=1)), "se_self": se_self, "se_wiki": se_wiki}


def noise_floors():
    out = {}
    for dec, rep in (("samp", "samp2"), ("greedy", "greedy2")):
        a, b = cell(f"q4b__bf16__none__{rep}__math500"), cell(f"q4b__bf16__none__{dec}__math500")
        if a and b:
            r = S.length_L(a, b, b=2000)
            out[dec] = abs(r["L"]) if r["L"] is not None else None
    return out


# ---------------------------------------------------------------- (3) AIME 디코딩

def _sub(d, prefix):
    return {p: v for p, v in d.items() if p.startswith(prefix)} if d else None


def aime_decoding():
    ids = {"bf_s": "q4b__bf16__none__samp__aime", "bf_g": "q4b__bf16__none__greedy__aime",
           "self_s": "q4b__w3__self__samp__aime", "self_g": "q4b__w3__self__greedy__aime"}
    c = {k: cell(v) for k, v in ids.items()}
    if not all(c.values()):
        return None
    out = {}
    for scope, pre in (("aime25", "aime25-"), ("aime24", "aime24-"), ("aime", "aime")):
        cc = {k: _sub(v, pre) for k, v in c.items()}
        keys, terms = S.PAIRWISE["D"]
        g, s = S.ctir(cc["self_g"], cc["bf_g"]), S.ctir(cc["self_s"], cc["bf_s"])
        dc = S.contrast_ctir([cc[k] for k in keys], terms)
        dl = S.contrast([cc[k] for k in keys], terms)
        out[scope] = {"greedy": g, "samp": s, "D_ctir": {k: v for k, v in dc.items() if k != "boots"},
                      "D_L": {k: v for k, v in dl.items() if k != "boots"}}
    return out


def math_hard_decoding(levels=(4, 5)):
    """MATH-500 의 어려운 문제(level 4–5)만으로 D_L (네 셀 공통 P*, stats.PAIRWISE['D']): 디코딩 효과가 MATH 안에서
    난이도와 함께 커지는지 (AIME 의 D 와 비교용)."""
    lv = M._levels()
    ids = {"bf_s": "q4b__bf16__none__samp__math500", "bf_g": "q4b__bf16__none__greedy__math500",
           "self_s": "q4b__w3__self__samp__math500", "self_g": "q4b__w3__self__greedy__math500"}
    c = {k: cell(v) for k, v in ids.items()}
    if lv is None or not all(c.values()):
        return None
    cc = {k: {p: v for p, v in d.items() if lv.get(p) in levels} for k, d in c.items()}
    keys, terms = S.PAIRWISE["D"]
    r = S.contrast([cc[k] for k in keys], terms)
    return {k: v for k, v in r.items() if k != "boots"}


def mean_tokens(cid):
    d = cell(cid)
    return float(np.mean([s["n_gen_tokens"] for v in d.values() for s in v])) if d else None


# ---------------------------------------------------------------- (4) Lian 대조 표

def ours_ctir(bench):
    """W3-self greedy·samp CTIR (BF16 같은 디코딩 대비). aime25 는 AIME 셀의 aime25 문제만, gsm8k·gpqa 는 Deviation 4 셀이
    완료됐을 때만, 그 밖은 None."""
    if bench == "aime25":
        res = {}
        for dec in ("greedy", "samp"):
            q, b = cell(f"q4b__w3__self__{dec}__aime"), cell(f"q4b__bf16__none__{dec}__aime")
            res[dec] = S.ctir(_sub(q, "aime25-"), _sub(b, "aime25-")) if q and b else None
        return res
    if bench in ("gsm8k", "gpqa", "math500"):
        res = {}
        for dec in ("greedy", "samp"):
            ld = D4.load if bench in D4.BENCHES else cell
            q, b = ld(f"q4b__w3__self__{dec}__{bench}"), ld(f"q4b__bf16__none__{dec}__{bench}")
            res[dec] = S.ctir(q, b) if q and b else None
        return res
    return None


def _m(x, fmt):
    return format(x, fmt).replace("-", "$-$")


def _pt(r):
    return "--" if not r or r.get("ctir") is None else _m(100 * r["ctir"], "+.1f")


def _ci(r):
    return "" if not r or r.get("ctir") is None else f"[{_m(100 * r['lo'], '+.1f')}, {_m(100 * r['hi'], '+.1f')}]"


def lian_table():
    """논의 절 표: 행 = 벤치마크, 열 = greedy(Lian, 우리), 샘플링(Shin, 우리). 우리 값 아래 줄에 95% 구간."""
    rows, data = [], {}
    rows += [r"% generated by analysis/acl_reanalysis.py; Lian et al. (2026, Table 2) and Shin (2026) values are typed from",
             r"% the sources (see LIAN, SHIN_AIME25 in the script); our values are computed from results/acl/**.jsonl.",
             r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Greedy} & \multicolumn{2}{c}{Sampling} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
             r"Benchmark & Lian & Ours & Shin & Ours \\", r"\midrule"]
    for key, name, lian in LIAN:
        o = ours_ctir(key)
        data[key] = o
        shin = _m(SHIN_AIME25, "+.1f") if key == "aime25" else ""
        if o is None:   # 측정하지 않은 벤치마크
            rows.append(f"{name} & {_m(lian, '+.1f')} & n.m. & {shin} & n.m. \\\\")
            continue
        if key in ("gsm8k", "gpqa") and not (o.get("greedy") or o.get("samp")):
            rows.append(f"% TODO(dev4): {name} row fills in automatically when the Deviation 4 cells are complete.")
        rows.append(f"{name} & {_m(lian, '+.1f')} & {_pt(o.get('greedy'))} & {shin} & {_pt(o.get('samp'))} \\\\")
        if o.get("greedy") or o.get("samp"):
            rows.append(f" & & {{\\scriptsize {_ci(o.get('greedy'))}}} & & {{\\scriptsize {_ci(o.get('samp'))}}} \\\\")
    rows.append(f"Mean of six & {_m(LIAN_MEAN, '+.1f')} & & & \\\\")
    o = ours_ctir("math500")
    data["math500"] = o
    rows += [r"\midrule", f"MATH-500 & n.r. & {_pt(o.get('greedy'))} & & {_pt(o.get('samp'))} \\\\",
             f" & & {{\\scriptsize {_ci(o.get('greedy'))}}} & & {{\\scriptsize {_ci(o.get('samp'))}}} \\\\",
             r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows) + "\n", data


# ---------------------------------------------------------------- (5) 정확도 게이트

def accuracy_gate():
    import acl_risk as R
    from acl_report import load_cells
    from qwer.acl.cells import tier_cells

    loaded = load_cells(None, tier_cells("all") + tier_cells("P1_fallback"))
    passing, failing = [], []
    for model in R.MODELS:
        blk = R.math500_block(loaded, model, False)
        if not blk:
            continue
        ref, cands, probs, loss, _ = blk
        V = loss.sum(1).tolist()
        _, passed = R.certify(V, len(probs), GATE_ALPHA)
        b = cell(ref.id)
        for c, ok in zip(cands, passed.tolist()):
            r = S.length_L(cell(c.id), b, b=2000)
            (passing if ok else failing).append({"cell": c.id, "L": r["L"]})
    # 모든 MATH-500 samp 양자화 설정 (Deviation 4 제외, draw·혼합·RTN 포함)
    pts = []
    for f in sorted((ROOT / "results" / "acl").glob("*/*__samp__math500.jsonl")):
        cid = f.stem
        m, prec, cal, dec, bench = cid.split("__")
        if prec == "bf16" or M.is_dev4(f"{m}__{prec}__{cal}", bench) or M.is_late_cell(cid):
            continue
        q, b = cell(cid), cell(f"{m}__bf16__none__samp__math500")
        if not q or not b:
            continue
        acc = lambda d: float(np.mean([s["correct"] for v in d.values() for s in v]))  # noqa: E731
        r = S.length_L(q, b, b=2000)
        if r["L"] is not None:
            pts.append({"cell": cid, "L": r["L"], "dacc": acc(q) - acc(b)})
    rho = M.spearman([p["dacc"] for p in pts], [p["L"] for p in pts]) if len(pts) >= 4 else None
    big = [p for p in passing + failing if p["L"] is not None and math.exp(p["L"]) - 1 > INFL_BIG]
    return {"passing": passing, "failing": failing, "big_n": len(big),
            "big_fail": sum(1 for p in big if p in failing), "rho": rho, "n_rho": len(pts), "points": pts}


# ---------------------------------------------------------------- 출력

def _pctv(x):
    """log 값 → exp(x)−1 정수 백분율 문자열(LaTeX)."""
    v = 100 * (math.exp(x) - 1)
    return f"${'-' if v < 0 else '+'}{abs(v):.0f}\\%$"


def _s2(x, d=2):
    return f"${'-' if x < 0 else '+'}{abs(x):.{d}f}$"


def _ci_s(lo, hi, d=2):
    return f"[{_s2(lo, d)}, {_s2(hi, d)}]"


def _pct1(x):
    return f"${'-' if x < 0 else '+'}{abs(100 * x):.1f}\\%$"


def macros(dr, nf, ad, gate, hard=None, toks=None):
    out = ["% generated by analysis/acl_reanalysis.py (post hoc, 2026-12-28); do not edit"]
    # 수식 안에서도 쓸 수 있게 $...$ 대신 \ensuremath{...} 로 쓴다 (예: $\bar C=\drawCmean$).
    def add(k, v):
        v = re.sub(r"[$]([^$]*)[$]", lambda m: "\\ensuremath{" + m.group(1) + "}", str(v))
        out.append("\\newcommand{\\" + k + "}{" + v + "}")

    if dr:
        add("drawN", dr["n"])
        add("drawCzero", _s2(dr["C"][0]))
        add("drawCzeroPct", _pctv(dr["C"][0]))
        add("drawCmin", _s2(min(dr["C"])))
        add("drawCmax", _s2(max(dr["C"])))
        add("drawCmean", _s2(dr["C_mean"]))
        add("drawCmeanPct", _pctv(dr["C_mean"]))
        add("drawCci", _ci_s(*dr["ci"]))
        add("drawCciPct", f"[{_pctv(dr['ci'][0])}, {_pctv(dr['ci'][1])}]")
        add("drawSDself", f"{dr['sd_self']:.3f}")
        add("drawSDwiki", f"{dr['sd_wiki']:.3f}")
        add("cellSEself", f"{dr['se_self']:.3f}")
        add("cellSEwiki", f"{dr['se_wiki']:.3f}")
        add("drawSDratio", f"{dr['sd_self'] / dr['se_self']:.0f}")
    if nf.get("samp") is not None:
        add("floorSamp", f"{nf['samp']:.3f}")
    if nf.get("greedy") is not None:
        add("floorGreedy", f"{nf['greedy']:.3f}")
    if ad:
        a25, aall = ad["aime25"], ad["aime"]
        add("aimeGctir", _pct1(a25["greedy"]["ctir"]))
        add("aimeGci", f"[{_pct1(a25['greedy']['lo'])}, {_pct1(a25['greedy']['hi'])}]")
        add("aimeSctir", _pct1(a25["samp"]["ctir"]))
        add("aimeSci", f"[{_pct1(a25['samp']['lo'])}, {_pct1(a25['samp']['hi'])}]")
        add("aimeDctir", _s2(a25["D_ctir"]["est"], 3))
        add("aimeDci", _ci_s(a25["D_ctir"]["lo"], a25["D_ctir"]["hi"], 3))
        add("aimeN", a25["D_ctir"]["n"])
        add("aimeallDctir", _s2(aall["D_ctir"]["est"]))
        add("aimeallDci", _ci_s(aall["D_ctir"]["lo"], aall["D_ctir"]["hi"]))
        add("aimeallDL", _s2(aall["D_L"]["est"], 3))
        add("aimeallDLci", _ci_s(aall["D_L"]["lo"], aall["D_L"]["hi"], 3))
        add("aimeallDLn", aall["D_L"]["n"])
    if hard and hard.get("est") is not None:
        add("mathHardD", _s2(hard["est"]))
        add("mathHardDci", _ci_s(hard["lo"], hard["hi"]))
        add("mathHardN", hard["n"])
    for k, v in (toks or {}).items():
        if v is not None:
            add(k, f"{v / 1000:.1f}k")
    if gate:
        Ls = [p["L"] for p in gate["passing"] if p["L"] is not None]
        if Ls:
            add("gateN", len(Ls))
            add("gateLmin", _pct1(math.exp(min(Ls)) - 1))
            add("gateLmax", _pct1(math.exp(max(Ls)) - 1))
        add("gateBigN", gate["big_n"])
        add("gateBigFail", gate["big_fail"])
        if gate["rho"] is not None:
            add("accLenRho", _s2(gate["rho"]))
            add("accLenN", gate["n_rho"])
    return "\n".join(out) + "\n"


def var_table(dr, nf):
    """부록 표: Qwen3-4B-T MATH-500 샘플링에서 L 의 변동 원천 (log 척도). 한 단 폭(9pt)에 맞게 짧은 행 이름."""
    t = [r"% generated by analysis/acl_reanalysis.py (post hoc); do not edit", r"\begin{tabular}{@{}lr@{}}", r"\toprule",
         r"Source of variation in $\Lm$ & log scale \\", r"\midrule"]
    if nf.get("samp") is not None:
        t.append(f"Decoding repeat, sampling & {nf['samp']:.3f} \\\\")
    if nf.get("greedy") is not None:
        t.append(f"Decoding repeat, greedy & {nf['greedy']:.3f} \\\\")
    if dr:
        t.append(f"Bootstrap SE of one cell (self / wiki) & {dr['se_self']:.3f} / {dr['se_wiki']:.3f} \\\\")
        t.append(f"SD over five draws (self / wiki) & {dr['sd_self']:.3f} / {dr['sd_wiki']:.3f} \\\\")
        t.append(f"Calibration source: draw-averaged $\\bar C$ & {_s2(dr['C_mean'], 3)} \\\\")
        t.append(r"\midrule")
        t.append(r"Per-draw $C_i$, draws 0--4 & \\")
        t.append(r"\multicolumn{2}{@{}r@{}}{" + ", ".join(_s2(c) for c in dr["C"]) + r"} \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(t) + "\n"


def report(dr, nf, ad, lian_data, gate):
    f = lambda x, d=3: "–" if x is None else f"{x:+.{d}f}"  # noqa: E731
    L = ["# 사후 재분석 (3차 리뷰 대응) / post hoc reanalysis", "",
         f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 모두 맹검 해제 후 사후 기술, 확증 판정 불변", ""]
    if dr:
        L += ["## (1) draw 평균 보정 효과 (q4b MATH-500 samp, BF16 + self·wiki draw 0–4 공통 P)", "",
              f"- n = {dr['n']}", "- C_i (draw 0–4): " + ", ".join(f(c) for c in dr["C"]),
              f"- L_self: " + ", ".join(f(c) for c in dr["L_self"]), f"- L_wiki: " + ", ".join(f(c) for c in dr["L_wiki"]),
              f"- C̄ = {f(dr['C_mean'])} (exp−1 = {100 * (math.exp(dr['C_mean']) - 1):+.1f}%)",
              f"- 2단계 부트스트랩 95% (draw 독립 추출, 주): [{f(dr['ci'][0])}, {f(dr['ci'][1])}] = "
              f"[{100 * (math.exp(dr['ci'][0]) - 1):+.1f}%, {100 * (math.exp(dr['ci'][1]) - 1):+.1f}%]",
              f"- 비교: draw 짝 추출 [{f(dr['ci_paired'][0])}, {f(dr['ci_paired'][1])}]; 이전 임시 계산 [+0.443, +0.671]",
              f"- draw 간 SD: self {dr['sd_self']:.4f}, wiki {dr['sd_wiki']:.4f}; 셀 하나 부트스트랩 SE: self {dr['se_self']:.4f}, "
              f"wiki {dr['se_wiki']:.4f}", ""]
    L += [f"## (2) 잡음 바닥 |L|: samp {nf.get('samp')}, greedy {nf.get('greedy')}", ""]
    if ad:
        L += ["## (3) AIME 디코딩 (W3-self, BF16 같은 디코딩 대비)", "",
              "| 범위 | CTIR greedy [95%] | CTIR samp [95%] | D_CTIR [95%] (n, p) | D_L [95%] (n) |", "|---|---|---|---|---|"]
        for k, v in ad.items():
            g, s, dc, dl = v["greedy"], v["samp"], v["D_ctir"], v["D_L"]
            L.append(f"| {k} | {100 * g['ctir']:+.1f}% [{100 * g['lo']:+.1f}, {100 * g['hi']:+.1f}] | "
                     f"{100 * s['ctir']:+.1f}% [{100 * s['lo']:+.1f}, {100 * s['hi']:+.1f}] | "
                     f"{f(dc['est'])} [{f(dc['lo'])}, {f(dc['hi'])}] ({dc['n']}, {dc['p']:.4f}) | "
                     f"{f(dl['est'])} [{f(dl['lo'])}, {f(dl['hi'])}] ({dl['n']}) |")
        L.append("")
    L += ["## (4) Lian 대조 (우리 W3-self CTIR)", ""]
    for k, v in lian_data.items():
        if v is None:
            L.append(f"- {k}: 측정 안 함")
        else:
            L.append(f"- {k}: " + ", ".join(f"{dec} " + ("–" if not r else f"{100 * r['ctir']:+.1f}% [{100 * r['lo']:+.1f}, "
                                                       f"{100 * r['hi']:+.1f}] (n={r['n']})") for dec, r in v.items()))
    if gate:
        L += ["", f"## (5) 정확도 게이트 (위험 인증 α = {GATE_ALPHA})", ""]
        for p in gate["passing"]:
            L.append(f"- 통과 `{p['cell']}`: exp(L)−1 = {100 * (math.exp(p['L']) - 1):+.1f}%")
        for p in gate["failing"]:
            L.append(f"- 실패 `{p['cell']}`: exp(L)−1 = {100 * (math.exp(p['L']) - 1):+.1f}%")
        L.append(f"- 길이 +25% 초과 {gate['big_n']}개 중 인증 실패 {gate['big_fail']}개")
        L.append(f"- Spearman ρ(Δacc, L), MATH-500 samp 양자화 설정 {gate['n_rho']}개: {f(gate['rho'], 2)}")
        for p in sorted(gate["points"], key=lambda p: p["dacc"]):
            L.append(f"  - `{p['cell']}`: Δacc {100 * p['dacc']:+.1f} pt, exp(L)−1 {100 * (math.exp(p['L']) - 1):+.1f}%")
    return "\n".join(L) + "\n"


def main():
    dr, nf, ad = draw_analysis(), noise_floors(), aime_decoding()
    lt, lian_data = lian_table()
    gate = accuracy_gate()
    hard = math_hard_decoding()
    # BF16 의 전체 샘플 평균 출력 길이 (샘플링): 출력이 긴 벤치마크에서만 디코딩 효과가 보인다는 서술의 근거
    toks = {"bfTokMath": mean_tokens("q4b__bf16__none__samp__math500"), "bfTokAime": mean_tokens("q4b__bf16__none__samp__aime")}
    tdir = ROOT / "results" / "tables"
    (tdir / "reanalysis_macros.tex").write_text(macros(dr, nf, ad, gate, hard, toks), encoding="utf-8")
    (tdir / "lian_reconcile.tex").write_text(lt, encoding="utf-8")
    (tdir / "var_components.tex").write_text(var_table(dr, nf), encoding="utf-8")
    rp = ROOT / "results" / "reports" / "acl_reanalysis.md"
    rp.write_text(report(dr, nf, ad, lian_data, gate) + f"\n## (3b) MATH-500 level 4–5 D_L: {hard}\n\n"
                  f"## BF16 샘플링 평균 출력 토큰: {toks}\n", encoding="utf-8")
    print(rp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
