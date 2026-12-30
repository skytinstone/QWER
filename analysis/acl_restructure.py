"""구조 개편 원고(paper/acl/main_restructure.tex)용 표·매크로·그림 (2026-12-28). 표시 방식만 바꾼 사후 기술이며 어떤 판정도
계산하거나 바꾸지 않는다. results/acl/ 의 jsonl 에서만 계산한다.

    python -m analysis.acl_restructure                  # Deviation 4·5 셀은 가린다: 표에 TBD
    ACL_RS_UNMASK=1 python -m analysis.acl_restructure  # 최종 분석(사전 등록 9.3·10.6 의 시각) 뒤에만

출력
- results/tables/rs_main.tex      본문 Table 1. (A) 보정 소스(E1), (B) MATH-500·AIME, (C) MATH 난이도·GSM8K·GPQA-D.
                                   행마다(패널 A 는 패널 전체) BF16 과 그 행의 모든 양자화 설정이 정답 샘플을 가진 공통 문제
                                   집합에서 Self·WikiText 의 길이 변화 exp(L̄)−1 과 Gap exp(L̄_wiki − L̄_self)−1. L̄ 은 draw 별 L(식 1)의
                                   평균. MATH-500 샘플링(난이도 포함)은 draw 0–4 다섯 개, 나머지는 draw 0(†). 정확도는 모든 문제.
- results/tables/rs_main_ci.tex   같은 행의 95% 구간(부록). draw 가 여럿이면 2단계 부트스트랩(소스별 draw 복원 추출 후 문제,
                                   acl_reanalysis.two_stage 와 같은 방식; Gap 은 그 함수 그대로), draw 0 행은 문제 부트스트랩.
- results/tables/rs_models.tex    본문 Table 2. 모델·설정별 BF16·Self·WikiText 의 정확도, 공통 문제 위 정답 평균 토큰, 길이 변화.
- results/tables/rs_models_ci.tex 같은 행의 길이 변화 95% 구간(부록).
- results/tables/rs_prior.tex     본문 Table 3. 선행 보고(원문 값, 아래 상수)와 가장 가까운 우리 설정(계산값).
- results/tables/rs_macros.tex    본문 인용 수치 \\rsv{key}.
- results/tables/rs_byk.tex       부록 표(사후 기술): BF16 이 푼 문제를 WikiText 다섯 draw 중 푼 draw 수 k 로 나눠 k 별 길이 변화.
- results/tables/rs_serving.tex   부록 표: acl_dev5.serving_table 의 서빙 비용 모형(바이트/정답, BF16 = 1). 계산은 acl_dev5, 여기는 조판.
표의 행은 acl_dev4.table_row(= acl_dev5.table_row)가 계산한다. 공통 문제가 20 개 미만인 행은 길이·토큰 칸을 비운다.
- results/figures/rs_acc_len.pdf, results/reports/rs_acc_len.md   부록 그림: MATH-500 샘플링의 모든 양자화 설정(Deviation 4·5
                                   제외)의 정확도 변화 대 길이 변화, 같은 모델 안에서 정확도 변화가 2점 이내인데 길이 차이의
                                   95% 구간이 0 을 벗어나는 쌍.
Deviation 4·5 셀(acl_mech.is_dev4, is_late_cell, is_late_prefix)은 ACL_RS_UNMASK=1 일 때만 읽는다.
"""
import itertools
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]

from calibinfl.acl import stats as S  # noqa: E402

import acl_dev4 as D4  # noqa: E402
import acl_dev5 as D5  # noqa: E402
import acl_mech as M  # noqa: E402
import acl_reanalysis as R  # noqa: E402

UNMASK = os.environ.get("ACL_RS_UNMASK") == "1"
B, SEED = 10_000, 0
DRAWS = ("", "_s1", "_s2", "_s3", "_s4")
TAB, FIG, REP = ROOT / "results" / "tables", ROOT / "results" / "figures", ROOT / "results" / "reports"
TBD = r"\rstbd"   # 본문에서 정의: 가려진(또는 덜 끝난) 값
NR = "n.r."   # 실행하지 않음: plan.yaml 어느 등급에도 없고 결과도 없는 셀(Table 3 의 Deviation 8 초안 셀, 저자 결정 2026-12-29)

# 선행 보고 값은 원문에서 타이핑한 상수다(acl_reanalysis.LIAN·SHIN_AIME25 와 같은 출처, main.tex 의 옛 Table 1).
PRIOR = (
    ("lian", r"\citet{lian2026quantizationinflates}", "Qwen3-4B-Thinking-2507", "self traces, OpenR1-Math", "greedy",
     r"CTIR $+48.7\%$, mean of six benchmarks (no MATH-500)"),
    ("shin", r"\pilotcite", "Qwen3-4B-Thinking-2507", "self traces, OpenR1-Math", r"$T=0.6$",
     r"mean tokens $+3.1\%$ on AIME 2025, 95\% CI contains 0"),
    ("ratio", r"\citet{bao2026ratio}", "Qwen3-4B, thinking mode", "WikiText-2", r"$T=0.6$",
     r"mean length 7.15k (BF16) vs.\ 16.61k"),
    ("tempquant", r"\citet{athmaram2026tempquant}", "Qwen3-4B", "not stated (third-party checkpoint)", r"$T=0.6$",
     r"responses at the length limit: 2.6\% (BF16) vs.\ 83.7\%"),
    ("lotfi", r"\citet{lotfi2026quantizedthinklonger}", "R1-Distill-Qwen-1.5B", r"self traces, NuminaMath, $128\times2048$",
     "--", r"$+32\%$ on MATH-500"),
)


# ---------------------------------------------------------------- 읽기

def masked(cid):
    m, prec, cal, dec, bench = cid.split("__")
    prefix = f"{m}__{prec}__{cal}"
    return M.is_dev4(prefix, bench) or M.is_late_cell(cid) or M.is_late_prefix(prefix)


P16_CELLS = ("r1l8__bf16__none__samp__math500",) + tuple(f"r1l8__w3__{c}__samp__math500" for c in ("self", "wiki", "self_s1", "wiki_s1"))
_P16_READY = None


def p16_ready():
    """Deviation 10 (사전 등록 15.5): R1-Llama-8B 셀은 다섯 개가 모두 끝나기 전에는 어떤 값(정확도·잘림 포함)도 열지 않는다."""
    global _P16_READY
    if _P16_READY is None:
        try:
            _P16_READY = all(D4.load(c) is not None for c in P16_CELLS)
        except (ValueError, KeyError):
            _P16_READY = False
    return _P16_READY


def cell(cid):
    """완료된 셀만. 가려진 셀이면 None. R1-Llama-8B(P16)는 다섯 셀이 다 끝나야 연다."""
    if masked(cid) and not UNMASK:
        return None
    if cid.startswith("r1l8__") and not p16_ready():
        return None
    try:
        return D4.load(cid)
    except (ValueError, KeyError):
        return None


def acc(d, keep=None):
    v = [s["correct"] for p, ss in d.items() if keep is None or p in keep for s in ss]
    return 100 * float(np.mean(v)) if v else None


def sub(d, keep):
    return {p: v for p, v in d.items() if p in keep}


# ---------------------------------------------------------------- 한 행

# 행 계산은 analysis/acl_dev4.py 의 table_row (acl_dev5.table_row 와 같은 함수)가 한다. 이 파일은 조판만 한다.
row = D4.table_row
MIN_N = 20   # 공통 문제가 이보다 적은 행은 길이·토큰 칸을 비우고 정확도만 적는다(모든 표에 같은 규칙)


def short(r):
    return r is not None and r.get("n") is not None and r["n"] < MIN_N


def draws(m, prec, cal, dec, bench, k=5):
    return [cell(f"{m}__{prec}__{cal}{d}__{dec}__{bench}") for d in DRAWS[:k]]


def bf16(m, dec, bench):
    return cell(f"{m}__bf16__none__{dec}__{bench}")


# ---------------------------------------------------------------- Table 1

E1 = (("r1trace", "R1 traces", "template + reasoning", "math reasoning", "other model"),
      ("wikithink", "WikiText in template", "template + reasoning", "general text", "human"),
      ("human", "Reference solutions", "plain", "math solutions", "human (edited)"),
      ("selfchat", "Self chat traces", "template + reasoning", "general chat", "same model"))


def e1_arms():
    """사전 등록 9.3 의 draw 규칙: P8 네 셀이 모두 있으면 draw 0·1 평균, 아니면 draw 0 만."""
    d0 = {a: cell(f"q4b__w3__{a}__samp__math500") for a, *_ in E1}
    d1 = {a: cell(f"q4b__w3__{a}_s1__samp__math500") for a, *_ in E1}
    use1 = all(v is not None for v in d1.values())
    return {a: ([d0[a], d1[a]] if use1 else [d0[a]]) if d0[a] is not None else None for a in d0}, (2 if use1 else 1)


def panel_a():
    bf = bf16("q4b", "samp", "math500")
    selfs, wikis = draws("q4b", "w3", "self", "samp", "math500"), draws("q4b", "w3", "wiki", "samp", "math500")
    arms, k = e1_arms()
    have = [c for a in arms.values() if a for c in a]
    P, T = S.t_table(bf, *selfs, *wikis, *have)
    keep = set(P)
    out = {"n": len(P), "k_arm": k, "rows": {}}
    anchors = row(bf, selfs, wikis, keep=keep, ci=False, acc_all=True)
    out["rows"]["self"] = anchors["self"]
    out["rows"]["wiki"] = anchors["wiki"]
    out["acc_bf"], out["tok_bf"] = anchors["acc_bf"], anchors["tok_bf"]
    for a, *_ in E1:
        r = row(bf, arms[a], None, keep=keep, ci=False, acc_all=True) if arms[a] else None
        out["rows"][a] = r["self"] if r and "self" in r else None
    return out


def table1():
    q = "q4b"
    lv = M._levels() or {}
    bf_s, bf_g = bf16(q, "samp", "math500"), bf16(q, "greedy", "math500")
    rows = {}
    rows["math_samp"] = row(bf_s, draws(q, "w3", "self", "samp", "math500"), draws(q, "w3", "wiki", "samp", "math500"))
    rows["math_greedy"] = row(bf_g, draws(q, "w3", "self", "greedy", "math500", 1), draws(q, "w3", "wiki", "greedy", "math500", 1))
    rows["aime_samp"] = row(bf16(q, "samp", "aime"), draws(q, "w3", "self", "samp", "aime", 1), draws(q, "w3", "wiki", "samp", "aime", 1))
    rows["aime_greedy"] = row(bf16(q, "greedy", "aime"), draws(q, "w3", "self", "greedy", "aime", 1),
                              draws(q, "w3", "wiki", "greedy", "aime", 1))
    for k in range(1, 6):
        keep = {p for p, v in lv.items() if v == k}
        rows[f"level{k}"] = row(bf_s, draws(q, "w3", "self", "samp", "math500"), draws(q, "w3", "wiki", "samp", "math500"),
                                keep=keep)
    for b in ("gsm8k", "gpqa"):
        rows[f"{b}_samp"] = row(bf16(q, "samp", b), draws(q, "w3", "self", "samp", b, 1), draws(q, "w3", "wiki", "samp", b, 1))
    return rows


# ---------------------------------------------------------------- Table 2

def table2():
    out = {}
    out["q4b_w3"] = row(bf16("q4b", "samp", "math500"), draws("q4b", "w3", "self", "samp", "math500"),
                        draws("q4b", "w3", "wiki", "samp", "math500"))
    out["q4b_w4"] = row(bf16("q4b", "samp", "math500"), draws("q4b", "w4", "self", "samp", "math500", 1),
                        draws("q4b", "w4", "wiki", "samp", "math500", 1))
    out["q4b_a3"] = D5.table_row(bf16("q4b", "samp", "math500"), draws("q4b", "a3", "self", "samp", "math500", 1),
                        draws("q4b", "a3", "wiki", "samp", "math500", 1))
    out["q4h_w3"] = row(bf16("q4h", "samp", "math500"), draws("q4h", "w3", "self", "samp", "math500", 1),
                        draws("q4h", "w3", "wiki", "samp", "math500", 1))
    r7s, r7w = draws("r1q7", "w3", "self", "samp", "math500", 2), draws("r1q7", "w3", "wiki", "samp", "math500", 2)
    if r7s[1] is None or r7w[1] is None:   # 사전 등록 10.3: draw 1 이 둘 다 있을 때만 draw 평균
        r7s, r7w = r7s[:1], r7w[:1]
    out["r1q7_w3"] = D5.table_row(bf16("r1q7", "samp", "math500"), r7s, r7w)
    out["r1q7_numina"] = row(bf16("r1q7", "samp", "math500"), [cell("r1q7__w3__numina__samp__math500")], None)
    out["r1q7_aime"] = row(bf16("r1q7", "samp", "aime"), draws("r1q7", "w3", "self", "samp", "aime", 1),
                           draws("r1q7", "w3", "wiki", "samp", "aime", 1))
    out["r1q1_numina"] = row(bf16("r1q1", "samp", "math500"), [cell("r1q1__w3__numina__samp__math500")], None)
    out["q3r1_w3"] = row(bf16("q3r1", "samp", "math500"), draws("q3r1", "w3", "self", "samp", "math500", 1), None)
    # Deviation 10: R1-Llama-8B draw 0·1 평균 (본문 문장 매크로용, 표 행은 표 3·부록 표 9)
    out["r1l8_w3"] = D5.table_row(bf16("r1l8", "samp", "math500"), draws("r1l8", "w3", "self", "samp", "math500", 2),
                                  draws("r1l8", "w3", "wiki", "samp", "math500", 2))
    return out


# ---------------------------------------------------------------- Table 3 (선행 보고)

def prior_ours():
    """선행 보고 행마다 우리 값(계산). GSM8K·GPQA 는 가려져 있으면 TBD."""
    out = {}
    a = R.ours_ctir("aime25")
    out["lian_aime25"] = a.get("greedy")
    out["shin"] = a.get("samp")
    for b in ("gsm8k", "gpqa"):
        q, bb = cell(f"q4b__w3__self__greedy__{b}"), cell(f"q4b__bf16__none__greedy__{b}")
        out[f"lian_{b}"] = S.ctir(q, bb) if q and bb else None
    q, bb = cell("q4h__w3__wiki__samp__math500"), cell("q4h__bf16__none__samp__math500")
    out["ratio"] = S.ctir(q, bb)
    q, bb = cell("r1q1__w3__numina__samp__math500"), cell("r1q1__bf16__none__samp__math500")
    out["lotfi"] = S.ctir(q, bb)
    out["lotfi_L"] = S.length_L(q, bb)
    return out


# ---------------------------------------------------------------- 사후 기술: 공통 집합, 맞힌 draw 수 (열린 셀만)

def common_sets():
    """Self 다섯 draw 평균을 두 공통 집합에서: (i) BF16·Self 5·WikiText 5 공통(본표 행), (ii) BF16·Self 5 공통.
    BF16 의 정답 평균 토큰을 두 집합과 BF16 이 푼 모든 문제에서."""
    bf = bf16("q4b", "samp", "math500")
    selfs, wikis = draws("q4b", "w3", "self", "samp", "math500"), draws("q4b", "w3", "wiki", "samp", "math500")
    both, only = row(bf, selfs, wikis), row(bf, selfs, None)
    tb = [S.correct_mean_tokens(v) for v in bf.values()]
    tb = [t for t in tb if t is not None]
    return {"both": both, "self_only": only, "bf_all_n": len(tb), "bf_all_tok": float(np.mean(tb)) / 1000}


def solved_by_k():
    """BF16 이 푼 문제마다 k = WikiText 다섯 draw 중 그 문제를 푼(정답 샘플이 있는) draw 수. k 별로
    L_k = log(Σ_p T̄_wiki(p) / Σ_p T_bf(p)), T̄_wiki(p) = 푼 draw 들의 정답 평균 토큰의 평균. 문제 부트스트랩(그룹 안)."""
    bf = bf16("q4b", "samp", "math500")
    wikis = draws("q4b", "w3", "wiki", "samp", "math500")
    if bf is None or any(c is None for c in wikis):
        return None
    tw = [{p: S.correct_mean_tokens(v) for p, v in c.items()} for c in wikis]
    groups = {k: [] for k in range(6)}
    for p, v in bf.items():
        t = S.correct_mean_tokens(v)
        if t is None:
            continue
        sol = [d[p] for d in tw if d.get(p) is not None]
        groups[len(sol)].append((t, float(np.mean(sol)) if sol else None))
    out = {}
    for k, gr in groups.items():
        o = {"n": len(gr)}
        if k > 0 and len(gr) >= S.MIN_PROBLEMS:
            Tb, Tw = np.array([x[0] for x in gr]), np.array([x[1] for x in gr])
            bi = S.boot_index(len(gr), np.random.default_rng(SEED), B)
            o.update({"tok_bf": Tb.mean() / 1000, "tok_wiki": Tw.mean() / 1000, "L": float(np.log(Tw.mean() / Tb.mean())),
                      "ci": S.ci(np.log(Tw[bi].mean(axis=1) / Tb[bi].mean(axis=1)))})
        out[k] = o
    return out


def write_byk(bk):
    t = [r"% generated by analysis/acl_restructure.py; do not edit (post hoc)", r"\begin{tabular}{@{}crrrl@{}}", r"\toprule",
         r"\textbf{WikiText draws} & \textbf{Problems} & \textbf{Full precision} & \textbf{WikiText} & "
         r"\textbf{Len.\ [95\% interval]} \\",
         r"\textbf{that solve it} & & \textbf{(k tokens)} & \textbf{(k tokens)} & \textbf{(\%)} \\", r"\midrule"]
    for k in range(5, -1, -1):
        o = (bk or {}).get(k)
        if o is None:
            t.append(f"{k} of 5 & {TBD} & & & \\\\")
        elif "L" not in o:
            t.append(f"{k} of 5 & {o['n']} & -- & -- & -- \\\\")
        else:
            t.append(f"{k} of 5 & {o['n']} & {f_tok(o['tok_bf'])[:-1]} & {f_tok(o['tok_wiki'])[:-1]} & {f_len(o['L'])} {f_ci(o['ci'])} \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_byk.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 원 가설 H2 (AIME, acl_report.hypotheses 와 같은 S.delta_L)

def h2():
    out = {}
    for mm in ("q4b", "r1q7"):
        xs = [cell(f"{mm}__w3__self__greedy__aime"), bf16(mm, "greedy", "aime"), cell(f"{mm}__w3__self__samp__aime"),
              bf16(mm, "samp", "aime")]
        if all(x is not None for x in xs):
            out[mm] = S.delta_L(*xs)
    return out


# ---------------------------------------------------------------- 서빙 비용 모형 (acl_dev5.serving_table, 조판만)

def _masked_loader(cell_id):
    return None if masked(cell_id) and not UNMASK else M._cell_data(cell_id)


SERVE_ROWS = (("BF16", "Full precision"), ("W3-self", "W3, self-calibrated"), ("W3-wiki", "W3, WikiText-calibrated"),
              ("W4-self", "W4, self-calibrated"), ("W4-wiki", "W4, WikiText-calibrated"),
              ("AWQ-W3-self", "AWQ W3, self-calibrated"), ("AWQ-W3-wiki", "AWQ W3, WikiText-calibrated"))


def serving():
    return {dec: D5.serving_table(loader=_masked_loader, dec=dec) for dec in ("samp", "greedy")}


SERVE_NAME = {"BF16": r"\emph{Full precision}", "W3-self": "GPTQ three bits, self traces", "W3-wiki": "GPTQ three bits, WikiText",
              "W4-self": "GPTQ four bits, self traces", "W4-wiki": "GPTQ four bits, WikiText",
              "AWQ-W3-self": "AWQ three bits, self traces", "AWQ-W3-wiki": "AWQ three bits, WikiText"}


def write_serving(sv):
    """Revision 0.9: sampling 은 모든 행, greedy 는 잰 행만 (n.m. 행을 두지 않는다)."""
    t = [r"% generated by analysis/acl_restructure.py from acl_dev5.serving_table; do not edit"
         + ("" if UNMASK else " (Deviation 4/5 cells masked)"),
         r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
         r"\textbf{Calibration} & \textbf{Weights} & \textbf{Batch 1} & \textbf{Batch 256} \\",
         r" & \textbf{(GB)} & & \\"]
    for dec, lab in (("samp", "Sampling"), ("greedy", "Greedy")):
        t += [r"\midrule", rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{lab}}}}} \\"]
        for key, name in SERVE_ROWS:
            r = sv[dec].get(key)
            if r is None:
                if dec == "samp":
                    t.append(f"{SERVE_NAME.get(key, name)} & {TBD} & {TBD} & {TBD} \\\\")
                continue
            t.append(f"{SERVE_NAME.get(key, name)} & {r['weight_gb']:.2f} & {r['b1']:.2f} & {r['b256']:.2f} \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_serving.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 서식

def m(x, fmt):
    return format(x, fmt).replace("-", "$-$")


def pct(L):
    return 100 * (math.exp(L) - 1)


def f_len(L, bold=False):
    if L is None:
        return TBD
    s = m(pct(L), "+.1f")
    return r"\textbf{" + s + "}" if bold else s


def f_ci(ci):
    return "" if ci is None else f"[{m(pct(ci[0]), '+.1f')}, {m(pct(ci[1]), '+.1f')}]"


def f_acc(a):
    return TBD if a is None else f"{a:.1f}"


def f_tok(t):
    return TBD if t is None else f"{t:.1f}k"


def f_dacc(d):
    return TBD if d is None else m(d, "+.1f")


def g(r, *keys):
    for k in keys:
        if r is None:
            return None
        r = r.get(k) if isinstance(r, dict) else None
    return r


B_ROWS = (("math_samp", "MATH-500, sampling", False), ("math_greedy", r"MATH-500, greedy$^{\dagger}$", True),
          ("aime_samp", r"AIME 2024+2025, sampling$^{\dagger}$", True), ("aime_greedy", r"AIME 2024+2025, greedy$^{\dagger}$", True))
C_ROWS = tuple((f"level{k}", f"MATH level {k}, sampling", False) for k in range(1, 6)) + (
    ("gsm8k_samp", r"GSM8K, sampling$^{\dagger}$", True), ("gpqa_samp", r"GPQA-Diamond, sampling$^{\dagger}$", True))


def _line(name, r, bold_gap=False):
    if r is None or "self" not in r and "wiki" not in r:
        return f"{name} & {TBD} & {TBD} & {TBD} & {TBD} & {TBD} & {TBD} & {TBD} & {TBD} & {TBD} \\\\"
    if short(r):
        return (f"{name} & {r['n']} & {f_acc(r['acc_bf'])} & & {f_acc(g(r, 'self', 'acc'))} & & {f_acc(g(r, 'wiki', 'acc'))} & & "
                f"{f_dacc(g(r, 'gap', 'dacc'))} & \\\\")
    return (f"{name} & {r['n']} & {f_acc(r['acc_bf'])} & {f_tok(r['tok_bf'])} & {f_acc(g(r, 'self', 'acc'))} & "
            f"{f_len(g(r, 'self', 'L'))} & {f_acc(g(r, 'wiki', 'acc'))} & {f_len(g(r, 'wiki', 'L'))} & "
            f"{f_dacc(g(r, 'gap', 'dacc'))} & {f_len(g(r, 'gap', 'L'), bold_gap)} \\\\")


def write_table1(rows, pa):
    t = [r"% generated by analysis/acl_restructure.py; do not edit" + ("" if UNMASK else " (Deviation 4/5 cells masked)"),
         r"\begin{tabular}{@{}c@{}}", r"\begin{tabular}{@{}llllrr@{}}", r"\toprule",
         r"\multicolumn{6}{@{}l}{\textbf{(A) Calibration source} (MATH-500, sampling, three bits; $n=" + str(pa["n"]) + "$; full precision: "
         + f_acc(pa["acc_bf"]) + ", " + f_tok(pa["tok_bf"]) + r" tokens)}\\",
         r"Source & Format & Content & Written by & Acc. & Length \\", r"\midrule"]
    k = pa["k_arm"]
    lab = {"self": ("Self traces (5 draws)", "template + reasoning", "math reasoning", "same model"),
           "wiki": ("WikiText (5 draws)", "plain", "general text", "human")}
    order = [("self",) + lab["self"]] + [(a, f"{n}" + ("" if k == 2 else r"$^{\dagger}$"), fo, co, au) for a, n, fo, co, au in E1] \
        + [("wiki",) + lab["wiki"]]
    for key, name, fo, co, au in order:
        r = pa["rows"].get(key)
        t.append(f"{name} & {fo} & {co} & {au} & {f_acc(g(r, 'acc'))} & {f_len(g(r, 'L'))} \\\\")
    t += [r"\bottomrule", r"\end{tabular}", r"\\[6pt]",
          r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
          r" & & \multicolumn{2}{c}{Full precision} & \multicolumn{2}{c}{Self traces} & \multicolumn{2}{c}{WikiText} & \multicolumn{2}{c}{Gap} \\",
          r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
          r"Benchmark & $n$ & Acc. & Tokens & Acc. & Length & Acc. & Length & Acc. & Length \\", r"\midrule",
          r"\multicolumn{10}{@{}l}{\textbf{(B) Overall}}\\"]
    for key, name, _ in B_ROWS:
        t.append(_line(name, rows[key], bold_gap=(key == "math_samp")))
    t += [r"\midrule", r"\multicolumn{10}{@{}l}{\textbf{(C) By difficulty and benchmark}}\\"]
    for key, name, _ in C_ROWS:
        t.append(_line(name, rows[key]))
    t += [r"\bottomrule", r"\end{tabular}", r"\end{tabular}"]
    (TAB / "rs_main.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


def write_table1_ci(rows):
    t = [r"% generated by analysis/acl_restructure.py; do not edit" + ("" if UNMASK else " (Deviation 4/5 cells masked)"),
         r"\begin{tabular}{@{}lrlll@{}}", r"\toprule", r"Benchmark & $n$ & Self traces & WikiText & Gap \\", r"\midrule"]
    for key, name, _ in B_ROWS + C_ROWS:
        r = rows[key]
        if r is None or "self" not in r:
            t.append(f"{name} & {TBD} & {TBD} & {TBD} & {TBD} \\\\")
            continue
        if short(r):
            t.append(f"{name} & {r['n']} & & & \\\\")
            continue
        cells = [f"{f_len(g(r, s, 'L'))} {f_ci(g(r, s, 'ci'))}" for s in ("self", "wiki", "gap")]
        t.append(f"{name} & {r['n']} & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_main_ci.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


T2_ROWS = (("q4b_w3", r"\qwen, 3-bit, MATH-500 (5 draws)"), ("q4b_w4", r"\qwen, 4-bit, MATH-500$^{\dagger}$"),
           ("q4b_a3", r"\qwen, AWQ 3-bit, MATH-500$^{\dagger}$"), ("q4h_w3", r"\qwenh, 3-bit, MATH-500$^{\dagger}$"),
           ("r1q7_w3", r"\rone, 3-bit, MATH-500"), ("r1q7_numina", r"\rone, 3-bit, MATH-500, NuminaMath traces$^{\dagger}$"),
           ("r1q7_aime", r"\rone, 3-bit, AIME 2024+2025$^{\dagger}$"),
           ("r1q1_numina", r"\ronesmall, 3-bit, MATH-500, NuminaMath traces$^{\dagger}$"),
           ("q3r1_w3", r"\roneeight, 3-bit, MATH-500$^{\dagger}$"))


def _t2name(key, name, r):
    if key == "r1q7_w3":
        k = g(r, "k_self") or 1
        return name + (" (2 draws)" if k == 2 else r"$^{\dagger}$")
    return name


def write_table2(rows):
    t = [r"% generated by analysis/acl_restructure.py; do not edit" + ("" if UNMASK else " (Deviation 4/5 cells masked)"),
         r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{Full precision} & \multicolumn{3}{c}{Self traces} & \multicolumn{3}{c}{WikiText} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
         r"Model, setting & $n$ & Acc. & Tokens & Acc. & Tokens & Length & Acc. & Tokens & Length \\", r"\midrule"]
    for key, name in T2_ROWS:
        r = rows[key]
        nm = _t2name(key, name, r)
        if r is None or ("self" not in r and "wiki" not in r):
            t.append(f"{nm} & {TBD} & {TBD} & {TBD} & {TBD} & {TBD} & {TBD} & {TBD} & {TBD} & {TBD} \\\\")
            continue
        cols = []
        sh = short(r)
        for s in ("self", "wiki"):
            if s in r:
                cols += [f_acc(r[s]["acc"]), "" if sh else f_tok(r[s]["tok"]), "" if sh else f_len(r[s]["L"])]
            elif key in ("r1q1_numina", "q3r1_w3"):
                cols += ["n.m."] * 3
            elif key == "r1q7_numina":
                cols += [""] * 3
            else:
                cols += [TBD] * 3
        t.append(f"{nm} & {r['n']} & {f_acc(r['acc_bf'])} & {'' if sh else f_tok(r['tok_bf'])} & " + " & ".join(cols) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_models.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    t = [r"% generated by analysis/acl_restructure.py; do not edit", r"\begin{tabular}{@{}lrll@{}}", r"\toprule",
         r"Model, setting & $n$ & Self traces & WikiText \\", r"\midrule"]
    for key, name in T2_ROWS:
        r = rows[key]
        nm = _t2name(key, name, r)
        if r is None or ("self" not in r and "wiki" not in r):
            t.append(f"{nm} & {TBD} & {TBD} & {TBD} \\\\")
            continue
        cells = [f"{f_len(r[s]['L'])} {f_ci(r[s].get('ci'))}" if s in r and not short(r) else "" for s in ("self", "wiki")]
        t.append(f"{nm} & {r['n']} & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_models_ci.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


def _ctir(r):
    if r is None or r.get("ctir") is None:
        return TBD
    return f"{m(100 * r['ctir'], '+.1f')}\\% [{m(100 * r['lo'], '+.1f')}, {m(100 * r['hi'], '+.1f')}]"


def write_table3(o):
    ours = {
        "lian": [("AIME 2025", "$+19.2\\%$", "self-calibrated, greedy: CTIR " + _ctir(o["lian_aime25"])),
                 ("GSM8K", "$+27.8\\%$", "self-calibrated, greedy: CTIR " + _ctir(o["lian_gsm8k"])),
                 ("GPQA-D", "$+14.3\\%$", "self-calibrated, greedy: CTIR " + _ctir(o["lian_gpqa"])),
                 ("BBH, LCB, MBPP", "$+47.6$, $+76.6$, $+106.8\\%$", "not measured")],
        "shin": [("", "", "self-calibrated, sampling, AIME 2025: CTIR " + _ctir(o["shin"]))],
        "ratio": [("", "", r"\qwenh{} WikiText-calibrated, MATH-500: CTIR " + _ctir(o["ratio"]))],
        "tempquant": [("", "", "no matching setting (calibration not stated)")],
        "lotfi": [("", "", r"\ronesmall{} NuminaMath-calibrated: CTIR " + _ctir(o["lotfi"]) +
                   f"; solved problems {f_len(o['lotfi_L']['L'])}\\%")],
    }
    t = [r"% generated by analysis/acl_restructure.py; reported values are typed from the sources (PRIOR, acl_reanalysis.LIAN)",
         r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}p{2.2cm}>{\raggedright\arraybackslash}p{2.2cm}>{\raggedright\arraybackslash}p{1.2cm}>{\raggedright\arraybackslash}p{3.1cm}>{\raggedright\arraybackslash}p{3.8cm}@{}}", r"\toprule",
         r"Report & Model & Calibration & Decoding & Reported length change & Closest setting here (95\% interval) \\",
         r"\midrule"]
    for key, rep, model, calib, dec, reported in PRIOR:
        lines = ours[key]
        if key == "lian":
            t.append(f"{rep} & {model} & {calib} & {dec} & {reported} & \\\\")
            for bench, val, our in lines:
                t.append(f"\\hspace{{0.6em}}{bench} & & & & {val} & {our} \\\\")
        else:
            t.append(f"{rep} & {model} & {calib} & {dec} & {reported} & {lines[0][2]} \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_prior.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 표·배치 최종 수정 (2026-12-28 저녁, 견본 이미지)
# 표 1: 주 결과(두 디코딩 블록 × 벤치마크 4개 × Acc./Len./Trunc.), 표 2: E1, 표 3: 다른 모델 4개, 표 4: 양자화 방법·비트.
# 규칙: full precision 은 맨 위 이탤릭, Len. 0.0. 굵게 = full precision 보다 10% 넘게 긴 Len. "--" = 함께 푼 문제 20개 미만.
# TBD = 결과 대기(가려진 셀이거나 계획된 셀이 아직 없음). 블록 안에 대기 중인 셀이 있으면 공통 문제가 그 셀에 달려 있으므로
# 그 블록의 Len. 은 모두 TBD 다(Acc.·Trunc. 은 셀마다 따로라 남긴다). 계획에 없는 셀(Deviation 8 초안, 실행하지 않기로
# 함 2026-12-29)은 n.r. 로 적고 블록의 다른 Len. 은 있는 셀로 계산한다.

_PLANNED = None
DROPPED_TIERS = ("P12",)   # 실행하지 않음 (Deviation 6, 사전등록 11절의 빼는 규칙; decision_log 2026-12-29, <commit withheld>)


def planned(cid):
    global _PLANNED
    if _PLANNED is None:
        from calibinfl.acl.cells import plan
        p = plan()
        _PLANNED = {c for t, g in ({**p["tiers"], **p.get("conditional", {})}).items() if t not in DROPPED_TIERS for c in g}
    return cid in _PLANNED


def pending(cid):
    """결과 대기: 가려진 셀, 또는 계획된 셀인데 아직 완료되지 않음."""
    return (masked(cid) and not UNMASK) or (planned(cid) and cell(cid) is None)


def block(bf_id, self_ids, wiki_ids, ci=True, keep=None):
    bfd = cell(bf_id)
    sd, wd = [cell(c) for c in self_ids], [cell(c) for c in wiki_ids]
    r = row(bfd, sd, wd, keep=keep, ci=ci) if bfd is not None else None
    ps, pw = any(pending(c) for c in self_ids), any(pending(c) for c in wiki_ids)
    nr = lambda cs, ds: bool(cs) and all(not planned(c) for c in cs) and all(x is None for x in ds)  # noqa: E731
    return {"r": r, "fp": D4.cell_stats(bfd), "pend": pending(bf_id) or ps or pw, "pend_self": ps, "pend_wiki": pw,
            "have_self": any(x is not None for x in sd), "have_wiki": any(x is not None for x in wd),
            "nr_self": nr(self_ids, sd), "nr_wiki": nr(wiki_ids, wd),
            "ids": [bf_id] + list(self_ids) + list(wiki_ids)}


def ids(m, prec, cal, dec, bench, k=1):
    return [f"{m}__{prec}__{cal}{d}__{dec}__{bench}" for d in DRAWS[:k]]


def bfid(m, dec, bench):
    return f"{m}__bf16__none__{dec}__{bench}"


def f_pct1(x):
    return TBD if x is None else f"{x:.1f}"


def f_len_cell(L):
    v = pct(L)
    s = m(v, "+.1f")
    return r"\textbf{" + s + "}" if v > 10 else s


def side_cells(b, s):
    r = b["r"]
    if b.get("nr_" + s):
        return [NR] * 3
    if b["pend_" + s] or not b["have_" + s] or r is None or s not in r:
        return [TBD] * 3
    acc, tr = f_pct1(r[s].get("acc")), f_pct1(r[s].get("trunc"))
    if b["pend"]:
        ln = TBD
    elif r["n"] < MIN_N or "L" not in r[s]:
        ln = "--"
    else:
        ln = f_len_cell(r[s]["L"])
    return [acc, ln, tr]


def fp_cells(b):
    fp = b["fp"]
    return [f_pct1(fp["acc"]) if fp else TBD, "0.0", f_pct1(fp["trunc"]) if fp else TBD]


ROWS3 = ((r"\emph{Full precision}", "16", None), ("Self traces", "3", "self"), ("WikiText", "3", "wiki"))
T1_BENCH = (("math500", "MATH-500"), ("aime", "AIME"), ("gsm8k", "GSM8K"), ("gpqa", "GPQA-Diamond"))


def t1_blocks():
    q, out = "q4b", {}
    for dec in ("samp", "greedy"):
        for bench, _ in T1_BENCH:
            k = 5 if (dec, bench) == ("samp", "math500") else 1
            out[(dec, bench)] = block(bfid(q, dec, bench), ids(q, "w3", "self", dec, bench, k), ids(q, "w3", "wiki", dec, bench, k))
    return out


def _hdr(groups, first=(("Calibration", "l"), ("Bits", "r"))):
    """두 줄 머리글: 첫 칸들은 \\multirow, 그룹마다 Acc./Len./Trunc."""
    nf = len(first)
    cols = "@{}" + "".join(a for _, a in first) + "rrr" * len(groups) + "@{}"
    l1 = " & ".join([rf"\multirow{{2}}{{*}}{{\textbf{{{n}}}}}" for n, _ in first] +
                    [rf"\multicolumn{{3}}{{c}}{{\textbf{{{g}}}}}" for g in groups]) + r" \\"
    cm = "".join(rf"\cmidrule({'lr' if i < len(groups) - 1 else 'l'}){{{nf + 1 + 3 * i}-{nf + 3 + 3 * i}}}"
                 for i in range(len(groups)))
    l2 = " & " * (nf - 1) + " & " + " & ".join(["Acc. & Len. & Trunc."] * len(groups)) + r" \\"
    return cols, [r"\toprule", l1, cm, l2, r"\midrule"]


def _head(tag):
    return r"% generated by analysis/acl_restructure.py; do not edit" + ("" if UNMASK else " (Deviation 4/5/6 cells masked)") + f" [{tag}]"


def write_t1(bl):
    cols, h = _hdr([g for _, g in T1_BENCH])
    nc = 2 + 3 * len(T1_BENCH)
    t = [_head("Table 1"), rf"\begin{{tabular}}{{{cols}}}"] + h
    for dec, lab in (("samp", "Sampling"), ("greedy", "Greedy")):
        # Revision 0.75 (저자 요청): 모델 이름은 캡션으로, 두 블록 모두 왼쪽 소제목 줄 + 사이 가로줄
        if dec != "samp":
            t.append(r"\midrule")
        t.append(rf"\multicolumn{{{nc}}}{{@{{}}l}}{{\emph{{{lab}}}}} \\")
        for name, bits, s in ROWS3:
            cells = []
            for bench, _ in T1_BENCH:
                b = bl[(dec, bench)]
                cells += fp_cells(b) if s is None else side_cells(b, s)
            t.append(f"{name} & {bits} & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_t1.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


E1_ROWS = (("self", "Self traces", "reasoning", "math", "same model"),
           ("r1trace", "R1 traces", "reasoning", "math", "other model"),
           ("selfchat", "Self chat traces", "reasoning", "general chat", "same model"),
           ("wikithink", "WikiText in template", "reasoning", "general text", "human"),
           ("human", "Reference solutions", "plain", "math", "human (edited)"),
           ("wiki", "WikiText", "plain", "general text", "human"))
E1_ARMS = ("r1trace", "wikithink", "human", "selfchat")


def e1_gsm8k_planned():
    return all(planned(f"q4b__w3__{a}__samp__gsm8k") for a in E1_ARMS)


def t2_e1():
    """E1 표. 사전 등록 9.3 의 E1 공통 문제(BF16, self·wiki draw 0–4, 네 arm 의 draw 0[·1])로 길이, 정확도·잘림은 모든 문제."""
    arm_ids = [f"q4b__w3__{a}__samp__math500" for a in E1_ARMS]
    out = {"math500": None, "gsm8k": None}
    if not any(pending(c) for c in arm_ids):
        out["math500"] = panel_a()
    if e1_gsm8k_planned():
        g = [f"q4b__w3__{a}__samp__gsm8k" for a in E1_ARMS]
        if not any(pending(c) for c in g + [bfid("q4b", "samp", "gsm8k")]):
            bf = cell(bfid("q4b", "samp", "gsm8k"))
            sd, wd = [cell("q4b__w3__self__samp__gsm8k")], [cell("q4b__w3__wiki__samp__gsm8k")]
            arms = [cell(c) for c in g]
            P, _ = S.t_table(bf, *sd, *wd, *arms)
            keep, rows = set(P), {}
            a = row(bf, sd, wd, keep=keep, ci=False, acc_all=True)
            rows["self"], rows["wiki"] = a.get("self"), a.get("wiki")
            for nm, d in zip(E1_ARMS, arms):
                rr = row(bf, [d], None, keep=keep, ci=False, acc_all=True)
                rows[nm] = rr.get("self") if rr else None
            out["gsm8k"] = {"n": len(P), "rows": rows}
    return out


def _e1_cells(pa, key):
    if pa is None:
        return [TBD] * 3
    r = pa["rows"].get(key)
    if r is None:
        return [TBD] * 3
    ln = "--" if pa["n"] < MIN_N or r.get("L") is None else f_len_cell(r["L"])
    return [f_pct1(r.get("acc")), ln, f_pct1(r.get("trunc"))]


# Revision 0.9 (table_style_v2): rows grouped by whether the data combine math content and a reasoning trace;
# columns Content, Format, Author (template order).
E1_GROUPS = (("Math and reasoning", (("self", "Self traces", "math", "reasoning", "same model"),
                                      ("r1trace", "R1 traces", "math", "reasoning", "other model"))),
             ("Only one of the two, or neither", (("human", "Reference solutions", "math", "plain", "human"),
                                                  ("selfchat", "Self chat traces", "general", "reasoning", "same model"),
                                                  ("wikithink", "WikiText in template", "general", "reasoning", "human"),
                                                  ("wiki", "WikiText", "general", "plain", "human"))))


def write_t2(e1):
    benches = [("math500", "MATH-500")] + ([("gsm8k", "GSM8K")] if e1_gsm8k_planned() else [])
    first = (("Calibration", "l"), ("Content", "l"), ("Format", "l"), ("Author", "l"))
    cols, h = _hdr([g for _, g in benches], first=first)
    nc = len(first) + 3 * len(benches)
    t = [_head("Table 2"), rf"\begin{{tabular}}{{{cols}}}"] + h
    for gi, (gname, rows) in enumerate(E1_GROUPS):
        if gi:
            t.append(r"\midrule")
        t.append(rf"\multicolumn{{{nc}}}{{@{{}}l}}{{\emph{{{gname}}}}} \\")
        for key, name, co, fo, au in rows:
            cells = []
            for bench, _ in benches:
                cells += _e1_cells(e1[bench], key)
            t.append(f"{name} & {co} & {fo} & {au} & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_t2.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


# 2026-12-29 저자 결정: R1-Qwen-1.5B(self·wiki n.r.) 칸을 R1-Llama-8B(Deviation 10)로 바꿈. 5칸은 폭이 넘친다(505pt > 455pt).
# R1-Qwen-1.5B 의 MATH-500 값은 부록 표 9 에 남긴다.
T3_MODELS = (("q4h", r"\qwenh"), ("r1q7", r"\rone"), ("q3r1", r"\roneeight"), ("r1l8", r"\rllama"))


def t3_blocks():
    """표 3: MATH-500 샘플링, draw 0 만(R1-7B·R1-Llama-8B 의 draw 1 은 부록)."""
    return {mm: block(bfid(mm, "samp", "math500"), ids(mm, "w3", "self", "samp", "math500"),
                      ids(mm, "w3", "wiki", "samp", "math500")) for mm, _ in T3_MODELS}


def write_t3(bl):
    cols, h = _hdr([nm for _, nm in T3_MODELS])
    t = [_head("Table 3"), rf"\begin{{tabular}}{{{cols}}}"] + h
    for name, bits, s in ROWS3:
        cells = []
        for mm, _ in T3_MODELS:
            cells += fp_cells(bl[mm]) if s is None else side_cells(bl[mm], s)
        t.append(f"{name} & {bits} & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_t3.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


T4_COLS = (("w3", "GPTQ, 3 bits", 5), ("w4", "GPTQ, 4 bits", 1), ("a3", "AWQ, 3 bits", 1))


def t4_blocks():
    return {prec: block(bfid("q4b", "samp", "math500"), ids("q4b", prec, "self", "samp", "math500", k),
                        ids("q4b", prec, "wiki", "samp", "math500", k)) for prec, _, k in T4_COLS}


def write_t4(bl):
    cols, h = _hdr([g for _, g, _ in T4_COLS], first=(("Calibration", "l"),))
    t = [_head("Table 4"), rf"\begin{{tabular}}{{{cols}}}"] + h
    # Revision 0.9: full-precision row (the same run under every quantizer column)
    t.append(r"\emph{Full precision} & " + " & ".join(c for prec, _, _ in T4_COLS for c in fp_cells(bl[prec])) + r" \\")
    for name, _, s in ROWS3[1:]:
        cells = []
        for prec, _, _ in T4_COLS:
            cells += side_cells(bl[prec], s)
        t.append(f"{name} & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_t4.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


# ------------------------------------------------ 부록 세부표: 공통 문제 수 n, 토큰, 95% 구간, 난이도별, 짝별 AIME 길이

def _len_ci(r, s):
    v = g(r, s, "L")
    if v is None:
        return "--"
    ci = g(r, s, "ci")
    return m(pct(v), "+.1f") + (" " + f_ci(ci) if ci else "")


def _ci2(ci):
    """95% 구간을 괄호 없이 두 칸(low, high)으로."""
    return ["", ""] if ci is None else [m(pct(ci[0]), "+.1f"), m(pct(ci[1]), "+.1f")]


def _detail_rows(b, rows=(("self", "Self traces"), ("wiki", "WikiText")), pair=None):
    """부록 세부표 블록 하나 → 행 목록 [n, 보정, Acc., Tokens(k), Len., low, high, Trunc.] (Revision 0.75, 저자 요청).
    첫 행 = full precision(블록의 n·정확도·토큰·잘림). 실행하지 않은 행(n.r.)은 빼고 캡션에 적는다.
    pair(AIME 처럼 세 모델 공통 문제 < 20): 각 양자화 행은 full precision 하나와만 비교하고 그 n 을 행에 적는다(‡)."""
    r, fp = b["r"], b["fp"]
    out = []
    if b["pend"] and (r is None or not (b["have_self"] or b["have_wiki"])) or (r is None and not fp):
        out.append([TBD, r"\emph{Full precision}", TBD, TBD, "0.0", "", "", TBD])
    elif r is None:   # 양자화 셀을 하나도 실행하지 않은 블록
        out.append(["", r"\emph{Full precision}", f_pct1(fp["acc"]), "", "0.0", "", "", f_pct1(fp["trunc"])])
    else:
        fa = r.get("acc_bf") if r.get("acc_bf") is not None else (fp or {}).get("acc")   # 블록 범위(난이도 등)의 값
        ft = r.get("trunc_bf") if r.get("trunc_bf") is not None else (fp or {}).get("trunc")
        tok = TBD if b["pend"] else ("--" if r.get("tok_bf") is None else f"{r['tok_bf']:.1f}")   # 0.7 판처럼 n<20 이어도 적는다
        out.append([TBD if b["pend"] else str(r["n"]), r"\emph{Full precision}", f_pct1(fa), tok, "0.0", "", "", f_pct1(ft)])
        ps = (pair or {}).get("self")
        if ps is not None and ps.get("tok_bf") is not None:   # Revision 0.91: full precision 행 = self traces 와 짝인 집합
            out[-1] = [str(ps["n"]), r"\emph{Full precision}$^{\ddagger}$", f_pct1(fa), f"{ps['tok_bf']:.1f}", "0.0", "", "",
                       f_pct1(ft)]
    for s_, name in rows:
        if b.get("nr_" + s_):
            continue
        if b["pend_" + s_] or not b["have_" + s_] or r is None or s_ not in r:
            out.append(["", name, TBD, TBD, TBD, "", "", TBD])
            continue
        q = r[s_]
        acc_, tr_ = f_pct1(q.get("acc")), f_pct1(q.get("trunc"))
        if pair and pair.get(s_) is not None:
            pp = pair[s_]
            if pp.get("L") is None or pp["n"] < MIN_N:   # Revision 0.91: 표 1·15 와 같은 20문제 규칙
                out.append([str(pp["n"]), name + r"$^{\ddagger}$", acc_, "--", "--", "", "", tr_])
            else:
                out.append([str(pp["n"]), name + r"$^{\ddagger}$", acc_, f"{pp['tok']:.1f}", m(pct(pp["L"]), "+.1f"),
                            *_ci2(pp.get("ci")), tr_])
        elif b["pend"]:
            out.append(["", name, acc_, TBD, TBD, "", "", tr_])
        elif r["n"] < MIN_N or "L" not in q:
            out.append(["", name, acc_, "--", "--", "", "", tr_])
        else:
            out.append(["", name, acc_, f"{q['tok']:.1f}", m(pct(q["L"]), "+.1f"), *_ci2(g(r, s_, "ci")), tr_])
    return out


def _det_header(first):
    """세부표 머리글 (Revision 0.9, table_style_v2): first 열들 + n, Calibration, Acc. (%), Tokens (k),
    Len. (%) [95% interval] 한 칸, Trunc. (%). 머리글은 굵게, 단위는 둘째 줄."""
    k = len(first)
    cols = "@{}" + "l" * k + "rlrrlr@{}"
    l1 = [rf"\textbf{{{f}}}" for f in first] + [r"\textbf{$n$}", r"\textbf{Calibration}", r"\textbf{Acc.}",
                                                 r"\textbf{Tokens}", r"\textbf{Len. [95\% interval]}", r"\textbf{Trunc.}"]
    l2 = [""] * k + ["", "", r"(\%)", "(k)", r"(\%)", r"(\%)"]
    return cols, [r"\toprule", " & ".join(l1) + r" \\", " & ".join(l2) + r" \\", r"\midrule"]


def _combine(rw):
    """[n, name, acc, tok, len, low, high, trunc] → [n, name, acc, tok, "len [low, high]", trunc]."""
    n_, name, a_, tk, ln, lo, hi, tr = rw
    return [n_, name, a_, tk, ln + (rf" [{lo}, {hi}]" if lo else ""), tr]


def e1_detail():
    """표 8 의 E1 블록: 표 2 의 여섯 데이터, 표 2 와 같은 공통 문제(MATH-500 = panel_a, GSM8K = t2_e1)에서 구간 포함."""
    out = {}
    bf = bf16("q4b", "samp", "math500")
    selfs, wikis = draws("q4b", "w3", "self", "samp", "math500"), draws("q4b", "w3", "wiki", "samp", "math500")
    arms, _ = e1_arms()
    if bf is not None and all(arms.values()):
        have = [c for a in arms.values() for c in a]
        P, _ = S.t_table(bf, *selfs, *wikis, *have)
        keep = set(P)
        rows = {}
        a = row(bf, selfs, wikis, keep=keep, ci=True, acc_all=True)
        rows["self"], rows["wiki"] = a.get("self"), a.get("wiki")
        for nm in E1_ARMS:
            rr = row(bf, arms[nm], None, keep=keep, ci=True, acc_all=True)
            rows[nm] = rr.get("self") if rr else None
        out["math500"] = {"n": len(P), "acc_bf": a["acc_bf"], "tok_bf": a["tok_bf"], "trunc_bf": a["trunc_bf"], "rows": rows}
    g = [f"q4b__w3__{x}__samp__gsm8k" for x in E1_ARMS]
    bfg = cell(bfid("q4b", "samp", "gsm8k"))
    armg = [cell(c) for c in g]
    if bfg is not None and all(x is not None for x in armg):
        sd, wd = [cell("q4b__w3__self__samp__gsm8k")], [cell("q4b__w3__wiki__samp__gsm8k")]
        P, _ = S.t_table(bfg, *sd, *wd, *armg)
        keep = set(P)
        rows = {}
        a = row(bfg, sd, wd, keep=keep, ci=True, acc_all=True)
        rows["self"], rows["wiki"] = a.get("self"), a.get("wiki")
        for nm, d in zip(E1_ARMS, armg):
            rr = row(bfg, [d], None, keep=keep, ci=True, acc_all=True)
            rows[nm] = rr.get("self") if rr else None
        out["gsm8k"] = {"n": len(P), "acc_bf": a["acc_bf"], "tok_bf": a["tok_bf"], "trunc_bf": a["trunc_bf"], "rows": rows}
    return out


def _e1_detail_rows(e):
    """E1 블록 → 8칸 행([n, name, acc, tok, len, low, high, trunc]), 첫 행 full precision."""
    out = [[str(e["n"]), r"\emph{Full precision}", f_pct1(e["acc_bf"]), f"{e['tok_bf']:.1f}", "0.0", "", "",
            f_pct1(e["trunc_bf"])]]
    for _, rows in E1_GROUPS:
        for key, name, *_ in rows:
            q = e["rows"].get(key)
            if q is None:
                out.append(["", name, TBD, TBD, TBD, "", "", TBD])
                continue
            out.append(["", name, f_pct1(q.get("acc")), f"{q['tok']:.1f}", m(pct(q["L"]), "+.1f"), *_ci2(q.get("ci")),
                        f_pct1(q.get("trunc"))])
    return out


def write_t1_detail(bl):
    """표 8: 표 1 의 세부값. 열 = Benchmark, n, Calibration, Acc., Tokens (k), Len., low, high, Trunc."""
    lv = M._levels() or {}
    q = "q4b"
    cols, h = _det_header(["Benchmark"])
    nc = 7
    groups = []
    for dec, lab in (("samp", "Sampling"), ("greedy", "Greedy")):
        blocks = []
        for bench, bname in T1_BENCH:
            b = bl[(dec, bench)]
            pair = None
            if bench == "aime" and b["r"] is not None and b["r"]["n"] < MIN_N:
                pair = {"self": _pairwise(bfid(q, dec, bench), ids(q, "w3", "self", dec, bench)[0]),
                        "wiki": _pairwise(bfid(q, dec, bench), ids(q, "w3", "wiki", dec, bench)[0])}
            blocks.append((bname + (r"$^{*}$" if (dec, bench) == ("samp", "math500") else ""), _detail_rows(b, pair=pair)))
        groups.append((lab, blocks))
    blocks = []
    for k in range(1, 6):
        keep = {p_ for p_, v in lv.items() if v == k}
        b = block(bfid(q, "samp", "math500"), ids(q, "w3", "self", "samp", "math500", 5),
                  ids(q, "w3", "wiki", "samp", "math500", 5), keep=keep)
        blocks.append((f"Level {k}", _detail_rows(b)))
    groups.append((r"MATH-500 by difficulty level, sampling$^{*}$", blocks))
    e1d = e1_detail()   # Revision 0.9: the six calibration data of Table 2, on Table 2's problem sets (own table: height)
    g2 = [(r"Calibration properties, sampling", [(nm + (r"$^{\S}$" if bench == "math500" else ""), _e1_detail_rows(e1d[bench]))
                                                for bench, nm in (("math500", "MATH-500"), ("gsm8k", "GSM8K")) if bench in e1d])]
    for gs, fname, tag in ((groups, "rs_t1_detail.tex", "Table 1 details"), (g2, "rs_t2_detail.tex", "Table 2 details")):
        t = [_head(tag), rf"\begin{{tabular}}{{{cols}}}"] + h
        for gi, (lab, blocks) in enumerate(gs):
            if gi:
                t.append(r"\midrule")
            t.append(rf"\multicolumn{{{nc}}}{{@{{}}l}}{{\emph{{{lab}}}}} \\")
            for bi, (bname, rws) in enumerate(blocks):
                if bi:
                    t.append(rf"\cmidrule{{1-{nc}}}")
                for ri, rw in enumerate(rws):
                    t.append((bname if ri == 0 else "") + " & " + " & ".join(_combine(rw)) + r" \\")
        t += [r"\bottomrule", r"\end{tabular}"]
        (TAB / fname).write_text(_thou("\n".join(t) + "\n"), encoding="utf-8")


def write_t3_detail():
    """표 9: 표 3·4 의 세부값과 NuminaMath·R1-7B AIME·draw 0–1. 열 = Model, Setting, n, Calibration, ... (Revision 0.75).
    R1-Qwen-1.5B 의 MATH-500 블록(full precision 만, 같은 값이 NuminaMath 블록에 있음)과 n.r. 행은 뺀다."""
    def bk(mm, prec="w3", bench="math500", k=1):
        return block(bfid(mm, "samp", bench), ids(mm, prec, "self", "samp", bench, k), ids(mm, prec, "wiki", "samp", bench, k))

    def numina(mm):
        return block(bfid(mm, "samp", "math500"), [f"{mm}__w3__numina__samp__math500"], [])

    NUM = (("self", "NuminaMath traces"),)
    models = [(r"\qwenh", [("MATH-500", bk("q4h"), None)]),
              (r"\rone", [("MATH-500", bk("r1q7"), None), ("MATH-500, draws 0--1", bk("r1q7", k=2), None),
                          ("AIME", bk("r1q7", bench="aime"), None), ("MATH-500", numina("r1q7"), NUM)]),
              (r"\roneeight", [("MATH-500", bk("q3r1"), None)]),
              (r"\rllama", [("MATH-500", bk("r1l8"), None), ("MATH-500, draws 0--1", bk("r1l8", k=2), None)]),
              (r"\ronesmall", [("MATH-500", numina("r1q1"), NUM)]),
              (r"\qwen", [(nm, bk("q4b", prec=prec, k=k), None) for prec, nm, k in T4_COLS[1:]])]
    def emit(models, fname, tag):
        cols, h = _det_header(["Model", "Setting"])
        nc = 8
        t = [_head(tag), rf"\begin{{tabular}}{{{cols}}}"] + h
        for mi, (mname, blocks) in enumerate(models):
            if mi:
                t.append(r"\midrule")
            for bi, (setting, b, rws) in enumerate(blocks):
                if bi:
                    t.append(rf"\cmidrule(l){{2-{nc}}}")
                rows_ = _detail_rows(b, rows=rws) if rws else _detail_rows(b)
                for ri, rw in enumerate(rows_):
                    lead = [mname if (bi == 0 and ri == 0) else "", setting if ri == 0 else ""]
                    t.append(" & ".join(lead + _combine(rw)) + r" \\")
        t += [r"\bottomrule", r"\end{tabular}"]
        (TAB / fname).write_text(_thou("\n".join(t) + "\n"), encoding="utf-8")

    # Revision 0.9: split into the model table and the quantizer table (9 pt each, no shrinking)
    emit(models[:-1], "rs_t3_detail.tex", "Table 3 details")
    emit(models[-1:], "rs_t4_detail.tex", "Table 4 details")


def write_confirm():
    """표 10: acl_dev1.py 가 만든 dev1_confirm.tex 를 읽어 다시 조판한다(값은 그대로, Revision 0.75 저자 요청).
    Scale·Set 은 묶음의 첫 줄에만, Scale 사이 가로줄, Set 사이 짧은 줄, 구간은 low·high 두 칸."""
    import re
    src = (TAB / "dev1_confirm.tex").read_text(encoding="utf-8").splitlines()
    rows_ = []
    for line in src:
        parts = [x.strip() for x in line.rstrip("\\ ").split(" & ")]
        if len(parts) != 7 or parts[0] == "Scale":
            continue
        mm_ = re.fullmatch(r"(\S+) \[(\S+), (\S+)\]", parts[3])
        if not mm_:
            raise ValueError(f"dev1_confirm.tex 형식이 바뀜: {parts[3]!r}")
        rows_.append([parts[0], parts[1], parts[2], mm_.group(1), mm_.group(2), mm_.group(3), parts[4], parts[5], parts[6]])
    if len(rows_) != 12:
        raise ValueError(f"dev1_confirm.tex 행 수 {len(rows_)} (12 이어야 함)")
    mr = lambda x: rf"\multirow{{2}}{{*}}{{{x}}}"  # noqa: E731
    t = [_head("Table 10 (from dev1_confirm.tex)"), r"\begin{tabular}{@{}lllrrrrrl@{}}", r"\toprule",
         " & ".join([mr("Scale"), mr("Set"), mr("Test"), mr("Estimate"), r"\multicolumn{2}{c}{95\% interval}", mr("$p$"),
                     mr("$n$"), mr("Holm")]) + r" \\", r"\cmidrule(lr){5-6}", r" & & & & low & high & & & \\", r"\midrule"]
    prev = (None, None)
    for rw in rows_:
        sc, st = rw[0], rw[1]
        if prev[0] is not None and sc != prev[0]:
            t.append(r"\midrule")
        elif prev[1] is not None and st != prev[1]:
            t.append(r"\cmidrule(l){2-9}")
        lead = [sc if sc != prev[0] else "", st if (sc, st) != prev else ""]
        t.append(" & ".join(lead + rw[2:]) + r" \\")
        prev = (sc, st)
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_confirm.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


# ------------------------------------------------ Revision 0.9: every registered test in one table (+ other units)


def _thou(text):
    """Revision 0.9: whole-cell integers of four or more digits (problem counts) get a thousands separator, 1{,}180."""
    return re.sub(r"(?<=& )(\d{1,3})(\d{3})(?= &| \\\\)", r"\1{,}\2", text)


def _p3(p):
    return "--" if p is None else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def _pc(x):
    return m(100 * (math.exp(x) - 1), "+.1f")


def _est_ci(t):
    if t is None or t.get("est") is None:
        return TBD
    return f"{_pc(t['est'])} [{_pc(t['lo'])}, {_pc(t['hi'])}]"


def _result(t, margin=False):
    """claimed / within margin (rejected after Holm but inside the draw margin) / not detected (not rejected)."""
    if t is None or t.get("est") is None:
        return TBD
    if t.get("status") is not None:   # 본연구 규칙 (acl_dev1 판정 상태)
        return {S.ACCEPTED: r"\textbf{claimed}", S.NOT_SIG: "not detected", S.BELOW_FLOOR: "below noise floor",
                S.SET_DISAGREE: "sets disagree"}.get(t["status"], t["status"])
    if t.get("claim"):
        return r"\textbf{claimed}"
    if margin and t.get("holm_reject"):
        return "within margin"
    if t.get("holm_reject"):
        return "not claimed"
    return "not detected"


def registered_tests():
    """모든 등록 검정 (값은 각 분석 스크립트의 결과를 그대로: acl_dev1 확증, acl_study2, acl_dev4/5/7/10 보고서)."""
    import acl_dev1 as D1
    import acl_study2 as ST
    cd = {k: M._cell_data(f"q4b__{pr}__{ca}__{de}__math500") for k, (pr, ca, de) in D1.CONFIRM_CELLS.items()}
    conf, conf_ct = S.confirmatory(cd), S.confirmatory_ctir(cd)
    # 본연구 판정(B2): Holm 유의 & |점추정| > 잡음 바닥(BF16 반복 대 BF16) & 대비별 집합과 결론 일치 (acl_dev1 과 같은 함수)
    fl = {"L": {}, "ctir": {}}
    for d2, d1 in (("samp2", "samp"), ("greedy2", "greedy")):
        a, b = M._cell_data(f"q4b__bf16__none__{d2}__math500"), M._cell_data(f"q4b__bf16__none__{d1}__math500")
        v = S.noise_floor_value(S.length_L(a, b), S.ctir(a, b))
        fl["L"][d1], fl["ctir"][d1] = v["L"], v["ctir"]
    jd = S.judgement(conf, conf_ct, fl["L"], fl["ctir"])["contrasts"]
    for k in ("C", "D", "I"):
        conf["common6"][k] = {**conf["common6"][k], "status": jd[k]["L"]["status"]}
        conf_ct["common6"][k] = {**conf_ct["common6"][k], "status": jd[k]["ctir"]["status"]}
    st = ST.analyse()["tests"]
    dv = dev_reports()
    d4, d5, d7 = dv.get("acl_dev4") or {}, dv.get("acl_dev5") or {}, dv.get("acl_dev7") or {}
    d10 = dv.get("acl_dev10") if UNMASK and p16_ready() else None
    return {"conf": conf, "conf_ct": conf_ct, "st": st, "B": d4.get("B", {}), "E": d4.get("E", {}), "F": d5.get("F", {}),
            "b7": d7.get("b"), "d10": d10}


def write_tests(rt):
    c6, pw = rt["conf"]["common6"], rt["conf"]["pairwise"]
    B, E, F, st = rt["B"], rt["E"], rt["F"], rt["st"]
    lc = None
    if rt["d10"]:
        lc = (rt["d10"].get("test") or rt["d10"].get("L_C") or rt["d10"].get("F", {}).get("L_C"))
        if lc is None and rt["d10"].get("complete"):   # 1.1: 다섯 셀 완료, L_C 는 공통 문제 < 5 로 계산 안 됨
            pdn = [v["n"] for v in (rt["d10"].get("per_draw") or {}).values()]
            lc = {"nocomp": True, "n": min(pdn) if pdn else 0, "delta": D4.delta(2, 2)}
    dl = lambda t: "--" if t is None or t.get("delta") is None else f"{100 * (math.exp(t['delta']) - 1):.1f}"  # noqa: E731
    groups = [
        (rf"Main study, draw~0, MATH-500 ({c6['C']['n']} shared problems; Holm over three)",
         [("WikiText vs.\ self traces", "calibration", c6["C"], False),
          ("Greedy vs.\ sampling", "decoding", c6["D"], False),
          ("Interaction", "both", c6["I"], False)]),
        ("Five draws, MATH-500 (not registered; two-stage interval)",
         [("WikiText vs.\ self traces", "draws 0--4", "UNREG", False)]),
        ("Second study, \\rone{} (Amendment 3; Holm over three with T2 and T3 of Table~\\ref{tab:testsother})",
         [(r"WikiText vs.\ self traces", r"draw~0", st.get("T1"), False)]),
        ("Benchmarks (Amendment 4; Holm over four)",
         [("WikiText vs.\ self traces", "GSM8K", B.get("C_gsm8k"), False),
          ("WikiText vs.\ self traces", "GPQA-Diamond", B.get("C_gpqa"), False),
          ("Greedy vs.\ sampling", "GSM8K", B.get("D_gsm8k"), False),
          ("Greedy vs.\ sampling", "GPQA-Diamond", B.get("D_gpqa"), False)]),
        ("Calibration data (Amendment 4; two draws, MATH-500; Holm over five)",
         [("R1 traces vs.\ self traces", "author", E.get("E_A"), True),
          ("Self chat traces vs.\ self traces", "content", E.get("E_S"), True),
          ("Reference solutions vs.\ WikiText", "content", E.get("E_K"), True),
          ("WikiText in template vs.\ WikiText", "format", E.get("E_F"), True),
          ("WikiText vs.\ self traces", "GPTQ, four bits", E.get("E_W4"), True)]),
        ("Amendment 5 (MATH-500; Holm over five; \\rone{} averaged over draws 0--1)",
         [("WikiText vs.\ self traces", "AWQ, three bits", F.get("Q_C"), True),
          ("AWQ effect vs.\ GPTQ effect", "three bits", F.get("Q_dC"), True),
          ("Greedy vs.\ sampling", "draws 0--2", F.get("G_D"), False),
          ("Interaction", "draws 0--2", F.get("G_I"), False),
          ("WikiText vs.\ self traces", r"\rone", F.get("R_C"), True)]),
        ("\\rllama{} (Amendment 10; MATH-500; single test)",
         [("WikiText vs.\ self traces", "draws 0--1", lc or {"delta": D4.delta(2, 2)}, True)]),   # δ 는 등록 값(데이터 무관)
    ]
    t = [_head("Registered tests"), r"\begin{tabular}{@{}llrlrrl@{}}", r"\toprule",
         r"\textbf{Contrast} & \textbf{Setting} & \textbf{$n$} & \textbf{Length change (\%)} & \textbf{$p$} & "
         r"\textbf{Margin} & \textbf{Result} \\", r" & & & \textbf{[95\% interval]} & & \textbf{(\%)} & \\", r"\midrule"]
    for gi, (gname, rows) in enumerate(groups):
        if gi:
            t.append(r"\midrule")
        t.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{gname}}}}} \\")
        for name, setting, tt, has_m in rows:
            if tt == "UNREG":   # Revision 0.91: 본문이 권하는 다섯 draw 평균(등록 검정 아님), 2단계 구간
                da = R.draw_analysis()
                t.append(" & ".join([name, setting, str(da["n"]), _est_ci({"est": da["C_mean"], "lo": da["ci"][0],
                                                                          "hi": da["ci"][1]}), "--", "--", "--"]) + r" \\")
                continue
            if tt is not None and tt.get("nocomp"):   # 1.1: 셀은 다 끝났지만 공통 문제 < 5 라 계산 안 함 (L_C)
                t.append(" & ".join([name, setting, str(tt["n"]), "--", "--", dl(tt) if has_m else "--",
                                     "not computed"]) + r" \\")
                continue
            if tt is not None and tt.get("est") is None:   # 아직 없는 검정: 등록 margin 만
                t.append(" & ".join([name, setting, TBD, TBD, TBD, dl(tt) if has_m else "--", TBD]) + r" \\")
                continue
            n_ = TBD if tt is None or tt.get("n") is None else (str(tt["n"]) if not isinstance(tt["n"], str) else tt["n"])
            t.append(" & ".join([name, setting, n_, _est_ci(tt), TBD if tt is None else _p3(tt.get("p")),
                                 dl(tt) if has_m else "--", _result(tt, has_m)]) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_tests.tex").write_text(_thou("\n".join(t) + "\n"), encoding="utf-8")

    # other scales and units
    ct = rt["conf_ct"]["common6"]
    b7 = rt["b7"] or {}
    t2, t3 = st.get("T2"), st.get("T3")
    rows = [
        (rf"Main study, all-sample length, draw~0 (all {ct['C']['n']} problems; Holm over three)",
         [("WikiText vs.\ self traces", "calibration", ct["C"]), ("Greedy vs.\ sampling", "decoding", ct["D"]),
          ("Interaction", "both", ct["I"])]),
        ("Main study, solved-problem length on the problems of each contrast (Holm over three)",
         [("WikiText vs.\ self traces", "calibration", {**pw["C"], "ref": c6["C"]}),
          ("Greedy vs.\ sampling", "decoding", {**pw["D"], "ref": c6["D"]}),
          ("Interaction", "both", {**pw["I"], "ref": c6["I"]})]),
    ]
    t = [_head("Registered tests, other scales"), r"\begin{tabular}{@{}llrlrl@{}}", r"\toprule",
         r"\textbf{Contrast} & \textbf{Setting} & \textbf{$n$} & \textbf{Estimate [95\% interval]} & \textbf{$p$} & "
         r"\textbf{Result} \\", r"\midrule"]
    for gi, (gname, rr) in enumerate(rows):
        if gi:
            t.append(r"\midrule")
        t.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{gname}}}}} \\")
        for name, setting, tt in rr:
            if tt.get("ref") is not None:   # 대비별 집합: 공통 6셀 집합과 Holm 결론·부호가 같은지
                r0 = tt["ref"]
                same = tt.get("holm_reject") == r0.get("holm_reject") and (not r0.get("holm_reject") or
                                                                           (tt["est"] > 0) == (r0["est"] > 0))
                res_ = "agrees" if same else "disagrees"
            else:
                res_ = _result(tt)
            t.append(" & ".join([name, setting, str(tt["n"]), _est_ci(tt) + r"\,\%", _p3(tt.get("p")),
                                 res_]) + r" \\")
    t.append(r"\midrule")
    t.append(r"\multicolumn{6}{@{}l}{\emph{Second study (Amendment 3; Holm over three with T1)}} \\")
    t.append(" & ".join(["T2: slope in the WikiText share", r"three mixtures", str(t2["n"]),
                         _est_ci(t2) + r"\,\%$^{a}$", _p3(t2["p"]), _result(t2)]) + r" \\")
    t.append(" & ".join(["T3: segment count", "new runs with inflation", "2 runs",
                         _est_ci(t3) + r"\,\%$^{b}$", _p3(t3["p"]), _result(t3)]) + r" \\")
    t.append(r"\midrule")
    t.append(r"\multicolumn{6}{@{}l}{\emph{Weight-level error $R$ (Amendment 7; single test)}} \\")
    t.append(" & ".join(["Rank correlation of $R$ and length", "four sources, draws 0--1", str(b7.get("n_common", TBD)),
                         r"$\rho=" + m(b7["rho"], "+.2f") + "$" if b7.get("rho") is not None else TBD,
                         _p3(b7.get("p")), r"\textbf{claimed}" if b7.get("claim") else r"not claimed$^{c}$"]) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_tests_other.tex").write_text(_thou("\n".join(t) + "\n"), encoding="utf-8")


# ------------------------------------------------ 부록 실행별 표 (옛 표 7 아래·11·12·20 합침): 각 실행 대 같은 모델·디코딩의 BF16
# 값은 acl_dev1.compare (옛 표 11 과 같은 함수), AIME 손실·이득은 acl_risk.aime_risk (옛 표 20 과 같은 함수).

def _runs_spec():
    q, sd = "q4b__w3__", "__samp__math500"
    draws = lambda src, ks, dec="samp", bench="math500", pre="q4b__w3__": [  # noqa: E731
        (f"{nm}, draw {k}", f"{pre}{src}{'' if k == 0 else f'_s{k}'}__{dec}__{bench}") for nm, k in ks]
    sw = lambda pre, bench, dec="samp": [("Self traces", f"{pre}self__{dec}__{bench}"),  # noqa: E731
                                         ("WikiText", f"{pre}wiki__{dec}__{bench}")]
    q4b_math = [
        (r"\qwen, MATH-500", [
            ("Full precision, repeated run", [("Sampling", "q4b__bf16__none__samp2__math500"),
                                              ("Greedy", "q4b__bf16__none__greedy2__math500")]),
            ("GPTQ, three bits, sampling",
             draws("self", [("Self traces", k) for k in range(5)]) + draws("wiki", [("WikiText", k) for k in range(5)])
             + draws("r1trace", [("R1 traces", k) for k in range(2)]) + draws("human", [("Reference solutions", k) for k in range(2)])
             + draws("selfchat", [("Self chat traces", k) for k in range(2)])
             + draws("wikithink", [("WikiText in template", k) for k in range(2)])
             + [(f"WikiText share {f}\\%", f"{q}mix{f}{sd}") for f in (25, 50, 75)]
             + [(r"Self traces, $T{=}0.3$", f"{q}self__t03__math500"), (r"Self traces, $T{=}1.0$", f"{q}self__t10__math500")]),
            ("GPTQ, three bits, greedy", draws("self", [("Self traces", k) for k in range(3)], "greedy")
             + draws("wiki", [("WikiText", k) for k in range(3)], "greedy")),
            ("GPTQ, four bits, sampling", sw("q4b__w4__", "math500")),
            ("AWQ, three bits, sampling", sw("q4b__a3__", "math500")),
            ("KL-weighted GPTQ, three bits, sampling", [("Self traces", f"{q}cl{sd}")]),
            ("Round to nearest, three bits, sampling", [("No calibration data", f"{q}rtn{sd}")])])]
    models_math = [
        (r"\qwenh, MATH-500", [("GPTQ, three bits, sampling", sw("q4h__w3__", "math500"))]),
        (r"\rone, MATH-500", [
            ("Full precision, repeated run", [("Sampling", "r1q7__bf16__none__samp2__math500"),
                                              ("Greedy", "r1q7__bf16__none__greedy2__math500")]),
            ("GPTQ, three bits, sampling",
             draws("self", [("Self traces", k) for k in range(2)], pre="r1q7__w3__")
             + draws("wiki", [("WikiText", k) for k in range(2)], pre="r1q7__w3__")
             + [("NuminaMath traces", "r1q7__w3__numina" + sd)]),
            ("GPTQ, three bits, greedy", [("Self traces", "r1q7__w3__self__greedy__math500")]),
            ("GPTQ, four bits, sampling", [("Self traces", "r1q7__w4__self" + sd)])]),
        (r"\ronesmall, MATH-500", [("GPTQ, three bits, sampling", [("NuminaMath traces", "r1q1__w3__numina" + sd)])]),
        (r"\roneeight, MATH-500", [("GPTQ, three bits, sampling", [("Self traces", "q3r1__w3__self" + sd)]),
                                   ("GPTQ, three bits, greedy", [("Self traces", "q3r1__w3__self__greedy__math500")])]),
        (r"\rllama, MATH-500", [("GPTQ, three bits, sampling",
                                 draws("self", [("Self traces", k) for k in range(2)], pre="r1l8__w3__")
                                 + draws("wiki", [("WikiText", k) for k in range(2)], pre="r1l8__w3__"))]),
    ]
    other = [
        (r"\qwen, GSM8K", [
            ("GPTQ, three bits, sampling", sw(q, "gsm8k") + [("R1 traces", f"{q}r1trace__samp__gsm8k"),
                                                            ("Reference solutions", f"{q}human__samp__gsm8k"),
                                                            ("Self chat traces", f"{q}selfchat__samp__gsm8k"),
                                                            ("WikiText in template", f"{q}wikithink__samp__gsm8k")]),
            ("GPTQ, three bits, greedy", sw(q, "gsm8k", "greedy"))]),
        (r"\qwen, GPQA-Diamond", [("GPTQ, three bits, sampling", sw(q, "gpqa")),
                                  ("GPTQ, three bits, greedy", sw(q, "gpqa", "greedy"))]),
        (r"\qwen, AIME 2024+2025", [
            ("GPTQ, three bits, sampling", sw(q, "aime")),
            ("GPTQ, three bits, greedy", sw(q, "aime", "greedy")),
            ("GPTQ, four bits", [("Self traces, sampling", "q4b__w4__self__samp__aime"),
                                 ("Self traces, greedy", "q4b__w4__self__greedy__aime")]),
            ("KL-weighted GPTQ, three bits, sampling", [("Self traces", f"{q}cl__samp__aime")])]),
        (r"\rone, AIME 2024+2025", [
            ("GPTQ, three bits, sampling", sw("r1q7__w3__", "aime") + [("NuminaMath traces", "r1q7__w3__numina__samp__aime")]),
            ("GPTQ, three bits, greedy", sw("r1q7__w3__", "aime", "greedy"))]),
    ]
    return q4b_math, models_math, other


def _run_metrics(cid):
    """acl_dev1.compare 결과 또는 None(없음) / 'masked'."""
    import acl_dev1 as D1
    from calibinfl.acl.cells import parse
    if (masked(cid) and not UNMASK) or (cid.startswith("r1l8__") and not p16_ready()):
        return "masked"
    c = parse(cid)
    ref = D1.reference(c)
    a, b = M._cell_data(cid), M._cell_data(ref.id)
    if not a or not b:
        return None
    return D1.compare(a, b, c.bench)


RUN_VERDICT = {"inflation": "inflation", "no inflation": "no inflation", "inconclusive": "inconclusive"}


def _run_row(label, mt):
    if mt == "masked":
        return " & ".join([label] + [TBD] * 8) + r" \\"
    if mt is None:
        return " & ".join([label] + ["n.r."] * 8) + r" \\"
    L = mt["L"]
    e = lambda x: m(100 * (math.exp(x) - 1), "+.1f")  # noqa: E731
    n = L.get("n")
    short = n is None or n < MIN_N
    ln = "--" if short or L.get("L") is None else f"{e(L['L'])} [{e(L['lo'])}, {e(L['hi'])}]"
    ct = "--" if mt["ctir"]["ctir"] is None else m(100 * mt["ctir"]["ctir"], "+.1f")
    tr = "--" if mt["trunc"]["diff"] is None else m(100 * mt["trunc"]["diff"], "+.1f")
    lp = "--" if mt["loop_c"] is None else f"{100 * mt['loop_c']:.1f}"
    ac = "--" if mt["acc"]["diff"] is None else m(100 * mt["acc"]["diff"], "+.1f")
    rl = mt.get("redline")
    lg = "--" if not rl or rl["loss"] is None else f"{100 * rl['loss']:.1f}/{100 * rl['gain']:.1f}"
    vd = "--" if short else RUN_VERDICT[S.VERDICT_EN[mt["verdict"]]]
    return " & ".join([label, "--" if n is None else str(n), ln, ct, tr, lp, ac, lg, vd]) + r" \\"


def _runs_table(blocks, tag, extra=None):
    nc = 9
    t = [_head(tag), r"\begin{tabular}{@{}lrlrrrrrl@{}}", r"\toprule",
         r" & & & \textbf{All-} & & & & \textbf{Loss/} & \\",
         r"\textbf{Calibration} & \textbf{$n$} & \textbf{Len.\ [95\% interval]} & \textbf{sample} & \textbf{Trunc.} & "
         r"\textbf{Loop} & \textbf{Acc.} & \textbf{gain} & \textbf{Verdict} \\",
         r" & & \textbf{(\%)} & \textbf{(\%)} & \textbf{(pts)} & \textbf{(\%)} & \textbf{(pts)} & \textbf{(\%)} & \\"]
    out = {}
    for head, subs in blocks:
        t += [r"\midrule", rf"\multicolumn{{{nc}}}{{@{{}}l}}{{\textbf{{{head}}}}} \\"]
        for sub, rows in subs:
            t.append(rf"\multicolumn{{{nc}}}{{@{{}}l}}{{\emph{{{sub}}}}} \\")
            for lab, cid in rows:
                mt = _run_metrics(cid)
                out[cid] = mt
                t.append(_run_row(lab, mt))
    if extra:
        t += extra
    t += [r"\bottomrule", r"\end{tabular}"]
    return t, out


def write_runs():
    import acl_risk as RK
    q4b_b, mod_b, other_b = _runs_spec()
    t, o1 = _runs_table(q4b_b, "Per-run details, Qwen3-4B-Thinking MATH-500")
    (TAB / "rs_runs_math500.tex").write_text(_thou("\n".join(t) + "\n"), encoding="utf-8")
    t, o2 = _runs_table(mod_b, "Per-run details, other models MATH-500")
    (TAB / "rs_runs_models.tex").write_text(_thou("\n".join(t) + "\n"), encoding="utf-8")
    # AIME 문제별 손실·이득 (옛 표 20, acl_risk.aime_risk 그대로)
    ex = [r"\midrule", r"\multicolumn{9}{@{}l}{\textbf{AIME 2024+2025, sampling: mean per-problem loss and gain}} \\",
          r" & \textbf{$n$} & \textbf{Loss (\%)} & \multicolumn{3}{l}{\textbf{Gain (\%)}} & & & \\",
          r" & & \textbf{[95\% interval]} & \multicolumn{3}{l}{\textbf{[95\% interval]}} & & & \\"]
    aime = [(r"\qwen", "q4b", [("Self traces", "w3__self"), ("WikiText", "w3__wiki"),
                               ("Self traces, four bits", "w4__self"), ("Self traces, KL-weighted", "w3__cl")]),
            (r"\rone", "r1q7", [("Self traces", "w3__self"), ("NuminaMath traces", "w3__numina"),
                                ("WikiText", "w3__wiki")])]
    pc = lambda d: f"{100 * d['mean']:.1f} [{100 * d['lo']:.1f}, {100 * d['hi']:.1f}]"  # noqa: E731
    o3a = {}
    for mname, mk, rows in aime:
        ex.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{mname}, GPTQ three bits unless stated}}}} \\")
        ref = M._cell_data(f"{mk}__bf16__none__samp__aime")
        for lab, ck in rows:
            r = RK.aime_risk(ref, M._cell_data(f"{mk}__{ck}__samp__aime"))
            o3a[f"{mk}__{ck}"] = r
            ex.append(" & ".join([lab, str(r["n"]), pc(r["loss"]), rf"\multicolumn{{3}}{{l}}{{{pc(r['gain'])}}}",
                                  "", "", ""]) + r" \\")
    t, o3 = _runs_table(other_b, "Per-run details, other benchmarks", ex)
    (TAB / "rs_runs_other.tex").write_text(_thou("\n".join(t) + "\n"), encoding="utf-8")
    return {**o1, **o2, **o3, "aime_risk": o3a}


# ------------------------------------------------ Revision 0.9: 문장으로 옮긴 값 (지운 표 15·19, 옛 표 7 아래, 검정 표)
def write_text_macros(rt):
    """rs_macros09.tex: 지우거나 합친 표의 값을 문장에서 쓰도록 같은 함수로 다시 계산해 % 로 낸다."""
    import re
    import acl_report as AR
    import acl_study2 as ST
    from calibinfl.acl.cells import parse
    d = {}
    pc = lambda x: m(100 * (math.exp(x) - 1), "+.1f") + r"\%"  # noqa: E731
    ci = lambda lo, hi: f"[{m(100 * (math.exp(lo) - 1), '+.1f')}, {m(100 * (math.exp(hi) - 1), '+.1f')}]"  # noqa: E731
    st = rt["st"]
    for k in ("T1", "T2", "T3"):
        d[f"{k.lower()}-pc"], d[f"{k.lower()}-ci"] = pc(st[k]["est"]), ci(st[k]["lo"], st[k]["hi"])
    for cid, v in ST.analyse()["cells"].items():   # 옛 표 7 아래의 L_seg (구간 수 변화)
        d[f"s2seg-{cid.split('__')[0]}-{cid.split('__')[-1]}"] = pc(v["seg"]["est"])
    # acl_mech 분해의 W4-self L_seg. Revision 1.0: acl_mech.md 의 반올림된 log(+0.134)를 %로 되돌리면 +14.3% 가 되어
    # (반올림 전 +0.1343 → +14.4%), 표의 글자 대신 같은 함수(acl_mech.decompose)로 직접 계산한다.
    _w4 = M.decompose(M.load_textstats("q4b__w4__self__samp__math500"), M.load_textstats("q4b__bf16__none__samp__math500"))
    d["mech-w4self-seg"] = pc(_w4["L_seg"][0])
    ct = rt["conf_ct"]["common6"]["I"]
    d["ctirI-pc"], d["ctirI-ci"], d["ctirI-p"] = pc(ct["est"]), ci(ct["lo"], ct["hi"]), _p3(ct["p"])
    for k in ("C", "D", "I"):   # 주연구 2x2 (draw 0, 공통 6셀 집합, 정답 문제 척도): 부록 E 의 log 값을 % 로
        c = rt["conf"]["common6"][k]
        d[f"main-{k}-pc"], d[f"main-{k}-ci"], d[f"main-{k}-p"] = pc(c["est"]), ci(c["lo"], c["hi"]), _p3(c["p"])
        d[f"main-{k}-pq"] = "<0.001" if c["p"] < 0.001 else f"={c['p']:.3f}"   # 수식 안에서: $p\rsv{..-pq}$
    dg = rt["B"].get("D_gpqa")
    if dg:
        d["dgpqa-pc"], d["dgpqa-ci"], d["dgpqa-p"] = pc(dg["est"]), ci(dg["lo"], dg["hi"]), _p3(dg["p"])
    # 원래 가설 H0–H2 (옛 표 15, acl_report.hypotheses 그대로)
    ids = [f"{mm}__{c}__aime" for mm in ("q4b", "r1q7") for c in
           ("bf16__none__samp", "bf16__none__greedy", "w3__self__samp", "w3__self__greedy", "w3__wiki__samp")]
    h = AR.hypotheses(AR.load_cells(None, [parse(i) for i in ids]), False)
    d["h0-pc"], d["h0-ci"] = pc(h["H0"]["d"]), ci(h["H0"]["lo"], h["H0"]["hi"])
    for hk in ("H1", "H2"):
        for mm in ("q4b", "r1q7"):
            r = h[hk][mm]
            d[f"{hk.lower()}-{mm}-pc"], d[f"{hk.lower()}-{mm}-ci"] = pc(r["dL"]), ci(r["lo"], r["hi"])
            d[f"{hk.lower()}-{mm}-n"] = str(r["n"])
    # 분할 검사 (옛 표 19, acl_risk 의 risk_split.tex 를 그대로 읽어 문장 값으로)
    rows = []
    for ln in (TAB / "risk_split.tex").read_text(encoding="utf-8").splitlines():
        c = [x.strip() for x in ln.rstrip("\\ ").split("&")]
        if len(c) == 5 and re.match(r"0\.\d+", c[1]):
            rows.append(c)
    key = {"q4b": "Qwen3-4B-T", "r1q7": "R1-7B", "q4h": "Qwen3-4B-H", "r1q1": "R1-1.5B", "q3r1": "R1-8B"}
    for c in rows:
        mk = next((k for k, v in key.items() if v in c[0]), None)
        if mk is None:
            continue
        a = "05" if c[1] == "0.05" else "10"
        d[f"split-{mk}-{a}-sel"] = f"{int(c[2].split('/')[0]):,}".replace(",", "{,}")
        d[f"split-{mk}-{a}-exc"] = c[3] if c[3] == "--" else c[3] + r"\%"
        d[f"split-{mk}-{a}-mean"] = c[4] if c[4] == "--" else c[4] + r"\%"
    lines = [r"% generated by analysis/acl_restructure.py (Revision 0.9 text values); do not edit"]
    for k, v in sorted(d.items()):
        lines.append(f"\\expandafter\\def\\csname rsv@v9-{k}\\endcsname{{{v}}}")
    (TAB / "rs_macros09.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


# ------------------------------------------------ Revision 0.9: 표 6 (실행 목록) — configs/acl/plan.yaml 에서 만든다
CELL_GROUPS = (("Main study", ("P0main",)), ("Second study", ("P5",)),
               ("Added registrations", ("P6", "P7", "P8", "P9", "P10", "P11", "P15", "P16")),
               ("Exploratory", ("P0", "P1", "P2", "P4")))
MAIN_IDS = {f"q4b__{c}__{dd}__math500" for c in ("bf16__none", "w3__self", "w3__wiki") for dd in ("samp", "greedy")} | \
           {"q4b__bf16__none__samp2__math500", "q4b__bf16__none__greedy2__math500"}
Q_NAME = {"bf16": "Full precision", "w3": "GPTQ three bits", "w4": "GPTQ four bits", "a3": "AWQ three bits"}
C_NAME = {"self": "self traces", "wiki": "WikiText", "cl": "self traces, KL-weighted", "rtn": "no data (round to nearest)",
          "numina": "NuminaMath traces", "r1trace": "R1 traces", "human": "reference solutions",
          "selfchat": "self chat traces", "wikithink": "WikiText in template",
          "mix25": "WikiText share 25\\%", "mix50": "WikiText share 50\\%", "mix75": "WikiText share 75\\%"}
D_NAME = {"samp": "sampling", "greedy": "greedy", "samp2": "sampling repeat", "greedy2": "greedy repeat",
          "t03": "$T{=}0.3$", "t10": "$T{=}1.0$"}
M_ORDER = (("q4b", r"\qwen"), ("q4h", r"\qwenh"), ("r1q7", r"\rone"), ("r1q1", r"\ronesmall"), ("q3r1", r"\roneeight"),
           ("r1l8", r"\rllama"))
B_ORDER = ("math500", "aime", "gsm8k", "gpqa")


def _cells_entry(cids):
    """(양자화, 디코딩·draw 묶음)이 같은 보정원을 한데 모아 짧게: 'GPTQ three bits: self traces, WikiText (sampling, greedy)'."""
    from collections import OrderedDict
    per = OrderedDict()
    for cid in cids:
        mm, prec, cal, dec, bench = cid.split("__")
        base, draw = cal.rsplit("_s", 1) if "_s" in cal else (cal, "0")
        q = ("Round to nearest, three bits" if base == "rtn" else "KL-weighted GPTQ three bits" if base == "cl"
             else Q_NAME[prec])
        per.setdefault((q, base), OrderedDict()).setdefault(dec, []).append(int(draw))
    grp = OrderedDict()
    for (q, base), decs in per.items():
        items = []
        for dec, ds in sorted(decs.items(), key=lambda kv: list(D_NAME).index(kv[0])):
            ds = sorted(set(ds))
            dr = "" if ds == [0] else (f"draw {ds[0]}, " if len(ds) == 1 else f"draws {ds[0]}--{ds[-1]}, ")
            items.append(dr + D_NAME[dec])
        grp.setdefault((q, ", ".join(items)), []).append(base)
    out = []
    for (q, sig), bases in grp.items():
        if q == "Full precision" or q.startswith("Round"):
            out.append(f"{q} ({sig})")
            continue
        mixes = sorted(b for b in bases if b.startswith("mix"))
        names = [C_NAME[b] for b in bases if not b.startswith("mix") and b not in ("cl",)]
        if "cl" in bases:
            names.append("self traces")
        if mixes:
            names.append("WikiText shares " + ", ".join(b[3:] for b in mixes[:-1]) + f" and {mixes[-1][3:]}\\%")
        out.append(f"{q}: {', '.join(names)} ({sig})")
    return "; ".join(out)


def write_cells_table():
    import yaml
    plan = yaml.safe_load((ROOT / "configs/acl/plan.yaml").read_text(encoding="utf-8"))
    tiers = {**plan["tiers"], **plan.get("conditional", {})}
    tiers["P0main"] = [c for c in tiers["P0"] if c in MAIN_IDS]
    tiers["P0"] = [c for c in tiers["P0"] if c not in MAIN_IDS]
    # Revision 0.91 (검토 지시 §3): 벤치마크마다 한 행 (옛 GSM8K·GPQA 열이 좁아 한 칸이 20줄이었다)
    t = [_head("Table 6 (runs)"), r"\begin{tabular}{@{}p{0.12\textwidth}p{0.12\textwidth}p{0.14\textwidth}"
         r"p{0.53\textwidth}@{}}", r"\toprule",
         r"\textbf{Model} & \textbf{Study} & \textbf{Benchmark} & \textbf{Runs} \\",
         r"\midrule"]
    b_name = {"math500": "MATH-500", "aime": "AIME 2024+2025", "gsm8k": "GSM8K", "gpqa": "GPQA-Diamond"}
    n_cells = {}
    for mi, (mk, mname) in enumerate(M_ORDER):
        rows = []
        for gname, tl in CELL_GROUPS:
            cids = [c for tk in tl for c in tiers.get(tk, []) if c.startswith(mk + "__")]
            if not cids:
                continue
            n_cells[gname] = n_cells.get(gname, 0) + len(cids)
            by = {b: [c for c in cids if c.endswith("__" + b)] for b in B_ORDER}
            for bi, b in enumerate(b_ for b_ in B_ORDER if by[b_]):
                rows.append([gname if bi == 0 else "", b_name[b], _cells_entry(by[b])])
        if mi:
            t.append(r"\midrule")
        for ri, r in enumerate(rows):
            t.append(" & ".join([mname if ri == 0 else ""] + r) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_cells.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    return n_cells


# ------------------------------------------------ Revision 0.9: 표 14 (난이도별) — acl_mech.by_level 그대로, 표 8 과 겹치는 Qwen 샘플링 행은 문장으로
LEVEL_KEEP = {"q4b__w3__wiki__samp__math500": r"\qwen, sampling",   # Revision 0.91: 다시 표에. 모든 행이 WikiText(캡션)
              "q4b__w3__wiki__greedy__math500": r"\qwen, greedy",
              "q4h__w3__wiki__samp__math500": r"\qwenh, sampling",
              "r1q7__w3__wiki__samp__math500": r"\rone, sampling"}


def write_level():
    rows = M.by_level()
    lv = M._levels() or {}
    f = lambda x: "--" if x is None else m(100 * (math.exp(x) - 1), "+.1f")  # noqa: E731
    da = lambda r: m(100 * (r["acc_q"] - r["acc_b"]), "+.1f")  # noqa: E731
    t = [_head("Table 14 (by MATH level)"), r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r"\textbf{MATH level} & \textbf{1} & \textbf{2} & \textbf{3} & \textbf{4} & \textbf{5} \\", r"\midrule"]
    mac = {}
    for r in rows:
        if r["cell"] in LEVEL_KEEP:
            t.append(LEVEL_KEEP[r["cell"]] + " & " + " & ".join(
                f"{f(r['levels'][k]['L'])} ({da(r['levels'][k])})" for k in range(1, 6)) + r" \\")
        else:   # 표 8 과 겹치는 draw 0 행: 값은 문장 매크로로
            tag = r["cell"].split("__")[2]
            for k in range(1, 6):
                mac[f"lvl-{tag}-{k}"] = f(r["levels"][k]["L"]) + r"\%"
                mac[f"lvl-{tag}-{k}-dacc"] = da(r["levels"][k])
    t += [r"\midrule", r"Problems & " + " & ".join(str(sum(1 for v in lv.values() if v == k)) for k in range(1, 6)) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_level.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    lines = [r"% generated by analysis/acl_restructure.py (draw-0 rows moved out of Table 14); do not edit"]
    lines += [f"\\expandafter\\def\\csname rsv@v9-{k}\\endcsname{{{v}}}" for k, v in sorted(mac.items())]
    (TAB / "rs_macros09_level.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _pairwise(bf_id, q_id):
    bfd, qd = cell(bf_id), cell(q_id)
    if bfd is None or qd is None or pending(q_id):
        return None
    r = row(bfd, [qd], None, ci=True)
    if r is None:
        return None
    if "self" not in r or "L" not in r["self"]:
        return {"n": r["n"], "L": None}
    return {"n": r["n"], "L": r["self"]["L"], "ci": r["self"].get("ci"), "tok": r["self"]["tok"], "tok_bf": r.get("tok_bf")}


# ------------------------------------------------ §5.1 그림: 다섯 draw 의 길이 변화 (313문제, 표 1 과 같은 집합)

def plot_draws(b):
    r = b["r"]
    if r is None or b["pend"] or "self" not in r or "wiki" not in r:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "pdf.fonttype": 42})
    col = {"self": "#00b894", "wiki": "#6a4ce2"}   # Revision 0.91: 그림 1·4·5·6 과 같은 초록·보라(fig_overview_rs.tex)
    fig, ax = plt.subplots(figsize=(3.03, 1.05))
    out = {}
    for y, s, lab in ((1, "self", "Self traces"), (0, "wiki", "WikiText")):
        xs = [pct(L) for L in r[s]["Ls"]]
        mean = pct(r[s]["L"])
        out[s] = {"draws": xs, "mean": mean}
        ys, prev, k = [], None, 0          # 겹치는 점(가로 3점 이내)은 위아래로 벌린다
        for x in sorted(xs):
            k = k + 1 if prev is not None and x - prev < 3 else 0
            ys.append((x, y + (0.2 if k % 2 else 0) * (1 if k % 4 < 2 else -1)))
            prev = x
        ax.scatter([a for a, _ in ys], [b for _, b in ys], s=22, facecolors="white", edgecolors=col[s], linewidths=1.1, zorder=3)
        ax.plot([mean, mean], [y - 0.28, y + 0.28], color=col[s], lw=2.6, solid_capstyle="butt", zorder=4)
        ax.text(-0.02, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8, color="#191919")
    ax.axvline(0, color="#9a9a9a", lw=0.6, zorder=1)
    ax.set_yticks([])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Length change vs. full precision (%)", fontsize=8, color="#191919")
    ax.tick_params(axis="x", labelsize=8, colors="#666666", length=2)   # 8 pt: ACLPUB asks for readable figure text
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#9a9a9a")
    lo = min(min(out["self"]["draws"]), 0) - 8
    hi = max(out["wiki"]["draws"]) + 8
    ax.set_xlim(lo, hi)
    fig.subplots_adjust(left=0.25, right=0.95, top=0.97, bottom=0.36)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "rs_draws.pdf")
    plt.close(fig)
    return out


# ------------------------------------------------ Revision 0.9: §5.2 그림 (표 2 를 그림으로): 여섯 데이터 × MATH-500·GSM8K
def plot_e1(e1d=None):
    e1d = e1d or e1_detail()
    if not e1d.get("math500") or not e1d.get("gsm8k"):
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "pdf.fonttype": 42})
    ink, grid = "#191919", "#9a9a9a"
    rows = [(key, name) for _, rr in E1_GROUPS for key, name, *_ in rr]
    gap = 0.6                                  # 두 묶음 사이 여백
    ys = {}
    y = 0.0
    for gi, (_, rr) in enumerate(E1_GROUPS):
        for key, *_ in rr:
            ys[key] = -y
            y += 1
        y += gap
    fig, ax = plt.subplots(figsize=(3.03, 1.8))
    style = {"math500": dict(marker="o", s=20, facecolors=ink, edgecolors=ink, label="MATH-500", dy=0.17),
             "gsm8k": dict(marker="s", s=18, facecolors="white", edgecolors=ink, label="GSM8K", dy=-0.17)}
    xmax = 0
    for bench, st in style.items():
        xs, yy = [], []
        for key, name in rows:
            q = e1d[bench]["rows"].get(key)
            if not q or q.get("L") is None:
                continue
            x, (lo, hi) = pct(q["L"]), (pct(q["ci"][0]), pct(q["ci"][1]))
            ax.plot([lo, hi], [ys[key] + st["dy"]] * 2, color=ink, lw=0.8, zorder=2)
            xs.append(x)
            yy.append(ys[key] + st["dy"])
            xmax = max(xmax, hi)
        ax.scatter(xs, yy, marker=st["marker"], s=st["s"], facecolors=st["facecolors"], edgecolors=st["edgecolors"],
                   linewidths=0.9, zorder=3, label=st["label"])
    for key, name in rows:
        ax.text(-0.02, ys[key], name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8, color=ink)
    sep = -(len(E1_GROUPS[0][1]) - 0.5 + gap / 2)
    ax.axhline(sep, color="#d0d0d0", lw=0.6, zorder=1)
    ax.axvline(0, color=grid, lw=0.6, zorder=1)
    ax.set_yticks([])
    ax.set_ylim(min(ys.values()) - 0.6, 0.6)
    ax.set_xlim(-20, xmax + 10)
    ax.set_xlabel("Length change vs. full precision (%)", fontsize=8, color=ink)
    ax.tick_params(axis="x", labelsize=8, colors="#666666", length=2)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.legend(loc="upper right", fontsize=8, frameon=False, handletextpad=0.3, borderaxespad=0.2)
    fig.subplots_adjust(left=0.36, right=0.97, top=0.98, bottom=0.22)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "rs_e1.pdf")
    fig.savefig(FIG / "rs_e1.png", dpi=200)
    plt.close(fig)
    return {b: {k: (pct(v["L"]) if v else None) for k, v in e1d[b]["rows"].items()} for b in ("math500", "gsm8k")}


# ------------------------------------------------ AIME 샘플링 잘림 비율의 원인 (본실험 셀, 사후 기술)

def aime_trunc():
    out = {}
    for key, cid in (("bf", "q4b__bf16__none__samp__aime"), ("self", "q4b__w3__self__samp__aime"),
                     ("wiki", "q4b__w3__wiki__samp__aime")):
        d = cell(cid)
        if d is None:
            return None
        v = [s for ss in d.values() for s in ss]
        wrong = [s for s in v if not s["correct"]]
        inb = [s for s in wrong if not s.get("truncated")]
        out[key] = {"trunc": 100 * float(np.mean([bool(s.get("truncated")) for s in v])), "wrong": len(wrong),
                    "wrong_trunc": len(wrong) - len(inb), "wrong_inbudget": len(inb),
                    "wrong_inbudget_closed": sum(1 for s in inb if s.get("has_think_end")),
                    "inb_med_tok": float(np.median([s["n_gen_tokens"] for s in inb])) / 1000 if inb else None,
                    "mean_tok": float(np.mean([s["n_gen_tokens"] for s in v])) / 1000}
    return out


# ---------------------------------------------------------------- 매크로

# ---------------------------------------------------------------- Deviation 4·5 검정 → 매크로 (2026-12-29, 가림 해제 뒤)
# 검정·Holm·주장은 analysis/acl_dev4.py·acl_dev5.py 가 계산한다(results/reports/acl_dev4.json, acl_dev5.json). 여기서는 조판만:
# 추정과 구간은 exp(·) − 1 (%), p 는 부트스트랩 p. 가려진 상태(UNMASK 아님)에서는 읽지 않는다.

def dev_reports():
    if not UNMASK:
        return None
    out = {}
    for k in ("acl_dev4", "acl_dev5", "acl_dev7", "acl_dev10"):
        p = REP / f"{k}.json"
        out[k] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    return out


def f_p(p):
    if p is None:
        return TBD
    return "<0.0001" if p < 1e-4 else (f"{p:.4f}" if p < 0.001 else f"{p:.3f}")


def gpqa_chance():
    """결정 기록 2026-12-28 'GPQA-Diamond 우연 정답 보조 기술'(검정 아님). C_GPQA 와 같은 공통 P*(BF16·W3-self·W3-wiki samp 가
    모두 정답 샘플을 가진 문제)에서 (i) 셀마다 정답 샘플이 4개 중 1개뿐인 문제의 비율, (ii) 민감도: P* 를 BF16 samp 가 4샘플 중
    3개 이상 맞힌 문제로 좁힌 L(self)·L(wiki)·C_GPQA (같은 부트스트랩 B = 10,000, 시드 0). (iii) CTIR 은 acl_dev4 셀 기술에 있다."""
    if not UNMASK:
        return None
    d = {k: D4.load(D4.cid(c, dec="samp", bench="gpqa")) for k, c in (("bf", None), ("self", "self"), ("wiki", "wiki"))}
    if not all(d.values()):
        return None
    P, _ = S.t_table(d["bf"], d["self"], d["wiki"])
    nc = lambda x, p: sum(bool(s["correct"]) for s in x[p])  # noqa: E731
    out = {"n": len(P), "one": {k: 100 * float(np.mean([nc(d[k], p) == 1 for p in P])) for k in d}}
    keep = {p for p in d["bf"] if nc(d["bf"], p) >= 3}
    sub = {k: {p: v for p, v in x.items() if p in keep} for k, x in d.items()}
    keys, terms = S.PAIRWISE["C"]
    six = {"bf_s": sub["bf"], "self_s": sub["self"], "wiki_s": sub["wiki"]}
    out["C"] = S.contrast([six[k] for k in keys], terms, seed=SEED, b=B)
    for k in ("self", "wiki"):
        out[k] = S.contrast([sub["bf"], sub[k]], [(1, 1, 0)], seed=SEED, b=B)
    return out


def dev_macros(put, dv, gc=None, o=None):
    tests = {}
    d4, d5 = (dv or {}).get("acl_dev4"), (dv or {}).get("acl_dev5")
    if d4:
        tests.update(d4.get("B", {}))
        tests.update(d4.get("E", {}))
    if d5:
        tests.update(d5.get("F", {}))
    d7 = (dv or {}).get("acl_dev7")
    if d7 and d7.get("n_r") == 22 and (d7.get("b") or {}).get("computed"):   # Deviation 7: R (사전등록 12절)
        a7, b7, ds7, c7 = d7["a"], d7["b"], d7["describe"], d7["c"]
        for mx, v in a7["a3"]["rho"].items():
            put(f"r7-{mx}", f"{v:.2f}")
        put("r7-rL", m(ds7["r_L"]["rho"], "+.2f"))
        put("r7-rkl", m(ds7["r_kl"]["rho"], "+.2f"))
        put("r7-nmain", str(ds7["r_L"]["n"]))
        put("r7-cself", m(c7["self"]["rho"], "+.2f"))
        put("r7-cwiki", m(c7["wiki"]["rho"], "+.2f"))
        put("r7-rho", m(b7["rho"], "+.2f"))
        put("r7-p", f_p(b7["p"]))
        put("r7-n", str(b7["n_common"]))
        put("r7-pairs-agree", str(b7["pairs"]["n_agree"]))
        put("r7-pairs-n", str(b7["pairs"]["n_beyond"]))
        put("r7-within", str(b7["ols"]["n_within"]))
        put("r7-arms", str(len(b7["ols"]["pred"])))
        hs = json.loads((ROOT / "results" / "acl" / "rres" / "hs_meta.json").read_text(encoding="utf-8"))
        put("r7-hs-traces", str(hs["n_traces_used"]))
        put("r7-hs-tok", f"{hs['n_reasoning_tokens']:,}".replace(",", "{,}"))
    d10 = (dv or {}).get("acl_dev10")
    if d10 and d10.get("complete"):   # Deviation 10: L_C (다섯 셀이 다 끝났을 때만)
        tests.update(d10.get("F", {}))
        for dd, v in (d10.get("per_draw") or {}).items():
            put(f"lC-{dd}-n", str(v["n"]))
            if v.get("est") is None:   # 1.1: 공통 문제 < 5 (draw 0 의 W3-wiki 정답 0개), 값 없음
                continue
            put(f"lC-{dd}", m(pct(v["est"]), "+.1f") + r"\%")
            put(f"lC-{dd}-ci", f_ci((v["lo"], v["hi"])).replace("]", r"\%]"))
        for cid_, cv in (d10.get("describe") or {}).items():   # 1.1: 셀별 정확도·잘림·길이 (기술, 15.3)
            k_ = "lC-" + cid_.split("__")[2].replace("_", "")
            put(f"{k_}-acc", f"{100 * cv['acc']:.1f}")
            put(f"{k_}-trunc", str(cv["trunc"]))
            put(f"{k_}-n", str(cv["n"]))
            if cv.get("L") is not None:
                put(f"{k_}-len", m(pct(cv["L"]), "+.1f") + r"\%")
    for name, t in tests.items():
        k = "t-" + name.replace("_", "")
        put(f"{k}-pct", m(pct(t["est"]), "+.1f") + r"\%")
        put(f"{k}-ci", f_ci((t["lo"], t["hi"])).replace("]", r"\%]"))
        put(f"{k}-p", f_p(t.get("p")))
        put(f"{k}-n", str(t["n"]))
        if t.get("delta") is not None:
            put(f"{k}-delta", f"{pct(t['delta']):.1f}" + r"\%")
        if t.get("ci90"):
            put(f"{k}-ciN", f_ci(t["ci90"]).replace("]", r"\%]"))
        if t.get("draw_est"):
            put(f"{k}-draws", ", ".join(m(pct(e), "+.1f") + r"\%" for e in t["draw_est"]))
    pos = (d4 or {}).get("positions")
    if pos:
        put("pi-n", str(pos["n"]))
        for a, v in pos["pi"].items():
            put(f"pi-{a}", m(v["est"], ".2f"))
            put(f"pi-{a}-ci", f"[{m(v['lo'], '.2f')}, {m(v['hi'], '.2f')}]")
        for nm, v in pos["L"].items():
            put(f"posL-{nm}", m(pct(v["est"]), "+.1f") + r"\%")
        for k2, v in pos["2x2"].items():
            put(f"e2x2-{k2}", m(pct(v["est"]), "+.1f") + r"\%")
            put(f"e2x2-{k2}-ci", f_ci((v["lo"], v["hi"])).replace("]", r"\%]"))
    for bench, bd in ((d4 or {}).get("bench") or {}).items():
        for ck, c in (bd.get("cells") or {}).items():
            if c and c.get("L") is not None:
                put(f"b-{bench}-{ck.replace('_', '')}-len", m(pct(c["L"]), "+.1f") + r"\%")
                put(f"b-{bench}-{ck.replace('_', '')}-ctir", m(100 * c["ctir"], "+.1f") + r"\%")
    for dd, v in ((d5 or {}).get("per_draw_R") or {}).items():
        put(f"rC-{dd}", m(pct(v["est"]), "+.1f") + r"\%")
        put(f"rC-{dd}-ci", f_ci((v["lo"], v["hi"])).replace("]", r"\%]"))
    for dd, v in ((d5 or {}).get("per_draw_G") or {}).items():
        for key in ("C", "D", "I", "C_greedy"):
            if v.get(key) and v[key].get("est") is not None:
                put(f"g{key.replace('_', '')}-{dd}", m(pct(v[key]["est"]), "+.1f") + r"\%")
    if gc:
        put("gpqa-n", str(gc["n"]))
        for k, v in gc["one"].items():
            put(f"gpqa-one-{k}", f"{v:.0f}" + r"\%")
        put("gpqa-sens-n", str(gc["C"]["n"]))
        put("gpqa-sens-C", m(pct(gc["C"]["est"]), "+.1f") + r"\%")
        put("gpqa-sens-C-ci", f_ci((gc["C"]["lo"], gc["C"]["hi"])).replace("]", r"\%]"))
        for k in ("self", "wiki"):
            put(f"gpqa-sens-{k}", m(pct(gc[k]["est"]), "+.1f") + r"\%")
    for b_ in ("gsm8k", "gpqa"):
        r_ = (o or {}).get(f"lian_{b_}")
        if r_ and r_.get("ctir") is not None:
            put(f"prior-{b_}-ctir", m(100 * r_["ctir"], "+.1f") + r"\%")
            put(f"prior-{b_}-ci", f"[{m(100 * r_['lo'], '+.1f')}, {m(100 * r_['hi'], '+.1f')}" + r"\%]")


def macros(t1, pa, t2, o, scat, cs=None, bk=None, sv=None, hy=None, at=None, drw=None, rp=None, dv=None, gc=None, e1g=None):
    d = {}
    prior = o   # 아래 반복문이 o 를 다시 쓴다

    def put(k, v):
        d[k] = v

    for key, r in list(t1.items()) + [("m-" + k, v) for k, v in t2.items()]:
        if r is None or "n" not in r:
            continue
        put(f"{key}-n", str(r["n"]))
        sh = short(r)
        if r.get("acc_bf") is not None:
            put(f"{key}-bf-acc", f"{r['acc_bf']:.1f}")
            if not sh:
                put(f"{key}-bf-tok", f"{r['tok_bf']:.1f}k")
        for s in ("self", "wiki"):
            if s in r:
                put(f"{key}-{s}-acc", f"{r[s]['acc']:.1f}")
                put(f"{key}-{s}-dacc", m(r[s]["acc"] - r["acc_bf"], "+.1f"))
                put(f"{key}-{s}-dloss", f"{abs(r[s]['acc'] - r['acc_bf']):.1f}")   # Revision 0.91: "loses 4.7 points"
            if s in r and not sh:
                put(f"{key}-{s}-len", m(pct(r[s]["L"]), "+.1f") + r"\%")
                if r[s].get("ci"):
                    put(f"{key}-{s}-ci", f_ci(r[s]["ci"]).replace("]", r"\%]"))
        if "gap" in r:
            put(f"{key}-gap-dacc", m(r["gap"]["dacc"], "+.1f"))
        if "gap" in r and not sh:
            put(f"{key}-gap-len", m(pct(r["gap"]["L"]), "+.1f") + r"\%")
            if r["gap"].get("ci"):
                put(f"{key}-gap-ci", f_ci(r["gap"]["ci"]).replace("]", r"\%]"))
    put("e1-n", str(pa["n"]))
    if cs:
        for nm, r in (("cs-both", cs["both"]), ("cs-selfonly", cs["self_only"])):
            if r and "self" in r:
                put(f"{nm}-n", str(r["n"]))
                put(f"{nm}-self-len", m(pct(r["self"]["L"]), "+.1f") + r"\%")
                put(f"{nm}-self-ci", f_ci(r["self"]["ci"]).replace("]", r"\%]"))
                put(f"{nm}-bf-tok", f"{r['tok_bf']:.1f}k")
        put("cs-bfall-n", str(cs["bf_all_n"]))
        put("cs-bfall-tok", f"{cs['bf_all_tok']:.1f}k")
    if bk:
        put("byk-n0", str(bk[0]["n"]))
        for k in range(1, 6):
            o = bk.get(k, {})
            put(f"byk-n{k}", str(o.get("n", 0)))
            if "L" in o:
                put(f"byk-len{k}", m(pct(o["L"]), "+.1f") + r"\%")
                put(f"byk-ci{k}", f_ci(o["ci"]).replace("]", r"\%]"))
        ls = [pct(bk[k]["L"]) for k in range(1, 6) if "L" in bk.get(k, {})]
        if ls:
            put("byk-min", m(min(ls), "+.0f") + r"\%")
            put("byk-max", m(max(ls), "+.0f") + r"\%")
    dr = R.draw_analysis()
    if dr:
        put("drawC-min-pct", m(pct(min(dr["C"])), "+.0f") + r"\%")
        put("drawC-max-pct", m(pct(max(dr["C"])), "+.0f") + r"\%")
    for mm, r in (hy or {}).items():
        if r.get("dL") is not None:
            put(f"h2-{mm}-dL", m(r["dL"], "+.2f"))
            put(f"h2-{mm}-ci", f"[{m(r['lo'], '+.2f')}, {m(r['hi'], '+.2f')}]")
            put(f"h2-{mm}-n", str(r["n"]))
    if sv:
        for dec in ("samp", "greedy"):
            for key, v in sv[dec].items():
                for bt in ("b1", "b256"):
                    put(f"serve-{dec}-{key}-{bt}", f"{v[bt]:.2f}")
    if scat:
        put("scatter-n", str(scat["n"]))
        put("scatter-pairs", str(len(scat["pairs"])))
        wiki = lambda c: c.split("__")[2].split("_s")[0] == "wiki"  # noqa: E731
        put("scatter-cross", str(sum(wiki(q["a"]) != wiki(q["b"]) for q in scat["pairs"])))
        if scat["pairs"]:
            top = scat["pairs"][0]
            put("scatter-top-len", m(pct(abs(top["diff"])), "+.1f").lstrip("+") + r"\%")
            put("scatter-top-ci", f_ci((min(abs(top["lo"]), abs(top["hi"])), max(abs(top["lo"]), abs(top["hi"])))).replace("]", r"\%]").replace("+", ""))
            put("scatter-top-dacc", f"{abs(top['dacc_a'] - top['dacc_b']):.1f}")
    if at:
        for k in ("bf", "self", "wiki"):
            put(f"aimetr-{k}-trunc", f"{at[k]['trunc']:.1f}" + r"\%")
            put(f"aimetr-{k}-wrong", str(at[k]["wrong"]))
            put(f"aimetr-{k}-wrongtr", str(at[k]["wrong_trunc"]))
            put(f"aimetr-{k}-inb", str(at[k]["wrong_inbudget"]))
            put(f"aimetr-{k}-inbclosed", str(at[k]["wrong_inbudget_closed"]))
            if at[k]["inb_med_tok"] is not None:
                put(f"aimetr-{k}-inbmed", f"{at[k]['inb_med_tok']:.1f}k")
            put(f"aimetr-{k}-tok", f"{at[k]['mean_tok']:.1f}k")
    if drw:
        for s_ in ("self", "wiki"):
            put(f"draws-{s_}-min", m(min(drw[s_]["draws"]), "+.1f") + r"\%")
            put(f"draws-{s_}-max", m(max(drw[s_]["draws"]), "+.1f") + r"\%")
            put(f"draws-{s_}-mean", m(drw[s_]["mean"], "+.1f") + r"\%")
    if rp:
        w = rp["ph"]["r1q7__w3__wiki__samp__math500"]
        put("riskph-V", str(w["V"]))
        put("riskph-n", str(w["n"]))
        put("riskph-risk", f"{100 * w['V'] / w['n']:.1f}" + r"\%")
        put("riskph-p10", f"{w['p10']:.2g}")
        put("riskph-len", m(100 * w["infl"], "+.1f") + r"\%")
        put("riskph-dacc", f"{abs(w['dacc']):.1f}")
        put("riskph-rows", str(len(rp["ph"])))
        put("riskph-pass", str(sum(v["pass10"] for v in rp["ph"].values())))
        put("gateph-n", str(rp["gate_n"]))
        put("gateph-lmin", m(100 * rp["gate_lmin"], "+.1f") + r"\%")
        put("gateph-lmax", m(100 * rp["gate_lmax"], "+.1f") + r"\%")
        put("gateph-bign", str(rp["big_n"]))
        put("gateph-bigfail", str(rp["big_fail"]))
        oth = rp["others"]
        put("riskph-oth-n", str(len(oth)))
        put("riskph-oth-fail", str(sum(not o_["pass"] for o_ in oth)))
        put("riskph-oth-minlen", m(min(100 * o_["infl"] for o_ in oth), "+.0f") + r"\%")
        put("riskph-oth-maxlen", m(max(100 * o_["infl"] for o_ in oth), "+.0f") + r"\%")
        put("riskph-oth-mindacc", f"{min(abs(o_['dacc']) for o_ in oth):.0f}")
        put("riskph-oth-maxdacc", f"{max(abs(o_['dacc']) for o_ in oth):.0f}")
    if dv:
        dev_macros(put, dv, gc, prior)
    if e1g:   # 사전 등록 14.2: E1 소스의 GSM8K 기술값(검정 없음). 표 2 의 GSM8K 열과 같은 값
        put("e1g-n", f"{e1g['n']:,}".replace(",", "{,}"))   # 원고의 천 단위 쉼표(32,768 처럼)
        for k_, r_ in e1g["rows"].items():
            if r_ is None:
                continue
            put(f"e1g-{k_}-acc", f"{r_['acc']:.1f}")
            put(f"e1g-{k_}-trunc", f"{r_['trunc']:.1f}")
            if e1g["n"] >= MIN_N and r_.get("L") is not None:
                put(f"e1g-{k_}-len", m(pct(r_["L"]), "+.1f") + r"\%")
        rr_, rs_ = e1g["rows"].get("r1trace"), e1g["rows"].get("self")
        if rr_ and rs_ and rr_.get("L") is not None and rs_.get("L") is not None:   # Revision 0.91: 같은 문제의 비
            put("e1g-r1self-gap", f"{pct(rr_['L'] - rs_['L']):.0f}")
    lines = [r"% generated by analysis/acl_restructure.py; do not edit" + ("" if UNMASK else " (Deviation 4/5/6 cells masked)")]
    for k, v in sorted(d.items()):
        lines.append(f"\\expandafter\\def\\csname rsv@{k}\\endcsname{{\\ensuremath{{{v}}}}}" if "$" not in v
                     else f"\\expandafter\\def\\csname rsv@{k}\\endcsname{{{v}}}")
    (TAB / "rs_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


# ---------------------------------------------------------------- 정확도 대 길이 (부록 그림)

MODEL_NAME = {"q4b": "Qwen3-4B-Thinking", "q4h": "Qwen3-4B-H", "r1q7": "R1-Qwen-7B", "r1q1": "R1-Qwen-1.5B", "q3r1": "R1-Qwen3-8B",
              "r1l8": "R1-Llama-8B"}


def scatter():
    pts = []
    for f in sorted((ROOT / "results" / "acl").glob("*/*__samp__math500.jsonl")):
        cid = f.stem
        mm, prec, cal, dec, bench = cid.split("__")
        if prec == "bf16" or masked(cid):
            continue
        q, b = cell(cid), bf16(mm, "samp", "math500")
        if not q or not b:
            continue
        r = S.length_L(q, b, b=2000)
        if r["L"] is None:
            continue
        pts.append({"cell": cid, "model": mm, "prefix": f"{mm}__{prec}__{cal}", "L": r["L"], "lo": r["lo"], "hi": r["hi"],
                    "dacc": acc(q) - acc(b), "q": q})
    pairs = []
    for a, c in itertools.combinations(pts, 2):
        if a["model"] != c["model"] or abs(a["dacc"] - c["dacc"]) > 2.0:
            continue
        b = bf16(a["model"], "samp", "math500")
        P, T = S.t_table(b, a["q"], c["q"])
        if len(P) < S.MIN_PROBLEMS:
            continue
        bi = S.boot_index(len(P), np.random.default_rng(SEED), B)
        diff = S._L(T[1][bi], T[0][bi]) - S._L(T[2][bi], T[0][bi])
        lo, hi = S.ci(diff)
        est = float(S._L(T[1], T[0]) - S._L(T[2], T[0]))
        if S.excludes_zero(lo, hi):
            pairs.append({"a": a["cell"], "b": c["cell"], "dacc_a": a["dacc"], "dacc_b": c["dacc"], "n": len(P),
                          "diff": est, "lo": lo, "hi": hi})
    pairs.sort(key=lambda p: -abs(p["diff"]))
    _plot(pts)
    _report(pts, pairs)
    return {"n": len(pts), "pairs": pairs, "pts": pts}


def _calib_kind(prefix):
    cal = prefix.split("__")[2].split("_s")[0]
    if prefix.split("__")[1] == "w4":
        return "Four bits"
    return {"self": "Self traces", "wiki": "WikiText", "numina": "NuminaMath traces"}.get(cal, cal)


def _plot(pts):
    """부록 그림 9. Revision 1.0: 모델 색은 그림 10(acl_mech.MODEL_COLOR: Qwen3-4B-Thinking 파랑, Qwen3-4B-H 주황, R1 계열
    회색 + 직접 라벨)과 같게, 보라·초록(다른 그림의 WikiText·self traces 색)은 쓰지 않는다. 글자 7pt(실리는 폭 = 그린 폭),
    범례는 축 바로 아래, self draw 가 모인 영역(정확도 −3~+1점, 길이 −12~+20%)은 빈 오른쪽 위에 확대 창으로."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    grey, text2 = "#8c8c8c", "#4d4d4d"
    colors = {"q4b": M.MODEL_COLOR["q4b"], "q4h": M.MODEL_COLOR["q4h"]}
    r1 = {"r1q7": "R1-Qwen-7B", "r1q1": "R1-Qwen-1.5B", "q3r1": "R1-Qwen3-8B"}
    markers = {"Self traces": "o", "WikiText": "s", "NuminaMath traces": "^", "Four bits": "D"}
    zx, zy = (-3.0, 1.0), (-12.0, 20.0)
    fig, ax = plt.subplots(figsize=(3.03, 3.25))

    def draw(a, ms):
        for p in pts:
            mk = markers.get(_calib_kind(p["prefix"]), "x")
            y = pct(p["L"])
            a.errorbar(p["dacc"], y, yerr=[[y - pct(p["lo"])], [pct(p["hi"]) - y]], fmt=mk, ms=ms,
                       color=colors.get(p["model"], grey), elinewidth=0.6, capsize=0, zorder=3)
        a.axhline(0, color="0.6", lw=0.6, zorder=1)

    draw(ax, 3.5)
    inside = lambda p: zx[0] <= p["dacc"] <= zx[1] and zy[0] <= pct(p["L"]) <= zy[1]  # noqa: E731
    for p in pts:   # R1 계열은 회색이라 점마다 모델 이름 (확대 창 밖의 점). R1-Qwen3-8B 만 오른쪽, 나머지는 왼쪽(빈 곳)
        if p["model"] in r1 and not inside(p):
            right = p["model"] == "q3r1"
            ax.annotate(r1[p["model"]], (p["dacc"], pct(p["L"])), xytext=(4 if right else -4, 0), textcoords="offset points",
                        va="center", ha="left" if right else "right", fontsize=7, color=text2)
    ax.set_xlabel("Accuracy change vs. full precision (points)")
    ax.set_ylabel("Length change of solved problems (%)")
    ax.set_ylim(-20, 185)   # 확대 창이 들어갈 빈 오른쪽 위
    ins = ax.inset_axes([0.68, 0.48, 0.31, 0.40])   # 1.0: 창 제목이 위 끝에서 잘리지 않고, 눈금 글자가 WikiText 막대에 닿지 않게
    draw(ins, 3.2)
    ins.set_xlim(*zx)
    ins.set_ylim(*zy)
    ins.set_xticks([-3, -2, -1, 0, 1])
    ins.set_yticks([-10, 0, 10, 20])
    ins.tick_params(labelsize=7, length=2, pad=1.5)
    for sp in ("top", "right"):
        ins.spines[sp].set_visible(True)
    zr1 = [p for p in pts if p["model"] in r1 and inside(p)]
    assert {p["model"] for p in zr1} <= {"r1q7"}, [p["cell"] for p in zr1]
    ins.set_title("Zoom (grey: R1-Qwen-7B)" if zr1 else "Zoom", fontsize=7, pad=2, color=text2)   # 창 안의 회색 점은 모두 R1-Qwen-7B
    _, conn = ax.indicate_inset_zoom(ins, edgecolor="0.55", lw=0.6)
    for c_ in conn:   # 연결선은 R1 이름표를 가로지르므로 빼고, 사각형과 창의 축 범위로 잇는다
        c_.set_visible(False)
    h = [Line2D([], [], color=c, marker="o", ls="", ms=3.5) for c in (colors["q4b"], colors["q4h"], grey)]
    lab = [MODEL_NAME["q4b"], MODEL_NAME["q4h"], "R1 family (named)"]
    h += [Line2D([], [], color=text2, marker=mk, ls="", ms=3.5) for mk in markers.values()]
    lab += list(markers)
    h.append(Line2D([], [], color=text2, marker="x", ls="", ms=3.5))
    lab.append("Mixtures, round-to-nearest,\nKL-weighted")
    # 두 열(열 우선): 모델 세 개와 혼합 | 보정 네 개
    hh, ll = [h[i] for i in (0, 1, 2, 7)] + [h[i] for i in (3, 4, 5, 6)], [lab[i] for i in (0, 1, 2, 7)] + [lab[i] for i in (3, 4, 5, 6)]
    fig.legend(hh, ll, fontsize=7, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.3, columnspacing=1.2, labelspacing=0.35, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, rect=(0, 0.20, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "rs_acc_len.pdf")
    plt.close(fig)


def _report(pts, pairs):
    REP.mkdir(parents=True, exist_ok=True)
    L = ["# 정확도 변화 대 길이 변화 (MATH-500 샘플링, 사후 기술)", "",
         f"설정 {len(pts)}개 (Deviation 4·5 셀 제외{'' if not UNMASK else ' 안 함'}). 길이 = exp(L) − 1, 각 설정 자기 P*.", "",
         "| 설정 | Δacc (점) | 길이 (%) [95%] |", "|---|---|---|"]
    for p in sorted(pts, key=lambda p: (p["model"], p["dacc"])):
        L.append(f"| {p['cell']} | {p['dacc']:+.1f} | {pct(p['L']):+.1f} [{pct(p['lo']):+.1f}, {pct(p['hi']):+.1f}] |")
    L += ["", "## 같은 모델에서 정확도 변화가 2점 이내인데 길이가 다른 쌍",
          "길이 차이 = L(a) − L(b), 세 셀(BF16, a, b) 공통 P*, 문제 부트스트랩 B = 10,000, 시드 0, 95% 구간이 0 을 벗어나는 쌍.", ""]
    if not pairs:
        L.append("없음.")
    else:
        L += ["| a | b | Δacc a / b | n | exp(차이) − 1 [95%] |", "|---|---|---|---|---|"]
        for q in pairs:
            L.append(f"| {q['a']} | {q['b']} | {q['dacc_a']:+.1f} / {q['dacc_b']:+.1f} | {q['n']} | "
                     f"{pct(q['diff']):+.1f}% [{pct(q['lo']):+.1f}, {pct(q['hi']):+.1f}] |")
    (REP / "rs_acc_len.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 답 단위 위험: 사후 추가 행 (2026-12-29, 맹검 해제 후)
# 사전 등록 5절의 후보 규칙은 "samp × math500 셀이 있는 모든 양자화 구성"인데, acl_risk 는 후보를 tier_cells("all")
# (조건부 등급 제외)에서 골라 2차 연구(P5, Deviation 3)의 다섯 설정이 Table 19 에 빠져 있었다. 같은 규칙(손실 정의, 정확
# 이항 p, 모델 안 Holm δ=0.10, 사후 행을 모델 가족에 넣어서)으로 계산해 표 끝에 사후 행(†)으로 붙인다. 기존 행의 판정은
# 바뀌지 않아야 한다(assert). calibration draw 1–4 는 같은 설정의 반복이라 후보가 아니다(decision_log 2026-12-18);
# 그중 25% 초과(q4b W3-wiki draw 1–4)는 같은 규칙의 판정과 정확도 손실만 매크로로 낸다.
# Deviation 4/5/6 셀(is_dev4, is_late_cell)은 읽지 않는다.
RISK_PH = ["r1q7__w3__wiki__samp__math500", "q4b__w3__mix25__samp__math500", "q4b__w3__mix50__samp__math500",
           "q4b__w3__mix75__samp__math500", "q4b__w3__rtn__samp__math500"]
RISK_PH_OTHERS = ["q4b__w3__wiki_s1__samp__math500", "q4b__w3__wiki_s2__samp__math500",
                  "q4b__w3__wiki_s3__samp__math500", "q4b__w3__wiki_s4__samp__math500"]


def _risk_loss(model, ids):
    import acl_report as AR
    import acl_risk as RK
    from calibinfl.acl.cells import parse as cparse

    for cid in ids:
        assert not M.is_late_cell(cid) and not M.is_dev4("__".join(cid.split("__")[:3]), "math500"), cid
    ref = cparse(f"{model}__bf16__none__samp__math500")
    loaded = AR.load_cells(None, [ref] + [cparse(i) for i in ids])
    rd = AR._get(loaded, ref, False)
    data = [AR._get(loaded, cparse(i), False) for i in ids]
    assert rd is not None and all(d is not None for d in data), "미완료 셀"
    probs = sorted(set(rd).intersection(*[set(d) for d in data]))
    ref_ok = np.array([RK._mean_ok(rd[p]) >= 1 for p in probs])
    cand_ok = np.array([[RK._mean_ok(d[p]) >= 1 for p in probs] for d in data])
    return len(probs), (ref_ok[None, :] & ~cand_ok).sum(1).tolist()


def _infl_dacc(cid):
    m_ = cid.split("__")[0]
    q, b = M._cell_data(cid), M._cell_data(f"{m_}__bf16__none__samp__math500")
    acc = lambda d: float(np.mean([s["correct"] for v in d.values() for s in v]))  # noqa: E731
    return math.exp(S.length_L(q, b, b=2000)["L"]) - 1, 100 * (acc(q) - acc(b))


def risk_posthoc():
    import acl_risk as RK
    from calibinfl.acl.cells import config_label

    # 1) 모델별 기존 후보(acl_risk 와 같은 거름) + 그 모델의 사후 행
    fam, ph_models = {}, []
    for model in RK.MODELS:
        ids = [c.id for c in RK.tier_cells("all") if c.model == model and c.bench == "math500" and c.decoding == "samp"
               and not c.is_bf16 and not c.quant().get("seed")]
        ids = [i for i in ids if (ROOT / "results" / "acl" / model / f"{i}.jsonl").exists()]
        fam[model] = (ids, [i for i in RISK_PH if i.split("__")[0] == model])
    gate_pass, gate_fail, rows, ph = [], [], [], {}
    store = {}
    for model, (old, new) in fam.items():
        ids = old + new
        n, V = _risk_loss(model, ids)
        dec = {}
        for a in RK.ALPHAS:
            p, ok = RK.certify(V, n, a)
            if new:  # 사후 행을 넣어도 기존 행의 Holm 판정은 같아야 한다
                _, ok_old = RK.certify(V[:len(old)], n, a)
                assert ok_old.tolist() == ok.tolist()[:len(old)], (model, a)
            dec[a] = (p, ok.tolist())
        store[model] = (ids, n, V, dec, set(new))
        for i, cid in enumerate(ids):
            infl, da = _infl_dacc(cid)
            (gate_pass if dec[0.10][1][i] else gate_fail).append((cid, infl))
            if cid in new:
                ph[cid] = {"V": V[i], "n": n, "p10": dec[0.10][0][i], "pass10": dec[0.10][1][i],
                           "pass05": dec[0.05][1][i], "infl": infl, "dacc": da}
    # Revision 0.9: 모델별 묶음, 사후 행 †, p 는 셋째 자리(또는 <0.001), 이름은 본문과 같게. 값은 위와 같은 certify 결과.
    mname = {"q4b": r"\qwen", "r1q7": r"\rone", "q4h": r"\qwenh", "r1q1": r"\ronesmall", "q3r1": r"\roneeight"}

    def cname(cid):
        mm, prec, cal = cid.split("__")[:3]
        if cal == "rtn":
            return "Round to nearest three bits"
        if cal == "cl":
            return "KL-weighted GPTQ three bits, self traces"
        return f"{Q_NAME[prec]}, {C_NAME[cal]}"
    t = [r"% generated by analysis/acl_restructure.py (acl_risk.certify; post hoc rows dagger); do not edit",
         r"\begin{tabular}{@{}lrrrrlrl@{}}", r"\toprule",
         r"\textbf{Calibration} & \textbf{Losses} & \textbf{Risk} & \textbf{CP upper} & \textbf{$p_{0.05}$} & \textbf{Holm} & "
         r"\textbf{$p_{0.10}$} & \textbf{Holm} \\", r" & & \textbf{(\%)} & \textbf{(\%)} & & & & \\"]
    for model, (ids, n, V, dec, new) in store.items():
        t += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{mname.get(model, model)}}}}} \\"]
        for i, cid in enumerate(ids):
            lab = cname(cid) + (r"\smash{$^{\dagger}$}" if cid in new else "")
            t.append(" & ".join([lab, str(V[i]), f"{100 * V[i] / n:.1f}", f"{100 * RK.cp_upper(V[i], n):.1f}"]
                                + [x for a in RK.ALPHAS for x in (_p3(dec[a][0][i]), "pass" if dec[a][1][i] else "fail")])
                     + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_risk_math500.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    # 2) 표 밖의 25% 초과 설정(draw 1–4): 같은 규칙(설정 하나씩, Holm m=1 이라 p ≤ δ)으로 판정과 정확도 손실
    oth = []
    for cid in RISK_PH_OTHERS:
        nn, VV = _risk_loss(cid.split("__")[0], [cid])
        p, ok = RK.certify(VV, nn, 0.10)
        infl, da = _infl_dacc(cid)
        oth.append({"cell": cid, "V": VV[0], "n": nn, "p10": p[0], "pass": bool(ok[0]), "infl": infl, "dacc": da})
    big = [(c, x) for c, x in gate_pass + gate_fail if x > R.INFL_BIG]
    fail_ids = {c for c, _ in gate_fail}
    big_pass = [c for c, _ in big if c not in fail_ids]
    return {"ph": ph, "gate_n": len(gate_pass), "gate_ph_n": sum(1 for c, _ in gate_pass if c in ph),
            "gate_lmin": min(x for _, x in gate_pass), "gate_lmax": max(x for _, x in gate_pass),
            "gate_lmax_cell": max(gate_pass, key=lambda t: t[1])[0], "big_n": len(big),
            "big_fail": sum(1 for c, _ in big if c in fail_ids), "big_pass": big_pass, "others": oth}


# ---------------------------------------------------------------- Revision 0.91 (2026-12-30): 검토 지시서 §2–§4 의 새 값
# 모두 기존 함수(D4.delta·D4.positions·D4.mean_contrast·acl_reanalysis·acl_mech.decompose·S.length_L)로 다시 계산한다.

def _two_stage_2x2(bf, groups, b=10_000, seed=0):
    """2×2(형식·내용·상호작용)의 2단계 구간: 문제를 한 번 뽑고, 설정마다 그 draw 들을 복원 추출(본문 표 2 와 같은 방식)."""
    names = list(groups)
    flat = [bf] + [d for nm in names for d in groups[nm]]
    probs, T = S.t_table(*flat)
    rows, k = {}, 1
    for nm in names:
        rows[nm] = list(range(k, k + len(groups[nm])))
        k += len(groups[nm])
    rng = np.random.default_rng(seed)
    n = T.shape[1]
    out = {"format": np.empty(b), "content": np.empty(b), "interaction": np.empty(b)}
    for r in range(b):
        pi = rng.integers(0, n, n)
        base = T[0][pi].mean()
        L = {}
        for nm in names:
            rr = rows[nm]
            di = rng.integers(0, len(rr), len(rr))
            L[nm] = float(np.mean([math.log(T[rr[i]][pi].mean() / base) for i in di]))
        out["format"][r] = ((L["wikithink"] - L["wiki"]) + (L["r1trace"] - L["human"])) / 2
        out["content"][r] = ((L["human"] - L["wiki"]) + (L["r1trace"] - L["wikithink"])) / 2
        out["interaction"][r] = (L["r1trace"] - L["human"]) - (L["wikithink"] - L["wiki"])
    return len(probs), {k_: S.ci(v) for k_, v in out.items()}


def write_r091():
    d = {}
    put = d.__setitem__
    pc = lambda L: m(pct(L), "+.1f") + r"\%"  # noqa: E731
    cip = lambda lo, hi: f"[{m(pct(lo), '+.1f')}, {m(pct(hi), '+.1f')}" + r"\%]"  # noqa: E731
    # §2.1 draw margin: δ = 1.96 σ √(1/n_a + 1/n_b), 등록 σ (D4.SIGMA), AWQ 대 GPTQ 는 acl_dev5.DELTA_Q
    put("mg-sigma", f"{D4.SIGMA:.3f}")
    for (na, nb), tag in (((2, 5), "25"), ((2, 2), "22"), ((1, 1), "11")):
        dl = D4.delta(na, nb)
        put(f"mg-{tag}-inc", f"{100 * (math.exp(dl) - 1):.1f}" + r"\%")
        put(f"mg-{tag}-dec", f"{100 * (1 - math.exp(-dl)):.1f}" + r"\%")
    put("mg-awq-inc", f"{100 * (math.exp(D5.DELTA_Q) - 1):.1f}" + r"\%")
    put("mg-awq-dec", f"{100 * (1 - math.exp(-D5.DELTA_Q)):.1f}" + r"\%")
    # §2.2 형식 × 내용 2×2 (사전 등록 9.4, 기술) 와 사후 비교
    bf = bf16("q4b", "samp", "math500")
    selfs, wikis = draws("q4b", "w3", "self", "samp", "math500"), draws("q4b", "w3", "wiki", "samp", "math500")
    arms, _ = e1_arms()
    if bf is not None and all(arms.values()) and all(x is not None for x in selfs + wikis):
        pos = D4.positions(bf, {"self": selfs, "wiki": wikis}, arms)
        n2, ts = _two_stage_2x2(bf, {"self": selfs, "wiki": wikis, **{a: arms[a] for a in D4.ARMS}})
        assert n2 == pos["n"], (n2, pos["n"])
        put("x22-n", str(pos["n"]))
        for k_, tag in (("format", "F"), ("content", "C"), ("interaction", "I")):
            e = pos["2x2"][k_]
            put(f"x22-{tag}-pct", pc(e["est"]))
            put(f"x22-{tag}-ci", cip(*ts[k_]))          # 2단계
            put(f"x22-{tag}-cip", cip(e["lo"], e["hi"]))  # 문제만
        for k_, (pos_, neg) in {"hs": (arms["human"], selfs), "hr": (arms["human"], arms["r1trace"])}.items():
            r = D4.mean_contrast(bf, pos_, neg)
            put(f"ph-{k_}-pct", pc(r["est"]))
            put(f"ph-{k_}-n", str(r["n"]))
        for j in (0, 1):
            put(f"ph-hr-d{j}", pc(D4.mean_contrast(bf, [arms["human"][j]], [arms["r1trace"][j]])["est"]))
        # 옮긴 문장(부록 E): 0 = self, 1 = WikiText 위치
        put("pi-n-x", str(pos["n"]))
    # §4 부록 E 디코딩 문단: 로그 → %
    ad, hard = R.aime_decoding(), R.math_hard_decoding()
    if hard and hard.get("est") is not None:
        put("dec-hard-pct", pc(hard["est"]))
        put("dec-hard-ci", cip(hard["lo"], hard["hi"]))
    if ad:
        a25, aall = ad["aime25"], ad["aime"]
        put("dec-aimeL-pct", pc(aall["D_L"]["est"]))
        put("dec-aimeL-ci", cip(aall["D_L"]["lo"], aall["D_L"]["hi"]))
        put("dec-aimeall-pct", pc(aall["D_ctir"]["est"]))
        put("dec-aimeall-ci", cip(aall["D_ctir"]["lo"], aall["D_ctir"]["hi"]))
        put("dec-aime25-pct", pc(a25["D_ctir"]["est"]))
        put("dec-aime25-ci", cip(a25["D_ctir"]["lo"], a25["D_ctir"]["hi"]))
    # §4 R1-Qwen-7B: greedy 반복 실행과 self traces 의 greedy 효과 (MATH-500, draw 0)
    g, g2 = cell("r1q7__bf16__none__greedy__math500"), cell("r1q7__bf16__none__greedy2__math500")
    gs = cell("r1q7__w3__self__greedy__math500")
    if g and g2 and gs:
        put("r1q7-greedy-rep", pc(S.length_L(g2, g)["L"]))
        put("r1q7-greedy-self", pc(S.length_L(gs, g)["L"]))
    # §2.4 분절: GSM8K·GPQA-Diamond, full precision 대비 (acl_mech.decompose, 두 모델이 모두 푼 문제)
    t = [_head("segments, GSM8K and GPQA-Diamond"), r"\begin{tabular}{@{}lllrll@{}}", r"\toprule",
         r"\textbf{Benchmark} & \textbf{Decoding} & \textbf{Calibration} & \textbf{$n$} & \textbf{Segments (\%)} & "
         r"\textbf{Segment length (\%)} \\", r"\midrule"]
    for bi, (bench, bn) in enumerate((("gsm8k", "GSM8K"), ("gpqa", "GPQA-Diamond"))):
        if bi:
            t.append(r"\midrule")
        first = True
        for dec, dn in (("samp", "sampling"), ("greedy", "greedy")):
            base = M.load_textstats(f"q4b__bf16__none__{dec}__{bench}")
            for cal, cn in (("self", "Self traces"), ("wiki", "WikiText")):
                cid = f"q4b__w3__{cal}__{dec}__{bench}"
                dd = M.decompose(M.load_textstats(cid), base) if base else None
                if dd is None:
                    t.append(" & ".join([bn if first else "", dn, cn, TBD, TBD, TBD]) + r" \\")
                else:
                    sg, sl = dd["L_seg"], dd["L_seglen"]
                    t.append(" & ".join([bn if first else "", dn if cal == "self" else "", cn, str(dd["n"]),
                                         f"{m(pct(sg[0]), '+.1f')} [{m(pct(sg[1]), '+.1f')}, {m(pct(sg[2]), '+.1f')}]",
                                         f"{m(pct(sl[0]), '+.1f')} [{m(pct(sl[1]), '+.1f')}, {m(pct(sl[2]), '+.1f')}]"])
                             + r" \\")
                first = False
    t += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rs_seg_bench.tex").write_text(_thou("\n".join(t) + "\n"), encoding="utf-8")
    # §2.3 (선택 문장, 저자 결정 대기): 참고 풀이 draw 0 의 손실과 길이. 손실 = full precision 정답·양자화 오답 (acl_risk 정의)
    import acl_risk as RK
    rd, hd = M._cell_data("q4b__bf16__none__samp__math500"), M._cell_data("q4b__w3__human__samp__math500")
    if rd and hd:
        probs = sorted(set(rd) & set(hd))
        V = sum(1 for p_ in probs if RK._mean_ok(rd[p_]) >= 1 and not RK._mean_ok(hd[p_]) >= 1)
        put("risk-human-V", str(V))
        put("risk-human-n", str(len(probs)))
        put("risk-human-risk", f"{100 * V / len(probs):.1f}" + r"\%")
        put("risk-human-len", pc(S.length_L(hd, rd)["L"]))
    # §2.5 보정 데이터 네 개의 스트림 (results/acl/calib/q4b_<source>[_s1].json manifest 그대로)
    for src in ("r1trace", "human", "wikithink", "selfchat"):
        for j, suf in ((0, ""), (1, "_s1")):
            mf = ROOT / "results" / "acl" / "calib" / f"q4b_{src}{suf}.json"
            if mf.exists():
                man = json.loads(mf.read_text(encoding="utf-8"))
                put(f"cs4-{src}-d{j}-items", f"{man['n_items']:,}".replace(",", "{,}"))
                put(f"cs4-{src}-d{j}-tok", f"{man['stream_tokens']:,}".replace(",", "{,}"))
    # 참고값(문장에 쓰지 않음): 뒤의 MATH-500 샘플링 실행을 더한 정확도·길이 순위 상관
    pts = []
    for f in sorted((ROOT / "results" / "acl").glob("*/*__samp__math500.jsonl")):
        cid = f.stem
        mm, prec = cid.split("__")[:2]
        if prec == "bf16" or mm == "r1l8" or masked(cid) and not UNMASK:
            continue
        q, b0 = cell(cid), cell(f"{mm}__bf16__none__samp__math500")
        if not q or not b0:
            continue
        acc = lambda x: float(np.mean([s_["correct"] for v in x.values() for s_ in v]))  # noqa: E731
        r = S.length_L(q, b0, b=2000)
        if r["L"] is not None:
            pts.append((cid, acc(q) - acc(b0), r["L"]))
    rho_all = M.spearman([p_[1] for p_ in pts], [p_[2] for p_ in pts]) if len(pts) >= 4 else None
    lines = [r"% generated by analysis/acl_restructure.py (Revision 0.91 values); do not edit"]
    for k_, v in sorted(d.items()):
        lines.append(f"\\expandafter\\def\\csname rsv@{k_}\\endcsname{{\\ensuremath{{{v}}}}}" if "$" not in v
                     else f"\\expandafter\\def\\csname rsv@{k_}\\endcsname{{{v}}}")
    (TAB / "rs_macros091.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[restructure] Rev 0.91 macros {len(d)}; rank correlation over {len(pts)} MATH-500 sampling runs: "
          f"{rho_all if rho_all is None else round(rho_all, 3)}")
    return d, pts, rho_all


# ---------------------------------------------------------------- Revision 1.0: 검토 지시서(0.91 → 1.0)의 값 (rs_macros10.tex)
# 모두 기존 함수(acl_reanalysis.draw_analysis·_run_metrics(표 13–15)·acl_mech.decompose·acl_dev7 보고서)로 계산한다.
NUM_WORD = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def _infl_runs():
    """표 13–15 의 판정이 inflation 인 실행(MATH-500, GSM8K, R1-Qwen-7B AIME; R1-Qwen3-8B 와 가린 셀은 뺀다)과
    그 분절 분해(같은 디코딩의 full precision 대비, 두 모델이 모두 푼 문제)."""
    import acl_dev1 as D1
    from calibinfl.acl.cells import parse
    q4b_math, models_math, other = _runs_spec()
    blocks = q4b_math + models_math + [b for b in other if b[0] in (r"\qwen, GSM8K", r"\rone, AIME 2024+2025")]
    out = []
    for _, subs in blocks:
        for _, rows in subs:
            for _, cid in rows:
                mm, prec = cid.split("__")[:2]
                if mm == "q3r1" or prec == "bf16":
                    continue
                mt = _run_metrics(cid)
                if mt in (None, "masked"):
                    continue
                n = mt["L"].get("n")
                if n is None or n < MIN_N or S.VERDICT_EN[mt["verdict"]] != "inflation":
                    continue
                ref = D1.reference(parse(cid)).id
                out.append({"cell": cid, "n": n, "dec": M.decompose(M.load_textstats(cid), M.load_textstats(ref))})
    return out


def write_r10(rt, sc, dv):
    d = {}
    put = d.__setitem__
    # 1.3 / 2.9: self draw 다섯 개의 L 표준편차(ddof=1) / draw 0 의 문제 붓스트랩 표준오차 (반올림 전 값의 비)
    da = R.draw_analysis()
    put("sd-ratio", f"{da['sd_self'] / da['se_self']:.1f}")
    print(f"[r10] sd_self {da['sd_self']:.4f} / se_self {da['se_self']:.4f} = {da['sd_self'] / da['se_self']:.3f} (n={da['n']})")
    # 1.3 / 2.11: inflation 실행의 분절 — 모두 더 많고 짧은 분절인지, 그중 점추정으로만 성립하는 것(구간이 0 을 포함)
    ir = _infl_runs()
    assert all(r["dec"] is not None for r in ir), [r["cell"] for r in ir if r["dec"] is None]
    bad = [r["cell"] for r in ir if not (r["dec"]["L_seg"][0] > 0 and r["dec"]["L_seglen"][0] < 0)]
    assert not bad, bad
    pe = [r for r in ir if not (r["dec"]["L_seg"][1] > 0 and r["dec"]["L_seglen"][2] < 0)]
    put("seg-infl-n", str(len(ir)))
    put("seg-pe-word", NUM_WORD[len(pe)])
    print(f"[r10] inflation runs {len(ir)}; point estimate only {len(pe)}: " +
          ", ".join(f"{r['cell']} (seg {r['dec']['L_seg'][1]:+.3f}..{r['dec']['L_seg'][2]:+.3f}, "
                    f"len {r['dec']['L_seglen'][1]:+.3f}..{r['dec']['L_seglen'][2]:+.3f})" for r in pe))
    # 5.5 본문: WikiText 로 보정한 Qwen3-4B-Thinking (draw 0) 의 분절 수 배율과 분절 길이 감소
    bf = M.load_textstats("q4b__bf16__none__samp__math500")
    w = M.decompose(M.load_textstats("q4b__w3__wiki__samp__math500"), bf)
    put("seg-wiki-x", f"{math.exp(w['L_seg'][0]):.1f}")
    put("seg-wiki-short", f"{100 * (1 - math.exp(w['L_seglen'][0])):.0f}" + r"\%")
    print(f"[r10] q4b wiki draw 0: segments x{math.exp(w['L_seg'][0]):.3f}, segment length {100 * (math.exp(w['L_seglen'][0]) - 1):+.2f}%")
    # GPQA-Diamond: WikiText 는 분절이 적고 길다 (본문 문장 확인만)
    for dec in ("samp", "greedy"):
        g = M.decompose(M.load_textstats(f"q4b__w3__wiki__{dec}__gpqa"), M.load_textstats(f"q4b__bf16__none__{dec}__gpqa"))
        assert g["L_seg"][0] < 0 < g["L_seglen"][0], (dec, g)
    # 그림 4 캡션: 공통 6셀 집합의 문제 수
    put("main6-n", str(rt["conf"]["common6"]["C"]["n"]))
    # 3.4: R1-Qwen-7B draw 0 의 효과(T1)와 한 draw 여유폭이 소수 첫째 자리에서 같다 (확인)
    t1, m11 = 100 * (math.exp(rt["st"]["T1"]["est"]) - 1), 100 * (math.exp(D4.delta(1, 1)) - 1)
    assert f"{t1:.1f}" == f"{m11:.1f}", (t1, m11)
    print(f"[r10] T1 {t1:.3f}% vs one-draw margin {m11:.3f}%")
    # 3.5: acl_dev7 의 띠 |잔차| <= 1.96·σ/√n_a (네 소스 모두 n_a = 2)
    pred = (((dv or {}).get("acl_dev7") or {}).get("b") or {}).get("ols", {}).get("pred") or {}
    bands = {round(v["band"], 12) for v in pred.values()}
    assert len(bands) == 1, bands
    band = bands.pop()
    import acl_dev7 as D7
    assert abs(band - D7.Z * D7.SIGMA / math.sqrt(2)) < 1e-12, band
    put("mg-band", f"{100 * (math.exp(band) - 1):.1f}" + r"\%")
    # 2.14: 그림 9 의 점(설정)으로 계산한 순위 상관이 accLenRho(acl_reanalysis, 24 설정)와 같은지 확인
    rho = M.spearman([p_["dacc"] for p_ in sc["pts"]], [p_["L"] for p_ in sc["pts"]])
    print(f"[r10] Figure 9: {len(sc['pts'])} points, rank correlation {rho:+.4f}")
    lines = [r"% generated by analysis/acl_restructure.py (Revision 1.0 values); do not edit"]
    for k_, v in sorted(d.items()):   # 낱말(two 등)은 수식 모드로 감싸지 않는다
        lines.append(f"\\expandafter\\def\\csname rsv@{k_}\\endcsname{{\\ensuremath{{{v}}}}}" if "$" not in v and not v.isalpha()
                     else f"\\expandafter\\def\\csname rsv@{k_}\\endcsname{{{v}}}")
    (TAB / "rs_macros10.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[r10] Rev 1.0 macros {len(d)}")
    return d, ir, pe, rho


# ---------------------------------------------------------------- main

def main():
    t1 = table1()
    pa = panel_a()
    t2 = table2()
    o = prior_ours()
    sc = scatter()
    bl1 = t1_blocks()
    write_t1(bl1)
    write_t1_detail(bl1)
    write_confirm()
    rt_ = registered_tests()
    write_tests(rt_)
    write_text_macros(rt_)
    write_runs()
    write_cells_table()
    write_level()
    plot_e1()
    e1 = t2_e1()
    write_t2(e1)
    write_t3(t3_blocks())
    write_t3_detail()
    write_t4(t4_blocks())
    dr = plot_draws(bl1[("samp", "math500")])
    at = aime_trunc()
    write_table3(o)                      # 선행 보고 대조표(부록)
    cs, bk, sv = common_sets(), solved_by_k(), serving()
    write_byk(bk)
    write_serving(sv)
    rp = risk_posthoc()
    dv, gc = dev_reports(), gpqa_chance()
    d = macros(t1, pa, t2, o, sc, cs, bk, sv, h2(), at=at, drw=dr, rp=rp, dv=dv, gc=gc, e1g=e1["gsm8k"])
    for c_, v in rp["ph"].items():
        print(f"[restructure] risk post hoc {c_}: V={v['V']}/{v['n']} p10={v['p10']:.4f} pass10={v['pass10']} "
              f"pass05={v['pass05']} len {100*v['infl']:+.1f}% dacc {v['dacc']:+.1f}")
    print(f"[restructure] gate {rp['gate_n']} pass ({rp['gate_ph_n']} post hoc), {100*rp['gate_lmin']:+.1f}%..{100*rp['gate_lmax']:+.1f}% "
          f"({rp['gate_lmax_cell']}), big {rp['big_n']} fail {rp['big_fail']} pass {rp['big_pass']}")
    for o_ in rp["others"]:
        print(f"  outside table: {o_['cell']} V={o_['V']}/{o_['n']} p10={o_['p10']:.3g} pass={o_['pass']} "
              f"len {100*o_['infl']:+.1f}% dacc {o_['dacc']:+.1f}")
    write_r091()
    write_r10(rt_, sc, dv)
    print(f"[restructure] {'UNMASKED' if UNMASK else 'Deviation 4/5/6 masked'}: macros {len(d)}, scatter {sc['n']} 설정, "
          f"쌍 {len(sc['pairs'])}, 그림 draw {'있음' if dr else '없음'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
