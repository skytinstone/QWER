"""Deviation 7 (2026-12-29, E1 길이 값을 열기 전 고정). 정의: docs/preregistration_acl.md 12절.

    python analysis/acl_dev7.py                      → results/reports/acl_dev7.md, results/reports/acl_dev7.json
    ACL_DEV7_UNMASK=1 python analysis/acl_dev7.py    # E1 길이 값을 여는 시각 뒤에만: (b) 도 계산

R 은 results/acl/rres/<prefix>.json (calibinfl/acl/hessres.py). draw 평균은 log R 의 평균(R̄ = exp(그 평균)).
(a) 사후 확인 (기술, 주장 아님):
    (a1) WikiText draw 0–4 의 R 이 모두 self draw 0–4 의 R 보다 크다.
    (a2) R(RTN) 이 주 22개(W3 GPTQ·RTN: RTN, self·wiki draw 0–4, mix 3개, E1 draw 0·1) 중 가장 크다.
    (a3) mix 마다 ρ_mix = (log R_mix − m_self)/(m_wiki − m_self) (m = draw 0–4 의 log R 평균)를 보고하고,
         판정은 셋 모두 < 1/3. 부등식(12.3)은 mix75(f = 0.25, 4배)에서 가장 느슨하다.
    함께: 주 설정 14개(RTN, self·wiki draw 0–4, mix 3개)의 R 과 L(각자 P*, BF16 samp 대비) 순위 상관,
          R 과 probe v1 KL(results/acl/probe) 순위 상관.
(c) self·wiki 각각 draw 0–4 안에서 log R 과 L(각자 P*) 의 Spearman (n = 5, 검정 없음).
(b) 사전 예측 (단일 검정, α = 0.05, 기존 Holm 묶음과 별개; E1 길이를 열어야 하므로 ACL_DEV7_UNMASK=1 일 때만):
    arm 값 L̄_a = acl_dev4 의 E1 공통 P*(BF16, self·wiki draw 0–4, 네 arm 의 draw) 에서 arm draw 들의 L 평균,
    draw 규칙은 acl_dev4.arm_draws('auto') 그대로. R̄_a = 같은 draw 들의 log R 평균.
    주 검정: 네 arm 의 Spearman ρ(R̄_a, L̄_a), 한쪽(양) 정확 순열 p(24개 순열 전체). 주장 = ρ = 1 (p = 1/24).
    보조 1: |L̄_a − L̄_b| > δ_ab = 1.96·0.0778·√(1/n_a + 1/n_b) 인 쌍만 R 순서와 일치하는지 센다.
    보조 2: self·WikiText draw 0–4 의 (R, L) 열 점(L 은 같은 E1 공통 P*)에 L = α + β·R 을 OLS 로 맞추고, arm 마다
            L̂_a = α + β·R̄_a, 잔차, |잔차| ≤ 1.96·0.0778/√n_a 인 arm 수.
해석(12.5 표)은 결과와 관계없이 모두 적는다.
"""
import itertools
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]

from calibinfl.acl import stats as S  # noqa: E402
from calibinfl.acl.hessres import E1, MAIN_PREFIXES, REF_DRAWS, out_path  # noqa: E402

import acl_mech as M  # noqa: E402

SIGMA = 0.0778   # acl_dev4.SIGMA 와 같은 사전 고정값
Z = 1.96
MIX = ("mix25", "mix50", "mix75")
MIX_F = {"mix25": 0.75, "mix50": 0.5, "mix75": 0.25}   # self 창 비율 f
SELF = tuple(f"q4b__w3__self{d}" for d in REF_DRAWS)
WIKI = tuple(f"q4b__w3__wiki{d}" for d in REF_DRAWS)
RTN = "q4b__w3__rtn"
MAIN14 = (RTN,) + SELF + WIKI + tuple(f"q4b__w3__{m}" for m in MIX)
OUT_MD = ROOT / "results" / "reports" / "acl_dev7.md"
OUT_JSON = ROOT / "results" / "reports" / "acl_dev7.json"


# ---------------------------------------------------------------- 공통

def load_r(prefixes, reader=None):
    """{prefix: log R} (결과 파일이 있는 것만)."""
    out = {}
    for p in prefixes:
        if reader is not None:
            v = reader(p)
        else:
            f = out_path(p)
            v = json.loads(f.read_text())["log_R"] if f.exists() else None
        if v is not None:
            out[p] = float(v)
    return out


def exact_spearman_p(x, y):
    """Spearman ρ(x, y) 와 한쪽(양) 정확 순열 p = #{순열 π: ρ(x, y∘π) ≥ ρ_obs} / n!."""
    x, y = list(x), list(y)
    rho = M.spearman(np.array(x, float), np.array(y, float))
    perms = list(itertools.permutations(y))
    ge = sum(1 for q in perms if M.spearman(np.array(x, float), np.array(q, float)) >= rho - 1e-12)
    return rho, ge / len(perms)


def pair_agreement(rbar, lbar, ndraw, sigma=SIGMA):
    """잡음(δ_ab)을 넘는 쌍만 R 순서와 L 순서가 일치하는지. 입력은 {arm: 값}."""
    pairs = []
    for a, b in itertools.combinations(sorted(lbar), 2):
        d = Z * sigma * math.sqrt(1 / ndraw[a] + 1 / ndraw[b])
        dl = lbar[a] - lbar[b]
        if abs(dl) > d:
            pairs.append({"pair": [a, b], "dL": dl, "delta": d, "dlogR": rbar[a] - rbar[b],
                          "agree": (rbar[a] - rbar[b]) * dl > 0})
    return {"n_beyond": len(pairs), "n_agree": sum(p["agree"] for p in pairs), "pairs": pairs}


def ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    beta = float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())
    return float(y.mean() - beta * x.mean()), beta


# ---------------------------------------------------------------- (a)

def part_a(lr):
    """lr = {prefix: log R}. (a1)·(a2)·(a3). 필요한 값이 없으면 그 항목은 None 과 이유."""
    out = {}
    s = [lr.get(p) for p in SELF]
    w = [lr.get(p) for p in WIKI]
    ok = all(v is not None for v in s + w)
    out["a1"] = {"holds": (min(w) > max(s)) if ok else None, "self": s, "wiki": w,
                 "why": None if ok else "self·wiki draw 0–4 의 R 이 다 있지 않음"}
    have = [p for p in MAIN_PREFIXES if p in lr]
    missing = [p for p in MAIN_PREFIXES if p not in lr]
    if RTN in lr and not missing:
        out["a2"] = {"holds": all(lr[RTN] > lr[p] for p in MAIN_PREFIXES if p != RTN), "n": len(have),
                     "max_other": max(lr[p] for p in MAIN_PREFIXES if p != RTN), "rtn": lr[RTN], "why": None}
    else:
        out["a2"] = {"holds": None, "n": len(have), "missing": missing, "why": "주 22개의 R 이 다 있지 않음"}
    a3 = {"rho": {}, "f": MIX_F, "holds": None, "why": None}
    if ok:
        ms, mw = float(np.mean(s)), float(np.mean(w))
        for m in MIX:
            p = f"q4b__w3__{m}"
            a3["rho"][m] = (lr[p] - ms) / (mw - ms) if p in lr and mw != ms else None
        vals = list(a3["rho"].values())
        a3["holds"] = all(v < 1 / 3 for v in vals) if all(v is not None for v in vals) else None
        if a3["holds"] is None:
            a3["why"] = "mix 의 R 이 다 있지 않음"
    else:
        a3["why"] = out["a1"]["why"]
    out["a3"] = a3
    return out


def lengths_own(prefixes, loader=None):
    """{prefix: L} — MATH-500 samp, 각자 P*(BF16 samp 와 그 셀이 함께 맞힌 문제), 점추정만(이미 보고된 정의)."""
    load = loader or M._cell_data
    bf = load("q4b__bf16__none__samp__math500")
    out = {}
    if not bf:
        return out
    for p in prefixes:
        d = load(f"{p}__samp__math500")
        if not d:
            continue
        probs, T = S.t_table(bf, d)
        if len(probs) >= S.MIN_PROBLEMS:
            out[p] = float(S._L(T[1], T[0]))
    return out


def probe_kl(prefixes):
    out = {}
    for p in prefixes:
        f = ROOT / "results" / "acl" / "probe" / f"{p}.json"
        if f.exists():
            kl = json.loads(f.read_text()).get("agg", {}).get("kl")
            if kl is not None:
                out[p] = float(kl)
    return out


def rank_corr(a, b):
    keys = [k for k in a if k in b]
    if len(keys) < 3:
        return {"rho": None, "n": len(keys)}
    return {"rho": M.spearman(np.array([a[k] for k in keys]), np.array([b[k] for k in keys])), "n": len(keys)}


def part_c(lr, L):
    out = {}
    for name, grp in (("self", SELF), ("wiki", WIKI)):
        keys = [p for p in grp if p in lr and p in L]
        out[name] = {"rho": M.spearman(np.array([lr[k] for k in keys]), np.array([L[k] for k in keys]))
                     if len(keys) == 5 else None, "n": len(keys)}
    return out


# ---------------------------------------------------------------- (b)

def part_b(lr, loader=None, draws="auto"):
    """E1 네 arm. E1 셀(가림 대상)을 읽으므로 ACL_DEV7_UNMASK=1 에서만 부른다."""
    import acl_dev4 as D4

    bf = D4.load(D4.cid(None), loader)
    refs = {"self": [D4.load(D4.cid("self" + d), loader) for d in REF_DRAWS],
            "wiki": [D4.load(D4.cid("wiki" + d), loader) for d in REF_DRAWS]}
    arms, used = D4.arm_draws(draws, loader)
    groups = [refs["self"], refs["wiki"]] + [arms[a] for a in E1]
    if bf is None or not all(all(g) for g in groups):
        return {"computed": False, "why": "E1 공통 P* 에 필요한 셀이 다 끝나지 않음"}
    flat = [bf] + [d for g in groups for d in g]
    probs, T = S.t_table(*flat)
    k = 1
    Ld = {}
    for nm, g in zip(["self", "wiki"] + list(E1), groups):
        Ld[nm] = [float(S._L(T[k + j], T[0])) for j in range(len(g))]
        k += len(g)
    sfx = ["", "_s1"] if used == "0,1" else [""]
    arm_pref = {a: [f"q4b__w3__{a}{s}" for s in sfx] for a in E1}
    need = [p for ps in arm_pref.values() for p in ps] + list(SELF + WIKI)
    miss = [p for p in need if p not in lr]
    if miss:
        return {"computed": False, "why": f"R 이 없는 설정 {miss}"}
    lbar = {a: float(np.mean(Ld[a])) for a in E1}
    rbar = {a: float(np.mean([lr[p] for p in arm_pref[a]])) for a in E1}
    ndraw = {a: len(arm_pref[a]) for a in E1}
    rho, p = exact_spearman_p([rbar[a] for a in E1], [lbar[a] for a in E1])
    claim = bool(abs(rho - 1) < 1e-12 and p < 0.05)
    # 보조 2: self·wiki draw 0–4 의 (R, L) 열 점, L 은 같은 E1 공통 P*
    xs = [math.exp(lr[p]) for p in SELF + WIKI]
    ys = Ld["self"] + Ld["wiki"]
    alpha, beta = ols(xs, ys)
    pred = {}
    for a in E1:
        lhat = alpha + beta * math.exp(rbar[a])
        res = lbar[a] - lhat
        pred[a] = {"L_hat": lhat, "resid": res, "band": Z * SIGMA / math.sqrt(ndraw[a]),
                   "within": abs(res) <= Z * SIGMA / math.sqrt(ndraw[a])}
    return {"computed": True, "draws": used, "n_common": len(probs), "L_bar": lbar, "logR_bar": rbar, "n_draws": ndraw,
            "rho": rho, "p": p, "claim": claim, "pairs": pair_agreement(rbar, lbar, ndraw),
            "ols": {"alpha": alpha, "beta": beta, "n_points": len(xs), "pred": pred,
                    "n_within": sum(v["within"] for v in pred.values())},
            "L_ref_draws": {"self": Ld["self"], "wiki": Ld["wiki"]}}


# ---------------------------------------------------------------- 해석 (12.5 표)

def interpret(a, b, c):
    out = []
    a1, a2 = a["a1"]["holds"], a["a2"]["holds"]
    if a2 is False:
        out.append("RTN 이 가장 나쁘다는 기본 점검이 실패했다. 측정 구현을 먼저 점검하고, 점검 결과와 함께 그대로 보고한다.")
    if b is None or not b.get("computed"):
        out.append("(b) 는 아직 계산하지 않았다" + (f": {b['why']}" if b else " (E1 길이 가림)") + ".")
    elif a1 is True and b["claim"]:
        out.append("보류 추론 활성 방향의 오차 R 이 새 보정 소스의 길이 순서까지 맞춘다"
                   "(Qwen3-4B-T, W3 GPTQ, MATH-500 샘플링 범위). 기전 근거로 쓴다.")
    elif a1 is True:
        out.append("R 이 이름표 밖의 정보를 가진다는 근거는 얻지 못했다(arm 4개, 완전 일치만 주장).")
    elif a1 is False and b["claim"]:
        out.append("E1 순서는 맞지만 전제((a1))와 어긋난다. 해석을 보류하고 둘 다 적는다.")
    elif a1 is False:
        out.append("전제가 이 측정에서 맞지 않는다. WikiText 보정이 추론 방향 오차를 더 남긴다는 근거가 없다. "
                   "가설을 받치는 근거로 쓰지 않는다.")
    if a1 is False and (b is None or not b.get("computed")):
        out.append("(a1) 이 성립하지 않는다: 전제가 이 측정에서 맞지 않는다.")
    rs = [c[k]["rho"] for k in ("self", "wiki")]
    if all(r is not None and r <= 0 for r in rs):
        out.append("draw 차이는 R 로 설명되지 않는다(기술).")
    return out


# ---------------------------------------------------------------- 보고

def _f(v, nd=4):
    return "--" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def report(res):
    a, b, c, d = res["a"], res["b"], res["c"], res["describe"]
    L = ["# Deviation 7: 추론 방향 양자화 오차 R (사전등록 12절)", "",
         f"R 결과 파일: {res['n_r']}/22 (주 설정), 기술용 {res['n_extra']}개. draw 평균 = log R 평균.", "",
         "## (a) 사후 확인 (기술)", "",
         f"- (a1) WikiText draw R 이 모두 self draw R 보다 큼: {_f(a['a1']['holds'])}"
         + (f" ({a['a1']['why']})" if a['a1']['why'] else ""),
         f"- (a2) R(RTN) 이 주 22개 중 최대: {_f(a['a2']['holds'])}" + (f" ({a['a2']['why']})" if a['a2']['why'] else ""),
         f"- (a3) ρ_mix (판정: 셋 모두 < 1/3): {_f(a['a3']['holds'])}"
         + "".join(f"; {m} {_f(v, 3)} (f = {MIX_F[m]}, 부등식 배수 {1 / MIX_F[m]:.2f})" for m, v in a["a3"]["rho"].items()),
         "", "| 설정 | log R | L (각자 P*) | probe v1 KL |", "|---|---|---|---|"]
    for p in MAIN14:
        L.append(f"| `{p}` | {_f(res['log_R'].get(p))} | {_f(d['L'].get(p))} | {_f(d['kl'].get(p))} |")
    L += ["", f"- 순위 상관(주 14개): R–L ρ = {_f(d['r_L']['rho'], 3)} (n = {d['r_L']['n']}), "
          f"R–KL ρ = {_f(d['r_kl']['rho'], 3)} (n = {d['r_kl']['n']})", "",
          "## (c) draw 안 (n = 5, 검정 없음)", "",
          f"- self: ρ = {_f(c['self']['rho'], 3)} (n = {c['self']['n']}), wiki: ρ = {_f(c['wiki']['rho'], 3)} "
          f"(n = {c['wiki']['n']})", "", "## (b) E1 네 arm (사전 예측, 단일 검정)", ""]
    if not b or not b.get("computed"):
        L.append(f"- 계산하지 않음: {b['why'] if b else 'E1 길이 가림 (ACL_DEV7_UNMASK=1 에서만)'}")
    else:
        L += [f"- draw {b['draws']}, 공통 P* {b['n_common']}문제",
              f"- ρ = {b['rho']:.3f}, 한쪽 정확 순열 p = {b['p']:.4f} (24개), 주장(ρ = 1): {b['claim']}",
              "", "| arm | L̄ | mean log R | L̂ (OLS) | 잔차 | 띠 안 |", "|---|---|---|---|---|---|"]
        for a_ in E1:
            pr = b["ols"]["pred"][a_]
            L.append(f"| {a_} | {b['L_bar'][a_]:.4f} | {b['logR_bar'][a_]:.4f} | {pr['L_hat']:.4f} | {pr['resid']:.4f} "
                     f"| {pr['within']} |")
        pa = b["pairs"]
        L += ["", f"- 보조 1: δ 를 넘는 쌍 {pa['n_beyond']}개 중 R 순서와 일치 {pa['n_agree']}개"
              + ("" if pa["n_beyond"] else " (길이 차이가 draw 잡음 안이라 순서 비교의 정보가 적다)"),
              f"- 보조 2: OLS L = {b['ols']['alpha']:.4f} + {b['ols']['beta']:.4f}·R (점 {b['ols']['n_points']}개), "
              f"띠 안 arm {b['ols']['n_within']}/4"]
    L += ["", "## 해석 (12.5 표)", ""] + [f"- {s}" for s in res["interpretation"]]
    return "\n".join(L) + "\n"


def run(unmask=None, loader=None, reader=None, write=True):
    from calibinfl.acl.hessres import EXTRA_PREFIXES

    unmask = os.environ.get("ACL_DEV7_UNMASK") == "1" if unmask is None else unmask
    lr = load_r(list(MAIN_PREFIXES), reader)
    extra = load_r(list(EXTRA_PREFIXES), reader)
    Lown = lengths_own(MAIN14, loader)
    kl = probe_kl(MAIN14)
    r14 = {p: lr[p] for p in MAIN14 if p in lr}
    res = {"n_r": len(lr), "n_extra": len(extra), "log_R": lr, "log_R_extra": extra,
           "a": part_a(lr), "c": part_c(lr, Lown),
           "describe": {"L": Lown, "kl": kl, "r_L": rank_corr(r14, Lown), "r_kl": rank_corr(r14, kl)},
           "b": part_b(lr, loader) if unmask else None, "unmask": unmask}
    res["interpretation"] = interpret(res["a"], res["b"], res["c"])
    if write:
        OUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUT_MD.write_text(report(res), encoding="utf-8")
        OUT_JSON.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(report(r))
