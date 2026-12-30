"""Deviation 4 (2026-12-28, 출력 생성 전 고정). 정의: docs/preregistration_acl.md 9절.

    python -m analysis.acl_dev4 [--draws auto|0|01]   → results/reports/acl_dev4.md, results/reports/acl_dev4.json

(B) 벤치마크 확장: gsm8k, gpqa 각각 Qwen3-4B-Thinking 2×2 (BF16, W3-self, W3-wiki × samp, greedy).
    C_b = L(W3-wiki) − L(W3-self) (samp; 셀 bf_s, self_s, wiki_s 의 공통 P*)
    D_b = L(W3-self, greedy) − L(W3-self, samp) (각자 같은 디코딩 BF16 대비; bf_s, bf_g, self_s, self_g 공통 P*)
    (stats.PAIRWISE 와 같은 정의.) 검정 네 개 {C_gsm8k, C_gpqa, D_gsm8k, D_gpqa} 에 Holm(α=0.05).
    주장: C = 기각 + 추정 > 0. D = 기각 (부호를 함께 적는다). I(상호작용)와 CTIR 은 기술.
(E) 보정 성질 (MATH-500 samp, 셀마다 BF16 samp 대비 L; 여러 draw 가 있는 설정은 L 의 draw 평균):
    E_F  형식   = L(wikithink) − L(wiki)
    E_K  내용   = L(human) − L(wiki)
    E_A  작성자 = L(r1trace) − L(self)
    E_S  self 생성(비수학) = L(selfchat) − L(self)
    E_W4 4비트  = L(W4-wiki) − L(W4-self)
    self·wiki 는 draw 0–4, arm 은 draw 0 (P8 규칙: 네 arm 의 draw 1 이 모두 끝났으면 0·1), W4 는 draw 0 하나씩.
    대비마다 그 대비의 셀 전부(BF16 포함)의 공통 P*, 문제 단위 대응 부트스트랩(B=10,000, 시드 0). 다섯 개에 Holm(α=0.05).
    주장 = Holm 기각 + |추정| > δ. δ = 1.96 · SIGMA · sqrt(1/n_a + 1/n_r) 는 draw 간 변동 여유
    (부트스트랩은 문제 표본만 반영하므로). SIGMA 는 출력 전에 고정한 값(9절).
기술: arm 의 위치 π = (L_a − L_self)/(L_wiki − L_self) (E1 셀 전부 공통 P*), 형식 × 내용 2×2, 정확도·CTIR·잘림, 보정 스트림
      정보(results/acl/calib/q4b_<source>.json), 새 설정의 teacher-forced KL(results/acl/probe, 있으면).
셀이 덜 끝났으면 그 셀을 쓰는 검정은 계산하지 않고 이유를 적는다(부분 결과로 대체하지 않는다).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]

from calibinfl.acl import data, stats as S  # noqa: E402
from calibinfl.acl.cells import parse  # noqa: E402

import acl_mech as M  # noqa: E402

B, SEED = 10_000, 0
SIGMA = 0.0778   # 사전 고정 (2026-12-28): self·wiki draw 0–4 의 L(각자 P*) 표준편차 0.0897·0.0636 의 합동값
Z = 1.96
ARMS = ("r1trace", "wikithink", "human", "selfchat")
REF_DRAWS = ("", "_s1", "_s2", "_s3", "_s4")
BENCHES = ("gsm8k", "gpqa")
SIX = ("bf_s", "bf_g", "self_s", "self_g", "wiki_s", "wiki_g")
E_TESTS = ("E_F", "E_K", "E_A", "E_S", "E_W4")
B_TESTS = ("C_gsm8k", "C_gpqa", "D_gsm8k", "D_gpqa")


def cid(calib=None, prec="w3", dec="samp", bench="math500", model="q4b"):
    return f"{model}__bf16__none__{dec}__{bench}" if calib is None else f"{model}__{prec}__{calib}__{dec}__{bench}"


def expected(cell_id):
    c = parse(cell_id)
    _, k = c.sampling()
    from calibinfl.acl.cells import axes

    return sum(data.EXPECTED[b] for b in axes()["benchmarks"][c.bench]) * k


def load(cell_id, loader=None):
    """완료된 셀만 {pid: [samples]}; 없거나 덜 끝났으면 None."""
    d = (loader or M._cell_data)(cell_id)
    if not d or len({(p, s["sample_idx"]) for p, v in d.items() for s in v}) < expected(cell_id):
        return None
    return d


def delta(n_a, n_r, sigma=SIGMA):
    return Z * sigma * math.sqrt(1 / n_a + 1 / n_r)


def mean_contrast(bf, pos, neg, seed=SEED, b=B):
    """mean_d L(pos_d) − mean_d L(neg_d), bf·pos·neg 전부의 공통 P*. pos·neg = draw 별 {pid: samples} 목록."""
    conds = [bf] + list(pos) + list(neg)
    terms = [(1 / len(pos), 1 + i, 0) for i in range(len(pos))]
    terms += [(-1 / len(neg), 1 + len(pos) + j, 0) for j in range(len(neg))]
    return S.contrast(conds, terms, seed=seed, b=b)


def _clean(r):
    return {k: v for k, v in r.items() if k != "boots"}


def holm_claims(tests, rule):
    """tests = {name: dict(est, p, ...)}. 계산된 검정에 Holm, rule(name, t) → 주장 여부."""
    names = [k for k, v in tests.items() if v.get("p") is not None]
    for k, r in zip(names, S.holm([tests[k]["p"] for k in names]) if names else []):
        tests[k]["holm_reject"] = r
        tests[k]["claim"] = bool(r and rule(k, tests[k]))
    return tests


# ---------------------------------------------------------------- (B) 벤치마크

def bench_cells(bench, loader=None):
    ids = {"bf_s": cid(None, dec="samp", bench=bench), "bf_g": cid(None, dec="greedy", bench=bench),
           "self_s": cid("self", bench=bench), "self_g": cid("self", dec="greedy", bench=bench),
           "wiki_s": cid("wiki", bench=bench), "wiki_g": cid("wiki", dec="greedy", bench=bench)}
    return {k: load(v, loader) for k, v in ids.items()}


def bench_tests(six, seed=SEED, b=B):
    out = {}
    for name in ("C", "D"):
        keys, terms = S.PAIRWISE[name]
        if all(six[k] for k in keys):
            out[name] = S.contrast([six[k] for k in keys], terms, seed=seed, b=b)
    if all(six[k] for k in SIX):
        out["I"] = S.contrast([six[k] for k in SIX], S.TERMS6["I"], seed=seed, b=b)
    return out


def b_rule(name, t):
    return t["est"] > 0 if name.startswith("C_") else True


# ---------------------------------------------------------------- (E) 보정 성질

def arm_draws(draws, loader=None):
    """{arm: [draw 0 (, draw 1)]}, 사용한 draw 표기. auto = 네 arm 의 draw 1 이 모두 끝났을 때만 0·1."""
    d0 = {a: load(cid(a), loader) for a in ARMS}
    d1 = {a: load(cid(a + "_s1"), loader) for a in ARMS}
    use1 = draws == "01" or (draws == "auto" and all(d1.values()))
    if draws == "01" and not all(d1.values()):
        raise RuntimeError("--draws 01 인데 draw 1 셀이 다 끝나지 않음")
    return {a: [d0[a]] + ([d1[a]] if use1 else []) for a in ARMS}, ("0,1" if use1 else "0")


def e_tests(bf, refs, arms, w4, seed=SEED, b=B):
    """refs = {'self': [5 draws], 'wiki': [5 draws]}, arms = {arm: [draws]}, w4 = {'wiki': d, 'self': d}."""
    spec = {"E_F": (arms["wikithink"], refs["wiki"]), "E_K": (arms["human"], refs["wiki"]),
            "E_A": (arms["r1trace"], refs["self"]), "E_S": (arms["selfchat"], refs["self"]),
            "E_W4": ([w4["wiki"]], [w4["self"]])}
    out = {}
    for name, (pos, neg) in spec.items():
        if bf is None or not all(pos) or not all(neg):
            continue
        r = mean_contrast(bf, pos, neg, seed=seed, b=b)
        r["delta"] = delta(len(pos), len(neg))
        r["n_draws"] = [len(pos), len(neg)]
        out[name] = r
    return out


def e_rule(name, t):
    return abs(t["est"]) > t["delta"]


def positions(bf, refs, arms, seed=SEED, b=B):
    """E1 셀 전부의 공통 P* 에서 설정별 L(draw 평균)과 π = (L − L_self)/(L_wiki − L_self), 형식 × 내용 2×2."""
    names = ["self", "wiki"] + list(ARMS)
    groups = [refs["self"], refs["wiki"]] + [arms[a] for a in ARMS]
    if bf is None or not all(all(g) for g in groups):
        return None
    flat = [bf] + [d for g in groups for d in g]
    probs, T = S.t_table(*flat)
    if len(probs) < S.MIN_PROBLEMS:
        return None
    idx = S.boot_index(len(probs), np.random.default_rng(seed), b)
    est, boot, k = {}, {}, 1
    for nm, g in zip(names, groups):
        est[nm] = float(np.mean([S._L(T[k + j], T[0]) for j in range(len(g))]))
        boot[nm] = np.mean([S._L(T[k + j][idx], T[0][idx]) for j in range(len(g))], axis=0)
        k += len(g)

    def summ(e, bs):
        lo, hi = S.ci(bs)
        return {"est": float(e), "lo": lo, "hi": hi}

    gap, gap_b = est["wiki"] - est["self"], boot["wiki"] - boot["self"]
    out = {"n": len(probs), "L": {nm: summ(est[nm], boot[nm]) for nm in names}, "pi": {}}
    for a in ARMS:
        out["pi"][a] = summ((est[a] - est["self"]) / gap, (boot[a] - boot["self"]) / gap_b)
    e, bt = est, boot
    out["2x2"] = {
        "format": summ(((e["wikithink"] - e["wiki"]) + (e["r1trace"] - e["human"])) / 2,
                       ((bt["wikithink"] - bt["wiki"]) + (bt["r1trace"] - bt["human"])) / 2),
        "content": summ(((e["human"] - e["wiki"]) + (e["r1trace"] - e["wikithink"])) / 2,
                        ((bt["human"] - bt["wiki"]) + (bt["r1trace"] - bt["wikithink"])) / 2),
        "interaction": summ((e["r1trace"] - e["human"]) - (e["wikithink"] - e["wiki"]),
                            (bt["r1trace"] - bt["human"]) - (bt["wikithink"] - bt["wiki"])),
    }
    return out


def label(pi):
    """기술용 이름(주장 아님): π < 1/3 self 쪽, > 2/3 wiki 쪽, 그 사이 중간."""
    return "self-like" if pi < 1 / 3 else ("wiki-like" if pi > 2 / 3 else "intermediate")


# ---------------------------------------------------------------- 기술

def _two_stage_one(T, rows, b=B, seed=SEED):
    """한 설정의 draw 평균 L 의 2단계 부트스트랩 값들 (draw 복원 추출 후 문제). T[0] = BF16."""
    rng = np.random.default_rng(seed)
    n, k = T.shape[1], len(rows)
    out = np.empty(b)
    for r in range(b):
        di = rng.integers(0, k, k)
        pi = rng.integers(0, n, n)
        base = T[0][pi].mean()
        out[r] = np.mean([math.log(T[rows[i]][pi].mean() / base) for i in di])
    return out


def table_row(bf, selfs, wikis, keep=None, ci=True, acc_all=False, seed=SEED, b=B):
    """표 한 행의 기술값 (2026-12-28 구조 개편 원고의 표, 검정 밖). 판정은 만들지 않는다.

    bf: BF16 셀, selfs·wikis: draw 별 셀 목록(None 은 빼고 쓴다). 공통 문제 = BF16 과 넣은 모든 셀이 정답 샘플을 가진 문제.
    L 은 draw 별 L(식 1)의 평균, Gap = L̄_wiki − L̄_self. 구간: draw 가 여럿이면 2단계 부트스트랩(Gap 은 self·wiki 가 다섯
    draw 씩일 때 acl_reanalysis.two_stage), draw 하나면 문제 부트스트랩. draw 0 하나씩인 GSM8K·GPQA 샘플링 행의 Gap 은
    9.3 의 C_b, AWQ 행의 Gap 은 10.3 의 Q_C 와 같은 공통 문제·같은 추정값이다(구간 방식도 같다).
    정확도: acc_all 이면 모든 문제, 아니면 keep 안의 모든 문제."""
    import acl_reanalysis as R

    def acc(d, kp=None):
        v = [s["correct"] for p, ss in d.items() if kp is None or p in kp for s in ss]
        return 100 * float(np.mean(v)) if v else None

    def trunc(d, kp=None):   # 잘린 샘플 비율(%), 정확도와 같은 범위
        v = [bool(s.get("truncated")) for p, ss in d.items() if kp is None or p in kp for s in ss]
        return 100 * float(np.mean(v)) if v else None

    selfs = [c for c in (selfs or []) if c is not None]
    wikis = [c for c in (wikis or []) if c is not None]
    if bf is None or not (selfs or wikis):
        return None
    conds = [bf] + selfs + wikis
    if keep is not None:
        conds = [{p: v for p, v in c.items() if p in keep} for c in conds]
    P, T = S.t_table(*conds)
    ks, kw = len(selfs), len(wikis)
    ak = None if acc_all else keep
    if len(P) < S.MIN_PROBLEMS:   # 길이는 없음. 정확도·잘림은 공통 문제와 무관하므로 남긴다
        out = {"n": len(P), "acc_bf": acc(bf, ak), "trunc_bf": trunc(bf, ak)}
        for name, cells in (("self", selfs), ("wiki", wikis)):
            if cells:
                out[name] = {"acc": float(np.mean([acc(c, ak) for c in cells])),
                             "trunc": float(np.mean([trunc(c, ak) for c in cells]))}
        return out
    si, wi = list(range(1, 1 + ks)), list(range(1 + ks, 1 + ks + kw))
    out = {"n": len(P), "acc_bf": acc(bf, ak), "trunc_bf": trunc(bf, ak), "tok_bf": float(T[0].mean()) / 1000,
           "k_self": ks, "k_wiki": kw}
    for name, idx, cells in (("self", si, selfs), ("wiki", wi, wikis)):
        if not idx:
            continue
        Ls = [float(S._L(T[i], T[0])) for i in idx]
        out[name] = {"L": float(np.mean(Ls)), "Ls": Ls, "acc": float(np.mean([acc(c, ak) for c in cells])),
                     "trunc": float(np.mean([trunc(c, ak) for c in cells])),
                     "tok": float(np.mean([T[i].mean() for i in idx])) / 1000}
    if si and wi:
        out["gap"] = {"L": out["wiki"]["L"] - out["self"]["L"], "dacc": out["wiki"]["acc"] - out["self"]["acc"]}
    if not ci:
        return out
    if ks > 1 or kw > 1:
        for name, idx in (("self", si), ("wiki", wi)):
            if idx:
                out[name]["ci"] = S.ci(_two_stage_one(T, idx, b=b, seed=seed))
        if si and wi and ks == kw == 5:
            out["gap"]["ci"] = S.ci(R.two_stage(T, k=5, b=b, seed=seed))
    else:
        bi = S.boot_index(len(P), np.random.default_rng(seed), b)
        for name, idx in (("self", si), ("wiki", wi)):
            if idx:
                out[name]["ci"] = S.ci(S._L(T[idx[0]][bi], T[0][bi]))
        if si and wi:
            out["gap"]["ci"] = S.ci(S._L(T[wi[0]][bi], T[0][bi]) - S._L(T[si[0]][bi], T[0][bi]))
    return out


def cell_stats(d):
    """셀 하나의 정확도·잘림 비율(%, 모든 문제·모든 샘플). 표의 full precision 행처럼 비교 대상 없이 쓰는 값. 없으면 None."""
    if not d:
        return None
    v = [s for ss in d.values() for s in ss]
    return {"acc": 100 * float(np.mean([s["correct"] for s in v])),
            "trunc": 100 * float(np.mean([bool(s.get("truncated")) for s in v])), "n_samples": len(v)}


def describe(cond, base):
    if not cond or not base:
        return None
    L, c = S.length_L(cond, base, b=2000), S.ctir(cond, base, b=2000)
    acc = lambda d: float(np.mean([s["correct"] for v in d.values() for s in v]))  # noqa: E731
    trunc = lambda d: int(sum(s["truncated"] for v in d.values() for s in v))  # noqa: E731
    return {"L": L["L"], "lo": L["lo"], "hi": L["hi"], "n": L["n"], "ctir": c.get("ctir"), "acc": acc(cond),
            "dacc": acc(cond) - acc(base), "trunc": trunc(cond)}


def manifest(source, seed=0):
    p = ROOT / "results" / "acl" / "calib" / f"q4b_{source}{'_s%d' % seed if seed else ''}.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text())
    return {k: m[k] for k in ("n_items", "stream_tokens") if k in m}


def probe_kl(prefix):
    p = ROOT / "results" / "acl" / "probe" / f"{prefix}.json"
    return json.loads(p.read_text())["agg"]["kl"] if p.exists() else None


def analyse(draws="auto", loader=None, seed=SEED, b=B):
    res = {"draws": None, "B": {}, "E": {}, "bench": {}, "cells": {}, "notes": []}
    # (B)
    btests = {}
    for bench in BENCHES:
        six = bench_cells(bench, loader)
        missing = [k for k, v in six.items() if v is None]
        if missing:
            res["notes"].append(f"{bench}: 미완료 셀 {missing}")
        bt = bench_tests(six, seed=seed, b=b)
        acc = lambda d: float(np.mean([s["correct"] for v in d.values() for s in v])) if d else None  # noqa: E731
        res["bench"][bench] = {"I": _clean(bt["I"]) if "I" in bt else None,
                               "cells": {k: describe(six[k], six["bf_" + k[-1]]) for k in SIX if not k.startswith("bf")},
                               "acc_bf": {k: acc(six[k]) for k in ("bf_s", "bf_g")}}
        for name in ("C", "D"):
            if name in bt:
                btests[f"{name}_{bench}"] = bt[name]
    holm_claims(btests, b_rule)
    res["B"] = {k: _clean(v) for k, v in btests.items()}
    # (E)
    bf = load(cid(None), loader)
    refs = {c: [load(cid(c + d), loader) for d in REF_DRAWS] for c in ("self", "wiki")}
    arms, used = arm_draws(draws, loader)
    res["draws"] = used
    w4 = {"wiki": load(cid("wiki", prec="w4"), loader), "self": load(cid("self", prec="w4"), loader)}
    et = e_tests(bf, refs, arms, w4, seed=seed, b=b)
    for name in E_TESTS:
        if name not in et:
            res["notes"].append(f"{name}: 셀이 다 끝나지 않아 계산 안 함")
    holm_claims(et, e_rule)
    res["E"] = {k: _clean(v) for k, v in et.items()}
    pos = positions(bf, refs, arms, seed=seed, b=b)
    if pos:
        pos["labels"] = {a: label(pos["pi"][a]["est"]) for a in ARMS}
    res["positions"] = pos
    for a in ARMS:
        for s, d in enumerate(arms[a]):
            res["cells"][f"q4b__w3__{a}{'_s%d' % s if s else ''}"] = {**(describe(d, bf) or {}), "stream": manifest(a, s),
                                                                    "kl": probe_kl(f"q4b__w3__{a}{'_s%d' % s if s else ''}")}
    res["cells"]["q4b__w4__wiki"] = {**(describe(w4["wiki"], bf) or {}), "kl": probe_kl("q4b__w4__wiki")}
    res["complete"] = len(res["B"]) == len(B_TESTS) and len(res["E"]) == len(E_TESTS)
    return res


# ---------------------------------------------------------------- 보고

def _f(x, d=3):
    return "–" if x is None else f"{x:+.{d}f}"


def _pct(x):
    return "–" if x is None else f"{100 * (math.exp(x) - 1):+.1f}%"


def report(res):
    L = ["# Deviation 4: 보정 성질 분리와 벤치마크 확장", "",
         f"완료 여부: {'완료' if res['complete'] else '미완료'} · arm draw: {res['draws']}", ""]
    for n in res["notes"]:
        L.append(f"- {n}")
    L += ["", "## (B) 벤치마크 확장 (Holm α=0.05; C 주장 = 기각 + 추정 > 0, D 주장 = 기각)", "",
          "| 검정 | 추정 | 95% CI | p | n | Holm | 주장 |", "|---|---|---|---|---|---|---|"]
    for k in B_TESTS:
        t = res["B"].get(k)
        L.append(f"| {k} | 계산 안 됨 | | | | | |" if not t else
                 f"| {k} | {_f(t['est'])} | [{_f(t['lo'])}, {_f(t['hi'])}] | {t['p']:.4f} | {t['n']} | "
                 f"{t.get('holm_reject', '–')} | {t.get('claim', '–')} |")
    for bench, bd in res["bench"].items():
        L += ["", f"### {bench} 셀 (BF16 대비, 같은 디코딩)", "", "| 셀 | exp(L)−1 [95%] | n | CTIR | acc | Δacc | 잘림 |",
              "|---|---|---|---|---|---|---|"]
        for k, c in bd["cells"].items():
            L.append(f"| {k} | – | | | | | |" if not c else
                     f"| {k} | {_pct(c['L'])} [{_pct(c['lo'])}, {_pct(c['hi'])}] | {c['n']} | {_f(c['ctir'])} | "
                     f"{100 * c['acc']:.1f}% | {100 * c['dacc']:+.1f} pt | {c['trunc']} |")
        if bd["I"]:
            L.append(f"\nI (상호작용, 기술): {_f(bd['I']['est'])} [{_f(bd['I']['lo'])}, {_f(bd['I']['hi'])}], n={bd['I']['n']}")
    L += ["", "## (E) 보정 성질 (MATH-500 samp; Holm α=0.05; 주장 = 기각 + |추정| > δ)", "",
          "| 검정 | 추정 | 95% CI | p | n | draw (arm, 기준) | δ | Holm | 주장 |", "|---|---|---|---|---|---|---|---|---|"]
    for k in E_TESTS:
        t = res["E"].get(k)
        L.append(f"| {k} | 계산 안 됨 | | | | | | | |" if not t else
                 f"| {k} | {_f(t['est'])} | [{_f(t['lo'])}, {_f(t['hi'])}] | {t['p']:.4f} | {t['n']} | {t['n_draws']} | "
                 f"{t['delta']:.3f} | {t.get('holm_reject', '–')} | {t.get('claim', '–')} |")
    pos = res.get("positions")
    if pos:
        L += ["", f"### 위치 π (E1 셀 전부 공통 P*, n={pos['n']}; 0 = self, 1 = wiki; 기술)", "",
              "| 설정 | L [95%] | π [95%] | 이름 |", "|---|---|---|---|"]
        for nm, v in pos["L"].items():
            pi = pos["pi"].get(nm)
            L.append(f"| {nm} | {_f(v['est'])} [{_f(v['lo'])}, {_f(v['hi'])}] | "
                     + (f"{pi['est']:.2f} [{pi['lo']:.2f}, {pi['hi']:.2f}] | {pos['labels'][nm]} |" if pi else "– | – |"))
        L += ["", "형식 × 내용 2×2 (다른 작성자 네 설정, 기술): "
              + ", ".join(f"{k} {_f(v['est'])} [{_f(v['lo'])}, {_f(v['hi'])}]" for k, v in pos["2x2"].items())]
    L += ["", "## 새 보정 설정 (BF16 samp 대비)", "", "| 설정 | exp(L)−1 [95%] | n | acc | Δacc | 잘림 | 스트림 | KL |",
          "|---|---|---|---|---|---|---|---|"]
    for pre, c in res["cells"].items():
        if "L" not in c:
            L.append(f"| `{pre}` | – | | | | | | |")
            continue
        st = c.get("stream")
        sts = f"{st['n_items']} 항목, {st['stream_tokens']:,} 토큰" if st else "–"
        kl = "–" if c.get("kl") is None else f"{c['kl']:.4f}"
        L.append(f"| `{pre}` | {_pct(c['L'])} [{_pct(c['lo'])}, {_pct(c['hi'])}] | {c['n']} | {100 * c['acc']:.1f}% | "
                 f"{100 * c['dacc']:+.1f} pt | {c['trunc']} | {sts} | {kl} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--draws", choices=["auto", "0", "01"], default="auto")
    a = p.parse_args(argv)
    res = analyse(a.draws)
    out = ROOT / "results" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "acl_dev4.md").write_text(report(res), encoding="utf-8")
    (out / "acl_dev4.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(out / "acl_dev4.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
