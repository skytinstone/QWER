"""Deviation 5 (2026-12-28, 출력 생성 전 고정). 정의: docs/preregistration_acl.md 10절.

    python -m analysis.acl_dev5        → results/reports/acl_dev5.md, results/reports/acl_dev5.json

(F) 검정 다섯 개에 Holm(α = 0.05). L 은 같은 디코딩 BF16 대비(2절), 대비마다 그 대비의 셀 전부(BF16 포함)의 공통 P*,
    문제 단위 대응 부트스트랩(B = 10,000, 시드 0). σ = 0.0778 (9절에서 고정한 draw 간 SD).
    Q_C   AWQ 보정 효과     = L(AWQ-wiki) − L(AWQ-self)                         주장 = 기각 + 추정 > δ(1,1) = 0.216
    Q_dC  GPTQ 와의 차이    = Q_C − C̄_GPTQ (GPTQ self·wiki draw 0–4 평균)       주장 = 기각 + |추정| > δ_Q = 0.236
    G_D   draw 평균 디코딩  = ⅓ Σ_d [L_g(self_d) − L_s(self_d)], d = 0, 1, 2    주장 = 기각 + 모든 draw 추정 부호 같음
    G_I   draw 평균 상호작용 = ⅓ Σ_d [(L_g − L_s)(wiki_d) − (L_g − L_s)(self_d)]  주장 = 기각 + 모든 draw 추정 부호 같음
          (draw 2 의 셀이 마감까지 안 끝나면 draw 0·1 의 평균 ½ Σ 로, 규칙은 같다. draw 0 하나뿐이면 계산하지 않는다)
    R_C   R1-7B draw 평균 보정 효과 = ½ Σ_d [L(wiki_d) − L(self_d)], d = 0, 1  주장 = 기각 + 추정 > δ(2,2) = 0.152
    G_D·G_I 는 주장이 없을 때 90% 구간이 [−log 1.1, log 1.1] 안이면 "±10% 안" 이라고 적는다(TOST, Deviation 1 과 같은 여유).
기술(검정 밖): AWQ 셀 정확도·CTIR·잘림·KL, draw 별 D_d·I_d·greedy C_d, R1-7B draw 별 C_d,
      메커니즘 측정 v2(results/acl/probe2)와 L 의 순위 상관, 첫 정답 후보 뒤 추론 길이(results/acl/textstats2),
      서빙 비용 모델(바이트/정답, 배치 1·256).
셀이 덜 끝났으면 그 셀을 쓰는 검정은 계산하지 않고 이유를 적는다(부분 결과로 대체하지 않는다).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]

from calibinfl.acl import stats as S  # noqa: E402

import acl_dev4 as D4  # noqa: E402
import acl_mech as M  # noqa: E402

B, SEED = D4.B, D4.SEED
table_row = D4.table_row   # 표 한 행의 기술값(검정 밖): Deviation 4 와 같은 함수
SIGMA, Z = D4.SIGMA, D4.Z
GPTQ_DRAWS = ("", "_s1", "_s2", "_s3", "_s4")
G_DRAWS = ("", "_s1", "_s2")
R_DRAWS = ("", "_s1")
TESTS = ("Q_C", "Q_dC", "G_D", "G_I", "R_C")
DELTA_Q = Z * SIGMA * math.sqrt(1 + 1 + 1 / 5 + 1 / 5)
TOST = S.TOST_MARGIN

# 서빙 비용 모델 상수 (Hugging Face config.json, 2026-12-28 확인). KV 캐시는 BF16, 프롬프트 길이는 0 으로 둔다(디코딩 하한).
ARCH = {"q4b": {"hidden": 2560, "layers": 36, "heads": 32, "kv_heads": 8, "head_dim": 128, "inter": 9728,
                "vocab": 151936, "tied": True}}
BITS_PER_W = {"bf16": 16.0, "w3": 3 + 32 / 128, "a3": 3 + 32 / 128, "w4": 4 + 32 / 128}   # g128 의 scale·zero(16비트씩) 포함
BATCHES = (1, 256)


def cid(calib=None, prec="w3", dec="samp", bench="math500", model="q4b"):
    return D4.cid(calib, prec=prec, dec=dec, bench=bench, model=model)


def load(cell_id, loader=None):
    return D4.load(cell_id, loader)


def _clean(r):
    return {k: v for k, v in r.items() if k != "boots"}


def contrast(conds, terms, seed=SEED, b=B):
    return S.contrast(conds, terms, seed=seed, b=b)


# ---------------------------------------------------------------- (F) 검정

def q_tests(bf, a3, gptq, seed=SEED, b=B):
    """a3 = {'self': d, 'wiki': d}, gptq = {'self': [5], 'wiki': [5]}."""
    out = {}
    if bf and a3["self"] and a3["wiki"]:
        r = contrast([bf, a3["self"], a3["wiki"]], [(1, 2, 0), (-1, 1, 0)], seed, b)
        r["delta"] = D4.delta(1, 1)
        out["Q_C"] = r
        if all(gptq["self"]) and all(gptq["wiki"]):
            n = len(gptq["self"])
            conds = [bf, a3["self"], a3["wiki"]] + list(gptq["self"]) + list(gptq["wiki"])
            # Q_C − (1/n) Σ_j [L(wiki_j) − L(self_j)]; conds 순서 = bf, a3 self, a3 wiki, self × n, wiki × n
            terms = [(1, 2, 0), (-1, 1, 0)]
            terms += [(-1 / n, 3 + n + j, 0) for j in range(n)]
            terms += [(1 / n, 3 + j, 0) for j in range(n)]
            r = contrast(conds, terms, seed, b)
            r["delta"] = DELTA_Q
            out["Q_dC"] = r
    return out


def g_cells(loader=None):
    """{draw: {'self_s','self_g','wiki_s','wiki_g'}} + BF16 두 개."""
    bf = {"s": load(cid(None, dec="samp"), loader), "g": load(cid(None, dec="greedy"), loader)}
    draws = {}
    for d in G_DRAWS:
        draws[d] = {f"{c}_{x}": load(cid(c + d, dec={"s": "samp", "g": "greedy"}[x]), loader)
                    for c in ("self", "wiki") for x in ("s", "g")}
    return bf, draws


def g_tests(bf, draws, seed=SEED, b=B):
    """G_D, G_I (draw 평균)와 draw 별 D_d, I_d, greedy C_d."""
    out, per = {}, {}
    for d, c in draws.items():
        if not (bf["s"] and bf["g"] and all(c.values())):
            continue
        six = {"bf_s": bf["s"], "bf_g": bf["g"], "self_s": c["self_s"], "self_g": c["self_g"],
               "wiki_s": c["wiki_s"], "wiki_g": c["wiki_g"]}
        bt = D4.bench_tests(six, seed=seed, b=b)
        cg = contrast([bf["g"], c["self_g"], c["wiki_g"]], [(1, 2, 0), (-1, 1, 0)], seed, b)
        per["d" + (d[2:] if d else "0")] = {k: _clean(v) for k, v in bt.items()} | {"C_greedy": _clean(cg)}
    # 쓰는 draw: 0, 1, 2 의 네 셀이 모두 끝난 가장 긴 앞부분(0·1·2 → 0·1). draw 0 하나뿐이면 1차 확증과 같아 계산하지 않는다
    use = []
    for d in G_DRAWS:
        if d not in draws or not all(draws[d].values()):
            break
        use.append(d)
    if not (bf["s"] and bf["g"]) or len(use) < 2:
        return out, per
    draws = {d: draws[d] for d in use}
    k = len(draws)
    conds = [bf["s"], bf["g"]]
    idx = {}
    for d, c in draws.items():
        for key in ("self_s", "self_g", "wiki_s", "wiki_g"):
            idx[(d, key)] = len(conds)
            conds.append(c[key])
    # G_D: self 만 (BF16 두 개 + self s·g × draw)
    d_conds = [bf["s"], bf["g"]] + [draws[d][x] for d in draws for x in ("self_s", "self_g")]
    d_terms = []
    for j, _ in enumerate(draws):
        d_terms += [(1 / k, 2 + 2 * j + 1, 1), (-1 / k, 2 + 2 * j, 0)]
    out["G_D"] = contrast(d_conds, d_terms, seed, b)
    i_terms = []
    for d in draws:
        i_terms += [(1 / k, idx[(d, "wiki_g")], 1), (-1 / k, idx[(d, "wiki_s")], 0),
                    (-1 / k, idx[(d, "self_g")], 1), (1 / k, idx[(d, "self_s")], 0)]
    out["G_I"] = contrast(conds, i_terms, seed, b)
    for name, key in (("G_D", "D"), ("G_I", "I")):
        ests = [per[x][key]["est"] for x in per if per[x].get(key) and per[x][key]["est"] is not None]
        ests = ests[:k]
        out[name]["draw_est"] = ests
        out[name]["draws_used"] = k
        out[name]["same_sign"] = len(ests) == k and (all(e > 0 for e in ests) or all(e < 0 for e in ests))
        if out[name]["boots"] is not None:
            lo90, hi90 = S.ci90(out[name]["boots"])
            out[name]["ci90"] = [lo90, hi90]
            out[name]["within_10pct"] = S.tost_no_inflation(lo90, hi90, TOST)
    return out, per


def r_tests(loader=None, seed=SEED, b=B):
    bf = load(cid(None, model="r1q7"), loader)
    sd = {c: [load(cid(c + d, model="r1q7"), loader) for d in R_DRAWS] for c in ("self", "wiki")}
    out, per = {}, {}
    for j, d in enumerate(R_DRAWS):
        if bf and sd["self"][j] and sd["wiki"][j]:
            per["d" + (d[2:] if d else "0")] = _clean(contrast([bf, sd["self"][j], sd["wiki"][j]],
                                                               [(1, 2, 0), (-1, 1, 0)], seed, b))
    if bf and all(sd["self"]) and all(sd["wiki"]):
        r = D4.mean_contrast(bf, sd["wiki"], sd["self"], seed=seed, b=b)
        r["delta"] = D4.delta(len(R_DRAWS), len(R_DRAWS))
        out["R_C"] = r
    return out, per


def rule(name, t):
    if name in ("Q_C", "R_C"):
        return t["est"] > t["delta"]
    if name == "Q_dC":
        return abs(t["est"]) > t["delta"]
    return bool(t.get("same_sign"))


# ---------------------------------------------------------------- 기술: 메커니즘 v2, 첫 정답 뒤 길이, 서빙 비용

def probe2(prefix):
    p = ROOT / "results" / "acl" / "probe2" / f"{prefix}.json"
    return json.loads(p.read_text())["agg"] if p.exists() else None


def probe1(prefix):
    p = ROOT / "results" / "acl" / "probe" / f"{prefix}.json"
    return json.loads(p.read_text())["agg"] if p.exists() else None


MECH_KEYS = ("kl", "kl_share_high", "d_log_refl", "d_log_refl_hi")


def mechanism(loader=None, prefixes=None, p2=probe2, p1=probe1):
    """설정별 v2 지표·v1 Δlog p(</think>)·L(MATH-500 samp), 그리고 q4b 설정들 안의 Spearman ρ(지표, L) (기술)."""
    from calibinfl.acl import probe

    rows = []
    for pre in prefixes or probe.MECH_PREFIXES:
        a = p2(pre)
        m = pre.split("__")[0]
        cond, base = load(f"{pre}__samp__math500", loader), load(cid(None, model=m), loader)
        if a is None or not cond or not base:
            continue
        L = S.length_L(cond, base, b=2000)
        v1 = p1(pre) or {}
        rows.append({"prefix": pre, "L": L["L"], **{k: a.get(k) for k in MECH_KEYS}, "d_lp_end": v1.get("d_lp_end")})
    rho = {}
    q = [r for r in rows if r["prefix"].startswith("q4b__")]
    for k in MECH_KEYS + ("d_lp_end",):
        pts = [(r[k], r["L"]) for r in q if r[k] is not None and r["L"] is not None]
        rho[k] = {"rho": M.spearman([x for x, _ in pts], [y for _, y in pts]) if len(pts) >= 4 else None, "n": len(pts)}
    return {"rows": rows, "rho_q4b": rho}


def textstats2(cell_id):
    m = cell_id.split("__")[0]
    p = ROOT / "results" / "acl" / "textstats2" / m / f"{cell_id}.jsonl"
    if not p.exists():
        return None
    return {(r["problem_id"], r["sample_idx"]): r for r in map(json.loads, open(p, encoding="utf-8"))}


def after_first_correct(cond, base, tc, tb):
    """정답 샘플(결과 jsonl 기준)만. 문제마다 sample_idx 0. 두 셀 모두 정답인 문제에서
    추론 글자 수 = 첫 정답 후보 끝까지(pre) + 그 뒤(post; 후보가 없으면 0). 반환: 평균과 BF16 대비 증가분의 분해."""
    if not (cond and base and tc and tb):
        return None
    pre_c, post_c, pre_b, post_b, found_c, found_b = [], [], [], [], 0, 0
    for p in sorted(set(cond) & set(base)):
        sc = next((s for s in cond[p] if s["sample_idx"] == 0), None)
        sb = next((s for s in base[p] if s["sample_idx"] == 0), None)
        if not (sc and sb and sc["correct"] and sb["correct"]):
            continue
        rc, rb = tc.get((p, 0)), tb.get((p, 0))
        if not (rc and rb):
            continue
        for r, pre, post, nm in ((rc, pre_c, post_c, "c"), (rb, pre_b, post_b, "b")):
            e = r["first_correct_end"]
            pre.append(r["think_chars"] if e is None else min(e, r["think_chars"]))
            post.append(0 if e is None else max(r["think_chars"] - e, 0))
            if e is not None:
                if nm == "c":
                    found_c += 1
                else:
                    found_b += 1
    n = len(pre_c)
    if n < S.MIN_PROBLEMS:
        return None
    mc, mb = np.mean(pre_c) + np.mean(post_c), np.mean(pre_b) + np.mean(post_b)
    inc = mc - mb
    return {"n": n, "think_chars": float(mc), "think_chars_bf16": float(mb),
            "post_share": float(np.mean(post_c) / mc) if mc else None,
            "post_share_bf16": float(np.mean(post_b) / mb) if mb else None,
            "inc_post_share": float((np.mean(post_c) - np.mean(post_b)) / inc) if abs(inc) > 1e-9 else None,
            "found": found_c / n, "found_bf16": found_b / n}


AFTER_PREFIXES = ("q4b__w3__self", "q4b__w3__wiki", "q4b__w3__r1trace", "q4b__w3__wikithink", "q4b__w3__human",
                  "q4b__w3__selfchat", "q4b__a3__self", "q4b__a3__wiki", "q4b__w4__self", "q4b__w4__wiki",
                  "q4b__w3__mix25", "q4b__w3__mix50", "q4b__w3__mix75")


def after_table(loader=None, ts=textstats2):
    base_id = cid(None)
    base, tb = load(base_id, loader), ts(base_id)
    out = {}
    for pre in AFTER_PREFIXES:
        c = f"{pre}__samp__math500"
        r = after_first_correct(load(c, loader), base, ts(c), tb)
        if r:
            out[pre] = r
    return out


def weight_bytes(model, prec):
    a = ARCH[model]
    h, L, hd = a["hidden"], a["layers"], a["head_dim"]
    per_layer = h * a["heads"] * hd * 2 + h * a["kv_heads"] * hd * 2 + 3 * h * a["inter"]
    linear = per_layer * L
    embed = a["vocab"] * h * (1 if a["tied"] else 2)
    return linear * BITS_PER_W[prec] / 8 + embed * 2


def kv_bytes_per_token(model):
    a = ARCH[model]
    return 2 * a["layers"] * a["kv_heads"] * a["head_dim"] * 2


def serving_cost(cell, model="q4b", prec="bf16", batch=1):
    """바이트/정답: 샘플마다 Σ_t (W/배치 + KV·t) = n·W/배치 + KV·n(n+1)/2, 전부 더해 정답 샘플 수로 나눈다."""
    W, kv = weight_bytes(model, prec), kv_bytes_per_token(model)
    tot, ok = 0.0, 0
    for v in cell.values():
        for s in v:
            n = s["n_gen_tokens"]
            tot += n * W / batch + kv * n * (n + 1) / 2
            ok += int(s["correct"])
    return tot / ok if ok else None


SERVE_CELLS = (("BF16", None, "bf16"), ("W3-self", "self", "w3"), ("W3-wiki", "wiki", "w3"),
               ("W4-self", "self", "w4"), ("W4-wiki", "wiki", "w4"), ("AWQ-W3-self", "self", "a3"),
               ("AWQ-W3-wiki", "wiki", "a3"))


def serving_table(loader=None, dec="samp"):
    out = {}
    base = load(cid(None, dec=dec), loader)
    if not base:
        return out
    ref = {bt: serving_cost(base, batch=bt) for bt in BATCHES}
    for name, cal, prec in SERVE_CELLS:
        c = base if cal is None else load(cid(cal, prec=prec, dec=dec), loader)
        if not c:
            continue
        out[name] = {f"b{bt}": serving_cost(c, prec=prec, batch=bt) / ref[bt] for bt in BATCHES}
        out[name]["weight_gb"] = weight_bytes("q4b", prec) / 1e9
    return out


# ---------------------------------------------------------------- 분석

def analyse(loader=None, seed=SEED, b=B, p2=probe2, p1=probe1, ts=textstats2):
    res = {"F": {}, "per_draw_G": {}, "per_draw_R": {}, "awq": {}, "notes": []}
    bf = load(cid(None), loader)
    a3 = {c: load(cid(c, prec="a3"), loader) for c in ("self", "wiki")}
    gptq = {c: [load(cid(c + d), loader) for d in GPTQ_DRAWS] for c in ("self", "wiki")}
    tests = q_tests(bf, a3, gptq, seed, b)
    gb, gd = g_cells(loader)
    gt, res["per_draw_G"] = g_tests(gb, gd, seed, b)
    rt, res["per_draw_R"] = r_tests(loader, seed, b)
    tests.update(gt)
    tests.update(rt)
    for name in TESTS:
        if name not in tests or tests[name].get("p") is None:
            tests.pop(name, None)
            res["notes"].append(f"{name}: 셀이 다 끝나지 않아(또는 공통 문제 < {S.MIN_PROBLEMS}) 계산 안 함")
    D4.holm_claims(tests, rule)
    res["F"] = {k: _clean(v) for k, v in tests.items()}
    for c in ("self", "wiki"):
        res["awq"][c] = {**(D4.describe(a3[c], bf) or {}), "kl": (probe1(f"q4b__a3__{c}") or {}).get("kl")}
        res["awq"][c + "_gptq_draw0"] = D4.describe(gptq[c][0], bf)
    res["mechanism"] = mechanism(loader, p2=p2, p1=p1)
    res["after_first_correct"] = after_table(loader, ts=ts)
    res["serving"] = {"samp": serving_table(loader, "samp"), "greedy": serving_table(loader, "greedy")}
    res["complete"] = len(res["F"]) == len(TESTS)
    return res


# ---------------------------------------------------------------- 보고

def _f(x, d=3):
    return "–" if x is None else f"{x:+.{d}f}"


def _pct(x):
    return "–" if x is None else f"{100 * (math.exp(x) - 1):+.1f}%"


RULE_TEXT = {"Q_C": "기각 + 추정 > δ", "Q_dC": "기각 + |추정| > δ", "G_D": "기각 + 모든 draw 부호 같음",
             "G_I": "기각 + 모든 draw 부호 같음", "R_C": "기각 + 추정 > δ"}


def report(res):
    L = ["# Deviation 5: 양자화기 일반성, draw 수준 디코딩, R1-7B draw 1, 메커니즘", "",
         f"완료 여부: {'완료' if res['complete'] else '미완료'}", ""]
    L += [f"- {n}" for n in res["notes"]]
    L += ["", "## (F) 검정 (Holm α=0.05)", "", "| 검정 | 추정 | 95% CI | p | n | δ | 규칙 | Holm | 주장 | 비고 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k in TESTS:
        t = res["F"].get(k)
        if not t:
            L.append(f"| {k} | 계산 안 됨 | | | | | {RULE_TEXT[k]} | | | |")
            continue
        note = ""
        if "draw_est" in t:
            note = f"draw {t['draws_used']}개: " + ", ".join(_f(e) for e in t["draw_est"])
            if t.get("ci90"):
                note += f"; 90% [{_f(t['ci90'][0])}, {_f(t['ci90'][1])}]" + (" ±10% 안" if t.get("within_10pct") else "")
        dl = f"{t['delta']:.3f}" if t.get("delta") is not None else "–"
        L.append(f"| {k} | {_f(t['est'])} | [{_f(t['lo'])}, {_f(t['hi'])}] | {t['p']:.4f} | {t['n']} | {dl} | "
                 f"{RULE_TEXT[k]} | {t.get('holm_reject', '–')} | {t.get('claim', '–')} | {note} |")
    L += ["", "## AWQ 셀 (MATH-500 samp, BF16 대비)", "", "| 설정 | exp(L)−1 [95%] | n | CTIR | acc | Δacc | 잘림 | KL |",
          "|---|---|---|---|---|---|---|---|"]
    for k, c in res["awq"].items():
        if not c or "L" not in c:
            L.append(f"| {k} | – | | | | | | |")
            continue
        kl = "–" if c.get("kl") is None else f"{c['kl']:.4f}"
        L.append(f"| {k} | {_pct(c['L'])} [{_pct(c['lo'])}, {_pct(c['hi'])}] | {c['n']} | {_f(c['ctir'])} | "
                 f"{100 * c['acc']:.1f}% | {100 * c['dacc']:+.1f} pt | {c['trunc']} | {kl} |")
    L += ["", "## draw 별 (MATH-500, 기술)", "", "| draw | D | I | C (greedy) |", "|---|---|---|---|"]
    for d, v in res["per_draw_G"].items():
        L.append(f"| {d} | " + " | ".join(f"{_f(v[k]['est'])} [{_f(v[k]['lo'])}, {_f(v[k]['hi'])}]" if v.get(k) else "–"
                                         for k in ("D", "I", "C_greedy")) + " |")
    L += ["", "R1-7B draw 별 C: " + (", ".join(f"{d} {_f(v['est'])} [{_f(v['lo'])}, {_f(v['hi'])}]"
                                             for d, v in res["per_draw_R"].items()) or "–")]
    mech = res["mechanism"]
    L += ["", "## 메커니즘 측정 v2 (BF16 추적 64개 teacher forcing, 기술)", "",
          "| 설정 | L | KL | 높은 엔트로피 KL 몫 | Δlog 재검토 질량 (경계) | (경계·높은 엔트로피) | Δlog p(</think>) (v1) |",
          "|---|---|---|---|---|---|---|"]
    for r in mech["rows"]:
        L.append(f"| `{r['prefix']}` | {_f(r['L'])} | {r['kl']:.4f} | {_f(r['kl_share_high'])} | {_f(r['d_log_refl'])} | "
                 f"{_f(r['d_log_refl_hi'])} | {_f(r['d_lp_end'])} |")
    rs = [f"{k} {'–' if v['rho'] is None else format(v['rho'], '+.2f')} (n={v['n']})" for k, v in mech["rho_q4b"].items()]
    L += ["", "q4b 설정 안 Spearman ρ(지표, L): " + ", ".join(rs)]
    L += ["", "## 첫 정답 후보 뒤 추론 (MATH-500 samp, 두 셀 모두 정답인 문제의 sample 0, 글자 수, 기술)", "",
          "| 설정 | n | 추론 글자 (설정 / BF16) | 첫 정답 뒤 몫 (설정 / BF16) | 증가분 중 첫 정답 뒤 몫 | 후보 찾음 |",
          "|---|---|---|---|---|---|"]
    for pre, r in res["after_first_correct"].items():
        L.append(f"| `{pre}` | {r['n']} | {r['think_chars']:.0f} / {r['think_chars_bf16']:.0f} | "
                 f"{_f(r['post_share'], 2)} / {_f(r['post_share_bf16'], 2)} | {_f(r['inc_post_share'], 2)} | "
                 f"{100 * r['found']:.0f}% / {100 * r['found_bf16']:.0f}% |")
    L += ["", "## 서빙 비용 모델 (바이트/정답, BF16 = 1; 가중치 + KV 읽기, 프롬프트 0, KV BF16; 기술)", ""]
    for dec, tab in res["serving"].items():
        L += [f"### {dec}", "", "| 설정 | 가중치 GB | 배치 1 | 배치 256 |", "|---|---|---|---|"]
        for name, v in tab.items():
            L.append(f"| {name} | {v['weight_gb']:.2f} | {v['b1']:.3f} | {v['b256']:.3f} |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None):
    res = analyse()
    out = ROOT / "results" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "acl_dev5.md").write_text(report(res), encoding="utf-8")
    (out / "acl_dev5.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(out / "acl_dev5.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
