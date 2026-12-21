"""보조 분석: Redline 식 답 단위 손실 위험 (docs/preregistration_acl.md 5절, 가설·게이트 아님).

    python analysis/acl_risk.py      # → results/reports/acl_risk.md, results/tables/risk_*.tex

지표는 reference-relative risk (Lee et al., 2026, arXiv:2609.33887). 기준 = 같은 모델의 bf16 셀.
손실 = 기준 정답 & 후보 오답, 이득 = 기준 오답 & 후보 정답. results/acl/<model>/*.jsonl 에서만 계산한다.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import acl_report as R  # noqa: E402
from calibinfl.acl import stats as S  # noqa: E402
from calibinfl.acl.cells import MODEL_NAME, config_label, tier_cells  # noqa: E402

ALPHAS = (0.05, 0.10)
DELTA = 0.10
CONF = 0.95
REPS = 1000
# 사전 등록 5절: 모델별로 samp × math500 양자화 셀이 있으면 모두 후보 (Deviation 1 로 q4h, r1q1, q3r1 도 해당)
MODELS = ("q4b", "r1q7", "q4h", "r1q1", "q3r1")
BITS = {"w3": 3, "w4": 4}


# ---------------------------------------------------------------- 통계 (scipy.stats 로 정확 계산)

def cp_upper(v, n, conf=CONF):
    """Clopper-Pearson 단측 상한: Beta(conf; v+1, n-v) 분위수. v = n 이면 1."""
    from scipy.stats import beta

    if v >= n:
        return 1.0
    return float(beta.ppf(conf, v + 1, n - v))


def pvalue(v, n, alpha):
    """H0: 위험 > alpha 에 대한 정확 이항 p 값 P[Bin(n, alpha) <= v]."""
    from scipy.stats import binom

    return float(binom.cdf(v, n, alpha))


def holm(pvals, delta=DELTA):
    """Holm 단계 하강: 오름차순(같으면 입력 순서) i 번째(0부터)가 p <= delta/(m-i) 인 동안 통과."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    ok = np.zeros(m, dtype=bool)
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        if p[i] > delta / (m - rank):
            break
        ok[i] = True
    return ok


def certify(V, n, alpha, delta=DELTA):
    p = [pvalue(v, n, alpha) for v in V]
    return p, holm(p, delta)


def choose(passed, bits, V):
    """통과 구성 중 비트가 가장 작은 것, 같으면 V 가 작은 것, 그다음 입력 순서. 없으면 None."""
    cand = [i for i in range(len(bits)) if passed[i]]
    return min(cand, key=lambda i: (bits[i], V[i], i)) if cand else None


def split_half(loss, bits, alpha, delta=DELTA, reps=REPS, seed=0):
    """반분할 검증. loss: [m, n] bool (구성 × 문제). 생성기 하나에서 매회 permutation(n)."""
    loss = np.asarray(loss, dtype=bool)
    m, n = loss.shape
    rng = np.random.default_rng(seed)
    h = n // 2
    chosen, viol, risks = [], 0, []
    for _ in range(reps):
        perm = rng.permutation(n)
        sel, val = perm[:h], perm[h:]
        V = loss[:, sel].sum(1)
        _, passed = certify(V, h, alpha, delta)
        c = choose(passed, bits, V)
        chosen.append(c)
        if c is not None:
            r = loss[c, val].mean()
            risks.append(float(r))
            viol += r > alpha
    n_sel = sum(c is not None for c in chosen)
    counts = {i: chosen.count(i) for i in range(m)}
    return {"reps": reps, "n_selected": n_sel, "n_none": reps - n_sel, "violations": int(viol),
            "rate_selected": viol / n_sel if n_sel else None, "rate_all": viol / reps,
            "chosen_counts": counts, "mean_val_risk": float(np.mean(risks)) if risks else None, "chosen": chosen}


# ---------------------------------------------------------------- 데이터

def _mean_ok(samples):
    return float(np.mean([s["correct"] for s in samples]))


def math500_block(loaded, model, allow):
    """(기준 셀, 후보 셀 목록, 공통 문제, loss[m, n], gain[m, n]) 또는 None."""
    ref = R.parse(f"{model}__bf16__none__samp__math500")
    rd = R._get(loaded, ref, allow) if ref.id in loaded else None
    # calibration 시드 반복(B4, quant 에 seed)은 새 구성이 아니라 같은 구성의 반복이므로 후보에서 뺀다(decision_log 2026-12-18)
    cands = [c for c in tier_cells("all") if c.model == model and c.bench == "math500" and c.decoding == "samp"
             and not c.is_bf16 and not c.quant().get("seed")]
    data = [(c, R._get(loaded, c, allow)) for c in cands if c.id in loaded]
    data = [(c, d) for c, d in data if d is not None]
    if rd is None or not data:
        return None
    probs = sorted(set(rd).intersection(*[set(d) for _, d in data]))
    if not probs:
        return None
    ref_ok = np.array([_mean_ok(rd[p]) >= 1 for p in probs])
    cand_ok = np.array([[_mean_ok(d[p]) >= 1 for p in probs] for _, d in data])
    return ref, [c for c, _ in data], probs, ref_ok[None, :] & ~cand_ok, ~ref_ok[None, :] & cand_ok


def aime_risk(ref, cand, b=S.B, seed=S.SEED):
    """문제별 a_ref(p)·(1 − a_cand(p)) 평균과 부트스트랩 CI, 반대 방향도."""
    probs = sorted(set(ref) & set(cand))
    ar = np.array([_mean_ok(ref[p]) for p in probs])
    ac = np.array([_mean_ok(cand[p]) for p in probs])
    loss, gain = ar * (1 - ac), (1 - ar) * ac
    idx = S.boot_index(len(probs), np.random.default_rng(seed), b)
    out = {"n": len(probs)}
    for k, v in (("loss", loss), ("gain", gain)):
        lo, hi = S.ci(v[idx].mean(axis=1))
        out[k] = {"mean": float(v.mean()), "lo": lo, "hi": hi}
    return out


# ---------------------------------------------------------------- 실행

def analyze(loaded, allow=False, reps=REPS):
    res = {"math500": {}, "aime": {}}
    for m in MODELS:
        blk = math500_block(loaded, m, allow)
        if blk:
            ref, cands, probs, loss, gain = blk
            n = len(probs)
            V = loss.sum(1).tolist()
            bits = [BITS[c.precision] for c in cands]
            per_alpha = {}
            for a in ALPHAS:
                p, passed = certify(V, n, a)
                per_alpha[a] = {"p": p, "passed": passed.tolist(), "split": split_half(loss, bits, a, reps=reps)}
            res["math500"][m] = {"ref": ref.id, "cands": [c.id for c in cands], "labels": [c.label for c in cands],
                                 "bits": bits, "n": n, "V": V, "G": gain.sum(1).tolist(),
                                 "cp_upper": [cp_upper(v, n) for v in V], "alpha": per_alpha}
        ref = R.parse(f"{m}__bf16__none__samp__aime")
        rd = R._get(loaded, ref, allow) if ref.id in loaded else None
        if rd is None:
            continue
        for c in tier_cells("all") + tier_cells("P1_fallback"):
            if c.model != m or c.bench != "aime" or c.decoding != "samp" or c.is_bf16 or c.id not in loaded:
                continue
            d = R._get(loaded, c, allow)
            if d is not None:
                res["aime"][c.id] = {"label": c.label, **aime_risk(rd, d)}
    return res


def _pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def write_md(res, path, allow):
    L = ["# 보조 분석: 답 단위 손실 위험 / Answer-level regression risk (Redline)", "",
         f"생성 / generated: {time.strftime('%Y-%m-%d %H:%M')} · 기준 / criteria: docs/preregistration_acl.md 5절 "
         "(가설·게이트 아님 / auxiliary, not a hypothesis or gate) · 지표 / metric: reference-relative risk "
         "(Lee et al., 2026, arXiv:2609.33887)", ""]
    if allow:
        L += ["> **주의 / Warning**: `--allow-incomplete` — 미완료 셀 포함. Incomplete cells included.", ""]
    L += ["## MATH-500 (samp, 1 sample)", ""]
    if not res["math500"]:
        L += ["필요한 셀 미완료 / required cells incomplete", ""]
    for m, r in res["math500"].items():
        L += [f"### {m} (기준 / reference `{r['ref']}`, n = {r['n']})", "",
              "| 구성 / config | 비트 / bits | 손실 V / losses | 이득 / gains | 위험 V/n / risk | CP 95% 상한 / upper | "
              + " | ".join(f"p (α={a:.2f}) | Holm δ=0.10 (α={a:.2f})" for a in ALPHAS) + " |",
              "|---|---|---|---|---|---|" + "---|---|" * len(ALPHAS)]
        for i, lab in enumerate(r["labels"]):
            cells = [f"{r['alpha'][a]['p'][i]:.3g} | {'통과 / pass' if r['alpha'][a]['passed'][i] else '불통과 / fail'}"
                     for a in ALPHAS]
            L.append(f"| {lab} | {r['bits'][i]} | {r['V'][i]} | {r['G'][i]} | {_pct(r['V'][i] / r['n'])} | "
                     f"{_pct(r['cp_upper'][i])} | " + " | ".join(cells) + " |")
        L += ["", "반분할 1,000회 (시드 0) / split-half, 1,000 reps (seed 0):", "",
              "| α | 선택 회차 / selected | 선택 없음 / none | 검증 위험 > α (선택 기준) / rate among selected | "
              "(전체 기준) / rate over all reps | 평균 검증 위험 / mean held-out risk | 선택 분포 / chosen |",
              "|---|---|---|---|---|---|---|"]
        for a in ALPHAS:
            s = r["alpha"][a]["split"]
            dist = ", ".join(f"{r['labels'][i]} {k}" for i, k in s["chosen_counts"].items() if k)
            L.append(f"| {a:.2f} | {s['n_selected']} | {s['n_none']} | {_pct(s['rate_selected'])} | {_pct(s['rate_all'])} | "
                     f"{_pct(s['mean_val_risk'])} | {dist or '–'} |")
        L.append("")
    L += ["## AIME (samp, 60 × 4) — 보장 검정 없음 / no guarantee test", "",
          "| 셀 / cell | 문제 / problems | 손실 mean a_ref·(1−a_cand) [95% CI] | 이득 mean (1−a_ref)·a_cand [95% CI] |",
          "|---|---|---|---|"]
    for cid, r in res["aime"].items():
        L.append(f"| `{cid}` | {r['n']} | {_pct(r['loss']['mean'])} [{_pct(r['loss']['lo'])}, {_pct(r['loss']['hi'])}] | "
                 f"{_pct(r['gain']['mean'])} [{_pct(r['gain']['lo'])}, {_pct(r['gain']['hi'])}] |")
    if not res["aime"]:
        L.append("| 필요한 셀 미완료 / required cells incomplete | | | |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def _tex(s):
    return s.replace("_", r"\_")


def write_tex(res, tdir):
    tdir.mkdir(parents=True, exist_ok=True)
    t = [r"\begin{tabular}{llrrrr" + "rl" * len(ALPHAS) + "}", r"\toprule",
         "Model & Config & Bits & Losses & Risk (\\%) & CP upper (\\%) & "
         + " & ".join(f"$p_{{{a:.2f}}}$ & Holm" for a in ALPHAS) + r" \\", r"\midrule"]
    for m, r in res["math500"].items():
        for i, lab in enumerate(r["labels"]):
            t.append(f"{MODEL_NAME.get(m, m)} & {config_label(lab)} & {r['bits'][i]} & {r['V'][i]} & {100 * r['V'][i] / r['n']:.1f} & "
                     f"{100 * r['cp_upper'][i]:.1f} & "
                     + " & ".join(f"{r['alpha'][a]['p'][i]:.2g} & {'pass' if r['alpha'][a]['passed'][i] else 'fail'}"
                                  for a in ALPHAS) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "risk_math500.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    s = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"Model & $\alpha$ & Selected & Held-out risk $>\alpha$ (\%) & Mean held-out risk (\%) \\", r"\midrule"]
    for m, r in res["math500"].items():
        for a in ALPHAS:
            x = r["alpha"][a]["split"]
            rate = "--" if x["rate_selected"] is None else f"{100 * x['rate_selected']:.1f}"
            mr = "--" if x["mean_val_risk"] is None else f"{100 * x['mean_val_risk']:.1f}"
            s.append(f"{MODEL_NAME.get(m, m)} & {a:.2f} & {x['n_selected']}/{x['reps']} & {rate} & {mr} \\\\")
    s += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "risk_split.tex").write_text("\n".join(s) + "\n", encoding="utf-8")
    a = [r"\begin{tabular}{llrl}", r"\toprule", r"Model & Config & Loss (\%) [95\% CI] & Gain (\%) [95\% CI] \\",
         r"\midrule"]
    for cid, r in res["aime"].items():
        L_, G = r["loss"], r["gain"]
        a.append(f"{MODEL_NAME.get(cid.split('__')[0])} & {config_label(r['label'])} & {100 * L_['mean']:.1f} [{100 * L_['lo']:.1f}, {100 * L_['hi']:.1f}] & "
                 f"{100 * G['mean']:.1f} [{100 * G['lo']:.1f}, {100 * G['hi']:.1f}] \\\\")
    a += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "risk_aime.tex").write_text("\n".join(a) + "\n", encoding="utf-8")


def run(results_root=None, out_root=None, allow_incomplete=False, reps=REPS):
    out_root = Path(out_root or ROOT / "results")
    loaded = R.load_cells(results_root, tier_cells("all") + tier_cells("P1_fallback"))
    res = analyze(loaded, allow_incomplete, reps)
    md = out_root / "reports" / "acl_risk.md"
    write_md(res, md, allow_incomplete)
    write_tex(res, out_root / "tables")
    return {"report": md, "res": res}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results")
    p.add_argument("--out")
    p.add_argument("--allow-incomplete", action="store_true")
    a = p.parse_args()
    print(run(a.results, a.out, a.allow_incomplete)["report"])


if __name__ == "__main__":
    main()
