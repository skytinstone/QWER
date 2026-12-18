"""길이 지표 L, 문제 단위 부트스트랩, 판정 (docs/preregistration_acl.md 2–4절).

입력 형식: {problem_id: [sample, ...]}, sample 은 결과 jsonl 한 줄(dict: correct, n_gen_tokens, truncated, ...).
"""
import math

import numpy as np

B, SEED = 10_000, 0
INFLATION = 0.10
MIN_PROBLEMS = 5


def group(records):
    """jsonl 레코드 목록 → {problem_id: [samples]} (sample_idx 순)."""
    out = {}
    for r in records:
        out.setdefault(r["problem_id"], []).append(r)
    for v in out.values():
        v.sort(key=lambda s: s["sample_idx"])
    return out


def correct_mean_tokens(samples):
    """정답 샘플의 평균 생성 토큰. 정답이 없으면 None."""
    t = [s["n_gen_tokens"] for s in samples if s["correct"]]
    return sum(t) / len(t) if t else None


def t_table(*conds):
    """조건들 모두에서 정답 샘플이 1개 이상인 문제(P*)와 조건별 T(p) 배열 [조건, 문제]."""
    tc = [{p: correct_mean_tokens(v) for p, v in c.items()} for c in conds]
    common = sorted(set.intersection(*[{p for p, t in d.items() if t is not None} for d in tc]))
    return common, np.array([[d[p] for p in common] for d in tc], dtype=float).reshape(len(conds), len(common))


def ci(values):
    """백분위 95% 구간: 정렬 후 floor(0.025B) 번째, ceil(0.975B)-1 번째 (B=10,000 → 250, 9749)."""
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    return float(v[int(math.floor(0.025 * n))]), float(v[int(math.ceil(0.975 * n)) - 1])


def boot_index(n, rng, b=B):
    return rng.integers(0, n, size=(b, n))


def _L(cond, base):
    return np.log(cond.mean(axis=-1) / base.mean(axis=-1))


def length_L(cond, base, seed=SEED, b=B, rng=None):
    """L = log(mean T_cond / mean T_bf16) on P*, 문제 단위 대응 부트스트랩.

    반환 dict: L, lo, hi, n (|P*|), ratio (exp(L)), boots (부트스트랩 값, 차이 계산용) / P* 부족이면 L=None.
    """
    probs, T = t_table(cond, base)
    if len(probs) < MIN_PROBLEMS:
        return {"L": None, "lo": None, "hi": None, "n": len(probs), "ratio": None, "boots": None, "problems": probs}
    rng = rng if rng is not None else np.random.default_rng(seed)
    idx = boot_index(len(probs), rng, b)
    boots = _L(T[0][idx], T[1][idx])
    L = float(_L(T[0], T[1]))
    lo, hi = ci(boots)
    return {"L": L, "lo": lo, "hi": hi, "n": len(probs), "ratio": math.exp(L), "boots": boots, "problems": probs}


def excludes_zero(lo, hi):
    """엄격한 부등호: 경계가 정확히 0이면 0을 포함한 것으로 본다."""
    return lo > 0 or hi < 0


def verdict(res, threshold=INFLATION):
    """'증가 있음' / '증가 없음' / '판정 불가' (사전 등록 3절, 4.5절)."""
    if res is None or res.get("L") is None:
        return "판정 불가"
    L, lo, hi = res["L"], res["lo"], res["hi"]
    if excludes_zero(lo, hi) and math.exp(L) - 1 >= threshold - 1e-12:
        return "증가 있음"
    if not excludes_zero(lo, hi) and math.exp(hi) - 1 < threshold - 1e-12:
        return "증가 없음"
    return "판정 불가"


VERDICT_EN = {"증가 있음": "inflation", "증가 없음": "no inflation", "판정 불가": "inconclusive"}


def h0_difference(q4b_cond, q4b_base, r1_cond, r1_base, seed=SEED, b=B):
    """H0: d = L(R1) - L(Q4B), 모델별 독립 부트스트랩(생성기 하나에서 Q4B 먼저, R1 다음)의 차."""
    rng = np.random.default_rng(seed)
    q = length_L(q4b_cond, q4b_base, b=b, rng=rng)
    r = length_L(r1_cond, r1_base, b=b, rng=rng)
    if q["L"] is None or r["L"] is None:
        return {"q4b": q, "r1q7": r, "d": None, "lo": None, "hi": None}
    lo, hi = ci(r["boots"] - q["boots"])
    return {"q4b": q, "r1q7": r, "d": r["L"] - q["L"], "lo": lo, "hi": hi}


def h0_supported(h0):
    return (h0["d"] is not None and verdict(h0["r1q7"]) == "증가 있음" and verdict(h0["q4b"]) == "증가 없음"
            and excludes_zero(h0["lo"], h0["hi"]) and h0["d"] > 0)


def delta_L(a_cond, a_base, b_cond, b_base, seed=SEED, b=B):
    """ΔL = L(A) - L(B), 관련 셀 모두에서 정답이 있는 공통 문제 집합에서 대응 부트스트랩 (사전 등록 4.4절).

    a_base 와 b_base 가 같은 객체(H1: 둘 다 BF16-samp)여도 된다.
    """
    conds = [a_cond, a_base, b_cond, b_base]
    probs, T = t_table(*conds)
    if len(probs) < MIN_PROBLEMS:
        return {"dL": None, "lo": None, "hi": None, "n": len(probs)}
    rng = np.random.default_rng(seed)
    idx = boot_index(len(probs), rng, b)
    boots = _L(T[0][idx], T[1][idx]) - _L(T[2][idx], T[3][idx])
    dL = float(_L(T[0], T[1]) - _L(T[2], T[3]))
    lo, hi = ci(boots)
    return {"dL": dL, "lo": lo, "hi": hi, "n": len(probs)}


def delta_supported(res):
    return res["dL"] is not None and excludes_zero(res["lo"], res["hi"]) and res["dL"] > 0


def accuracy(samples_by_problem):
    s = [x for v in samples_by_problem.values() for x in v]
    return sum(x["correct"] for x in s) / len(s) if s else None


def paired_accuracy(cond, base, seed=SEED, b=B):
    """문제별 평균 정확도 차(cond - base, 비율)와 95% 구간."""
    probs = sorted(set(cond) & set(base))
    if not probs:
        return {"diff": None, "lo": None, "hi": None, "n": 0}
    d = np.array([np.mean([s["correct"] for s in cond[p]]) - np.mean([s["correct"] for s in base[p]]) for p in probs])
    idx = boot_index(len(probs), np.random.default_rng(seed), b)
    lo, hi = ci(d[idx].mean(axis=1))
    return {"diff": float(d.mean()), "lo": lo, "hi": hi, "n": len(probs)}


def summary(samples_by_problem):
    s = [x for v in samples_by_problem.values() for x in v]
    if not s:
        return None
    n_ok = sum(x["correct"] for x in s)
    tot = sum(x["n_gen_tokens"] for x in s)
    return {"n_problems": len(samples_by_problem), "n_samples": len(s), "acc": n_ok / len(s), "mean_tok": tot / len(s),
            "trunc": sum(x["truncated"] for x in s) / len(s), "tok_per_correct": tot / n_ok if n_ok else None}


def h4(samples_by_problem, top_frac=0.2):
    """H4 기술 통계: 중간 정답 후 최종 오답 비율(전체, 오답 중), 오답 집중도(상위 20% 문제의 오답 몫)."""
    s = [x for v in samples_by_problem.values() for x in v]
    if not s:
        return None
    flip = [x for x in s if x["reasoning_candidates_correct"] and not x["correct"]]
    wrong = [x for x in s if not x["correct"]]
    per = sorted((sum(not x["correct"] for x in v) for v in samples_by_problem.values()), reverse=True)
    k = max(1, math.ceil(top_frac * len(per)))
    return {"flip_rate_all": len(flip) / len(s), "flip_rate_wrong": len(flip) / len(wrong) if wrong else None,
            "n_flip": len(flip), "n_wrong": len(wrong),
            "top20_error_share": sum(per[:k]) / sum(per) if sum(per) else None,
            "per_problem_acc": sorted(float(np.mean([x["correct"] for x in v])) for v in samples_by_problem.values())}
