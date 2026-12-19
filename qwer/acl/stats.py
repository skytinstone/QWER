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
    """이전 H0 (Deviation 1 이후 탐색적 기술). 판정은 6.2 절 규칙(verdict_dev1, '증가 없음' = TOST)."""
    return (h0["d"] is not None and verdict_dev1(h0["r1q7"]) == "증가 있음" and verdict_dev1(h0["q4b"]) == "증가 없음"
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


# ---------------------------------------------------------------------------
# Deviation 1 (2026-12-18, docs/preregistration_acl.md 6절): 확증 검정(q4b MATH-500 2×2), TOST, 보조 길이 지표.

TOST_MARGIN = math.log(1.1)
SHARE_MIN_CTIR = 0.05     # 루프·잘림 몫은 전체 CTIR 이 5% 이상일 때만 보고 (분모가 0 근처면 의미 없음)
COMMON_MIN = 200          # (H.3, 기록용) 이제 쌍 집합은 항상 계산한다(B2). 공통 집합이 이보다 작으면 보고서에 경고
HOLM_ALPHA = 0.05


def ci90(values):
    """90% 백분위 구간: 정렬 후 0부터 센 인덱스 ceil(0.05B)-1, ceil(0.95B)-1 (B=10,000 → 499, 9,499). 보완 H.1."""
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    return float(v[int(math.ceil(0.05 * n)) - 1]), float(v[int(math.ceil(0.95 * n)) - 1])


def tost_no_inflation(lo90, hi90, margin=TOST_MARGIN):
    """TOST '증가 없음': L 의 90% CI 가 닫힌 구간 [-log 1.1, log 1.1] 안."""
    return lo90 >= -margin - 1e-12 and hi90 <= margin + 1e-12


def verdict_dev1(res, threshold=INFLATION):
    """Deviation 1 판정: '증가 있음'(기존 규칙) / '증가 없음'(TOST) / '판정 불가'. res 에 boots 가 있어야 한다."""
    if res is None or res.get("L") is None:
        return "판정 불가"
    if excludes_zero(res["lo"], res["hi"]) and math.exp(res["L"]) - 1 >= threshold - 1e-12:
        return "증가 있음"
    lo90, hi90 = ci90(res["boots"])
    if tost_no_inflation(lo90, hi90):
        return "증가 없음"
    return "판정 불가"


def boot_p(boots):
    """부트스트랩 양측 p = min(1, 2·min(#{b≤0}+1, #{b≥0}+1)/(B+1)). |b| ≤ 1e-12 는 0 으로 본다."""
    b = np.asarray(boots, dtype=float)
    b = np.where(np.abs(b) <= 1e-12, 0.0, b)  # 부동소수점 잔차(예: log 들의 합이 정확히 0 이어야 할 때)를 0 으로
    k = min(int((b <= 0).sum()) + 1, int((b >= 0).sum()) + 1)
    return min(1.0, 2 * k / (len(b) + 1))


def holm(pvals, alpha=HOLM_ALPHA):
    """Holm 단계 하강. 반환: 각 p 의 기각 여부(입력 순서). 같은 p 는 입력 순서로 정렬."""
    order = sorted(range(len(pvals)), key=lambda i: (pvals[i], i))
    m, rej = len(pvals), [False] * len(pvals)
    for r, i in enumerate(order):
        if pvals[i] <= alpha / (m - r):
            rej[i] = True
        else:
            break
    return rej


def contrast(conds, terms, seed=SEED, b=B):
    """일반 대비: sum_k coef_k · L(conds[ci_k], conds[bi_k]). terms = [(coef, ci, bi), ...].
    conds 모두에서 정답 샘플이 있는 공통 문제 집합에서 계산하고, 그 집합 단위 대응 부트스트랩(시드 0)."""
    probs, T = t_table(*conds)
    if len(probs) < MIN_PROBLEMS:
        return {"est": None, "lo": None, "hi": None, "p": None, "n": len(probs), "boots": None}
    idx = boot_index(len(probs), np.random.default_rng(seed), b)
    est = float(sum(c * _L(T[i], T[j]) for c, i, j in terms))
    boots = sum(c * _L(T[i][idx], T[j][idx]) for c, i, j in terms)
    lo, hi = ci(boots)
    return {"est": est, "lo": lo, "hi": hi, "p": boot_p(boots), "n": len(probs), "boots": boots}


_SIX = ("bf_s", "bf_g", "self_s", "self_g", "wiki_s", "wiki_g")
_BS, _BG, _SS, _SG, _WS, _WG = range(6)
TERMS6 = {"D": [(1, _SG, _BG), (-1, _SS, _BS)], "C": [(1, _WS, _BS), (-1, _SS, _BS)],
          "I": [(1, _WG, _BG), (-1, _WS, _BS), (-1, _SG, _BG), (1, _SS, _BS)]}
# 대비별 쌍 집합: 그 대비에 들어가는 셀만 (I 는 6셀 전부라 공통 집합과 같다)
PAIRWISE = {"D": (("bf_s", "bf_g", "self_s", "self_g"), [(1, 3, 1), (-1, 2, 0)]),
            "C": (("bf_s", "self_s", "wiki_s"), [(1, 2, 0), (-1, 1, 0)])}


def _holm_block(block):
    ps = [block[k]["p"] for k in ("D", "C", "I")]
    ok = all(p is not None for p in ps)   # 하나라도 계산 못 하면(문제 < 5) 그 방식은 Holm 을 하지 않는다
    for k, r in zip(("D", "C", "I"), holm(ps) if ok else [None] * 3):
        block[k]["holm_reject"] = r
    block["holm_done"] = ok


def _family(c, fn):
    """같은 D, C, I 를 공통 6셀 집합과 대비별 집합에서 (각 방식 안에서 Holm). fn = contrast 또는 contrast_ctir."""
    six = [c[k] for k in _SIX]
    out = {"common6": {k: fn(six, t) for k, t in TERMS6.items()}}
    pw = {k: fn([c[x] for x in cells], t) for k, (cells, t) in PAIRWISE.items()}
    pw["I"] = dict(out["common6"]["I"])   # 복사: 같은 dict 이면 쌍 집합 Holm 이 공통 집합의 holm_reject 를 덮어쓴다
    out["pairwise"] = pw
    out["n_common6"] = out["common6"]["D"]["n"]
    for m in ("common6", "pairwise"):
        _holm_block(out[m])
    out["methods"] = ["common6", "pairwise"]
    if out["common6"]["holm_done"] and out["pairwise"]["holm_done"]:
        out["agree"] = all(out["common6"][k]["holm_reject"] == out["pairwise"][k]["holm_reject"] for k in ("D", "C", "I"))
    return out


CELL_TERMS = {"self_s": [(1, _SS, _BS)], "self_g": [(1, _SG, _BG)], "wiki_s": [(1, _WS, _BS)], "wiki_g": [(1, _WG, _BG)]}


def cell_effects(c):
    """2×2 그림용: 양자화 셀 4개 각각의 BF16(같은 디코딩) 대비 log 비를 공통 6셀 집합에서 (L 척도, CTIR 척도).
    같은 집합·같은 부트스트랩 인덱스라 D, C, I 는 이 값들의 차(합)와 정확히 같다."""
    six = [c[k] for k in _SIX]
    return {"L": {k: contrast(six, t) for k, t in CELL_TERMS.items()},
            "ctir": {k: contrast_ctir(six, t) for k, t in CELL_TERMS.items()}}


def confirmatory(c):
    """확증 검정 3개(L 척도). c = dict(bf_s, bf_g, self_s, self_g, wiki_s, wiki_g) → 각 {pid: samples}.
    공통 6셀 집합(주)과 대비별 쌍 집합(D 4셀, C 3셀, I 6셀) 모두 계산한다(담당자 결정 B2: 집합 일치 규칙에 둘 다 필요.
    이전에는 공통 집합이 COMMON_MIN 미만일 때만 쌍 집합을 계산했다). 각 방식 안에서 세 p 에 Holm(α=0.05)."""
    return _family(c, contrast)


def _mean_tokens(samples, keep=None):
    t = [s["n_gen_tokens"] for s in samples if keep is None or keep(s)]
    return sum(t) / len(t) if t else None


def _positive(x):
    return x is not None and x > 0


def _paired_means(cond, base, keep=None):
    """두 조건 모두 평균 토큰이 양수인 문제만 (0토큰 출력만 있는 문제는 비율을 정의할 수 없어 뺀다)."""
    probs = sorted(p for p in set(cond) & set(base)
                   if _positive(_mean_tokens(cond[p], keep)) and _positive(_mean_tokens(base[p], keep)))
    return probs, np.array([[_mean_tokens(cond[p], keep) for p in probs], [_mean_tokens(base[p], keep) for p in probs]],
                           dtype=float).reshape(2, len(probs))


def ctir(cond, base, keep=None, seed=SEED, b=B):
    """CTIR 식 비율(Lian et al.): 전체 샘플 평균 토큰 비율 - 1 = mean_p m_c(p) / mean_p m_b(p) - 1
    (m(p) = 문제 p 의 샘플 평균; 문제당 샘플 수가 같으면 전체 샘플 평균과 같다). keep 으로 샘플을 거를 수 있다."""
    probs, M = _paired_means(cond, base, keep)
    if not probs:
        return {"ctir": None, "lo": None, "hi": None, "n": 0}
    idx = boot_index(len(probs), np.random.default_rng(seed), b)
    boots = M[0][idx].mean(axis=1) / M[1][idx].mean(axis=1) - 1
    lo, hi = ci(boots)
    return {"ctir": float(M[0].mean() / M[1].mean() - 1), "lo": lo, "hi": hi, "n": len(probs)}


def problem_log_ratio(cond, base, seed=SEED, b=B):
    """문제별 전체 샘플 평균 토큰의 log 비율의 평균 (문제 가중; 보완 C.2 의 '제한 평균'을 대신하는 정의)."""
    probs, M = _paired_means(cond, base)
    if not probs:
        return {"est": None, "lo": None, "hi": None, "n": 0}
    r = np.log(M[0] / M[1])
    lo, hi = ci(r[boot_index(len(probs), np.random.default_rng(seed), b)].mean(axis=1))
    return {"est": float(r.mean()), "lo": lo, "hi": hi, "n": len(probs)}


def rate(samples_by_problem, key):
    s = [x for v in samples_by_problem.values() for x in v]
    vals = [x[key] for x in s if key in x and x[key] is not None]
    return sum(bool(v) for v in vals) / len(vals) if vals and len(vals) == len(s) else None


def paired_rate_diff(cond, base, key, seed=SEED, b=B):
    """문제별 평균 rate(key) 의 차(cond - base)와 95% 구간 (truncated, loop 등). key 가 없는 레코드가 있으면 None."""
    probs = sorted(set(cond) & set(base))
    if not probs or any(key not in s for p in probs for s in cond[p] + base[p]):
        return {"diff": None, "lo": None, "hi": None, "n": 0}
    d = np.array([np.mean([bool(s[key]) for s in cond[p]]) - np.mean([bool(s[key]) for s in base[p]]) for p in probs])
    lo, hi = ci(d[boot_index(len(probs), np.random.default_rng(seed), b)].mean(axis=1))
    return {"diff": float(d.mean()), "lo": lo, "hi": hi, "n": len(probs)}


def km_curve(samples_by_problem):
    """Kaplan-Meier 생존 곡선 S(t) = P(길이 > t). 잘린 샘플은 그 길이에서 censored. 반환 (시각 리스트, S 리스트), 계단 시작은 (0, 1)."""
    s = [x for v in samples_by_problem.values() for x in v]
    ts, ss = [0], [1.0]
    if not s:
        return ts, ss
    by_t = {}
    for x in s:
        by_t.setdefault(x["n_gen_tokens"], [0, 0])[1 if x["truncated"] else 0] += 1
    surv, n_risk = 1.0, len(s)
    for t in sorted(by_t):
        d, c = by_t[t]
        if d:
            surv *= 1 - d / n_risk
            ts.append(t)
            ss.append(surv)
        n_risk -= d + c
    return ts, ss


def outcome_shares(samples_by_problem):
    """샘플 비율: 잘림(루프 여부 무관), 루프지만 잘리지 않음, 그 밖(정상 종료). loop 기록이 없으면 None."""
    s = [x for v in samples_by_problem.values() for x in v]
    if not s or any("loop" not in x for x in s):
        return None
    n = len(s)
    tr = sum(bool(x["truncated"]) for x in s)
    lp = sum(bool(x["loop"]) and not x["truncated"] for x in s)
    return {"truncated": tr / n, "loop_only": lp / n, "clean": (n - tr - lp) / n, "n": n}


def km_median(samples_by_problem):
    """Kaplan-Meier 중앙값: 잘린 샘플(truncated)을 그 길이에서 censored 로. S(t) ≤ 0.5 가 되는 가장 작은 사건 시각.
    도달하지 않으면 None (보고서에는 '≥ 상한')."""
    s = [x for v in samples_by_problem.values() for x in v]
    if not s:
        return None
    surv, n_risk = 1.0, len(s)
    by_t = {}
    for x in s:
        by_t.setdefault(x["n_gen_tokens"], [0, 0])[0 if not x["truncated"] else 1] += 1
    for t in sorted(by_t):
        d, c = by_t[t]
        if d:
            surv *= 1 - d / n_risk
            if surv <= 0.5 + 1e-12:
                return float(t)
        n_risk -= d + c
    return None


def problem_median_ratio(cond, base):
    """문제별 (조건 샘플 중앙값 / 기준 샘플 중앙값) 의 문제 간 중앙값."""
    probs = sorted(set(cond) & set(base))
    if not probs:
        return None
    r = [np.median([s["n_gen_tokens"] for s in cond[p]]) / np.median([s["n_gen_tokens"] for s in base[p]]) for p in probs
         if np.median([s["n_gen_tokens"] for s in base[p]]) > 0]
    return float(np.median(r)) if r else None


def loop_decomposition(cond, base, seed=SEED, b=B):
    """CTIR 을 (a) 전체 샘플, (b) loop=0 이고 잘리지 않은 샘플로 계산하고, 증가분 중 루프·비종료 몫
    share = (CTIR_a - CTIR_b) / CTIR_a (CTIR_a > 0 일 때만). loop 기록이 없는 셀은 None.
    L 은 정답 샘플만 쓰므로 분해 대상이 아니다(보완 검토 4)."""
    if rate(cond, "loop") is None or rate(base, "loop") is None:
        return None
    clean = lambda s: not s["loop"] and not s["truncated"]  # noqa: E731
    # 두 CTIR 을 같은 문제 집합(두 조건 모두 깨끗한 샘플이 있는 문제)에서 계산한다
    keep = sorted(p for p in set(cond) & set(base) if _positive(_mean_tokens(cond[p], clean))
                  and _positive(_mean_tokens(base[p], clean)))
    sub = lambda d: {p: d[p] for p in keep}  # noqa: E731
    a = ctir(sub(cond), sub(base), seed=seed, b=b)
    cl = ctir(sub(cond), sub(base), keep=clean, seed=seed, b=b)
    share = None
    # 문제당 샘플이 하나뿐이면 keep 에는 두 조건 모두 깨끗한 문제만 남아 all == clean, 몫이 구조적으로 0 이 된다.
    # 이때는 몫을 정의하지 않는다(None). 2026-12-19 결정 기록 참고.
    multi = any(len(cond[p]) > 1 or len(base[p]) > 1 for p in keep)
    if multi and a["ctir"] is not None and cl["ctir"] is not None and a["ctir"] >= SHARE_MIN_CTIR:
        share = (a["ctir"] - cl["ctir"]) / a["ctir"]   # 1 을 넘으면 깨끗한 샘플만으로는 오히려 짧아졌다는 뜻
    return {"all": a, "clean": cl, "share": share, "n": len(keep)}


def redline_loss(cond, base):
    """1샘플 벤치마크(MATH-500)의 손실률: 기준 정답 & 조건 오답인 문제 비율, 이득률은 반대."""
    probs = sorted(set(cond) & set(base))
    if not probs:
        return {"loss": None, "gain": None, "n": 0}
    rc = {p: np.mean([s["correct"] for s in cond[p]]) for p in probs}
    rb = {p: np.mean([s["correct"] for s in base[p]]) for p in probs}
    return {"loss": float(np.mean([rb[p] * (1 - rc[p]) for p in probs])),
            "gain": float(np.mean([(1 - rb[p]) * rc[p] for p in probs])), "n": len(probs)}


def contrast_ctir(conds, terms, seed=SEED, b=B):
    """CTIR 계열 대비 (탐색적): 각 항이 log(전체 샘플 평균 토큰 비) = log(1 + CTIR).
    conds 모두에 있는(평균 토큰이 양수인) 문제 집합에서, 그 집합 단위 대응 부트스트랩."""
    means = [{p: _mean_tokens(v) for p, v in c.items()} for c in conds]
    probs = sorted(set.intersection(*[{p for p, m in d.items() if _positive(m)} for d in means]))
    if len(probs) < MIN_PROBLEMS:
        return {"est": None, "lo": None, "hi": None, "p": None, "n": len(probs), "boots": None}
    M = np.array([[d[p] for p in probs] for d in means], dtype=float)
    idx = boot_index(len(probs), np.random.default_rng(seed), b)
    est = float(sum(c * _L(M[i], M[j]) for c, i, j in terms))
    boots = sum(c * _L(M[i][idx], M[j][idx]) for c, i, j in terms)
    lo, hi = ci(boots)
    return {"est": est, "lo": lo, "hi": hi, "p": boot_p(boots), "n": len(probs), "boots": boots}


def confirmatory_ctir(c):
    """핵심 2차 지표(담당자 결정 B1): 같은 D, C, I 를 CTIR 척도(전체 샘플 평균 토큰의 log 비, 루프·잘림 포함)로.
    L 과 따로 Holm(가족 3개). 공통 집합 = 6셀 모두 평균 토큰이 양수인 문제, 대비별 집합도 계산."""
    return _family(c, contrast_ctir)


# ---------------------------------------------------------------------------
# 담당자 결정 B2·B6 (2026-12-18, 결과 확인 전): 효과 인정과 해석 규칙.

FLOOR_DECODINGS = {"D": ("samp", "greedy"), "C": ("samp",), "I": ("samp", "greedy")}  # 대비에 들어가는 디코딩
ACCEPTED, NOT_SIG, BELOW_FLOOR, SET_DISAGREE, NO_FLOOR, NA = "인정", "비유의", "잡음 이하", "불일치(집합)", "잡음 바닥 미확인", "계산 불가"


def noise_floor_value(res_L=None, res_ctir=None):
    """BF16 반복(rep2) 대 BF16 의 크기: L 은 |L|, CTIR 은 |log(1+CTIR)| (대비와 같은 log 척도)."""
    out = {"L": None, "ctir": None}
    if res_L and res_L.get("L") is not None:
        out["L"] = abs(res_L["L"])
    if res_ctir and res_ctir.get("ctir") is not None and res_ctir["ctir"] > -1:
        out["ctir"] = abs(math.log1p(res_ctir["ctir"]))
    return out


def contrast_floor(k, floors):
    """대비 k 의 잡음 바닥: 대비에 들어가는 디코딩들의 잡음 바닥 중 큰 값(D·I 는 samp·greedy 둘 다, C 는 samp).
    floors = {"samp": x, "greedy": y} (없으면 None) → 하나라도 없으면 None."""
    vals = [floors.get(d) for d in FLOOR_DECODINGS[k]]
    return None if any(v is None for v in vals) else max(vals)


def _sign(x):
    return 0 if x is None or x == 0 else (1 if x > 0 else -1)


def effect_status(fam, k, floor):
    """대비 하나의 판정(B2 효과 인정 조건): (a) 공통 6셀 집합에서 Holm 후 유의 (c 와 같음),
    (b) |점추정| > 잡음 바닥, 그리고 집합 일치: 대비별 집합의 Holm 결론(과 부호)이 다르면 '불일치(집합)'."""
    c, pw = fam["common6"][k], fam["pairwise"][k]
    out = {"est": c["est"], "sign": _sign(c["est"]), "floor": floor, "status": NA}
    rc, rp = c.get("holm_reject"), pw.get("holm_reject")
    if c["est"] is None or rc is None:
        return out
    if rp is not None and (rc != rp or (rc and _sign(pw["est"]) != out["sign"])):
        out["status"] = SET_DISAGREE
    elif not rc:
        out["status"] = NOT_SIG
    elif floor is None:
        out["status"] = NO_FLOOR
    elif abs(c["est"]) <= floor:
        out["status"] = BELOW_FLOOR
    else:
        out["status"] = ACCEPTED
    return out


def combine_metrics(sL, sC):
    """지표 일치(B2): 둘 다 인정·같은 부호 → 강함, 하나만 → 약함(그 지표), 둘 다 인정·부호 반대 → 불일치(지표), 주장 안 함."""
    aL, aC = sL["status"] == ACCEPTED, sC["status"] == ACCEPTED
    if aL and aC:
        if sL["sign"] == sC["sign"]:
            return {"claim": "강함", "sign": sL["sign"], "metric": "L+CTIR"}
        return {"claim": "불일치(지표)", "sign": 0, "metric": None}
    if aL:
        return {"claim": "약함", "sign": sL["sign"], "metric": "L"}
    if aC:
        return {"claim": "약함", "sign": sC["sign"], "metric": "CTIR"}
    return {"claim": "없음", "sign": 0, "metric": None}


def interpret(claims, tost_no_inflation_self_s=None):
    """해석표(B2). claims[k] = combine_metrics 결과. 반환: (요약 코드, 한국어 문장 목록)."""
    pos = {k: claims[k]["claim"] in ("강함", "약함") and claims[k]["sign"] > 0 for k in ("D", "C", "I")}
    neg = [k for k in ("D", "C", "I") if claims[k]["claim"] in ("강함", "약함") and claims[k]["sign"] < 0]
    notes = []
    if pos["D"] and pos["C"]:
        code = "both"
        notes.append("디코딩과 calibration 모두 기여")
        notes.append("상호작용 유의: 상호작용 서술" if claims["I"]["claim"] in ("강함", "약함")
                     else "I 는 주장하지 않음(비유의를 '상호작용 없음'으로 쓰지 않는다)")
    elif pos["D"]:
        code = "decoding"
        notes.append("디코딩 주도")
    elif pos["C"]:
        code = "calibration"
        notes.append("calibration 주도")
    else:
        code = "none_detected"
        notes.append("검출 불가 (D, C 모두 인정된 양의 효과 없음)")
        if tost_no_inflation_self_s:
            code = "no_inflation_recommended"
            notes.append("TOST 동등성 성립: 'q4b 권장 프로토콜(T=0.6, 자기 궤적 calibration)에서 증가 없음'으로 범위를 한정해 서술")
    if neg:
        notes.append("음의 방향으로 인정된 대비(해석표 밖, 그대로 보고): " + ", ".join(neg))
    for k in ("D", "C", "I"):
        if claims[k]["claim"] == "불일치(지표)":
            notes.append(f"{k}: L 과 CTIR 의 부호가 반대 → 불일치로 보고, 주장하지 않음")
    if code != "both" and claims["I"]["claim"] == "없음":
        notes.append("I 비유의는 '상호작용 없음'을 뜻하지 않는다(검정력 메모, decision_log)")
    return code, notes


def judgement(fam_L, fam_ctir, floors_L, floors_ctir, tost_self_s=None):
    """B2 전체: 대비별 (L 상태, CTIR 상태, 결합) + 해석. floors_* = {"samp": x|None, "greedy": y|None}."""
    out = {}
    for k in ("D", "C", "I"):
        sL = effect_status(fam_L, k, contrast_floor(k, floors_L))
        sC = effect_status(fam_ctir, k, contrast_floor(k, floors_ctir))
        out[k] = {"L": sL, "ctir": sC, **combine_metrics(sL, sC)}
    code, notes = interpret(out, tost_self_s)
    return {"contrasts": out, "code": code, "notes": notes}


def text_agreement(a, b, tokenize=None):
    """greedy 반복 일치(담당자 결정 B3): a, b = {(problem_id, sample_idx): text}. 공통 키에서
    완전 일치 비율, 첫 분기 위치(문자; tokenize 가 있으면 공통 접두어의 토큰 수 = 첫 분기 토큰 위치의 근사),
    첫 분기 위치 / 짧은 쪽 길이의 중앙값."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"n": 0, "identical": None, "div_char_median": None, "div_tok_median": None, "div_rel_median": None}
    same, chars, toks, rel = 0, [], [], []
    for k in keys:
        x, y = a[k], b[k]
        if x == y:
            same += 1
            continue
        n = min(len(x), len(y))
        i = next((j for j in range(n) if x[j] != y[j]), n)
        chars.append(i)
        rel.append(i / n if n else 0.0)
        if tokenize is not None:
            toks.append(len(tokenize(x[:i])))
    med = lambda v: float(np.median(v)) if v else None  # noqa: E731
    return {"n": len(keys), "identical": same / len(keys), "n_diverged": len(chars), "div_char_median": med(chars),
            "div_tok_median": med(toks), "div_rel_median": med(rel)}
