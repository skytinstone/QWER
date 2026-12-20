"""평가 결과(jsonl) 분석: 요약, 문제 단위 짝 부트스트랩, 비용 분해, Holm 보정. torch 없이 돈다.

레코드 형식: 한 줄 = {"key": 문제 ID, "samples": [{"ok", "ntok", "trunc", ...}, ...]}.
부트스트랩은 cl._paired 와 같은 절차다(문제를 복원 추출, seed 0, 2000회, 2.5/97.5 백분위).

비용 분해: 해결한 문제당 토큰 C = T / a (T 는 샘플당 평균 토큰, a 는 정확도)이므로
    ln(C_q / C_b) = ln(T_q / T_b) + ln(a_b / a_q)
                    (길이 몫)        (정확도 몫)
양자화 손상이 "더 길게 생각해서"인지 "더 자주 틀려서"인지를 한 척도에서 나눠 보인다.
"""
import json
import math
import random
import statistics

B, SEED = 2000, 0


def load(path):
    """{문제 ID: 샘플 목록}. 쓰다가 끊긴 마지막 줄은 건너뛴다."""
    out = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out[r["key"]] = r["samples"]
    except FileNotFoundError:
        pass
    return out


def pool(*recs):
    """여러 벤치마크를 하나의 문제 집합으로 합친다(ID 는 벤치마크 접두어로 겹치지 않음)."""
    out = {}
    for r in recs:
        overlap = set(out) & set(r)
        if overlap:
            raise ValueError(f"문제 ID 중복: {sorted(overlap)[:3]}")
        out.update(r)
    return out


def summary(recs):
    s = [x for v in recs.values() for x in v]
    if not s:
        return None
    n_ok = sum(x["ok"] for x in s)
    tot = sum(x["ntok"] for x in s)
    return {"n_problems": len(recs), "n": len(s), "acc": 100 * n_ok / len(s), "mean_tok": tot / len(s),
            "trunc": 100 * sum(x["trunc"] for x in s) / len(s), "tok_per_correct": tot / n_ok if n_ok else None,
            "mean_tok_correct": statistics.mean(x["ntok"] for x in s if x["ok"]) if n_ok else None}


def _means(recs, field):
    return {k: statistics.mean(float(x[field]) for x in v) for k, v in recs.items()}


def _boot_idx(n, seed=SEED, b=B):
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(b)]


def _ci(values):
    v = sorted(values)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def _p(values, null=0.0):
    """양측 부트스트랩 p 값: 2 * min(P(d <= 0), P(d >= 0)), 1 이하로 자름."""
    lo = sum(v <= null for v in values) / len(values)
    hi = sum(v >= null for v in values) / len(values)
    return min(1.0, 2 * min(lo, hi))


def paired(a, b, field="ok", seed=SEED):
    """a - b 의 문제 단위 평균 차와 95% 구간, p 값. 정확도(ok)는 비율이므로 100 을 곱하면 pt."""
    x, y = _means(a, field), _means(b, field)
    keys = sorted(set(x) & set(y))
    if not keys:
        return None
    d = [x[k] - y[k] for k in keys]
    boots = [statistics.mean(d[i] for i in idx) for idx in _boot_idx(len(d), seed)]
    lo, hi = _ci(boots)
    return {"diff": statistics.mean(d), "lo": lo, "hi": hi, "p": _p(boots), "n_problems": len(keys)}


def _cost_terms(a, b, keys):
    """주어진 문제 목록(중복 허용)에서 ln 비용비, 길이 몫, 정확도 몫."""
    def agg(r):
        s = [x for k in keys for x in r[k]]
        return sum(x["ntok"] for x in s) / len(s), sum(x["ok"] for x in s) / len(s)

    tq, aq = agg(a)
    tb, ab = agg(b)
    if aq == 0 or ab == 0:
        return None
    length, accuracy = math.log(tq / tb), math.log(ab / aq)
    return {"total": length + accuracy, "length": length, "accuracy": accuracy}


def decompose(a, b, seed=SEED):
    """a(양자화)의 해결 문제당 토큰이 b(기준)보다 얼마나 늘었는지와 그중 길이·정확도 몫. 각 항에 95% 구간."""
    keys = sorted(set(a) & set(b))
    point = _cost_terms(a, b, keys)
    if point is None:
        return None
    boots = [t for idx in _boot_idx(len(keys), seed) if (t := _cost_terms(a, b, [keys[i] for i in idx]))]
    out = {"n_problems": len(keys), "n_boot_valid": len(boots)}
    for k in ("total", "length", "accuracy"):
        lo, hi = _ci([t[k] for t in boots])
        out[k] = {"value": point[k], "lo": lo, "hi": hi}
    out["cost_ratio"] = math.exp(point["total"])
    out["length_share"] = point["length"] / point["total"] if abs(point["total"]) > 1e-9 else None
    return out


def by_field(recs, problems, field="level"):
    """problems: {ID: 문제 레코드}. field 값(예: MATH 난이도 1..5)별 요약."""
    groups = {}
    for k, v in recs.items():
        g = (problems.get(k) or {}).get(field)
        if g is not None:
            groups.setdefault(g, {})[k] = v
    return {g: summary(r) for g, r in sorted(groups.items())}


def holm(pvals):
    """{이름: p} → {이름: Holm 보정 p}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def macro(sets, field="ok"):
    """벤치마크별 평균의 평균 (표의 'Average'). sets: {벤치마크: 레코드}."""
    vals = [statistics.mean(_means(r, field).values()) for r in sets.values() if r]
    return statistics.mean(vals) if vals else None


def paired_macro(a, b, field="ok", seed=SEED):
    """벤치마크별 평균의 평균에 대한 a - b 짝 부트스트랩. 벤치마크 안에서 문제를 복원 추출한다(층화).
    a, b: {벤치마크: 레코드}. 문제가 많은 벤치마크(MATH-500)가 평균을 좌우하지 않게 한다."""
    diffs = {}
    for k in sorted(set(a) & set(b)):
        x, y = _means(a[k], field), _means(b[k], field)
        keys = sorted(set(x) & set(y))
        if keys:
            diffs[k] = [x[p] - y[p] for p in keys]
    if not diffs:
        return None
    rng = random.Random(seed)
    boots = []
    for _ in range(B):
        boots.append(statistics.mean(statistics.mean(d[rng.randrange(len(d))] for _ in range(len(d)))
                                     for d in diffs.values()))
    lo, hi = _ci(boots)
    return {"diff": statistics.mean(statistics.mean(d) for d in diffs.values()), "lo": lo, "hi": hi, "p": _p(boots),
            "benchmarks": sorted(diffs), "n_problems": sum(len(d) for d in diffs.values())}


def merge_samples(*recs):
    """같은 문제의 샘플을 합친다(예: 무작위 층 선택 시드 3개를 한 기준선으로)."""
    out = {}
    for r in recs:
        for k, v in r.items():
            out.setdefault(k, []).extend(v)
    return out
