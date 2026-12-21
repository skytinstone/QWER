"""부트스트랩 결정성, L 손계산, 판정 경계값."""
import math

import numpy as np
import pytest

from calibinfl.acl import stats as S


def _s(pid, idx, ok, tok, trunc=False, cand=False):
    return {"problem_id": pid, "sample_idx": idx, "correct": ok, "n_gen_tokens": tok, "truncated": trunc,
            "reasoning_candidates_correct": cand}


COND = S.group([_s("A", 0, True, 100), _s("A", 1, True, 200), _s("A", 2, False, 9999), _s("B", 0, True, 300),
                _s("C", 0, False, 50)])
BASE = S.group([_s("A", 0, True, 100), _s("B", 0, True, 200), _s("C", 0, True, 70)])


def test_t_table_hand():
    probs, T = S.t_table(COND, BASE)
    assert probs == ["A", "B"]  # C 는 조건 쪽 정답이 없어 P* 에서 빠진다
    assert T.tolist() == [[150.0, 300.0], [100.0, 200.0]]


def test_L_hand_example(monkeypatch):
    monkeypatch.setattr(S, "MIN_PROBLEMS", 1)
    r = S.length_L(COND, BASE, b=200)
    assert r["L"] == pytest.approx(math.log(1.5))  # (150+300)/2 ÷ (100+200)/2
    assert r["n"] == 2 and r["ratio"] == pytest.approx(1.5)


def _rand(seed, n=40, scale=1.0):
    rng = np.random.default_rng(seed)
    return S.group([_s(f"p{i}", k, True, int(1000 * scale * (1 + rng.random()))) for i in range(n) for k in range(2)])


def test_bootstrap_deterministic():
    c, b = _rand(1, scale=1.2), _rand(2)
    r1, r2 = S.length_L(c, b), S.length_L(c, b)
    assert (r1["lo"], r1["hi"]) == (r2["lo"], r2["hi"])
    assert len(r1["boots"]) == 10_000
    assert r1["lo"] <= r1["L"] <= r1["hi"]


def test_ci_indices():
    lo, hi = S.ci(np.arange(10_000))
    assert (lo, hi) == (250.0, 9749.0)


def test_min_problems():
    c = S.group([_s("A", 0, True, 100)])
    r = S.length_L(c, c)
    assert r["L"] is None and S.verdict(r) == "판정 불가"


@pytest.mark.parametrize("L,lo,hi,expected", [
    (math.log(1.10), 0.01, 0.2, "증가 있음"),           # 정확히 +10%
    (math.log(1.0999), 0.01, 0.2, "판정 불가"),          # 0 제외지만 10% 미만
    (math.log(1.10), 0.0, 0.2, "판정 불가"),             # 하한이 정확히 0: 0 포함으로 본다
    (0.02, 0.0, math.log(1.10), "판정 불가"),            # 0 포함, 상한 정확히 +10% → 엄격 부등호 불만족
    (0.02, 0.0, math.log(1.0999), "증가 없음"),          # 하한 0(포함) + 상한 < 10%
    (0.02, -0.03, 0.05, "증가 없음"),
    (-0.2, -0.3, -0.1, "판정 불가"),                     # 감소 (0 제외, 증가 아님)
    (0.3, 0.1, 0.5, "증가 있음"),
])
def test_verdict_boundaries(L, lo, hi, expected):
    assert S.verdict({"L": L, "lo": lo, "hi": hi}) == expected


def test_excludes_zero_strict():
    assert not S.excludes_zero(0.0, 1.0) and not S.excludes_zero(-1.0, 0.0)
    assert S.excludes_zero(1e-9, 1.0) and S.excludes_zero(-1.0, -1e-9)


def test_h0_and_delta():
    qb, qc = _rand(3), _rand(4)
    rb, rc = _rand(5), _rand(6, scale=1.6)
    h0 = S.h0_difference(qc, qb, rc, rb)
    assert h0["d"] == pytest.approx(h0["r1q7"]["L"] - h0["q4b"]["L"])
    again = S.h0_difference(qc, qb, rc, rb)
    assert (h0["lo"], h0["hi"]) == (again["lo"], again["hi"])
    d = S.delta_L(rc, rb, qc, qb)
    assert d["dL"] is not None and d["lo"] <= d["dL"] <= d["hi"]


def test_h4_stats():
    g = S.group([_s("A", 0, False, 1, cand=True), _s("A", 1, False, 1), _s("B", 0, True, 1), _s("C", 0, False, 1)])
    h = S.h4(g)
    assert h["flip_rate_all"] == pytest.approx(1 / 4)
    assert h["flip_rate_wrong"] == pytest.approx(1 / 3)
    assert h["top20_error_share"] == pytest.approx(2 / 3)  # 상위 1문제(A) 가 오답 3개 중 2개
