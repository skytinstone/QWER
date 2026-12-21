"""2차 확증 실험 분석(analysis/acl_study2.py)의 정의 확인: 합성 데이터."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]

import acl_study2 as T  # noqa: E402


def _cond(lengths, correct=True):
    return {f"p{i}": [{"n_gen_tokens": int(round(n)), "correct": correct, "truncated": False, "sample_idx": 0}]
            for i, n in enumerate(lengths)}


def test_slope_weights_are_least_squares():
    f = np.array([0, .25, .5, .75, 1])
    w = (f - f.mean()) / ((f - f.mean()) ** 2).sum()
    assert np.allclose(w, T.SLOPE)


def test_t2_recovers_linear_dose():
    rng = np.random.default_rng(1)
    base = rng.integers(1000, 5000, 60)
    dose = [_cond(base * np.exp(0.6 * f)) for f in (0, .25, .5, .75, 1)]
    r = T.t2(_cond(base), dose)
    assert abs(r["est"] - 0.6) < 2e-3 and r["n"] == 60   # 토큰 수 정수 반올림


def test_t1_is_wiki_minus_self():
    rng = np.random.default_rng(2)
    base = rng.integers(250, 1250, 40) * 4
    r = T.t1(_cond(base), _cond(base * 1.25), _cond(base * 1.5))
    assert abs(r["est"] - (np.log(1.5) - np.log(1.25))) < 1e-9


def test_t3_intersection_union_and_not_applicable():
    a = {"est": 0.3, "lo": 0.1, "hi": 0.5, "p": 0.001, "n": 50}
    b = {"est": 0.1, "lo": 0.0, "hi": 0.2, "p": 0.04, "n": 50}
    r = T.t3({"x": ("증가 있음", a), "y": ("증가 있음", b), "z": ("판정 불가", None)})
    assert r["est"] == 0.1 and r["p"] == 0.04 and r["cells"] == ["x", "y"]
    assert T.t3({"z": ("증가 없음", a)})["applicable"] is False


def test_decide_requires_positive_estimate():
    t = T.decide({"T1": {"est": 0.5, "p": 0.001}, "T2": {"est": -0.4, "p": 0.001}})
    assert t["T1"]["claim"] is True and t["T2"]["claim"] is False


def test_mix_counts():
    from calibinfl.acl.calib import mix_counts

    assert [mix_counts(f"mix{p}", 128) for p in (25, 50, 75)] == [(32, 96), (64, 64), (96, 32)]
