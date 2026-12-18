"""Redline 식 손실 위험: 손계산(n=20) 일치, 반분할 결정성, Redline 공개 구현과 교차 검증, 가짜 결과로 끝까지 실행."""
import math

import numpy as np
import pytest

pytest.importorskip("scipy")
import acl_risk as K  # noqa: E402


def _binom_cdf(v, n, a):
    return sum(math.comb(n, k) * a ** k * (1 - a) ** (n - k) for k in range(v + 1))


# n = 20 문제. 기준은 앞 15문제 정답. 후보 A: 기준 정답 중 2문제 틀림(손실 2), 기준 오답 중 1문제 맞힘(이득 1).
REF = np.array([1] * 15 + [0] * 5, dtype=bool)
CAND_A = REF.copy()
CAND_A[[0, 1]] = False
CAND_A[15] = True
CAND_B = REF.copy()
CAND_B[:5] = False


def test_hand_counts():
    loss = REF[None] & ~np.stack([CAND_A, CAND_B])
    gain = ~REF[None] & np.stack([CAND_A, CAND_B])
    assert loss.sum(1).tolist() == [2, 5] and gain.sum(1).tolist() == [1, 0]


def test_pvalue_hand():
    # P[Bin(20, 0.1) <= 2] = 0.9^20 + 20·0.1·0.9^19 + 190·0.01·0.9^18 = 0.676927...
    assert K.pvalue(2, 20, 0.10) == pytest.approx(0.9 ** 20 + 2 * 0.9 ** 19 + 1.9 * 0.9 ** 18, rel=1e-12)
    assert K.pvalue(2, 20, 0.10) == pytest.approx(0.6769268, abs=1e-6)
    assert K.pvalue(0, 20, 0.20) == pytest.approx(0.8 ** 20, rel=1e-12)


def test_cp_upper_hand():
    u = K.cp_upper(2, 20)
    assert _binom_cdf(2, 20, u) == pytest.approx(0.05, abs=1e-9)  # 정의: P[Bin(20,u) <= 2] = 1 - 0.95
    assert u == pytest.approx(0.2826, abs=1e-4)
    assert K.cp_upper(0, 20) == pytest.approx(1 - 0.05 ** (1 / 20), rel=1e-9)  # V=0 닫힌 꼴
    assert K.cp_upper(20, 20) == 1.0


def test_holm_hand():
    assert K.holm([0.01, 0.04, 0.03]).tolist() == [True, True, True]      # 0.01≤δ/3, 0.03≤δ/2, 0.04≤δ
    assert K.holm([0.04, 0.2, 0.034]).tolist() == [False, False, False]   # 최소 0.034 > 0.0333 에서 멈춤
    assert K.holm([0.05, 0.2]).tolist() == [True, False]                  # 0.05 = δ/2 경계는 통과(≤)
    assert K.holm([0.02, 0.09, 0.2]).tolist() == [True, False, False]     # 0.09 > δ/2 에서 멈춤


def test_certify_n20():
    # α=0.20, V=(0, 5): p = (0.8^20 = 0.0115, P[Bin(20,0.2)≤5] = 0.804) → Holm δ=0.1: 첫째만 통과
    p, ok = K.certify([0, 5], 20, 0.20)
    assert p[0] == pytest.approx(0.8 ** 20) and p[1] == pytest.approx(_binom_cdf(5, 20, 0.2))
    assert ok.tolist() == [True, False]
    # α=0.10 에서는 손실 2 도 통과 못 함 (p = 0.677)
    assert K.certify([2], 20, 0.10)[1].tolist() == [False]


def test_choose_smallest_bits():
    assert K.choose([True, True, True], [4, 3, 3], [0, 5, 2]) == 2      # 3비트 둘 중 V 작은 쪽
    assert K.choose([True, False, True], [4, 3, 4], [1, 0, 1]) == 0     # 같으면 입력 순서
    assert K.choose([False, False], [3, 4], [0, 0]) is None


def _loss(seed=0, m=3, n=500, rates=(0.02, 0.06, 0.15)):
    rng = np.random.default_rng(seed)
    return np.stack([rng.random(n) < r for r in rates[:m]])


def test_split_half_deterministic():
    loss = _loss()
    a = K.split_half(loss, [4, 3, 3], 0.10, reps=200)
    b = K.split_half(loss, [4, 3, 3], 0.10, reps=200)
    assert a == b
    assert a["n_selected"] + a["n_none"] == 200
    assert K.split_half(loss, [4, 3, 3], 0.10, reps=200, seed=1)["chosen"] != a["chosen"]


def test_cross_check_redline():
    """Redline 공개 구현(github.com/js-lee-AI/Redline, MIT)과 같은 입력에서 p 값·Holm·손실 수가 같은지.
    코드는 복사하지 않고 설치된 패키지를 불러 결과만 비교한다. 없으면 건너뛴다."""
    core = pytest.importorskip("redline.core")
    rng = np.random.default_rng(7)
    for n, m in ((20, 3), (250, 4), (500, 6)):
        for alpha in (0.05, 0.10):
            V = rng.integers(0, n // 5, size=m)
            ours = [K.pvalue(int(v), n, alpha) for v in V]
            assert np.allclose(ours, core.pvalues(V, n, alpha), rtol=0, atol=1e-15)
            assert K.holm(ours, 0.10).tolist() == core.holm(ours, 0.10).tolist()
    # select(): 기준 행 포함 정답 행렬 → 손실 수 k 와 Holm 결과 비교 (Redline 은 기준도 후보로 넣는다)
    correct = np.stack([REF, CAND_A, CAND_B, REF])
    sel = core.select(correct, cost=[1.0, 2.0, 3.0, 1.5], reference=0, alpha=0.20, delta=0.10)
    V = (REF[None] & ~correct).sum(1)
    assert sel.violations.tolist() == V.tolist() == [0, 2, 5, 0]
    p, ok = K.certify(V.tolist(), 20, 0.20)
    assert np.allclose(p, sel.pvalues) and ok.tolist() == sel.valid.tolist()


def test_risk_report_runs(tmp_path):
    from .test_report import _fake

    res, out = tmp_path / "acl", tmp_path / "out"
    _fake(res, n_prob=40)
    r = K.run(res, out, allow_incomplete=True, reps=50)
    assert r["report"].exists()
    for t in ("risk_math500", "risk_split", "risk_aime"):
        assert (out / "tables" / f"{t}.tex").exists()
    assert set(r["res"]["math500"]) == {"q4b", "r1q7", "q4h", "r1q1", "q3r1"}  # 5절 규칙: samp×math500 양자화 셀이 있는 모든 모델
    # 사전 등록 5절 규칙(samp × math500 셀이 있는 모든 양자화 구성): Deviation 1 로 W3-wiki samp MATH-500 셀이 생겨 후보에 들어간다
    assert sorted(r["res"]["math500"]["q4b"]["labels"]) == ["w3_cl", "w3_self", "w3_wiki", "w4_self"]
    assert sorted(r["res"]["math500"]["r1q7"]["labels"]) == ["w3_numina", "w3_self", "w4_self"]
    K.run(tmp_path / "none", tmp_path / "out2")  # 결과가 없어도 돈다
