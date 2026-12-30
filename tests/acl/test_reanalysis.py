"""사후 재분석(analysis/acl_reanalysis.py)과 본문 주 결과 표(analysis/acl_main_table.py)의 정의 확인: 합성 데이터."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]

import acl_main_table as MT  # noqa: E402
import acl_reanalysis as RA  # noqa: E402


def _T(n=80, k=5, self_shift=(0.0,) * 5, wiki_shift=(0.5,) * 5, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(1000, 5000, n)
    rows = [base] + [base * math.exp(s) for s in self_shift] + [base * math.exp(w) for w in wiki_shift]
    return np.array(rows)


def test_per_draw_contrast_and_mean():
    T = _T(self_shift=(-0.1, 0.0, 0.1, 0.0, 0.0), wiki_shift=(0.5, 0.6, 0.4, 0.5, 0.5))
    ls, lw = RA.per_draw(T)
    assert np.allclose(ls, [-0.1, 0, 0.1, 0, 0]) and np.allclose(lw, [0.5, 0.6, 0.4, 0.5, 0.5])
    assert abs((lw - ls).mean() - 0.5) < 1e-12


def test_two_stage_collapses_without_draw_variance():
    """draw 가 모두 같고 문제별 비가 일정하면 2단계 부트스트랩 값은 모두 참값."""
    T = _T()
    b = RA.two_stage(T, b=200)
    assert np.allclose(b, 0.5)


def test_two_stage_widens_with_draw_variance():
    flat = RA.two_stage(_T(), b=500)
    spread = RA.two_stage(_T(self_shift=(-0.2, 0.2, 0.0, 0.1, -0.1), wiki_shift=(0.3, 0.7, 0.5, 0.6, 0.4)), b=500)
    assert np.ptp(flat) < 1e-9 < np.ptp(spread)
    lo, hi = np.percentile(spread, [2.5, 97.5])
    assert lo < 0.5 < hi


def test_paired_variant_uses_same_draw_index():
    T = _T(self_shift=(0.1,) * 5, wiki_shift=(0.6,) * 5)
    assert np.allclose(RA.two_stage(T, b=100, paired=True), 0.5)


def _cell(lengths, correct=True, k=1):
    return {f"p{i}": [{"n_gen_tokens": int(n), "correct": correct, "truncated": False, "sample_idx": j}
                      for j in range(k)] for i, n in enumerate(lengths)}


def test_main_table_missing_cells_are_dashes_and_values_match():
    base = np.arange(100, 160) * 10
    cells = {MT.cid(None, "math500"): _cell(base), MT.cid("w3__self", "math500"): _cell(base * 1.2)}
    res = MT.compute(loader=lambda c: cells.get(c), b=200)
    # 완료 판정(acl_dev4.load)은 기대 샘플 수(500)를 요구하므로 60문제 합성 셀은 '미완료' → 모두 None
    assert all(v is None for v in res.values())
    tex = MT.write_tex(res)
    assert tex.count("--") >= 2 * len(MT.BENCHES) * len(MT.CONFIGS)


def test_main_table_formats_complete_cells(monkeypatch):
    base = np.arange(500) % 40 * 10 + 1000
    cells = {MT.cid(None, "math500"): _cell(base), MT.cid("w3__self", "math500"): _cell(base * 1.2)}
    monkeypatch.setattr(MT, "load", lambda c, loader=None: cells.get(c))
    res = MT.compute(b=200)
    r = res[("W3-self", "math500")]
    assert abs(r["L"] - math.log(1.2)) < 1e-3 and r["n"] == 500
    tex = MT.write_tex(res)
    assert "+20.0" in tex and "(1.2k)" in tex and res[("W4-wiki", "gsm8k")] is None


def test_lian_constants_mean():
    """Lian et al. 의 +48.7% 는 여섯 벤치마크 CTIR 의 단순 평균이다 (반올림 범위 안)."""
    assert abs(np.mean([v for _, _, v in RA.LIAN]) - RA.LIAN_MEAN) < 0.05


def test_macros_are_math_safe():
    """본문이 $\\bar C=\\drawCmean$ 처럼 수식 안에서도 쓰므로 매크로 값에 $ 가 없어야 한다 (\\ensuremath 사용)."""
    dr = {"n": 313, "C": [0.70, 0.57, 0.61, 0.48, 0.41], "C_mean": 0.553, "ci": (0.44, 0.67),
          "sd_self": 0.097, "sd_wiki": 0.057, "se_self": 0.027, "se_wiki": 0.042}
    out = RA.macros(dr, {"samp": 0.015, "greedy": 0.002}, None, None)
    assert "$" not in out
    assert r"\newcommand{\drawCmean}{\ensuremath{+0.55}}" in out
    assert r"\newcommand{\drawN}{313}" in out
