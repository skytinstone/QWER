"""사후 메커니즘 분석: 텍스트 특징, probe 지표, 순위 상관과 분해."""
import math

import numpy as np
import pytest

from calibinfl.acl import probe, textfeat


def test_features_counts_reflection_and_segments():
    t = ("Let x=2. So y=4. Wait, that is wrong. Hmm, recompute.\n\nAlternatively, use z. "
         "I will wait for nothing awaits.\\boxed{3}</think>The answer is \\boxed{3}.")
    f = textfeat.features(t)
    assert f["has_end"] and f["think_chars"] == t.index("</think>")
    assert f["n_reflect"] == 4          # Wait, Hmm, Alternatively, wait (단어 경계: awaits 제외)
    assert f["n_seg"] == 1 + 3          # 문장·문단 머리: Wait, Hmm, Alternatively (문장 중간 wait 제외)
    assert f["n_boxed_think"] == 1


def test_features_without_end_uses_all_text():
    f = textfeat.features("But wait, let me double-check this. ok")
    assert not f["has_end"] and f["think_chars"] == len("But wait, let me double-check this. ok")
    assert f["n_reflect"] == 2 and f["n_seg"] == 2


def test_select_problems_is_fixed_and_independent_of_order():
    ids = [f"p{i}" for i in range(100)]
    a = probe.select_problems(ids, 10)
    assert a == probe.select_problems(list(reversed(ids)) + ids[:5], 10) and len(a) == 10


def test_token_metrics_zero_for_identical_and_positive_kl():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    lb = torch.log_softmax(torch.randn(6, 11, generator=g), -1)
    tgt = torch.tensor([1, 2, 3, 10, 0, 5])
    same = probe.token_metrics(lb, lb.clone(), tgt, end_id=10, end_pos=3)
    assert abs(same["kl_sum"]) < 1e-5 and same["top1_agree_sum"] == 6
    assert same["lp_end_b"] == pytest.approx(float(lb[3, 10]))
    lq = torch.log_softmax(torch.randn(6, 11, generator=g), -1)
    m = probe.token_metrics(lb, lq, tgt)
    assert m["kl_sum"] > 0 and m["lp_end_b"] is None
    assert m["nll_q_sum"] == pytest.approx(float(-lq[torch.arange(6), tgt].sum()), rel=1e-5)


def test_aggregate():
    rows = [{"kl": 0.1, "nll_b": 1.0, "nll_q": 1.2, "top1_agree": 0.9, "lp_end_b": -1.0, "lp_end_q": -2.0},
            {"kl": 0.3, "nll_b": 1.0, "nll_q": 1.4, "top1_agree": 0.7, "lp_end_b": None, "lp_end_q": None}]
    a = probe.aggregate(rows)
    assert a["kl"] == pytest.approx(0.2) and a["dnll"] == pytest.approx(0.3)
    assert a["top1_disagree"] == pytest.approx(0.2) and a["d_lp_end"] == -1.0 and a["n_end"] == 1


def test_spearman_and_perm():
    import acl_mech as M

    x = [1, 2, 3, 4, 5, 6]
    assert M.spearman(x, [2, 4, 6, 8, 10, 12]) == pytest.approx(1.0)
    assert M.spearman(x, x[::-1]) == pytest.approx(-1.0)
    assert list(M.ranks([3, 1, 3, 2])) == [2.5, 0.0, 2.5, 1.0]
    rho, p = M.perm_p(x, [1, 3, 2, 5, 4, 6], n=2000)
    assert rho > 0.8 and p < 0.05
    _, p2 = M.perm_p(x, [6, 5, 4, 3, 2, 1], n=2000)
    assert p2 > 0.9


def test_decompose_adds_up():
    import acl_mech as M

    def mk(chars, segs):
        return {f"p{i}": [{"correct": True, "think_chars": c, "n_seg": s, "n_reflect": s - 1, "truncated": False}]
                for i, (c, s) in enumerate(zip(chars, segs))}

    base = mk([100, 200, 300, 400, 500, 600], [2, 2, 3, 3, 4, 4])
    cond = mk([200, 400, 600, 800, 1000, 1200], [4, 4, 6, 6, 8, 8])  # 구간 수만 두 배
    d = M.decompose(cond, base, b=500)
    assert d["L_chars"][0] == pytest.approx(math.log(2))
    assert d["L_seg"][0] == pytest.approx(math.log(2))
    assert abs(d["L_seglen"][0]) < 1e-12
    assert d["L_chars"][0] == pytest.approx(d["L_seg"][0] + d["L_seglen"][0])
    assert np.isfinite(d["reflect_per_1k"][0])


def test_examples_select_median_and_segments():
    from calibinfl.acl import examples
    from calibinfl.acl.textfeat import features

    t = "Start.\nWait, check. Hmm, again.\nOkay, wait no.</think>ans"
    segs = examples.segments(examples.think(t))
    assert len(segs) == features(t)["n_seg"]
    assert "".join(segs) == examples.think(t)
    recs = lambda ids: [{"problem_id": p, "sample_idx": 0, "correct": True} for p in ids]  # noqa: E731
    base = {(p, 0): "x" * 10 + "</think>" for p in "abcd"}
    cond = {("a", 0): "x" * 5 + "</think>", ("b", 0): "x" * 20 + "</think>", ("c", 0): "x" * 40 + "</think>",
            ("d", 0): "x" * 30}   # d 는 </think> 없음 → 제외
    p, r, n = examples.select(recs("abcd"), recs("abcd"), cond, base)
    assert (p, n) == ("b", 3)
