"""Deviation 7 (사전등록 12절): 합성 데이터 시험. 부등식, 층 합치기, 정확 순열 p, 쌍 일치도, 보류 문제 선택, 추론 구간,
H_s 수집(작은 Qwen3 모델, torch·transformers 가 있을 때만), (a)·(b) 판정 논리."""
import math

import numpy as np
import pytest

import acl_dev7 as D7
from calibinfl.acl import hessres as H

try:
    import torch
except Exception:  # noqa: BLE001  (torch 가 없거나 깨진 환경)
    torch = None
needs_torch = pytest.mark.skipif(torch is None, reason="torch 없음")


# ---------------------------------------------------------------- 부등식 (12.3)

def _psd(rng, d, rank):
    A = rng.standard_normal((d, rank))
    return A @ A.T


def test_bound_mixture():
    """H = f·Hs + (1−f)·Hw, Hs·Hw ⪰ 0 이면 tr(E Hs Eᵀ) ≤ tr(E H Eᵀ)/f."""
    rng = np.random.default_rng(0)
    for _ in range(2000):
        d = int(rng.integers(2, 24))
        Hs, Hw = _psd(rng, d, int(rng.integers(1, d + 1))), _psd(rng, d, int(rng.integers(1, d + 1)))
        f = float(rng.choice([1e-3, 0.25, 0.5, 0.75, 1.0, rng.uniform(1e-3, 1)]))
        E = rng.standard_normal((int(rng.integers(1, 6)), d))
        Hm = f * Hs + (1 - f) * Hw
        lhs, rhs = np.trace(E @ Hs @ E.T), np.trace(E @ Hm @ E.T) / f
        assert lhs <= rhs * (1 + 1e-9) + 1e-9


def test_bound_needs_psd():
    Hs = np.eye(2)
    Hw = -np.eye(2)
    E = np.ones((1, 2))
    f = 0.5
    assert np.trace(E @ Hs @ E.T) > np.trace(E @ (f * Hs + (1 - f) * Hw) @ E.T) / f


# ---------------------------------------------------------------- 층 합치기

@needs_torch
def test_layer_terms_and_aggregate():
    g = torch.Generator().manual_seed(0)
    terms = []
    manualN = manualD = 0.0
    for i in range(3):
        for k in H.KINDS:
            W = torch.randn(6, 8, generator=g)
            Q = W + 0.1 * torch.randn(6, 8, generator=g)
            X = torch.randn(40, 8, generator=g)
            Hm = X.T @ X / 40
            n, d = H.layer_terms(W, Q, Hm)
            E = (Q - W).double()
            assert n == pytest.approx(float(torch.trace(E @ Hm.double() @ E.T)), rel=1e-5)
            assert d == pytest.approx(float(torch.trace(W.double() @ Hm.double() @ W.double().T)), rel=1e-5)
            terms.append((i, k, n, d))
            manualN += n
            manualD += d
    agg = H.aggregate(terms)
    assert agg["R"] == pytest.approx(manualN / manualD)
    assert agg["log_R"] == pytest.approx(math.log(manualN / manualD))
    assert agg["n_linear"] == 3 * 7
    assert set(agg["by_kind"]) == set(H.KINDS)
    # 합의 비이지 층 비의 평균이 아니다
    assert agg["R"] != pytest.approx(np.mean([t[2] / t[3] for t in terms]))


@needs_torch
def test_layer_terms_zero_and_rel_error():
    from calibinfl.quant import rel_error, rtn

    g = torch.Generator().manual_seed(1)
    W = torch.randn(16, 128, generator=g)
    X = torch.randn(300, 128, generator=g)
    Hm = X.T @ X / 300
    assert H.layer_terms(W, W.clone(), Hm)[0] == 0.0
    Q = rtn(W, 3, 64)
    n, d = H.layer_terms(W, Q, Hm)
    assert n / d == pytest.approx(rel_error(W, Q, Hm), rel=1e-5)   # 같은 H 면 quant.rel_error 와 같은 식


def test_groups_cover_kinds():
    assert set(H.GROUP) == set(H.KINDS)
    assert set(H.GROUP.values()) == set(H.HOOK_ON)
    assert len(H.MAIN_PREFIXES) == 22 and len(set(H.MAIN_PREFIXES)) == 22
    assert set(H.P8_PREFIXES) <= set(H.MAIN_PREFIXES)
    assert not set(H.EXTRA_PREFIXES) & set(H.MAIN_PREFIXES)


# ---------------------------------------------------------------- 보류 문제 선택

def test_select_heldout_from_end_with_exclusions():
    n_rows = 60
    perm = np.random.default_rng(0).permutation(n_rows)
    problem = [f"problem {r}" for r in range(n_rows)]
    answer = ["" if r % 7 == 0 else str(r) for r in range(n_rows)]
    core = {int(perm[0]), int(perm[59])}
    e1 = {int(perm[58])}
    numina = {"problem" + str(int(perm[57]))}            # normalize 는 공백을 지운다
    bench_rows = {int(perm[56])}

    def norm(s):
        return s.replace(" ", "")

    def match(t):
        return ("math500-x", "exact", 1.0) if int(t.split()[1]) in bench_rows else None

    items, excluded, n_empty = H.select_heldout(n_rows, problem, answer, core, e1, numina, match, norm, n=10)
    assert len(items) == 10
    poss = [int(it["id"].rsplit("-", 1)[1]) for it in items]
    assert poss == sorted(poss, reverse=True) and poss[0] <= 59
    rows = {it["row"] for it in items}
    assert not rows & (core | e1 | bench_rows) and int(perm[57]) not in rows
    assert all(answer[r].strip() for r in rows)
    reasons = {e["row"]: e["reason"] for e in excluded}
    for r, why in ((int(perm[59]), "openr1_math_256"), (int(perm[58]), "e1_manifest"),
                   (int(perm[57]), "numinamath15_256"), (int(perm[56]), "benchmark")):
        if answer[r].strip():
            assert reasons[r] == why
    assert all(it["id"].startswith(H.ID_PREFIX + "-") for it in items)


def test_select_heldout_runs_out():
    with pytest.raises(RuntimeError):
        H.select_heldout(5, ["a"] * 5, ["1"] * 5, set(), set(), set(), lambda t: None, lambda s: s, n=10)


def test_e1_rows(tmp_path):
    perm = np.random.default_rng(0).permutation(100)
    (tmp_path / "q4b_r1trace.json").write_text('{"ids": ["openr1_math-3", "openr1_math-10"]}')
    (tmp_path / "q4b_human_s1.json").write_text('{"ids": ["openr1_math-4"]}')
    (tmp_path / "q4b_selfchat.json").write_text('{"ids": ["ultrachat-1"]}')
    rows, names = H.e1_rows(None, perm, root=tmp_path)
    assert rows == {int(perm[3]), int(perm[10]), int(perm[4])}
    assert names == ["q4b_r1trace.json", "q4b_human_s1.json"]


# ---------------------------------------------------------------- 추론 구간

def test_reasoning_len_and_plan():
    assert H.reasoning_len([5, 6, 9, 7, 9], 9) == 2
    assert H.reasoning_len([5, 6, 7], 9) == 3
    assert H.reasoning_len([9, 1], 9) == 0
    recs = [{"gen_ids": [1] * 100 + [9] + [2] * 5}, {"gen_ids": [1] * 200}, {"gen_ids": [1] * 50 + [9]}]
    used, total = H.plan_traces(recs, 9, target=250)
    assert [k for _, k in used] == [100, 200] and total == 300   # 궤적을 통째로 더하고 target 을 넘으면 멈춘다
    used, total = H.plan_traces(recs, 9, target=10_000)
    assert len(used) == 3 and total == 350                       # 모자라면 모두 쓴다


@needs_torch
def test_collect_hs_tiny_qwen3():
    tr = pytest.importorskip("transformers")
    if not hasattr(tr, "Qwen3Config"):
        pytest.skip("transformers 에 Qwen3 없음")
    cfg = tr.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128)
    torch.manual_seed(0)
    model = tr.Qwen3ForCausalLM(cfg).eval()
    seqs = [(list(range(1, 21)), 5, 15), (list(range(3, 30)), 4, 4), (list(range(2, 12)), 2, 10)]
    hs, n = H.collect_hs(model, seqs, "cpu", log=lambda *a: None)
    assert n == 10 + 8
    # 직접 계산: 같은 위치의 입력을 hook 없이 모아 비교
    caps = {}

    def grab(name):
        def f(mod, inp, out):
            caps.setdefault(name, []).append(inp[0][0].detach())
        return f

    layer = model.model.layers[1]
    hds = [layer.get_submodule(H.SUBMODULE[k]).register_forward_hook(grab(g)) for g, k in H.HOOK_ON.items()]
    with torch.no_grad():
        for ids, a, b in seqs:
            if b > a:
                model.model(input_ids=torch.tensor([ids[:b]]), use_cache=False)
    for h in hds:
        h.remove()
    spans = [(a, b) for _, a, b in seqs if b > a]
    for g in H.HOOK_ON:
        X = torch.cat([x[a:b] for x, (a, b) in zip(caps[g], spans)]).float()
        assert torch.allclose(hs[1][g], X.T @ X / n, atol=1e-5)
    # q·k·v 의 입력은 같다(한 번만 모으는 근거)
    assert hs[0]["qkv"].shape == (32, 32) and hs[0]["down"].shape == (48, 48)


# ---------------------------------------------------------------- 분석 (acl_dev7)

def test_exact_spearman_p():
    rho, p = D7.exact_spearman_p([1, 2, 3, 4], [10, 20, 30, 40])
    assert rho == pytest.approx(1.0) and p == pytest.approx(1 / 24)
    rho, p = D7.exact_spearman_p([1, 2, 3, 4], [10, 20, 40, 30])
    assert rho == pytest.approx(0.8) and p == pytest.approx(4 / 24)
    rho, p = D7.exact_spearman_p([1, 2, 3, 4], [40, 30, 20, 10])
    assert rho == pytest.approx(-1.0) and p == pytest.approx(1.0)


def test_pair_agreement():
    lbar = {"a": 0.0, "b": 0.5, "c": 0.52}
    rbar = {"a": -1.0, "b": 1.0, "c": 0.0}
    out = D7.pair_agreement(rbar, lbar, {"a": 2, "b": 2, "c": 2})
    # δ = 1.96·0.0778·√(1/2+1/2) ≈ 0.1525: (a,b), (a,c) 만 넘는다
    assert out["n_beyond"] == 2 and out["n_agree"] == 2
    out = D7.pair_agreement({"a": 1.0, "b": -1.0, "c": 2.0}, lbar, {"a": 1, "b": 1, "c": 1})
    assert out["n_beyond"] == 2 and out["n_agree"] == 1


def _lr(self_v, wiki_v, mix=(0.1, 0.2, 0.3), rtn=5.0, e1=None):
    lr = {p: v for p, v in zip(D7.SELF, self_v)}
    lr.update({p: v for p, v in zip(D7.WIKI, wiki_v)})
    lr.update({f"q4b__w3__{m}": v for m, v in zip(D7.MIX, mix)})
    lr[D7.RTN] = rtn
    for p in H.MAIN_PREFIXES:
        lr.setdefault(p, (e1 or {}).get(p, 0.5))
    return lr


def test_part_a():
    a = D7.part_a(_lr([0, 0.1, 0.2, 0.1, 0.0], [1.0, 1.1, 0.9, 1.2, 1.0]))
    assert a["a1"]["holds"] is True and a["a2"]["holds"] is True
    ms, mw = np.mean([0, 0.1, 0.2, 0.1, 0.0]), np.mean([1.0, 1.1, 0.9, 1.2, 1.0])
    assert a["a3"]["rho"]["mix25"] == pytest.approx((0.1 - ms) / (mw - ms))
    assert a["a3"]["holds"] is True                       # 셋 모두 < 1/3
    a = D7.part_a(_lr([0, 0.1, 0.2, 0.1, 0.0], [1.0, 1.1, 0.9, 1.2, 1.0], mix=(0.1, 0.5, 0.3)))
    assert a["a3"]["holds"] is False                      # 하나라도 ≥ 1/3 이면 불성립
    a = D7.part_a(_lr([0, 0.1, 1.5, 0.1, 0.0], [1.0, 1.1, 0.9, 1.2, 1.0]))
    assert a["a1"]["holds"] is False
    a = D7.part_a(_lr([0] * 5, [1] * 5, rtn=0.4))
    assert a["a2"]["holds"] is False
    lr = _lr([0] * 5, [1] * 5)
    del lr[H.P8_PREFIXES[0]]
    assert D7.part_a(lr)["a2"]["holds"] is None           # 22개가 다 있어야 판정


def test_interpret_rows():
    a_ok = {"a1": {"holds": True}, "a2": {"holds": True}}
    c0 = {"self": {"rho": 0.3}, "wiki": {"rho": -0.2}}
    assert "길이 순서까지" in D7.interpret(a_ok, {"computed": True, "claim": True}, c0)[0]
    assert "이름표 밖의 정보" in D7.interpret(a_ok, {"computed": True, "claim": False}, c0)[0]
    a_bad = {"a1": {"holds": False}, "a2": {"holds": True}}
    assert "전제가" in D7.interpret(a_bad, {"computed": True, "claim": False}, c0)[0]
    assert "보류" in D7.interpret(a_bad, {"computed": True, "claim": True}, c0)[0]
    a_rtn = {"a1": {"holds": True}, "a2": {"holds": False}}
    assert "RTN" in D7.interpret(a_rtn, None, c0)[0]
    c_neg = {"self": {"rho": -0.1}, "wiki": {"rho": 0.0}}
    assert any("draw 차이" in s for s in D7.interpret(a_ok, None, c_neg))


def test_part_b_synthetic(monkeypatch):
    """E1 공통 P* 의 L 과 R 이 같은 순서면 ρ = 1, p = 1/24, 주장."""
    import acl_dev4 as D4

    rng = np.random.default_rng(0)
    probs = [f"p{i}" for i in range(40)]
    base = {p: 1000 + 10 * i for i, p in enumerate(probs)}

    def cell(scale):
        return {p: [{"sample_idx": 0, "correct": True, "n_gen_tokens": int(base[p] * scale * (1 + 0.01 * rng.standard_normal()))}]
                for p in probs}

    scale = {"bf16": 1.0, "self": 1.1, "wiki": 1.5, "r1trace": 1.15, "wikithink": 1.45, "human": 1.3, "selfchat": 1.2}
    data = {D4.cid(None): cell(1.0)}
    for d in H.REF_DRAWS:
        data[D4.cid("self" + d)] = cell(scale["self"])
        data[D4.cid("wiki" + d)] = cell(scale["wiki"])
    for a in H.E1:
        data[D4.cid(a)] = cell(scale[a])
        data[D4.cid(a + "_s1")] = cell(scale[a])
    monkeypatch.setattr(D4, "expected", lambda cid: 40)
    loader = data.get
    order = {"r1trace": 0.2, "selfchat": 0.3, "human": 0.6, "wikithink": 0.9}
    lr = _lr([0.0] * 5, [1.0] * 5, e1={**{f"q4b__w3__{a}": v for a, v in order.items()},
                                        **{f"q4b__w3__{a}_s1": v for a, v in order.items()}})
    b = D7.part_b(lr, loader)
    assert b["computed"] and b["draws"] == "0,1"
    assert b["rho"] == pytest.approx(1.0) and b["p"] == pytest.approx(1 / 24) and b["claim"] is True
    assert b["ols"]["n_points"] == 10
    swapped = dict(lr)
    swapped["q4b__w3__human"], swapped["q4b__w3__wikithink"] = 0.9, 0.6
    swapped["q4b__w3__human_s1"], swapped["q4b__w3__wikithink_s1"] = 0.9, 0.6
    b2 = D7.part_b(swapped, loader)
    assert b2["rho"] == pytest.approx(0.8) and b2["claim"] is False
