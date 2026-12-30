"""Deviation 5: AWQ 클리핑 탐색과 메커니즘 측정 v2 의 토큰 지표 (torch 필요; 없으면 건너뜀)."""
import math

import pytest

try:
    import torch
    import torch.nn as nn
except Exception:  # noqa: BLE001  (torch 가 없거나 깨진 환경)
    pytest.skip("torch 없음", allow_module_level=True)

from calibinfl.quant import awq, awq_clip, quantize_model, rtn  # noqa: E402


def _block_err(W, Q, H, group):
    R, C = W.shape
    G = C // group
    D = (W - Q).reshape(R, G, group)
    Hb = torch.stack([H[g * group:(g + 1) * group, g * group:(g + 1) * group] for g in range(G)])
    return torch.einsum("rgi,gij,rgj->rg", D, Hb, D)


def _data(seed=0, R=48, C=256):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(R, C, generator=g)
    W[torch.randint(0, R, (6,), generator=g), torch.randint(0, C, (6,), generator=g)] *= 8   # 바깥값
    X = torch.randn(1024, C, generator=g) * (1 + 4 * torch.rand(C, generator=g))
    return W, X.T @ X / len(X), X.abs().mean(0)


def test_clip_shrink_zero_is_rtn():
    W, H, _ = _data()
    Q = awq_clip(W, H, 3, 128, grid=20, max_shrink=0.05)    # i = 0 만
    assert torch.allclose(Q, rtn(W, 3, 128), atol=1e-6)


def test_clip_never_worse_per_group():
    W, H, _ = _data(1)
    Qc, Qr = awq_clip(W, H, 3, 128), rtn(W, 3, 128)
    ec, er = _block_err(W, Qc, H, 128), _block_err(W, Qr, H, 128)
    assert (ec <= er + 1e-4 * er.abs().max()).all()
    assert (ec < er - 1e-6).any()                            # 바깥값이 있으면 실제로 줄이는 그룹이 있다


def test_awq_clip_improves_with_block_diagonal_h():
    W, H, act = _data(2)
    mask = torch.block_diag(*[torch.ones(128, 128)] * 2)
    Hb = H * mask                                             # 그룹 간 교차항 0 → 블록 오차 = 전체 오차
    Q0, a0 = awq(W, Hb, act, 3, 128)
    Q1, a1 = awq(W, Hb, act, 3, 128, clip=True)
    e = lambda Q: (((W - Q) @ Hb) * (W - Q)).sum().item()   # noqa: E731
    assert a0 == a1 and e(Q1) <= e(Q0) + 1e-6
    assert not torch.allclose(Q0, Q1)


class _Block(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.self_attn = nn.Module()
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self.self_attn, n, nn.Linear(h, h, bias=False))
        self.mlp = nn.Module()
        for n in ("gate_proj", "up_proj", "down_proj"):
            setattr(self.mlp, n, nn.Linear(h, h, bias=False))

    def forward(self, x):
        a = self.self_attn
        x = x + a.o_proj(a.q_proj(x) + a.k_proj(x) + a.v_proj(x))
        m = self.mlp
        return x + m.down_proj(torch.tanh(m.gate_proj(x)) * m.up_proj(x))


class _Tiny(nn.Module):
    def __init__(self, vocab=64, h=256, n_layers=2):
        super().__init__()
        torch.manual_seed(0)
        self.model = nn.Module()
        self.model.embed = nn.Embedding(vocab, h)
        self.model.layers = nn.ModuleList([_Block(h) for _ in range(n_layers)])

    def forward(self, input_ids, use_cache=False):
        x = self.model.embed(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return x


def test_quantize_model_awq_clip_skips_q_and_k():
    win = torch.randint(0, 64, (8, 32), generator=torch.Generator().manual_seed(3))
    m0, m1 = _Tiny(), _Tiny()
    e0 = quantize_model(m0, "awq", 3, 128, windows=win, mb=4)
    e1 = quantize_model(m1, "awq", 3, 128, windows=win, mb=4, awq_clip=True)
    l0, l1 = m0.model.layers[0], m1.model.layers[0]
    assert torch.equal(l0.self_attn.q_proj.weight, l1.self_attn.q_proj.weight)
    assert torch.equal(l0.self_attn.k_proj.weight, l1.self_attn.k_proj.weight)
    assert any(not torch.equal(getattr(l0.mlp, n).weight, getattr(l1.mlp, n).weight)
               for n in ("gate_proj", "up_proj", "down_proj"))
    assert all(k.endswith(".awq_alpha") or isinstance(v, float) for e in e1 for k, v in e.items())
    assert len(e0) == len(e1) == 2


# ---------------------------------------------------------------- 메커니즘 측정 v2

def test_token_metrics_v2_bins_kl_and_reflection_mass():
    from calibinfl.acl import probe

    V, T = 10, 6
    refl = torch.tensor([7])
    bnd = torch.zeros(V, dtype=torch.bool)
    bnd[2] = True                                             # 토큰 2 = 경계 (줄바꿈 등)
    lb = torch.full((T, V), -30.0)
    lb[:, 0] = 0.0                                            # 거의 결정적 → 낮은 엔트로피
    lb[4:] = torch.log(torch.full((2, V), 1.0 / V))           # 마지막 두 위치: 균등 → 높은 엔트로피(log 10 > 1)
    lb = torch.log_softmax(lb, -1)
    lq = lb.clone()
    lq[5] = torch.log_softmax(torch.tensor([0.0] * 7 + [3.0] + [0.0] * 2), -1)   # 위치 5 에서 재검토 토큰 쪽으로 이동
    prev = torch.tensor([1, 1, 2, 1, 2, 2])                   # 위치 2, 4, 5 가 경계
    m = probe.token_metrics_v2(lb, lq, prev, refl, bnd)
    assert m["n"] == 6 and m["n_bin"] == [4, 0, 2] and m["n_bnd"] == 3 and m["n_bnd_hi"] == 2
    assert m["kl_bin"][0] < 1e-6 and m["kl_bin"][2] > 0.1
    agg = probe.aggregate_v2(probe._add({}, m))
    # 낮은 엔트로피 경계(위치 2)는 두 모델 모두 재검토 질량이 ~0 이라 전체와 높은 엔트로피 경계의 로그 비가 같다
    assert agg["kl_share_high"] > 0.99 and agg["d_log_refl"] > 0
    assert abs(agg["d_log_refl_hi"] - agg["d_log_refl"]) < 1e-6
    assert abs(agg["refl_b"] - (1e-13 + 0.2) / 3) < 0.01


def test_vocab_masks():
    from calibinfl.acl import probe

    class Tok:
        words = ["a", " Wait", "hmm", ".\n", " end.", "x?", "Alternatively", "but"]

        def __len__(self):
            return len(self.words)

        def decode(self, ids):
            return self.words[ids[0]]

    refl, bnd = probe.vocab_masks(Tok())
    assert refl == [1, 2, 6] and bnd == [False, False, False, True, True, True, False, False]
    assert math.isfinite(len(refl))
