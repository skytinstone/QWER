"""GPTQ Hessian float64 재수집 (2026-12-29, r1q7 self draw 1 의 Cholesky 실패). torch 필요; 없으면 건너뜀."""
import pytest

try:
    import torch
    import torch.nn as nn
except Exception:  # noqa: BLE001  (torch 가 없거나 깨진 환경)
    pytest.skip("torch 없음", allow_module_level=True)

from calibinfl import quant  # noqa: E402


class _Block(nn.Module):
    def __init__(self, h=128):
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
    def __init__(self, vocab=64, h=128, n_layers=2):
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


WIN = torch.randint(0, 64, (8, 32), generator=torch.Generator().manual_seed(3))
N_LIN = 7   # 층마다 선형층 수 (q, k, v, o, gate, up, down)


def _weights(m):
    return {k: v.clone() for k, v in m.state_dict().items()}


def _fail_float32_at(monkeypatch, calls_to_fail):
    """hessian_inverse 의 k 번째(1부터) float32 호출에서 CholeskyError. float64 H 호출은 실제 계산."""
    real = quant.hessian_inverse
    seen = {"f32": 0}

    def fake(H, damp, info=None):
        if H.dtype == torch.float32:
            seen["f32"] += 1
            if seen["f32"] in calls_to_fail:
                raise quant.CholeskyError("Cholesky 실패: float64, damp 0.1 까지 시도")
        return real(H, damp, info)

    monkeypatch.setattr(quant, "hessian_inverse", fake)
    return seen


def test_cholesky_error_is_runtime_error():
    assert issubclass(quant.CholeskyError, RuntimeError)
    with pytest.raises(quant.CholeskyError):
        H = torch.eye(4)
        H[0, 0] = -1e6                                           # 음의 고유값이 damp 0.1 로도 덮이지 않음
        quant.hessian_inverse(H, 0.01, {})


def test_hessian_inverse_float64_input_returns_float32():
    torch.manual_seed(0)
    X = torch.randn(64, 8)
    H = X.T @ X
    a = quant.hessian_inverse(H, 0.01)
    b = quant.hessian_inverse(H.double(), 0.01)
    assert a.dtype == b.dtype == torch.float32
    assert torch.allclose(a, b, atol=1e-5)


def test_no_failure_no_flag_and_same_as_float32_path():
    m = _Tiny()
    errs = quant.quantize_model(m, "gptq", 3, 128, windows=WIN, mb=4)
    assert all("hess_fp64" not in e for e in errs)


def test_layer_retried_in_float64_after_cholesky_error(monkeypatch):
    ref = _Tiny()
    e_ref = quant.quantize_model(ref, "gptq", 3, 128, windows=WIN, mb=4)
    w_ref = _weights(ref)

    m = _Tiny()
    dtypes, snaps = [], []
    real_collect = quant._collect_hessians

    def spy(model, layer, lin, *a, **k):
        dtypes.append(a[-1])
        snaps.append({n: x.weight.detach().clone() for n, x in lin.items()})
        return real_collect(model, layer, lin, *a, **k)

    monkeypatch.setattr(quant, "_collect_hessians", spy)
    _fail_float32_at(monkeypatch, {N_LIN + 3})                 # 층 1 의 세 번째 선형층(v_proj)에서 실패: q·k 는 이미 바뀐 상태
    errs = quant.quantize_model(m, "gptq", 3, 128, windows=WIN, mb=4)

    assert dtypes == [torch.float32, torch.float32, torch.float64]
    # 재수집 직전 가중치는 첫 수집 때(양자화 전)와 같다: 실패 전에 바꾼 q/k/v 를 되돌렸다
    assert all(torch.equal(snaps[1][n], snaps[2][n]) for n in snaps[1])
    assert "hess_fp64" not in errs[0] and errs[1]["hess_fp64"] == 1.0
    w = _weights(m)
    l0 = [k for k in w if k.startswith("model.layers.0.")]
    assert all(torch.equal(w[k], w_ref[k]) for k in l0)          # 실패하지 않은 층은 비트 단위로 같다
    assert torch.equal(w["model.embed.weight"], w_ref["model.embed.weight"])
    for k in (k for k in w if k.startswith("model.layers.1.")):  # float64 Hessian: 같은 격자, 거의 같은 값
        assert (w[k] != w_ref[k]).float().mean() < 0.05
    assert set(errs[1]) - {"hess_fp64"} == set(e_ref[1])


def test_float64_failure_propagates_with_report(monkeypatch):
    real = quant.hessian_inverse

    def always_fail(H, damp, info=None):
        if H.shape[0] == 128:
            raise quant.CholeskyError("Cholesky 실패: float64, damp 0.1 까지 시도")
        return real(H, damp, info)

    monkeypatch.setattr(quant, "hessian_inverse", always_fail)
    with pytest.raises(quant.CholeskyError, match=r"층 0 self_attn\.q_proj, Hessian float64: n 128, .*고유값 최소"):
        quant.quantize_model(_Tiny(), "gptq", 3, 128, windows=WIN, mb=4)


def test_awq_and_rtn_paths_untouched(monkeypatch):
    seen = _fail_float32_at(monkeypatch, set())
    quant.quantize_model(_Tiny(), "awq", 3, 128, windows=WIN, mb=4)
    quant.quantize_model(_Tiny(), "rtn", 3, 128)
    assert seen["f32"] == 0                                    # AWQ·RTN 은 hessian_inverse 를 부르지 않는다


def test_hessian_report_fields():
    torch.manual_seed(0)
    X = torch.randn(256, 16)
    X[:, 3] *= 100
    r = quant.hessian_report(X.T @ X)
    assert "n 16" in r and "채널 [3" in r and "비대칭" in r and "고유값 최소 +" in r
