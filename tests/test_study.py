"""확장 연구(study) 코드의 CPU 시험. GPU·vLLM 없이 돈다: python -m pytest -q tests"""
import json
import math
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
torch = pytest.importorskip("torch")


def _outlier_case(seed=0, out_f=64, in_f=256, n=512):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(out_f, in_f, generator=g)
    scale = torch.ones(in_f)
    scale[torch.randperm(in_f, generator=g)[:8]] = 20.0  # 소수 입력 채널이 큰 활성화 (AWQ 가 노리는 상황)
    X = torch.randn(n, in_f, generator=g) * scale
    return W, X, 2 * X.T @ X / n, X.abs().mean(0)


def test_awq_alpha_zero_is_rtn():
    from qwer.quant import awq, rtn

    W, _, H, act = _outlier_case()
    Q, a = awq(W, H, act, 3, 128, grid=0)
    assert a == 0.0
    assert torch.allclose(Q, rtn(W, 3, 128))


def test_awq_beats_rtn_on_outlier_channels():
    from qwer.quant import awq, rtn

    W, _, H, act = _outlier_case()
    err = lambda Q: (((W - Q) @ H) * (W - Q)).sum().item()
    Q, a = awq(W, H, act, 3, 128)
    assert a > 0
    assert err(Q) < 0.8 * err(rtn(W, 3, 128))


def _tiny_llama():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(vocab_size=128, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(cfg).eval()


@pytest.mark.parametrize("method", ["awq", "gptq", "rtn"])
def test_quantize_model_end_to_end(method, tmp_path):
    from qwer.quant import quantize_model

    model = _tiny_llama()
    windows = torch.randint(0, 128, (8, 32))
    with torch.no_grad():
        ref = model(input_ids=windows).logits
    errs = quantize_model(model, method, 4, 128, windows=windows, ckpt_dir=tmp_path / "ck", mb=4)
    with torch.no_grad():
        out = model(input_ids=windows).logits
    assert len(errs) == 2
    assert torch.isfinite(out).all()
    rel = ((out - ref).norm() / ref.norm()).item()
    assert 0 < rel < 0.5  # 4비트는 바뀌되 무너지지 않아야 한다
    if method == "awq":
        assert any(k.endswith(".awq_alpha") for k in errs[0])
    # 층 체크포인트로 재개하면 같은 결과
    model2 = _tiny_llama()
    quantize_model(model2, method, 4, 128, windows=windows, ckpt_dir=tmp_path / "ck", mb=4)
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)


def test_awq_rejects_token_weights():
    from qwer.quant import quantize_model

    with pytest.raises(ValueError):
        quantize_model(_tiny_llama(), "awq", 4, 128, windows=torch.randint(0, 128, (4, 16)),
                       weights=torch.ones(4, 16))


# ---------------------------------------------------------------- 분석

def _recs(acc, tok, n_prob=30, k=4, prefix="p", seed=0):
    rng = random.Random(seed)
    return {f"{prefix}{i}": [{"ok": rng.random() < acc, "ntok": int(tok * rng.uniform(0.5, 1.5)),
                              "trunc": False} for _ in range(k)] for i in range(n_prob)}


def test_paired_matches_cl_procedure():
    """기존 cl._paired 와 같은 결과 (논문 v2 수치의 출처)."""
    from qwer import analysis as A

    r = ROOT / "results"
    a, b = r / "qwen3-4b_v2/cl_kl/cl_kl/aime25.jsonl", r / "qwen3-4b_diag/evaluate/gptq/aime25.jsonl"
    if not a.exists():
        pytest.skip("v2 결과 없음")
    got = A.paired(A.load(a), A.load(b), "ok")
    assert (round(100 * got["diff"], 1), round(100 * got["lo"], 1), round(100 * got["hi"], 1)) == (6.7, -2.5, 16.7)


def test_decompose_identity():
    from qwer import analysis as A

    b, q = _recs(0.8, 10000, seed=1), _recs(0.5, 12000, seed=2)
    d = A.decompose(q, b)
    sb, sq = A.summary(b), A.summary(q)
    assert math.isclose(d["cost_ratio"], sq["tok_per_correct"] / sb["tok_per_correct"], rel_tol=1e-9)
    assert math.isclose(d["length"]["value"] + d["accuracy"]["value"], d["total"]["value"], rel_tol=1e-9)
    assert d["total"]["lo"] <= d["total"]["value"] <= d["total"]["hi"]


def test_holm_monotone():
    from qwer import analysis as A

    adj = A.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == {"a": 0.03, "c": 0.06, "b": 0.06}


def test_pool_rejects_overlap():
    from qwer import analysis as A

    with pytest.raises(ValueError):
        A.pool({"x": []}, {"x": []})


def test_collect_on_synthetic_run(tmp_path):
    from qwer.stages import study

    cfg = json.loads((ROOT / "configs" / "study_qwen3_1p7b.json").read_text())
    accs = {"bf16": 0.8, "gptq_w3": 0.55, "awq_w3": 0.6, "rtn_w3": 0.1, "gptq_w4": 0.78, "awq_w4": 0.77,
            "rtn_w4": 0.7, "gptq_w3_generic": 0.4}
    for i, (name, acc) in enumerate(accs.items()):
        d = tmp_path / f"c_{name}"
        d.mkdir()
        benches = ["math500"] if name == "rtn_w3" else cfg["eval"]["benchmarks"]  # rtn_w3 는 붕괴로 가정
        for j, b in enumerate(benches):
            n_prob = 50 if b == "math500" else 30
            recs = _recs(acc, 15000, n_prob=n_prob, k=cfg["eval"]["samples"][b], prefix=f"{b}-", seed=10 * i + j)
            with open(d / f"{b}.jsonl", "w") as f:
                for k, v in recs.items():
                    f.write(json.dumps({"key": k, "samples": v}) + "\n")
    res = study.collect(tmp_path, cfg)
    assert set(res["cells"]) == set(accs)
    assert "hard" in res["cells"]["gptq_w3"] and "hard" not in res["cells"]["rtn_w3"]
    hard = res["cells"]["gptq_w3"]["hard"]
    assert hard["summary"]["n_problems"] == 90
    assert hard["vs_bf16"]["acc"]["diff"] < 0
    assert set(res["contrasts"]) == {f"{a} vs {b}" for a, b in cfg["contrasts"]}
    for v in res["contrasts"].values():
        assert v["acc"]["p"] <= v["p_holm"]


def test_all_study_configs_load():
    from qwer.pipeline import load
    from qwer.stages.study import qkey

    for f in sorted((ROOT / "configs").glob("study_*.json")):
        cfg, _, specs = load(f)
        names = [c["name"] for c in cfg["cells"]]
        assert [s.name for s in specs] == ["env", "calib", *[f"c_{n}" for n in names], "report"]
        for a, b in cfg["contrasts"]:
            assert a in names and b in names, (f.name, a, b)
        for c in cfg["cells"]:
            for k in ("calib", "weights"):
                v = c.get(k)
                if v and v not in ("reasoning", "generic"):
                    assert (ROOT / v).exists(), (f.name, v)
        keys = [qkey(cfg, c) for c in cfg["cells"]]
        for k in {k for k in keys if k and keys.count(k) > 1}:  # 공유는 기준 셀 하나 + 추론 시 개입 셀만
            owners = [c for c in cfg["cells"] if qkey(cfg, c) == k and not c.get("penalty")]
            assert len(owners) == 1, (f.name, k)


# ---------------------------------------------------------------- 셀 실행 (가짜 생성기·양자화)

def test_run_cell_collapse_share_release(tmp_path, monkeypatch):
    from qwer.runtime import Paths, RunState, StageContext, UnitStore
    from qwer.stages import experiments as X
    from qwer.stages import study

    cfg = json.loads((ROOT / "configs" / "study_qwen3_4b.json").read_text())
    cfg.update(work_dir=str(tmp_path / "work"), models_dir=str(tmp_path / "models"), repo_dir=str(tmp_path / "repo"))
    cfg["git"]["enabled"] = False
    acc = {"bf16": 0.9, "gptq_w3g128_reasoning0": 0.6, "rtn_w3g128": 0.05}
    calls = {"quant": [], "gen": []}

    def fake_problems(ctx, bench, limit=None):
        n = 20 if bench == "math500" else 5
        p = ctx.paths.work / "problems" / f"{bench}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps({"id": f"{bench}-{i}", "problem": "x", "answer": "1", "level": 1 + i % 5}) + "\n"
                             for i in range(n)))
        return p, n

    def fake_worker(ctx, mode, model, out, base=0, grand_total=None, msg="", expect=None, **kw):
        a = acc["bf16" if "/" in str(model) and "models" not in str(model) else Path(model).name]
        calls["gen"].append((Path(model).name, Path(out).stem, kw.get("logit_bias")))
        st, rng = UnitStore(out), random.Random(0)
        for line in open(kw["problems"]):
            pid = json.loads(line)["id"]
            if pid not in st.done():
                st.add(pid, samples=[{"ok": rng.random() < a, "ntok": 1000, "trunc": False}
                                     for _ in range(kw["n"])])

    def fake_child(ctx, func, *args):
        key = args[0]
        calls["quant"].append(key)
        (ctx.paths.models / key).mkdir(parents=True, exist_ok=True)
        (ctx.paths.models / key / "QUANT_DONE").write_text("{}")

    monkeypatch.setattr(X, "_problems", fake_problems)
    monkeypatch.setattr(X, "_worker", fake_worker)
    monkeypatch.setattr(X, "_run_in_child", fake_child)
    monkeypatch.setattr(study, "_ensure_model", lambda ctx, cell, _o=study._ensure_model: (
        (ctx.paths.results / "calib").mkdir(parents=True, exist_ok=True),
        (ctx.paths.results / "calib" / "reasoning_s0.pt").touch(), _o(ctx, cell))[-1])

    class Tok:
        def convert_tokens_to_ids(self, t):
            return 1

    import qwer.bt as bt
    monkeypatch.setattr(bt, "token_ids", lambda tok, strings: [11, 12])
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **k: Tok()))

    cfg_path = tmp_path / "repo" / "configs" / "c.json"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(json.dumps(cfg))
    paths = Paths.from_config(cfg, cfg_path)
    specs = study.specs(cfg)
    state = RunState(paths, specs)

    def run(name):
        spec = next(s for s in specs if s.name == f"c_{name}")
        ctx = StageContext(spec, cfg, paths, state)
        r = spec.fn(ctx)
        (paths.results / spec.name / "DONE.json").write_text("{}")
        return r

    assert run("bf16")["collapsed"] is False
    r = run("gptq_w3")
    assert r["collapsed"] is False and set(r) >= {"math500", "aime24", "aime25", "hmmt25"}
    assert (paths.models / "gptq_w3g128_reasoning0").exists()  # 뒤의 패널티 셀이 같은 모델을 쓰므로 남김
    r = run("gptq_w3_penalty")
    assert calls["quant"].count("gptq_w3g128_reasoning0") == 1  # 다시 양자화하지 않음
    assert sum(1 for m, b, lb in calls["gen"] if lb) == 4  # 패널티 셀의 4개 벤치마크만 logit bias
    assert not (paths.models / "gptq_w3g128_reasoning0").exists()  # 마지막 사용자 뒤에 삭제
    r = run("rtn_w3")
    assert r["collapsed"] is True and set(r) == {"collapsed", "math500"}  # 붕괴 규칙: MATH-500 만
    # 재실행해도 생성은 다시 하지 않는다 (재개)
    n = len(calls["gen"])
    run("rtn_w3")
    assert len(calls["gen"]) == n
