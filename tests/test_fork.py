"""QWER-Fork 코드의 CPU 시험 (GPU·vLLM 없이): python -m pytest -q tests/test_fork.py"""
import json
import math
import random
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _tiny_qwen3(seed=0, layers=3):
    cfg = transformers.Qwen3Config(vocab_size=101, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                   max_position_embeddings=128, tie_word_embeddings=True)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(seed)
    return transformers.Qwen3ForCausalLM(cfg).eval()


# ---------------------------------------------------------------- KV 양자화 흉내

def test_lloyd_max_matches_known_gaussian_quantizers():
    from qwer.fork import lloyd_max

    c1 = lloyd_max(1)
    assert torch.allclose(c1, torch.tensor([-math.sqrt(2 / math.pi), math.sqrt(2 / math.pi)], dtype=torch.float64), atol=1e-4)
    for b in (2, 3, 4):
        c = lloyd_max(b)
        assert len(c) == 2 ** b and torch.allclose(c, -c.flip(0), atol=1e-6)
    # 3비트 Lloyd-Max 의 평균제곱오차는 약 0.03455 (Max, 1960)
    x = torch.randn(400_000, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    c = lloyd_max(3)
    q = c[torch.bucketize(x, (c[1:] + c[:-1]) / 2)]
    assert abs(((x - q) ** 2).mean().item() - 0.03455) < 1.5e-3


def test_hadamard_is_orthonormal_and_symmetric():
    from qwer.fork import hadamard

    H = hadamard(16)
    assert torch.allclose(H @ H, torch.eye(16), atol=1e-6) and torch.allclose(H, H.T)
    with pytest.raises(ValueError):
        hadamard(12)


def test_fake_kv_error_shrinks_with_bits():
    from qwer.fork import fake_key, fake_value

    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 2, 64, 128, generator=g) * 3
    errs = [((fake_key(x, b) - x) ** 2).mean().item() for b in (2, 3, 4)]
    assert errs[0] > errs[1] > errs[2] > 0
    rel = errs[1] / (x ** 2).mean().item()
    assert rel < 0.06  # 3비트 Lloyd-Max 왜곡(약 0.035)과 같은 크기
    assert ((fake_key(x, "fp8") - x) ** 2).mean().item() < errs[2]
    verr = [((fake_value(x, b) - x) ** 2).mean().item() for b in (3, 4)]
    assert verr[0] > verr[1] > 0
    # 노름 보정: 양자화한 키의 노름이 원래 노름(fp16 반올림)과 같다
    assert torch.allclose(fake_key(x, 3).norm(dim=-1), x.norm(dim=-1), rtol=2e-3)


def test_set_kv_quant_switches_layers_and_passes_gradients():
    from qwer.fork import set_kv_quant

    model = _tiny_qwen3()
    ids = torch.randint(0, 101, (1, 24))
    with torch.no_grad():
        ref = model(input_ids=ids).logits
        set_kv_quant(model, "turboquant_3bit_nc")
        q_all = model(input_ids=ids).logits
        set_kv_quant(model, "turboquant_3bit_nc", only={1})
        q_one = model(input_ids=ids).logits
        set_kv_quant(model, "turboquant_3bit_nc", skip=range(3))
        q_none = model(input_ids=ids).logits
        set_kv_quant(model, None)
        off = model(input_ids=ids).logits
    assert torch.allclose(off, ref, atol=1e-5) and torch.allclose(q_none, ref, atol=1e-5)
    assert (q_all - ref).abs().max() > (q_one - ref).abs().max() > 1e-6
    assert [l.self_attn._qwer_kv for l in model.model.layers] == [None, None, None]
    set_kv_quant(model, "turboquant_3bit_nc")
    model.model.embed_tokens.weight.requires_grad_(True)
    model(input_ids=ids).logits.sum().backward()
    assert model.model.embed_tokens.weight.grad.abs().sum() > 0  # STE 로 기울기가 흐른다


def test_kv_bytes_and_lora_params_match_counts():
    from qwer.fork import attach_lora, kv_bytes_per_token, lora_params

    model = _tiny_qwen3()
    cfg = model.config
    assert kv_bytes_per_token(cfg) == 3 * 2 * 2 * 16 * 2
    # 3비트 키: 16*3/8=6 + 노름 2, 3비트 값: 6 + 4 → 층·헤드마다 18 바이트
    assert kv_bytes_per_token(cfg, "turboquant_3bit_nc") == 3 * 2 * 18
    assert kv_bytes_per_token(cfg, "turboquant_3bit_nc", skip=[0]) == 2 * (2 * 16 * 2) + 2 * 2 * 18
    loras = attach_lora(model, r=4, alpha=8)
    assert sum(m.A.numel() + m.B.numel() for m in loras.values()) == lora_params(cfg, 4)


# ---------------------------------------------------------------- 저랭크 보정·손실

def test_lora_starts_identical_and_merges_exactly():
    from qwer.fork import attach_lora, lora_state, load_lora_state, merge_lora

    model = _tiny_qwen3()
    ids = torch.randint(0, 101, (2, 16))
    with torch.no_grad():
        ref = model(input_ids=ids).logits
    loras = attach_lora(model, r=4, alpha=8, seed=0)
    with torch.no_grad():
        assert torch.allclose(model(input_ids=ids).logits, ref, atol=1e-6)  # B = 0
        for m in loras.values():
            m.B.normal_(0, 0.05)
        out = model(input_ids=ids).logits
    st = lora_state(loras)
    other = _tiny_qwen3()
    lo2 = attach_lora(other, r=4, alpha=8, seed=5)
    load_lora_state(lo2, st)
    merge_lora(other, lo2)
    assert not any(type(m).__name__ == "LoRALinear" for m in other.modules())
    with torch.no_grad():
        assert torch.allclose(other(input_ids=ids).logits, out, atol=1e-4)
    assert (out - ref).abs().max() > 1e-3


def test_fork_loss_weights_fork_tokens():
    from qwer.fork import fork_loss, fork_mask

    g = torch.Generator().manual_seed(0)
    lt = torch.log_softmax(torch.randn(1, 50, 11, generator=g) * 2, -1)
    ls = torch.log_softmax(torch.randn(1, 50, 11, generator=g) * 2, -1)
    kl = (lt.exp() * (lt - ls)).sum(-1)
    l0, st0 = fork_loss(lt, ls, rho=0.1, gamma=0.0)
    assert math.isclose(l0.item(), kl.mean().item(), rel_tol=1e-6)
    l4, st4 = fork_loss(lt, ls, rho=0.1, gamma=4.0)
    assert math.isclose(l4.item(), kl.mean().item() + 4 * st4["kl_fork"], rel_tol=1e-6)
    assert st4["tv_fork"] > st4["tv"]  # 분기 토큰은 갈림이 큰 위치
    tv = 0.5 * (lt.exp() - ls.exp()).abs().sum(-1)
    assert fork_mask(tv, 0.1).sum().item() == 5
    l5, st5 = fork_loss(lt, ls, rho=0.1, gamma=0.0, commit=torch.tensor([0, 3]), lam=1.0)
    assert l5.item() > l0.item() and st5["bkl_commit"] >= 0


def test_training_reduces_divergence_and_resumes(tmp_path):
    from qwer.fork import attach_lora, holdout_divergence, train

    teacher = _tiny_qwen3(seed=0)
    student = _tiny_qwen3(seed=0)
    with torch.no_grad():  # 양자화 오차 대신 잡음
        for n, p in student.model.layers.named_parameters():
            if p.dim() == 2:
                p.add_(torch.randn_like(p) * 0.05)
    loras = attach_lora(student, r=4, alpha=8)
    windows = torch.randint(0, 101, (6, 32))
    before = holdout_divergence(teacher, student, windows, 0.1)
    cfg = {"lr": 5e-3, "epochs": 4, "rho": 0.1, "gamma": 2.0, "warmup": 0.05, "clip": 1.0, "ckpt_every": 5,
           "seed": 0, "grad_checkpointing": False, "lam_commit": 0.5}
    ck = tmp_path / "ck.pt"
    stats = train(student, teacher, loras, windows, cfg, ck, commit=[1, 2])
    after = holdout_divergence(teacher, student, windows, 0.1)
    assert after["kl"] < before["kl"] and after["kl_fork"] < before["kl_fork"]
    assert ck.exists() and torch.load(ck)["step"] == 24 and "kl_fork" in stats
    # 이미 끝난 체크포인트에서 다시 부르면 학습 없이 같은 상태
    stats2 = train(student, teacher, loras, windows, cfg, ck)
    assert stats2 == {}
    assert holdout_divergence(teacher, student, windows, 0.1)["kl"] == pytest.approx(after["kl"], rel=1e-5)


def test_kv_sensitivity_and_layer_choice():
    from qwer.fork import boundary_layers, kv_sensitivity, top_layers

    teacher, student = _tiny_qwen3(seed=0), _tiny_qwen3(seed=1)
    res = kv_sensitivity(teacher, student, torch.randint(0, 101, (3, 24)), "turboquant_3bit_nc", 0.2)
    assert len(res["fork"]) == len(res["all"]) == 3 and res["base_kl"] > 0
    assert all(l.self_attn._qwer_kv is None for l in student.model.layers)
    assert top_layers([0.1, 0.5, 0.3, 0.9], 2) == [1, 3]
    assert boundary_layers(36) == [0, 1, 34, 35] and boundary_layers(3) == [0, 2]


# ---------------------------------------------------------------- vLLM 작업자 패치

def test_worker_overrides_turboquant_skip_layers(tmp_path, monkeypatch):
    from qwer import eval_worker

    class TQ:
        @staticmethod
        def get_boundary_skip_layers(model_config, n=2):
            return ["0", "1", "34", "35"]

    mod = types.ModuleType("turboquant")
    mod.TurboQuantConfig = TQ
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.quantization"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.quantization.turboquant", mod)
    sys.modules["vllm.model_executor.layers.quantization"].turboquant = mod
    log = tmp_path / "skip.jsonl"
    monkeypatch.setenv("QWER_SKIP_LOG", str(log))
    monkeypatch.setitem(sys.modules, "qwer_vllm_plugin", None)  # 플러그인 없음 → 같은 프로세스 방식
    a = types.SimpleNamespace(kv_cache_dtype="turboquant_3bit_nc", kv_skip_layers="3,7,9,20", kv_inproc=1)
    eval_worker._patch_skip(a)
    assert TQ.get_boundary_skip_layers(None) == ["3", "7", "9", "20"]
    rec = json.loads(log.read_text().splitlines()[0])
    assert rec["default"] == ["0", "1", "34", "35"] and rec["used"] == ["3", "7", "9", "20"]
    # 플러그인도 같은 처리를 한다 (vLLM 의 모든 프로세스에서 불림)
    sys.path.insert(0, str(ROOT / "tools" / "qwer_vllm_plugin"))
    monkeypatch.delitem(sys.modules, "qwer_vllm_plugin")
    import qwer_vllm_plugin as plugin

    assert plugin.parse("default") is None and plugin.parse("none") == [] and plugin.parse("0,12") == ["0", "12"]
    TQ.get_boundary_skip_layers = staticmethod(lambda model_config, n=2: ["0", "1", "34", "35"])
    plugin._INSTALLED = False
    monkeypatch.setenv("QWER_KV_SKIP", "none")
    plugin.register()
    assert TQ.get_boundary_skip_layers(None) == []


# ---------------------------------------------------------------- 단계 구성·종합

def _cfg():
    return json.loads((ROOT / "configs" / "fork_qwen3_4b.json").read_text(encoding="utf-8"))


def test_specs_order_and_dependencies():
    from qwer.stages import fork

    specs = fork.specs(_cfg())
    names = [s.name for s in specs]
    assert names[:8] == ["env", "reuse", "kv_probe", "student", "kv_sens", "t_fork", "p_fork_w3", "gate"]
    assert names[-1] == "report" and len(names) == len(set(names))
    known = set(names)
    for s in specs:
        assert set(s.requires) <= known, (s.name, s.requires)
        assert names.index(s.name) > max((names.index(r) for r in s.requires), default=-1), s.name
    by = {s.name: s for s in specs}
    # 판정 뒤의 비싼 단계는 모두 gate 를 거친다
    for n in names[8:-1]:
        assert "gate" in by[n].requires, n
    assert {"t_forkkv", "kv_sens", "kv_probe"} <= set(by["f_forkkv_kv3_fork"].requires)
    assert by["report"].requires == ["gate"]


def test_benches_put_pilot_first():
    from qwer.stages import fork

    assert fork._benches(_cfg()) == ["aime25", "aime24", "hmmt25", "math500"]


def _write(path, n, p_ok, ntok, seed):
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            s = [{"ok": rng.random() < p_ok, "ntok": ntok, "trunc": False, "pred": "1"} for _ in range(4)]
            f.write(json.dumps({"key": f"{path.stem}-{i}", "answer": "1", "samples": s}) + "\n")


def test_collect_contrasts_and_memory(tmp_path):
    from qwer.stages import fork

    cfg = _cfg()
    for name, p in (("bf16", 0.7), ("gptq_w3", 0.5)):
        for b in ("aime24", "aime25", "hmmt25"):
            _write(tmp_path / "reuse" / name / f"{b}.jsonl", 30, p, 1000, sum(map(ord, name + b)))
    for b in ("aime24", "aime25", "hmmt25"):
        _write(tmp_path / "f_fork_w3" / f"{b}.jsonl", 30, 0.65, 900, 7)
    _write(tmp_path / "p_kv8" / "aime25.jsonl", 30, 0.45, 1000, 8)
    res = fork.collect(tmp_path, cfg)
    assert set(res["cells"]) == {"bf16", "gptq_w3", "fork_w3", "kv8"}
    assert "hard" in res["cells"]["fork_w3"] and "hard" not in res["cells"]["kv8"]
    c = res["contrasts"]["fork_w3 vs gptq_w3"]
    assert c["acc"]["diff"] > 0 and c["acc"]["n_problems"] == 90 and "p_holm" in c
    assert set(res["contrasts"]) == {"fork_w3 vs gptq_w3"}  # 나머지는 결과가 없어 빠짐
    hf = _tiny_qwen3().config
    m3 = fork.memory(hf, 0, None)
    m3l = fork.memory(hf, 4, None)
    m3k = fork.memory(hf, 0, "turboquant_3bit_nc", tokens=32768)
    m16 = fork.memory(hf, 0, None, bits=16)
    assert m3l["weights_gib"] > m3["weights_gib"] and m3k["kv_gib"] < m3["kv_gib"] < m16["total_gib"]


def test_child_jobs_end_to_end(tmp_path, monkeypatch):
    """하위 프로세스 작업(민감도 → 학습·저장 → 저장된 LoRA 로 재구성)을 작은 모델로 끝까지 돌린다."""
    from qwer import bt
    from qwer.runtime import Paths
    from qwer.stages import experiments as X
    from qwer.stages import fork

    teacher_dir, models = tmp_path / "teacher", tmp_path / "models"
    _tiny_qwen3(seed=0).save_pretrained(teacher_dir)
    cfg = _cfg()
    cfg["model"] = str(teacher_dir)
    stu = _tiny_qwen3(seed=0)
    with torch.no_grad():
        for p in stu.model.layers.parameters():
            if p.dim() == 2:
                p.add_(torch.randn_like(p) * 0.05)
    stu.save_pretrained(models / fork._student_key(cfg))
    wins = {}
    for k in ("train", "hold"):
        wins[k] = tmp_path / f"{k}.pt"
        torch.save(torch.randint(0, 101, (4, 24), dtype=torch.int32), wins[k])
    cfg["fork"].update(train_windows=[str(wins["train"])], holdout_windows=[str(wins["hold"])], sens_windows=4)
    cfg["fork"]["lora"].update(r=4, alpha=8, epochs=1, ckpt_every=2, grad_checkpointing=False)

    class Tok:
        def save_pretrained(self, path):
            Path(path, "tokenizer_config.json").write_text("{}")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr(bt, "commit_ids", lambda tok: [1, 2])
    monkeypatch.setattr(X, "_load_fp", lambda ctx: fork._load(ctx.cfg["model"]))

    paths = Paths(run="fork-test", work=tmp_path / "work", repo=tmp_path, models=models, to_paper=False)
    ctx = types.SimpleNamespace(cfg=cfg, paths=paths, name="t_forkkv", log=lambda m: None, step=lambda m: None,
                                progress=lambda *a, **k: None)
    # 1) 민감도 → 층 제외 목록
    fork.child(ctx, "fork_sens", [])
    sens = json.loads((paths.results / "kv_sens" / "sens.json").read_text())
    assert sens["skip_boundary"] == [0, 2] and len(sens["skip_fork"]) == 2 and sens["preset"] == "turboquant_3bit_nc"
    # 2) KV 를 켠 채 학습 → LoRA 파일·병합 모델·기록
    fork.child(ctx, "fork_train", ["forkkv"])
    key = fork._lora_key("forkkv")
    rec = json.loads((paths.results / "t_forkkv" / "train.json").read_text())
    assert rec["config"]["kv"] == "turboquant_3bit_nc" and rec["config"]["skip"] == sens["skip_fork"]
    assert rec["after"]["kl"] < rec["before"]["kl"]
    assert (models / key / "QUANT_DONE").exists() and fork._lora_file(paths, "forkkv").exists()
    merged = fork._load(models / key)
    assert "qwer_tq" not in (models / key / "config.json").read_text()  # vLLM 이 읽을 설정에 학습용 어텐션이 남지 않음
    assert not any(type(m).__name__ == "LoRALinear" for m in merged.modules())
    ids = torch.randint(0, 101, (1, 16))
    with torch.no_grad():
        first = merged(input_ids=ids).logits
    # 3) 모델 폴더를 잃어도(새 런타임) 저장된 LoRA 로 같은 모델을 다시 만든다 (학습 없이)
    import shutil

    shutil.rmtree(models / key)
    ctx.name = "f_forkkv_kv3_fork"
    fork.child(ctx, "fork_train", ["forkkv"])
    with torch.no_grad():
        again = fork._load(models / key)(input_ids=ids).logits
    assert torch.allclose(first, again, atol=1e-4)


@pytest.mark.parametrize("pilot_acc,expect_pass", [(0.62, False), (0.95, True)])
def test_pipeline_gate_end_to_end(tmp_path, monkeypatch, pilot_acc, expect_pass):
    """GPU 작업을 흉내 내고 파이프라인 전체를 돌린다. 판정 미통과면 비싼 단계는 보류되고 보고서는 만들어진다."""
    from qwer import pipeline
    from qwer.runtime import read_json
    from qwer.stages import experiments as X

    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    cfg = _cfg()
    cfg.update(work_dir=str(tmp_path / "work"), models_dir=str(tmp_path / "models"), repo_dir=str(repo))
    cfg["git"]["enabled"] = False
    n = 6
    base_acc = {"bf16": 0.75, "gptq_w3": 0.6}
    for name, acc in base_acc.items():
        for b in cfg["eval"]["benchmarks"]:
            _write(repo / "results" / "study-qwen3-4b" / f"c_{name}" / f"{b}.jsonl", n, acc, 1000, sum(map(ord, name)))
    cpath = repo / "configs" / "fork.json"
    cpath.write_text(json.dumps(cfg), encoding="utf-8")

    monkeypatch.setattr(X, "env", lambda ctx: {"gpu": "fake"})

    def problems(ctx, bench, limit=None):
        p = ctx.paths.work / "problems" / f"{bench}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps({"id": f"{bench}-{i}"}) + "\n" for i in range(n)))
        return p, n

    monkeypatch.setattr(X, "_problems", problems)
    calls = []

    def worker(ctx, mode, model, out, base=0, grand_total=None, msg="", expect=None, **kw):
        out = Path(out)
        calls.append((ctx.name, mode, Path(str(model)).name, kw.get("kv_cache_dtype"), kw.get("kv_skip_layers")))
        if mode == "probe":
            log = __import__("os").environ.get("QWER_SKIP_LOG")
            if kw.get("kv_cache_dtype") and log:
                used = kw["kv_skip_layers"].split(",") if kw.get("kv_skip_layers") else ["0", "1", "34", "35"]
                Path(log).write_text(json.dumps({"default": ["0", "1", "34", "35"], "used": used}) + "\n")
            out.write_text(json.dumps({"ok": True, "tok_s": 100.0}))
            return
        acc = pilot_acc if "fork_" in str(model) else 0.55
        bench = out.stem
        out.parent.mkdir(parents=True, exist_ok=True)
        rng = random.Random(f"{model}-{bench}")
        with open(out, "w", encoding="utf-8") as f:
            for i in range(n):
                s = [{"ok": rng.random() < acc, "ntok": 900, "trunc": False, "pred": "1"} for _ in range(4)]
                f.write(json.dumps({"key": f"{bench}-{i}", "answer": "1", "samples": s}) + "\n")
        log = __import__("os").environ.get("QWER_SKIP_LOG")
        if log and kw.get("kv_skip_layers"):
            with open(log, "a") as fh:
                fh.write(json.dumps({"default": [], "used": kw["kv_skip_layers"].split(",")}) + "\n")

    def child(ctx, func, *args):
        calls.append((ctx.name, func) + tuple(str(a) for a in args))
        if func == "study_quant":
            (ctx.paths.models / args[0]).mkdir(parents=True, exist_ok=True)
            (ctx.paths.models / args[0] / "QUANT_DONE").write_text("{}")
        elif func == "fork_sens":
            p = ctx.paths.results / "kv_sens" / "sens.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"fork": [0.1] * 36, "all": [0.2] * 36, "preset": "turboquant_3bit_nc", "n_windows": 32,
                                     "skip_boundary": [0, 1, 34, 35], "skip_fork": [3, 7, 9, 20], "skip_all": [0, 1, 2, 3],
                                     "base_kl": 0.1, "base_kl_fork": 0.5}))
        elif func == "fork_train":
            name = args[0]
            from qwer.stages import fork as FK

            d = ctx.paths.models / FK._lora_key(name)
            d.mkdir(parents=True, exist_ok=True)
            (d / "QUANT_DONE").write_text("{}")
            lf = FK._lora_file(ctx.paths, name)
            lf.parent.mkdir(parents=True, exist_ok=True)
            lf.write_text("x")
            (ctx.results / "train.json").write_text(json.dumps({"before": {"kl": 1}, "after": {"kl": 0.5}, "train_minutes": 1}))
        return []

    monkeypatch.setattr(X, "_worker", worker)
    monkeypatch.setattr(X, "_run_in_child", child)

    rc = pipeline.run(cpath)
    status = read_json(tmp_path / "work" / "fork-qwen3-4b" / "status.json")
    st = {k: v["status"] for k, v in status["stages"].items()}
    gate = read_json(repo / "results" / "fork-qwen3-4b" / "gate" / "metrics.json")
    assert gate["passed"] is expect_pass
    assert st["report"] == "done" and st["gate"] == "done" and st["p_fork_w3"] == "done"
    expensive = [k for k in st if k.startswith(("f_", "t_")) and k != "t_fork"] + ["p_kv8", "p_kv3_alltok"]
    # KV 배분 비교 2셀은 판정과 상관없이 파일럿 벤치마크를 돈다
    assert st["p_kv3_boundary"] == "done" and st["p_kv3_fork"] == "done"
    if expect_pass:
        assert rc == 0 and all(st[k] == "done" for k in st), st
        res = read_json(repo / "results" / "fork-qwen3-4b" / "report" / "metrics.json")
        assert set(res["contrasts"]) == {f"{a} vs {b}" for a, b in cfg["contrasts"]}
        # 층 제외 지정이 셀마다 올바르게 넘어갔다
        kvcalls = {c[0]: c[4] for c in calls if len(c) == 5 and c[1] == "gen" and c[3]}
        assert kvcalls["f_kv3_fork"] == "3,7,9,20" and kvcalls["f_kv3_boundary"] == "0,1,34,35"
        assert kvcalls["p_kv8"] is None and kvcalls["f_forkkv_kv3_fork"] == "3,7,9,20"
        # 파일럿 결과(aime25)는 본 평가가 다시 돌리지 않는다
        assert not any(c[0] == "f_fork_w3" and c[1] == "gen" and "aime25" in str(c) for c in calls)
    else:
        assert rc == 3
        # 판정에 걸린 단계는 '보류', 그 단계를 기다리는 단계는 '대기' — 둘 다 GPU 를 쓰지 않는다
        assert all(st[k] in ("blocked", "waiting") for k in expensive), {k: st[k] for k in expensive}
        assert {c[0] for c in calls if c[1] == "gen"} == {"p_fork_w3", "p_kv3_boundary", "p_kv3_fork"}
        res = read_json(repo / "results" / "fork-qwen3-4b" / "report" / "metrics.json")
        assert "kv3_fork vs kv3_boundary" in res["pilot_contrasts"] and not res["contrasts"]
        assert not any(c[1] == "fork_train" and c[2] != "fork" for c in calls if len(c) > 2)
