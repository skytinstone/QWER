"""kvq(분기 기준 KV 층 배분) 실행의 CPU 시험: python -m pytest -q tests/test_kvq.py"""
import json
import os
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _cfg(name="qwen3_4b"):
    return json.loads((ROOT / "configs" / f"kvq_{name}.json").read_text(encoding="utf-8"))


def _tiny(seed=0, layers=4):
    cfg = transformers.Qwen3Config(vocab_size=101, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                   max_position_embeddings=128, tie_word_embeddings=True)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(seed)
    return transformers.Qwen3ForCausalLM(cfg).eval()


# ---------------------------------------------------------------- 셀 펼치기

def test_grid_expands_names_sets_and_priorities():
    from qwer.stages import kvq

    cs = {c["name"]: c for c in kvq.cells(_cfg())}
    assert "bf16__3bit__fork-4" in cs and "bf16__3bit__rand-4-s2" in cs and "bf16__fp8" in cs
    assert "bf16__fp8__def" not in cs  # fp8 에는 층 제외가 없다
    f = cs["bf16__3bit__fork-4"]
    assert f["priority"] == 1 and f["sets"] == ["test", "dev"]  # 주 표 + 절제(dev) 에 함께 쓰임
    assert cs["bf16__3bit__fork_r01-4"]["sets"] == ["dev"] and cs["bf16__3bit__fork_r01-4"]["priority"] == 4
    pr = [c["priority"] for c in kvq.cells(_cfg())]
    assert pr == sorted(pr)
    assert kvq._benches(_cfg(), f) == ["aime25", "hmmt25", "amc23", "gpqa_diamond", "math500", "aime24"]


@pytest.mark.parametrize("name", ["qwen3_4b", "qwen3_8b", "r1_llama8b", "phi4_mini"])
def test_specs_are_well_formed(name):
    from qwer.stages import kvq

    cfg = _cfg(name)
    specs = kvq.specs(cfg)
    names = [s.name for s in specs]
    assert len(names) == len(set(names)) and names[:3] == ["env", "probe", "calib"] and names[-1] == "report"
    for s in specs:
        assert set(s.requires) <= set(names), (s.name, s.requires)
        assert names.index(s.name) > max((names.index(r) for r in s.requires), default=-1)
    assert "capacity" in names
    # 사전 대비가 가리키는 셀(또는 시드 그룹)이 모두 존재
    cells = {c["name"] for c in kvq.cells(cfg)}
    for a, b, *_ in cfg["contrasts"]:
        for n in (a, b):
            assert n in cells or any(c.startswith(n + "-s") for c in cells), n


# ---------------------------------------------------------------- 프로필·점수

def test_profile_scores_and_skip_resolution():
    from qwer import fork as K
    from qwer.stages import kvq

    teacher, student = _tiny(0), _tiny(0)
    with torch.no_grad():
        for p in student.model.layers.parameters():
            if p.dim() == 2:
                p.add_(torch.randn_like(p) * 0.05)
    win = torch.randint(0, 101, (3, 24))
    prof = K.kv_profile(teacher, student, win, "turboquant_3bit_nc")
    assert prof["kl_layer"].shape == (3, 4, 24) and float(prof["kl_base"].sum()) > 0
    same = K.kv_profile(teacher, teacher, win, "turboquant_3bit_nc")
    assert float(same["kl_base"].abs().sum()) == 0 and float(same["kl_full"].sum()) > 0
    with pytest.raises(ValueError):
        K.layer_scores(same, "weights", 0.1)
    for fork in ("kv", "entropy", "all"):
        sc = K.layer_scores(same, fork, 0.1)
        assert len(sc) == 4 and all(math_finite(x) for x in sc)
    assert K.layer_scores(same, "kv", 0.1, "tv") != K.layer_scores(same, "kv", 0.1, "kl")
    assert K.fork_positions(same, "kv", 0.25).sum().item() == 3 * 6
    same["windows"] = win.to(torch.int32)
    cfg = {"grid": [{"set": "test", "weights": ["bf16"], "kv": ["turboquant_3bit_nc"],
                     "skip": ["default", "none", "boundary:2", "random:2:0", "fork:2", "alltok:2", "fork_n1:2"]}],
           "sets": {"test": ["aime25"]},
           "kvq": {"scores": {"fork": {}, "alltok": {"fork": "all"}, "fork_n1": {"n_windows": 1}}}}
    skips, scores = kvq.resolve_skips(cfg, {("bf16", "reasoning"): same}, 4)
    d = skips["bf16"]
    assert d["default"] is None and d["none"] == [] and d["boundary:2"] == [0, 3]
    assert d["random:2:0"] == K.random_layers(4, 2, 0) and len(d["fork:2"]) == 2
    assert d["fork:2"] == K.top_layers(K.layer_scores(same, "kv", 0.1), 2)
    assert set(scores) == {("bf16", "fork"), ("bf16", "alltok"), ("bf16", "fork_n1")}


def math_finite(x):
    import math

    return math.isfinite(x)


# ---------------------------------------------------------------- 채점·통계

def test_gpqa_loader_shuffles_deterministically_and_grades_letters():
    from qwer import grading as G

    rows = [{"Record ID": f"r{i}", "Question": f"Q{i}?", "Correct Answer": "right",
             "Incorrect Answer 1": "w1", "Incorrect Answer 2": "w2", "Incorrect Answer 3": "w3"} for i in range(20)]
    a, b = G._gpqa(rows, "gpqa_diamond"), G._gpqa(rows, "gpqa_diamond")
    assert a == b and {p["answer"] for p in a} > {"A"}  # 정답 위치가 고르게 섞임
    for p in a:
        line = next(l for l in p["problem"].splitlines() if l.startswith(f"({p['answer']})"))
        assert line.endswith("right")
    assert G.is_correct("(C)", "C") and G.is_correct("\\text{B}", "B") and not G.is_correct("A", "B")
    assert G.is_correct("17", "17") and not G.is_correct(None, "A")


def test_macro_bootstrap_weights_benchmarks_equally():
    from qwer import analysis as A

    r = random.Random(0)
    mk = lambda n, p, tag: {f"{tag}{i}": [{"ok": r.random() < p, "ntok": 1, "trunc": False}] for i in range(n)}
    a = {"small": mk(30, 0.9, "s"), "big": mk(500, 0.5, "b")}
    b = {"small": mk(30, 0.3, "s"), "big": mk(500, 0.5, "b")}
    res = A.paired_macro(a, b)
    pooled = A.paired(A.pool(a["small"], a["big"]), A.pool(b["small"], b["big"]))
    # 작은 벤치마크의 큰 차이가 문제 수가 많은 벤치마크에 묻히지 않는다 (단순 합치기는 차이를 크게 줄임)
    assert res["lo"] > 0 and res["diff"] > 3 * pooled["diff"]
    assert A.macro(a) == pytest.approx((sum(x[0]["ok"] for x in a["small"].values()) / 30 +
                                        sum(x[0]["ok"] for x in a["big"].values()) / 500) / 2)
    m = A.merge_samples({"p": [1]}, {"p": [2], "q": [3]})
    assert m == {"p": [1, 2], "q": [3]}


# ---------------------------------------------------------------- 파이프라인 전체 (GPU 작업 흉내)

def test_pipeline_end_to_end(tmp_path, monkeypatch):
    from qwer import fork as K
    from qwer import pipeline
    from qwer.runtime import read_json
    from qwer.stages import experiments as X
    from qwer.stages import kvq

    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    cfg = _cfg()
    cfg.update(work_dir=str(tmp_path / "work"), models_dir=str(tmp_path / "models"), repo_dir=str(repo))
    cfg["git"]["enabled"] = False
    cfg["calib"]["reuse_windows"] = None
    cfg["kvq"]["stability_boot"] = 5
    L, n = 8, 5
    # 실제 4B 대신 작은 모델로 프로필을 만든다
    teacher = _tiny(0, layers=L)
    win = torch.randint(0, 101, (4, 24))
    prof_bf16 = K.kv_profile(teacher, teacher, win, "turboquant_3bit_nc")
    prof_bf16["windows"] = win.to(torch.int32)
    cpath = repo / "configs" / "kvq.json"
    cpath.write_text(json.dumps(cfg), encoding="utf-8")

    monkeypatch.setattr(X, "env", lambda ctx: {"gpu": "fake"})

    def problems(ctx, bench, limit=None):
        p = ctx.paths.work / "problems" / f"{bench}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps({"id": f"{bench}-{i}"}) + "\n" for i in range(n)))
        return p, n

    monkeypatch.setattr(X, "_problems", problems)

    class Tok:
        def decode(self, ids):
            return f"t{ids[0]}"

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())

    class HF:
        num_hidden_layers, num_key_value_heads, head_dim, hidden_size, num_attention_heads = L, 2, 16, 64, 4

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **k: HF())

    def fake_calib(ctx):
        torch.save(win, ctx.results / "reasoning.pt")
        torch.save(win, ctx.results / "generic.pt")
        return {}

    monkeypatch.setattr(kvq, "calib", fake_calib)
    gen_calls = []

    def worker(ctx, mode, model, out, base=0, grand_total=None, msg="", expect=None, **kw):
        out = Path(out)
        log = os.environ.get("QWER_SKIP_LOG")
        kv, skip = kw.get("kv_cache_dtype"), kw.get("kv_skip_layers")
        if log and kv and kv.startswith("turboquant"):
            used = [] if skip == "none" else skip.split(",") if skip else ["0", "1", str(L - 2), str(L - 1)]
            with open(log, "a") as fh:
                fh.write(json.dumps({"default": ["0", "1", str(L - 2), str(L - 1)], "used": used}) + "\n")
        if mode == "probe":
            out.write_text(json.dumps({"ok": True, "tok_s": 100.0}))
            return
        if mode == "capacity":
            out.write_text(json.dumps({"kv_tokens": 1000, "max_concurrency_32k": 3.0, "tok_s_b1": 50.0}))
            return
        gen_calls.append((ctx.name, out.stem, kv, skip))
        acc = 0.8 if kv in (None, "bf16") else 0.6 if skip and "fork" in ctx.name else 0.4
        rng = random.Random(f"{ctx.name}-{out.stem}")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for i in range(n):
                s = [{"ok": rng.random() < acc, "ntok": 900, "trunc": False, "pred": "1"} for _ in range(2)]
                f.write(json.dumps({"key": f"{out.stem}-{i}", "answer": "1", "samples": s}) + "\n")

    def child(ctx, func, *args):
        if func == "study_quant":
            (ctx.paths.models / args[0]).mkdir(parents=True, exist_ok=True)
            (ctx.paths.models / args[0] / "QUANT_DONE").write_text("{}")
        elif func == "kvq_profile":
            w, kind = args
            p = kvq._profile_file(ctx.paths, w, kind)
            p.parent.mkdir(parents=True, exist_ok=True)
            prof = dict(prof_bf16)
            if w != "bf16":  # 양자화 가중치: 기준 괴리가 있는 프로필
                prof["kl_base"] = prof["kl_full"] * 0.3
                prof["tv_base"] = prof["tv_full"] * 0.5
            torch.save(prof, p)
        return []

    monkeypatch.setattr(X, "_worker", worker)
    monkeypatch.setattr(X, "_run_in_child", child)
    rc = pipeline.run(cpath)
    res_dir = repo / "results" / "kvq-qwen3-4b"
    status = read_json(tmp_path / "work" / "kvq-qwen3-4b" / "status.json")
    st = {k: v["status"] for k, v in status["stages"].items()}
    assert rc == 0, {k: v for k, v in st.items() if v != "done"}
    skips = json.loads((res_dir / "select" / "skips.json").read_text())["skips"]
    assert skips["bf16"]["boundary:4"] == [0, 1, L - 2, L - 1] and skips["bf16"]["none"] == []
    # 층 제외 목록이 셀마다 그대로 넘어갔다
    passed = {c[0]: c[3] for c in gen_calls}
    assert passed["c_bf16__3bit__fork-4"] == ",".join(map(str, skips["bf16"]["fork:4"]))
    assert passed["c_bf16__3bit__none"] == "none" and passed["c_bf16__k8v4__def"] is None
    # 같은 층을 고른 절제 변형은 다시 평가하지 않는다
    sigs = {}
    for d in res_dir.glob("c_*"):
        m = read_json(d / "metrics.json")
        sigs.setdefault(json.dumps(m["signature"]), []).append(d.name)
    evaluated = {(c[0], c[1]) for c in gen_calls}
    for names in sigs.values():
        for b in ("aime24",):
            assert sum((nm, b) in evaluated for nm in names) <= 1, names
    rep = read_json(res_dir / "report" / "metrics.json")
    assert "bf16__3bit__fork-4 vs bf16__3bit__rand-4 [test]" in rep["contrasts"]
    assert all("p_holm" in v for v in rep["contrasts"].values())
    assert (repo / "results" / "kvq-qwen3-4b" / "paper_preview" / "figures" / "report_pareto.pdf").exists()
    assert read_json(res_dir / "capacity" / "metrics.json")["capacity"]


def test_probe_degenerate_output_marks_preset_unsupported():
    from qwer.stages import kvq
    bad = " To find the next 2 1 2 1 2" + " 1" * 70
    good = (" To solve this problem, I need to find the sum of the first 100 positive integers. I remember that "
            "there's a formula for the sum of the first n positive integers, which is n(n+1)/2.")
    assert kvq.degenerate(bad) and not kvq.degenerate(good) and not kvq.degenerate("short")
    assert not kvq._usable({"ok": True, "sample": bad}) and kvq._usable({"ok": True, "sample": good})
    assert not kvq._usable({"ok": False, "sample": good})


def test_session_budget_skips_cells_that_cannot_finish(tmp_path, monkeypatch):
    import json as _json
    import time as _time

    from qwer import pipeline as P
    from qwer.runtime import Paths, StageSpec

    real, off, ran = _time.time, [0.0], []
    monkeypatch.setattr(_time, "time", lambda: real() + off[0])
    cfg = {"run_name": "t", "work_dir": str(tmp_path / "w"), "models_dir": str(tmp_path / "m"),
           "repo_dir": str(tmp_path / "r"), "git": {"enabled": False}, "session_gpu_hours": 8.0}

    def f(n, h):
        def g(ctx):
            ran.append(n)
            off[0] += h * 3600
            return {}
        return g

    specs = [StageSpec("c1", "C1", f("c1", 3.6), 270), StageSpec("c2", "C2", f("c2", 3.6), 270),
             StageSpec("report", "R", f("report", 0.01), 3)]
    cp = tmp_path / "c.json"
    cp.write_text(_json.dumps(cfg))
    monkeypatch.setattr(P, "load", lambda c: (cfg, Paths.from_config(cfg, c), specs))
    monkeypatch.setattr(P.gitsync, "sync", lambda *a, **k: None)
    monkeypatch.setattr(P.paper, "write_stage", lambda *a, **k: None)
    monkeypatch.setattr(P.paper, "update_index", lambda *a, **k: None)
    P.run(str(cp))
    st = _json.loads(Paths.from_config(cfg, str(cp)).status.read_text(encoding="utf-8"))["stages"]
    assert ran == ["c1", "report"] and st["c2"]["status"] == "pending" and "세션 시간 부족" in st["c2"]["reason"]


def test_core_config_reuses_run_and_selected_layers():
    import json as _json
    from pathlib import Path as _P

    from qwer.stages import kvq
    root = _P(__file__).resolve().parent.parent
    core = _json.loads((root / "configs" / "kvq_qwen3_4b_core.json").read_text(encoding="utf-8"))
    full = _json.loads((root / "configs" / "kvq_qwen3_4b.json").read_text(encoding="utf-8"))
    assert core["run_name"] == full["run_name"]  # 끝난 준비 단계·셀을 그대로 씀
    names = [s.name for s in kvq.specs(core)]
    assert names[-4:] == ["c_bf16__3bit__fork-4", "c_bf16__3bit__boundary-4", "c_bf16__3bit__rand-4-s0", "report"]
    assert set(names) <= {s.name for s in kvq.specs(full)} | {"report"}
    assert "capacity" not in names and core["eval"]["samples"] == {"aime25": 2, "hmmt25": 2}
