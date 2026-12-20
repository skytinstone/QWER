"""fork 실행: QWER-Fork(분기 토큰 보호)를 한 번에 돌린다. 설계·사전 규칙은 docs/fork_plan.md.

단계(위에서 아래로 자동 진행, 끊기면 이어서):
  환경 → 기준선 결과 재사용(study) → TurboQuant 지원 점검 → GPTQ W3 학생 → KV 층별 민감도
  → 분기 토큰 복원 학습(fork) → 파일럿 평가(AIME25) → 1단계 판정
  → (통과 시) KV 프로필 셀 · 나머지 학습(균일 대조군, KV 동시 학습, 시드 재현) · 본 평가 → 종합
판정에서 떨어지면 판정 뒤 단계는 '보류'로 남고(단위를 쓰지 않음) 종합 단계가 그때까지의 결과로 보고서를 만든다.

셀 설정 예: {"name": "kv3_fork", "model": "gptq_w3", "kv": "turboquant_3bit_nc", "skip": "fork", "phase": "full"}
  model: gptq_w3 | lora:<변형 이름>     kv: vLLM kv_cache_dtype (없으면 BF16 KV)
  skip: boundary(앞뒤 2층) | fork(분기 민감도 상위) | all(전체 토큰 민감도 상위) | default(vLLM 기본)
  phase: profile(파일럿 벤치마크만) | full(전 벤치마크)
  run_on_fail: true 면 1단계 판정에 떨어져도 파일럿 벤치마크 평가는 한다(방법 A 와 독립인 KV 배분 비교)
"""
import json
import shutil

from .. import analysis as A
from ..runtime import StageNotReady, StageSpec, UnitStore, read_json
from . import experiments as X
from . import study as S

DEFAULTS = {
    "student_windows": "results/qwen3-4b_cl/fp_traces/fp_train.pt",
    "train_windows": ["results/qwen3-4b_cl/fp_traces/fp_train.pt", "results/qwen3-4b_cl/q_traces/q_train.pt"],
    "holdout_windows": ["results/qwen3-4b_cl/fp_traces/fp_holdout.pt", "results/qwen3-4b_cl/q_traces/q_holdout.pt"],
    "reuse": {}, "kv_preset": "turboquant_3bit_nc", "probe_presets": ["turboquant_k8v4", "turboquant_3bit_nc"],
    "sens_windows": 32, "pilot_cell": "fork_w3", "pilot_bench": "aime25", "baseline_cell": "gptq_w3",
    "gate_min_pt": 5.0, "collapse_min_acc": 5.0, "profile_on_fail": False, "force_gate": False,
}
LORA_DEFAULTS = {"r": 16, "alpha": 32, "lr": 1e-4, "epochs": 2, "rho": 0.1, "gamma": 4.0, "lam_commit": 1.0,
                 "warmup": 0.05, "clip": 1.0, "ckpt_every": 50, "seed": 0, "grad_checkpointing": True}
STUDENT = {"name": "gptq_w3", "method": "gptq", "bits": 3}


def _f(cfg):
    return {**DEFAULTS, **cfg.get("fork", {})}


def _variants(cfg):
    return cfg.get("variants", [])


def _variant(cfg, name):
    return next(v for v in _variants(cfg) if v["name"] == name)


def _lcfg(cfg, v):
    base = {**LORA_DEFAULTS, **_f(cfg).get("lora", {})}
    return {**base, **{k: v[k] for k in LORA_DEFAULTS if k in v}}


def _cells(cfg):
    return cfg.get("cells", [])


def _student_key(cfg):
    return S.qkey(cfg, STUDENT)


def _lora_key(name):
    return f"fork_{name}_w3g128"


def _lora_file(paths, name):
    return paths.work / "fork" / f"lora_{name}.pt"


def _benches(cfg):
    f, benches = _f(cfg), cfg["eval"]["benchmarks"]
    return [f["pilot_bench"]] + [b for b in ("aime24", "hmmt25", "aime25", "math500") if b in benches and b != f["pilot_bench"]] \
        + [b for b in benches if b not in ("aime24", "hmmt25", "aime25", "math500", f["pilot_bench"])]


def _hard(cfg):
    return [b for b in cfg["eval"]["benchmarks"] if b != "math500"]


# ---------------------------------------------------------------- 하위 프로세스 작업

def _windows(ctx, paths):
    import torch

    return torch.cat([torch.load(S._repo_path(ctx, p)).long() for p in paths])


def _load(path):
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
                                                device_map="cuda" if torch.cuda.is_available() else None).eval()


def _save_model(ctx, model, key, meta):
    from transformers import AutoTokenizer

    out = ctx.paths.models / key
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    AutoTokenizer.from_pretrained(ctx.cfg["model"]).save_pretrained(tmp)
    (tmp / "QUANT_DONE").write_text(json.dumps(meta))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)


def _sens_path(paths):
    return paths.results / "kv_sens" / "sens.json"


def _skip_list(paths, cfg, spec):
    """skip 설정 → 층 번호 목록 (None 이면 vLLM 기본)."""
    if spec in (None, "default"):
        return None
    sens = read_json(_sens_path(paths))
    if not sens:
        raise StageNotReady("KV 민감도 결과가 없음")
    return {"boundary": sens["skip_boundary"], "fork": sens["skip_fork"], "all": sens["skip_all"]}[spec] \
        if spec in ("boundary", "fork", "all") else [int(x) for x in spec]


def _student_with_lora(ctx, v):
    from .. import fork as K

    lc = _lcfg(ctx.cfg, v)
    model = _load(ctx.paths.models / _student_key(ctx.cfg))
    loras = K.attach_lora(model, lc["r"], lc["alpha"], seed=lc["seed"])
    return model, loras, lc


def _finish(ctx, model, loras, v):
    from .. import fork as K

    K.set_kv_quant(model, None)
    model.set_attn_implementation("sdpa")
    K.merge_lora(model, loras)
    _save_model(ctx, model, _lora_key(v["name"]), {"key": _lora_key(v["name"]), "variant": v})


def child(ctx, func, args):
    import torch

    from .. import bt
    from .. import fork as K

    if func == "fork_train":
        (name,) = args
        v = _variant(ctx.cfg, name)
        f = _f(ctx.cfg)
        out = ctx.paths.results / ctx.name
        out.mkdir(parents=True, exist_ok=True)
        lfile = _lora_file(ctx.paths, name)
        model, loras, lc = _student_with_lora(ctx, v)
        skip = _skip_list(ctx.paths, ctx.cfg, v.get("skip")) or []
        if v.get("kv"):
            K.set_kv_quant(model, v["kv"], skip=skip)
        if lfile.exists():
            K.load_lora_state(loras, torch.load(lfile))
            _finish(ctx, model, loras, v)
            return [_lora_key(name)]
        from transformers import AutoTokenizer

        teacher = X._load_fp(ctx)
        hold = _windows(ctx, f["holdout_windows"])
        rec = read_json(out / "train.json", {})
        if "before" not in rec:
            ctx.log(f"{name}: holdout 괴리 측정 (학습 전)")
            rec["before"] = K.holdout_divergence(teacher, model, hold, lc["rho"])
            (out / "train.json").write_text(json.dumps(rec))
        tok = AutoTokenizer.from_pretrained(ctx.cfg["model"])
        ck = ctx.paths.work / "ckpt" / f"fork_{name}.pt"
        ck.parent.mkdir(parents=True, exist_ok=True)
        import time

        t0 = time.time()
        rec["train"] = K.train(model, teacher, loras, _windows(ctx, f["train_windows"]), lc, ck,
                               commit=bt.commit_ids(tok),
                               progress=lambda j, n, loss, dt: ctx.progress(j, n, f"{name} · LoRA {j}/{n} 손실 {loss:.4f}"),
                               log=ctx.log)
        rec["train_minutes"] = (time.time() - t0) / 60
        rec["after"] = K.holdout_divergence(teacher, model, hold, lc["rho"])
        rec["config"] = {**lc, "kv": v.get("kv"), "skip": skip}
        (out / "train.json").write_text(json.dumps(rec))
        lfile.parent.mkdir(parents=True, exist_ok=True)
        tmp = lfile.with_suffix(".tmp")
        torch.save(K.lora_state(loras), tmp)
        tmp.replace(lfile)
        del teacher
        _finish(ctx, model, loras, v)
        ck.unlink(missing_ok=True)
        return [_lora_key(name)]
    if func == "fork_sens":
        f = _f(ctx.cfg)
        hold = _windows(ctx, f["holdout_windows"])
        n = f["sens_windows"]
        half = len(hold) // 2  # BF16 궤적 창과 GPTQ 자기 궤적 창을 반씩
        win = torch.cat([hold[:n // 2], hold[half:half + n - n // 2]])
        student = _load(ctx.paths.models / _student_key(ctx.cfg))
        teacher = X._load_fp(ctx)
        res = K.kv_sensitivity(teacher, student, win, f["kv_preset"], _lcfg(ctx.cfg, {})["rho"],
                               progress=lambda j, total: ctx.progress(j, total, f"KV 민감도 {j}/{total}"))
        L = len(student.model.layers)
        bound = K.boundary_layers(L, 2)
        res.update(preset=f["kv_preset"], n_windows=len(win), skip_boundary=bound,
                   skip_fork=K.top_layers(res["fork"], len(bound)), skip_all=K.top_layers(res["all"], len(bound)))
        out = _sens_path(ctx.paths)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res))
        return [str(out)]
    raise ValueError(func)


# ---------------------------------------------------------------- 단계

def reuse(ctx):
    """기준선(BF16, GPTQ W3/W4)은 같은 프로토콜로 돈 study 결과를 그대로 쓴다. 문제 수가 다 찬 벤치마크만 복사."""
    X._restore_results(ctx)
    ev, got = X._ev(ctx), {}
    for name, src in _f(ctx.cfg)["reuse"].items():
        for b in ev["benchmarks"]:
            p = S._repo_path(ctx, src) / f"{b}.jsonl"
            n = X._problems(ctx, b, ev["limit"].get(b))[1]
            if p.exists() and len(UnitStore(p).done()) >= n:
                X._copy_lines(p, ctx.results / name / f"{b}.jsonl")
                got.setdefault(name, []).append(b)
    ctx.metrics(reused=got)
    return {k: len(v) for k, v in got.items()}


def kv_probe(ctx):
    """TurboQuant 설정이 이 GPU·vLLM 에서 도는지, 층 제외 지정이 실제로 먹는지 짧게 확인한다."""
    f, ev = _f(ctx.cfg), X._ev(ctx)
    runs = [("bf16_kv", None, None)] + [(p, p, None) for p in f["probe_presets"]] + [("override", f["kv_preset"], "0")]
    res = {}
    import os

    for tag, kv, skip in runs:
        out, log = ctx.results / f"{tag}.json", ctx.work / f"skip_{tag}.jsonl"
        if not out.exists():
            log.unlink(missing_ok=True)
            os.environ["QWER_SKIP_LOG"] = str(log)
            ctx.step(f"KV 점검: {tag}")
            try:
                X._worker(ctx, "probe", ctx.cfg["model"], out, max_tokens=256, max_model_len=4096,
                          kv_cache_dtype=kv, kv_skip_layers=skip, gpu_util=ev["gpu_util"])
            except RuntimeError as e:
                out.write_text(json.dumps({"kv_cache_dtype": kv, "ok": False, "error": str(e)[-1500:]}))
            finally:
                os.environ.pop("QWER_SKIP_LOG", None)
            r = read_json(out)
            r["skip_log"] = [json.loads(l) for l in open(log, encoding="utf-8")] if log.exists() else []
            out.write_text(json.dumps(r))
        res[tag] = read_json(out)
    if not res["bf16_kv"].get("ok"):
        raise RuntimeError(f"기본 vLLM 생성이 실패함: {res['bf16_kv'].get('error')}")
    supported = {p: bool(res[p].get("ok")) for p in f["probe_presets"]}
    ov = res["override"]
    override_ok = bool(ov.get("ok")) and any(e.get("used") == ["0"] for e in ov.get("skip_log", []))
    default_skip = next((e["default"] for e in res.get(f["kv_preset"], {}).get("skip_log", [])), None)
    ctx.table(["KV cache", "Runs", "Throughput (tok/s)", "Note"],
              [[t, "yes" if r.get("ok") else "no", r.get("tok_s"), (r.get("error") or "")[:60]] for t, r in res.items()],
              "probe", "TurboQuant KV-cache support on this GPU and vLLM build (16 sequences, 256 tokens).")
    ctx.metrics(supported=supported, override_ok=override_ok, default_skip=default_skip, probes=res)
    return {"supported": supported, "override_ok": override_ok, "default_skip": default_skip}


def _probe(ctx):
    return read_json(ctx.paths.results / "kv_probe" / "metrics.json", {})


def student(ctx):
    key = _student_key(ctx.cfg)
    if not (ctx.paths.models / key / "QUANT_DONE").exists():
        ctx.step(f"{key} 양자화 (별도 프로세스)")
        X._run_in_child(ctx, "study_quant", key, "gptq", 3, str(S._repo_path(ctx, _f(ctx.cfg)["student_windows"])), None)
    return {"key": key}


def _ensure_student(ctx):
    if not (ctx.paths.models / _student_key(ctx.cfg) / "QUANT_DONE").exists():
        student(ctx)


def kv_sens(ctx):
    _ensure_student(ctx)
    if not _sens_path(ctx.paths).exists():
        ctx.step("KV 층별 민감도 (별도 프로세스)")
        X._run_in_child(ctx, "fork_sens")
    s = read_json(_sens_path(ctx.paths))
    plt = X._plt()
    L = len(s["fork"])
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    ax.bar([i - 0.2 for i in range(L)], s["fork"], width=0.4, label="fork tokens")
    ax.bar([i + 0.2 for i in range(L)], s["all"], width=0.4, label="all tokens")
    ax.set_xlabel("Layer")
    ax.set_ylabel("KL increase")
    ax.legend(frameon=False)
    ctx.figure(fig, "sensitivity", f"Increase in KL to BF16 when only one layer's KV cache is quantized "
                                    f"({s['preset']}), on fork tokens and on all tokens. Holdout windows: {s['n_windows']}.")
    ctx.table(["Rule", "Layers kept in BF16"],
              [["boundary", str(s["skip_boundary"])], ["fork sensitivity", str(s["skip_fork"])],
               ["all-token sensitivity", str(s["skip_all"])]], "skip", "Layers excluded from KV compression (same count, same memory).")
    ctx.metrics(**{k: v for k, v in s.items() if k.startswith("skip_") or k.startswith("base")})
    return {"fork": s["skip_fork"], "all": s["skip_all"], "boundary": s["skip_boundary"]}


def _gate_passed(ctx):
    m = read_json(ctx.paths.results / "gate" / "metrics.json", {})
    return bool(m.get("passed")) or bool(_f(ctx.cfg).get("force_gate"))


def _require_gate(ctx, why="본 실험"):
    if not _gate_passed(ctx):
        raise StageNotReady(f"1단계 판정 미통과 → {why} 생략 (종합 단계가 분석 보고서를 만든다)")


def train_variant(ctx, name, gated):
    if gated:
        _require_gate(ctx, "추가 학습")
    X._restore_results(ctx)
    _ensure_student(ctx)
    v = _variant(ctx.cfg, name)
    if v.get("kv") and not _probe(ctx).get("supported", {}).get(v["kv"]):
        raise StageNotReady(f"{v['kv']} 를 vLLM 이 지원하지 않아 KV 동시 학습 변형은 평가할 수 없음")
    if not (ctx.paths.models / _lora_key(name) / "QUANT_DONE").exists():
        ctx.step(f"{name}: 분기 토큰 복원 학습 (별도 프로세스)")
        X._run_in_child(ctx, "fork_train", name)
    rec = read_json(ctx.results / "train.json", {})
    ctx.metrics(**rec)
    return {k: rec.get(k) for k in ("before", "after", "train_minutes")}


def _ensure_model(ctx, cell):
    m = cell.get("model", "gptq_w3")
    _ensure_student(ctx)
    if m == "gptq_w3":
        return ctx.paths.models / _student_key(ctx.cfg)
    name = m.split(":", 1)[1]
    if not (ctx.paths.models / _lora_key(name) / "QUANT_DONE").exists():
        if not _lora_file(ctx.paths, name).exists():
            raise RuntimeError(f"LoRA 가 없음: {name} (학습 단계 t_{name} 가 먼저 끝나야 함)")
        ctx.step(f"{name}: 저장된 LoRA 로 모델 다시 만들기")
        X._run_in_child(ctx, "fork_train", name)
    return ctx.paths.models / _lora_key(name)


def _kv_args(ctx, cell):
    kv = cell.get("kv")
    if not kv:
        return {}, None
    pr = _probe(ctx)
    if not pr.get("supported", {}).get(kv):
        raise StageNotReady(f"{kv} 미지원 (kv_probe 결과) → 이 셀 생략")
    skip = _skip_list(ctx.paths, ctx.cfg, cell.get("skip", "boundary"))
    if skip is not None and not pr.get("override_ok"):
        if cell.get("skip", "boundary") == "boundary":
            skip = None  # vLLM 기본이 경계층 보호
        else:
            raise StageNotReady("층 제외 지정이 vLLM 에 적용되지 않음 (kv_probe) → 이 셀 생략")
    return {"kv_cache_dtype": kv, "kv_skip_layers": None if skip is None else ",".join(map(str, skip))}, skip


def eval_cell(ctx, cell, phase):
    """phase: pilot(파일럿 벤치마크만) | full. full 은 파일럿 단계의 결과 파일을 이어 받는다."""
    import os

    f = _f(ctx.cfg)
    X._restore_results(ctx)
    ev = X._ev(ctx)
    benches = [f["pilot_bench"]] if phase == "pilot" else _benches(ctx.cfg)
    extra, skip = _kv_args(ctx, cell)
    pilot_dir = ctx.paths.results / f"p_{cell['name']}"
    summaries, collapsed, model = {}, False, None
    skip_log = ctx.work / "skip_log.jsonl"
    for b in benches:
        out = ctx.results / f"{b}.jsonl"
        n = X._problems(ctx, b, ev["limit"].get(b))[1]
        src = pilot_dir / f"{b}.jsonl"
        if phase == "full" and len(UnitStore(out).done()) < n and src.exists() and len(UnitStore(src).done()) >= n:
            X._copy_lines(src, out)
        if len(UnitStore(out).done()) < n:
            model = model or _ensure_model(ctx, cell)
            ppath = X._problems(ctx, b, ev["limit"].get(b))[0]
            ctx.step(f"{cell['name']} · {b} 생성/채점")
            os.environ["QWER_SKIP_LOG"] = str(skip_log)
            try:
                X._worker(ctx, "gen", model, out, 0, n, f"{cell['name']} · {b}", expect=n, problems=ppath,
                          n=ev["samples"].get(b, 1), max_tokens=ev["max_tokens"], max_model_len=ev["max_tokens"] + 2048,
                          temperature=ev["temperature"], top_p=ev["top_p"], top_k=ev["top_k"], chunk=ev["chunk"],
                          tp=ev["tp"], gpu_util=ev["gpu_util"], stream=ev["stream"], **extra)
            finally:
                os.environ.pop("QWER_SKIP_LOG", None)
        summaries[b] = A.summary(A.load(out))
        if b == f["pilot_bench"] and summaries[b]["acc"] < f["collapse_min_acc"]:
            collapsed = True
            ctx.log(f"붕괴 규칙: {b} 정확도 {summaries[b]['acc']:.1f}% < {f['collapse_min_acc']}% → 나머지 생략")
            break
    used = [json.loads(l)["used"] for l in open(skip_log, encoding="utf-8")] if skip_log.exists() else []
    if skip is not None and used and any(u != [str(s) for s in skip] for u in used):
        raise RuntimeError(f"vLLM 이 다른 층 제외 목록을 썼음: 기대 {skip}, 실제 {used[-1]}")
    ctx.metrics(summary=summaries, collapsed=collapsed, cell=cell, skip=skip, skip_used=used[-1] if used else None)
    return {"collapsed": collapsed, **{b: round(s["acc"], 1) for b, s in summaries.items()}}


def pilot(ctx, cell, gated):
    if gated and not (_gate_passed(ctx) or _f(ctx.cfg)["profile_on_fail"] or cell.get("run_on_fail")):
        _require_gate(ctx, "KV 프로필")
    return eval_cell(ctx, cell, "pilot")


def full(ctx, cell):
    _require_gate(ctx)
    return eval_cell(ctx, cell, "full")


def gate(ctx):
    """사전 규칙: 파일럿 벤치마크에서 fork 학생이 GPTQ W3 보다 gate_min_pt 이상 높으면 통과. 결과를 보기 전에 고정."""
    f = _f(ctx.cfg)
    b = f["pilot_bench"]
    new = A.load(ctx.paths.results / f"p_{f['pilot_cell']}" / f"{b}.jsonl")
    base = A.load(ctx.paths.results / "reuse" / f["baseline_cell"] / f"{b}.jsonl")
    if not base:
        raise RuntimeError(f"기준선 {f['baseline_cell']} 의 {b} 결과가 없음 (reuse 설정 확인)")
    sn, sb = A.summary(new), A.summary(base)
    diff = sn["acc"] - sb["acc"]
    paired = A.paired(new, base, "ok")
    passed = diff >= f["gate_min_pt"]
    ctx.table(["Model", "Benchmark", "Acc. (%)", "Mean tok.", "Trunc. (%)"],
              [[f["baseline_cell"], b, sb["acc"], sb["mean_tok"], sb["trunc"]],
               [f["pilot_cell"], b, sn["acc"], sn["mean_tok"], sn["trunc"]]], "pilot",
              f"Pilot gate on {b}: pass if the fork-recovered model gains at least {f['gate_min_pt']} points over GPTQ W3.")
    ctx.metrics(passed=passed, diff_pt=diff, paired=paired, threshold=f["gate_min_pt"], pilot=sn, baseline=sb)
    ctx.log(f"1단계 판정: {b} {sb['acc']:.1f} → {sn['acc']:.1f} ({diff:+.1f}pt) → {'통과' if passed else '미통과'}")
    return {"passed": passed, "diff_pt": round(diff, 1)}


# ---------------------------------------------------------------- 종합

def cell_dirs(results_dir, cfg):
    """셀 이름 → 결과 폴더 (본 평가 > 파일럿 > 재사용)."""
    out = {}
    for name in _f(cfg)["reuse"]:
        if any((results_dir / "reuse" / name).glob("*.jsonl")):  # 결과가 다 차지 않은 기준선(예: 중단된 W4)은 뺀다
            out[name] = results_dir / "reuse" / name
    for c in _cells(cfg):
        for d in (results_dir / f"f_{c['name']}", results_dir / f"p_{c['name']}"):
            if any(d.glob("*.jsonl")):
                out[c["name"]] = d
                break
    return out


def collect(results_dir, cfg):
    """셀별 요약, 파일럿 벤치마크 비교, hard set 짝 비교, 사전 대비(Holm). 로컬에서도 돈다."""
    f, benches, hard = _f(cfg), cfg["eval"]["benchmarks"], _hard(cfg)
    data = {}
    for name, d in cell_dirs(results_dir, cfg).items():
        data[name] = {b: A.load(d / f"{b}.jsonl") for b in benches}
    nprob = {b: max((len(v[b]) for v in data.values()), default=0) for b in benches}
    for v in data.values():
        v["hard"] = A.pool(*(v[b] for b in hard)) if all(v[b] and len(v[b]) == nprob[b] for b in hard) else {}
    base = data.get(f["baseline_cell"], {})
    out = {"cells": {}, "contrasts": {}}
    for name, v in data.items():
        row = {}
        for s in benches + ["hard"]:
            if not v.get(s):
                continue
            row[s] = {"summary": A.summary(v[s])}
            if base.get(s) and name != f["baseline_cell"]:
                row[s]["vs_gptq"] = A.paired(v[s], base[s], "ok")
            if data.get("bf16", {}).get(s) and name != "bf16":
                row[s]["vs_bf16"] = A.paired(v[s], data["bf16"][s], "ok")
        out["cells"][name] = row
    pvals = {}
    for a, b in cfg.get("contrasts", []):
        if data.get(a, {}).get("hard") and data.get(b, {}).get("hard"):
            k = f"{a} vs {b}"
            out["contrasts"][k] = {"acc": A.paired(data[a]["hard"], data[b]["hard"], "ok"),
                                   "ntok": A.paired(data[a]["hard"], data[b]["hard"], "ntok"),
                                   "trunc": A.paired(data[a]["hard"], data[b]["hard"], "trunc")}
            pvals[k] = out["contrasts"][k]["acc"]["p"]
    for k, p in A.holm(pvals).items():
        out["contrasts"][k]["p_holm"] = p
    # 파일럿 벤치마크 대비(기술 통계, 보정 없음): 판정에 떨어져 본 평가가 없을 때도 KV 배분 비교를 볼 수 있게
    out["pilot_contrasts"] = {}
    pb = f["pilot_bench"]
    for a, b in cfg.get("contrasts", []):
        if data.get(a, {}).get(pb) and data.get(b, {}).get(pb):
            out["pilot_contrasts"][f"{a} vs {b}"] = {"set": pb, "acc": A.paired(data[a][pb], data[b][pb], "ok"),
                                                     "ntok": A.paired(data[a][pb], data[b][pb], "ntok")}
    return out


def memory(cfg_hf, lora_r=0, kv=None, skip=(), tokens=32768, bits=3, group=128):
    """가중치(W{bits} g{group}, 임베딩 BF16, LoRA BF16)와 KV 캐시(tokens 개)의 GiB."""
    from .. import fork as K

    d = getattr(cfg_hf, "head_dim", None) or cfg_hf.hidden_size // cfg_hf.num_attention_heads
    h, i, L = cfg_hf.hidden_size, cfg_hf.intermediate_size, cfg_hf.num_hidden_layers
    q, kvd = cfg_hf.num_attention_heads * d, cfg_hf.num_key_value_heads * d
    lin = L * (h * q + 2 * h * kvd + q * h + 3 * h * i)
    emb = cfg_hf.vocab_size * h * (1 if getattr(cfg_hf, "tie_word_embeddings", False) else 2)
    per = 16 if bits >= 16 else bits + (16 + bits) / group  # BF16 이면 그룹 scale·zero 없음
    wbytes = lin * per / 8 + emb * 2 + K.lora_params(cfg_hf, lora_r) * 2 * (lora_r > 0)
    kvbytes = K.kv_bytes_per_token(cfg_hf, kv, skip) * tokens
    return {"weights_gib": wbytes / 2**30, "kv_gib": kvbytes / 2**30, "total_gib": (wbytes + kvbytes) / 2**30}


def report(ctx):
    res = collect(ctx.paths.results, ctx.cfg)
    f = _f(ctx.cfg)
    rows = []
    for name, row in res["cells"].items():
        for s in (f["pilot_bench"], "hard"):
            if s in row:
                sm = row[s]["summary"]
                rows.append([name, s, sm["acc"], sm["mean_tok"], sm["trunc"],
                             S._fmt_ci(row[s].get("vs_gptq"), 100), S._fmt_ci(row[s].get("vs_bf16"), 100)])
    ctx.table(["Cell", "Set", "Acc. (%)", "Mean tok.", "Trunc. (%)", "dAcc vs GPTQ W3", "dAcc vs BF16"], rows, "results",
              "All cells, paired bootstrap over problems (2,000 resamples).")
    crow = [[k, S._fmt_ci(v["acc"], 100), f"{v['acc']['p']:.3f}", f"{v['p_holm']:.3f}", S._fmt_ci(v["ntok"], 1, 0),
             S._fmt_ci(v["trunc"], 100)] for k, v in res["contrasts"].items()]
    if crow:
        ctx.table(["Contrast", "dAcc (pt)", "p", "p (Holm)", "dTok", "dTrunc (pt)"], crow, "contrasts",
                  "Pre-registered contrasts on the hard set (AIME 2024, AIME 2025, HMMT Feb 2025), Holm-corrected.")
    prow = [[k, v["set"], S._fmt_ci(v["acc"], 100), f"{v['acc']['p']:.3f}", S._fmt_ci(v["ntok"], 1, 0)]
            for k, v in res["pilot_contrasts"].items()]
    if prow:
        ctx.table(["Contrast", "Set", "dAcc (pt)", "p", "dTok"], prow, "pilot_contrasts",
                  "Pre-registered contrasts on the pilot benchmark only (descriptive, not corrected).")
    try:
        from transformers import AutoConfig

        hf = AutoConfig.from_pretrained(ctx.cfg["model"])
        sens = read_json(_sens_path(ctx.paths), {})
        mrows = []
        for c in [{"name": n} for n in f["reuse"]] + _cells(ctx.cfg):
            if c["name"] not in res["cells"]:
                continue
            bits = 16 if c["name"] == "bf16" else 4 if "w4" in c["name"] else 3
            r = _lcfg(ctx.cfg, {})["r"] if str(c.get("model", "")).startswith("lora:") else 0
            skip = {"boundary": sens.get("skip_boundary"), "fork": sens.get("skip_fork"), "all": sens.get("skip_all")}.get(
                c.get("skip", "boundary")) or []
            m = memory(hf, r, c.get("kv"), skip, bits=bits)
            mrows.append([c["name"], m["weights_gib"], m["kv_gib"], m["total_gib"]])
        ctx.table(["Cell", "Weights (GiB)", "KV @32k (GiB)", "Total (GiB)"], mrows, "memory",
                  "Analytic memory per sequence of 32,768 tokens. LoRA factors are counted in BF16.", fmt="{:.2f}")
    except Exception as e:  # noqa: BLE001 — 메모리 표가 없어도 보고서는 만든다
        ctx.log(f"메모리 표 생략: {e!r}")
    g = read_json(ctx.paths.results / "gate" / "metrics.json", {})
    if g:
        ctx.note(f"Pilot gate ({f['pilot_bench']}): {g['baseline']['acc']:.1f}% (GPTQ W3) to {g['pilot']['acc']:.1f}% "
                 f"({g['diff_pt']:+.1f} pt); {'passed' if g['passed'] else 'not passed'} at {g['threshold']} pt.")
    ctx.metrics(**res, gate=g)
    return {"cells": len(res["cells"]), "contrasts": len(res["contrasts"]), "gate": g.get("passed")}


# ---------------------------------------------------------------- 단계 목록

def specs(cfg):
    f = _f(cfg)
    cells = {c["name"]: c for c in _cells(cfg)}
    names = [v["name"] for v in _variants(cfg)]
    if len(set(names)) != len(names) or "fork" not in names or f["pilot_cell"] not in cells:
        raise ValueError("variants 에 fork 가 있어야 하고 pilot_cell 이 cells 에 있어야 함")

    def needs(c):
        r = ["student"]
        m = c.get("model", "gptq_w3")
        if m.startswith("lora:"):
            r = [f"t_{m.split(':', 1)[1]}"]
        if c.get("kv"):
            r += ["kv_probe"]
        if c.get("skip") in ("fork", "all", "boundary") and c.get("kv"):
            r += ["kv_sens"]
        return r

    def tneeds(v):
        return ["student"] + (["kv_sens", "kv_probe"] if v.get("kv") else [])

    out = [StageSpec("env", "환경 점검", X.env, 2),
           StageSpec("reuse", "기준선 결과 재사용", reuse, 2, ["env"]),
           StageSpec("kv_probe", "TurboQuant 지원 점검", kv_probe, 10, ["env"]),
           StageSpec("student", "GPTQ W3 학생", student, 40, ["env"]),
           StageSpec("kv_sens", "KV 층별 민감도", kv_sens, 15, ["student"]),
           StageSpec("t_fork", "분기 토큰 복원 학습 (fork)", lambda ctx: train_variant(ctx, "fork", False), 40, tneeds(_variant(cfg, "fork")))]
    pc = cells[f["pilot_cell"]]
    out.append(StageSpec(f"p_{pc['name']}", f"파일럿 {pc['name']} · {f['pilot_bench']}",
                         lambda ctx, c=pc: pilot(ctx, c, False), 70, needs(pc)))
    out.append(StageSpec("gate", "1단계 판정", gate, 1, [f"p_{pc['name']}", "reuse"]))
    for c in _cells(cfg):
        if c["name"] != pc["name"] and not c.get("model", "gptq_w3").startswith("lora:"):
            out.append(StageSpec(f"p_{c['name']}", f"프로필 {c['name']} · {f['pilot_bench']}",
                                 lambda ctx, c=c: pilot(ctx, c, True), 70, needs(c) + ["gate"]))
    for v in _variants(cfg):
        if v["name"] != "fork":
            out.append(StageSpec(f"t_{v['name']}", f"학습 {v['name']}", lambda ctx, n=v["name"]: train_variant(ctx, n, True),
                                 40, tneeds(v) + ["gate"]))
    for c in _cells(cfg):
        if c.get("phase") == "full":
            req = needs(c) + ["gate"]
            if f"p_{c['name']}" in {s.name for s in out}:
                req.append(f"p_{c['name']}")
            out.append(StageSpec(f"f_{c['name']}", f"본 평가 {c['name']}", lambda ctx, c=c: full(ctx, c), 240, req))
    out.append(StageSpec("report", "종합 (짝 비교·대비·메모리)", report, 2, ["gate"]))
    return out
