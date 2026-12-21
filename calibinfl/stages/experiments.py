"""REPO 실제 실험 파이프라인 (A100 + vLLM + transformers).

단계: 환경 점검 → BF16 기준 평가 → calibration 트레이스 → PTQ(RTN·GPTQ·REPO-PTQ) → 양자화 모델 평가
      → REPO-BT(학습 + 평가) → [REPO-E2E] → 효율·CPS.  [ ] 는 아직 구현 대기(보류로 표시되고 논문 자리는 TBD 로 남음).

재개 단위: 평가는 문제 하나, PTQ 는 디코더 층 하나, 효율은 비트 하나.
git 에는 요약(정답 여부·길이), calibration 창(약 1MB), 엔트로피, 그림·표만 올라가고
생성 텍스트·양자화 모델은 work_dir/models_dir 에 남는다(잃어도 다시 만들 수 있음).
"""
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

from ..runtime import StageNotReady, StageSpec, UnitStore

PKG_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GROUP = {8: 128, 4: 128, 3: 128, 2: 64}
HARD_FIRST = ["aime25", "aime24", "math500"]


# ---------------------------------------------------------------- 공통

def _ev(ctx):
    e = {"benchmarks": ["math500", "aime24", "aime25"], "samples": {"math500": 1, "aime24": 8, "aime25": 8},
         "limit": {}, "max_tokens": 32768, "temperature": 0.6, "top_p": 0.95, "top_k": -1, "chunk": 64,
         "tp": 1, "gpu_util": 0.9, "save_text": False, "stream": 1}
    e.update(ctx.cfg.get("eval", {}))
    return e


def _group(ctx, bits):
    return {int(k): v for k, v in ctx.cfg.get("group", {}).items()}.get(bits, DEFAULT_GROUP[bits])


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _problems(ctx, bench, limit=None):
    """문제 목록을 work/problems/ 에 한 번 만들어 두고 재사용(재개 때 같은 문제 순서 보장)."""
    path = ctx.paths.work / "problems" / f"{bench}{'_' + str(limit) if limit else ''}.jsonl"
    if not path.exists():
        from ..grading import load_problems

        probs = load_problems(bench, limit, sources=ctx.cfg.get("eval", {}).get("benchmark_sources"))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in probs), encoding="utf-8")
        tmp.replace(path)
    return path, sum(1 for _ in open(path, encoding="utf-8"))


def _copy_lines(src, dst):
    """jsonl 을 완결된 줄까지만 원자적으로 복사한다."""
    data = src.read_bytes()
    data = data[:data.rfind(b"\n") + 1]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dst)


def _backup_results(ctx):
    """진행 중 결과(results 는 Colab 로컬 디스크)를 Drive 의 work_dir 로 복사. 런타임이 바뀌어도 문제 단위로 재개된다."""
    root = ctx.paths.work / "results_backup" / ctx.name
    for f in ctx.results.rglob("*.jsonl"):
        dst = root / f.relative_to(ctx.results)
        if not dst.exists() or dst.stat().st_size < f.stat().st_size:
            _copy_lines(f, dst)


def _restore_results(ctx):
    root = ctx.paths.work / "results_backup" / ctx.name
    n = 0
    for f in root.rglob("*.jsonl"):
        dst = ctx.results / f.relative_to(root)
        if not dst.exists() or dst.stat().st_size < f.stat().st_size:
            _copy_lines(f, dst)
            n += 1
    if n:
        ctx.log(f"Drive 백업에서 결과 파일 {n}개 복원")


def _stop_proc(proc):
    """하위 프로세스와 그 자식(vLLM 엔진)을 끝낸다. 오래 걸려도 예외를 내지 않아 중단이 단계 실패로 바뀌지 않는다."""
    def send(sig):
        try:
            os.killpg(proc.pid, sig) if os.name == "posix" else proc.send_signal(sig)
        except (ProcessLookupError, PermissionError):
            pass

    send(signal.SIGTERM)
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        send(signal.SIGKILL if os.name == "posix" else signal.SIGTERM)
        proc.kill()
        proc.wait()


def _worker(ctx, mode, model, out, base=0, grand_total=None, msg="", expect=None, **kw):
    """eval_worker 를 별도 프로세스로 돌리며 결과 줄 수로 진행률을 갱신한다. expect: 끝났을 때 있어야 할 문제 수."""
    cmd = [sys.executable, "-m", "calibinfl.eval_worker", mode, "--model", str(model), "--out", str(out)]
    for k, v in kw.items():
        if v is not None:
            cmd += [f"--{k.replace('_', '-')}", str(v)]
    log_path = ctx.work / "worker.log"
    with open(log_path, "a", encoding="utf-8") as logf:
        logf.write(f"\n$ {' '.join(cmd)}\n")
        logf.flush()
        proc = subprocess.Popen(cmd, cwd=PKG_ROOT, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        store = UnitStore(out) if mode == "gen" else None
        last_backup = time.time()
        try:
            while proc.poll() is None:
                time.sleep(10)
                if store and grand_total:
                    n = len(store.records())
                    ctx.progress(base + n, grand_total, f"{msg} ({n}문제 완료)")
                if time.time() - last_backup >= 60:
                    _backup_results(ctx)
                    last_backup = time.time()
        except BaseException:
            _stop_proc(proc)
            raise
        finally:
            _backup_results(ctx)
    if proc.returncode != 0:
        raise RuntimeError(f"작업자 실패 (code {proc.returncode}):\n{_log_digest(log_path)}")
    if expect is not None and len(UnitStore(out).done()) < expect:
        raise RuntimeError(f"작업자가 정상 종료했지만 결과가 모자람: {len(UnitStore(out).done())}/{expect} ({out})\n"
                           f"{_log_digest(log_path)}")


def _log_digest(log_path, n=15):
    """실패한 하위 프로세스 로그에서 근본 원인 줄(…Error: …)과 마지막 n 줄을 뽑는다."""
    lines = open(log_path, encoding="utf-8", errors="replace").readlines()[-400:]
    causes = [l for l in lines if ("Error" in l or "error:" in l) and "Traceback" not in l][-8:]
    return "원인 후보:\n" + "".join(causes) + "\n마지막 줄:\n" + "".join(lines[-n:])


class _ChildCtx:
    """하위 프로세스용 가벼운 ctx: 진행률은 파일로, 로그는 실행 로그에 쓴다."""

    def __init__(self, job):
        from ..runtime import Paths

        self.cfg = job["cfg"]
        self.paths = Paths(run=job["run"], work=Path(job["work"]), repo=Path(job["repo"]),
                           models=Path(job["models"]), to_paper=job["to_paper"])
        self.name = job["stage"]
        self.work = self.paths.work / "stages" / self.name
        self._progress = Path(job["progress"])

    def progress(self, done, total, msg=None):
        from ..runtime import atomic_write_json

        atomic_write_json(self._progress, {"done": done, "total": total, "msg": msg})

    def log(self, msg):
        from ..runtime import fmt_ts

        line = f"[{fmt_ts(time.time())}] [{self.name}] {msg}"
        print(line, flush=True)
        with open(self.paths.log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    step = log


def _run_in_child(ctx, func, *args):
    """GPU 를 쓰는 작업(REPO-BT 학습)을 별도 프로세스에서 돌린다. 끝나면 프로세스와 함께 GPU 메모리가 반환되어
    뒤이은 vLLM 이 메모리 부족으로 시작에 실패하지 않는다. 진행률 파일을 읽어 모니터에 전달."""
    from ..runtime import read_json

    prog = ctx.work / "child_progress.json"
    prog.unlink(missing_ok=True)
    (ctx.work / "child_result.json").unlink(missing_ok=True)
    job_path = ctx.work / "child_job.json"
    p = ctx.paths
    job_path.write_text(json.dumps({"cfg": ctx.cfg, "run": p.run, "work": str(p.work), "repo": str(p.repo),
                                    "models": str(p.models), "to_paper": p.to_paper, "stage": ctx.name,
                                    "progress": str(prog), "func": func, "args": args}, ensure_ascii=False),
                        encoding="utf-8")
    log_path = ctx.work / "child.log"
    with open(log_path, "a", encoding="utf-8") as logf:
        proc = subprocess.Popen([sys.executable, "-m", "calibinfl.stages.experiments", str(job_path)],
                                cwd=PKG_ROOT, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while proc.poll() is None:
                time.sleep(10)
                pr = read_json(prog)
                if pr:
                    ctx.progress(pr["done"], pr["total"], pr.get("msg"))
        except BaseException:
            _stop_proc(proc)
            raise
    if proc.returncode != 0:
        raise RuntimeError(f"하위 프로세스 실패 (code {proc.returncode}):\n{_log_digest(log_path)}")
    return read_json(ctx.work / "child_result.json")


def _eval_model(ctx, model, tag, base, grand_total, **extra):
    """벤치마크 전부를 평가. 결과: results/<단계>/<tag>/<bench>.jsonl. 끝난 문제 수를 돌려준다."""
    ev = _ev(ctx)
    for bench in ev["benchmarks"]:
        ppath, n = _problems(ctx, bench, ev["limit"].get(bench))
        out = ctx.results / tag / f"{bench}.jsonl"
        text_out = ctx.paths.work / "generations" / ctx.name / tag / f"{bench}.jsonl" if ev["save_text"] else None
        if len(UnitStore(out).done()) < n:
            ctx.step(f"{tag} · {bench} 생성/채점")
            _worker(ctx, "gen", model, out, base, grand_total, f"{tag} · {bench}", expect=n, problems=ppath,
                    text_out=text_out, n=ev["samples"].get(bench, 1), max_tokens=ev["max_tokens"],
                    max_model_len=ev["max_tokens"] + 2048, temperature=ev["temperature"], top_p=ev["top_p"],
                    top_k=ev["top_k"], chunk=ev["chunk"], tp=ev["tp"], gpu_util=ev["gpu_util"], stream=ev["stream"], **extra)
        base += n
        ctx.progress(base, grand_total, f"{tag} · {bench} 완료")
    return base


def _n_problems(ctx):
    ev = _ev(ctx)
    return sum(_problems(ctx, b, ev["limit"].get(b))[1] for b in ev["benchmarks"])


def _stats(path):
    samples = [s for r in UnitStore(path).records() for s in r["samples"]]
    if not samples:
        return None
    toks = sorted(s["ntok"] for s in samples)
    ok = [s for s in samples if s["ok"]]
    return {"acc": 100 * len(ok) / len(samples), "mean": statistics.mean(toks), "median": statistics.median(toks),
            "p90": toks[int(0.9 * (len(toks) - 1))], "trunc": 100 * sum(s["trunc"] for s in samples) / len(samples),
            "total_tok": sum(toks), "n_correct": len(ok), "n": len(samples), "toks": toks,
            "mean_correct": statistics.mean(s["ntok"] for s in ok) if ok else None}


def _ctir_all(ss, ref):
    """모든 샘플을 합친 CTIR (논문 식의 정의). ss, ref: {벤치마크: _stats}"""
    mean = lambda d: sum(s["total_tok"] for s in d.values()) / sum(s["n"] for s in d.values())
    return 100 * (mean(ss) / mean(ref) - 1)


def _weight_gib(path):
    p = Path(path)
    if not p.exists():  # Hub 모델 이름이면 이미 받아 둔 캐시에서 크기를 잰다
        try:
            from huggingface_hub import snapshot_download

            p = Path(snapshot_download(str(path), allow_patterns=["*.safetensors"]))
        except Exception:  # noqa: BLE001 — 크기를 못 재도 속도 측정은 계속
            return None
    return sum(f.stat().st_size for f in p.glob("*.safetensors")) / 2**30


def _hardest(benches):
    return next((b for b in HARD_FIRST if b in benches), benches[0])


# ---------------------------------------------------------------- 단계

def env(ctx):
    ctx.step("하드웨어·소프트웨어 확인")
    out = subprocess.run([sys.executable, str(PKG_ROOT / "check_env.py"), "--models", ctx.cfg.get("model_key", "qwen3-4b")],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    (ctx.results / "check_env.txt").write_text(out.stdout + out.stderr, encoding="utf-8")
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True)
    if smi.returncode != 0 or not smi.stdout.strip():
        raise RuntimeError("CUDA GPU 를 찾지 못함 (nvidia-smi 실패). GPU 런타임인지 확인")
    gpus = smi.stdout.strip().splitlines()
    import torch

    rows = [["GPU", f"{gpus[0].split(',')[0]} x{len(gpus)}"], ["GPU memory", gpus[0].split(",")[1].strip()],
            ["Driver", gpus[0].split(",")[2].strip()], ["PyTorch", torch.__version__], ["CUDA", torch.version.cuda]]
    for mod in ("vllm", "transformers", "gptqmodel"):
        try:
            from importlib.metadata import version
            rows.append([mod, version(mod)])
        except Exception:
            rows.append([mod, "not installed"])
    ctx.table(["Component", "Version / spec"], rows, "hardware", "Hardware and software used for all experiments.")
    ctx.metrics(gpus=gpus)
    return {"gpu": gpus[0]}


def bf16_eval(ctx):
    _restore_results(ctx)
    plt = _plt()
    ev = _ev(ctx)
    _eval_model(ctx, ctx.cfg["model"], "bf16", 0, _n_problems(ctx))
    rows, stats = [], {}
    for b in ev["benchmarks"]:
        s = _stats(ctx.results / "bf16" / f"{b}.jsonl")
        stats[b] = {k: v for k, v in s.items() if k != "toks"}
        rows.append([b, s["acc"], s["mean"], s["median"], s["p90"], s["trunc"]])
    ctx.table(["Benchmark", "Acc. (%)", "Mean tok.", "Median tok.", "P90 tok.", "Trunc. (%)"], rows,
              "reference", f"BF16 reference of {ctx.cfg['model'].split('/')[-1]} (pass@1, sampled).")
    fig, axes = plt.subplots(1, len(ev["benchmarks"]), figsize=(3.2 * len(ev["benchmarks"]), 2.6))
    for ax, b in zip(list(getattr(axes, "flat", [axes])), ev["benchmarks"]):
        ax.hist(_stats(ctx.results / "bf16" / f"{b}.jsonl")["toks"], bins=30, color="#3b82f6")
        ax.set_title(b)
        ax.set_xlabel("Generated tokens")
    ctx.figure(fig, "length_hist", "Output-length distribution of the BF16 model.", width=r"\linewidth")
    plt.close("all")
    ctx.metrics(bf16=stats)
    return {b: round(s["acc"], 1) for b, s in stats.items()}


def calib_traces(ctx):
    """BF16 모델이 OpenR1-Math 문제를 스스로 풀게 하고, 트레이스 전 구간에서 seq_len 창을 뽑는다."""
    import random

    import torch
    from transformers import AutoTokenizer

    _restore_results(ctx)
    c = {"source": "openr1_math", "n_problems": 512, "max_tokens": 16384, "n_windows": 128, "seq_len": 2048,
         "seed": 0, "only_correct": False}
    c.update(ctx.cfg.get("calib", {}))
    ppath, n = _problems(ctx, c["source"], c["n_problems"])
    out = ctx.results / "traces_summary.jsonl"
    text_out = ctx.paths.work / "traces.jsonl"
    if len(UnitStore(out).done()) < n or not text_out.exists():
        ctx.step("calibration 트레이스 생성")
        _worker(ctx, "gen", ctx.cfg["model"], out, 0, n + 1, "트레이스", expect=n, problems=ppath, text_out=text_out, n=1,
                max_tokens=c["max_tokens"], max_model_len=c["max_tokens"] + 2048, temperature=0.6, top_p=0.95,
                chunk=_ev(ctx)["chunk"], tp=_ev(ctx)["tp"], gpu_util=_ev(ctx)["gpu_util"], stream=_ev(ctx)["stream"])
    ctx.step("calibration 창 만들기")
    tok = AutoTokenizer.from_pretrained(ctx.cfg["model"])
    ok = {r["key"]: r["samples"][0]["ok"] for r in UnitStore(out).records()}
    stream = []
    for r in UnitStore(text_out).records():
        if c["only_correct"] and not ok.get(r["key"]):
            continue
        stream += tok(r["prompt"] + r["responses"][0], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    L = c["seq_len"]
    rng = random.Random(c["seed"])
    starts = sorted(rng.randrange(0, len(stream) - L) for _ in range(c["n_windows"]))
    windows = torch.tensor([stream[s:s + L] for s in starts], dtype=torch.int32)
    torch.save(windows, ctx.results / "windows.pt")  # 약 1MB: git 에 올려 어디서든 같은 calibration 재현
    ctx.progress(n + 1, n + 1, "완료")
    s = _stats(out)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    ax.hist(s["toks"], bins=40, color="#3b82f6")
    ax.set_xlabel("Trace length (tokens)")
    ax.set_ylabel("Traces")
    ctx.figure(fig, "trace_len", "Length of self-generated calibration traces.", width=r"0.6\linewidth")
    plt.close("all")
    ctx.note(f"Calibration uses {c['n_windows']} windows of {L} tokens sampled uniformly over {len(stream):,} "
             f"tokens of self-generated traces on {n} {c['source']} problems "
             f"(BF16 solves {s['acc']:.1f}\\%, mean trace length {s['mean']:.0f} tokens, "
             f"{s['trunc']:.1f}\\% truncated).")
    return {"stream_tokens": len(stream), "acc": round(s["acc"], 1)}


def _methods(ctx):
    return ctx.cfg.get("ptq", {}).get("methods", [{"name": "rtn"}, {"name": "gptq", "alpha": 0.0},
                                                  {"name": "calibinfl_ptq", "alpha": 2.0}])


def _units(ctx):
    return [(m, b) for m in _methods(ctx) for b in ctx.cfg.get("bits", [4, 3, 2])]


def _key(ctx, m, b):
    return f"{m['name']}_w{b}g{_group(ctx, b)}"


def _load_fp(ctx):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(ctx.cfg["model"], torch_dtype=torch.bfloat16,
                                                 device_map="cuda" if torch.cuda.is_available() else None)
    model.eval()
    return model


def _entropy(ctx, windows):
    import torch

    from ..quant import token_entropy

    path = ctx.paths.results / "ptq" / "entropy.pt"
    if path.exists():
        return torch.load(path).float()
    ctx.step("BF16 다음 토큰 엔트로피 계산 (REPO-PTQ 가중치)")
    ent = token_entropy(_load_fp(ctx), windows)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ent.half(), path)  # 약 0.5MB: git 에 올림
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    return ent


def _quantize_unit(ctx, m, b, progress=None):
    """한 설정을 양자화해 models_dir/<key> 에 저장. 층 단위 체크포인트로 재개."""
    import gc

    import torch
    from transformers import AutoTokenizer

    from ..quant import quantize_model

    key = _key(ctx, m, b)
    out = ctx.paths.models / key
    if (out / "QUANT_DONE").exists():
        return None
    windows_path = ctx.paths.results / "calib_traces" / "windows.pt"
    if not windows_path.exists():
        raise RuntimeError("calibration 창(results/.../calib_traces/windows.pt)이 없음 → --redo calib_traces")
    windows = torch.load(windows_path).long()
    weights = None
    if m.get("alpha"):
        ent = _entropy(ctx, windows)
        weights = 1 + m["alpha"] * ent / ent.mean()
    model = _load_fp(ctx)
    pcfg = ctx.cfg.get("ptq", {})
    t0 = time.time()
    errors = quantize_model(model, m["name"], b, _group(ctx, b), windows=windows, weights=weights,
                            ckpt_dir=ctx.paths.work / "ckpt" / key, damp=pcfg.get("damp", 0.01),
                            mb=pcfg.get("mb", 4), progress=progress)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    AutoTokenizer.from_pretrained(ctx.cfg["model"]).save_pretrained(tmp)
    (tmp / "QUANT_DONE").write_text(json.dumps({"key": key, **m, "bits": b}))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    shutil.rmtree(ctx.paths.work / "ckpt" / key, ignore_errors=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"seconds": time.time() - t0, "errors": errors}


def ptq(ctx):
    _restore_results(ctx)
    units = _units(ctx)
    store = ctx.units()
    done = store.done()
    for i, (m, b) in enumerate(units):
        key = _key(ctx, m, b)
        if key in done:
            continue
        ctx.step(f"{key} 양자화")
        res = _quantize_unit(ctx, m, b, lambda j, n, dt, i=i, key=key:
                             ctx.progress(i + j / n, len(units), f"{key} · 층 {j}/{n} ({dt / 60:.1f}분)"))
        res = res or {"seconds": None, "errors": []}  # 모델은 있는데 기록이 없던 경우
        layer_err = [statistics.mean(e.values()) if e else None for e in res["errors"]]
        store.add(key, method=m["name"], alpha=m.get("alpha", 0), bits=b, group=_group(ctx, b),
                  seconds=res["seconds"], layer_err=layer_err)
        _backup_results(ctx)
        ctx.progress(i + 1, len(units), f"{key} 완료")
    recs = store.records()
    ctx.table(["Setting", "Bits", "Group", "Time (min)", "Mean rel. error"],
              [[r["key"], r["bits"], r["group"], (r["seconds"] or 0) / 60,
                statistics.mean([e for e in r["layer_err"] if e is not None]) if r["layer_err"] else None]
               for r in recs], "cost", "Quantization cost and mean layer-wise relative reconstruction error.",
              fmt="{:.3g}")
    plt = _plt()
    show_bits = 3 if 3 in {r["bits"] for r in recs} else min(r["bits"] for r in recs)
    fig, ax = plt.subplots(figsize=(5, 2.8))
    for r in recs:
        if r["bits"] == show_bits and r["layer_err"]:
            ax.plot(range(len(r["layer_err"])), r["layer_err"], label=r["method"])
    ax.set_xlabel("Decoder layer")
    ax.set_ylabel("Relative error")
    ax.set_yscale("log")
    ax.legend()
    ctx.figure(fig, "layer_error", f"Layer-wise relative reconstruction error at W{show_bits} "
                                   "(Hessian-weighted; REPO-PTQ uses the entropy-weighted Hessian).",
               width=r"0.6\linewidth")
    plt.close("all")
    return {"units": len(recs)}


def not_ready(reason):
    def fn(ctx):
        raise StageNotReady(reason)
    return fn


def _bt_cfg(ctx):
    c = {"lambda": 1.0, "alpha": 2.0, "epochs_block": 2, "lr_w": 2e-5, "lr_s": 1e-4, "mb": 2,
         "epochs_e2e": 2, "lr_e2e": 2e-5, "ckpt_every": 50, "grad_checkpointing": True}
    c.update(ctx.cfg.get("bt", {}))
    bits = ctx.cfg.get("bits", [4, 3, 2])
    c.setdefault("bits", [3] if 3 in bits else [min(bits)])
    c.setdefault("variants", [{"name": "calibinfl_bt", "lambda": c["lambda"]}])
    return c


def _bt_train_unit(ctx, v, b, c):
    """REPO-BT 한 설정을 학습해 models_dir/<key> 에 저장. Block-AP 는 블록마다, E2E-QP 는 일정 step 마다 재개."""
    import gc

    import torch
    from transformers import AutoTokenizer

    from .. import bt

    key = f"{v['name']}_w{b}g{_group(ctx, b)}"
    out = ctx.paths.models / key
    if (out / "QUANT_DONE").exists():
        return key, None
    cfg = {**c, **v}
    tok = AutoTokenizer.from_pretrained(ctx.cfg["model"])
    bt.commit_ids(tok)  # 토큰 구성이 맞지 않으면 학습 전에 실패
    windows = torch.load(ctx.paths.results / "calib_traces" / "windows.pt").long()
    weights = None
    if cfg["alpha"]:
        ent = _entropy(ctx, windows)
        weights = 1 + cfg["alpha"] * ent / ent.mean()
    ck = ctx.paths.work / "ckpt" / key
    t0 = time.time()
    model = _load_fp(ctx)
    codes = bt.block_ap(model, windows, weights, b, _group(ctx, b), cfg, ck / "block_ap",
                        progress=lambda j, n, dt: ctx.progress(j, n, f"{key} · Block-AP 블록 {j}/{n} ({dt / 60:.1f}분)"),
                        log=ctx.log)
    teacher = _load_fp(ctx)
    model = bt.e2e_qp(model, teacher, codes, windows, weights, tok, cfg, ck / "e2e.pt",
                      progress=lambda j, n, loss, dt: ctx.progress(j, n, f"{key} · E2E-QP {j}/{n} 손실 {loss:.4f}"),
                      log=ctx.log)
    del teacher
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    tok.save_pretrained(tmp)
    (tmp / "QUANT_DONE").write_text(json.dumps({"key": key, "bits": b, **v}))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)  # 체크포인트는 평가까지 끝난 뒤 지운다: 런타임이 바뀌어 모델이 사라져도 재학습 없이 복원
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return key, time.time() - t0


def calibinfl_bt(ctx):
    """REPO-BT 학습 → 평가 → 같은 비트의 GPTQ·REPO-PTQ 와 비교하는 표·그림."""
    _restore_results(ctx)
    c = _bt_cfg(ctx)
    ev = _ev(ctx)
    benches = ev["benchmarks"]
    store = ctx.units()
    done = store.done()
    units = [(v, b) for v in c["variants"] for b in c["bits"]]
    for v, b in units:
        key = f"{v['name']}_w{b}g{_group(ctx, b)}"
        if key in done:
            continue
        ctx.step(f"{key} 학습 (Block-AP → E2E-QP, 별도 프로세스)")
        key, secs = _run_in_child(ctx, "bt_train", v, b)
        store.add(key, bits=b, group=_group(ctx, b), seconds=secs, **v)
        _backup_results(ctx)
    keys = [r["key"] for r in store.records()]
    per = _n_problems(ctx)
    for i, key in enumerate(keys):
        complete = all(len(UnitStore(ctx.results / key / f"{bn}.jsonl").done())
                       >= _problems(ctx, bn, ev["limit"].get(bn))[1] for bn in benches)
        if complete:
            ctx.progress((i + 1) * per, per * len(keys), f"{key} 평가 완료됨")
            continue
        if not (ctx.paths.models / key / "QUANT_DONE").exists():
            v, b = next((v, b) for v, b in units if f"{v['name']}_w{b}g{_group(ctx, b)}" == key)
            ctx.step(f"{key} 모델이 없어 다시 학습 (별도 프로세스)")
            _run_in_child(ctx, "bt_train", v, b)
        _eval_model(ctx, ctx.paths.models / key, key, i * per, per * len(keys))
    for key in keys:
        shutil.rmtree(ctx.paths.work / "ckpt" / key, ignore_errors=True)
    # ---- 표·그림: BF16, 같은 비트의 GPTQ·REPO-PTQ(있으면), REPO-BT
    bf = {bn: _stats(ctx.paths.results / "bf16_eval" / "bf16" / f"{bn}.jsonl") for bn in benches}
    hb = _hardest(benches)
    qe = ctx.paths.results / "quant_eval"
    rows, curves = [], [("BF16", bf[hb])]
    rows.append(["BF16", "16"] + [bf[bn]["acc"] for bn in benches]
                + [statistics.mean(bf[bn]["acc"] for bn in benches), 0.0, 0.0])
    for b in c["bits"]:
        cand = [(name, qe / f"{name}_w{b}g{_group(ctx, b)}") for name in ("gptq", "calibinfl_ptq")]
        cand += [(r["name"], ctx.results / r["key"]) for r in store.records() if r["bits"] == b]
        for name, d in cand:
            ss = {bn: _stats(d / f"{bn}.jsonl") for bn in benches}
            if None in ss.values():
                continue
            label = name.upper().replace("_", "-")
            rows.append([label, str(b)] + [ss[bn]["acc"] for bn in benches]
                        + [statistics.mean(ss[bn]["acc"] for bn in benches), 100 * (ss[hb]["mean"] / bf[hb]["mean"] - 1),
                           _ctir_all(ss, bf)])
            if b == min(c["bits"]):
                curves.append((f"{label} W{b}", ss[hb]))
    ctx.table(["Method", "Bits"] + benches + ["Avg.", f"CTIR {hb} (%)", "CTIR all (%)"], rows, "results",
              "REPO-BT against PTQ at the same bit-width: accuracy (pass@1, \\%) and chain-of-thought inflation "
              f"over BF16, on {hb} and pooled over all samples. All methods use the same calibration windows.")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for name, s in curves:
        ax.plot(s["toks"], [(j + 1) / len(s["toks"]) for j in range(len(s["toks"]))], label=name)
    ax.set_xlabel(f"Generated tokens ({hb})")
    ax.set_ylabel("CDF")
    ax.legend()
    ctx.figure(fig, "length_cdf", f"Output-length CDF on {hb}: BF16, PTQ and REPO-BT at W{min(c['bits'])}.",
               width=r"0.6\linewidth")
    plt.close("all")
    ctx.metrics(calibinfl_bt={k: {bn: {kk: vv for kk, vv in (_stats(ctx.results / k / f"{bn}.jsonl") or {}).items()
                                  if kk != "toks"} for bn in benches} for k in keys})
    return {"keys": keys}


def quant_eval(ctx):
    _restore_results(ctx)
    ev = _ev(ctx)
    benches = ev["benchmarks"]
    keys = [r["key"] for r in UnitStore(ctx.paths.results / "ptq" / "units.jsonl").records()]
    per = _n_problems(ctx)
    total = per * len(keys)
    meth = {_key(ctx, m, b): (m, b) for m, b in _units(ctx)}
    for i, key in enumerate(keys):
        if all(len(UnitStore(ctx.results / key / f"{b}.jsonl").done()) >= _problems(ctx, b, ev["limit"].get(b))[1]
               for b in benches):
            ctx.progress((i + 1) * per, total, f"{key} 평가 완료됨")
            continue
        if key in meth and not (ctx.paths.models / key / "QUANT_DONE").exists():
            ctx.step(f"{key} 양자화 모델이 없어 다시 만듦")
            _quantize_unit(ctx, *meth[key])
        _eval_model(ctx, ctx.paths.models / key, key, i * per, total)
        if not ctx.cfg.get("keep_models", True):
            shutil.rmtree(ctx.paths.models / key, ignore_errors=True)
    # ---- 표·그림
    bf = {b: _stats(ctx.paths.results / "bf16_eval" / "bf16" / f"{b}.jsonl") for b in benches}
    st = {k: {b: _stats(ctx.results / k / f"{b}.jsonl") for b in benches} for k in keys}
    label = lambda k: f"{meth[k][0]['name'].upper().replace('_', '-')} W{meth[k][1]}" if k in meth else k
    rows = [["BF16"] + [bf[b]["acc"] for b in benches] + [statistics.mean(bf[b]["acc"] for b in benches)]]
    rows += [[label(k)] + [st[k][b]["acc"] for b in benches] + [statistics.mean(st[k][b]["acc"] for b in benches)]
             for k in keys]
    ctx.table(["Method"] + benches + ["Avg."], rows, "accuracy",
              "Accuracy (pass@1, \\%) of weight-only quantized models. All methods share the same "
              "self-generated reasoning calibration data.")
    hb = _hardest(benches)
    ctir = {k: 100 * (st[k][hb]["mean"] / bf[hb]["mean"] - 1) for k in keys}
    rows = [["BF16", bf[hb]["mean"], bf[hb]["median"], bf[hb]["p90"], bf[hb]["trunc"], 0.0, 0.0, bf[hb]["mean_correct"]]]
    rows += [[label(k), st[k][hb]["mean"], st[k][hb]["median"], st[k][hb]["p90"], st[k][hb]["trunc"], ctir[k],
              _ctir_all(st[k], bf), st[k][hb]["mean_correct"]] for k in keys]
    ctx.table(["Method", "Mean tok.", "Median", "P90", "Trunc. (%)", f"CTIR {hb} (%)", "CTIR all (%)",
               "Mean tok. (correct)"], rows, "length",
              f"Output length on {hb}. CTIR is the relative increase of mean CoT length over BF16; "
              "CTIR all pools every sample of every benchmark.", block="length")
    plt = _plt()
    by_method = {}
    for k in keys:
        if k in meth:
            by_method.setdefault(meth[k][0]["name"], []).append((meth[k][1], statistics.mean(st[k][b]["acc"] for b in benches)))
    if len({p[0] for pts in by_method.values() for p in pts}) > 1:  # 비트가 하나뿐이면 곡선이 아니라 점 하나
        fig, ax = plt.subplots(figsize=(4.5, 3))
        for name, pts in by_method.items():
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=name.upper().replace("_", "-"))
        ax.axhline(statistics.mean(bf[b]["acc"] for b in benches), ls="--", color="gray", label="BF16")
        ax.set_xlabel("Weight bits")
        ax.set_ylabel("Avg. accuracy (%)")
        ax.invert_xaxis()
        ax.legend()
        ctx.figure(fig, "acc_vs_bits", "Average accuracy versus weight bit-width.", width=r"0.6\linewidth")
    low = min(meth[k][1] for k in keys if k in meth) if any(k in meth for k in keys) else None
    show = 3 if any(k in meth and meth[k][1] == 3 for k in keys) else low
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for name, s in [("BF16", bf[hb])] + [(label(k), st[k][hb]) for k in keys if k in meth and meth[k][1] == show]:
        ax.plot(s["toks"], [(i + 1) / len(s["toks"]) for i in range(len(s["toks"]))], label=name)
    ax.set_xlabel(f"Generated tokens ({hb})")
    ax.set_ylabel("CDF")
    ax.legend()
    ctx.figure(fig, "length_cdf", f"Output-length CDF on {hb} at W{show}. Mass at the right edge is truncation.",
               block="length", width=r"0.6\linewidth")
    plt.close("all")
    best = max(keys, key=lambda k: statistics.mean(st[k][b]["acc"] for b in benches))
    ctx.note(f"On {hb}, CTIR ranges from {min(ctir.values()):.0f}\\% to {max(ctir.values()):.0f}\\%; "
             f"the most accurate quantized setting is {label(best)}.", block="length")
    ctx.metrics(**{k: {b: {kk: vv for kk, vv in st[k][b].items() if kk != "toks"} for b in benches} for k in keys})
    return {"keys": len(keys)}


def efficiency(ctx):
    """packed 형식(GPTQModel)으로 비트별 속도를 재고, 평가 결과와 합쳐 해결한 문제당 비용(CPS)을 계산."""
    import torch

    # 속도는 형식(비트·그룹)에만 달려서, vLLM 커널이 있는 비트만 따로 지정할 수 있다. [] 이면 BF16 만 잰다
    bits = ctx.cfg.get("efficiency_bits", ctx.cfg.get("bits", [4, 3, 2]))
    if bits:
        try:
            from gptqmodel import GPTQModel, QuantizeConfig
        except ImportError:
            raise StageNotReady("gptqmodel 미설치 (pip install gptqmodel) → 설치 후 다시 실행하면 이어서 진행")
    store = ctx.units("speed")
    done = store.done()
    targets = [("bf16", None)] + [(f"w{b}g{_group(ctx, b)}", b) for b in bits]
    for i, (tag, b) in enumerate(targets):
        if tag in done:
            continue
        path = ctx.cfg["model"]
        if b is not None:
            path = ctx.paths.models / f"packed_{tag}"
            if not (path / "PACK_DONE").exists():
                ctx.step(f"{tag} packed 모델 만들기 (속도 측정용)")
                windows = torch.load(ctx.paths.results / "calib_traces" / "windows.pt")[:16, :512].tolist()
                model = GPTQModel.load(ctx.cfg["model"], QuantizeConfig(bits=b, group_size=_group(ctx, b)))
                model.quantize([{"input_ids": w, "attention_mask": [1] * len(w)} for w in windows])
                model.save(str(path))
                (path / "PACK_DONE").write_text("1")
                del model
                torch.cuda.empty_cache()
        ctx.step(f"{tag} 속도 측정")
        out = ctx.work / f"speed_{tag}.json"
        size = _weight_gib(path)
        try:
            _worker(ctx, "speed", path, out, max_tokens=ctx.cfg.get("speed_tokens", 512), max_model_len=4096)
        except RuntimeError as e:
            # 예: vLLM 은 3-bit GPTQ 를 지원하지 않음 ("Unsupported quantization config: bits=3")
            reason = next((l.strip() for l in str(e).splitlines() if "Unsupported" in l or "Error" in l), "vLLM 실패")
            ctx.log(f"{tag}: vLLM 에서 측정 불가 → 미지원으로 기록하고 계속 ({reason[:160]})")
            store.add(tag, bits=b or 16, gib=size, unsupported=reason[:300])
            continue
        store.add(tag, bits=b or 16, gib=size, **json.loads(out.read_text()))
        ctx.progress(i + 1, len(targets), f"{tag} 측정 완료")
    speed = {r["bits"]: r for r in store.records() if "tok_s_b1" in r}
    ctx.table(["Format", "Weights (GiB)", "tok/s (batch 1)", "tok/s (batch 32)"],
              [[r["key"], r["gib"], r.get("tok_s_b1", "n/a"), r.get("tok_s_b32", "n/a")] for r in store.records()],
              "speed", "Decoding speed on the experiment GPU (vLLM, 512 generated tokens). n/a: vLLM has no kernel "
                       "for this GPTQ configuration.")
    # CPS: 정답 하나에 드는 토큰·시간·메모리×시간 (batch-1 지연 관점, KV 메모리는 제외한 근사)
    ev = _ev(ctx)
    qe = ctx.paths.results / "quant_eval"
    rows, pts = [], []
    tags = [("BF16", ctx.paths.results / "bf16_eval" / "bf16", 16)]
    tags += [(r["key"], qe / r["key"], r["bits"]) for r in UnitStore(ctx.paths.results / "ptq" / "units.jsonl").records()]
    bt_dir = ctx.paths.results / "calibinfl_bt"
    tags += [(r["key"], bt_dir / r["key"], r["bits"]) for r in UnitStore(bt_dir / "units.jsonl").records()]
    for name, d, b in tags:
        ss = [_stats(d / f"{bn}.jsonl") for bn in ev["benchmarks"]]
        if None in ss:
            continue
        tok, cor, n = sum(s["total_tok"] for s in ss), sum(s["n_correct"] for s in ss), sum(s["n"] for s in ss)
        tps = tok / cor if cor else None
        sp = speed.get(b)  # 속도를 못 잰 비트(vLLM 미지원)는 토큰 수만 보고
        sec = tps / sp["tok_s_b1"] if tps and sp else None
        rows.append([name, 100 * cor / n, tps, sec, sec * sp["gib"] if sec and sp.get("gib") else None])
        pts.append((name, 100 * cor / n, tps))
    ctx.table(["Method", "Acc. (%)", "Tokens / solved", "Seconds / solved", "GiB·s / solved"], rows, "cps",
              "Cost per solved problem, pooled over all benchmarks (batch-1 latency; weight memory only). "
              "--: speed not measured for this format because vLLM has no kernel for it.", block="pareto")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for name, acc, tps in pts:  # 속도와 무관하게 모든 방법에 정의되는 토큰 수를 축으로 쓴다
        if tps:
            ax.scatter(tps, acc, s=18)
            ax.annotate(name, (tps, acc), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("Tokens per solved problem")
    ax.set_ylabel("Accuracy (%)")
    ctx.figure(fig, "pareto", "Accuracy versus tokens per solved problem. Lower-right is worse; "
                              "quantization that inflates CoT length moves points to the right.",
               block="pareto", width=r"0.7\linewidth")
    plt.close("all")
    return {"targets": len(targets)}


def specs(cfg):
    return [
        StageSpec("env", "환경 점검", env, 2),
        StageSpec("bf16_eval", "BF16 기준 평가", bf16_eval, 180, ["env"]),
        StageSpec("calib_traces", "calibration 트레이스 생성", calib_traces, 60, ["env"]),
        StageSpec("ptq", "PTQ: RTN·GPTQ·REPO-PTQ", ptq, 90, ["calib_traces"]),
        StageSpec("quant_eval", "양자화 모델 평가", quant_eval, 1200, ["ptq", "bf16_eval"]),
        # 평가 결과(같은 비트의 GPTQ·REPO-PTQ)와 비교하므로 quant_eval 뒤에 둔다
        StageSpec("calibinfl_bt", "REPO-BT 블록 튜닝", calibinfl_bt, 360, ["calib_traces", "bf16_eval"]),
        StageSpec("calibinfl_e2e", "REPO-E2E W2 자기증류", not_ready(
            "구현 대기: calibinfl/stages/experiments.py 의 calibinfl_e2e 를 채우면 다음 실행 때 자동 진행"), 600, ["calib_traces"]),
        StageSpec("efficiency", "효율·CPS", efficiency, 60, ["quant_eval", "calibinfl_bt"]),
    ]


def _child_main(job_path):
    """python -m calibinfl.stages.experiments <job.json> : _run_in_child 가 띄우는 하위 프로세스 진입점."""
    from ..runtime import atomic_write_json

    job_path = Path(job_path)
    job = json.loads(job_path.read_text(encoding="utf-8"))
    ctx = _ChildCtx(job)
    if job["func"] == "bt_train":
        v, b = job["args"]
        result = list(_bt_train_unit(ctx, v, b, _bt_cfg(ctx)))
    elif job["func"].startswith("cl_"):
        from . import cl

        result = cl.child(ctx, job["func"], job["args"])
    elif job["func"].startswith("v2_"):
        from . import v2

        result = v2.child(ctx, job["func"], job["args"])
    elif job["func"].startswith("kvq_"):
        from . import kvq

        result = kvq.child(ctx, job["func"], job["args"])
    elif job["func"].startswith("fork_"):
        from . import fork

        result = fork.child(ctx, job["func"], job["args"])
    elif job["func"].startswith("study_"):
        from . import study

        result = study.child(ctx, job["func"], job["args"])
    else:
        raise ValueError(f"알 수 없는 작업: {job['func']}")
    atomic_write_json(job_path.with_name("child_result.json"), result)


if __name__ == "__main__":
    _child_main(sys.argv[1])