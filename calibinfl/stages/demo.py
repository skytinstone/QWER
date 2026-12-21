"""GPU 없이 파이프라인(모니터링·재개·논문 조각·git)을 시험하는 가짜 실험. 수치는 무작위다.

REPO_DEMO_CRASH="ptq:4" 를 주면 ptq 단계의 4번째 단위에서 프로세스를 강제 종료해 재개를 시험한다 (한 번만).
"""
import math
import os
import random
import time

from ..runtime import StageNotReady, StageSpec

BITS = [4, 3, 2]
METHODS = ["rtn", "gptq", "calibinfl_ptq"]


def _sleep(ctx):
    time.sleep(float(ctx.cfg.get("demo_unit_seconds", 0.3)))


def _maybe_crash(ctx, i):
    spec = os.environ.get("REPO_DEMO_CRASH", "")
    marker = ctx.work / "crashed_once"
    if spec == f"{ctx.name}:{i}" and not marker.exists():
        marker.write_text("1")
        ctx.log(f"[demo] {i}번째 단위에서 강제 종료 (재개 시험)")
        os._exit(9)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def env(ctx):
    ctx.step("하드웨어 확인 (가짜)")
    _sleep(ctx)
    ctx.table(["Item", "Value"], [["GPU", "A100 80GB (demo)"], ["CPU RAM", "512 GiB"]],
              "hardware", "Hardware used for all experiments (demo).")
    return {"gpu": "demo"}


def _eval_units(ctx, name, keys, acc_fn, len_fn):
    store = ctx.units(name)
    done = store.done()
    for i, k in enumerate(keys, 1):
        if k in done:
            continue
        _maybe_crash(ctx, i)
        _sleep(ctx)
        store.add(k, ok=random.random() < acc_fn(k), ntok=int(len_fn(k)))
        ctx.progress(i, len(keys), f"{name}: {k}")
    return store.records()


def bf16_eval(ctx):
    random.seed(0)
    probs = [f"p{i:03d}" for i in range(30)]
    recs = _eval_units(ctx, "bf16", probs, lambda k: 0.7, lambda k: random.lognormvariate(8.5, 0.4))
    acc = sum(r["ok"] for r in recs) / len(recs) * 100
    ctx.table(["Model", "Accuracy (%)", "Mean tokens"], [["BF16", acc, sum(r["ntok"] for r in recs) / len(recs)]],
              "bf16", "BF16 reference (demo).")
    ctx.metrics(bf16_acc=acc)
    return {"acc": acc}


def calib_traces(ctx):
    plt = _plt()
    random.seed(1)
    recs = _eval_units(ctx, "traces", [f"t{i:03d}" for i in range(20)], lambda k: 0.7,
                       lambda k: random.lognormvariate(8.8, 0.5))
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist([r["ntok"] for r in recs], bins=15, color="#3b82f6")
    ax.set_xlabel("Trace length (tokens)")
    ax.set_ylabel("Count")
    ctx.figure(fig, "trace_len", "Length of self-generated calibration traces (demo).", width=r"0.6\linewidth")
    return {"n": len(recs)}


def ptq(ctx):
    units = [f"{m}_w{b}" for m in METHODS for b in BITS]
    store = ctx.units()
    done = store.done()
    for i, k in enumerate(units, 1):
        if k in done:
            continue
        _maybe_crash(ctx, i)
        for layer in range(1, 5):
            ctx.progress(i - 1 + layer / 4, len(units), f"{k} · layer {layer}/4")
            _sleep(ctx)
        store.add(k, seconds=round(random.uniform(60, 600), 1))
    rows = [[r["key"], r["seconds"]] for r in store.records()]
    ctx.table(["Setting", "Quantization time (s)"], rows, "time", "Quantization cost (demo).")
    return {"units": len(rows)}


def not_ready(reason):
    def fn(ctx):
        raise StageNotReady(reason)
    return fn


def quant_eval(ctx):
    plt = _plt()
    random.seed(2)
    keys = [f"{m}_w{b}/p{i:02d}" for m in METHODS for b in BITS for i in range(8)]
    base = {"rtn": 0.0, "gptq": 0.08, "calibinfl_ptq": 0.14}
    acc = lambda k: max(0.05, 0.72 - (4 - int(k.split("_w")[1][0])) * 0.22 + base[k.split("_w")[0]])
    length = lambda k: random.lognormvariate(8.5 + (4 - int(k.split("_w")[1][0])) * 0.35, 0.4)
    recs = _eval_units(ctx, "evals", keys, acc, length)
    by = {}
    for r in recs:
        m, rest = r["key"].split("_w")
        by.setdefault((m, int(rest[0])), []).append(r)
    rows = [[f"{m} W{b}", sum(x["ok"] for x in v) / len(v) * 100, sum(x["ntok"] for x in v) / len(v)]
            for (m, b), v in sorted(by.items())]
    ctx.table(["Method", "Accuracy (%)", "Mean tokens"], rows, "main", "Main results (demo).")
    fig, ax = plt.subplots(figsize=(5, 3))
    for m in METHODS:
        ax.plot(BITS, [sum(x["ok"] for x in by[(m, b)]) / len(by[(m, b)]) * 100 for b in BITS], marker="o", label=m)
    ax.set_xlabel("Weight bits")
    ax.set_ylabel("Accuracy (%)")
    ax.legend()
    ctx.figure(fig, "acc_vs_bits", "Accuracy versus weight bit-width (demo).", width=r"0.6\linewidth")
    fig, ax = plt.subplots(figsize=(5, 3))
    for m in METHODS:
        xs = sorted(x["ntok"] for x in by[(m, 3)])
        ax.plot(xs, [(i + 1) / len(xs) for i in range(len(xs))], label=f"{m} W3")
    ax.set_xlabel("Generated tokens")
    ax.set_ylabel("CDF")
    ax.legend()
    ctx.figure(fig, "len_cdf", "Output-length distribution at W3 (demo).", block="length", width=r"0.6\linewidth")
    ctx.note("Demo note: REPO-PTQ keeps the length distribution closer to BF16.", block="length")
    return {"n": len(recs)}


def efficiency(ctx):
    plt = _plt()
    ctx.step("속도 측정 (가짜)")
    for i in range(1, 6):
        _sleep(ctx)
        ctx.progress(i, 5, f"측정 {i}/5")
    fig, ax = plt.subplots(figsize=(5, 3))
    for m, c in zip(METHODS, ["#9ca3af", "#3b82f6", "#ef4444"]):
        ax.scatter([random.uniform(20, 60) for _ in BITS], [random.uniform(30, 70) for _ in BITS], label=m, color=c)
    ax.set_xlabel("Seconds per solved problem")
    ax.set_ylabel("Accuracy (%)")
    ax.legend()
    ctx.figure(fig, "pareto", "Accuracy versus cost per solved problem (demo).", block="pareto", width=r"0.6\linewidth")
    ctx.table(["Bits", "tok/s (batch 1)"], [[b, 100 * math.sqrt(16 / b)] for b in [16] + BITS],
              "speed", "Decoding speed (demo).")
    return {}


def specs(cfg):
    return [
        StageSpec("env", "환경 점검", env, 0.1),
        StageSpec("bf16_eval", "BF16 기준 평가", bf16_eval, 0.2, ["env"]),
        StageSpec("calib_traces", "calibration 트레이스 생성", calib_traces, 0.2, ["env"]),
        StageSpec("ptq", "PTQ: RTN·GPTQ·REPO-PTQ", ptq, 0.3, ["calib_traces"]),
        StageSpec("calibinfl_bt", "REPO-BT 블록 튜닝", not_ready("demo: 구현 대기"), 1, ["calib_traces"]),
        StageSpec("calibinfl_e2e", "REPO-E2E 자기증류", not_ready("demo: 구현 대기"), 1, ["calib_traces"]),
        StageSpec("quant_eval", "양자화 모델 평가", quant_eval, 0.5, ["ptq", "bf16_eval"]),
        StageSpec("efficiency", "효율·CPS", efficiency, 0.1, ["quant_eval"]),
    ]
