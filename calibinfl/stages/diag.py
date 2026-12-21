"""전제 진단: 같은 calibration 의 GPTQ W3 가 AIME25 에서 BF16 보다 길어지거나 틀리는가.

판정 기준(결과를 보기 전에 고정): 합산 CTIR 이 +5% 이상이거나 정확도가 5pt 이상 낮으면 "개선할 왜곡이 있음".
"""
from ..runtime import StageSpec, UnitStore
from . import cl, experiments as X

CTIR_MIN, ACC_DROP_MIN = 5.0, 5.0


def _gptq(ctx):
    """GPTQ 모델을 준비한다. 런타임이 바뀌면 models_dir 이 비므로 재개할 때도 이 함수를 거친다."""
    windows = ctx.paths.repo / "results" / ctx.cfg["windows_run"] / "fp_traces" / "fp_train.pt"
    if not windows.exists():
        raise RuntimeError(f"calibration 창이 없음: {windows}")
    return cl._quant(ctx, "gptq", windows)


def ptq(ctx):
    X._restore_results(ctx)
    return {"key": _gptq(ctx)}


def evaluate(ctx):
    X._restore_results(ctx)
    ev = X._ev(ctx)
    runs = [("bf16", ctx.cfg["model"]), ("gptq", ctx.paths.models / cl._key(ctx, "gptq"))]
    per, benches = X._n_problems(ctx), ev["benchmarks"]
    if any(len(UnitStore(ctx.results / "gptq" / f"{b}.jsonl").done()) < X._problems(ctx, b, ev["limit"].get(b))[1]
           for b in benches):
        _gptq(ctx)
    for i, (tag, model) in enumerate(runs):
        X._eval_model(ctx, model, tag, i * per, per * len(runs))
    st = {t: {b: X._stats(ctx.results / t / f"{b}.jsonl") for b in benches} for t, _ in runs}
    ctx.table(["Method", "Benchmark", "Acc. (%)", "Mean tok.", "P90 tok.", "Trunc. (%)", "Tokens / solved"],
              [[t, b, s["acc"], s["mean"], s["p90"], s["trunc"], s["total_tok"] / s["n_correct"] if s["n_correct"] else None]
               for t, _ in runs for b, s in st[t].items()], "results", "BF16 against GPTQ W3.")
    ctir = X._ctir_all(st["gptq"], st["bf16"])
    acc = {t: 100 * sum(s["n_correct"] for s in st[t].values()) / sum(s["n"] for s in st[t].values()) for t, _ in runs}
    drop = acc["bf16"] - acc["gptq"]
    paired = {b: {f: cl._paired(ctx.results / "gptq" / f"{b}.jsonl", ctx.results / "bf16" / f"{b}.jsonl", f)
                  for f in ("ok", "ntok")} for b in benches}
    premise = ctir >= CTIR_MIN or drop >= ACC_DROP_MIN
    ctx.metrics(ctir=ctir, acc=acc, acc_drop=drop, paired=paired, premise=premise, thresholds=[CTIR_MIN, ACC_DROP_MIN])
    ctx.log(f"진단: CTIR {ctir:.1f}%, 정확도 하락 {drop:.1f}pt → 개선할 왜곡 {'있음' if premise else '없음'}")
    return {"ctir": ctir, "acc_drop": drop, "premise": premise}


def specs(cfg):
    return [StageSpec("env", "환경 점검", X.env, 2),
            StageSpec("ptq", "GPTQ W3 재생성", ptq, 15, ["env"]),
            StageSpec("evaluate", "BF16 vs GPTQ AIME25", evaluate, 90, ["ptq"])]
