"""v2: 측정한 KL 가중치로 짧게 재학습(REPO-BT)해 AIME25 정확도가 회복되는지 확인한다.

단계: 환경 → BT(KL 가중) 학습·평가 → BT(균일 가중) 학습·평가 → KL-weighted GPTQ (W3-cl)(KL) PTQ 평가 → 비교표.
모든 학습은 같은 혼합 궤적 창(재시도와 동일)을 쓰고, 가중치만 다르다. 기준선 BF16·GPTQ 는 진단 실행 결과를 재사용한다.
사전 규칙: BT(KL) 의 AIME25 정확도가 GPTQ 보다 min_gain_pt 이상 높지 않으면 균일 대조군은 돌리지 않는다(단위 절약).
"""
import json
import shutil
import time

from ..runtime import StageNotReady, StageSpec, UnitStore
from . import cl, experiments as X

DEFAULTS = {"source_cl": "qwen3-4b_cl", "source_retry": "qwen3-4b_retry", "source_diag": "qwen3-4b_diag",
            "min_gain_pt": 5.0}
BT_DEFAULTS = {"lambda": 0.0, "epochs_block": 2, "lr_w": 2e-5, "lr_s": 1e-4, "mb": 2, "epochs_e2e": 2, "lr_e2e": 2e-5,
               "ckpt_every": 50, "grad_checkpointing": True}


def _c(ctx):
    return {**DEFAULTS, **ctx.cfg.get("v2", {})}


def _res(ctx, run):
    return ctx.paths.repo / "results" / run


def _windows(ctx):
    return _res(ctx, _c(ctx)["source_cl"]) / "divergence" / "windows_mixed.pt"


def _kl_weights(ctx):
    return _res(ctx, _c(ctx)["source_retry"]) / "ptq" / "weights_kl.pt"


def _bt_key(ctx, name):
    return cl._key(ctx, f"bt_{name}")


def train(ctx, name, weights):
    """하위 프로세스에서 호출: Block-AP → E2E-QP 로 학습해 models_dir 에 저장."""
    import gc

    import torch
    from transformers import AutoTokenizer

    from .. import bt

    key = _bt_key(ctx, name)
    out = ctx.paths.models / key
    if (out / "QUANT_DONE").exists():
        return key
    cfg = {**BT_DEFAULTS, **ctx.cfg.get("bt", {})}
    bits = cl._cl(ctx)["bits"]
    tok = AutoTokenizer.from_pretrained(ctx.cfg["model"])
    windows = torch.load(_windows(ctx)).long()
    w = torch.load(weights).float() if weights else None
    ck = ctx.paths.work / "ckpt" / key
    model = X._load_fp(ctx)
    codes = bt.block_ap(model, windows, w, bits, X._group(ctx, bits), cfg, ck / "block_ap",
                        progress=lambda j, n, dt: ctx.progress(j, n, f"{key} · Block-AP 블록 {j}/{n} ({dt / 60:.1f}분)"),
                        log=ctx.log)
    teacher = X._load_fp(ctx)
    model = bt.e2e_qp(model, teacher, codes, windows, w, tok, cfg, ck / "e2e.pt",
                      progress=lambda j, n, loss, dt: ctx.progress(j, n, f"{key} · E2E-QP {j}/{n} 손실 {loss:.4f}"),
                      log=ctx.log)
    del teacher
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    tok.save_pretrained(tmp)
    (tmp / "QUANT_DONE").write_text(json.dumps({"key": key, "weights": str(weights)}))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    shutil.rmtree(ck, ignore_errors=True)  # Drive 용량을 위해 저장 직후 삭제(런타임이 바뀌면 다시 학습)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return key


def child(ctx, func, args):
    if func == "v2_train":
        return [train(ctx, *args)]
    raise ValueError(func)


def _complete(ctx, tag):
    ev = X._ev(ctx)
    return all(len(UnitStore(ctx.results / tag / f"{b}.jsonl").done()) >= X._problems(ctx, b, ev["limit"].get(b))[1]
               for b in ev["benchmarks"])


def _evaluate(ctx, tag, model):
    per = X._n_problems(ctx)
    X._eval_model(ctx, model, tag, 0, per)


def _acc(path):
    s = X._stats(path)
    return s["acc"] if s else None


def _run_bt(ctx, name, weights):
    X._restore_results(ctx)
    tag = f"bt_{name}"
    if not _complete(ctx, tag):
        key = _bt_key(ctx, name)
        if not (ctx.paths.models / key / "QUANT_DONE").exists():
            ctx.step(f"{key} 학습 (별도 프로세스)")
            t0 = time.time()
            X._run_in_child(ctx, "v2_train", name, str(weights) if weights else None)
            ctx.metrics(**{f"{tag}_train_minutes": (time.time() - t0) / 60})
        _evaluate(ctx, tag, ctx.paths.models / key)
    return {b: _acc(ctx.results / tag / f"{b}.jsonl") for b in X._ev(ctx)["benchmarks"]}


def bt_kl(ctx):
    return _run_bt(ctx, "kl", _kl_weights(ctx))


def bt_uniform(ctx):
    c = _c(ctx)
    base = _res(ctx, c["source_diag"]) / "evaluate" / "gptq"
    kl = ctx.paths.results / "bt_kl" / "bt_kl"
    gains = {b: _acc(kl / f"{b}.jsonl") - _acc(base / f"{b}.jsonl") for b in X._ev(ctx)["benchmarks"]}
    if not c.get("force_uniform") and min(gains.values()) < c["min_gain_pt"]:
        raise StageNotReady(f"BT(KL) 의 GPTQ 대비 정확도 개선 {gains} 이 {c['min_gain_pt']}pt 미만 → 균일 대조군 생략")
    return _run_bt(ctx, "uniform", None)


def cl_kl(ctx):
    """재시도에서 선택된 KL-weighted GPTQ (W3-cl)(KL) PTQ 모델의 AIME25 평가."""
    X._restore_results(ctx)
    if not _complete(ctx, "cl_kl"):
        cl._quant(ctx, "kl", _windows(ctx), _kl_weights(ctx))
        _evaluate(ctx, "cl_kl", ctx.paths.models / cl._key(ctx, "kl"))
    return {b: _acc(ctx.results / "cl_kl" / f"{b}.jsonl") for b in X._ev(ctx)["benchmarks"]}


def report(ctx):
    c, ev = _c(ctx), X._ev(ctx)
    diag = _res(ctx, c["source_diag"]) / "evaluate"
    rows_src = [("BF16", diag / "bf16"), ("GPTQ W3", diag / "gptq"), ("KL-weighted GPTQ (W3-cl) (KL) W3", ctx.paths.results / "cl_kl" / "cl_kl"),
                ("BT uniform W3", ctx.paths.results / "bt_uniform" / "bt_uniform"),
                ("REPO-BT (KL) W3", ctx.paths.results / "bt_kl" / "bt_kl")]
    rows, report = [], {}
    for name, d in rows_src:
        for b in ev["benchmarks"]:
            s = X._stats(d / f"{b}.jsonl")
            if not s:
                continue
            rows.append([name, b, s["acc"], s["mean"], s["trunc"], s["total_tok"] / s["n_correct"] if s["n_correct"] else None])
            report[f"{name}/{b}"] = {k: v for k, v in s.items() if k != "toks"}
    ctx.table(["Method", "Benchmark", "Acc. (%)", "Mean tok.", "Trunc. (%)", "Tokens / solved"], rows, "results",
              "AIME 2025, 30 problems with four samples each. BF16 and GPTQ are reused from the diagnosis run.")
    cmp_rows, paired = [], {}
    for name, d in rows_src[2:]:
        for base_name, base in (("GPTQ W3", diag / "gptq"), ("BT uniform W3", ctx.paths.results / "bt_uniform" / "bt_uniform")):
            if d == base:
                continue
            for b in ev["benchmarks"]:
                a, z = d / f"{b}.jsonl", base / f"{b}.jsonl"
                if not (X._stats(a) and X._stats(z)):
                    continue
                acc, tok = cl._paired(a, z, "ok"), cl._paired(a, z, "ntok")
                paired[f"{name} vs {base_name}/{b}"] = {"acc": acc, "ntok": tok}
                cmp_rows.append([f"{name} vs {base_name}", b, 100 * acc[0], f"[{100 * acc[1]:.1f}, {100 * acc[2]:.1f}]",
                                 tok[0], f"[{tok[1]:.0f}, {tok[2]:.0f}]"])
    ctx.table(["Comparison", "Benchmark", "Acc. diff (pt)", "95% CI", "Tokens diff", "95% CI "], cmp_rows, "paired",
              "Paired bootstrap over problems.")
    ctx.metrics(results=report, paired=paired)
    return {"rows": len(rows)}


def specs(cfg):
    return [StageSpec("env", "환경 점검", X.env, 2),
            StageSpec("bt_kl", "REPO-BT(KL) 학습·평가", bt_kl, 150, ["env"]),
            StageSpec("bt_uniform", "BT(균일) 학습·평가", bt_uniform, 150, ["bt_kl"]),
            StageSpec("cl_kl", "KL-weighted GPTQ (W3-cl)(KL) 평가", cl_kl, 100, ["env"]),
            StageSpec("report", "비교표", report, 1, ["bt_kl"])]
