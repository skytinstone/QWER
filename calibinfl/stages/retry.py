"""KL-weighted GPTQ (W3-cl) 재시도 1회: 가중치 쏠림을 줄인 변형 3개를 개발용 문제로 고르고, 시험용 문제로 한 번만 판정한다.

통과 기준(변형 결과를 보기 전에 고정): 시험용 BF16·GPTQ 궤적 모두에서 holdout KL 감소 5% 이상이고 95% 구간 하한이 0 초과.
첫 실행의 관문은 BKL 기준이었고, AIME25 진단에서 길이보다 정확도 손상이 크게 나타나 주 지표를 KL 로 바꿨다.
"""
import json
import random

import torch
from transformers import AutoTokenizer

from ..runtime import StageNotReady, StageSpec, UnitStore
from . import cl, experiments as X

DEFAULTS = {"source_run": "qwen3-4b_cl", "n_train": 256, "n_dev": 32, "n_test": 32, "n_windows": 32, "seq_len": 2048,
            "seed": 1, "min_gain_pct": 5.0,
            "variants": [{"name": "cap", "alpha": 1.0, "beta": 1.0, "cap": 0.99},
                         {"name": "kl", "alpha": 1.0, "beta": 0.0},
                         {"name": "uniform", "alpha": 0.0, "beta": 0.0}]}


def _c(ctx):
    return {**DEFAULTS, **ctx.cfg.get("retry", {})}


def _src(ctx):
    return ctx.paths.repo / "results" / _c(ctx)["source_run"]


def _quant(ctx):
    """GPTQ 와 변형 모델을 준비한다. 런타임이 바뀌어도 저장된 창·가중치로 다시 만든다."""
    src = _src(ctx)
    cl._quant(ctx, "gptq", src / "fp_traces" / "fp_train.pt")
    d = torch.load(src / "divergence" / "div_train.pt")
    for v in _c(ctx)["variants"]:
        path = None
        if v["alpha"] or v["beta"]:
            w = cl._weights(d, v)
            if v.get("cap"):
                w = w.clamp(max=torch.quantile(w.flatten()[::16], v["cap"]).item())
            path = ctx.paths.results / "ptq" / f"weights_{v['name']}.pt"
            torch.save(w.float(), path)
        cl._quant(ctx, v["name"], src / "divergence" / "windows_mixed.pt", path)


def ptq(ctx):
    X._restore_results(ctx)
    _quant(ctx)
    return {"variants": [v["name"] for v in _c(ctx)["variants"]]}


def _windows(ctx):
    """calibration 에 쓰지 않은 문제를 개발용과 시험용으로 나눠 BF16·GPTQ 궤적의 창을 만든다."""
    c, base = _c(ctx), ctx.paths.work.parent / _c(ctx)["source_run"]
    tok = AutoTokenizer.from_pretrained(ctx.cfg["model"])
    ids = [json.loads(l)["id"] for l in open(base / "problems" / f"openr1_math_{c['n_train'] + c['n_dev'] + c['n_test']}.jsonl",
                                             encoding="utf-8")]
    a, b = c["n_train"], c["n_train"] + c["n_dev"]
    groups, out = {"dev": ids[a:b], "test": ids[b:b + c["n_test"]]}, {}
    for src in ("fp", "q"):
        recs = {r["key"]: r for r in UnitStore(base / "cl" / f"{src}.jsonl").records()}
        for split, keys in groups.items():
            stream = []
            for k in keys:
                stream += tok(recs[k]["prompt"] + recs[k]["responses"][0], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
            L, rng = c["seq_len"], random.Random(f"{c['seed']}-{src}-{split}")
            win = torch.tensor([stream[s:s + L] for s in sorted(rng.randrange(0, len(stream) - L) for _ in range(c["n_windows"]))],
                               dtype=torch.int32)
            path = ctx.results / f"{split}_{src}.pt"
            torch.save(win, path)
            out[split, src] = path
    return out


def gate(ctx):
    X._restore_results(ctx)
    _quant(ctx)
    c, windows = _c(ctx), _windows(ctx)
    names = ["gptq"] + [v["name"] for v in c["variants"]]
    div = {}
    for name in names:
        for (split, src), path in windows.items():
            out = ctx.results / f"{name}_{split}_{src}.pt"
            if not out.exists():
                ctx.step(f"{name} · {split} · {src} 측정 (별도 프로세스)")
                X._run_in_child(ctx, "cl_div", cl._key(ctx, name), str(path), str(out))
            div[name, split, src] = torch.load(out)
    report = {v: {split: {src: {m: cl._gain(div["gptq", split, src][m], div[v, split, src][m]) for m in ("kl", "bkl")}
                          for src in ("fp", "q")} for split in ("dev", "test")} for v in names[1:]}
    selected = max(names[1:], key=lambda v: sum(report[v]["dev"][s]["kl"]["gain_pct"] for s in ("fp", "q")))
    test = report[selected]["test"]
    passed = all(test[s]["kl"]["gain_pct"] >= c["min_gain_pct"] and test[s]["kl"]["lo"] > 0 for s in ("fp", "q"))
    ctx.table(["Variant", "Split", "Traces", "KL reduction (%)", "KL CI low", "BKL reduction (%)"],
              [[v, sp, s, r["kl"]["gain_pct"], f"{r['kl']['lo']:.2e}", r["bkl"]["gain_pct"]]
               for v, a in report.items() for sp, b in a.items() for s, r in b.items()],
              "retry", "Retry against GPTQ. The variant is selected on dev; pass/fail is decided on test.", fmt="{:.2f}")
    ctx.metrics(report=report, selected=selected, passed=passed, threshold=c["min_gain_pct"])
    if not passed:
        raise StageNotReady(f"재시도 미통과: 선택 {selected}, 시험 결과 {test}")
    return {"selected": selected, "passed": True}


def specs(cfg):
    return [StageSpec("env", "환경 점검", X.env, 2),
            StageSpec("ptq", "GPTQ·변형 3개 양자화", ptq, 45, ["env"]),
            StageSpec("gate", "개발용 선택·시험용 판정", gate, 20, ["ptq"])]
