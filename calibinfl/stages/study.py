"""확장 연구(study): 모델 하나에 대해 양자화 설정 격자를 같은 프로토콜로 평가한다. 설계는 docs/study_plan.md.

단계: 환경 → calibration 창(추론 궤적, 일반 텍스트) → 셀마다 [양자화 → 선별 벤치마크 → 나머지 벤치마크] → 종합.
셀 하나가 단계 하나라서 모니터에서 셀별 진행이 보이고, 끝난 셀은 DONE 표시로 git 에서도 복원된다.

사전 규칙(결과를 보기 전에 고정, docs/study_plan.md 3절):
  붕괴 규칙  선별 벤치마크(기본 MATH-500) 정확도가 screen.min_acc 미만인 셀은 어려운 벤치마크를 돌리지 않고
             "붕괴"로 보고한다(단위 절약). 기준은 config 에 있고 실행 중에 바꾸지 않는다.
  대비 목록  config 의 contrasts 만 가설 검정으로 보고하고, Holm 으로 보정한다. 나머지 비교는 기술 통계다.

셀 설정 예: {"name": "gptq_w3", "method": "gptq", "bits": 3, "calib": "reasoning", "calib_seed": 0}
  method: bf16 | rtn | gptq | awq
  calib: reasoning | generic | 저장소 기준 .pt 경로 (창 텐서)
  weights: 저장소 기준 .pt 경로 (토큰 가중치, KL-weighted GPTQ (W3-cl))
  penalty: 망설임 토큰 logit bias 크기 (추론 시 개입, 같은 양자화 모델 재사용)
"""
import json
import random
import shutil
from pathlib import Path

from .. import analysis as A
from ..runtime import StageSpec, UnitStore, read_json
from . import experiments as X

CALIB_DEFAULTS = {"source": "openr1_math", "n_train": 256, "max_tokens": 16384, "n_windows": 128, "seq_len": 2048,
                  "reuse_windows": {}, "reuse_traces": None}
GENERIC_DEFAULTS = {"dataset": ["Salesforce/wikitext", "wikitext-2-raw-v1", "train"], "n_windows": 128,
                    "seq_len": 2048, "seed": 0}
SCREEN_DEFAULTS = {"benchmark": "math500", "min_acc": 20.0}


def _calib(ctx):
    return {**CALIB_DEFAULTS, **ctx.cfg.get("calib", {})}


def _screen(ctx):
    return {**SCREEN_DEFAULTS, **ctx.cfg.get("screen", {})}


def _cells(cfg):
    return cfg["cells"]


def _cell(ctx, name):
    return next(c for c in _cells(ctx.cfg) if c["name"] == name)


def _repo_path(ctx, p):
    p = Path(p)
    return p if p.is_absolute() else ctx.paths.repo / p


# ---------------------------------------------------------------- calibration 창

def _sample_windows(stream, n, length, seed, what):
    import torch

    if len(stream) <= length:
        raise RuntimeError(f"{what}: 토큰 {len(stream)}개로는 길이 {length} 창을 만들 수 없음")
    rng = random.Random(seed)
    starts = sorted(rng.randrange(0, len(stream) - length) for _ in range(n))
    return torch.tensor([stream[s:s + length] for s in starts], dtype=torch.int32)


def _traces(ctx, c):
    """BF16 추론 궤적 텍스트(work 쪽 jsonl). 재사용할 파일이 있으면 그것을, 없으면 새로 만든다."""
    if c["reuse_traces"]:
        p = ctx.paths.work.parent / c["reuse_traces"]
        if p.exists():
            ctx.log(f"추론 궤적 재사용: {p}")
            return p
        ctx.log(f"재사용할 궤적이 없음({p}) → 새로 생성")
    ppath, n = X._problems(ctx, c["source"], c["n_train"])
    out, text = ctx.results / "traces.jsonl", ctx.paths.work / "calib" / "fp.jsonl"
    ev = X._ev(ctx)
    if len(UnitStore(out).done()) < n or not text.exists():
        ctx.step("BF16 추론 궤적 생성 (calibration)")
        X._worker(ctx, "gen", ctx.cfg["model"], out, 0, n, "calibration 궤적", expect=n, problems=ppath, text_out=text,
                  n=1, max_tokens=c["max_tokens"], max_model_len=c["max_tokens"] + 2048, temperature=0.6, top_p=0.95,
                  chunk=ev["chunk"], tp=ev["tp"], gpu_util=ev["gpu_util"], stream=ev["stream"])
    return text


def calib(ctx):
    """추론 궤적 창(seed 별)과 일반 텍스트 창을 results/<run>/calib/ 에 만든다 (각 약 1MB, git 에 올라감)."""
    import torch
    from transformers import AutoTokenizer

    X._restore_results(ctx)
    c, g = _calib(ctx), {**GENERIC_DEFAULTS, **ctx.cfg.get("generic_calib", {})}
    needed = {(cell.get("calib", "reasoning"), cell.get("calib_seed", 0)) for cell in _cells(ctx.cfg)
              if cell.get("method", "bf16") in ("gptq", "awq") and cell.get("calib", "reasoning") in ("reasoning", "generic")}
    tok = AutoTokenizer.from_pretrained(ctx.cfg["model"])
    made = {}
    stream = None
    for kind, seed in sorted(needed):
        out = ctx.results / f"{kind}_s{seed}.pt"
        if out.exists():
            continue
        if kind == "reasoning":
            reuse = c["reuse_windows"].get(str(seed))
            if reuse and _repo_path(ctx, reuse).exists():
                shutil.copyfile(_repo_path(ctx, reuse), out)
                made[out.name] = f"copied from {reuse}"
                continue
            if stream is None:
                text = _traces(ctx, c)
                ids = [json.loads(l)["id"] for l in open(X._problems(ctx, c["source"], c["n_train"])[0], encoding="utf-8")]
                recs = {r["key"]: r for r in UnitStore(text).records()}
                missing = [k for k in ids if k not in recs]
                if missing:
                    raise RuntimeError(f"궤적에 없는 문제 {len(missing)}개: {missing[:3]}")
                stream = []
                for k in ids:
                    stream += tok(recs[k]["prompt"] + recs[k]["responses"][0], add_special_tokens=False)["input_ids"]
                    stream.append(tok.eos_token_id)
            w = _sample_windows(stream, c["n_windows"], c["seq_len"], seed, "추론 궤적")
        else:
            from datasets import load_dataset

            repo, conf, split = g["dataset"]
            texts = [t for t in load_dataset(repo, conf, split=split)["text"] if t.strip()]
            gstream = tok("\n\n".join(texts), add_special_tokens=False)["input_ids"]
            w = _sample_windows(gstream, g["n_windows"], g["seq_len"], seed, "일반 텍스트")
        torch.save(w, out)
        made[out.name] = list(w.shape)
    ctx.metrics(windows=made)
    return {"windows": sorted(p.name for p in ctx.results.glob("*.pt"))}


# ---------------------------------------------------------------- 셀

def _windows_path(ctx, cell):
    kind = cell.get("calib", "reasoning")
    if kind in ("reasoning", "generic"):
        return ctx.paths.results / "calib" / f"{kind}_s{cell.get('calib_seed', 0)}.pt"
    return _repo_path(ctx, kind)


def qkey(cfg, cell):
    """양자화 모델 이름. 같은 이름이면 같은 모델이라 셀끼리 공유한다(예: logit 패널티 셀)."""
    m = cell.get("method", "bf16")
    if m == "bf16":
        return None
    bits = cell["bits"]
    group = {int(k): v for k, v in cfg.get("group", {}).items()}.get(bits, X.DEFAULT_GROUP[bits])
    key = f"{m}_w{bits}g{group}"
    if m == "rtn":
        return key
    kind = cell.get("calib", "reasoning")
    key += f"_{kind}{cell.get('calib_seed', 0)}" if kind in ("reasoning", "generic") else f"_{Path(kind).stem}"
    if cell.get("weights"):
        key += f"_{Path(cell['weights']).stem}"
    return key


def _ensure_model(ctx, cell):
    key = qkey(ctx.cfg, cell)
    if key is None:
        return ctx.cfg["model"]
    if not (ctx.paths.models / key / "QUANT_DONE").exists():
        windows = None if cell["method"] == "rtn" else str(_windows_path(ctx, cell))
        if windows and not Path(windows).exists():
            raise RuntimeError(f"calibration 창이 없음: {windows}")
        weights = str(_repo_path(ctx, cell["weights"])) if cell.get("weights") else None
        ctx.step(f"{key} 양자화 (별도 프로세스)")
        X._run_in_child(ctx, "study_quant", key, cell["method"], cell["bits"], windows, weights)
    return ctx.paths.models / key


def _bench_order(ctx):
    benches, screen = X._ev(ctx)["benchmarks"], _screen(ctx)["benchmark"]
    return ([screen] if screen in benches else []) + [b for b in benches if b != screen]


def _eval_bench(ctx, model, bench, extra):
    ev = X._ev(ctx)
    ppath, n = X._problems(ctx, bench, ev["limit"].get(bench))
    out = ctx.results / f"{bench}.jsonl"
    if len(UnitStore(out).done()) < n:
        ctx.step(f"{ctx.name} · {bench} 생성/채점")
        X._worker(ctx, "gen", model, out, 0, n, f"{ctx.name} · {bench}", expect=n, problems=ppath,
                  n=ev["samples"].get(bench, 1), max_tokens=ev["max_tokens"], max_model_len=ev["max_tokens"] + 2048,
                  temperature=ev["temperature"], top_p=ev["top_p"], top_k=ev["top_k"], chunk=ev["chunk"], tp=ev["tp"],
                  gpu_util=ev["gpu_util"], stream=ev["stream"], **extra)
    return A.summary(A.load(out))


def _release(ctx, cell):
    """뒤에 같은 모델을 쓰는 미완료 셀이 없으면 양자화 모델을 지운다(8B 는 셀마다 16GB)."""
    key = qkey(ctx.cfg, cell)
    if key is None or ctx.cfg.get("keep_models"):
        return
    later = [c for c in _cells(ctx.cfg) if c["name"] != cell["name"] and qkey(ctx.cfg, c) == key
             and not (ctx.paths.results / f"c_{c['name']}" / "DONE.json").exists()]
    if not later:
        shutil.rmtree(ctx.paths.models / key, ignore_errors=True)


def run_cell(ctx, cell):
    from transformers import AutoTokenizer

    from .. import bt

    X._restore_results(ctx)
    extra = {}
    if cell.get("penalty"):
        tok = AutoTokenizer.from_pretrained(ctx.cfg["model"])
        bias = ctx.work / "logit_bias.json"
        bias.write_text(json.dumps({str(t): -float(cell["penalty"]) for t in bt.token_ids(tok, bt.HESITATION_STRINGS)}))
        extra["logit_bias"] = bias
    sc = _screen(ctx)
    order = _bench_order(ctx)
    summaries, collapsed = {}, False
    model = None
    for bench in order:
        out = ctx.results / f"{bench}.jsonl"
        n = X._problems(ctx, bench, X._ev(ctx)["limit"].get(bench))[1]
        if len(UnitStore(out).done()) < n and model is None:
            model = _ensure_model(ctx, cell)
        summaries[bench] = _eval_bench(ctx, model, bench, extra)
        if bench == sc["benchmark"] and cell.get("method", "bf16") != "bf16" and summaries[bench]["acc"] < sc["min_acc"]:
            collapsed = True
            ctx.log(f"붕괴 규칙: {bench} 정확도 {summaries[bench]['acc']:.1f}% < {sc['min_acc']}% → 나머지 벤치마크 생략")
            break
    ctx.metrics(summary=summaries, collapsed=collapsed, quant_key=qkey(ctx.cfg, cell))
    _release(ctx, cell)
    return {"collapsed": collapsed, **{b: round(s["acc"], 1) for b, s in summaries.items()}}


def child(ctx, func, args):
    """experiments._child_main 이 부르는 하위 프로세스 작업: 양자화 후 models_dir 에 저장."""
    import torch
    from transformers import AutoTokenizer

    from ..quant import quantize_model

    if func != "study_quant":
        raise ValueError(func)
    key, method, bits, windows, weights = args
    out, ck = ctx.paths.models / key, ctx.paths.work / "ckpt" / key
    model = X._load_fp(ctx)
    pcfg = ctx.cfg.get("ptq", {})
    errors = quantize_model(model, method, bits, X._group(ctx, bits),
                            windows=torch.load(windows).long() if windows else None,
                            weights=torch.load(weights).float() if weights else None, ckpt_dir=ck,
                            damp=pcfg.get("damp", 0.01), mb=pcfg.get("mb", 4),
                            progress=lambda j, n, dt: ctx.progress(j, n, f"{key} · 층 {j}/{n} ({dt / 60:.1f}분)"))
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    AutoTokenizer.from_pretrained(ctx.cfg["model"]).save_pretrained(tmp)
    (tmp / "QUANT_DONE").write_text(json.dumps({"key": key, "method": method, "bits": bits, "windows": windows,
                                                "weights": weights}))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    shutil.rmtree(ck, ignore_errors=True)
    if method == "awq":  # 고른 스케일 지수 분포를 남겨 둔다(재현·점검용)
        alphas = [v for layer in errors for k, v in layer.items() if k.endswith(".awq_alpha")]
        (ctx.paths.results / ctx.name).mkdir(parents=True, exist_ok=True)
        (ctx.paths.results / ctx.name / "awq_alpha.json").write_text(json.dumps(alphas))
    return [key]


# ---------------------------------------------------------------- 종합

def _fmt_ci(r, scale=1.0, nd=1):
    if r is None:
        return "--"
    return f"{scale * r['diff']:+.{nd}f} [{scale * r['lo']:.{nd}f}, {scale * r['hi']:.{nd}f}]"


def collect(results_dir, cfg, problems_dir=None):
    """한 실행의 셀 결과를 모아 요약·짝 비교·비용 분해·대비 검정을 만든다(로컬에서도 돈다)."""
    results_dir = Path(results_dir)
    benches = cfg["eval"]["benchmarks"]
    screen = {**SCREEN_DEFAULTS, **cfg.get("screen", {})}["benchmark"]
    hard = [b for b in benches if b != screen]
    data = {c["name"]: {b: A.load(results_dir / f"c_{c['name']}" / f"{b}.jsonl") for b in benches} for c in cfg["cells"]}
    for d in data.values():
        d["hard"] = A.pool(*(d[b] for b in hard)) if all(d[b] for b in hard) else {}
    sets = benches + (["hard"] if len(hard) > 1 else [])
    out = {"cells": {}, "contrasts": {}}
    ref = data.get("bf16")
    for name, d in data.items():
        row = {}
        for s in sets:
            if not d.get(s):
                continue
            row[s] = {"summary": A.summary(d[s])}
            if ref and ref.get(s) and name != "bf16":
                row[s]["vs_bf16"] = {"acc": A.paired(d[s], ref[s], "ok"), "ntok": A.paired(d[s], ref[s], "ntok"),
                                     "trunc": A.paired(d[s], ref[s], "trunc"), "cost": A.decompose(d[s], ref[s])}
        if problems_dir and d.get("math500"):
            probs = {}
            pfile = Path(problems_dir) / "math500.jsonl"
            if pfile.exists():
                probs = {json.loads(l)["id"]: json.loads(l) for l in open(pfile, encoding="utf-8")}
            row["math500_by_level"] = A.by_field(d["math500"], probs, "level")
        out["cells"][name] = row
    pvals = {}
    target = "hard" if len(hard) > 1 else hard[0] if hard else screen
    for a, b in cfg.get("contrasts", []):
        if data.get(a, {}).get(target) and data.get(b, {}).get(target):
            r = A.paired(data[a][target], data[b][target], "ok")
            out["contrasts"][f"{a} vs {b}"] = {"set": target, "acc": r,
                                               "ntok": A.paired(data[a][target], data[b][target], "ntok")}
            pvals[f"{a} vs {b}"] = r["p"]
    for k, p in A.holm(pvals).items():
        out["contrasts"][k]["p_holm"] = p
    return out


def report(ctx):
    res = collect(ctx.paths.results, ctx.cfg, ctx.paths.work / "problems")
    rows = []
    for name, row in res["cells"].items():
        for s, r in row.items():
            if s == "math500_by_level":
                continue
            sm, v = r["summary"], r.get("vs_bf16") or {}
            cost = v.get("cost")
            rows.append([name, s, sm["acc"], sm["mean_tok"], sm["trunc"], sm["tok_per_correct"],
                         _fmt_ci(v.get("acc"), 100), _fmt_ci(v.get("ntok"), 1, 0),
                         None if not cost or cost["length_share"] is None else 100 * cost["length_share"]])
    ctx.table(["Cell", "Set", "Acc. (%)", "Mean tok.", "Trunc. (%)", "Tok./correct", "dAcc vs BF16 (pt)",
               "dTok vs BF16", "Length share (%)"], rows, "results",
              "All cells against BF16, paired bootstrap over problems. Length share: part of the log increase in "
              "tokens per correct answer due to longer outputs.")
    crow = [[k, v["set"], _fmt_ci(v["acc"], 100), f"{v['acc']['p']:.3f}", f"{v['p_holm']:.3f}", _fmt_ci(v["ntok"], 1, 0)]
            for k, v in res["contrasts"].items()]
    if crow:
        ctx.table(["Contrast", "Set", "dAcc (pt)", "p", "p (Holm)", "dTok"], crow, "contrasts",
                  "Pre-specified contrasts (accuracy), Holm-corrected over the listed family.")
    ctx.metrics(**res)
    return {"cells": len(res["cells"]), "contrasts": len(res["contrasts"])}


# ---------------------------------------------------------------- 단계 목록

def specs(cfg):
    out = [StageSpec("env", "환경 점검", X.env, 2),
           StageSpec("calib", "calibration 창", calib, 90, ["env"])]
    names = [c["name"] for c in _cells(cfg)]
    if len(set(names)) != len(names) or "bf16" not in names:
        raise ValueError("cells 이름은 겹치면 안 되고 bf16 셀이 있어야 함")
    for c in _cells(cfg):
        out.append(StageSpec(f"c_{c['name']}", f"셀 {c['name']}", lambda ctx, c=c: run_cell(ctx, c),
                             c.get("est_minutes", 180), ["env"] if c.get("method", "bf16") == "bf16" else ["calib"]))
    out.append(StageSpec("report", "종합 (짝 비교·비용 분해·대비)", report, 2, [f"c_{n}" for n in names]))
    return out
