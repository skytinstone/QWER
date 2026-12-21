"""KL-weighted GPTQ (W3-cl): 양자화 모델의 실제 궤적에서 잰 괴리를 Hessian 가중치로 되먹임하는 W3 PTQ.

단계: 환경 → BF16 궤적 → GPTQ → GPTQ 모델의 자기 궤적 → 괴리 측정 → KL-weighted GPTQ (W3-cl) 재양자화
      → holdout 관문 → (관문 통과 시) AIME 평가.
holdout 괴리가 충분히 줄지 않으면 관문 단계가 보류되고 평가는 시작하지 않는다(GPU 예산 보호).
GPU 를 쓰는 양자화·괴리 계산은 모두 하위 프로세스에서 돌려 뒤따르는 vLLM 이 메모리를 온전히 쓰게 한다.
"""
import json
import random
import shutil
import statistics

from ..runtime import StageNotReady, StageSpec, UnitStore, read_json
from . import experiments as X


def _cl(ctx):
    c = {"source": "openr1_math", "n_train": 256, "n_holdout": 64, "max_tokens": 16384, "n_windows": 128,
         "n_holdout_windows": 32, "seq_len": 2048, "seed": 0, "bits": 3, "min_gain_pct": 5.0, "penalty": 2.0,
         "variants": [{"name": "calibinfl_cl", "alpha": 1.0, "beta": 1.0}]}
    c.update(ctx.cfg.get("cl", {}))
    return c


def _key(ctx, name):
    bits = _cl(ctx)["bits"]
    return f"{name}_w{bits}g{X._group(ctx, bits)}"


def _problems(ctx):
    c = _cl(ctx)
    return X._problems(ctx, c["source"], c["n_train"] + c["n_holdout"])


def _gen(ctx, model, name):
    """calibration 문제 전체에 대해 궤적을 만들고 텍스트 파일 경로를 돌려준다."""
    c, ev = _cl(ctx), X._ev(ctx)
    ppath, n = _problems(ctx)
    out, text = ctx.results / f"{name}.jsonl", ctx.paths.work / "cl" / f"{name}.jsonl"
    if len(UnitStore(out).done()) < n or not text.exists():
        ctx.step(f"{name} 궤적 생성")
        X._worker(ctx, "gen", model, out, 0, n, name, expect=n, problems=ppath, text_out=text, n=1,
                  max_tokens=c["max_tokens"], max_model_len=c["max_tokens"] + 2048, temperature=0.6, top_p=0.95,
                  chunk=ev["chunk"], tp=ev["tp"], gpu_util=ev["gpu_util"], stream=ev["stream"])
    return text


def _windows(ctx, text, name):
    """학습·holdout 문제를 나눠 창을 뽑아 저장한다 (문제가 겹치지 않음)."""
    import torch
    from transformers import AutoTokenizer

    c = _cl(ctx)
    tok = AutoTokenizer.from_pretrained(ctx.cfg["model"])
    ppath, _ = _problems(ctx)
    ids = [json.loads(l)["id"] for l in open(ppath, encoding="utf-8")]
    recs = {r["key"]: r for r in UnitStore(text).records()}

    def stream(keys):
        out = []
        for k in keys:
            out += tok(recs[k]["prompt"] + recs[k]["responses"][0], add_special_tokens=False)["input_ids"]
            out.append(tok.eos_token_id)
        return out

    L, rng = c["seq_len"], random.Random(c["seed"])

    def sample(st, n):
        if len(st) <= L:
            raise RuntimeError(f"{name}: 토큰 {len(st)}개로는 길이 {L} 창을 만들 수 없음")
        return torch.tensor([st[s:s + L] for s in sorted(rng.randrange(0, len(st) - L) for _ in range(n))],
                            dtype=torch.int32)

    torch.save(sample(stream(ids[:c["n_train"]]), c["n_windows"]), ctx.results / f"{name}_train.pt")
    torch.save(sample(stream(ids[c["n_train"]:]), c["n_holdout_windows"]), ctx.results / f"{name}_holdout.pt")


def fp_traces(ctx):
    X._restore_results(ctx)
    _windows(ctx, _gen(ctx, ctx.cfg["model"], "fp"), "fp")
    return {"windows": _cl(ctx)["n_windows"]}


def _quant(ctx, name, windows, weights=None):
    key = _key(ctx, name)
    if not (ctx.paths.models / key / "QUANT_DONE").exists():
        ctx.step(f"{key} 양자화 (별도 프로세스)")
        X._run_in_child(ctx, "cl_quant", key, str(windows), str(weights) if weights else None)
    return key


def ptq_gptq(ctx):
    X._restore_results(ctx)
    return {"key": _quant(ctx, "gptq", ctx.paths.results / "fp_traces" / "fp_train.pt")}


def q_traces(ctx):
    X._restore_results(ctx)
    key = _key(ctx, "gptq")
    if not (ctx.paths.models / key / "QUANT_DONE").exists():
        _quant(ctx, "gptq", ctx.paths.results / "fp_traces" / "fp_train.pt")
    _windows(ctx, _gen(ctx, ctx.paths.models / key, "q"), "q")
    return {"model": key}


def divergence(ctx):
    """BF16 궤적과 GPTQ 자기 궤적의 창을 절반씩 섞고, GPTQ 와 원본의 토큰별 KL·BKL 을 잰다."""
    import torch

    X._restore_results(ctx)
    n = _cl(ctx)["n_windows"]
    res = ctx.paths.results
    mixed = torch.cat([torch.load(res / "fp_traces" / "fp_train.pt")[:n // 2],
                       torch.load(res / "q_traces" / "q_train.pt")[:n - n // 2]])
    path = ctx.results / "windows_mixed.pt"
    torch.save(mixed, path)
    out = ctx.results / "div_train.pt"
    if not out.exists():
        ctx.step("토큰별 KL·BKL 측정 (별도 프로세스)")
        X._run_in_child(ctx, "cl_div", _key(ctx, "gptq"), str(path), str(out))
    d = torch.load(out)
    return {"mean_kl": d["kl"].float().mean().item(), "mean_bkl": d["bkl"].float().mean().item()}


def _weights(d, v):
    k, b = d["kl"].float(), d["bkl"].float()
    return 1 + v["alpha"] * k / k.mean().clamp(min=1e-12) + v["beta"] * b / b.mean().clamp(min=1e-12)


def ptq_cl(ctx):
    import torch

    X._restore_results(ctx)
    res = ctx.paths.results / "divergence"
    d = torch.load(res / "div_train.pt")
    for v in _cl(ctx)["variants"]:
        w = None
        if v["alpha"] or v["beta"]:
            w = ctx.results / f"weights_{v['name']}.pt"
            torch.save(_weights(d, v).half(), w)
        _quant(ctx, v["name"], res / "windows_mixed.pt", w)
    return {"variants": [v["name"] for v in _cl(ctx)["variants"]]}


def _ensure_models(ctx):
    """런타임이 바뀌어 models_dir 이 비었을 때 저장된 창·가중치로 모델을 다시 만든다."""
    res = ctx.paths.results
    _quant(ctx, "gptq", res / "fp_traces" / "fp_train.pt")
    for v in _cl(ctx)["variants"]:
        w = res / "ptq_cl" / f"weights_{v['name']}.pt"
        _quant(ctx, v["name"], res / "divergence" / "windows_mixed.pt", w if w.exists() else None)


def _gain(base, new, seed=0):
    """창 단위 짝 부트스트랩: 평균 BKL 감소율(%)과 평균 감소량의 95% 구간."""
    base, new = base.float().mean(1).tolist(), new.float().mean(1).tolist()
    diff, rng, n = [a - b for a, b in zip(base, new)], random.Random(seed), len(base)
    boots = sorted(statistics.mean(diff[rng.randrange(n)] for _ in range(n)) for _ in range(2000))
    ref = statistics.mean(base)
    return {"gain_pct": 100 * statistics.mean(diff) / ref if ref else 0.0, "lo": boots[50], "hi": boots[1949]}


def gate(ctx):
    """H1: holdout 의 종료·망설임 BKL 이 GPTQ 보다 뚜렷이 줄었는가. 아니면 평가로 넘어가지 않는다."""
    import torch

    X._restore_results(ctx)
    c, res = _cl(ctx), ctx.paths.results
    _ensure_models(ctx)
    target = c["variants"][0]["name"]
    windows = {"fp": res / "fp_traces" / "fp_holdout.pt", "q": res / "q_traces" / "q_holdout.pt"}
    div = {}
    for name in ("gptq", target):
        for src, path in windows.items():
            out = ctx.results / f"{name}_{src}.pt"
            if not out.exists():
                ctx.step(f"{name} · {src} holdout 측정 (별도 프로세스)")
                X._run_in_child(ctx, "cl_div", _key(ctx, name), str(path), str(out))
            div[name, src] = torch.load(out)
    report = {src: {m: _gain(div["gptq", src][m], div[target, src][m]) for m in ("kl", "bkl")} for src in windows}
    passed = all(report[s]["bkl"]["gain_pct"] >= c["min_gain_pct"] and report[s]["bkl"]["lo"] > 0 for s in windows)
    passed = passed or bool(c.get("force_gate"))  # 사람이 결과를 보고 평가를 강행할 때만 설정
    ctx.table(["Traces", "Metric", "Reduction vs GPTQ (%)", "CI low", "CI high"],
              [[s, m, r["gain_pct"], f"{r['lo']:.2e}", f"{r['hi']:.2e}"] for s, v in report.items() for m, r in v.items()],
              "holdout", "Holdout divergence reduction of KL-weighted GPTQ (W3-cl) against GPTQ (paired window bootstrap).", fmt="{:.2f}")
    ctx.metrics(gate=report, passed=passed, threshold=c["min_gain_pct"])
    if not passed:
        raise StageNotReady(f"H1 미통과: holdout BKL 개선 부족 {report} → 평가를 시작하지 않음")
    return {"passed": True, "report": report}


def _paired(a, b, field, seed=0):
    """문제 단위 짝 부트스트랩: (a - b) 평균과 95% 구간. a, b 는 같은 문제의 레코드 파일."""
    def means(path):
        return {r["key"]: statistics.mean(float(s[field]) for s in r["samples"]) for r in UnitStore(path).records()}

    x, y = means(a), means(b)
    keys = sorted(set(x) & set(y))
    diff, rng, n = [x[k] - y[k] for k in keys], random.Random(seed), len(keys)
    boots = sorted(statistics.mean(diff[rng.randrange(n)] for _ in range(n)) for _ in range(2000))
    return statistics.mean(diff), boots[50], boots[1949]


def evaluate(ctx):
    """H2·H3: BF16, GPTQ, GPTQ+logit 패널티, KL-weighted GPTQ (W3-cl) 을 같은 조건으로 평가한다."""
    from transformers import AutoTokenizer

    from .. import bt

    X._restore_results(ctx)
    _ensure_models(ctx)
    c, ev = _cl(ctx), X._ev(ctx)
    tok = AutoTokenizer.from_pretrained(ctx.cfg["model"])
    bias = ctx.work / "logit_bias.json"
    bias.write_text(json.dumps({str(t): -c["penalty"] for t in bt.token_ids(tok, bt.HESITATION_STRINGS)}))
    gptq, target = _key(ctx, "gptq"), _key(ctx, c["variants"][0]["name"])
    runs = [("bf16", ctx.cfg["model"], {}), ("gptq", ctx.paths.models / gptq, {}),
            ("gptq_penalty", ctx.paths.models / gptq, {"logit_bias": bias}), ("calibinfl_cl", ctx.paths.models / target, {})]
    per, benches = X._n_problems(ctx), ev["benchmarks"]
    for i, (tag, model, extra) in enumerate(runs):
        X._eval_model(ctx, model, tag, i * per, per * len(runs), **extra)
    st = {t: {b: X._stats(ctx.results / t / f"{b}.jsonl") for b in benches} for t, _, _ in runs}
    rows = []
    for t, _, _ in runs:
        s = st[t]
        tok_sum, cor, n = (sum(v[k] for v in s.values()) for k in ("total_tok", "n_correct", "n"))
        p90 = statistics.mean(v["p90"] for v in s.values())
        rows.append([t, 100 * cor / n, X._ctir_all(s, st["bf16"]), p90, 100 * sum(v["trunc"] * v["n"] for v in s.values()) / n / 100,
                     tok_sum / cor if cor else None])
    ctx.table(["Method", "Acc. (%)", "CTIR (%)", "P90 tok.", "Trunc. (%)", "Tokens / solved"], rows, "results",
              f"Pooled over {', '.join(benches)}. All quantized methods are W{c['bits']}.")
    cmp_rows, report = [], {}
    for base in ("gptq", "gptq_penalty"):
        for b in benches:
            pa, pb = ctx.results / "calibinfl_cl" / f"{b}.jsonl", ctx.results / base / f"{b}.jsonl"
            acc, tok_d = _paired(pa, pb, "ok"), _paired(pa, pb, "ntok")
            report[f"{base}/{b}"] = {"acc": acc, "ntok": tok_d}
            cmp_rows.append([f"vs {base}", b, 100 * acc[0], f"[{100 * acc[1]:.1f}, {100 * acc[2]:.1f}]",
                             tok_d[0], f"[{tok_d[1]:.0f}, {tok_d[2]:.0f}]"])
    ctx.table(["Comparison", "Benchmark", "Acc. diff (pt)", "95% CI", "Tokens diff", "95% CI "], cmp_rows, "paired",
              "KL-weighted GPTQ (W3-cl) minus baseline, paired bootstrap over problems.")
    ctx.metrics(paired=report)
    return {"runs": [t for t, _, _ in runs]}


def _load(path):
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
                                                device_map="cuda" if torch.cuda.is_available() else None).eval()


def token_divergence(fp, q, windows, commit, hesitate, chunk=512):
    """위치별 KL(FP‖Q) 와 종료·망설임 BKL 합 [N, T]. 로짓은 메모리를 아끼려고 T 방향으로 잘라 계산한다."""
    import torch

    from .. import bt

    dev = next(fp.parameters()).device
    C, M = torch.tensor(commit, device=dev), torch.tensor(hesitate, device=dev)
    kl, bkl = torch.empty(windows.shape), torch.empty(windows.shape)
    with torch.no_grad():
        for i in range(len(windows)):
            ids = windows[i:i + 1].long().to(dev)
            hf = fp.model(input_ids=ids, use_cache=False).last_hidden_state
            hq = q.model(input_ids=ids, use_cache=False).last_hidden_state
            for t in range(0, ids.shape[1], chunk):
                lt = torch.log_softmax(fp.lm_head(hf[:, t:t + chunk]).float(), -1)
                ls = torch.log_softmax(q.lm_head(hq[:, t:t + chunk]).float(), -1)
                pt, ps = lt.exp(), ls.exp()
                kl[i, t:t + chunk] = (pt * (lt - ls)).sum(-1).clamp(min=0).cpu()
                mass = lambda p, S: p[..., S].sum(-1).double()  # 작은 확률에서 1-p 의 float32 오차로 음수가 나오지 않게
                bkl[i, t:t + chunk] = (bt._bkl(mass(pt, C), mass(ps, C)) + bt._bkl(mass(pt, M), mass(ps, M))
                                       ).clamp(min=0).float().cpu()
    return kl, bkl


def child(ctx, func, args):
    """experiments._child_main 이 부르는 하위 프로세스 작업."""
    import torch
    from transformers import AutoTokenizer

    from .. import bt
    from ..quant import quantize_model

    if func == "cl_quant":
        key, windows, weights = args
        out, ck = ctx.paths.models / key, ctx.paths.work / "ckpt" / key
        model = X._load_fp(ctx)
        pcfg, bits = ctx.cfg.get("ptq", {}), _cl(ctx)["bits"]
        quantize_model(model, "gptq", bits, X._group(ctx, bits), windows=torch.load(windows).long(),
                       weights=torch.load(weights).float() if weights else None, ckpt_dir=ck,
                       damp=pcfg.get("damp", 0.01), mb=pcfg.get("mb", 4),
                       progress=lambda j, n, dt: ctx.progress(j, n, f"{key} · 층 {j}/{n} ({dt / 60:.1f}분)"))
        tmp = out.with_name(out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(tmp, safe_serialization=True)
        AutoTokenizer.from_pretrained(ctx.cfg["model"]).save_pretrained(tmp)
        (tmp / "QUANT_DONE").write_text(key)
        shutil.rmtree(out, ignore_errors=True)
        tmp.rename(out)
        shutil.rmtree(ck, ignore_errors=True)
        return [key]
    if func == "cl_div":
        key, windows, out = args
        tok = AutoTokenizer.from_pretrained(ctx.cfg["model"])
        kl, b = token_divergence(_load(ctx.cfg["model"]), _load(ctx.paths.models / key), torch.load(windows),
                                 bt.commit_ids(tok), bt.token_ids(tok, bt.HESITATION_STRINGS))
        torch.save({"kl": kl, "bkl": b}, out)  # float16 으로 줄이면 작은 BKL 이 0 이 된다
        return [out]
    raise ValueError(func)


def specs(cfg):
    return [
        StageSpec("env", "환경 점검", X.env, 2),
        StageSpec("fp_traces", "BF16 궤적·창", fp_traces, 40, ["env"]),
        StageSpec("ptq_gptq", "GPTQ W3", ptq_gptq, 50, ["fp_traces"]),
        StageSpec("q_traces", "GPTQ 자기 궤적", q_traces, 40, ["ptq_gptq"]),
        StageSpec("divergence", "토큰별 괴리 측정", divergence, 15, ["q_traces"]),
        StageSpec("ptq_cl", "KL-weighted GPTQ (W3-cl) 재양자화", ptq_cl, 50, ["divergence"]),
        StageSpec("gate", "holdout 관문 (H1)", gate, 15, ["ptq_cl"]),
        StageSpec("evaluate", "AIME 평가 (H2·H3)", evaluate, 150, ["gate"]),
    ]
