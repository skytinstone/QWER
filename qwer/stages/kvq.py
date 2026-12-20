"""kvq 실행: 분기 기준 KV 캐시 층 배분(QWER-KV)을 논문 수준으로 평가한다. 설계·사전 규칙은 docs/kvq_plan.md.

단계(자동 진행, 끊기면 이어서):
  환경 → KV 지원·플러그인 점검 → calibration 창(추론 궤적·일반 텍스트) → 양자화 가중치(필요한 것만)
  → KV 프로필(층별 민감도 원자료, 가중치마다) → 층 선택·분석(점수 변형, 안정성, 분기 토큰 분석)
  → 평가 셀(우선순위 순) → 용량·처리량 측정 → 종합(주 표, 사전 대비, Pareto, 절제, 효율)

셀은 config 의 grid 를 펼쳐 만든다. 이름: <가중치>__<KV>__<층 제외>. 층 제외 표기:
  -            KV 양자화 없음 또는 fp8 (제외 개념 없음)
  default      vLLM 기본(TurboQuant 경계층 보호)
  none         아무 층도 빼지 않음
  boundary:k   앞 k/2 · 뒤 k/2 층
  random:k:s   시드 s 로 고른 k 층 (기준선, 시드 여러 개를 한 그룹으로 평균)
  <점수>:k     kvq.scores 의 점수 변형으로 고른 상위 k 층 (예: fork:4, alltok:4, entropy:4)
같은 (가중치, KV, 실제 층 목록)이 이미 평가됐으면 다시 돌리지 않고 결과를 복사한다(절제 변형이 같은 층을 고를 때).
"""
import json
import os
import shutil
from itertools import product
from pathlib import Path

from .. import analysis as A
from ..runtime import StageNotReady, StageSpec, UnitStore, read_json
from . import experiments as X
from . import study as S

KV_SHORT = {"bf16": "bf16kv", "fp8": "fp8", "turboquant_k8v4": "k8v4", "turboquant_4bit_nc": "4bit",
            "turboquant_k3v4_nc": "k3v4", "turboquant_3bit_nc": "3bit"}
SCORE_DEFAULTS = {"fork": "kv", "rho": 0.1, "metric": "kl", "windows": "reasoning", "n_windows": None}
KVQ_DEFAULTS = {"preset": "turboquant_3bit_nc", "profile_windows": 32,
                "probe_presets": ["turboquant_k8v4", "turboquant_4bit_nc", "turboquant_k3v4_nc", "turboquant_3bit_nc"],
                "scores": {"fork": {}}, "collapse_min_acc": 2.0, "capacity_tier": "main", "stability_boot": 200}


def _k(cfg):
    out = {**KVQ_DEFAULTS, **cfg.get("kvq", {})}
    out["scores"] = {n: {**SCORE_DEFAULTS, **v} for n, v in out["scores"].items()}
    return out


# ---------------------------------------------------------------- 셀 펼치기

def skip_short(spec):
    if spec in ("-", None):
        return ""
    if spec in ("default", "none"):
        return {"default": "def", "none": "none"}[spec]
    parts = spec.split(":")
    if parts[0] == "random":
        return f"rand-{parts[1]}-s{parts[2]}"
    return f"{parts[0]}-{parts[1]}"


def cell_name(w, kv, skip):
    s = skip_short(skip)
    return f"{w}__{KV_SHORT.get(kv, kv)}" + (f"__{s}" if s else "")


def cells(cfg):
    """grid → 셀 목록 (우선순위, grid 순서). 같은 이름은 한 번만(더 높은 우선순위·더 큰 평가 집합으로 합침)."""
    out = {}
    for g in cfg.get("grid", []):
        for w, kv, skip in product(g["weights"], g["kv"], g.get("skip", ["-"])):
            if kv in ("bf16", "fp8") and skip != "-":
                continue
            name = cell_name(w, kv, skip)
            c = out.get(name)
            sets = [g["set"]] if isinstance(g["set"], str) else list(g["set"])
            if c is None:
                out[name] = {"name": name, "weights": w, "kv": kv, "skip": skip, "sets": sets,
                             "priority": g.get("priority", 9), "tier": g.get("tier", "main")}
            else:
                c["sets"] = c["sets"] + [s for s in sets if s not in c["sets"]]
                c["priority"] = min(c["priority"], g.get("priority", 9))
    return sorted(out.values(), key=lambda c: c["priority"])


def _benches(cfg, cell):
    sets, out = cfg["sets"], []
    for s in cell["sets"]:
        out += [b for b in sets[s] if b not in out]
    return out


def _score_name(skip):
    if skip in ("-", "default", "none", None):
        return None
    head = skip.split(":")[0]
    return None if head in ("boundary", "random") else head


def _profiles_needed(cfg):
    """(가중치, 창 종류) 쌍: 점수 기반 층 제외를 쓰는 셀이 있는 것만."""
    k, need = _k(cfg), set()
    for c in cells(cfg):
        s = _score_name(c["skip"])
        if s:
            if s not in k["scores"]:
                raise ValueError(f"셀 {c['name']}: kvq.scores 에 없는 점수 '{s}'")
            need.add((c["weights"], k["scores"][s]["windows"]))
    return sorted(need)


def _wspec(cfg, w):
    return {"method": "bf16", **cfg.get("weights", {}).get(w, {})}


def _wkey(cfg, w):
    spec = _wspec(cfg, w)
    return None if spec["method"] == "bf16" else S.qkey(cfg, {"name": w, **spec})


# ---------------------------------------------------------------- 하위 프로세스 작업

def _load(path):
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
                                                device_map="cuda" if torch.cuda.is_available() else None).eval()


def _windows_file(paths, kind):
    return paths.results / "calib" / f"{kind}.pt"


def _profile_file(paths, w, kind):
    return paths.work / "kvq" / f"profile_{w}_{kind}.pt"


def child(ctx, func, args):
    import torch

    from .. import fork as K

    if func == "kvq_profile":
        w, kind = args
        k = _k(ctx.cfg)
        win = torch.load(_windows_file(ctx.paths, kind)).long()[:k["profile_windows"]]
        teacher = _load(ctx.cfg["model"])
        key = _wkey(ctx.cfg, w)
        student = teacher if key is None else _load(ctx.paths.models / key)
        prof = K.kv_profile(teacher, student, win, k["preset"],
                            progress=lambda j, n: ctx.progress(j, n, f"KV 프로필 {w}/{kind} {j}/{n}"))
        prof["windows"] = win.to(torch.int32)
        out = _profile_file(ctx.paths, w, kind)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        torch.save(prof, tmp)
        os.replace(tmp, out)
        return [str(out)]
    raise ValueError(func)


# ---------------------------------------------------------------- 단계: 준비

def probe(ctx):
    """TurboQuant 설정마다 동작·속도를 보고, 층 제외 지정이 엔진의 모든 프로세스에 먹는지(플러그인) 확인한다.
    플러그인이 안 되면 같은 프로세스 방식(처리량 저하)을 시험해 뒤 단계가 그 방식을 쓰게 한다."""
    k, ev = _k(ctx.cfg), X._ev(ctx)
    runs = [("bf16_kv", None, None, 0), ("fp8", "fp8", None, 0)] + [(p, p, None, 0) for p in k["probe_presets"]] + \
           [("override_mp", k["preset"], "0,1", 0), ("override_none", k["preset"], "none", 0)]
    res = {}

    def run(tag, kv, skip, inproc):
        out, log = ctx.results / f"{tag}.json", ctx.work / f"skip_{tag}.jsonl"
        if not out.exists():
            log.unlink(missing_ok=True)
            os.environ["QWER_SKIP_LOG"] = str(log)
            ctx.step(f"KV 점검: {tag}")
            try:
                X._worker(ctx, "probe", ctx.cfg["model"], out, max_tokens=256, max_model_len=4096, kv_cache_dtype=kv,
                          kv_skip_layers=skip, kv_inproc=inproc, gpu_util=ev["gpu_util"])
            except RuntimeError as e:
                out.write_text(json.dumps({"kv_cache_dtype": kv, "ok": False, "error": str(e)[-1500:]}))
            finally:
                os.environ.pop("QWER_SKIP_LOG", None)
            r = read_json(out)
            r["skip_log"] = [json.loads(l) for l in open(log, encoding="utf-8")] if log.exists() else []
            out.write_text(json.dumps(r))
        return read_json(out)

    for tag, kv, skip, inproc in runs:
        res[tag] = run(tag, kv, skip, inproc)
    if not res["bf16_kv"].get("ok"):
        raise RuntimeError(f"기본 vLLM 생성이 실패함: {res['bf16_kv'].get('error')}")

    def applied(r, want):
        return bool(r.get("ok")) and bool(r.get("skip_log")) and all(e.get("used") == want for e in r["skip_log"])

    mp_ok = applied(res["override_mp"], ["0", "1"]) and applied(res["override_none"], [])
    inproc = False
    if not mp_ok:
        res["override_inproc"] = run("override_inproc", k["preset"], "0,1", 1)
        inproc = applied(res["override_inproc"], ["0", "1"])
    supported = {p: _usable(res[p]) for p in ["fp8"] + k["probe_presets"]}
    for p, ok in supported.items():
        if res[p].get("ok") and not ok:
            ctx.log(f"⚠️ {p}: 실행은 되지만 출력이 반복으로 무너짐 → 미지원으로 처리 ({res[p].get('sample', '')[:80]!r})")
    default_skip = {p: next((e["default"] for e in res[p].get("skip_log", [])), None) for p in k["probe_presets"]}
    ctx.table(["KV cache", "Runs", "Throughput (tok/s)", "Layers kept (logged)"],
              [[t, ("yes" if _usable(r) else "degenerate") if r.get("ok") else "no", r.get("tok_s"),
                str(r["skip_log"][-1]["used"]) if r.get("skip_log") else "-"] for t, r in res.items()],
              "probe", "KV-cache configurations on this GPU and vLLM build (16 sequences, 256 tokens).")
    ctx.metrics(supported=supported, override_mp=mp_ok, override_inproc=inproc, default_skip=default_skip, probes=res)
    if not (mp_ok or inproc):
        ctx.log("⚠️ 층 제외 지정이 vLLM 에 적용되지 않음 → 점수·경계·무작위 셀은 보류된다")
    return {"supported": supported, "override_mp": mp_ok, "override_inproc": inproc}


def degenerate(text, min_words=20):
    """탐욕 생성 출력이 반복으로 무너졌는지. 정상 추론 문장은 서로 다른 단어 비율이 높고 한 단어가 지배하지 않는다.
    (kvq-4b: turboquant_k8v4 가 A100 에서 실행은 되지만 '2 1 2 1 1 1 …' 만 출력 → 셀 하나 5.5시간 낭비)"""
    w = text.split()
    if len(w) < min_words:
        return False
    top = max(w.count(x) for x in set(w))
    return len(set(w)) / len(w) < 0.25 or top / len(w) > 0.4


def _usable(r):
    return bool(r.get("ok")) and not degenerate(r.get("sample") or "")


def _probe(ctx):
    pr = read_json(ctx.paths.results / "probe" / "metrics.json", {})
    for p, r in pr.get("probes", {}).items():  # 이미 끝난 probe 결과에도 출력 검사를 적용한다
        if p in pr.get("supported", {}) and not _usable(r):
            pr["supported"][p] = False
    return pr


def calib(ctx):
    """추론 궤적 창(reasoning.pt)과 일반 텍스트 창(generic.pt). 이미 있는 창은 재사용한다(재사용 경로 우선)."""
    import torch
    from transformers import AutoTokenizer

    X._restore_results(ctx)
    c = {**S.CALIB_DEFAULTS, "n_windows": 128, **ctx.cfg.get("calib", {})}
    g = {**S.GENERIC_DEFAULTS, **ctx.cfg.get("generic_calib", {})}
    made = {}
    out = ctx.results / "reasoning.pt"
    if not out.exists():
        reuse = c.get("reuse_windows")
        reuse = reuse.get("0") if isinstance(reuse, dict) else reuse
        if reuse and S._repo_path(ctx, reuse).exists():
            shutil.copyfile(S._repo_path(ctx, reuse), out)
            made["reasoning"] = f"copied from {reuse}"
        else:
            tok = AutoTokenizer.from_pretrained(ctx.cfg["model"])
            text = S._traces(ctx, c)
            ids = [json.loads(l)["id"] for l in open(X._problems(ctx, c["source"], c["n_train"])[0], encoding="utf-8")]
            recs = {r["key"]: r for r in UnitStore(text).records()}
            stream = []
            for k in ids:
                if k in recs:
                    stream += tok(recs[k]["prompt"] + recs[k]["responses"][0], add_special_tokens=False)["input_ids"]
                    stream.append(tok.eos_token_id)
            torch.save(S._sample_windows(stream, c["n_windows"], c["seq_len"], 0, "추론 궤적"), out)
            made["reasoning"] = "generated"
    out = ctx.results / "generic.pt"
    needs_generic = any(v["windows"] == "generic" for v in _k(ctx.cfg)["scores"].values())
    if needs_generic and not out.exists():
        from datasets import load_dataset

        tok = AutoTokenizer.from_pretrained(ctx.cfg["model"])
        repo, conf, split = g["dataset"]
        texts = [t for t in load_dataset(repo, conf, split=split)["text"] if t.strip()]
        stream = tok("\n\n".join(texts), add_special_tokens=False)["input_ids"]
        torch.save(S._sample_windows(stream, g["n_windows"], g["seq_len"], g["seed"], "일반 텍스트"), out)
        made["generic"] = "generated"
    ctx.metrics(windows=made)
    return {"windows": sorted(p.name for p in ctx.results.glob("*.pt"))}


def weights(ctx, w):
    spec, key = _wspec(ctx.cfg, w), _wkey(ctx.cfg, w)
    if not (ctx.paths.models / key / "QUANT_DONE").exists():
        ctx.step(f"{key} 양자화 (별도 프로세스)")
        X._run_in_child(ctx, "study_quant", key, spec["method"], spec["bits"],
                        str(_windows_file(ctx.paths, "reasoning")), None)
    return {"key": key}


def _ensure_weights(ctx, w):
    key = _wkey(ctx.cfg, w)
    if key is None:
        return ctx.cfg["model"]
    if not (ctx.paths.models / key / "QUANT_DONE").exists():
        weights(ctx, w)
    return ctx.paths.models / key


def profile(ctx, w, kind):
    if not _profile_file(ctx.paths, w, kind).exists():
        _ensure_weights(ctx, w)
        ctx.step(f"KV 프로필 {w}/{kind} (별도 프로세스)")
        X._run_in_child(ctx, "kvq_profile", w, kind)
    return {"profile": str(_profile_file(ctx.paths, w, kind))}


# ---------------------------------------------------------------- 단계: 층 선택·분석

def _spearman(a, b):
    import statistics

    def rank(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        for pos, i in enumerate(order):
            r[i] = pos
        return r

    ra, rb = rank(a), rank(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else 0.0


def resolve_skips(cfg, profiles, n_layers):
    """{가중치: {층 제외 표기: 층 목록 또는 None}} 과 점수표. profiles: {(가중치, 창 종류): 프로필}."""
    import torch

    from .. import fork as K

    k = _k(cfg)
    out, scores = {}, {}
    for c in cells(cfg):
        w, spec = c["weights"], c["skip"]
        if spec == "-":
            continue
        d = out.setdefault(w, {})
        if spec in d:
            continue
        if spec == "default":
            d[spec] = None
        elif spec == "none":
            d[spec] = []
        else:
            parts = spec.split(":")
            n = int(parts[1])
            if parts[0] == "boundary":
                d[spec] = sorted(set(range(n // 2)) | set(range(n_layers - (n - n // 2), n_layers)))
            elif parts[0] == "random":
                d[spec] = K.random_layers(n_layers, n, int(parts[2]))
            else:
                sc = k["scores"][parts[0]]
                prof = profiles[(w, sc["windows"])]
                idx = None
                if sc["n_windows"]:
                    idx = torch.arange(min(sc["n_windows"], prof["kl_base"].shape[0]))
                key = (w, parts[0])
                if key not in scores:
                    scores[key] = K.layer_scores(prof, sc["fork"], sc["rho"], sc["metric"], idx)
                d[spec] = K.top_layers(scores[key], n)
    return out, scores


def _stability(prof, sc, n, boots, seed=0):
    """창을 복원 추출해 고른 상위 n 층이 전체 창으로 고른 것과 얼마나 겹치는지 (평균 Jaccard)."""
    import random

    import torch

    from .. import fork as K

    full = set(K.top_layers(K.layer_scores(prof, sc["fork"], sc["rho"], sc["metric"]), n))
    N, rng, js = prof["kl_base"].shape[0], random.Random(seed), []
    for _ in range(boots):
        idx = torch.tensor([rng.randrange(N) for _ in range(N)])
        got = set(K.top_layers(K.layer_scores(prof, sc["fork"], sc["rho"], sc["metric"], idx), n))
        js.append(len(full & got) / len(full | got))
    return sum(js) / len(js)


def _fork_tokens(prof, tok, rho, top=25):
    """분기 토큰(교사가 다음에 낼 토큰)의 빈도 상위와 전체 대비 배율."""
    from collections import Counter

    from .. import fork as K

    win = prof["windows"]
    m = K.fork_positions(prof, "kv", rho)
    nxt = win[:, 1:]
    m = m[:, :-1]
    allc, forkc = Counter(nxt.flatten().tolist()), Counter(nxt[m].tolist())
    na, nf = sum(allc.values()), max(1, sum(forkc.values()))
    rows = []
    for t, c in forkc.most_common(top):
        rows.append([repr(tok.decode([t]))[1:-1][:20], c, 100 * c / nf, (c / nf) / (allc[t] / na)])
    return rows


def select(ctx):
    import torch

    from .. import fork as K

    k = _k(ctx.cfg)
    profiles = {}
    for w, kind in _profiles_needed(ctx.cfg):
        p = _profile_file(ctx.paths, w, kind)
        if not p.exists():
            profile(ctx, w, kind)
        profiles[(w, kind)] = torch.load(p)
    if profiles:
        n_layers = next(iter(profiles.values()))["n_layers"]
    else:
        from transformers import AutoConfig

        n_layers = AutoConfig.from_pretrained(ctx.cfg["model"]).num_hidden_layers
    skips, scores = resolve_skips(ctx.cfg, profiles, n_layers)
    (ctx.results / "skips.json").write_text(json.dumps({"n_layers": n_layers, "skips": skips,
                                                        "scores": {f"{w}/{s}": v for (w, s), v in scores.items()}}, indent=1))
    rows = [[w, spec, str(v) if v is not None else "vLLM default"] for w, d in skips.items() for spec, v in d.items()]
    ctx.table(["Weights", "Rule", "Layers kept in BF16"], rows, "skips", "Layers excluded from KV compression per rule.")
    analysis = {}
    if profiles:
        plt = X._plt()
        for (w, kind), prof in profiles.items():
            if kind != "reasoning":
                continue
            names = [n for n, sc in k["scores"].items() if sc["windows"] == kind and not sc["n_windows"]
                     and not (sc["fork"] == "weights" and _wkey(ctx.cfg, w) is None)]
            sc_vals = {n: K.layer_scores(prof, k["scores"][n]["fork"], k["scores"][n]["rho"], k["scores"][n]["metric"])
                       for n in names}
            fig, ax = plt.subplots(figsize=(6.6, 2.6))
            for n in [x for x in ("fork", "alltok", "entropy") if x in sc_vals]:
                v = sc_vals[n]
                mx = max(abs(x) for x in v) or 1
                ax.plot(range(n_layers), [x / mx for x in v], marker="o", ms=2.5, label=n)
            ax.set_xlabel("Layer")
            ax.set_ylabel("Sensitivity (normalised)")
            ax.legend(frameon=False, fontsize=7)
            ctx.figure(fig, f"profile_{w}", f"Per-layer KV-quantisation sensitivity ({k['preset']}, weights {w}).")
            ref = sc_vals.get("fork")
            if ref:
                corr = [[n, _spearman(ref, v)] for n, v in sc_vals.items() if n != "fork"]
                ctx.table(["Score", "Spearman vs fork"], corr, f"corr_{w}", "Rank correlation of layer scores.", fmt="{:.2f}")
                analysis[f"spearman_{w}"] = dict(corr)
                stab = [[n, _stability(prof, k["scores"][n], 4, k["stability_boot"])] for n in ("fork", "alltok", "entropy")
                        if n in sc_vals]
                ctx.table(["Score", "Top-4 Jaccard (window bootstrap)"], stab, f"stability_{w}",
                          "Stability of the selected layers when calibration windows are resampled.", fmt="{:.2f}")
                analysis[f"stability_{w}"] = dict(stab)
            if w == "bf16" or len(profiles) == 1:
                from transformers import AutoTokenizer

                rows = _fork_tokens(prof, AutoTokenizer.from_pretrained(ctx.cfg["model"]), k["scores"]["fork"]["rho"])
                ctx.table(["Token", "Count", "Share of forks (%)", "Lift vs all tokens"], rows, f"fork_tokens_{w}",
                          "Most frequent next tokens at fork positions.", fmt="{:.2f}")
                analysis[f"fork_tokens_{w}"] = rows
            analysis[f"base_kl_full_{w}"] = float(prof["kl_full"].mean())
    ctx.metrics(skips=skips, analysis=analysis)
    return {"rules": sum(len(d) for d in skips.values())}


def _skips(ctx):
    return read_json(ctx.paths.results / "select" / "skips.json", {}).get("skips", {})


# ---------------------------------------------------------------- 단계: 평가

def _signature(cell, layers):
    return [cell["weights"], cell["kv"], None if layers is None else sorted(layers)]


def _find_twin(ctx, sig, bench, n):
    """같은 설정을 이미 평가한 다른 셀의 결과 파일."""
    for d in ctx.paths.results.glob("c_*"):
        if d.name == ctx.name:
            continue
        m = read_json(d / "metrics.json", {})
        f = d / f"{bench}.jsonl"
        if m.get("signature") == sig and f.exists() and len(UnitStore(f).done()) >= n:
            return d.name, f
    return None, None


def eval_cell(ctx, cell):
    X._restore_results(ctx)
    ev, k = X._ev(ctx), _k(ctx.cfg)
    kv, extra, layers = cell["kv"], {}, None
    if kv not in ("bf16", None):
        pr = _probe(ctx)
        if not pr.get("supported", {}).get(kv):
            raise StageNotReady(f"{kv} 미지원 또는 출력 붕괴 (probe) → 이 셀 생략")
        extra["kv_cache_dtype"] = kv
        if cell["skip"] != "-":
            layers = _skips(ctx).get(cell["weights"], {}).get(cell["skip"], "missing")
            if layers == "missing":
                raise RuntimeError(f"층 선택 결과에 {cell['skip']} 가 없음 (select 단계 확인)")
            if layers is not None:
                if not (pr.get("override_mp") or pr.get("override_inproc")):
                    raise StageNotReady("층 제외 지정이 vLLM 에 적용되지 않음 (probe) → 이 셀 생략")
                extra["kv_skip_layers"] = "none" if not layers else ",".join(map(str, layers))
                extra["kv_inproc"] = 0 if pr.get("override_mp") else 1
    sig = _signature(cell, layers)
    ctx.metrics(signature=sig, cell=cell, layers=layers)
    summaries, collapsed, model, copied = {}, False, None, {}
    skip_log = ctx.work / "skip_log.jsonl"
    for b in _benches(ctx.cfg, cell):
        ppath, n = X._problems(ctx, b, ev["limit"].get(b))
        out = ctx.results / f"{b}.jsonl"
        if len(UnitStore(out).done()) < n:
            twin, f = _find_twin(ctx, sig, b, n)
            if twin:
                X._copy_lines(f, out)
                copied[b] = twin
                ctx.log(f"{b}: 같은 설정의 {twin} 결과를 복사")
        if len(UnitStore(out).done()) < n:
            model = model or _ensure_weights(ctx, cell["weights"])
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
        if summaries[b]["acc"] < k["collapse_min_acc"]:
            collapsed = True
            ctx.log(f"붕괴 규칙: {b} 정확도 {summaries[b]['acc']:.1f}% < {k['collapse_min_acc']}% → 나머지 생략")
            break
    used = [json.loads(l)["used"] for l in open(skip_log, encoding="utf-8")] if skip_log.exists() else []
    if layers is not None and any(u != [str(x) for x in sorted(layers)] for u in used):
        raise RuntimeError(f"vLLM 이 다른 층 제외 목록을 썼음: 기대 {sorted(layers)}, 실제 {used[-1]}")
    ctx.metrics(summary=summaries, collapsed=collapsed, skip_used=used[-1] if used else None, copied_from=copied)
    return {"collapsed": collapsed, **{b: round(s["acc"], 1) for b, s in summaries.items()}}


def capacity(ctx):
    """capacity_tier 셀들의 서로 다른 KV 설정마다 vLLM 용량(동시 32k 시퀀스 수)과 처리량을 잰다(BF16 가중치)."""
    k, ev = _k(ctx.cfg), X._ev(ctx)
    pr, skips, res = _probe(ctx), _skips(ctx), {}
    seen = set()
    for c in cells(ctx.cfg):
        if c["tier"] != k["capacity_tier"] or c["weights"] != "bf16":
            continue
        layers = None if c["skip"] in ("-", "default") else skips.get("bf16", {}).get(c["skip"])
        sig = json.dumps([c["kv"], None if layers is None else sorted(layers)])
        if sig in seen or (c["kv"] not in ("bf16",) and not pr.get("supported", {}).get(c["kv"])):
            continue
        seen.add(sig)
        out = ctx.results / f"{c['name']}.json"
        if not out.exists():
            extra = {}
            if c["kv"] != "bf16":
                extra["kv_cache_dtype"] = c["kv"]
            if layers is not None:
                extra["kv_skip_layers"] = "none" if not layers else ",".join(map(str, layers))
                extra["kv_inproc"] = 0 if pr.get("override_mp") else 1
            ctx.step(f"용량·처리량: {c['name']}")
            X._worker(ctx, "capacity", ctx.cfg["model"], out, max_model_len=ev["max_tokens"] + 2048,
                      gpu_util=ev["gpu_util"], **extra)
        res[c["name"]] = read_json(out)
    rows = [[n, r.get("kv_tokens"), r.get("max_concurrency_32k"), r.get("tok_s_b1"), r.get("tok_s_b64"),
             r.get("tok_s_b256"), r.get("tok_s_long_b16")] for n, r in res.items()]
    ctx.table(["Config", "KV tokens", "Max 32k seqs", "tok/s b1", "tok/s b64", "tok/s b256", "tok/s long b16"], rows,
              "capacity", "Measured KV capacity and throughput on one GPU (vLLM).", fmt="{:.1f}")
    ctx.metrics(capacity=res)
    return {"configs": len(res)}


# ---------------------------------------------------------------- 종합

def _cell_data(results_dir, cfg):
    out = {}
    for c in cells(cfg):
        d = results_dir / f"c_{c['name']}"
        recs = {b: A.load(d / f"{b}.jsonl") for b in _benches(cfg, c)}
        if any(recs.values()):
            out[c["name"]] = {"cell": c, "recs": recs}
    return out


def _group(data, name):
    """셀 이름 또는 시드 그룹(예: bf16__3bit__rand-4 → rand-4-s0, -s1, ... 의 샘플을 합침)."""
    if name in data:
        return data[name]["recs"]
    members = [v["recs"] for n, v in data.items() if n.startswith(name + "-s") and n[len(name) + 2:].isdigit()]
    if not members:
        return None
    benches = set.intersection(*(set(b for b, r in m.items() if r) for m in members))
    return {b: A.merge_samples(*(m[b] for m in members)) for b in benches}


def collect(results_dir, cfg):
    data = _cell_data(Path(results_dir), cfg)
    sets = cfg["sets"]
    out = {"cells": {}, "contrasts": {}}
    for name, v in data.items():
        row = {}
        for s, benches in sets.items():
            got = {b: v["recs"][b] for b in benches if v["recs"].get(b)}
            if len(got) == len(benches):
                row[s] = {"macro": 100 * A.macro(got), "per_bench": {b: A.summary(r) for b, r in got.items()}}
        out["cells"][name] = {"cell": v["cell"], "sets": row}
    pvals = {}
    for a, b, s in [(*c, "test") if len(c) == 2 else c for c in cfg.get("contrasts", [])]:
        ga, gb = _group(data, a), _group(data, b)
        if not ga or not gb:
            continue
        sa = {x: ga[x] for x in sets[s] if ga.get(x)}
        sb = {x: gb[x] for x in sets[s] if gb.get(x)}
        if len(sa) < len(sets[s]) or len(sb) < len(sets[s]):
            continue
        key = f"{a} vs {b} [{s}]"
        r = A.paired_macro(sa, sb, "ok")
        out["contrasts"][key] = {"acc": r, "per_bench": {x: A.paired(sa[x], sb[x], "ok") for x in sets[s]}}
        pvals[key] = r["p"]
    for key, p in A.holm(pvals).items():
        out["contrasts"][key]["p_holm"] = p
    return out


def report(ctx):
    from .. import fork as K

    res = collect(ctx.paths.results, ctx.cfg)
    sets, skips = ctx.cfg["sets"], _skips(ctx)
    try:
        from transformers import AutoConfig

        hf = AutoConfig.from_pretrained(ctx.cfg["model"])
    except Exception as e:  # noqa: BLE001
        hf = None
        ctx.log(f"모델 설정을 못 읽어 메모리 열 생략: {e!r}")
    default_skip = _probe(ctx).get("default_skip", {})

    def kv_gib(c):
        if hf is None:
            return None
        kv = c["kv"]
        if kv in ("bf16", "fp8"):
            return K.kv_bytes_per_token(hf, kv) * 32768 / 2**30
        layers = skips.get(c["weights"], {}).get(c["skip"]) if c["skip"] not in ("-", "default") else \
            [int(x) for x in (default_skip.get(kv) or [])]
        return K.kv_bytes_per_token(hf, kv, layers or []) * 32768 / 2**30

    for s, benches in sets.items():
        rows = []
        for name, v in res["cells"].items():
            if s not in v["sets"]:
                continue
            pb = v["sets"][s]["per_bench"]
            rows.append([name] + [pb[b]["acc"] for b in benches] + [v["sets"][s]["macro"], kv_gib(v["cell"])])
        if rows:
            ctx.table(["Cell"] + benches + ["Average", "KV GiB @32k"], rows, f"table_{s}",
                      f"Accuracy (%) on the {s} set; Average is the mean over benchmarks. KV memory per 32k-token sequence.")
    crow = [[k, S._fmt_ci(v["acc"], 100), f"{v['acc']['p']:.3f}", f"{v['p_holm']:.3f}"] for k, v in res["contrasts"].items()]
    if crow:
        ctx.table(["Contrast", "dAvg (pt)", "p", "p (Holm)"], crow, "contrasts",
                  "Pre-registered contrasts: benchmark-stratified paired bootstrap of the average, Holm-corrected.")
    # Pareto: 시험 집합 평균 vs KV 메모리
    pts = [(v["cell"], v["sets"]["test"]["macro"], kv_gib(v["cell"])) for v in res["cells"].values()
           if "test" in v["sets"] and kv_gib(v["cell"]) is not None and v["cell"]["weights"] == "bf16"]
    if pts:
        plt = X._plt()
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        series = {}
        for c, acc, mem in pts:
            head = c["skip"].split(":")[0] if c["skip"] not in ("-",) else c["kv"]
            series.setdefault(head, []).append((mem, acc))
        for head, xy in sorted(series.items()):
            xy.sort()
            ax.plot([x for x, _ in xy], [y for _, y in xy], marker="o", ms=3.5, lw=1, label=head)
        ax.set_xlabel("KV cache per 32k-token sequence (GiB)")
        ax.set_ylabel("Test average accuracy (%)")
        ax.legend(frameon=False, fontsize=6.5, ncol=2)
        ctx.figure(fig, "pareto", "Accuracy versus KV-cache memory (BF16 weights).")
    ctx.metrics(**res)
    return {"cells": len(res["cells"]), "contrasts": len(res["contrasts"])}


# ---------------------------------------------------------------- 단계 목록

def specs(cfg):
    cs = cells(cfg)
    if not cs:
        raise ValueError("grid 가 비어 있음")
    for c in cs:
        for b in _benches(cfg, c):
            if b not in cfg["eval"]["benchmarks"]:
                raise ValueError(f"셀 {c['name']}: eval.benchmarks 에 없는 벤치마크 {b}")
    out = [StageSpec("env", "환경 점검", X.env, 2),
           StageSpec("probe", "KV 지원·플러그인 점검", probe, 15, ["env"]),
           StageSpec("calib", "calibration 창", calib, 60, ["env"])]
    ws = sorted({c["weights"] for c in cs if _wkey(cfg, c["weights"])})
    for w in ws:
        out.append(StageSpec(f"w_{w}", f"가중치 {w}", lambda ctx, w=w: weights(ctx, w), 40, ["calib"]))
    profs = _profiles_needed(cfg)
    for w, kind in profs:
        req = ["calib"] + ([f"w_{w}"] if w in ws else [])
        out.append(StageSpec(f"prof_{w}_{kind}", f"KV 프로필 {w}/{kind}", lambda ctx, w=w, kind=kind: profile(ctx, w, kind),
                             20, req))
    out.append(StageSpec("select", "층 선택·분석", select, 5, ["calib"] + [f"prof_{w}_{kind}" for w, kind in profs]))
    cap_after = max((c["priority"] for c in cs if c["tier"] == _k(cfg)["capacity_tier"]), default=None)
    for c in cs:
        req = ["select"] + (["probe"] if c["kv"] != "bf16" else []) + ([f"w_{c['weights']}"] if c["weights"] in ws else [])
        est = _k(cfg).get("cell_est_minutes", {}).get(c["kv"], 300)  # 세션 시간 상한 판단에 쓰는 셀 예상 시간(KV 종류별)
        out.append(StageSpec(f"c_{c['name']}", f"셀 {c['name']}", lambda ctx, c=c: eval_cell(ctx, c), est, req))
        if cap_after is not None and c is [x for x in cs if x["priority"] <= cap_after][-1]:
            out.append(StageSpec("capacity", "용량·처리량", capacity, 60, ["select", "probe"]))
    out.append(StageSpec("report", "종합 (표·대비·Pareto·효율)", report, 3, ["select"]))
    return out
