"""셀 평가: vLLM 으로 생성하고 샘플마다 results/acl/<model>/<cell>.jsonl 에 한 줄씩 바로 기록한다.

resume: (cell, problem_id, sample_idx) 가 이미 있으면 건너뛴다. seed = cells.sample_seed(cell, problem_id, sample_idx).
"""
import os
import subprocess
import time

from . import data, loops, prompts, quantize, scoring, store
from .cells import ROOT, axes, parse, tier_cells


def env_info():
    info = {"git_commit": None, "vllm_version": None, "transformers_version": None, "gpu_name": None}
    try:
        info["git_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                            text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    for mod, key in (("vllm", "vllm_version"), ("transformers", "transformers_version")):
        try:
            info[key] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    try:
        import torch

        info["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        pass
    return info


def sampling_kwargs(cell, sample_idx, problem_id):
    sp, _ = cell.sampling()
    return {"n": 1, "temperature": sp["temperature"], "top_p": sp["top_p"], "top_k": sp["top_k"],
            "max_tokens": axes()["max_tokens"], "seed": _seed(cell, problem_id, sample_idx)}


def _seed(cell, problem_id, sample_idx):
    from .cells import sample_seed

    return sample_seed(cell.id, problem_id, sample_idx)


def pending(cell, problems, records):
    _, n = cell.sampling()
    return store.todo(cell.id, problems, n, records)


def make_record(cell, problem, sample_idx, text, n_tokens, truncated, wall, env, token_ids=None):
    """token_ids 가 있으면 루프 특징(loops.loop_features)을 넣고 text_saved=True 로 표시한다(Deviation 1 이후 레코드)."""
    sc = scoring.score(text, truncated, problem["answer"])
    extra = {}
    if token_ids is not None:
        extra = {**loops.loop_features(token_ids), "text_saved": True}
    return {"cell": cell.id, "model": cell.model, "problem_id": problem["id"], "benchmark": problem["benchmark"],
            "sample_idx": sample_idx, "seed": _seed(cell, problem["id"], sample_idx),
            "prompt_hash": prompts.prompt_hash(prompts.render(cell.model, problem["problem"])),
            "n_gen_tokens": n_tokens, "truncated": bool(truncated), "has_think_end": sc["has_think_end"],
            "final_answer": sc["final_answer"], "correct": sc["correct"],
            "reasoning_candidates_correct": sc["reasoning_candidates_correct"],
            "n_reasoning_candidates": sc["n_reasoning_candidates"], **env, **extra, "wall_time_s": round(wall, 2)}


def batch_invariant_available():
    """vLLM 에 batch-invariant(결정적) 실행 환경변수가 있는지. 없거나 확인 불가면 False."""
    try:
        import vllm.envs as venvs

        names = getattr(venvs, "environment_variables", {})
        return "VLLM_BATCH_INVARIANT" in names
    except Exception:  # noqa: BLE001
        return False


def engine_options(cell, log=print):
    """디코딩별 엔진 설정. 반환 (LLM kwargs, 기록용 dict).
    - max_num_seqs: axes.yaml decoding.<key>.engine.max_num_seqs 로 고정(A100 의 vLLM 기본값 256; greedy2 는 그 절반 128).
      GPU 종류에 따라 vLLM 기본값이 달라지는 것(H100 1024)을 막는다.
    - batch-invariant: 기본 끔(decision_log 2026-12-18). ACL_BATCH_INVARIANT=1 이면 temperature 0 셀에서 켠다.
      켜기로 했는데 vLLM 에 옵션이 없거나 엔진 생성이 실패하면 조용히 끄지 않고 멈춘다(한 셀 안에 설정이 섞이지 않게)."""
    sp, _ = cell.sampling()
    eng = axes()["decoding"][cell.decoding].get("engine") or {}
    kw, info = {}, {"batch_invariant": False, "max_num_seqs": None}
    if eng.get("max_num_seqs"):
        kw["max_num_seqs"] = int(eng["max_num_seqs"])
    if sp["temperature"] == 0 and os.environ.get("ACL_BATCH_INVARIANT", "0") == "1":
        if not batch_invariant_available():
            raise RuntimeError("ACL_BATCH_INVARIANT=1 인데 vLLM 에 VLLM_BATCH_INVARIANT 가 없음")
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
        info["batch_invariant"] = True
    return kw, info


def _engine_max_seqs(llm):
    for path in ("llm_engine.vllm_config.scheduler_config.max_num_seqs", "llm_engine.scheduler_config.max_num_seqs"):
        obj = llm
        try:
            for a in path.split("."):
                obj = getattr(obj, a)
            return int(obj)
        except Exception:  # noqa: BLE001
            continue
    return None


def open_engine(cell, model_path, log=print):
    """셀 설정으로 vLLM 엔진을 연다. 반환 (llm, tokenizer, 레코드용 env)."""
    from vllm import LLM

    ax = axes()
    ekw, einfo = engine_options(cell, log=log)
    base_kw = dict(model=model_path, tokenizer=cell.hf_id(), dtype="bfloat16", seed=0, max_model_len=ax["max_model_len"],
                   gpu_memory_utilization=float(os.environ.get("ACL_GPU_UTIL", 0.9)), enable_prefix_caching=True)
    llm = LLM(**base_kw, **ekw)
    einfo["max_num_seqs"] = _engine_max_seqs(llm)
    log(f"[eval] {cell.id}: batch_invariant={einfo['batch_invariant']} max_num_seqs={einfo['max_num_seqs']}")
    tok = llm.get_tokenizer()
    prompts.verify_against_tokenizer(cell.model, tok)
    return llm, tok, {**env_info(), **einfo}


SMOKE_MODELS = ("q4h", "r1q1", "q3r1")
SMOKE_N = 10
SMOKE_MAX_ERR = 0.05


def format_check(text, truncated):
    """스모크 형식 검사(담당자 결정 B9). 잘린 출력은 형식 오류로 세지 않고 따로 센다(길이 상한은 형식 문제가 아님).
    형식 오류 = 잘리지 않았는데 </think> 가 없거나, </think> 뒤에 \\boxed{} 가 없음."""
    has_end = scoring.THINK_END in text
    post = text.split(scoring.THINK_END)[-1] if has_end else ""
    has_box = bool(scoring.all_boxed(post))
    return {"has_think_end": has_end, "has_boxed": has_box, "format_error": (not truncated) and not (has_end and has_box)}


def smoke_path(model):
    return store.results_dir() / "_smoke" / f"{model}.json"


def smoke_summary(rows):
    n = len(rows)
    err = sum(r["format_error"] for r in rows)
    return {"n": n, "format_errors": err, "format_error_rate": err / n if n else None,
            "truncated": sum(r["truncated"] for r in rows), "max_rate": SMOKE_MAX_ERR,
            "passed": n > 0 and err / n <= SMOKE_MAX_ERR}


def smoke(model, force=False, log=print):
    """새 모델의 본 셀 전 GPU 스모크(B9): BF16 samp 설정, MATH-500 앞 10문제 × 1샘플.
    결과(정답 여부는 기록하지 않음)는 results/acl/_smoke/<model>.json(l). 통과하면 True."""
    import json

    from vllm import SamplingParams

    from .generate import run_requests

    out = smoke_path(model)
    if out.exists() and not force:
        res = json.loads(out.read_text())
        log(f"[smoke] {model}: 이전 결과 사용 → {'통과' if res['passed'] else '실패'} ({out})")
        return res["passed"]
    cell = parse(f"{model}__bf16__none__samp__math500")
    probs = data.load_benchmark("math500")[:SMOKE_N]
    llm, tok, env = open_engine(cell, cell.hf_id(), log)
    reqs = [(f"{p['id']}#0", prompts.prompt_ids(model, p["problem"], tok), SamplingParams(**sampling_kwargs(cell, 0, p["id"])), p)
            for p in probs]
    rows, tpath = [], store.text_path(cell).with_name(f"_smoke_{model}.jsonl")

    def finish(rid, o, p, wall):
        trunc = o.finish_reason == "length"
        store.append_text(tpath, cell.id, p["id"], 0, o.text)
        rows.append({"problem_id": p["id"], "n_gen_tokens": len(o.token_ids), "truncated": trunc, **format_check(o.text, trunc)})

    run_requests(llm, reqs, finish, log=log)
    del llm
    res = {"model": model, "cell_settings": cell.id, **smoke_summary(rows), "vllm_version": env["vllm_version"],
           "gpu_name": env["gpu_name"], "git_commit": env["git_commit"], "rows": sorted(rows, key=lambda r: r["problem_id"])}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    log(f"[smoke] {model}: 형식 오류 {res['format_errors']}/{res['n']}, 잘림 {res['truncated']} → "
        f"{'통과' if res['passed'] else '실패 (이 모델 셀 중단, 보고)'}")
    return res["passed"]


def run_cell(cell_id, limit=None, out_path=None, log=print, sync=True):
    """셀 하나를 끝까지(또는 limit 문제까지) 돌린다. 반환: (기록된 샘플 수, 예정 샘플 수)."""
    from vllm import SamplingParams

    from .generate import run_requests

    cell = parse(cell_id)
    problems = data.load_benchmark(cell.bench)
    if limit:
        problems = problems[:limit]
    path = out_path or store.cell_path(cell)
    _, n = cell.sampling()
    total = len(problems) * n
    with store.Lock(f"eval__{cell.id}"):
        todo = pending(cell, problems, store.read(path))
        log(f"[eval] {cell.id}: {total - len(todo)}/{total} 완료, {len(todo)} 남음")
        if todo:
            with store.Lock(f"quant__{cell.prefix}"):
                model = quantize.ensure(cell, log=log)
            llm, tok, env = open_engine(cell, model, log)
            tpath = store.text_path(cell)
            ids = {p["id"]: prompts.prompt_ids(cell.model, p["problem"], tok) for p, _ in todo}
            reqs = [(f"{p['id']}#{k}", ids[p["id"]], SamplingParams(**sampling_kwargs(cell, k, p["id"])), (p, k))
                    for p, k in todo]

            def finish(rid, out, meta, wall):
                p, k = meta
                store.append_text(tpath, cell.id, p["id"], k, out.text)
                store.append(path, make_record(cell, p, k, out.text, len(out.token_ids), out.finish_reason == "length",
                                               wall, env, token_ids=out.token_ids))

            run_requests(llm, reqs, finish, log=log)
            del llm
        done = total - len(pending(cell, problems, store.read(path)))
    log(f"[eval] {cell.id}: {done}/{total}")
    if sync and done == total and not limit and os.environ.get("ACL_SYNC", "1") == "1":
        sync_results(cell.id, log)
    return done, total


def sync_results(label, log=print):
    script = ROOT / "runpod" / "sync.sh"
    r = subprocess.run(["bash", str(script), label], cwd=ROOT, capture_output=True, text=True)
    log((r.stdout + r.stderr).strip()[-500:])


def steps(tier, model):
    """launch.sh 가 돌릴 순서. 각 줄 = run_acl.py 인자.
    셀 순서(plan.yaml = 우선순위 순)대로, 각 평가 바로 앞에 그 셀에 필요한 calibration·양자화를 (처음 한 번만) 넣는다.
    그래서 뒤쪽(먼저 잘릴) 셀의 calibration 이 앞쪽 셀 평가를 늦추지 않는다(담당자 결정 B7, 2026-12-18 변경)."""
    if model and "," in model:  # 모델마다 차례로
        return [st for m in model.split(",") for st in steps(tier, m)]
    out, seen = [], set()
    for c in tier_cells(tier, model):
        q = c.quant()
        if q.get("source"):
            sd = q.get("seed", 0)
            key = ("calib", c.model, q["source"], sd)
            if key not in seen:
                seen.add(key)
                out.append(["calib", c.model, q["source"]] + (["--seed", str(sd)] if sd else []))
        if not c.is_bf16 and ("quant", c.prefix) not in seen:
            seen.add(("quant", c.prefix))
            out.append(["quant", c.id])
        out.append(["eval", c.id])
    return out


def pilot(log=print, n_problems=10):
    """처리량 파일럿: q4b BF16, AIME 10문제 × 1샘플. 결과는 results/acl/pilot/ (본 결과와 분리)."""
    import json

    from vllm import LLM, SamplingParams

    from .generate import run_requests

    cell = parse("q4b__bf16__none__samp__aime")
    probs = data.load_benchmark("aime")[:n_problems]
    env = env_info()
    gpu = (env["gpu_name"] or "unknown").replace(" ", "_")
    ax = axes()
    llm = LLM(model=cell.hf_id(), dtype="bfloat16", seed=0, max_model_len=ax["max_model_len"],
              gpu_memory_utilization=0.9, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    prompts.verify_against_tokenizer("q4b", tok)
    reqs = [(f"{p['id']}#0", prompts.prompt_ids("q4b", p["problem"], tok), SamplingParams(**sampling_kwargs(cell, 0, p["id"])),
             p) for p in probs]
    out_path = ROOT / "results" / "acl" / "pilot" / f"pilot_{gpu}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.unlink(missing_ok=True)
    toks = []

    def finish(rid, out, p, wall):
        toks.append(len(out.token_ids))
        store.append(out_path, make_record(cell, p, 0, out.text, len(out.token_ids), out.finish_reason == "length", wall,
                                           env))

    t0 = time.time()
    run_requests(llm, reqs, finish, log=log)
    dt = time.time() - t0
    res = {"gpu": env["gpu_name"], "n": len(toks), "tokens": sum(toks), "seconds": dt, "tok_s": sum(toks) / dt,
           "mean_tok": sum(toks) / len(toks)}
    (out_path.with_suffix(".json")).write_text(json.dumps(res, indent=1))
    append_timing(res, env)
    return res


def estimate_hours(res, cells=None):
    """셀당 예상 시간(시간): 요청 수 × 파일럿 평균 토큰 / 파일럿 처리량. 파일럿은 동시 요청이 10개뿐이라
    실제(수백 개 동시)보다 처리량이 낮게 잡히므로 상한에 가까운 보수적 추정이다."""
    cells = cells or tier_cells("all")
    out = {}
    for c in cells:
        _, n = c.sampling()
        n_prob = sum(data.EXPECTED[b] for b in axes()["benchmarks"][c.bench])
        out[c.id] = n_prob * n * res["mean_tok"] / res["tok_s"] / 3600
    return out


def append_timing(res, env):
    est = estimate_hours(res)
    path = ROOT / "docs" / "runpod_timing.md"
    if not path.exists():
        path.write_text("# RunPod 처리량 파일럿\n\n`runpod/timing_pilot.sh` 가 실행마다 아래에 한 절씩 추가한다. "
                        "q4b BF16, AIME 10문제 × 1샘플, samp 설정.\n", encoding="utf-8")
    by_tier = {t: sum(est[c.id] for c in tier_cells(t)) for t in ("P0", "P1", "P2")}
    lines = [f"\n## {time.strftime('%Y-%m-%d %H:%M')} · {res['gpu']}\n",
             f"- 처리량 {res['tok_s']:.0f} tok/s (생성 {res['tokens']:,} 토큰 / {res['seconds']:.0f}초), 평균 {res['mean_tok']:.0f} 토큰/샘플",
             f"- vLLM {env['vllm_version']}, transformers {env['transformers_version']}, commit {str(env['git_commit'])[:8]}",
             f"- 보수적 예상(파일럿 처리량 기준, 실제는 동시 요청이 많아 더 빠름): P0 {by_tier['P0']:.1f}h, P1 {by_tier['P1']:.1f}h, P2 {by_tier['P2']:.1f}h",
             "", "| 셀 | 예상(h) |", "|---|---|"] + [f"| `{k}` | {v:.2f} |" for k, v in est.items()]
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def status(model=None):
    """셀별 진행률 표 (GPU 불필요): 완료 샘플/예정, 정확도, 마지막 기록 시각, 잡힌 lock, 파일럿 진행."""
    import datetime

    from .cells import tier_cells

    tiers = {}
    for t in ("P0", "P1", "P2", "P1_fallback"):
        for c in tier_cells(t, model):
            tiers.setdefault(c.id, (t, c))
    lines = [f"{'tier':<12} {'cell':<36} {'done':>11} {'acc':>6}  last write"]
    tot_done = tot_exp = 0
    for cid, (t, c) in tiers.items():
        path = store.cell_path(c)
        recs = [r for r in store.read(path) if r.get("cell") == cid]
        n = len({(r["problem_id"], r["sample_idx"]) for r in recs})
        _, k = c.sampling()
        exp = sum(data.EXPECTED[b] for b in axes()["benchmarks"][c.bench]) * k
        if t != "P1_fallback":
            tot_done, tot_exp = tot_done + n, tot_exp + exp
        acc = f"{100 * sum(r['correct'] for r in recs) / len(recs):.0f}%" if recs else "-"
        when = datetime.datetime.fromtimestamp(path.stat().st_mtime).strftime("%m-%d %H:%M") if path.exists() else "-"
        mark = "done" if n >= exp else ("RUN?" if n else "")
        lines.append(f"{t:<12} {cid:<36} {n:>5}/{exp:<5} {acc:>6}  {when} {mark}")
    lines.append(f"합계 (조건부 제외): {tot_done}/{tot_exp} 샘플 ({100 * tot_done / max(tot_exp, 1):.1f}%)")
    locks = sorted(p.name for p in store.lock_dir().glob("*.lock")) if store.lock_dir().exists() else []
    lines.append("잡힌 lock: " + (", ".join(locks) if locks else "없음"))
    for p in sorted((ROOT / "results" / "acl" / "pilot").glob("pilot_*.jsonl")):
        lines.append(f"파일럿 {p.name}: {len(store.read(p))}/10 완료")
    return "\n".join(lines)


def pretext(model, log=print):
    """Deviation 1 이전(텍스트 미저장) 레코드 정리. 완료된 셀은 그대로 둔다(재실행하지 않음, 루프 지표 없음).
    텍스트 없는 레코드로 시작했지만 끝나지 않은 셀은 results/acl/_pre_text/<model>/ 로 옮겨 보존하고 처음부터 다시 돌게 한다."""
    import shutil

    moved = []
    d = store.results_dir() / model
    for path in sorted(d.glob("*.jsonl")) if d.exists() else []:
        recs = store.read(path)
        if not recs or all(r.get("text_saved") for r in recs):
            continue
        try:
            cell = parse(path.stem)
        except ValueError:
            continue
        _, n = cell.sampling()
        exp = sum(data.EXPECTED[b] for b in axes()["benchmarks"][cell.bench]) * n
        if len({(r["problem_id"], r["sample_idx"]) for r in recs}) >= exp:
            log(f"[pretext] {cell.id}: 완료된 텍스트 미저장 셀 → 유지 (루프 지표 없음)")
            continue
        dst = store.results_dir() / "_pre_text" / model / path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst = dst.with_suffix(f".{int(time.time())}.jsonl")
        shutil.move(str(path), str(dst))
        moved.append((cell.id, len(recs), str(dst)))
        log(f"[pretext] {cell.id}: 미완료 {len(recs)}/{exp} 레코드 → {dst} (처음부터 다시 실행)")
    return moved
