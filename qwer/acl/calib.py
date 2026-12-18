"""calibration 궤적 생성과 창 추출 (v1 cl._gen / cl._windows 와 같은 절차).

궤적: 부분집합 256문제, n=1, 최대 16,384 토큰, temperature 0.6, top-p 0.95, top-k 없음, 모델 자신의 프롬프트 템플릿.
창:   문제 순서대로 tok(prompt + response, add_special_tokens=False) + [eos] 를 이은 스트림에서 random.Random(0) 으로
      128개 × 2,048 토큰 (qwer.stages.study._sample_windows).
저장: /workspace/calib/<model>/<source>/{traces.jsonl, windows.pt}, 그리고 재현용 창 사본 results/acl/calib/<model>_<source>.pt.
"""
import json
import shutil
import zlib
from pathlib import Path

from . import data, prompts
from .cells import ROOT, axes


def calib_dir(model, source):
    return data.work_dir() / "calib" / model / source


def windows_path(model, source):
    return calib_dir(model, source) / "windows.pt"


def repo_copy(model, source):
    return ROOT / "results" / "acl" / "calib" / f"{model}_{source}.pt"


def _publish(model, source, src):
    dst = repo_copy(model, source)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src != dst:
        shutil.copyfile(src, dst)


def ensure_windows(model, source, regenerate=False, log=print):
    """창 텐서 경로. 이미 있으면 그대로, 재사용 파일이 있으면 복사, 아니면 생성."""
    out = windows_path(model, source)
    if out.exists() and not regenerate:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    reuse = axes().get("reuse_windows", {}).get(f"{model}/{source}")
    if reuse and not regenerate:
        log(f"[calib] {model}/{source}: 기존 창 재사용 {reuse}")
        shutil.copyfile(ROOT / reuse, out)
        _publish(model, source, out)
        return out
    committed = repo_copy(model, source)
    if committed.exists() and not regenerate:  # 다른 Pod·이전 실행이 만든 창(git)
        log(f"[calib] {model}/{source}: git 의 창 사용 {committed}")
        shutil.copyfile(committed, out)
        return out
    if source == "wiki":
        _wiki_windows(model, out)
    else:
        _trace_windows(model, source, out, log)
    _publish(model, source, out)
    return out


def _tokenizer(model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(axes()["models"][model]["hf_id"])


def _wiki_windows(model, out):
    import torch
    from datasets import load_dataset

    from ..stages.study import _sample_windows

    cw = axes()["calib_windows"]
    repo, conf, split = axes()["calib_sources"]["wiki"]["dataset"]
    tok = _tokenizer(model)
    texts = [t for t in load_dataset(repo, conf, split=split)["text"] if t.strip()]
    stream = tok("\n\n".join(texts), add_special_tokens=False)["input_ids"]
    torch.save(_sample_windows(stream, cw["n_windows"], cw["seq_len"], cw["seed"], "WikiText"), out)


def generate_traces(model, source, log=print):
    """궤적 jsonl (문제당 한 줄: id, prompt, response, n_gen_tokens, truncated). 끊겨도 남은 문제부터."""
    from vllm import LLM, SamplingParams

    from .generate import run_requests

    cfg, ax = axes()["calib_sources"][source], axes()
    path = calib_dir(model, source) / "traces.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(path, encoding="utf-8")} if path.exists() else set()
    probs = data.load_subset(source)
    todo = [p for p in probs if p["id"] not in done]
    log(f"[calib] {model}/{source}: {len(done)}/{len(probs)} 완료, {len(todo)} 남음")
    if todo:
        llm = LLM(model=ax["models"][model]["hf_id"], dtype="bfloat16", seed=0,
                  max_model_len=cfg["max_tokens"] + 2048, gpu_memory_utilization=0.9, enable_prefix_caching=True)
        tok = llm.get_tokenizer()
        prompts.verify_against_tokenizer(model, tok)
        reqs = []
        for p in todo:
            sp = SamplingParams(n=1, temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"],
                                max_tokens=cfg["max_tokens"], seed=zlib.crc32(p["id"].encode()))  # v1 과 같은 seed 규칙
            reqs.append((p["id"], prompts.prompt_ids(model, p["problem"], tok), sp, p))

        def finish(rid, out, p, wall):
            rec = {"id": rid, "prompt": prompts.render(model, p["problem"]), "response": out.text,
                   "n_gen_tokens": len(out.token_ids), "truncated": out.finish_reason == "length"}
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        run_requests(llm, reqs, finish, log=log)
        del llm
    return path


def _trace_windows(model, source, out, log):
    import torch

    from ..stages.study import _sample_windows

    path = generate_traces(model, source, log)
    recs = {}
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        recs[r["id"]] = r
    ids = [it["id"] for it in data.subset_spec(source)["items"]]
    missing = [k for k in ids if k not in recs]
    if missing:
        raise RuntimeError(f"궤적에 없는 문제 {len(missing)}개: {missing[:3]}")
    tok = _tokenizer(model)
    stream = []
    for k in ids:
        stream += tok(recs[k]["prompt"] + recs[k]["response"], add_special_tokens=False)["input_ids"]
        stream.append(tok.eos_token_id)
    cw = axes()["calib_windows"]
    torch.save(_sample_windows(stream, cw["n_windows"], cw["seq_len"], cw["seed"], f"{model}/{source} 궤적"), out)
    log(f"[calib] {model}/{source}: 스트림 {len(stream):,} 토큰 → {out}")
