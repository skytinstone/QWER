"""calibration 궤적 생성과 창 추출 (v1 cl._gen / cl._windows 와 같은 절차).

궤적: 부분집합 256문제, n=1, 최대 16,384 토큰, temperature 0.6, top-p 0.95, top-k 없음, 모델 자신의 프롬프트 템플릿.
창:   문제 순서대로 tok(prompt + response, add_special_tokens=False) + [eos] 를 이은 스트림에서 random.Random(0) 으로
      128개 × 2,048 토큰 (calibinfl.stages.study._sample_windows).
저장: /workspace/calib/<model>/<source>/{traces.jsonl, windows.pt}, 그리고 재현용 창 사본 results/acl/calib/<model>_<source>.pt.
calibration 시드 s>0 (담당자 결정 B4): 폴더 <source>_s<s>, 궤적 샘플링 시드 crc32(id)+s, 창 추출 시드 s.
재사용 창(reuse_windows, v1 창)은 시드 0 에만 쓴다.
"""
import json
import shutil
import zlib
from pathlib import Path

from . import data, prompts, store
from .cells import ROOT, axes


def _tag(source, seed=0):
    return source if not seed else f"{source}_s{seed}"


def calib_dir(model, source, seed=0):
    return data.work_dir() / "calib" / model / _tag(source, seed)


def windows_path(model, source, seed=0):
    return calib_dir(model, source, seed) / "windows.pt"


def repo_copy(model, source, seed=0):
    return ROOT / "results" / "acl" / "calib" / f"{model}_{_tag(source, seed)}.pt"


def _publish(model, source, src, seed=0):
    dst = repo_copy(model, source, seed)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src != dst:
        shutil.copyfile(src, dst)


def ensure_windows(model, source, regenerate=False, log=print, seed=0):
    """창 텐서 경로. 이미 있으면 그대로, 재사용 파일이 있으면 복사(시드 0 만), 아니면 생성."""
    out = windows_path(model, source, seed)
    if out.exists() and not regenerate:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    reuse = None if seed else axes().get("reuse_windows", {}).get(f"{model}/{source}")
    if reuse and not regenerate:
        log(f"[calib] {model}/{source}: 기존 창 재사용 {reuse}")
        shutil.copyfile(ROOT / reuse, out)
        _publish(model, source, out)
        return out
    committed = repo_copy(model, source, seed)
    if committed.exists() and not regenerate:  # 다른 Pod·이전 실행이 만든 창(git)
        log(f"[calib] {model}/{source}: git 의 창 사용 {committed}")
        shutil.copyfile(committed, out)
        return out
    from . import calib4

    if source == "wiki":
        _wiki_windows(model, out, seed)
    elif source in calib4.SOURCES:  # Deviation 4 (2026-12-28): 형식·내용·작성자 분리
        calib4.build(model, source, out, log, seed)
    elif source.startswith("mix"):
        _mix_windows(model, source, out, log, seed)
    else:
        _trace_windows(model, source, out, log, seed)
    _publish(model, source, out, seed)
    return out


def mix_counts(source, n_windows):
    """mix<p>: WikiText 창 비율 p% (2차 확증 실험, Deviation 3). 반환 (WikiText 창 수, self 창 수)."""
    pct = int(source[3:])
    if not 0 < pct < 100 or (n_windows * pct) % 100:
        raise ValueError(f"혼합 비율이 창 수를 나누지 못함: {source}, {n_windows}")
    k = n_windows * pct // 100
    return k, n_windows - k


def _mix_windows(model, source, out, log, seed=0):
    """혼합 창 = 같은 시드의 WikiText 창 앞 k개 + self(openr1) 창 앞 n-k개. 두 창 모두 이미 무작위 추출이라
    앞에서부터 잘라도 무작위 부분집합이다. GPTQ 는 창 순서와 무관(Hessian 합)하다."""
    import torch

    wiki = torch.load(ensure_windows(model, "wiki", log=log, seed=seed))
    own = torch.load(ensure_windows(model, "openr1", log=log, seed=seed))
    k, m = mix_counts(source, len(wiki))
    if len(own) != len(wiki):
        raise RuntimeError(f"창 수가 다름: wiki {len(wiki)}, openr1 {len(own)}")
    torch.save(torch.cat([wiki[:k], own[:m]], 0), out)
    log(f"[calib] {model}/{_tag(source, seed)}: WikiText {k} + self {m} 창 → {out}")


def _tokenizer(model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(axes()["models"][model]["hf_id"])


def _wiki_windows(model, out, seed=0):
    import torch
    from datasets import load_dataset

    from ..stages.study import _sample_windows

    cw = axes()["calib_windows"]
    repo, conf, split = axes()["calib_sources"]["wiki"]["dataset"]
    tok = _tokenizer(model)
    texts = [t for t in load_dataset(repo, conf, split=split)["text"] if t.strip()]
    stream = tok("\n\n".join(texts), add_special_tokens=False)["input_ids"]
    torch.save(_sample_windows(stream, cw["n_windows"], cw["seq_len"], cw["seed"] + seed, "WikiText"), out)


def generate_traces(model, source, log=print, seed=0):
    """궤적 jsonl (문제당 한 줄: id, prompt, response, n_gen_tokens, truncated). 끊겨도 남은 문제부터."""
    from vllm import LLM, SamplingParams

    from .generate import run_requests

    cfg, ax = axes()["calib_sources"][source], axes()
    path = calib_dir(model, source, seed) / "traces.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in store.read(path) if "id" in r}  # 끊겨 깨진 마지막 줄은 건너뛴다
    probs = data.load_subset(source)
    todo = [p for p in probs if p["id"] not in done]
    log(f"[calib] {model}/{_tag(source, seed)}: {len(done)}/{len(probs)} 완료, {len(todo)} 남음")
    if todo:
        llm = LLM(model=ax["models"][model]["hf_id"], dtype="bfloat16", seed=0,
                  max_model_len=cfg["max_tokens"] + 2048, gpu_memory_utilization=0.9, enable_prefix_caching=True)
        tok = llm.get_tokenizer()
        prompts.verify_against_tokenizer(model, tok)
        reqs = []
        for p in todo:
            sp = SamplingParams(n=1, temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"],
                                max_tokens=cfg["max_tokens"], seed=zlib.crc32(p["id"].encode()) + seed)  # 시드 0 은 v1 과 같은 규칙
            reqs.append((p["id"], prompts.prompt_ids(model, p["problem"], tok), sp, p))

        def finish(rid, out, p, wall):
            rec = {"id": rid, "prompt": prompts.render(model, p["problem"]), "response": out.text,
                   "n_gen_tokens": len(out.token_ids), "truncated": out.finish_reason == "length"}
            store._append_line(path, json.dumps(rec, ensure_ascii=False))

        run_requests(llm, reqs, finish, log=log)
        del llm
    return path


def _trace_windows(model, source, out, log, seed=0):
    import torch

    from ..stages.study import _sample_windows

    path = generate_traces(model, source, log, seed)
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
    torch.save(_sample_windows(stream, cw["n_windows"], cw["seq_len"], cw["seed"] + seed, f"{model}/{source} 궤적"), out)
    log(f"[calib] {model}/{_tag(source, seed)}: 스트림 {len(stream):,} 토큰 → {out}")
