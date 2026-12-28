"""Deviation 4 (2026-12-28) 보정 소스: 보정 데이터의 형식·내용·작성자를 나눈다 (q4b 전용, docs/preregistration_acl.md 9절).

r1trace   : OpenR1-Math-220k(openr1 부분집합과 같은 revision)에 이미 들어 있는 DeepSeek-R1 궤적 generations[0].
            self 와 같은 문제 순서, 같은 q4b 프롬프트(chat 템플릿 + "<think>\\n"). 응답 맨 앞 "<think>" 는 뺀다. 작성자만 다르다.
human     : 같은 데이터셋의 참고 해설(solution 열, NuminaMath-1.5). "문제\\n\\n해설" 평문, chat 템플릿·<think> 없음.
wikithink : self 와 같은 문제·같은 q4b 프롬프트에서 응답 자리를 WikiText-2 토큰으로 채운다. 문제별 응답 길이 = v1 self 궤적
            길이(results/qwen3-4b_cl/fp_traces/fp.jsonl 의 ntok). 잘리지 않은 궤적은 응답의 90% 지점에 "\\n</think>\\n\\n" 을 넣는다.
            WikiText 토큰은 _wiki_windows 와 같은 스트림에서 차례로(끝에 닿으면 처음으로) 가져온다.
selfchat  : 수학이 아닌 프롬프트(UltraChat 첫 턴, configs/subsets/ultrachat_1024.json)에 대한 q4b 자신의 궤적.
            프롬프트는 사용자 메시지 그대로(PROMPT_SUFFIX 없음), 생성 설정은 openr1 궤적과 같다(calib_sources.selfchat).

창: 항목을 정해진 순서로 이어 붙이되(항목 = 토큰 + eos) 최소 min_items 항목이면서 스트림이 min_tokens 이상이 될 때까지 쓴다
    (openr1 부분집합 256문제를 먼저 쓰고, 모자라면 같은 순열 순서로 다음 문제를 더한다). 그다음은 기존과 같은
    _sample_windows(128 × 2048, 시드 = calib_windows.seed + draw). 쓴 항목 목록은 results/acl/calib/q4b_<source>.json 에 남긴다.
draw s > 0: 창 시드 s. selfchat 은 궤적 샘플링 시드도 crc32(id) + s (self 반복과 같은 규칙), wikithink 는 WikiText 시작 위치를
    (s × 1,000,003) mod 스트림 길이로 옮긴다. r1trace·human 은 창만 바뀐다(데이터셋의 같은 텍스트).
"""
import json
import zlib

from . import data, prompts, store
from .cells import ROOT, axes

SOURCES = ("r1trace", "human", "wikithink", "selfchat")
END_THINK = "\n</think>\n\n"
WIKI_SHIFT = 1_000_003


def cfg(source):
    return axes()["calib_sources"][source]


def strip_think(gen):
    """R1 궤적 맨 앞의 "<think>" (와 바로 뒤 개행 하나)를 뺀다. q4b 프롬프트가 이미 "<think>\\n" 로 끝나기 때문."""
    s = gen.lstrip()
    if s.startswith("<think>"):
        s = s[len("<think>"):]
        if s.startswith("\n"):
            s = s[1:]
        return s
    return gen


def build_stream(segments, min_items, min_tokens, what):
    """segments = (id, 토큰 목록) 이터레이터. 두 조건을 모두 채울 때까지 이어 붙인다. 반환 (stream, 쓴 id 목록)."""
    stream, used = [], []
    for sid, ids in segments:
        stream += ids
        used.append(sid)
        if len(used) >= min_items and len(stream) >= min_tokens:
            return stream, used
    raise RuntimeError(f"{what}: 항목 {len(used)}개, 토큰 {len(stream):,}개로 조건(항목 ≥ {min_items}, 토큰 ≥ {min_tokens:,})을 못 채움")


def wiki_chunks(wiki, lengths, start=0):
    """WikiText 토큰 스트림에서 길이 목록대로 차례로 자른 조각(끝에 닿으면 처음부터)."""
    n, pos, out = len(wiki), start % len(wiki), []
    for k in lengths:
        piece = []
        while len(piece) < k:
            take = min(k - len(piece), n - pos)
            piece += wiki[pos:pos + take]
            pos = (pos + take) % n
        out.append(piece)
    return out


def wikithink_segments(problems, lengths, wiki, tok, start=0, think_frac=0.9):
    """problems = [(id, 문제)], lengths = {id: (ntok, truncated)}. 항목 = q4b 프롬프트 + WikiText(+ </think>) + eos."""
    end_ids = tok(END_THINK, add_special_tokens=False)["input_ids"]
    sizes = []
    for pid, _ in problems:
        n, trunc = lengths[pid]
        sizes += [n] if trunc else [int(think_frac * n), n - int(think_frac * n)]
    chunks = iter(wiki_chunks(wiki, sizes, start))
    for pid, prob in problems:
        n, trunc = lengths[pid]
        ids = tok(prompts.render("q4b", prob), add_special_tokens=False)["input_ids"]
        ids += next(chunks) if trunc else next(chunks) + end_ids + next(chunks)
        yield pid, ids + [tok.eos_token_id]


def text_segments(items, tok):
    """items = (id, 텍스트). 항목 = 토큰 + eos (calib._trace_windows 와 같은 규칙)."""
    for sid, text in items:
        yield sid, tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]


# ---------------------------------------------------------------- 데이터

def openr1_order(spec, n_rows, perm, ok):
    """openr1 부분집합 순서(id = 순열 위치) 다음에 같은 순열에서 ok(row) 인 행을 잇는다. 반환 (id, row) 이터레이터.
    부분집합 행이 순열과 맞지 않으면 멈춘다(데이터셋 revision 이 바뀐 경우)."""
    last = -1
    for it in spec["items"]:
        pos = int(it["id"].rsplit("-", 1)[1])
        if int(perm[pos]) != it["row"]:
            raise data.SourceError(f"{it['id']}: 순열 위치의 행 {int(perm[pos])} != 부분집합 행 {it['row']}")
        last = max(last, pos)
        yield it["id"], it["row"]
    for pos in range(last + 1, n_rows):
        if ok(int(perm[pos])):
            yield f"openr1_math-{pos}", int(perm[pos])


def _openr1(field):
    """(id, 문제, 텍스트) 이터레이터: field = 'generations' (R1 궤적) 또는 'solution' (참고 해설)."""
    import numpy as np
    from datasets import load_dataset

    spec = data.subset_spec("openr1")
    ds = load_dataset(spec["dataset"], spec["config"], split=spec["split"], revision=spec["revision"])
    if len(ds) != spec["n_rows"]:
        raise data.SourceError(f"{spec['dataset']}: 행 수 {len(ds)} != {spec['n_rows']}")
    ds = ds.select_columns(["problem", "answer", field])
    perm = np.random.default_rng(0).permutation(spec["n_rows"])

    def text_of(r):
        v = r[field]
        if field == "generations":
            v = v[0] if v else ""
        return (v or "").strip()

    def ok(row):
        r = ds[row]
        return bool(str(r["answer"]).strip()) and bool(text_of(r))

    core = {it["row"]: it for it in spec["items"]}
    for sid, row in openr1_order(spec, spec["n_rows"], perm, ok):
        r = ds[row]
        if row in core and data._sha1(r["problem"]) != core[row]["problem_sha1"]:
            raise data.SourceError(f"{sid}: 문제 해시 불일치")
        t = text_of(r)
        if not t:  # 부분집합 문제인데 해당 열이 비어 있으면 건너뛰고 기록에 남긴다
            continue
        yield sid, r["problem"], t


def r1trace_items():
    for sid, prob, gen in _openr1("generations"):
        yield sid, prompts.render("q4b", prob) + strip_think(gen)


def human_items():
    for sid, prob, sol in _openr1("solution"):
        yield sid, f"{prob.strip()}\n\n{sol}"


def self_lengths(path=None):
    """v1 self 궤적의 문제별 응답 길이 {id: (ntok, truncated)}."""
    path = path or ROOT / cfg("wikithink")["lengths"]
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        s = r["samples"][0]
        out[r["key"]] = (int(s["ntok"]), bool(s["trunc"]))
    return out


def chat_traces(model, seed=0, log=print):
    """selfchat 궤적 jsonl (항목당 한 줄: id, prompt, response, n_gen_tokens, truncated). 끊겨도 남은 항목부터."""
    from vllm import LLM, SamplingParams

    from . import calib
    from .generate import run_requests

    c = cfg("selfchat")
    path = calib.calib_dir(model, "selfchat", seed) / "traces.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in store.read(path) if "id" in r}
    items = data.load_subset("selfchat")
    todo = [p for p in items if p["id"] not in done]
    log(f"[calib] {model}/selfchat{'_s%d' % seed if seed else ''}: {len(done)}/{len(items)} 완료, {len(todo)} 남음")
    if todo:
        llm = LLM(model=axes()["models"][model]["hf_id"], dtype="bfloat16", seed=0, max_model_len=c["max_tokens"] + 2048,
                  gpu_memory_utilization=0.9, enable_prefix_caching=True)
        tok = llm.get_tokenizer()
        prompts.verify_against_tokenizer(model, tok)
        reqs = []
        for p in todo:
            sp = SamplingParams(n=1, temperature=c["temperature"], top_p=c["top_p"], top_k=c["top_k"],
                                max_tokens=c["max_tokens"], seed=zlib.crc32(p["id"].encode()) + seed)
            reqs.append((p["id"], tok(prompts.render_raw(model, p["problem"]), add_special_tokens=False)["input_ids"], sp, p))

        def finish(rid, out, p, wall):
            rec = {"id": rid, "prompt": prompts.render_raw(model, p["problem"]), "response": out.text,
                   "n_gen_tokens": len(out.token_ids), "truncated": out.finish_reason == "length"}
            store._append_line(path, json.dumps(rec, ensure_ascii=False))

        run_requests(llm, reqs, finish, log=log)
        del llm
    return path


def selfchat_items(model, seed=0, log=print):
    path = chat_traces(model, seed, log)
    recs = {}
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        recs[r["id"]] = r
    for it in data.subset_spec("selfchat")["items"]:
        if it["id"] not in recs:
            raise RuntimeError(f"selfchat 궤적에 없는 항목: {it['id']}")
        r = recs[it["id"]]
        yield it["id"], r["prompt"] + r["response"]


# ---------------------------------------------------------------- 창

def manifest_path(model, source, seed=0):
    from . import calib

    return calib.repo_copy(model, source, seed).with_suffix(".json")


def build(model, source, out, log=print, seed=0):
    """source 의 창을 out 에 저장하고 쓴 항목 목록을 manifest 로 남긴다."""
    import torch

    from . import calib
    from ..stages.study import _sample_windows

    if model != "q4b":
        raise ValueError(f"{source} 는 q4b 전용")
    c, cw = cfg(source), axes()["calib_windows"]
    tok = calib._tokenizer(model)
    min_items, min_tokens = c.get("min_items", 256), c.get("min_tokens", 1_000_000)
    extra = {}
    if source == "r1trace":
        segs = text_segments(r1trace_items(), tok)
    elif source == "human":
        segs = text_segments(human_items(), tok)
    elif source == "selfchat":
        segs = text_segments(selfchat_items(model, seed, log), tok)
    elif source == "wikithink":
        from datasets import load_dataset

        repo, conf, split = axes()["calib_sources"]["wiki"]["dataset"]
        texts = [t for t in load_dataset(repo, conf, split=split)["text"] if t.strip()]
        wiki = tok("\n\n".join(texts), add_special_tokens=False)["input_ids"]
        lengths = self_lengths()
        probs = [(p["id"], p["problem"]) for p in data.load_subset("openr1")]
        start = (seed * WIKI_SHIFT) % len(wiki)
        segs = wikithink_segments(probs, lengths, wiki, tok, start=start, think_frac=c.get("think_frac", 0.9))
        extra = {"wiki_tokens": len(wiki), "wiki_start": start}
    else:
        raise ValueError(source)
    tag = calib._tag(source, seed)
    stream, used = build_stream(segs, min_items, min_tokens, f"{model}/{tag}")
    torch.save(_sample_windows(stream, cw["n_windows"], cw["seq_len"], cw["seed"] + seed, f"{model}/{tag}"), out)
    man = {"model": model, "source": source, "seed": seed, "n_items": len(used), "stream_tokens": len(stream),
           "min_items": min_items, "min_tokens": min_tokens, "window_seed": cw["seed"] + seed, "ids": used, **extra}
    mp = manifest_path(model, source, seed)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"[calib] {model}/{tag}: 항목 {len(used)}개, 스트림 {len(stream):,} 토큰 → {out}")
    return out
