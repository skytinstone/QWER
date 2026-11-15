"""vLLM 생성·채점 작업자. 단계 프로세스가 모델마다 별도 프로세스로 띄운다(GPU 메모리를 확실히 돌려받기 위해).

문제 하나를 끝낼 때마다 결과를 jsonl 에 한 줄씩 쓰므로, 끊겨도 다음 실행은 남은 문제부터 한다.
    python -m qwer.eval_worker gen --model M --problems P.jsonl --out R.jsonl [--text-out T.jsonl] ...
    python -m qwer.eval_worker speed --model M --out S.json
"""
import argparse
import json
import os
import time
import zlib

from .grading import PROMPT_SUFFIX, final_answer, is_correct
from .runtime import UnitStore, atomic_write_json


def _turboquant(a):
    return bool(a.kv_cache_dtype) and a.kv_cache_dtype.startswith("turboquant")


def _patch_skip(a):
    """TurboQuant 의 경계층 보호 목록(압축하지 않을 층)을 --kv-skip-layers 로 바꾸고, 실제로 쓰인 목록을 기록한다.

    vLLM 은 TurboQuantConfig.get_boundary_skip_layers 로 앞뒤 층을 압축에서 뺀다. 이 함수를 감싸 바꾼다.
    엔진이 다른 프로세스에서 돌면 패치가 닿지 않으므로 main() 에서 VLLM_ENABLE_V1_MULTIPROCESSING=0 으로 둔다.
    기록 파일(QWER_SKIP_LOG)이 비어 있으면 패치가 쓰이지 않은 것이라 호출한 쪽이 실패로 판단한다.
    """
    log = os.environ.get("QWER_SKIP_LOG")
    try:
        from vllm.model_executor.layers.quantization import turboquant as tq

        orig = tq.TurboQuantConfig.get_boundary_skip_layers
    except (ImportError, AttributeError) as e:
        if a.kv_skip_layers:
            raise RuntimeError(f"TurboQuant 경계층 설정 지점을 찾지 못함: {e!r}")
        return
    override = None if not a.kv_skip_layers else [str(int(x)) for x in a.kv_skip_layers.split(",") if x != ""]

    def patched(*args, **kw):
        default = list(orig(*args, **kw))
        used = default if override is None else override
        if log:
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"default": default, "used": used}) + "\n")
        return used

    tq.TurboQuantConfig.get_boundary_skip_layers = staticmethod(patched)


def _llm(a):
    from vllm import LLM

    if _turboquant(a):
        _patch_skip(a)

    extra = {"kv_cache_dtype": a.kv_cache_dtype} if a.kv_cache_dtype else {}
    return LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, seed=0,
               gpu_memory_utilization=a.gpu_util, tensor_parallel_size=a.tp, enable_prefix_caching=True, **extra)


def gen(a):
    from vllm import SamplingParams

    problems = [json.loads(l) for l in open(a.problems, encoding="utf-8")]
    a.sp_kw = {}
    if a.logit_bias:
        with open(a.logit_bias, encoding="utf-8") as f:
            a.sp_kw["logit_bias"] = {int(k): float(v) for k, v in json.load(f).items()}
    store = UnitStore(a.out)
    texts = UnitStore(a.text_out) if a.text_out else None
    done = store.done()
    todo = [p for p in problems if p["id"] not in done]
    print(f"[worker] {len(done)}/{len(problems)} 완료됨, {len(todo)}개 남음", flush=True)
    if not todo:
        return
    llm = _llm(a)
    tok = llm.get_tokenizer()

    def finish(p, prompt, outputs):
        samples = []
        for s in outputs:
            trunc = s.finish_reason == "length"
            pred = final_answer(s.text, trunc)
            samples.append({"ok": is_correct(pred, p["answer"]), "ntok": len(s.token_ids),
                            "trunc": trunc, "pred": pred})
        if texts:
            texts.add(p["id"], prompt=prompt, responses=[s.text for s in outputs])
        store.add(p["id"], answer=p["answer"], samples=samples)

    if a.stream:
        try:
            _gen_stream(llm, tok, todo, a, finish)
            return
        except _StreamUnsupported as e:
            print(f"[worker] 연속 제출 불가({e}) → 묶음 방식으로", flush=True)
            done = store.done()
            todo = [p for p in todo if p["id"] not in done]
    for c in range(0, len(todo), a.chunk):
        batch = todo[c:c + a.chunk]
        prompts = [tok.apply_chat_template([{"role": "user", "content": p["problem"] + PROMPT_SUFFIX}],
                                           tokenize=False, add_generation_prompt=True) for p in batch]
        params = [SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                                 max_tokens=a.max_tokens, seed=zlib.crc32(p["id"].encode()), **a.sp_kw)
                  for p in batch]
        t0 = time.time()
        outs = llm.generate(prompts, params, use_tqdm=False)
        for p, prompt, o in zip(batch, prompts, outs):
            finish(p, prompt, o.outputs)
        print(f"[worker] {min(c + a.chunk, len(todo))}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


class _StreamUnsupported(Exception):
    pass


def _gen_stream(llm, tok, todo, a, finish):
    """모든 문제를 엔진에 한꺼번에 넣고, 끝나는 문제부터 바로 저장한다.

    묶음 방식은 묶음마다 가장 긴(32k) 시퀀스 하나가 끝날 때까지 GPU 가 거의 놀지만, 이 방식은 끝까지 꽉 찬다.
    엔진 API 가 다르면 아무것도 쓰기 전에 _StreamUnsupported 를 던져 묶음 방식으로 돌아가게 한다.
    """
    from vllm import SamplingParams

    try:
        from vllm.sampling_params import RequestOutputKind
    except ImportError:
        RequestOutputKind = None
    eng = getattr(llm, "llm_engine", None)
    if eng is None or not all(hasattr(eng, f) for f in ("add_request", "step", "has_unfinished_requests")):
        raise _StreamUnsupported("llm_engine 에 add_request/step 없음")
    meta = {}
    try:
        for p in todo:
            prompt = tok.apply_chat_template([{"role": "user", "content": p["problem"] + PROMPT_SUFFIX}],
                                             tokenize=False, add_generation_prompt=True)
            sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                                max_tokens=a.max_tokens, seed=zlib.crc32(p["id"].encode()), **a.sp_kw)
            if RequestOutputKind is not None:
                sp.output_kind = RequestOutputKind.FINAL_ONLY
            eng.add_request(p["id"], prompt, sp)
            meta[p["id"]] = (p, prompt, {})
    except Exception as e:  # noqa: BLE001 — 버전마다 다른 예외
        if hasattr(eng, "abort_request"):
            try:
                eng.abort_request(list(meta))
            except Exception:  # noqa: BLE001
                pass
        raise _StreamUnsupported(repr(e)[:200])
    print(f"[worker] {len(todo)}문제를 한꺼번에 제출 (연속 배치)", flush=True)
    t0, written, submitted = time.time(), 0, set(meta)
    while eng.has_unfinished_requests():
        for o in eng.step():
            if not getattr(o, "finished", False):
                continue
            rid = o.request_id
            if rid not in submitted:  # 접두어로 맞추면 aime25-10 이 aime25-1 에 붙으므로 정확히 일치할 때만 받는다
                raise RuntimeError(f"제출하지 않은 요청 ID: {rid!r} (vLLM 버전 확인)")
            if rid not in meta:
                continue
            p, prompt, comps = meta[rid]
            for c in o.outputs:
                comps[c.index] = c
            if len(comps) >= a.n:
                finish(p, prompt, [comps[k] for k in sorted(comps)])
                del meta[rid]
                written += 1
                if written % 10 == 0:
                    print(f"[worker] {written}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    if meta:  # 샘플이 덜 모인 문제는 저장하지 않는다. 호출한 쪽의 완료 검사에서 실패하고 재실행 때 다시 푼다
        print(f"[worker] 완료되지 않은 문제 {len(meta)}개: {list(meta)[:5]}", flush=True)


def probe(a):
    """KV 캐시 설정 하나가 이 GPU·vLLM 에서 도는지, 처리 속도와 실제로 뺀 층을 기록한다(실패해도 결과 파일을 남김)."""
    from vllm import SamplingParams

    res = {"kv_cache_dtype": a.kv_cache_dtype, "kv_skip_layers": a.kv_skip_layers, "ok": False}
    try:
        llm = _llm(a)
        sp = SamplingParams(max_tokens=a.max_tokens, ignore_eos=True, temperature=0)
        prompt = "Please reason step by step: what is the sum of the first 100 positive integers?"
        llm.generate([prompt], SamplingParams(max_tokens=16), use_tqdm=False)
        t0 = time.time()
        outs = llm.generate([prompt] * 16, sp, use_tqdm=False)
        res.update(ok=True, tok_s=sum(len(o.outputs[0].token_ids) for o in outs) / (time.time() - t0),
                   sample=outs[0].outputs[0].text[:200])
    except Exception as e:  # noqa: BLE001 — 지원 여부 확인이 목적
        res["error"] = repr(e)[-1500:]
    atomic_write_json(a.out, res)
    print(f"[worker] probe {res}", flush=True)


def speed(a):
    """batch 1 디코딩 속도와 batch 32 처리량. 값과 무관하게 형식만 같으면 되므로 같은 프롬프트를 쓴다."""
    from vllm import SamplingParams

    llm = _llm(a)
    sp = SamplingParams(max_tokens=a.max_tokens, ignore_eos=True, temperature=0)
    prompt = "Please reason step by step: what is the sum of the first 100 positive integers?"
    llm.generate([prompt], SamplingParams(max_tokens=32), use_tqdm=False)  # 예열
    res = {}
    for bs in (1, 32):
        t0 = time.time()
        outs = llm.generate([prompt] * bs, sp, use_tqdm=False)
        dt = time.time() - t0
        res[f"tok_s_b{bs}"] = sum(len(o.outputs[0].token_ids) for o in outs) / dt
    atomic_write_json(a.out, res)
    print(f"[worker] speed {res}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["gen", "speed", "probe"])
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--problems")
    p.add_argument("--text-out")
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=32768)
    p.add_argument("--max-model-len", type=int, default=34816)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=-1)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--gpu-util", type=float, default=0.9)
    p.add_argument("--logit-bias", help="{토큰 id: bias} JSON 파일")
    p.add_argument("--kv-cache-dtype")
    p.add_argument("--kv-skip-layers", help="TurboQuant 로 압축하지 않을 층 번호(쉼표). 비우면 vLLM 기본(경계층)")
    p.add_argument("--stream", type=int, default=1, help="1: 전체 연속 제출(기본), 0: 묶음 방식")
    a = p.parse_args()
    if _turboquant(a):
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # 경계층 패치가 엔진에 닿도록 같은 프로세스에서 돌림
    {"gen": gen, "speed": speed, "probe": probe}[a.mode](a)


if __name__ == "__main__":
    main()
