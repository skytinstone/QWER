"""vLLM 생성·채점 작업자. 단계 프로세스가 모델마다 별도 프로세스로 띄운다(GPU 메모리를 확실히 돌려받기 위해).

문제 하나를 끝낼 때마다 결과를 jsonl 에 한 줄씩 쓰므로, 끊겨도 다음 실행은 남은 문제부터 한다.
    python -m qwer.eval_worker gen --model M --problems P.jsonl --out R.jsonl [--text-out T.jsonl] ...
    python -m qwer.eval_worker speed --model M --out S.json
"""
import argparse
import json
import time
import zlib

from .grading import PROMPT_SUFFIX, extract_boxed, is_correct
from .runtime import UnitStore, atomic_write_json


def _llm(a):
    from vllm import LLM

    return LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, seed=0,
               gpu_memory_utilization=a.gpu_util, tensor_parallel_size=a.tp, enable_prefix_caching=True)


def gen(a):
    from vllm import SamplingParams

    problems = [json.loads(l) for l in open(a.problems, encoding="utf-8")]
    store = UnitStore(a.out)
    texts = UnitStore(a.text_out) if a.text_out else None
    done = store.done()
    todo = [p for p in problems if p["id"] not in done]
    print(f"[worker] {len(done)}/{len(problems)} 완료됨, {len(todo)}개 남음", flush=True)
    if not todo:
        return
    llm = _llm(a)
    tok = llm.get_tokenizer()
    for c in range(0, len(todo), a.chunk):
        batch = todo[c:c + a.chunk]
        prompts = [tok.apply_chat_template([{"role": "user", "content": p["problem"] + PROMPT_SUFFIX}],
                                           tokenize=False, add_generation_prompt=True) for p in batch]
        params = [SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                                 max_tokens=a.max_tokens, seed=zlib.crc32(p["id"].encode()))
                  for p in batch]
        t0 = time.time()
        outs = llm.generate(prompts, params, use_tqdm=False)
        for p, prompt, o in zip(batch, prompts, outs):
            samples = []
            for s in o.outputs:
                pred = extract_boxed(s.text)
                samples.append({"ok": is_correct(pred, p["answer"]), "ntok": len(s.token_ids),
                                "trunc": s.finish_reason == "length", "pred": pred})
            if texts:
                texts.add(p["id"], prompt=prompt, responses=[s.text for s in o.outputs])
            store.add(p["id"], answer=p["answer"], samples=samples)
        print(f"[worker] {min(c + a.chunk, len(todo))}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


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
    p.add_argument("mode", choices=["gen", "speed"])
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
    a = p.parse_args()
    gen(a) if a.mode == "gen" else speed(a)


if __name__ == "__main__":
    main()
