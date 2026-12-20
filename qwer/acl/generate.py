"""vLLM 생성 루프: 요청을 한꺼번에 넣고 끝나는 요청부터 바로 콜백(=기록)한다.

eval_worker._gen_stream 과 같은 엔진 API(add_request/step/has_unfinished_requests, vLLM 0.33.0 에서 확인)를 쓰되,
요청 하나 = 샘플 하나(n=1, 샘플별 seed)다. 엔진 API 가 없으면 묶음 방식(llm.generate)으로 돌아간다.
"""
import time


def run_requests(llm, reqs, finish, chunk=64, log=print):
    """reqs: [(request_id, prompt_token_ids, SamplingParams, meta)].

    finish(request_id, CompletionOutput, meta, wall_s): wall_s 는 제출부터 완료까지(대기 포함) 초.
    """
    try:
        from vllm.sampling_params import RequestOutputKind
    except ImportError:
        RequestOutputKind = None
    eng = getattr(llm, "llm_engine", None)
    if eng is not None and all(hasattr(eng, f) for f in ("add_request", "step", "has_unfinished_requests")):
        meta, sub = {}, {}
        for rid, ids, sp, m in reqs:
            if RequestOutputKind is not None:
                sp.output_kind = RequestOutputKind.FINAL_ONLY
            eng.add_request(rid, {"prompt_token_ids": ids}, sp)
            meta[rid] = m
            sub[rid] = time.time()
        log(f"[gen] 요청 {len(reqs)}개 제출 (연속 배치)")
        t0, n = time.time(), 0
        while eng.has_unfinished_requests():
            for o in eng.step():
                if not getattr(o, "finished", False):
                    continue
                if o.request_id not in meta:
                    raise RuntimeError(f"제출하지 않은 요청 ID: {o.request_id!r}")
                finish(o.request_id, o.outputs[0], meta.pop(o.request_id), time.time() - sub[o.request_id])
                n += 1
                if n % 20 == 0:
                    log(f"[gen] {n}/{len(reqs)} ({time.time() - t0:.0f}s)")
        if meta:
            log(f"[gen] 끝나지 않은 요청 {len(meta)}개 (다음 실행에서 다시): {list(meta)[:5]}")
        return
    log("[gen] 엔진 API 없음 → 묶음 방식")
    for c in range(0, len(reqs), chunk):
        batch = reqs[c:c + chunk]
        t0 = time.time()
        outs = llm.generate([{"prompt_token_ids": ids} for _, ids, _, _ in batch], [sp for _, _, sp, _ in batch],
                            use_tqdm=False)
        for (rid, _, _, m), o in zip(batch, outs):
            finish(rid, o.outputs[0], m, time.time() - t0)
