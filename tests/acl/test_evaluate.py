"""평가 루프 끝까지(가짜 vLLM): 기록 필드, 시드, resume 후 남은 샘플만 생성."""
import sys
import types

import pytest

from calibinfl.acl import evaluate, store
from calibinfl.acl.cells import parse, sample_seed

from .test_prompts import _JinjaTok

PROBS = [{"id": f"aime25-{i}", "problem": f"What is {i}+1?", "answer": str(i + 1), "benchmark": "aime25"} for i in range(3)]


class _Out:
    def __init__(self, text, n, reason):
        self.text, self.token_ids, self.finish_reason, self.index = text, list(range(n)), reason, 0


class _ReqOut:
    def __init__(self, rid, out):
        self.request_id, self.outputs, self.finished = rid, [out], True


class _Engine:
    def __init__(self, log):
        self.q, self.log = [], log

    def add_request(self, rid, prompt, sp):
        assert isinstance(prompt, dict) and prompt["prompt_token_ids"]
        self.log.append((rid, sp.kw))
        self.q.append(rid)

    def has_unfinished_requests(self):
        return bool(self.q)

    def step(self):
        rid = self.q.pop(0)
        pid, k = rid.split("#")
        ans = int(pid.split("-")[1]) + 1
        if k == "1":  # 두 번째 샘플은 잘림
            return [_ReqOut(rid, _Out("thinking \\boxed{%d} ..." % ans, 500, "length"))]
        return [_ReqOut(rid, _Out("think</think>\\boxed{%d}" % ans, 100 + int(k), "stop"))]


def _fake_vllm(monkeypatch, log):
    class SamplingParams:
        def __init__(self, **kw):
            self.kw = kw

    class Tok(_JinjaTok):
        def __call__(self, text, add_special_tokens=True):
            assert add_special_tokens is False
            return {"input_ids": [ord(ch) for ch in text[:8]]}

    class LLM:
        def __init__(self, **kw):
            self.llm_engine = _Engine(log)

        def get_tokenizer(self):
            return Tok("q4b")

    mod = types.ModuleType("vllm")
    mod.LLM, mod.SamplingParams, mod.__version__ = LLM, SamplingParams, "fake"
    sp = types.ModuleType("vllm.sampling_params")
    monkeypatch.setitem(sys.modules, "vllm", mod)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", sp)  # RequestOutputKind 없음 → ImportError 경로


@pytest.fixture
def env(monkeypatch, tmp_path):
    pytest.importorskip("jinja2")
    log = []
    _fake_vllm(monkeypatch, log)
    monkeypatch.setenv("ACL_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setenv("ACL_SYNC", "0")
    monkeypatch.setenv("ACL_TEXTS", str(tmp_path / "texts"))
    monkeypatch.setattr(evaluate.data, "load_benchmark", lambda bench: [dict(p) for p in PROBS])
    monkeypatch.setattr(evaluate.quantize, "ensure", lambda cell, log=print: cell.hf_id())
    monkeypatch.setattr(evaluate, "env_info", lambda: {"git_commit": "abc", "vllm_version": "fake",
                                                        "transformers_version": "x", "gpu_name": "cpu"})
    return log, tmp_path / "out.jsonl"


def test_run_cell_and_resume(env):
    log, out = env
    cid = "q4b__bf16__none__samp__aime"
    # 이미 기록된 샘플 2개 (resume 대상에서 빠져야 함)
    for k in (0, 3):
        store.append(out, evaluate.make_record(parse(cid), PROBS[0], k, "</think>\\boxed{1}", 10, False, 1.0,
                                               evaluate.env_info()))
    done, total = evaluate.run_cell(cid, out_path=out, log=lambda *_: None)
    assert (done, total) == (12, 12)
    assert len(log) == 10 and not {"aime25-0#0", "aime25-0#3"} & {r for r, _ in log}
    recs = store.read(out)
    assert len(recs) == 12 and len({(r["problem_id"], r["sample_idx"]) for r in recs}) == 12
    for r in recs:
        assert set(store.FIELDS) <= set(r)
        assert r["seed"] == sample_seed(cid, r["problem_id"], r["sample_idx"])
    new = [r for r in recs if r.get("text_saved")]
    assert len(new) == 10 and all({"loop", "loop_start", "tail_unique_ratio", "batch_invariant", "max_num_seqs"} <= set(r)
                                  for r in new)
    texts = store.read_texts(store.text_path(parse(cid)))
    assert len(texts) == 10 and ("aime25-0", 0) not in texts  # 이미 있던 샘플은 다시 생성하지 않는다
    trunc = [r for r in recs if r["sample_idx"] == 1]
    assert all(r["truncated"] and not r["correct"] and r["reasoning_candidates_correct"] for r in trunc)
    ok = [r for r in recs if r["sample_idx"] in (0, 2, 3)]
    assert all(r["correct"] and r["has_think_end"] for r in ok)
    kw = dict(log[0][1])
    assert kw["temperature"] == 0.6 and kw["top_k"] == 20 and kw["max_tokens"] == 32768 and kw["n"] == 1
    # 다시 돌리면 아무것도 생성하지 않는다
    log.clear()
    assert evaluate.run_cell(cid, out_path=out, log=lambda *_: None) == (12, 12)
    assert log == []


def test_cell_lock_blocks_second_runner(env, tmp_path):
    _, out = env
    cid = "q4b__bf16__none__greedy__aime"
    with store.Lock(f"eval__{cid}"):
        with pytest.raises(store.LockHeld):
            evaluate.run_cell(cid, out_path=out, log=lambda *_: None)
