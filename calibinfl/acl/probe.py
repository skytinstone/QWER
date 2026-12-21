"""사후 예측 분석 (M): 양자화 설정이 BF16 자신의 추론 출력에서 얼마나 어긋나는지를 생성 없이 잰다.

설정(prefix)마다:
  trace — BF16 MATH-500 samp 출력 N개(sha1(problem_id) 순 앞 N문제, sample_idx 0)를 프롬프트와 이어 teacher forcing.
          응답 토큰마다 KL(BF16‖Q), 정답 토큰 NLL(BF16, Q), top-1 일치, 첫 </think> 위치에서의 log p(</think>).
  wiki  — WikiText-2 test 를 "\\n\\n" 으로 이은 스트림의 겹치지 않는 2,048 토큰 창 앞 64개의 NLL(BF16, Q).
결과: results/acl/probe/<prefix>.json (기준은 docs/decision_log.md 2026-12-20 행에서 측정 전에 고정).

BF16 과 양자화 모델을 함께 GPU 에 올린다(4B·7B·8B 모두 A100 80GB 에 들어감). 로짓은 1,024 위치씩 나눠 계산한다.
"""
import hashlib
import json
import math
import os
import time
from pathlib import Path

from . import data, prompts, store
from .cells import ROOT, Cell, axes

N_TRACES = 64
MAX_LEN = 16_384
WIKI_WINDOWS = 64
WIKI_LEN = 2_048
CHUNK = 1_024
THINK_END = "</think>"


def out_dir():
    return ROOT / "results" / "acl" / "probe"


def out_path(prefix):
    return out_dir() / f"{prefix}.json"


def trace_cell(model):
    return Cell(model, "bf16", "none", "samp", "math500")


def select_problems(problem_ids, n=N_TRACES):
    """sha1(problem_id) 순 앞 n개 (결과와 무관한 고정 순서)."""
    return sorted(set(problem_ids), key=lambda p: hashlib.sha1(p.encode()).hexdigest())[:n]


def load_traces(model, n=N_TRACES, text_root=None):
    """[(problem_id, problem_text, generated_text)] — BF16 samp MATH-500 의 sample_idx 0."""
    cell = trace_cell(model)
    texts = store.read_texts(store.text_path(cell, text_root))
    have = [p for (p, k) in texts if k == 0]
    if len(have) < n:
        raise RuntimeError(f"{cell.id}: sample_idx 0 텍스트 {len(have)}개 < {n}")
    probs = {p["id"]: p for p in data.load_benchmark("math500")}
    return [(p, probs[p]["problem"], texts[(p, 0)]) for p in select_problems(have, n)]


def token_metrics(lb, lq, targets, end_id=None, end_pos=None):
    """한 조각의 지표 합. lb, lq: [T, V] log-softmax(float32), targets: [T] 다음 토큰.

    반환: dict(n, kl_sum, nll_b_sum, nll_q_sum, top1_agree_sum, lp_end_b, lp_end_q)
    end_pos 는 이 조각 안에서 targets[end_pos] == end_id 인 위치(첫 </think>), 없으면 None.
    """
    import torch

    pb = lb.exp()
    kl = (pb * (lb - lq)).sum(-1)
    idx = targets.unsqueeze(-1)
    nb = -lb.gather(-1, idx).squeeze(-1)
    nq = -lq.gather(-1, idx).squeeze(-1)
    agree = (lb.argmax(-1) == lq.argmax(-1)).float()
    out = {"n": int(targets.numel()), "kl_sum": float(kl.sum()), "nll_b_sum": float(nb.sum()),
           "nll_q_sum": float(nq.sum()), "top1_agree_sum": float(agree.sum()), "lp_end_b": None, "lp_end_q": None}
    if end_id is not None and end_pos is not None:
        out["lp_end_b"] = float(lb[end_pos, end_id])
        out["lp_end_q"] = float(lq[end_pos, end_id])
    del pb, kl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _end_token_id(tok):
    ids = tok(THINK_END, add_special_tokens=False)["input_ids"]
    return ids[0] if len(ids) == 1 else None


def _hidden(model, ids):
    import torch

    with torch.no_grad():
        return model.model(input_ids=ids.unsqueeze(0)).last_hidden_state[0]


def _logp(model, h):
    import torch

    with torch.no_grad():
        return torch.log_softmax(model.lm_head(h).float(), dim=-1)


def trace_metrics(mb, mq, ids, start, end_id):
    """응답 토큰 ids[start:] 예측(로짓 위치 start-1 .. len-2)의 지표."""
    import torch

    hb, hq = _hidden(mb, ids), _hidden(mq, ids)
    tgt_all = ids[start:]
    first_end = None
    if end_id is not None:
        hits = (tgt_all == end_id).nonzero()
        first_end = int(hits[0]) if len(hits) else None
    acc = {"n": 0, "kl_sum": 0.0, "nll_b_sum": 0.0, "nll_q_sum": 0.0, "top1_agree_sum": 0.0,
           "lp_end_b": None, "lp_end_q": None}
    for s in range(0, len(tgt_all), CHUNK):
        e = min(s + CHUNK, len(tgt_all))
        pos = torch.arange(start - 1 + s, start - 1 + e, device=ids.device)
        ep = first_end - s if first_end is not None and s <= first_end < e else None
        m = token_metrics(_logp(mb, hb[pos]), _logp(mq, hq[pos]), tgt_all[s:e], end_id, ep)
        for k in ("n", "kl_sum", "nll_b_sum", "nll_q_sum", "top1_agree_sum"):
            acc[k] += m[k]
        if ep is not None:
            acc["lp_end_b"], acc["lp_end_q"] = m["lp_end_b"], m["lp_end_q"]
    del hb, hq
    n = max(acc["n"], 1)
    return {"n_tokens": acc["n"], "kl": acc["kl_sum"] / n, "nll_b": acc["nll_b_sum"] / n,
            "nll_q": acc["nll_q_sum"] / n, "top1_agree": acc["top1_agree_sum"] / n,
            "end_index": first_end, "lp_end_b": acc["lp_end_b"], "lp_end_q": acc["lp_end_q"]}


def wiki_windows(tok, n=WIKI_WINDOWS, length=WIKI_LEN):
    from datasets import load_dataset

    repo, conf, _ = axes()["calib_sources"]["wiki"]["dataset"]
    texts = [t for t in load_dataset(repo, conf, split="test")["text"] if t.strip()]
    stream = tok("\n\n".join(texts), add_special_tokens=False)["input_ids"]
    k = min(n, len(stream) // length)
    return [stream[i * length:(i + 1) * length] for i in range(k)]


def wiki_nll(model, windows, device):
    import torch

    tot, cnt = 0.0, 0
    for w in windows:
        ids = torch.tensor(w, device=device)
        h = _hidden(model, ids)
        for s in range(0, len(w) - 1, CHUNK):
            e = min(s + CHUNK, len(w) - 1)
            lp = _logp(model, h[s:e])
            tot += float(-lp.gather(-1, ids[s + 1:e + 1].unsqueeze(-1)).sum())
            cnt += e - s
        del h
    return tot / cnt, cnt


def aggregate(rows):
    """설정 수준 값: 추적별 평균의 평균(문제 가중)."""
    def mean(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return sum(v) / len(v) if v else None

    end = [r["lp_end_q"] - r["lp_end_b"] for r in rows if r.get("lp_end_q") is not None]
    return {"kl": mean("kl"), "dnll": (mean("nll_q") - mean("nll_b")) if rows else None,
            "top1_disagree": 1 - mean("top1_agree") if rows else None,
            "d_lp_end": sum(end) / len(end) if end else None, "n_end": len(end), "n_traces": len(rows)}


def _git_commit():
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def run(prefix, model_path, n=N_TRACES, max_len=MAX_LEN, log=print, extra=None):
    """설정 하나를 재고 results/acl/probe/<prefix>.json 에 쓴다."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = prefix.split("__")[0]
    hf_id = axes()["models"][model]["hf_id"]
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(hf_id)
    end_id = _end_token_id(tok)
    kw = dict(torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    mb = AutoModelForCausalLM.from_pretrained(hf_id, **kw).eval()
    mq = AutoModelForCausalLM.from_pretrained(model_path, **kw).eval()
    dev = next(mb.parameters()).device
    rows = []
    for i, (pid, problem, text) in enumerate(load_traces(model, n)):
        p_ids = prompts.prompt_ids(model, problem, tok)
        r_ids = tok(text, add_special_tokens=False)["input_ids"]
        ids = torch.tensor((p_ids + r_ids)[:max_len], device=dev)
        m = trace_metrics(mb, mq, ids, len(p_ids), end_id)
        rows.append({"problem_id": pid, "prompt_tokens": len(p_ids), "response_tokens": len(r_ids), **m})
        if (i + 1) % 16 == 0:
            log(f"[probe] {prefix} trace {i + 1}/{n} ({(time.time() - t0) / 60:.1f}분)")
    wins = wiki_windows(tok)
    wb, cnt = wiki_nll(mb, wins, dev)
    wq, _ = wiki_nll(mq, wins, dev)
    res = {"prefix": prefix, "model": model, "hf_id": hf_id, "model_path": str(model_path),
           "trace_source": trace_cell(model).id, "n_traces": n, "max_len": max_len, "end_token_id": end_id,
           "agg": aggregate(rows),
           "wiki": {"nll_b": wb, "nll_q": wq, "log_ppl_ratio": wq - wb, "ppl_ratio": math.exp(wq - wb),
                    "n_windows": len(wins), "n_tokens": cnt},
           "per_trace": rows, "git_commit": _git_commit(), "gpu": torch.cuda.get_device_name(0),
           "minutes": round((time.time() - t0) / 60, 1), **(extra or {})}
    out_dir().mkdir(parents=True, exist_ok=True)
    tmp = out_path(prefix).with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.rename(out_path(prefix))
    del mb, mq
    torch.cuda.empty_cache()
    log(f"[probe] {prefix}: KL {res['agg']['kl']:.4f}, wiki PPL x{res['wiki']['ppl_ratio']:.3f} → {out_path(prefix)}")
    return res


def record_check(prefix, saved_spec):
    """다시 만든 모델의 Cholesky 대체 층이 원래 양자화 기록과 같은지 (기록: $ACL_WORK/quant_records)."""
    base = Path(os.environ.get("ACL_WORK", "/workspace")) / "quant_records"
    cands = sorted(base.glob(f"{prefix}*")) if base.exists() else []
    if not cands:
        return {"record": None, "cholesky_match": None}
    try:
        rec = json.loads(cands[0].read_text())
    except (OSError, ValueError):
        return {"record": str(cands[0]), "cholesky_match": None}
    return {"record": str(cands[0]),
            "cholesky_match": rec.get("cholesky_fallback", {}) == saved_spec.get("cholesky_fallback", {})}
