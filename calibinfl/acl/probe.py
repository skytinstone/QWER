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


# ---------------------------------------------------------------- 메커니즘 측정 v2 (Deviation 5, 2026-12-28, 출력 생성 전 고정)
# 같은 BF16 추적(위 load_traces, 64개, 16,384 토큰까지)을 teacher forcing 해서 응답 토큰 위치마다:
#   H_b  — BF16 다음 토큰 엔트로피(nats). 구간: 낮음 < 0.1 ≤ 중간 < 1.0 ≤ 높음 (ENT_EDGES)
#   KL(BF16‖Q) 를 구간별로 합산 → 높은 엔트로피 위치의 KL 몫 (Lotfi et al. 의 "불확실한 위치에 오차가 몰린다")
#   경계 위치(직전 토큰에 줄바꿈이 있거나 . ? ! 로 끝남)에서 재검토 첫 토큰 집합 R(wait, hmm, hmmm, alternatively 로
#   디코딩되는 토큰, 공백·대소문자 무시)에 주는 확률 질량 p_b(R), p_q(R) → Δlog 질량 (재검토로 가는 확률 이동)
# 모든 합은 64개 추적의 응답 토큰 전체에서 모은다(토큰 가중). 결과: results/acl/probe2/<prefix>.json.
ENT_EDGES = (0.1, 1.0)
REFLECT_WORDS = ("wait", "hmm", "hmmm", "alternatively")
MECH_PREFIXES = (   # 사전 고정 순서(중요한 것 먼저). MATH-500 samp 셀이 끝난 것만 잰다
    "q4b__w3__self", "q4b__w3__wiki", "q4b__w3__r1trace", "q4b__w3__wikithink", "q4b__w3__human", "q4b__w3__selfchat",
    "q4b__a3__self", "q4b__a3__wiki", "q4b__w4__self", "q4b__w4__wiki",
    "q4b__w3__mix25", "q4b__w3__mix50", "q4b__w3__mix75", "q4b__w3__rtn",
    "r1q7__w3__self", "r1q7__w3__wiki", "q4h__w3__self", "q4h__w3__wiki",
)


def out_path_v2(prefix):
    return ROOT / "results" / "acl" / "probe2" / f"{prefix}.json"


def vocab_masks(tok):
    """(재검토 첫 토큰 id 목록, 경계 토큰 bool 목록[vocab]). 토큰마다 한 번 디코딩한다."""
    n = len(tok)
    refl, bnd = [], [False] * n
    for i in range(n):
        s = tok.decode([i])
        t = s.strip().lower()
        if t in REFLECT_WORDS:
            refl.append(i)
        if "\n" in s or s.rstrip(" ").endswith((".", "?", "!")):
            bnd[i] = True
    return refl, bnd


def token_metrics_v2(lb, lq, prev, refl, bnd):
    """한 조각. lb, lq: [T, V] log-softmax(float32), prev: [T] 각 예측 위치의 직전(문맥 마지막) 토큰 id,
    refl: [k] 재검토 토큰 id 텐서, bnd: [V] bool 텐서. 반환: 합계 dict (구간 = 낮음, 중간, 높음)."""
    import torch

    pb = lb.exp()
    H = -(pb * lb).sum(-1)
    kl = (pb * (lb - lq)).sum(-1)
    b = torch.bucketize(H, torch.tensor(ENT_EDGES, device=H.device), right=True)   # 0, 1, 2
    out = {"n": int(H.numel()), "n_bin": [int((b == k).sum()) for k in range(3)],
           "kl_bin": [float(kl[b == k].sum()) for k in range(3)]}
    is_b = bnd[prev]
    hi = is_b & (b == 2)
    if len(refl):
        rb = pb[:, refl].sum(-1)
        rq = lq.exp()[:, refl].sum(-1)
    else:
        rb = rq = torch.zeros_like(H)
    out.update({"n_bnd": int(is_b.sum()), "refl_b_bnd": float(rb[is_b].sum()), "refl_q_bnd": float(rq[is_b].sum()),
                "n_bnd_hi": int(hi.sum()), "refl_b_bnd_hi": float(rb[hi].sum()), "refl_q_bnd_hi": float(rq[hi].sum())})
    del pb, H, kl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


_SUM_KEYS = ("n", "n_bnd", "refl_b_bnd", "refl_q_bnd", "n_bnd_hi", "refl_b_bnd_hi", "refl_q_bnd_hi")


def _add(acc, m):
    for k in _SUM_KEYS:
        acc[k] = acc.get(k, 0) + m[k]
    for k in ("n_bin", "kl_bin"):
        acc[k] = [x + y for x, y in zip(acc.get(k, [0, 0, 0]), m[k])]
    return acc


def trace_metrics_v2(mb, mq, ids, start, refl, bnd):
    import torch

    hb, hq = _hidden(mb, ids), _hidden(mq, ids)
    tgt_all = ids[start:]
    acc = {}
    for s in range(0, len(tgt_all), CHUNK):
        e = min(s + CHUNK, len(tgt_all))
        pos = torch.arange(start - 1 + s, start - 1 + e, device=ids.device)
        _add(acc, token_metrics_v2(_logp(mb, hb[pos]), _logp(mq, hq[pos]), ids[pos], refl, bnd))
    del hb, hq
    return acc


def aggregate_v2(acc):
    """토큰 가중 설정 수준 값. 질량이 0 이면 로그 비는 None."""
    def ratio(q, b):
        return math.log(q / b) if q > 0 and b > 0 else None

    kl_tot = sum(acc["kl_bin"])
    n = max(acc["n"], 1)
    return {"kl": kl_tot / n, "kl_share_high": acc["kl_bin"][2] / kl_tot if kl_tot > 0 else None,
            "kl_share_mid": acc["kl_bin"][1] / kl_tot if kl_tot > 0 else None,
            "frac_pos_high": acc["n_bin"][2] / n, "frac_pos_mid": acc["n_bin"][1] / n,
            "kl_mean_by_bin": [k / c if c else None for k, c in zip(acc["kl_bin"], acc["n_bin"])],
            "refl_b": acc["refl_b_bnd"] / acc["n_bnd"] if acc["n_bnd"] else None,
            "refl_q": acc["refl_q_bnd"] / acc["n_bnd"] if acc["n_bnd"] else None,
            "d_log_refl": ratio(acc["refl_q_bnd"], acc["refl_b_bnd"]),
            "d_log_refl_hi": ratio(acc["refl_q_bnd_hi"], acc["refl_b_bnd_hi"]),
            "n_tokens": acc["n"], "n_bnd": acc["n_bnd"], "n_bnd_hi": acc["n_bnd_hi"]}


def run_v2(prefix, model_path, n=N_TRACES, max_len=MAX_LEN, log=print, extra=None):
    """메커니즘 측정 v2 하나 → results/acl/probe2/<prefix>.json."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = prefix.split("__")[0]
    hf_id = axes()["models"][model]["hf_id"]
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(hf_id)
    refl_ids, bnd_list = vocab_masks(tok)
    kw = dict(torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    mb = AutoModelForCausalLM.from_pretrained(hf_id, **kw).eval()
    mq = AutoModelForCausalLM.from_pretrained(model_path, **kw).eval()
    dev = next(mb.parameters()).device
    V = mb.lm_head.out_features
    bnd = torch.zeros(V, dtype=torch.bool, device=dev)
    bnd[:len(bnd_list)] = torch.tensor(bnd_list[:V], device=dev)
    refl = torch.tensor([i for i in refl_ids if i < V], dtype=torch.long, device=dev)
    acc = {}
    for i, (pid, problem, text) in enumerate(load_traces(model, n)):
        p_ids = prompts.prompt_ids(model, problem, tok)
        r_ids = tok(text, add_special_tokens=False)["input_ids"]
        ids = torch.tensor((p_ids + r_ids)[:max_len], device=dev)
        _add(acc, trace_metrics_v2(mb, mq, ids, len(p_ids), refl, bnd))
        if (i + 1) % 16 == 0:
            log(f"[probe2] {prefix} trace {i + 1}/{n} ({(time.time() - t0) / 60:.1f}분)")
    res = {"prefix": prefix, "model": model, "hf_id": hf_id, "model_path": str(model_path), "version": 2,
           "trace_source": trace_cell(model).id, "n_traces": n, "max_len": max_len, "ent_edges": list(ENT_EDGES),
           "reflect_tokens": [tok.decode([i]) for i in refl_ids], "agg": aggregate_v2(acc), "sums": acc,
           "git_commit": _git_commit(), "gpu": torch.cuda.get_device_name(0),
           "minutes": round((time.time() - t0) / 60, 1), **(extra or {})}
    p = out_path_v2(prefix)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.rename(p)
    del mb, mq
    torch.cuda.empty_cache()
    a = res["agg"]
    log(f"[probe2] {prefix}: KL {a['kl']:.4f}, 높은 엔트로피 몫 {a['kl_share_high']}, Δlog 재검토 {a['d_log_refl']} → {p}")
    return res
