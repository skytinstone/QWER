"""Deviation 7 (2026-12-29, docs/preregistration_acl.md 12절): 보류 추론 활성 방향의 양자화 오차 R.

    python scripts/run_acl.py rres-heldout          # CPU: 보류 128문제 → configs/subsets/openr1_heldout_128.json (GPU 실행 전 커밋)
    python scripts/run_acl.py rres-detcheck <prefix> # GPU: 같은 창으로 메모리에서 다시 양자화해 저장된 가중치와 비트 비교
    python scripts/run_acl.py rres-hs               # GPU: 보류 궤적(BF16, vLLM) → H_s (BF16 활성, 추론 구간, float32)
    python scripts/run_acl.py rres --main [--extra] [--cleanup] | rres <prefix> ...   # GPU: 설정별 R

정의 (q4b = Qwen3-4B-Thinking-2507, W3 GPTQ·RTN g128):
  선형층 m 마다 N_m = tr(E_m H_m E_mᵀ), D_m = tr(W_m H_m W_mᵀ), E_m = Q_m − W_m.
  W = BF16 원본(허브), Q = 양자화 모델(가짜 양자화, BF16 저장), 둘 다 float32 로 올려 계산(TF32 끔).
  H_m = H_s 의 그 층 입력 2차 모멘트. q·k·v 는 같은 입력(H "qkv"), gate·up 도 같은 입력(H "gateup").
  R = Σ_m N_m / Σ_m D_m (36층 × 7 = 252개 선형층 전체). 종류별·층별 값은 기술로만.
H_s: 보류 문제(아래)의 BF16 궤적(평가 샘플링 T 0.6, top-p 0.95, top-k 20, 16,384 토큰, 시드 crc32(id) + 100)을
  BF16 모델에 teacher forcing 하고, 추론 구간(첫 </think> 이전의 응답 토큰, 없으면 응답 전체) 위치의 선형층 입력만 더한다.
  묶음 순서대로 궤적을 통째로 더해 추론 토큰이 262,144(= 128 × 2,048) 이상이 되면 멈춘다. 모든 층에서 BF16 활성.
보류 문제: OpenR1-Math-220k(openr1 부분집합과 같은 revision), 같은 시드 0 순열을 맨 끝 위치부터 거꾸로 훑어,
  답이 있고 (1) openr1 부분집합 256문제, (2) E1 r1trace·human 의 쓴 항목(results/acl/calib/q4b_{r1trace,human}*.json),
  (3) numinamath15_256 문제(정규화 문자열 같음), (4) MATH-500·AIME 2024/2025·GSM8K test·GPQA-Diamond
  (scripts/check_overlap.py 규칙: 정규화 완전 일치 또는 문자 13-gram 겹침 ≥ 0.5) 어디에도 해당하지 않는 처음 128문제.
결과: results/acl/rres/<prefix>.json, H_s 정보 results/acl/rres/hs_meta.json, 결정성 점검 results/acl/rres/detcheck_<prefix>.json.
H_s 텐서(층당 약 0.5 GB, 모두 약 18 GB)와 궤적은 $ACL_WORK/rres/q4b/ (git 밖).
"""
import hashlib
import json
import os
import shutil
import time
import zlib
from pathlib import Path

from . import data, prompts, store
from .cells import ROOT, axes, parse

MODEL = "q4b"
N_HELDOUT = 128
HELDOUT = ROOT / "configs" / "subsets" / "openr1_heldout_128.json"
ID_PREFIX = "openr1_heldout"
SEED_OFFSET = 100            # 보류 궤적 샘플링 시드 = crc32(id) + 100 (보정 draw 0–4 의 +0..+4 와 겹치지 않게)
MAX_TOKENS = 16_384          # 보정 궤적·probe 와 같은 상한
TARGET_TOKENS = 128 * 2_048  # 보정 창과 같은 토큰 수
KINDS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
GROUP = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o",
         "gate_proj": "gateup", "up_proj": "gateup", "down_proj": "down"}
SUBMODULE = {"q_proj": "self_attn.q_proj", "k_proj": "self_attn.k_proj", "v_proj": "self_attn.v_proj",
             "o_proj": "self_attn.o_proj", "gate_proj": "mlp.gate_proj", "up_proj": "mlp.up_proj",
             "down_proj": "mlp.down_proj"}
HOOK_ON = {"qkv": "q_proj", "o": "o_proj", "gateup": "gate_proj", "down": "down_proj"}   # 같은 입력은 한 번만 모은다

E1 = ("r1trace", "wikithink", "human", "selfchat")
REF_DRAWS = ("", "_s1", "_s2", "_s3", "_s4")
# 주 설정 22개 (12절; (a2) 의 "모든 설정"). E1 draw 1 은 P8 이 만든 모델로만 잰다(여기서 다시 만들지 않는다).
P8_PREFIXES = tuple(f"{MODEL}__w3__{a}_s1" for a in E1)
MAIN_PREFIXES = ((f"{MODEL}__w3__rtn",)
                 + tuple(f"{MODEL}__w3__self{d}" for d in REF_DRAWS)
                 + tuple(f"{MODEL}__w3__wiki{d}" for d in REF_DRAWS)
                 + tuple(f"{MODEL}__w3__mix{p}" for p in (25, 50, 75))
                 + tuple(f"{MODEL}__w3__{a}" for a in E1)
                 + P8_PREFIXES)
# 기술용 선택 설정(판정에 쓰지 않음, 볼륨에 없으면 같은 창으로 다시 만든다)
EXTRA_PREFIXES = (f"{MODEL}__w4__self", f"{MODEL}__w4__wiki", f"{MODEL}__a3__self", f"{MODEL}__a3__wiki",
                  f"{MODEL}__w3__cl")


def work():
    return data.work_dir() / "rres" / MODEL


def out_dir():
    return ROOT / "results" / "acl" / "rres"


def out_path(prefix):
    return out_dir() / f"{prefix}.json"


def hs_meta_path():
    return out_dir() / "hs_meta.json"


def trace_path():
    return work() / "traces.jsonl"


def hs_path(layer):
    return work() / "hs" / f"layer_{layer:03d}.pt"


def _sha1(s):
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def _git_commit():
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------- 보류 문제 (CPU)

def select_heldout(n_rows, problem, answer, core_rows, e1_rows, numina_norm, match, normalize,
                   n=N_HELDOUT, seed=0):
    """시드 0 순열을 맨 끝 위치부터 거꾸로 훑어 조건을 통과한 처음 n 문제.

    problem·answer: 행 번호로 찾는 목록. match(text) → (bench_id, kind, score) 또는 None. normalize: 정규화 함수.
    답 판정은 openr1 부분집합과 같은 규칙(str(answer).strip() 이 비지 않음).
    반환 (items, excluded, n_empty): items 는 {id, row, answer, problem_sha1}, excluded 는 제외 사유 기록.
    """
    import numpy as np

    perm = np.random.default_rng(seed).permutation(n_rows)
    items, excluded, n_empty = [], [], 0
    for pos in range(n_rows - 1, -1, -1):
        row = int(perm[pos])
        ans = str(answer[row]).strip()
        if not ans:
            n_empty += 1
            continue
        text = problem[row]
        why = None
        if row in core_rows:
            why = {"reason": "openr1_math_256"}
        elif row in e1_rows:
            why = {"reason": "e1_manifest"}
        elif normalize(text) in numina_norm:
            why = {"reason": "numinamath15_256"}
        else:
            m = match(text)
            if m:
                why = {"reason": "benchmark", "bench_id": m[0], "kind": m[1], "score": round(float(m[2]), 3)}
        sid = f"{ID_PREFIX}-{pos}"
        if why:
            excluded.append({"id": sid, "row": row, **why})
            continue
        items.append({"id": sid, "row": row, "answer": ans, "problem_sha1": _sha1(text)})
        if len(items) == n:
            return items, excluded, n_empty
    raise RuntimeError(f"보류 문제가 모자람: {len(items)} < {n}")


def e1_rows(spec, perm, root=None):
    """E1 r1trace·human 창이 쓴 항목(모든 draw 의 manifest)의 행 번호와 읽은 파일 이름."""
    root = Path(root or ROOT / "results" / "acl" / "calib")
    files = sorted(root.glob(f"{MODEL}_r1trace*.json")) + sorted(root.glob(f"{MODEL}_human*.json"))
    rows = set()
    for f in files:
        for sid in json.loads(f.read_text(encoding="utf-8"))["ids"]:
            rows.add(int(perm[int(sid.rsplit("-", 1)[1])]))
    return rows, [f.name for f in files]


def _bench_extra():
    """GSM8K test 와 GPQA-Diamond 의 (id, 문제) (check_overlap.load_bench 는 MATH-500·AIME 만). GPQA 원문은 저장하지 않는다."""
    import csv

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out = []
    p = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    out += [(f"gsm8k-{i}", r["question"]) for i, r in enumerate(pq.read_table(p, columns=["question"]).to_pylist())]
    p = hf_hub_download("Idavidrein/gpqa", "gpqa_diamond.csv", repo_type="dataset")   # 접근 승인 필요(HF_TOKEN)
    with open(p, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out += [(f"gpqa_diamond-{r.get('Record ID') or i}", r["Question"]) for i, r in enumerate(rows)]
    return out


def build_heldout(log=print):
    """보류 128문제를 고르고 HELDOUT 에 쓴다(문제 원문은 쓰지 않는다: 행 번호·id·해시·답·제외 기록)."""
    import numpy as np

    from scripts import check_overlap as CO

    spec = data.subset_spec("openr1")
    cols = CO.load_source_column(spec, ("problem", "answer"))
    perm = np.random.default_rng(0).permutation(spec["n_rows"])
    core = {it["row"] for it in spec["items"]}
    rows_e1, man = e1_rows(spec, perm)
    nspec = json.loads((ROOT / "configs/subsets/numinamath15_256.json").read_text(encoding="utf-8"))
    ncol = CO.load_source_column(nspec, ("problem",))
    numina_norm = {CO.normalize(ncol["problem"][it["row"]]) for it in nspec["items"]}
    bench = CO.load_bench() + _bench_extra()
    index = CO.Index(bench)
    counts = {}
    for bid, _ in bench:
        k = bid.split("-", 1)[0]
        counts[k] = counts.get(k, 0) + 1
    log(f"[rres] 평가 문제 색인 {len(bench)}개 {counts}, E1 항목 {len(rows_e1)}개, NuminaMath {len(numina_norm)}개")
    items, excluded, n_empty = select_heldout(spec["n_rows"], cols["problem"], cols["answer"], core, rows_e1,
                                              numina_norm, index.match, CO.normalize)
    out = {k: spec[k] for k in ("dataset", "config", "split", "revision", "n_rows", "data_files")}
    out.update({
        "selection": ("rows = numpy.random.default_rng(0).permutation(n_rows) (same permutation as openr1_math_256), "
                      "scanned from the LAST position backwards; first 128 rows with a non-empty answer that are not in "
                      "openr1_math_256, not used by the E1 r1trace/human windows (results/acl/calib/q4b_{r1trace,human}*.json), "
                      "not a NuminaMath-1.5 subset problem (normalized string), and do not overlap MATH-500, AIME 2024/2025, "
                      "GSM8K test or GPQA-Diamond (scripts/check_overlap.py: normalized exact or char 13-gram overlap >= 0.5). "
                      "ids keep the permutation position. Deviation 7 (docs/preregistration_acl.md section 12)."),
        "n": len(items), "items": items, "excluded": excluded, "n_empty_answer_skipped": n_empty,
        "checked_against": {"benchmarks": counts, "e1_manifests": man, "numinamath15_256": len(numina_norm),
                            "openr1_math_256": len(core)},
        "git_commit": _git_commit(),
    })
    _write_json(HELDOUT, out)
    log(f"[rres] 보류 {len(items)}문제 → {HELDOUT} (제외 {len(excluded)}, 답 없음 건너뜀 {n_empty})")
    return out


def load_heldout():
    """보류 문제 [{id, problem, answer}] (행 번호로 읽고 문제 해시 확인)."""
    from scripts import check_overlap as CO

    spec = json.loads(HELDOUT.read_text(encoding="utf-8"))
    cols = CO.load_source_column(spec, ("problem",))
    out = []
    for it in spec["items"]:
        text = cols["problem"][it["row"]]
        if _sha1(text) != it["problem_sha1"]:
            raise data.SourceError(f"{it['id']}: 문제 해시 불일치")
        out.append({"id": it["id"], "problem": text, "answer": it["answer"]})
    return out


# ---------------------------------------------------------------- 보류 궤적 (GPU, vLLM)

def trace_sampling():
    """평가 샘플링 설정(q4b samp) 중 temperature·top-p·top-k 만 쓴다. 상한은 MAX_TOKENS."""
    sp, _ = parse(f"{MODEL}__bf16__none__samp__math500").sampling()
    return {"temperature": sp["temperature"], "top_p": sp["top_p"], "top_k": sp["top_k"], "max_tokens": MAX_TOKENS}


def generate_traces(log=print):
    """보류 궤적 jsonl (문제당 한 줄: id, prompt_ids, gen_ids, n_gen_tokens, truncated). 끊겨도 남은 문제부터."""
    from vllm import LLM, SamplingParams

    from .generate import run_requests

    path = trace_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in store.read(path) if "id" in r}
    probs = load_heldout()
    todo = [p for p in probs if p["id"] not in done]
    cfg = trace_sampling()
    log(f"[rres] 보류 궤적 {len(done)}/{len(probs)} 완료, {len(todo)} 남음 {cfg}")
    if todo:
        hf_id = axes()["models"][MODEL]["hf_id"]
        llm = LLM(model=hf_id, dtype="bfloat16", seed=0, max_model_len=MAX_TOKENS + 2048,
                  gpu_memory_utilization=float(os.environ.get("ACL_GPU_UTIL", 0.9)), enable_prefix_caching=True)
        tok = llm.get_tokenizer()
        prompts.verify_against_tokenizer(MODEL, tok)
        reqs = []
        for p in todo:
            sp = SamplingParams(n=1, temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"],
                                max_tokens=cfg["max_tokens"], seed=zlib.crc32(p["id"].encode()) + SEED_OFFSET)
            ids = prompts.prompt_ids(MODEL, p["problem"], tok)
            reqs.append((p["id"], ids, sp, ids))

        def finish(rid, out, p_ids, wall):
            rec = {"id": rid, "prompt_ids": list(p_ids), "gen_ids": list(out.token_ids),
                   "n_gen_tokens": len(out.token_ids), "truncated": out.finish_reason == "length"}
            store._append_line(path, json.dumps(rec))

        run_requests(llm, reqs, finish, log=log)
        del llm
    return path


def reasoning_len(gen_ids, end_id):
    """추론 구간 길이: 첫 </think> 토큰 이전의 응답 토큰 수(없으면 응답 전체)."""
    if end_id is not None and end_id in gen_ids:
        return gen_ids.index(end_id)
    return len(gen_ids)


def plan_traces(recs, end_id, target=TARGET_TOKENS):
    """묶음 순서의 궤적 목록 recs 에서 통째로 더해 추론 토큰이 target 이상이 되는 앞부분. 반환 [(rec, k)], 합계."""
    used, total = [], 0
    for r in recs:
        k = reasoning_len(r["gen_ids"], end_id)
        used.append((r, k))
        total += k
        if total >= target:
            break
    return used, total


# ---------------------------------------------------------------- H_s (GPU)

def collect_hs(model, seqs, device, log=print, every=16):
    """seqs = [(token ids, 추론 구간 시작, 끝)]. 층별 {"qkv","o","gateup","down": Σ x xᵀ / n} 와 n.

    model 은 Qwen3 계열 CausalLM(BF16). lm_head 는 쓰지 않는다(model.model 만 forward). float32 누적, TF32 끔."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    layers = model.model.layers
    acc = {}
    for i, layer in enumerate(layers):
        for g, kind in HOOK_ON.items():
            m = layer.get_submodule(SUBMODULE[kind])
            acc[(i, g)] = torch.zeros(m.in_features, m.in_features, device=device, dtype=torch.float32)
    span = [None]
    handles = []
    for i, layer in enumerate(layers):
        for g, kind in HOOK_ON.items():
            def hook(mod, inp, out, key=(i, g)):
                a, b = span[0]
                x = inp[0][0, a:b].float()
                acc[key].addmm_(x.T, x)
            handles.append(layer.get_submodule(SUBMODULE[kind]).register_forward_hook(hook))
    n, t0 = 0, time.time()
    try:
        with torch.no_grad():
            for j, (ids, a, b) in enumerate(seqs):
                if b <= a:
                    continue
                span[0] = (a, b)
                model.model(input_ids=torch.tensor([ids[:b]], device=device), use_cache=False)
                n += b - a
                if (j + 1) % every == 0:
                    log(f"[rres] H_s {j + 1}/{len(seqs)} 궤적, 추론 토큰 {n:,} ({(time.time() - t0) / 60:.1f}분)")
    finally:
        for h in handles:
            h.remove()
    if n == 0:
        raise RuntimeError("추론 토큰이 없음")
    out = [{g: acc[(i, g)] / n for g in HOOK_ON} for i in range(len(layers))]
    return out, n


def run_hs(log=print):
    """보류 궤적을 만들고(없으면) H_s 를 모아 저장한다. 이미 있으면 건너뛴다."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .probe import _end_token_id

    if hs_meta_path().exists() and all(hs_path(i).exists() for i in range(json.loads(
            hs_meta_path().read_text())["n_layers"])):
        log(f"[rres] H_s 이미 있음 ({hs_meta_path()})")
        return json.loads(hs_meta_path().read_text())
    t0 = time.time()
    generate_traces(log)
    hf_id = axes()["models"][MODEL]["hf_id"]
    tok = AutoTokenizer.from_pretrained(hf_id)
    end_id = _end_token_id(tok)
    if end_id is None:
        raise RuntimeError("</think> 가 한 토큰이 아님")
    recs = {}
    for r in store.read(trace_path()):
        if "id" in r:
            recs[r["id"]] = r
    order = [it["id"] for it in json.loads(HELDOUT.read_text(encoding="utf-8"))["items"]]
    missing = [k for k in order if k not in recs]
    if missing:
        raise RuntimeError(f"보류 궤적이 없는 문제 {len(missing)}개: {missing[:3]}")
    used, total = plan_traces([recs[k] for k in order], end_id)
    seqs = [(r["prompt_ids"] + r["gen_ids"], len(r["prompt_ids"]), len(r["prompt_ids"]) + k) for r, k in used]
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa").eval()
    dev = next(model.parameters()).device
    hs, n = collect_hs(model, seqs, dev, log)
    for i, h in enumerate(hs):
        p = hs_path(i)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        torch.save({g: t.cpu() for g, t in h.items()}, tmp)
        os.replace(tmp, p)
    meta = {"model": MODEL, "hf_id": hf_id, "heldout": str(HELDOUT.relative_to(ROOT)), "sampling": trace_sampling(),
            "seed_offset": SEED_OFFSET, "target_tokens": TARGET_TOKENS, "n_reasoning_tokens": n,
            "n_traces_used": len(used), "n_traces": len(order), "n_layers": len(hs), "end_token_id": end_id,
            "dtype": "float32", "tf32": False,
            "per_trace": [{"id": r["id"], "prompt_tokens": len(r["prompt_ids"]), "gen_tokens": r["n_gen_tokens"],
                           "reasoning_tokens": k, "truncated": r["truncated"], "has_end": end_id in r["gen_ids"]}
                          for r, k in used],
            "git_commit": _git_commit(), "gpu": torch.cuda.get_device_name(0),
            "minutes": round((time.time() - t0) / 60, 1)}
    _write_json(hs_meta_path(), meta)
    log(f"[rres] H_s: 궤적 {len(used)}/{len(order)}개, 추론 토큰 {n:,} → {hs_path(0).parent}")
    del model
    torch.cuda.empty_cache()
    return meta


# ---------------------------------------------------------------- R (GPU)

def layer_terms(W, Q, H):
    """(N, D) = (tr(E H Eᵀ), tr(W H Wᵀ)), E = Q − W. W, Q: [out, in] float32, H: [in, in] float32. float 로 반환."""
    E = Q - W
    return float(((E @ H) * E).double().sum()), float(((W @ H) * W).double().sum())


def aggregate(terms):
    """terms = [(layer, kind, N, D)] → R 전체·종류별 (합의 비). 층별 값은 terms 그대로."""
    import math

    N = sum(t[2] for t in terms)
    D = sum(t[3] for t in terms)
    by_kind = {}
    for k in KINDS:
        n = sum(t[2] for t in terms if t[1] == k)
        d = sum(t[3] for t in terms if t[1] == k)
        if d > 0:
            by_kind[k] = {"N": n, "D": d, "R": n / d}
    R = N / D
    return {"R": R, "log_R": math.log(R) if R > 0 else None, "N": N, "D": D, "by_kind": by_kind,
            "n_linear": len(terms)}


class Weights:
    """safetensors 폴더(여러 조각)에서 이름으로 텐서를 읽는다(모델 전체를 올리지 않는다)."""

    def __init__(self, folder):
        from safetensors import safe_open

        self.folder = Path(folder)
        self.where = {}
        files = sorted(self.folder.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"{folder}: safetensors 없음")
        for f in files:
            with safe_open(str(f), framework="pt") as h:
                for k in h.keys():
                    self.where[k] = f

    def get(self, name, device="cpu"):
        from safetensors import safe_open

        with safe_open(str(self.where[name]), framework="pt", device=str(device)) as h:
            return h.get_tensor(name)


def hub_folder(hf_id):
    from huggingface_hub import snapshot_download

    return snapshot_download(hf_id, allow_patterns=["*.safetensors", "*.json"])


def weight_name(layer, kind):
    return f"model.layers.{layer}.{SUBMODULE[kind]}.weight"


def measure_one(get_w, get_q, hs, n_layers):
    """한 설정의 (layer, kind, N, D) 목록. get_w·get_q(이름) → 텐서(같은 장치), hs: [{group: H}]."""
    terms = []
    for i in range(n_layers):
        for k in KINDS:
            W = get_w(weight_name(i, k)).float()
            Q = get_q(weight_name(i, k)).float()
            if W.shape != Q.shape:
                raise RuntimeError(f"층 {i} {k}: 모양이 다름 {tuple(W.shape)} vs {tuple(Q.shape)}")
            n, d = layer_terms(W, Q, hs[i][GROUP[k]])
            terms.append((i, k, n, d))
    return terms


def _quant_record(path):
    p = Path(path) / "QUANT_DONE"
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    return {k: s.get(k) for k in ("method", "bits", "group", "damp", "windows", "cholesky_fallback", "clip") if k in s}


def run_measure(prefixes, cleanup=False, log=print):
    """설정마다 R 을 재고 results/acl/rres/<prefix>.json 에 쓴다. 이미 있으면 건너뛴다.
    볼륨에 없는 모델은 같은 창(git)으로 다시 만든다(lock). P8 의 E1 draw 1 은 다시 만들지 않고 건너뛴다.
    cleanup: 여기서 다시 만든 모델은 잰 뒤 지운다."""
    import torch

    from . import quantize
    from .probe import record_check

    todo = [p for p in prefixes if not out_path(p).exists()]
    for p in prefixes:
        if p not in todo:
            log(f"[rres] 이미 있음: {out_path(p)}")
    if not todo:
        return []
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    meta = json.loads(hs_meta_path().read_text())
    n_layers = meta["n_layers"]
    dev = torch.device("cuda")
    t_load = time.time()
    hs = [{g: t.to(dev) for g, t in torch.load(hs_path(i)).items()} for i in range(n_layers)]
    hf_id = axes()["models"][MODEL]["hf_id"]
    base = Weights(hub_folder(hf_id))
    base_w = {weight_name(i, k): base.get(weight_name(i, k), dev) for i in range(n_layers) for k in KINDS}   # BF16 그대로
    log(f"[rres] H_s {n_layers}층·BF16 선형층 가중치 GPU 적재 ({(time.time() - t_load) / 60:.1f}분)")
    done = []
    for prefix in todo:
        t0 = time.time()
        cell = parse(f"{prefix}__samp__math500")
        existed = quantize.is_done(cell)
        if not existed and prefix in P8_PREFIXES:
            log(f"[rres] 건너뜀: {prefix} (P8 이 만든 모델이 볼륨에 없음; 여기서 다시 만들지 않는다)")
            continue
        try:
            with store.Lock(f"quant__{prefix}"):
                path = quantize.ensure(cell, log=log)
        except store.LockHeld as e:   # 다른 Pod 가 같은 모델을 만들거나 쓰는 중 → 이번에는 건너뛴다(다시 돌리면 잰다)
            log(f"[rres] 건너뜀: {prefix} (lock: {e})")
            continue
        quant = Weights(path)
        norm_same = bool(torch.equal(base.get("model.norm.weight"), quant.get("model.norm.weight")))
        terms = measure_one(base_w.__getitem__, lambda nm: quant.get(nm, dev), hs, n_layers)
        res = aggregate(terms)
        rec = _quant_record(path)
        res.update({
            "prefix": prefix, "model": MODEL, "hf_id": hf_id, "model_path": str(path), "requantized": not existed,
            "quant": rec, **(record_check(prefix, json.loads((Path(path) / "QUANT_DONE").read_text()))
                             if not existed else {}),
            "norm_weight_identical": norm_same,
            "per_linear": [{"layer": i, "kind": k, "N": n, "D": d} for i, k, n, d in terms],
            "hs": {k: meta[k] for k in ("n_reasoning_tokens", "n_traces_used", "git_commit")},
            "git_commit": _git_commit(), "gpu": torch.cuda.get_device_name(0), "tf32": False,
            "minutes": round((time.time() - t0) / 60, 1)})
        _write_json(out_path(prefix), res)
        log(f"[rres] {prefix}: R {res['R']:.6f} (다시 만듦 {not existed}, {res['minutes']}분) → {out_path(prefix)}")
        done.append(prefix)
        if cleanup and not existed:
            shutil.rmtree(path, ignore_errors=True)
            log(f"[rres] 다시 만든 모델 삭제: {path}")
    del hs, base_w
    torch.cuda.empty_cache()
    return done


# ---------------------------------------------------------------- 결정성 점검 (GPU)

def detcheck_path(prefix):
    return out_dir() / f"detcheck_{prefix}.json"


def compare_weights(names, saved, fresh):
    """이름 목록의 두 텐서 묶음을 비교: 비트 단위 같은 수, 최대 절대 차이."""
    import torch

    same, max_diff, diff_names = 0, 0.0, []
    for nm in names:
        a, b = saved(nm), fresh(nm)
        if a.dtype == b.dtype and torch.equal(a, b):
            same += 1
        else:
            diff_names.append(nm)
            max_diff = max(max_diff, float((a.float() - b.float()).abs().max()))
    return {"n": len(names), "n_identical": same, "max_abs_diff": max_diff, "identical": same == len(names),
            "differing": diff_names[:20]}


def run_detcheck(prefix, log=print):
    """볼륨의 원래 양자화 모델(prefix)을 같은 창·설정으로 메모리에서 다시 양자화해 선형층 가중치를 비교한다(저장하지 않음)."""
    import torch
    from transformers import AutoModelForCausalLM

    from . import calib, quantize
    from ..quant import quantize_model

    if detcheck_path(prefix).exists():
        log(f"[rres] 이미 있음: {detcheck_path(prefix)}")
        return json.loads(detcheck_path(prefix).read_text())
    cell = parse(f"{prefix}__samp__math500")
    if not quantize.is_done(cell):
        raise RuntimeError(f"{prefix}: 볼륨에 원래 모델이 없음")
    t0 = time.time()
    s = quantize.spec(cell)
    q = cell.quant()
    if q.get("source"):
        calib.ensure_windows(cell.model, q["source"], log=log, seed=q.get("seed", 0))
    model = AutoModelForCausalLM.from_pretrained(s["hf_id"], torch_dtype=torch.bfloat16, device_map="cuda").eval()
    windows = torch.load(s["windows"]).long() if s["windows"] else None
    quantize_model(model, s["method"], s["bits"], s["group"], windows=windows, weights=None, ckpt_dir=None,
                   damp=s["damp"], mb=s["mb"], awq_clip=bool(s.get("clip")),
                   progress=lambda j, n, dt: log(f"[rres] 결정성 점검 {prefix} 층 {j}/{n} ({dt / 60:.1f}분)"))
    saved = Weights(quantize.model_path(cell))
    mods = dict(model.named_modules())
    names = [weight_name(i, k) for i in range(len(model.model.layers)) for k in KINDS]
    res = compare_weights(names, lambda nm: saved.get(nm),
                          lambda nm: mods[nm[:-len(".weight")]].weight.data.detach().cpu())
    res.update({"prefix": prefix, "windows": s["windows"], "quant_done": _quant_record(quantize.model_path(cell)),
                "git_commit": _git_commit(), "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__, "minutes": round((time.time() - t0) / 60, 1)})
    _write_json(detcheck_path(prefix), res)
    log(f"[rres] 결정성 점검 {prefix}: 같은 텐서 {res['n_identical']}/{res['n']}, 최대 차이 {res['max_abs_diff']:.3g}")
    del model
    torch.cuda.empty_cache()
    return res
