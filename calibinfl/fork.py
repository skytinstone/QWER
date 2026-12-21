"""REPO-Fork: 분기 토큰 보호. 진단(양자화 손상은 길이가 아니라 소수의 판단 지점에서의 오류)에서 나온 하나의 신호로
가중치 복원과 KV 캐시 비트 배분을 함께 정한다.

분기 토큰: BF16 교사와 양자화 학생의 다음 토큰 분포가 크게 갈리는 위치. 총변동거리 TV(p_T, p_S) 는
"같은 문맥에서 두 모델이 다른 토큰을 고를 확률"의 최솟값(최적 결합)이라, 궤적이 갈라지는 지점의 직접적인 척도다.
각 창에서 TV 상위 rho 비율 위치를 분기 토큰으로 본다.

1) 분기 토큰 집중 복원: GPTQ W3 가중치는 고정하고 저랭크 보정(LoRA)만 학습한다.
       L = mean_t KL(p_T || p_S) + gamma * mean_{t in F} KL(p_T || p_S) + lam * BKL(종료 토큰 질량)
   gamma = 0 이면 균일 KL 증류(대조군). 첫 항과 종료 질량 항은 v2(REPO-BT)에서 본 '끝내지 못함' 실패를 막는 장치다.
   학습 중에 실제 배포할 KV 양자화를 켜면(학생만) 가중치 오류와 KV 오류를 함께 보정한다.
2) 분기 기준 KV 비트 배분: 층 하나씩 KV 를 양자화했을 때 분기 토큰에서 교사와의 KL 이 얼마나 늘어나는지 재고,
   가장 민감한 층을 KV 압축에서 뺀다. 경계층(앞 2·뒤 2)을 빼는 기본 규칙과 같은 개수라 메모리가 같다.

KV 양자화 흉내(학습·민감도용)는 vLLM TurboQuant 문서의 설명을 따른다: 키는 Hadamard 회전 + 좌표별 Lloyd-Max
스칼라 양자화(노름은 fp16 로 따로), 값은 벡터별 균일 양자화(fp16 scale·zero). RoPE 를 적용한 뒤(캐시에 들어가는 값)에
양자화한다. 평가는 vLLM 의 실제 TurboQuant 로 한다.
"""
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import bt

# preset: (키 비트 또는 "fp8", 값 비트, 노름 보정)
PRESETS = {"turboquant_k8v4": ("fp8", 4, False), "turboquant_4bit_nc": (4, 4, True),
           "turboquant_k3v4_nc": (3, 4, True), "turboquant_3bit_nc": (3, 3, True)}
ATTN_NAME = "calibinfl_tq"


# ---------------------------------------------------------------- KV 양자화 흉내

_CENT = {}


def lloyd_max(bits, iters=300, grid=40000):  # 짝수 격자: 0 을 지나지 않아 좌우 대칭이 유지된다
    """표준정규분포의 Lloyd-Max 대표값 2^bits 개(오름차순, float64). 회전한 단위벡터의 좌표는 N(0, 1/d) 에 가깝다."""
    if bits not in _CENT:
        x = torch.linspace(-9, 9, grid, dtype=torch.float64)
        pdf = torch.exp(-x * x / 2)
        n = 2 ** bits
        c = torch.special.ndtri((torch.arange(n, dtype=torch.float64) + 0.5) / n)
        for _ in range(iters):
            edges = (c[1:] + c[:-1]) / 2
            idx = torch.bucketize(x, edges)
            num = torch.zeros(n, dtype=torch.float64).index_add_(0, idx, x * pdf)
            den = torch.zeros(n, dtype=torch.float64).index_add_(0, idx, pdf)
            c = num / den.clamp(min=1e-300)
        _CENT[bits] = c
    return _CENT[bits]


_HAD = {}


def hadamard(d, device=None, dtype=torch.float32):
    """정규화한 Sylvester Hadamard 행렬 (대칭·직교, H @ H = I)."""
    if d & (d - 1):
        raise ValueError(f"Hadamard 회전은 2의 거듭제곱 차원만 지원: {d}")
    key = (d, str(device), dtype)
    if key not in _HAD:
        H = torch.ones(1, 1, dtype=torch.float64)
        while H.shape[0] < d:
            H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
        _HAD[key] = (H / math.sqrt(d)).to(device=device, dtype=dtype)
    return _HAD[key]


def fake_key(x, bits, norm_correction=True):
    """키 벡터(마지막 차원 = head_dim)를 TurboQuant 처럼 양자화했다가 되돌린 값."""
    if bits == "fp8":
        return x.to(torch.float8_e4m3fn).to(x.dtype)
    d = x.shape[-1]
    H = hadamard(d, x.device)
    xf = x.float()
    norm = xf.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    y = (xf / norm) @ H
    c = (lloyd_max(bits) / math.sqrt(d)).to(device=x.device, dtype=torch.float32)
    yq = c[torch.bucketize(y, (c[1:] + c[:-1]) / 2)]
    if norm_correction:
        yq = yq / yq.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return ((yq @ H) * norm.half().float()).to(x.dtype)


def fake_value(x, bits):
    """값 벡터를 벡터별 비대칭 균일 양자화(fp16 scale·zero)했다가 되돌린 값."""
    xf = x.float()
    lo, hi = xf.amin(-1, keepdim=True), xf.amax(-1, keepdim=True)
    maxq = 2 ** bits - 1
    scale = ((hi - lo) / maxq).clamp(min=1e-8).half().float()
    zero = lo.half().float()
    q = torch.clamp(torch.round((xf - zero) / scale), 0, maxq)
    return (q * scale + zero).to(x.dtype)


def _ste(x, f):
    """순전파는 f(x), 역전파는 항등(straight-through)."""
    return x + (f(x) - x).detach()


def _tq_attention(module, query, key, value, attention_mask, **kw):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    spec = getattr(module, "_calibinfl_kv", None)
    if spec is not None:
        kb, vb, nc = spec
        key = _ste(key, lambda t: fake_key(t, kb, nc))
        value = _ste(value, lambda t: fake_value(t, vb))
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)


def set_kv_quant(model, preset=None, skip=(), only=None):
    """학생 모델의 KV 양자화를 켜고 끈다. skip: 압축하지 않을 층 번호, only: 이 층들만 압축(민감도 측정용)."""
    from transformers import AttentionInterface

    if ATTN_NAME not in AttentionInterface._global_mapping:
        AttentionInterface.register(ATTN_NAME, _tq_attention)
    if model.config._attn_implementation != ATTN_NAME:
        model.set_attn_implementation(ATTN_NAME)
    skip = {int(s) for s in skip}
    for i, layer in enumerate(model.model.layers):
        on = preset is not None and i not in skip and (only is None or i in only)
        layer.self_attn._calibinfl_kv = PRESETS[preset] if on else None


def kv_bytes_per_token(cfg, preset=None, skip=()):
    """토큰 하나의 KV 캐시 바이트(모든 층). 키 노름 fp16 2바이트, 값 scale·zero fp16 4바이트."""
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    heads, L = cfg.num_key_value_heads, cfg.num_hidden_layers
    if preset is None or preset in ("bf16", "auto"):
        return L * heads * 2 * d * 2
    if preset.startswith("fp8"):
        return L * heads * 2 * d
    kb, vb, _ = PRESETS[preset]
    kbytes = d if kb == "fp8" else math.ceil(d * kb / 8) + 2
    vbytes = math.ceil(d * vb / 8) + 4
    skip = {int(s) for s in skip}
    return heads * sum(2 * d * 2 if i in skip else kbytes + vbytes for i in range(L))


# ---------------------------------------------------------------- 저랭크 보정

class LoRALinear(nn.Module):
    """y = W_q x + s * B A x. W_q(GPTQ 역양자화 가중치)는 고정, A·B 만 float32 로 학습."""

    def __init__(self, base, r, alpha, generator):
        super().__init__()
        self.base = base
        base.requires_grad_(False)
        out_f, in_f = base.weight.shape
        dev = base.weight.device
        self.A = nn.Parameter((torch.randn(r, in_f, generator=generator) / math.sqrt(in_f)).to(dev))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=dev))
        self.s = alpha / r

    def forward(self, x):
        return self.base(x) + (F.linear(F.linear(x.float(), self.A), self.B) * self.s).to(x.dtype)

    def merged(self):
        W = self.base.weight.float() + self.s * (self.B.detach() @ self.A.detach())
        return bt._plain(W, self.base.bias, self.base.weight.dtype)


def attach_lora(model, r, alpha, seed=0):
    """디코더 블록의 모든 선형층에 LoRA 를 붙인다. 반환: {이름: LoRALinear}."""
    g = torch.Generator().manual_seed(seed)
    model.requires_grad_(False)
    names = [n for n, m in model.model.layers.named_modules() if isinstance(m, nn.Linear)]
    out = {}
    for n in names:
        full = f"model.layers.{n}"
        mod = LoRALinear(model.get_submodule(full), r, alpha, g)
        bt._set_module(model, full, mod)
        out[full] = mod
    return out


def lora_state(loras):
    return {n: {"A": m.A.detach().cpu(), "B": m.B.detach().cpu()} for n, m in loras.items()}


def load_lora_state(loras, state):
    with torch.no_grad():
        for n, m in loras.items():
            m.A.copy_(state[n]["A"].to(m.A.device))
            m.B.copy_(state[n]["B"].to(m.B.device))


def merge_lora(model, loras):
    for n, m in loras.items():
        bt._set_module(model, n, m.merged())
    return model


def lora_params(cfg, r):
    """LoRA 파라미터 수(디코더 블록의 모든 선형층)."""
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    h, i = cfg.hidden_size, cfg.intermediate_size
    q, kv = cfg.num_attention_heads * d, cfg.num_key_value_heads * d
    per = (h + q) + 2 * (h + kv) + (q + h) + 2 * (h + i) + (i + h)
    return r * per * cfg.num_hidden_layers


# ---------------------------------------------------------------- 분기 토큰 손실

def divergences(lt, ls):
    """위치별 KL(p_T || p_S) 와 TV(p_T, p_S). lt, ls: log-prob [B, T, V] (float32)."""
    pt = lt.exp()
    kl = (pt * (lt - ls)).sum(-1)
    with torch.no_grad():
        tv = 0.5 * (pt - ls.exp()).abs().sum(-1)
    return kl, tv


def fork_mask(tv, rho):
    """각 창(행)에서 TV 상위 rho 비율 위치."""
    k = max(1, int(round(rho * tv.shape[-1])))
    thr = tv.topk(k, dim=-1).values[..., -1:]
    return tv >= thr


def fork_loss(lt, ls, rho, gamma, commit=None, lam=0.0):
    """반환: (손실, 통계). gamma = 0 이면 균일 KL 증류."""
    kl, tv = divergences(lt, ls)
    mask = fork_mask(tv, rho)
    kl_fork = (kl * mask).sum() / mask.sum()
    loss = kl.mean() + gamma * kl_fork
    stats = {"kl": kl.mean().item(), "kl_fork": kl_fork.item(), "tv": tv.mean().item(),
             "tv_fork": (tv * mask).sum().item() / mask.sum().item()}
    if lam > 0 and commit is not None:
        b = bt._bkl(lt.exp()[..., commit].sum(-1), ls.exp()[..., commit].sum(-1)).mean()
        loss = loss + lam * b
        stats["bkl_commit"] = b.item()
    return loss, stats


def _logp(model, ids):
    return torch.log_softmax(model(input_ids=ids, use_cache=False).logits.float(), -1)


@torch.no_grad()
def holdout_divergence(teacher, student, windows, rho):
    """holdout 창에서 교사와의 평균 KL, 분기 토큰 KL, 평균 TV (학습 전후 비교용)."""
    dev = next(student.parameters()).device
    s = {"kl": 0.0, "kl_fork": 0.0, "tv": 0.0}
    for i in range(len(windows)):
        ids = windows[i:i + 1].long().to(dev)
        kl, tv = divergences(_logp(teacher, ids), _logp(student, ids))
        m = fork_mask(tv, rho)
        s["kl"] += kl.mean().item()
        s["kl_fork"] += ((kl * m).sum() / m.sum()).item()
        s["tv"] += tv.mean().item()
    return {k: v / len(windows) for k, v in s.items()}


def train(student, teacher, loras, windows, cfg, ckpt_path, commit=None, progress=None, log=print):
    """LoRA 만 학습한다. 일정 step 마다 체크포인트(끊기면 이어서). 반환: 마지막 통계 평균."""
    dev = next(student.parameters()).device
    params = [p for m in loras.values() for p in (m.A, m.B)]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    steps = cfg["epochs"] * len(windows)
    warm = max(1, int(cfg.get("warmup", 0.05) * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    order = torch.randperm(len(windows), generator=torch.Generator().manual_seed(cfg.get("seed", 0))).tolist()
    start, ckpt_path = 0, Path(ckpt_path)
    if ckpt_path.exists():
        saved = torch.load(ckpt_path, map_location=dev)
        load_lora_state(loras, saved["lora"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        start = saved["step"]
        log(f"LoRA 학습 {start}/{steps} step 부터 재개")
    if cfg.get("grad_checkpointing", True) and hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.train()
    commit_t = None if commit is None else torch.tensor(commit, device=dev)
    recent, t0 = [], time.time()
    for step in range(start, steps):
        ids = windows[order[step % len(windows)]:order[step % len(windows)] + 1].long().to(dev)
        with torch.no_grad():
            lt = _logp(teacher, ids)
        ls = _logp(student, ids)
        loss, st = fork_loss(lt, ls, cfg["rho"], cfg["gamma"], commit_t, cfg.get("lam_commit", 0.0))
        del lt
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.get("clip", 1.0))
        opt.step()
        sched.step()
        recent = (recent + [st])[-50:]
        if (step + 1) % cfg.get("ckpt_every", 50) == 0 or step + 1 == steps:
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"step": step + 1, "lora": lora_state(loras), "opt": opt.state_dict(),
                        "sched": sched.state_dict()}, tmp)
            os.replace(tmp, ckpt_path)
            avg = {k: sum(r[k] for r in recent) / len(recent) for k in recent[0]}
            log(f"LoRA step {step + 1}/{steps} " + " ".join(f"{k} {v:.4f}" for k, v in avg.items()))
        if progress:
            progress(step + 1, steps, loss.item(), time.time() - t0)
    student.eval()
    if hasattr(student, "gradient_checkpointing_disable"):
        student.gradient_checkpointing_disable()
    return {k: sum(r[k] for r in recent) / len(recent) for k in recent[0]} if recent else {}


# ---------------------------------------------------------------- KV 민감도

@torch.no_grad()
def kv_sensitivity(teacher, student, windows, preset, rho, progress=None):
    """층 하나씩 KV 를 양자화했을 때 교사와의 KL 증가량. 반환: {"fork": [L], "all": [L], "base_kl": .., "base_kl_fork": ..}
    분기 토큰은 KV 양자화를 끈 학생 기준으로 정한다(같은 위치에서 비교)."""
    dev = next(student.parameters()).device
    L = len(student.model.layers)
    fork, alltok = torch.zeros(L, dtype=torch.float64), torch.zeros(L, dtype=torch.float64)
    base_kl = base_fork = 0.0
    n = len(windows)
    for w in range(n):
        ids = windows[w:w + 1].long().to(dev)
        lt = _logp(teacher, ids)
        set_kv_quant(student, None)
        kl0, tv0 = divergences(lt, _logp(student, ids))
        m = fork_mask(tv0, rho)
        base_kl += kl0.mean().item()
        base_fork += ((kl0 * m).sum() / m.sum()).item()
        for layer in range(L):
            set_kv_quant(student, preset, only={layer})
            d = divergences(lt, _logp(student, ids))[0] - kl0
            fork[layer] += ((d * m).sum() / m.sum()).item()
            alltok[layer] += d.mean().item()
            if progress:
                progress(w * L + layer + 1, n * L)
        del lt
    set_kv_quant(student, None)
    return {"fork": (fork / n).tolist(), "all": (alltok / n).tolist(), "base_kl": base_kl / n,
            "base_kl_fork": base_fork / n}


def top_layers(scores, k):
    """점수가 큰 층 k 개 (층 번호 오름차순)."""
    return sorted(sorted(range(len(scores)), key=lambda i: -scores[i])[:k])


def boundary_layers(n_layers, n=2):
    n = min(n, n_layers // 2)
    return list(range(n)) + list(range(n_layers - n, n_layers))


# ---------------------------------------------------------------- KV 프로필 (원자료 한 번, 점수는 오프라인)

def _entropy(lt):
    return -(lt.exp() * lt).sum(-1)


@torch.no_grad()
def kv_profile(teacher, student, windows, preset, progress=None):
    """층별 KV 민감도 원자료. 모든 점수 변형(분기 정의, rho, 지표)과 절제 실험을 이 텐서들로 계산한다.

    teacher: BF16 모델(BF16 KV). student: 평가할 가중치의 모델. 같은 객체면(BF16 가중치) 기준 KL 은 0.
    반환(모두 CPU, [N, T] 또는 [N, L, T]):
      kl_base, tv_base   학생(KV 양자화 없음) vs 교사
      kl_full, tv_full   학생(모든 층 KV 양자화) vs 교사      → 'kv' 분기 정의
      ent                교사의 다음 토큰 엔트로피             → 'entropy' 분기 정의
      kl_layer, tv_layer 학생(층 l 만 KV 양자화) vs 교사
    """
    dev = next(student.parameters()).device
    L, (N, T) = len(student.model.layers), windows.shape
    out = {k: torch.zeros(N, T) for k in ("kl_base", "tv_base", "kl_full", "tv_full", "ent")}
    out["kl_layer"], out["tv_layer"] = torch.zeros(N, L, T, dtype=torch.float16), torch.zeros(N, L, T, dtype=torch.float16)
    same = teacher is student
    for w in range(N):
        ids = windows[w:w + 1].long().to(dev)
        set_kv_quant(student, None)
        lt = _logp(teacher, ids)
        out["ent"][w] = _entropy(lt)[0].cpu()
        if not same:
            kl, tv = divergences(lt, _logp(student, ids))
            out["kl_base"][w], out["tv_base"][w] = kl[0].cpu(), tv[0].cpu()
        set_kv_quant(student, preset)
        kl, tv = divergences(lt, _logp(student, ids))
        out["kl_full"][w], out["tv_full"][w] = kl[0].cpu(), tv[0].cpu()
        for layer in range(L):
            set_kv_quant(student, preset, only={layer})
            kl, tv = divergences(lt, _logp(student, ids))
            out["kl_layer"][w, layer] = kl[0].clamp(max=6e4).half().cpu()
            out["tv_layer"][w, layer] = tv[0].half().cpu()
            if progress:
                progress(w * L + layer + 1, N * L)
        del lt
    set_kv_quant(student, None)
    out.update(preset=preset, n_layers=L)
    return out


def fork_positions(prof, fork="kv", rho=0.1, idx=None):
    """분기 토큰 위치 [N, T] (bool). fork: kv | weights | entropy | all."""
    ref = {"kv": "tv_full", "weights": "tv_base", "entropy": "ent"}.get(fork)
    base = prof["kl_base"] if idx is None else prof["kl_base"][idx]
    if fork == "all":
        return torch.ones_like(base, dtype=torch.bool)
    x = prof[ref] if idx is None else prof[ref][idx]
    if fork == "weights" and float(x.abs().sum()) == 0:
        raise ValueError("BF16 가중치에는 'weights' 분기 정의를 쓸 수 없음 (학생 = 교사)")
    return fork_mask(x.float(), rho)


def layer_scores(prof, fork="kv", rho=0.1, metric="kl", idx=None):
    """층별 점수: 분기 토큰에서, 그 층만 KV 를 양자화했을 때 교사와의 괴리가 늘어난 양의 평균. idx: 쓸 창(절제용)."""
    sel = slice(None) if idx is None else idx
    m = fork_positions(prof, fork, rho, idx).float()           # [N, T]
    lay = prof[f"{metric}_layer"][sel].float()                 # [N, L, T]
    base = prof[f"{metric}_base"][sel].float().unsqueeze(1)    # [N, 1, T]
    d = (lay - base) * m.unsqueeze(1)
    return ((d.sum(-1) / m.sum(-1, keepdim=True).clamp(min=1)).mean(0)).tolist()


def random_layers(n_layers, k, seed):
    import random as _r

    return sorted(_r.Random(seed).sample(range(n_layers), k))
