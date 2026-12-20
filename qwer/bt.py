"""QWER-BT: 블록 튜닝 + 종료/망설임 확률 정합 (논문 식 4). EfficientQAT 의 두 단계 구조를 따른다.

1단계 Block-AP: 디코더 블록을 앞에서부터 하나씩, 가중치와 그룹 scale 을 STE 로 학습해
    FP 블록 출력을 (엔트로피 토큰 가중) 재구성한다. 블록마다 체크포인트 → 끊기면 다음 블록부터.
2단계 E2E-QP: 정수 코드는 고정하고 scale 만 전체 모델로 학습한다. 손실은
    Σ_t w_t KL(p_FP ‖ p_Q) + λ [BKL(π^C) + BKL(π^M)]  (C: 종료 토큰, M: 망설임 토큰).
    일정 step 마다 체크포인트.
결과는 fake-quant(역양자화한 BF16) 가중치를 가진 일반 HF 모델이라 vLLM 으로 그대로 평가된다.
"""
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant import find_params

BOXED_STRINGS = ["\\boxed", " \\boxed"]
HESITATION_STRINGS = ["Wait", " Wait", "But", " But", "Alternatively", " Alternatively", "Hmm", " Hmm"]


class _Stop(Exception):
    pass


def _round_ste(x):
    return (x.round() - x).detach() + x


def _set_module(root, name, new):
    parent, _, child = name.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, child, new)


def _linears(module):
    return {n: m for n, m in module.named_modules() if isinstance(m, nn.Linear)}


def _cast(obj, dtype):
    if torch.is_tensor(obj):
        return obj.to(dtype) if obj.is_floating_point() else obj
    if isinstance(obj, tuple):
        return tuple(_cast(o, dtype) for o in obj)
    if isinstance(obj, list):
        return [_cast(o, dtype) for o in obj]
    return obj


def _run(layer, x, kw):
    out = layer(x, **kw)
    return out[0] if isinstance(out, tuple) else out


class BlockAPLinear(nn.Module):
    """Block-AP: 가중치와 그룹 scale 을 학습, zero point 는 초기값 고정. 반올림은 STE."""

    def __init__(self, lin, bits, group):
        super().__init__()
        W = lin.weight.data.float()
        out_f, in_f = W.shape
        assert in_f % group == 0, f"in_features {in_f} 가 group {group} 로 나눠지지 않음"
        self.shape, self.group, self.maxq = (out_f, in_f), group, 2**bits - 1
        s, z = find_params(W.reshape(-1, group), self.maxq)
        self.weight = nn.Parameter(W)
        self.scale = nn.Parameter(s.reshape(out_f, in_f // group, 1))
        self.register_buffer("zero", z.reshape(out_f, in_f // group, 1))
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.data.float(), requires_grad=False)

    def codes(self):
        with torch.no_grad():
            Wg = self.weight.reshape(self.shape[0], -1, self.group)
            s = self.scale.clamp(min=1e-8)
            q = torch.clamp(torch.round(Wg / s) + self.zero, 0, self.maxq)
            return q.to(torch.uint8), self.zero.clone(), s.clone()

    def forward(self, x):
        Wg = self.weight.reshape(self.shape[0], -1, self.group)
        s = self.scale.clamp(min=1e-8)
        q = torch.clamp(_round_ste(Wg / s) + self.zero, 0, self.maxq)
        return F.linear(x, ((q - self.zero) * s).reshape(self.shape).to(x.dtype), self.bias)


class ScaleLinear(nn.Module):
    """E2E-QP: 정수 코드·zero 고정, scale 만 학습."""

    def __init__(self, q, zero, scale, bias):
        super().__init__()
        self.register_buffer("q", q)
        self.register_buffer("zero", zero.float())
        self.scale = nn.Parameter(scale.float())
        self.bias = bias

    def weight_q(self):
        W = (self.q.float() - self.zero) * self.scale.clamp(min=1e-8)
        return W.reshape(self.q.shape[0], -1)

    def forward(self, x):
        return F.linear(x, self.weight_q().to(x.dtype), self.bias)


def _plain(weight, bias, dtype):
    lin = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, device=weight.device, dtype=dtype)
    lin.weight.data.copy_(weight.to(dtype))
    if bias is not None:
        lin.bias.data.copy_(bias.to(dtype))
    return lin


def token_ids(tok, strings):
    ids = set()
    for s in strings:
        enc = tok.encode(s, add_special_tokens=False)
        if enc:
            ids.add(enc[0])
    return sorted(ids)


def commit_ids(tok):
    """종료 토큰 C: </think>, EOS, 그리고 \\boxed 의 `boxed` 조각.

    \\boxed 는 `\\` + `boxed` 로 나뉘는데 `\\` 는 \\frac 등 모든 LaTeX 명령의 시작이라 C 에 넣으면 안 된다.
    """
    think = tok.encode("</think>", add_special_tokens=False)
    if len(think) != 1:
        raise ValueError(f"</think> 가 토큰 하나가 아님: {think}")
    ids = set(think)
    for s in BOXED_STRINGS:
        piece = next((t for t in tok.encode(s, add_special_tokens=False)
                      if any(c.isalpha() for c in tok.decode([t]))), None)
        if piece is not None:
            ids.add(piece)
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return sorted(ids)


def _bkl(a, b, eps=1e-6):
    a, b = a.clamp(eps, 1 - eps), b.clamp(eps, 1 - eps)
    return a * (a / b).log() + (1 - a) * ((1 - a) / (1 - b)).log()


def block_ap(model, windows, weights, bits, group, cfg, ckpt_dir, progress=None, log=print):
    """1단계. 반환: {linear 전체 이름: (q, zero, scale)} — 2단계에서 쓴다."""
    dev = next(model.parameters()).device
    layers = model.model.layers
    mb = cfg.get("mb", 2)
    n = len(windows) // mb * mb
    windows = windows[:n]
    weights = torch.ones(windows.shape, dtype=torch.float32) if weights is None else weights[:n].float()
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cks = [ckpt_dir / f"block_{i:03d}.pt" for i in range(len(layers))]
    codes = {}
    model.requires_grad_(False)

    if all(c.exists() for c in cks):  # 1단계는 이미 끝남: 상태만 불러오기
        for i, layer in enumerate(layers):
            saved = torch.load(cks[i], map_location=dev)
            layer.load_state_dict(saved["state"])
            codes.update({f"model.layers.{i}.{k}": v for k, v in saved["codes"].items()})
        return codes

    # 0번 블록의 입력과 호출 인자(위치 임베딩 등)를 잡아 둔다
    cap = {}

    def pre(mod, args, kwargs):
        cap["x"] = args[0] if args else kwargs["hidden_states"]
        cap["kw"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        raise _Stop

    h = layers[0].register_forward_pre_hook(pre, with_kwargs=True)
    xs = []
    with torch.no_grad():
        for b in range(0, n, mb):
            try:
                model(input_ids=windows[b:b + mb].to(dev), use_cache=False)
            except _Stop:
                xs.append(cap["x"].detach())
    h.remove()
    kw, kw32 = cap["kw"], _cast(cap["kw"], torch.float32)
    x_fp = torch.cat(xs)
    x_q = x_fp.clone()
    wts = weights.to(dev)
    t0 = time.time()

    for i, layer in enumerate(layers):
        with torch.no_grad():
            y_fp = torch.cat([_run(layer, x_fp[b:b + mb], kw) for b in range(0, n, mb)])
        if cks[i].exists():
            saved = torch.load(cks[i], map_location=dev)
            layer.load_state_dict(saved["state"])
            codes.update({f"model.layers.{i}.{k}": v for k, v in saved["codes"].items()})
        else:
            dtype = next(layer.parameters()).dtype
            layer.float()
            lin = _linears(layer)
            for name, m in lin.items():
                _set_module(layer, name, BlockAPLinear(m, bits, group))
            qmods = {name: layer.get_submodule(name) for name in lin}
            opt = torch.optim.AdamW([{"params": [m.weight for m in qmods.values()], "lr": cfg.get("lr_w", 2e-5)},
                                     {"params": [m.scale for m in qmods.values()], "lr": cfg.get("lr_s", 1e-4)}],
                                    weight_decay=0)
            for _ in range(cfg.get("epochs_block", 2)):
                for b in torch.randperm(n // mb).tolist():
                    sl = slice(b * mb, (b + 1) * mb)
                    out = _run(layer, x_q[sl].float(), kw32)
                    err = ((out - y_fp[sl].float()) ** 2).mean(-1)
                    loss = (err * wts[sl]).sum() / wts[sl].sum()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            layer_codes = {}
            for name, m in qmods.items():
                q, z, s = m.codes()
                layer_codes[name] = (q, z, s)
                W = ((q.float() - z) * s).reshape(m.shape)
                _set_module(layer, name, _plain(W, m.bias, dtype))
            layer.to(dtype)
            layer.requires_grad_(False)
            del opt
            tmp = cks[i].with_suffix(".tmp")
            torch.save({"state": layer.state_dict(), "codes": layer_codes, "loss": loss.item()}, tmp)
            os.replace(tmp, cks[i])
            codes.update({f"model.layers.{i}.{k}": v for k, v in layer_codes.items()})
            log(f"Block-AP 블록 {i + 1}/{len(layers)} 손실 {loss.item():.3e}")
        with torch.no_grad():
            x_q = torch.cat([_run(layer, x_q[b:b + mb], kw) for b in range(0, n, mb)])
        x_fp = y_fp
        if progress:
            progress(i + 1, len(layers), time.time() - t0)
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return codes


def e2e_qp(model, teacher, codes, windows, weights, tok, cfg, ckpt_path, progress=None, log=print):
    """2단계. scale 만 학습하고, 끝나면 모델의 선형층을 fake-quant 가중치를 가진 nn.Linear 로 되돌린다."""
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    model.requires_grad_(False)
    for name, (q, z, s) in codes.items():
        m = model.get_submodule(name)
        _set_module(model, name, ScaleLinear(q.to(dev), z.to(dev), s.to(dev), m.bias))
    scales = {name: model.get_submodule(name).scale for name in codes}
    lam = cfg.get("lambda", 1.0)
    C = torch.tensor(commit_ids(tok), device=dev)
    M = torch.tensor(token_ids(tok, HESITATION_STRINGS), device=dev)
    weights = torch.ones(windows.shape) if weights is None else weights.float()
    steps = cfg.get("epochs_e2e", 2) * len(windows)
    opt = torch.optim.AdamW(scales.values(), lr=cfg.get("lr_e2e", 2e-5), weight_decay=0)
    start = 0
    ckpt_path = Path(ckpt_path)
    if ckpt_path.exists():
        saved = torch.load(ckpt_path, map_location=dev)
        with torch.no_grad():
            for name, s in saved["scales"].items():
                scales[name].copy_(s)
        opt.load_state_dict(saved["opt"])
        start = saved["step"]
        log(f"E2E-QP {start}/{steps} step 부터 재개")
    if cfg.get("grad_checkpointing", True) and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    order = torch.randperm(len(windows), generator=torch.Generator().manual_seed(0)).tolist()
    t0 = time.time()
    for step in range(start, steps):
        i = order[step % len(windows)]
        ids = windows[i:i + 1].to(dev)
        w = weights[i:i + 1].to(dev)
        with torch.no_grad():
            lt = torch.log_softmax(teacher(input_ids=ids, use_cache=False).logits.float(), -1)
        ls = torch.log_softmax(model(input_ids=ids, use_cache=False).logits.float(), -1)
        kl = (lt.exp() * (lt - ls)).sum(-1)
        loss = (w * kl).sum() / w.sum()
        if lam > 0:
            pt, ps = lt.exp(), ls.exp()
            loss = loss + lam * (_bkl(pt[..., C].sum(-1), ps[..., C].sum(-1))
                                 + _bkl(pt[..., M].sum(-1), ps[..., M].sum(-1))).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % cfg.get("ckpt_every", 50) == 0 or step + 1 == steps:
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"step": step + 1, "opt": opt.state_dict(),
                        "scales": {k: v.detach() for k, v in scales.items()}}, tmp)
            os.replace(tmp, ckpt_path)
        if progress:
            progress(step + 1, steps, loss.item(), time.time() - t0)
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    with torch.no_grad():
        for name in codes:
            m = model.get_submodule(name)
            _set_module(model, name, _plain(m.weight_q(), m.bias, dtype))
    return model
