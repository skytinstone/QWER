"""가중치 양자화: RTN, GPTQ, AWQ(스케일 탐색), REPO-PTQ(엔트로피 가중 Hessian GPTQ). 모두 fake-quant(역양자화한 BF16 값으로 저장).

정확도 평가는 fake-quant 모델로 하고(uniform weight-only 이므로 수치가 실제 packed 모델과 같음),
속도는 efficiency 단계에서 같은 비트·그룹의 packed 모델(GPTQModel)로 따로 잰다.
REPO-PTQ 는 GPTQ 의 Hessian H = Σ_t x_t x_tᵀ 를 H_w = Σ_t w_t x_t x_tᵀ 로 바꾼 것이다.
w_t = 1 + α · H_FP(t) / mean(H_FP), H_FP(t) 는 BF16 모델의 다음 토큰 엔트로피. α=0 이면 GPTQ 와 같다.
"""
import os
import time
from pathlib import Path

import torch
import torch.nn as nn


def find_params(x, maxq):
    """그룹(행별) 비대칭 scale/zero. 0 을 범위에 포함시킨다 (GPTQ 기본값과 같음)."""
    xmin = x.min(1).values.clamp(max=0)
    xmax = x.max(1).values.clamp(min=0)
    same = xmin == xmax
    xmin[same], xmax[same] = -1, 1
    scale = (xmax - xmin) / maxq
    zero = torch.round(-xmin / scale)
    return scale.unsqueeze(1), zero.unsqueeze(1)


def fake_quant(x, scale, zero, maxq):
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)


def rtn(W, bits, group):
    maxq = 2**bits - 1
    W = W.float()
    Q = torch.empty_like(W)
    for c in range(0, W.shape[1], group):
        s, z = find_params(W[:, c:c + group], maxq)
        Q[:, c:c + group] = fake_quant(W[:, c:c + group], s, z, maxq)
    return Q


CHOL_MAX_DAMP = 0.10   # float64 에서도 실패할 때 damp 를 0.01 씩 올리는 상한


class CholeskyError(RuntimeError):
    """float64 · damp CHOL_MAX_DAMP 까지 올려도 Cholesky 가 실패함. quantize_model 이 그 층의 Hessian 을 float64 로
    다시 모아 한 번 더 시도한다 (2026-12-29, r1q7 self draw 1)."""


def _chol_hinv(H):
    return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)


def hessian_inverse(H, damp, info=None):
    """GPTQ 의 Hinv (상삼각 Cholesky). 기본은 float32 · 주어진 damp (원래 구현과 같음).
    Cholesky 가 실패할 때만(극단적 활성값을 가진 층의 float32 수치 문제, 2026-12-18 R1-Distill-Qwen-7B down_proj):
    같은 damp 로 float64 에서 다시, 그래도 실패하면 damp 를 0.01 씩 CHOL_MAX_DAMP 까지 올린다.
    info(dict) 가 주어지면 대체 계산을 썼을 때 {"dtype": "float64", "damp": 쓴 값} 을 채운다."""
    ncol = H.shape[0]
    try:   # H 가 float32 면 .float() 는 아무것도 바꾸지 않는다. float64 H(아래 quantize_model 재시도)도 float32 로 돌려준다
        return _chol_hinv(H + torch.eye(ncol, device=H.device) * damp * torch.mean(torch.diag(H))).float()
    except torch.linalg.LinAlgError:
        pass
    if not torch.isfinite(H).all():
        raise RuntimeError("Hessian 에 inf/NaN 이 있음: 활성값 오버플로 확인 필요")
    H64 = H.double()
    eye = torch.eye(ncol, device=H.device, dtype=torch.float64)
    mean = torch.mean(torch.diag(H64))
    d = damp
    while d <= CHOL_MAX_DAMP + 1e-12:
        try:
            Hinv = _chol_hinv(H64 + eye * d * mean).float()
            if info is not None:
                info.update({"dtype": "float64", "damp": round(d, 4)})
            return Hinv
        except torch.linalg.LinAlgError:
            d += 0.01
    raise CholeskyError(f"Cholesky 실패: float64, damp {CHOL_MAX_DAMP} 까지 시도")


def gptq(W, H, bits, group, damp=0.01, block=128, info=None):
    """GPTQ (Frantar et al., 2023). block 은 group 의 배수여야 그룹 경계가 블록 안에서 맞는다."""
    assert block % group == 0
    maxq = 2**bits - 1
    W = W.float().clone()
    H = H.clone()
    ncol = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    Hinv = hessian_inverse(H, damp, info)
    Q = torch.zeros_like(W)
    for i1 in range(0, ncol, block):
        i2 = min(i1 + block, ncol)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if i % group == 0:
                s, z = find_params(W1[:, i:i + group], maxq)
            w = W1[:, i]
            q = fake_quant(w.unsqueeze(1), s, z, maxq).squeeze(1)
            Q1[:, i] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    return Q


AWQ_GRID = 20
AWQ_CLIP_GRID = 20        # AutoAWQ auto_clip 기본값: n_grid 20, max_shrink 0.5 → 축소 비율 0, 0.05, ..., 0.45
AWQ_MAX_SHRINK = 0.5
AWQ_NO_CLIP = ("q_proj", "k_proj")   # AutoAWQ 와 같이 q·k 는 클리핑하지 않는다(어텐션 점수 민감)


def awq_clip(W, H, bits, group, grid=AWQ_CLIP_GRID, max_shrink=AWQ_MAX_SHRINK):
    """AWQ 의 가중치 클리핑 탐색(AutoAWQ auto_clip)을 fake-quant 로. 반환: 클리핑 후 역양자화한 가중치.

    (행, 그룹)마다 최대 절대값을 (1 - i/grid) 배로 줄여 [-m, m] 로 자른 뒤 비대칭 RTN 하고, 그 그룹의 출력 오차
    d_g H_gg d_gᵀ (d_g = 원래 가중치 - 역양자화 값, H_gg = H 의 그 그룹 대각 블록) 가 가장 작은 i 를 고른다.
    AutoAWQ 는 표본 토큰으로 같은 양을 직접 계산한다(그룹 간 교차항 없음, 같은 정의). i = 0 은 클리핑 없는 RTN 과 같다.
    """
    W = W.float()
    maxq = 2**bits - 1
    R, C = W.shape
    if C % group:
        raise ValueError(f"입력 차원 {C} 가 그룹 {group} 로 나뉘지 않음")
    G = C // group
    Wg = W.reshape(R, G, group)
    Hb = torch.stack([H[g * group:(g + 1) * group, g * group:(g + 1) * group] for g in range(G)]).float()
    org_max = Wg.abs().amax(-1, keepdim=True)
    best_q, best_err = None, None
    for i in range(int(max_shrink * grid)):
        m = org_max * (1 - i / grid)
        Wc = torch.maximum(torch.minimum(Wg, m), -m)
        xmin = Wc.amin(-1, keepdim=True).clamp(max=0)
        xmax = Wc.amax(-1, keepdim=True).clamp(min=0)
        same = xmin == xmax
        xmin = torch.where(same, torch.full_like(xmin, -1), xmin)
        xmax = torch.where(same, torch.ones_like(xmax), xmax)
        scale = (xmax - xmin) / maxq
        zero = torch.round(-xmin / scale)
        q = scale * (torch.clamp(torch.round(Wc / scale) + zero, 0, maxq) - zero)
        D = Wg - q
        err = torch.einsum("rgi,gij,rgj->rg", D, Hb, D)
        if best_err is None:
            best_q, best_err = q, err
        else:
            better = err < best_err
            best_q = torch.where(better.unsqueeze(-1), q, best_q)
            best_err = torch.where(better, err, best_err)
    return best_q.reshape(R, C)


def awq(W, H, act_mean, bits, group, grid=AWQ_GRID, clip=False):
    """AWQ (Lin et al., 2024) 의 채널별 스케일 탐색을 fake-quant 로 구현한다.

    s = mean|x|^a (a 는 0..1 격자) 로 입력 채널을 키운 뒤 RTN 하고 다시 나눈다: Q = RTN(W diag(s)) diag(s)^-1.
    원 논문은 1/s 를 앞 연산(norm 등)에 접어 넣지만, fake-quant 에서는 가중치에서 바로 나눠도 같은 함수가 된다.
    오차는 출력 재구성 오차 tr(D H D^T) (D = W - Q) 로 재고, 가장 작은 a 를 고른다.
    clip=True 이면 고른 스케일에서 클리핑 탐색(awq_clip)을 더 한다(원 구현과 같은 순서: 스케일 → 클리핑).
    스케일된 가중치 W diag(s) 의 입력은 x / s 이므로 그 Hessian 은 diag(1/s) H diag(1/s) 이다.
    원 구현과의 차이: 같은 입력을 공유하는 선형층(q/k/v 등)마다 따로 탐색하고, 앞 층은 양자화된 상태로 다음 층 입력을 만든다
    (GPTQ 와 같은 순차 방식). clip=False 는 v1 구현 그대로다.
    반환: (Q, 고른 a).
    """
    W = W.float()
    x = act_mean.float().clamp(min=1e-8)
    best, best_err, best_a, best_s = None, None, None, None
    for k in range(grid + 1):
        a = k / grid if grid else 0.0
        s = x.pow(a)
        s = s / (s.max() * s.min()).sqrt()
        Q = rtn(W * s, bits, group) / s
        D = W - Q
        err = ((D @ H) * D).sum().item()
        if best_err is None or err < best_err:
            best, best_err, best_a, best_s = Q, err, a, s
    if clip:
        Hs = H / (best_s.unsqueeze(1) * best_s.unsqueeze(0))
        best = awq_clip(W * best_s, Hs, bits, group) / best_s
    return best, best_a


def rel_error(W, Q, H):
    """Hessian 가중 상대 재구성 오차 tr(ΔHΔᵀ)/tr(WHWᵀ): 층별 손실 그림에 쓴다."""
    W, Q = W.to(H.dtype), Q.to(H.dtype)   # float32 H 면 이전과 같다(.float()). float64 H 는 float64 로 계산
    D = W - Q
    return (((D @ H) * D).sum() / ((W @ H) * W).sum()).item()


@torch.no_grad()
def token_entropy(model, windows, mb=1, chunk=512):
    """BF16 모델의 위치별 다음 토큰 엔트로피 [N, T]. logit 메모리를 아끼려고 T 방향으로 잘라 계산."""
    out = torch.empty(windows.shape, dtype=torch.float32)
    dev = next(model.parameters()).device
    for b in range(0, len(windows), mb):
        ids = windows[b:b + mb].to(dev)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        for t in range(0, ids.shape[1], chunk):
            logp = torch.log_softmax(model.lm_head(hidden[:, t:t + chunk]).float(), -1)
            out[b:b + mb, t:t + chunk] = -(logp.exp() * logp).sum(-1).cpu()
    return out


class _Stop(Exception):
    pass


def _linears(layer):
    return {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}


def _collect_hessians(model, layer, lin, windows, weights, mb, dev, with_absum, dtype):
    """이 층 선형층들의 입력 Hessian Σ x xᵀ (토큰 가중이면 Σ w x xᵀ) 과 토큰 수, AWQ 용 Σ|x|. 층까지만 계산한다."""
    Hs = {n: torch.zeros(m.in_features, m.in_features, device=dev, dtype=dtype) for n, m in lin.items()}
    counts = dict.fromkeys(lin, 0.0)
    absum = {n: torch.zeros(m.in_features, device=dev) for n, m in lin.items()} if with_absum else None
    cur_w = [None]

    def make_hook(name):
        def hook(mod, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).to(dtype)
            if absum is not None:
                absum[name] += x.abs().sum(0)
            if cur_w[0] is None:
                Hs[name].addmm_(x.T, x)
                counts[name] += x.shape[0]
            else:
                w = cur_w[0].reshape(-1, 1).to(x)
                Hs[name].addmm_((x * w).T, x)
                counts[name] += w.sum().item()
        return hook

    def stop(mod, inp, out):
        raise _Stop

    handles = [m.register_forward_hook(make_hook(n)) for n, m in lin.items()]
    handles.append(layer.register_forward_hook(stop))  # 이 층까지만 계산
    try:
        for b in range(0, len(windows), mb):
            cur_w[0] = None if weights is None else weights[b:b + mb].to(dev)
            try:
                model(input_ids=windows[b:b + mb].to(dev), use_cache=False)
            except _Stop:
                pass
    finally:
        for h in handles:
            h.remove()
    return Hs, counts, absum


def _quantize_layer(model, layer, lin, method, bits, group, windows, weights, mb, dev, damp, awq_clip, dtype, i):
    """한 층의 선형층을 모두 양자화한다(가중치를 바꾼다). 반환: {선형층 이름: 상대 오차, ...}."""
    Hs, counts, absum = _collect_hessians(model, layer, lin, windows, weights, mb, dev, method == "awq", dtype)
    errs = {}
    for name, m in lin.items():
        H = Hs.pop(name) * (2 / counts[name])
        if method == "awq":
            Q, a = awq(m.weight.data, H, absum[name] / counts[name], bits, group,
                       clip=awq_clip and not any(t in name for t in AWQ_NO_CLIP))
            errs[name + ".awq_alpha"] = a
        elif method in ("gptq", "calibinfl_ptq"):  # calibinfl_ptq 는 가중 Hessian 을 쓰는 GPTQ
            fb = {}
            try:
                Q = gptq(m.weight.data, H, bits, group, damp=damp, info=fb)
            except CholeskyError as e:   # 어느 선형층·어떤 Hessian 이었는지 로그에 남긴다(결과 값 아님)
                raise CholeskyError(f"{e} | 층 {i} {name}, Hessian {str(dtype)[6:]}: {hessian_report(H)}") from None
            if fb:   # float32 Cholesky 실패 → 대체 계산(hessian_inverse) 을 쓴 층
                errs[name + ".chol_damp"] = fb["damp"]
                print(f"[quant] 층 {i} {name}: float32 Cholesky 실패 → float64, damp {fb['damp']}", flush=True)
        else:
            raise ValueError(f"알 수 없는 양자화 방법: {method}")
        errs[name] = rel_error(m.weight.data, Q, H)
        m.weight.data = Q.to(m.weight.dtype)
        del H
    return errs


def hessian_report(H, top=5):
    """Cholesky 실패 진단 한 줄: 크기, 대각 평균·최대(채널), 상위 채널의 대각 몫, 0 대각 수, 비대칭, 고유값 범위(평균 대각 대비)."""
    H64 = H.double()
    d = torch.diag(H64)
    mean = d.mean().item()
    big = H64.abs().max().item()
    asym = (H64 - H64.T).abs().max().item() / big if big else float("nan")
    try:
        ev = torch.linalg.eigvalsh(H64)
        evs = f"고유값 최소 {ev[0].item() / mean:+.3e}, 최대 {ev[-1].item() / mean:.3e} (평균 대각 대비)"
    except Exception as ex:  # noqa: BLE001
        evs = f"eigvalsh 실패 {type(ex).__name__}"
    t = torch.topk(d, min(top, len(d)))
    return (f"n {len(d)}, 대각 평균 {mean:.3e}, 최대 {t.values[0].item():.3e} (채널 {t.indices.tolist()}), "
            f"상위 {len(t.values)} 채널 대각 몫 {(t.values.sum() / d.sum()).item():.3f}, 0 대각 {int((d == 0).sum())}, "
            f"비대칭 {asym:.2e}, {evs}")


@torch.no_grad()
def quantize_model(model, method, bits, group, windows=None, weights=None, ckpt_dir=None,
                   damp=0.01, mb=4, progress=None, awq_clip=False):
    """디코더 층을 앞에서부터 하나씩 양자화한다(앞 층은 이미 양자화된 상태로 다음 층 입력을 만든다).

    층마다 ckpt_dir/layer_XXX.pt 에 저장하므로 끊기면 마지막으로 끝낸 층 다음부터 이어 간다.
    awq_clip: AWQ 에서 클리핑 탐색도 한다(q_proj·k_proj 제외, AWQ_NO_CLIP). Deviation 5 (2026-12-28).
    반환: 층별 {linear 이름: 상대 오차}.
    """
    if method == "awq" and weights is not None:
        raise ValueError("AWQ 는 토큰 가중치를 지원하지 않음 (평균 |x| 가 가중 합이 아니라서)")
    layers = model.model.layers
    dev = next(model.parameters()).device
    ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
    if ckpt_dir:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    t0 = time.time()
    for i, layer in enumerate(layers):
        ck = ckpt_dir / f"layer_{i:03d}.pt" if ckpt_dir else None
        if ck and ck.exists():
            saved = torch.load(ck, map_location=dev)
            layer.load_state_dict(saved["state"])
            errors.append(saved["err"])
            continue
        lin = _linears(layer)
        errs = {}
        if method == "rtn":
            for name, m in lin.items():
                m.weight.data = rtn(m.weight.data, bits, group).to(m.weight.dtype)
        else:
            # 2026-12-29: float32 로 모은 Hessian 에서 Cholesky 가 float64·damp 0.1 까지 실패하면(CholeskyError),
            # 이 층의 가중치를 되돌리고 Hessian 을 float64 로 다시 모아 같은 방법으로 한 번 더 양자화한다.
            # 창·damp 규칙·방법은 같고 누적 정밀도만 다르다. 실패하지 않는 층은 이전과 비트 단위로 같다.
            orig = {n: m.weight.data.clone() for n, m in lin.items()} if method in ("gptq", "calibinfl_ptq") else None
            failed = None
            try:
                errs = _quantize_layer(model, layer, lin, method, bits, group, windows, weights, mb, dev, damp,
                                       awq_clip, torch.float32, i)
            except CholeskyError as e:
                if orig is None:
                    raise
                failed = str(e)   # 예외(와 실패한 시도의 float32 Hessian)를 붙잡지 않고 블록 밖에서 다시 시도
            if failed is not None:
                for n, m in lin.items():
                    m.weight.data.copy_(orig[n])
                print(f"[quant] {failed}", flush=True)
                print(f"[quant] 층 {i}: float32 Hessian 에서 Cholesky 실패 → Hessian 을 float64 로 다시 모아 재시도", flush=True)
                errs = _quantize_layer(model, layer, lin, method, bits, group, windows, weights, mb, dev, damp,
                                       awq_clip, torch.float64, i)
                errs["hess_fp64"] = 1.0
            del orig
        errors.append(errs)
        if ck:
            tmp = ck.with_suffix(".tmp")
            torch.save({"state": layer.state_dict(), "err": errs}, tmp)
            os.replace(tmp, ck)
        if progress:
            progress(i + 1, len(layers), time.time() - t0)
        torch.cuda.empty_cache()
    return errors
