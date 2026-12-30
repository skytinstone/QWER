"""셀 접두어(<model>__<precision>__<calib>) → 양자화 모델 /workspace/models/<prefix>/ (git 제외).

기존 calibinfl.quant.quantize_model(GPTQ·RTN, 가중 Hessian)을 그대로 쓴다. 같은 설정의 산출물(QUANT_DONE)이 있으면 건너뛴다.
QUANT_DONE 에 설정을 적어 두고, 설정이 다르면 덮어쓰지 않고 멈춘다.
"""
import json
import os
import shutil
from pathlib import Path

from . import calib, data
from .cells import ROOT, axes


def models_dir():
    return data.work_dir() / "models"


def spec(cell):
    """양자화 설정 (창·가중치 경로 포함). BF16 이면 None."""
    q, ax = cell.quant(), axes()
    if q["method"] == "bf16":
        return None
    s = {"prefix": cell.prefix, "hf_id": cell.hf_id(), "method": q["method"], "bits": q["bits"],
         "group": ax["group"][q["bits"]], "damp": ax["ptq"]["damp"], "mb": ax["ptq"]["mb"], "windows": None, "weights": None}
    if q.get("clip"):   # Deviation 5 (2026-12-28): AWQ 클리핑 탐색. 키가 없으면(기존 설정) QUANT_DONE 비교에서도 빠진다
        s["clip"] = True
    if q.get("windows"):
        s["windows"] = str(ROOT / q["windows"])
    elif q.get("source"):
        s["windows"] = str(calib.windows_path(cell.model, q["source"], q.get("seed", 0)))
    if q.get("weights"):
        s["weights"] = str(ROOT / q["weights"])
    return s


def model_path(cell):
    return cell.hf_id() if cell.is_bf16 else str(models_dir() / cell.prefix)


def is_done(cell):
    s = spec(cell)
    if s is None:
        return True
    done = models_dir() / cell.prefix / "QUANT_DONE"
    if not done.exists():
        return False
    saved = json.loads(done.read_text())
    keys = ("method", "bits", "group", "damp", "hf_id", "clip")
    if any(saved.get(k) != s.get(k) for k in keys):
        raise RuntimeError(f"{done}: 저장된 설정 {({k: saved.get(k) for k in keys})} 이 현재 설정과 다름 → 확인 후 폴더를 지우고 다시")
    return True


HUB_CONFIGS = ("config.json", "generation_config.json")


def sync_hub_configs(cell, out=None, log=print):
    """저장된 양자화 모델의 config.json·generation_config.json 을 허브 원본으로 덮어쓴다.
    transformers 가 저장 때 이 파일을 다시 쓰면서 stop 토큰·RoPE 설정이 BF16(허브에서 바로 읽음)과 달라지는 것을 막는다.
    한 번 하면 HUB_CONFIG_SYNCED 를 남긴다(이미 있는 양자화 모델에도 적용)."""
    out = Path(out or models_dir() / cell.prefix)
    mark = out / "HUB_CONFIG_SYNCED"
    if not out.exists() or mark.exists():
        return
    from huggingface_hub import hf_hub_download

    copied = []
    for name in HUB_CONFIGS:
        try:
            src = hf_hub_download(cell.hf_id(), name)
        except Exception:  # noqa: BLE001  (허브에 없는 파일, 예: q3r1 의 generation_config.json)
            continue
        shutil.copyfile(src, out / name)
        copied.append(name)
    mark.write_text(json.dumps({"copied": copied}))
    log(f"[quant] {cell.prefix}: 허브 설정 파일로 덮어씀 {copied}")


def check_free_space(path, need_gb, log=print):
    """양자화 전 여유 공간 확인. 부족하면 RuntimeError (Pod 를 멈추기 전에 알 수 있게)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free / 1e9
    if free < need_gb:
        raise RuntimeError(f"{path} 여유 공간 {free:.0f} GB < 필요 {need_gb:.0f} GB. 볼륨을 늘리거나 끝난 양자화 모델을 지운 뒤 다시.")
    log(f"[quant] 여유 공간 {free:.0f} GB (필요 {need_gb:.0f} GB)")


def ensure(cell, log=print):
    """양자화 모델 경로. 필요하면 calibration 창부터 만든다."""
    import gc

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ..quant import quantize_model

    if is_done(cell):
        if not cell.is_bf16:
            sync_hub_configs(cell, log=log)
        return model_path(cell)
    s = spec(cell)
    # 저장 크기 ≈ BF16 모델 크기(가짜 양자화) + 임시 폴더 여유. ACL_MIN_FREE_GB 로 바꿀 수 있다.
    check_free_space(models_dir(), float(os.environ.get("ACL_MIN_FREE_GB", 40)), log=log)
    q = cell.quant()
    if q.get("source"):
        calib.ensure_windows(cell.model, q["source"], log=log, seed=q.get("seed", 0))
    out = models_dir() / cell.prefix
    ck = models_dir() / ".ckpt" / cell.prefix
    log(f"[quant] {cell.prefix}: {s['method']} W{s['bits']} g{s['group']} windows={s['windows']} weights={s['weights']}")
    model = AutoModelForCausalLM.from_pretrained(s["hf_id"], torch_dtype=torch.bfloat16,
                                                 device_map="cuda" if torch.cuda.is_available() else None).eval()
    windows = torch.load(s["windows"]).long() if s["windows"] else None
    weights = torch.load(s["weights"]).float() if s["weights"] else None
    errors = quantize_model(model, s["method"], s["bits"], s["group"], windows=windows, weights=weights, ckpt_dir=ck,
                            damp=s["damp"], mb=s["mb"], awq_clip=bool(s.get("clip")),
                            progress=lambda j, n, dt: log(f"[quant] {cell.prefix} 층 {j}/{n} ({dt / 60:.1f}분)"))
    # float32 Cholesky 가 실패해 float64·damp 상향으로 계산한 층 (calibinfl.quant.hessian_inverse). 없으면 빈 dict.
    s["cholesky_fallback"] = {f"{i}.{k[:-len('.chol_damp')]}": v for i, e in enumerate(errors)
                              for k, v in e.items() if k.endswith(".chol_damp")}
    alphas = {f"{i}.{k[:-len('.awq_alpha')]}": v for i, e in enumerate(errors) for k, v in e.items() if k.endswith(".awq_alpha")}
    if alphas:   # AWQ: 층별로 고른 스케일 지수 (재현·점검용)
        s["awq_alpha"] = alphas
    if s["cholesky_fallback"]:
        log(f"[quant] {cell.prefix}: Cholesky 대체 계산 {len(s['cholesky_fallback'])}개 층 {s['cholesky_fallback']}")
    fp64 = [i for i, e in enumerate(errors) if e.get("hess_fp64")]
    if fp64:   # 2026-12-29: float32 Hessian 에서 Cholesky 가 끝내 실패해 Hessian 을 float64 로 다시 모은 층 (없으면 키 없음)
        s["hessian_fp64"] = fp64
        log(f"[quant] {cell.prefix}: Hessian float64 재수집 {len(fp64)}개 층 {fp64}")
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    AutoTokenizer.from_pretrained(s["hf_id"]).save_pretrained(tmp)
    sync_hub_configs(cell, out=tmp, log=log)
    (tmp / "QUANT_DONE").write_text(json.dumps(s, indent=1))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    shutil.rmtree(ck, ignore_errors=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return model_path(cell)
