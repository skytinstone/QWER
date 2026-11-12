"""확장 연구(study) 비용 추정: 설정 파일의 셀·벤치마크·샘플 수로 GPU 시간과 Colab 단위를 계산한다.

    python tools/estimate_study.py                                  # configs/study_*.json 전부, 가정값으로
    python tools/estimate_study.py --measured results/study-qwen3-4b # 끝난 셀들에서 잰 처리량으로 다시

가정값(UNVERIFIED, 첫 실행 뒤 --measured 로 바꿀 것):
  - A100 처리량: L4 실측(Qwen3-4B, AIME 32k 상한, 약 400 tok/s)의 2.5배. 모델 크기에 반비례로 조정.
  - 샘플당 평균 토큰: AIME·HMMT 는 diag 실측(BF16 20.7k), MATH-500 은 5k.
  - 양자화 한 번: Qwen3-4B 가 A100 에서 약 12분(cl 실행 실측), 크기에 비례.
  - Colab A100 단가: 시간당 11.8 단위.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARAMS_B = {"qwen3-1.7b": 2.03, "qwen3-4b": 4.02, "qwen3-8b": 8.19, "r1-llama-8b": 8.03, "phi4-mini-r": 3.84}
TOK_PER_SAMPLE = {"aime24": 20000, "aime25": 20700, "hmmt25": 22000, "math500": 5000}
BENCH_SIZE = {"aime24": 30, "aime25": 30, "hmmt25": 30, "math500": 500}
TOKS_4B_A100 = 400 * 2.5
QUANT_MIN_4B = 12
TRACE_MIN_4B = 56  # OpenR1 256문제 16k 상한 BF16 궤적 (cl 실행 320문제 70.5분에서 환산)


def measured_rate(run_dir):
    """끝난 셀의 생성 토큰 합 / 활동 시간. 양자화 시간이 섞여 있어 약간 보수적이다."""
    st = json.loads((Path(run_dir) / "status.json").read_text())
    tok = sec = 0
    for name, s in st["stages"].items():
        if not name.startswith("c_") or s["status"] != "done":
            continue
        for f in (Path(run_dir) / name).glob("*.jsonl"):
            for line in open(f):
                tok += sum(x["ntok"] for x in json.loads(line)["samples"])
        sec += s.get("active_seconds", 0)
    return tok / sec if sec else None


def estimate(cfg, rate_4b, units_per_hour):
    scale = PARAMS_B[cfg["model_key"]] / PARAMS_B["qwen3-4b"]
    rate = rate_4b / scale
    ev = cfg["eval"]
    toks_cell = sum(BENCH_SIZE[b] * ev["samples"].get(b, 1) * TOK_PER_SAMPLE[b] for b in ev["benchmarks"])
    n_cells = len(cfg["cells"])
    from_reuse = bool(cfg.get("calib", {}).get("reuse_traces"))
    quant = len({json.dumps({k: c.get(k) for k in ("method", "bits", "calib", "calib_seed", "weights")})
                 for c in cfg["cells"] if c.get("method", "bf16") != "bf16" and not c.get("penalty")})
    hours = (n_cells * toks_cell / rate + quant * QUANT_MIN_4B * scale * 60
             + (0 if from_reuse else TRACE_MIN_4B * scale * 60)) / 3600
    return {"cells": n_cells, "quantizations": quant, "Mtok_per_cell": toks_cell / 1e6, "tok_s": rate,
            "gpu_hours": hours, "units": hours * units_per_hour}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="*", default=sorted(str(f) for f in (ROOT / "configs").glob("study_*.json")))
    p.add_argument("--measured", help="끝난 study 실행의 results 디렉터리 (처리량을 실측으로 대체)")
    p.add_argument("--units-per-hour", type=float, default=11.8)
    a = p.parse_args()
    rate = TOKS_4B_A100
    if a.measured:
        cfg_key = None
        for f in a.configs:
            c = json.loads(Path(f).read_text())
            if c["run_name"] == Path(a.measured).name:
                cfg_key = c["model_key"]
        r = measured_rate(a.measured)
        if r and cfg_key:
            rate = r * PARAMS_B[cfg_key] / PARAMS_B["qwen3-4b"]
            print(f"실측 처리량 {r:.0f} tok/s ({cfg_key}) → 4B 환산 {rate:.0f} tok/s")
    total_h = total_u = 0
    print(f"{'config':24s} {'cells':>5s} {'quant':>5s} {'Mtok/cell':>9s} {'tok/s':>6s} {'GPU h':>7s} {'units':>7s}")
    for f in a.configs:
        e = estimate(json.loads(Path(f).read_text()), rate, a.units_per_hour)
        total_h, total_u = total_h + e["gpu_hours"], total_u + e["units"]
        print(f"{Path(f).stem:24s} {e['cells']:5d} {e['quantizations']:5d} {e['Mtok_per_cell']:9.2f} {e['tok_s']:6.0f} "
              f"{e['gpu_hours']:7.1f} {e['units']:7.0f}")
    print(f"{'합계':24s} {'':5s} {'':5s} {'':9s} {'':6s} {total_h:7.1f} {total_u:7.0f}")
    print("붕괴 규칙으로 생략되는 셀은 빼지 않은 상한값이다.")


if __name__ == "__main__":
    main()
