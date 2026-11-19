"""kvq 실행 설정(configs/kvq_*.json)을 만든다. 실험 격자를 바꿀 때는 이 파일을 고치고 다시 돌린다.

    python tools/make_kvq_configs.py

주 모델(Qwen3-4B-Thinking-2507)은 전체 격자(주 표 · Pareto · 가중치 결합 · 절제), 나머지 모델은 주 표만 돈다.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EVAL = {"benchmarks": ["aime24", "aime25", "hmmt25", "amc23", "gpqa_diamond", "math500"],
        "samples": {"aime24": 4, "aime25": 4, "hmmt25": 4, "amc23": 4, "gpqa_diamond": 2, "math500": 1},
        "limit": {}, "max_tokens": 32768, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "chunk": 64, "stream": 1,
        "tp": 1, "gpu_util": 0.9, "save_text": False}
SETS = {"dev": ["aime24"], "test": ["aime25", "hmmt25", "amc23", "gpqa_diamond", "math500"]}
SCORES = {
    "fork": {"fork": "kv", "rho": 0.1},          # 제안: KV 양자화로 교사와 가장 갈리는 위치(TV 상위 10%)
    "alltok": {"fork": "all"},                    # 기준선: 모든 위치 평균 (혼잡도류 민감도)
    "entropy": {"fork": "entropy", "rho": 0.1},   # 기준선: 교사 엔트로피 상위 10% (고엔트로피 '분기' 토큰)
    "fork_r01": {"fork": "kv", "rho": 0.01},      # 절제: rho
    "fork_r05": {"fork": "kv", "rho": 0.05},
    "fork_r25": {"fork": "kv", "rho": 0.25},
    "fork_tv": {"fork": "kv", "rho": 0.1, "metric": "tv"},       # 절제: 지표
    "fork_n8": {"fork": "kv", "rho": 0.1, "n_windows": 8},       # 절제: calibration 창 수
    "fork_generic": {"fork": "kv", "rho": 0.1, "windows": "generic"},  # 절제: 일반 텍스트로 calibration
    "fork_w": {"fork": "weights", "rho": 0.1},     # 가중치 양자화 오차로 정한 분기 (fork-4b 파일럿의 정의)
}
Q3 = "turboquant_3bit_nc"
MAIN = [
    {"tier": "main", "priority": 1, "set": "test", "weights": ["bf16"], "kv": ["bf16", "fp8"]},
    {"tier": "main", "priority": 1, "set": "test", "weights": ["bf16"],
     "kv": ["turboquant_k8v4", "turboquant_4bit_nc", "turboquant_k3v4_nc"], "skip": ["default"]},
    {"tier": "main", "priority": 1, "set": "test", "weights": ["bf16"], "kv": [Q3],
     "skip": ["none", "boundary:4", "random:4:0", "random:4:1", "random:4:2", "alltok:4", "entropy:4", "fork:4"]},
]
FULL = MAIN + [
    {"tier": "pareto", "priority": 2, "set": "test", "weights": ["bf16"], "kv": [Q3],
     "skip": ["boundary:2", "alltok:2", "fork:2", "boundary:8", "alltok:8", "fork:8"]},
    {"tier": "pareto", "priority": 2, "set": "test", "weights": ["bf16"], "kv": ["turboquant_k3v4_nc"], "skip": ["fork:4"]},
    {"tier": "weights", "priority": 3, "set": "test", "weights": ["gptq_w4", "gptq_w3"], "kv": ["bf16"]},
    {"tier": "weights", "priority": 3, "set": "test", "weights": ["gptq_w4", "gptq_w3"], "kv": [Q3],
     "skip": ["boundary:4", "fork:4"]},
    {"tier": "weights", "priority": 3, "set": "test", "weights": ["gptq_w3"], "kv": [Q3], "skip": ["fork_w:4"]},
    {"tier": "ablation", "priority": 4, "set": "dev", "weights": ["bf16"], "kv": [Q3],
     "skip": ["boundary:4", "alltok:4", "entropy:4", "fork:4", "fork_r01:4", "fork_r05:4", "fork_r25:4", "fork_tv:4",
              "fork_n8:4", "fork_generic:4"]},
]
CONTRASTS = [
    ["bf16__3bit__fork-4", "bf16__3bit__boundary-4"],
    ["bf16__3bit__fork-4", "bf16__3bit__rand-4"],
    ["bf16__3bit__fork-4", "bf16__3bit__alltok-4"],
    ["bf16__3bit__fork-4", "bf16__3bit__entropy-4"],
]
W_CONTRASTS = [["gptq_w3__3bit__fork-4", "gptq_w3__3bit__boundary-4"]]

MODELS = {
    "qwen3_4b": {"model": "Qwen/Qwen3-4B-Thinking-2507", "model_key": "qwen3-4b", "full": True, "hours": 260,
                 "calib": {"reuse_windows": "results/qwen3-4b_cl/fp_traces/fp_train.pt"}},
    "qwen3_8b": {"model": "Qwen/Qwen3-8B", "model_key": "qwen3-8b", "full": False, "hours": 110},
    "r1_llama8b": {"model": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "model_key": "r1-8b", "full": False, "hours": 110},
    "phi4_mini": {"model": "microsoft/Phi-4-mini-reasoning", "model_key": "phi4-mini", "full": False, "hours": 90},
}


def build(name, m):
    grid = FULL if m["full"] else [g if "random" not in str(g.get("skip")) else
                                   {**g, "skip": [s for s in g["skip"] if s != "random:4:2"]} for g in MAIN]
    scores = SCORES if m["full"] else {k: SCORES[k] for k in ("fork", "alltok", "entropy")}
    cfg = {
        "run_name": f"kvq-{name.replace('_', '-')}", "pipeline": "kvq", "model": m["model"], "model_key": m["model_key"],
        "work_dir": "/content/drive/MyDrive/qwer_work", "models_dir": "/content/qwer_models", "repo_dir": ".",
        "git": {"enabled": True, "remote": "origin", "branch": "main", "push": True},
        "max_gpu_hours": m["hours"], "group": {"4": 128, "3": 128}, "ptq": {"damp": 0.01, "mb": 4}, "paper": False,
        "eval": EVAL, "sets": SETS if m["full"] else {"test": SETS["test"]},
        "calib": {"source": "openr1_math", "n_train": 64, "max_tokens": 16384, "n_windows": 64, "seq_len": 2048,
                  "reuse_windows": None, "reuse_traces": None, **m.get("calib", {})},
        "generic_calib": {"dataset": ["Salesforce/wikitext", "wikitext-2-raw-v1", "train"], "n_windows": 32,
                          "seq_len": 2048, "seed": 0},
        "kvq": {"preset": Q3, "profile_windows": 32, "scores": scores, "capacity_tier": "main"},
        "weights": {"gptq_w3": {"method": "gptq", "bits": 3}, "gptq_w4": {"method": "gptq", "bits": 4}} if m["full"] else {},
        "grid": grid,
        "contrasts": CONTRASTS + (W_CONTRASTS if m["full"] else []),
    }
    if not m["full"]:
        cfg["eval"] = {**EVAL, "benchmarks": SETS["test"]}
    return cfg


def build_core():
    """컴퓨팅 단위가 모자라 줄인 4B 실행 (docs/kvq_plan.md 변경 기록 2026-11-19, 해당 셀 결과를 보기 전).

    kvq-qwen3-4b 와 같은 run 이름이라 이미 끝난 준비 단계(점검·calibration·프로필·층 선택)와 BF16/FP8 셀을 그대로 쓴다.
    가장 변별력 있는 AIME25·HMMT25 만, 문제당 2개 샘플(셀당 120개 생성, TurboQuant 실측 약 200 tok/s → 3.5~4.5시간).
    순서: H1(분기 4 vs 경계 4) 두 셀이 먼저, 그다음 H2(무작위 4). 세션 시간 상한으로 끝까지 못 갈 셀은 시작하지 않는다."""
    cfg = build("qwen3_4b", MODELS["qwen3_4b"])
    cfg.pop("max_gpu_hours")
    cfg["eval"] = {**EVAL, "benchmarks": ["aime25", "hmmt25"], "samples": {"aime25": 2, "hmmt25": 2}}
    cfg["sets"] = {"core": ["aime25", "hmmt25"]}
    cfg["kvq"] = {**cfg["kvq"], "scores": {"fork": SCORES["fork"]}, "capacity_tier": "none",
                  "cell_est_minutes": {Q3: 270}}
    cfg["weights"] = {}
    cfg["grid"] = [
        {"tier": "ref", "priority": 0, "set": "core", "weights": ["bf16"], "kv": ["bf16", "fp8"]},  # 이미 완료(4개 샘플)
        {"tier": "core", "priority": 1, "set": "core", "weights": ["bf16"], "kv": [Q3], "skip": ["fork:4"]},
        {"tier": "core", "priority": 2, "set": "core", "weights": ["bf16"], "kv": [Q3], "skip": ["boundary:4"]},
        {"tier": "core", "priority": 3, "set": "core", "weights": ["bf16"], "kv": [Q3], "skip": ["random:4:0"]},
    ]
    cfg["contrasts"] = [["bf16__3bit__fork-4", "bf16__3bit__boundary-4", "core"],
                        ["bf16__3bit__fork-4", "bf16__3bit__rand-4", "core"]]
    return cfg


if __name__ == "__main__":
    for name, m in MODELS.items():
        path = ROOT / "configs" / f"kvq_{name}.json"
        path.write_text(json.dumps(build(name, m), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(path)
    path = ROOT / "configs" / "kvq_qwen3_4b_core.json"
    path.write_text(json.dumps(build_core(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path)
