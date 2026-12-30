"""셀 ID 파싱과 축 정의. 셀 ID = <model>__<precision>__<calib>__<decoding>__<bench>."""
import fnmatch
import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AXES_PATH = ROOT / "configs" / "acl" / "axes.yaml"
PLAN_PATH = ROOT / "configs" / "acl" / "plan.yaml"
NOT_RUN = ("P3",)  # plan.yaml 에 기록만 하고 실행하지 않는 등급 (Deviation 1)


def _yaml(path):
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=None)
def axes(path=None):
    return _yaml(path or AXES_PATH)


@dataclass(frozen=True)
class Cell:
    model: str
    precision: str
    calib: str
    decoding: str
    bench: str

    @property
    def id(self):
        return "__".join((self.model, self.precision, self.calib, self.decoding, self.bench))

    @property
    def prefix(self):
        """양자화 모델 이름: 디코딩·벤치마크와 무관하게 같은 모델을 공유한다."""
        return f"{self.model}__{self.precision}__{self.calib}"

    @property
    def quant_key(self):
        return f"{self.precision}/{self.calib}"

    @property
    def label(self):
        """사람이 읽는 조건 이름 (지시서 표기): bf16, w3_self, ..."""
        return "bf16" if self.precision == "bf16" else f"{self.precision}_{self.calib}"

    @property
    def is_bf16(self):
        return self.precision == "bf16"

    def baseline(self):
        """같은 모델·디코딩·벤치마크의 BF16 셀."""
        return Cell(self.model, "bf16", "none", self.decoding, self.bench)

    def quant(self, ax=None):
        return (ax or axes())["quant"][self.quant_key]

    def hf_id(self, ax=None):
        return (ax or axes())["models"][self.model]["hf_id"]

    def sampling(self, ax=None):
        """(sampling 설정 dict, 문제당 샘플 수)."""
        d = (ax or axes())["decoding"][self.decoding]
        return dict(d[self.model]), d["samples"][self.bench]


def parse(cell_id, ax=None):
    """셀 ID 를 검증해 Cell 로. 축에 없는 값이나 모델에 허용되지 않은 조합은 ValueError."""
    ax = ax or axes()
    parts = cell_id.split("__")
    if len(parts) != 5:
        raise ValueError(f"셀 ID 는 5칸이어야 함 (<model>__<precision>__<calib>__<decoding>__<bench>): {cell_id!r}")
    c = Cell(*parts)
    if c.model not in ax["models"]:
        raise ValueError(f"모델 없음: {c.model}")
    if c.quant_key not in ax["quant"]:
        raise ValueError(f"정밀도/calibration 조합 없음: {c.quant_key}")
    allowed = ax["quant"][c.quant_key].get("models")
    if allowed and c.model not in allowed:
        raise ValueError(f"{c.quant_key} 는 {allowed} 전용: {cell_id}")
    if c.decoding not in ax["decoding"]:
        raise ValueError(f"디코딩 없음: {c.decoding}")
    if c.model not in ax["decoding"][c.decoding]:
        raise ValueError(f"디코딩 {c.decoding} 에 {c.model} 설정 없음: {cell_id}")
    if c.bench not in ax["benchmarks"]:
        raise ValueError(f"벤치마크 없음: {c.bench}")
    if c.bench not in ax["decoding"][c.decoding].get("samples", {}):
        raise ValueError(f"디코딩 {c.decoding} 에 {c.bench} 샘플 수 없음: {cell_id}")
    return c


def plan(path=None):
    return _yaml(path or PLAN_PATH)


def tier_cells(tier, model=None, path=None, ax=None):
    """등급의 셀(순서 유지). tier 는 tiers 나 conditional 의 키, 또는 'all'(tiers 전체)."""
    p = plan(path)
    if tier == "all":  # 실행하는 등급 전체 (NOT_RUN 등급 제외)
        ids = [c for k, t in p["tiers"].items() if k not in NOT_RUN for c in t]
    elif tier in p["tiers"]:
        ids = p["tiers"][tier]
    elif tier in p.get("conditional", {}):
        ids = p["conditional"][tier]
    else:
        raise ValueError(f"등급 없음: {tier}")
    cut = cut_patterns(p)
    cells = [parse(i, ax) for i in ids if not any(fnmatch.fnmatchcase(i, pat) for pat in cut)]
    if model is None:
        return cells
    models = model.split(",")  # 쉼표로 여러 모델: 모델 순서대로, 모델 안에서는 plan 순서
    return [c for m in models for c in cells if c.model == m]


def cut_patterns(p=None, level=None):
    """절단 순서(plan.yaml cut_order)의 앞 level 묶음 패턴. level 기본값은 환경변수 ACL_CUT_LEVEL(없으면 0)."""
    level = int(os.environ.get("ACL_CUT_LEVEL", 0) if level is None else level)
    groups = (p or plan()).get("cut_order", [])
    return [pat for g in groups[:level] for pat in g]


def sample_seed(cell_id, problem_id, sample_idx):
    """샘플 시드: sha256("cell|problem|idx") 앞 4바이트를 31비트로. 프로세스·플랫폼과 무관하게 같다."""
    h = hashlib.sha256(f"{cell_id}|{problem_id}|{sample_idx}".encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


# 원고 표용 읽기 쉬운 이름 (내부 셀 ID → 본문 표기). 본문 매크로 \qwen 등과 같은 이름을 쓴다.
MODEL_NAME = {"q4b": "Qwen3-4B-T", "q4h": "Qwen3-4B-H", "r1q7": "R1-7B", "r1q1": "R1-1.5B", "q3r1": "R1-8B", "r1l8": "R1-Llama-8B"}
DEC_NAME = {"samp": "samp.", "greedy": "greedy", "samp2": "samp.\\ rep.", "greedy2": "greedy rep.",
            "t03": "$T{=}0.3$", "t10": "$T{=}1.0$"}
BENCH_NAME = {"math500": "MATH", "aime": "AIME", "gsm8k": "GSM8K", "gpqa": "GPQA-D"}
PREC_NAME = {"a3": "AWQ-W3"}   # Deviation 5: precision 'a3' = AWQ 3비트 (나머지는 대문자: W3, W4)


def config_label(prec, calib=None):
    """('w3', 'self_s1') 또는 'w3_self_s1' / 'w3/self' → 'W3-self, draw 1'. LaTeX 안전."""
    if calib is None:
        prec, calib = prec.replace("/", "_").split("_", 1) if prec not in ("bf16",) else (prec, "none")
    if prec == "bf16":
        return "BF16"
    seed = ""
    if "_s" in calib:
        calib, s = calib.rsplit("_s", 1)
        seed = f", draw {s}"
    name = {"cl": r"\textsc{cl}", "rtn": "RTN", "r1trace": "R1-trace", "wikithink": "wiki-in-think",
            "human": "ref.-solution", "selfchat": "self-chat"}.get(calib, calib)
    if calib.startswith("mix"):
        name = f"{calib[3:]}\\% wiki"
    pname = PREC_NAME.get(prec, prec.upper())
    return f"{pname}-{name}{seed}" if not calib.startswith("mix") else f"{pname}, {name}{seed}"


def cell_label(cell_id):
    """'q4b__w3__self_s1__samp__math500' → 'Qwen3-4B-T W3-self, draw 1 (samp., MATH)'. LaTeX 안전."""
    m, prec, calib, dec, bench = cell_id.split("__")
    return f"{MODEL_NAME.get(m, m)} {config_label(prec, calib)} ({DEC_NAME.get(dec, dec)}, {BENCH_NAME.get(bench, bench)})"
