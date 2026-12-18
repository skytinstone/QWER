"""셀 ID 파싱, plan.yaml 셀 수가 지시서 4절 목록과 일치, 시드, 부분집합 파일."""
import json
from pathlib import Path

import pytest

from qwer.acl import cells, evaluate
from qwer.acl.cells import parse, tier_cells

ROOT = Path(__file__).resolve().parents[2]


def test_parse_roundtrip():
    c = parse("r1q7__w3__numina__samp__math500")
    assert (c.model, c.precision, c.calib, c.decoding, c.bench) == ("r1q7", "w3", "numina", "samp", "math500")
    assert c.id == "r1q7__w3__numina__samp__math500"
    assert c.prefix == "r1q7__w3__numina" and c.label == "w3_numina"
    assert c.baseline().id == "r1q7__bf16__none__samp__math500"


@pytest.mark.parametrize("bad", [
    "q4b__w3__self__samp",                 # 4칸
    "q5b__w3__self__samp__aime",           # 모델 없음
    "q4b__w2__self__samp__aime",           # 정밀도 없음
    "q4b__w3__numina__samp__aime",         # numina 는 r1q7 전용
    "r1q7__w3__cl__samp__aime",            # cl 은 q4b 전용
    "r1q7__w3__rtn__samp__aime",           # rtn 은 q4b 전용
    "q4b__w3__self__beam__aime",           # 디코딩 없음
    "q4b__w3__self__samp__gsm8k",          # 벤치마크 없음
    "q4h__bf16__none__t03__math500",       # 온도 스윕은 q4b 전용
    "q4b__w3__numina__samp__math500",      # numina 는 r1q7·r1q1 전용
])
def test_parse_rejects(bad):
    with pytest.raises(ValueError):
        parse(bad)


def _expected():
    """plan.yaml 을 Deviation 1 (docs/preregistration_acl.md 6절, 추가 지시 2 B) 목록에서 직접 펼친 것."""
    q, r = "q4b", "r1q7"
    p0 = [f"{q}__{p}__{d}__math500" for p in ("bf16__none", "w3__self", "w3__wiki") for d in ("samp", "greedy")]
    p0 += [f"{q}__bf16__none__{d}__math500" for d in ("samp2", "greedy2")]
    p0 += [f"{q}__w3__cl__samp__math500", f"{q}__w4__self__samp__math500"]
    p0 += [f"{r}__{p}__{d}__math500" for p in ("bf16__none", "w3__self") for d in ("samp", "greedy")]
    p0 += [f"{r}__w3__numina__samp__math500", f"{r}__w4__self__samp__math500"]
    p0 += [f"{r}__bf16__none__{d}__math500" for d in ("samp2", "greedy2")]
    p1 = [f"{r}__{p}__{d}__aime" for p in ("bf16__none", "w3__self", "w3__wiki") for d in ("samp", "greedy")]
    p1 += [f"{r}__w3__numina__samp__aime"]
    p1 += [f"q4h__{p}__samp__math500" for p in ("bf16__none", "w3__wiki", "w3__self")]
    p1 += [f"{q}__{p}__{t}__math500" for t in ("t03", "t10") for p in ("bf16__none", "w3__self")]
    p1 += [f"r1q1__{p}__samp__math500" for p in ("bf16__none", "w3__numina")]
    p1 += [f"q3r1__{p}__{d}__math500" for p in ("bf16__none", "w3__self") for d in ("samp", "greedy")]
    p2 = [f"{q}__{p}__{d}__aime" for p in ("bf16__none", "w3__self", "w3__wiki", "w4__self") for d in ("samp", "greedy")]
    p2 += [f"{q}__w3__cl__samp__aime"]
    p3 = ["q4b__w3__rtn__samp__aime"] + [f"{m}__{p}__samp8__aime" for m in (q, r) for p in ("bf16__none", "w3__self")]
    return {"P0": p0, "P1": p1, "P2": p2, "P3": p3}


def test_plan_matches_spec():
    exp = _expected()
    for tier, ids in exp.items():
        got = [c.id for c in tier_cells(tier)]
        assert sorted(got) == sorted(ids), tier
        assert len(got) == len(set(got))
    assert {t: len(v) for t, v in exp.items()} == {"P0": 18, "P1": 20, "P2": 9, "P3": 5}
    assert len(tier_cells("all")) == 47  # P3 는 실행하지 않으므로 'all' 에서 빠진다
    assert not {c.id for c in tier_cells("P3")} & {c.id for c in tier_cells("all")}
    assert [c.id for c in tier_cells("P1_fallback")] == ["r1q7__w4__self__samp__aime"]


def test_tier_filter_by_model():
    assert all(c.model == "q4b" for c in tier_cells("P1", "q4b")) and len(tier_cells("P1", "q4b")) == 4
    both = [c.model for c in tier_cells("P1", "q4h,q4b")]
    assert both == ["q4h"] * 3 + ["q4b"] * 4  # 모델 순서대로


def test_r1_w4_quant_shared_with_fallback():
    st = evaluate.steps("P0", "r1q7")
    assert ["quant", "r1q7__w4__self__samp__math500"] in st
    assert parse("r1q7__w4__self__samp__math500").prefix == tier_cells("P1_fallback")[0].prefix


def test_multi_model_steps_are_per_model():
    st = evaluate.steps("P1", "q4h,q4b")
    assert st == evaluate.steps("P1", "q4h") + evaluate.steps("P1", "q4b")
    assert st[0] == ["calib", "q4h", "wiki"] or st[0] == ["calib", "q4h", "openr1"]


def test_confirmatory_cells_in_p0_order():
    ids = [c.id for c in tier_cells("P0", "q4b")]
    assert ids.index("q4b__bf16__none__greedy__math500") < ids.index("q4b__bf16__none__greedy2__math500")


def test_sampling_settings():
    sp, n = parse("q4b__bf16__none__samp__aime").sampling()
    assert sp == {"temperature": 0.6, "top_p": 0.95, "top_k": 20} and n == 4
    sp, n = parse("r1q7__bf16__none__samp__aime").sampling()
    assert sp["top_k"] == -1 and n == 4
    assert parse("q4b__w3__self__greedy__aime").sampling() == ({"temperature": 0.0, "top_p": 1.0, "top_k": -1}, 1)
    assert parse("q4b__bf16__none__samp8__aime").sampling()[1] == 8
    assert parse("q4b__bf16__none__samp__math500").sampling()[1] == 1


def test_sample_seed_fixed():
    s = cells.sample_seed("q4b__bf16__none__samp__aime", "aime25-0", 0)
    assert s == cells.sample_seed("q4b__bf16__none__samp__aime", "aime25-0", 0)
    assert 0 <= s < 2 ** 31
    assert s != cells.sample_seed("q4b__bf16__none__samp__aime", "aime25-0", 1)
    import hashlib

    h = hashlib.sha256(b"q4b__bf16__none__samp__aime|aime25-0|0").digest()
    assert s == int.from_bytes(h[:4], "big") & 0x7FFFFFFF == 2064130119  # 플랫폼·실행과 무관한 고정값


def test_steps_order():
    st = evaluate.steps("P0", "q4b")
    kinds = [s[0] for s in st]
    assert kinds == sorted(kinds, key=["calib", "quant", "eval"].index)  # calib → quant → eval
    assert ["calib", "q4b", "openr1"] in st and ["calib", "q4b", "wiki"] in st
    assert len([s for s in st if s[0] == "quant"]) == 4  # w3_self, w3_wiki, w4_self, w3_cl (디코딩마다 공유)
    assert len([s for s in st if s[0] == "eval"]) == 10


def test_subsets_committed():
    o = json.loads((ROOT / "configs/subsets/openr1_math_256.json").read_text())
    n = json.loads((ROOT / "configs/subsets/numinamath15_256.json").read_text())
    assert [it["id"] for it in o["items"]] == [f"openr1_math-{i}" for i in range(256)]  # v1 학습 문제와 같은 ID
    assert len(n["items"]) == 256 and len({it["row"] for it in n["items"]}) == 256
    assert all(it["answer"] for it in n["items"])


def test_reused_files_exist():
    ax = cells.axes()
    for p in list(ax["reuse_windows"].values()) + [ax["quant"]["w3/cl"]["windows"], ax["quant"]["w3/cl"]["weights"]]:
        assert (ROOT / p).exists(), p
