"""Deviation 4 (docs/preregistration_acl.md 9절): 보정 소스 조립, 새 벤치마크, 셀·등급, 분석 정의(합성 데이터)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]

import acl_dev4 as D  # noqa: E402
import acl_mech as M  # noqa: E402

from calibinfl import grading  # noqa: E402
from calibinfl.acl import calib4, data, evaluate, prompts  # noqa: E402
from calibinfl.acl.cells import parse, tier_cells  # noqa: E402


class CharTok:
    """글자 하나 = 토큰 하나인 가짜 토크나이저."""
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


# ---------------------------------------------------------------- 보정 소스

def test_strip_think():
    assert calib4.strip_think("<think>\nabc</think>x") == "abc</think>x"
    assert calib4.strip_think("  <think>abc") == "abc"
    assert calib4.strip_think("abc") == "abc"


def test_build_stream_needs_both_conditions():
    segs = [(f"i{k}", [1] * 10) for k in range(100)]
    s, used = calib4.build_stream(iter(segs), min_items=5, min_tokens=95, what="t")
    assert len(used) == 10 and len(s) == 100          # 토큰 조건이 더 늦게 채워짐
    s, used = calib4.build_stream(iter(segs), min_items=30, min_tokens=50, what="t")
    assert len(used) == 30                            # 항목 조건이 더 늦게 채워짐
    with pytest.raises(RuntimeError):
        calib4.build_stream(iter(segs), min_items=5, min_tokens=10_000, what="t")


def test_wiki_chunks_cycle_and_order():
    w = list(range(10))
    assert calib4.wiki_chunks(w, [4, 4, 4], start=8) == [[8, 9, 0, 1], [2, 3, 4, 5], [6, 7, 8, 9]]


def test_wikithink_segment_lengths_match_self_traces():
    tok = CharTok()
    probs = [("a", "P1"), ("b", "P2")]
    lengths = {"a": (100, False), "b": (50, True)}
    wiki = list(range(1, 1000))
    segs = list(calib4.wikithink_segments(probs, lengths, wiki, tok))
    end = len(calib4.END_THINK)
    pa = len(prompts.render("q4b", "P1"))
    pb = len(prompts.render("q4b", "P2"))
    assert len(segs[0][1]) == pa + 100 + end + 1      # 잘리지 않음: 90% 지점에 </think>
    assert len(segs[1][1]) == pb + 50 + 1             # 잘림: </think> 없음
    ids = segs[0][1]
    think = ids[pa:pa + 90]
    assert think == wiki[:90] and ids[pa + 90:pa + 90 + end] == [ord(c) for c in calib4.END_THINK]
    assert ids[-1] == tok.eos_token_id
    assert segs[1][1][pb:pb + 50] == wiki[100:150]    # WikiText 는 이어서 가져온다


def test_openr1_order_core_then_extension():
    spec = {"items": [{"id": "openr1_math-0", "row": 5}, {"id": "openr1_math-2", "row": 9}]}
    perm = np.array([5, 7, 9, 3, 4])
    got = list(calib4.openr1_order(spec, 5, perm, ok=lambda r: r != 3))
    assert got == [("openr1_math-0", 5), ("openr1_math-2", 9), ("openr1_math-4", 4)]
    bad = {"items": [{"id": "openr1_math-1", "row": 5}]}
    with pytest.raises(data.SourceError):
        list(calib4.openr1_order(bad, 5, perm, ok=lambda r: True))


def test_render_raw_has_no_suffix():
    assert prompts.render_raw("q4b", "Hello") == "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n"


def test_ultrachat_subset_spec():
    spec = json.loads((ROOT / "configs" / "subsets" / "ultrachat_1024.json").read_text())
    ids = [it["id"] for it in spec["items"]]
    assert len(ids) == 1024 == len(set(ids)) and spec["text_field"] == "prompt" and len(spec["revision"]) == 40


def test_self_lengths_cover_subset():
    lengths = calib4.self_lengths()
    sub = [it["id"] for it in data.subset_spec("openr1")["items"]]
    assert all(k in lengths for k in sub)
    assert sum(lengths[k][0] for k in sub) == 2_537_455     # v1 self 궤적 응답 토큰 합 (9절)


# ---------------------------------------------------------------- 벤치마크·셀

def test_gsm8k_answer():
    assert grading.gsm8k_answer("so 3+4=7\n#### 1,234") == "1234"
    with pytest.raises(ValueError):
        grading.gsm8k_answer("no marker")


def test_new_benchmark_grading():
    assert grading.is_correct("\\text{B}", "B") and not grading.is_correct("C", "B")
    assert grading.is_correct("1234", "1234")


def test_expected_counts():
    assert data.EXPECTED["gsm8k"] == 1319 and data.EXPECTED["gpqa_diamond"] == 198
    assert parse("q4b__bf16__none__samp__gpqa").sampling()[1] == 4
    assert parse("q4b__w3__wiki__greedy__gpqa").sampling()[1] == 1
    assert parse("q4b__w3__self__samp__gsm8k").sampling()[1] == 1


def test_dev4_tiers_and_steps():
    p6 = [c.id for c in tier_cells("P6")]
    assert p6[0] == "q4b__w3__r1trace__samp__math500" and "q4b__w4__wiki__samp__math500" in p6
    assert len(tier_cells("P7")) == 12 and len(tier_cells("P8")) == 4
    st = evaluate.steps("P6", "q4b")
    assert ["calib", "q4b", "r1trace"] in st and ["quant", "q4b__w3__r1trace__samp__math500"] in st
    assert st.index(["calib", "q4b", "r1trace"]) < st.index(["eval", "q4b__w3__r1trace__samp__math500"])
    st8 = evaluate.steps("P8", "q4b")
    assert ["calib", "q4b", "selfchat", "--seed", "1"] in st8
    assert all(c.model == "q4b" for t in ("P6", "P7", "P8") for c in tier_cells(t))


def test_dev4_cells_stay_out_of_existing_analyses():
    assert M.is_dev4("q4b__w3__r1trace") and M.is_dev4("q4b__w3__selfchat_s1") and M.is_dev4("q4b__w4__wiki")
    assert M.is_dev4("q4b__w3__self", "gsm8k")
    assert not M.is_dev4("q4b__w3__self") and not M.is_dev4("q4b__w3__self_s2") and not M.is_dev4("q4b__w4__self")
    assert not M.is_dev4("q4b__w3__wiki_s1") and not M.is_dev4("q4b__w3__mix50")


# ---------------------------------------------------------------- 분석 (합성 데이터)

EFFECT = {  # 설정별 참 L (BF16 대비)
    "q4b__w3__self": 0.0, "q4b__w3__wiki": 0.5, "q4b__w3__wikithink": 0.45, "q4b__w3__human": 0.1,
    "q4b__w3__r1trace": 0.02, "q4b__w3__selfchat": 0.3, "q4b__w4__wiki": 0.3, "q4b__w4__self": 0.05,
}


def fake_loader(effect=EFFECT, missing=(), bench_effect=None):
    rng = np.random.default_rng(0)
    base = {b: rng.integers(2000, 8000, n) for b, n in (("math500", 500), ("gsm8k", 1319), ("gpqa", 198))}

    def load(cell_id):
        if cell_id in missing:
            return None
        m, prec, cal, dec, bench = cell_id.split("__")
        cal0 = cal.split("_s")[0]
        e = 0.0 if prec == "bf16" else (bench_effect or {}).get((cal0, dec, bench), effect.get(f"{m}__{prec}__{cal0}", 0.0))
        k = parse(cell_id).sampling()[1]
        return {f"{bench}-{i}": [{"n_gen_tokens": int(round(t * math.exp(e))), "correct": True, "truncated": False,
                                  "sample_idx": j} for j in range(k)] for i, t in enumerate(base[bench])}
    return load


def test_delta_values():
    assert abs(D.delta(1, 5) - 0.167) < 1e-3 and abs(D.delta(2, 5) - 0.128) < 1e-3 and abs(D.delta(1, 1) - 0.216) < 1e-3


def test_e_tests_recover_effects_and_apply_delta():
    res = D.analyse("auto", loader=fake_loader(), b=200)
    E = res["E"]
    assert abs(E["E_F"]["est"] - (-0.05)) < 2e-3 and abs(E["E_K"]["est"] - (-0.4)) < 2e-3
    assert abs(E["E_A"]["est"] - 0.02) < 2e-3 and abs(E["E_S"]["est"] - 0.3) < 2e-3 and abs(E["E_W4"]["est"] - 0.25) < 2e-3
    assert E["E_F"]["holm_reject"] and not E["E_F"]["claim"]       # 잡음 없는 합성 자료라 기각되지만 |추정| < δ
    assert E["E_K"]["claim"] and E["E_S"]["claim"] and E["E_W4"]["claim"] and not E["E_A"]["claim"]
    assert res["draws"] == "0,1" and E["E_F"]["n_draws"] == [2, 5]
    pi = res["positions"]["pi"]
    assert abs(pi["wikithink"]["est"] - 0.9) < 1e-2 and abs(pi["human"]["est"] - 0.2) < 1e-2
    assert res["positions"]["labels"]["selfchat"] == "intermediate"
    two = res["positions"]["2x2"]
    assert abs(two["interaction"]["est"] - ((0.02 - 0.1) - (0.45 - 0.5))) < 2e-3


def test_draw_rule_and_missing_cells():
    res = D.analyse("auto", loader=fake_loader(missing=("q4b__w3__human_s1__samp__math500",)), b=200)
    assert res["draws"] == "0" and res["E"]["E_K"]["n_draws"] == [1, 5]   # draw 1 이 하나라도 없으면 draw 0 만
    res = D.analyse("auto", loader=fake_loader(missing=("q4b__w3__human__samp__math500",)), b=200)
    assert "E_K" not in res["E"] and any("E_K" in n for n in res["notes"])
    with pytest.raises(RuntimeError):
        D.analyse("01", loader=fake_loader(missing=("q4b__w3__human_s1__samp__math500",)), b=200)


def test_bench_tests():
    be = {("self", "samp", b): 0.0 for b in D.BENCHES}
    be.update({("wiki", "samp", "gsm8k"): 0.4, ("wiki", "samp", "gpqa"): 0.0,
               ("self", "greedy", "gsm8k"): 0.0, ("self", "greedy", "gpqa"): 0.2})
    res = D.analyse("auto", loader=fake_loader(bench_effect=be), b=200)
    B = res["B"]
    assert abs(B["C_gsm8k"]["est"] - 0.4) < 2e-3 and B["C_gsm8k"]["claim"]
    assert abs(B["D_gpqa"]["est"] - 0.2) < 2e-3 and B["D_gpqa"]["claim"]
    assert abs(B["C_gpqa"]["est"]) < 1e-9 and not B["C_gpqa"]["claim"]
    assert res["complete"]
