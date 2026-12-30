"""Deviation 10 (docs/preregistration_acl.md 15절): r1l8 셀·등급, 기존 분석 제외, prune --no-probe, 분석 정의(합성 데이터)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis"), str(ROOT / "scripts")]

import acl_dev10 as D  # noqa: E402
import acl_mech as M  # noqa: E402

from calibinfl.acl import evaluate, prompts, quantize  # noqa: E402
from calibinfl.acl.cells import MODEL_NAME, parse, tier_cells  # noqa: E402

P16 = ["r1l8__bf16__none__samp__math500", "r1l8__w3__self__samp__math500", "r1l8__w3__wiki__samp__math500",
       "r1l8__w3__self_s1__samp__math500", "r1l8__w3__wiki_s1__samp__math500"]


# ---------------------------------------------------------------- 셀·등급

def test_p16_cells_and_steps():
    assert [c.id for c in tier_cells("P16")] == P16
    st = evaluate.steps("P16", "r1l8")
    assert st == [["eval", P16[0]],
                  ["calib", "r1l8", "openr1"], ["quant", P16[1]], ["eval", P16[1]],
                  ["calib", "r1l8", "wiki"], ["quant", P16[2]], ["eval", P16[2]],
                  ["calib", "r1l8", "openr1", "--seed", "1"], ["quant", P16[3]], ["eval", P16[3]],
                  ["calib", "r1l8", "wiki", "--seed", "1"], ["quant", P16[4]], ["eval", P16[4]]]


def test_r1l8_settings_match_r1q7():
    c = parse(P16[0])
    assert c.hf_id() == "deepseek-ai/DeepSeek-R1-Distill-Llama-8B" and MODEL_NAME["r1l8"] == "R1-Llama-8B"
    assert c.sampling() == ({"temperature": 0.6, "top_p": 0.95, "top_k": -1}, 1)
    assert c.sampling() == parse("r1q7__bf16__none__samp__math500").sampling()
    s = quantize.spec(parse(P16[3]))
    assert s["method"] == "gptq" and s["bits"] == 3 and s["group"] == 128 and s["damp"] == 0.01
    assert s["windows"].endswith("calib/r1l8/openr1_s1/windows.pt")
    with pytest.raises(ValueError):
        parse("r1l8__w3__self_s2__samp__math500")          # draw 2 는 q4b 전용
    with pytest.raises(ValueError):
        parse("r1l8__w3__numina__samp__math500")
    p = "Find $x$."
    assert prompts.render("r1l8", p) == prompts.render("r1q7", p) and prompts.render("r1l8", p).endswith("<think>\n")


def test_p16_cells_stay_out_of_existing_analyses():
    assert all(M.is_late_cell(c) for c in P16)
    assert all(M.is_late_prefix(c.rsplit("__", 2)[0]) for c in P16[1:])
    assert not M.is_late_cell("r1q7__w3__wiki__samp__math500")


def test_prune_no_probe_deletes_finished_models(tmp_path, monkeypatch):
    import run_acl

    monkeypatch.setattr(quantize, "models_dir", lambda: tmp_path)
    done = {P16[1]}
    monkeypatch.setattr(run_acl, "_cell_complete", lambda cell: cell.id in done)
    for c in P16[1:3]:
        (tmp_path / c.rsplit("__", 2)[0]).mkdir()
    assert run_acl.prune("P16") == []                                   # 사후 측정(M)이 없으면 기본 규칙은 남긴다
    assert run_acl.prune("P16", need_probe=False) == ["r1l8__w3__self"]  # 평가가 끝난 것만
    assert (tmp_path / "r1l8__w3__wiki").exists()


# ---------------------------------------------------------------- 분석 (합성 데이터)

def fake_loader(missing=(), wiki=0.3, self_=0.0, draw1_wiki=None):
    rng = np.random.default_rng(0)
    base = rng.integers(2000, 8000, 500)

    def load(cell_id):
        if cell_id in missing:
            return None
        m, prec, cal, dec, bench = cell_id.split("__")
        if prec == "bf16":
            e = 0.0
        elif cal.startswith("wiki"):
            e = draw1_wiki if (cal.endswith("_s1") and draw1_wiki is not None) else wiki
        else:
            e = self_
        return {f"{bench}-{i}": [{"n_gen_tokens": int(round(t * math.exp(e))), "correct": True, "truncated": False,
                                  "sample_idx": 0}] for i, t in enumerate(base)}
    return load


def test_delta_and_definition():
    assert abs(D.D4.delta(2, 2) - 1.96 * 0.0778) < 1e-12 and abs(D.D4.delta(2, 2) - 0.152) < 1e-3
    assert D.cell_ids() == P16


def test_l_c_recovers_effect_and_claims():
    res = D.analyse(loader=fake_loader(), b=200, final=False)
    t = res["F"]["L_C"]
    assert res["complete"] and abs(t["est"] - 0.3) < 2e-3 and t["reject"] and t["claim"]
    assert set(res["per_draw"]) == {"d0", "d1"} and abs(res["per_draw"]["d1"]["est"] - 0.3) < 2e-3
    assert abs(res["describe"][P16[2]]["L"] - 0.3) < 2e-3


def test_l_c_inside_margin_is_not_claimed():
    res = D.analyse(loader=fake_loader(wiki=0.1), b=200, final=False)
    t = res["F"]["L_C"]
    assert t["reject"] and not t["claim"]                                # 0.1 < δ 0.152
    res = D.analyse(loader=fake_loader(wiki=0.3, draw1_wiki=0.0), b=200, final=False)
    assert abs(res["F"]["L_C"]["est"] - 0.15) < 2e-3 and not res["F"]["L_C"]["claim"]   # draw 평균이 여유 안


def test_masked_until_complete_and_final_rule():
    miss = (P16[3],)
    res = D.analyse(loader=fake_loader(missing=miss), b=200, final=False)
    assert not res["complete"] and res["F"] == {} and res["per_draw"] == {} and res["describe"] == {}
    assert res["cells"][P16[3]] is False and "가림" in res["notes"][0]
    res = D.analyse(loader=fake_loader(missing=miss), b=200, final=True)
    assert "L_C" not in res["F"] and set(res["per_draw"]) == {"d0"} and any("L_C" in n for n in res["notes"])
    assert "| L_C |" not in D.report(res)


def test_report_renders():
    txt = D.report(D.analyse(loader=fake_loader(), b=200, final=False))
    assert "| L_C |" in txt and "draw 별 C_d" in txt and "r1l8__w3__wiki_s1__samp__math500" in txt


def test_prune_after_eval_only_for_p16_with_env(monkeypatch):
    import run_acl

    calls = []
    monkeypatch.setattr(run_acl.evaluate, "run_cell", lambda cell, limit=None: (500, 500))
    monkeypatch.setattr(run_acl, "prune", lambda tier, need_probe=True: calls.append((tier, need_probe)) or [])
    monkeypatch.delenv("ACL_PRUNE_AFTER_EVAL", raising=False)
    assert run_acl.main(["eval", P16[1]]) == 0 and calls == []                 # 환경변수가 없으면 지우지 않는다
    monkeypatch.setenv("ACL_PRUNE_AFTER_EVAL", "1")
    assert run_acl.main(["eval", "q4b__w3__r1trace__samp__gsm8k"]) == 0 and calls == []   # 다른 등급(P15)은 그대로
    assert run_acl.main(["eval", P16[0]]) == 0 and calls == []                 # BF16 은 양자화 모델이 없다
    assert run_acl.main(["eval", P16[2]]) == 0 and calls == [("P16", False)]
    monkeypatch.setattr(run_acl.evaluate, "run_cell", lambda cell, limit=None: (499, 500))
    assert run_acl.main(["eval", P16[3]]) == 3 and calls == [("P16", False)]   # 덜 끝나면 지우지 않는다
