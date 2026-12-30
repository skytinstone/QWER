"""Deviation 5 (docs/preregistration_acl.md 10절): 셀·등급, 기존 분석 제외, 첫 정답 후보 위치, 분석 정의(합성 데이터)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis"), str(ROOT / "scripts")]

import acl_dev5 as D  # noqa: E402
import acl_mech as M  # noqa: E402

from calibinfl.acl import evaluate, quantize, textfeat  # noqa: E402
from calibinfl.acl.cells import config_label, parse, tier_cells  # noqa: E402


# ---------------------------------------------------------------- 셀·등급

def test_dev5_tiers_and_steps():
    assert [c.id for c in tier_cells("P9")] == ["q4b__a3__self__samp__math500", "q4b__a3__wiki__samp__math500"]
    p10 = [c.id for c in tier_cells("P10")]
    assert len(p10) == 4 and all("__greedy__math500" in c for c in p10)
    assert [c.model for c in tier_cells("P11")] == ["r1q7", "r1q7"]
    st = evaluate.steps("P11", "q4b,r1q7")
    assert st[0] == ["calib", "r1q7", "openr1", "--seed", "1"] and ["calib", "r1q7", "wiki", "--seed", "1"] in st
    st9 = evaluate.steps("P9", "q4b")
    assert ["calib", "q4b", "openr1"] in st9 and ["quant", "q4b__a3__self__samp__math500"] in st9


def test_awq_spec_and_label():
    c = parse("q4b__a3__wiki__samp__math500")
    q = c.quant()
    assert q["method"] == "awq" and q["bits"] == 3 and q["clip"] is True and q["source"] == "wiki"
    s = quantize.spec(c)
    assert s["clip"] is True and s["group"] == 128 and s["windows"].endswith("calib/q4b/wiki/windows.pt")
    assert "clip" not in quantize.spec(parse("q4b__w3__wiki__samp__math500"))   # 기존 설정의 QUANT_DONE 비교는 그대로
    assert config_label("a3", "self") == "AWQ-W3-self"
    with pytest.raises(ValueError):
        parse("r1q7__a3__self__samp__math500")


def test_dev5_cells_stay_out_of_existing_analyses():
    for c in ("q4b__a3__self__samp__math500", "q4b__w3__self_s1__greedy__math500", "r1q7__w3__wiki_s1__samp__math500"):
        assert M.is_late_cell(c)
    for c in ("q4b__w3__self_s1__samp__math500", "q4b__w3__self__greedy__math500", "r1q7__w3__wiki__samp__math500"):
        assert not M.is_late_cell(c)
    assert M.is_late_prefix("q4b__a3__self") and M.is_late_prefix("r1q7__w3__self_s1")
    assert not M.is_late_prefix("q4b__w3__self_s1") and not M.is_late_prefix("r1q7__w3__wiki")


def test_prune_only_finished_probed_non_mechanism_models(tmp_path, monkeypatch):
    import run_acl

    monkeypatch.setattr(quantize, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(run_acl, "_cell_complete", lambda cell: True)
    for pre in ("q4b__w3__self_s1", "q4b__w3__wiki_s2", "q4b__a3__self"):
        (tmp_path / pre).mkdir()
    gone = run_acl.prune("P10")
    assert set(gone) == {"q4b__w3__self_s1", "q4b__w3__wiki_s2"}       # v1 측정이 git 에 있음
    assert run_acl.prune("P9") == [] and (tmp_path / "q4b__a3__self").exists()   # 메커니즘 v2 대상은 남긴다
    monkeypatch.setattr(run_acl, "_cell_complete", lambda cell: False)
    (tmp_path / "q4b__w3__self_s2").mkdir()
    assert run_acl.prune("P10") == []


# ---------------------------------------------------------------- 첫 정답 후보 위치

def test_first_correct_end_positions():
    eq = lambda c, g: c.strip() == g  # noqa: E731
    text = "<think>try \\boxed{6}. so the answer is 5. wait \\boxed{5} ok</think> final \\boxed{5}"
    think = text[:text.find("</think>")]
    e = textfeat.first_correct_end(text, "5", eq)
    assert think[:e].endswith("answer is 5")
    assert textfeat.first_correct_end(text, "7", eq) is None
    assert textfeat.first_correct_end("<think>\\boxed{ 3 }</think>", "3", eq) == len("<think>\\boxed{ 3 }")
    # 후보는 등장 순서(정규식 종류와 무관)
    spans = textfeat.candidate_spans("answer is 2. then \\boxed{3}")
    assert [s for _, s in spans] == ["2", "3"]


def test_first_correct_end_with_math_verify():
    pytest.importorskip("math_verify")
    text = "<think>we get \\boxed{\\frac{1}{2}} so 0.5</think>\\boxed{1/2}"
    assert textfeat.first_correct_end(text, "\\frac{1}{2}") is not None


# ---------------------------------------------------------------- 분석 (합성 데이터)

def effect(model, prec, cal0, dec):
    if prec == "bf16":
        return 0.0
    table = {("q4b", "w3", "self"): 0.0, ("q4b", "w3", "wiki"): 0.5, ("q4b", "a3", "self"): 0.0,
             ("q4b", "a3", "wiki"): 0.25, ("r1q7", "w3", "self"): 0.03, ("r1q7", "w3", "wiki"): 0.3}
    e = table.get((model, prec, cal0), 0.0)
    if dec == "greedy" and model == "q4b" and prec == "w3":
        e += 0.1 if cal0 == "self" else 0.15     # D = 0.1, I = 0.05
    return e


def fake_loader(missing=(), eff=effect):
    rng = np.random.default_rng(0)
    base = rng.integers(2000, 8000, 500)

    def load(cell_id):
        if cell_id in missing:
            return None
        m, prec, cal, dec, bench = cell_id.split("__")
        e = eff(m, prec, cal.split("_s")[0], dec)
        k = parse(cell_id).sampling()[1]
        return {f"{bench}-{i}": [{"n_gen_tokens": int(round(t * math.exp(e))), "correct": True, "truncated": False,
                                  "sample_idx": j} for j in range(k)] for i, t in enumerate(base)}
    return load


NO = dict(p2=lambda p: None, p1=lambda p: None, ts=lambda c: None)


def test_delta_q():
    assert abs(D.DELTA_Q - 1.96 * 0.0778 * math.sqrt(2.4)) < 1e-12 and abs(D.DELTA_Q - 0.236) < 1e-3


def test_f_tests_recover_effects():
    res = D.analyse(loader=fake_loader(), b=200, **NO)
    F = res["F"]
    assert res["complete"] and not res["notes"]
    assert abs(F["Q_C"]["est"] - 0.25) < 2e-3 and F["Q_C"]["claim"]                  # 0.25 > δ 0.216
    assert abs(F["Q_dC"]["est"] - (0.25 - 0.5)) < 2e-3 and F["Q_dC"]["claim"]          # |−0.25| > δ 0.236
    assert abs(F["G_D"]["est"] - 0.1) < 2e-3 and F["G_D"]["claim"] and F["G_D"]["same_sign"]
    assert abs(F["G_I"]["est"] - 0.05) < 2e-3 and F["G_I"]["claim"]
    assert len(F["G_D"]["draw_est"]) == 3 and F["G_D"]["draws_used"] == 3
    assert abs(F["R_C"]["est"] - 0.27) < 2e-3 and F["R_C"]["claim"]                   # 0.27 > δ(2,2) 0.152
    assert set(res["per_draw_G"]) == {"d0", "d1", "d2"} and set(res["per_draw_R"]) == {"d0", "d1"}
    assert abs(res["per_draw_G"]["d1"]["C_greedy"]["est"] - 0.55) < 2e-3


def test_small_effects_fail_margin_and_tost():
    def eff(model, prec, cal0, dec):
        e = effect(model, prec, cal0, dec)
        if prec == "a3" and cal0 == "wiki":
            return 0.1
        if dec == "greedy" and prec == "w3" and model == "q4b":
            return {"self": 0.0, "wiki": 0.5}.get(cal0, e)      # D = 0, I = 0
        return e
    res = D.analyse(loader=fake_loader(eff=eff), b=200, **NO)
    F = res["F"]
    assert not F["Q_C"]["claim"] and F["Q_dC"]["claim"]                                # 0.1 < δ, 0.1 − 0.5 = −0.4
    assert "G_D" not in F or not F["G_D"]["claim"]
    if "G_D" in F:
        assert F["G_D"]["within_10pct"]


def test_missing_cells_skip_tests():
    res = D.analyse(loader=fake_loader(missing=("q4b__w3__wiki_s2__greedy__math500", "r1q7__w3__self_s1__samp__math500")),
                    b=200, **NO)
    # draw 2 가 덜 끝나면 G 는 draw 0·1 로 (규칙 같음), R1-7B draw 1 이 없으면 R_C 계산 안 함
    assert res["F"]["G_D"]["draws_used"] == 2 and abs(res["F"]["G_D"]["est"] - 0.1) < 2e-3 and res["F"]["G_D"]["claim"]
    assert "R_C" not in res["F"] and any("R_C" in n for n in res["notes"])
    assert "Q_C" in res["F"] and set(res["per_draw_G"]) == {"d0", "d1"}
    assert res["complete"] is False
    res = D.analyse(loader=fake_loader(missing=("q4b__w3__wiki_s1__greedy__math500",)), b=200, **NO)
    assert "G_D" not in res["F"] and "G_I" not in res["F"]                 # draw 1 이 없으면 draw 2 가 있어도 계산 안 함


def test_mechanism_rows_and_rho():
    vals = {"q4b__w3__self": (0.09, 0.3, 0.05), "q4b__w3__wiki": (0.36, 0.6, 0.4), "q4b__a3__self": (0.1, 0.32, 0.06),
            "q4b__a3__wiki": (0.2, 0.5, 0.2), "q4b__w3__selfchat": (0.15, 0.4, 0.1)}

    def p2(pre):
        v = vals.get(pre)
        return None if v is None else {"kl": v[0], "kl_share_high": v[1], "d_log_refl": v[2], "d_log_refl_hi": v[2]}

    res = D.mechanism(fake_loader(eff=lambda m, p, c, d: 0.0 if p == "bf16" else
                                  {"self": 0.0, "wiki": 0.5, "selfchat": 0.3}.get(c, 0.0) * (0.5 if p == "a3" else 1)),
                      prefixes=list(vals), p2=p2, p1=lambda p: {"d_lp_end": -0.1})
    assert len(res["rows"]) == 5 and res["rows"][0]["d_lp_end"] == -0.1
    assert res["rho_q4b"]["kl"]["n"] == 5 and res["rho_q4b"]["kl"]["rho"] > 0.8


def test_after_first_correct_decomposition():
    cond = {f"p{i}": [{"sample_idx": 0, "correct": True}] for i in range(6)}
    base = {f"p{i}": [{"sample_idx": 0, "correct": True}] for i in range(6)}
    tb = {(f"p{i}", 0): {"think_chars": 100, "first_correct_end": 80} for i in range(6)}
    tc = {(f"p{i}", 0): {"think_chars": 200, "first_correct_end": 100} for i in range(6)}
    r = D.after_first_correct(cond, base, tc, tb)
    assert r["n"] == 6 and r["think_chars"] == 200 and r["think_chars_bf16"] == 100
    assert abs(r["post_share"] - 0.5) < 1e-9 and abs(r["post_share_bf16"] - 0.2) < 1e-9
    assert abs(r["inc_post_share"] - 0.8) < 1e-9      # 증가 100 중 80 이 첫 정답 뒤
    tc[("p0", 0)] = {"think_chars": 200, "first_correct_end": None}   # 후보 없음 → 전부 '앞'
    assert D.after_first_correct(cond, base, tc, tb)["found"] == 5 / 6


def test_serving_cost_model():
    W16 = D.weight_bytes("q4b", "bf16")
    assert abs(W16 - 2 * 4_022_272_000) < 1                                   # 4.02B 매개변수 (묶인 임베딩)
    assert D.weight_bytes("q4b", "w3") < D.weight_bytes("q4b", "w4") < W16
    kv = D.kv_bytes_per_token("q4b")
    assert kv == 2 * 36 * 8 * 128 * 2
    cell = {"a": [{"n_gen_tokens": 10, "correct": True}], "b": [{"n_gen_tokens": 20, "correct": False}]}
    want = (10 * W16 + kv * 55) + (20 * W16 + kv * 210)
    assert abs(D.serving_cost(cell, prec="bf16", batch=1) - want) < 1e-3
    tab = D.serving_table(fake_loader())
    assert abs(tab["BF16"]["b1"] - 1) < 1e-12 and tab["W3-wiki"]["b256"] > tab["W3-self"]["b256"]
    assert tab["W3-self"]["b1"] < 1                                            # 길이가 같으면 배치 1 에서는 W3 가 싸다


def test_textfeat_run_v2_writes_positions(tmp_path, monkeypatch):
    import json

    tdir = tmp_path / "texts" / "q4b"
    tdir.mkdir(parents=True)
    cell = "q4b__w3__self__samp__math500"
    recs = [{"cell": cell, "problem_id": "p1", "sample_idx": 0, "text": "<think>answer is 4. wait</think>\\boxed{4}"},
            {"cell": cell, "problem_id": "p2", "sample_idx": 0, "text": "no think tag, answer is 9"}]
    (tdir / f"{cell}.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    (tdir / "q4b__w3__self__greedy__math500.jsonl").write_text("")       # samp 만 대상
    monkeypatch.setenv("ACL_TEXTS", str(tmp_path / "texts"))
    monkeypatch.setattr(textfeat, "out_path_v2", lambda m, c: tmp_path / "out" / m / f"{c}.jsonl")
    monkeypatch.setattr(textfeat, "first_correct_end",
                        lambda t, g: textfeat.__dict__["candidate_spans"](t)[0][0] if g in t else None)
    n = textfeat.run_v2(gold={"p1": "4", "p2": "8"}, log=lambda *a: None)
    rows = [json.loads(x) for x in open(tmp_path / "out" / "q4b" / f"{cell}.jsonl")]
    assert n == 1 and rows[0]["think_chars"] == len("<think>answer is 4. wait") and rows[0]["first_correct_end"] > 0
    assert rows[1]["first_correct_end"] is None
    assert textfeat.run_v2(gold={"p1": "4", "p2": "8"}, log=lambda *a: None) == 0      # 이미 있으면 건너뜀
