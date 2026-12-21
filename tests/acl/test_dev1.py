"""Deviation 1 (docs/preregistration_acl.md 6절): 루프 판정, TOST, 부트스트랩 p, Holm, 확증 대비, 보조 길이 지표의 손계산 예제."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from calibinfl.acl import evaluate, loops, store
from calibinfl.acl import stats as S
from calibinfl.acl.cells import parse

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))


def _s(t, ok=True, trunc=False, loop=None, idx=0):
    d = {"n_gen_tokens": t, "correct": ok, "truncated": trunc, "sample_idx": idx}
    if loop is not None:
        d["loop"] = loop
    return d


# ---------------------------------------------------------------- 루프 판정

def test_loop_three_repeats():
    block = list(range(64))
    ids = list(range(1000, 1100)) + block * 3
    f = loops.loop_features(ids)
    assert f["loop"] == 1 and f["loop_start"] == 100


def test_loop_two_repeats_is_not_loop():
    block = list(range(64))
    assert loops.loop_features(list(range(1000, 1100)) + block * 2)["loop"] == 0


def test_loop_overlapping_occurrences_counted_non_overlapping():
    # 주기 32 의 반복: 같은 64-gram 이 32 토큰마다 나오지만 겹치지 않게 세면 0, 64, 128 → 길이 192 면 3번
    period = list(range(32))
    assert loops.loop_features(period * 6)["loop"] == 1      # 192 토큰: 시작 0, 64, 128
    assert loops.loop_features(period * 5)["loop"] == 0      # 160 토큰: 시작 0, 64 (128 은 길이 부족)


def test_loop_only_in_tail():
    block = list(range(64))
    ids = block * 3 + list(range(10_000, 10_000 + 4096))     # 반복이 마지막 4,096 토큰 밖
    assert loops.loop_features(ids)["loop"] == 0


def test_loop_short_and_unique_ratio():
    assert loops.loop_features(list(range(10))) == {"loop": 0, "loop_start": None, "tail_unique_ratio": None}
    f = loops.loop_features(list(range(128)))                 # 65개 64-gram 모두 다름
    assert f["tail_unique_ratio"] == 1.0
    f = loops.loop_features([7] * 128)                       # 65개 모두 같음 → 1/65
    assert f["tail_unique_ratio"] == round(1 / 65, 4) and f["loop"] == 0  # 128 토큰: 시작 0, 64 → 2번


# ---------------------------------------------------------------- 구간·TOST·p·Holm

def test_ci90_indices():
    assert S.ci90(np.arange(10_000)) == (499.0, 9499.0)   # 보완 H.1: 0부터 센 499, 9,499


def test_tost():
    m = math.log(1.1)
    assert S.tost_no_inflation(-0.05, 0.05)
    assert S.tost_no_inflation(-m, m)                        # 닫힌 구간
    assert not S.tost_no_inflation(-0.05, 0.10)              # 0.10 > log 1.1 = 0.0953


def test_verdict_dev1():
    rng = np.random.default_rng(0)
    boots = rng.normal(0, 0.01, 10_000)
    res = {"L": 0.0, "lo": float(np.sort(boots)[250]), "hi": float(np.sort(boots)[9749]), "boots": boots}
    assert S.verdict_dev1(res) == "증가 없음"
    big = {"L": 0.2, "lo": 0.15, "hi": 0.25, "boots": rng.normal(0.2, 0.02, 10_000)}
    assert S.verdict_dev1(big) == "증가 있음"
    wide = {"L": 0.02, "lo": -0.2, "hi": 0.3, "boots": rng.normal(0.02, 0.12, 10_000)}
    assert S.verdict_dev1(wide) == "판정 불가"


def test_boot_p():
    assert S.boot_p(np.ones(10)) == pytest.approx(2 / 11)
    assert S.boot_p(np.zeros(10)) == 1.0
    assert S.boot_p(np.array([-1, 1, 1, 1])) == pytest.approx(2 * 2 / 5)


def test_holm():
    assert S.holm([0.01, 0.04, 0.03]) == [True, False, False]   # 0.01≤0.0167, 0.03>0.025 에서 멈춤
    assert S.holm([0.01, 0.02, 0.04]) == [True, True, True]
    assert S.holm([0.2, 0.01, 0.02]) == [False, True, True]


# ---------------------------------------------------------------- 확증 대비 (손계산)

def _cell(t, n=5):
    return {f"p{i}": [_s(t)] for i in range(n)}


def test_confirmatory_hand_example():
    c = {"bf_s": _cell(100), "bf_g": _cell(100), "self_s": _cell(100), "self_g": _cell(200),
         "wiki_s": _cell(150), "wiki_g": _cell(300)}
    out = S.confirmatory(c)
    d, cc, i = (out["common6"][k] for k in ("D", "C", "I"))
    assert d["est"] == pytest.approx(math.log(2)) and cc["est"] == pytest.approx(math.log(1.5))
    assert i["est"] == pytest.approx(0.0, abs=1e-12)        # [log3 − log1.5] − [log2 − 0] = 0
    assert d["lo"] == pytest.approx(d["hi"])                  # 문제마다 같은 값 → 구간이 한 점
    assert d["holm_reject"] and cc["holm_reject"] and not i["holm_reject"]
    assert out["n_common6"] == 5 and out["methods"] == ["common6", "pairwise"]  # 5 < 200 → 대비별 집합도
    assert out["agree"] is True


def test_confirmatory_pairwise_uses_larger_sets():
    c = {"bf_s": _cell(100, 8), "bf_g": _cell(100, 8), "self_s": _cell(100, 8), "self_g": _cell(200, 8),
         "wiki_s": _cell(150, 8), "wiki_g": _cell(300, 8)}
    for p in ("p5", "p6", "p7"):                             # wiki greedy 에서만 틀린 문제 3개
        c["wiki_g"][p] = [_s(300, ok=False)]
    out = S.confirmatory(c)
    assert out["common6"]["D"]["n"] == 5 and out["pairwise"]["D"]["n"] == 8 and out["pairwise"]["C"]["n"] == 8


# ---------------------------------------------------------------- 보조 길이 지표

def test_ctir_and_problem_log_ratio():
    cond = {"a": [_s(200)], "b": [_s(400)]}
    base = {"a": [_s(100)], "b": [_s(200)]}
    assert S.ctir(cond, base)["ctir"] == pytest.approx(1.0)          # 600/300 − 1
    assert S.problem_log_ratio(cond, base)["est"] == pytest.approx(math.log(2))
    cond2 = {"a": [_s(300)], "b": [_s(200)]}                         # 문제 a 만 3배, b 는 같음
    assert S.ctir(cond2, base)["ctir"] == pytest.approx(500 / 300 - 1)
    assert S.problem_log_ratio(cond2, base)["est"] == pytest.approx(math.log(3) / 2)


def test_rate_and_paired_diff():
    cond = {"a": [_s(1, trunc=True), _s(1)], "b": [_s(1), _s(1)]}
    base = {"a": [_s(1), _s(1)], "b": [_s(1), _s(1)]}
    assert S.rate(cond, "truncated") == 0.25
    assert S.paired_rate_diff(cond, base, "truncated")["diff"] == pytest.approx(0.25)  # (0.5 + 0)/2
    assert S.rate(cond, "loop") is None                                   # loop 기록 없음


def test_km_median():
    d = {"a": [_s(10), _s(20), _s(30), _s(40, trunc=True)]}
    assert S.km_median(d) == 20.0                    # S(10)=0.75, S(20)=0.5
    d2 = {"a": [_s(10), _s(32768, trunc=True), _s(32768, trunc=True), _s(32768, trunc=True)]}
    assert S.km_median(d2) is None                   # 잘림이 절반 넘음 → '≥32768'
    d3 = {"a": [_s(10), _s(15, trunc=True), _s(20), _s(30)]}
    assert S.km_median(d3) == 20.0                   # 10: 3/4; 15 censored; 20: 0.75·(1−1/2)=0.375


def test_problem_median_ratio():
    assert S.problem_median_ratio({"a": [_s(10), _s(30)]}, {"a": [_s(10)]}) == 2.0


def test_loop_decomposition():
    cond = {"a": [_s(1000, loop=1), _s(100, loop=0, idx=1)]}
    base = {"a": [_s(100, loop=0), _s(100, loop=0, idx=1)]}
    d = S.loop_decomposition(cond, base)
    assert d["all"]["ctir"] == pytest.approx(4.5) and d["clean"]["ctir"] == pytest.approx(0.0)
    assert d["share"] == pytest.approx(1.0)
    assert S.loop_decomposition({"a": [_s(1)]}, {"a": [_s(1)]}) is None


def test_redline_loss():
    base = {f"p{i}": [_s(1, ok=True)] for i in range(4)}
    cond = {f"p{i}": [_s(1, ok=(i != 0))] for i in range(4)}
    r = S.redline_loss(cond, base)
    assert r["loss"] == 0.25 and r["gain"] == 0.0 and r["n"] == 4


# ---------------------------------------------------------------- 보고서와 _pre_text 이동

def test_dev1_report_runs(tmp_path):
    import acl_dev1
    from .test_report import _fake

    res, out = tmp_path / "acl", tmp_path / "out"
    _fake(res, n_prob=20)
    r = acl_dev1.run(res, out, allow_incomplete=True)
    assert r["confirm"] is not None and r["missing_confirm"] == []
    assert (out / "reports" / "acl_dev1.md").exists()
    for t in ("dev1_confirm", "dev1_metrics", "dev1_noise"):
        assert (out / "tables" / f"{t}.tex").exists()
    assert any(p["noise"] for p in r["pairs"])
    assert (out / "figures" / "acl_figC_temp.pdf").exists()
    md = (out / "reports" / "acl_dev1.md").read_text(encoding="utf-8")
    assert "확증 검정" in md and "noise floor" in md and "루프 지표 없음" in md
    assert r["judgement"] is not None and "해석 / interpretation" in md and "핵심 2차 지표" in md
    assert "CTIR & common6" in (out / "tables" / "dev1_confirm.tex").read_text()


def test_pretext_moves_only_incomplete_untexted(tmp_path, monkeypatch):
    monkeypatch.setenv("ACL_RESULTS", str(tmp_path / "acl"))
    env = dict.fromkeys(["git_commit", "vllm_version", "transformers_version", "gpu_name"])
    done_c, part_c, new_c = (parse(x) for x in ("q4b__bf16__none__greedy__aime", "q4b__w3__self__samp__aime",
                                                 "q4b__w3__wiki__samp__aime"))
    prob = lambda i: {"id": f"aime24-{i}", "problem": "x", "answer": "1", "benchmark": "aime24"}  # noqa: E731
    for i in range(60):   # 완료(60/60), 텍스트 없음 → 유지
        store.append(store.cell_path(done_c), evaluate.make_record(done_c, prob(i), 0, "\\boxed{1}", 5, False, 1, env))
    for i in range(7):    # 미완료, 텍스트 없음 → 이동
        store.append(store.cell_path(part_c), evaluate.make_record(part_c, prob(i), 0, "\\boxed{1}", 5, False, 1, env))
    for i in range(3):    # 미완료지만 텍스트 저장 레코드 → 유지 (resume)
        store.append(store.cell_path(new_c), evaluate.make_record(new_c, prob(i), 0, "\\boxed{1}", 5, False, 1, env,
                                                                  token_ids=[1, 2, 3]))
    moved = evaluate.pretext("q4b", log=lambda *_: None)
    assert [m[0] for m in moved] == [part_c.id]
    assert store.cell_path(done_c).exists() and store.cell_path(new_c).exists() and not store.cell_path(part_c).exists()
    assert (tmp_path / "acl" / "_pre_text" / "q4b" / f"{part_c.id}.jsonl").exists()


# ---------------------------------------------------------------- 검토 반영 (2026-12-18)

def test_append_after_truncated_line(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_bytes(b'{"a": 1}\n{"b": 2')            # 끊긴 마지막 줄
    store._append_line(p, '{"c": 3}')
    assert store.read(p) == [{"a": 1}, {"c": 3}]   # 새 줄이 깨진 줄에 붙지 않는다


def test_texts_plain_jsonl_roundtrip(tmp_path):
    p = tmp_path / "t.jsonl"
    store.append_text(p, "c", "p1", 0, "hello")
    with open(p, "ab") as f:
        f.write(b'{"cell": "c", "problem_id": "p2", "sam')   # 쓰다 끊김
    store.append_text(p, "c", "p3", 1, "world")
    assert store.read_texts(p) == {("p1", 0): "hello", ("p3", 1): "world"}


def test_confirmatory_holm_skipped_when_contrast_missing():
    c = {"bf_s": _cell(100, 8), "bf_g": _cell(100, 8), "self_s": _cell(100, 8), "self_g": _cell(200, 8),
         "wiki_s": _cell(150, 8), "wiki_g": _cell(300, 8)}
    for i in range(5):                                  # wiki greedy 가 5문제를 틀려 6셀 공통 집합이 3문제
        c["wiki_g"][f"p{i}"] = [_s(300, ok=False)]
    out = S.confirmatory(c)
    assert out["common6"]["I"]["est"] is None and out["common6"]["holm_done"] is False
    assert all(out["common6"][k]["holm_reject"] is None for k in ("D", "C", "I"))
    assert "agree" not in out                           # 한쪽이 Holm 을 못 했으면 일치 여부를 말하지 않는다


def test_zero_token_guard():
    cond = {"a": [_s(0)], "b": [_s(200)]}
    base = {"a": [_s(100)], "b": [_s(100)]}
    assert S.ctir(cond, base)["n"] == 1 and S.ctir(cond, base)["ctir"] == pytest.approx(1.0)
    assert S.problem_median_ratio({"a": [_s(10)]}, {"a": [_s(0)]}) is None


def test_loop_share_requires_material_ctir():
    cond = {"a": [_s(102, loop=0), _s(102, loop=0, idx=1)]}
    base = {"a": [_s(100, loop=0), _s(100, loop=0, idx=1)]}
    d = S.loop_decomposition(cond, base)
    assert d["all"]["ctir"] == pytest.approx(0.02) and d["share"] is None   # CTIR 2% < 5% → 몫을 보고하지 않음


def test_contrast_ctir_hand_example():
    # 전체 샘플 평균: self_g 는 문제마다 [정답 200, 오답(루프) 1000] → 평균 600; 나머지는 100
    c = {k: {f"p{i}": [_s(100), _s(100, idx=1)] for i in range(6)} for k in ("bf_s", "bf_g", "self_s", "wiki_s", "wiki_g")}
    c["self_g"] = {f"p{i}": [_s(200), _s(1000, ok=False, idx=1)] for i in range(6)}
    out = S.confirmatory_ctir(c)["common6"]
    assert out["D"]["est"] == pytest.approx(math.log(6))        # log(600/100) − log(100/100)
    assert out["I"]["est"] == pytest.approx(-math.log(6))       # [0 − 0] − [log 6 − 0]
    assert S.confirmatory(c)["common6"]["D"]["est"] == pytest.approx(math.log(2))  # L 은 정답 샘플만: 200/100


def test_engine_options_pinned_and_bi_opt_in(monkeypatch):
    monkeypatch.delenv("ACL_BATCH_INVARIANT", raising=False)
    kw, info = evaluate.engine_options(parse("q4b__bf16__none__greedy__math500"))
    assert kw == {"max_num_seqs": 256} and info["batch_invariant"] is False       # 기본 끔
    kw, _ = evaluate.engine_options(parse("q4b__bf16__none__greedy2__math500"))
    assert kw == {"max_num_seqs": 16}   # 담당자 결정 B3
    monkeypatch.setenv("ACL_BATCH_INVARIANT", "1")
    monkeypatch.setattr(evaluate, "batch_invariant_available", lambda: False)
    with pytest.raises(RuntimeError):                                             # 켜기로 했는데 없으면 멈춤
        evaluate.engine_options(parse("q4b__bf16__none__greedy__math500"))
    kw, info = evaluate.engine_options(parse("q4b__bf16__none__samp__math500"))   # 샘플링 셀은 영향 없음
    assert info["batch_invariant"] is False


def test_free_space_check(tmp_path):
    from calibinfl.acl import quantize

    quantize.check_free_space(tmp_path, 0, log=lambda *_: None)
    with pytest.raises(RuntimeError):
        quantize.check_free_space(tmp_path, 10 ** 9, log=lambda *_: None)


# ---------------------------------------------------------------- 담당자 결정 B1–B3, B9 (2026-12-18)

def _rand_conf(seed=1, n=60, eff=None):
    """잡음이 있는 6셀 (정답 샘플 1개씩). eff = 셀별 log 배율."""
    rng = np.random.default_rng(seed)
    eff = eff or {}
    base = rng.lognormal(8, 0.6, n)
    return {k: {f"p{i}": [_s(float(base[i] * math.exp(eff.get(k, 0) + rng.normal(0, 0.3))))] for i in range(n)}
            for k in ("bf_s", "bf_g", "self_s", "self_g", "wiki_s", "wiki_g")}


def test_pairwise_I_does_not_alias_common():
    c = _rand_conf()
    out = S.confirmatory(c)
    assert out["pairwise"]["I"] is not out["common6"]["I"]
    out["pairwise"]["I"]["holm_reject"] = "x"
    assert out["common6"]["I"]["holm_reject"] != "x"
    assert out["methods"] == ["common6", "pairwise"] and out["n_common6"] == 60   # 큰 집합에서도 쌍 집합 계산(B2)
    assert set(S.confirmatory_ctir(c)) >= {"common6", "pairwise", "methods"}


def _fam(est_c, rej_c, est_p=None, rej_p=None):
    est_p = est_c if est_p is None else est_p
    rej_p = rej_c if rej_p is None else rej_p
    return {"common6": {"X": {"est": est_c, "holm_reject": rej_c}}, "pairwise": {"X": {"est": est_p, "holm_reject": rej_p}}}


def test_effect_status_rules():
    assert S.effect_status(_fam(0.3, True), "X", 0.1)["status"] == S.ACCEPTED
    assert S.effect_status(_fam(0.05, True), "X", 0.1)["status"] == S.BELOW_FLOOR        # (b) 잡음 바닥 이하
    assert S.effect_status(_fam(0.3, False), "X", 0.1)["status"] == S.NOT_SIG
    assert S.effect_status(_fam(0.3, True, rej_p=False), "X", 0.1)["status"] == S.SET_DISAGREE   # 집합 불일치
    assert S.effect_status(_fam(0.3, True, est_p=-0.3), "X", 0.1)["status"] == S.SET_DISAGREE    # 부호 다름
    assert S.effect_status(_fam(0.3, True), "X", None)["status"] == S.NO_FLOOR
    assert S.effect_status(_fam(None, None), "X", 0.1)["status"] == S.NA


def test_contrast_floor_and_noise_value():
    assert S.contrast_floor("C", {"samp": 0.02, "greedy": 0.09}) == 0.02
    assert S.contrast_floor("D", {"samp": 0.02, "greedy": 0.09}) == 0.09
    assert S.contrast_floor("I", {"samp": 0.02, "greedy": None}) is None
    v = S.noise_floor_value({"L": -0.03}, {"ctir": 0.1})
    assert v["L"] == pytest.approx(0.03) and v["ctir"] == pytest.approx(math.log(1.1))


def _st(status, sign=1):
    return {"status": status, "sign": sign}


def test_combine_and_interpret():
    A, N = S.ACCEPTED, S.NOT_SIG
    assert S.combine_metrics(_st(A), _st(A))["claim"] == "강함"
    assert S.combine_metrics(_st(A), _st(N)) == {"claim": "약함", "sign": 1, "metric": "L"}
    assert S.combine_metrics(_st(N), _st(A, -1)) == {"claim": "약함", "sign": -1, "metric": "CTIR"}
    assert S.combine_metrics(_st(A), _st(A, -1))["claim"] == "불일치(지표)"
    cl = lambda c, s=1: {"claim": c, "sign": s if c in ("강함", "약함") else 0, "metric": None}  # noqa: E731
    assert S.interpret({"D": cl("강함"), "C": cl("없음"), "I": cl("없음")})[0] == "decoding"
    assert S.interpret({"D": cl("없음"), "C": cl("약함"), "I": cl("없음")})[0] == "calibration"
    code, notes = S.interpret({"D": cl("강함"), "C": cl("강함"), "I": cl("없음")})
    assert code == "both" and any("상호작용 없음" in n for n in notes)
    assert S.interpret({"D": cl("강함"), "C": cl("강함"), "I": cl("약함")})[1][1].startswith("상호작용 유의")
    assert S.interpret({"D": cl("없음"), "C": cl("없음"), "I": cl("없음")}, True)[0] == "no_inflation_recommended"
    assert S.interpret({"D": cl("없음"), "C": cl("없음"), "I": cl("없음")}, False)[0] == "none_detected"
    code, notes = S.interpret({"D": cl("강함", -1), "C": cl("없음"), "I": cl("없음")})
    assert code == "none_detected" and any("음의 방향" in n for n in notes)


def test_judgement_end_to_end():
    c = _rand_conf(eff={"self_g": 0.8, "wiki_g": 0.8})        # 디코딩 효과만 (greedy 에서 W3 가 길어짐)
    fl = {"samp": 0.01, "greedy": 0.01}
    j = S.judgement(S.confirmatory(c), S.confirmatory_ctir(c), fl, fl)
    assert j["contrasts"]["D"]["claim"] == "강함" and j["contrasts"]["C"]["claim"] == "없음"
    assert j["code"] == "decoding"
    big = {"samp": 5.0, "greedy": 5.0}                           # 잡음 바닥이 크면 인정 안 함
    assert S.judgement(S.confirmatory(c), S.confirmatory_ctir(c), big, big)["code"] == "none_detected"


def test_text_agreement():
    a = {("p1", 0): "abcdef", ("p2", 0): "same", ("p3", 0): "xyz"}
    b = {("p1", 0): "abcXef", ("p2", 0): "same", ("p4", 0): "q"}
    r = S.text_agreement(a, b, tokenize=lambda t: list(t))
    assert r["n"] == 2 and r["identical"] == 0.5 and r["div_char_median"] == 3 and r["div_tok_median"] == 3
    assert r["div_rel_median"] == pytest.approx(0.5)
    assert S.text_agreement({}, b)["identical"] is None


def test_smoke_format_check():
    ok = evaluate.format_check("reasoning</think>The answer is \\boxed{3}.", False)
    assert ok == {"has_think_end": True, "has_boxed": True, "format_error": False}
    assert evaluate.format_check("no end \\boxed{3}", False)["format_error"]              # </think> 누락
    assert evaluate.format_check("x</think> answer 3", False)["format_error"]               # \\boxed 누락
    assert evaluate.format_check("\\boxed{3}</think> answer 3", False)["format_error"]   # 상자가 think 안에만
    assert not evaluate.format_check("cut off mid", True)["format_error"]                 # 잘림은 따로 센다
    rows = [{"format_error": False, "truncated": False}] * 10
    assert evaluate.smoke_summary(rows)["passed"]
    rows = rows[:9] + [{"format_error": True, "truncated": False}]
    assert not evaluate.smoke_summary(rows)["passed"]                                   # 1/10 = 10% > 5%
    assert evaluate.SMOKE_MODELS == ("q4h", "r1q1", "q3r1")


def test_monitor_follows_excluded_models():
    from calibinfl.acl import monitor

    log = ("[launch] 2026-12-18 07:00:00 tiers=P0,P1 model=r1q7,r1q1,q3r1 commit=abc gpu=A100\n"
           "[launch] 2026-12-18 07:00:05 ▶ smoke r1q1 (시도 1)\n"
           "[launch] 실행 모델: r1q7,q3r1 (요청 r1q7,r1q1,q3r1)\n")
    assert monitor.parse_log(log)[-1]["model"] == "r1q7,q3r1"


# ---------------------------------------------------------------- GPTQ Cholesky 대체 계산 (2026-12-19, r1q7 down_proj)

def test_hessian_inverse_fallback(monkeypatch):
    torch = pytest.importorskip("torch")

    from calibinfl import quant

    torch.manual_seed(0)
    X = torch.randn(64, 8)
    H = X.T @ X
    base = quant.hessian_inverse(H, 0.01)                      # 정상: float32, 대체 계산 없음
    info = {}
    assert torch.allclose(base, quant.hessian_inverse(H, 0.01, info)) and info == {}
    real = quant._chol_hinv

    def fail_f32(M):
        if M.dtype == torch.float32:
            raise torch.linalg.LinAlgError("not positive-definite")
        return real(M)

    monkeypatch.setattr(quant, "_chol_hinv", fail_f32)
    info = {}
    hi = quant.hessian_inverse(H, 0.01, info)
    assert info == {"dtype": "float64", "damp": 0.01} and hi.dtype == torch.float32
    assert torch.allclose(hi, base, atol=1e-4)                  # 같은 damp 의 float64 결과는 float32 와 거의 같다
    calls = []

    def fail_small_damp(M):
        calls.append(1)
        if M.dtype == torch.float32 or len(calls) < 4:          # float32 와 float64·0.01, 0.02 실패 → 0.03 에서 성공
            raise torch.linalg.LinAlgError("not positive-definite")
        return real(M)

    monkeypatch.setattr(quant, "_chol_hinv", fail_small_damp)
    info = {}
    quant.hessian_inverse(H, 0.01, info)
    assert info == {"dtype": "float64", "damp": 0.03}
    monkeypatch.setattr(quant, "_chol_hinv", lambda M: (_ for _ in ()).throw(torch.linalg.LinAlgError("x")))
    with pytest.raises(RuntimeError):
        quant.hessian_inverse(H, 0.01, {})
    Hbad = H.clone()
    Hbad[0, 0] = float("inf")
    with pytest.raises(RuntimeError, match="inf/NaN"):
        quant.hessian_inverse(Hbad, 0.01, {})


def test_gptq_records_fallback(monkeypatch):
    torch = pytest.importorskip("torch")

    from calibinfl import quant

    torch.manual_seed(0)
    W, X = torch.randn(4, 128), torch.randn(256, 128)
    H = X.T @ X
    q0 = quant.gptq(W, H, 3, 128)
    real = quant._chol_hinv
    monkeypatch.setattr(quant, "_chol_hinv", lambda M: real(M) if M.dtype == torch.float64 else
                        (_ for _ in ()).throw(torch.linalg.LinAlgError("x")))
    info = {}
    q1 = quant.gptq(W, H, 3, 128, info=info)
    assert info["damp"] == 0.01 and (q1 - q0).abs().max() < 1e-3 * W.abs().max()


def test_loop_share_undefined_for_one_sample_cells():
    # 문제당 샘플 1개: 루프가 난 문제는 keep 에서 빠져 all == clean → 몫이 구조적으로 0. 이제 None.
    cond = {f"p{i}": [_s(1000 if i < 3 else 150, loop=int(i < 3))] for i in range(10)}
    base = {f"p{i}": [_s(100, loop=0)] for i in range(10)}
    d = S.loop_decomposition(cond, base)
    assert d["all"]["ctir"] == pytest.approx(d["clean"]["ctir"]) and d["share"] is None


def test_km_curve_and_outcome_shares():
    d = {"a": [_s(10, loop=0), _s(20, trunc=True, loop=1, idx=1)], "b": [_s(30, loop=1), _s(40, loop=0, idx=1)]}
    ts, ss = S.km_curve(d)
    assert ts == [0, 10, 30, 40] and ss[1] == pytest.approx(0.75) and ss[2] == pytest.approx(0.375) and ss[3] == 0
    o = S.outcome_shares(d)
    assert (o["truncated"], o["loop_only"], o["clean"]) == (0.25, 0.25, 0.5)
    assert S.outcome_shares({"a": [_s(10)]}) is None
