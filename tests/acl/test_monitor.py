"""모니터: 가짜 launch 로그와 결과로 단계·남은 시간·보고서가 만들어지는지 (값의 정확성보다 실행 여부)."""
import datetime as dt

from calibinfl.acl import evaluate, monitor, store
from calibinfl.acl.cells import parse

LOG = """[launch] 2026-12-18 07:28:01 tiers=P2 model=q4b commit=abc1234 gpu=NVIDIA A100-SXM4-80GB
[launch] P2: 15 단계
[launch] 2026-12-18 07:28:02 ▶ calib q4b openr1 (시도 1)
[sync] push 완료 (calib q4b openr1)
[launch] 2026-12-18 07:28:20 ▶ calib q4b wiki (시도 1)
[launch] 2026-12-18 07:28:40 ▶ quant q4b__w3__self__samp__aime (시도 1)
[quant] q4b__w3__self 층 9/36 (6.0분)
[quant] q4b__w3__self 층 18/36 (12.0분)
"""


def test_parse_log():
    runs = monitor.parse_log(LOG + "garbage line\n")
    assert len(runs) == 1
    r = runs[0]
    assert r["tiers"] == ["P2"] and r["model"] == "q4b" and r["gpu"] == "NVIDIA A100-SXM4-80GB"
    assert [s["step"] for s in r["steps"]][-1] == "quant q4b__w3__self__samp__aime"
    assert r["quant"]["q4b__w3__self"] == {"j": 18, "n": 36, "min": 12.0}
    assert r["sync"] == ["push 완료 (calib q4b openr1)"]


def test_estimate_and_report(tmp_path, monkeypatch):
    monkeypatch.setenv("ACL_WORK", str(tmp_path))
    monkeypatch.setenv("ACL_RESULTS", str(tmp_path / "res"))
    (tmp_path / "logs").mkdir()
    cid = "q4b__bf16__none__samp__aime"
    log = LOG + ("[launch] 2026-12-18 08:28:40 ▶ quant q4b__w3__wiki__samp__aime (시도 1)\n"
                 f"[launch] 2026-12-18 09:00:00 ▶ eval {cid} (시도 1)\n[eval] {cid}: 0/240 완료, 240 남음\n")
    (tmp_path / "logs" / "acl_q4b.log").write_text(log, encoding="utf-8")
    c = parse(cid)
    for i in range(30):
        rec = evaluate.make_record(c, {"id": f"aime25-{i}", "problem": "x", "answer": "1", "benchmark": "aime25"}, 0,
                                   "</think>\\boxed{1}", 1000, False, 1.0, dict.fromkeys(["git_commit", "vllm_version",
                                   "transformers_version", "gpu_name"]))
        store.append(store.cell_path(c), rec)
    now = dt.datetime(2026, 12, 18, 10, 0, 0)
    run = monitor.parse_log(log)[-1]
    est = monitor.estimate(run, now)
    assert est["current"] == f"eval {cid}"
    cur = next(x for x in est["rows"] if x["step"] == est["current"])
    assert cur["progress"] == "30/240" and cur["basis"] == "현재 셀 속도"
    assert abs(cur["eta"] - 210 * 120) < 1  # 3600초 / 30샘플 = 120초/샘플, 210개 남음
    assert est["remaining"] > cur["eta"] and est["finish"] > now
    text = monitor.report("q4b", now)
    assert "현재 단계" in text and "예상 종료" in text
    assert "단계" in monitor.step_table("q4b", now)
    assert "▶" in monitor.tail("q4b")


def test_no_log(tmp_path, monkeypatch):
    monkeypatch.setenv("ACL_WORK", str(tmp_path))
    assert "launch 로그 없음" in monitor.report("q4b")


def test_fmt():
    assert monitor.fmt_dur(3 * 3600 + 5 * 60) == "3시간 05분" and monitor.fmt_dur(59) == "0분"
    assert monitor.to_kst(None) == "-"


def test_report_with_seed_calib_steps(tmp_path, monkeypatch):
    """P1 의 시드 반복 단계("calib q4b openr1 --seed 1")가 있어도 보고서가 만들어진다."""
    monkeypatch.setenv("ACL_WORK", str(tmp_path))
    monkeypatch.setenv("ACL_RESULTS", str(tmp_path / "res"))
    (tmp_path / "logs").mkdir()
    log = ("[launch] 2026-12-18 13:20:03 tiers=P0,P1,P2 model=q4h,q4b commit=abc gpu=A100\n"
           "[launch] 2026-12-18 13:20:30 ▶ smoke q4h (시도 1)\n")
    (tmp_path / "logs" / "acl_q4h-q4b.log").write_text(log, encoding="utf-8")
    assert not monitor.step_is_done("calib q4b openr1 --seed 1")
    now = dt.datetime(2026, 12, 18, 14, 0, 0)
    assert "예상 종료" in monitor.report("q4h,q4b", now)
    assert "단계" in monitor.step_table("q4h,q4b", now)
