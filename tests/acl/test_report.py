"""가짜 jsonl 로 acl_report.py 와 acl_figures.py 가 끝까지 도는지 (숫자가 아니라 실행 여부만)."""
import random

import pytest

from calibinfl.acl import store
from calibinfl.acl.cells import tier_cells

pytest.importorskip("matplotlib")


def _fake(root, n_prob=30, seed=0):
    """모든 셀의 가짜 결과. 문제 ID 는 벤치마크·셀과 무관하게 같은 집합이라 짝 비교가 된다."""
    rng = random.Random(seed)
    for c in tier_cells("all") + tier_cells("P1_fallback"):
        _, n = c.sampling()
        bench = ["aime24", "aime25"] if c.bench == "aime" else ["math500"]
        scale = 1.0 if c.is_bf16 else (1.4 if c.model == "r1q7" else 1.02)
        for b in bench:
            for i in range(n_prob):
                for k in range(n):
                    ok = rng.random() < (0.7 if c.is_bf16 else 0.5)
                    rec = dict.fromkeys(store.FIELDS)
                    rec.update(cell=c.id, model=c.model, problem_id=f"{b}-{i}", benchmark=b, sample_idx=k, seed=0,
                               n_gen_tokens=int(scale * rng.randint(2000, 12000)), truncated=False, has_think_end=True,
                               final_answer="1", correct=ok, reasoning_candidates_correct=(not ok and rng.random() < 0.3))
                    store.append(store.cell_path(c, root), rec)


def test_report_and_figures_run(tmp_path):
    import acl_figures
    import acl_report

    res, out = tmp_path / "acl", tmp_path / "out"
    _fake(res)
    for stage in ("P0", "P1", "P2", "all"):
        r = acl_report.run(stage, res, out, allow_incomplete=True)
        assert r["report"].exists()
        assert (out / "tables" / f"acl_{stage}_cells.tex").exists()
        assert (out / "tables" / f"acl_{stage}_hypotheses.tex").exists()
    text = (out / "reports" / "acl_all.md").read_text()
    assert "H0" in text and "H1" in text and "H2" in text
    a, b = acl_figures.run("all", res, out, allow_incomplete=True)
    assert a.exists() and b.exists() and a.stat().st_size > 0


def test_report_marks_incomplete(tmp_path):
    import acl_report

    res, out = tmp_path / "acl", tmp_path / "out"
    _fake(res, n_prob=3)
    acl_report.run("P0", res, out, allow_incomplete=False)
    text = (out / "reports" / "acl_P0.md").read_text()
    assert "미완료" in text and "필요한 셀 미완료" in text


def test_empty_results(tmp_path):
    import acl_figures
    import acl_report

    acl_report.run("all", tmp_path / "none", tmp_path / "out")
    acl_figures.run("all", tmp_path / "none", tmp_path / "out")
