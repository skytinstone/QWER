"""벤치마크와 calibration 부분집합 불러오기.

aime    = AIME 2024 (HuggingFaceH4/aime_2024) 30문제 + AIME 2025 (yentinglin/aime_2025, v1 과 같은 출처) 30문제
math500 = HuggingFaceH4/MATH-500 500문제
gsm8k   = openai/gsm8k main test 1,319문제 (Deviation 4)
gpqa    = Idavidrein/gpqa gpqa_diamond 198문제, 보기 4개를 문제 ID 로 섞은 객관식 (Deviation 4; 접근 승인·HF_TOKEN 필요,
          문제 원문은 git 에 올리지 않는다: 문제 캐시와 생성 텍스트는 $ACL_WORK 밑에만 있다)
문제 목록은 work/problems/ 에 한 번 만들어 두고 재사용한다(재개 때 같은 순서).
"""
import hashlib
import json
import os
import re
from pathlib import Path

from .cells import ROOT, axes

EXPECTED = {"aime24": 30, "aime25": 30, "math500": 500, "gsm8k": 1319, "gpqa_diamond": 198}


class SourceError(RuntimeError):
    """데이터 출처를 확인하지 못함 → 멈추고 보고한다(문제를 만들지 않는다)."""


def work_dir():
    return Path(os.environ.get("ACL_WORK", "/workspace"))


def check(name, problems):
    n = EXPECTED.get(name)
    if n is not None and len(problems) != n:
        raise SourceError(f"{name}: 문제 수 {len(problems)} != {n}")
    if name.startswith("aime"):
        bad = [p["id"] for p in problems if not re.fullmatch(r"\d+", p["answer"].strip())]
        if bad:
            raise SourceError(f"{name}: 정수가 아닌 답 {bad[:5]}")
    if name == "gsm8k":
        bad = [p["id"] for p in problems if not re.fullmatch(r"-?\d+(\.\d+)?", p["answer"].strip())]
        if bad:
            raise SourceError(f"{name}: 수가 아닌 답 {bad[:5]}")
    if name.startswith("gpqa"):
        bad = [p["id"] for p in problems if p["answer"] not in ("A", "B", "C", "D")]
        if bad:
            raise SourceError(f"{name}: 보기 글자가 아닌 답 {bad[:5]}")
    ids = [p["id"] for p in problems]
    if len(set(ids)) != len(ids):
        raise SourceError(f"{name}: 문제 ID 중복")
    return problems


def load_benchmark(bench, cache=None):
    """셀 벤치마크(aime, math500)의 문제 목록. 각 문제에 'benchmark' (aime24/aime25/math500) 를 붙인다."""
    from ..grading import load_problems

    parts = axes()["benchmarks"][bench]
    cache = Path(cache or work_dir() / "problems")
    out = []
    for name in parts:
        path = cache / f"{name}.jsonl"
        if path.exists():
            probs = [json.loads(l) for l in open(path, encoding="utf-8")]
        else:
            try:
                probs = load_problems(name)
            except Exception as e:  # noqa: BLE001
                raise SourceError(f"{name} 을 불러오지 못함: {e!r}") from e
            check(name, probs)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in probs), encoding="utf-8")
            tmp.replace(path)
        check(name, probs)
        out += [{**p, "benchmark": name} for p in probs]
    return out


def _sha1(s):
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def subset_spec(source):
    return json.loads((ROOT / axes()["calib_sources"][source]["subset"]).read_text(encoding="utf-8"))


def load_subset(source):
    """configs/subsets/ 의 행 번호로 calibration 문제를 불러오고 문제 해시를 확인한다."""
    from datasets import load_dataset

    spec = subset_spec(source)
    ds = load_dataset(spec["dataset"], spec["config"], split=spec["split"], revision=spec["revision"])
    if len(ds) != spec["n_rows"]:
        raise SourceError(f"{spec['dataset']}: 행 수 {len(ds)} != {spec['n_rows']} (revision {spec['revision']})")
    rows = ds.select([it["row"] for it in spec["items"]])
    field = spec.get("text_field", "problem")  # selfchat(UltraChat) 은 "prompt"
    out = []
    for it, r in zip(spec["items"], rows):
        if _sha1(r[field]) != it["problem_sha1"]:
            raise SourceError(f"{it['id']}: 문제 해시 불일치 (행 순서가 바뀜?)")
        out.append({"id": it["id"], "problem": r[field], "answer": it.get("answer")})
    return out
