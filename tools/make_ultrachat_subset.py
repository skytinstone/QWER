"""Deviation 4 selfchat 보정용 비수학 프롬프트 목록 → configs/subsets/ultrachat_1024.json.

규칙(출력 생성 전 고정): HuggingFaceH4/ultrachat_200k test_sft (revision 고정)의 첫 턴 prompt 를
numpy.random.default_rng(0).permutation(n_rows) 순서로 보면서, 길이 30–2,000자이고 수학·코드 표지(EXCLUDE)가 없고
숫자 글자가 20개 이하인 것을 앞에서부터 1,024개. id = ultrachat-<순열 위치>.

    python tools/make_ultrachat_subset.py      (huggingface_hub, pyarrow, numpy 필요; 데이터셋 parquet 하나만 받는다)
"""
import hashlib
import json
import re
from pathlib import Path

REPO = "HuggingFaceH4/ultrachat_200k"
REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
FILE = "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"
N = 1024
EXCLUDE = re.compile(
    r"\$|\\|\bmath|equation|\bsolve|calculat|\bcomput|integral|derivative|probabilit|algebra|geometr|theorem|"
    r"\bproof|\bprove\b|formula|arithmetic|\bsum of\b|python|javascript|\bcode\b|\bcoding|program|function|"
    r"algorithm|\bsql\b|html|\bjava\b|c\+\+", re.IGNORECASE)
OUT = Path(__file__).resolve().parents[1] / "configs" / "subsets" / "ultrachat_1024.json"


def keep(prompt):
    return 30 <= len(prompt) <= 2000 and not EXCLUDE.search(prompt) and sum(ch.isdigit() for ch in prompt) <= 20


def main():
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION)
    prompts = pq.read_table(path, columns=["prompt"]).column("prompt").to_pylist()
    perm = np.random.default_rng(0).permutation(len(prompts))
    items = []
    for pos, row in enumerate(perm):
        p = prompts[int(row)]
        if keep(p):
            items.append({"id": f"ultrachat-{pos}", "row": int(row), "problem_sha1": hashlib.sha1(p.encode()).hexdigest()[:16]})
            if len(items) == N:
                break
    spec = {"dataset": REPO, "config": None, "split": "test_sft", "revision": REVISION, "n_rows": len(prompts),
            "data_files": [FILE], "text_field": "prompt",
            "selection": "rows = numpy.random.default_rng(0).permutation(n_rows); first 1024 first-turn prompts with "
                         "30-2000 characters, no math/code marker (tools/make_ultrachat_subset.py EXCLUDE) and at most "
                         "20 digit characters, in permutation order. ids keep the permutation position.",
            "items": items}
    OUT.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{OUT}: {len(items)} items (scanned {items[-1]['id']})")


if __name__ == "__main__":
    main()
