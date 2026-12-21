"""사후 텍스트 분석 (T)의 본문 예시: 양자화 셀과 BF16 의 추론 텍스트를 한 문제에서 나란히 보인다.

선택 규칙 (docs/decision_log.md 2026-12-20, 텍스트를 보기 전에 고정):
  같은 모델의 BF16 samp 셀과 비교한다. sample_idx 0 이 두 셀 모두 정답이고 두 텍스트 모두 </think> 를 가진 문제 중,
  log(추론 문자 수 비)가 그 문제들의 중앙값(짝수 개면 아래쪽 중앙값)인 문제 하나. 동률은 problem_id 순.
  → 대표 예시이지 가장 극적인 예시가 아니다.
결과: results/acl/examples/<cell>.json (문제 id, 두 텍스트의 추론 구간, 구간 수, 각 구간의 머리 120자).
"""
import json
import math
from pathlib import Path

from . import store
from .cells import ROOT, parse
from .textfeat import SEG_START, THINK_END, features, text_root

CELLS = ("q4b__w3__wiki__samp__math500", "q4h__w3__wiki__samp__math500")
HEAD = 120


def think(text):
    i = text.find(THINK_END)
    return text if i < 0 else text[:i]


def segments(t):
    """추론 구간을 재검토 표지가 머리에 오는 곳에서 나눈다 (textfeat.n_seg 와 같은 정의: len == n_seg)."""
    cuts = [0] + [m.start() for m in SEG_START.finditer(t)] + [len(t)]
    return [t[a:b] for a, b in zip(cuts, cuts[1:]) if b > a or a == 0]


def select(cond_recs, base_recs, cond_texts, base_texts):
    """규칙에 맞는 problem_id 와 log 비. 후보가 없으면 None."""
    ok = lambda recs: {r["problem_id"] for r in recs if r["sample_idx"] == 0 and r["correct"]}  # noqa: E731
    cand = []
    for p in sorted(ok(cond_recs) & ok(base_recs)):
        tc, tb = cond_texts.get((p, 0)), base_texts.get((p, 0))
        if not tc or not tb or THINK_END not in tc or THINK_END not in tb:
            continue
        cand.append((math.log(len(think(tc)) / len(think(tb))), p))
    if not cand:
        return None
    cand.sort()
    r, p = cand[(len(cand) - 1) // 2]
    return p, r, len(cand)


def describe(text):
    t = think(text)
    segs = segments(t)
    return {"think_chars": len(t), "n_seg": features(text)["n_seg"], "seg_heads": [s.strip()[:HEAD] for s in segs],
            "think": t}


def run(cells=CELLS, log=print):
    done = 0
    for cid in cells:
        cell = parse(cid)
        base = cell.baseline()
        tdir = text_root() / cell.model
        tc, tb = tdir / f"{cell.id}.jsonl", tdir / f"{base.id}.jsonl"
        if not tc.exists() or not tb.exists():
            log(f"[examples] {cid}: 텍스트 없음, 건너뜀")
            continue
        sel = select(store.read(store.cell_path(cell)), store.read(store.cell_path(base)),
                     store.read_texts(tc), store.read_texts(tb))
        if sel is None:
            log(f"[examples] {cid}: 후보 없음")
            continue
        p, r, n = sel
        out = ROOT / "results" / "acl" / "examples" / f"{cid}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "cell": cid, "baseline": base.id, "problem_id": p, "log_think_ratio": r, "n_candidates": n,
            "rule": "median log think-char ratio among problems solved by sample 0 in both cells, both finished",
            "quant": describe(store.read_texts(tc)[(p, 0)]), "bf16": describe(store.read_texts(tb)[(p, 0)])},
            ensure_ascii=False, indent=1))
        done += 1
        log(f"[examples] {cid}: {p} (log 비 {r:+.3f}, 후보 {n}) → {out}")
    return done


# ---- 원고 부록 그림용 표 (results/tables/examples.tex) ----
# 발췌 규칙 (2026-12-20, 사후): 각 텍스트의 구간 머리 중 가운데 구간(len//2)을 중심으로 연속 5개, 각 앞 SHOW 자.
# 앞 구간의 끝 문장부호가 머리에 붙어 있으므로 앞의 문장부호·공백은 뗀다.
SHOW = 78
N_SHOW = 5
TEX_MAP = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#", "^": r"\^{}",
           "_": r"\_", "%": r"\%", "~": r"\textasciitilde{}", "—": "---", "–": "--", "’": "'", "‘": "`", "“": "``",
           "”": "''", "√": r"$\surd$", "∛": r"$\sqrt[3]{}$", "→": r"$\to$", "×": r"$\times$", "…": r"\ldots{}"}


def _tex(s):
    return "".join(TEX_MAP.get(ch, ch if ord(ch) < 128 else "?") for ch in s)


def excerpt(seg_heads, n=N_SHOW, width=SHOW):
    m = len(seg_heads) // 2
    lo = max(0, m - n // 2)
    out = []
    for h in seg_heads[lo:lo + n]:
        h = " ".join(h.lstrip(" .?!,;:\n").split())
        out.append(h[:width] + ("…" if len(h) > width else ""))
    return lo, out


def write_tex(cells=CELLS, path=None):
    """부록 그림: 셀마다 BF16 과 W3 의 문자 수·구간 수와 가운데 구간 발췌."""
    from .cells import MODEL_NAME
    path = Path(path or ROOT / "results" / "tables" / "examples.tex")
    rows = []
    for cid in cells:
        f = ROOT / "results" / "acl" / "examples" / f"{cid}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        m = cid.split("__")[0]
        rows.append(r"\multicolumn{2}{@{}l}{\textbf{" + MODEL_NAME.get(m, m) + "}, MATH-500 "
                    + _tex(d["problem_id"].replace("math500-test/", "").replace(".json", "")) + r"} \\[1pt]")
        cols = []
        for key, name in (("bf16", "BF16"), ("quant", "W3-wiki")):
            x = d[key]
            lo, ex = excerpt(x["seg_heads"])
            head = (rf"\textit{{{name}}}: {x['think_chars']:,} characters, {x['n_seg']} segments; "
                    rf"segments {lo + 1}--{lo + len(ex)}:")
            body = r"\newline ".join(r"\textbullet~" + _tex(e) for e in ex)
            cols.append(head + r"\newline " + body)
        rows.append(cols[0] + " & " + cols[1] + r" \\[4pt]")
    if not rows:
        return None
    t = [r"% generated by calibinfl/acl/examples.py write_tex; do not edit",
         r"{\footnotesize\raggedright", r"\begin{tabular}{@{}p{0.485\textwidth}@{\hspace{0.03\textwidth}}p{0.485\textwidth}@{}}"] \
        + rows + [r"\end{tabular}}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(t) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_tex())
