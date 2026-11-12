"""벤치마크 불러오기와 수학 답 채점. math-verify 가 있으면 그것을, 없으면 정규화 문자열/수치 비교를 쓴다."""
import re

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."

# 이름: (HF 데이터셋, config, split). 필드 이름은 problem/question, answer 중 있는 것을 쓴다.
# 데이터셋 ID 가 바뀌었으면 config 의 eval.benchmark_sources 로 덮어쓴다.
BENCHMARKS = {
    "math500": ("HuggingFaceH4/MATH-500", None, "test"),
    "aime24": ("HuggingFaceH4/aime_2024", None, "train"),
    "aime25": ("yentinglin/aime_2025", None, "train"),
    "hmmt25": ("MathArena/hmmt_feb_2025", None, "train"),
    "openr1_math": ("open-r1/OpenR1-Math-220k", "default", "train"),
}


def load_problems(name, limit=None, seed=0, sources=None):
    from datasets import load_dataset

    repo, conf, split = (sources or {}).get(name) or BENCHMARKS[name]
    ds = load_dataset(repo, conf, split=split)
    cols = ds.column_names
    pcol = next(c for c in ("problem", "question", "Problem") if c in cols)
    acol = next(c for c in ("answer", "Answer", "final_answer") if c in cols)
    if limit and limit < len(ds):
        ds = ds.shuffle(seed=seed).select(range(limit))
    out = []
    for i, r in enumerate(ds):
        ans = str(r[acol]).strip()
        if not ans:
            continue
        rec = {"id": f"{name}-{r.get('unique_id') or r.get('id') or i}", "problem": r[pcol], "answer": ans}
        for k in ("level", "subject"):  # MATH-500: 난이도별 분석에 쓴다
            if r.get(k) is not None:
                rec[k] = r[k]
        out.append(rec)
    return out


def extract_boxed(text):
    """마지막 \\boxed{...} (중첩 괄호 처리). 없으면 None."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None


def final_answer(text, truncated=False):
    """채점할 답: 예산에서 잘린 출력은 답을 낸 것으로 보지 않고, </think> 가 있으면 그 뒤에서만 찾는다."""
    if truncated:
        return None
    return extract_boxed(text.rsplit("</think>", 1)[-1])


def _norm(s):
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    for a, b in [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\dfrac", "\\frac"),
                 ("\\tfrac", "\\frac"), ("^\\circ", ""), ("^{\\circ}", ""), ("\\%", ""), ("%", ""), (" ", "")]:
        s = s.replace(a, b)
    return s.rstrip(".")


def _num(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


try:
    from math_verify import parse as _mv_parse, verify as _mv_verify
except ImportError:
    _mv_parse = None


def is_correct(pred, gold):
    if pred is None:
        return False
    if _mv_parse is not None:
        try:
            if _mv_verify(_mv_parse(f"${gold}$"), _mv_parse(f"${pred}$")):
                return True
        except Exception:
            pass
    p, g = _norm(pred), _norm(gold)
    if p == g:
        return True
    pn, gn = _num(p), _num(g)
    return pn is not None and gn is not None and abs(pn - gn) < 1e-6 * max(1, abs(gn))
