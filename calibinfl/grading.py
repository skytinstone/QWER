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
    "amc23": ("math-ai/amc23", None, "test"),
    "gpqa_diamond": ("Idavidrein/gpqa", "gpqa_diamond", "train"),  # 접근 승인 필요(HF_TOKEN). 문제 원문은 저장하지 않는다
    "openr1_math": ("open-r1/OpenR1-Math-220k", "default", "train"),
    "gsm8k": ("openai/gsm8k", "main", "test"),  # 답 = 해설 끝 "#### <수>" (gsm8k_answer)
}


def gsm8k_answer(solution):
    """GSM8K 해설의 최종 답: 마지막 '####' 뒤, 천 단위 쉼표 제거."""
    if "####" not in solution:
        raise ValueError("GSM8K 해설에 '####' 가 없음")
    return solution.rsplit("####", 1)[1].strip().replace(",", "")


MC_LETTERS = "ABCD"


def _gpqa(ds, name):
    """GPQA: 보기 4개를 문제 ID 로 정한 순서로 섞고(재현 가능) 정답을 글자로 둔다."""
    import random
    import zlib

    out = []
    for i, r in enumerate(ds):
        rid = r.get("Record ID") or str(i)
        opts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        order = list(range(4))
        random.Random(zlib.crc32(rid.encode())).shuffle(order)
        body = "\n".join(f"({MC_LETTERS[k]}) {opts[j].strip()}" for k, j in enumerate(order))
        out.append({"id": f"{name}-{rid}", "answer": MC_LETTERS[order.index(0)], "mc": True,
                    "problem": f"{r['Question'].strip()}\n\n{body}\n\nAnswer with the letter of the correct option."})
    return out


def load_problems(name, limit=None, seed=0, sources=None):
    from datasets import load_dataset

    repo, conf, split = (sources or {}).get(name) or BENCHMARKS[name]
    ds = load_dataset(repo, conf, split=split)
    if name.startswith("gpqa"):
        out = _gpqa(ds, name)
        if limit and limit < len(out):
            import random

            out = random.Random(seed).sample(out, limit)
        return out
    if name == "gsm8k":  # 'answer' 열이 해설 전체라 일반 경로를 쓰지 않는다. ID = 원래 행 번호
        out = [{"id": f"gsm8k-{i}", "problem": r["question"], "answer": gsm8k_answer(r["answer"])} for i, r in enumerate(ds)]
        if limit and limit < len(out):
            import random

            out = random.Random(seed).sample(out, limit)
        return out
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


def mc_letter(pred):
    """객관식 답에서 보기 글자: 마지막으로 나온 단독 A-D (예: "(B)", "\\text{C}", "B. 3.2 eV")."""
    found = re.findall(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", pred.upper())
    return found[-1] if found else None


def is_correct(pred, gold):
    if pred is None:
        return False
    if len(gold) == 1 and gold in MC_LETTERS:
        return mc_letter(pred) == gold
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
