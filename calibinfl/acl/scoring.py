"""채점과 H4 후보 추출. 최종 답·math-verify 비교는 v1 의 calibinfl.grading 을 그대로 쓴다.

최종 답: 잘렸으면 None(오답). 아니면 </think> 뒤(없으면 전체)의 마지막 \\boxed{} (grading.final_answer).
H4 후보: 추론 구간(</think> 이전, 없으면 전체)의 모든 \\boxed{...}/\\fbox{...} 와 "answer is X" 패턴.
"""
import re

from ..grading import final_answer, is_correct

THINK_END = "</think>"
_BOX = re.compile(r"\\(?:boxed|fbox)")
# "answer is" 뒤: $...$, \(...\), 또는 줄·마침표(뒤가 공백/끝)·쉼표·세미콜론 전까지
_ANSWER_IS = re.compile(r"answer is[:\s]*(\$[^$\n]+\$|\\\((?:.+?)\\\)|(?:[^\n,;.]|\.(?=\S))+)", re.IGNORECASE)


def _brace(text, i):
    """text[i] == '{' 에서 짝이 맞는 '}' 까지의 내용. 닫히지 않으면 None."""
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None


def all_boxed(text):
    """모든 \\boxed{...}/\\fbox{...} 내용(등장 순서, 중첩 괄호 처리). 안쪽에 또 있는 \\boxed 도 따로 센다."""
    out = []
    for m in _BOX.finditer(text):
        i = m.end()
        while i < len(text) and text[i] == " ":
            i += 1
        if i < len(text) and text[i] == "{":
            body = _brace(text, i)
            if body is not None:
                out.append(body)
    return out


def reasoning_part(text):
    """추론 구간: 첫 </think> 이전. 없으면 전체."""
    i = text.find(THINK_END)
    return text if i < 0 else text[:i]


def answer_is(text):
    out = []
    for m in _ANSWER_IS.finditer(text):
        s = m.group(1).strip()
        if s.startswith("$") and s.endswith("$"):
            s = s.strip("$")
        elif s.startswith("\\(") and s.endswith("\\)"):
            s = s[2:-2]
        s = s.strip().rstrip(".").strip()
        if s:
            out.append(s)
    return out


def reasoning_candidates(text):
    r = reasoning_part(text)
    return all_boxed(r) + answer_is(r)


def score(text, truncated, gold):
    """샘플 하나의 채점 필드."""
    pred = final_answer(text, truncated)
    correct = is_correct(pred, gold)
    cands = reasoning_candidates(text)
    return {"final_answer": pred, "correct": bool(correct), "has_think_end": THINK_END in text,
            "reasoning_candidates_correct": any(is_correct(c, gold) for c in cands),
            "n_reasoning_candidates": len(cands)}
