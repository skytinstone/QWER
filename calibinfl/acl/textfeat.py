"""사후 텍스트 분석 (T): 저장된 생성 텍스트에서 샘플별 재검토 특징을 뽑는다 (텍스트 자체는 git 에 넣지 않는다).

추론 구간 = 첫 </think> 이전(없으면 전체). 특징:
  chars, think_chars, has_end
  n_reflect  — 재검토 표지 수(REFLECT, 대소문자 무시)
  n_seg      — 1 + 문장·문단 머리에 오는 재검토 표지 수(SEG_START): 추론을 "재검토로 나뉜 구간"으로 본다
  n_boxed_think — 추론 구간의 \\boxed / \\fbox 수
결과: results/acl/textstats/<model>/<cell>.jsonl (problem_id, sample_idx, 위 특징). 정의는 docs/decision_log.md 2026-12-20 행.
"""
import json
import os
import re
from pathlib import Path

from . import store
from .cells import ROOT

THINK_END = "</think>"
_MARK = (r"wait|hmm+|hold on|alternatively|on second thought|"
         r"let me (?:double[- ]?check|verify|re-?check|re-?examine|reconsider)")
REFLECT = re.compile(rf"\b(?:{_MARK})\b", re.IGNORECASE)
SEG_START = re.compile(rf"(?:^|\n|[.!?]\s+)[\s*_\"']*(?:(?:but|so|okay|ok|oh|ah|no)[,!.]?\s+)?(?:{_MARK})\b",
                       re.IGNORECASE)
BOXED = re.compile(r"\\(?:boxed|fbox)\s*\{")


def features(text):
    i = text.find(THINK_END)
    think = text if i < 0 else text[:i]
    return {"chars": len(text), "think_chars": len(think), "has_end": i >= 0,
            "n_reflect": len(REFLECT.findall(think)), "n_seg": 1 + len(SEG_START.findall(think)),
            "n_boxed_think": len(BOXED.findall(think))}


def text_root():
    return Path(os.environ.get("ACL_TEXTS") or Path(os.environ.get("ACL_WORK", "/workspace")) / "texts")


def out_path(model, cell_id):
    return ROOT / "results" / "acl" / "textstats" / model / f"{cell_id}.jsonl"


def run(models=None, log=print):
    """텍스트 파일마다 특징 파일을 (다시) 만든다. 줄 수가 같으면 건너뛴다. 반환: 처리한 셀 수."""
    root, done = text_root(), 0
    for f in sorted(root.glob("*/*.jsonl")):
        model, cell_id = f.parent.name, f.stem
        if models and model not in models:
            continue
        recs = store.read(f)
        out = out_path(model, cell_id)
        if out.exists() and sum(1 for _ in open(out, encoding="utf-8")) == len(recs):
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as g:
            for r in recs:
                if "text" in r:
                    g.write(json.dumps({"problem_id": r["problem_id"], "sample_idx": r["sample_idx"],
                                        **features(r["text"])}) + "\n")
        tmp.rename(out)
        done += 1
        log(f"[textfeat] {cell_id}: {len(recs)} 샘플 → {out}")
    return done


# ---------------------------------------------------------------- 첫 정답 후보 위치 (Deviation 5, 2026-12-28, 출력 생성 전 고정)
# 추론 구간의 답 후보(scoring.reasoning_candidates 와 같은 규칙: \boxed{}/\fbox{} 와 "answer is X")를 등장 순서로 보고,
# 정답(calibinfl.grading.is_correct)인 첫 후보가 끝나는 글자 위치를 남긴다. 없으면 None.
# 대상: MATH-500 셀(텍스트가 있는 것). 결과: results/acl/textstats2/<model>/<cell>.jsonl
#   (problem_id, sample_idx, think_chars, first_correct_end; 정답 여부는 결과 jsonl 과 맞춘다). 분석은 analysis/acl_dev5.py (정답 샘플에서
#   첫 정답 뒤 추론 글자 비율과, BF16 대비 늘어난 추론 길이 중 첫 정답 뒤에서 늘어난 몫).
def candidate_spans(reasoning):
    """[(끝 위치, 후보 문자열)] 등장 순서. scoring 의 \\boxed·answer is 추출과 같은 정규식."""
    from .scoring import _ANSWER_IS, _BOX, _brace

    out = []
    for m in _BOX.finditer(reasoning):
        i = m.end()
        while i < len(reasoning) and reasoning[i] == " ":
            i += 1
        if i < len(reasoning) and reasoning[i] == "{":
            body = _brace(reasoning, i)
            if body is not None:
                out.append((i + len(body) + 2, body))
    for m in _ANSWER_IS.finditer(reasoning):
        s = m.group(1).strip()
        if s.startswith("$") and s.endswith("$"):
            s = s.strip("$")
        elif s.startswith("\\(") and s.endswith("\\)"):
            s = s[2:-2]
        s = s.strip().rstrip(".").strip()
        if s:
            out.append((m.end(), s))
    return sorted(out, key=lambda x: x[0])


def first_correct_end(text, gold, is_correct=None):
    """추론 구간에서 정답인 첫 후보의 끝 글자 위치. 없으면 None."""
    if is_correct is None:
        from ..grading import is_correct
    i = text.find(THINK_END)
    think = text if i < 0 else text[:i]
    for end, cand in candidate_spans(think):
        try:
            if is_correct(cand, gold):
                return end
        except Exception:  # noqa: BLE001  (math-verify 파싱 실패는 오답 후보로)
            continue
    return None


def out_path_v2(model, cell_id):
    return ROOT / "results" / "acl" / "textstats2" / model / f"{cell_id}.jsonl"


def run_v2(models=None, log=print, gold=None):
    """MATH-500 samp 텍스트 파일(기본 q4b 만; 분석이 쓰는 범위)마다 첫 정답 후보 위치 파일을 만든다.
    줄 수가 같으면 건너뛴다. 반환: 처리한 셀 수."""
    root, done = text_root(), 0
    files = [f for m in (models or ("q4b",)) for f in sorted(root.glob(f"{m}/*__samp__math500.jsonl"))]
    for f in files:
        model, cell_id = f.parent.name, f.stem
        recs = [r for r in store.read(f) if "text" in r]
        out = out_path_v2(model, cell_id)
        if out.exists() and sum(1 for _ in open(out, encoding="utf-8")) == len(recs):
            continue
        if gold is None:
            from . import data

            gold = {p["id"]: p["answer"] for p in data.load_benchmark("math500")}
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}.tmp")   # 두 Pod 가 함께 돌아도 임시 파일이 겹치지 않게
        with open(tmp, "w", encoding="utf-8") as g:
            for r in recs:
                t = r["text"]
                i = t.find(THINK_END)
                g.write(json.dumps({"problem_id": r["problem_id"], "sample_idx": r["sample_idx"],
                                    "think_chars": len(t if i < 0 else t[:i]),
                                    "first_correct_end": first_correct_end(t, gold[r["problem_id"]])}) + "\n")
        tmp.rename(out)
        done += 1
        log(f"[textfeat2] {cell_id}: {len(recs)} 샘플 → {out}")
    return done
