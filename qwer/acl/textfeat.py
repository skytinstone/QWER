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
