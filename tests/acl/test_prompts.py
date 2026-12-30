"""프롬프트 렌더링이 템플릿과 정확히 일치하는지 (두 모델, r1q7 의 <think>\\n 강제 포함)."""
import json
from pathlib import Path

import pytest

from calibinfl.acl import prompts

FIX = json.loads((Path(__file__).parent / "fixtures" / "chat_templates.json").read_text(encoding="utf-8"))
PROBLEM = "Find the remainder when $2^{10}$ is divided by $7$."

EXPECTED = {
    "q4b": ("<|im_start|>user\nFind the remainder when $2^{10}$ is divided by $7$.\n"
            "Please reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"),
    "r1q7": ("<｜begin▁of▁sentence｜><｜User｜>Please reason step by step, and put your final answer within \\boxed{}.\n\n"
             "Find the remainder when $2^{10}$ is divided by $7$.<｜Assistant｜><think>\n"),
    # Deviation 1 모델: 허브 공식 템플릿(tests/acl/fixtures/chat_templates.json, 2026-12-18 내려받음)으로 렌더링한 값
    "q4h": ("<|im_start|>user\nFind the remainder when $2^{10}$ is divided by $7$.\n"
            "Please reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n"
            "<|im_start|>assistant\n"),
    "r1q1": ("<｜begin▁of▁sentence｜><｜User｜>Please reason step by step, and put your final answer within \\boxed{}.\n\n"
             "Find the remainder when $2^{10}$ is divided by $7$.<｜Assistant｜><think>\n"),
    "q3r1": ("<｜begin▁of▁sentence｜><｜User｜>Please reason step by step, and put your final answer within \\boxed{}.\n\n"
             "Find the remainder when $2^{10}$ is divided by $7$.<｜Assistant｜>"),
    # Deviation 10 모델: 허브 공식 템플릿(2026-12-29 내려받음, r1q7 과 같은 문자열)
    "r1l8": ("<｜begin▁of▁sentence｜><｜User｜>Please reason step by step, and put your final answer within \\boxed{}.\n\n"
             "Find the remainder when $2^{10}$ is divided by $7$.<｜Assistant｜><think>\n"),
}
ALL = ["q4b", "r1q7", "q4h", "r1q1", "q3r1", "r1l8"]


@pytest.mark.parametrize("model", ALL)
def test_render_exact(model):
    assert prompts.render(model, PROBLEM) == EXPECTED[model]


def test_q4b_user_message_is_v1():
    from calibinfl.grading import PROMPT_SUFFIX

    assert prompts.user_message("q4b", PROBLEM) == PROBLEM + PROMPT_SUFFIX


def test_r1q7_ends_with_think():
    assert prompts.render("r1q7", PROBLEM).endswith("<｜Assistant｜><think>\n")
    assert prompts.render("r1q7", PROBLEM).count("<think>") == 1


class _JinjaTok:
    """허브 tokenizer_config.json 의 공식 chat_template 를 jinja2 로 렌더링하는 가짜 토크나이저."""

    def __init__(self, model):
        jinja2 = pytest.importorskip("jinja2")
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
        self.t, self.bos = env.from_string(FIX[model]["chat_template"]), FIX[model]["bos_token"]

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return self.t.render(messages=msgs, add_generation_prompt=add_generation_prompt, bos_token=self.bos or "")


@pytest.mark.parametrize("model", ALL)
def test_matches_official_template(model):
    tok = _JinjaTok(model)
    assert prompts.render_official(model, PROBLEM, tok) == EXPECTED[model]
    prompts.verify_against_tokenizer(model, tok)  # 예외 없음


class _OldR1Tok:
    """<think>\\n 를 붙이지 않던 예전 R1 템플릿."""

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return f"<｜begin▁of▁sentence｜><｜User｜>{msgs[0]['content']}<｜Assistant｜>"


def test_force_think_on_old_template():
    assert prompts.render_official("r1q7", PROBLEM, _OldR1Tok()) == EXPECTED["r1q7"]


def test_mismatch_raises():
    class Bad:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return "<|im_start|>system\nX<|im_end|>\n" + msgs[0]["content"]

    with pytest.raises(RuntimeError):
        prompts.verify_against_tokenizer("q4b", Bad())


def test_prompt_ids_no_extra_special_tokens():
    seen = {}

    class Tok:
        def __call__(self, text, add_special_tokens=True):
            seen["add"] = add_special_tokens
            return {"input_ids": [1, 2, 3]}

    assert prompts.prompt_ids("r1q7", PROBLEM, Tok()) == [1, 2, 3]
    assert seen["add"] is False


def test_q4h_thinking_default_not_forced():
    """원본 Qwen3-4B: enable_thinking 기본값(켬)에서 생성 프롬프트는 assistant 로 끝나고 <think> 는 모델이 쓴다.
    enable_thinking=False 면 빈 <think></think> 가 붙으므로, 우리 렌더링에 그것이 없음을 확인한다."""
    out = prompts.render("q4h", PROBLEM)
    assert out.endswith("<|im_start|>assistant\n") and "<think>" not in out
