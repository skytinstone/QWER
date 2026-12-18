"""프롬프트 템플릿: 이 파일이 유일한 정의다(작업 지시 5절).

q4b  : Qwen3-4B-Thinking-2507 공식 chat template, thinking 기본값. 사용자 메시지는 v1 과 같다(문제 + PROMPT_SUFFIX).
r1q7 : system prompt 없음. 사용자 메시지 "Please reason step by step, and put your final answer within \\boxed{}.\\n\\n{problem}".
       생성 시작을 "<think>\\n" 로 강제한다.
아래 문자열은 허브의 공식 템플릿을 사용자 메시지 하나로 렌더링한 결과와 같다(tests/acl/test_prompts.py 가 고정).
실행 시에는 verify_against_tokenizer 로 실제 토크나이저의 apply_chat_template 와 다시 맞춰 보고, 다르면 멈춘다.
"""
import hashlib

from ..grading import PROMPT_SUFFIX

THINK_START = "<think>\n"
R1_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

_TEMPLATES = {
    "q4b": "<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "r1q7": "<｜begin▁of▁sentence｜><｜User｜>{content}<｜Assistant｜><think>\n",
}


def user_message(model, problem):
    if model == "q4b":
        return problem + PROMPT_SUFFIX
    if model == "r1q7":
        return f"{R1_INSTRUCTION}\n\n{problem}"
    raise ValueError(model)


def force_think(model, text):
    """r1q7: 생성 프롬프트가 "<think>\\n" 로 끝나지 않으면 붙인다(템플릿 버전에 따라 없을 수 있음)."""
    if model == "r1q7" and not text.endswith(THINK_START):
        text += THINK_START
    return text


def render(model, problem):
    """모델에 넣을 전체 프롬프트 문자열."""
    return force_think(model, _TEMPLATES[model].format(content=user_message(model, problem)))


def render_official(model, problem, tokenizer):
    """토크나이저의 공식 템플릿으로 렌더링(+ r1q7 의 <think>\\n 강제)."""
    msgs = [{"role": "user", "content": user_message(model, problem)}]
    return force_think(model, tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))


def verify_against_tokenizer(model, tokenizer, probe="What is $1+1$?"):
    """이 파일의 템플릿과 공식 템플릿이 다르면 RuntimeError (실행 시작 시 한 번)."""
    ours, official = render(model, probe), render_official(model, probe, tokenizer)
    if ours != official:
        raise RuntimeError(f"{model} 프롬프트 템플릿 불일치\n ours    : {ours!r}\n official: {official!r}")


def prompt_ids(model, problem, tokenizer):
    """vLLM 에 넘길 토큰 ID. 템플릿에 BOS 문자열이 이미 있으므로 special token 을 더 붙이지 않는다."""
    return tokenizer(render(model, problem), add_special_tokens=False)["input_ids"]


def prompt_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
