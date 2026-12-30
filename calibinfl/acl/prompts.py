"""프롬프트 템플릿: 이 파일이 유일한 정의다(작업 지시 5절).

q4b  : Qwen3-4B-Thinking-2507 공식 chat template, thinking 기본값. 사용자 메시지는 v1 과 같다(문제 + PROMPT_SUFFIX).
r1q7 : system prompt 없음. 사용자 메시지 "Please reason step by step, and put your final answer within \\boxed{}.\\n\\n{problem}".
       생성 시작을 "<think>\\n" 로 강제한다.
q4h  : Qwen/Qwen3-4B (원본, hybrid). 공식 템플릿의 thinking 기본값(enable_thinking 미지정 = 켬). 사용자 메시지는 q4b 와 같다.
       생성 프롬프트는 "<|im_start|>assistant\\n" 로 끝나고 <think> 는 모델이 직접 쓴다(강제하지 않음).
r1q1 : DeepSeek-R1-Distill-Qwen-1.5B. r1q7 과 같은 템플릿·지시문·<think>\\n 강제.
q3r1 : DeepSeek-R1-0528-Qwen3-8B. r1q7 과 같은 지시문, system prompt 없음. 공식 템플릿이 <think> 를 붙이지 않으며 강제하지 않는다.
r1l8 : DeepSeek-R1-Distill-Llama-8B (Deviation 10). r1q7 과 같은 템플릿·지시문·<think>\\n 강제(허브 tokenizer_config 의
       chat_template 이 r1q7 과 같은 문자열을 만든다, 2026-12-29 확인).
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
    "q4h": "<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n",
    "r1q1": "<｜begin▁of▁sentence｜><｜User｜>{content}<｜Assistant｜><think>\n",
    "q3r1": "<｜begin▁of▁sentence｜><｜User｜>{content}<｜Assistant｜>",
    "r1l8": "<｜begin▁of▁sentence｜><｜User｜>{content}<｜Assistant｜><think>\n",
}
QWEN_STYLE = ("q4b", "q4h")          # 사용자 메시지 = 문제 + PROMPT_SUFFIX
R1_STYLE = ("r1q7", "r1q1", "q3r1", "r1l8")  # 사용자 메시지 = R1 지시문 + 문제
FORCE_THINK = ("r1q7", "r1q1", "r1l8")       # 생성 시작을 "<think>\n" 로 강제


def user_message(model, problem):
    if model in QWEN_STYLE:
        return problem + PROMPT_SUFFIX
    if model in R1_STYLE:
        return f"{R1_INSTRUCTION}\n\n{problem}"
    raise ValueError(model)


def force_think(model, text):
    """r1q7: 생성 프롬프트가 "<think>\\n" 로 끝나지 않으면 붙인다(템플릿 버전에 따라 없을 수 있음)."""
    if model in FORCE_THINK and not text.endswith(THINK_START):
        text += THINK_START
    return text


def render(model, problem):
    """모델에 넣을 전체 프롬프트 문자열."""
    return force_think(model, _TEMPLATES[model].format(content=user_message(model, problem)))


def render_raw(model, content):
    """사용자 메시지를 그대로(PROMPT_SUFFIX·R1 지시문 없이) 템플릿에 넣는다. Deviation 4 selfchat 보정 궤적 전용."""
    return force_think(model, _TEMPLATES[model].format(content=content))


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
