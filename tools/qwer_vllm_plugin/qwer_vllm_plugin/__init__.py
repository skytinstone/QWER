"""vLLM 일반 플러그인: TurboQuant 가 KV 압축에서 뺄 층(경계층 보호 목록)을 환경 변수로 바꾼다.

vLLM 은 `vllm.general_plugins` 진입점을 엔진의 모든 프로세스(프런트엔드, 엔진 코어, 워커)에서 불러온다.
그래서 엔진을 같은 프로세스로 강제하지 않아도(VLLM_ENABLE_V1_MULTIPROCESSING=0 은 처리량을 떨어뜨린다) 설정이 닿는다.

    QWER_KV_SKIP   "default"(vLLM 기본, 기록만) | "none"(아무 층도 빼지 않음) | "0,12,14,16"(이 층들만 뺌)
    QWER_SKIP_LOG  실제로 쓰인 목록을 한 줄씩 기록할 파일. 호출한 쪽이 이 기록으로 적용 여부를 검증한다.

이 패키지는 qwer 저장소에 의존하지 않는다(vLLM 하위 프로세스의 import 경로와 무관하게 돌도록).
"""
import json
import os

_INSTALLED = False


def parse(spec):
    """환경 변수 값 → None(기본) 또는 층 번호 문자열 목록."""
    if spec in (None, "", "default"):
        return None
    if spec == "none":
        return []
    return [str(int(x)) for x in spec.split(",") if x.strip() != ""]


def install(override=None, log=None):
    """TurboQuantConfig.get_boundary_skip_layers 를 감싼다. 이미 감쌌으면 아무것도 하지 않는다. 반환: 성공 여부."""
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        from vllm.model_executor.layers.quantization import turboquant as tq

        orig = tq.TurboQuantConfig.get_boundary_skip_layers
    except (ImportError, AttributeError):
        return False

    def patched(*args, **kw):
        default = [str(x) for x in orig(*args, **kw)]
        used = default if override is None else list(override)
        if log:
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"default": default, "used": used, "pid": os.getpid()}) + "\n")
        return used

    tq.TurboQuantConfig.get_boundary_skip_layers = staticmethod(patched)
    _INSTALLED = True
    return True


def register():
    """vLLM 이 각 프로세스에서 부르는 진입점."""
    if "QWER_KV_SKIP" not in os.environ:
        return
    install(parse(os.environ["QWER_KV_SKIP"]), os.environ.get("QWER_SKIP_LOG"))
