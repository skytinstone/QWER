"""QWER.ipynb 생성기: 저장소의 코드 전체를 노트북 하나에 담는다.

노트북의 코드 셀은 실행될 때 %%writefile 로 같은 파일을 다시 만든다(백그라운드 실행·재개에 파일이 필요해서).
코드를 고친 뒤에는 이 스크립트를 다시 돌려 노트북을 갱신한다:  python tools/build_notebook.py
"""
import hashlib
import json
import pprint
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE_FILES = [
    ("check_env.py", "환경 판단기"),
    ("qwer/__init__.py", "패키지"),
    ("qwer/runtime.py", "상태 저장·재개·그림/표 기록"),
    ("qwer/paper.py", "논문 조각(TBD 자리 채우기)"),
    ("qwer/gitsync.py", "Git 자동 업로드"),
    ("qwer/monitor.py", "모니터링 화면"),
    ("qwer/pipeline.py", "단계 실행기"),
    ("qwer/quant.py", "RTN·GPTQ·QWER-PTQ"),
    ("qwer/bt.py", "QWER-BT 학습 (Block-AP → E2E-QP)"),
    ("qwer/grading.py", "벤치마크·채점"),
    ("qwer/eval_worker.py", "vLLM 생성·속도 측정 작업자"),
    ("qwer/stages/__init__.py", "단계 패키지"),
    ("qwer/stages/experiments.py", "실험 단계"),
    ("qwer/stages/cl.py", "QWER-CL 단계"),
    ("qwer/stages/diag.py", "전제 진단 단계"),
    ("qwer/stages/retry.py", "QWER-CL 재시도 단계"),
    ("qwer/stages/v2.py", "v2: QWER-BT 학습과 비교"),
    ("qwer/analysis.py", "분석: 짝 부트스트랩·비용 분해·Holm"),
    ("qwer/stages/study.py", "확장 연구: 모델별 양자화 격자"),
    ("qwer/fork.py", "QWER-Fork: 분기 토큰 복원·KV 양자화 흉내·민감도"),
    ("qwer/stages/fork.py", "QWER-Fork 단계 (판정·본 평가·종합)"),
    ("qwer/stages/kvq.py", "QWER-KV: 분기 기준 KV 층 배분 (논문 본 실험)"),
    ("tools/qwer_vllm_plugin/qwer_vllm_plugin/__init__.py", "vLLM 플러그인: TurboQuant 층 제외 지정"),
    ("tools/qwer_vllm_plugin/pyproject.toml", "vLLM 플러그인 패키지 설정"),
]


def code_hash(root):
    """코드 파일 내용의 지문. 노트북과 받아 온 저장소가 같은 코드인지 확인하는 데 쓴다."""
    h = hashlib.sha256()
    for path, _ in CODE_FILES:
        f = root / path
        h.update(f.read_bytes().replace(b"\r\n", b"\n") if f.exists() else b"")
    return h.hexdigest()[:10]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text, hidden=False, raw=False):
    meta = {"cellView": "form", "jupyter": {"source_hidden": True}} if hidden else {}
    return {"cell_type": "code", "execution_count": None, "metadata": meta, "outputs": [],
            "source": (text if raw else text.strip("\n")).splitlines(keepends=True)}


def configs():
    out = {}
    for name in ("smoke", "qwen3_4b", "qwen3_4b_cl", "qwen3_4b_diag", "qwen3_4b_retry", "qwen3_4b_v2",
                 "study_qwen3_4b", "study_qwen3_1p7b", "study_r1_llama8b", "study_qwen3_8b", "study_phi4_mini",
                 "fork_qwen3_4b", "kvq_qwen3_4b", "kvq_qwen3_4b_core", "kvq_qwen3_8b", "kvq_r1_llama8b", "kvq_phi4_mini"):
        cfg = json.loads((ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8"))
        for k in ("work_dir", "models_dir", "repo_dir"):
            cfg.pop(k, None)  # 설정 셀의 경로로 채운다
        out[{"qwen3_4b": "main", "qwen3_4b_cl": "cl", "qwen3_4b_diag": "diag", "qwen3_4b_retry": "retry", "qwen3_4b_v2": "v2",
             "study_qwen3_4b": "study-4b", "study_qwen3_1p7b": "study-1.7b", "study_r1_llama8b": "study-r1-llama-8b",
             "study_qwen3_8b": "study-8b", "study_phi4_mini": "study-phi4-mini", "fork_qwen3_4b": "fork-4b",
             "kvq_qwen3_4b": "kvq-4b", "kvq_qwen3_4b_core": "kvq-4b-core", "kvq_qwen3_8b": "kvq-8b", "kvq_r1_llama8b": "kvq-r1-llama-8b",
             "kvq_phi4_mini": "kvq-phi4-mini"}.get(name, name)] = cfg
    return pprint.pformat(out, width=110, sort_dicts=False)


def build():
    cells = [md("""
# QWER: Quantizing Weights for Efficient Reasoning — 실행 노트북

이 노트북 하나로 전체 실험을 돌립니다. **① 설정 셀만 고치고 `런타임 → 모두 실행`** 하면 됩니다.

| 상황 | 할 일 |
|---|---|
| 처음 | ① 에서 `RUN` 고르기 → 모두 실행 |
| 세션이 끊겼을 때 | 그대로 **모두 실행**. 끝난 단계는 건너뛰고, 진행 중이던 단계는 마지막 저장 지점(평가는 문제 하나, PTQ 는 층 하나)부터 이어서 함 |
| 진행 상황 보기 | ⑥ 모니터링 셀 (멈춰도 실험은 계속됨) |
| 실험 멈추기 | ⑧ 셀에서 `STOP = True` 로 바꾸고 그 셀만 실행 |

- 단계가 끝날 때마다 그림·표가 `paper/figures`, `paper/tables` 에 저장되고 `paper/main.tex` 의 PENDING 자리에 자동으로 들어간 뒤 GitHub 에 커밋·push 됩니다.
- 진행 상태·체크포인트는 Google Drive 에 저장됩니다. Drive 를 잃어도 완료된 단계는 GitHub 기록으로 복원됩니다.
- 준비물: A100 런타임, Colab 보안 비밀(왼쪽 열쇠 아이콘)에 `GH_TOKEN` (repo 권한 GitHub 토큰).
""")]
    cells.append(code(f'''
# ① 설정 — 여기만 고치면 됩니다
NOTEBOOK_VERSION = "{code_hash(ROOT)}"   # 이 노트북에 담긴 코드의 지문. ② 셀이 출력하는 저장소 지문과 같으면 최신
RUN = "kvq-4b-core"   # ★ 지금 돌릴 것: 남은 컴퓨팅 단위로 끝까지 가는 4B 핵심 실행 (분기 4 · 경계 4 · 무작위 4, AIME25·HMMT25)
# 컴퓨팅 단위 보호: Colab 오른쪽 위 "리소스"에서 남은 단위와 시간당 사용량(A100)을 보고 적으세요.
# 이 세션은 (남은 단위 − 여유 RESERVE_UNITS) ÷ 시간당 단위 만큼만 돌고, 그 안에 못 끝낼 셀은 시작하지 않습니다.
UNITS_LEFT = None        # 예: 126
UNITS_PER_HOUR = None    # 예: 6.7  (리소스 창에 표시된 값)
RESERVE_UNITS = 10       # 설치·모델 로드·자동 연결 해제 전 대기용 여유
# 다른 RUN 값 (단위를 더 확보했을 때):
#   "kvq-4b"   # 논문 본 실험 QWER-KV(docs/kvq_plan.md): "kvq-4b"(전체 격자) / "kvq-8b" / "kvq-r1-llama-8b" / "kvq-phi4-mini"(주 표)
#             모델별 실행은 서로 독립이라 런타임 여러 개에서 동시에 돌려도 된다 (Drive 작업 폴더가 run 이름별로 나뉨)
#             "fork-4b": QWER-Fork 파일럿(완료)
#             확장 연구(docs/study_plan.md): "study-4b"(상한 26시간) / "study-1.7b" / "study-r1-llama-8b" / "study-phi4-mini" / "study-8b"
#             "v2": QWER-BT(KL·균일) 학습과 AIME25 비교 / "retry": QWER-CL 재시도 1회(변형 3개, KL 기준) / "diag": BF16 vs GPTQ AIME25 전제 진단 / "cl": QWER-CL 1~2단계(관문 미통과 시 자동 정지) / "main": 이전 설계 / "smoke": 1.5B 시험
REPO_URL = "https://github.com/skytinstone/QWER.git"   # 결과가 올라갈 저장소
REPO_DIR = "/content/QWER"
WORK_DIR = "/content/drive/MyDrive/qwer_work"           # 진행 상태·체크포인트 (Drive: 세션이 끊겨도 남음)
MODELS_DIR = "/content/qwer_models"                      # 양자화 모델 (크고 다시 만들 수 있어 로컬 디스크)
GIT_NAME, GIT_EMAIL = "skytinstone", "skytinstone@users.noreply.github.com"
AUTO_DISCONNECT = True   # 실험이 끝나거나 GPU 예산 상한으로 멈추면 5분 뒤 런타임을 끊어 컴퓨팅 단위 소모를 막음

# 실험 설정. 값을 바꾸려면 여기서 고치세요 (bits, 벤치마크, 샘플 수, calibration 크기, 방법 목록 등)
CONFIGS = {configs()}
'''))
    cells.append(code('''
# ② 준비: Drive 연결 → 저장소 받기(있으면 최신으로) → 패키지 설치 → 설정 파일 쓰기
import json, os, subprocess, sys, importlib.util

if "google.colab" in sys.modules:
    from google.colab import drive, userdata
    drive.mount("/content/drive")
    try:
        token = userdata.get("GH_TOKEN")
    except Exception:
        token = None
        print("⚠️ 보안 비밀 GH_TOKEN 이 없어 결과 push 는 실패합니다 (실험은 진행됨).")
    try:  # GPQA 처럼 접근 승인이 필요한 데이터셋용 (Hugging Face 토큰, 해당 데이터셋 약관 동의 필요)
        os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    except Exception:
        print("ℹ️ 보안 비밀 HF_TOKEN 이 없음: GPQA-Diamond 를 쓰는 실행(kvq-*)은 그 벤치마크에서 실패합니다.")
else:
    token = os.environ.get("GH_TOKEN")

url = REPO_URL.replace("https://", f"https://x-access-token:{token}@") if token else REPO_URL
if not os.path.isdir(f"{REPO_DIR}/.git"):
    subprocess.run(["git", "clone", "-q", url, REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "remote", "set-url", "origin", url], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "pull", "-q", "--rebase", "--autostash"], check=False)
for k, v in (("user.name", GIT_NAME), ("user.email", GIT_EMAIL)):
    subprocess.run(["git", "-C", REPO_DIR, "config", k, v], check=True)
os.chdir(REPO_DIR)
import hashlib
from pathlib import Path
_h = hashlib.sha256()
for _p in __CODE_FILES__:
    _h.update(Path(_p).read_bytes().replace(b"\\r\\n", b"\\n") if Path(_p).exists() else b"")
_repo_hash = _h.hexdigest()[:10]
_head = subprocess.run(["git", "log", "-1", "--format=%h %ci"], capture_output=True, text=True).stdout.strip()
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
for d in ("qwer/stages", "configs", "paper", "tools/qwer_vllm_plugin/qwer_vllm_plugin"):
    os.makedirs(d, exist_ok=True)

if importlib.util.find_spec("vllm") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm==0.33.0", "transformers==5.20.2",
                    "accelerate==1.15.0", "datasets==4.8.5", "matplotlib", "math-verify", "gptqmodel==7.6.0"], check=True)

# TurboQuant 층 제외 지정을 vLLM 의 모든 프로세스에 적용하는 플러그인 (런타임마다 설치, 코드가 바뀌어도 반영)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", "./tools/qwer_vllm_plugin"],
               check=True)

cfg = {**CONFIGS[RUN], "work_dir": WORK_DIR, "models_dir": MODELS_DIR, "repo_dir": REPO_DIR}
if UNITS_LEFT is not None or UNITS_PER_HOUR is not None:
    assert UNITS_LEFT and UNITS_PER_HOUR, "UNITS_LEFT 와 UNITS_PER_HOUR 를 둘 다 적으세요"
    cfg["session_gpu_hours"] = round(max(0.0, (UNITS_LEFT - RESERVE_UNITS) / UNITS_PER_HOUR - 0.3), 2)
    print(f"이번 세션 시간 상한: {cfg['session_gpu_hours']}시간 (= ({UNITS_LEFT} − {RESERVE_UNITS}) ÷ {UNITS_PER_HOUR} − 설치 0.3시간)")
elif RUN.endswith("-core"):
    raise RuntimeError("⛔ kvq-4b-core 는 컴퓨팅 단위 보호를 위해 ① 의 UNITS_LEFT·UNITS_PER_HOUR 를 적어야 시작합니다.")
CONFIG = f"configs/{RUN}.json"
with open(CONFIG, "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=2)
print(f"준비 완료: {os.getcwd()}  실행 설정: {CONFIG} ({cfg['model']})")
print(f"코드 지문: 노트북 {NOTEBOOK_VERSION} / 저장소 {_repo_hash}  ({'일치: 최신' if NOTEBOOK_VERSION == _repo_hash else '불일치: GitHub 에서 노트북을 새로 여세요'})  저장소 커밋 {_head}")
'''))
    cells.append(md("""
## ③ 코드
아래 셀들은 실험 코드입니다. **고칠 필요 없이 실행만** 하면 각 셀이 해당 파일을 만듭니다.
(코드를 바꾸고 싶으면 셀 안에서 바로 고쳐도 되고, 저장소의 원본을 고친 뒤 `python tools/build_notebook.py` 로 노트북을 다시 만들어도 됩니다.)
"""))
    for path, title in CODE_FILES:
        src = (ROOT / path).read_text(encoding="utf-8") if (ROOT / path).exists() else ""
        cells.append(code(f"%%writefile {path}\n# {title}\n{src}", hidden=True, raw=True))
    cells.append(code('''
# ④ 환경 판단: 이 런타임(GPU·RAM·디스크)에서 어떤 모델·실험이 가능한지
!python check_env.py --models r1-1.5b,qwen3-4b,r1-7b,qwen3-8b,r1-14b,r1-32b
'''))
    cells.append(code('''
# ⑤ 실험 시작 또는 이어서 진행 (백그라운드). 이미 돌고 있으면 그대로 둠.
#    OOM 등으로 죽으면 30초 뒤 최대 3번 자동 재시작. 특정 단계 다시: launch(CONFIG, redo=["ptq"])
import sys
for m in [m for m in sys.modules if m == "qwer" or m.startswith("qwer.")]:
    del sys.modules[m]   # 방금 쓴 코드로 다시 불러오기
from qwer.pipeline import launch
launch(CONFIG)
if AUTO_DISCONNECT and "google.colab" in sys.modules:
    import json, threading
    from google.colab import runtime
    from qwer.monitor import disconnect_when_done
    from qwer.runtime import Paths
    _status = Paths.from_config(json.load(open(CONFIG, encoding="utf-8")), CONFIG).status
    threading.Thread(target=disconnect_when_done, args=(_status, runtime.unassign), daemon=True).start()
    print("자동 연결 해제 켜짐: 실험이 멈추면 5분 뒤 런타임을 끊습니다.")
'''))
    cells.append(code('''
# ⑥ 모니터링: 현재 단계, 진행률, 시작·종료 예정 시각(KST), 단계 목록, GPU, 최근 로그 (10초마다 갱신)
#    이 셀을 멈춰도(■) 실험은 계속됩니다.
from qwer.monitor import watch
watch(CONFIG, refresh=10)
'''))
    cells.append(code('''
# ⑦ 논문 현황: 단계별 상태표 + 지금까지 저장된 그림
#    본 실험(main)은 paper/ 에, 시험 실행(smoke, "paper": false)은 results/<run>/paper_preview/ 에 저장됨
import glob, json, os
from IPython.display import Image, Markdown, display
from qwer.runtime import Paths
P = Paths.from_config(json.load(open(CONFIG, encoding="utf-8")), CONFIG).paper
print("저장 위치:", P)
if (P / "README.md").exists():
    display(Markdown((P / "README.md").read_text(encoding="utf-8").split("\\n## ")[0]))
for p in sorted(glob.glob(str(P / "figures" / "*.png"))):
    display(Markdown(f"**{os.path.basename(p)}**"), Image(p, width=600))
'''))
    cells.append(code('''
# ⑧ 실험 멈추기: STOP = True 로 바꾸고 이 셀만 실행. 상태를 저장하고 멈추며, ⑤ 셀로 이어서 진행할 수 있음.
STOP = False
if STOP:
    from qwer.pipeline import stop
    stop(CONFIG)
'''))
    files = repr([p for p, _ in CODE_FILES])
    for c in cells:
        c["source"] = [line.replace("__CODE_FILES__", files) for line in c["source"]]
    nb = {"cells": cells,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm", "provenance": []},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    out = ROOT / "QWER.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{out} 생성: 셀 {len(cells)}개")


if __name__ == "__main__":
    build()
