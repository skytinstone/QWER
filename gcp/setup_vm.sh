#!/usr/bin/env bash
# VM 에서 한 번: /workspace(RunPod 과 같은 경로), 드라이버 확인, Python 3.11 venv(uv) + requirements-acl.txt(RunPod 과 같은 고정 버전),
# 비밀값 파일, git 인증, 버전 출력, CPU 시험.
#   git clone -b acl2027 https://github.com/skytinstone/QWER.git && bash QWER/gcp/setup_vm.sh
# 비밀값(GH_TOKEN, HF_TOKEN)은 레포 밖 ~/.config/qwer/secrets.env (권한 600)에만 둔다. 처음 실행할 때 입력받는다(화면에 보이지 않음).
# 비대화식으로 넣으려면: gcp/control.ipynb 의 '비밀값' 칸(표준 입력으로 전달).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CONF="$HOME/.config/qwer"
SECRETS="$CONF/secrets.env"
mkdir -p "$CONF" && chmod 700 "$CONF"

sudo mkdir -p /workspace && sudo chown "$(id -u):$(id -g)" /workspace
for t in git tmux curl; do
  command -v "$t" >/dev/null || { sudo apt-get update -y -qq && sudo apt-get install -y -qq git tmux curl >/dev/null; break; }
done
# g++: vLLM 0.33 의 FlashInfer 가 첫 실행 때 샘플링 커널을 nvcc 로 JIT 컴파일한다. Deep Learning VM 이미지에는 gcc 만 있고
# g++(cc1plus)가 없어 엔진 시작이 실패했다(2026-12-28, docs/decision_log.md). 컴파일이 되는지로 확인한다
echo 'int main(){return 0;}' | g++ -x c++ - -o /tmp/qwer_gxx_test >/dev/null 2>&1 || {
  sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 update -y -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 install -y -qq g++ >/dev/null
}

# Deep Learning VM 은 첫 부팅 때 드라이버를 설치한다(수 분). 끝날 때까지 기다린다.
for i in $(seq 1 60); do
  nvidia-smi >/dev/null 2>&1 && break
  echo "[setup] NVIDIA 드라이버 설치 대기 ($i/60)"; sleep 10
done
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || { echo "[setup] GPU 를 찾지 못함"; exit 1; }

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
# Python 3.11 은 uv 로 받고, 패키지는 RunPod 과 같은 pip 로 설치한다
# (uv pip 은 nvidia-nvvm 13.5.79 휠의 WHEEL 메타데이터를 거부한다: "Invalid Wheel-Version". pip 는 받아들인다)
[ -x "$HOME/venv/bin/pip" ] || { rm -rf "$HOME/venv"; uv venv -q --seed -p 3.11 "$HOME/venv"; }
# shellcheck disable=SC1091
source "$HOME/venv/bin/activate"
python -m pip install -q --upgrade pip
python -m pip install -q -r "$REPO/requirements-acl.txt"

if [ ! -s "$SECRETS" ] && [ -t 0 ]; then
  read -r -s -p "GH_TOKEN (skytinstone/QWER contents 쓰기 권한): " GH; echo
  read -r -s -p "HF_TOKEN (읽기; 없으면 엔터): " HF; echo
  (umask 077; printf 'export GH_TOKEN=%q\nexport HF_TOKEN=%q\n' "$GH" "$HF" > "$SECRETS")
  unset GH HF
fi
if [ -s "$SECRETS" ]; then chmod 600 "$SECRETS"; source "$SECRETS"; fi
[ -n "${GH_TOKEN:-}" ] || echo "[setup] 경고: GH_TOKEN 이 없음 → 결과 push 가 실패한다(실험은 계속됨)"

cd "$REPO"
git checkout -q acl2027 && git pull -q --rebase origin acl2027 || true
# git: 토큰은 저장하지 않고 push 할 때 환경변수 GH_TOKEN 을 읽게 한다 (runpod/setup.sh 와 같음)
OWNER_NAME="SHiBA's MASTER"
git config user.name  "${GIT_USER_NAME:-$OWNER_NAME}"
git config user.email "${GIT_USER_EMAIL:-110448207+skytinstone@users.noreply.github.com}"
git config credential.helper '!f() { echo username=x-access-token; echo "password=${GH_TOKEN}"; }; f'

python - <<'PY'
import torch, vllm, transformers, datasets, platform
print("Python      :", platform.python_version())
print("GPU         :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "없음")
print("CUDA        :", torch.version.cuda, "| torch", torch.__version__)
print("vLLM        :", vllm.__version__)
print("transformers:", transformers.__version__, "| datasets", datasets.__version__)
PY
python -m pytest -q tests/acl
df -h /workspace | tail -1 | awk '{print "[setup] 디스크 여유 " $4 " / " $2}'
touch "$CONF/setup_done"   # gcp/job.sh run 이 이 표시가 없으면 설정부터 다시 한다(설정 중 회수 대비)
echo "[setup] 완료: $REPO (브랜치 $(git rev-parse --abbrev-ref HEAD), commit $(git rev-parse --short HEAD))"
echo "다음: bash gcp/job.sh start P8,P11 q4b,r1q7"
