#!/usr/bin/env bash
# Pod 를 새로 띄울 때마다 한 번: 시스템 패키지, 파이썬 의존성, git 인증(환경변수 참조만), 버전 출력.
#   bash runpod/setup.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
source runpod/env.sh

apt-get update -y -qq && apt-get install -y -qq git tmux >/dev/null
# 이전 pip 설치가 중간에 실패하면 site-packages 에 "~orch" 같은 임시 폴더가 남아 다음 설치의 복구를 막는다 → 지운다.
SP="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
for d in "$SP"/~*; do [ -e "$d" ] && { echo "[setup] 남은 pip 임시 폴더 삭제: $d"; rm -rf "$d"; }; done
pip install -q --upgrade pip
# Ubuntu 이미지의 debian 패키지(PyJWT, blinker 등)는 pip 가 지우지 못한다(uninstall-no-record-file).
# 새 버전을 그 위에 설치해 의존성 해결이 막히지 않게 한다.
pip install -q --ignore-installed PyJWT blinker
pip install -q --no-cache-dir -r requirements-acl.txt

# git: 토큰은 저장하지 않고 push 할 때 환경변수 GH_TOKEN 을 읽게 한다
# 커밋 작성자: 레포 소유자 계정의 noreply 주소 (GitHub 기여 그래프에 잡히도록). 바꾸려면 GIT_USER_NAME/EMAIL.
OWNER_NAME="SHiBA's MASTER"
git config user.name  "${GIT_USER_NAME:-$OWNER_NAME}"
git config user.email "${GIT_USER_EMAIL:-110448207+skytinstone@users.noreply.github.com}"
git config credential.helper '!f() { echo username=x-access-token; echo "password=${GH_TOKEN}"; }; f'
[ -n "${GH_TOKEN:-}" ] || echo "[setup] 경고: GH_TOKEN 이 없음 → 결과 push 가 실패한다(실험은 계속됨)"

python - <<'PY'
import torch, vllm, transformers, datasets
print("GPU         :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "없음")
print("CUDA        :", torch.version.cuda, "| torch", torch.__version__)
print("vLLM        :", vllm.__version__)
print("transformers:", transformers.__version__, "| datasets", datasets.__version__)
PY
python -m pytest -q tests/acl
echo "[setup] 완료: $REPO (브랜치 $(git rev-parse --abbrev-ref HEAD))"
