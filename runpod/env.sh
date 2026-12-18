# source runpod/env.sh — 모든 runpod 스크립트가 읽는 공통 환경. 비밀값(HF_TOKEN, GH_TOKEN)은 Pod 환경변수로만 받는다.
export ACL_WORK="${ACL_WORK:-/workspace}"
export ACL_LOCK_DIR="${ACL_LOCK_DIR:-/workspace/locks}"
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export ACL_BRANCH="${ACL_BRANCH:-acl2027}"
export PYTHONUNBUFFERED=1
mkdir -p "$ACL_WORK"/{calib,models,problems,logs} "$ACL_LOCK_DIR" "$HF_HOME"
[ -n "${HF_TOKEN:-}" ] || echo "[env] 경고: HF_TOKEN 이 없음 (공개 데이터·모델이라 돌기는 하지만 속도 제한에 걸릴 수 있음)"
