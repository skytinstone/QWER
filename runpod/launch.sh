#!/usr/bin/env bash
# plan.yaml 의 등급·모델 셀을 tmux 세션 안에서 순서대로 돈다: calibration → 양자화 → 평가.
#   bash runpod/launch.sh P0 q4b          # 등급 여러 개: bash runpod/launch.sh P0,P1,P2 q4b
#   bash runpod/launch.sh P0,P1,P2 q4h,q4b   # 모델 여러 개: 등급마다 모델 순서대로 (세션 acl_q4h-q4b)
#   tmux attach -t acl_q4b                # 진행 보기 (Ctrl-b d 로 빠져나옴), 로그 $ACL_WORK/logs/acl_<session>.log
# 끊기거나 Pod 가 재시작되면 같은 명령을 다시 실행: 끝난 샘플·창·양자화 모델은 건너뛴다.
set -euo pipefail
TIERS="${1:?등급 (P0|P1|P2|P1_fallback, 쉼표로 여러 개)}"
MODEL="${2:?모델 (q4b|r1q7|q4h|r1q1|q3r1, 쉼표로 여러 개)}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SESSION="acl_${MODEL//,/-}"
if [ "${ACL_INSIDE_TMUX:-0}" != "1" ]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "이미 실행 중: tmux attach -t $SESSION"; exit 1
  fi
  tmux new-session -d -s "$SESSION" "ACL_INSIDE_TMUX=1 bash '$REPO/runpod/launch.sh' '$TIERS' '$MODEL'; echo '[launch] 끝. 엔터로 닫기'; read"
  echo "시작: tmux attach -t $SESSION  (로그 ${ACL_WORK:-/workspace}/logs/${SESSION}.log)"
  exit 0
fi

cd "$REPO"
source runpod/env.sh
LOG="$ACL_WORK/logs/${SESSION}.log"
exec > >(tee -a "$LOG") 2>&1
echo "[launch] $(date '+%F %T') tiers=$TIERS model=$MODEL commit=$(git rev-parse --short HEAD) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

# 커밋 작성자: 예전 setup.sh 기본값(QWER RunPod)이면 레포 소유자 noreply 주소로 바꾼다 (GitHub 기여 그래프)
OWNER_NAME="SHiBA's MASTER"
if [ "$(git config user.email || true)" = "runpod@users.noreply.github.com" ]; then
  git config user.name "${GIT_USER_NAME:-$OWNER_NAME}"
  git config user.email "${GIT_USER_EMAIL:-110448207+skytinstone@users.noreply.github.com}"
fi
# Deviation 1: 텍스트 없이 시작했다 끝나지 않은 셀을 results/acl/_pre_text/ 로 옮긴다(완료 셀은 그대로)
IFS=',' read -ra MLIST <<< "$MODEL"
for M in "${MLIST[@]}"; do python scripts/run_acl.py pretext "$M"; done
python scripts/run_acl.py vllm-info || true

IFS=',' read -ra TLIST <<< "$TIERS"
for T in "${TLIST[@]}"; do
  mapfile -t STEPS < <(python scripts/run_acl.py steps "$T" "$MODEL")
  echo "[launch] $T: ${#STEPS[@]} 단계"
  for STEP in "${STEPS[@]}"; do
    ok=0
    for attempt in 1 2 3; do
      echo "[launch] $(date '+%F %T') ▶ $STEP (시도 $attempt)"
      # shellcheck disable=SC2086
      if python scripts/run_acl.py $STEP; then ok=1; break; fi
      echo "[launch] 실패: $STEP → 30초 후 재시도 (끝난 부분은 건너뜀)"
      sleep 30
    done
    if [ "$ok" != "1" ]; then
      echo "[launch] 중단: $STEP 가 3번 실패. 로그 확인 후 같은 명령으로 다시 시작."
      bash runpod/sync.sh "partial ${MODEL} ${T}"
      exit 1
    fi
    case "$STEP" in calib*) bash runpod/sync.sh "${STEP}" ;; esac   # 창 사본(results/acl/calib) 커밋
  done
  python analysis/acl_report.py --stage "$T" --allow-incomplete || true
  python analysis/acl_risk.py --allow-incomplete || true
  python analysis/acl_dev1.py --allow-incomplete || true
  bash runpod/sync.sh "report ${T} (${MODEL})"
done
echo "[launch] $(date '+%F %T') 완료: $TIERS $MODEL"
