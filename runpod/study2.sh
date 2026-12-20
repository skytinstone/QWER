#!/usr/bin/env bash
# 2차 확증 실험 (Deviation 3, plan.yaml 의 P5): calibration → 양자화 → 평가, 끝나면 사후 분석(probe.sh)과 Pod 정지.
#   bash runpod/study2.sh r1q7,q4b          # 화면: tmux attach -t study2, 로그 $ACL_WORK/logs/acl_study2.log
#   bash runpod/study2.sh r1q7,q4b --stay   # 끝나도 Pod 를 정지하지 않는다
# launch.sh 와 다른 점: 시작할 때 lock 을 지우지 않는다. 그래서 다른 Pod 가 같은 모델(q4b)의 다른 셀을 돌리는 중에도
# 함께 돌 수 있다(셀·양자화·calibration lock 이 겹침을 막는다). 끊기면 같은 명령을 다시: 끝난 부분은 건너뛴다.
# 강제 종료로 이 Pod 의 lock 이 남았으면 내용(호스트·PID)을 확인한 뒤 직접 지운다.
set -euo pipefail
MODEL="${1:?모델 (예: r1q7,q4b)}"
STAY="${2:-}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SESSION=study2
if [ "${ACL_INSIDE_TMUX:-0}" != "1" ]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then echo "이미 실행 중: tmux attach -t $SESSION"; exit 1; fi
  tmux new-session -d -s "$SESSION" "ACL_INSIDE_TMUX=1 bash '$REPO/runpod/study2.sh' '$MODEL' '$STAY'; echo '[study2] 끝. 엔터로 닫기'; read"
  echo "시작: tmux attach -t $SESSION  (로그 ${ACL_WORK:-/workspace}/logs/acl_study2.log)"
  exit 0
fi

cd "$REPO"
source runpod/env.sh
exec > >(tee -a "$ACL_WORK/logs/acl_study2.log") 2>&1
git pull -q --rebase --autostash origin "$ACL_BRANCH" || true
echo "[launch] $(date '+%F %T') tiers=P5 model=$MODEL commit=$(git rev-parse --short HEAD) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
OWNER_NAME="SHiBA's MASTER"
if [ "$(git config user.email || true)" = "runpod@users.noreply.github.com" ]; then
  git config user.name "${GIT_USER_NAME:-$OWNER_NAME}"
  git config user.email "${GIT_USER_EMAIL:-110448207+skytinstone@users.noreply.github.com}"
fi
python scripts/run_acl.py vllm-info || true

STEPS_TXT="$(python scripts/run_acl.py steps P5 "$MODEL")" || { echo "[launch] 중단: steps P5 $MODEL 실패"; exit 1; }
mapfile -t STEPS <<< "$STEPS_TXT"
echo "[launch] P5: ${#STEPS[@]} 단계"
for STEP in "${STEPS[@]}"; do
  ok=0
  for attempt in 1 2 3; do
    echo "[launch] $(date '+%F %T') ▶ $STEP (시도 $attempt)"
    # shellcheck disable=SC2086
    if python scripts/run_acl.py $STEP; then ok=1; break; fi
    echo "[launch] 실패: $STEP → 30초 후 재시도 (끝난 부분은 건너뜀; 다른 Pod 가 lock 을 잡고 있으면 그 Pod 가 끝낼 때까지 실패)"
    sleep 30
  done
  if [ "$ok" != "1" ]; then
    echo "[launch] 건너뜀: $STEP 가 3번 실패 (다음 단계로 계속)"
    continue
  fi
  case "$STEP" in calib*|eval*) bash runpod/sync.sh "${STEP}" || true ;; esac
done
bash runpod/sync.sh "tier P5 (${MODEL})" || true
echo "[launch] $(date '+%F %T') 완료: P5 $MODEL"

if [ "$STAY" = "--stay" ]; then
  ACL_INSIDE_TMUX=1 bash runpod/probe.sh
else
  ACL_INSIDE_TMUX=1 bash runpod/probe.sh --stop
fi
