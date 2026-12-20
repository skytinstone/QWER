#!/usr/bin/env bash
# launch 가 멈추거나(로그에 "[launch] 중단") 끝나면("[launch] ... 완료:") 유예 시간 뒤 결과를 push 하고 이 Pod 를 정지한다.
# GPU 과금을 멈추기 위한 것이다. 볼륨(/workspace)의 결과·모델은 그대로 남고, 다시 Start 하면 setup.sh 부터 다시 한다.
#
#   bash runpod/autostop.sh <세션> [유예분=10]      # 예: bash runpod/autostop.sh acl_q4h-q4b
#   tmux attach -t autostop_<세션>                   # 감시 화면 (Ctrl-b d 로 빠져나옴)
#   tmux kill-session -t autostop_<세션>             # 감시 끄기
#
# - 유예 시간 안에 같은 launch 를 다시 시작하면(로그에 새 "tiers=" 줄) 정지를 취소하고 계속 감시한다.
# - launch 세션을 사람이 직접 끈 경우(중단·완료 줄 없음)는 정지하지 않는다.
# - ACL_AUTOSTOP_DRY=1 이면 정지하지 않고 메시지만 남긴다(시험용). ACL_AUTOSTOP_POLL 은 확인 간격(초, 기본 60).
set -uo pipefail
SESSION="${1:?감시할 launch 세션 이름 (예: acl_q4h-q4b, acl_r1q7-r1q1-q3r1)}"
GRACE_MIN="${2:-10}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${ACL_WORK:-/workspace}"
LOG="$WORK/logs/${SESSION}.log"
ME="autostop_${SESSION}"

if [ "${ACL_INSIDE_TMUX:-0}" != "1" ]; then
  [ -f "$LOG" ] || { echo "launch 로그가 없음: $LOG (세션 이름 확인)"; exit 1; }
  if tmux has-session -t "$ME" 2>/dev/null; then echo "이미 감시 중: tmux attach -t $ME"; exit 1; fi
  tmux new-session -d -s "$ME" "ACL_INSIDE_TMUX=1 bash '$REPO/runpod/autostop.sh' '$SESSION' '$GRACE_MIN'"
  echo "감시 시작: $SESSION → 중단·완료 후 ${GRACE_MIN}분 뒤 Pod 정지 (화면: tmux attach -t $ME, 로그: $WORK/logs/${ME}.log)"
  exit 0
fi

exec > >(tee -a "$WORK/logs/${ME}.log") 2>&1
POLL="${ACL_AUTOSTOP_POLL:-60}"
GRACE_S="${ACL_AUTOSTOP_GRACE_S:-$((GRACE_MIN * 60))}"

state() {   # 마지막 launch 실행의 상태: running | aborted | done
  local start
  start="$(grep -n "tiers=" "$LOG" | tail -1 | cut -d: -f1)"
  [ -n "$start" ] || { echo running; return; }
  if tail -n +"$start" "$LOG" | grep -qE '^\[launch\] 중단'; then echo aborted
  elif tail -n +"$start" "$LOG" | grep -qE '^\[launch\] .* 완료:'; then echo done
  else echo running; fi
}

stop_pod() {
  if [ "${ACL_AUTOSTOP_DRY:-0}" = "1" ]; then echo "[autostop] (시험 모드) 여기서 Pod 를 정지했을 것"; return 0; fi
  if command -v runpodctl >/dev/null 2>&1 && [ -n "${RUNPOD_POD_ID:-}" ]; then
    echo "[autostop] $(date '+%F %T') runpodctl stop pod $RUNPOD_POD_ID"
    runpodctl stop pod "$RUNPOD_POD_ID"
  else
    echo "[autostop] runpodctl 또는 RUNPOD_POD_ID 가 없어 정지하지 못함 → RunPod 화면에서 직접 Stop"
  fi
}

echo "[autostop] $(date '+%F %T') 감시 시작: $LOG (확인 ${POLL}초마다, 유예 ${GRACE_S}초, pod=${RUNPOD_POD_ID:-?})"
command -v runpodctl >/dev/null 2>&1 || echo "[autostop] 경고: runpodctl 없음 (정지 단계에서 실패한다)"
while true; do
  s="$(state)"
  if [ "$s" != "running" ]; then
    echo "[autostop] $(date '+%F %T') launch 상태: $s → ${GRACE_S}초 뒤 정지 (그 전에 launch 를 다시 시작하면 취소)"
    grep -E '^\[launch\] (중단|.* 완료:)' "$LOG" | tail -1
    sleep "$GRACE_S"
    if [ "$(state)" = "running" ]; then
      echo "[autostop] $(date '+%F %T') 새 launch 가 시작됨 → 정지 취소, 계속 감시"
      continue
    fi
    (cd "$REPO" && bash runpod/sync.sh "autostop ${SESSION} ${s}") || true
    stop_pod
    exit 0
  fi
  sleep "$POLL"
done
