#!/usr/bin/env bash
# launch 가 끝나면 같은 Pod 에서 사후 분석(runpod/probe.sh)을 이어 돌리고, 끝나면 Pod 를 정지한다.
# 이 Pod 의 autostop(같은 launch 감시)은 끈다: 그대로 두면 launch 종료 10분 뒤 probe 도중에 Pod 를 정지한다.
#   bash runpod/then_probe.sh acl_q4h-q4b      # 화면: tmux attach -t then_probe, 로그 $ACL_WORK/logs/then_probe.log
# launch 가 중단(aborted)으로 끝나면 probe 를 돌리지 않고 autostop 과 같이 결과 push 후 Pod 를 정지한다.
set -uo pipefail
LAUNCH="${1:?기다릴 launch 세션 이름 (예: acl_q4h-q4b)}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${ACL_WORK:-/workspace}"
LOG="$WORK/logs/${LAUNCH}.log"
ME=then_probe
if [ "${ACL_INSIDE_TMUX:-0}" != "1" ]; then
  [ -f "$LOG" ] || { echo "launch 로그가 없음: $LOG"; exit 1; }
  if tmux has-session -t "$ME" 2>/dev/null; then echo "이미 실행 중: tmux attach -t $ME"; exit 1; fi
  if tmux has-session -t "autostop_${LAUNCH}" 2>/dev/null; then
    tmux kill-session -t "autostop_${LAUNCH}" && echo "autostop_${LAUNCH} 끔 (정지는 probe 가 끝난 뒤 이 스크립트가 한다)"
  fi
  tmux new-session -d -s "$ME" "ACL_INSIDE_TMUX=1 bash '$REPO/runpod/then_probe.sh' '$LAUNCH'"
  echo "대기 시작: $LAUNCH 완료 → probe → Pod 정지 (화면: tmux attach -t $ME)"
  exit 0
fi

exec > >(tee -a "$WORK/logs/${ME}.log") 2>&1
state() {   # autostop.sh 와 같은 판정: running | aborted | done
  local start
  start="$(grep -n "tiers=" "$LOG" | tail -1 | cut -d: -f1)"
  [ -n "$start" ] || { echo running; return; }
  if tail -n +"$start" "$LOG" | grep -qE '^\[launch\] 중단'; then echo aborted
  elif tail -n +"$start" "$LOG" | grep -qE '^\[launch\] .* 완료:'; then echo done
  else echo running; fi
}
echo "[then_probe] $(date '+%F %T') 감시 시작: $LOG"
while [ "$(state)" = "running" ]; do sleep 60; done
s="$(state)"
echo "[then_probe] $(date '+%F %T') launch 상태: $s"
cd "$REPO"
if [ "$s" = "done" ]; then
  ACL_INSIDE_TMUX=1 bash runpod/probe.sh --stop
else
  bash runpod/sync.sh "then_probe ${LAUNCH} ${s}" || true
  if command -v runpodctl >/dev/null 2>&1 && [ -n "${RUNPOD_POD_ID:-}" ]; then runpodctl stop pod "$RUNPOD_POD_ID"
  else echo "[then_probe] runpodctl 없음 → RunPod 화면에서 직접 Stop"; fi
fi
