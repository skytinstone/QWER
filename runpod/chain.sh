#!/usr/bin/env bash
# 돌고 있는 launch 가 "완료"되면, 같은 세션 이름으로 다음 등급을 이어서 시작한다.
# 같은 로그에 새 "tiers=" 줄이 생기므로 autostop 은 유예 시간(10분) 안에 정지를 취소하고 계속 감시한다.
# launch 가 "중단"으로 끝나면 아무것도 하지 않는다(autostop 이 그대로 정지).
#
#   bash runpod/chain.sh q4h,q4b P4        # 지금 launch 의 모델 목록(세션 이름과 같아야 함)과 다음 등급
#   tmux attach -t chain_acl_q4h-q4b       # 대기 화면 (Ctrl-b d)
#   tmux kill-session -t chain_acl_q4h-q4b # 취소
set -uo pipefail
MODEL="${1:?지금 launch 의 모델 목록 (예: q4h,q4b)}"
NEXT="${2:?다음 등급 (예: P4)}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SESSION="acl_${MODEL//,/-}"
ME="chain_${SESSION}"
if [ "${ACL_INSIDE_TMUX:-0}" != "1" ]; then
  if tmux has-session -t "$ME" 2>/dev/null; then echo "이미 대기 중: tmux attach -t $ME"; exit 1; fi
  tmux new-session -d -s "$ME" "ACL_INSIDE_TMUX=1 bash '$REPO/runpod/chain.sh' '$MODEL' '$NEXT'"
  echo "대기 시작: $SESSION 완료 → $NEXT 시작 (화면: tmux attach -t $ME)"
  exit 0
fi
cd "$REPO"
source runpod/env.sh
LOG="$ACL_WORK/logs/${SESSION}.log"
exec > >(tee -a "$ACL_WORK/logs/${ME}.log") 2>&1
state() {   # autostop.sh 와 같은 판정
  local start
  start="$(grep -n "tiers=" "$LOG" | tail -1 | cut -d: -f1)"
  [ -n "$start" ] || { echo running; return; }
  if tail -n +"$start" "$LOG" | grep -qE '^\[launch\] 중단'; then echo aborted
  elif tail -n +"$start" "$LOG" | grep -qE '^\[launch\] .* 완료:'; then echo done
  else echo running; fi
}
echo "[chain] $(date '+%F %T') 대기 시작: $LOG → 완료 후 $NEXT"
[ -f "$LOG" ] || { echo "[chain] launch 로그 없음: $LOG"; exit 1; }
while true; do
  s="$(state)"
  if [ "$s" = "aborted" ]; then echo "[chain] $(date '+%F %T') launch 중단 → 이어서 시작하지 않음"; exit 1; fi
  if [ "$s" = "done" ]; then break; fi
  sleep 60
done
echo "[chain] $(date '+%F %T') launch 완료 → 레포 갱신 후 $NEXT 시작"
git pull -q --rebase --autostash origin "${ACL_BRANCH:-acl2027}" || { git rebase --abort 2>/dev/null; echo "[chain] git pull 실패"; exit 1; }
python scripts/run_acl.py steps "$NEXT" "$MODEL" >/dev/null || { echo "[chain] 등급 $NEXT 를 읽지 못함"; exit 1; }
tmux kill-session -t "$SESSION" 2>/dev/null || true
bash runpod/launch.sh "$NEXT" "$MODEL"
