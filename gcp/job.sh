#!/usr/bin/env bash
# VM 에서 Deviation 4·5 등급을 돌린다. runpod/dev4.sh 를 그대로 쓰고 사후 측정(probe)만 뺀다(ACL_NO_PROBE=1; probe 는 RunPod 볼륨에서).
#   bash gcp/job.sh start P8,P11 q4b,r1q7   # 작업을 기록하고 tmux 세션 dev4 에서 시작
#   bash gcp/job.sh resume                  # 부팅 때 gcp/startup.sh 가 호출: 기록된 작업이 끝나지 않았으면 이어서(끝난 단계는 건너뜀)
#   bash gcp/job.sh status                  # 기록·세션·로그 끝부분·GPU
#   bash gcp/job.sh cancel                  # 기록 삭제 (돌고 있는 세션은 tmux kill-session -t dev4 로 따로 끈다)
# 끝나면: results/acl/gcp/<VM>__<등급>.json (상태 done|partial|failed; partial = 건너뛴 단계 있음) 을 push 하고 VM 을 끈다(GPU 과금 중지, 디스크는 남음).
#   Mac 의 gcp/watch.sh 는 이 파일이 원격에 생길 때까지 정지된 VM 을 다시 켠다(Spot 회수 대비).
# 환경변수: QWER_KEEP_VM=1 이면 끝나도 VM 을 끄지 않는다.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CONF="$HOME/.config/qwer"
JOB="$CONF/job"
SECRETS="$CONF/secrets.env"
SESSION=dev4
WORK="${ACL_WORK:-/workspace}"
LOG="$WORK/logs/acl_dev4.log"
cmd="${1:-status}"

marker() {   # $1 = 등급 → 끝 표시 파일 (레포 안, push 됨)
  echo "$REPO/results/acl/gcp/$(hostname -s)__${1//,/-}.json"
}

marker_any() {   # 이 등급을 어느 VM 이든 끝냈으면 그 표시 파일 (여러 존의 VM 이 번갈아 같은 작업을 맡을 때)
  ls "$REPO"/results/acl/gcp/*__"${1//,/-}".json 2>/dev/null | head -1 || true   # 없을 때 실패 코드로 set -e 가 끝내지 않게
}

launch() {
  if tmux has-session -t "$SESSION" 2>/dev/null; then echo "[gcp] 이미 실행 중: tmux attach -t $SESSION"; return 0; fi
  tmux new-session -d -s "$SESSION" "bash '$REPO/gcp/job.sh' run; echo '[gcp] 끝. 엔터로 닫기'; read"
  echo "[gcp] 시작: tmux attach -t $SESSION  (로그 $LOG)"
}

case "$cmd" in
  start)
    TIERS="${2:?등급 (예: P8,P11)}"; MODEL="${3:-q4b}"
    mkdir -p "$CONF"
    echo "$TIERS $MODEL $(date '+%FT%T%z')" > "$JOB"
    launch
    ;;
  resume)
    [ -s "$JOB" ] || { echo "[gcp] 기록된 작업 없음"; exit 0; }
    read -r TIERS MODEL _ < "$JOB"
    git -C "$REPO" pull -q --rebase --autostash origin acl2027 || true
    M="$(marker_any "$TIERS")"
    if [ -n "$M" ]; then
      if [ "$M" = "$(marker "$TIERS")" ]; then
        # 이 VM 이 끝냈는데 다시 켜졌다 = 끝 표시 push 가 실패해 Mac 감시가 켠 경우 → 다시 push
        echo "[gcp] 이미 끝난 작업: $TIERS → push 재시도"
        if [ -s "$SECRETS" ]; then source "$SECRETS"; fi
        (cd "$REPO" && bash runpod/sync.sh "gcp $(hostname -s) $TIERS (재시도)") || true
      else
        echo "[gcp] 다른 VM 이 끝낸 작업: $M"
      fi
      [ "${QWER_KEEP_VM:-0}" = "1" ] || { sleep 60; sudo shutdown -h now; }
      exit 0
    fi
    for i in $(seq 1 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done   # 부팅 직후 드라이버 대기
    launch
    ;;
  run)   # tmux 안에서만
    git -C "$REPO" pull -q --rebase --autostash origin acl2027 || true
    # 설정이 끝나지 않았으면(첫 부팅, 또는 설정 중 회수) 먼저 설정한다. 다시 돌려도 안전(설치된 것은 건너뜀)
    [ -d "$WORK" ] || { sudo mkdir -p "$WORK" && sudo chown "$(id -u):$(id -g)" "$WORK"; }
    if [ ! -f "$CONF/setup_done" ]; then
      mkdir -p "$(dirname "$LOG")"
      echo "[gcp] $(date '+%F %T') 설정부터 (gcp/setup_vm.sh)" | tee -a "$LOG"
      bash "$REPO/gcp/setup_vm.sh" </dev/null 2>&1 | tee -a "$WORK/logs/gcp_setup.log" || true
      [ -f "$CONF/setup_done" ] || { echo "[gcp] 설정 실패 → 로그 $WORK/logs/gcp_setup.log (다음 부팅 때 다시)" | tee -a "$LOG"; exit 1; }
    fi
    # shellcheck disable=SC1091
    source "$HOME/venv/bin/activate"
    if [ -s "$SECRETS" ]; then source "$SECRETS"; fi
    cd "$REPO"
    read -r TIERS MODEL STARTED < "$JOB"
    if [ -n "$(marker_any "$TIERS")" ]; then   # 다른 존의 VM 이 이미 끝냄 → 할 일 없음
      echo "[gcp] 이미 끝난 작업($(marker_any "$TIERS")) → VM 을 끈다"
      [ "${QWER_KEEP_VM:-0}" = "1" ] || sudo shutdown -h now
      exit 0
    fi
    # 이 VM 에서는 이 작업만 돈다 → 회수(강제 정지) 때 남은 lock 을 지운다 (재부팅 뒤 PID 가 겹치면 자동 정리가 안 될 수 있음)
    rm -f "${ACL_LOCK_DIR:-$WORK/locks}"/*.lock
    mkdir -p "$(dirname "$LOG")"
    echo "[gcp] $(date '+%F %T') 작업 $TIERS $MODEL (처음 시작 $STARTED)" | tee -a "$LOG"
    rc=0
    # dev4.sh: 0 = 모든 단계 완료, 1 = 건너뛴 단계 있음(기록 $ACL_RUNREC, 상태 partial), 그 밖 = 실패
    export ACL_RUNREC="$REPO/results/acl/runs/$(hostname -s)__${TIERS//,/-}__${MODEL//,/-}.json"
    ACL_INSIDE_TMUX=1 ACL_NO_PROBE=1 bash runpod/dev4.sh "$TIERS" "$MODEL" --stay || rc=$?
    if [ "$rc" = "0" ]; then status=done
    elif [ "$rc" = "1" ] && grep -q '"status": "partial"' "$ACL_RUNREC" 2>/dev/null; then status=partial
    else status=failed; fi
    nskip="$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["skipped"]))' "$ACL_RUNREC" 2>/dev/null || echo null)"
    M="$(marker "$TIERS")"; mkdir -p "$(dirname "$M")"
    printf '{"vm": "%s", "tiers": "%s", "models": "%s", "status": "%s", "exit_code": %s, "skipped_steps": %s, "started": "%s", "finished": "%s", "commit": "%s"}\n' \
      "$(hostname -s)" "$TIERS" "$MODEL" "$status" "$rc" "$nskip" "$STARTED" "$(date '+%FT%T%z')" "$(git rev-parse --short HEAD)" > "$M"
    bash runpod/sync.sh "gcp $(hostname -s) $TIERS $status" || true
    echo "[gcp] $(date '+%F %T') 작업 끝: $status (exit $rc). 표시 파일 $M" | tee -a "$LOG"
    if [ "${QWER_KEEP_VM:-0}" != "1" ]; then
      echo "[gcp] 60초 뒤 VM 을 끈다 (취소: 이 창에서 Ctrl-C)" | tee -a "$LOG"
      sleep 60 && sudo shutdown -h now
    fi
    ;;
  status)
    if [ -s "$JOB" ]; then echo "[gcp] 작업: $(cat "$JOB")"; else echo "[gcp] 기록된 작업 없음"; fi
    ls "$REPO"/results/acl/gcp/ 2>/dev/null | sed 's/^/[gcp] 끝 표시: /' || true
    tmux has-session -t "$SESSION" 2>/dev/null && echo "[gcp] 세션 $SESSION 실행 중" || echo "[gcp] 세션 없음"
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
    df -h "$WORK" | tail -1 | awk '{print "[gcp] 디스크 여유 " $4 " / " $2}'
    [ -f "$LOG" ] && tail -n 15 "$LOG" || true
    ;;
  cancel)
    rm -f "$JOB"; echo "[gcp] 기록 삭제 (세션은 그대로: tmux kill-session -t $SESSION)"
    ;;
  *)
    echo "사용법: bash gcp/job.sh start <등급> [모델] | resume | status | cancel"; exit 1
    ;;
esac
