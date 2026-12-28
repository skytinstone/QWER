#!/usr/bin/env bash
# Mac 에서: GCP Spot VM 으로 작업이 끝날 때까지 "될 때까지" 돌린다. 여러 존의 VM 을 번갈아 쓴다(재고가 있는 쪽).
#   1) 켜진 VM 이 없으면 목록 순서대로 켜 본다(없는 VM 은 gcp/create_vm.sh 로 만든다). 재고가 없으면 다음 VM, 다음 확인 때 다시
#   2) VM 이 처음 켜졌을 때 한 번: 비밀값 전달(Mac 의 ~/.config/qwer/secrets.env → VM, 표준 입력), 레포 받기, 작업 등록(gcp/job.sh start)
#   3) 그 뒤 부팅마다 VM 의 gcp/startup.sh 가 git pull → 설정(안 끝났으면) → 작업을 이어서 (끝난 셀은 git 에 있어 건너뜀)
#   4) 어느 VM 이든 끝 표시 results/acl/gcp/<VM>__<등급>.json 을 원격 acl2027 에 올리면 멈춘다
# 전체 GPU 할당량(GPUs all regions)이 1 이라 VM 은 한 번에 하나만 켜진다 → 같은 셀이 두 곳에서 돌지 않는다.
# 할당량이 2 이상이 되면 이 스크립트도 켜진 VM 이 하나라도 있으면 다른 VM 을 켜지 않는다.
#   bash gcp/save_secrets.sh                                                          # 먼저 한 번
#   caffeinate -i bash gcp/watch.sh qwer-a100:us-central1-a,qwer-a100c:us-central1-c P8,P11 q4b,r1q7
# 환경변수: WATCH_POLL(확인 간격 초, 기본 90)
set -uo pipefail
VMS="${1:?VM 목록 (예: qwer-a100:us-central1-a,qwer-a100c:us-central1-c)}"
TIERS="${2:?등급 (예: P8,P11)}"
MODELS="${3:-q4b,r1q7}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
POLL="${WATCH_POLL:-90}"
SECRETS="$HOME/.config/qwer/secrets.env"
TAG="${TIERS//,/-}"
DEFZONE="$(gcloud config get-value compute/zone 2>/dev/null)"
mkdir -p "$HOME/.cache/qwer"
ts() { date '+%F %T'; }
IFS=',' read -r -a LIST <<< "$VMS"
name() { echo "${1%%:*}"; }
zone() { case "$1" in *:*) echo "${1#*:}" ;; *) echo "$DEFZONE" ;; esac; }
flag() { echo "$HOME/.cache/qwer/$(name "$1")__${TAG}.bootstrapped"; }
echo "[watch] $(ts) 감시 시작: VM ${LIST[*]} · $TIERS $MODELS · 간격 ${POLL}초"

status() {   # RUNNING | TERMINATED | ... | NONE(없음) | ""(확인 실패)
  local out
  out="$(gcloud compute instances list --filter="name=$(name "$1") AND zone:$(zone "$1")" --format='value(status)' 2>/dev/null)" || { echo ""; return; }
  echo "${out:-NONE}"
}

bootstrap() {   # $1 = name:zone, VM 이 켜져 있을 때 한 번
  local n z; n="$(name "$1")"; z="$(zone "$1")"
  gcloud compute ssh "$n" --zone "$z" --quiet \
    --command 'umask 077; mkdir -p ~/.config/qwer; chmod 700 ~/.config/qwer; cat > ~/.config/qwer/secrets.env' \
    < "$SECRETS" >/dev/null 2>&1 || return 1
  gcloud compute ssh "$n" --zone "$z" --quiet --command \
    "test -d QWER || git clone -q -b acl2027 https://github.com/skytinstone/QWER.git; cd QWER && git pull -q --rebase --autostash origin acl2027 && bash gcp/job.sh start $TIERS $MODELS" \
    2>&1 | tail -n 3
  return "${PIPESTATUS[0]}"
}

while true; do
  git -C "$REPO" fetch -q origin acl2027 2>/dev/null || echo "[watch] $(ts) git fetch 실패 (다음에 다시)"
  done_mark="$(git -C "$REPO" ls-tree --name-only origin/acl2027 results/acl/gcp/ 2>/dev/null | grep "__${TAG}.json$" | head -1)"
  if [ -n "$done_mark" ]; then
    echo "[watch] $(ts) 작업 끝: $(git -C "$REPO" show "origin/acl2027:$done_mark")"
    exit 0
  fi
  if [ ! -s "$SECRETS" ]; then
    echo "[watch] $(ts) 비밀값 파일 없음($SECRETS) → bash gcp/save_secrets.sh 를 먼저. VM 은 켜지 않고 기다림"
    sleep "$POLL"; continue
  fi
  running=""; line=""
  for vm in "${LIST[@]}"; do
    st="$(status "$vm")"; line="$line $(name "$vm")=${st:-?}"
    [ "$st" = "RUNNING" ] && running="$vm"
  done
  if [ -n "$running" ]; then
    if [ ! -f "$(flag "$running")" ]; then
      echo "[watch] $(ts)$line → $(name "$running") 첫 접속: 비밀값 전달·레포·작업 등록"
      if bootstrap "$running"; then touch "$(flag "$running")"; echo "[watch] $(ts) $(name "$running") 작업 등록 완료 (이후 부팅마다 스스로 이어서 돈다)"
      else echo "[watch] $(ts) $(name "$running") 첫 접속 실패 (부팅 중이거나 회수됨) → 다시 시도"; fi
    else
      echo "[watch] $(ts)$line"
    fi
  else
    echo "[watch] $(ts)$line → 켜진 VM 없음, 차례로 켜 본다"
    for vm in "${LIST[@]}"; do
      n="$(name "$vm")"; z="$(zone "$vm")"; st="$(status "$vm")"
      case "$st" in
        TERMINATED|STOPPED)
          if gcloud compute instances start "$n" --zone "$z" >/dev/null 2>&1; then echo "[watch] $(ts) $n 켜짐 ($z)"; break
          else echo "[watch] $(ts) $n 켜기 실패 ($z, 재고 부족 등)"; fi ;;
        NONE)
          if GCP_ZONES="$z" bash "$REPO/gcp/create_vm.sh" "$n" >/dev/null 2>&1; then echo "[watch] $(ts) $n 새로 만들어 켜짐 ($z)"; break
          else echo "[watch] $(ts) $n 만들기 실패 ($z, 재고 부족 등)"; fi ;;
        "") echo "[watch] $(ts) $n 상태 확인 실패 (gcloud 로그인·네트워크)" ;;
        *)  echo "[watch] $(ts) $n 상태 $st → 기다림"; break ;;   # STAGING·STOPPING 등 전환 중
      esac
    done
  fi
  sleep "$POLL"
done
