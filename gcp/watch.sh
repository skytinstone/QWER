#!/usr/bin/env bash
# Mac 에서: GCP Spot VM 으로 작업이 끝날 때까지 "될 때까지" 돌린다.
#   1) VM 이 정지돼 있으면(Spot 회수) 다시 켠다 (재고가 없어 실패하면 다음 확인 때 다시)
#   2) 처음 켜졌을 때 한 번: 비밀값 전달(Mac 의 ~/.config/qwer/secrets.env → VM, 표준 입력으로), 레포 받기, 작업 등록(gcp/job.sh start)
#   3) 그 뒤 부팅마다 VM 의 gcp/startup.sh 가 설정(끝나지 않았으면) → 작업을 이어서 돌린다
#   4) 작업 끝 표시 results/acl/gcp/<VM>__<등급>.json 이 원격 acl2027 에 생기면 멈춘다
#   bash gcp/save_secrets.sh                                   # 먼저 한 번 (Mac 에 토큰 저장, 권한 600)
#   caffeinate -i bash gcp/watch.sh qwer-a100 P8,P11 q4b,r1q7   # Mac 이 잠들면 감시도 멈추므로 caffeinate 로
# 환경변수: GCP_ZONE(기본: gcloud 설정 compute/zone), WATCH_POLL(확인 간격 초, 기본 90)
set -uo pipefail
NAME="${1:?VM 이름 (예: qwer-a100)}"
TIERS="${2:?등급 (예: P8,P11)}"
MODELS="${3:-q4b,r1q7}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ZONE="${GCP_ZONE:-$(gcloud config get-value compute/zone 2>/dev/null)}"
[ -n "$ZONE" ] || { echo "존이 없음: GCP_ZONE=us-central1-a 처럼 지정"; exit 1; }
MARK="results/acl/gcp/${NAME}__${TIERS//,/-}.json"
POLL="${WATCH_POLL:-90}"
SECRETS="$HOME/.config/qwer/secrets.env"
FLAG="$HOME/.cache/qwer/${NAME}__${TIERS//,/-}.bootstrapped"
mkdir -p "$(dirname "$FLAG")"
ts() { date '+%F %T'; }
echo "[watch] $(ts) $NAME ($ZONE) 감시 시작: $TIERS $MODELS, 끝 표시 $MARK, 간격 ${POLL}초"

bootstrap() {   # VM 이 켜져 있을 때 한 번
  gcloud compute ssh "$NAME" --zone "$ZONE" --quiet \
    --command 'umask 077; mkdir -p ~/.config/qwer; chmod 700 ~/.config/qwer; cat > ~/.config/qwer/secrets.env' \
    < "$SECRETS" >/dev/null 2>&1 || return 1
  gcloud compute ssh "$NAME" --zone "$ZONE" --quiet --command \
    "test -d QWER || git clone -q -b acl2027 https://github.com/skytinstone/QWER.git; cd QWER && git pull -q --rebase --autostash origin acl2027 && bash gcp/job.sh start $TIERS $MODELS" \
    2>&1 | tail -n 3
  return "${PIPESTATUS[0]}"
}

while true; do
  git -C "$REPO" fetch -q origin acl2027 2>/dev/null || echo "[watch] $(ts) git fetch 실패 (다음에 다시)"
  if git -C "$REPO" cat-file -e "origin/acl2027:$MARK" 2>/dev/null; then
    echo "[watch] $(ts) 작업 끝: $(git -C "$REPO" show "origin/acl2027:$MARK")"
    exit 0
  fi
  if [ ! -s "$SECRETS" ]; then
    echo "[watch] $(ts) 비밀값 파일 없음($SECRETS) → bash gcp/save_secrets.sh 를 먼저. VM 은 켜지 않고 기다림"
    sleep "$POLL"; continue
  fi
  st="$(gcloud compute instances describe "$NAME" --zone "$ZONE" --format='value(status)' 2>/dev/null)"
  case "$st" in
    TERMINATED|STOPPED)
      echo "[watch] $(ts) VM 정지됨 → 다시 켬"
      gcloud compute instances start "$NAME" --zone "$ZONE" --async >/dev/null 2>&1 \
        || echo "[watch] $(ts) 켜기 실패 (재고 부족일 수 있음) → ${POLL}초 뒤 다시"
      ;;
    RUNNING)
      if [ ! -f "$FLAG" ]; then
        echo "[watch] $(ts) 첫 접속: 비밀값 전달·레포·작업 등록"
        if bootstrap; then touch "$FLAG"; echo "[watch] $(ts) 작업 등록 완료 (이후 부팅마다 VM 이 스스로 이어서 돈다)"
        else echo "[watch] $(ts) 첫 접속 실패 (부팅 중이거나 회수됨) → 다시 시도"; fi
      else
        echo "[watch] $(ts) RUNNING"
      fi
      ;;
    "") echo "[watch] $(ts) 상태 확인 실패 (gcloud 로그인·네트워크 확인)" ;;
    *)  echo "[watch] $(ts) $st" ;;
  esac
  sleep "$POLL"
done
