#!/usr/bin/env bash
# Mac 에서: Spot 회수로 VM 이 정지되면 다시 켠다(켜지면 gcp/startup.sh 가 작업을 이어서 시작).
# 작업 끝 표시 results/acl/gcp/<VM>__<등급>.json 이 원격 acl2027 에 생기면 멈춘다.
#   caffeinate -i bash gcp/watch.sh qwer-a100 P8,P11     # Mac 이 잠들면 감시도 멈추므로 caffeinate 로 감싼다
# 환경변수: GCP_ZONE(기본: gcloud 설정 compute/zone), WATCH_POLL(확인 간격 초, 기본 300)
set -uo pipefail
NAME="${1:?VM 이름 (예: qwer-a100)}"
TIERS="${2:?등급 (예: P8,P11)}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ZONE="${GCP_ZONE:-$(gcloud config get-value compute/zone 2>/dev/null)}"
[ -n "$ZONE" ] || { echo "존이 없음: GCP_ZONE=us-central1-a 처럼 지정"; exit 1; }
MARK="results/acl/gcp/${NAME}__${TIERS//,/-}.json"
POLL="${WATCH_POLL:-300}"
echo "[watch] $(date '+%F %T') $NAME ($ZONE) 감시 시작, 끝 표시 $MARK, 간격 ${POLL}초"

while true; do
  git -C "$REPO" fetch -q origin acl2027 2>/dev/null || echo "[watch] git fetch 실패 (다음에 다시)"
  if git -C "$REPO" cat-file -e "origin/acl2027:$MARK" 2>/dev/null; then
    echo "[watch] $(date '+%F %T') 작업 끝: $(git -C "$REPO" show "origin/acl2027:$MARK")"
    exit 0
  fi
  st="$(gcloud compute instances describe "$NAME" --zone "$ZONE" --format='value(status)' 2>/dev/null)"
  case "$st" in
    TERMINATED|STOPPED)
      echo "[watch] $(date '+%F %T') VM 정지됨(Spot 회수로 보임) → 다시 켬"
      gcloud compute instances start "$NAME" --zone "$ZONE" --async \
        || echo "[watch] 켜기 실패 (재고 부족일 수 있음) → ${POLL}초 뒤 다시"
      ;;
    "") echo "[watch] $(date '+%F %T') 상태 확인 실패 (gcloud 로그인·네트워크 확인)" ;;
    *)  echo "[watch] $(date '+%F %T') $st" ;;
  esac
  sleep "$POLL"
done
