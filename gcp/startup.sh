#!/bin/bash
# VM 이 켜질 때마다 root 로 실행된다(메타데이터 startup-script, gcp/create_vm.sh 가 등록).
# 기록된 작업(gcp/job.sh start)이 끝나지 않았으면 이어서 시작한다 → Spot 회수 뒤 VM 을 다시 켜기만 하면 된다.
# 로그: /var/log/qwer-startup.log
U="$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/attributes/qwer-user || true)"
[ -n "$U" ] || exit 0
H="$(getent passwd "$U" | cut -d: -f6)"
[ -n "$H" ] && [ -f "$H/QWER/gcp/job.sh" ] || exit 0   # 첫 부팅(아직 설정 전)에는 할 일 없음
echo "[startup] $(date '+%F %T') $U 의 작업 확인" >> /var/log/qwer-startup.log
sudo -u "$U" -H bash "$H/QWER/gcp/job.sh" resume >> /var/log/qwer-startup.log 2>&1 || true
