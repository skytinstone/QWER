#!/usr/bin/env bash
# Mac 에서: A100 80GB Spot VM 한 대를 만든다 (a2-ultragpu-1g = A100 80GB 1장 · 12 vCPU · 170 GB · 로컬 SSD 375 GB 자동).
#   bash gcp/create_vm.sh [이름=qwer-a100]
# 존은 us-central1-a → us-central1-c 순서로 시도한다(재고가 없으면 다음 존). Spot 회수 시 VM 은 정지(STOP)되고 디스크는 남는다.
# 부팅할 때마다 gcp/startup.sh 가 돌아 진행 중이던 작업(gcp/job.sh)을 이어서 시작한다.
# 환경변수: GCP_PROJECT(기본: gcloud 설정), GCP_ZONES, GCP_DISK_GB(300), GCP_IMAGE_FAMILY(기본: Deep Learning VM CUDA 12 최신), VM_USER(기본: Mac 사용자 이름)
set -euo pipefail
NAME="${1:-qwer-a100}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
[ -n "$PROJECT" ] || { echo "프로젝트가 정해지지 않음: gcloud config set project <프로젝트 ID>"; exit 1; }
ZONES="${GCP_ZONES:-us-central1-a us-central1-c}"
DISK_GB="${GCP_DISK_GB:-300}"
VM_USER="${VM_USER:-$(whoami)}"

# Deep Learning VM 이미지: NVIDIA 드라이버를 첫 부팅 때 설치한다(install-nvidia-driver=True). Ubuntu 22.04 + CUDA 12 계열 중 가장 최신 family.
# vLLM·torch 는 pip 휠에 CUDA 런타임이 들어 있으므로 이미지에서는 드라이버만 쓴다.
FAMILY="${GCP_IMAGE_FAMILY:-}"
if [ -z "$FAMILY" ]; then
  FAMILY="$(gcloud compute images list --project deeplearning-platform-release --no-standard-images \
    --filter="family~^common-cu12 AND family~ubuntu-2204" --format='value(family)' | sort -u | tail -1)"
fi
[ -n "$FAMILY" ] || { echo "Deep Learning VM 이미지 family 를 찾지 못함 → GCP_IMAGE_FAMILY 로 직접 지정"; exit 1; }
echo "[create] 프로젝트 $PROJECT · VM $NAME · 이미지 family $FAMILY · 디스크 ${DISK_GB} GB · 사용자 $VM_USER"

for Z in $ZONES; do
  echo "[create] $Z 시도"
  if gcloud compute instances create "$NAME" --project="$PROJECT" --zone="$Z" \
      --machine-type=a2-ultragpu-1g \
      --provisioning-model=SPOT --instance-termination-action=STOP --maintenance-policy=TERMINATE \
      --image-family="$FAMILY" --image-project=deeplearning-platform-release \
      --boot-disk-size="${DISK_GB}GB" --boot-disk-type=pd-balanced \
      --metadata="install-nvidia-driver=True,qwer-user=$VM_USER" \
      --metadata-from-file="startup-script=$REPO/gcp/startup.sh"; then
    gcloud config set compute/zone "$Z" >/dev/null 2>&1 || true
    echo "[create] 완료: $NAME ($Z). 기본 존을 $Z 로 설정함"
    echo "다음: gcloud compute ssh $NAME --zone $Z  →  git clone -b acl2027 https://github.com/skytinstone/QWER.git && bash QWER/gcp/setup_vm.sh"
    echo "      (또는 gcp/control.ipynb 의 '설정' 칸)"
    exit 0
  fi
  echo "[create] $Z 실패 (위 메시지: ZONE_RESOURCE_POOL_EXHAUSTED 면 재고 없음, QUOTA 면 할당량 부족)"
done
echo "[create] 모든 존에서 실패. 재고 부족이면 몇 분 뒤 다시, 할당량 문제면 콘솔의 할당량 화면 확인"
exit 1
