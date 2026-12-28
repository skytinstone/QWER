#!/usr/bin/env bash
# Deviation 4·5 (2026-12-28, docs/preregistration_acl.md 9·10절): 등급들을 차례로 calibration → 양자화 → 평가,
# 끝나면 사후 측정(probe.sh: textfeat·textfeat2 → probe → probe2).
#   Pod A: bash runpod/dev4.sh P6,P9,P10,P8 q4b          # E1 + W4-wiki → AWQ → draw 1·2 greedy → E1 draw 1
#   Pod B: bash runpod/dev4.sh P7,P11,P8 q4b,r1q7        # GSM8K·GPQA 2×2 → R1-7B draw 1 → E1 draw 1 (lock 으로 나눠 돈다)
#   (Pod 세 대면) A: P6,P9,P8 q4b   B: P7,P8 q4b   C: P10,P11,P8 q4b,r1q7
#   (RunPod 2대 + GCP 1대) Pod A: P6,P9 q4b   Pod B: P7,P10 q4b   GCP: bash gcp/job.sh start P8,P11 q4b,r1q7
#     lock 이 볼륨을 넘어 공유되지 않으므로 P8 은 GCP 에만 준다. GCP 는 ACL_NO_PROBE=1 (사후 측정은 RunPod 에서)
#   (2026-12-28 오후, GCP 실행이 보정 창만 만들고 끝난 뒤) Pod B: P7,P10 → P8 → P12 q4b   Pod A: P6,P9 → P11 r1q7
# 3번 실패한 단계는 건너뛰고 다음 단계로 간다. 건너뛴 단계는 results/acl/runs/<host>__<등급>__<모델>.json 에 남기고
# (push 됨, 값 없음), 하나라도 건너뛰면 끝에서 exit 1 (상태 partial). 사후 측정(probe.sh)은 그 전에 그대로 돈다.
#   ... --stay                                           # 끝나도 Pod 를 정지하지 않는다
#   bash runpod/dev4.sh check                            # 실행 전 점검만 (HF_TOKEN, GPQA 접근, 디스크, 기존 양자화 모델, 단계 목록)
# 모델 인자가 q4b,r1q7 이면 등급마다 q4b 셀 다음 r1q7 셀 (P6–P10 은 q4b 만, P11 은 r1q7 만 있다).
# 화면: tmux attach -t dev4, 로그 $ACL_WORK/logs/acl_dev4.log. 끊기면 같은 명령을 다시: 끝난 부분은 건너뛴다.
# study2.sh 처럼 시작할 때 lock 을 지우지 않는다(두 Pod 가 같은 볼륨에서 함께 돈다).
set -euo pipefail
TIERS="${1:?등급 (예: P6,P8) 또는 check}"
MODEL="${2:-q4b}"
STAY="${3:-}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SESSION=dev4

preflight() {
  cd "$REPO"
  source runpod/env.sh
  echo "[check] commit $(git rev-parse --short HEAD) · GPU $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
  [ -n "${HF_TOKEN:-}" ] && echo "[check] HF_TOKEN 있음" || echo "[check] 경고: HF_TOKEN 없음 → GPQA(접근 승인 데이터셋) 셀이 실패한다"
  python - <<'PY' || echo "[check] 경고: GPQA 접근 확인 실패 (huggingface.co/datasets/Idavidrein/gpqa 에서 접근 승인 후 HF_TOKEN 확인)"
from huggingface_hub import auth_check
auth_check("Idavidrein/gpqa", repo_type="dataset")
print("[check] GPQA 접근 OK")
PY
  df -h "$ACL_WORK" | tail -1 | awk '{print "[check] 볼륨 여유 " $4 " / " $2 " (새 양자화 모델: 4B 약 8 GB × 최대 15 + 7B 약 15 GB × 2 ≈ 150 GB; P10 모델 4개는 끝나면 prune 으로 지움 → 최대 약 120 GB)"}'
  for p in q4b__w3__self q4b__w3__wiki q4b__w4__self; do
    if [ -f "$ACL_WORK/models/$p/QUANT_DONE" ]; then
      echo "[check] 기존 양자화 모델 $p: 있음 ($(date -r "$ACL_WORK/models/$p/QUANT_DONE" '+%F %T'))"
    else
      echo "[check] 기존 양자화 모델 $p: 없음 → 같은 창(git)으로 다시 만든다(결정 기록에 남길 것)"
    fi
  done
  du -sh "$ACL_WORK"/models/* 2>/dev/null | sort -h | tail -25 || true
  for t in P6 P7 P8 P9 P10 P11 P12 P15; do echo "[check] $t: $(python scripts/run_acl.py steps "$t" q4b,r1q7 | wc -l) 단계"; done
  python - <<'PY' || echo "[check] 경고: AWQ 클리핑 함수 점검 실패"
import torch
from qwer.quant import awq, rtn
W = torch.randn(64, 256); X = torch.randn(512, 256); H = X.T @ X / 512
Q, a = awq(W, H, X.abs().mean(0), 3, 128, clip=True)
print(f"[check] AWQ(클리핑) 동작 OK: a={a}, 상대 오차 {(((W-Q)@H)*(W-Q)).sum()/((W@H)*W).sum():.4f}")
PY
}

if [ "$TIERS" = "check" ]; then preflight; exit 0; fi

if [ "${ACL_INSIDE_TMUX:-0}" != "1" ]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then echo "이미 실행 중: tmux attach -t $SESSION"; exit 1; fi
  tmux new-session -d -s "$SESSION" "ACL_INSIDE_TMUX=1 bash '$REPO/runpod/dev4.sh' '$TIERS' '$MODEL' '$STAY'; echo '[dev4] 끝. 엔터로 닫기'; read"
  echo "시작: tmux attach -t $SESSION  (로그 ${ACL_WORK:-/workspace}/logs/acl_dev4.log)"
  exit 0
fi

cd "$REPO"
source runpod/env.sh
exec > >(tee -a "$ACL_WORK/logs/acl_dev4.log") 2>&1
git pull -q --rebase --autostash origin "$ACL_BRANCH" || true
echo "[launch] $(date '+%F %T') tiers=$TIERS model=$MODEL commit=$(git rev-parse --short HEAD) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
OWNER_NAME="SHiBA's MASTER"
if [ "$(git config user.email || true)" = "runpod@users.noreply.github.com" ]; then
  git config user.name "${GIT_USER_NAME:-$OWNER_NAME}"
  git config user.email "${GIT_USER_EMAIL:-110448207+skytinstone@users.noreply.github.com}"
fi
preflight
python scripts/run_acl.py vllm-info || true

IFS=',' read -r -a TLIST <<< "$TIERS"
SKIPPED=()
RUNREC="${ACL_RUNREC:-$REPO/results/acl/runs/$(hostname -s)__${TIERS//,/-}__${MODEL//,/-}.json}"
write_runrec() {   # 건너뛴 단계 기록 (결과 값 없음). 상태: complete | partial
  mkdir -p "$(dirname "$RUNREC")"
  python - "$RUNREC" "$TIERS" "$MODEL" "$(git rev-parse --short HEAD)" ${SKIPPED[@]+"${SKIPPED[@]}"} <<'PY'
import datetime, json, socket, sys
path, tiers, model, commit, *skipped = sys.argv[1:]
rec = {"host": socket.gethostname(), "tiers": tiers, "models": model, "commit": commit,
       "status": "partial" if skipped else "complete", "skipped": skipped,
       "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
with open(path, "w", encoding="utf-8") as f:
    json.dump(rec, f, ensure_ascii=False, indent=1)
PY
}
for TIER in "${TLIST[@]}"; do
  STEPS_TXT="$(python scripts/run_acl.py steps "$TIER" "$MODEL")" || { echo "[launch] 중단: steps $TIER $MODEL 실패"; exit 1; }
  mapfile -t STEPS <<< "$STEPS_TXT"
  echo "[launch] $TIER: ${#STEPS[@]} 단계"
  for STEP in "${STEPS[@]}"; do
    ok=0
    for attempt in 1 2 3; do
      echo "[launch] $(date '+%F %T') ▶ $STEP (시도 $attempt)"
      # shellcheck disable=SC2086
      if python scripts/run_acl.py $STEP; then ok=1; break; fi
      echo "[launch] 실패: $STEP → 30초 후 재시도 (다른 Pod 가 lock 을 잡고 있으면 그 Pod 가 끝낼 때까지 실패)"
      sleep 30
    done
    if [ "$ok" != "1" ]; then
      echo "[launch] 건너뜀: $STEP 가 3번 실패 (다음 단계로 계속)"
      SKIPPED+=("$TIER $STEP")
      continue
    fi
    case "$STEP" in calib*|eval*) bash runpod/sync.sh "${STEP}" || true ;; esac
  done
  if [ "$TIER" = "P10" ]; then python scripts/run_acl.py prune P10 || true; fi   # draw 1·2 모델은 greedy 셀 뒤 다시 쓰지 않음
  bash runpod/sync.sh "tier $TIER (${MODEL})" || true
  echo "[launch] $(date '+%F %T') 완료: $TIER $MODEL"
done

write_runrec
if [ "${#SKIPPED[@]}" -gt 0 ]; then
  echo "[launch] $(date '+%F %T') 건너뛴 단계 ${#SKIPPED[@]}개 (상태 partial, 기록 $RUNREC):"
  printf '[launch]   %s\n' "${SKIPPED[@]}"
else
  echo "[launch] $(date '+%F %T') 건너뛴 단계 없음 (기록 $RUNREC)"
fi
bash runpod/sync.sh "run record $TIERS ($MODEL)" || true
if [ "${ACL_NO_PROBE:-0}" = "1" ]; then
  # GCP VM(gcp/job.sh): 사후 측정은 RunPod 볼륨(기준 궤적이 있는 곳)에서 한다. 여기서는 push 만 하고 끝낸다.
  bash runpod/sync.sh "dev4 $TIERS ($MODEL)" || true
  echo "[launch] $(date '+%F %T') 사후 측정 건너뜀 (ACL_NO_PROBE=1)"
elif [ "$STAY" = "--stay" ]; then
  ACL_INSIDE_TMUX=1 bash runpod/probe.sh
else
  ACL_INSIDE_TMUX=1 bash runpod/probe.sh --stop
fi

# 사후 측정이 Pod 를 정지(--stop)하면 여기까지 오지 않는다. 기록은 위에서 이미 push 했다.
if [ "${#SKIPPED[@]}" -gt 0 ]; then exit 1; fi
