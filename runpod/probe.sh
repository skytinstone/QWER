#!/usr/bin/env bash
# 사후 분석 (docs/decision_log.md 2026-12-20): 텍스트 특징(T, CPU) → 예측 측정(M, GPU)을 tmux 세션 probe 에서 돈다.
# Deviation 5 (2026-12-28): 첫 정답 후보 위치(textfeat2, CPU)와 메커니즘 측정 v2(probe2, GPU)를 이어서 돈다.
#   bash runpod/probe.sh            # 끝나면 결과 push 후 그대로 둔다
#   bash runpod/probe.sh --stop     # 끝나면 결과 push 후 이 Pod 를 정지 (runpodctl)
#   tmux attach -t probe            # 진행 보기, 로그 $ACL_WORK/logs/probe.log
# 지운 양자화 모델은 같은 창으로 다시 만들어 재고 지운다(--cleanup). 끊기면 같은 명령을 다시: 잰 설정은 건너뛴다.
# 다른 Pod 가 아직 평가 중인 설정(MATH-500 samp 미완료)은 대상이 아니다. 나중에 다시 돌리면 그때 잰다.
set -euo pipefail
STOP="${1:-}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SESSION=probe
if [ "${ACL_INSIDE_TMUX:-0}" != "1" ]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then echo "이미 실행 중: tmux attach -t $SESSION"; exit 1; fi
  tmux new-session -d -s "$SESSION" "ACL_INSIDE_TMUX=1 bash '$REPO/runpod/probe.sh' '$STOP'; echo '[probe] 끝. 엔터로 닫기'; read"
  echo "시작: tmux attach -t $SESSION  (로그 ${ACL_WORK:-/workspace}/logs/probe.log)"
  exit 0
fi

cd "$REPO"
source runpod/env.sh
exec > >(tee -a "$ACL_WORK/logs/probe.log") 2>&1
git pull -q --rebase --autostash origin "$ACL_BRANCH" || true
echo "[probe] $(date '+%F %T') 시작 commit=$(git rev-parse --short HEAD)"

python scripts/run_acl.py textfeat
python scripts/run_acl.py textfeat2 || echo "[probe] textfeat2 실패 (계속)"   # Deviation 5: 첫 정답 후보 위치
bash runpod/sync.sh "textstats" || true

mapfile -t TARGETS < <(python scripts/run_acl.py probe-list)
echo "[probe] 대상 ${#TARGETS[@]}개: ${TARGETS[*]:-없음}"
fail=0
for P in "${TARGETS[@]}"; do
  echo "[probe] $(date '+%F %T') ▶ $P"
  if python scripts/run_acl.py probe "$P" --cleanup; then
    bash runpod/sync.sh "probe $P" || true
  else
    echo "[probe] 실패: $P (다음 설정으로 계속)"; fail=$((fail + 1))
  fi
done
echo "[probe] $(date '+%F %T') 완료: 실패 $fail"
bash runpod/sync.sh "probe 완료" || true

# Deviation 5 (2026-12-28): 메커니즘 측정 v2 (사전 고정 순서 probe.MECH_PREFIXES; 다른 Pod 와 lock 으로 나눠 잰다)
mapfile -t TARGETS2 < <(python scripts/run_acl.py probe2-list)
echo "[probe2] 대상 ${#TARGETS2[@]}개: ${TARGETS2[*]:-없음}"
for P in "${TARGETS2[@]}"; do
  echo "[probe2] $(date '+%F %T') ▶ $P"
  if python scripts/run_acl.py probe2 "$P" --cleanup; then
    bash runpod/sync.sh "probe2 $P" || true
  else
    echo "[probe2] 실패: $P (다음 설정으로 계속)"; fail=$((fail + 1))
  fi
done
echo "[probe2] $(date '+%F %T') 완료: 누적 실패 $fail"
bash runpod/sync.sh "probe2 완료" || true

if [ "$STOP" = "--stop" ]; then
  if command -v runpodctl >/dev/null 2>&1 && [ -n "${RUNPOD_POD_ID:-}" ]; then
    echo "[probe] runpodctl stop pod $RUNPOD_POD_ID"; runpodctl stop pod "$RUNPOD_POD_ID"
  else
    echo "[probe] runpodctl 또는 RUNPOD_POD_ID 없음 → RunPod 화면에서 직접 Stop"
  fi
fi
