#!/usr/bin/env bash
# Deviation 7 (2026-12-29, docs/preregistration_acl.md 12절): 결정성 점검 → 보류 궤적·H_s → 주 22개 R → push.
#   bash runpod/dev7.sh                 # tmux 세션 dev7, 로그 $ACL_WORK/logs/acl_dev7.log. 끝나도 Pod 를 그대로 둔다
#   bash runpod/dev7.sh --stop          # 끝나면 이 Pod 를 정지 (runpodctl)
#   ACL_DEV7_EXTRA=1 bash runpod/dev7.sh   # 기술용 W4·AWQ·cl 도 (판정에는 쓰지 않음, 없으면 다시 양자화)
#   bash runpod/dev7.sh check           # 실행 전 점검만 (보류 문제 파일, P8 모델, H_s, 이미 잰 설정)
# 끊기면 같은 명령을 다시: 이미 만든 결과(결정성 점검, H_s, 설정별 R)는 건너뛴다.
# P8 의 E1 draw 1 모델은 볼륨에 있을 때만 잰다(여기서 다시 만들지 않는다). 다시 만든 모델은 잰 뒤 지운다.
set -euo pipefail
ARG="${1:-}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SESSION=dev7

preflight() {
  cd "$REPO"
  source runpod/env.sh
  echo "[check] commit $(git rev-parse --short HEAD) · GPU $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
  if git ls-files --error-unmatch configs/subsets/openr1_heldout_128.json >/dev/null 2>&1; then
    echo "[check] 보류 문제 파일: git 에 있음"
  else
    echo "[check] 중단: configs/subsets/openr1_heldout_128.json 이 git 에 없음 (GPU 실행 전에 커밋해야 함)"; return 1
  fi
  python - <<'PY'
from calibinfl.acl import hessres as H, quantize
from calibinfl.acl.cells import parse
for p in H.MAIN_PREFIXES:
    have = quantize.is_done(parse(f"{p}__samp__math500"))
    done = H.out_path(p).exists()
    tag = "R 있음" if done else ("모델 있음" if have else ("P8 모델 없음 → 건너뜀" if p in H.P8_PREFIXES else "모델 없음 → 다시 만듦"))
    print(f"[check] {p}: {tag}")
print(f"[check] H_s: {'있음' if H.hs_meta_path().exists() else '없음 → 만듦'}")
PY
  echo "[check] 디스크: H_s 약 18 GB + 다시 만드는 모델 한 개 약 8 GB (df 는 볼륨 한도를 보여 주지 않음 → RunPod 화면 확인)"
}

if [ "$ARG" = "check" ]; then preflight; exit 0; fi

if [ "${ACL_INSIDE_TMUX:-0}" != "1" ]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then echo "이미 실행 중: tmux attach -t $SESSION"; exit 1; fi
  tmux new-session -d -s "$SESSION" "ACL_INSIDE_TMUX=1 bash '$REPO/runpod/dev7.sh' '$ARG'; echo '[dev7] 끝. 엔터로 닫기'; read"
  echo "시작: tmux attach -t $SESSION  (로그 ${ACL_WORK:-/workspace}/logs/acl_dev7.log)"
  exit 0
fi

cd "$REPO"
source runpod/env.sh
exec > >(tee -a "$ACL_WORK/logs/acl_dev7.log") 2>&1
git pull -q --rebase --autostash origin "$ACL_BRANCH" || true
echo "[dev7] $(date '+%F %T') 시작 commit=$(git rev-parse --short HEAD)"
preflight
fail=0
step() {   # 3번까지 시도, 실패해도 다음 단계로 (결과는 sync 로 push). 종료 코드 3 = 일부 설정 결과 없음(다시 시도 안 함)
  local label="$1"; shift
  local rc
  for attempt in 1 2 3; do
    echo "[dev7] $(date '+%F %T') ▶ $label (시도 $attempt)"
    rc=0; python scripts/run_acl.py "$@" || rc=$?
    if [ "$rc" = 0 ]; then bash runpod/sync.sh "dev7 $label" || true; return 0; fi
    if [ "$rc" = 3 ]; then
      bash runpod/sync.sh "dev7 $label (일부)" || true
      echo "[dev7] 일부 설정의 결과 없음: $label (P8 모델이 없으면 정상, 위 로그 확인)"; fail=$((fail + 1)); return 0
    fi
    sleep 30
  done
  echo "[dev7] 실패: $label"; fail=$((fail + 1)); return 0
}
step "detcheck self_s2" rres-detcheck q4b__w3__self_s2
step "H_s" rres-hs
step "R main" rres --main --cleanup
if [ "${ACL_DEV7_EXTRA:-0}" = "1" ]; then step "R extra" rres --extra --cleanup; fi
bash runpod/sync.sh "dev7 끝" || true
echo "[dev7] $(date '+%F %T') 끝: 실패 단계 $fail"

if [ "$ARG" = "--stop" ]; then
  if command -v runpodctl >/dev/null 2>&1 && [ -n "${RUNPOD_POD_ID:-}" ]; then
    echo "[dev7] runpodctl stop pod $RUNPOD_POD_ID"; runpodctl stop pod "$RUNPOD_POD_ID"
  else
    echo "[dev7] runpodctl 또는 RUNPOD_POD_ID 없음 → RunPod 화면에서 직접 Stop"
  fi
fi
if [ "$fail" -gt 0 ]; then exit 1; fi
