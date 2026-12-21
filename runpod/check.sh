#!/usr/bin/env bash
# 읽기 전용 점검 (아무것도 바꾸지 않는다). 볼륨(/workspace)을 공유하므로 어느 Pod 에서 돌려도 같은 볼륨을 본다.
#   bash runpod/check.sh            # 결과를 화면에, $ACL_WORK/logs/check_<시각>.txt 에도 남긴다
# 돌고 있는 launch/chain 을 건드리지 않으려면 클론을 pull 하지 말고 이렇게 돌린다:
#   cd /workspace/calibinfl/REPO-q4b && git fetch -q origin acl2027 && git show origin/acl2027:runpod/check.sh | bash
set -uo pipefail
REPO="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$REPO"
source runpod/env.sh >/dev/null 2>&1 || true
W="${ACL_WORK:-/workspace}"
OUT="$W/logs/check_$(date +%Y%m%d_%H%M).txt"
mkdir -p "$W/logs"
exec > >(tee "$OUT") 2>&1
echo "== 0. 위치: $REPO  commit=$(git rev-parse --short HEAD </dev/null)  Pod=${RUNPOD_POD_ID:-?}  $(date '+%F %T %Z')"

echo; echo "== 1. 돌고 있는 것"
tmux ls 2>/dev/null || echo "(tmux 세션 없음)"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "(GPU 없음)"
df -h "$W" / 2>/dev/null | sed 1d

echo; echo "== 2. 셀 진행률 (q4b, P4 시드 셀 포함)"
python scripts/run_acl.py status q4b </dev/null 2>/dev/null | head -60 || true
echo "-- 잡힌 lock"; ls -la "${ACL_LOCK_DIR:-$W/locks}" 2>/dev/null | sed 1,3d || true

echo; echo "== 3. 로그 꼬리 (launch / chain / then_probe / probe)"
for f in "$W"/logs/acl_*.log "$W"/logs/chain_*.log "$W"/logs/then_probe*.log "$W"/logs/probe.log; do
  [ -e "$f" ] || continue
  echo "-- $f"; tail -n 4 "$f"
done

echo; echo "== 4. probe 결과 (q4b 는 12개가 목표) 와 실패 줄"
ls results/acl/probe/ 2>/dev/null | sed 's/^/  /'
echo "  q4b: $(ls results/acl/probe/q4b__* 2>/dev/null | wc -l)개"
grep -h '실패' "$W"/logs/probe.log 2>/dev/null | tail -5 || true

echo; echo "== 5. Cholesky 대체가 기록된 양자화 모델 (원고 TODO)"
python - <<'PY'
import glob, json, os
root = os.path.join(os.environ.get("ACL_WORK", "/workspace"), "quant_records")
fs = sorted(glob.glob(os.path.join(root, "*")))
if not fs:
    print("  (quant_records 없음)")
for f in fs:
    try:
        cf = json.load(open(f)).get("cholesky_fallback")
    except Exception as e:  # noqa: BLE001
        cf = f"읽기 실패: {e}"
    if cf:
        print(f"  {os.path.basename(f)}: {cf}")
print(f"  (기록 {len(fs)}개 중 대체가 있는 것만 위에 표시)")
PY

echo; echo "== 6. greedy2 텍스트 일치 (원고 TODO, BF16 greedy 대 greedy2)"
python - <<'PY'
import sys
sys.path[:0] = [".", "analysis"]
try:
    import acl_dev1 as A
    r = A.greedy_agreement()  # 토크나이저는 HF 캐시에서
    print("  ", r if r else "(텍스트 없음)")
except Exception as e:  # noqa: BLE001
    print("  실패:", e)
PY

echo; echo "== 7. GPU 사용 시간 (원고 TODO): launch 로그의 ▶ 단계 사이 간격 합"
python - <<'PY'
import glob, os, re
from datetime import datetime
W = os.environ.get("ACL_WORK", "/workspace")
pat = re.compile(r"^\[(launch|probe)\] (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (▶|완료|중단)")
tot = 0.0
for f in sorted(glob.glob(os.path.join(W, "logs", "acl_*.log")) + glob.glob(os.path.join(W, "logs", "probe.log"))):
    ts = [datetime.strptime(m.group(2), "%Y-%m-%d %H:%M:%S") for l in open(f, errors="ignore") if (m := pat.match(l))]
    h = sum(min((b - a).total_seconds(), 6 * 3600) for a, b in zip(ts, ts[1:]) if b > a) / 3600
    tot += h
    print(f"  {os.path.basename(f)}: 단계 {len(ts)}개, {h:.1f} h")
print(f"  합계 약 {tot:.1f} GPU-h (단계 사이 6시간 넘는 간격은 6시간으로 자름; 셋업·대기 제외)")
PY

echo; echo "== 8. 본문 예시용 텍스트 (오늘 밤 probe 가 examples 를 만든다)"
for c in q4b/q4b__bf16__none__samp__math500 q4b/q4b__w3__wiki__samp__math500 \
         q4h/q4h__bf16__none__samp__math500 q4h/q4h__w3__wiki__samp__math500; do
  f="${ACL_TEXTS:-$W/texts}/$c.jsonl"
  if [ -e "$f" ]; then echo "  있음 $(wc -l < "$f")줄  $c"; else echo "  없음  $c"; fi
done

echo; echo "== 끝. 이 출력은 $OUT 에도 저장됨"
