#!/usr/bin/env bash
# results/acl/ 와 docs/ 만 커밋하고 push (보고서·표·그림은 두 Pod 가 같은 파일을 쓰므로 커밋하지 않는다). 실패해도 실험은 멈추지 않는다(경고만, 종료 코드 0).
#   bash runpod/sync.sh <label>     → 커밋 메시지 "results: <label> done"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 0
LABEL="${1:-update}"
BRANCH="${ACL_BRANCH:-acl2027}"
export GIT_TERMINAL_PROMPT=0
git add -- results/acl/ docs/ 2>/dev/null
if ! git diff --cached --quiet; then
  git commit -q -m "results: ${LABEL} done" || echo "[sync] 경고: 커밋 실패"
fi
for i in 1 2 3; do
  if timeout 120 git push -q origin "HEAD:${BRANCH}"; then
    echo "[sync] push 완료 (${LABEL})"
    exit 0
  fi
  echo "[sync] push 실패 ${i}/3 → pull --rebase 후 재시도"
  timeout 120 git pull -q --rebase --autostash origin "${BRANCH}" || git rebase --abort 2>/dev/null
  sleep $((i * 10))
done
echo "[sync] 경고: push 3회 실패 (${LABEL}). 실험은 계속한다. 나중에 bash runpod/sync.sh 로 다시 올린다."
exit 0
