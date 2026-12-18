#!/usr/bin/env bash
# 처리량 파일럿: q4b BF16, AIME 10문제 × 1샘플 → docs/runpod_timing.md 에 GPU 이름과 함께 추가하고 push.
# A100 80GB 와 H100 80GB 에서 각각 한 번씩 돌린다.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
source runpod/env.sh
python scripts/run_acl.py pilot
bash runpod/sync.sh "pilot $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')"
tail -n 40 docs/runpod_timing.md
