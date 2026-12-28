#!/usr/bin/env bash
# Mac 에서 한 번: GCP VM 에 넘길 토큰을 Mac 의 ~/.config/qwer/secrets.env (권한 600, 레포 밖)에 저장한다. 입력은 화면에 보이지 않는다.
# gcp/watch.sh 가 VM 이 처음 켜질 때 이 파일을 표준 입력으로 VM 의 같은 경로에 옮긴다.
#   bash gcp/save_secrets.sh
set -euo pipefail
DIR="$HOME/.config/qwer"
mkdir -p "$DIR" && chmod 700 "$DIR"
read -r -s -p "GH_TOKEN (skytinstone/QWER contents 쓰기 권한; RunPod 과 같은 토큰): " GH; echo
read -r -s -p "HF_TOKEN (읽기; 없으면 엔터): " HF; echo
[ -n "$GH" ] || { echo "GH_TOKEN 이 비었음 → 결과를 push 할 수 없어 저장하지 않음"; exit 1; }
(umask 077; printf 'export GH_TOKEN=%q\nexport HF_TOKEN=%q\n' "$GH" "$HF" > "$DIR/secrets.env")
unset GH HF
echo "저장: $DIR/secrets.env (권한 $(stat -f '%Lp' "$DIR/secrets.env" 2>/dev/null || stat -c '%a' "$DIR/secrets.env"))"
