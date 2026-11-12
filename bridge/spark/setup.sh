#!/usr/bin/env bash
# Idempotent DGX Spark setup for the distributed xArm sim. Run from the repo: bridge/spark/setup.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
cfg() { python3 -c "import json,sys;d=json.load(open('bridge/config.json'));print(eval('d'+sys.argv[1]))" "$1"; }
INBOX=$(cfg "['spark']['inbox']"); DATA=$(cfg "['spark']['datasets']"); CK=$(cfg "['spark']['checkpoint_dir']")
umask 077; mkdir -p ~/.ssh; touch ~/.ssh/authorized_keys; chmod 600 ~/.ssh/authorized_keys
for k in bridge/keys/*.pub; do grep -qF "$(awk '{print $2}' "$k")" ~/.ssh/authorized_keys || cat "$k" >> ~/.ssh/authorized_keys; done
echo "[setup] authorized laptop keys: $(ls bridge/keys/*.pub | xargs -n1 basename | tr '\n' ' ')"
umask 022; mkdir -p "$INBOX" "$DATA/raw" "$DATA/quarantine" "$(dirname "$CK")" bridge/local/logs
[[ -f libalignment.so && libalignment.so -nt alignment.cpp ]] || g++ -O3 -ffp-contract=off -shared -fPIC alignment.cpp -o libalignment.so
python3 tests/test_alignment.py
command -v tailscale >/dev/null && echo "[setup] tailscale $(tailscale ip -4)"
if pgrep -f "gdown --folder" >/dev/null; then echo "[setup] checkpoint download already running ($(du -sh "$CK" 2>/dev/null | cut -f1))"
elif [[ ! -f "$CK/.complete" ]]; then
  [[ -x ~/.local/bin/gdown ]] || uv tool install gdown
  echo "[setup] Cloak-VLA checkpoint missing: downloading in background to $CK (about 45 GB; log bridge/local/logs/gdown.log)"
  (setsid nohup ~/.local/bin/gdown --folder "$(cfg "['spark']['checkpoint_folder_url']")" -O "$CK" --continue > bridge/local/logs/gdown.log 2>&1 < /dev/null &)
fi
echo "[setup] spark ready"
