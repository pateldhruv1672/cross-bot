#!/usr/bin/env bash
# Serve Cloak-VLA (pi0.5 DROID IK checkpoint) for the xArm-7 on the Tailscale-reachable policy port.
# Usage: bridge/spark/serve_policy.sh [--foreground]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cfg() { python3 -c "import json,sys;d=json.load(open('$REPO/bridge/config.json'));print(eval('d'+sys.argv[1]))" "$1"; }
CLOAK=$(cfg "['spark']['cloak_repo']"); PORT=$(cfg "['spark']['policy_port']"); CK_ROOT=$(cfg "['spark']['checkpoint_dir']")
CK=$(dirname "$(find "$CK_ROOT" -maxdepth 4 -type d -name params | sort | tail -1)")
[[ -d "$CK/params" && -d "$CK/assets" ]] || { echo "checkpoint with params/ and assets/ not found under $CK_ROOT"; exit 1; }
CMD=(uv run --no-sync python deployment/serve_policy.py --embodiment xarm7 --open-loop-horizon 8 --port "$PORT" --debug-masks
     policy:checkpoint --policy.config pi05_full_droid_finetune_v3-1_ik --policy.dir "$CK")
cd "$CLOAK"; mkdir -p "$REPO/bridge/local/logs"
if [[ "${1:-}" == "--foreground" ]]; then exec "${CMD[@]}"; fi
(setsid nohup "${CMD[@]}" > "$REPO/bridge/local/logs/policy_server.log" 2>&1 < /dev/null &)
echo "policy server starting on :$PORT with $CK (log bridge/local/logs/policy_server.log)"
