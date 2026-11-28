#!/usr/bin/env bash
# Start the SAM 3 segmentation server for in-the-loop perception. No memory cap: Dhruv's policy is no memory caps on the
# Spark, so this script no longer sets MemoryMax/MemorySwapMax.
# Usage: SAM3_SERVER_KEY=<secret> tools/perception/run_sam3_server.sh [port]
set -e
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PORT=${1:-18741}
[[ -z "${2:-}" ]] || echo "run_sam3_server.sh: memory cap argument '$2' ignored (no memory caps on the Spark)" >&2
[[ ${#SAM3_SERVER_KEY} -ge 16 ]] || { echo "set SAM3_SERVER_KEY (>=16 chars)" >&2; exit 2; }
unset PYTHONPATH
exec "$HOME/Dhruv/envs/sam3/bin/python" "$REPO/tools/perception/sam3_server.py" --port "$PORT"
