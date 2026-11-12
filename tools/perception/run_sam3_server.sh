#!/usr/bin/env bash
# Start the SAM 3 segmentation server (memory-capped) for in-the-loop perception.
# Usage: SAM3_SERVER_KEY=<secret> tools/perception/run_sam3_server.sh [port] [mem_gb]
set -e
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PORT=${1:-18741}; CAP=${2:-8}
[[ ${#SAM3_SERVER_KEY} -ge 16 ]] || { echo "set SAM3_SERVER_KEY (>=16 chars)" >&2; exit 2; }
unset PYTHONPATH
exec systemd-run --user --scope -q -p MemoryMax=${CAP}G -p MemorySwapMax=0 \
  "$HOME/Dhruv/envs/sam3/bin/python" "$REPO/tools/perception/sam3_server.py" --port "$PORT"
