#!/usr/bin/env bash
# Visible tray trials on the DGX Spark desktop, memory-capped so vLLM / Neo4j keep running.
# Usage: crossbot/robots/g1/run_tray_sim.sh --scenario walk --speed 0.3 --seeds 3 --video [--headless]
set -e
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
SIM="${ISAAC_SIM_PATH:-$HOME/Dhruv/IsaacSim/_build/linux-aarch64/release}"
export DISPLAY=${DISPLAY:-:1} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority} PYTHONUNBUFFERED=1
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-52}
unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH
cd "$REPO"
[[ -f libalignment.so && libalignment.so -nt alignment.cpp ]] || g++ -O3 -ffp-contract=off -shared -fPIC alignment.cpp -o libalignment.so
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
cap=${G1_TRAY_MEM_GB:-22}
if (( avail < cap + 6 )); then echo "MemAvailable ${avail} GB < ${cap}+6 GB: not starting" >&2; exit 3; fi
exec systemd-run --user --scope -q -p MemoryMax=${cap}G -p MemorySwapMax=0 "$SIM/python.sh" "$REPO/crossbot/robots/g1/tray_sim.py" "$@"
