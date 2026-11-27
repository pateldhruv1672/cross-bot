#!/usr/bin/env bash
# G1 pickup at the lowered café station on the DGX Spark's own Isaac (unwatched, headless). The CALLER holds sparkIsaacClaim.
# Usage: crossbot/robots/g1/run_station_pickup.sh <run_dir> <coffee_lab.usda> [extra station_pickup.py args]
set -e
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
SIM="${ISAAC_SIM_PATH:-$HOME/Dhruv/IsaacSim/_build/linux-aarch64/release}"
RUN="$1"; USD="$2"; shift 2
[[ -e "$RUN" ]] && { echo "run dir exists: $RUN"; exit 3; }
pgrep -f "[k]it/python" >/dev/null && { echo "an Isaac process is already running"; exit 3; }
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
(( avail >= 24 )) || { echo "MemAvailable ${avail} GB < 24 GB: not starting"; exit 3; }
mkdir -p "$RUN"
export PYTHONUNBUFFERED=1 ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-53}
unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH
cd "$REPO"
setsid nohup "$SIM/python.sh" "$REPO/crossbot/robots/g1/station_pickup.py" --usd "$USD" --run-dir "$RUN" --headless "$@" < /dev/null > "$RUN/run.log" 2>&1 &
echo "PID $!"
