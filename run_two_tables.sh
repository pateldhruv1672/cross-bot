#!/usr/bin/env bash
# One recorded G1 two-table tray transfer attempt (simulation). Usage: run_two_tables.sh SEED OUT_DIR [extra sim args]
set -euo pipefail
SEED="$1"; OUT="$2"; shift 2
cd /home/digital-twin-admin/Dhruv/wt/g1-table-pilot40
export DISPLAY=${DISPLAY:-:1} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority} PYTHONUNBUFFERED=1 ROS_DOMAIN_ID=52
unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH
[[ -f libalignment.so ]] || { echo 'missing alignment library'; exit 3; }
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
(( avail >= 30 )) || { echo "memory headroom insufficient: ${avail} GiB"; exit 3; }
exec 9>/home/digital-twin-admin/Dhruv/g1-two-tables.gpu.lock
flock -n 9 || { echo 'another G1 two-table run is active'; exit 4; }
if pgrep -f 'kit/python/bin/python3 .*(tray_[a-z_]*sim|collect|multitable)' >/dev/null; then echo 'another Isaac job is running'; exit 4; fi
exec systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 timeout 900 \
  /home/digital-twin-admin/Dhruv/IsaacSim/_build/linux-aarch64/release/python.sh crossbot/robots/g1/tray_two_tables_sim.py \
  --tray flat --scenario place --speed 0.15 --variants after --seeds 1 --seed0 "$SEED" \
  --payload-split support --payload-com layout --carry-clearance 0.035 --release-check --release-unload servo_tilt \
  --tilt-step-cap 0.02 --tilt-margin torso --settle-still --retreat-dist 0.30 --release-squat 0.075 --cups-visual mesh \
  --max-sim 90 --insertion staged --place-bias-x 0 --video --episode --headless --out "$OUT" "$@"
