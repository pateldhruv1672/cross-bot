#!/usr/bin/env bash
set -euo pipefail
cd /home/digital-twin-admin/Dhruv/wt/g1-table-pilot40
export DISPLAY=:1 XAUTHORITY=/run/user/$(id -u)/gdm/Xauthority PYTHONUNBUFFERED=1 ROS_DOMAIN_ID=52
unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH
[[ -f libalignment.so ]] || { echo 'missing existing alignment library'; exit 3; }
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
(( avail >= 32 )) || { echo "memory headroom insufficient: $avail GiB";exit 3; }
# Single-machine nonblocking lock also protects this entry point across accounts.
exec 9>/home/digital-twin-admin/Dhruv/g1-table-pilot40.gpu.lock
flock -n 9 || { echo 'pilot already running';exit 4; }
exec systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 timeout 900 /home/digital-twin-admin/Dhruv/IsaacSim/_build/linux-aarch64/release/python.sh crossbot/robots/g1/tray_table_sim.py --station-root /home/digital-twin-admin/Dhruv/wt/coffee-flow --pilot-task pickup --tray flat --scenario stand --seeds 1 --seed0 1000 --variants after --insertion staged --grasp-envelope configs/g1/table_pilot_grasp.json --cups-visual mesh --video --episode --headless --max-sim 40 --tray-yaw-range 3 --out /home/digital-twin-admin/Dhruv/data/g1_table_pilot40/pilot_pickup_s1000_v11
