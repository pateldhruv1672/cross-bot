#!/bin/bash
# Fit cuRobo collision spheres to ONE xArm-7 + xArm gripper (both arms share the config; the planner service places each
# arm at its base pose). Isolated cuRobo env, HARD MEMORY CAP: an uncapped dual-arm fit with the tutorial CLI reached
# 34.7 GB RSS on 2026-11-11 and froze the shared Spark. Usage: tools/datagen/fit_spheres.sh [MemoryMax, default 12G]
cd "$(dirname "$0")/../.."
CAP=${1:-12G}
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
echo "MemAvailable ${avail} GiB, cap ${CAP}"
if [ "$avail" -lt 16 ]; then echo "REFUSING: less than 16 GiB available"; exit 3; fi
CUDA_HOME=/usr/local/cuda exec systemd-run --user --scope --quiet -p MemoryMax=$CAP -p MemorySwapMax=0 \
  $HOME/Dhruv/envs/curobo/bin/python tools/datagen/fit_xarm_spheres.py \
  --urdf configs/curobo/xarm7_gripper.urdf --asset-path $HOME/Dhruv/third_party/xarm_ros2 --out configs/curobo/xarm7_gripper.yml
