#!/bin/bash
# Start the cuRobo planner service (isolated env, hard memory cap). Usage: tools/datagen/run_planner.sh [port] [cap]
cd "$(dirname "$0")/../.."
PORT=${1:-18733}; CAP=${2:-6G}; HOST=${3:-127.0.0.1}
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
if [ "$avail" -lt 12 ]; then echo "REFUSING: ${avail} GiB available"; exit 3; fi
export PYTHONPATH=$PWD:$PWD/tools/envs CUDA_HOME=/usr/local/cuda
exec systemd-run --user --scope --quiet -p MemoryMax=$CAP -p MemorySwapMax=0 $HOME/Dhruv/envs/curobo/bin/python -m crossbot.datagen.curobo_service --port $PORT --host $HOST
