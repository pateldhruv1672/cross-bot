#!/bin/bash
# STAGED. Start N GR00T policy servers (tools/eval/groot_server.py) on the DGX Spark, ports PORT0..PORT0+N-1 on 127.0.0.1,
# one per Isaac table; the laptop reaches them through an ssh tunnel. Gates: no training process, MemAvailable >= 12 GiB
# before each server start (each bf16 server ~8-9 GiB). Usage: groot_c2s_spark_servers.sh <checkpoint> <authkey> [N=5] [PORT0=18800] [EH=8]
set -u
CK=$1; KEY=$2; N=${3:-5}; P0=${4:-18800}; EH=${5:-8}; W=$HOME/Dhruv/wt/groot-c2s-eval; LOG=$HOME/Dhruv/sim-eval/groot_servers; mkdir -p $LOG
pgrep -f '[l]aunch_finetune|[l]erobot-train|[t]rain_lora' >/dev/null && { echo "gate: a training process is running"; exit 4; }
G=$HOME/Dhruv/third_party/Isaac-GR00T
cd $G && source .venv/bin/activate && source scripts/activate_spark.sh >/dev/null
export LD_LIBRARY_PATH=$HOME/Dhruv/envs/nvpl/root/usr/lib/aarch64-linux-gnu:$LD_LIBRARY_PATH
export PYTHONPATH=$HOME/Dhruv/third_party/Isaac-GR00T-708617f
for i in $(seq 0 $((N-1))); do p=$((P0+i))
  av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [ "$av" -ge 12 ] || { echo "stop: MemAvailable ${av} GiB < 12 before server $p"; break; }
  setsid nohup python $W/tools/groot/train/cuda_first.py $W/tools/eval/groot_server.py --checkpoint "$CK" --port $p \
    --authkey-file "$KEY" --execution-horizon $EH --train-meta $W/tools/groot/data/train_meta < /dev/null > $LOG/server_$p.log 2>&1 &
  echo "server $p pid $!"
  for t in $(seq 1 60); do grep -q POLICY_SERVER_LISTENING $LOG/server_$p.log && break; grep -q -E "Traceback|not serving" $LOG/server_$p.log && break; sleep 5; done
  tail -2 $LOG/server_$p.log
done
