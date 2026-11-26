#!/bin/bash
# ACT s1 stage-isolated dev driver v2 (after dev_c2_act_s1 batch 1, 2026-11-24): strict memory gate (never launches
# Isaac below 25 GiB MemAvailable; waits up to 4 h, then stops without launching), and every policy server is checked and
# restarted before each launch (batch 1 lost table 2: server :18794 died at start with CUDA_ERROR_OUT_OF_MEMORY).
# Usage: run_act_s1_dev_v2.sh <run_root> <scenes;scenes;...>
set -u
W=~/Dhruv/wt/northstar; B=$1; IFS=';' read -ra BATCHES <<< "$2"; mkdir -p $B
log(){ echo "$(date -Is) $*" >> $B/driver.log; }
CFG=$HOME/Dhruv/sim-eval/northstar/act_s1_server.json
cd $W
servers(){
  for p in 18792 18793 18794 18795 18796; do
    if ! ss -ltn | grep -q "127.0.0.1:$p "; then
      ~/Dhruv/envs/lerobot/bin/python tools/eval/policy_server.py --config $CFG --port $p > $B/server_$p.log 2>&1 &
      log "started policy server :$p"
    fi
  done
  for i in $(seq 1 60); do n=0; for p in 18792 18793 18794 18795 18796; do ss -ltn | grep -q "127.0.0.1:$p " && n=$((n+1)); done; [ $n -ge 5 ] && break; sleep 5; done
  echo $n
}
k=0
for S in "${BATCHES[@]}"; do
  k=$((k+1)); R=$B/b$k; ok=0
  for i in $(seq 1 480); do av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ $av -ge 25 ] && { ok=1; break; }; [ $((i % 10)) -eq 1 ] && log "batch $k waiting: MemAvailable ${av}GiB < 25"; sleep 30; done
  [ $ok -eq 1 ] || { log "batch $k NOT launched: memory gate not met in 4 h"; break; }
  n=$(servers); [ "$n" -ge 5 ] || { log "batch $k NOT launched: only $n/5 policy servers listening"; break; }
  ~/Dhruv/envs/lerobot/bin/python tools/eval/northstar/make_plan.py --scenes $S --mode C2 --enable act.s1 --force S1=act.s1 --stop-after S1 \
     --policy-port 18792 --policy-ports-per-table --run-dir $R >> $B/driver.log 2>&1
  log "batch $k start scenes $S avail ${av}GiB servers $n/5"
  tools/eval/northstar/launch.sh $R --port 18736
  log "batch $k end: $(tail -1 $R/run_header.txt)"
done
pkill -f "policy_server.py --config $CFG"; log "done"
