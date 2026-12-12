#!/bin/bash
# Development driver v3 for learned components (protocol v1 section 3, DEV scenes only; never test scenes). Generalizes v2
# (strict 25 GiB MemAvailable gate before every Isaac launch, policy-server health check/restart before each batch, one
# Isaac instance at a time, planner :18736, runs as its own systemd unit) to any policy server.
# Usage: run_policy_dev.sh <run_root> "<scenes;scenes;...>" <server_env.sh> "<make_plan extra args>"
#   server_env.sh defines SERVER_PY, SERVER_SCRIPT, SERVER_CFG, NSERV, PORT0 (servers on PORT0..PORT0+NSERV-1, one per table)
set -u
W="$(dirname "$(readlink -f "$0")")/../../.."; B=$1; IFS=';' read -ra BATCHES <<< "$2"; . "$3"; EXTRA=$4; mkdir -p $B
log(){ echo "$(date -Is) $*" >> $B/driver.log; }
cd $W
servers(){
  for i in $(seq 0 $((NSERV-1))); do p=$((PORT0+i))
    if ! ss -ltn | grep -q "127.0.0.1:$p "; then
      $SERVER_PY $SERVER_SCRIPT --config $SERVER_CFG --port $p > $B/server_$p.log 2>&1 &
      log "started policy server :$p"; sleep 20      # stagger model loads (GPU/unified memory)
    fi
  done
  for t in $(seq 1 90); do n=0; for i in $(seq 0 $((NSERV-1))); do ss -ltn | grep -q "127.0.0.1:$((PORT0+i)) " && n=$((n+1)); done; [ $n -ge $NSERV ] && break; sleep 5; done
  echo $n
}
log "driver v3 start: cfg=$SERVER_CFG extra=$EXTRA"
k=0
for S in "${BATCHES[@]}"; do
  k=$((k+1)); R=$B/b$k; ok=0
  for i in $(seq 1 480); do av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ $av -ge 25 ] && { ok=1; break; }; [ $((i % 10)) -eq 1 ] && log "batch $k waiting: MemAvailable ${av}GiB < 25"; sleep 30; done
  [ $ok -eq 1 ] || { log "batch $k NOT launched: memory gate not met in 4 h"; break; }
  n=$(servers); [ "$n" -ge "$NSERV" ] || { log "batch $k NOT launched: only $n/$NSERV policy servers listening"; break; }
  av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [ $av -ge 25 ] || { log "batch $k NOT launched: MemAvailable ${av}GiB < 25 after server start"; break; }
  ~/Dhruv/envs/lerobot/bin/python tools/eval/northstar/make_plan.py --scenes $S --policy-port $PORT0 --policy-ports-per-table --run-dir $R $EXTRA >> $B/driver.log 2>&1
  log "batch $k start scenes $S avail ${av}GiB servers $n/$NSERV"
  tools/eval/northstar/launch.sh $R --port 18736
  log "batch $k end: $(tail -1 $R/run_header.txt)"
done
pkill -f -- "--config $SERVER_CFG"; log "done"
