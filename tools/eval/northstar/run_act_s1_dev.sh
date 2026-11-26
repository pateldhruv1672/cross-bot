#!/bin/bash
# ACT s1 stage-isolated on the 15 development scenes (protocol v1 section 3): 3 Isaac launches x 5 tables, one ACT
# policy server per table (ports 18792-18796, separate action queues), planner :18736. Runs as its own systemd user
# unit so an OOM elsewhere cannot tear it down with a terminal session.
set -u
W=~/Dhruv/wt/northstar; B=~/Dhruv/sim-eval/northstar/dev_c2_act_s1; mkdir -p $B
log(){ echo "$(date -Is) $*" >> $B/driver.log; }
cd $W
for p in 18792 18793 18794 18795 18796; do
  ~/Dhruv/envs/lerobot/bin/python tools/eval/policy_server.py --config ~/Dhruv/sim-eval/northstar/act_s1_server.json --port $p > $B/server_$p.log 2>&1 &
done
for i in $(seq 1 60); do n=$(grep -l POLICY_SERVER_LISTENING $B/server_*.log 2>/dev/null | wc -l); [ $n -ge 5 ] && break; sleep 5; done
log "servers listening: $n"
k=0
for S in 60001,60004,60006,60007,60018 60021,60029,60035,60036,60040 60000,60002,60003,60008,60012; do
  k=$((k+1)); R=$B/b$k
  for i in $(seq 1 120); do av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ $av -ge 25 ] && break; log "wait mem ${av}GiB"; sleep 30; done
  ~/Dhruv/envs/lerobot/bin/python tools/eval/northstar/make_plan.py --scenes $S --mode C2 --enable act.s1 --force S1=act.s1 --stop-after S1 \
     --policy-port 18792 --policy-ports-per-table --run-dir $R >> $B/driver.log 2>&1
  log "batch $k start scenes $S avail ${av}GiB"
  tools/eval/northstar/launch.sh $R --port 18736
  log "batch $k end: $(tail -1 $R/run_header.txt)"
done
pkill -f "policy_server.py --config $HOME/Dhruv/sim-eval/northstar/act_s1_server.json" ; log "done"
