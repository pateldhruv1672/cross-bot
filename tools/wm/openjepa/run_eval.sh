#!/bin/bash
# Closed-loop Isaac evaluation of an OpenJEPA LeWM skill (stage-isolated, protocol C2) on the DGX Spark.
# Usage: run_eval.sh <run_root> <skill 1|4> <ckpt_dir> "<scenes;scenes;...>" <group label> [port0]
# One planning server per table (each loads the goal image of its own scene); one Isaac at a time; planner :18736.
set -u
W="$(dirname "$(readlink -f "$0")")/../../.."; B=$1; K=$2; CK=$3; IFS=';' read -ra BATCHES <<< "$4"; G=$5; P0=${6:-18820}
D=~/Dhruv/wm/openjepa/data/s$K.npz; PY=~/Dhruv/envs/lerobot/bin/python; mkdir -p $B
log(){ echo "$(date -Is) $*" >> $B/driver.log; }
log "start skill $K ckpt $CK head $(git -C $W rev-parse --short HEAD)"
k=0
for S in "${BATCHES[@]}"; do
  k=$((k+1)); R=$B/b$k; mkdir -p $R; IFS=',' read -ra SC <<< "$S"; i=0
  for s in "${SC[@]}"; do
    p=$((P0+i)); printf '{"ckpt_dir": "%s", "weights": "best.pt", "data": "%s", "scene": %s, "horizon": 5, "samples": 300, "elites": 30, "iters": 30, "plan_log": "%s/plans_%s.jsonl"}\n' "$CK" "$D" "$s" "$R" "$s" > $R/server_$s.json
    $PY $W/tools/wm/openjepa/server.py --config $R/server_$s.json --port $p > $R/server_$s.log 2>&1 &
    i=$((i+1))
  done
  for t in $(seq 1 60); do n=$(grep -l POLICY_SERVER_LISTENING $R/server_*.log 2>/dev/null | wc -l); [ $n -ge $i ] && break; sleep 5; done
  [ $n -ge $i ] || { log "batch $k: only $n/$i servers up"; pkill -f -- "$R/server_"; break; }
  $PY $W/tools/eval/northstar/make_plan.py --scenes $S --mode C2 --enable lewm.s$K --force S$K=lewm.s$K --stop-after S$K --group $G --policy-port $P0 --policy-ports-per-table --run-dir $R >> $B/driver.log 2>&1
  log "batch $k start scenes $S"
  $W/tools/eval/northstar/launch.sh $R --port 18736
  log "batch $k end: $(tail -1 $R/run_header.txt)"
  pkill -f -- "$R/server_"; sleep 5
done
log done
