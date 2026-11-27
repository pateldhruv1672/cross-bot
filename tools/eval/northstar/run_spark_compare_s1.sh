#!/bin/bash
# Preregistered S1 comparison on the DGX Spark's own Isaac Sim (unwatched): GR00T vs ACT vs cuRobo expert.
# Protocol: docs/eval/northstar/PREREG_groot_c2s_s1.md, configs/eval/groot_c2s_s1_prereg.json (read here; do not edit after a run).
# Usage: tools/eval/northstar/run_spark_compare_s1.sh <out_root> <groot|act|expert|groot_h2> [--check-only]
#   groot_h2 is a POST-HOC variant (Dhruv 2026-11-26 23:07), not part of the preregistered protocol: identical to groot except the
#   GR00T server's execution horizon is 2 (the policy is queried every 2 ticks). Its outputs go to <out_root>/groot_h2.
# Watchdog: if isaac.log gets no new line for WATCHDOG_S (default 300 s) the launch is killed (whole process group). A hang before
#   the first simulation tick is a startup hang and that batch is retried once (the hung attempt is kept as b<k>_hang1); a
#   hang after ticks started is recorded as a stalled batch and not retried.
#   --check-only: every gate below, no server, no Isaac (CPU only); slot-occupancy gates only warn in this mode.
# Gates (each logged): no other Isaac process; no training process; scene assets present (real D00154 machine, no proxy);
# no machine-specific absolute paths in the scene USD/USDA assets; planner 18736 listening, its user unit active and no
# client connected (ss/systemctl only, never a raw connect); checkpoint present; GR00T statistics guard; MemAvailable
# >= 25 GiB after the servers start. The caller holds parallelRun/sparkIsaacClaim. Never stops other jobs.
set -u
W=$(cd "$(dirname "$0")/../../.." && pwd); PRE=$W/configs/eval/groot_c2s_s1_prereg.json
OUT=$(readlink -m "$1"); POL=$2; CHECK=${3:-}; mkdir -p "$OUT/$POL"; L="$OUT/$POL/driver.log"
log(){ echo "$(date -Is) $*" | tee -a "$L"; }
j(){ python3 -c "import json,sys; d=json.load(open('$PRE')); print(eval(sys.argv[1]))" "$1"; }
fail(){ log "GATE FAIL: $*"; echo "GATE FAIL: $*" > "$OUT/$POL/gate.txt"; exit 3; }
busy(){ if [ "$CHECK" = "--check-only" ]; then log "WARN (check-only, slot currently in use): $*"; else fail "$*"; fi; }   # slot occupancy: hard gate at launch
PLANNER=18736; WATCHDOG_S=${WATCHDOG_S:-300}; EH=8; ISAAC=${ISAAC_SIM_PATH:-$HOME/Dhruv/IsaacSim/_build/linux-aarch64/release}
case $POL in
  groot)  COMP=groot.s1; PORT0=18800; EH=8; CK=$(j "d['policies']['groot']['checkpoint']");;
  groot_h2) COMP=groot.s1; PORT0=18800; EH=2; CK=$(j "d['policies']['groot']['checkpoint']");;
  act)    COMP=act.s1_delta; PORT0=18792; CK=$(j "d['policies']['act']['checkpoint']");;
  expert) COMP=expert.to_spout; PORT0=0; CK="";;
  *) echo "policy must be groot|act|expert|groot_h2"; exit 2;;
esac
KEY=${POLICY_KEY:-$HOME/Dhruv/sim-eval/policy_server.key}
[ "$POL" = groot_h2 ] && log "POST-HOC VARIANT groot_h2: execution horizon 2, not the preregistered h=8 protocol"
log "start policy=$POL comp=$COMP repo=$(git -C $W rev-parse HEAD) dirty=$(git -C $W status --porcelain | wc -l) prereg_sha=$(sha256sum $PRE | cut -c1-16)"
# ---- gates
n=$(pgrep -fc 'release/kit/([k]it|[p]ython/bin/python3)' || true); [ "$n" = 0 ] || busy "another Isaac process is running ($n)"
pgrep -f '[l]aunch_finetune|[l]erobot-train|[t]rain_lora' >/dev/null && fail "a training process is running"
[ -x "$ISAAC/python.sh" ] || fail "Isaac Sim not found at $ISAAC"
A=$W/envs/coffee_lab/assets
[ -f $A/simready/espresso_visual/D00154/simready_usd/D00154.usd ] || ls $A/simready/espresso_visual/D00154 >/dev/null 2>&1 || fail "D00154 machine asset missing in $A (would build a proxy machine)"
abs=$(grep -rIl -E '(^|[@"'"'"' (])(C:[/\\]|/Users/|[A-Za-z]:\\\\Users)' $A --include='*.usda' --include='*.usd' --include='*.mdl' 2>/dev/null | head -5)
[ -z "$abs" ] || fail "machine-specific absolute paths in assets: $abs"
abs2=$(grep -rlaE 'C:/Users|C:\\\\Users' $A --include='*.usd' 2>/dev/null | head -5)
[ -z "$abs2" ] || fail "Windows paths inside binary USD: $abs2"
ss -ltn | grep -q ":$PLANNER " || fail "planner :$PLANNER not listening"
systemctl --user is-active -q cupdemo-mt-planner-$PLANNER || fail "planner unit cupdemo-mt-planner-$PLANNER not active"
est=$(ss -tn state established "( sport = :$PLANNER )" | tail -n +2 | wc -l); [ "$est" = 0 ] || busy "planner :$PLANNER already has $est client(s)"
if [ -n "$CK" ]; then [ -e "$CK" ] || fail "checkpoint missing: $CK"; fi
if [ "$POL" = act ]; then [ -f "$CK/crossbot_action_space.json" ] || fail "ACT delta sidecar missing in $CK"; fi
if [ "$POL" = groot ] || [ "$POL" = groot_h2 ]; then
  python3 -c "
import json, sys; sys.path.insert(0, '$W/tools/eval'); import groot_server as g
r = g.stats_check('$CK', '$W/tools/groot/data/train_meta'); json.dump(r, open('$OUT/$POL/stats_check.json', 'w'), indent=1); sys.exit(0 if r['ok'] else 9)" \
    || fail "GR00T checkpoint statistics differ from tools/groot/data/train_meta"
fi
[ -f "$KEY" ] || fail "policy authkey file missing: $KEY"
log "gates passed (MemAvailable now $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB)"
[ "$CHECK" = "--check-only" ] && { log "check-only: no server, no Isaac"; exit 0; }
# ---- policy servers (only those started here are stopped at the end)
PIDS=()
start_servers(){
  if [ "$POL" = groot ] || [ "$POL" = groot_h2 ]; then
    G=$HOME/Dhruv/third_party/Isaac-GR00T
    ( cd $G && source .venv/bin/activate && source scripts/activate_spark.sh >/dev/null && \
      export LD_LIBRARY_PATH=$HOME/Dhruv/envs/nvpl/root/usr/lib/aarch64-linux-gnu:$LD_LIBRARY_PATH PYTHONPATH=$HOME/Dhruv/third_party/Isaac-GR00T-708617f && \
      exec python $W/tools/groot/train/cuda_first.py $W/tools/eval/groot_server.py --checkpoint "$CK" --port $PORT0 --authkey-file "$KEY" \
        --execution-horizon $EH --seed 0 --train-meta $W/tools/groot/data/train_meta ) > "$OUT/$POL/server_$PORT0.log" 2>&1 &
    PIDS+=($!); WANT=($PORT0)
  elif [ "$POL" = act ]; then
    SJ="$OUT/$POL/act_server.json"
    python3 -c "import json; json.dump({'name':'act_s1_t25_delta','device':'cuda','skills':{'1':{'ckpt':'$CK','rename_map':{}}}}, open('$SJ','w'), indent=1)"
    WANT=()
    for i in 0 1 2 3 4; do p=$((PORT0+i))
      ( cd $W && exec $HOME/Dhruv/envs/lerobot/bin/python tools/eval/policy_server.py --config "$SJ" --port $p --authkey-file "$KEY" ) > "$OUT/$POL/server_$p.log" 2>&1 &
      PIDS+=($!); WANT+=($p); sleep 20
    done
  fi
  for t in $(seq 1 120); do k=0; for p in "${WANT[@]:-}"; do [ -z "$p" ] || grep -q POLICY_SERVER_LISTENING "$OUT/$POL/server_$p.log" 2>/dev/null && k=$((k+1)); done
    [ $k -ge ${#WANT[@]} ] && break; sleep 5; done
  log "servers listening $k/${#WANT[@]} pids ${PIDS[*]:-none}"; [ $k -ge ${#WANT[@]} ]
}
stop_servers(){ for p in "${PIDS[@]:-}"; do [ -n "$p" ] && { pkill -P $p 2>/dev/null; kill $p 2>/dev/null; }; done; }
trap stop_servers EXIT
[ "$POL" = expert ] || start_servers || fail "policy servers did not start (see server_*.log)"
run_isaac(){   # $1 run dir; returns Isaac's exit code, or 124 when the watchdog killed a silent launch (HANG_KIND startup|stalled)
  local R=$1 IP last lastt now s
  ( cd $W && export CROSSBOT_TRAY_SUPPORT=flat_v2 CROSSBOT_CAP_SCALE=1 && unset CROSSBOT_MACHINE_POSE && \
    exec setsid ./isaac.sh tools/datagen/multitable.py --stage batch --tables 5 --table-plan $R/plan.json \
      --layouts docs/assets/tray_support/flat_v1/mt_check/layouts.json --port $PLANNER --planner-host 100.104.2.79 --physics cpu \
      --hold-s 2 --then-tray --open-cup --min-avail-gib 12 --harness-config $R/harness.json --out $R ) > $R/isaac.log 2>&1 &
  IP=$!; last=-1; lastt=$(date +%s); HANG_KIND=""
  while kill -0 $IP 2>/dev/null; do
    sleep 15; s=$(stat -c %s $R/isaac.log 2>/dev/null || echo 0); now=$(date +%s)
    if [ "$s" != "$last" ]; then last=$s; lastt=$now
    elif [ $((now - lastt)) -ge $WATCHDOG_S ]; then
      grep -q '"kind": "tick"' $R/isaac.log && HANG_KIND=stalled || HANG_KIND=startup
      echo "WATCHDOG $(date -Is): isaac.log silent $((now - lastt)) s ($HANG_KIND); killing process group $IP" >> $R/isaac.log
      kill -TERM -- -$IP 2>/dev/null; sleep 15; kill -KILL -- -$IP 2>/dev/null; wait $IP 2>/dev/null
      echo "HANG $HANG_KIND $(date -Is)" >> $R/run_header.txt; return 124
    fi
  done
  wait $IP
}
NB=$(j "len(d['scenes']['batches'])")
for b in $(seq 0 $((NB-1))); do
  S=$(j "','.join(str(s) for s in d['scenes']['batches'][$b])"); R="$OUT/$POL/b$((b+1))"; mkdir -p $R
  av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$av" -ge 25 ] || { log "batch $((b+1)) NOT launched: MemAvailable ${av} GiB < 25"; echo "MEMORY_GATE" > $R/not_launched.txt; continue; }
  n=$(pgrep -fc 'release/kit/([k]it|[p]ython/bin/python3)' || true); [ "$n" = 0 ] || { log "batch $((b+1)) NOT launched: Isaac already running"; continue; }
  est=$(ss -tn state established "( sport = :$PLANNER )" | tail -n +2 | wc -l); [ "$est" = 0 ] || { log "batch $((b+1)) NOT launched: planner busy"; continue; }
  EXTRA="--mode C2 --force S1=$COMP --stop-after S1"
  case $POL in groot|groot_h2) EXTRA="$EXTRA --enable $COMP --policy-port $PORT0 --authkey-file $KEY";;
               act)   EXTRA="$EXTRA --enable $COMP --policy-port $PORT0 --policy-ports-per-table --authkey-file $KEY";; esac
  ( cd $W && python3 tools/eval/northstar/make_plan.py --scenes $S --run-dir $R $EXTRA ) >> "$L" 2>&1 || { log "make_plan failed"; continue; }
  echo "HEAD $(git -C $W rev-parse HEAD) dirty=$(git -C $W status --porcelain | wc -l) policy=$POL scenes=$S avail=${av}GiB started=$(date -Is)" > $R/run_header.txt
  log "batch $((b+1)) start scenes $S"
  for attempt in 1 2; do
    run_isaac $R; rc=$?
    if [ $rc -eq 124 ] && [ $attempt -eq 1 ] && [ "$HANG_KIND" = startup ]; then
      log "batch $((b+1)) STARTUP HANG (isaac.log silent ${WATCHDOG_S}s, no tick): killed, kept as $(basename $R)_hang1, retrying once"
      mv $R ${R}_hang1; mkdir -p $R; cp ${R}_hang1/plan.json ${R}_hang1/harness.json ${R}_hang1/run_header.txt $R/
      python3 - "$R/harness.json" "$R" <<'EOF'
import json, sys
p, r = sys.argv[1], sys.argv[2]; h = json.load(open(p)); h["out_dir"] = r; json.dump(h, open(p, "w"), indent=1)
EOF
      continue
    fi
    [ $rc -eq 124 ] && log "batch $((b+1)) $( [ "$HANG_KIND" = startup ] && echo 'STARTUP HANG again after retry' || echo 'STALLED after ticks started'): killed, not retried"
    break
  done
  rc=$?; echo "EXIT $rc $(date -Is)" >> $R/run_header.txt; log "batch $((b+1)) end rc=$rc"
  python3 $W/tools/eval/northstar/s1_videos.py $R --policy $POL >> "$L" 2>&1 || log "video export failed for $R"
done
python3 $W/tools/eval/northstar/s1_compare_summary.py "$OUT" >> "$L" 2>&1 || log "summary failed"
log "done"
