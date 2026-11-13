#!/bin/bash
# Pre-registered collector-throughput sequence v3 (PREREG amendment 3) (docs/assets/collector_throughput/PREREG.md) on the Spark, one Isaac at a
# time: A invariance probes (reset + 2 controls) -> compare (FAIL stops before any TREAT run) -> C render probes (2+2)
# -> BASE/TREAT interleaved x REPS. Before each run it waits (<= WAIT_S) for MemAvailable >= 42 GiB and no other
# Isaac process; any stop rule (non-zero Isaac exit, watcher STOP RULE, kit/PhysX/render error lines, run stop_reason,
# planner timeout) ends the sequence. Writes $SEQ/sequence.log and $SEQ/STATUS. The caller holds spark_isaac.
# Usage: run_sequence.sh <seq_dir> [reps=3] [skip_probes=0]
set -u
cd "$(dirname "$0")/../../.."
SEQ=$1; REPS=${2:-3}; SKIP_PROBES=${3:-0}; WAIT_S=${WAIT_S:-2400}; PORT=18790; JL=docs/assets/collector_throughput/job_list_bench_v1.json
mkdir -p "$SEQ"; LOGF="$SEQ/sequence.log"; say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOGF"; }; status() { echo "$*" > "$SEQ/STATUS"; say "STATUS $*"; }
T=tools/datagen/collector_throughput
wait_ok() {
  local t0=$(date +%s)
  while true; do
    av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    if ! pgrep -u "$(id -u)" -f 'IsaacSim/_build/.*/kit/(kit|python)|python.sh tools/' >/dev/null && [ "$av" -ge 42 ]; then return 0; fi
    [ $(( $(date +%s) - t0 )) -gt $WAIT_S ] && { status "STOPPED waiting for headroom/other Isaac (MemAvailable $av GiB)"; exit 5; }
    sleep 20
  done
}
check_run() {   # $1 = run dir; returns 0 if no stop rule fired
  local d=$1
  grep -q '"isaac_exit": 0' "$d/exit.json" 2>/dev/null || { say "stop: isaac exit $(cat $d/exit.json 2>/dev/null)"; return 1; }
  grep -q 'STOP RULE' "$d/watch.log" 2>/dev/null && { say "stop: $(grep 'STOP RULE' $d/watch.log)"; return 1; }
  python3 - "$d" <<'EOF' || return 1
import json, sys, pathlib
d = pathlib.Path(sys.argv[1]); L = [json.loads(l) for l in (d / "run_log.jsonl").read_text().splitlines() if l.strip()]
bad = []
for r in L:
    if r["kind"] in ("batch_done", "probe_done") and r.get("kit_error_count"):
        bad.append(f"{r['kind']} kit_error_count={r['kit_error_count']}")
    if r["kind"] == "run_done" and r.get("stop_reason"):
        bad.append(f"stop_reason={r['stop_reason']}")
    if r["kind"] == "planner_call" and r.get("status") == "timeout":
        bad.append("planner timeout")
if not any(r["kind"] in ("run_done", "probe_done") for r in L):
    bad.append("no run_done/probe_done")
print("check", d.name, bad or "ok"); sys.exit(1 if bad else 0)
EOF
}
run() {   # label args...
  local lab=$1; shift; wait_ok; say "start $lab"; MIN_LAUNCH_GIB=42 $T/run_bench.sh "$SEQ/$lab" $PORT 48G -- "$@" >> "$LOGF" 2>&1
  check_run "$SEQ/$lab" || { status "STOPPED after $lab (stop rule)"; exit 6; }; say "done $lab"
}
P="--job-list $JL --require-split train --headless --min-avail-gib 12"
A_PASS=0
if [ "$SKIP_PROBES" != "1" ]; then
  status "running probes (A invariance + decomposition, C render) with the D00154 mesh"
  run inv_reset --stage probe --probe invariance --probe-reset table0 --probe-ticks 600 --probe-reset-tick 240 --probe-out "$SEQ/inv_reset/inv" $P
  run inv_none1 --stage probe --probe invariance --probe-reset none --probe-ticks 600 --probe-out "$SEQ/inv_none1/inv" $P
  run inv_none2 --stage probe --probe invariance --probe-reset none --probe-ticks 600 --probe-out "$SEQ/inv_none2/inv" $P
  python3 $T/compare_probes.py invariance --reset "$SEQ/inv_reset/inv.json" --control "$SEQ/inv_none1/inv.json" --repeat "$SEQ/inv_none2/inv.json" --out "$SEQ/invariance.json" >> "$LOGF" 2>&1
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$SEQ/invariance.json'))['pass'] else 1)" && A_PASS=1
  say "A invariance pass=$A_PASS"
  for v in views prims writes; do
    run inv_$v --stage probe --probe invariance --probe-reset $v --probe-ticks 600 --probe-reset-tick 240 --probe-out "$SEQ/inv_$v/inv" $P
    python3 $T/compare_probes.py invariance --reset "$SEQ/inv_$v/inv.json" --control "$SEQ/inv_none1/inv.json" --repeat "$SEQ/inv_none2/inv.json" --out "$SEQ/decomp_$v.json" >> "$LOGF" 2>&1
  done
  run render_ann1 --stage probe --probe render --probe-ticks 96 --probe-out "$SEQ/render_ann1/r" $P
  run render_noann1 --stage probe --probe render --probe-ticks 96 --drop-color-depth-annotator --probe-out "$SEQ/render_noann1/r" $P
  run render_ann2 --stage probe --probe render --probe-ticks 96 --probe-out "$SEQ/render_ann2/r" $P
  run render_noann2 --stage probe --probe render --probe-ticks 96 --drop-color-depth-annotator --probe-out "$SEQ/render_noann2/r" $P
  python3 $T/compare_probes.py render --a "$SEQ/render_ann1/r.json" "$SEQ/render_ann2/r.json" --b "$SEQ/render_noann1/r.json" "$SEQ/render_noann2/r.json" --out "$SEQ/render.json" >> "$LOGF" 2>&1
fi
BENCH="--stage batch --job-list $JL --require-split train --instrument --min-avail-gib 12 --planner-timeout-s 180"
BC="--async-depth --async-depth-queue 3 --drop-color-depth-annotator"
for r in $(seq 1 $REPS); do
  status "benchmark rep $r (A arms: $A_PASS)"
  run base_r$r $BENCH --pack barrier
  run bc_r$r $BENCH --pack barrier $BC
  if [ "$A_PASS" = "1" ]; then
    run treat_r$r $BENCH --pack continuous --light-epoch 0 $BC
  fi
done
status "DONE"
