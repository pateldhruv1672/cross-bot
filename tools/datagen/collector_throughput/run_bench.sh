#!/bin/bash
# One collector-throughput benchmark/probe run on the Spark (docs/assets/collector_throughput/PREREG.md).
# Usage: run_bench.sh <out_dir> <planner_port> <isaac_mem_cap> -- <multitable.py args...>
# Preconditions it checks (refuses otherwise): MemAvailable >= 30 GiB, no other Isaac (python.sh/kit) process of this user,
# planner port free. It starts its OWN cuRobo on <planner_port> (never 18733/18751), launches Isaac in a systemd scope
# with MemoryMax=<cap> and MemorySwapMax=0, and stops its planner afterwards. The caller claims/releases spark_isaac.
set -u
cd "$(dirname "$0")/../../.."
OUT=$1; PORT=$2; CAP=$3; shift 3; [ "$1" = "--" ] && shift
[ -d envs/coffee_lab/assets/simready/espresso_visual ] || { echo "REFUSING: envs/coffee_lab/assets/simready/espresso_visual missing (procedural proxy machine would be used)"; exit 3; }
case $PORT in 18733|18751|7687) echo "REFUSING reserved port $PORT"; exit 3;; esac
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
MIN_LAUNCH_GIB=${MIN_LAUNCH_GIB:-42}     # PREREG amendment 1: 33 GiB at launch fell to 12.4 GiB during Kit start-up
[ "$avail" -lt "$MIN_LAUNCH_GIB" ] && { echo "REFUSING: MemAvailable ${avail} GiB < ${MIN_LAUNCH_GIB}"; exit 3; }
if pgrep -u "$(id -u)" -f 'IsaacSim/_build/.*/kit/(kit|python)|python.sh tools/' >/dev/null; then echo "REFUSING: another Isaac process is running"; pgrep -a -u "$(id -u)" -f 'IsaacSim/_build/.*/kit/(kit|python)|python.sh tools/' | cut -c1-200; exit 3; fi
ss -ltn | grep -q ":$PORT " && { echo "REFUSING: port $PORT in use"; exit 3; }
mkdir -p "$OUT"
python3 -c "import json,time,sys; json.dump({'t_launch': time.time(), 'argv': sys.argv[1:], 'port': $PORT, 'cap': '$CAP', 'swap_used_kib': int([l for l in open('/proc/meminfo') if l.startswith('SwapTotal')][0].split()[1]) - int([l for l in open('/proc/meminfo') if l.startswith('SwapFree')][0].split()[1])}, open('$OUT/launch.json','w'))" "$@"
tools/datagen/run_planner.sh $PORT 14G > "$OUT/planner.log" 2>&1 &
PL=$!
for i in $(seq 1 180); do grep -q CUROBO_SERVICE_READY "$OUT/planner.log" && break; sleep 2; done
grep -q CUROBO_SERVICE_READY "$OUT/planner.log" || { echo "planner did not start"; pkill -P $PL; kill $PL; exit 4; }
SW0=$(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print t-f}' /proc/meminfo)
( while sleep 10; do      # stop rules: swap growth > 0.5 GiB over launch, MemAvailable < 12 GiB -> stop OUR Isaac only
    sw=$(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print t-f}' /proc/meminfo); av=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
    echo "$(date +%s) swap_kib=$sw avail_kib=$av" >> "$OUT/watch.log"
    if [ $((sw - SW0)) -gt 524288 ] || [ "$av" -lt 12582912 ]; then echo "STOP RULE swap_growth_kib=$((sw - SW0)) avail_kib=$av" >> "$OUT/watch.log"
      pkill -INT -f -- "--out $OUT" ; sleep 20; pkill -KILL -f -- "--out $OUT"; break; fi
  done ) &
WATCH=$!
systemd-run --user --scope -q -p MemoryMax=$CAP -p MemorySwapMax=0 ./isaac.sh tools/datagen/multitable.py --port $PORT --out "$OUT" "$@" > "$OUT/isaac.log" 2>&1
RC=$?
kill $WATCH 2>/dev/null
PPID_PL=$(pgrep -f "curobo_service --port $PORT " | head -1)
[ -n "$PPID_PL" ] && kill $PPID_PL; sleep 2; pkill -f "curobo_service --port $PORT " 2>/dev/null
echo "{\"isaac_exit\": $RC}" > "$OUT/exit.json"; echo "isaac exit $RC"
