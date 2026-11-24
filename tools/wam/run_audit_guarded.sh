#!/bin/bash
# run the CPU audit niced on 4 cores; kill it if the trainer's steps/s drops >10% below the pre-audit baseline
R=~/Dhruv/wam/runs/lila_xarm_serve100_t25_v1; OUT=~/Dhruv/wam/logs/audit_action_path_$2.log
AV=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$AV" -ge 32 ] || { echo "MemAvailable ${AV} < 32, not starting"; exit 1; }
sps() { python3 -c "
import json;S=[json.loads(l) for l in open('$R/metrics.jsonl') if l.startswith('{') and '\"loss\"' in l]
v=[s['steps_per_s'] for s in S[-$1:]];print(sorted(v)[len(v)//2])"; }
BASE=$(sps 8); N0=$(grep -c '"loss"' $R/metrics.jsonl); echo "baseline steps/s $BASE"
cd ~/Dhruv/wt/wam
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice -n 19 taskset -c 16-19 \
  ~/Dhruv/wam/venv-cu132/bin/python tools/wam/audit_action_path.py $R $1 ${3:-32} > $OUT 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do
  sleep 20
  N=$(grep -c '"loss"' $R/metrics.jsonl)
  if [ $N -gt $N0 ]; then
    CUR=$(python3 -c "import json;S=[json.loads(l) for l in open('$R/metrics.jsonl') if l.startswith('{') and '\"loss\"' in l];print(S[-1]['steps_per_s'])")
    if python3 -c "import sys;sys.exit(0 if $CUR < 0.9*$BASE else 1)"; then echo "trainer slowed to $CUR (<0.9x $BASE): stopping audit"; kill $P; fi
    echo "trainer steps/s $CUR"; N0=$N
  fi
  AV=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$AV" -lt 30 ] && { echo "MemAvailable $AV < 30: stopping audit"; kill $P; }
done
grep -E 'AUDIT|Error|Traceback' $OUT | cut -c1-3000
