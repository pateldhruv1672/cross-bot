#!/bin/bash
# CPU-only job guard (coordinator rules 2026-11-24 10:39): runs "$@" under nice 19 on 4 cores with no GPU, and kills it if
# MemAvailable < 30 GiB or the LiLa-WAM trainer's steps/s falls > 10% below its baseline (median of the last 5 logged values
# before launch). Usage: cpu_guard.sh <log> <cmd...>
LOG=$1; shift
MET=$(ls -td ~/Dhruv/wam/runs/*/ | head -1)metrics.jsonl
# the steps/s rule applies only while a trainer is writing metrics (file updated in the last 10 min)
ACTIVE=0; [ -f "$MET" ] && [ $(( $(date +%s) - $(stat -c %Y "$MET") )) -lt 600 ] && ACTIVE=1
base=$(tail -5 $MET | python3 -c "import sys,json,statistics as s;print(s.median([json.loads(l)['steps_per_s'] for l in sys.stdin if 'steps_per_s' in l]))")
echo "$(date -Is) guard start trainer_active=$ACTIVE base_steps_per_s=$base metrics=$MET" >> $LOG.guard
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice -n 19 taskset -c 16-19 "$@" > $LOG 2>&1 &
P=$!; bad=0
while kill -0 $P 2>/dev/null; do
  sleep 20
  av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  # latest steps/s from an interval inside one epoch (the trainer's own epoch-boundary validation/checkpoint dips are excluded)
  cur=$(tail -6 $MET | python3 -c "
import sys,json
L=[json.loads(l) for l in sys.stdin]; v=[b['steps_per_s'] for a,b in zip(L,L[1:]) if 'steps_per_s' in b and 'steps_per_s' in a and a.get('epoch')==b.get('epoch')]
print(v[-1] if v else 0)")
  echo "$(date -Is) avail=${av}GiB wam_steps_per_s=$cur" >> $LOG.guard
  if [ $ACTIVE -eq 1 ] && python3 -c "import sys;sys.exit(0 if $cur < 0.9*$base and $cur > 0 else 1)"; then bad=$((bad+1)); else bad=0; fi
  if [ "$av" -lt 30 ] || [ "${bad:-0}" -ge 2 ]; then
    echo "$(date -Is) STOP: avail=${av} cur=$cur base=$base" >> $LOG.guard; kill $P; sleep 2; kill -9 $P 2>/dev/null; exit 3
  fi
done
wait $P; echo "$(date -Is) exit $?" >> $LOG.guard
