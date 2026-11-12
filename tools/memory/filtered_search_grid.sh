#!/usr/bin/env bash
# filtered-search grid (#11): before (main checkout, no ns indexes) vs after (worktree) on identical DB states
set -u
cd ~/Dhruv/wt/memory-filtered-vector
export CROSSBOT_NEO4J_TEST_ENV=$HOME/.config/crossbot/crossbot-neo4j-test-memory.env
PY=~/Dhruv/xarm_bimanual/.venv_crossbot/bin/python; OUT=${OUT:-runs/memory/filtered_search_$(date +%Y%m%d_%H%M)}
mkdir -p $OUT; echo "OUT=$OUT"; git log -1 --format='after base %H' > $OUT/revisions.txt; git -C ~/Dhruv/xarm_bimanual log -1 --format='before %H' >> $OUT/revisions.txt
for cfg in "417 1.0" "417 0.1" "417 0.01" "1300 1.0" "1300 0.1" "1300 0.01" "3859 1.0" "3859 0.1"; do
  set -- $cfg
  echo "=== size=$1 share=$2 $(date +%T) MemAvailable=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)G"
  PYTHONPATH=$HOME/Dhruv/xarm_bimanual $PY tools/memory/filtered_search_bench.py build --size $1 --share $2 || { echo BUILD_FAIL; continue; }
  cp ~/.cache/crossbot_filtered_bench_state.json $OUT/state_$1_$2.json
  PYTHONPATH=$HOME/Dhruv/xarm_bimanual $PY tools/memory/filtered_search_bench.py measure --label before --out $OUT --drop-ns-indexes || echo MEASURE_BEFORE_FAIL
  PYTHONPATH=$PWD $PY tools/memory/filtered_search_bench.py measure --label after --out $OUT || echo MEASURE_AFTER_FAIL
done
PYTHONPATH=$PWD $PY tools/memory/filtered_search_bench.py crossover --out $OUT || echo CROSSOVER_FAIL
echo GRID_DONE $(date +%T)
