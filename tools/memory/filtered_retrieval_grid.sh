#!/usr/bin/env bash
# filtered retrieval grid (#11) on this workstream's disposable Neo4j (memory: 7690). Usage: OUT=... tools/memory/filtered_retrieval_grid.sh
set -u
cd "$(dirname "$0")/../.."
export CROSSBOT_NEO4J_TEST_ENV=${CROSSBOT_NEO4J_TEST_ENV:-$HOME/.config/crossbot/crossbot-neo4j-test-memory.env}
PY="env -u PYTHONPATH $HOME/Dhruv/xarm_bimanual/.venv_crossbot/bin/python"
OUT=${OUT:-runs/memory/filtered_retrieval_$(date +%Y%m%d_%H%M)}; mkdir -p $OUT; echo "OUT=$OUT"
{ git log -1 --format='code %H'; git status --porcelain | sed 's/^/dirty /'; } > $OUT/revisions.txt
for cfg in ${SIZES:-"417 0.1" "1300 0.1" "3859 0.1"}; do
  set -- $cfg
  echo "=== size=$1 share=$2 $(date +%T) MemAvailable=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)G"
  $PY tools/memory/filtered_retrieval_bench.py build --size $1 --share $2 || { echo BUILD_FAIL; continue; }
  cp ~/.cache/crossbot_filtered_retrieval_state.json $OUT/state_$1_$2.json
  $PY tools/memory/filtered_retrieval_bench.py measure --out $OUT --per-type ${PER_TYPE:-20} || echo MEASURE_FAIL
done
$PY tools/memory/filtered_retrieval_bench.py report --out $OUT > /dev/null && echo REPORT_OK
echo GRID_DONE $(date +%T)
