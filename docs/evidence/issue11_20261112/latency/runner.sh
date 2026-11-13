#!/usr/bin/env bash
# issue #11 latency runner: $1=size $2=share $3=phase(build|before|after) ; OUT dir fixed
set -u
SIZE=$1; SHARE=$2; PHASE=$3
OUT=$HOME/Dhruv/review-logs/issue11-latency; mkdir -p $OUT
export CROSSBOT_NEO4J_TEST_ENV=$HOME/.config/crossbot/crossbot-neo4j-test-memory.env
export CROSSBOT_BENCH_STATE=$OUT/state_$SIZE.json
PYB="env -u PYTHONPATH $HOME/Dhruv/xarm_bimanual/.venv_crossbot/bin/python"
case $PHASE in
  build|before) DIR=$HOME/Dhruv/prep/issue11-before ;;
  after) DIR=$HOME/Dhruv/wt/memory-issue11 ;;
esac
cd $DIR
echo "=== $(date +%T) size=$SIZE share=$SHARE phase=$PHASE dir=$DIR code=$(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l) harness=$(sha256sum tools/memory/filtered_retrieval_bench.py | cut -c1-16) MemAvailable=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)G"
RUN="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 -p CPUQuota=400%"
if [ $PHASE = build ]; then
  # start every build from the before-code schema: drop the full-text indexes (an after run migrates them)
  $PYB -c "import os,sys; sys.path.insert(0,os.getcwd()); from crossbot.memory.testdb import open_test_store as o; s=o(); [s.run(f'DROP INDEX {n} IF EXISTS') for n in ('crossbot_fact_text','crossbot_entity_text')]; print('ft indexes dropped')"
  /usr/bin/time -v $RUN $PYB tools/memory/filtered_retrieval_bench.py build --size $SIZE --share $SHARE 2>&1 | grep -v '^\s' ; echo "BUILD_EXIT ${PIPESTATUS[0]}"
else
  export CROSSBOT_BENCH_CODE=$PHASE
  $RUN $PYB tools/memory/filtered_retrieval_bench.py measure --out $OUT/rows_$SIZE --per-type 8 --retrievers graph,vector,bm25,temporal,hybrid; echo "MEASURE_EXIT $?"
fi
echo "DONE $(date +%T)"
