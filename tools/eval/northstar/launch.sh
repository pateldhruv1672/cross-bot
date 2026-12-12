#!/bin/bash
# North Star harness run on the Spark: tools/eval/northstar/launch.sh <run_dir> [extra multitable args]
# Gates: MemAvailable >= 25 GiB, real D00154 machine asset present, planner reachable. Never stops other jobs.
set -u
R=$(readlink -f "$1"); shift
cd "$(dirname "$(readlink -f "$0")")/../../.."      # the worktree this launcher belongs to
av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$av" -ge 25 ] || { echo "gate: MemAvailable ${av} GiB < 25" | tee $R/gate.txt; exit 3; }
[ -f envs/coffee_lab/assets/simready/espresso_visual/D00154/simready_usd/D00154.usd ] || ls envs/coffee_lab/assets/simready/espresso_visual/D00154 >/dev/null 2>&1 || { echo "gate: D00154 asset missing" | tee $R/gate.txt; exit 4; }
export CROSSBOT_TRAY_SUPPORT=flat_v2; unset CROSSBOT_MACHINE_POSE; export DISPLAY=${DISPLAY:-:1}
MODE=$(python3 -c "import json;print(json.load(open('$R/harness.json'))['mode'])")
HC="--harness-config $R/harness.json"; [ "$MODE" = C1 ] && HC=""     # C1 = scripted expert chain (collect.run_expert), no harness
NT=$(python3 -c "import json;print(len(json.load(open('$R/plan.json'))['tables']))")
echo "HEAD $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) tables=$NT avail=${av}GiB started=$(date -Is)" > $R/run_header.txt
./isaac.sh tools/datagen/multitable.py --stage batch --tables $NT --table-plan $R/plan.json --layouts docs/assets/tray_support/flat_v1/mt_check/layouts.json \
  --port 18735 --planner-host 100.104.2.79 --physics cpu --hold-s 2 --then-tray --open-cup --min-avail-gib 12 $HC --out $R "$@" > $R/isaac.log 2>&1
echo "EXIT $? $(date -Is)" >> $R/run_header.txt
