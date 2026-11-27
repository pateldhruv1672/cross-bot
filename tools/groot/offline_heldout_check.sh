#!/bin/bash
# STAGED (do not run while another training job holds cross-bot sparkTrainClaim). Offline action-error check of the GR00T
# N1.7 cup-to-spout checkpoint on the 19 held-out episodes (tools/groot/data/heldout_manifest_v1.json), on the DGX Spark GPU.
# Usage: tools/groot/offline_heldout_check.sh <checkpoint dir> <held-out dataset dir> <out dir> [execution_horizon=8]
# Gates: MemAvailable >= 20 GiB, no other training process. Uses the training statistics stored in the checkpoint;
# the dataset's meta/stats.json is a copy of the training statistics (loader requirement), never refit.
set -u
CK=$1; DS=$2; OUT=$3; EH=${4:-8}; mkdir -p "$OUT"
av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$av" -ge 20 ] || { echo "gate: MemAvailable ${av} GiB < 20" | tee "$OUT/gate.txt"; exit 3; }
pgrep -f '[l]aunch_finetune|[l]erobot-train|[t]rain_lora' >/dev/null && { echo "gate: a training process is running" | tee "$OUT/gate.txt"; exit 4; }
W=$(cd "$(dirname "$0")/../.." && pwd)
# normalisation-statistics guard: the checkpoint's statistics must equal the committed training statistics
python3 -c "
import json, sys; sys.path.insert(0, '$W/tools/eval'); import groot_server as g
r = g.stats_check('$CK', '$W/tools/groot/data/train_meta'); json.dump(r, open('$OUT/stats_check.json', 'w'), indent=1); print(json.dumps(r)); sys.exit(0 if r['ok'] else 9)
" || { echo "gate: checkpoint statistics differ from tools/groot/data/train_meta (see stats_check.json); not run" | tee "$OUT/gate.txt"; exit 9; }
G=$HOME/Dhruv/third_party/Isaac-GR00T
cd $G && source .venv/bin/activate && source scripts/activate_spark.sh >/dev/null
export LD_LIBRARY_PATH=$HOME/Dhruv/envs/nvpl/root/usr/lib/aarch64-linux-gnu:$LD_LIBRARY_PATH
export PYTHONPATH=$HOME/Dhruv/third_party/Isaac-GR00T-708617f
# episodes whose videos failed the conversion checks (e.g. run 179: bird-eye camera black in the source recording) are skipped
IDS=$(python3 -c "
import json; c=json.load(open('$DS/meta/crossbot_heldout_checks.json')); n=c['summary']['episodes']
bad={v['episode_index'] for v in c['videos'] if not v.get('ok')}; print(' '.join(str(i) for i in range(n) if i not in bad))")
N=$(echo $IDS | wc -w); echo "skipped (failed video checks): $(python3 -c "
import json; c=json.load(open('$DS/meta/crossbot_heldout_checks.json')); print(sorted({(v['episode_index'], v['run'], v['cam']) for v in c['videos'] if not v.get('ok')}))")" > "$OUT/skipped.txt"
echo "checkpoint=$CK dataset=$DS episodes=$N execution_horizon=$EH repo=$(git -C $W rev-parse HEAD) started=$(date -Is)" > "$OUT/header.txt"
python $PYTHONPATH/gr00t/eval/open_loop_eval.py --dataset-path "$DS" --embodiment-tag NEW_EMBODIMENT --model-path "$CK" \
  --traj-ids $IDS --execution-horizon "$EH" --steps 1000 --save-plot-path "$OUT/plots" > "$OUT/open_loop_eval.log" 2>&1
echo "EXIT $? $(date -Is)" >> "$OUT/header.txt"
grep -E "MSE for trajectory|Average M" "$OUT/open_loop_eval.log" > "$OUT/summary.txt"
