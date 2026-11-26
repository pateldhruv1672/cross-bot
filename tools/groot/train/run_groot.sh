#!/bin/bash
# GR00T N1.7 xArm cup-to-spout selective fine-tune launcher.
# Usage: run_groot.sh <out_dir> <max_steps> <save_steps> <per_step_batch> <grad_accum> <workers>
# Memory guard: if MemAvailable < GUARD_GIB (default 12) the training process tree is killed (protects shared services).
set -uo pipefail
OUT="$1"; STEPS="$2"; SAVE="$3"; BS="$4"; ACC="$5"; NW="$6"; GUARD_GIB="${GUARD_GIB:-12}"
SPD=/home/digital-twin-admin/Dhruv/groot/xarm_c2s_v1
cd /home/digital-twin-admin/Dhruv/third_party/Isaac-GR00T
source .venv/bin/activate
source scripts/activate_spark.sh >/dev/null
export LD_LIBRARY_PATH=$HOME/Dhruv/envs/nvpl/root/usr/lib/aarch64-linux-gnu:$LD_LIBRARY_PATH
export PYTHONPATH=$HOME/Dhruv/third_party/Isaac-GR00T-708617f
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
python $SPD/ds/cuda_first.py $PYTHONPATH/gr00t/experiment/launch_finetune.py \
  --base-model-path /home/digital-twin-admin/.cache/huggingface/hub/models--nvidia--GR00T-N1.7-3B/snapshots/373d34e2723d928870157d07dc216a19a624b5bb \
  --dataset-path $SPD/ds/train \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path $SPD/ds/crossbot_xarm_c2s_config.py \
  --num-gpus 1 --global-batch-size "$BS" --gradient-accumulation-steps "$ACC" --learning-rate 1e-4 \
  --max-steps "$STEPS" --save-steps "$SAVE" --save-total-limit 10 \
  --dataloader-num-workers "$NW" ${EXTRA_ARGS:-} \
  --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
  --output-dir "$OUT" --experiment-name "$(basename $OUT)" &
TRAIN=$!
echo "TRAIN_PID $TRAIN $(date +%s)" >> "$OUT/status.txt"
while kill -0 $TRAIN 2>/dev/null; do
  AV=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  RSS=$(ps -o rss= --ppid $TRAIN -p $TRAIN 2>/dev/null | awk '{s+=$1} END {print int(s/1048576)}')
  echo "$(date +%s) $AV $RSS" >> "$OUT/mem.log"
  if [ "$AV" -lt "$GUARD_GIB" ]; then
    echo "GUARD_KILL $(date +%s) MemAvailable=${AV}GiB" >> "$OUT/status.txt"
    pkill -9 -P $TRAIN; kill -9 $TRAIN; break
  fi
  sleep 1
done
wait $TRAIN; RC=$?
echo "EXIT rc=$RC $(date +%s)" >> "$OUT/status.txt"
