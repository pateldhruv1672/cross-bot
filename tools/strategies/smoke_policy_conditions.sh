#!/bin/bash
# Pre-registered stage-0 SmolVLA smoke per S3/S4/S5 condition (docs/strategies/policy_PREREG.md, measure S).
# lerobot/smolvla_base, seed 0, 20 steps, batch 8, num_workers 4, default optimiser, no checkpoint, model discarded.
# Losses are NOT compared between conditions. Run only when cross-bot state/slots/spark_isaac is empty.
#   tools/strategies/smoke_policy_conditions.sh DATA_DIR OUT_DIR [CONDITION ...]
set -u
DATA=$1; OUT=$2; shift 2
CONDS=${*:-rgb_joint rgb_depth3 rgb_pointmap rgb_gripperframe rgb_mask}
LEROBOT=${LEROBOT_ENV:-$HOME/Dhruv/envs/lerobot}
mkdir -p $OUT
base='"observation.images.bird_eye": "observation.images.camera1", "observation.images.left_wrist": "observation.images.camera2", "observation.images.right_wrist": "observation.images.camera3"'
for C in $CONDS; do
  case $C in
    rgb_depth3) extra=', "observation.images.bird_eye_depth3": "observation.images.depth1", "observation.images.left_wrist_depth3": "observation.images.depth2", "observation.images.right_wrist_depth3": "observation.images.depth3"';;
    rgb_pointmap) extra=', "observation.images.bird_eye_pointmap": "observation.images.pointmap1", "observation.images.left_wrist_pointmap": "observation.images.pointmap2", "observation.images.right_wrist_pointmap": "observation.images.pointmap3"';;
    *) extra='';;
  esac
  echo "== $C $(date +%T) MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo)"
  ( while true; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' ') | $(awk '/MemAvailable/{print $2}' /proc/meminfo)"; sleep 2; done ) > $OUT/${C}_mon.log 2>&1 &
  MON=$!
  env -u PYTHONPATH /usr/bin/time -v timeout 1500 systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 \
    $LEROBOT/bin/lerobot-train --policy.path=lerobot/smolvla_base --policy.push_to_hub=false --policy.device=cuda \
    --dataset.repo_id=local/xarm-press-$C --dataset.root=$DATA/ds_$C --rename_map="{$base$extra}" \
    --output_dir=$OUT/run_$C --steps=20 --batch_size=8 --log_freq=5 --save_checkpoint=false --trackio.enable=false \
    --num_workers=4 --seed=0 > $OUT/$C.log 2>&1
  echo "exit $?"; kill $MON
  grep -oE 'step:[0-9]+ .*mem_gb:[0-9.]+' $OUT/$C.log
  grep -E 'Maximum resident|Elapsed \(wall|Exit status' $OUT/$C.log
  grep -iE "Traceback|Error" $OUT/$C.log | grep -v Warning | head -5
  rm -rf $OUT/run_$C
done
echo SMOKE_DONE $(date +%T)
