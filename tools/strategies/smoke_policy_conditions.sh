#!/bin/bash
# Pre-registered stage-0 SmolVLA smoke per S3/S4/S5 condition (docs/strategies/policy_PREREG.md, measure S; amendment A1).
# lerobot/smolvla_base, seed 0, 20 steps, batch 8, num_workers 4, default optimiser, no checkpoint, model discarded.
# Losses are NOT compared between conditions. Run only when cross-bot state/slots/spark_isaac is claimed by this owner.
#   tools/strategies/smoke_policy_conditions.sh DATA_DIR OUT_DIR [CONDITION ...]
# A1: the policy's input/output features are set EXPLICITLY from the condition (images incl. depth3/pointmap, state and
# action dims). Without this, --policy.path keeps the pretrained features (3 cameras, state 6, action 6) and silently
# ignores extra image inputs. After each run the logged config is checked; a mismatch fails the condition (exit 3).
set -u
DATA=$1; OUT=$2; shift 2
CONDS=${*:-rgb_joint rgb_depth3 rgb_pointmap rgb_gripperframe rgb_mask}
LEROBOT=${LEROBOT_ENV:-$HOME/Dhruv/envs/lerobot}
mkdir -p $OUT
IMG='{"type": "VISUAL", "shape": [3, 480, 848]}'
base='"observation.images.bird_eye": "observation.images.camera1", "observation.images.left_wrist": "observation.images.camera2", "observation.images.right_wrist": "observation.images.camera3"'
rc_all=0
for C in $CONDS; do
  extra=''; xin=''; xkeys=''
  case $C in
    rgb_depth3|rgb_pointmap)
      s=${C#rgb_}; n=$([ $s = depth3 ] && echo depth || echo pointmap); suf=$([ $s = depth3 ] && echo depth3 || echo pointmap)
      extra=", \"observation.images.bird_eye_$suf\": \"observation.images.${n}1\", \"observation.images.left_wrist_$suf\": \"observation.images.${n}2\", \"observation.images.right_wrist_$suf\": \"observation.images.${n}3\""
      xin=", \"observation.images.${n}1\": $IMG, \"observation.images.${n}2\": $IMG, \"observation.images.${n}3\": $IMG"; xkeys="${n}1 ${n}2 ${n}3";;
  esac
  if [ $C = rgb_gripperframe ]; then SD=20; AD=14; else SD=16; AD=16; fi
  INF="{\"observation.images.camera1\": $IMG, \"observation.images.camera2\": $IMG, \"observation.images.camera3\": $IMG$xin, \"observation.state\": {\"type\": \"STATE\", \"shape\": [$SD]}}"
  OUTF="{\"action\": {\"type\": \"ACTION\", \"shape\": [$AD]}}"
  echo "== $C $(date +%T) MemAvailable_kB $(awk '/MemAvailable/{print $2}' /proc/meminfo) state=$SD action=$AD extra=[$xkeys]"
  ( while true; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' ') | $(awk '/MemAvailable/{print $2}' /proc/meminfo)"; sleep 2; done ) > $OUT/${C}_mon.log 2>&1 &
  MON=$!
  env -u PYTHONPATH /usr/bin/time -v timeout 1500 systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 \
    $LEROBOT/bin/lerobot-train --policy.path=lerobot/smolvla_base --policy.push_to_hub=false --policy.device=cuda \
    --dataset.repo_id=local/xarm-press-$C --dataset.root=$DATA/ds_$C --rename_map="{$base$extra}" \
    --policy.input_features="$INF" --policy.output_features="$OUTF" \
    --output_dir=$OUT/run_$C --steps=20 --batch_size=8 --log_freq=5 --save_checkpoint=false --trackio.enable=false \
    --num_workers=4 --seed=0 > $OUT/$C.log 2>&1
  rc=$?; echo "exit $rc"; kill $MON
  # fail closed: the config the policy was built with must list every condition input and the right dims
  ok=1
  for k in camera1 camera2 camera3 $xkeys; do grep -q "'observation.images.$k': {'shape'" $OUT/$C.log || { echo "CHECK FAIL: $k not in policy input_features"; ok=0; }; done
  python3 - "$OUT/$C.log" $SD $AD << 'EOF' || ok=0
import re, sys
t = open(sys.argv[1]).read(); sd, ad = sys.argv[2], sys.argv[3]
st = re.search(r"'observation\.state': \{'shape': \[(\d+)", t); ac = re.search(r"'output_features': \{'action': \{'shape': \[(\d+)", t)
got = (st.group(1) if st else None, ac.group(1) if ac else None)
print("config state/action dims", got)
sys.exit(0 if got == (sd, ad) else 1)
EOF
  grep -oE 'step:[0-9]+ .*mem_gb:[0-9.]+' $OUT/$C.log
  grep -oE 'loss:[^ ]+|grdn:[^ ]+' $OUT/$C.log | grep -iE 'nan|inf' && { echo "CHECK FAIL: non-finite loss/grad"; ok=0; }
  [ $(grep -cE 'step:20 ' $OUT/$C.log) -ge 1 ] || { echo "CHECK FAIL: step 20 not reached"; ok=0; }
  grep -E 'Maximum resident|Elapsed \(wall|Exit status' $OUT/$C.log
  grep -iE "Traceback|Error" $OUT/$C.log | grep -v Warning | head -5
  [ $rc -eq 0 ] && [ $ok -eq 1 ] && echo "CONDITION_PASS $C" || { echo "CONDITION_FAIL $C"; rc_all=3; }
  rm -rf $OUT/run_$C
done
echo SMOKE_DONE $(date +%T)
exit $rc_all
