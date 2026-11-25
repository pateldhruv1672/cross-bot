#!/bin/bash
# Stop pi05-lora60-5k right after checkpoint 004000 is fully saved AND its validation loss is logged (Dhruv 2026-11-25 12:59).
D=~/Dhruv/train/cmp_v1/pi05_lora60; L=$D/train5k.log; C=$D/run5k/checkpoints; W=$D/stop_at_4000.log
echo "$(date -Is) armed" >> $W
for i in $(seq 1 600); do
  if ! systemctl --user is-active -q pi05-lora60-5k; then echo "$(date -Is) unit already inactive, nothing to do" >> $W; exit 0; fi
  if [ "$(readlink $C/last)" = "004000" ] && tr '\r' '\n' < $L | grep -q 'step 4000: eval_loss'; then
    sleep 90
    echo "$(date -Is) last=$(readlink $C/last) $(tr '\r' '\n' < $L | grep -o 'step 4000: eval_loss=[0-9.]*' | tail -1); stopping" >> $W
    ls -la $C/004000/pretrained_model >> $W
    systemctl --user stop pi05-lora60-5k; echo "$(date -Is) stopped: $(systemctl --user is-active pi05-lora60-5k)" >> $W; exit 0
  fi
  sleep 30
done
echo "$(date -Is) timeout, not stopped" >> $W
