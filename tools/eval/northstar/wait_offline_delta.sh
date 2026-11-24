#!/bin/bash
# Waits for the act_s1_t25_delta checkpoint copied back from the laptop (queue_act_delta.py moves last.incoming to last
# only after the sha256 check), then runs the CPU-only offline check on the 10 skill-1 validation episodes under
# cpu_guard.sh (nice 19, 4 cores, no GPU, stops if MemAvailable < 30 GiB or WAM steps/s drops > 10%). Offline only.
set -u
C=~/Dhruv/train/cmp_v1/act_s1_t25_delta/checkpoints/last/pretrained_model; A=~/Dhruv/sim-eval/northstar/act_offline; W=~/Dhruv/wt/northstar
L=$A/s1_t25_delta_waiter.log; mkdir -p $A
log(){ echo "$(date -Is) $*" >> $L; }
log "waiting for $C/crossbot_action_space.json"
for i in $(seq 1 720); do [ -f $C/crossbot_action_space.json ] && break; sleep 60; done
[ -f $C/crossbot_action_space.json ] || { log "checkpoint not there after 12 h; stop"; exit 1; }
log "checkpoint present: $(grep -o '"target": "[a-z_]*"' $C/crossbot_action_space.json)"
for i in $(seq 1 240); do av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ $av -ge 32 ] && break; [ $((i % 10)) -eq 1 ] && log "MemAvailable ${av}GiB < 32, waiting"; sleep 60; done
cd $W
HF_HUB_OFFLINE=1 tools/eval/northstar/cpu_guard.sh $A/s1_t25_delta_val.log ~/Dhruv/envs/lerobot/bin/python tools/eval/northstar/offline_act_check.py \
  --ckpt $C --root ~/Dhruv/data/crossbot-serve100-rgb-train --skill 1 --stride 5 --out $A/s1_t25_delta_val.json
log "offline check exit $? ; $(tail -1 $A/s1_t25_delta_val.log | cut -c1-300)"
