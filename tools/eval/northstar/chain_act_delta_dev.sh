#!/bin/bash
# After the act_s1_t25_delta offline check has written its JSON, run ACT delta closed-loop S1 stage-isolated on the same
# 15 DEVELOPMENT scenes as dev_c3_lila_s1 (protocol v1 C2, planner :18736, one Isaac at a time, 25 GiB gate).
set -u
A=~/Dhruv/sim-eval/northstar/act_offline/s1_t25_delta_val.json; N=~/Dhruv/sim-eval/northstar
for i in $(seq 1 600); do [ -f $A ] && break; sleep 60; done
[ -f $A ] || { echo "$(date -Is) offline check output missing after 10 h" >> $N/act_delta_chain.log; exit 1; }
while systemctl --user is-active -q ns-lila-s1-dev; do sleep 60; done
echo "$(date -Is) offline check present; starting dev_c2_act_s1_t25_delta" >> $N/act_delta_chain.log
exec ~/Dhruv/wt/northstar/tools/eval/northstar/run_policy_dev.sh $N/dev_c2_act_s1_t25_delta "60001,60004,60006,60007,60018;60021,60029,60035,60036,60040;60000,60002,60003,60008,60012" $N/act_delta_server_env.sh "--mode C2 --enable act.s1_delta --force S1=act.s1_delta --stop-after S1"
