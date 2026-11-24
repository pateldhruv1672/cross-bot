#!/bin/bash
# Serve the RLC pi0.5 BEHAVIOR checkpoints (IliaLarchenko/behavior_submission) over websocket for the RoboHarness
# BEHAVIOR adapter. The server picks the checkpoint by the task_id the evaluator sends (checkpoint_2: tasks 0, 1, 16,
# 18, 22; checkpoint_1: task 5). GPU job: check `free -g` / nvidia-smi first; never alongside another training run.
#   tools/roboharness/serve_rlc.sh [port]
set -euo pipefail
PORT=${1:-8000}
CK=${RLC_CKPT_DIR:-$HOME/Dhruv/checkpoints/behavior_submission}
SOL=${RLC_REPO:-$HOME/Dhruv/third_party/behavior-1k-solution}
MAP=$(mktemp --suffix=.json)
cat > "$MAP" <<EOF
{"checkpoints": {"checkpoint_4": {"path": "$CK/checkpoint_4", "tasks": [40]},
 "checkpoint_3": {"path": "$CK/checkpoint_3", "tasks": [32,46,27,38,39,31,35,37,33,4,36,49,41]},
 "checkpoint_2": {"path": "$CK/checkpoint_2", "tasks": [1,45,0,16,12,9,18,20,21,22,30,7,8,17,26,43]},
 "checkpoint_1": {"path": "$CK/checkpoint_1", "tasks": [2,3,5,6,10,11,13,14,15,19,23,24,25,28,29,34,42,44,47,48]}}}
EOF
cd "$SOL"
exec uv run scripts/serve_b1k.py --port "$PORT" --task-checkpoint-mapping "$MAP" policy:checkpoint \
  --policy.config pi_behavior_b1k_fast --policy.dir "$CK/checkpoint_2"
