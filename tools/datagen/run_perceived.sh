#!/usr/bin/env bash
# Perceived-input coffee chain (ArUco + SAM 3 + cuRobo) on one training scene, visible on DISPLAY=:1.
# Usage: tools/datagen/run_perceived.sh <scene index> [oracle]
#   perceived (default): goals from the robot's own cameras (machine-top tags via arm A's wrist look, bird-eye tags
#   for handover coaster and tray, SAM 3 + depth for the cup); simulator truth only scores the stages.
#   oracle: same chain on privileged simulator inputs, for comparison.
# Needs: SAM 3 server on :18741 (key ~/.config/crossbot/sam3_server.key), cuRobo planner 100.104.2.79:18735,
# envs/coffee_lab/assets/simready/espresso_visual present. Output: ~/Dhruv/sim-eval/aruco/run_<mode>_<scene>_<time>.
set -euo pipefail
SCENE=${1:?scene index, e.g. 788}; MODE=${2:-perceived}
cd "$(dirname "$0")/../.."
[ -d envs/coffee_lab/assets/simready/espresso_visual ] || { echo "missing espresso_visual asset (box proxy would be built)"; exit 2; }
OUT=${OUT:-$HOME/Dhruv/sim-eval/aruco/run_${MODE}_${SCENE}_$(date +%m%d_%H%M%S)}; mkdir -p "$OUT"
python3 - "$SCENE" "$OUT/plan.json" <<'EOF'
import json, sys
fix = {"grip_until_settled": True, "grip_hold_margin": 0.1, "approach_plans": 5, "approach_ok_sum_deg": 450, "retreat_retry": True,
       "clear_arm_a": True, "plan_retry": 3, "lift_slowdown": 3.0, "descend_fallback": True, "place_extra_dz": 0.004, "place_yaw_retry": True}
row = {"layout": "L0", "task": "cup_place", "variant": "make_coffee", "index": int(sys.argv[1]), "fill": None, "scale": 1.0, "fix": fix,
       "label": "scene " + sys.argv[1], "role": "real"}
json.dump({"batch": 0, "tables": [row]}, open(sys.argv[2], "w"), indent=1)
EOF
echo "HEAD $(git rev-parse HEAD) dirty=$(git status --porcelain | grep -c . || true) mode=$MODE started=$(date -Iseconds)" > "$OUT/run_header.txt"
export CROSSBOT_TRAY_SUPPORT=flat_v2 DISPLAY=${DISPLAY:-:1} CROSSBOT_FIDUCIALS=1
[ "$MODE" = perceived ] && export CROSSBOT_PERCEIVED=1
# recording stays ON: with --no-record the RTX camera sensors stop being consumed and leak CUDA interop fds until Isaac crashes
./isaac.sh tools/datagen/multitable.py --stage batch --tables 1 --table-plan "$OUT/plan.json" \
  --layouts docs/assets/tray_support/flat_v1/mt_check/layouts.json --port 18735 --planner-host 100.104.2.79 \
  --physics cpu --then-tray --open-cup --max-ticks ${MAX_TICKS:-72000} --out "$OUT" 2>&1 | tee "$OUT/isaac.log"
python3 - "$OUT" <<'EOF'
import json, glob, sys
for f in glob.glob(sys.argv[1] + "/batch_000/summary.json"):
    s = json.load(open(f))
    for e in (s.get("episodes") or s.get("tables") or [s]):
        r = e.get("result", e)
        print("SUCCESS", r.get("success"), "FAILURE", r.get("failure"))
        for st in r.get("stages", []): print("  ", st.get("stage"), st.get("ok"), st.get("failure"))
EOF
echo "output: $OUT"
