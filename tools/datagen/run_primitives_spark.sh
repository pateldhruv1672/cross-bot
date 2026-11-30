#!/usr/bin/env bash
# Generic xArm station primitives (look / pick / place / press) in Isaac Sim on the DGX Spark (port of
# tools/datagen/run_primitives_laptop.ps1). The station waits for primitive calls in <out>/live/station/cmd (send them with
# tools/e2e/drive_primitives.py or the xArm team agent through the live bridge). Services are local on the Spark: cuRobo
# planner 100.104.2.79:<port> (single-client: check it with `ss -ltn`, never a raw connect), Cosmos-Reason2 127.0.0.1:8001,
# SAM 3 127.0.0.1:18741, disposable memory Neo4j 127.0.0.1:7731; keys in ~/.config/crossbot. Claim
# cross-bot/state/parallelRun/sparkIsaacClaim before launching (one Isaac process on the Spark at a time).
# usage: tools/datagen/run_primitives_spark.sh [-s scene] [-n name] [-p port] [-m max_ticks] [-t g1_flat|fixture_v1] [-o out_root]
set -u
SCENE=788; NAME=""; PORT=18735; MAXTICKS=400000; TRAY=g1_flat; OUT_ROOT="$HOME/Dhruv/sim-eval/xarm-prims"
while getopts "s:n:p:m:t:o:" a; do case $a in s) SCENE=$OPTARG;; n) NAME=$OPTARG;; p) PORT=$OPTARG;; m) MAXTICKS=$OPTARG;; t) TRAY=$OPTARG;; o) OUT_ROOT=$OPTARG;; *) exit 64;; esac; done
cd "$(dirname "$(dirname "$(dirname "$(readlink -f "$0")")")")" || exit 2
ISAAC_PY="${ISAAC_PY:-$HOME/Dhruv/IsaacSim/_build/linux-aarch64/release/python.sh}"
[ -d envs/coffee_lab/assets/simready/espresso_visual ] || { echo "missing espresso_visual asset (box proxy would be built)"; exit 2; }
CACHE="${CROSSBOT_ASSET_CACHE:-$HOME/Dhruv/asset_cache/palatial}"
[ -f "$CACHE/D00864_derived/D00864_cup_open.usd" ] || { echo "missing $CACHE/D00864_derived/D00864_cup_open.usd"; exit 2; }
ss -ltn | grep -q "100.104.2.79:$PORT " || { echo "cuRobo planner :$PORT not listening (ss)"; exit 3; }
for p in 8001 18741 7731; do ss -ltn | grep -q "127.0.0.1:$p " || { echo "local service :$p not listening (ss)"; exit 3; }; done
[ -n "$NAME" ] || NAME="prims_${SCENE}_$(date +%m%d_%H%M%S)"
OUT="$OUT_ROOT/$NAME"; mkdir -p "$OUT/live/station"
FIX='{"grip_until_settled": true, "grip_hold_margin": 0.1, "approach_plans": 5, "approach_ok_sum_deg": 450, "retreat_retry": true, "clear_arm_a": true, "plan_retry": 3, "lift_slowdown": 3.0, "descend_fallback": true, "place_extra_dz": 0.004, "place_yaw_retry": true, "travel_cap_deg": 450, "ik_rank_approach": true, "insert_slowdown": 3.0, "j7_travel_cap_deg": 360}'
printf '%s' "{\"batch\": 0, \"tables\": [{\"layout\": \"L0\", \"task\": \"cup_place\", \"variant\": \"make_coffee\", \"index\": $SCENE, \"fill\": null, \"scale\": 1.0, \"fix\": $FIX, \"label\": \"scene $SCENE\", \"role\": \"real\"}]}" > "$OUT/plan.json"
echo "HEAD $(git rev-parse HEAD) dirty=$(git status --porcelain | grep -vc '^?? .autopush-skip$') scene=$SCENE tray=$TRAY mode=primitives host=$(hostname) cache=$CACHE setup=${CROSSBOT_SETUP:-setup.json} tray_pose=${CROSSBOT_TRAY_POSE:-sampled} port=$PORT started=$(date -Iseconds)" > "$OUT/run_header.txt"
export CROSSBOT_XARM_TRAY=$TRAY      # g1_flat = G1 FLAT_TRAY (Dhruv 2026-11-26); fixture_v1 = labelled baseline
export CROSSBOT_ASSET_CACHE="$CACHE"
export PYTHONUNBUFFERED=1 CROSSBOT_TRAY_SUPPORT=flat_v2 CROSSBOT_FIDUCIALS=1 CROSSBOT_PERCEIVED=1
export CROSSBOT_PRIMITIVES=1 CROSSBOT_LIVE_DIR="$OUT/live/station"
# memory namespace unique per run: a reused run name must not inherit the previous run's memory (station_lowered: a stale
# customer_cup entry from an aborted run skipped the first-sight cup size measurement, fallback F11)
export CROSSBOT_MEMORY_NS="${CROSSBOT_MEMORY_NS:-xarm_prims_${NAME}_$(date +%m%d%H%M%S)}"
export CROSSBOT_COSMOS_URL="${CROSSBOT_COSMOS_URL:-http://127.0.0.1:8001}"
export DISPLAY="${DISPLAY:-:1}"
"$ISAAC_PY" tools/datagen/multitable.py --stage batch --tables 1 --table-plan "$OUT/plan.json" --layouts docs/assets/tray_support/flat_v1/mt_check/layouts.json \
  --port "$PORT" --planner-host 100.104.2.79 --physics cpu --then-tray --open-cup --max-ticks "$MAXTICKS" --out "$OUT" > "$OUT/isaac.log" 2>&1
echo "EXIT $? $(date -Iseconds)" > "$OUT/exit.txt"
# 1x multi-camera video (simulation time; 4x copy labelled) from the recorded frames, encoded after Isaac has exited
EP=$(find "$OUT/batch_000" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1)
if [ -n "$EP" ] && [ -d "$OUT/live/station/res" ]; then
  if [ -d "$OUT/team" ]; then WHO="goal-only xArm team via the core live bridge"; else WHO="DIAGNOSTIC: calls sent by a test driver (no planner)"; fi
  VIDEO_PY="${VIDEO_PY:-$HOME/Dhruv/envs/video/bin/python}"; [ -x "$VIDEO_PY" ] || VIDEO_PY="$ISAAC_PY"   # needs numpy, pillow, imageio-ffmpeg
  "$VIDEO_PY" tools/e2e/make_primitives_video.py "$EP" "$OUT/live/station/res" "$OUT/video" "$SCENE" "$WHO" > "$OUT/video.log" 2>&1
  echo "VIDEO $? $(date -Iseconds) $OUT/video" >> "$OUT/exit.txt"
else
  echo "VIDEO skipped: no recorded episode or results" >> "$OUT/exit.txt"
fi
