# dev33: arm-shift-cap follow-up to dev32 Stage A G3 failure (pre-registration, written before launch)

dev32 Stage A failed its pre-registered G3 (placement x median 10.1 mm > 7). Stage B (seeds 25-34) was NOT run and remains
held out. This is a new, separate offline-reasoned check on the SAME 13 training seeds (0,1,2,15-24; reusable, not spent),
to decide whether an already-measured, already-FK-based correction mechanism (not a new privileged calibration) closes the
residual error before any Stage B is proposed.

## Root cause (from dev32_stageA.post_hoc, re-derived from evaluation_v3.json)
Two corrections exist in the current code: (1) `--place-bias-x`, a privileged-calibrated constant walk-stop offset
(14.0 mm, tuned pre-collider-strip, now producing 10.1 mm residual post-strip -- a stale constant); (2) the arm-shift
correction at lowering (`TR.place_pose`, capped at 25 mm), which closes the gap between the MEASURED held-tray hand-FK
estimate and the destination, using the robot's own sensed state, not a tuned constant. dev32-prep explicitly flagged
"Arm-target offset limited by 25 mm cap ... not implemented" as an untried option. This run raises that cap only,
exposed as a new CLI flag `--place-arm-shift-max` (default 0.025 m, unchanged unless passed), rather than re-tuning the
stale bias constant.

## Change under test
Code: branch `g1/tray-fix`. `--place-arm-shift-max 0.035` (35 mm), `--place-bias-x 0.014` unchanged (kept, not re-tuned,
to isolate the effect of the new flag alone).

## Gate (identical to dev32 Stage A; unchanged; evaluated by tools/g1_stage_gate.py)
- G1: 0 startup (scene_invalid) refusals on the 13 seeds.
- G2: grasp check passes on every seed (13/13).
- G3: placement x median within +-7 mm, over seeds whose tray was placed.

If G1-G3 do not all pass: stop and report; do not adjust parameters mid-run or rerun; Stage B stays unauthorized and
seeds 25-34 stay unused. If they pass: report pass, and separately ask whether to authorize Stage B on held-out seeds
25-34 with this same configuration before claiming anything about generalization.

## Command
env G1_TRAY_MEM_GB=20 crossbot/robots/g1/run_tray_sim.sh --tray flat --scenario place --speed 0.15 --place-d 0.5 \
  --variants after --payload-split support --payload-com layout --carry-clearance 0.035 --release-check \
  --release-unload servo_tilt --tilt-step-cap 0.02 --tilt-margin torso --settle-still --retreat-dist 0.30 \
  --release-squat 0.075 --cups-visual mesh --max-sim 80 --insertion staged --place-bias-x 0.014 \
  --place-arm-shift-max 0.035 --seed-list 0,1,2,15,16,17,18,19,20,21,22,23,24 --video \
  --out runs/g1_tray/dev33_armshift35

## Resources
spark_isaac only if free (checked: 86 GiB avail, no other G1 Isaac job running); 20 GiB cap, no swap; released after run.
