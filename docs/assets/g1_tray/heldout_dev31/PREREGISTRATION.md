# G1 held-out batch dev31: pre-registration

Written and committed **before** the run. Nothing here may change after launch.

## What is run
- **Code:** this commit. Compared with the dev29/dev30 settings, three things change, all chosen on **training** seeds only
  (0-2 and new training seeds 15-24):
  - `--insertion staged`: move in at the low height, then rise straight up, along a dense IK chain;
  - the low-shoulder-yaw IK branch is required on the pre, the grasp and every path point;
  - per-arm pre options are tried in order;
  - the pre-lift grasp check is **always on**, using envelope v2 (`configs/g1/grasp_envelope.json`, from training grasps only).
- **Seeds:** **8, 9, 10, 11, 12, 13, 14**, simulated together in one batch. They were never run, inspected or used for tuning.
  Seeds 3-7 are spent.
- **Command** (Spark, visible window):
  `env G1_TRAY_MEM_GB=20 crossbot/robots/g1/run_tray_sim.sh --tray flat --scenario place --speed 0.15 --place-d 0.5 --variants after --payload-split support --payload-com layout --carry-clearance 0.035 --release-check --release-unload servo_tilt --tilt-step-cap 0.02 --tilt-margin torso --settle-still --retreat-dist 0.30 --release-squat 0.075 --cups-visual mesh --max-sim 80 --insertion staged --seed-list 8,9,10,11,12,13,14 --video --episode --out runs/g1_tray/heldout_dev31`
- **Unchanged:** dev22 cups, unchanged stand and destination, corrected payload model, per-robot foot trace, R0-R6.
- **Resources:** `spark_isaac` only if free; 20 GiB cap, no swap; MemAvailable ≥ 26 GiB; slot released after the process exits.
- **No retries.** No tuning between seeds or after the run.

## Criteria (unchanged R0-R6, per seed)
These are the same as `docs/assets/g1_tray/heldout_dev30/PREREGISTRATION.md`.
- **R0:** unload `separated` within 18 mm of travel; tray ≤ 2 mm; IK ≤ 2 mm; no unload abort.
- **R1:** measured descent ≥ 73 mm in 4 s; lead ≤ 10 mm; drift ≤ 10 mm; pitch ≤ 3°; no rise; **exact foot lift and slip ≤ 5 mm
  on every seed**, with a missing sample counting as a fail.
- **R2:** squat contact ≤ 0.5 N; tray ≤ 2 mm.
- **R3:** `release_clear` and `hands_clear`.
- **R4:** measured step-back ≥ 300 mm with no stop; tray ≤ 2 mm; pelvis ≥ 0.735 m at the end.
- **R5:** |dx|, |dy| ≤ 20 mm; tilt ≤ 2°; 4/4 cups upright.
- **R6:** spill < 1.
- **Release** = R0-R4, no fall and **no grasp-check refusal**. **Full** = release + R5 + R6.
- **A grasp-check refusal counts as a failure** of that seed.
- Evaluator: `tools/g1_heldout_eval.py` (v2, frozen in this commit).

## Expectation stated in advance (from training seeds, not a criterion)
On the training seeds with the final code (`train_fix31e`):
- grasp check 12/12 grasped seeds pass; one setup transient (tray launched before any motion) is refused;
- release 9/13, full 5/13;
- R5 is the main remaining limit: x residual about +15 mm median, from the FK-held bias plus lowering sway.

## Reporting
- Per seed: release and full, the grasp check (pass or refuse, with reasons), exact foot lift and slip, placement x/y, spill,
  and every guard stop.
- Pass rates out of 7.
- The recorded robot (seed 8) is checked against the episode IMU+FK feet.

## Limits stated in advance
- Every key input is privileged: tray pose for the grasp check and tilt, destination, payload CoM, PhysX contacts, and the
  sim root state.
- The cups are dev22 cups, not D00864 or fill states. Spill is a quasi-static proxy.
- Seven seeds; no hardware.
