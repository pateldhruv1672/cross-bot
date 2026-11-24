# G1 held-out repeatability batch dev30: pre-registration

Written and committed **before** the run. Nothing here may change after launch.

## What is run
- **Settings:** exactly the dev29 settings (code `89f5dca`). The only added change is the per-robot foot trace (`rec["feet"]` and
  `tray.foot_motion`). It is logging only; no control path changes.
- **Command** (Spark, visible window, one batch):
  `env G1_TRAY_MEM_GB=20 crossbot/robots/g1/run_tray_sim.sh --tray flat --scenario place --speed 0.15 --place-d 0.5 --seed0 3 --seeds 5 --variants after --payload-split support --payload-com layout --carry-clearance 0.035 --release-check --release-unload servo_tilt --tilt-step-cap 0.02 --tilt-margin torso --settle-still --retreat-dist 0.30 --release-squat 0.075 --cups-visual mesh --video --episode --max-sim 80 --out runs/g1_tray/heldout_dev30`
- **Seeds:** **3, 4, 5, 6, 7**, all simulated together in one batch. These seeds were never used in any run or tuning. dev20-dev29
  used seeds 0-2, and the dev21 sweep used seed 0.
- **Unchanged:** dev22 cups, unchanged stand and destination, corrected payload model (`support` split, `layout` CoM).
- **Resources:** `spark_isaac` only if free; 20 GiB cap, no swap; MemAvailable ≥ 26 GiB; slot released after the process exits.
- **No retries.** No tuning between seeds or after the run. Failures are reported as they are.

## Criteria (unchanged R0-R6, per seed)
- **R0:** the unload servo reports `separated` (≤ 0.5 N for 0.2 s, plus 3 mm), with travel ≤ 18 mm (15 + 3 margin). Tray moves
  ≤ 2 mm during the unload. IK position error ≤ 2 mm. No unload abort.
- **R1:** measured pelvis descent ≥ 73 mm within 4 s. Command lead ≤ 10 mm. Drift ≤ 10 mm. Pitch ≤ 3°. No rise.
  **Foot lift and slip ≤ 5 mm, measured exactly for every seed** from the per-tick ankle_roll_link world positions over the
  squat window. A missing or non-finite foot sample fails R1.
- **R2:** squat contact ≤ 0.5 N with no missing samples; tray ≤ 2 mm.
- **R3:** `release_clear` and `hands_clear` on the measured state.
- **R4:** `retreat_done` with measured backward displacement ≥ 300 mm, no `retreat_stopped`, tray ≤ 2 mm from release to
  the end, and final pelvis height ≥ 0.735 m.
- **R5:** |dx|, |dy| ≤ 20 mm in the destination frame; tray tilt ≤ 2°; 4/4 cups upright.
- **R6:** spill proxy < 1.
- **Release** = R0-R4 and no fall. **Full** = release + R5 + R6.

## Reporting
- Per seed: release and full pass, exact foot lift and slip, placement x/y, spill, settle time, separation travel, and
  every guard stop (place_blocked, unload abort, squat abort, retreat stop).
- Pass rates out of 5.
- The evaluator `tools/g1_heldout_eval.py` is frozen in this commit.
- **Foot-trace check:** the recorded robot (seed 3, episode) is checked against the exact IMU+FK episode feet. A
  difference above 1 mm is reported as a measurement problem.

## Limits stated in advance
- Every key input is privileged: grasp, targets, destination, payload CoM, clearance trim, tray pose, PhysX contacts, and the
  sim root state for pelvis, base velocity and displacement.
- The cups are dev22 cups, not D00864 or fill states. Spill is a quasi-static proxy.
- Five seeds is a small sample.
- No hardware.
