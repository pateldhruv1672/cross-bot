# Bimanual base-spacing ablation (issue #27)

User request (2026-11-12 01:10 PST): the two xArm-7 bases are too far apart; their horizontal centre-to-centre
distance must not exceed **1.0 m**, and the choice should come from an ablation. Definition file:
[`configs/experiments/base_spacing.yaml`](../../configs/experiments/base_spacing.yaml); helpers
`crossbot/experiments/base_spacing.py`; CLI `tools/experiments/base_spacing.py`; tests `tests/test_base_spacing.py`.

**Status: protocol + stage 1-2 feasibility only. No physical trials, no retraining.**

## Variable and controls

* **Independent variable:** horizontal distance between the two `link_base` origins, levels **0.70 / 0.85 / 1.00 m**
  (1.00 = current `setup.json`, the user's cap). Operational definition for the sim, not a measured calibration.
* **Parameterization:** both bases move symmetrically along x about their midpoint; y (flush with the back edge), yaw,
  z (table top, no pedestals) unchanged. `variant_setup()` refuses levels above the cap and layouts whose bases are not
  on one back-edge line.
* **Frozen across levels (primary sweep):** controllers/policies, objects, masses, friction, camera intrinsics,
  bird-eye stand pose, table, machine pose, tray, handover spot, tasks, physics settings, seeds. Object poses are
  world-frame and sampled **once** at the reference layout (`freeze-scenes`, datagen `SceneSampler`, held-out seeds
  `base_spacing/heldout/v1`, 30 seeds). A scene object that overlaps a base at some level is counted as infeasible by
  construction (`scene_conflicts`), never moved.
* **Derived per level (not tuned):** base transforms, the planner's world model (other-arm spheres), dual-arm URDF,
  render-time wrist extrinsics (the wrist cameras ride on the grippers).
* **Station fingerprint:** every output carries `sha256(setup.json arms/table/cameras/stand + layout.yaml xarm_station)`
  and the git ref. Results are only comparable within one fingerprint; a station change restarts the sweep.

## Two conditions, reported separately

| Condition | What changes | Status |
|---|---|---|
| Fixed-layout sweep (primary) | only the bases | protocol ready |
| Per-layout adaptation (secondary) | machine/props re-placed and/or policies retrained per level | disabled; report its cost (planning, data, GPU h) beside its results |

## Stages

| Stage | What | Output | Run |
|---|---|---|---|
| 1 screen | geometry: table bounds, base-plate overlap, base vs machine/props, spherical reach of a top-down pre-pose flange from the shoulder (0.267 m) vs 0.70 m spec, per role (arm A: buttons, cup place, handover; arm B: handover, tray) | `screen.json` | seconds, no simulator |
| 2 kinematic | cuRobo `plan_pose` from home to each required pre-pose with the table, machine body and the other arm (static at home) as obstacles; joint-limit margin | `ik.json` | one planner instance, < 2 min |
| 3 visible pilot | 3 episodes × level × task (start: `cup_place/handover_to_tray`), held-out seeds 0-2, visible Isaac window, v1 episode recording | pilot runs | after the station commit; one laptop slot |
| 4 matched sweep | 30 episodes × level × task on the same seeds | results | **not approved**; only after the integrated baseline is reliable |

The cuRobo service is started once with the reference bases; a variant is emulated by frame mapping
(`to_reference_frame`: a goal's pose relative to the reference base equals its pose relative to the variant base), so
no planner code changes per level. Stage 2 uses pre-poses (3 cm above buttons, 10/3 cm above the handover spot and tray,
12 cm in front of the cup place), not the task's grasps, and the other arm stands still: simultaneous bimanual motion
and handover timing are only tested in stage 3.

## Metrics and statistics

Feasibility (stages 1-2): per-arm/target reach, IK success, joint-limit margin, minimum inter-arm distance.
Physical (stages 3-4): cup handover success, full task success, planning failures, execution time, cup drops, contact
violations. Perception: target visibility in the bird-eye and wrist cameras, arm occlusion of the tray.
Report successes/attempts per level and task with Wilson 95% intervals, and paired comparisons on matched seeds with an
exact McNemar test (`wilson`, `mcnemar_exact`). **Feasibility is never reported as task success.**

## Results so far (2026-11-12, Spark; `docs/evidence/base_spacing/`)

Station on `main` (machine at (-0.7105, -0.2855), fingerprint `b4f4b873`): arm A (left) cannot reach the machine's
buttons at any level (stage 1: 0.71-0.84 m > 0.70 m; stage 2: every button pre-pose fails at 0.70 and 1.00 m). This is
issue #1, not a spacing effect; it also serves as the negative control for the frame mapping.

Station branch `coffee/station-option-a` @ 8b8501d (machine at (-0.72, -0.036), fingerprint `ba02a8f4`, not merged):

| Level | Stage 1 | Stage 2 (13 pre-poses) | Min joint margin | Arm A buttons (m) | Handover (m) | Tray, arm B (m) |
|---|---|---|---|---|---|---|
| 0.70 m | pass | 13/13 | 61.0° | 0.52-0.63 | 0.46 | 0.54 |
| 0.85 m | pass | 13/13 | 57.3° | 0.50-0.61 | 0.52 | 0.54 |
| 1.00 m | pass | 13/13 | 67.1° | 0.48-0.60 | 0.58 | 0.56 |

(Distances: shoulder to the pre-pose flange.) Trade-off visible already: narrowing brings both arms closer to the
handover spot but moves arm A away from the machine on the left corner. Stage 1 is conservative versus IK (at 0.70 m on
the main station the cup place screened 0.706 m but planned with 33° margin). Held-out scenes (30, handover_to_tray)
freeze without base conflicts at any level.

## Not verified

No physics, no closed-loop policy, no simultaneous two-arm motion, no camera-visibility measurement, no real-bench
measurement of the bases. Stage 2 used the datagen planner code at `datagen/pipeline@bf37338` (the service on `main`
crashes on the `spheres` op; fixed on that branch).
