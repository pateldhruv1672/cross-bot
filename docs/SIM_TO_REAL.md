# Sim-to-real

The thesis results must hold on the real robots, so the twin and the real bench are two backends of ONE system:
the same agent, policy runner, safety filter, episode format, converter and evaluation code run on both. Only the
`Bench` implementation differs. Diagram: `docs/diagrams/sim_to_real.mmd` (Diagram 12 in the review).

## What is shared, and what differs

| Piece | Shared code | Twin backend | Real backend |
|---|---|---|---|
| Episode format v1 (SI units, normalized gripper, per-frame camera poses, raw + aligned depth) | `crossbot/hal/contract.py`, `episode.py` | `sim_node.py` writes v0 today (validator accepts it); migrate to v1 | `RealBench` + `EpisodeWriter` |
| Safety filter (limits, step size, workspace, arm separation, watchdogs, error latch, e-stop) | `crossbot/hal/safety.py` | to wire into `sim_node.py` so the twin exercises it | every real command passes through it; plus the controller's own limits |
| Control loop with shadow / execute modes | `crossbot/sim2real/runner.py` | via a twin `Bench` adapter (todo) | `RealBench` |
| Arms | `Bench.read_state / send / hold` | PhysX articulation | `crossbot/hal/xarm_real.py` (xArm SDK, mode 1 servo_j at 100 Hz interpolating 15 Hz targets) |
| Cameras | 3 x D435i, 848x480 @ 15 Hz | `d435i_rig.py` stereo depth model | `crossbot/hal/realsense_real.py` (pyrealsense2 direct; raw + aligned depth, device intrinsics) |
| Calibration | `crossbot/sim2real/handeye.py` (ChArUco, hand-eye) | `twin_sync.py` + `scene.py` overlay places arms and cameras at MEASURED poses | the calibration file itself |

Real motion is gated twice: `enable_motion=True` in code and `CROSSBOT_ALLOW_REAL_MOTION=1` set by the operator
at the bench. Defaults are read-only. Nothing in this repository has moved the real arms yet.

## Workflow (xArm bench first; G1 and Go2 follow the same ladder)

1. **Probe** (read-only): `tools/real/probe_bench.py` - arm connection, firmware, error codes, TCP offset, camera
   serials and firmware, depth validity. Fills the TODOs in `configs/sim2real/bench_xarm.yaml`.
2. **Calibrate**: ChArUco board (print, measure squares). Wrist cameras: board fixed on the table, 15-25 arm poses
   with > 30 deg rotation diversity, `solve_eye_in_hand`. Bird's-eye: board held in a gripper, `solve_eye_to_hand`.
   Arm bases in one world frame. Report residuals (they become the camera-pose randomization range).
3. **Real-to-sim**: `CROSSBOT_CALIBRATION=calibration/<id>.json` - the twin places arms and cameras at the measured
   poses (verified on the composed USD stage: calibrated poses reproduced to 1e-16). Measure table and fixtures.
4. **System identification**: the same joint command sequence on twin and real arm (small, slow, in free space);
   `sysid.fit_first_order_delay` per joint; set the twin's action delay and drive response, or their randomization range.
5. **Gap measurement**: record the same static scene and the same motion on both; `gap.gap_report` compares depth
   validity and noise, image statistics, timing and image/state skew. Each number replaces a guess in
   `configs/sim2real/randomization.yaml`.
6. **Data**: twin demonstrations with randomization (Diagram 9) + real teleoperated demonstrations in the same v1
   format (port the xarm-teleop recorder to the v1 writer). Train on twin only, real only, and both (co-training) -
   this comparison is itself a result.
7. **Deployment ladder**: twin evaluation -> real **shadow mode** (policy runs on live data, actions recorded, robot
   holds or is teleoperated) -> real execute with tight limits (0.015 rad/step) and an operator at the e-stop ->
   paired twin/real evaluation on matched scenes.
8. **Report**: success in twin vs real on the same task set; which randomization or calibration closed which gap.

## Differences found between the existing real code (xarm-teleop) and the twin (2026-11-11)

| | xarm-teleop | twin | resolution |
|---|---|---|---|
| cameras | 2 (`front` 134322070512, `bird` 109622070191) | 3 (left wrist, right wrist, bird) | confirm the third camera and the position of each serial |
| raw depth | not recorded live (HTTP server sends colourised depth) | raw + aligned | read pyrealsense2 directly (`realsense_real.py`) |
| arms recorded | the active arm | both | record both |
| action | relative TCP delta, mm/deg, 10 Hz | joint targets, rad, 15 Hz | store native action + measured joints and TCP every step; derive either space |
| gripper | 0-850 (850 open) | drive 0-0.85 rad | normalized 0 (open) - 1 (closed) + raw |
| camera poses | none | per frame | hand-eye calibration + per-frame forward kinematics |

## G1 and Go2

Same contract and ladder. Backends to write: Unitree SDK2 / `unitree_ros2` state and command adapters; Go2's
`go2_ros` Nav2 stack already runs on the real robot and becomes its real `Bench`/skill backend. Locomotion
policies trained in Isaac Lab deploy through Unitree's low-level interface with their own safety (damping mode on
fault). Not started.
