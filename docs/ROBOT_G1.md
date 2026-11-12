# Unitree G1 (29 DoF) + BrainCo Revo2: whole-body control

Code: `crossbot/robots/g1/` (model, IK, whole-body controller, Isaac check) and `crossbot/robots/revo2.py`.
Tests: `tests/test_g1.py`. Robot description: the official unitree_ros `g1_29dof_mode_15_brainco_hand.urdf`,
vendored unchanged in `crossbot/robots/g1/data/` (BSD-3). Everything kinematic (limits, frames, masses, mimic ratios,
sensor mounts) is read from that file.

## Control split

```
                 BaseCommand(vx, vy, wz, height[, torso rpy])           UpperBodyCommand
                              │                                hold │ joint (VLA) │ ee (wrist poses -> IK)
                              ▼                                     ▼
 RobotState ──► lower body policy (50 Hz) ──► legs (+waist)    upper body: rate limit, URDF limits, gravity ff
 (pelvis quat xyzw,   'agile': 12 legs                          'agile': waist 3 + arms 14
  pelvis ang vel,     'gr00t': 12 legs + 3 waist                'gr00t': arms 14
  29 q, 29 dq)                              │                        │                Revo2: 6 DoF per hand
                                            └──────────► WbcOutput ◄─┘ ◄────────────── (+5 mimic distals)
                              q_target[29], kp[29], kd[29], tau_ff[29], hand joint targets
```

`G1WholeBodyController(lower='agile'|'gr00t').step(cmd, state, upper)` is one 20 ms tick. All 29-vectors are in
`BODY_JOINTS` order = Unitree motor index order (`G1JointIndex` 0..28 in unitree_sdk2: legs L/R 0-11, waist 12-14,
left arm 15-21, right arm 22-28), so a `WbcOutput` maps 1:1 onto `LowCmd.motor_cmd[0..28]`.

### Lower body: AGILE (default)
NVIDIA WBC-AGILE `Velocity-Height-G1-History-v0` (LEAPP ONNX, run by the NumPy runner `crossbot.robots.runtime.onnx_np`).
Contract from its LEAPP yaml and `configs/policies/agile_g1_velocity_height.json`: inputs `[vx, vy, wz, h]`, pelvis
angular velocity in the pelvis frame, pelvis quaternion xyzw, 29 joint positions/velocities in AGILE's own order (mapped
by name); outputs 12 absolute leg position targets + leg kp/kd. Commands are clamped to the trained ranges
(vx −0.5..1.5, vy −0.5..0.5, wz −1..1, h 0.4..0.72). The 5-step history buffers live inside the controller.

History initialisation: the exported LEAPP initial values are a mid-rollout snapshot (all 5 command slots
`[0.20, 0.16, 0.23, 0.72]`, gravity tilted about 9°, joint offsets non-zero), not a standing pose. The default
`history_init='state'` instead fills every slot with the first real observation and zeros the action history, which is
what Isaac Lab's CircularBuffer does after a reset; the per-term processing (positions relative to default, velocity
scaling) is taken from the graph's own newest slot, so nothing is re-derived. `history_init='exported'` keeps the
LEAPP values (what Simwright teleop used).

### Lower body: GR00T WBC
NVlabs GR00T-WholeBodyControl `decoupled_wbc` Balance/Walk ONNX (516 → 15). Contract taken from
`decoupled_wbc/control/policy/g1_gear_wbc_policy.py` and `sim2mujoco/resources/robots/g1/g1_gear_wbc.yaml`:
86-dim frame = `[vx·2, vy·2, wz·0.5, height, roll, pitch, yaw, ω·0.5, gravity_b (3), q−default (29), dq·0.05 (29),
last action (15)]`, history of 6 (oldest first, zeros at start), Balance when ‖(vx, vy, wz)‖ < 0.05 else Walk, targets
`action·0.25 + default` for 12 legs + 3 waist, kp/kd from the yaml (legs 150/150/150/200/40/40, waist 250); arms use the
real-robot MOTOR_KP/KD from `g1_29dof_gear_wbc.yaml`. Default height 0.74. The repo does not publish GR00T's training
command ranges; the clamps used (vx −0.6..0.8, vy ±0.4, wz ±0.8, h 0.50..0.80) are Cross-Bot operating limits.

### Upper body
* `hold`: keep the last targets.
* `joint`: joint targets by name (a VLA's arm/waist action). Unknown or lower-body names raise.
* `ee`: 4×4 wrist poses (`{side}_wrist_yaw_link`) in `torso_link` → damped least squares IK on the URDF chain
  (`ArmIK`, full 6-D pose, warm-started from the previous solution, 30 iterations per tick). Ported from Simwright
  `retarget_g1.solve_arm` and extended from position + soft orientation to a full pose. Torso frame means the target
  does not move with gait sway; a VLA that predicts in a camera frame converts with the head D435 mount below.
* All upper targets are rate-limited (arms 2 rad/s, waist 1 rad/s by default) and clamped to URDF limits.
* Gravity feed-forward (`tau_ff`, arms only, on by default): holding torques of each arm + Revo2 hand from URDF masses,
  the measured joints and pelvis orientation. Verified against the potential-energy gradient (1e-5 Nm).

### Revo2 hands (`crossbot/robots/revo2.py`)
Six actuated DoF per hand in BrainCo's SDK order (`bc_stark_sdk` FingerId 1..6, checked in bc-stark-sdk 2.0.9):
thumb flex (`thumb_proximal`, distal mimic ×1), thumb rotation (`thumb_metacarpal`), index/middle/ring/pinky
(`*_proximal`, distal mimic ×1.155, clipped to the distal limit 1.693). Normalised 0 (open, URDF lower) .. 1 (closed,
URDF upper). `Revo2SimBackend` writes all 11 joints per hand (the converted USD uses the Newton mimic schema, which PhysX
ignores, so mimics are done in software). `Revo2RealBackend` binds the official SDK over RS-485 Modbus:
`modbus_open`, `get_device_info`, `set_finger_positions` / `set_finger_positions_and_durations` (0..1000, 0 = open),
`get_motor_status().positions`, `modbus_close`. Not run against a physical hand yet; the linear map between SDK
per-mille and URDF angle is an assumption to check per finger.

## Verification (2026-11-11)

Unit tests (`tests/test_g1.py`, Spark, 17 tests): URDF tables and sensor mounts; FK equals the generic URDF transform
and the analytic Jacobian matches finite differences (< 1e-5); IK reaches random reachable poses within limits
(max < 3 mm, median < 1 mm, < 0.02 rad) and front-workspace poses from q = 0 within 1 mm; unreachable targets stay inside
limits; gravity torques equal the energy gradient; AGILE outputs equal a direct NpGraph call bit-for-bit, history rolls,
commands clamp; GR00T observation layout, history shift, last-action feedback and Balance/Walk switch; Revo2 round
trips, mimic ratios and SDK scaling.

Physics (Isaac Sim 6.0.1, DGX Spark, headless, PhysX 200 Hz, controller 50 Hz, flat ground, G1 + Revo2 USD):
`crossbot/robots/g1/isaac_check.py`. Schedule: stand 10 s, walk vx = 0.4 for 5 s, right wrist to an IK target in
torso_link from t = 11 s (while walking) with a pinch grasp, stand 2 s. Wrist error is physical (PhysX link poses).

| lower | falls | stand: pelvis z (last 5 s) | stand tilt max | walk: distance in 5 s | walk tilt max | wrist err median / max (settled) | wrist err while walking | rot err | controller time |
|---|---|---|---|---|---|---|---|---|---|
| AGILE | 0 | 0.677 m (cmd 0.72) | 2.0° | 1.60 m (0.32 m/s) | 9.1° | 13.0 / 28.0 mm | 14.1 mm | 5.1° | 2.6 ms |
| GR00T | 0 | 0.748 m (cmd 0.74) | 4.7° | 1.56 m (0.31 m/s) | 9.6° | 5.0 / 7.8 mm | 6.3 mm | 1.1° | 2.4 ms |

Without gravity feed-forward the wrist error was 34 mm (AGILE) and 30 mm (GR00T). IK solution error itself: 0.013 mm.
GR00T drifted −7° in yaw over the 5 s walk; AGILE +1.3°. Both reach about 80 % of the commanded 0.4 m/s.

Asset issues found and handled in the check (the USD file is untouched):
* The URDF gives the left fingertip `*_tip_joint`s `lower = upper = 1 rad` (right ones 0..0) while they sit at 0. PhysX
  fights the 1 rad violation; the check locks all zero-range joints at 0.
* Revo2 finger links weigh 1–9 g. With no armature the finger drives blow the articulation up within 0.04 s; the check
  sets 1e-3 kg·m² armature and kp 2 / kd 0.05 on finger joints (reflected rotor inertia is real on a geared finger, but
  the value is not identified).

Not verified: anything on hardware; the visible-window run (only headless on the Spark so far); sloped/rough ground;
turning and lateral commands; IK targets near joint limits while walking; the AGILE standing height offset (4 cm low).

## Running it

```
cd ~/Dhruv/xarm_bimanual
~/Dhruv/IsaacSim/_build/linux-aarch64/release/python.sh crossbot/robots/g1/isaac_check.py --lower agile --headless
# visible window on the Spark desktop: drop --headless (DISPLAY=:1)
```
Policies are read from `~/Dhruv/policies/g1` (`$CROSSBOT_G1_POLICY_DIR`), not git. Results: `runs/g1_wbc/<lower>_gc/`.

```python
from crossbot.robots.g1.wbc import G1WholeBodyController, BaseCommand, RobotState, UpperBodyCommand
c = G1WholeBodyController("agile")
out = c.step(BaseCommand(vx=0.3), state, UpperBodyCommand("ee", right_pose=T_torso_wrist, right_hand="pinch"))
# out.q_target / out.kp / out.kd / out.tau_ff -> 29 motors; out.hand_targets -> Revo2 joints
```

## Sensor frames (from the URDF, for the sensors workstream)
`G1Model().sensor_mounts()`: `mid360_link` (torso_link, xyz 0.0002835 0.00003 0.41618, pitch 0.0401 rad),
`d435_link` (torso_link, xyz 0.0576235 0.01753 0.42987, pitch 0.8308 rad), `imu_in_torso` (torso_link,
−0.03959 −0.00224 0.14792), `imu_in_pelvis` (pelvis, 0.04525 0 −0.08339). Poses in pelvis at zero waist are included.

## Real-robot mapping (not yet run)
Two deployment paths, both fed by the same `WbcOutput`:

1. **Unitree locomotion + arm_sdk upper body.** Legs stay in Unitree's own controller (LocoClient `Move(vx, vy, wz)`);
   the upper body is published on DDS `rt/arm_sdk` (ROS 2 `/arm_sdk`, `unitree_hg/msg/LowCmd`) with motor indices 12-28
   and the blend weight in `motor_cmd[29].q` (ramped 0→1, as in unitree_sdk2_python
   `example/g1/high_level/g1_arm7_sdk_dds_example.py`). State from `rt/lowstate` (`/lowstate`). Use the `agile`
   controller's upper part only; the learned lower body is not used.
2. **Learned lower body, full low-level.** Release Unitree's motion mode (MotionSwitcherClient), then publish
   `rt/lowcmd` for all 29 motors: `q = q_target`, `dq = 0`, `kp`, `kd`, `tau = tau_ff`, `mode_machine` copied from
   LowState, CRC set. The policy runs at 50 Hz; the command is resent at the low-level rate. Inputs from LowState:
   `imu_state.quaternion` is (w, x, y, z) and must be reordered to xyzw; `imu_state.gyroscope` is the body angular
   velocity. Which IMU LowState reports (pelvis vs torso) must be confirmed on the robot: both policies expect the pelvis.

Hands: BrainCo SDK over RS-485 (`Revo2RealBackend(side, port)`), default IDs left 0x7E / right 0x7F at 460800 baud from
BrainCo's dual-hand example. How the hands are wired on the lab G1 (USB RS-485 to the onboard PC, or another bus) is
an open question.
