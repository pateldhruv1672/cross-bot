# Unitree Go2 body

**Decision (user, 2026-11-12 01:52):** the physical Go2 walks with the locomotion controller Unitree ships on the
robot, through Unitree's supported high-level Sport velocity interface. Cross-Bot does not train, fine-tune, retrain
or replace Go2 locomotion and does not send low-level joint commands to the robot. The Isaac Lab policy used in
simulation is a **simulation surrogate**, not the stock policy and not an exact twin. No physical robot motion
without the user's approval for that run. Earlier proposals to retrain (issue #4) are withdrawn.

## What runs where

| | Physical Go2 (hardware path) | Isaac Sim (simulation surrogate) |
|---|---|---|
| Walks the robot | Unitree stock onboard Sport-mode controller (proprietary, unmodified) | Isaac Lab RL policy `Isaac-Velocity-Flat-Unitree-Go2-v0`, weights as published (`crossbot/robots/go2/locomotion.py`) |
| Command | `Move(vx, vy, vyaw)`, api_id 1008 | the same `VelocityCommand(vx, vy, wz)` fed into the surrogate |
| Code | `crossbot/robots/go2/sport_interface.py` (no transport; cannot move a robot) | `locomotion.py`, `isaac_check.py` |
| Registry key | `go2/locomotion` (backend `sport_mode`) | `go2/locomotion_sim_surrogate` (backend `isaaclab_rl_numpy`) |
| Claims allowed | Unitree documentation and the user's driver code; nothing measured by Cross-Bot yet | measurements of the surrogate in Isaac only |

Everything above locomotion (Nav2, agents, exploration, teleop) uses one interface, `VelocityCommand`, so the same
stack runs on both. Results obtained with the surrogate (speeds, turning, falls) describe the surrogate. They are
not evidence about the physical dog.

## Stock controller: provenance audit (2026-11-12)

Controller: the Sport-mode locomotion controller in the Go2 firmware. Cross-Bot has no copy of it and does not
change it. Unknown and needed from the user: the Go2 variant (Air, Pro or EDU) and its software version (Unitree
app). They matter because Unitree's SDK documentation covers Go2 EDU and changed at software V1.1.6.

**Documented interface** (Unitree, "Motion Services Interface V2.0" for software ≥ V1.1.6 and "High-Level Motion
Service Interface" for < V1.1.6, support.unitree.com; `unitree_sdk2` `go2/sport/sport_client.hpp`):

| Call | api_id | Meaning |
|---|---|---|
| `Move(vx, vy, vyaw)` | 1008 | body-frame velocity; documented ranges vx −2.5…3.8 m/s, vy −1.0…1.0 m/s, vyaw −4…4 rad/s |
| `StopMove()` | 1003 | stop and reset motion parameters to defaults |
| `BalanceStand()` | 1002 | unlock joints, balanced standing (needed before walking) |
| `Damp()` | 1001 | all motors damped; highest priority; soft emergency stop |
| `RecoveryStand()`, `StandUp()`, `StandDown()` | 1006, 1004, 1005 | posture changes |
| state `rt/sportmodestate` | | `unitree_go/msg/SportModeState`: position, velocity, yaw_speed, IMU, foot force, gait |

V2.0 notes that matter for us: the motion controller **does not filter** Move commands, and the **latest Move is
held for 1 s**. Unitree recommends filtering before sending and sending `Move(0,0,0)` or `StopMove()` when done.
The documented ranges are interface limits, not safe operating speeds.

**Actual command path on the user's setup** (read from `go2_robot_sdk`, Spark `~/Dhruv/sparky/ros2_ws`,
github.com/pateldhruv1672/go2_ros `ca39e50`, derived from the RoboVerse go2_ros2_sdk; no robot was contacted):

1. `geometry_msgs/Twist` on `/cmd_vel` → `RobotControlService.handle_cmd_vel` (never changes posture).
2. `WebRtcAdapter.send_movement_command`: optional axis swap/inversion, then per axis
   `sign · min(max(|v| · gain, minimum), maximum)`; zero stays zero; rounded to 0.01.
3. `gen_mov_command`: api_id 1008, parameter `{"x","y","z"}`, topic `rt/api/sport/request`, sent over **WebRTC**
   (`conn_type` `cyclonedds` also exists in the driver). After connecting the driver sends `BalanceStand` once.

Shaping parameters found in the driver (which set is live depends on the launch file used):

| Set | linear gain | angular gain | min x | min z | max x (also caps y) | max z |
|---|---|---|---|---|---|---|
| `robot.launch.py` navigation driver | 1.0 | 1.0 | 0.08 | 0.18 | 0.75 | 0.90 |
| `go2_driver_node.py` defaults | 4.0 | 0.8 | 0.22 | 0.12 | 0.40 | 0.80 |

Consequences: any non-zero component is boosted to its minimum (a Nav2 command of 0.01 rad/s becomes 0.18 rad/s
with the launch set), and with the node defaults a 0.1 m/s request becomes 0.40 m/s. `sport_interface.go2_robot_sdk_move`
reproduces this exactly so simulation can send the surrogate the same numbers the dog would receive.

Command shaping we may add (above the stock controller, never inside it): `sport_interface.CommandShaper` clamps
to the navigation caps (vx −0.30…0.60, vy ±0.30, wz ±1.0) and limits acceleration, as Unitree recommends.
`stock_move_issues()` flags anything outside the documented Move ranges.

### Validating stock command support (plan, not run)

Each step only with the user's approval for that run, in an open area, with `Damp` ready:

1. Read-only: subscribe to `/sportmodestate` (or the driver's state topics); record mode, gait and software version.
2. In place, `BalanceStand`, then 2 s each: `Move(0,0,±0.3)`, `Move(0,0,±0.6)`, then `StopMove`; record yaw rate.
3. Straight `Move(0.2,0,0)` and `Move(0.4,0,0)` for 2 s; lateral `Move(0,±0.2,0)`; record velocity tracking.
4. Through the real driver: the same as `/cmd_vel`, to measure what the dead-band boost and gains do on hardware.

Until this is done, nothing in Cross-Bot is verified on the physical Go2.

## Simulation surrogate

* Isaac Lab task `Isaac-Velocity-Flat-Unitree-Go2-v0` (rsl_rl PPO), checkpoint iteration 999 published with the
  Isaac Sim 6.0 assets, used exactly as published. Files on the Spark (not in git):
  `~/Dhruv/policies/go2/flat_checkpoint.pt`, exported `go2_flat_policy.npz`.
* Actor: MLP 48-128-128-128-12, ELU, deterministic mean, NumPy only. Observation: base linear and angular velocity
  (body), projected gravity, command (vx, vy, wz), joint position minus default, joint velocity, last action.
  Joint target = default + 0.25 × action; physics 200 Hz, policy 50 Hz; PD 25 / 0.5.
* Policy joint order (read from the Isaac Lab articulation, not assumed): `FL_hip, FR_hip, RL_hip, RR_hip,
  FL_thigh, FR_thigh, RL_thigh, RR_thigh, FL_calf, FR_calf, RL_calf, RR_calf`. Descriptor:
  `crossbot/robots/go2/go2_flat_velocity.json` (`role: simulation_surrogate`).
* The surrogate's command range is ±1 for vx, vy, wz (its training range), much narrower than the stock Move ranges.

```python
from crossbot.robots.go2.locomotion import Go2SimSurrogatePolicy, VelocityCommand
pol = Go2SimSurrogatePolicy()                      # simulation only
targets = pol.step_by_name(sim_joint_names, q, qd, lin_vel_b, ang_vel_b, gravity_b, VelocityCommand(0.5, 0, 0))
```

### Running the surrogate check on the DGX Spark

`~/Dhruv/IsaacLab` (main, 2.3.2) cannot run on Isaac Sim 6.0.1 (it imports `omni.physics.tensors.impl`) and the
Isaac Sim Python has no torch, so the check uses Isaac Lab 3.0.0-beta2.patch1 in its own folder with torch 2.10
cu130 and Isaac Lab's runtime packages installed with `pip --target` under `~/Dhruv/pydeps`.

```bash
cd ~/Dhruv/xarm_bimanual
crossbot/robots/go2/setup_isaaclab3.sh            # once; skips what already exists
crossbot/robots/go2/run_isaac_check.sh --hold      # Isaac Sim window on the Spark desktop
crossbot/robots/go2/run_isaac_check.sh --headless --seed 2 --no-mass-randomization --out runs/go2_check/x
```

`isaac_check.py` builds Isaac Lab's own `Isaac-Velocity-Flat-Unitree-Go2-Play-v0` environment with one robot,
fixes the command per phase and compares the runner's observation and targets with Isaac Lab's every step.

### Surrogate results (2026-11-11, simulation only)

* Integration: observation identical to Isaac Lab's to ≤ 2.4e-7, targets to ≤ 1.4e-7; NumPy vs torch checkpoint
  3.6e-15 (float64).
* Stand 5 s, walk vx 0.5 for 5 s, no mass randomization (seeds 1–3, two actuator settings, one visible run):
  no falls, stand height 0.345–0.353 m, walk 2.12–2.41 m, steady vx 0.44–0.50 m/s.
* Surrogate limitations: left in-place turns stall after 23–48° (right in-place and arcs turn); 4 of 9 standing
  runs fell with +1.0…1.6 kg random base mass; its standing pose is not the default pose.

These are properties of the surrogate. They are **not** claims about the stock controller or the physical Go2.
Work-around options inside simulation (for example adding a small forward speed while turning in place in the sim
bridge only) are a decision for the user and would have to be labelled as surrogate-only; no retraining.

## Released pretrained policies (simulation surrogates, 2026-11-12)

The user asked us not to train a Go2 policy and to use one that has already been released (02:11), and to use fan-ziqi/rl_sar (02:18). Everything in this section runs **in simulation only**. On hardware the physical Go2 keeps the stock Unitree Sport controller (above). rl_sar on a real robot replaces stock locomotion with low-level `LowCmd` joint PD. That would need the user's explicit, separate approval, and it is not deployed or planned. These results say nothing about the physical dog. None of the policies below is the proprietary onboard controller.

### Search and provenance

| Candidate | Weights (pinned) | License | Trained in | Real-robot use documented |
|---|---|---|---|---|
| `isaaclab_flat_6.0` (current surrogate) | Isaac 6.0 S3 `PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-Unitree-Go2-v0/checkpoint.pt`, sha256 `32039715…5c0` (the local file is byte-identical) | BSD-3 | Isaac Lab, iter 999 | none |
| `isaaclab_flat_5.x` | Isaac 5.0/5.1 S3, same path, sha256 `47ccb204…439` | BSD-3 | Isaac Lab 2.x, iter 299 | none |
| `rl_sar_robot_lab` | `fan-ziqi/rl_sar@376d42c` `policy/go2/robot_lab/policy.pt`, sha256 `9f14cb95…e9b` | Apache-2.0 | robot_lab (Isaac Lab) | rl_sar README: Go2 robot_lab deployed on the real robot |
| `rl_sar_himloco` | same commit, `policy/go2/himloco/himloco.pt`, sha256 `d9945f85…430509` | Apache-2.0 | HIMLoco (Isaac Gym) | rl_sar's Go2 FSM loads it on the real robot |

- **Official Unitree:** `unitree_rl_lab@4960b84` ships a Go2 deploy config, but its `policy_dir` points at your own training logs, so there are no released weights. `unitree_rl_gym@276801e` has no Go2 weights (the third-party DeepWiki page claiming otherwise is wrong).
- **Isaac Lab rough checkpoint (6.0, sha256 `f4af8f97…`):** not benchmarked. It needs a height scanner, which the real Go2 does not have.

Pins live in `crossbot/robots/go2/candidates.py` (`CANDIDATES`). rl_sar's three Go2 YAMLs are vendored byte-for-byte in `crossbot/robots/go2/rl_sar_configs/`, and their hashes are checked by tests.

### rl_sar contract, run with rl_sar's own code

`crossbot/robots/go2/rl_sar_bridge/` compiles rl_sar's core library (pinned checkout) into a stdin/stdout process. The library parts are `RL::InitRL`, `ComputeObservation`, `ObservationBuffer`, the libtorch model runtime, `ComputeOutput` and `joint_mapping`. The process loop is a copy of `RL_Real::GetState` → `RunModel` → `RLControl` → `SetCommand` from `rl_real_go2.cpp`, with the DDS transport replaced by frames.

- **Frame in:** `cmd[3]`, IMU quaternion `wxyz`, gyroscope, `q[12]` and `dq[12]` in Unitree SDK motor order. These are the LowState fields, and nothing else.
- **Frame out:** what would go into `LowCmd` (`q`, `kp`, `kd` per motor), plus rl_sar's PD torque.
- **Build:** `crossbot/robots/go2/rl_sar_bridge/build.sh` (Spark: libtorch 2.10 from the fvdb env, system yaml-cpp/TBB).

| | robot_lab | HIMLoco |
|---|---|---|
| Observation (per frame) | ang_vel·0.25, gravity, cmd, q−q0, dq·0.05, last action = 45 | cmd·[2,2,0.25], ang_vel·0.25, gravity, q−q0, dq·0.05, last action = 45 |
| History | none | 6 frames, newest first (270), plus a built-in estimator |
| Joint order (`joint_mapping`) | SDK: FR, FL, RR, RL | FL, FR, RL, RR |
| Default pose | hips 0, thighs 0.8, calves −1.5 | hips ±0.1, thighs 0.8/1.0, calves −1.5 |
| Action | q0 + a·[0.125 hip, 0.25] | same |
| PD / torque limit | kp 20, kd 0.5, 23.5 N·m | kp 40, kd 1, 33.5 N·m |
| Timing | 200 Hz physics, decimation 4 (50 Hz) | same |

**Parity:** the C++ bridge and the Python re-implementation (`RlSar`) differ by at most 9.1e-6 rad in joint targets (robot_lab) and 7.2e-7 rad (HIMLoco) over 200 random LowState frames (`rl_sar_bridge/parity_check.py`). This is frame-by-frame numerical parity on CPU; it does not make the closed-loop benchmark outcomes identical. In the paired headless runs (`results.json`, runs with suffix `_py`), the nominal headline checks match, but two of the six paired rl_sar conditions differ: HIMLoco `sensors` stand fails with the C++ bridge (heading −15.4°) and passes with Python (−14.7°), and robot_lab `stress` left turn passes with C++ and fails with Python. Both are marginal checks. No candidate passes all checks with either runtime, and the default is unchanged.

### Benchmark (pre-declared checks, Isaac Lab 3.0.0-beta2 Go2 on Isaac Sim 6.0.1, DGX Spark)

**Setup:**
- Script: `crossbot/robots/go2/benchmark_candidates.py`.
- Schedule: stand 4 s, forward vx 0.5 m/s for 5 s, stop 3 s, in-place left turn wz +0.5 rad/s for 4 s, in-place right turn −0.5 rad/s for 4 s.
- Conditions: `nominal`, `sensors` (+0.25 kg on the base with COM +11 mm forward: front D435i plus mount, an estimate) and `stress` (+1.5 kg).
- Each candidate runs with its own contract and PD gains; rl_sar candidates run through the rl_sar C++ bridge.

**Pass checks**, declared before any run (`PASS_CHECKS`):
- no fall
- stand: drift < 0.20 m and |heading| < 15°
- forward: steady vx within 0.10 of 0.5
- stop: settles below 0.10 m/s and 0.15 rad/s within 1.5 s
- left/right: steady |wz − cmd| ≤ 0.15 and heading ≥ 69° in the commanded direction

The measured base pose and velocity are used **only to score** runs. The policies never see them, except the Isaac Lab surrogate's own `base_lin_vel` observation, which is simulator-privileged and is one more reason it cannot be the deployed controller.

Steady-state numbers, `nominal` condition (seed 1; full data for all 22 runs in `docs/assets/go2_pretrained/results.json`):

| Candidate | Stand: yaw drift (heading) | Forward: vx | Stop: settle | Left wz (heading) | Right wz (heading) | Checks passed |
|---|---|---|---|---|---|---|
| isaaclab_flat_6.0 | 0.007 rad/s (0°) | 0.41 | 0.10 s | **0.006 (34°)** | −0.46 (−112°) | 5/6, fails left |
| isaaclab_flat_5.x | 0.002 (−4°) | 0.48 | 0.08 s | **0.00 (7°)** | **0.00 (−35°)** | 4/6; stands crouched at 0.17–0.24 m |
| rl_sar_robot_lab | **0.23 (48°)** | 0.51 | **does not settle (wz 0.15)** | 0.64 (141°) | **−0.66 (−150°)** | 3/6 |
| rl_sar_himloco | 0.03 (9°) | 0.49 | 0.12 s | **0.006 (17°)** | **−0.21 (−59°)** | 4/6 |

- **Sensors and stress conditions** (rl_sar through the C++ bridge, as in the table): the same pass/fail pattern for every candidate, with one exception: HIMLoco's stand fails under `sensors` (−15° heading). No falls in any run. Peak torque reached the candidate limit for HIMLoco (33.5 N·m) and robot_lab (23.5 N·m).
- **Diagnostic, not a contract change:** robot_lab with kp 25 (robot_lab's current training actuator) passes the right turn (−0.64 rad/s), but still drifts at zero command (0.17–0.20 rad/s).

Visible Isaac runs, `sensors` condition, Isaac viewport captured at the end of each phase:

| | stand | forward | left turn | right turn |
|---|---|---|---|---|
| current (Isaac Lab 6.0) | ![isaaclab_flat_6.0 stand](assets/go2_pretrained/isaaclab_flat_6.0_sensors_stand.jpg) | ![isaaclab_flat_6.0 forward](assets/go2_pretrained/isaaclab_flat_6.0_sensors_forward.jpg) | ![isaaclab_flat_6.0 left](assets/go2_pretrained/isaaclab_flat_6.0_sensors_left.jpg) | ![isaaclab_flat_6.0 right](assets/go2_pretrained/isaaclab_flat_6.0_sensors_right.jpg) |
| rl_sar robot_lab | ![rl_sar_robot_lab stand](assets/go2_pretrained/rl_sar_robot_lab_sensors_stand.jpg) | ![rl_sar_robot_lab forward](assets/go2_pretrained/rl_sar_robot_lab_sensors_forward.jpg) | ![rl_sar_robot_lab left](assets/go2_pretrained/rl_sar_robot_lab_sensors_left.jpg) | ![rl_sar_robot_lab right](assets/go2_pretrained/rl_sar_robot_lab_sensors_right.jpg) |
| rl_sar HIMLoco | ![rl_sar_himloco stand](assets/go2_pretrained/rl_sar_himloco_sensors_stand.jpg) | ![rl_sar_himloco forward](assets/go2_pretrained/rl_sar_himloco_sensors_forward.jpg) | ![rl_sar_himloco left](assets/go2_pretrained/rl_sar_himloco_sensors_left.jpg) | ![rl_sar_himloco right](assets/go2_pretrained/rl_sar_himloco_sensors_right.jpg) |

### Decision

**No candidate passes all pre-declared checks, so the default simulation surrogate is unchanged** (`go2/locomotion_sim_surrogate`, Isaac Lab 6.0).
- **robot_lab** is the only candidate that turns in place in both directions. Its failures are a 0.2 rad/s yaw drift at zero command and about 30 % over-tracking of yaw-rate commands.
- **HIMLoco** stands and stops cleanly but barely turns in place.

Both rl_sar policies are registered as `go2/locomotion_sim_surrogate/rl_sar_robot_lab` and `.../rl_sar_himloco` (status `implemented`, not the default). Making either one the default needs the user's decision on which failed check to waive.

Three of four candidates are weak at turning left in place in this simulator. That may be a property of this Isaac Go2 asset or physics setup rather than of the policies, but it is **not established**: an attempt to swap in Unitree's `go2_description` URDF failed in the importer (only `base` came through), and rl_sar's own MuJoCo/Gazebo sim-to-sim was not run. Nothing here may be read as a property of the physical Go2.

## Not verified

- Released-policy benchmark: one seed per condition (the runs are deterministic apart from the startup events); no rough terrain, pushes or arcs; rl_sar sim-to-sim in its own MuJoCo/Gazebo scenes not run; asset-sensitivity check with Unitree's URDF not completed.

* Nothing has run on the physical Go2 in Cross-Bot. Stock behaviour (turning, speed tracking, the driver's shaping
  on hardware) is unmeasured.
* Go2 variant and software version, and whether the live driver uses the launch-file or node-default shaping.
* The WebRTC path is the community driver the user already runs, not Unitree's DDS SDK; both use the same sport
  api ids.
