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

## Not verified

* Nothing has run on the physical Go2 in Cross-Bot. Stock behaviour (turning, speed tracking, the driver's shaping
  on hardware) is unmeasured.
* Go2 variant and software version, and whether the live driver uses the launch-file or node-default shaping.
* The WebRTC path is the community driver the user already runs, not Unitree's DDS SDK; both use the same sport
  api ids.
