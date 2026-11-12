# Unitree Go2 body

How the Go2 walks in Cross-Bot, in simulation and on the real robot, and what has been verified.

## One velocity interface, two backends

Everything above locomotion (Nav2, the LangGraph agents, AgentCanvas body graphs, teleop) commands the Go2 with one
body-frame velocity: `VelocityCommand(vx, vy, wz)` in `crossbot/robots/go2/locomotion.py`. These are exactly the three
numbers of the real robot's sport-mode `Move(vx, vy, vyaw)`.

| | Real Go2 | Simulation (Isaac Sim 6 + Isaac Lab) |
|---|---|---|
| Who walks the robot | Built-in sport-mode controller on the robot | `Go2FlatVelocityPolicy` (Isaac Lab RL policy, NumPy) |
| Velocity input | `Move(vx, vy, vyaw)`: `unitree_api/msg/Request` on `/api/sport/request`, `api_id` 1008, parameter JSON `{"x": vx, "y": vy, "z": vyaw}`; stop = `StopMove` (1003) | the same `VelocityCommand`, fed into the policy observation |
| ROS 2 entry point | `geometry_msgs/Twist` on `/cmd_vel` -> go2_robot_sdk driver (`gen_mov_command`, Spark `~/Dhruv/sparky/ros2_ws`) -> `Move` | the same `/cmd_vel` mapping via `VelocityCommand.from_twist` (bridge node: Nav2 / sensors workstreams) |
| Joint-level control | hidden inside sport mode | policy at 50 Hz -> joint position targets -> PD (kp 25, kd 0.5) at 200 Hz |

Mapping: `/cmd_vel.linear.x -> vx` (forward, m/s), `linear.y -> vy` (left, m/s), `angular.z -> wz` (yaw rate, rad/s,
counter-clockwise positive), all in the base yaw frame (REP 103). `VelocityCommand.to_sport_request()` returns the
exact request the robot receives, so a log of commands is directly comparable between sim and hardware.

Command range: the policy was trained on vx, vy, wz each in [-1, 1]; `build_observation` clamps to that range (and
replaces non-finite values with 0). The real sport mode accepts more; the user's existing go2_robot_sdk launch files
cap `/cmd_vel` lower (for example `cmd_vel_max_linear_x` 0.40 to 0.75 m/s, `cmd_vel_max_angular_z` 0.80 to 0.90 rad/s).
Keep commands inside both so sim and real see the same inputs.

The policy never runs on the real Go2. Low-level (LowCmd) control of the real robot is out of scope; if it is ever
needed, `GO2_SDK_MOTOR_ORDER` and `reorder()` map the SDK motor order (FR, FL, RR, RL x hip, thigh, calf) to the
policy order by joint name.

## The simulation policy

* Task `Isaac-Velocity-Flat-Unitree-Go2-v0` (Isaac Lab, rsl_rl PPO), checkpoint iteration 999 published with the
  Isaac Sim 6.0 assets. Files on the Spark (not in git): `~/Dhruv/policies/go2/flat_checkpoint.pt`, exported weights
  `go2_flat_policy.npz` (W0..W3, b0..b3).
* Actor: MLP 48-128-128-128-12, ELU, deterministic mean. NumPy only, so it runs in Isaac Sim's Python, in a ROS 2
  node or in tests.
* Observation (48): base linear velocity (body), base angular velocity (body), projected gravity, command
  (vx, vy, wz), joint position minus default, joint velocity, last action.
* Action: joint target = default + 0.25 x action. Defaults: hips FL/RL +0.1, FR/RR -0.1, front thighs 0.8, rear
  thighs 1.0, calves -1.5.
* Rates: physics 200 Hz (dt 0.005), policy 50 Hz (decimation 4).
* Policy joint order (read from the Isaac Lab articulation, not assumed): `FL_hip, FR_hip, RL_hip, RR_hip, FL_thigh,
  FR_thigh, RL_thigh, RR_thigh, FL_calf, FR_calf, RL_calf, RR_calf` (`_joint` suffix). Everything robot-specific is in
  `crossbot/robots/go2/go2_flat_velocity.json`, with provenance.

```python
from crossbot.robots.go2.locomotion import Go2FlatVelocityPolicy, VelocityCommand
pol = Go2FlatVelocityPolicy()                     # loads ~/Dhruv/policies/go2/go2_flat_policy.npz
cmd = VelocityCommand.from_twist(0.5, 0.0, 0.0)   # /cmd_vel
targets = pol.step_by_name(sim_joint_names, q, qd, lin_vel_b, ang_vel_b, gravity_b, cmd)  # every 20 ms
```

## Running the Isaac check on the DGX Spark

`~/Dhruv/IsaacLab` (main, 2.3.2) cannot run on Isaac Sim 6.0.1: it imports `omni.physics.tensors.impl`, which 6.0
no longer ships, and the Isaac Sim Python has no torch. The check therefore uses Isaac Lab 3.0.0-beta2.patch1 (the
release that targets Isaac Sim 6.0.x) in its own folder, with torch 2.10 cu130 and Isaac Lab's runtime packages
installed with `pip --target` under `~/Dhruv/pydeps`, so the shared Isaac Sim install is untouched.

```bash
cd ~/Dhruv/xarm_bimanual
crossbot/robots/go2/setup_isaaclab3.sh            # once; skips what already exists
crossbot/robots/go2/run_isaac_check.sh --hold      # Isaac Sim window on the Spark desktop, stays up afterwards
crossbot/robots/go2/run_isaac_check.sh --headless --seed 2 --no-mass-randomization --out runs/go2_check/x
```

`isaac_check.py` builds Isaac Lab's own `Isaac-Velocity-Flat-Unitree-Go2-Play-v0` environment (PhysX, flat plane,
training materials, DCMotor actuator) with one robot, fixes the command per phase (no resampling, no heading control,
terminations off so falls are measured), and drives it with the NumPy runner. Every step it compares the runner's
observation with Isaac Lab's observation manager and the runner's targets with the action term. Options:
`--schedule name:s:vx:vy:wz,...`, `--seed`, `--sim-device cpu|cuda:0`, `--actuator task|usd`,
`--no-mass-randomization`. Output: `summary.json` and a per-step `trace.json`.

## Verified (2026-11-11, DGX Spark)

* Joint order: Isaac Lab articulation and action term both list the order above; the descriptor matches.
* Observation and actions vs Isaac Lab: max |difference| 2.4e-7 over all steps of every run (all 7 terms), joint
  targets vs `processed_actions` 1.4e-7.
* NumPy forward vs the torch checkpoint (4096 random observations): 3.6e-15 in float64, 6.4e-6 vs float32 torch.
  `tests/test_go2.py` repeats this against the fvdb torch env when present.
* Physics, default schedule (stand 5 s, vx 0.5 for 5 s, wz +0.5 for 4 s), PhysX CPU, base-mass randomization off,
  seeds 1 to 3 plus a visible-window run: no falls; stand height 0.345 to 0.353 m, stand drift 0.03 to 0.11 m and
  2 to 10 deg in the runs inspected; walk 2.12 to 2.41 m in 5 s, steady vx 0.44 to 0.50 m/s, base height 0.29 m, max tilt 9 deg.
* Visible window: the same check runs with the Isaac Sim window on the Spark desktop (36.8 s wall for 14 s sim).

## Known problems with this checkpoint (measured, not fixed)

* Turning left in place stalls: with wz +0.5 (or +1.0) and vx = vy = 0 the robot turns 23 to 48 deg (90 deg at +1.0)
  in the first second, then stands still (steady wz 0.0 to 0.13 rad/s) in every run where the robot was still up
  (11 of 15 matrix runs and 5 default-schedule runs). Turning right in place
  works (wz -0.5: -84 to -109 deg in 4 s, steady -0.33 to -0.44 rad/s), and an arc (vx 0.3, wz +0.5) turns 129 deg
  in 6 s. The observation is identical to Isaac Lab's, so this is the policy, not the integration.
* Fragile when standing with extra base mass: with the task's startup mass randomization on (+1.0 to +1.6 kg on the
  base in these seeds), 4 of 9 runs fell during the first 5 s of standing (CPU task actuator 1/3, CPU go2.usd
  actuator 2/3, GPU PhysX 1/3), torques saturating at 23.5 N m first.
* The learned stance is not the default pose: standing with zero command the front thighs sit about 0.55 rad
  straighter than default and the base is 0.35 m high (spawn 0.40 m); while walking it crouches to 0.29 m.
* Actuator ambiguity: the task config limits every joint to 23.5 N m and 30 rad/s, while `go2.usd` (Isaac 6.0 assets)
  declares hip/thigh 23.7 N m and 30.1 rad/s, calf 45.43 N m and 15.70 rad/s (Isaac Lab 3.0.0 final uses those). The
  checkpoint does not record which it was trained with; results above are similar under both.

Fix options (need a decision): retrain the flat Go2 policy locally with Isaac Lab on the Spark GPU with more
standing and in-place-turn commands (rel_standing_envs, yaw-only commands) and the go2.usd actuator limits, or keep
this checkpoint and have the sim velocity bridge turn in place with a small forward component. Neither affects the
real robot, which uses sport mode.

## Not verified

* Nothing here has run on the real Go2. The sport-mode mapping is taken from the go2_robot_sdk driver on the Spark
  and the Unitree API ids; the real velocity limits of sport mode were not measured.
* No ROS 2 bridge node in this module yet: `/cmd_vel` in, joint states and odometry out in Unitree topic names is
  the sensors / Nav2 workstreams' interface. The policy runner and `VelocityCommand.from_twist` are what it should call.
* Rough terrain (`rough_checkpoint.pt` needs a height scan) and the Newton physics backend were not tested.
