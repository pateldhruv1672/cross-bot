# Integration pilot: G1 + Revo2 and Go2 in the coffee lab (visible Isaac Sim)

One launcher runs both robot controllers with real physics in the coffee-service lab, records everything, and exposes
the hooks the sensor, Nav2 and agent workstreams plug into. **This is a controller pilot, not the coffee demo:** no
coffee is made or served, no navigation stack drives a robot, no agent is in the loop. What is and is not running is
listed under [Readiness](#readiness).

Code: `crossbot/pilot/` (no Isaac: safety, schedules, map guard, recorder, metrics, hooks), `tools/pilot/coffee_pilot.py`
(Isaac launcher), `tests/test_pilot.py` (19 tests, part of the auto-sync gate).

## Run it

Laptop (Isaac Sim 6.0.1 at `C:\isaac-sim`, RTX 5080), after `tools/envs/open_coffee_lab.py --rebuild` once:

```powershell
cd C:\Users\Dhruv\robotics\xarm_bimanual
C:/isaac-sim/python.bat tools/pilot/coffee_pilot.py                      # default schedules, cameras on, ~45 s wall
C:/isaac-sim/python.bat tools/pilot/coffee_pilot.py --lower agile --hold 120
C:/isaac-sim/python.bat tools/pilot/coffee_pilot.py --g1 "stand:3,walk:4:0.3,stand:2" --go2 "stand:2,external:30" --no-cameras
```

Options: `--lower gr00t|agile` (G1 lower body; GR00T default), `--g1` / `--go2` schedules
(`crossbot/pilot/schedule.py`; phases `name:seconds[:vx:vy:wz]`, G1 also `reach`, `hands`, `home`; `external` phases
take commands from the inbox), `--no-g1`, `--no-go2`, `--no-cameras`, `--cam-hz`, `--go2-actuator dcmotor|implicit`,
`--gate-timeout`, `--hold`, `--max-wall`, `--out`. Policy weights are read from `~/Dhruv/policies/{g1,go2}` (copied
from the Spark, not in git; their sha256 is written to `meta.json`).

Results: `runs/pilot/<stamp>/` (not in git): `summary.json`, `meta.json`, `events.jsonl`, `states/{g1,go2}.jsonl`,
`frames/<cam>/…`, `frames/index.jsonl`, `preview.mp4`, `contact_sheet.jpg`.

## What runs

| | |
|---|---|
| Scene | `envs/coffee_lab/usd/coffee_lab.usda` as built (placeholder floor plan), PhysX 200 Hz TGS, CPU dynamics with MBP broadphase. All launcher edits go to the session layer; the file on disk is untouched. |
| G1 | `G1WholeBodyController` at 50 Hz (GR00T Balance/Walk lower body, IK upper body, arm gravity feed-forward, `Revo2SimBackend`). Fixes from `crossbot/robots/g1/isaac_check.py`: the 10 zero-range fingertip joints locked at 0, finger armature 1e-3 kg m², finger kp 2 / kd 0.05. |
| G1 dock pin | `/World/Robots/g1/robot/Physics/root_joint` stays enabled until `ReleaseGate` passes: the controller has run on the pinned robot for 25 consecutive ticks with finite outputs, leg tracking ≤ 0.12 rad, joint speed ≤ 1.5 rad/s, tilt ≤ 8°. On timeout (5 s) or a non-finite output the gate fails closed: the pin stays, the G1 controller stops, the run continues for the Go2 and the failure is in `summary.json`. The pin is released at runtime (`physics:jointEnabled = false` in the session layer, timeline keeps playing); the launcher checks both articulation views afterwards and rebinds/restores state if a view was invalidated, and checks that the pelvis actually moves. |
| Go2 | `Go2FlatVelocityPolicy` at 50 Hz, torques from the training DC-motor model (`pd_torque`, Isaac Lab DCMotorCfg) every physics step with PhysX drive gains at 0; standard mass (no randomization). No velocity workaround: commands go to the policy unchanged (it clamps to its trained range). |
| Forward guard (Go2) | Every 0.1 s the straight path along the measured heading is checked on `envs/coffee_lab/maps/coffee_lab.yaml` plus the layout's people as 0.3 m discs (the static map omits people on purpose), robot radius 0.40 m, stop distance 0.30 m + 0.5 s of travel. If blocked, forward velocity is zeroed and a `go2_forward_guard` event is logged. It never steers or plans. |
| Safety | Fall monitors (G1 pelvis < 0.50 m or tilt > 35°: legs to damping; Go2 base < 0.15 m or tilt > 50°: damping torques). Soft stop: create `STOP` in the run directory, or any controller exception: zero velocities, arms hold, balance keeps running, run ends 2 s later. Wall-clock limit `--max-wall`. |
| Cameras (recording) | `g1_head_d435i`: the repo's D435i rig (`d435i_rig.py`: colour + stereo pair, documented observation model, colour-aligned depth) mounted at the G1 URDF `d435_link` on `torso_link` (xyz 0.0576 0.0175 0.4299, pitch 0.8308 rad), 848×480. `scene_g1`, `scene_go2`: fixed external cameras, RGB 640×360, 80° HFOV, **not robot sensors**. Frames at 10 Hz sim time; `index.jsonl` gives each frame's sim time and its render-time colour optical pose in the world (+Z forward, +Y down, as `crossbot/hal/contract.py`). The head pose is computed from the PhysX torso pose at capture; an up-to-one-frame render lag is not measured. |
| Recording | Per 50 Hz tick: G1 command, pin/gate state, pelvis pose and velocities, 29 q/qd, q targets, kp/kd, tau_ff, Revo2 commands, hand joint q/targets, physical wrist errors vs the IK targets (PhysX link poses, in `torso_link`); Go2 requested and effective command, guard flag, sport-mode request, base pose, body velocities, projected gravity, 12 q/qd, policy action, targets, torques. |

## Measured (laptop RTX 5080, Isaac Sim 6.0.1, 2026-11-11 22:13 PST, run `pilot_20261111_v2`, commit 46ad481)

Default schedules: G1 `stand:4, reach:6, hands:5, home:3, stand:2` after release; Go2 `stand:3, turn_right:3 (wz −0.5),
stand:1, walk:5 (vx 0.3), stand:1.5, turn_left:3 (wz +0.5), stand:2`.

* Run: 20.6 s simulated in 41.5 s wall (0.50× real time) with the window and three cameras (five render products);
  29.8 rendered fps. G1 controller 2.6 ms per tick (median), Go2 policy 0.07 ms. 205 frames per camera, 0 dropped,
  0 write errors. No errors, no falls.
* G1 release gate: ready at t = 0.58 s (25 good ticks; leg tracking 0.027 rad, joint speed 0.13 rad/s, tilt 0.0°).
  Runtime release worked: both articulation views stayed valid, the pelvis dropped from 0.785 m to 0.750 m in 0.5 s
  (soles 5.4 cm above the floor while pinned with GR00T's default pose) and moved 4.8 cm.
* G1 free standing (1000 ticks, 20 s): pelvis 0.747 m mean (GR00T command 0.74), min 0.744 m, tilt max 4.2° (during
  the drop), xy drift 6.0 cm (mostly the drop).
* G1 arm IK (standing, no contact or payload): both wrists move 102.6 mm from the start pose to targets in
  `torso_link` (left 0.294 0.194 0.034, right 0.294 −0.194 0.034 m) and reach them to 0.07 mm median / 0.50 mm max
  (rotation 0.01°), measured on PhysX link poses 1.5 s after the reach starts and during the hand cycle; back to the start
  pose to 0.02 mm. This is much smaller than the 5–13 mm in `docs/ROBOT_G1.md`, which was measured while walking.
* Revo2: pinch → open → power → open; hand joints track their targets within 0.0074 rad median, 0.0088 rad max
  (0.8 s after each change).
* Go2 (standard mass, Isaac Lab simulation surrogate policy, not the stock Unitree controller): stand 0.336 m, tilt ≤ 4.1°, yaw drifted −6.2° in 3 s standing. Turn right (wz −0.5): −77.5°
  in 3 s, steady −0.47 rad/s (90 % of command). Walk (vx 0.3) after the turn, heading ≈ +x: steady 0.22 m/s before the
  guard (73 % of command), 0.65 m. **Forward guard stopped it at (1.13, 1.69) at t = 9.8 s** (0.42 m clear of
  0.45 m look-ahead; standing visitor / chair discs ahead), and again at 10.5 s. **Turn left (wz +0.5): 15.6° in 3 s,
  steady 0.011 rad/s (18 % of the commanded yaw)**: the in-place left-turn stall of the Isaac Lab **simulation
  surrogate** checkpoint (`docs/ROBOT_GO2.md`) reproduced in this scene (a surrogate property, not a claim about the
  stock physical Go2 controller); it then drifted −14° while standing. Not worked around.

Recording: laptop `C:\Users\Dhruv\robotics\xarm_bimanual\runs\pilot\pilot_20261111_v2\`. Preview (H.264) and contact
sheet in Mana Storage `crossbot/pilot/pilot_20261111_v2/`.

## Robot lidars (G1 MID-360, Go2 L1)

The launcher attaches both lidars with the sensors workstream's API (`crossbot.sensors.isaac_rig.attach_lidar`,
`crossbot.sensors.specs.load_suite`, commit e9cc7e2) at their URDF mounts: MID-360 on G1 `torso_link`
(0.0002835, 0.00003, 0.41618, pitch 0.0401 rad, frame `livox_frame`), L1 on Go2 `base` (0.28945, 0, −0.046825,
pitch 2.8782 rad, frame `utlidar_lidar`). `SimulationApp` is created with `enable_motion_bvh` (required by that
contract). Each scan is recorded (`lidar/<name>/<idx>.npz`: xyz in the sensor frame, per-point time offsets) with the
sensor pose in the world from the PhysX parent-link pose at fetch time, and per-scan statistics; the run ends with
`lidar_topdown.png` (returns 0.05–2.0 m high over the Nav2 map). `--no-lidar` skips them.

Measured on the laptop with the sensors fix (dc629c1; run `pilot_20261111_v4_lidarfix`, launcher 889e204, 20.6 s,
206 scans each, 0.38× real time with lidars + cameras). The rigs now mount under the assets' own `mid360_link` /
`radar` links; mount check against the URDF: 1.5e-16 m / 1e-4° (G1), 1.0e-8 m / 2e-6° (Go2). This run used the
rebuilt coffee lab v2 (layout commits b85b9c9..cad3288, USD written 22:58): the G1 dock is now at (1.85, 11.25).

| | points / scan | elevation (sensor frame) | range | point-time span | returns 0.05–1.0 m within 1.5 m of the robot |
|---|---|---|---|---|---|
| G1 MID-360 | 19,829 (19,793–19,857) | −7.2 … 52.2° | 1.14 … 12.3 m | 100 ms | 0 per scan |
| Go2 L1 | 2,064 (2,042–2,134) | 0.8 … 89.3°, roughly uniform (no gap from the Go2 head) | 0.16 … 12.2 m | 100 ms | 150 per scan, nearest 0.15 m |

World heights of the returns (every 20th scan): MID-360 43 % ceiling (2.65–2.75 m), 0.06 % above 2.75 m, 2 points
below the floor (main entrance threshold). L1 1.3 % below −0.05 m, spread over the whole room at long range: the
scan is projected with one pose (the parent link at fetch time) while its points span 100 ms of a walking, turning,
tilting Go2, so these are motion-distortion residuals of the pilot's projection, not sensor error. A consumer that
needs metric accuracy at range must de-skew per point (`t_offset_ns`) with the odometry.

The G1 MID-360 now sees the whole room (walls, ceiling, kitchenette, station, desk, tables), and still nothing low
within 1.5 m of the G1 (no return closer than 1.14 m). That is the head-mount geometry (`docs/NAVIGATION.md`), so the
head D435i depth must feed the G1 local costmap in addition to the MID-360. The lidars are recorded only: not
published on ROS and not consumed by SLAM or Nav2 yet.

## Perception → memory → navigation goal (offline-tested, not live)

Contract owners: perception `crossbot/perception` (memory-ingest-v1 records), memory `crossbot/memory`
(`MemoryGraph.ingest_observation`, Neo4j), Nav2 `crossbot/nav_stack`. The pilot adds the last link:

* Perception → memory is the perception workstream's `crossbot/perception/memory_bridge.py` (`ingest_frame_result`):
  explicit stamped world→map transform (identity only when declared, as in simulation), explicit sim→unix clock offset
  (memory requires unix seconds), unresolved identities sent without an entity id, never layout priors. An earlier
  pilot-side copy of this glue (c0e9c20) was removed so there is one path.
* `crossbot/pilot/goal_resolver.py`: a fused map-frame pose → Nav2 goal (`map` frame, free approach pose at robot radius
  + half extent + margin + 2σ, facing the object, tolerance ≥ max(0.2 m, 2σ)), checked on the Nav2 map plus people
  discs. Refused by named rule: unknown entity, non-map frame, layout prior without `allow_layout` (with it the goal says
  `source: layout`), `missing`, `possibly_moved`, stale, clock mismatch, σ above limit, no free approach.

Tested (`tests/test_pilot.py`, no SAM 3, no Neo4j, no Nav2 execution): a synthetic RGB-D frame goes through the real
`PerceptionPipeline` with given 2D detections → `memory_bridge.ingest_frame_result` → in-memory `MemoryGraph` (object fused at
(1.993, 3.007, 0.100) m, σ 0.075 m, true (2.0, 3.0, 0.1)) → goal 0.754 m from it, facing it, `source: perception`.
The perception workstream's pilot adapter (`crossbot/perception/adapters/recordings.py`) reads the pilot's recordings:
run `pilot_20261111_v4_lidarfix` head D435i frames (copied to the Spark, `~/Dhruv/sim_bridge/datasets/pilot/`, SHA-256
checked) pass its frame checks (11/11 sampled; 93 % valid aligned depth).

Not done: SAM 3 on these frames, ingestion into the shared Neo4j namespace, and a robot driving to a memory-resolved
goal (needs the Nav2 bridge above). Nothing here is an end-to-end spatial integration yet.

Go2 front D435i check (run `pilot_20261112_v5_go2cam`, 60320b7, committed station baseline 3df3c88, which is NOT the
settled coffee station): 205 frames at 10 Hz alongside the G1 head D435i, two scene cameras and both lidars; aligned
depth 94–98 % valid, median 0.93–1.11 m; optical axis at start (0.03, 0.955, −0.295), i.e. along the Go2's +y heading
and pitched down ~17° (0.26 rad mount + body pitch), camera 0.40 m above the floor. At t = 10 s it sees a standing
person's legs at close range and a seated guest's table with chairs further away: from 0.4 m the camera sees people's
lower bodies, which the `person` detector must handle. Scene cameras now frame the G1 at its new dock (1.85, 11.25) and
the Go2 at (0.50, 1.70). Controllers and lidars as before (G1 0.747 m, Go2 right turn −77.5°, 19.8k / 2.1k points per
scan); 0.36× real time with 4 camera rigs and 2 lidars. No SAM 3, memory or navigation in this run.

## Serving workflow (user, 2026-11-11 23:52) and what integration provides

Recorded at Firebase `apps/xarm-bimanual/state/servingWorkflow`. The task definition (steps, preconditions, effects,
success checkers) belongs in the coffee-lab env pack of the generalized core (robot resumes, skill registry); this
table is the integration view: which robot, which skill, what passes between steps through shared memory, and what is
actually verified today. Nothing below runs as a flow yet.

| step | robot / skill (manifest primitive) | reads from memory | writes to memory (effect) | verified today |
|---|---|---|---|---|
| 1 locate customers | Go2: survey (Nav2 waypoints) + perceive `person`, `chair` (front camera, SAM 3) | seat/region priors (`source: layout`) | `person` entities with map-frame pose, σ, `located_in` seat region (`source: perception`) | Go2 stand/walk/right turn in the scene; left in-place turn stalls (needs user decision); L1 lidar full coverage; Go2 front D435i recorded in the pilot (v5); Nav2 not in physics; SAM 3 `person` on Go2 frames not run |
| 2 make coffee | xArm arm nearest the machine: pick cup → place under spout → `press` → wait → place on handover spot | machine, cup, handover-spot poses | cup at handover spot, filled | station being re-laid out (coffee_env); reach + button-press check exists (3df3c88); no episode, no policy |
| 3 cup to tray | other xArm arm: `pick` at handover spot → `place` on tray | cup, tray poses | cup on tray | datagen task family planned; nothing run |
| 4 deliver | G1: bimanual tray pick (Revo2) → navigate to a memory-resolved goal near the customer → hand over / set down | tray pose; customer `person` entity | tray delivered; customer served | G1 stands in the scene (GR00T, 0.747 m, no falls); walking verified only headless on the Spark, not in this scene; tray grasp not started; goal from memory: `goal_resolver` offline only |

Integration hooks per step: (1) Go2 front D435i rig in the launcher + frames to perception + `memory_bridge` into the
shared Neo4j namespace; (4) `goal_resolver.resolve_goal(poses, <person entity>, "g1", ...)` → Nav2 goal → `/cmd_vel`
into the G1 controller through the guard. Goals to people use the person's extent plus margin, and people stay
obstacles (layout discs now, perceived people later). Customer goals are refused if the person is stale, missing
or only a layout prior.

## Hooks for the other workstreams

* **External commands** (agents, teleop, a `/cmd_vel` bridge): append JSON lines to `<run>/commands.jsonl`, e.g.
  `{"robot": "go2", "vx": 0.2, "vy": 0, "wz": 0, "duration_s": 1.0, "source": "nav2"}`. They apply only in `external`
  phases (Go2) or `external` / after the schedule (G1), expire after `duration_s` (≤ 30 s), pass the same guard and
  policy clamps, and are counted / rejected with reasons in `summary.json`.
* **Live observation**: `<run>/live_state.json`, rewritten atomically every 0.5 s with both robots' measured poses,
  phases, command vs measured body velocity, and stop state.
* `HK.workstream_status()` records in `meta.json` which integrations exist in the checkout; all report
  `wired_in_pilot: false` today.

## Readiness

| piece | state |
|---|---|
| G1 balance + gated pin release + arm IK + Revo2 in the coffee scene | **runs** (visible, measured above) |
| Go2 stand / walk / turn with the Isaac Lab simulation surrogate | **runs**; surrogate left in-place turn stalls; right in-place sweep 97 % of command (live5). Not the stock physical controller |
| Recording (states, actions, RGB, D435i depth / aligned / truth, poses, preview) | **runs** for the pilot cameras |
| G1 walking in the scene | not exercised in the default schedule (verified headless on the Spark only) |
| Coffee manipulation (cups, tray, espresso machine, xArm station) | **not started** |
| G1 MID-360 / Go2 L1 lidars | **attached and recorded** (19.8k / 2.1k points per scan); bridged robot's lidar published on ROS 2 and consumed by slam_toolbox (PR #37); G1 not run live on ROS |
| Other sensors (IMUs, Go2 cameras) | IMU rig exists in `crossbot/sensors` but has not been run; not attached here. The pilot's head D435i is the repo's D435i rig at the URDF mount, not a sensors-workstream G1 profile. |
| Nav2 | connected live (`--ros go2`, PR #37): bringup active, /cmd_vel reaches the Go2 (165 commands in live5) but **no goal reached yet** (see below) |
| Perception → memory → Nav2 goal | live SAM 3 ingestion from the pilot's ROS camera into Neo4j verified (live2-live5, below); memory-resolved Nav2 goal not run |
| Agents (LangGraph + AgentCanvas) | code exists (`crossbot/agent`, `crossbot/bodies`); not driving this pilot |
| Full coffee demo | **no** |

### Nav2 integration: what is missing (exact)

Nav2 runs on the Spark (ROS 2 Jazzy). The laptop simulation already reached the Spark over Tailscale with ROS 2
(`sim_node.py`, `ROS_DOMAIN_ID=43`, `fastdds.xml`), so the transport exists. Still needed, in this order:

1. **Lidar on ROS**: the lidars are attached with full coverage (above); still missing is publishing
   with `LidarRosPublisher` (`/livox/lidar` frame `livox_frame`, `/utlidar/cloud` frame `utlidar_lidar`, Go2 re-cut
   to 15 Hz with `ScanRechunker`), `/clock`, and the TFs `torso_link → mid360_link → livox_frame`,
   `base → radar → utlidar_lidar`. The G1 head D435i depth must join the G1 local costmap.
2. **Estimated odometry and IMU bridges** in the launcher: `nav_msgs/Odometry` twist from a leg-odometry estimate (not
   the PhysX root velocity, which is ground truth) and `sensor_msgs/Imu` from the pelvis / base IMU with noise per the
   sensors workstream. Ground truth goes to `/ground_truth/odom` for evaluation only.
3. **`/cmd_vel` → controllers**: a ROS 2 subscriber in the launcher that feeds `VelocityCommand.from_twist` (Go2) and
   `BaseCommand` (G1) through the same guard, with Nav2's limits (Go2 vx −0.30..0.60, G1 vx −0.25..0.40), a 0.5 s
   command timeout, and logging of commanded vs measured motion. No stage teleports.
4. **TF**: the scene publishes the robots' URDF TF (`publish_sensor_tf:=false` in the Nav2 launch files) and the Nav2
   `map` frame equals the lab frame.
5. **G1 costmap fusion**: the head MID-360 cannot see below about 1.06 m within 1 m (Nav2 test geometry); chairs and
   tables need the head D435i depth as a second (voxel) costmap source before G1 navigation is called safe.
6. **Go2 turning (simulation surrogate only)**: Nav2 may command in-place left turns that the Isaac Lab surrogate
   checkpoint does not execute. No retraining (user, 2026-11-12 01:52); the physical Go2 keeps the stock Unitree
   controller. In simulation, start runs with an in-place right sweep and keep any forward-arc turning behind a
   collision check. Items 1-4 are done in PR #37 (status table above).


## Live ROS 2 / Nav2 / perception runs (2026-11-12)

Laptop visible Isaac Sim 6.0.1 (pilot `--ros go2`, branch `pilot/continuous-exploration` 16c118d) → DGX Spark ROS 2
Jazzy, `ROS_DOMAIN_ID=44`. Go2 locomotion = **Isaac Lab simulation surrogate**, not the stock Unitree controller.
Runs are simulation only; no hardware moved.

| run | what ran | measured result |
|---|---|---|
| `pilot_20261112_live2` | pilot + Nav2 (SLAM/EKF for TF) + `live_ingest.py --source ros` (SAM 3, Neo4j `test:pilot_live2`), scripted 8 s right turn | 25 keyframes, 14 observations, 0 errors, lag p50 0.85 s / p95 1.1 s; people at (1.25, 2.76), (1.97, 3.69), (5.52, 2.78) m, 0.1–0.3 m from where the authored layout put them (layout used for checking only) |
| `pilot_20261112_live3_nav` | + Nav2 PR #43 (f6ca0b9) and `mission.py` | **mission crashed at import**: `python3` resolved to conda 3.13 without rclpy, so no goal was sent and the Go2 stood still (the robot in the user's 01:39 photo was in a run with no navigation goal) |
| `pilot_20261112_live4_nav` | + 40 s in-place right sweep | sweep −1331° in 40 s (achieved 97 % of −0.6 rad/s); mission never started (clock-wait bug in my script) |
| `pilot_20261112_live5_nav` | same, mission started at sim ≈ 60 s with system Python | Nav2 sent `/cmd_vel` only between sim 78.7 and 84 s (165 messages, tiny back-up/yaw), then nothing; **no goal reached**, closest 1.03 m to goal 1. The mission result JSON is on the Spark, which went offline at 02:31, so the reason Nav2 stopped is not known yet |

![Go2 in-place right sweep on its dock, scene camera](assets/pilot/pilot_20261112_live5_nav/contact_sheet.jpg)

*`pilot_20261112_live5_nav`, laptop `scene_go2` camera, t = 0.1–33 s: the Go2 (surrogate policy) turns in place on
its orange dock mat in the room corner beside the seated customer, at the start of the run, before Nav2 had goals.
It never leaves the dock in this run.*

![Go2 ground-truth path versus the two Nav2 goals](assets/pilot/pilot_20261112_live5_nav/trajectory.png)

*Same run, ground-truth Go2 path in the lab frame (evaluation only, never fed to Nav2), plotted from the recorded
states. Orange points = moments with a Nav2 `/cmd_vel` applied. Goals (1.6, 1.7) and (1.6, 0.9) with 0.35 m circles:
neither reached. **Failure, not success.***

![Go2 L1 lidar top-down accumulation](assets/pilot/pilot_20261112_live5_nav/lidar_topdown.png)

*Same run, recorder's top-down accumulation of the Go2 L1 scans (sensor data as published to SLAM).*

### Simulation-only inputs in this path (audit against the sim-to-real contract)

| input | where | status |
|---|---|---|
| `/odom` | `ros_io.LegOdometry` integrates the simulator's articulation body twist with scale noise | **sim stand-in**. Hardware: stock Go2 sport-state odometry / leg-IMU estimate. Not ground truth, but derived from privileged sim velocity |
| `world → map` | pilot publishes the simulator start pose | **declared**; hardware needs a calibrated start pose or relocalisation |
| `--sim-world-is-map` | live_ingest declares TF `world` = memory map | sim-only declaration; checked against layout people positions (0.1–0.3 m) |
| `/ground_truth/odom` | published for `mission.py` scoring | evaluation only; must never feed Nav2 or agents |
| scripted right sweep | pilot `--go2` schedule | to move into the exploration executor (as a velocity command with a collision check) |

## Known gaps

* Floor plan is a placeholder (`docs/COFFEE_LAB.md`); people are static.
* The G1 starts with soles 5.4 cm above the floor (GR00T default pose at the dock pin height) and drops on release.
* `scene_go2` still shows the standing visitor in the left of the frame (not occluding the Go2).
* The guard is a straight-line check on a static map plus known people; it does not see doors, moving obstacles or
  other robots.
* `preview.mp4` from OpenCV is MPEG-4 Part 2 (`mp4v`); browsers may need the H.264 copy made afterwards.
* One run per configuration; AGILE lower body not run in this scene yet.


## Go2 navigation in simulation: sim-only command shaper and exploration through the actuator gate (go2nav, 2026-11-12)

### SIM-ONLY surrogate command shaper (default OFF)

`crossbot/pilot/command_shaper.py`, config `configs/pilot/go2_sim_shaper.json`, enabled only with
`coffee_pilot.py --ros go2 --go2-sim-shaper configs/pilot/go2_sim_shaper.json`. It sits in the pilot between Nav2's
`/cmd_vel` (after collision_monitor and scan_guard) and the Isaac Lab surrogate policy. The physical Go2 keeps the stock
Unitree controller; shared `configs/nav2` and the hardware driver path are unchanged. Runs that use it record
`go2_sim_shaper` in `meta.json`/`summary.json` and `sim_shaper` (requested / shaped / override) per tick in
`states/go2.jsonl`; the achieved velocity is the simulator body velocity in the same record.

Rules: exact zero stays zero (|v| below 0.01 m/s / 0.02 rad/s counts as zero); a nonzero command below the measured
minimum effective command is raised to exactly that minimum (sign kept), larger commands pass unchanged, Nav2 limits
apply; a watchdog stop (no fresh `/cmd_vel` within the 0.5 s gate timeout) or a stale-scan stop (`/scan_guard/state` not
`ok`, or not heard for 1 s) outputs zero whatever the input, so safe stop always has priority over shaping. The pilot's
forward guard runs after the shaper, so its look-ahead uses the shaped speed.

Measured (laptop, Isaac Sim 6.0.1, pilot 69871c3, `coffee_lab.usda` sha256 5711b326, no G1/cameras/lidar, 4 runs,
53 trials, 40 valid; trials where the pilot's forward guard intervened are excluded). "Achieved" = mean body velocity from
0.5 s to the end of the trial:

| command | valid trials | achieved / commanded | effective (>= 50 % in every trial, >= 2 trials) |
|---|---|---|---|
| vx +0.10 | 4 | 0.36 to 0.52 (walks ~3.5 s, then stalls to ~0) | no |
| vx +0.15 | 4 | 0.28 to 0.52 (same stall) | no |
| vx +0.20 | 1 | 0.48 | not enough data |
| **vx +0.25** | 2 | 0.66, 0.81 | **yes: min_effective vx+ = 0.25 m/s** |
| vx -0.10 .. -0.20 | 19 | <= 0.22 | no: backward NOT shaped |
| wz -0.20 (right) | 2 | 0.49, 0.49 | no |
| **wz -0.30 (right)** | 2 | 0.79, 0.82 | **yes: min_effective wz- = 0.30 rad/s** |
| wz -0.50 (right) | 1 | 0.89 | |
| wz +0.2 .. +0.5 (left) | 5 | <= 0.31 | no: left turn stall of the surrogate, NOT shaped |

![Commanded vs achieved, SIM-ONLY surrogate](assets/pilot/go2_sim_shaper/command_response.png)

*Generated from the four trial runs' `states/go2.jsonl` (simulator body velocity). Grey = forward guard intervened.
Limits: 0.25 m/s trials last 3.5 s (room size), so sustained motion beyond that is not shown at 0.25; the surrogate yaws
right 1-2 deg/s while walking; one asset and seed. Boosting to 0.25 m/s near a goal can overshoot Nav2's 0.2 m goal
tolerance; this is an evaluation aid for the surrogate, not a tuned controller.*

### Exploration is a Go2 skill through the single actuator gate

`tools/pilot/go2_explore_node.py` no longer publishes `/cmd_vel`. It owns the Go2's `ActuatorGate`
(`crossbot.agent.actuation`, merged in #57/#59: per-robot OS lock, journaled intent/outcome, explicit stop
acknowledgement) and executes every motion as a gate command through `crossbot/pilot/go2_nav_body.py`:
`explore_frontier` -> Nav2 NavigateToPose, the startup sweep -> `survey` = Nav2 Spin right turns of at most 90 deg (Nav2
collision-checks them). Pause, stop, localization loss and goal timeout stop the in-flight command through the gate;
the stop is acknowledged only on measured quiescence (`/odometry/filtered` twist <= 0.01). A second process that tries
to command the same robot gets `ActuatorBusy` and exits. Because all motion goes through Nav2, it passes
collision_monitor and scan_guard (#43). Tested with fake Nav2 clients (`tests/test_pilot_go2nav.py`); not yet run live.
Not done here: wiring the gate into the #58 runtime's `RobotAgent` (that PR is still in review); the node creates the
gate itself with the same class, so the lock is shared with any other gate for `go2` on the same machine.


### live7 / live7b: corrected origin, scan_guard, SIM-ONLY shaper (2026-11-12, go2nav)

Laptop visible Isaac Sim 6.0.1 (pilot `--ros go2 --go2-yaw-deg 0 --go2 stand:3 --go2-sim-shaper configs/pilot/go2_sim_shaper.json`,
G1 and cameras as in live6, ROS domain 44) and Nav2 #43 on the DGX Spark (`runs/live/live7_go2nav.sh`: Nav2 + scan_guard,
`scan_link_probe`, `mission.py --map-origin 0.5,1.7,0.0 --waypoints "1.6,1.7,0;1.6,0.9,-1.5708" --score-map none`).
The pilot published world->map = (0.5, 1.7, 0) (checked with tf2_echo before the mission). **Go2 locomotion is the Isaac
Lab simulation surrogate with the SIM-ONLY shaper; ground truth is used for evaluation only. No hardware moved.**

* **live7 (`pilot_20261112_live7_nav`, pilot 3d5cf8c, nav2 12a92a4): no motion, guard failed closed.** One map->odom
  stamped 419.5 s reached the guard while the simulation clock was near 0 (source not identified; no second slam_toolbox
  ran on the Spark). The guard kept the maximum stamp, so it stayed "SLAM input unverifiable" for the whole run, cancelled
  both goals and collision_monitor held the robot (0.001 m path, mission cancelled after the bounded 120 s wait). Fixed in
  #43 ac1644a (latest-wins, stamps ahead of the clock rejected for 1 s). Isaac then crashed at sim 36.6 s in
  `rtx.rtxsensor.plugin.dll` (access violation), which lost the pilot summary. The pilot's own lidar recording shows the L1
  scans were fetched without a gap (361 scans, max stamp gap 0.10 s) while the Spark received none for 3.4 s twice.
* **live7b (`pilot_20261112_live7b_nav`, pilot 5d2f9f8, nav2 ac1644a): both waypoints reached by ground truth
  (closest 0.059 m and 0.051 m, tolerance 0.25 m), 0 collisions (`/ground_truth/collisions`), but NOT a clean
  navigation success:** path 14.7 m for a 1.9 m straight line (the Go2 looped around both goals), Nav2 result CANCELED
  (the guard cancelled the mission 4 times; after 3 resends the mission stops), final position 0.99 m from the last
  waypoint, SLAM pose error during the run median 0.33 m / p95 0.45 m / max 0.55 m. The pilot's privileged forward guard
  (static map + people discs, simulation only) intervened 19 times, so "0 collisions" is not evidence of Nav2 obstacle
  avoidance alone. RTF 0.345 (150 sim s in 435 s wall, 20.7 rendered fps).

| live7b | value |
|---|---|
| L1 clouds published by the pilot (laptop) | 2,249 at 15.0 Hz, max stamp gap 0.067 s |
| received on the Spark | 1,442 (35.9 % lost), max gap 4.6 s, 8 gaps > 0.5 s; lag stamp->receipt p50 0.133 / p99 0.167 sim s |
| /clock on the Spark (same link, small reliable messages) | 7,903 messages, max gap 0.035 s |
| `/scan` -> slam_toolbox input | 1,394 / 1,386 messages, same 8 gaps |
| gap attribution (`scan_link_probe`) | 7 of 8 **transport** (52 to 68 consecutive clouds lost per burst), 1 at shutdown laserscan; **none** in slam_toolbox consumption |
| QoS | cloud and /scan subscribers BEST_EFFORT (sensor data); publishers on the laptop (not listed by the Spark graph) |
| scan_guard | 6 stale events, 23.6 sim s stale; the pilot saw each stop within 0.03 to 0.06 sim s (`go2_shaper_override_scan_stale` at 7.08, 17.48, 24.48, 76.9, 107.7, 129.26 s) |
| shaper | 7,351 ticks: vx boosted 2,345, wz boosted 2,361, small commands zeroed 829, watchdog zero 2,506, scan-stale zero 304 |

**Why scans dropped (live6 and live7b):** the simulator produced and the pilot published every cloud; whole bursts
of 3.5 to 4.6 s of large best-effort PointCloud2 messages were lost between the laptop and the Spark (Tailscale, documented
as DERP-relayed when no direct path), while small reliable `/clock` messages on the same link kept flowing. Candidate
fixes, not yet tested: a direct Tailscale path or wired link, publishing the L1 at its native 10 Hz instead of 15 Hz
re-chunks, a reliable QoS or a compressed/decimated cloud for the link, and moving `pointcloud_to_laserscan` to the laptop
so only the small LaserScan crosses it.

![live7b ground-truth path and distance to the waypoints](assets/pilot/pilot_20261112_live7b_nav/trajectory.png)

*Left: ground-truth Go2 path in the lab frame (evaluation only) with the two waypoint circles (0.25 m) and the layout
people discs. Right: distance to each waypoint over sim time; red bands = scan_guard stale (robot stopped, goals
cancelled). Generated from `mission.npz` (Spark) and `states/go2.jsonl` (laptop).*

![live7b scene cameras, first 33 s](assets/pilot/pilot_20261112_live7b_nav/contact_sheet.jpg)

*Pilot contact sheet, t = 0.1 to 33 s: G1 scene camera, G1 head D435i and the `scene_go2` camera (right column of each
pair), where the small white Go2 leaves its dock near the seated guest's table and moves into the open floor.*

![live7b end-of-run viewport](assets/pilot/pilot_20261112_live7b_nav/viewport_end.jpg)

*End-of-run viewport capture (the default viewport frames the G1 standing on its dock mat, not the Go2).*

Evidence: `docs/assets/pilot/pilot_20261112_live7b_nav/evidence.json` (mission result, scan-link analysis, guard
transitions, shaper counts). Raw runs: Spark `~/Dhruv/wt/pilot-exploration/runs/live/pilot_20261112_live7{,b}_nav/`, laptop
`C:/Users/Dhruv/robotics/wt/pilot-ros-bridge/runs/pilot/pilot_20261112_live7{,b}_nav/`.


### Lidar link, the 419.5 s map->odom, goal looping, and live8 (2026-11-12, go2nav)

**Transport (L1).** Isaac Sim's bundled ROS 2 libraries on Windows do not include `pointcloud_to_laserscan`, so
`crossbot/pilot/laser_projection.py` ports its 2.0.2 `cloudCallback` line for line with the same parameters
(`configs/nav2/go2/scan.yaml`) and the same static transform. Checked against the real node on the Spark on 100 recorded
live7b L1 clouds (`tools/pilot/scan_port_equivalence.py`, `docs/assets/pilot/scan_port_equivalence/result.json`):
**0 of 72,000 rays differ** (10,161 finite, max difference 9.5e-7 m), identical metadata and frame. `coffee_pilot.py
--ros-lidar-mode` selects what crosses the link: `cloud15` (default, unchanged), `cloud10` (native 10 Hz clouds) or
`scan10` (LaserScan made on the laptop; the Spark launch then uses `scan_source:=external`). Bandwidth-only test, Go2
standing, no commands, one cloud reader on the Spark (the probe listens to `/scan` only), ROS domain 46
(`docs/assets/pilot/lidar_link_bw/result.json`):

| mode | published (probe window) | lost | longest loss burst | max gap | gaps > 0.5 s | RTF |
|---|---|---|---|---|---|---|
| cloud15 | 797 | 1.5 % | 2 msgs | 0.20 s | 0 | 0.19 |
| cloud10 | 363 | **65 %** | 39 msgs (3.9 s) | 4.0 s | 10 | 0.13 |
| **scan10** | 264 | **0 %** | 0 | 0.10 s | 0 | 0.10 |

Chosen: `scan10`. Caveats: one short run each, RTF differed (perception's Isaac shared the GPU), the Tailscale path was
not controlled. live7b's 35.9 % loss had TWO cloud readers on the Spark (`pointcloud_to_laserscan` and the probe); unicast
DDS sends one copy per reader, so the probe doubled the cloud traffic there. The 0.5 s guard is unchanged.

**The 419.5 s map->odom in live7.** Reproduced the mechanism on an isolated domain with the test world
(`runs/nav2/go2nav/stale_tf_demo.sh` in #43): after the simulation stops, `slam_toolbox` keeps republishing its last
map->odom (last scan + 0.5 s) at 50 Hz (151 messages in 3 s, one unique stamp, no /clock); when a new simulation starts
from t = 0 that stamp is ahead of the clock. live6 ended at sim ~420 s (last scan 419.0 s) and its launch was stopped in a
way that left processes behind: its three static_transform_publishers (started 02:53) are still running on domain 44 and
`runs/live/navkill.sh` only matched pilot-worktree params, not the Nav2 nodes' (nav2 worktree). The most likely source is
therefore live6's orphaned `slam_toolbox`, publishing until shortly after live7 started (it was gone when checked; its exit
time is not logged). Fixes: the guard rejects stamps ahead of the clock (#43 ac1644a + test of the republishing
pattern), live scripts run a preflight that refuses a non-empty ROS domain, use a fresh domain (46) and stop by process
group. Not killed: live6's leftover static TF publishers (PIDs 248857-248859, not started by this workstream).

**Goal looping in live7b.** Near both waypoints Nav2 asked for |vx| 0.05 to 0.07 m/s (p50) which the shaper raised 4 to 5x
to 0.25 m/s; the goal heading (0.3 rad tolerance) needed LEFT turns (median 28 to 32 deg), but MPPI requested right turns
92 to 98 % of the time near the goals (GoalAngle/PreferForward critics with overshoot) and left turns are ineffective on
the surrogate, so the robot circled. SLAM also drifted 0.33 m (p50) after ~30 s. SIM-ONLY overlay
(`configs/nav2/go2/nav2_sim_surrogate.yaml`, #43, applied only with `nav2_overlay:=...`; shared/hardware configs
unchanged): position-only arrival (xy 0.25 m, yaw ignored), no backward motion, vx_max 0.30 / wz_max 0.6, GoalAngleCritic off.

**live8 (`pilot_20261112_live8_nav`, pilot 9e9c432, nav2 1fbb15e, scan10, overlay, shaper, domain 46):**

| | live7b | live8 |
|---|---|---|
| GT arrival wp1 / wp2 (ordered, 0.25 m) | yes 0.059 / yes 0.051 | **yes 0.032 / no 0.266** (wp2 passed at 0.073 m before wp1) |
| Nav2 result | CANCELED (4 guard cancels) | **SUCCEEDED** (0 missed) |
| path (straight line 1.9 m) | 14.7 m | **5.2 m** |
| scan loss / gaps > 0.5 s | 35.9 % / 8 | **0 / 263, 0** (max gap 0.1 s) |
| scan_guard trips | 6 | **0** |
| collisions / pilot forward-guard interventions | 0 / 19 | 0 / 4 |
| SLAM error during run p50 / p95 / max | 0.33 / 0.45 / 0.55 m | **0.031 / 0.076 / 0.24 m** |
| RTF | 0.345 | 0.117 (GPU shared with perception's capture) |

Nav2 declared wp2 reached on its estimate (0.23 m from the goal, inside the 0.25 m overlay tolerance) while ground truth was
0.266 m away, so the run is **not** a GT success. Next, untested: an overlay xy tolerance below the evaluation tolerance
(0.15 m leaves margin for the 0.05 to 0.08 m SLAM error), and the first loop (the robot swung south past wp2 before wp1).

![live8 ground-truth path and distances](assets/pilot/pilot_20261112_live8_nav/trajectory.png)

*Left: ground-truth path (blue) and SLAM estimate (orange dotted), waypoint circles 0.25 m, layout people discs. Right:
ground-truth distance to each waypoint; wp1 reached at 21 s, wp2 ends 0.27 m away. From mission.npz and states/go2.jsonl.*

![live8 scene cameras](assets/pilot/pilot_20261112_live8_nav/contact_sheet.jpg)

Evidence: `docs/assets/pilot/pilot_20261112_live8_nav/evidence.json`; viewport capture `viewport_end.jpg` (frames the G1).


### GPU screening of live8 and the lidar bandwidth tests; strict ordered evaluation (go2nav, offline)

Screened per the laptop GPU rule (`docs/assets/pilot/gpu_screen_go2nav/screen.json`). Our four Isaac logs contain **no** GPU
out-of-memory, render or RTX-lidar errors (only the usual nested-articulation warning), no dropped frames, every lidar scan,
and normal L1 point counts. But all four ran while perception's outlet_v2 capture had a second Isaac instance on the same
GPU (06:36 to at least 07:28): the three bandwidth tests (06:39-07:05) at 0.19/0.12/0.10x real time, and live8
(07:09-07:30) whose whole mission (07:10-07:17) coincided with perception's out-of-memory burst (07:08-07:17, ~1,000 RTX
errors in their process). Consequences:

* **The cloud15 / cloud10 / scan10 comparison is confounded** (GPU/CPU load, sim speed 0.10-0.19x, one short run each,
  uncontrolled Tailscale path). It is indicative only; a clean repeat on an exclusive GPU is part of live9.
* **live8** is GPU-contended (RTF 0.117 vs 0.345 alone): its navigation result stands as recorded (no error in our process,
  no scan loss) but timing and rendered images are not representative; perception's run1 OOM burst started with live8.

Strict ordered waypoint evaluation (`ordered_waypoint_report`, #43): a waypoint counts only when ground truth comes within
0.25 m at or after the previous waypoint's in-order arrival; out-of-order visits are reported separately. live8 re-evaluated
offline (`live8_ordered_reeval.json`): wp1 reached at 17.96 s (0.032 m); wp2 **not** reached in order (0.266 m), visited
out of order only (0.073 m at 8.52 s); verification failed, unchanged.

SIM-ONLY overlay arrival tolerance is now 0.15 m (#43): 0.15 + live8 SLAM error p95 0.076 = 0.226 < 0.25 evaluation
tolerance (not guaranteed above the p95; live8 max 0.24 m). Untested live. Domain 44 still has three static TF publishers
left from live6 (PIDs 248857-248859, started 02:53 by the previous account); not killed, live scripts refuse occupied domains.


### live9 package: exclusive GPU, clean bandwidth repeat, live9 (2026-11-12, go2nav)

Preflight: slot registry empty, no Isaac on the laptop GPU (14 MiB used; ChatGPT.exe listed as a GPU app), both laptop slots
claimed by go2nav, ROS domain 46 empty before every run; slots released after live9. A label-free screening rule
(`tools/pilot/gpu_screen.py`, committed before the first launch) voids a whole run on any GPU/render/RTX error line, any dropped
frame or a short lidar scan count. **No run was voided** (0 error lines, 0 dropped frames, all scans;
`docs/assets/pilot/live9_package/gpu_screen.json`).

**Clean bandwidth repeat** (Go2 standing, 60 sim s each, sim speed 0.32-0.34x, one cloud reader; `bandwidth_repeat.json`):

| mode | received / published | lost | longest burst | max gap | gaps > 0.5 s |
|---|---|---|---|---|---|
| **scan10** (laptop LaserScan) | 597 / 597 | **0 %** | 0 | 0.10 s | 0 |
| cloud15 | 882 / 895 | 1.45 % | 1 msg | 0.13 s | 0 |
| cloud10 | 142 / 597 | 76 % | 47 msgs | 4.8 s | 16 |

Same ordering as the confounded live8-package test; one run per mode.

**live9** (`pilot_20261112_live9_nav`, scan10, SIM-ONLY overlay with 0.15 m arrival, shaper, strict ordered evaluator, origin
0.5,1.7,0, same waypoints):

| | live8 (GPU shared) | **live9 (exclusive)** |
|---|---|---|
| GT arrival in order (0.25 m) | wp1 0.032 / wp2 **no** (0.266) | **wp1 0.019 m (t 46.1 s) / wp2 0.157 m (t 54.5 s)** |
| verification | failed | **passed** (Nav2 SUCCEEDED, 0 missed, GT in order, 0 collisions) |
| path (1.9 m straight) | 5.2 m | 9.7 m |
| scan loss / gaps > 0.5 s | 0/263 / 0 | 759/760 / 0 (max gap 0.2 s) |
| scan_guard trips | 0 | 0 |
| collisions / pilot forward-guard interventions | 0 / 4 | 0 / 15 |
| SLAM error p50 / p95 / max | 0.031 / 0.076 / 0.24 m | **0.245 / 0.289 / 0.303 m** |
| sim speed | 0.117x | 0.35x |

Limits: one run. The SLAM estimate jumped ~0.22 m in -x at sim 28.3 s (2.4 s into the mission) and stayed 0.22-0.30 m off,
so the 0.15 m arrival margin (based on live8's p95 0.076 m) did not hold; ground truth still passed in order, but Nav2,
working on the offset estimate, drove an extra loop before declaring each goal (path 9.7 m; wp2 was also passed at 0.038 m
before wp1, out of order). The pilot's privileged forward guard intervened 15 times (no collisions). Cause of the SLAM jump
not investigated.

![live9 ground-truth path, SLAM estimate and distances](assets/pilot/live9_package/trajectory.png)

*Left: ground truth (blue), SLAM estimate (orange dotted) offset ~0.25 m west; solid circles 0.25 m evaluation, dotted 0.15 m
arrival. Right: ground-truth distance to each waypoint and SLAM position error (step at 28.3 s).*

![live9 scene cameras](assets/pilot/live9_package/contact_sheet.jpg)


### live9 offline audit (no simulator): SLAM jump, extra loop, forward guard, frozen evaluation (go2nav)

**Status.** live9 is ONE strict ordered ground-truth navigation pass, guarded by the pilot's privileged forward guard. It
does not show reliability or unguarded success. Re-evaluated offline with the frozen evaluator used live (#43 `6c8b7e5`,
`ordered_waypoint_report`) and with the older closest-after-previous rule: both **passed**. Correction to the earlier live9
table: the in-order arrival times are the FIRST samples inside 0.25 m, at the edge (wp1 46.06 s at 0.249 m; wp2 54.54 s at
0.247 m); `min_dist` is the closest approach after the previous arrival over the rest of the run (wp1 0.019 m at 67.1 s,
during the extra loop; wp2 0.157 m at the end). Nav2 declared wp1 at 46.89 s (GT 0.041 m) and wp2 at 72.62 s (GT 0.194 m).

**SLAM jump at 28.3 s** (`docs/assets/pilot/live9_package/slam_jump_diagnosis.json`, `slam_replay_results.json`):

| hypothesis | verdict | primary evidence |
|---|---|---|
| TF composition / reset | rejected | the step is entirely in map->odom (x 0.484 -> 0.352 -> 0.260 m at 28.28/28.38/28.60 s); reconstructed leg odometry within 0.02 m of GT to 30 s; nav2.log has 0 time jumps and 0 slam message drops |
| initial pose / map origin | rejected | world->map = (0.5, 1.7, 0); estimate within 0.02 m of GT from 25.9 to 28.28 s |
| clock / transport | rejected | /clock max gap 0.02 s, /scan max gap 0.10 s around the jump; 759/760 scans received |
| scan registration | **supported** | 83-104 of 720 rays survive the 0.08-0.6 m band; at 28.4 s 71/93 points are on the south wall (parallel to x), 6 on the far east wall (5.6-8.4 m, the only x constraint); a -0.22 m x shift raises the registration cost only 0.028 -> 0.038 m (y: -> 0.159 m); offline replay with the real slam_toolbox reproduces a -x correction from the recorded scans |

Offline replay (`tools/pilot/live9_slam_replay.sh`, isolated ROS domain, live slam params, recorded scans through the
same LaserScan port): with reconstructed leg odometry 3/3 identical (-0.08 m at 27.6 s, -0.13 m at 29.0 s, then back to
-0.03 m); with the real robot_localization EKF fed the recorded odometry twist and IMU 3/3 identical (-0.09 m at 27.6 s,
-0.11 to -0.13 m persisting to 31.4 s). Live: -0.22 to -0.28 m. **Mechanism reproduced in direction, timing and
persistence; about half the magnitude; the remaining gap is not explained.** No go2nav code defect found, so no
regression test was added. Proposed (not implemented, needs approval, check with the replay first): penalise slides along
the weak direction against the accurate odometry (slam_toolbox distance_variance_penalty / search space), a wider scan band
or more rays, or a degeneracy check that rejects weak-direction corrections.

**Extra loop and forward guard** (`extra_loop_and_forward_guard.json`): at 54.5 s the robot was 0.247 m from wp2 by ground
truth but 0.438 m by its estimate, so Nav2 kept driving; with no backward motion, right-only effective turns and a
0.25 m/s minimum, the correction became a loop (past wp1 again at 67 s) until the estimate was within 0.15 m at 72.6 s.
The 15 forward-guard events: 7 from the seated-guest disc ~1 m east of wp1, 6 from the west wall, 2 from an object near
(1.18, 2.52); 8 of them are repeated rising edges while the robot rotated in place at two poses.

**Limits stated plainly.** The 0.15 m arrival tolerance is **not guaranteed**: its margin assumed live8's SLAM error p95
0.076 m; live9's p95 was 0.289 m, and the pass held only because the final offset happened to point away from failing.
The cloud10 loss (76 % with an exclusive GPU) is unexplained; direct Tailscale connectivity is untested and is not
claimed to remove all loss. One run per condition throughout.

![live9 SLAM jump diagnosis](assets/pilot/live9_package/slam_jump_diagnosis.png)

*Left: the scan at 28.4 s (red) over the scans since mission start (grey, placed with ground truth for analysis): mostly
the south wall, a few points on the far east wall. Middle: registration cost vs shift; x is nearly flat, y sharp.
Right: map->odom x in live9 (blue) and in the offline replays (orange: leg odometry, green: real EKF).*
