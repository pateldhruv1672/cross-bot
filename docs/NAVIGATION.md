# Navigation: state estimation, mapping and Nav2 waypoint following (Go2, G1)

Code: `crossbot/nav_stack/`, `configs/nav2/`, `launch/nav_go2.launch.py`, `launch/nav_g1.launch.py`,
`tests/test_nav_stack.py`. Everything runs on ROS 2 Jazzy on the DGX Spark (no sudo needed: `nav2_bringup`,
`nav2_waypoint_follower`, `slam_toolbox`, `robot_localization` and `pointcloud_to_laserscan` are installed system-wide).
The stack uses those packages as they are; Cross-Bot adds the per-robot configuration, the launch files, a
deterministic test world and the mission/metrics tooling.

## Architecture

```
 lidar PointCloud2 ──► pointcloud_to_laserscan ──► /scan ──► slam_toolbox ──► map → odom (TF), /map
 (lidar frame)          (target base_footprint,                (mapping |       │
                         per-robot height band)                 localization)   ▼
 leg odometry ─┐                                                           Nav2: planner (NavFn), controller
 (twist)       ├──► robot_localization EKF ──► odom → base_footprint (TF)  (Go2 MPPI omni, G1 Regulated Pure
 IMU (gyro z) ─┘    (2D, 50 Hz)                /odometry/filtered          Pursuit), smoother, behaviors,
                                                                           bt_navigator, waypoint_follower,
                                                                           velocity_smoother ──► /cmd_vel
```

TF tree (REP 105):

```
map ──(slam_toolbox)──► odom ──(EKF)──► base_footprint ──(static, nominal standing height)──► base
                                                            base ──(static from the URDF in sim;
                                                                    robot_state_publisher on hardware)──► lidar, imu
```

* `base_footprint` is the gravity-aligned frame on the floor that the EKF, slam_toolbox and Nav2 all use.
  `base` is the robot's URDF root: `base_link` (Go2, 0.32 m above the floor) or `pelvis` (G1, 0.72 m, the AGILE
  standing height command).
* EKF inputs (`configs/nav2/<robot>/ekf.yaml`): leg-odometry twist `vx, vy, vyaw` (`odom0`) and IMU yaw rate
  (`imu0`). Pose fields of the leg odometry and the IMU orientation are not fused, so neither the legs' drift nor
  the IMU's yaw drift leaks in as an absolute measurement. `two_d_mode: true`.
* Height band of the scan (in `base_footprint`): Go2 0.08 to 0.60 m, G1 0.10 to 1.90 m (below a typical ceiling,
  above the head). Range minimum 0.40 / 0.35 m drops returns from the robot's own body.
* Footprints: Go2 polygon 0.70 x 0.31 m (+0.03 m padding); G1 circle r = 0.30 m (shoulders at y = ±0.138 m from the
  URDF plus arm clearance). Inflation radius 0.55 m.
* Controllers: Go2 uses Nav2 MPPI with the omnidirectional model. The G1 uses Regulated Pure Pursuit: with MPPI and
  a 0.3 s velocity-tracking lag the G1 carried full speed through goals (overshoot up to 1.2 m, two wall contacts in
  the test world), while localization stayed within 0.1 m (measured). RPP slows down on approach and turns in place.
* Navigation limits (the locomotion policies accept more): Go2 vx −0.30..0.60, vy ±0.30, wz ±1.0 m/s, rad/s;
  G1 vx −0.25..0.40, vy ±0.25, wz ±0.6.

All per-robot numbers live in `configs/nav2/robots.yaml`, each mount transform with its URDF source. The ROS parameter
files in `configs/nav2/go2/` and `configs/nav2/g1/` are generated from it:

```
.venv_crossbot/bin/python -m crossbot.nav_stack.params --write     # after editing robots.yaml
.venv_crossbot/bin/python -m crossbot.nav_stack.params --check     # also run by tests/test_nav_stack.py
```

### Sensor mounts (official URDFs)

| | Go2 | G1 (29 DoF + BrainCo Revo2) |
|---|---|---|
| lidar | Unitree L1 4D, link `radar`, `base_link` → (0.28945, 0, −0.046825), pitch 2.8782 rad (mounted inverted, tilted 15° up at the front); 360° x 90°, 0.05 to 30 m | Livox MID-360, link `mid360_link`, `torso_link` → (0.0002835, 0.00003, 0.41618), pitch 0.0401 rad; in `pelvis` at zero waist (−0.00368, 0.00003, 0.46018); 360° x −7..52°, 0.1 to 40 m |
| lidar height above floor | 0.273 m | 1.18 m |
| IMU | `imu`, `base_link` → (−0.02557, 0, 0.04232) | `imu_in_pelvis`, `pelvis` → (0.04525, 0, −0.08339) |
| source | go2_robot_sdk `urdf/go2.urdf` on the Spark (`~/sparky/ros2_ws/src/go2_robot_sdk`) | unitree_ros `g1_29dof_mode_15_brainco_hand.urdf` |

## Topics

| | Go2 default | G1 default | launch argument |
|---|---|---|---|
| lidar cloud (`sensor_msgs/PointCloud2`) | `/utlidar/cloud` | `/livox/lidar` | `cloud_topic` |
| IMU (`sensor_msgs/Imu`) | `/utlidar/imu` | `/imu` | `imu_topic` |
| leg odometry (`nav_msgs/Odometry`, twist used) | `/odom` (or `/utlidar/robot_odom`) | `/odom` | `odom_topic` |
| velocity command (`geometry_msgs/Twist`) | `/cmd_vel` | `/cmd_vel` | `cmd_vel_topic` |
| lidar frame | `radar` (driver stamps `utlidar_lidar`) | `mid360_link` (livox_ros_driver2 default `livox_frame`) | `lidar_frame` |

Outputs: `/scan`, `/odometry/filtered`, `/map`, the TFs above, Nav2's usual topics and actions
(`/follow_waypoints`, `/navigate_to_pose`, `/plan`, costmaps).

The topic names are the real robots' and stay configurable; when `docs/SENSORS.md` fixes the Isaac Sim sensor topics,
pass them as launch arguments (or change the defaults in `robots.yaml`).

## Running

All commands from the repo root on the Spark, with `source /opt/ros/jazzy/setup.bash` (system Python 3.12; rclpy is
not in `.venv_crossbot`).

```
# test world (no Isaac): mapping, then save the map from another shell
ros2 launch launch/nav_go2.launch.py sim:=true rviz:=true
ros2 service call /slam_toolbox/serialize_map slam_toolbox/srv/SerializePoseGraph "{filename: '$PWD/maps/lab'}"

# localization in a saved map, from a known start pose (x, y, yaw in the map frame)
ros2 launch launch/nav_g1.launch.py sim:=true slam_mode:=localization map:=$PWD/maps/lab map_start_pose:=1.0,1.0,1.57

# full end-to-end test (both robots, both phases, metrics); add --rviz to watch on the Spark desktop
crossbot/nav_stack/run_e2e.sh --robots go2 g1
crossbot/nav_stack/cleanup.sh        # stops every process of the test if a run was interrupted
```

Waypoints are sent through Nav2's `FollowWaypoints` action, for example with `nav2_simple_commander`
(`crossbot/nav_stack/mission.py` is a complete example that also records metrics).

Isaac Sim: run the robot scene with its own `/clock` and the sensor topics, then
`ros2 launch launch/nav_<robot>.launch.py use_sim_time:=true cloud_topic:=... imu_topic:=... odom_topic:=...`.
Set `publish_sensor_tf:=false` if the scene publishes the robot's TF tree from the URDF (otherwise the static mounts are
published by this launch file and must not be published twice).

Real robots (`use_sim_time:=false`, `publish_sensor_tf:=false` when robot_state_publisher runs the URDF):

* Go2: `ros2 launch launch/nav_go2.launch.py use_sim_time:=false odom_topic:=/utlidar/robot_odom lidar_frame:=utlidar_lidar`.
  Whether `/utlidar/robot_odom` fills its twist has not been checked on the robot; the EKF reads only the twist, so
  if it is empty, fuse its pose differentially instead (`odom0_config` x, y, yaw with `odom0_differential: true`). A
  `/cmd_vel` must feed the **stock onboard Unitree Sport controller**, via `Move(vx,vy,vyaw)`.
  The canonical command type is `VelocityCommand.from_twist` in
  `crossbot/robots/go2/sport_interface.py` (introduced by PR #46; the old `locomotion` import stays compatible).
  The `go2_robot_sdk_move()` function there reproduces the actual driver's shaping, including configured minimum
  nonzero boosts of 0.08 m/s and 0.18 rad/s. These affect near-goal speed/turn precision; validate the complete
  driver chain rather than assuming Nav2's raw command is the applied velocity. This is shaping above the stock
  controller, not a replacement policy. The go2_robot_sdk driver must be running. Check that `/utlidar/cloud` is stamped in a frame that has a TF to
  `base_link`; publish the radar mount for that frame name if it does not.
* G1: the robot has no `sensor_msgs/Imu` or `nav_msgs/Odometry` topic of its own. The pelvis IMU comes from
  `unitree_hg/LowState.imu_state` (quaternion w,x,y,z, gyroscope) and the twist from the WBC's state estimator; both
  need a small adapter node (owned by the sensors / WBC workstreams). The MID-360 runs with livox_ros_driver2
  (PointCloud2, `xfer_format: 0`) on `/livox/lidar`; its frame must be `mid360_link` or passed as `lidar_frame`.
  `/cmd_vel` must be consumed by the AGILE velocity-height policy runner (vx, vy, wz; height held at 0.72 m).

## Test world (`crossbot/nav_stack/world.py`, `world_node.py`)

A deterministic ROS 2 node that stands in for the simulator so the whole stack can be tested on the Spark without
Isaac. It is the `/clock` source (50 Hz physics, exact integer-nanosecond stamps) and publishes the same message types
as the robots:

* Lab: 12.80 x 6.71 m (the coffee-lab footprint, 42 x 22 ft) with 3.0 m walls and ceiling, a pillar (3.0 m), a
  counter (1.4 m), shelving along the north wall (2.0 m), a crate stack (1.2 m) and a low box (0.45 m).
* Robot: kinematic plant tracking body-frame `cmd_vel` with a first-order lag (Go2 0.15 s, G1 0.30 s) and
  acceleration limits, a 0.5 s command timeout. This is a stand-in for the locomotion policy, not a dynamics model.
* Leg odometry: true twist with scale errors (Go2 +3 % / −2 % / +2 %, G1 +5 % / −4 % / +3 % on vx / vy / wz) and white
  noise, published as `nav_msgs/Odometry` (twist in the base frame, dead-reckoned pose). IMU: gyro z with 0.001 rad/s
  bias and 0.01 rad/s noise, accelerations including gravity.
* Lidar: ray casting against the boxes, floor and ceiling from the URDF mount, with each sensor's field of view,
  range limits, 2 cm range noise and a non-repetitive pattern redrawn every frame (L1: 2,160 points per 10 Hz frame =
  21,600 points/s; MID-360: 20,000 points per frame = 200,000 points/s).
* Ground truth for evaluation: `/ground_truth/odom` (frame `world`) and `/ground_truth/collisions` (footprint overlap
  with any box).

`run_e2e.py` runs per robot: (1) mapping with slam_toolbox while following a 6-waypoint tour of the lab
(23.6 m straight-line), save the pose graph; (2) relaunch in localization mode in that map from a different start pose
(2.0, 2.0, 90°) with `map_start_pose` and follow a 4-waypoint mission (11.0, 3.4) → (8.0, 5.2) → (4.5, 1.2) → (1.5, 4.5).
Metrics: Nav2 result and missed waypoints, closest approach to each waypoint (ground truth, reached within 0.25 m),
path length, sim time, final position error against the last waypoint, SLAM pose error (`map → base_footprint` vs
ground truth) during and at the end of the run, collisions; for the map, the distance of every occupied cell to the
true geometry and the fraction of the true outline covered (within 0.10 m). Runs use `ROS_DOMAIN_ID=61` and
localhost-only discovery.

## Measured results (2026-11-11, DGX Spark, final code, seed 0)

Run: `crossbot/nav_stack/run_e2e.sh --robots go2 g1 --rviz` (results in `runs/nav2/final/` on the Spark, not in git).
Figure: [`docs/results/nav2_testworld.png`](results/nav2_testworld.png).

| robot | phase | waypoints reached | path (straight line) | sim time | final pos / yaw error | closest approach per waypoint [m] | SLAM pose error median / p95 / max [m] | collisions |
|---|---|---|---|---|---|---|---|---|
| GO2 | mapping | 6/6 (Nav2 SUCCEEDED, missed none) | 24.6 m (23.6) | 79 s (91 s wall) | 0.17 m / 0.16 rad | 0.04 / 0.12 / 0.01 / 0.04 / 0.02 / 0.08 | 0.065 / 0.149 / 0.165 | 0 |
| GO2 | localization | 4/4 (Nav2 SUCCEEDED, missed none) | 25.3 m (22.4) | 76 s (86 s wall) | 0.20 m / 0.17 rad | 0.01 / 0.00 / 0.00 / 0.03 | 0.027 / 0.046 / 0.056 | 0 |
| G1 | mapping | 6/6 (Nav2 SUCCEEDED, missed none) | 23.4 m (23.6) | 95 s (107 s wall) | 0.11 m / 0.04 rad | 0.01 / 0.17 / 0.09 / 0.03 / 0.02 / 0.11 | 0.067 / 0.120 / 0.127 | 0 |
| G1 | localization | 4/4 (Nav2 SUCCEEDED, missed none) | 22.9 m (22.4) | 93 s (104 s wall) | 0.15 m / 0.13 rad | 0.16 / 0.02 / 0.17 / 0.15 | 0.049 / 0.096 / 0.101 | 0 |

"Reached" = the ground-truth path came within 0.25 m of the waypoint; Nav2's own goal check is 0.20 m / 0.30 rad on the
estimated pose. The final position error is measured after the final in-place turn, which is why it can exceed the
closest approach (the Go2's omnidirectional MPPI drifts ~0.2 m while turning at the goal).

Map quality against the true geometry (occupied cells of `/map` at the end of the run):

| robot | phase | cell distance to true surface median / p95 | cells within 0.10 m | true outline covered (within 0.10 m) | low box (0.45 m) | shelving |
|---|---|---|---|---|---|---|
| GO2 | mapping | 3.6 / 11.8 cm | 89 % | 84 % | 34 % | 55 % |
| GO2 | localization | 3.9 / 10.4 cm | 94 % | 85 % | 42 % | 55 % |
| G1 | mapping | 2.8 / 12.2 cm | 92 % | 87 % | 18 % | 54 % |
| G1 | localization | 4.4 / 10.4 cm | 95 % | 87 % | 30 % | 54 % |

The G1's MID-360 sits 1.18 m above the floor with a −7° lower field-of-view edge, so it cannot see anything lower than
about 1.06 m within 1 m of the robot; the 0.45 m box is only partly mapped, from more than about 6 m away. The Go2's
L1 looks down and forward and maps it at short range (its two faces against the walls are hidden from both).
In a lab with chairs and tables the G1 will need its head D435i depth (pitched 48° down) as a second costmap source.
The shelving's low coverage is geometric (its back is against the wall and the robot never looks at its sides).

Development findings, kept because they apply to the real robots too:

* With MPPI the G1 (0.3 s tracking lag) overshot goals by up to 1.2 m and touched a wall or obstacle in each of three
  runs (at 0.5 and at 0.4 m/s), while its SLAM pose error stayed under 0.12 m (measured during the run). Regulated Pure Pursuit fixed it (above).
* Nav2's lifecycle bring-up must start after the servers are discovered (`lifecycle_delay`, default 5 s); and
  slam_toolbox is configured/activated by launch events, not a bond, as in slam_toolbox's own launch file.

## Fix 2026-11-12: the robot is always inside the global costmap (Refs #8, #10)

**Symptom (Isaac pilot, integration runs goal1b–1e):** Nav2 came up, SLAM and EKF TF were fine, but every goal aborted
at once with NavFn `Start Coordinates of (-0.034, -0.016) was outside bounds`; 0 `cmd_vel`, no motion. The SLAM map had
14 occupied cells and started at x = 0, the robot's own position.

**Cause:** the global costmap had a static layer and no rolling window, so Nav2 resized it to the SLAM map's bounding box.
The Go2's L1 looks forward and down, so at start-up the map covers only what is in front of the robot; the robot's cell
(and every goal behind it) lies outside the costmap and the planner refuses the request.

**Fix:** the global costmap is a robot-centred rolling window of 30 x 30 m (larger than the coffee lab). The static layer
copies the SLAM map into it, unknown space stays plannable (`track_unknown_space`, NavFn `allow_unknown`), so the robot
and any goal within 15 m are always inside it, whatever the map has seen so far. No pose teleports, no ground-truth
odometry. `mission.py` now also waits until `/global_costmap/costmap` contains the robot before it sends goals (and
fails with a message instead of sending goals that cannot be planned), and records `map_occupied_cells_at_start` and
`ready_wait_s`. A cell-count gate would be wrong: a robot facing a wall sees only that wall (42 cells here) until it
moves, so `--min-map-cells` defaults to 1. In Isaac or on a robot pass `--score-map none` (map scoring uses the test
world's geometry).

**Reproduced and verified in the test world** (Spark, not Isaac): Go2 starting 0.55 m in front of the east wall, facing
it, 6-waypoint tour, `run_e2e.sh --robots go2 --mapping-only --map-start 11.9,3.3,0.0`:

![Before/after: left, main 6c3c47b, the global costmap is a 1.15 m strip in front of the wall and every goal is rejected; right, rolling costmap, the robot maps the lab and reaches all six waypoints](assets/nav2/edge_start/before_after.png)

*Left: main 6c3c47b. The SLAM map (grey/dark) is a 1.15 m x 6.75 m strip in front of the wall, the global costmap has
the same size, NavFn rejects all 6 goals (`outside bounds` 6 times in the log), path 0.0 m, 0 cmd_vel. Right: this
branch. 6/6 waypoints reached (closest approach 0.03 / 0.02 / 0.07 / 0.03 / 0.13 / 0.04 m), 27.7 m in 90 s of sim time,
0 collisions, map 42 occupied cells when the goals were sent. Kinematic test world with a simulated L1, not physics and
not the Isaac L1; plots are drawn from the runs' recorded `/map` and `/ground_truth/odom` (runs/nav2/edge_before,
runs/nav2/gate on the Spark).*

Regression of the standard test with this change (both robots, mapping + localization, 0 collisions in every run):

| run | Go2 mapping | Go2 localization | G1 mapping | G1 localization |
|---|---|---|---|---|
| seed 0 | 6/6 | 3/4 (one closest approach 0.28 m; Nav2 reported success; SLAM error p95 0.34 m) | 6/6 | 4/4 |
| Go2 repeat, seed 0 | 6/6 | 4/4 (SLAM error p95 0.23 m) | | |
| Go2 repeat, seed 2 | 6/6 | 3/4 (closest approach 0.41 m; SLAM error p95 0.50 m) | | |

Open issue found by these repeats: **Go2 slam_toolbox localization mode drifts by 0.2 to 0.5 m between runs** with the
sparse L1 scan (2,160 points per frame, most of them floor), against 0.05 m in the earlier run on main. Mapping mode
stayed within 0.15 m p95 in every run, and the G1 (MID-360) is unaffected. The global costmap does not feed localization,
so a direct cause is unlikely; these runs do not establish causality either way. For the Isaac pilot use mapping mode (continuous
exploration builds the map anyway); Go2 localization in a saved map needs better scans (deskewed accumulation of
several L1 frames, sensors PR #30) or leg-inertial odometry before it is trusted.

## Not verified

* Nothing here has run in Isaac Sim or on a real Go2/G1. The test world is kinematic (no gait sway, foot slip,
  body pitch on the lidar, motion blur of the sweep, or reflective/transparent surfaces) and its obstacles are boxes.
* The real topics' frames, QoS and timestamps (`/utlidar/cloud`, `/utlidar/robot_odom`, livox_ros_driver2) are taken
  from the drivers' documentation and the Spark's go2_robot_sdk, not observed on hardware. The G1 IMU and odometry
  adapters do not exist yet.
* The tracking lags (0.15 s Go2, 0.30 s G1) and leg-odometry errors are assumptions, not measured on the policies.
* Few seeds per robot; no repeated statistics, dynamic obstacles (people), doors or multi-room maps yet. slam_toolbox's
  `save_map` (the `.pgm` image) did not write a file in one of the four runs; the pose graph used for localization was
  always written.


## Shared online map: Go2 explores, G1 contributes (Refs #8 #10 #14 #16)

No authored coffee-lab occupancy or semantic file is loaded into navigation. Both `slam_toolbox` instances start empty.
The only calibration prior is each local SLAM origin's known world pose. G1 does not run an explorer, but contributes
MID-360 scans while delivering. This is map-level fusion, **not** a coupled multi-robot pose-graph optimizer; independent
SLAM drift remains and needs measurement. People are dynamic semantic observations, not permanent occupancy truth.

`m-explore-ros2` upstream **326cf8a** is the actual dependency: `explore_lite`, `explore_lite_msgs`, and
`multirobot_map_merge` build on the Spark/Jazzy with system Python (Conda Python lacks ROS build dependencies).
`crossbot/nav_stack/build_explore.sh` builds the pinned checkout without sudo and applies the checked-in
`m_explore_world.patch`. It refuses to reset a dirty external checkout. The patch fixes the upstream known-pose merge:
metres must be converted to pixels, private grid origins and rotated cell centres must be composed, and the output
must keep its world origin rather than being recentred. It retains upstream discovery, grid warping, composition
and ROS map publication. Estimated-transform mode is NOT validated by this patch and is not used here.

One-time build from repository root:

```bash
bash crossbot/nav_stack/build_explore.sh
source ~/Dhruv/ros_ws/install/setup.bash
```

Launch requires **explicit calibrated starts**, e.g. Go2 world<-go2/map `(0.5,1.7,0)` and G1 `(3,2,1.57)` for a
synthetic plumbing test, not claimed coffee-pilot poses:

```bash
ros2 launch launch/nav_shared.launch.py go2_start:=0.5,1.7,0 g1_start:=3,2,1.57 nav:=false
```

**Adapter gate before live use:** `/go2/scan`, `/g1/scan` are LaserScan observations projected using each robot's own
URDF sensor pose and height band, with a common 0.05 m map resolution. `/go2/odometry/filtered` and
`/g1/odometry/filtered` remain separate. The shared launch owns `world -> <robot>/map`; SLAM owns
`<robot>/map -> <robot>/odom`; each estimator owns `<robot>/odom -> <robot>/base_footprint`. Scan frames must have TF
to their corresponding base. Do not let old unprefixed map/odom/base TF publishers compete. Go2 articulation-twist
odometry remains a labelled stand-in, not a demonstrated estimator. G1 lidar odometry must not also publish the
EKF-owned TF. Existing single-robot launches remain unchanged.

After both adapters are verified, `nav:=true` starts two namespaced Nav2 stacks, both with static-layer `/map`
(`world`) and their own rolling local/global costmaps, robot base, scan, odometry, actions and `/robot/cmd_vel`.
Nav2 never loads an authored map. G1's high lidar still needs near-low-obstacle D435i coverage before safe deployment.

**One exploration owner:** integration PR #38 owns all goals, frontier selection and stale revisits. Do not start the
standalone `explore_lite` goal loop alongside it. The actual upstream frontier-search library is available in the overlay
for an adapter; that adapter is not yet implemented here. Candidate JSON on `/go2/explore/frontiers` uses frame
`world` and `robot_id: go2`; the Go2 executor alone consumes `/go2/perception/frontier_scores`. Scoring uses only
Go2 keyframes, never G1 views. This preserves robot-local exploration decisions while allowing a shared navigation map.
Read `/perception/status` at `robots.go2.healthy` to gate Go2 exploration, not the global health flag: a failing G1 stream
must not pause Go2. Global pause/stop still override. The executor ROS adapter remains unimplemented (PR #48 interface).
No-view/timeout keeps geometric candidates eligible. Rejecting a candidate from VLM blockage requires explicit
confidence, not a bare boolean. Use latest scores asynchronously, never block goals on the 8 s VLM timeout. Startup right scan sweep remains
executor-owned and collision-gated; no unconditional forward-left velocity injection near a wall.

### Verified geometry plumbing, not a completed exploration demo

```bash
# Isolated ROS graph, no Isaac or hardware commands:
source /opt/ros/jazzy/setup.bash
source ~/Dhruv/ros_ws/install/setup.bash
ROS_DOMAIN_ID=62 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST /usr/bin/python3 -m crossbot.nav_stack.shared_merge_probe
```

Run `/tmp/merge_probe_result.json` (Spark, 2026-11-12): real patched upstream ROS map-merge node received two synthetic
OccupancyGrid inputs (8x6 and 12x7 cells, 0.5 m resolution), nonzero grid origins and start translations, G1 yaw 90°.
30 merged outputs arrived. Occupied cell centres were `(2.75,3.75)` and `(7.75,2.25)` in `world`, exactly matching
independently calculated positions (0 m error for both). Output origin `(1.0,1.5)`, shape 12x16.
This verifies transformations/ROS plumbing only. It does not demonstrate live Go2 exploration, shared-map coverage,
customers found, G1 navigation, collision avoidance, or localization quality. Those acceptance checks remain open.

## Go2 controller boundary (user decision, 2026-11-12 01:52 PST)

No Go2 locomotion RL training, fine-tuning, weight changes or low-level policy replacement is authorized or implemented
by this navigation work. Hardware must retain the default Unitree onboard controller and use its supported high-level
Sport/velocity interface. PR #46 audits the command path and documented ranges in `sport_interface.py`;
the physical dog's variant/firmware and applied response remain unverified. Nav2 limits are conservative navigation
caps, not manufacturer limits or a demonstrated safe operating envelope. Real motion requires per-run user approval.

The current Isaac Lab flat/rough checkpoint is a **simulation surrogate**, not established as the proprietary stock
physical-dog policy and not an exact locomotion twin. Any reported left-turn stall and collision-gated forward-arc
workaround applies only to that surrogate run. Do not assert this behaviour on the physical Go2 or automatically send
that workaround to stock hardware. Above-controller navigation/command shaping may be evaluated without changing weights.

## Live TF timing and the stale-scan stop (2026-11-12, Refs #8 #10)

**live5** (laptop Isaac at about 0.5x real time, Go2 L1 clouds relayed over Tailscale): MPPI aborted both goals with
`Requested time 80.340000 but the latest data is at time 80.333333 ... map to odom`. **live6**: map->odom froze at
60.50 while the controller asked for 60.52 to 61.36. In slam_toolbox 2.8.4 (jazzy) the async `laserCallback` stores
every received scan header before the odometry and minimum-travel checks, and `publishTransformLoop` stamps map->odom
with that stamp + `transform_timeout`. A stationary robot therefore does not freeze the stamp; the frozen stamp means
no scan reached slam_toolbox for at least 0.86 sim s. The cause of that gap is not yet measured.

Configuration (generated by `params.py`, identical for simulation and hardware):

* `slam_toolbox`: `transform_timeout` 0.5 s, **`restamp_tf: false`**. map->odom therefore carries the stamp of the newest
  scan slam_toolbox actually took (+ 0.5 s); a scan gap freezes it, which is the honest signal. An earlier revision of
  this PR (43b8304..ea8ee67) set `restamp_tf: true` (map->odom stamped now + 0.5 s) to avoid Nav2 aborts; that hides a
  slam_toolbox that has stopped consuming scans while /scan keeps flowing (review on #43), so it was removed.
  MPPI, RPP and behavior-server `transform_tolerance` 0.3 s; mission goals stamped 0.
* **Fail-safe: `scan_guard`** (`crossbot/nav_stack/scan_guard.py`, started by both launch files) watches two ages against
  the node clock: the newest `/scan` header stamp, and the newest scan slam_toolbox took (map->odom stamp - 0.5 s). It
  fails closed if map->odom claims a scan newer than any `/scan` (restamp or a foreign publisher). While either age exceeds
  `SCAN_STALE_STOP_S` = 0.5 s (or data is missing):
  * **zero velocity**: Nav2's `collision_monitor` is the last stage before the robot (`velocity_smoother` ->
    `cmd_vel_smoothed` -> `collision_monitor` -> `cmd_vel`) with two sources, `/scan` and the guard's heartbeat
    (`scan_guard/heartbeat`, a `sensor_msgs/Range` stamped with the OLDER of the two stamps, one point 50 m away so it never
    enters a polygon). A stale or missing heartbeat is "invalid source" -> STOP; a dead guard is therefore also a stop.
  * **goal cancelled**: every active goal on navigate_to_pose, navigate_through_poses, follow_waypoints, spin, backup and
    drive_on_heading is cancelled (zero-id cancel), repeatedly while not fresh.
  * `scan_guard/state` (latched JSON) reports state, ages, reason and counters. It returns to `ok` only after 1.0 s of
    continuous freshness. `mission.py` then resends the remaining waypoints (at most `--guard-resends`, default 3) and
    records transitions and resends in `scan_guard` of its result.
* `mission.py` reports `scan_stream`: messages, rate, max gap, gap p99, gaps over 0.5 s, and stamp-to-receipt lag.
* `crossbot/nav_stack/scan_link_probe.py` (Spark) + the pilot's `ros_cloud_pub.jsonl` (laptop) locate a live scan gap:
  simulator not publishing / transport / pointcloud_to_laserscan / slam_toolbox consumption, with lag, RTF and QoS.

Verified in the test world with the guard (DGX Spark, ROS domain 68, 6 GB capped scope, kinematic plant; go2nav,
`runs/nav2/go2nav/` on the Spark, not in git):

| run | input | guard | Go2 | result |
|---|---|---|---|---|
| `guard_none` | normal, max /scan gap 0.1 s | 0 stops during the mission | | 6/6, 24.7 m, 0 collisions, final 0.12 m |
| `guard_drop` | no clouds sim 40.0 to 44.0 s (max gap 4.1 s) | stale at 40.40 s (both ages 0.50 s), cancelled navigate_to_pose + follow_waypoints, collision_monitor "invalid source" stop; recovered 45.06 s | linear speed 0.027 m/s at the trip, < 0.01 m/s from 40.6 s, max 0.033 m/s until recovery | mission resent from waypoint 1, 6/6, 24.8 m, 0 collisions, final 0.22 m |
| `failclosed_guard_dead` | dropout run in which the guard process failed to start (launch bug, since fixed) | no heartbeat at all | collision_monitor stopped the robot for the whole run | 0.0 m travelled, mission failed: fail-closed as designed |

Both guarded runs also show a real **slam_toolbox consumption stall with /scan still fresh**: after the mission, the
`serialize_map`/`save_map` service calls blocked slam_toolbox's scan callback for 0.5 to 3.7 s (`/scan` age 0.06 to 0.1 s,
slam input age > 0.5 s), and the guard went stale. With `restamp_tf: true` and a `/scan`-only guard this would have been
invisible. Last scan -> guard trip is 0.5 s by construction; trip -> measured stop 0.2 s in the kinematic plant (0.15 s lag).

Live Isaac (docs/PILOT_INTEGRATION.md, live7/live7b, PR #38): the guard stopped the Go2 and cancelled goals six times in
live7b, each time because L1 clouds were lost in transport between the laptop and the Spark (35.9 % of 2,249 published,
bursts of 3.5 to 4.6 s, attributed by `scan_link_probe` against the pilot's publish log); no gap was in slam_toolbox
consumption. live7 exposed a guard bug (one map->odom stamped ahead of the clock poisoned a max-stamp; fixed in ac1644a).

Not verified: the physical Go2's stock controller response to zero
commands (the driver holds the last Move for 1 s per Unitree's docs; collision_monitor keeps publishing zero for
`stop_pub_timeout` 2 s). The 0.3 s control TF tolerance applies to hardware too; hardware stays gated.


## SIM-ONLY Go2 surrogate overlay and laptop-side LaserScan (go2nav, 2026-11-12)

* `configs/nav2/go2/nav2_sim_surrogate.yaml` (generated by `params.py`, file header `# SIM-ONLY`) is applied only with
  `nav2_overlay:=configs/nav2/go2/nav2_sim_surrogate.yaml` on top of the shared `nav2.yaml`, for the Isaac Lab surrogate +
  the pilot's SIM-ONLY command shaper: position-only arrival (xy 0.15 m, yaw ignored; 0.15 + live8 SLAM error p95 0.076 m
  < 0.25 m ground-truth evaluation tolerance, after live8 accepted wp2 on its estimate at 0.23 m while ground truth was 0.266 m), no backward motion, vx_max 0.30 /
  wz_max 0.6 (just above the measured surrogate minima), GoalAngleCritic off. Hardware and the shared files are unchanged;
  the safety chain (collision_monitor, scan_guard, slam_toolbox) is not touched (unit test).
* `scan_source:=external` skips `pointcloud_to_laserscan` here; the pilot then publishes `/scan` from its own port of the
  node (equal to the real node on 100 recorded clouds, PR #38). Over the laptop->Spark link this lost 0 of 264 scans vs
  1.5 % (15 Hz clouds) and 65 % (10 Hz clouds) in a bandwidth-only test; in live8 0 of 263, no guard trips.
* `scan_link_probe --no-cloud` avoids becoming a second reader of the cloud (unicast DDS sends one copy per reader).
* live7's 419.5 s map->odom: an orphaned slam_toolbox keeps republishing its frozen map->odom at 50 Hz after the
  simulation stops (reproduced: `runs/nav2/go2nav/stale_tf_demo.sh`); the guard rejects stamps ahead of the clock and the
  live scripts refuse a non-empty ROS domain. live8 results and limits: docs/PILOT_INTEGRATION.md.
* Mission evaluation is strictly ordered (`metrics.ordered_waypoint_report`): waypoint k counts only when ground truth is
  within the tolerance at or after waypoint k-1's in-order arrival; closest approach in any order and out-of-order-only
  visits are reported separately; `waypoints_in_order` is part of the result. Nav2 SUCCEEDED alone never passes.
