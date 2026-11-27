# G1 arm planning with cuRobo

`crossbot/robots/g1/curobo_arms.py` plans both G1 arms (14 DOF, base `torso_link`) with cuRobo 0.9 against a world built from the
G1's own sensors, and answers `blocked` instead of returning a colliding path. Requested by Dhruv on 2026-11-27 (12:49): the
arms used damped-least-squares IK with no obstacle model (ik.py, wbc.py), and the hands rubbed the station edge in attempt 13
and the walk-in. Not wired into `station_pickup.py` yet.

## Pieces
- Robot model: `tools/curobo/build_g1_arms.py` keeps the torso_link subtree of the official URDF (arms, Revo2 hands, head),
  folds the finger joints open, fits spheres to the official unitree_ros STL meshes with cuRobo RobotBuilder, then re-covers
  every hand link with k-means spheres from the same meshes (the builder's fallback had put fingertip spheres 6-11 cm off the
  tip meshes). Self-collision between arms, hands, torso and head is on. 328 spheres. Arm-link mesh surface left outside the
  spheres: at most 11 mm (wrist roll); the planner pads obstacles by the required clearance + 15 mm.
- World (`world_from_sensors`): tray floor and walls at the tag-3 tray pose; station top as a slab from a plane fit of head-depth
  points at the tray's base height; any other head-depth point above the top as 3 cm voxels, with points on the robot's own
  spheres or on the modelled boxes masked out. All in torso_link at plan time.
- Planning: start already inside the margin -> an escape segment backs the hands out first (planned without the world, accepted
  only if the clearance never gets worse than at the start and ends clear). Each segment is retimed from rest to rest at
  50 Hz with peak joint speed 0.5 rad/s (the 'joint' mode rate limit is 2 rad/s). Every plan is certified on the unpadded world
  (robot spheres, dense resample) before it is returned.
- Service: `~/Dhruv/envs/curobo/bin/python crossbot/robots/g1/curobo_arms.py --port 18745` (run as a file: the package
  `__init__` needs pydantic, which the cuRobo env lacks). Client: `G1ArmsClient(port).plan(phase, q_start, goal, world)` ->
  `{status, q (50 Hz rows, JOINTS order), duration_s, clearance, ...}`; `joint_targets(out, k)` gives the 'joint' mode dict.

## Offline replay (`tools/curobo/g1_arms_replay.py`, no Isaac)
Start joints and IK raise target from each run's 50 Hz log and `raise_start` event; the torso pose from the truth pelvis pose and
the recorded waist joints. Planner world: tray at the run's perceived pose (SAM 3), the truth tray pose, or the truth pose 3 cm
toward the robot (the tag-3 error measured in walk-in 2); the station top as the layout slab (head-depth frames were not
recorded in these runs). Scoring: the official STL meshes posed by URDF FK against the TRUTH station slab and tray walls. Stances
8 and 12 cm farther back are counterfactuals (same arm start; the IK baseline is the G1's own DLS IK re-solved to the shifted
targets, linear joint raise as executed today). Clearances in cm, negative = penetration (the slab is 4 cm thick, so -2.0 is
fully inside it).

| run | back cm | goal lift cm | start | IK raise | cuRobo, truth tray | cuRobo, tag-3 err 3 cm | cuRobo, SAM 3 tray |
|---|---|---|---|---|---|---|---|
| attempt13_r2 | 0 | 0 | -0.0 | -2.0 | blocked | blocked | blocked |
| attempt13_r2 | 0 | 5 | -0.0 | -2.0 | blocked | blocked | blocked |
| attempt13_r2 | 8 | 0 | +6.6 | -0.0 | +6.2, 10.0 s | blocked | blocked |
| attempt13_r2 | 8 | 5 | +6.6 | +0.7 | +6.0, 10.7 s | blocked | blocked |
| attempt13_r2 | 12 | 0 | +10.6 | +0.5 | +6.8, 10.9 s | +7.5, 8.7 s | +8.7, 9.4 s |
| attempt13_r2 | 12 | 5 | +10.6 | +2.8 | +7.3, 10.9 s | +7.8, 9.3 s | +7.0, 11.9 s |
| walkin_r1 | 0 | 0 | -0.0 | -2.0 | blocked | blocked | blocked |
| walkin_r1 | 0 | 5 | -0.0 | -2.0 | blocked | blocked | blocked |
| walkin_r1 | 8 | 0 | +2.0 | -1.8 | +5.9 (escape +2.0), 13.8 s | blocked | blocked |
| walkin_r1 | 8 | 5 | +2.0 | -1.2 | +7.2 (escape +2.0), 16.4 s | +6.7 (escape +2.0), 16.4 s | blocked |
| walkin_r1 | 12 | 0 | +5.9 | -0.7 | +5.9, 13.1 s | blocked | blocked |
| walkin_r1 | 12 | 5 | +5.9 | +0.1 | +5.9, 12.7 s | blocked | blocked |
| attempt15_r1 | 0 | 0 | +17.5 | +8.1 | +17.5, 6.3 s | +17.5, 6.1 s | +15.7, 9.7 s |
| attempt15_r1 | 0 | 5 | +17.5 | +9.4 | +10.6, 6.3 s | +10.0, 12.4 s | +17.5, 7.1 s |
| attempt15_r1 | 8 | 0 | +25.4 | +15.9 | +16.6, 11.1 s | +12.9, 9.9 s | +8.4, 12.5 s |
| attempt15_r1 | 8 | 5 | +25.4 | +17.4 | +17.2, 11.5 s | +13.1, 11.4 s | +9.8, 12.5 s |
| attempt15_r1 | 12 | 0 | +29.3 | +20.4 | +18.1, 11.2 s | +16.6, 10.0 s | +17.0, 9.9 s |
| attempt15_r1 | 12 | 5 | +29.3 | +21.7 | +12.8, 12.0 s | +17.8, 11.7 s | +18.2, 11.6 s |

Plan latency (successful plans, GB10): median 0.26 s, p90 0.55 s, max 0.78 s; service warm-up
21.9 s.

## What this shows
- Wherever the IK raise came within 3 cm of the station top or the tray walls (or went through them), the planned raise kept
  >= 5.9 cm on the meshes, or the planner answered `blocked`.
- At the actual stances of attempt 13 and walk-in r1 the hands already touch the station (0 mm, fingertips at the front edge
  under the top) before the raise starts; no raise from there keeps 3 cm, and the planner says `blocked`. The fix there is the
  stance or raising the arms before the final step in, not the raise.
- Tray perception errors toward the robot (SAM 3 5.6-12 cm, tag 3 about 3 cm) put the modelled tray onto the hands and turn
  several cases into `blocked` (conservative: no colliding path is returned).
- Head-depth check (walk-in 3 r1 raise-start frame, recorded by the G1 owner): the plane fit found the station top with 23,623
  inliers, its near edge 3.6 cm nearer the robot than the flush tray's edge (tag 3 itself is 3.1 cm off) and its height 3.9 cm
  below the tray frame. The height offset comes from rebuilding the torso pose from the yaw-only pelvis estimate to bring the
  world-frame tag pose back into torso_link; pass T_torso_tray straight from the tag solve (camera -> torso by FK) instead.
  64 voxels remained (cups and mugs, and, offline without the robot spheres, the robot's own hands); the service now drops
  voxels on the robot's own spheres at the start joints.
- Not done yet: a cuRobo plan on a recorded depth world, the held tray in
  lift/place, joint-space goals (mapped to wrist poses), wiring into station_pickup.py (with the G1 owner).
