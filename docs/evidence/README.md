# Evidence screenshots

Screenshots of completed (or partly completed) Cross-Bot tasks, checked into the repository so the docs do not depend
on expiring Storage links. Every image here is an actual saved simulator render or an overlay produced from recorded
simulator data; none is a mock-up. Images are re-encoded as JPEG (at most 1280 px wide); the originals stay in Mana Storage under the listed source path.

Each entry gives the run, the source commit, what the image shows and what it does **not** establish.

| Task | Run | Source commit | Kind of evidence |
|---|---|---|---|
| [Datacenter mechanisms](#datacenter-rails-and-faulty-unit-pull) (#22, #24, PR #29) | `scene_v2` 2026-11-12 | `3974954` (merged `797872d`) | Isaac Sim 6.0.1, visible window, scripted force; no robots |
| [Lidar deskew](#lidar-per-point-deskew-visible-run) (#6, PR #30) | `motion_visible` 2026-11-12 | `b6ca561` (merged `431f7cc`) | Isaac Sim 6.0.1, kinematic stand-ins in a test room |
| [SAM 3 detections](#sam-3-detections-on-recorded-data) (#9, PR #32, PR #39, images from PR #42) | `xarm_demo_s5`, `v5_sam3_pack` replay | `83ddeed`, PR #39 (merged `0e2538b`) | Recorded simulator data replayed through SAM 3; not a live robot |
| [Physical mug grasp](#physical-mug-grasp-curobo-expert) (PR #31, draft) | `probe_grasp_v1` 2026-11-12 | `4101a75` (branch `datagen/pipeline`, not merged) | Isaac physics, friction grasp and lift only |

## Datacenter: rails and faulty-unit pull

Run `scene_v2` (laptop RTX 5080, Isaac Sim 6.0.1, visible window), produced by `envs/datacenter/tools/open_scene.py`
at `3974954`; record `envs/datacenter/evidence/scene_laptop_20261112.json` (354 prims, server `srv_b3_u20`, 20 N pull,
travel 0.45 m). Source: Storage `crossbot/arch/datacenter/`.

![Datacenter overview](../assets/evidence/datacenter/scene_v2_20261112/overview.jpg)

*Overview of the synthetic layout: workshop and data hall separated by a wall with the hall door (beige), one rack row
seen from the back (closed grey box) and one from the front with 1U servers on rails.*

| Before | After a 20 N pull |
|---|---|
| ![Rack before pull](../assets/evidence/datacenter/scene_v2_20261112/aisle_before.jpg) | ![Rack after pull](../assets/evidence/datacenter/scene_v2_20261112/aisle_after_pull.jpg) |

*Cold-aisle view. Before: all units seated; the faulty unit shows an amber status LED, the others green. After: the
faulty unit has slid out on its prismatic rails to the 0.45 m stop while its neighbours stay seated.*

**Limits.** The force is scripted, not a G1 contact; rail friction is viscous only; the layout is synthetic (not a
measured hall). DIMM latch results (held to 40 N closed, removed with both latches open) are numeric only in
[`physics_check_laptop_20261112.json`](../../envs/datacenter/evidence/physics_check_laptop_20261112.json); no DIMM
screenshot was saved. No robot performed any datacenter step in physics. Details: [envs/datacenter/README.md](../../envs/datacenter/README.md),
[ARCHITECTURE.md](../ARCHITECTURE.md).

## Lidar per-point deskew (visible run)

Run `motion_visible` (Spark, Isaac Sim 6.0.1, PhysX 200 Hz, visible window, ceiling hidden for the view), produced by
`crossbot/sensors/isaac_motion_check.py` at `b6ca561`. Source: Storage `crossbot/sensors/motion_visible/`.

| t = 16 s | t = 24 s |
|---|---|
| ![Deskewed scans t=16 s](../assets/evidence/sensors_deskew/motion_visible/view_t016.jpg) | ![Deskewed scans t=24 s](../assets/evidence/sensors_deskew/motion_visible/view_t024.jpg) |

*10 x 8 x 3 m test room with pillars. Orange: G1 MID-360 scan (torso stand-in on a 1.5 m circle with bob) projected with
per-point deskew; blue: Go2 L1 scan (base stand-in on a figure-eight with wobble). Points sit on walls and pillar faces.*

**Limits.** The images show deskewed scans only; the before/after numbers (G1 p95 60.3 → 11.7 mm, Go2 below-floor
points 1.03 % → 0.002 %) are measured in [SENSORS.md](../SENSORS.md#motion-deskew-lidar-odometry-imu-issue-6), not
visible in these frames. Bodies are kinematic stand-ins, not walking robots; not yet in the coffee pilot.

## SAM 3 detections on recorded data

Checked in by the perception workstream (PR #42, `docs/assets/perception/`); not duplicated here. Full captions and
limits: [PERCEPTION.md, Evidence screenshots](../PERCEPTION.md#evidence-screenshots).

| xArm demo, three D435i views (run `xarm_demo_s5`, `83ddeed`) | Go2 replay keyframes (session `v5_sam3_pack`, PR #39) |
|---|---|
| ![xArm red cube in three D435i views](../assets/perception/xarm_demo_s5/three_cameras_red_cube.jpg) | ![Continuous service keyframes](../assets/perception/live_v5_sam3_pack/keyframes.jpg) |

*Left: the red cube detected in left wrist, bird-eye and right wrist views, all resolved to entity `0001` (episode xy
error median 2.6 mm). Right: 12 keyframes in 20.5 s from the Go2 front D435i, SAM 3 p50 0.94 s, max lag 1.6 s.*

**Limits.** Isaac Sim recordings processed on the DGX Spark: recorded replay, not live ROS input and not a physical
robot; one likely false-positive person remains; RGB-only scene cameras never produce metric poses.

## Physical mug grasp (cuRobo expert)

Run `probe_grasp_v1`, job `cup_place:table_to_spout:0` (laptop Isaac, physics 120 Hz), `tools/datagen/probe_isaac.py`
on branch `datagen/pipeline` at `4101a75` ([PR #31](https://github.com/pateldhruv1672/cross-bot/pull/31), draft, not
merged). Report (Storage `crossbot/datagen/probe_grasp_v1/report.json`): plan success, gripper closed on a ceramic mug,
`grasp_held: true`, object lift 0.0993 m equal to TCP lift.

| Bird-eye D435i | Left wrist D435i |
|---|---|
| ![Bird-eye view of the grasp](../assets/evidence/datagen_grasp/probe_grasp_v1/bird_eye.jpg) | ![Left wrist view of the mug](../assets/evidence/datagen_grasp/probe_grasp_v1/left_wrist.jpg) |

*Bird-eye: left xArm holding the red mug near the espresso stand-in; handover marker (square) and tray on the right.
Left wrist: the mug rim between the gripper fingertips at the bottom of the frame.*

**Limits.** Grasp and lift only. The same job's placement under the spout does not work yet (`table_to_spout` 0/4).
The bird-eye frame was saved three minutes after `report.json`, after the bird-eye lens fix, so it is not certain to be
the same trial as the measured lift. The scene is the pre-correction coffee station: it does not show the final station
layout or the face-mounted buttons.

## Not covered here (missing or not yet valid)

* Coffee station layout (#1): screenshots exist in Storage `crossbot/coffee_lab/` but the station is being reworked
  (machine placement, face-mounted buttons, base spacing); deliberately not presented as complete.
* Button press: the `pilot_v2` press episodes used the superseded top-mounted horizontal buttons; not current.
* G1 tray carry (#5): only failed grasp attempts exist; no successful carry.
* Datacenter DIMM latch frames, live (not replayed) perception, Nav2 arrival in physics, end-to-end serving: no
  screenshots exist.
* Coffee-lab doors/map and pilot contact sheets (`crossbot/coffee_lab/`, `crossbot/pilot/`) are referenced as Storage
  paths in [COFFEE_LAB.md](../COFFEE_LAB.md) and [PILOT_INTEGRATION.md](../PILOT_INTEGRATION.md); their owners are
  still changing those docs and should check in their own screenshots.
