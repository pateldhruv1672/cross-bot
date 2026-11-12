# G1 tray carry (issue #5): status and evidence

**Status: in progress. The grasp holds a loaded tray while standing still (1 trial). Walking, turns, the coffee-lab route and pushes are not tested yet; there are no success rates over seeds.**

Code: `crossbot/robots/g1/tray.py` (grasp geometry, tray-level target, prioritised arm IK, payload torques, command shaper), `crossbot/robots/g1/tray_sim.py` (visible Isaac Sim 6.0.1 trials), `crossbot/robots/g1/carry_route.py` (coffee-lab route), carry mode in `crossbot/robots/g1/wbc.py`.

## Grasp: hold the tray from below, lock it with the thumbs

Requested by the user on 2026-11-12 with a reference photo: hands at the two short ends, fingers under the tray, thumbs on top of the rim. How this maps onto the BrainCo Revo2 (geometry from the URDF meshes, `TrayCarry.nominal_grasp`):

- **Palm up** under each short end, wrist 21 mm below the tray floor and 0.268 m out from the tray centre line.
- **Fingers** point inward and forward (55° from the inward axis) and stay almost straight, 1 to 3 mm under the floor. They carry the tray from below; curling them would push them up into the floor.
- **Thumb** first rotates up outside the end wall (`thumb_rot` 0.95, flex 0), then flexes towards the rim (`thumb_flex` 0.4) and presses on it.
- The arm motion (pre-grasp below and outside the tray, rise, lift) is planned once with multi-seed IK on the measured tray pose and run in joint space. Payload gravity feed-forward ramps in during the lift.
- Nothing is attached or teleported. The tray is held by contact and friction only (hand friction 0.9, tray wood 0.45).

**Thumb limitation, measured.** The SimReady tray rim is 64 mm high. Lying palm-up under the floor, the Revo2 thumb tip reaches at most about 75 mm above the support plane (FK). So it gets to the rim's top outer edge but cannot fold fully over it. In the held trial the thumb tip rests 4 mm outside the wall at rim height (tray frame y 0.228 m vs. wall outer face 0.224 m, z 0.063 m). It blocks the tray against the wall's outer upper edge rather than lying on top of the rim. A rim of about 45 mm or less would let the thumb sit on top. Tilting the palm does not help: the palm-contact constraint lowers the thumb in both directions (checked at ±10–30°).

## Evidence

All runs: DGX Spark, Isaac Sim 6.0.1, visible window (DISPLAY :1), PhysX 200 Hz, GR00T lower body, branch `g1/tray-carry`. Four rigid cup proxies (two mugs at 0.61 kg, two espresso cups at 0.18 kg, payload 2.48 kg with the tray). The counter is a static slab with a toe kick and is removed after the lift. Ground-truth tray pose is used for planning; on the robot this would come from perception.

### dev16 / dev19: tray held for 10 s while standing (success, 1 trial)

Measured over the 10 s hold: tray held, 4/4 cups upright and on the tray, max cup slide 0.0 mm, max hand slip 3.9 mm, max tray tilt 8.4° (spill ratio 0.63 of the 18° mug spill angle), pelvis 0.746 m, no fall. dev19 is the same deterministic trial (identical metrics) recorded with a camera at the right hand.

| On the counter, thumbs swinging up | Counter removed, tray held | End of the 10 s hold |
|---|---|---|
| ![dev16 frame 95](assets/g1_tray/dev16/frame_00095.jpg) | ![dev16 frame 140](assets/g1_tray/dev16/frame_00140.jpg) | ![dev16 frame 232](assets/g1_tray/dev16/frame_00232.jpg) |

| Right hand: palm under the floor, thumb raised outside the end wall (on the counter) | Right hand at the end of the hold, counter gone |
|---|---|
| ![dev19 frame 106](assets/g1_tray/dev19/frame_00106.jpg) | ![dev19 frame 230](assets/g1_tray/dev19/frame_00230.jpg) |

Limits: one seed, standing only. The 8.4° tilt comes from the right hand sitting about 4 cm lower than the left in the tray frame; this is not fixed yet. Cups are rigid proxies scored with a quasi-static spill metric, with no liquid slosh simulated.

### dev2: earlier side-squeeze grasp (failure, kept for comparison)

The first design clamped the end walls between the palms. The tray never lifted and fell when the counter was removed. This failure led to the bottom-support grasp above.

| Grasp attempt | Tray falling after the counter is removed |
|---|---|
| ![dev2 frame 55](assets/g1_tray/dev2/frame_00055.jpg) | ![dev2 frame 72](assets/g1_tray/dev2/frame_00072.jpg) |

## Not yet done

- Walking 0.2 / 0.3 / 0.4 m/s, start/stop, 90° turns, the coffee-lab route (`carry_route.py`, A* on `coffee_lab.pgm`, flat ground without room geometry), mild push. Before vs. after the tray-level IK, over several seeds.
- Levelling the 8° roll during the hold.
- Episode recording in the training format (`--episode`) and the `carry_tray` skill-registry entry.
- Unit tests for `tray.py`.


## Perception/fallback adapter work (2026-11-12, not physically integrated)

`crossbot/robots/g1/tray_skill.py` exposes `HeadFrame.from_hal`, `G1TraySkill.perceive_tray`, `plan_grasp`,
`grasp_command`, `start_carry`, `verify_lifted`, and `monitor`. Commands are returned to the caller, not dispatched;
execution must use the existing ActuatorGate and readiness contracts. Hardware execution is not enabled.

The frame adapter consumes the existing HAL/episode camera dictionary (rgb, aligned_mm), calibrated colour intrinsics,
optical-to-torso extrinsic and gravity-referenced torso orientation. SAM 3 tray masks and aligned depth feed the pose
estimator. Pose covariance is heuristic, not calibrated. `customer_goal_from_memory` refuses authored or stale person
poses; deployment supplies a live occupancy grid, never the authored evaluation map.

Validation: 17 tests passed (synthetic geometry, synthetic HAL-shaped frame replay, stale-observation refusal,
customer-memory checks and limited static simulator-import checks). These are not real-sensor replay, SAM 3 accuracy,
collision-clearance tests or physical task success. The static checks are limited guards, not a proof of no information leakage.

**Existing tray_sim.py remains privileged evaluation code:** its approach/grasp uses USD tray transforms, its route uses
layout and an authored occupancy map, its base state is simulator ground truth, its stand removal is an evaluation
fixture, and task metrics use privileged cup/tray states. The new perceived adapter is NOT yet wired into that loop.
No perceived-versus-privileged closed-loop comparison exists yet. Do not advertise fallback actuation readiness.

Dataset gate: no bulk collection. The requested public destination is
`dhruv1672/crossbot-g1-tray-delivery-rgbd` (400 requested simulation episodes). First replace the high-rim tray with a
flat Revo2-graspable tray and verify fingers underneath/thumbs on top, then demonstrate visible pick/carry/place across
seeds, record the full HAL state/RGB-D contract, validate lossless depth and the installed LeRobot loader, and measure
encoded size plus disk/transfer budgets. Current evidence proves standing hold only, not locomotion or placement.

### Dispatch and readiness (bbadb9d+)

`tray_skill.dispatch(gate, step)` is the only dispatch helper: it sends a `g1_tray_<phase>` step (side-effecting, never in
the gate's idempotent set) through `ActuatorGate.execute` only after `crossbot.runtime.readiness.require_backend` accepts
the gate's body. It fails closed when that readiness module is absent (it is not yet on main; it lives in the
architecture workstream) or the backend has not declared all four tested capabilities with `observe_full()`/`safe_stop()`.
`tests/test_tray_skill_dispatch.py` uses a real ActuatorGate in a temp directory: an unready backend, a backend claiming
capabilities without the methods, and a missing readiness module are all refused with the body untouched and no journal
intent. The Isaac G1 sim body declares no capabilities, so the skill cannot actuate through this path today.

Memory fix: `fit_plane_ransac` used a full SVD of the (N,3) inlier matrix, allocating an N x N matrix (about 25 GB at
46k points) and OOM-killing the suite. It now uses the 3x3 scatter eigen-decomposition (0.1 s, 102 MB); regression test added.


## Flat tray pilot dev20 (148cca6, 2026-11-12)

**Privileged standing mechanics passed one trial; perceived grasp and deployment readiness did not.**
Visible Spark run `runs/g1_tray/flat_shadow_dev20`, `--tray flat --scenario stand --seeds 1 --variants after
--perceive shadow --video --episode --closeup --max-sim 35`, 14 GiB hard scope cap, no swap. Shared heavy-sim window
ACKed by datagen/integration, fresh MemAvailable 31.8 GiB; released after process exit. No laptop window opened.

![Actual visible pilot and head camera](assets/g1_tray/flat_shadow_dev20/inspection.jpg)

Real frames from run flat_shadow_dev20, source commit 148cca6 (not generated). Top two rows and bottom-left:
front-oblique visible simulator at video frames 45, 85, 125, 165, 220. White G1 with Revo2 hands at the short ends
of a pale wooden low-rim tray, two white tall cylindrical cup proxies and two smaller coral cylindrical proxies.
Early frames show the stand under the tray; later frames show standing hold with the stand removed. Bottom-right:
actual head-D435i RGB at recorded hold frame 50, looking down into the tray; all four cup proxies are visible,
with near objects cropped by the image edge. This overview does not establish thumb-pad contact or grasp robustness.

Measured: 10.02 s standing hold, no fall, 4/4 proxies upright/on tray, maximum cup slide 0.5 mm, hand slip 2.9 mm,
maximum tray tilt 8.46 degrees, spill risk ratio 0.589 (proxy metric, not simulated fluid). Distance 0 m: **no walking,
no delivery and no placement**. Fingers/thumbs need a closer contact inspection; FK is not contact evidence.

SAM3 + aligned-depth shadow: 24/24 pose estimates returned, median translation error 48.7 mm, maximum 60.0 mm,
median yaw error 0.13 degrees, maximum normal error 2.48 degrees; median latency 1.059 s. The stopped pre-grasp
sample itself had 60.0 mm position error. During hold the visible tray footprint is truncated along x (about
278 vs specified 329 mm); the no-prior near-edge fallback is therefore suspect, not verified as the cause.
Cup presence returned zero despite four visible proxies. These are plain cylinders, so semantic appearance is a
possible contributor, not a confirmed diagnosis. **Do not enable perceived grasp or bulk collection.**

Recording: 111 HAL v1 RGB/raw depth/aligned-depth frames plus body joint state/targets and camera transforms,
and 223 exterior video frames. Starts at hold, not approach/pick. It is diagnostic evidence, NOT the requested
complete training dataset (missing full pick phases and requested IMU/torque/Revo2 telemetry). Simulator pelvis,
tray and cup values are privileged ground truth. The original summary's `grasp_pose_error=0` compared the
*privileged control target* to itself; it does not measure perceived pose accuracy. Subsequent summaries rename
that field to `control_target_vs_privileged_error` and expose the actual perceived grasp samples separately.


### dev20 diagnosis (offline, recorded frames; no new Isaac run)

**Tray x error = field of view, not noise.** Projecting the true flat-tray corners through the recorded head
camera pose (pitch about 54 degrees down, 42.5 x 69 degree colour FOV, camera 0.40 m above the tray floor and 0.165 m
behind its centre) puts the near edge at v = 509-670 px, below the 480 px image. The near corners also fall outside the
left and right image edges. SAM 3's tray box spans x 21-813 px and reaches the bottom row. With the near edge missing,
the no-prior fallback treats the nearest visible row as the near edge and shifts the centre outward. That predicts
the measured error: +48 to +60 mm along tray x, with y -3.4 to +0.5 mm, z -0.4 to +0.9 mm, yaw within 0.34 degrees and
normal within 2.5 degrees. At the grasp standoff the tray spans about 50 degrees vertically, more than the 42.5
degree FOV, so no torso pitch can show all of it from there. A geometric search on the recorded pose, which assumes
pitch about the camera x axis and is not a body-kinematics check, finds full visibility (12 px margin) only with the
camera pitched UP at least 7.5 degrees AND the tray centre at least 0.175 m farther away (0.34 m horizontal from the
camera). So the full-view estimate has to come from a viewing posture during the approach, with partial-view
re-estimation near the tray seeded by that earlier full-view estimate. That is a design proposal and is not run.

**Cups = vocabulary/appearance, not size or depth.** On recorded frames 50 and 110, SAM 3 returned **no** detection
for "cup", "mug" or "coffee cup". "white cylinder" and "cylinder" found all four proxies, two of them below the 0.5
threshold. Each proxy covers 93-148 px across, and aligned depth inside the masks is 98-100% valid. Once detected,
the on-tray geometry check accepts them (top about 0.10 m above the tray underside). The near proxies are clipped
by the image bottom. Do not tune the prompt to "cylinder": the real cups look like cups. Replace the proxy visuals
with real cup meshes (physics proxy unchanged) and re-evaluate.

**Grasp tolerance budget (URDF FK, not yet physics-measured):** y +/-5 mm (thumb-lock margin 6.8 mm to both lip faces,
less observed hand settling); z +/-2 mm for the thumb lock (+/-10 mm for finger support only, preload 10 mm); yaw
+/-1 degree (each hand sits 0.268 m out, so 1 degree is 4.7 mm at the hand); x +/-20 mm provisional (finger support
spans much more, but the arm IK workspace is x 0.18-0.30 m in torso). Only x currently fails. Next is a physics
sensitivity sweep with injected offsets on the privileged pose.
