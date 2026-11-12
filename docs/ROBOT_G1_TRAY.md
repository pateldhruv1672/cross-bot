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


## Whole-tray view, grasp tolerances and one perceived pick/carry/place (dev21, dev22; 2026-11-12)

Code: `tray_sim.py --view-x/--cups-visual/--grasp-offsets/--eval-gate`, scenario `place`; `tray_skill.check_grasp_observable`,
prior-consistency and cup/mug merge; `tray_perception.mask_border`; geometry tool `tools/g1_tray_fov.py`. Both runs used this
code as an uncommitted working tree on top of 23bb484; it was committed unchanged afterwards in the commit that adds this section.
Visible Spark window, `run_tray_sim.sh` hard memory scope (19 and 20 GiB, no swap), one Isaac job at a time, slot `spark_isaac` held.

### 1. Why dev20 saw the tray biased by 49-60 mm, and the fix (posture/standoff, not estimator tuning)

The D435i is fixed on the torso; GR00T owns the waist, so the camera pitch is not commandable. Measured in simulation it sits
54.3 degrees below horizontal while standing (URDF default posture 47.6 plus 6.7 degrees of forward lean). `tools/g1_tray_fov.py`
projects the flat tray through that camera. At the grasp standoff (tray centre x = 0.30 m in torso_link) the near side reaches
about 145 px below the 480 px image with either pitch, which is the dev20 truncation. The whole tray fits only with
the tray centre at x = 0.40-0.525 m (measured lean) or 0.40-0.70 m (URDF pitch); 0.45 m keeps at least 55 px margin in both cases.
The original spawn distance (0.60 m) cuts the far edge with the measured lean.

New sequence (`--view-x 0.45`): walk to x = 0.45, stand 1.5 s, perceive; the view must have no partial axis and a tray mask that
touches no image border, else the closed loop fails (`no_full_tray_view`). Walk on to x = 0.30 and perceive again: the near edge
is now cut, so that axis is flagged partial. The estimator itself is unchanged: the whole-view pose, moved into the current
torso frame by base odometry, is passed as its existing `prior`, which picks the observed far edge. `check_grasp_observable`
(used by `plan_grasp` and the sim) accepts a partial axis only when a prior resolved it AND the estimate lies within 20 mm /
2 degrees of that prior; without a prior, or when they disagree, the grasp is refused. Unit tests cover all three cases on a
synthetic truncated view (`tests/test_tray_skill_contract.py`).

Cups: the cylinder proxies now carry SimReady mug visuals (`--cups-visual mesh`: nvidia/simready-assets
`dishware_mug_coffee_a01` for the mugs, PalatialSim `D00160` scaled to the espresso proxies; CC-BY-4.0, fetched by
`tools/envs/fetch_assets.py --only mug_red,mug_white`, gitignored). Physics is the unchanged cylinder (hidden); the visual has its
physics schemas removed. The cup prompts are now "cup" and "mug" with overlapping masks (IoU > 0.5) merged to one object.
Resolution and crop were not changed: the whole cups are already 93-148 px wide.

### 2. Grasp tolerances: physics sweep dev21 (privileged pose + injected offset)

![Tolerance sweep, actual visible frames](assets/g1_tray/tol_sweep_dev21/inspection.jpg)

Real frames from `runs/g1_tray/tol_sweep_dev21` (10 robots in one visible window, far camera; top: grasp/lift, bottom: end of
the 10 s standing hold). The robots are small at this distance; the per-robot outcomes are in
[summary.json](assets/g1_tray/tol_sweep_dev21/summary.json). One seed, one trial per offset, flat tray, stand scenario, cylinder cups.

| grasp target offset (tray frame) | tray held 10 s | max tilt | spill proxy | note |
|---|---|---|---|---|
| none (baseline) | yes | 17.1 deg | 1.12 FAIL | same seed as dev20 (8.5 deg): hold tilt varies run to run |
| x +25 mm | yes | 14.3 deg | 0.90 | hand slip 10 mm |
| x -25 mm | yes | 9.4 deg | 0.66 | |
| x +40 mm | yes | 19.0 deg | 1.08 FAIL | cup slid 23 mm |
| x -40 mm | **dropped** | - | - | tray lost after the stand was removed |
| y +5 / -5 / +10 mm | yes | 8.7 / 8.6 / 8.7 deg | 0.68 / 0.67 / 0.57 | |
| yaw +2 / -2 deg | yes | 15.0 / 9.2 deg | 0.87 / 0.85 | |

Hands never pushed the tray before the lift (displacement at most 1.5 mm, 0.6 degrees). Derived gate for a perceived grasp:
|x| <= 20 mm, |y| <= 5 mm, |yaw| <= 1.5 degrees (inside the held range, single trials), |z| <= 2 mm (FK thumb-lock budget,
not swept). The baseline itself failing the spill proxy shows that hold quality (the known right-hand-low roll) dominates over
these offsets; that is a mechanics problem, not a perception one, and is not fixed here.

### 3. One perceived pick, carry and place: dev22

`--tray flat --scenario place --speed 0.15 --place-d 0.5 --seeds 1 --variants after --perceive closed --view-x 0.45
--cups-visual mesh --eval-gate 0.02,0.005,0.002,1.5 --video --closeup --episode --max-sim 60`, MemAvailable about 32 GiB at start.

![Actual head camera and visible sim frames](assets/g1_tray/perceived_place_dev22/inspection.jpg)

Real frames from run perceived_place_dev22 (not generated). Top left: head D435i RGB at the view standoff, whole tray with two red
mugs and two white mugs inside the image. Top right: head RGB at the grasp standoff, the near tray edge and the near cups cut by
the image bottom. Middle and bottom: visible simulator, thumb lock on the grey pick stand; carrying toward the pale teal
destination stand after the pick stand was removed; lowering onto it; tray resting on it with all four cups upright and the
robot stepped back.

Perception (SAM 3 + aligned depth, error against the privileged sim tray pose, [perception.json](assets/g1_tray/perceived_place_dev22/perception.json)):

| sample | x / y / z error (mm) | yaw | cups on tray |
|---|---|---|---|
| view standoff, whole tray | +0.5 / +4.3 / +1.2 | 0.17 deg | 4 of 4 (8 cup/mug masks, scores 0.92-0.96) |
| odometry-moved view at the grasp standoff (base moved 138 mm) | -0.3 / +5.1 / +1.2 | 0.24 deg | - |
| grasp standoff, truncated, prior-seeded (used for the grasp) | -2.5 / -2.3 / 0.0 | -0.76 deg | 4 of 4 |
| same frame without the prior (dev20 behaviour, logged only) | **+60.3** / -3.1 / 0.0 | - | - |

At planning time (one tick later) the evaluation gate measured 3.5 / 4.5 / -0.2 mm and -0.35 degrees: inside the gate, with y
close to its 5 mm limit. Monitoring frames during the carry are truncated and have no prior; their position errors (35-76 mm)
are expected and unused, only tilt and cups are read from them. Median SAM 3 latency 1.1 s.

Mechanics ([summary.json](assets/g1_tray/perceived_place_dev22/summary.json)):
- Pick from the perceived pose: hands disturbed the tray 1.0 mm before the lift; held through the carry, hand slip 5.6 mm.
- Carry 0.53 m in 4.2 s at 0.15 m/s: 4 of 4 cups upright, slide 3.0 mm, tray tilt up to 10.1 degrees, horizontal tray
  acceleration p95 2.1 m/s2, **spill proxy 1.35: FAIL**.
- Place: tray resting on the destination (bottom 0.0 mm above its top, tilt 0.0 degrees, still), 4 of 4 cups upright on it, hands
  clear, robot standing. It ended **57.7 mm beyond the destination centre in x** (criterion 40 mm): **place FAIL**. The carry
  stopped 13.9 mm past the target and the robot drifted further while settling. The destination pose and the lowering height are
  privileged fixtures; the place target is not perceived.
- Overall `success_after` 0/1 (spill proxy and place offset). The perceived grasp itself worked.

Telemetry: one HAL v1 episode from settle to the end, 328 steps, `validate_episode` ok (warning: wall-clock step jitter up to 4 s
while SAM 3 runs; sim time in `t_sensor`). Each step has head RGB, raw and aligned depth, camera pose, body q/qd, 22 Revo2
joint positions, hand commands, joint position targets and feed-forward torques, measured projected joint forces, a sim IMU
stand-in and the phase; `privileged_fields` lists pelvis, tray, cups and imu_sim. Episode files are on the Spark only
([manifest](assets/g1_tray/perceived_place_dev22/episode_manifest.json)). This is a single diagnostic episode, not a dataset.

Still not done or not verified: approach and carry targets remain privileged; base odometry is the sim torso pose; the place
target is not perceived; one seed only; spill proxy fails during walking and in some standing holds; the hold roll is not
fixed; no real sensor or robot was used. Do not start bulk collection.


## dev20-dev22 diagnosis and local correction package (2026-11-12, NOT yet run in Isaac)

Diagnosed offline from the recorded dev20/dev21/dev22 traces, logs and the dev22 HAL episode; no new Isaac run. The dev21 and
dev22 results above are unchanged and stay the evidence of record (both failed). Everything here is a hypothesis plus local
code/tests until the proposed experiment runs.

**1. Hold roll and tilt variability.** Recorded tray up-vector during the hold and carry: about (-0.10, +0.10, 0.99) in dev20,
dev21 (robot 9) and dev22 alike, i.e. the tray sags toward +y (the left hand side, where both 0.61 kg mugs stand; the 0.18 kg
espresso cups are at -y) and its near edge drops. It appears at the lift (0 deg while the stand supports it, 5-7 deg at
stand removal, 8-10 deg during the carry, slowly creeping). In the tray frame the right wrist then drops 30-40 mm below its grasp height (z -0.017 m
at close to -0.05..-0.06 m in hold/carry, PH log lines) while the left stays at -0.012 m. The right end has lifted off the right fingers and is held by the thumb.
In the dev22 episode the right wrist-roll tracking error during hold/carry is +112..+120 mrad against -50..-56 mrad on the left
(mirror sign), and the right wrist-yaw error +66..+69 against -28..-41 mrad: the right wrist is deflected about twice as much.
Cause supported by these numbers (not by contact forces, which were not logged):
- The payload feed-forward assumed the CoM at the tray centre (0, 0, 0.03). From the cup layout and specs it is at y = +39 mm,
  so the left hand carries 59 % of the 2.18 kg, the right 41 %. The 50/50 command leaves an unbalanced 0.84 N m roll
  moment toward the mugs.
- The legacy model (`rigid_half`) applies half the weight at the CoM through each arm as if rigidly attached. At the recorded
  hold posture that asks each wrist for 3.1-3.9 N m of roll and 2.6-3.1 N m of yaw torque. A palm-up support with a one-sided
  thumb lock can only realise such internal moments through the thumb contact.
- The variability (8.5 deg in dev20, 17 deg in the dev21 baseline, same seed) is consistent with a grasp that loses one finger
  support and hangs on a thumb, but dev21 cannot show which axis differed: all ten robots wrote to the same trace key
  (`after_s0`), so only robot 9's trace survived. Per-robot summaries in dev21 are unaffected. Fixed: trace keys now include
  the robot index.
The pitch component (near edge down) is not explained by this split: both models must supply the same 2.1 N m pitch moment,
because the CoM lies ahead of the palm supports. That remains open.

Fix (default from now on, `--payload-split support`, legacy kept as `rigid_half`): each hand pushes up at its palm support
point (60 mm along the fingers, on the palm surface) with its lever-rule share of the weight. Only the residual moment the two
supports cannot carry is split as a wrist moment. At the dev22 hold posture this halves the wrist-roll feed-forward
(left -3.4 to -1.8 N m, right +3.6 to +1.4 N m) and shifts support to the heavy side (shoulder pitch -3.45 vs -2.75 N m).
`--payload-com layout` (default) takes the CoM from the cup layout and cup specs. **That is privileged sim knowledge.** On the
robot the CoM must come from perception (cup positions on the tray, with an assumed fill) or from measured wrist torques after
the lift; neither exists yet. Tests: `tests/test_tray_payload.py` (net force and moment balance, lever rule, legacy formula
preserved, wrist-torque reduction at a nominal grasp).

**2. Carry spill proxy 1.35.** Recomputed from the dev22 trace with the tray normal: static tilt alone gives 10.0 deg
(ratio 0.56 for the 18 deg mug limit), acceleration alone on a level tray 12.4 deg (0.69), both together 20.4 deg (1.14; the
summary's 1.35 uses each cup's own up vector). The acceleration is lateral (rms 1.18 m/s2, peak at the 1.65 Hz step frequency)
and equals the pelvis sway (rms 1.17 m/s2, 13 mm amplitude). The level-mode target does command a 13.2 mm counter-motion of the
hands (correlation -0.9 with pelvis sway), but the arms achieve 8.6 mm with lag and the tray still sways 13 mm in the world.
Walking speed is not the driver (ax rms 0.13 m/s2). Conclusion: the static tilt from item 1 is what pushes the ratio over 1.
No change is made to sway compensation: higher arm gains would depart from the robot's gain set, and the 10 Hz episode cannot
resolve the phase lag well. Measure again after the payload fix.

**3. Place overshoot 57.7 mm**, phase by phase from the trace (tray minus destination along the heading):
- carry end +12.5 mm. The stop rule fired on the measured tray, which lags.
- settling +28 mm while the pelvis moved only 3.7 mm. The level-mode target low-passes the pelvis at 0.8 Hz, so while walking
  at 0.126 m/s the tray trails its steady offset by about v / (2 pi 0.8) = 25 mm. After the stop it catches up. This is
  frame/offset accounting, not drift.
- lowering +14 mm (the pelvis stepped 9.5 mm forward as the load transferred).
- release and retreat +0.1 mm.

Fixes:
- `TrayCarry.settle_shift` predicts the catch-up, and the place approach stops on the predicted settled tray pose.
- `tray.place_pose` lowers toward the destination, closing up to 25 mm of the remaining horizontal offset with the arms.
- Both still use the privileged destination pose. Tests cover the filter lag and the bounded shift.
- The hand-FK held-tray pose differed from the sim tray by 37.7 mm (tracking error plus slip). It sets only the lowering
  direction; the drop height is privileged. Not corrected.

**4. Mug archive hashes.** SimReady Central re-zips every download with the current time: three downloads of `mug_white` gave
three ZIP SHA-256 values at the same byte size, with zip entry dates equal to the download time. Every extracted file of both
packages (34 + 11) matches the revision-pinned Hugging Face tree byte for byte: the LFS SHA-256, or the git blob SHA-1 for
small files.
- `nvidia/simready-assets@653d91e…`: CC BY 4.0 LICENSE.txt in the package.
- `PalatialSim/palatial-nv-asset-library@69a8732…`: dataset card and package manifest say cc-by-4.0; no LICENSE file in the package.

`envs/coffee_lab/assets.lock.json` is unchanged. The new `envs/coffee_lab/assets.content-lock.json` pins the per-file SHA-256s
and revisions. `tools/envs/verify_asset_content.py` checks them offline, and `tray_sim --cups-visual mesh` now refuses mug
visuals that do not match.

**5. Dependency on #58 (inspected read-only: runtime local head f49a85c).** `require_backend(body, feature, robot=...)` now
requires a fresh `crossbot.body_contract/v1` report bound to the robot id and the adapter's backend kind, refuses `real`, and
accepts `symbolic` only for privileged evaluation. `tray_skill.dispatch` still calls `require_backend(gate.body, feature)`
without `robot`, so with that code it refuses every step (fail closed, safe). Once #58 is merged, dispatch must pass the G1
robot id and execution mode, and the G1 backend must produce a real contract report. Nothing was changed or enabled here.

**Still open, unchanged by this package:**
- **Privileged inputs:** the approach and carry targets, the view-to-grasp odometry (sim torso pose), the place destination and
  drop height, the evaluation gate and the payload CoM.
- **Coverage:** one seed per condition.
- **Tolerances:** single trials per offset; z not swept; the dev21 baseline itself failed.
- **Sway compensation:** not improved.
- **Perception is not solved.** It has one good sample in sim with a sim D435i model and a sim-odometry prior, and no
  calibrated covariance.

**Proposed next experiment (not run; needs a slot and coordinator approval).** One visible Spark job, privileged grasp, A/B on
the same seeds:
`G1_TRAY_MEM_GB=20 crossbot/robots/g1/run_tray_sim.sh --tray flat --scenario place --speed 0.15 --place-d 0.5 --seeds 3
--variants after --payload-ab --payload-split support --payload-com layout --cups-visual mesh --video --max-sim 60
--out runs/g1_tray/payload_ab_dev23`.
This gives six robots: seeds 0-2 with `rigid_half`+centre and the same seeds with `support`+layout. Both arms include the
place-accounting fixes. Pre-registered pass for the fix: across the three seeds, median carry tilt is at most 4 deg and the
spill proxy is below 1, versus the legacy arm; place error is at most 20 mm in x and y in at least 5 of 6 robots (not a
claim about perception). A perceived (`--perceive closed`) rerun comes only after that, and remains one sample.


## dev23: payload model A/B, one planned batch (2026-11-12, evaluation-only)

**Result: the corrected payload model failed the pre-registered per-seed criterion (0 of 3 seeds).** It removed most of the hold
roll and brought the spill proxy below 1 on two of three seeds. It also lowered the carried tray by about 30 mm, and two of its
three placements were ruined during the retreat. The legacy group failed too: spill proxy on all three seeds, and placement
within 20 mm on none.

Source: local commit `9ddab70` (branch g1/tray-carry rebased on main 76ca8b2, not pushed).
Command: `G1_TRAY_MEM_GB=20 crossbot/robots/g1/run_tray_sim.sh --tray flat --scenario place --speed 0.15 --place-d 0.5 --seeds 3
--variants after --payload-ab --payload-split support --payload-com layout --cups-visual mesh --video --episode --max-sim 60`.
- **Machine:** visible Spark window, systemd scope MemoryMax 20 GiB, no swap, MemAvailable 34.4 GiB at launch. Slot `spark_isaac`
  was claimed, then released after the process exited. Six robots, seeds 0-2, each seed once per model. One batch, not repeated.
- **Evaluation only:** standalone mechanics harness. Privileged grasp pose, approach, carry target, destination fixture, drop
  height and layout CoM. No ActuatorGate or readiness path; nothing here is deployable.
- **Cups:** identical to dev22 (cylinder physics, SimReady mug visuals verified against the content lock). This is **not** a
  validation of the D00864 cup or of the new fill states.

![dev23 actual visible frames](assets/g1_tray/payload_ab_dev23/inspection.jpg)

Real frames from `runs/g1_tray/payload_ab_dev23/video.mp4`, five of the six robots in view, far camera (not generated).
- Hold after the lift, with the grey pick stands.
- Carrying toward the teal destination stands.
- Trays lowered onto them.
- During the retreat one tray is pushed sideways.
- At the end one tray and its red and white cups lie on the floor next to a robot (k4 per the trace); the others rest on their stands.
Which image robot is which trace key is not labelled in the video.

![dev23 recorded traces](assets/g1_tray/payload_ab_dev23/traces.png)

Plotted from the recorded `trace.json` (sim state; contact forces from a PhysX rigid-contact view filtered by the 19 + 19 hand
bodies). Panels: tray tilt; right wrist height in the tray frame; vertical hand-to-tray force per hand. Red dashed = legacy,
blue = corrected.

| seed | group | carry tilt median / max | spill proxy | final place dx, dy | per-seed pass |
|---|---|---|---|---|---|
| 0 | legacy `rigid_half` + centre CoM | 7.97 / 9.6 deg | 1.278 FAIL | +24.9, -24.4 mm FAIL | - |
| 1 | legacy | 9.32 / 10.4 deg | 1.254 FAIL | +25.8, +7.4 mm FAIL | - |
| 2 | legacy | 8.28 / 9.8 deg | 1.283 FAIL | +20.5, -12.6 mm FAIL | - |
| 0 | corrected `support` + layout CoM | 2.34 / 3.81 deg | 0.971 | +24.5, **-98.3** mm, yaw 19 deg FAIL | **no** |
| 1 | corrected | 3.23 / 4.75 deg | 0.951 | **tray fell off the stand to the floor** | **no** |
| 2 | corrected | 5.80 / 8.66 deg | 1.151 FAIL | +31.6, -9.2 mm FAIL | **no** |

Group summary:
- Legacy: spill 0/3, place 0/3, median of median tilt 8.3 deg.
- Corrected: per-seed pass 0/3, spill 2/3, place 0/3, median of median tilt 3.2 deg. That meets the 4 deg tilt target as a group,
  but seed 2 is 5.8 deg.

Paired change (corrected minus legacy, seeds 0/1/2):
- median tilt -5.6 / -6.1 / -2.5 deg;
- spill -0.31 / -0.30 / -0.13;
- right wrist height in the tray frame +43 / +39 / +42 mm (the right hand stays under the floor, -12..-17 mm, instead of
  dropping to -51..-59 mm);
- carried tray height -30 / -30 / -32 mm.

What the telemetry shows ([evaluation.json](assets/g1_tray/payload_ab_dev23/evaluation.json),
[summary.json](assets/g1_tray/payload_ab_dev23/summary.json)):
- **Load split is physical, not commanded.** Measured hand-to-tray vertical force is about 13-14 N left and 8-9 N right in both
  groups (about 61/39). The model only changes how the arms resist it.
- **Roll fix confirmed in this batch.** The right wrist roll tracking error goes from +120..+123 mrad (legacy) to -17..+3 mrad.
- **New side effect: the tray rides lower.** Carry height drops to 3-6 mm above the stand-top height (legacy 34-37 mm), with
  short dips below it. Wrist pitch tracking error changes sign: +35..+44 mrad legacy, -16..-61 mrad corrected. The moment split
  (palm support assumed 60 mm along the fingers) under-supplies wrist pitch. Not fixed.
- **Placement failures happened after release, not at lowering.** At the end of release the corrected trays of seeds 0 and 1 sat
  about +15 mm, -1..-5 mm from the destination centre. In the retreat the left hand was still 9-13 mm under the floor (the
  lowered "pre" waypoint was unreachable; IK error 21-30 mm). It dragged the tray sideways with up to 14 N: seed 0 moved 94 mm
  and yawed 19 deg; seed 1 left the stand and fell. The harness steps back without checking that the hands are clear; that is
  a harness defect, now visible.
- **Place accounting change (both groups) worked partly.** Legacy final errors are 20-26 mm (dev22: 57.7 mm); stop errors are
  3-23 mm with a predicted 29-34 mm settle shift.

Telemetry captured:
- trace.json (11.2 MB, Spark only, sha256 30c9f375…): per tick for all six robots under unique keys, with wrists in the tray
  frame, wrist tracking errors and hand contact forces.
- One HAL v1 episode (294 steps, corrected seed 0, `validate_episode` ok, step jitter up to 3 s wall).
- 294 video frames.

Not done or not claimed:
- One seed per cell.
- Privileged CoM and targets.
- No perception in this batch.
- Spill is a quasi-static proxy, not fluid.
- No hardware.
- The fixes for the two new defects (tray height / wrist pitch, retreat clearance) are not implemented or run.


## dev24: corrected model with clearance trim and release check, one planned batch (2026-11-12, evaluation-only)

**Result: 0 of 3 seeds pass.** The carry now passes on all three seeds and no tray was dragged, but no robot could withdraw
its hands, so the place task never completes.

**Fixes tested (commit `aa31d64`, local; the code commit of this section).**

*(a) Carry height.* The dev23 episode shows that with the `support` split the arm joints already track their targets:
wrist position within 1.5 mm, finger axis within 2-3 deg, PD residual torques under 1 N m. The legacy arm rode 33 mm higher
only because its wrists over-rotated 5-11 deg under the excess feed-forward moment. Adding wrist-pitch moment to the support
split would reproduce that error, so the split is unchanged and the roll fix is kept. Instead:
- `tray.lift_trim` raises the carried tray once, after the hold, to a measured clearance above the pick surface.
- In this harness the clearance is measured from the privileged sim tray height (`--carry-clearance 0.035`). On the robot it
  would be the head-camera tray z, which is accurate even in the truncated grasp view.
- The trim never lowers the tray and is capped at +30 mm.

*(b) Release.* With `--release-check` the place sequence now runs:
- release the thumbs, then unload the grasp preload (hands 5 mm under the floor);
- try reachable retreat poses (`tray.RETREAT_CANDIDATES`, IK error under 5 mm) until `tray.hands_clear` passes. That needs at
  most 0.5 N contact per hand (PhysX contact view here; hand force sensing on the robot) and every hand point below or
  outboard of the tray;
- only then step back, and stop at once on more than 1 N contact or more than 5 mm tray motion;
- with no clearing pose the outcome is `retreat_blocked`: the robot never steps back while touching the tray.

Regression tests are in `tests/test_tray_payload.py`.

**Run.** `G1_TRAY_MEM_GB=20 crossbot/robots/g1/run_tray_sim.sh --tray flat --scenario place --speed 0.15 --place-d 0.5 --seeds 3
--variants after --payload-split support --payload-com layout --carry-clearance 0.035 --release-check --cups-visual mesh --video
--episode --max-sim 70`.
- Corrected model only, seeds 0-2, the same cups as dev22/dev23 (not D00864 or fill states).
- Visible Spark window, 20 GiB scope, no swap; slot claimed and released after exit. One batch, not repeated.
- Evaluation only: privileged grasp, approach, carry target, destination, drop height, payload CoM and trim clearance.

![dev24 actual visible frames](assets/g1_tray/corrected_place_dev24/inspection.jpg)

Real frames from the run video, three robots, far camera (not generated):
- holding after the lift at the grey pick stands;
- carrying toward the teal destination stands;
- trays lowered onto them and thumbs released;
- at the end every robot is still standing at its stand with its hands at the tray, because the release check blocked the step-back.

![dev24 recorded traces](assets/g1_tray/corrected_place_dev24/traces.png)

Plotted from the recorded `trace.json`: tray tilt, tray bottom above the stand-top height (dashed: 35 mm target), and hand
contact force magnitude.

| seed | carry tilt median / max | spill proxy | carry clearance median (min) | final place dx, dy | after release | per-seed pass |
|---|---|---|---|---|---|---|
| 0 | 2.27 / 4.27 deg | 0.959 | 26.5 mm (9.5 before the trim) | +8.5, +7.2 mm | **retreat_blocked**: pre pose leaves left palm and right palm under the tray; the outboard pose pushes the tray (right 3.8 N, tray lifted 1.9 mm, 1.2 deg) | **no** |
| 1 | 2.90 / 4.58 deg | 0.883 | 26.4 mm | +14.5, -1.0 mm | **retreat_blocked**: no retreat pose reachable; hands still touch (2.5 / 1.3 N) | **no** |
| 2 | 3.75 / 5.76 deg | 0.912 | 24.9 mm | **+24.5**, -6.9 mm | **retreat_blocked**: pre pose leaves left palm and right fingertips under the tray; 0 N contact | **no** |

The three numeric criteria (spill below 1, |dx| and |dy| within 20 mm, no post-release drag) hold on seeds 0 and 1, not 2.
The task fails on every seed because the hands never clear.

Compared with the corrected dev23 group:
- the spill proxy is below 1 on all three seeds (dev23: two of three);
- no tray was dragged or dropped (dev23: one dragged 94 mm, one fell);
- placement error is 8-25 mm.

The trim reached +20-25 mm, but the carry clearance settled at 25-27 mm, not 35 mm. The tray rose to 46 mm and then sank;
part of the trim is lost to compliance under walking load. Legacy carried at 34-37 mm.

What is now visible:
- The arm cannot get its hands out from under a tray placed at this height and distance. Every lower or outboard retreat pose
  is out of IK reach (error over 5 mm), or leaves palm and finger points 14-27 mm under the floor.
- The release check prevented the dev23-type drag and drop, as intended.

The next fix is geometric:
- place the tray farther forward or higher relative to the torso, so the "pre" pose is reachable;
- or lower the pelvis with the GR00T height command (0.50-0.80 m) before releasing;
- or slide the hands outboard along the tray ends before descending.

None of these is run.

Not claimed or still open:
- one seed per cell;
- privileged CoM, trim clearance and targets;
- carry clearance below its target;
- no perception in this batch;
- spill is a quasi-static proxy;
- no hardware;
- place completion is 0/3.


## Release reachability after dev24 (2026-11-12, local analysis; no new simulation)

**Question.** Can the robot take its hands out from under the placed tray at the existing stand, without moving the stand
or the destination? dev24 placed the tray, then blocked the retreat on all three seeds.

**Method.**
- [`release_plan.py`](../crossbot/robots/g1/release_plan.py) checks a whole withdrawal motion, not just its end pose.
  - Hand and forearm collision points come from the Revo2 / G1 collision meshes
    ([`data/hand_collision_points.npz`](../crossbot/robots/g1/data/README.md), derived, BSD-3), placed by URDF
    forward kinematics of the arm and hand joints.
  - The tray (floor and walls) and the stand (top slab, pillar, floor) are boxes.
  - Every 2 mm step is checked:
    - arm IK at most 2 mm / 2° error, joint jump at most 0.05 rad per step;
    - clearance of every point at least 3 mm, except while separating from the initial contact: there the clearance
      must grow every step, so sliding along the floor in contact (dragging) is refused;
    - at the end, every hand point is 30 mm below the floor or 20 mm outside the tray footprint, and a 0.30 m straight
      base retreat keeps 3 mm from the tray and the stand along the whole sweep.
- **Input state:** the recorded dev24 seed-0 episode at the end of the preload unload (step 229).
  - Torso pose from the pelvis pose, IMU orientation and waist joints; arm and hand joints as measured. Tray rotation
    from its recorded up-vector plus the wrist baseline; tray position is privileged sim state.
  - The reconstruction reproduces the recorded wrist-in-tray positions within 0.3 mm.
  - At grasp and at release the mesh points touch the tray floor (−0.1 to −0.6 mm), consistent with the physical
    contact; after the dev24 "unload" the hands were still in contact.
- **Seeds 1 and 2:** they have no episode, so the seed-0 joints are used with the tray shifted to their recorded
  wrist-in-tray positions. These results are labelled approximate.

![release reachability](assets/g1_tray/release_reachability/release_reach.png)

The figure shows the recorded seed-0 state in two views, across the tray (y–z) and forward (x–z):
- tray floor and walls in brown, stand slab in teal (|y| < 0.10);
- red: the hands after the dev24 unload, touching the floor underside at |y| 0.13–0.30;
- orange: the arm-only straight-down move, stopped at 29 mm by the right-arm IK;
- blue: after a 65 mm pelvis squat with the arms still. The hands sit 65–115 mm under the floor, 30 mm outboard of the
  slab edge; only forearm points outside the footprint rise above the −30 mm line.

**Results** ([strategy_sweep_s0.json](assets/g1_tray/release_reachability/strategy_sweep_s0.json),
[per_seed_squat.json](assets/g1_tray/release_reachability/per_seed_squat.json)):

| withdrawal (seed 0, recorded state) | result |
|---|---|
| arm only, straight down 60 mm | refused at 28 mm: right-arm IK joint jump (near a wrist singularity: smallest Jacobian singular value 0.015–0.06) |
| arm only, back / outboard / reverse finger axis | refused at the first step: the hands start in contact, so this is sliding along the floor (drag) |
| arm 12 mm down, then back 250 mm / outboard / finger axis | refused: right-arm joint jump at 244 mm / 34 mm / 136 mm (back: right wrist yaw at its limit, margin 0.00 rad) |
| **pelvis squat, arms held, 35-80 mm** | **feasible from 35 mm**; 20-30 mm refused (hands still above −30 mm under the footprint); base retreat sweep clear |
| squat 10-20 mm, then arm back 250 mm | feasible (220 mm leaves fingertips 1 mm short of the footprint margin) |
| squat 50 mm with ±15 mm forward drift and ±3° torso pitch | feasible on seed 0 |

Per seed:
- **Minimum squat:** 35 mm (seed 0), 60 mm (seed 1, approximate; limited by four right-hand points 18-20 mm outside the
  tray corner, inside the conservative 20 mm margin), 30 mm (seed 2, approximate).
- **75 mm squat:** feasible on all three seeds. On the worst seed (1) it tolerates up to 10 mm forward torso drift and ±3°
  pitch during the squat; 85 mm tolerates 20 mm.
- **Load transfer:** with the hands gone, the tray's centre of mass (layout payload, privileged) is 48.5 / 54.5 / 64.5 mm
  inside the stand slab, limited by x. It cannot tip.
- **Static balance at the release posture:** the CoM is 72 mm inside the support polygon (measured joints, URDF masses
  including the hands, 4 contact spheres per foot; no tray load). The squat posture itself is chosen by GR00T and is not
  predicted here.

**What needs which input:**

| input | here | deployable source |
|---|---|---|
| arm and hand joints | measured (encoders) | same |
| pelvis height, torso pitch, pelvis drift | sim root state (stand-in) | robot state estimate (IMU + leg kinematics) |
| hand-tray contact force | PhysX contact view (privileged) | Revo2 force/current sensing (not validated) |
| tray pose in the torso frame | privileged sim pose | head-camera tray estimate; occlusion by the hands at release not validated |
| stand geometry, tray-vs-destination offset, payload CoM | privileged layout | perception of the stand and cups, or a surveyed map |
| GR00T height response (straight vertical drop) | **assumption** | must be measured (dev25) |

**Proposed release trajectory (one).** Implemented behind `--release-squat`, compiled and unit-tested, **not run**.
1. Lower onto the stand, release the thumbs and unload the preload, all as in dev24.
2. Hold the arm joint targets and command the GR00T pelvis height from 0.74 to **0.665 m (75 mm)** at 0.05 m/s. The hands
   drop straight away from the floor; no arm IK is needed.
3. Abort to a held posture at the current height on any of:
   - hand contact above 0.5 N after 10 mm of descent;
   - pelvis drift over 10 mm;
   - torso pitch change over 3°;
   - tray motion over 2 mm.
4. After 1 s of settling, decide on the measured state: `release_plan.release_clear` (hands out, plus the 0.30 m base
   sweep) AND the unchanged `tray.hands_clear` contact check.
5. Step back 0.30 m at the lowered height with the existing retreat guards (stop on more than 1 N or 5 mm tray motion),
   then rise to 0.74 m.
6. On any failure, hold at the current height and never stand up with the hands under the tray.

**Bounded next experiment (dev25; needs the slot and approval).**
- **Run:** dev24's command plus `--release-squat 0.075` (and `--max-sim 80`). Corrected model, seeds 0-2, dev22 cups.
  One batch, no reruns.
- **Pre-registered acceptance per seed:**
  - R1: pelvis within 10 mm of 0.665 m at squat end + 1 s, drift at most 10 mm, pitch change at most 3°, no fall or step.
  - R2: hand contact at most 0.5 N per hand from 10 mm of descent on; tray moves at most 2 mm during the squat.
  - R3: `release_clear` and `hands_clear` pass on the measured state.
  - R4: 0.30 m retreat without a stop; tray moves at most 2 mm from release to the end.
  - R5: final |dx| and |dy| at most 20 mm, tilt at most 2°, 4/4 cups upright.
  - R6: carry spill below 1.
- **Reported separately:** release success (R1-R4) and full-task success (R1-R6).
- **Seed 2:** its 24.5 mm placement miss (dev24) is a **separate unresolved criterion**. This experiment does not change
  placement, so seed 2 may pass the release and still fail the task.

**Tests:** `tests/test_release_plan.py` (12 cases).
- The synthetic grasp state shows a feasible 65 mm squat that ends clear.
- Explicit refusals:
  - squat too shallow;
  - height outside the GR00T range, and dh ≥ 0;
  - a stand reaching under the hands;
  - sliding in contact;
  - start penetration;
  - unreachable arm motion;
  - missing measurements, unknown strategy, missing distance;
  - tray CoM outside the slab.

**Limits.**
- Collision geometry is point-sampled (2.5 mm); contact is a 3 mm clearance rule, not physics.
- The tray-vs-stand yaw difference is neglected.
- Seeds 1-2 are approximate states.
- The squat assumes the torso moves straight down; drift tolerance is computed, not measured.
- GR00T balance during the squat is unverified until dev25.
- The stand is unchanged.


## dev25: squat release, one planned batch (2026-11-12, evaluation-only)

**Result: release 0/3 (R1-R4), full task 0/3 (R1-R6).** On every seed the squat stopped at a commanded depth of 10-11 mm
because a hand was still touching the tray. Nothing was dragged and the robot never rose. The release-only and full-task
outcomes are reported separately below.

**Run.** Commit `1f7465d` (local).
`G1_TRAY_MEM_GB=20 crossbot/robots/g1/run_tray_sim.sh --tray flat --scenario place --speed 0.15 --place-d 0.5 --seeds 3
--variants after --payload-split support --payload-com layout --carry-clearance 0.035 --release-check --release-squat 0.075
--cups-visual mesh --video --episode --max-sim 80`.
- Visible Spark window, 20 GiB scope, no swap, MemAvailable 31.1 GiB at launch. Slot claimed and released after exit.
  Other services untouched. One batch, not repeated.
- Same cups as dev22-dev24 and an unchanged stand.
- Evaluation only:
  - privileged grasp, targets, destination, drop height, payload CoM, trim clearance, and the tray pose used by `release_clear`;
  - contact forces from the PhysX contact view;
  - pelvis and torso from the sim root state;
  - collision points sampled at 2.5 mm.

![dev25 actual visible frames](assets/g1_tray/squat_release_dev25/inspection.jpg)

Real frames from the run video, three robots at the teal destination stands:
- carry;
- trays lowered and thumbs released;
- squat started;
- at the end every robot is still holding its lowered height with the hands at the tray. Trays rest on the stands with the
  cups upright; no robot stepped back.

![dev25 recorded traces](assets/g1_tray/squat_release_dev25/traces.png)

From the recorded `trace.json`:
- **Pelvis height** (solid: actual; dashed: GR00T command). The command ramps down 10-11 mm in about 0.2 s and is held.
  The actual pelvis lags, then levels off at 739-741 mm, about 10 mm above the held command.
- **Hand contact force.** It falls from about 4 N (left) and 2-3.5 N (right) to about 2 N / 1 N on seed 0 and 1.7 /
  0.4 N on seed 1. On seed 2 it reaches 0.6-0.7 N left and 0 N right. Above the 0.5 N line on every seed except seed 2's right hand.
- **Tray height** stays at 0 mm on the stand throughout.

| seed | R1 squat | R2 separation | R3 measured clearance | R4 retreat | R5 place | R6 spill | release R1-R4 | full R1-R6 |
|---|---|---|---|---|---|---|---|---|
| 0 | FAIL: stopped at 10 mm commanded, 2.6 mm actual (6.1 mm after hold); drift 0.1 mm, pitch 0.13° | FAIL: 2.08 N; tray 0 mm | not reached | not reached | pass: +8.5, +7.2 mm, tilt 0°, 4/4 | 0.959 | **no** | **no** |
| 1 | FAIL: 11 mm commanded, 3.1 mm actual (7.3 mm); drift 0.2 mm | FAIL: 1.92 N; tray 0 mm | not reached | not reached | pass: +14.5, -1.0 mm | 0.883 | **no** | **no** |
| 2 | FAIL: 11 mm commanded, 3.2 mm actual (7.4 mm); drift 0.5 mm | FAIL: 0.92 N; tray 0 mm | not reached | not reached | **FAIL: +24.4 mm** (separate unresolved criterion; dev24 24.5 mm) | 0.912 | **no** | **no** |

R5 is reported with the hands still under the tray.

**Findings.**
1. **GR00T height response.** At a 0.05 m/s ramp the pelvis lagged the command (2.6-3.2 mm of actual descent when the
   squat stopped) and then levelled off about 10 mm above the held command: 0.729-0.730 m commanded, 0.739-0.741 m actual
   after 2 s. The release analysis assumed the pelvis follows the command. Here a 10 mm command produced 6-7 mm. How it
   tracks a deeper command is unmeasured.
2. **The hands were still pressing up after the unload.** At the start of the squat the contact force was 1.7-2.5 N left
   and 0.5-1.7 N right. On the seed-0 episode the mesh model gives 0.1 to −0.5 mm clearance. The 6-7 mm of actual pelvis
   descent lowered the torso only about 3.3 mm relative to the tray (seed 0). The force fell but did not reach 0.5 N.
3. **Guard defect, fail-safe direction.** The "contact after 10 mm" rule measured descent from the **commanded** depth,
   not the measured pelvis descent that the acceptance criteria name. So it stopped while the pelvis had actually moved
   only about 3 mm. It stopped early, never late. Not changed after the run.
4. **Safe response confirmed (all seeds).** After the stop:
   - the pelvis never rose (+0.0 mm) and the controller kept balancing at the held height for 2.0-2.4 s until the batch ended;
   - the tray moved 0.0 mm and the pelvis stayed upright (up-vector at least 0.9999), with no fall;
   - contact force did not increase (maximum after the stop at or below the value at the stop);
   - no step-back was attempted while in contact.

**Next options, not run:**
- measure the GR00T height step response, including steady-state error;
- fix the guard to use measured pelvis descent;
- make the unload actually separate the hands (contact force ≤ 0.5 N) before any squat or retreat, for example by
  commanding the arms lower by the measured residual deflection under the same release check;
- seed 2 placement is still open.

**Evidence:**
- [evaluation.json](assets/g1_tray/squat_release_dev25/evaluation.json): per-seed R1-R6, squat logs, post-stop safety.
- [summary.json](assets/g1_tray/squat_release_dev25/summary.json) and the episode manifest. The seed-0 episode has
  253 steps; `validate_episode` passes.
- `runs/g1_tray/squat_release_dev25/` on the Spark: `trace.json` sha256 `8a8ecade…` (per tick for all three robots
  under unique keys: body and hand joints, commanded height, pelvis, tray, wrists in the tray frame, per-hand contact
  forces), `video.mp4` sha256 `76eb79e6…`, log sha256 `12bc971d…`.


## After dev25: measured-state squat supervision, unload separation, GR00T height response (2026-11-12)

No new release mission ran; dev26 has not started. The single simulation here is an isolated standing diagnostic with no
tray, cups, manipulation or walking. Code: `a12b0c3` (local).

### 1. Squat supervision on measured height (`tray.SquatMonitor`)
dev25's guard measured descent from the commanded ramp. `SquatMonitor` uses only the **measured** pelvis height.
- **Command limit:** the command may lead the measured descent by at most 10 mm, never beyond the target, and does not
  advance without a measurement.
- **Abort and hold the height** on any of:
  - a missing, non-finite or stale pelvis or contact measurement (older than 0.1 s);
  - pelvis drift over 10 mm, torso pitch change over 3°, or tray motion over 2 mm (limits unchanged);
  - the pelvis rising more than 3 mm;
  - hand contact above 0.5 N. In strict mode this applies at any time, because the squat starts only after a measured
    separation. In the legacy dev25 mode it applies from 10 mm of **measured** descent;
  - no measured progress for 1.5 s while the command leads the body, so the command cannot change without the body moving.
- `squat_guard` is kept only for the recorded dev25 semantics and is deprecated.
- **Regression tests** (`tests/test_squat_monitor.py`):
  - a lagging response is tracked to the target;
  - a dev25-like plateau 10 mm above the command aborts on stall, with the command within the lead;
  - a body that does not move while the command changes aborts after 1.5 s at 10 mm commanded;
  - the contact threshold uses measured descent: 15 mm commanded with 3 mm measured continues, 10.5 mm measured aborts;
  - strict re-contact aborts;
  - seven missing or stale cases abort;
  - drift, pitch, tray motion and rise limits;
  - no monitor without a measured baseline.
- The force and clearance success thresholds are unchanged.

### 2. Why the dev25 unload never separated, and the phase order that is not circular
Diagnosis of the seed-0 episode (arm encoders, commanded targets, URDF gravity):
- The feed-forward equals the arm gravity torque exactly.
- After the "unload" the measured wrist sat **2-6 mm below its target**: left −22.1 vs −19.0 mm, right −27.1 vs −25.3 mm
  in the tray frame. The PD therefore pushed up into the tray floor, the 1.7-2.5 N measured by the contact view.
- **Cause:** the unload target was computed from the planned placement pose, not from where the hands actually were
  relative to the tray.
- The 6-7 mm of measured pelvis descent in dev25 moved the torso only about 3.3 mm relative to the tray. It reduced the
  push but could not remove it.

Requiring zero contact before the squat is circular only if the squat is the separating motion. It does not have to be.
Separation is an **arm** motion of a few millimetres, which `release_plan` shows is collision-free and reachable from
the recorded state (straight down up to 28 mm before a right-wrist singularity). The squat only adds clearance after
the measured separation. The safe, measurable sequence:

1. **Lower and release the thumbs** (as before). The tray rests on the stand; hand contact is whatever the arms still push.
2. **Support transfer by contact servo** (`tray.UnloadServo`, `tray_sim --release-unload servo`).
   - Lower both wrists along the measured tray −z at 10 mm/s while the measured contact on either hand is above 0.5 N.
   - The transfer is complete when both hands stay at or below 0.5 N for 0.2 s and the tray has not moved. The hands
     then go 3 mm lower.
   - Abort and hold (no squat, no retreat) on: more than 15 mm of travel, contact rising more than 1 N above its start
     (pushing instead of leaving), tray motion over 2 mm, or missing or stale contact.
   - Expected travel from the dev25 numbers: 3-8 mm.
3. **Squat for clearance** (`SquatMonitor`, strict), only after step 2 reports separation. Any re-contact aborts.
4. **Measured release decision:** `release_plan.release_clear` AND `tray.hands_clear`, then step back at the lowered
   height and rise afterwards.

The servo is wired into the harness and unit-tested. It is **not yet run in physics**.

### 3. GR00T standing height response (one diagnostic)
**Run.** `crossbot/robots/g1/height_response_sim.py --lower gr00t --video`, visible Spark window, systemd scope with
20 GiB and no swap. MemAvailable was 42 GiB; slot claimed and released after exit. One run, 30 s of sim, no instability stop.
- Setup: G1 on flat ground, arms held at the recorded dev25 seed-0 release posture, no tray.
- Height command schedule: default (0.74 m), steps to 0.73 / 0.71 / 0.74 m, a 0.05 m/s ramp to 0.665 m with a hold,
  then a ramp back to 0.74 m.
- Measurements are sim root and link state, a stand-in for the robot's state estimate.

![height response](assets/g1_tray/height_response_diag1/height_response.png)

From the recorded `trace.json` (sha256 `d40c1126…`):
- The pelvis sits 6.7 mm above the 0.74 m default command.
- The 10 mm step to 0.73 m produces only 6.3 mm of descent (10.4 mm steady error). This is the zone where dev25 stopped.
- 0.71 m is tracked within 0.4 mm. The pelvis follows the 0.665 m ramp with about 0.2 s lag, then settles 12 mm
  **below** the command (0.653 m).
- The torso moves 1:1 with the pelvis.
- Torso pitch change stays within ±0.6° after the start-up settle.
- Pelvis drift peaks at 7.7 mm on the ramps.
- No foot lift or foot slip.

| segment | command → measured end | steady error | half-change delay | settle (±2 mm) | max drift |
|---|---|---|---|---|---|
| default | 0.740 → 0.7467 | +6.7 mm | | 1.3 s from spawn | 1.3 mm |
| step to 0.73 | 0.730 → 0.7404 | +10.4 mm (6.3 of 10 mm achieved) | | 0.16 s | 1.7 mm |
| step to 0.71 | 0.710 → 0.7096 | −0.4 mm | 0.28 s | 0.60 s | 6.7 mm |
| step to 0.74 | 0.740 → 0.7467 | +6.7 mm | 0.12 s | 0.34 s | 5.3 mm |
| ramp to 0.665 + hold | 0.665 → 0.6529 | −12.1 mm (below) | 0.19 s | 0.30 s after the ramp | 5.7 mm |
| ramp to 0.74 + hold | 0.740 → 0.7467 | +6.7 mm | 0.29 s | 0.12 s | 7.6 mm |

![height diagnostic frames](assets/g1_tray/height_response_diag1/inspection.jpg)

Real frames from the run, side view of the standing G1 with its arms forward in the release posture, at commands of
0.74 m, 0.71 m, 0.74 m and 0.665 m. At 0.665 m the knees are visibly more bent.

**What this means for the controller.**
- The response is a lagging, **non-linear** map with a dead zone just below the default height. Small (≤ 10 mm)
  commands are unreliable; 30-75 mm commands are tracked to within −12 to +1 mm with 0.1-0.3 s lag.
- `SquatMonitor` (10 mm lead, 1.5 s stall) was replayed offline against this measured map plus a 0.25 s first-order lag.
  It reaches a 75 mm measured descent in about 1.5 s. That is a model check, not a sim result.
- A 75 mm target is within the supported range (0.50-0.80 m) and within the measured drift and pitch margins.
- The diagnostic had no hands under a tray. Contact can change the response, as dev25 showed. So the next test must
  still measure the response with the tray rather than assume it.

### 4. Proposed single future acceptance test (dev26; NOT started, needs approval)
- **Run:** dev24/dev25 command with `--release-unload servo --release-squat 0.075`. Corrected model, seeds 0-2, dev22
  cups, unchanged stand. One batch, no reruns.
- **Per seed:**
  - R0 unload: separated (both hands ≤ 0.5 N for 0.2 s) within 15 mm of travel, tray moves ≤ 2 mm, IK error ≤ 2 mm.
  - R1 squat on measured state: descent ≥ 73 mm within 4 s; command never more than 10 mm ahead of the measurement;
    drift ≤ 10 mm, pitch change ≤ 3°, foot lift and slip ≤ 5 mm, no rise.
  - R2 no re-contact above 0.5 N during the squat; tray moves ≤ 2 mm.
  - R3 `release_clear` and `hands_clear` pass on the measured state.
  - R4 0.30 m retreat without a stop; tray moves ≤ 2 mm from release to the end; rise to 0.74 m afterwards.
  - R5 final |dx| and |dy| ≤ 20 mm, tilt ≤ 2°, 4/4 cups upright.
  - R6 carry spill < 1.
- **Reporting:** release (R0-R4) and full task (R0-R6) separately. Every abort path must end holding the height,
  checked in the trace.
- **Seed 2:** its placement miss (24.5 / 24.4 mm) stays a separate criterion that this test does not address.


## dev26: servo unload + measured squat, one acceptance batch (2026-11-12, evaluation-only)

**Result: release 0/3 (R0-R4), full task 0/3 (R0-R6).** On every seed the contact-servoed unload hit its 15 mm travel
limit without separating, so the squat never started. Per the instruction, simulation is stopped here; no dev27.

**Run.** Commit `368963e` (local).
`G1_TRAY_MEM_GB=20 crossbot/robots/g1/run_tray_sim.sh --tray flat --scenario place --speed 0.15 --place-d 0.5 --seeds 3
--variants after --payload-split support --payload-com layout --carry-clearance 0.035 --release-check
--release-unload servo --release-squat 0.075 --cups-visual mesh --video --episode --max-sim 80`.
- The Spark session (`s_c39cc520`) was verified live before launch.
- Visible window, 20 GiB scope, no swap, MemAvailable 39.5 GiB at launch. Slot claimed and released after exit; other
  services and jobs untouched. One batch.
- **Pre-run fix (disclosed).** Review before the run found that the servo started from the pressing grasp (10 mm
  preload) and that a branch-order bug kept the servo stage from running. In `368963e` a 1 s ramp first removes the
  commanded preload (tray motion is checked), then the servo starts from the nominal grasp. Nothing had run with the
  earlier wiring.
- Same cups as dev22-dev25 and an unchanged stand.
- Evaluation only:
  - privileged grasp, targets, destination, payload CoM, trim clearance, and the tray pose (used for the servo direction
    and the clearance check);
  - contact forces from the PhysX contact view;
  - mesh clearance from 2.5 mm-sampled collision points.

| seed | R0 unload | R1-R4 | R5 place | R6 spill | release | full |
|---|---|---|---|---|---|---|
| 0 | FAIL: 2.81 → 1.69 N at 15 mm | not reached | pass (+8.5, +7.2 mm, 4/4) | 0.959 | no | no |
| 1 | FAIL: 2.94 → 1.51 N | not reached | pass (+14.5, −1.0 mm) | 0.883 | no | no |
| 2 | FAIL: 2.18 → 0.46 N at 15 mm, then 0.56 N | not reached | **FAIL +24.4 mm** (separate criterion) | 0.912 | no | no |

**Safe stop confirmed (all seeds).**
- The robot held its arms at the default height, no squat; the pelvis stayed within 746.0-746.9 mm for 2.0-2.4 s.
- The tray moved 0.0 mm and the robot stayed upright with no fall.
- No step-back was attempted.
- Contact during the hold stayed ≤ 2.0 N (seed 0 rose from 1.69 to 1.98 N, then 1.5 N).

![dev26 unload](assets/g1_tray/servo_squat_dev26/unload.png)

**Left panel (seed 0), heights below the tray-floor top in the tray frame.** Over 2.4 s of unload:
- the wrist drops from −14 to −29 mm (left) and from −19 to −34 mm (right);
- the palm base drops about 7 mm;
- the index and middle fingertips stay flat at −14 to −16 mm.

**Right panel.** Measured contact falls almost linearly, about 0.08 N per mm of commanded travel. Seeds 0 and 1 end
near 1.5-1.7 N at the 15 mm limit; seed 2 dips to 0.46 N and then rises to 0.56 N.

![dev26 frames](assets/g1_tray/servo_squat_dev26/inspection.jpg)

Real frames from the run video, three robots at the teal stands during carry, after lowering, during the unload, and at
the end. The trays rest on the stands with the cups upright, the hands are still under the trays, and no robot squatted
or stepped back.

### Root cause
The extended fingers carry the tray floor at their tips, about 156 mm inboard of the wrist. Lowering the wrist along the
tray −z axis **pivots the hand about the fingertip contact** instead of translating it:
- **Measured hand pitch:** −4.0° (left) and −4.1° (right) relative to the start, against −1.5° in the commanded target.
- **Fingertips:** the distal links moved only 1.2-1.5 mm while the wrist moved 14.6 mm; the mesh model shows 0.2 /
  −0.2 mm clearance throughout.
- **Finger joints** stayed at 0, so the fingers did not flex.

Three contributors:
1. The IK target's orientation drifted 1.5°. The servo checked only position error, never orientation.
2. The wrist complied by about 2.5° under the fingertip load.
3. The wrist sagged 2-6 mm below its target.

The dev25 diagnosis (targets above the measured hands) was correct, but incomplete: a pure −z wrist command cannot
separate a hand whose highest points are fingertips 156 mm away on a compliant wrist.

### Options (none run; each needs a decision)
1. **Fingertip-first, orientation-locked unload (preferred).**
   - Command a small fingertip-down pitch about the palm while lowering, so the fingertip points descend at least as
     fast as the wrist.
   - Use full-pose IK with an orientation check (≤ 0.5°), and keep the 15 mm and 0.5 N criteria.
   - Validate offline first on the recorded dev26 states with `release_plan` (reachability, joint limits, the near-singular
     right wrist), plus a compliance model fitted from dev26 (about 2.5° at 2-3 N at 156 mm).
2. **Squat with contact allowed, decreasing-force rule.** The squat moves the whole arm, and the wrist springs back as
   the load falls, which drives the fingertips down. This would change the pre-registered order: contact would be allowed
   during the first ~15 mm of **measured** descent, with an abort on any rise in force or tray motion. It needs
   re-approval of R0/R2 and is not circular only if the force must fall monotonically.
3. **Stiffer wrist or load feed-forward during release.** Raise the wrist-pitch gain or add a feed-forward from the
   measured fingertip load. This touches controller gains, so its deployment relevance is weaker.
4. **Change the grasp geometry.** Support on the palms with the fingers shorter or off the floor, so the release is
   wrist-dominated. This affects the pick and carry phases too.

Seed 2's placement miss (24.4 mm) is still a separate, unaddressed criterion.

**Evidence:**
- [evaluation.json](assets/g1_tray/servo_squat_dev26/evaluation.json): per-seed R0-R6, unload logs, post-stop safety, root cause.
- [summary.json](assets/g1_tray/servo_squat_dev26/summary.json) and the episode manifest. The seed-0 episode has
  266 steps; `validate_episode` passes.
- `runs/g1_tray/servo_squat_dev26/` on the Spark: `trace.json` sha256 `7c7fe20c…` (per-tick body and hand joints,
  contacts and poses for all three robots under unique keys), `video.mp4` sha256 `0476334e…`, log sha256 `20fcd45c…`.


## Option 1 offline: fingertip-first, orientation-locked unload (2026-11-12, NO simulation)

Offline analysis of the recorded dev26 states only; Isaac was not run. R0/R2, the grasp and all thresholds are unchanged.
Tools are `tools/g1_unload_offline_*.py` (library `tools/g1_unload_offline_lib.py`); the evidence is in
`docs/assets/g1_tray/unload_offline_option1/`.

**Erratum to the dev26 root cause.** dev26 listed "IK orientation drift 1.5° (position-only check)" as a contributor.
That is wrong. From the servo start, the commanded wrist orientation was held in the torso frame; reproducing the path
gives an IK rotation error of about 0°. The 1.5° was measured from the start of the 1 s preload-removal ramp. Measured
from the servo start, the commanded pose turned −0.7° in the **tray** frame, because the torso pitched relative to the
tray while the arms lowered. The remaining root cause (the hand pivoting about the fingertip contact under the wrist
compliance) stands.

### Inputs and model
**State reconstruction.**
- Each recorded tick is reconstructed from three sources: the measured arm joints, the recorded wrist positions in the
  tray frame (privileged tray pose), and the assumption that the tray normal is world-up with the pelvis level
  (`pelvis_up` ≥ 0.9999).
- Checked against the seed-0 episode, which has the full IMU orientation: within 0.9 mm and 0.31°. Seeds 1-2 use the
  same reconstruction.
- Commanded joints at the servo start:
  - wrist joints = measured minus the recorded tracking error (exact);
  - shoulder and elbow = measured plus the PD-compliance deflection (model).

**Compliance model.**
- Arm PD stiffness `ARM_KP` = [100, 100, 40, 40, 20, 20, 20] N·m/rad, scaled by s.
- A vertical contact force acts at the hand point touching the floor underside. Points are the 2.5 mm-sampled USD
  collision meshes.
- Contact is a quasi-static, one-sided point spring, calibrated at each seed's recorded servo-start force (2.2-3.0 N).
  Only relative point heights are used, so constant mesh offsets cancel.

**Fit.**
- Joint deflection (wrist joints, 3 seeds, 690 samples): s = 1.04, r = 0.88, rms 5.4 mrad. The per-joint fit is
  inconsistent (two joints have negative scale), so the model is approximate.
- Force along the dev26 commanded paths (reproduced with the same IK): best s = 1.6, rms 0.11 N over all seeds.
  Per-seed best s is about 1.8, 1.7 and 1.4.
- Bands used: plausible s = 1.4-1.8, stress s = 2.2, stiff s = 1.04.
- At s = 1.6 the effective fingertip compliance is about 10 mm/N. A 2.9 N preload therefore stores about 29 mm of
  interference, which is why a −z wrist motion alone cannot clear it within 15 mm.
- The model on the dev26 path reproduces "no separation within 15 mm" for seeds 0-1 (left hand).

### Path search (per seed and hand, 0.5 mm steps to 20 mm)
**Path family.**
- The commanded wrist pose (tray frame, from the servo-start commanded pose) descends d along the tray −z axis.
- At the same time it rotates fingertip-down by α(d) about the horizontal axis perpendicular to the measured finger
  direction (the axis is z × f, pivoting at the wrist).

**Checks along the path.**
- Full-pose IK (rotation weight 2.0): position ≤ 2 mm, **orientation ≤ 0.5°**.
- Joint jump ≤ 0.05 rad per step and joint-limit margin ≥ 0.02 rad.
- σ_min of the 6×7 Jacobian, reported for both wrists.
- Clearance ≥ 3 mm from the predicted **deflected** hand points to the tray walls, the stand and the ground.
- Floor gap non-decreasing after separation.
- Predicted contact at s = 1.04/1.4/1.6/1.8/2.2, plus an adverse 0.5° orientation error (fingertips up).

**Results of the search.**
- Constant rates about the finger axis:
  - 0.4°/mm gets seed-0 left to separation at 14.5 mm at s = 1.6, but 16 mm at s = 1.8;
  - ≥ 0.6°/mm brings seed-0 left within 3 mm of the +y tray wall at d = 2-3.5 mm.
- Rotating about the tray y axis is worse: the seed-1 left wrist becomes singular (σ_min → 0) beyond 16 mm.
- **Chosen profile: α = 0.4°/mm up to 6 mm, then 1.2°/mm** (α = 13.2° at 15 mm).

| seed / hand | separation travel (mm) at s = 1.6 / 1.8 / adverse 0.5° / 2.2 (stress) / 1.04 | checks to sep. + 3 mm |
|---|---|---|
| 0 left | **12.0 / 13.5 / 13.0 / 16.0 ✗ / 9.0** | IK ≤ 0.01 mm / 0.001°, jump ≤ 0.007 rad, σ_min ≥ 0.047, limit margin ≥ 0.49 rad, wall ≥ 3.8 mm (+y) |
| 0 right | 7.0 / 7.0 / 7.0 / 8.5 / 6.5 | σ_min ≥ 0.048, wall ≥ 9.6 mm |
| 1 left | 10.5 / 11.5 / 11.0 / 13.0 / 8.0 | jump ≤ 0.014 rad, **σ_min ≥ 0.021** (lowest), limit ≥ 0.43 rad, wall ≥ 7.5 mm; a joint jump appears only at 20 mm |
| 1 right | 5.0 / 5.5 / 6.0 / 6.5 / 4.5 | σ_min ≥ 0.057 |
| 2 left | 7.0 / 8.0 / 8.0 / 9.0 / 6.5 | σ_min ≥ 0.042 |
| 2 right | 3.0 / 3.0 / 4.0 / 3.0 / 3.0 | σ_min ≥ 0.048 |

On every row the predicted contact falls monotonically and the floor gap grows after separation.

![offline prediction](assets/g1_tray/unload_offline_option1/offline_unload.png)

Six panels (seeds 0-2 × left/right hand), each showing contact force against servo travel:
- **Black dots:** dev26 measured. They decline slowly and stay above 0.5 N at 15 mm for both hands of seeds 0-1.
- **Grey line:** the model replayed on the dev26 path, tracking those dots.
- **Blue line and band:** the fingertip-first prediction (s = 1.6, band s 1.4-1.8). It reaches 0.5 N at about 12 mm
  (seed-0 left), about 10.5 mm (seed-1 left) and about 7 mm (seed-2 left), and by 3-7 mm on the right hands.
- **Dotted blue (s = 2.2):** crosses 0.5 N after 15 mm only for seed-0 left (about 16 mm).
- **Red dashed:** the adverse 0.5° orientation error, about 1 mm later than the central line.

### Verdict
- **Prediction: separation within the unchanged 15 mm / 0.5 N on all three seeds and both hands**, with ≥ 1.5 mm
  margin for s ≤ 1.8 or a 0.5° orientation error.
- Seed-0 left is the binding case: s = 1.8 and the adverse 0.5° combined (additively) give about 14.5 mm.
- Under the s = 2.2 stress, seed-0 left needs 16 mm and **fails**.
- This is a model prediction, not evidence.

**Limits.**
- Single-point frictionless spring: the fingertips may slide along the floor underside as the hand turns, and friction
  is unmodelled.
- The distribution across fingertips is approximated by the deepest point.
- Finger joints are assumed rigid (measured 0 in dev26).
- Torso-tray relative motion is assumed static. dev26 showed −0.7° over the servo, so a test must express the target
  in the tray frame every tick.
- The wall clearance uses absolute 2.5 mm-sampled meshes (seed-0 left: 3.8 mm against an uncertainty of about 2.5 mm).
  A real touch would appear as tray motion or rising contact, and both are guarded.
- The start state of the test assumes a deterministic replay of dev26 up to the servo start.

### Proposed single simulation test (dev27; NOT started, needs approval)
- **Command:** identical to dev26, with a new `--release-unload servo_tilt` mode replacing `servo`. Same corrected model,
  seeds 0-2, dev22 cups, unchanged stand, one batch.
- **Mode behaviour:**
  - same preload-removal ramp and `UnloadServo` (unchanged 15 mm, 0.5 N for 0.2 s, +3 mm, abort/hold rules);
  - each servo step commands the wrist target in the **tray frame** (privileged tray pose, evaluation-only), re-expressed
    in torso each tick: descent d along tray −z plus fingertip-down rotation α(d) = 0.4°/mm to 6 mm then 1.2°/mm, about
    z × f with f measured at the servo start;
  - full-pose IK with rotation weight 2.0, and abort/hold if position error > 2 mm, rotation error > 0.5°, joint jump >
    0.05 rad or joint-limit margin < 0.02 rad;
  - the strict `SquatMonitor` squat only after a measured separation.
- **Acceptance:** R0-R6 exactly as pre-registered for dev26; release (R0-R4) and full task (R0-R6) reported separately.
  The seed-2 placement miss stays a separate criterion.
- **Before any run:** the new mode needs implementation and unit tests (path function, tray-frame re-expression, IK
  guards).


## dev27: servo_tilt unload + measured squat, one acceptance batch (2026-11-12, evaluation-only)

**Result: release 0/3 (R0-R4), full task 0/3 (R0-R6).**
- **Seeds 0 and 2:** for the first time in any run the hands separated (R0), the measured squat reached 75 mm (R1),
  there was no re-contact (R2) and both clearance checks passed (R3). Both then failed R4, because the base stepped back
  0.165/0.169 m against the pre-registered 0.30 m.
- **Seed 1:** the IK joint-jump guard aborted the unload during the +3 mm margin, after its contact had already cleared.
- Per the instruction, simulation is stopped; there are no retries.

**Run.**
- Commit `c9763c9` (local): `--release-unload servo_tilt`, implemented as approved.
  - Tray-frame target re-expressed in the torso frame every tick.
  - Tilt profile 0.4°/mm to 6 mm, then 1.2°/mm, about z × finger direction.
  - Full-pose IK guard: position ≤ 2 mm, rotation ≤ 0.5°, jump ≤ 0.05 rad, limit margin ≥ 0.02 rad.
  - `UnloadServo` and the strict `SquatMonitor` unchanged.
  - Unit tests in `tests/test_tilt_unload.py`, including the guard aborts and a replay of the seed-0 left start state with
    the implemented path (s = 1.6 → 12.0 mm, 1.8 → 14.0 mm, 2.2 → 17.5 mm).
  - Full suite 438 passed, 3 skipped (Neo4j :7695, stopped).
- Command: the dev26 command with `servo_tilt`. Corrected model, seeds 0-2, dev22 cups, unchanged stand.
- Spark session `s_c39cc520` verified live; MemAvailable 39 GiB; 20 GiB scope, no swap. Slot claimed and released after exit.
- Evaluation only:
  - privileged grasp, targets, destination, payload CoM and trim clearance;
  - the tray pose (tilt target frame, servo direction, clearance check);
  - finger direction from sim link poses (FK of the measured joints);
  - contact forces from the PhysX contact view; pelvis from the sim root state.

| seed | R0 unload | R1 squat (measured) | R2 | R3 | R4 retreat | R5 place | R6 | release | full |
|---|---|---|---|---|---|---|---|---|---|
| 0 | **pass**: contact ≤ 0.5 N at 6.8 mm, separated at 9.8 mm; tray 0 mm; IK ≤ 0.009 mm / 0.000°, jump ≤ 0.004 rad | **pass**: ≥ 73 mm in 1.48 s (92.7 mm final), lead ≤ 10 mm, drift 6.1 mm, pitch 0.5°, no rise; feet 0.0 mm lift and slip (exact, episode) | **pass**: 0.0 N, tray 0 mm | **pass** | **FAIL**: 0.165 m < 0.30 m (no stop, tray 0 mm, 0 N, rose to 0.746 m) | pass (8.5, 7.2 mm; 4/4) | 0.959 | no | no |
| 1 | **FAIL**: contact cleared at 5.8 mm (0.46 N), then the left arm's IK jump 0.123 rad > 0.05 at 8.4 mm (in the +3 mm margin), so it held | not reached | – | – | – | pass (14.5, −1.0 mm) | 0.883 | no | no |
| 2 | **pass**: cleared at 4.2 mm, separated at 7.6 mm; tray 0 mm; IK ≤ 0.018 mm | **pass**: 1.44 s (93.5 mm), lead ≤ 10, drift 5.7 mm, pitch 0.48°; foot lift 0 (reconstructed); **foot slip not directly measured** | **pass** | **pass** | **FAIL**: 0.169 m < 0.30 m (no stop, tray 0 mm) | **FAIL 24.4 mm** (separate criterion) | 0.912 | no | no |

**Seed-1 safe hold:** 9.0 s with no squat; pelvis 745.8-746.0 mm; tray 0.0 mm; 0 N after the stop; upright; no fall.

![dev27 traces](assets/g1_tray/tilt_squat_dev27/traces.png)

**Left (R0).** Measured maximum hand contact against travel (solid), with the offline s = 1.6 predictions (dashed). All
three seeds fall below 0.5 N 3-5 mm earlier than predicted (6.8 / 5.8 / 4.2 mm against 12.0 / 10.5 / 7.0 mm), so the
offline model was conservative.

**Middle (R1, seeds 0 and 2).** The GR00T command (dashed) ramps to 665 mm and is held. The measured pelvis follows
about 0.1 s behind, crosses the command at about 1.55 s, and settles at about 653-654 mm.

**Right (R4).** Pelvis displacement from the start of the step-back: it peaks at about 170 mm at 3.2 s, then oscillates
around 140-150 mm while standing up. That is well short of the dashed 300 mm line.

![dev27 frames](assets/g1_tray/tilt_squat_dev27/inspection.jpg)

Real frames from the run video, three robots at the teal stands:
- t ≈ 23.6 s: the tilt unload, hands under the trays;
- t ≈ 26.5 s: seeds 0 and 2 squatted low beside their trays;
- t ≈ 28.5 s: stepping back at the lowered height;
- end: two robots standing a short distance back from their trays, with seed 1 still holding at its tray. All trays
  rest on the stands with the cups upright.

### Root causes
1. **Seed 1 (R0): near-singular left arm.**
   - Along the tilt path the smallest singular value of the arm Jacobian fell from 0.043 to 0.009 (measured joints).
     The elbow went from 0.75 to 1.29 rad and shoulder pitch from −0.14 to −0.40 rad.
   - The damped IK step grew 0.023 → 0.035 → 0.123 rad per tick, and the guard aborted as designed.
   - Offline, with the torso held static, I had predicted σ_min ≥ 0.021 and jumps ≤ 0.014 rad. During the unload the
     torso moved relative to the tray: +1.29° pitch, −1.1° yaw, and 7.5 / −3.6 / −8.5 mm. Re-expressing the tray-frame
     target drove that arm into the singular region.
   - Contact had already cleared, so a separation was achieved but not completed.
2. **R4 on seeds 0 and 2: the retreat is too short by design.**
   - The harness steps back for a fixed 3 s at a commanded −0.12 m/s. At the lowered height GR00T covered
     0.165-0.169 m.
   - The pre-registered criterion asked for 0.30 m. I wrote that criterion without checking it against the fixed-duration
     retreat in the harness.
   - Nothing else in R4 failed: no stop, 0 N contact, the tray did not move, and the robot rose back to 0.746 m.
3. **Seed 2 placement (24.4 mm)** is unchanged and separate.

**Measurement note.** A trace-only foot reconstruction (level-pelvis assumption) showed 16.9-20.3 mm of "slip". On
seed 0 the exact episode (IMU and FK) gives 0.0 mm, with a 1.3° pelvis tilt explaining the difference, so I discarded
the reconstruction. Seed 2 has no episode, so its foot slip is unmeasured; its reconstructed foot lift is 0.

### Remaining options (none run)
- **Seed 1, no criteria changes:**
  - Make the IK singularity-aware: limit the joint step inside the IK, or exit the tilt along a better-conditioned
    branch, while keeping the same 0.5°/2 mm/0.05 rad guard.
  - Freeze the tilt once contact clears and make the 3 mm margin pure translation.
  - Both can be checked offline first on the recorded dev27 states, with torso motion included this time.
- **R4:** either step back until a **measured** 0.30 m is reached (same stop guards and timeout), or have Dhruv/the
  coordinator re-approve the criterion. The harness change is mine to make; changing the criterion is not.
- **Options 2 (contact-permitted squat) and 4 (palm grasp):** still need Dhruv's decision. Option 3 (wrist gains or a
  load feed-forward) is still open.
- **Seed 2 placement:** separate, unaddressed.

**Evidence:**
- `docs/assets/g1_tray/tilt_squat_dev27/`: `evaluation.json` (per seed R0-R6), `measured_criteria_raw.json`,
  `traces.png`, `inspection.jpg`, `summary.json`, the episode manifest and the analysis scripts.
- Seed-0 episode: 328 steps; `validate_episode` passes.
- `runs/g1_tray/tilt_squat_dev27/` on the Spark: trace sha256 `4dcc5ea1…` (per-tick body and hand joints, contacts,
  poses, tilt IK log, all three robots under unique keys), video `22652ef7…`, log `b66ff62e…`.


## dev28: step-capped tilt unload + measured 0.30 m step-back, one batch (2026-11-12, evaluation-only)

**Result.**
- **Release (R0-R4): 2/3.** Seed 0 is fully verified. On seed 2 every measured item passes, but foot slip was not
  measured.
- **Full task (R0-R6): 1/3** (seed 0). It is the **first complete pick → carry → place → release → step-back in the
  pre-registered criteria.**
- **Seed 1** failed R0, and seed 2 fails R5 on its placement (24.4 mm, a separate criterion).
- The batch does not pass on all seeds, so simulation is stopped and there are no retries.

### Package before the run (local `658b272`)
1. **Seed-1 singularity, offline first on dev27 states including the measured torso-tray motion** (`tools/g1_dev27_replay.py`,
   `tools/g1_dev27_mc.py`, evidence in `docs/assets/g1_tray/dev28_prep/`).
   - The nominal replay did **not** reproduce the abort: max jump 0.019 rad on seed-1 left.
   - A Monte Carlo over the reconstruction uncertainty (30 draws: 0.01 rad joints, 0.3°, 1 mm) did:

     | variant | guard aborts | max jump (rad) | lowest σ_min |
     |---|---|---|---|
     | dev27 path | 1/30 | 0.151 | 0.0005 |
     | (a) freeze tilt after the measured clear | 0/30 | 0.039 | 0.0017 |
     | (b) IK step cap 0.02 rad, pose re-checked | 0/30 | 0.020 | 0.0035 |

   - All other seeds and hands were unaffected: jumps ≤ 0.0063 rad and σ_min ≥ 0.036 in every variant.
   - **Chose (b)** for its larger margins: 0.03 rad on the jump guard, and σ_min about twice as far from zero.
2. **R4 step-back.** `--retreat-dist 0.30` (`tray.retreat_progress` / `retreat_decision`) steps back until the measured
   backward base displacement reaches 0.30 m.
   - Base displacement comes from the sim root state, standing in for odometry.
   - Stop and hold on hand contact > 1 N, tray motion > 5 mm, missing or non-finite data, or a 12 s timeout. It never
     continues on contact, even once the distance is reached.
3. **Tests:**
   - capping, pose re-check under the unchanged guard, and a seed-1-left dev27 replay with perturbations;
   - retreat decision: done, contact, tray, timeout, missing data;
   - full suite 442 passed, 3 skipped (Neo4j :7695, stopped).

### Run
- Command: the dev27 command plus `--tilt-step-cap 0.02 --retreat-dist 0.30`. Corrected model, seeds 0-2, dev22 cups,
  unchanged stand.
- Spark `s_c39cc520` verified live; MemAvailable 42 GiB; 20 GiB scope, no swap. Slot claimed and released after exit.
- Evaluation only:
  - privileged grasp, targets, destination, payload CoM, trim clearance, and tray pose;
  - contact forces from the PhysX contact view;
  - pelvis and base displacement from the sim root state.

| seed | R0 | R1 | R2 | R3 | R4 | R5 | R6 | release | full |
|---|---|---|---|---|---|---|---|---|---|
| 0 | pass (clear 6.8 mm, separated 9.8 mm, 0 capped ticks) | pass (73 mm in 1.48 s; lead ≤ 10; drift 6.1 mm; pitch 0.5°; **feet exact 0.0 mm**) | pass (0 N) | pass | **pass**: 300.5 mm in 6.56 s, lateral 23 mm, 0 N, tray 0 mm, rose to 0.7465 m | pass (8.5, 7.2 mm; 0°; 4/4) | 0.959 | **yes** | **yes** |
| 1 | **FAIL**: clear at 5.8 mm, then at 8.8 mm (last tick of the +3 mm margin) left IK orientation error 0.68° > 0.5° after 6 capped ticks | – | – | – | – | pass | 0.883 | no | no |
| 2 | pass (clear 4.2 mm, separated 7.6 mm) | pass on measured items (1.44 s; drift 5.7 mm; pitch 0.48°); **foot slip not measured** (lift 0) | pass | pass | **pass**: 300.5 mm in 6.26 s, lateral 29 mm, 0 N, tray 0 mm | **FAIL 24.4 mm** (separate) | 0.912 | yes (foot slip unmeasured) | no |

**Seed-1 safe hold:** 12.5 s; pelvis 745.8-746.0 mm; tray 0.0 mm; 0 N; upright. No falls in the batch.

![dev28 traces](assets/g1_tray/cap_retreat_dev28/traces.png)

Four panels from the recorded trace:
1. **Contact against unload travel.** All three seeds fall below 0.5 N by about 4.5-6.8 mm.
2. **Left-arm IK orientation error.** Flat at 0 for seeds 0 and 2. On seed 1 it climbs from about 7.6 mm of travel to
   0.49° at 8.6 mm, then crosses the 0.5° guard on the next tick.
3. **Squat.** For seeds 0 and 2 the pelvis follows the dashed command down to about 653-654 mm.
4. **Step-back.** The measured backward displacement rises steadily to the 300 mm line in about 6.3-6.6 s, with lateral
   wobble of up to about 30 mm.

![dev28 frames](assets/g1_tray/cap_retreat_dev28/inspection.jpg)

Real frames from the run video, three robots at the teal stands with the red/white cups on the trays:
- t ≈ 23.6 s: tilt unload;
- t ≈ 26.5 s: squats;
- t ≈ 30.5 s: stepping back;
- t ≈ 36.2 s: end. The trays and cups remain on the stands; the step-back distance is too small to judge reliably from
  this camera distance (the measured value is in the table).

### Root cause (seed 1) and remaining options (none run)
**Root cause.**
- The step cap did its job: no branch jump, and every capped step stayed ≤ 0.02 rad.
- Near the left-arm singularity, though, the capped arm could not follow the tray-frame target. Over the last four ticks
  the pose error grew 0.21 → 0.82 mm and 0.15 → 0.68°, and the unchanged guard aborted at 8.8 mm.
- Contact had cleared at 5.8 mm, and the abort came on the very last tick of the +3 mm margin.
- The offline Monte Carlo (0/30) underestimated how close the real path came to the singular region.

**Options, all needing approval:**
- **(a)+(b), freeze the tilt after the measured clear and cap the step.** Offline: 0/30 aborts, σ_min ≥ 0.0037. It would
  stop adding rotation during the margin, which is exactly when seed 1 failed.
- **Choose the tilt pivot or axis per arm from σ_min at the start.** Seed-1 left starts at σ = 0.043.
- **Command the margin as a pure translation in the torso frame.**
- None of these change any criterion. Options 2/4 still need Dhruv, and seed 2's placement is separate.

**Evidence:**
- `docs/assets/g1_tray/cap_retreat_dev28/`: `evaluation.json` (per seed R0-R6), `measured_criteria_raw.json`,
  `traces.png`, `inspection.jpg`, `summary.json`, the episode manifest and scripts.
- Seed-0 episode: 364 steps; `validate_episode` passes.
- Spark `runs/g1_tray/cap_retreat_dev28/`: trace sha256 `5a7b89f3…`, video `a08b406d…`, log `96f920001…`.


## dev29: torso-frame unload margin + settle-until-still place, one batch (2026-11-12, evaluation-only)

**Result: release (R0-R4) 3/3 and full task (R0-R6) 3/3** under the pre-registered, unchanged criteria.
- Seed 0 is fully verified, including exact feet from the episode.
- Seeds 1 and 2 pass every measured item, but their foot slip was not measured (no episode); reconstructed foot lift is 0.
- Seed 0 did not regress on any criterion. Its placement went from (8.5, 7.2) to (12.7, 8.0) mm, still inside ±20 mm.
- This is one batch with privileged inputs. It is not deployment evidence, not D00864 or fill-state validation, and not a
  repeatability claim.

### Package before the run (local `89f5dca`)
1. **Seed-1 singularity, offline on dev28 states including the measured torso-tray motion** (`tools/g1_dev28_mc.py`,
   `docs/assets/g1_tray/dev29_prep/`).
   - Perturbations: start 0.01k rad / 0.3k deg / 1k mm, plus a linear torso-tray rotation drift of 0.3k deg; 30 draws
     at k = 1, 2, 3.
   - **The set reproduces the dev28 failure on the dev28 path:** 3/30 aborts at each k, orientation 0.55-0.67° at
     7.8-8.8 mm, against the measured 0.68° at 8.8 mm. The nominal draw alone does not.

     | variant (seed-1 left) | k=1 | k=2 | k=3 | lowest σ_min | max IK rotation error |
     |---|---|---|---|---|---|
     | dev28 path (tilt + cap) | 3/30 | 3/30 | 3/30 | 0.0037 | 0.72° |
     | (a) freeze tilt after clear + cap | 1/30 | 3/30 | 3/30 | 0.0035 | 0.56° / 2.3 mm |
     | margin as pure torso-frame translation + cap | **0/30** | **0/30** | **0/30** | 0.0088 | 0.037° |

   - Other hands and seeds with the torso margin: 0/30 at k = 1 and 3, σ_min ≥ 0.0395.
   - **Chosen: `--tilt-margin torso`** (`tray.margin_translation_target`). After the first measured clear (≤ 0.5 N), hold
     the orientation commanded at the clear in the torso frame and translate down the measured tray −z. The cap and
     the guard are unchanged.
2. **Seed-2 placement miss, diagnosed on dev28.**
   - The place plan was frozen 1.5 s after the walking stop, while the pelvis was still swaying (up to 48 mm
     peak-to-peak, decaying to < 3 mm by about 3-3.7 s).
   - The lowering target is held in the torso frame, so the sway carried the tray. Seed-2 pelvis moved +24.2 / −16.3 mm
     between plan and touchdown; the tray touched down at (30.7, −5.5) mm and slid to (24.4, −6.8).
   - The tray did not slip in the hands: `wrist_in_tray` stayed constant within 0.5 mm.
   - Without the sway the plan would have landed at (6.9, −2.3) / (6.2, −3.2) / (5.1, 6.2) mm.
   - **Fix: `--settle-still`** (`tray.StillnessGate`). Plan only after the measured base speed has stayed ≤ 0.015 m/s for
     0.5 s, at least 1.5 s after the stop. A 6 s timeout means hold and never lower. Base speed comes from the sim root
     state, standing in for odometry.
   - The offline estimate was ≤ 10 mm on all seeds.
3. **Tests:** margin target, gate (including missing data), and a dev28 seed-1 replay that reproduces the failure on
   the dev28 path while the torso margin holds. Full suite 445 passed, 3 skipped (Neo4j :7695, stopped).

### Run
- Command: the dev28 command plus `--tilt-margin torso --settle-still`. Corrected model, seeds 0-2, dev22 cups, unchanged
  stand.
- Spark `s_c39cc520` verified live; MemAvailable 38 GiB; 20 GiB scope, no swap. Slot claimed and released after exit.

| seed | settle | R0 unload | R1 squat | R2 | R3 | R4 step-back | R5 place | R6 | release | full |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | ready 3.76 s | pass: clear 5.2 mm, separated 8.6 mm, 0 capped ticks | pass: 1.48 s; feet exact 0.0 / 0.02 mm | pass | pass | pass: 300.4 mm, 6.56 s | pass: (12.7, 8.0) mm, 0°, 4/4 | 0.959 | **yes** | **yes** |
| 1 | ready 2.62 s | pass: clear 4.4 mm, separated 8.2 mm | pass: 1.44 s (foot slip unmeasured) | pass | pass | pass: 300.1 mm, 6.08 s | pass: (14.9, −13.2) mm | 0.883 | yes* | yes* |
| 2 | ready 4.02 s | pass: clear 3.2 mm, separated 7.0 mm | pass: 1.38 s (foot slip unmeasured) | pass | pass | pass: 300.1 mm, 7.88 s | **pass: (14.5, −1.2) mm** (was 24.4) | 0.912 | yes* | yes* |

\* Foot slip not measured on seeds 1 and 2.

- IK during the unload: position error ≤ 0.024 mm, rotation 0.000°, jumps ≤ 0.007 rad, no capped ticks.
- No hand contact, tray motion, retreat stop or fall anywhere. All three robots stood back up to 0.746 m.

**Placement residual.** At touchdown the error is the no-sway landing (3.8-6.1 mm), plus 5-8 mm of pelvis motion between
plan and touchdown that the lowering itself excites, plus 2-6 mm I cannot account for. So the offline ≤ 10 mm estimate was
optimistic; the measured errors were 12.7-14.9 mm in x.

![dev29 traces](assets/g1_tray/margin_settle_dev29/traces.png)

Four panels from the recorded summary:
1. **Base speed after the walking stop.** It decays from more than 100 mm/s in oscillations, and the gate opens below
   the dashed 15 mm/s line at 2.6-4.0 s.
2. **Contact against unload travel.** Contact falls from 1.9-2.5 N to 0 by about 6.5-8 mm. There are brief returns to
   about 0.55 N just after the first clear; the servo kept lowering until it cleared again.
3. **IK orientation error.** It stays at 0 throughout, far below the 0.5° guard.
4. **Placement.** dev29 (o) against dev28 (x), all inside the ±20 mm box. Seed 2 moved from 24.4 to 14.5 mm.

![dev29 frames](assets/g1_tray/margin_settle_dev29/inspection.jpg)

Real frames from the run video, three robots at the teal stands with the trays and red/white cups:
- t ≈ 19.5 s: settling before the place;
- t ≈ 25.9 s: unload;
- t ≈ 28.6 s: squat;
- t ≈ 39.2 s: end. The trays and cups are on the stands. The 0.30 m step-back is hard to judge at this camera distance;
  the measured value is in the table.

### Remaining limits
- Every input that matters is privileged: grasp, targets, payload CoM, tray pose, destination, contact forces (PhysX),
  and base velocity and displacement (sim root).
- Foot slip is unmeasured on seeds 1 and 2.
- The spill metric is a quasi-static proxy; the cups are dev22 cups, not D00864 or fill states.
- This is one batch, so it says nothing about repeatability.
- Placement still has about 13-15 mm of x error, from lowering-induced sway.
- Carry clearance is 25-27 mm against the 35 mm target.
- Options 2/4 still need Dhruv. Nothing here is hardware-ready.

**Evidence:**
- `docs/assets/g1_tray/margin_settle_dev29/`: `evaluation.json` (per seed R0-R6, with the placement decomposition),
  `measured_criteria_raw.json`, `traces.png`, `inspection.jpg`, `summary.json`, the episode manifest and scripts.
- Seed-0 episode: 394 steps; `validate_episode` passes.
- Spark `runs/g1_tray/margin_settle_dev29/`: trace sha256 `8259fa6e…`, video `2fd1cad9…`, log `16b9951b…`.

## dev30: held-out repeatability batch, pre-registered (2026-11-12)

Pre-registered before the run in [PREREGISTRATION.md](assets/g1_tray/heldout_dev30/PREREGISTRATION.md):
- dev29 settings plus a per-robot foot trace;
- new seeds 3-7, which were never used for tuning;
- unchanged R0-R6;
- the frozen evaluator `tools/g1_heldout_eval.py`;
- one batch with no retries.

Results follow below, once the run is done.


### dev30 result: held-out repeatability, seeds 3-7 (one batch, evaluated with the frozen evaluator)

**Release (R0-R4) 2/5. Full task (R0-R6) 2/5.**
- Seeds 3 and 5 pass every criterion.
- Seeds 4, 6 and 7 fail. All three fail at the same upstream step, the grasp insertion, and the unload servo stopped
  them safely.
- dev29's 3/3 on the tuning seeds 0-2 therefore does **not** generalise.
- Run on Spark under a 20 GiB cap with no swap. Slot claimed and released after exit.
- Trace sha256: trace `beb4a83a…`, video `e9361778…`, log `949ed011…`. Frozen output:
  `evaluation_frozen.json`; post-hoc diagnosis in `evaluation.json`.

| seed | release | full | R0 unload | foot lift / slip (exact) | R4 step-back | R5 place (dx, dy) | R6 spill | guard stop |
|---|---|---|---|---|---|---|---|---|
| 3 | **pass** | **pass** | separated 8.0 mm (clear 4.8 mm) | 0.01 / 0.01 mm | 300.6 mm | (13.9, −7.0) mm | 0.955 | none |
| 4 | fail | fail | **abort**: contact rising 10.75 N (start 5.82 N) at 0.4 mm | n/a (no squat) | – | (13.5, −8.2) mm | **1.134** | unload abort, safe hold |
| 5 | **pass** | **pass** | separated 9.6 mm (clear 6.0 mm) | 0.01 / 0.01 mm | 300.4 mm | (4.8, −11.4) mm | 0.977 | none |
| 6 | fail | fail | **abort**: contact rising 11.62 N (start 5.67 N) at 1.6 mm | n/a | – | **(27.3, 10.8) mm** | **1.141** | unload abort, safe hold |
| 7 | fail | fail | **abort**: contact rising 7.74 N (start 6.33 N) at 0.4 mm | n/a | – | (18.5, −0.5) mm | **1.174** | unload abort, safe hold |

- **Passing seeds:** squat reached 73 mm in 1.42-1.46 s; drift ≤ 7.2 mm; pitch ≤ 0.53°; 0 capped ticks; no stop, contact,
  tray motion or fall.
- **Settle gate:** opened at 3.9-4.1 s on every seed.
- **Foot trace:** the recorded robot (seed 3) agrees with the exact IMU+FK episode within 0.01 mm.
- **Safe hold on seeds 4, 6 and 7:** 13.2-13.5 s; pelvis 745.9-747.1 mm; tray ≤ 0.09 mm; upright; no fall. The hands
  kept pressing (4.7-12.0 N) because the hold does not release the preload.

![dev30 traces](assets/g1_tray/heldout_dev30/traces.png)

Four panels from the recorded trace:
1. **Grasp insertion: two distinct clusters.** Every seed starts at |wrist y| ≈ 270 mm and bulges outward during the
   insertion (`in`) motion. Seeds 3 and 5 peak near 302 mm and come back to 264-269 mm (left) and 275 mm (right). Seeds
   4, 6 and 7 peak near 317 mm and stay at 288-290 mm, about 20 mm further outboard.
2. **Tray tilt.** After the lift, seeds 4, 6 and 7 jump to about 9-10° and carry at 6-7°. Seeds 3 and 5 stay at 1-4°.
3. **Unload contact.** Seeds 3 and 5 fall smoothly from 2.6 N to 0. Seeds 4, 6 and 7 start at 5.7-6.3 N and spike above
   7.7 N within 0.4-1.6 mm, which triggers the abort.
4. **Placement.** Seeds 3, 4, 5 and 7 are inside the ±20 mm box; seed 6 is at (27.3, 10.8) mm.

![dev30 frames](assets/g1_tray/heldout_dev30/inspection.jpg)

Real frames from the run video:
- t ≈ 11 s: grasp and lift;
- t ≈ 15 s: carry;
- t ≈ 28 s: seeds 3 and 5 squatting while 4, 6 and 7 hold at their trays;
- t ≈ 38 s: end.

Four of the five robots are in frame. Trays and cups stay on the stands.

**Post-hoc diagnosis (not tuned on, no rerun).** One grasp-insertion bifurcation explains the whole failure cluster:

| | seeds 4, 6, 7 (fail) | seeds 3, 5 (pass) |
|---|---|---|
| hands after insertion | about 20 mm further outboard | nominal |
| left wrist in tray frame after lift | +3.4…+4.3 mm (tray hangs about 18 mm lower on the left) | −14 mm |
| carry tilt (median) | 6.5-7.0° | 1.9-2.4° |
| hand slip | 18.7-21.6 mm | 10.8-11.0 mm |
| left preload at unload | 5.5-10.5 N | 2.6 N |
| FK-vs-privileged tray at place | 18.2-18.9 mm | 8.7-10.1 mm |

**Ruled out:**
- **Cup layout:** all seeds within about 15 mm of each other.
- **Payload model:** the same corrected model on every seed.
- **Stance:** tray-pelvis offsets overlap between the clusters.
- **Pre-grasp reachability:** the left pre-grasp waypoint is 9.6-10.3 mm out of reach on every seed, passing ones included.

**Hypothesis.** This is a contact-state bifurcation during the insertion: in the failing cluster the fingers end on or
against the tray's end edge instead of fully under the floor. Which surface they touch is not yet proven. The tuned
seeds 0-2 all happened to land in the good cluster.

**Next (not run):**
1. Check the `in` path offline for contact and geometry.
2. Add a fail-closed check of the measured grasp before lifting (wrist-in-tray y and z, plus hand contact), which would
   refuse to lift from the bad cluster.
3. Make the insertion path itself robust.
4. Any fix needs a new held-out set; seeds 3-7 are now spent for evaluation.


## dev31 package: insertion diagnosis, pre-lift grasp check, staged insertion (2026-11-12, evaluation-only)

### Diagnosis (training seeds; dev30 traces of seeds 3-7 inspected for diagnosis only)
I added per-link hand-tray contact logging and arm joints in the grasp phases (logging only). A training batch on new seeds
15-24 with the dev29 settings found:
- **The "fingers on the end edge" hypothesis is refuted as stated.**
  - The first contact is the distal finger links on the **floor underside**, not the end wall.
  - In the failing seeds it happens while the wrist is still 35-40 mm outboard of its target: t = 1.08 s into the
    insertion, wrist y 307-309 mm, z −9 to −11 mm.
  - In passing seeds it happens at t = 1.18-1.38 s at y 278-290 mm.
  - FK of the logged joints with the 2.5 mm hand collision points confirms a ≤ 0.9 mm gap to the floor slab at that moment.
  - With the 10 mm upward preload the fingertips friction-lock there, and the hand ends about 20 mm outboard (y 288 vs 268).
- **Root cause: the IK branch picked at plan time.**
  - Joint-space interpolation couples the rise and the inward motion differently per branch.
  - Joint mode: bad branch left shoulder yaw 0.16 rad / wrist roll −1.56 rad, against 0.55 / −1.02 on the good branch.
- **Left pre-grasp.** The point 20 mm out and 35 mm down is out of reach by 3-16 mm depending on stance (offline scan).
- **Training seed 20.** The tray launched during the initial 2 s settle, before any robot motion: a setup transient whose
  cause I have not identified.

### Fix (chosen on training seeds 0-2 and 15-24 only)
- **Staged insertion** (`--insertion staged`): move in at the low height first, where the fingertips are ≥ 13 mm below the
  floor underside, then rise straight up. It is executed along a dense IK chain.
- **IK branch rule:** the low-shoulder-yaw branch (|yaw| ≤ 0.8 rad) is required on the pre, the grasp and every path point,
  with reach ≤ 2 mm.
- **Per-arm pre options** (out/down mm): 20/18, then 15/15, 10/15, 10/12. The left arm on seeds 0, 1, 18 and 23 needs 15/15.
- **Place plan:** unchanged. Staging it broke one unload in training.
- **Training iterations:**
  - 31b: right envelope too tight, high-yaw branch on 4 seeds;
  - 31c: branch checked on the grasp only, and the place was staged;
  - 31d: the branch was still unreachable on 4 seeds;
  - 31e: final.

### Pre-lift grasp check (always on)
- **Check:** the measured wrist-in-tray position of each hand must be inside an envelope from **training** grasps only
  (envelope v2: 8 staged training seeds, ±5 mm margin), and each hand's contact must be ≥ 1 N.
- **Fail-closed:** a missing or non-finite value refuses.
- **On refusal:** thumbs open, safe hold, **never lifted**. It counts as a failure.
- **Sources:** the tray pose is privileged, standing in for perception.

### Training result with the final code (train_fix31e, frozen evaluator)
- **Grasp check:** 12/12 grasped seeds pass; seed 20 refused (the setup transient).
- **Release 9/13. Full 5/13.**
- **Spill** < 1 on 12/12 grasped seeds. Spill > 1 had been the signature of the bad grasp cluster.
- **Release failures:**
  - seed 0: hands still under the tray after the squat;
  - seed 1: unload IK error 2.20 mm;
  - seed 18: squat drift 10.1 mm.
- **R5 failures:** seeds 19 (45.5 mm, after a 40 mm stop overshoot beyond the 25 mm arm shift), 21, 23 and 24.
- **Placement decomposition:** x residual = FK-held bias +7.4 mm + lowering sway +6.2 mm (medians). Not addressed here.

### Proposal, not run: pressure-relief safe hold
In dev30, the aborted seeds held 4.7-12 N of hand pressure for 13 s, because the hold keeps the commanded pose that is
inside the tray. The proposed relief:
1. **Hold the arms in the torso frame** and release the thumbs first, which removes the lock without moving the tray.
2. **Ramp the wrist target down the measured tray −z at ≤ 2 mm/s.** Stop at ≤ 1 N per hand or 10 mm of travel. Never move
   laterally.
   - Abort and freeze on rising contact (+0.5 N), tray motion > 0.5 mm, an IK error > 2 mm, or missing or stale data.
3. **If lowering is refused** (joint limit or IK), reduce the arm PD stiffness to 50 % over 1 s at the held pose. That
   cuts the stored force without commanding motion, and the tray-motion monitor stays active.

None of this is run or enabled.

### dev31 held-out batch
Pre-registered in [PREREGISTRATION.md](assets/g1_tray/heldout_dev31/PREREGISTRATION.md) before the run: seeds 8-14, unchanged R0-R6, frozen evaluator v2, one batch, no retries. Results below.

**Result (frozen evaluator v2): release 6/7, full 4/7.**

| seed | grasp check | release | full | unload separated | foot lift / slip (exact) | step-back | R5 (dx, dy) | spill | guard stop |
|---|---|---|---|---|---|---|---|---|---|
| 8 | **refused** | fail | fail | – | – | – | – | – | grasp refused: tray launched during the initial settle |
| 9 | pass | pass | **pass** | 8.6 mm | 0.00 / 0.01 mm | 300.2 mm | (16.8, −18.2) | 0.926 | none |
| 10 | pass | pass | **pass** | 8.6 mm | 0.00 / 0.01 mm | 301.1 mm | (18.5, −2.8) | 0.966 | none |
| 11 | pass | pass | fail | 8.8 mm | 0.00 / 0.02 mm | 300.8 mm | **(21.2, 10.4)** | 0.984 | none |
| 12 | pass | pass | **pass** | 8.8 mm | 0.01 / 0.02 mm | 300.3 mm | (14.6, −4.9) | 0.952 | none |
| 13 | pass | pass | fail | 9.2 mm | 0.00 / 0.03 mm | 300.2 mm | **(22.0, −10.5)** | 0.933 | none |
| 14 | pass | pass | **pass** | 8.2 mm | 0.01 / 0.03 mm | 300.4 mm | (19.2, 1.1) | 0.924 | none |

**Grasped seeds (6):**
- Squat ≥ 73 mm in 1.40-1.46 s; drift 5.5-8.5 mm.
- All on the low-yaw branch (left shoulder yaw 0.10-0.21 rad); seed 13 used the 15/15 mm pre option.
- Carry median tilt 2.1-2.5°.
- No contact, tray motion, retreat stop or fall.

**Seed 8.** The tray launched at t = 0.2-0.6 s during the initial settle, before any robot motion. It started 12 mm above
nominal and fell about 0.7 m to the floor. Training seed 20 had the same signature, and the cause of this spawn transient
is not identified. The grasp check refused it (no contact, wrists far from the envelope); nothing was lifted and the robot
did not fall.

**Placement.** The x residual is +14.6 to +22.0 mm on all six grasped seeds, which matches the training decomposition
(FK-held bias plus lowering sway). It is now the main limit: seeds 11 and 13 fail R5 by 1-2 mm.

**Against dev30.** Spill > 1 and unload aborts from the bad-grasp cluster went from 3/5 seeds to 0/6. The remaining failures
are the setup transient (1) and placement (2).

![dev31 traces](assets/g1_tray/heldout_dev31/traces.png)

Four panels from the recorded trace:
1. **Left wrist y during the grasp.** During the pre-grasp approach the staged hands bulge outward (297-309 mm), then move in
   at the low height to 268-272 mm and stay there. The dev30 joint-path failures (dotted) peak at 317 mm during the insertion
   and stay at 288 mm.
2. **Tray tilt.** All six stay at 2-3.5° after a 4-5° spike at lift.
3. **Placement.** Four seeds inside the ±20 mm box; seeds 11 and 13 just outside in x.
4. **Seed 8's tray height during the initial settle.** It rises about 60 mm, then drops about 700 mm by 0.6 s.

![dev31 frames](assets/g1_tray/heldout_dev31/inspection.jpg)

Real frames from the run video, robots in a diagonal row at the teal stands:
- t ≈ 9.5 s: staged insertion;
- t ≈ 15 s: carry;
- t ≈ 28 s: squats at the destination;
- t ≈ 40 s: end.

**Evidence:** `docs/assets/g1_tray/heldout_dev31/` (`PREREGISTRATION.md`, `evaluation_frozen.json`, `evaluation.json` with
the post-hoc notes, `traces.png`, `inspection.jpg`, `summary.json`). Spark `runs/g1_tray/heldout_dev31/`: trace `b81b2fb1…`,
video `1c22cfff…`, log `1d85031e…`.

**Next (not run):**
- **Spawn transient:** check initial interpenetration and guard it at setup, failing closed.
- **Placement:**
  - use the measured tray pose (perceived in deployment) for the shift instead of the FK-held estimate;
  - compensate the lowering sway;
  - re-step when the arrival error exceeds the 25 mm arm shift.
- **Training release failures (3/12):** hands under the tray after the squat, unload IK 2.2 mm, squat drift 10.1 mm.
- **Pressure-relief hold:** proposal above.
- **New held-out seeds:** 8-14 are spent.


## dev32 prep (offline only, 2026-11-12): startup ejection, placement bias, dev32 proposal
No Isaac launch, no new batch, nothing pushed. Evidence: `docs/assets/g1_tray/dev32_prep/`.

### Startup tray ejection (held-out seed 8, training seed 20)
**Confirmed** (offline USD composition, exact rng replay, existing traces):
- **A collider survived the strip.** The red SimReady mug keeps its mesh collider inside an **instanced** prim. The visual
  strip used `Usd.PrimRange` with the default predicate, which skips instance proxies. In every mesh-visual run since dev20,
  `body_01_mesh_00` therefore stayed an active **SDF collider**: the whole mug, handle included, with its own 1.5 kg mass
  properties.
- **The handle overlaps a wall at spawn.** With the random handle yaw and jitter, seeds 8 and 20 have the two deepest
  handle-into-wall penetrations of all 25 seeds ever run: 11.7 and 13.8 mm. The next deepest is 7.35 mm (seed 14), and 18
  seeds have none.
- **Only those two seeds moved.** Seeds 8 and 20 are the only ones displaced at the first tick (+12.0 / +5.7 mm), before any
  robot motion. All other seeds show 0.0 mm.

**Hypotheses, not verified (no PhysX run):**
- 6-7 mm overlaps do not eject because the wall is 14 mm thick; past its mid-plane, the SDF depenetration may point out
  through the wall.
- The mug's surviving mass properties may have changed cup inertia in earlier runs.

**Fix:**
- `scene_assets.strip_visual_physics` de-instances, strips and fails closed if anything remains. pxr tests cover both real
  assets, and a regression test shows the old strip leaves the collider. `--legacy-mug-collider` reproduces the old physics.
- An **always-on settle validity check** (`tray.spawn_validity`) compares the tray and the cups with their *authored* spawn
  poses during the 2 s settle.
  - Limits: tray ≤ 2 mm horizontal and vertical, tilt ≤ 1°; cups ≤ 3 mm, tilt ≤ 5°.
  - Refusal: no approach, no task motion, and the seed counts as a failure. It is never reset, retried or excluded
    (evaluator v3).
- The cylinder proxies cannot overlap for any jitter (unit test).
- The strip changes cup physics, so dev32 needs a training re-check first.

### Placement +x bias and lowering sway (training data only)
**Decomposition** (dest frame; the privileged tray pose is used as evaluation information only):
- **Hand-FK estimate:** lags the actual tray by **+5.4 to +10.0 mm in x** (median +6.6). It assumes the commanded
  grasp-time tray-in-hand; there is 7-14 mm of hand slip and sag.
- **Lowering sway:** adds +3.8 to +11.0 mm in x (median about 6.5).
- **Remainder:** about +2 mm.
- **Y:** inconsistent (sway and remainder from −11 to +10 mm), so there is no y correction.

**Correction:**
- An offset on the **arm target** is limited by the 25 mm shift cap (31e 8/12 → 10/12; 31d 5/8 → 4/8).
- A **constant offset of the existing walk-stop target** does better in replay: 31e 8/12 → 11/12 (leave-one-out 11/12),
  the 31d replicate 5/8 → 8/8, dev29 3/3. The replay assumes linear superposition with sway unchanged.
- Implemented as `--place-bias-x`: default **0 (off)**, bounded to |c| ≤ 15 mm, proposed value 14 mm (training median).
  - It is a calibration constant estimated with privileged sim truth, not a run-time oracle. Hardware would need its own
    calibration.
  - It is not a new walking or re-step behaviour.
- R0-R6 and the 20 mm limit are unchanged.

**Still open:**
- A stop overshoot beyond the 25 mm arm shift (training seed 19: 40 mm).
- Training release failures in 31e:
  - seed 0: hands under the tray after the squat;
  - seed 1: unload IK 2.20 mm;
  - seed 18: squat drift 10.1 mm.
- Carry clearance 26.1-26.9 mm against 35 mm.

### dev32 proposal (not run)
See `DEV32_PROTOCOL_PROPOSAL.md`.
- **Seed ledger:** seeds 0-24 have been used; 3-14 are spent held-out seeds.
- **Stage A:** a training re-check on seeds 0-2 and 15-24, with a pre-stated gate.
- **Stage B:** pre-registered held-out seeds **25-34**, one batch, evaluator v3.


## dev32 Stage A (training re-check): gate FAILED on G3, so Stage B was not run
Pre-registered in [dev32_stageA/PREREGISTRATION.md](assets/g1_tray/dev32_stageA/PREREGISTRATION.md): prereg `c8417a8`, code `559f0ee`, gate script frozen.
- **Run:** seeds 0-2 and 15-24, with the new defaults and `--place-bias-x 0.014` (a simulation calibration constant).
- **Resources:** slot claimed and released; 20 GiB cap, no swap.

| gate | result |
|---|---|
| G1: 0 startup refusals | **pass** (0/13; seed 20 now spawns validly) |
| G2: grasp check on every seed | **pass** (13/13) |
| G3: placement x median within ±7 mm | **FAIL: 10.1 mm** |

**For information only (not part of the gate):**
- Release 11/13, full 11/13. Placement is inside ±20 mm on 13/13 (x 6.0 to 18.2 mm).
- Spill 0.915-0.970.
- Exact foot lift ≤ 0.01 mm and slip ≤ 0.05 mm on the 11 seeds that squatted.
- Release failures:
  - seed 16: squat drift 10.1 mm (limit 10);
  - seed 20: unload IK error 2.28 mm (limit 2).

**Post-hoc, not acted on:**
- The 14 mm stop offset moved the x median from 14.0 to 10.1 mm, not to about 0 as the linear replay predicted.
- Final x falls as the walk-stop arrival error rises:
  - seeds that stopped 15-19 mm short end at +15 to +18 mm;
  - seeds that arrived +6 to +10 mm end at +6 to +8 mm.
- The arm shift absorbs only part of the arrival error, and the arrival spread grew.
- The cup physics also changed with the collider strip.

Per instruction: no adjustment, no rerun, and **Stage B (seeds 25-34) was not run**. Those seeds remain unused.

![Stage A placement](assets/g1_tray/dev32_stageA/placement.png)

Two panels:
- **Left:** all 13 placements are inside the ±20 mm box. The x median line at 10.1 mm sits outside the ±7 mm G3 band.
- **Right:** final x against walk-stop arrival error, showing the negative trend.

**One-robot legacy-collider diagnostic (seed 20):** the outcome was as pre-stated.
- The settle check reported `SCENE_INVALID` at the first tick:
  - the tray moved 17.6 mm;
  - the mug with the penetrating handle moved 94.3 mm, rose 25.3 mm and tilted 75°;
  - the other cups moved 8.8-19.4 mm.
- The phase was `scene_invalid` at 2.0 s, and the base command stayed 0 throughout: no approach and no grasp.
- The pelvis settle drift (65.9 mm) equals the normal settle drift of every Stage A robot (59.7-66.7 mm).
- This confirms the cause end to end: the legacy collider reproduces the ejection, the strip removes it, and the check refuses before any task motion.

Evidence: `docs/assets/g1_tray/dev32_stageA/` (`gate.json`, `evaluation_v3.json`, `result.json`, `summary.json`, `diag_legacy_seed20_summary.json`, `placement.png`).
