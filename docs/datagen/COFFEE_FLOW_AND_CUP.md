# Coffee station on merged #60: presses, cup flow attempts, D00864 cup + lid (workstream `coffee`)

Branch `coffee/cup-flow` (local; = `datagen/pipeline` d8c655b + merge of main 76ca8b2 + the commits below). Everything here
is Isaac Sim 6.0.1 on the laptop RTX 5080 with cuRobo 0.9.0 on the DGX Spark; **privileged scripted expert** (object
poses from physics), no real robot, no hardware motion, no bulk data. All episodes are labelled `excluded_from_training`.
Numbers come from the recorded files (`tools/datagen/episode_report.py`), not from logs.

## 1. Arm A button presses on the merged station: 5/5

`collect.py --task press_button --variant power,one_cup,two_cups,hot_water_steam,rinse --indices 0-0 --max-attempts 1`
(one attempt each, 0.90 m bases, face-mounted buttons). Travel is the recorded per-step button travel (0.01 mm resolution).

| Button | Max travel | After release | Max travel of any other button | Machine state | TCP - commanded push (x,y,z mm) | validate_episode |
|---|---|---|---|---|---|---|
| hot_water_steam | 4.01 mm | 0.00 mm | 0.00 mm | {'power': True, 'brewing': None, 'hot_water': True, 'rinsing': False, 'ground_coffee': False} | [4.3, -2.9, -5.4] | True |
| one_cup | 4.01 mm | 0.00 mm | 0.00 mm | {'power': True, 'brewing': 'one_cup', 'hot_water': False, 'rinsing': False, 'ground_coffee': False} | [4.2, -2.3, -5.3] | True |
| power | 4.01 mm | 0.00 mm | 0.00 mm | {'power': True, 'brewing': None, 'hot_water': False, 'rinsing': False, 'ground_coffee': False} | [4.2, -2.2, -5.7] | True |
| rinse | 4.01 mm | 0.00 mm | 0.00 mm | {'power': True, 'brewing': None, 'hot_water': False, 'rinsing': True, 'ground_coffee': False} | [4.2, -3.1, -5.1] | True |
| two_cups | 4.01 mm | 0.00 mm | 0.00 mm | {'power': True, 'brewing': 'two_cups', 'hot_water': False, 'rinsing': False, 'ground_coffee': False} | [4.3, -2.7, -5.4] | True |

![press one_cup](../assets/datagen/press_merged_station/press_one_cup_sheet.jpg)

*press_button/one_cup 0000 a0 (81 frames), one row per phase end. Left wrist: closed gripper faces the black control strip and
pushes the cap horizontally. ground_coffee is not in the dataset task mix and was not run here.* Report:
[report.json](../assets/datagen/press_merged_station/report.json). The TCP stops ~4.2 mm short axially and 5-6 mm low (drive sag),
which the 6 mm overshoot and the 7 mm cap radius absorb.

## 2. Diagonal spout approach and one cup flow with the old procedural paper cup: NOT achieved (5 attempts)

Code: `run_to_spout` / `run_from_spout` reach the slot along `W.spout_approach_dir` (0.8 into the machine + 0.6 lateral from the
arm's side, the #60 diagonal); each grasp is accepted only if the carry and slide are plannable from its end. Scene
`cup_place/make_coffee` index 1 (paper cup, no distractors) after fixing the sampler (the handover spot was dropped on almost every
seed, so make_coffee had no goal). One attempt per run; [collector results](../assets/datagen/flow_attempts/collector_results.json).

| Run | Result | Cause found | Fix |
|---|---|---|---|
| flow_v1 | to_spout failed: cup tipped 84 deg, 202 mm off | next segment planned from a state lagging the last one by up to 6 deg on J2; slide started 30 mm low, cup hit the drip-tray edge | bounded convergence hold after every trajectory |
| flow_v2 | grasp failed (cup knocked over) | free-space approach planned with the target cup excluded from the world | target is an obstacle; only finger links may touch it |
| flow_v3 | to_spout failed: tipped 84 deg | cup bottom 3 mm below the drip-tray top while sliding (12 mm clearance < pad + sag + dynamic dip) | slide 22 mm above the tray, then a straight 18 mm lower |
| flow_v4 | **to_spout succeeded: xy 5.4 mm, z +4.5 mm, tilt 3.4 deg, released, still** (diagonal 36.9 deg); press_one_cup failed: stroke unplannable from the reached wrist configuration | pre-press accepted without checking the stroke | pre-press accepted only if the stroke is plannable; rolled fallbacks |
| flow_v5 | grasp failed: J3 stalled ~200 deg short after an RRT approach | arm blocked, executed on regardless | attempt now fails with TrackingError (> 3 deg after the hold) |

![flow_v1](../assets/datagen/flow_attempts/flow_v1_slide_in_tip_sheet.jpg)

The full make_coffee chain (spout, press, brew wait, handover, tray) has **never** completed. The scope then changed to the
D00864 cup (section 3); the spout stage has not been re-run with it.

## 3. PalatialSim D00864 to-go cup: open cup + separate lid + empty/half/full

Pinned source: `PalatialSim/palatial-nv-asset-library@69a87329036cec0440403351c12230970c4e67d8/D00864` ("To Go Cup", Palatial
Platforms, **CC-BY-4.0**), all 11 files match `D00864-manifest.json`; `D00864.usd` sha256 `0c8e415dfbd1cb52e5b8f428f6678cae7099296788f764db2fcef48bc6130f2c`.
The package is never modified; `tools/assets/d00864_derive.py` writes `D00864_derived/` next to it (relative references to the
pinned textures/material, no duplicate package). Config: `configs/assets/d00864.json`. Full numbers: [derived_report.json](../assets/cup_asset/derived_report.json).

**Native asset (inspected):** Z up, metres, kg; one rigid body, 20.0 g (explicit mass; density attr 600), COM z 62.4 mm,
static/dynamic friction 0.4/0.3, restitution 0.1; visual = one scanned outer surface (54,897 points); colliders = 146 convex hulls of
a **closed** cup+lid solid. **The lid is fused and there is no interior**: as shipped it cannot be filled, and its collider would
fill the cup. The scan does separate the lid from the cup: between z 93.3 and 100.4 mm the lid flange (r 38.4-40.6 mm) hangs
around the cup's rolled bead (r 37.6 mm) with a groove open from below.

**Derived (measured unless marked assumed):**
- Paper cone r(z) = 0.09749 z + 0.02705 m (rms 0.017 mm, half-angle 5.57 deg); sleeve 1.14 mm thick, z 26.0-78.2 mm; recessed
  floor underside 9.45 mm; bead top (brim) 100.2 mm. Assumed: 0.4 mm paperboard wall.
- Interior: brim-full 292.8 ml (a 10 oz cup). **Full = brim - 10 mm (assumed serving fill line) = 252.2 ml**; **half = 50 % of
  that volume = 126.1 ml at 54.9 mm** (solved on the taper; half-height would be 45.1 mm above the floor and the wrong volume).
- Open cup collider: 160 wall slabs (base ring, paper, sleeve, upper paper, bead) + floor; nothing spans the mouth.
- Lid: separate rigid body (same frame as the cup = seated pose); flange colliders from the measured inner/outer radii per 0.5 mm
  (lead-in 39.5 mm at the bottom, 38.35-38.8 mm at the bead: radial clearance 0.8-1.2 mm) + a cap hull to a flat underside at the
  measured ceiling (100.4 mm). **Retention model: gravity slip fit; the scan has no snap undercut, so snap retention is not modelled.**
- Mass: package total 20 g kept, split by scanned area (assumed equal areal density): cup 16.06 g, lid 3.94 g.
- Liquid: **quasi-static rigid payload** (density 1000 kg/m3 assumed), visual coffee body + surface on the interior profile; no
  fluid simulation, no sloshing or spilling. Tilt/headspace are only a spill proxy (full: liquid reaches the brim at ~15.8 deg
  quasi-static tilt = atan(10 mm / 35.4 mm surface radius)).

| Variant | fillFraction | Liquid | Level | Headspace | Payload mass | Payload COM z | Principal inertia (kg m2) |
|---|---|---|---|---|---|---|---|
| empty | 0.0 | 0 ml | - | - | 16.06 g | 48.9 mm | 1.58e-05, 2.26e-05, 2.26e-05 |
| half | 0.5 | 126.1 ml | 54.9 mm | 45.3 mm | 142.16 g | 35.2 mm | 7.24e-05, 7.55e-05, 7.55e-05 |
| full | 1.0 | 252.2 ml | 90.2 mm | 10.0 mm | 268.26 g | 53.1 mm | 0.000144, 0.000221, 0.000221 |

Episodes record `meta.cup_asset` (id, revision, sha256, fill, fillFraction, ml, level, headspace, payload mass/COM/inertia,
liquid model, licence) and `meta.object_generation` (`pinned_scanned_asset_v1` vs `procedural_v0` for every earlier episode);
lid episodes add `meta.lid_asset` and per-step `lid_pose`, `lid_state`, `fill`, `acting_arm`.

### 3a. Fixture checks (no robot; lids SPAWNED, not manipulated) — `tools/assets/cup_asset_check.py`

- PhysX property query == config for empty/half/full and the lid (mass, COM, inertia to float precision).
- Standing 2 s: drift <= 0.02 mm, tilt <= 0.02 deg for all three; lid alone flat.
- Open interior: a 10 mm ball dropped into the empty cup rests 19.6 mm above the table (floor + r = 19.85 mm).
- Lid fit, lid spawned 5 mm above the seat with lateral offsets 0/1/2/3/4 mm: 4/5 seated (z -0.24..-0.5 mm, tilt <= 0.4 deg); the
  3 mm case hung on the bead (z +2.1 mm, tilt 3.7 deg).
- Lateral retention (cup kinematic): ramp 0.05 -> 2 N on the seated lid, max 2.4 mm displacement, not dislodged. Vertical
  retention is the lid weight only (0.039 N).

![renders](../assets/cup_asset/check_v1/render_cups_top.jpg)

*Empty, half, full (left to right), lids off: white interior to the floor; the coffee surface sits on the interior wall at 54.9 mm and
90.2 mm.* More: [side](../assets/cup_asset/check_v1/render_cups_side.jpg), [lid alone](../assets/cup_asset/check_v1/render_lid_alone.jpg),
[spawned fit row](../assets/cup_asset/check_v1/render_lid_fit_row.jpg), [seated close-up](../assets/cup_asset/check_v1/render_seated_closeup.jpg),
[report.json](../assets/cup_asset/check_v1/report.json).

### 3b. Robot lift/hold (arm A, side grasp on the sleeve at 75 mm, lift 50 mm, hold 3 s, put back): 3/3, one trial each

`collect.py --task cup_place --variant make_coffee --indices 1-1 --diagnostic lift_hold --fill <f>`; empty ran first as the baseline.
Friction is the asset's (0.4/0.3); nothing was tuned.

| Fill | Payload | Rise | Max slip in grasp (hold) | Tilt at lift / end of hold | Re-placed xy error | Result |
|---|---|---|---|---|---|---|
| empty | 16.1 g | 48.8 mm | 0.02 mm | 2.34 / 2.34 deg | 5.8 mm | pass |
| half | 142.2 g | 49.8 mm | 0.01 mm | 0.8 / 0.8 deg | 1.5 mm | pass |
| full | 268.3 g | 48.2 mm | 0.35 mm | 4.81 / 4.76 deg | 5.8 mm | pass |

All three pass `validate_episode` (v1, no errors). The full cup's 4.8 deg hold tilt is the closest to the 5 deg diagnostic limit
(spill proxy margin to ~15.8 deg). Contact sheets: [empty](../assets/cup_asset/lift_hold_v1/lift_hold_empty_sheet.jpg),
[half](../assets/cup_asset/lift_hold_v1/lift_hold_half_sheet.jpg), [full](../assets/cup_asset/lift_hold_v1/lift_hold_full_sheet.jpg)
(left wrist shows the coffee surface inside the open cup during approach; bird-eye shows arm A lifting next to the mat).

### 3c. Lid closure by arm B: NOT working yet (7 attempts, 0 lids lifted)

`collect.py --task cup_place --variant handover_to_tray --indices 0-0 --lid-only` (full cup at the handover spot, lid staged on the
table by the sampler on its own rng stream). The stage is implemented (`run_lid_close`: dome grasp, carry, align lid frame to the
measured cup frame 1 mm above the seat, release, retreat, verify seated right after release AND after 1.5 s with both grippers away;
no attachment/weld/teleport) but never got past the grasp:

| Run | Grasp TCP height (above lid base) | Outcome | Finding |
|---|---|---|---|
| lid_v1 | +12.5 mm | closed on air | the xArm TCP is 10 mm BEYOND the fingertips (finger collision z 95-162 mm vs TCP 172 mm in the gripper base frame) |
| lid_v2 | -1 mm | lid pushed 6 cm | arm sagged ~4 mm more: tips struck the 7.2 mm-high flange |
| lid_v3 | +3 mm | stalled on the flange lip, popped out on lift | |
| lid_v4 | +7 mm | slipped out on lift | [frames](../assets/cup_asset/lid_attempts/lid_v4_grasp_sheet.jpg) |
| lid_v5, v6 | -1 mm + measured-TCP height correction (gain 2) | lid ejected by PhysX depenetration (reported first as "carry unplannable") | overshoot to 3 mm below target |
| lid_v7 | -1 mm + correction (gain 1) | ejected; now detected as such | TCP also 4.7 mm off laterally; the dome band (~9 mm) and the 0.8-1.2 mm flange clearance need ~1 mm accuracy the simulated arm does not deliver |

**Full serving success (open-cup fill, lid closed by arm B, tray) has not been achieved.** Next: correct x/y/z from the measured TCP at a
contact-free pre-grasp height before descending; compare an outside-the-flange grasp (81.2 mm flange vs 89 mm opening, tips in the
0-7.2 mm band); examine the simulated drive gains that cause the 2-6 mm sag.

## 4. Base-casting rear overhang (measured; geometry NOT moved, user decision pending)

`tools/envs/measure_base_overhang.py` (pure pxr): the earlier 18.1 mm came from `check_station_reach.py` looking for
`<arm>/link_base`, falling back to the arm root and bounding gripper/world prims. The casting meshes are
`world/visuals/link_base` and `world/collisions/link_base`. Transformed mesh points, bases (+-0.45, 0.387), yaw -60/-120 deg,
table back edge y = 0.455 m:

| | Visual casting | Collision casting (incl. rear connector lobe) | Collision, lowest 2 cm (table contact) |
|---|---|---|---|
| left | -5.0 mm (inside) | 21.6 mm | 18.9 mm |
| right | -5.0 mm (inside) | 10.5 mm | 6.1 mm |

18.1 mm is exactly the transformed-AABB value of the round visual casting (an AABB artifact of the yaw). The UFactory mounting plate
(185 x 136 mm) is not in the USD: 0 mm overhang if axis-aligned, 46.1 mm if yawed with the arm (analytic; plate orientation on the
bench unknown). ![top view](../assets/coffee_station/base_overhang/top_view.png) [report](../assets/coffee_station/base_overhang/report.json)

## Not verified / open
- Every result above is a single trial; no yield estimate.
- D00864 has not been run through the spout stage (open cup 100.2 mm tall: ~12 mm under the portafilter at the 22 mm slide
  clearance, ~2 mm after planner padding) or the brew stage; fill changes during an episode are not implemented (variants are
  per episode).
- Lid closure, closure stability under carry, the tray stage with a lidded cup (side-grasp `run_side_place` written, never run).
- Collision/visual split, wall thickness, fill line and mass split are documented assumptions; snap retention not modelled.

## 5. Round 2 (coordinator package 2026-11-12): sphere cap, lid grasp analysis, bounded lid trials

### 5a. Attached-object sphere cap (offline + GPU)
`crossbot/datagen/curobo_service.py::attach_capped` requests `num_spheres` <= the `attached_object` link's slots (16), retries
12/8/4 if a fit still overflows, and fails closed (cuRobo checks the slot count before disabling the obstacle, so a failed fit
leaves the world unchanged); `plan_pose` replies `attach_info`. Unit tests: `tests/test_attach_sphere_cap.py`. GPU check
(`tools/datagen/attach_sphere_check.py`, in-process PlannerService on the Spark, 14 GiB scope, no Isaac, no motion; held
configuration from the full-cup lift/hold): [gpu_check.json](../assets/datagen/attach_sphere_cap/gpu_check.json)

| Held box | Dims | Auto fit (None) | Capped fit | Box-surface coverage | Max uncovered gap | 5 cm carry plan |
|---|---|---|---|---|---|---|
| d00864_open_cup | 80.1 x 80.1 x 105.2 mm | 6 | 9 (requested 16) | 98.1 % | 4.01 mm | yes |
| d00864_lidded_cup | 86.2 x 86.2 x 116.4 mm | 8 | 8 (requested 16) | 99.0 % | 3.65 mm | yes |
| d00864_lid | 86.2 x 86.2 x 23.1 mm | 9 | 11 (requested 16) | 99.8 % | 0.78 mm | yes |
| fallback_6x6x15 | 60.0 x 60.0 x 150.0 mm | 33 | 6 (requested 16) | 99.6 % | 2.15 mm | yes |

Auto fits are nondeterministic (the 6x6x15 cm box gave 22 then 33 spheres in two runs, the D00864 boxes 5-9): the
overflow is real. Capped fits stay within the 5 mm world PAD. The shared :18733 service (datagen-pipeline d8c655b) does not
have the cap; the lid trials used a coffee-owned instance on :18735 from this branch (stopped afterwards).

### 5b. Lid grasp: analysis (`crossbot/datagen/lid.py`, `tests/test_lid_handling.py`)
Finger kinematics from the USD joints: the outer knuckle (pivot y 35.0 / z 59.1 mm, finger joint y 70.46 / z 101.14 mm,
L = 55.0 mm) moves the parallel fingers inward AND toward the tool tip while closing: **the tips descend 3.0 mm when closing
on the 81.2 mm flange, 6.2 mm on the 71 mm dome**. The normalized gripper value under a force-limited squeeze is not a width
(the 71 mm sleeve holds at g 0.455 = 22 deg; geometric contact is 11.4 deg), so an earlier reading of the lid_v3/v4 stalls as
flange contact was **wrong**: by geometry they were on the dome. Chosen: **outside the flange** (contact band 0-7.2 mm, no
inward taper below the 0.7 mm bulge); the dome has the larger geometric band but tapers inward and lid_v3/v4 popped out of it.
Pre-close tip band 6.2-8.1 mm above the lid base (covers the 3.0 mm arc and a measured 2.7 mm arm drop). Proprioceptive
correction: steady-state tracking offset measured at the contact-free pre-grasp, added to the insert target, then iterated
(command += remaining measured error); no close unless lateral <= 2.5 mm and tips inside the band. Simulated finger opening
89 mm vs the real gripper's 84 mm spec: the flange grasp (3.9 mm per side in sim) would have ~1.4 mm per side on hardware.

### 5c. Bounded lid trials: **0/5, stopped** (coordinator cap: at most 5, stop at the first verified closure)
`collect.py --task cup_place --variant handover_to_tray --indices 0-0 --lid-only --port 18735` (full cup at the handover spot,
lid staged), laptop slot laptop_isaac_1 (claimed after perception released it; released after).

| Trial | Change | Pre-close check (measured) | Outcome | Cause |
|---|---|---|---|---|
| lid_v8 | flange grasp + correction, tips 3.5 mm | lateral 0.29 mm, tips 3.54 mm | lid flicked out on lift | descending tips jammed into the table (stall at g 0.05); arm also sank 2.7 mm while closing |
| lid_v9 | geometric arc model, tips 7.2 mm | lateral 0.28, tips 7.16 | lid thrown 68 mm during the close | default close 0.9 rad/s with 0.06 rad lead into 1.2-1.9 mm flange slabs of a 3.9 g body (depenetration) |
| lid_v10 | slow close 0.25 rad/s, 0.02 rad lead | lateral 0.28, tips 7.16 | lid thrown on lift | the TCP kept sinking 5.6 mm after follow() returned; tips reached the table |
| lid_v11 | 1 s settle before the check | lateral 3.5, tips 0.57 | refused to close (tolerance) | correction loop re-commanded the uncorrected target (bug) |
| lid_v12 | steady-state offset + accumulating correction | **lateral 1.03 mm, tips 6.46 mm; close clean (lid moved <= 0.3 mm, drive stalled at flange contact, TCP drop 0.2 mm)** | lid shot out on lift and PhysX blew it away | every `follow(..., GRIPPER_CLOSED)` after the force-limited close jumped the drive target to fully closed: the pads squeezed the upward-narrowing flange and ejected the 3.9 g lid |

All five pass `validate_episode`; each records per-step `stage`, `acting_arm`, `fill`, `lid` (state + pose) and
`manifest.serving` with `lid_verified_after_release: false` (method `post_release_relative_pose_two_free_bodies`, release not
reached), `meta.requires_lid: true`. [report](../assets/cup_asset/lid_attempts/round2_report.json),
[lid_v12 frames](../assets/cup_asset/lid_attempts/lid_v12_grasp_sheet.jpg).

**Offline fix after the cap, not trialled:** `run_lid_close` now holds the force-limited gripper target (measured contact angle
+ 0.02 rad) for every motion while the lid is held (`g_hold`). Whether this lifts the lid is **unverified**. Step 4 (one
complete serving run) was **not** started because no lid closure succeeded. Mid-episode fill change during the brew is still
not implemented.

## 6. Round 3 (coordinator package 2026-11-12, second): g_hold tests, brew-time fill, lid trials 0/3

### 6a. Offline
- **g_hold:** `tests/test_lid_close_logic.py` runs the real `run_lid_close` from `collect.py` (taken by AST) against a fake world:
  after the force-limited close every lift/carry/align/seat motion holds the force-limited target and the lid ends
  verified; mutating the lift or the carry back to `GRIPPER_CLOSED` makes the stage fail (both mutants caught).
- **Brew-time fill:** `crossbot/datagen/fill.py` (payload = shell + liquid at a fraction; empty/half/full reproduce the baked
  variants to 2e-5 kg / 2e-5 m / 2e-7 kg m2; level solved on the taper). The derive tool adds a `dynamic` fill variant (empty
  payload + 20 hidden level meshes at 5 % steps, levels equal to `fill.level_for_fraction`). `make_coffee` spawns the cup
  `dynamic`; `Episode.update_brew_fill` raises the fill linearly with brew progress to the usable full volume (**assumption**:
  the station model has no brew volume) only while the cup stands upright within 15 mm / 10 mm of the outlet target, rewriting
  the cup MassAPI and the visible level; per step `fill.source = sim_payload_brew_ramp`; `wait_brew` fails if the cup did not
  fill. Tests: `tests/test_fill_dynamic.py`, `tests/test_brew_fill_episode.py` (real methods on a pxr stage with the derived USD).
- **PhysX check** (`tools/assets/brew_fill_check.py`, fixture, no robot): 21 fill steps 0 -> 1 during simulation; the PhysX
  property query returns the written mass and COM at every step (0.016057 -> 0.142157 -> 0.268257 kg, COM z 48.9 -> 35.24 ->
  53.07 mm), cup drift 0.0 mm. [report](../assets/cup_asset/brew_fill_check_v1/report.json),
  ![fill 50 % / 100 %](../assets/cup_asset/brew_fill_check_v1/top_fill_050_100.jpg)

### 6b. Two defects found during the round (both fixed, documented)
1. **Lid top collider:** the single cap hull (dome points + a 40.5 mm ring at the ceiling) made the 11 deg dome a **32 deg cone**
   in physics (what lid_v3/v4 met). Now a flat ceiling slab + a dome hull (scanned dome points + foot ring): dome 35.1 -> 34.1 mm
   over 8.5-16.5 mm (~7 deg). Lid solver iterations 32/4 and maxDepenetrationVelocity 0.1 m/s (stability for a 3.9 g body).
   Spawned fit re-check: 5/5 seated (was 4/5), lateral retention to 2 N unchanged ([check_v2](../assets/cup_asset/check_v2/report.json)).
   The grasp choice is now the smallest contact taper with positive margins: **dome** (7 deg) over flange (17-45 deg above its bulge).
2. **Attached-object frame (datagen planner, since #31):** cuRobo 0.9 writes fitted sphere centres unchanged as link-local
   coordinates when `world_objects_pose_offset` is None; the centres are in the planning frame, so held-object spheres sat
   ~0.5 m from the gripper (lid_v14 state: under the table, every attached carry unplannable, status None). `attach_capped`
   now passes the planning-frame pose; in-process probe: spheres surround the lid and the carry plans. **Every earlier
   attached carry (cup to spout, tray) was collision-checked with misplaced spheres.** The shared :18733 still has the bug.

### 6c. Bounded lid trials: **0/3, stopped** (cap 3; laptop_isaac_1 claimed after perception released it, released after)

| Trial | Setup | Result | Cause |
|---|---|---|---|
| lid_v13 | flange grasp + g_hold | grip target held at 0.15 (no full close), but the lid squirted up 49 mm / tilted 40 deg in the first lift frame | flange contact above the bulge is a 17-45 deg taper; fake-test-level fix confirmed held grip, not enough |
| lid_v14 | collider fix, dome grasp, lead 0.01 | **first lid lift: 53.2 mm, held**; carry unplannable for all yaws | attached-object frame bug (6b.2) |
| lid_v15 | + attach-frame fix | lifted 53.2 mm, carry planned and started; lid tilt grew 0.7 -> 3.4 deg as the arm accelerated laterally (~0.5 m/s, tracking error 6.9 deg), then the lid rotated out of the two-point dome pinch and was thrown (PhysX blow-up despite the 0.1 m/s depenetration cap) | low pinch force (0.01 rad lead) + two narrow contacts allow rotation about the finger axis under carry acceleration; untimed carry trajectory |

All three pass `validate_episode`; `manifest.serving.lid_verified_after_release = false` (release not reached).
[round3 report](../assets/cup_asset/lid_attempts/round3_report.json), [lid_v15 carry frames](../assets/cup_asset/lid_attempts/lid_v15_carry_sheet.jpg)
(right wrist: the black lid stays centred between the fingers through lift and the start of the carry; the cup enters the view at
step 105; at 108 the lid is gone).

**Not done:** no lid closure, therefore no complete serving run (step 4 gated). Untried next options: a slower, time-scaled
carry (bounded acceleration) with a larger hold lead (e.g. 0.03 rad) now that the lid lifts; contact patches wider than the
current two lines; making the maxDepenetrationVelocity cap actually apply (the v15 blow-up shows it did not bound the escape).

## 7. Round 4 (coordinator package 2026-11-12, third): first verified lid closure; serving run failed at the spout

### 7a. GPU-overlap screen (laptop GPU rule, 07:40)
Round-3 Isaac logs (brew_check_v1, asset_check_v2, lid_v13-v15, 07:28-07:41) contain **no** GPU out-of-memory, Vulkan or
device-lost lines (the only "OOM" matches were the extension name `omni.kit.widget.zoombar`); error lines are the same two
baseline physics-schema messages as in pre-overlap runs (lid_v8, 06:22). A second laptop Isaac (Go2, slot 2) was probably
running during brew_check_v1/lid_v13 (one kit process present before my launch at ~07:28). Rule result: no frames or runs
voided. Round-4 launches were made only with the laptop GPU idle (nvidia-smi 14 MiB, no kit process).

### 7b. Offline (tests: test_lid_handling.py, test_lid_close_logic.py, test_datagen_serving.py, test_d00864_physx_schemas.py)
- **Carry limits** from the lid_v15 trace: the lid stayed at 1.1-1.2 deg to the tool axis up to v_xy 0.46 m/s, a_xy 2.5 m/s2
  and 33 deg/s tool rotation, and escaped in the frame with 0.56 m/s and 69 deg/s. `CARRY_LIMITS` v 0.15 m/s, a 0.5 m/s2,
  10 deg/s; `held_follow` time-scales every held motion uniformly from the planner FK.
- **Hold lead** bounded from lid_v13 (wedge push N tan(taper) <= 50 % of v13's at >= 17 deg): <= 0.0249 rad on the 7 deg
  dome; used 0.02 rad (lid_v15: 0.01) on top of the measured contact angle.
- **Lid staging**: 0.11-0.15 m from the handover spot, -60..0 deg from +x (arm B side, off the cup's path from the spout);
  73/73 sampled scenes, median 0.13 m (was 0.17 m).
- **Why maxDepenetrationVelocity did not apply:** the derive tool authored `physxRigidBody:*`, `physxCollision:*` and
  `physxMaterial:*` attributes without applying `PhysxRigidBodyAPI` / `PhysxCollisionAPI` / `PhysxMaterialAPI` (usd-core has
  no PhysxSchema), so PhysX ignored them in rounds 1-3. Fixture `tools/assets/lid_depen_check.py` (lid 4 mm in a table):
  with the API applied the overlap resolved at <= 0.85 mm per frame (the 0.1 m/s cap); with the token removed it resolved
  within the first frame. [report](../assets/cup_asset/round4/lid_depen_check_v1.json)
- **But applying the overrides broke the fit** (spawned-lid fixture, [A/B](../assets/cup_asset/round4/physx_override_ab.json)):
  all APIs + cap 0.1 m/s 0/5 seated (lids embedded 3.8-6 mm in the rim); without collision offsets 0/5; without the cap
  (32/4 iterations) 2/5; cap 1.0 m/s only 4/5 but dislodged at 0.2 N lateral; **no overrides (round-3 physics) 5/5, no
  dislodge to 2 N** (identical numbers to check_v2). The thin-slab rim/flange colliders rely on depenetration, so the cap
  weakens the contact. **The derived assets now author no PhysX overrides** (`MAX_DEPEN_VEL = None`; the tool applies the
  API whenever one is set, and a test checks no physx attribute is authored without its API).

### 7c. Lid trials: **1 of 1, stopped at the first verified closure** (cap 3)
`lid_v16` (`--variant handover_to_tray --indices 0-0 --lid-only`, full cup at the handover spot, lid staged 0.13 m away):

| | |
|---|---|
| pre-grasp offset (steady state) | (-1.6, -1.9, +4.5) mm; insert check lateral 1.23 mm, tips 16.4 mm (band 14.3-21.2) |
| close / hold | TCP drop 0.5 mm; hold target held (g 0.297 = contact + 0.02 rad) |
| lift / carry | lid rose 54.7 mm; time scaling s = 2.1 / 4.5 / 2.1 / 1.8 (lift, carry, align, seat), scaled peaks <= 0.15 m/s, <= 0.5 m/s2, <= 9.1 deg/s; carry plan with the 9-sphere attached lid (16 slots) |
| align | lid over cup at 15 mm: xy 0.47 mm, tilt 0.44 deg |
| seat (before release) | z +1.41 mm, xy 5.48 mm, tilt 3.88 deg (pressed off-centre on descent) |
| **after release (gravity, lead-in)** | **z -0.19 mm, xy 1.48 mm, tilt 0.62 deg** (tolerance 1 / 1.5 mm / 3 deg) |
| **after 1.5 s, both grippers >= 57.8 mm away** | **identical, drift 0.0 mm**; cup moved 0.02 mm during release, tilt 0.01 deg |

`manifest.serving.lid_verified_after_release = true` (method `post_release_relative_pose_two_free_bodies`; no weld, joint,
attachment or teleport; privileged poses; gravity slip fit, no snap). `validate_episode` ok (224 steps; warning: step-interval
jitter). Note: xy 1.48 mm is **just inside** the 1.5 mm tolerance; the lid self-centred on the flange lead-in after release.
![lid_v16](../assets/cup_asset/round4/lid_v16/contact_sheet.jpg)

### 7d. One complete serving run: **failed at the first stage**
`serve_v1` (`--variant make_coffee --indices 1-1`, open empty D00864 in the `dynamic` fill variant, lid staged, one attempt):
- pick: grasped (side grasp, 75 mm);
- **to_spout: failed - "plan slide in: None"** after both diagonal mixes. With the attached-object frame fixed, the held cup is
  now really checked against the station: the capped sphere fit of the 80 x 80 x 105 mm cup box uses a few large spheres
  (largest r ~ 68 mm in the round-2 GPU check), which very likely overhang the cup top (inference; the spheres of this plan
  were not dumped); the free height above the cup in the slot is ~12 mm minus the 5 mm world padding. The earlier successful slide (flow_v4) was planned with misplaced spheres.
- **the carry before it inverted the cup**: tilt 9 -> 169-179 deg -> 2.3 deg over ~6 s (up to z 1.235 m) with no upright
  constraint on the carry plan. The cup was empty, so nothing was lost here, but a filled cup would spill: cup carries need an
  orientation constraint.
- press, brew (rising fill), handover, lid: **not reached**. `fill` stayed 0.0 (source `sim_payload_variant` until the brew),
  lid_state `staged`, `manifest.serving.lid_verified_after_release = false` (release not reached), `validate_episode` ok.
![serve_v1](../assets/cup_asset/round4/serve_v1/contact_sheet.jpg)

**Next (not done):** a tight held-cup collision model (axis-stacked spheres sized to the measured profile instead of the generic
capped fit), an upright constraint for cup carries, then the serving run again; the slot clearance itself (12 mm) may need the
slide height/step revisited.

## 8. Round 5 (coordinator package 2026-11-12, fourth): offline only (no Isaac)

All planning numbers below come from `tools/datagen/offline_serve_check.py`: the serve_v1 states (recorded joints and cup
pose, scene from meta.json) replayed against an **in-process** cuRobo `PlannerService` on the Spark (14 GiB scope, no swap,
shared :18733 untouched). Evidence: `docs/assets/cup_asset/round5/offline_serve_check_{default,slot_pad3,slots32}.json`.

### 8a. Held-cup collision model (`crossbot/datagen/held_spheres.py`)
- **Generic fit actually attached** (dumped from the planner): 9 spheres, one of r 63.7 mm; overshoots the brim by 28.6 mm
  and the base by 14.2 mm. With the attach frame fixed this cannot pass under the portafilter.
- **Measured-profile model, 16 slots** (5 axis spheres sized to the paper cone + an 11-sphere rim ring, found by search
  against the measured outer profile): every surface point within **2.42 mm** of the union (below the 5 mm world padding),
  overshoot top **6.0** / base **12.1** / radial **4.6 mm**. Attached via `attach_explicit` (caller-supplied spheres,
  named obstacle disabled as in cuRobo's attach).
- **Proposal, 32 slots** (`LAYOUT_32`, needs `extra_collision_spheres attached_object: 32` in the robot config, NOT
  changed): 30 spheres, uncovered 2.46 mm, overshoot top **3.0** / base **4.0 mm**.
![spheres](../assets/cup_asset/round5/held_cup_spheres.png)

### 8b. Three planner defects found while proving the slide (all fixed, tests)
1. **`plan_waypoints` never checked the held object:** `attached_object` is in the config's `grasp_contact_link_names`,
   so disabling the finger contacts for straight segments also disabled the cup/lid collision. Probe: with the cup attached,
   slides to targets 20 mm inside the machine body and 30 mm inside the drip tray returned success. Now excluded when an
   object is attached. Every earlier slide/lower/align/seat with an attached object (incl. the lid_v16 align/seat) was
   planned without held-object collision checking.
2. **Other-arm spheres included the planning arm's attachment:** both arms share one kinematic model, so after a plan with
   a held object, `spheres(other, q)` returned phantom held-object spheres at the other arm's TCP (with 32 slots it
   overflowed the 160-cuboid world cache). The attached link is now excluded.
3. **Independent held-object clearance gate** (`held_clearance`, `_held_gate`): the held spheres are carried rigidly with
   the planned tool poses and checked against the (padded, per-obstacle `pad_scale`) boxes; penetration refuses the plan
   (`held_clearance_violation`). The plan output reports `held_clearance_mm`.

### 8c. Slide-in under the spout: the target, not only the model
- The outlet is **36.8 mm** in front of the machine-body block; the D00864 rim radius is **37.6 mm**. At serve_v1's target
  (cup axis on the outlet) the **true cup surface is 3.9-4.2 mm inside the body block**: that target is infeasible for this
  cup whatever the sphere model.
- New target for the profile model (`SPOUT_PROFILE`): **14 mm out from the body** along the machine's facing direction and
  **20 mm above the tray** (was 22). The outlet is then 14 mm off the cup axis, 22 mm inside the 36.1 mm inner rim (fill
  gate `xy_tol` 22 mm). The vertical room between drip tray and handle is 134 mm: cup 100.2 + model overshoot 18.1 + 2 x 5
  padding leaves **5.7 mm**, so the 16-slot model passes with ~1.8 mm (top) / 2.1 mm (bottom) to the padded boxes.

| variant | slide at profile target (5 plans) | gate (padded) | model vs unpadded | **true cup vs unpadded** | slide after the upright carry |
|---|---|---|---|---|---|
| 16 slots, 5 mm padding (repo default) | **0/5** | - | - | - | 0/3 |
| 16 slots, machine boxes padded 3 mm | 5/5 | +0.13..+0.32 mm (3 mm pad) | +3.3..+3.4 mm | **9.8..10.3 mm** (machine body) | 3/3 (gate +0.18..+0.21) |
| 32 slots (proposal), 5 mm padding | 5/5 | **+2.63 mm** | +7.6..+8.1 mm | **9.8..10.3 mm** (machine body) | 3/3 (gate +2.63) |
| any model, serve_v1 target | 0/5 each | | | **-3.9..-4.2 mm** (into the body) | |

**Real clearance margin** at the new target: the cup's paper surface stays **9.8-10.3 mm** from the unpadded machine body,
12.4 mm below the handle and 18 mm above the plinth (static check at the target; along the planned path the minimum is the
same 9.8 mm). With the 16-slot model and full padding cuRobo does not find the 1.8 mm corridor (0/5); it needs either
the 32-slot model (clean margins at full padding) or 3 mm padding on the machine boxes (thin margins). **Decision needed.**

### 8d. Upright constraint
cuRobo 0.9 has no path orientation cost (no PoseCostMetric), so: the service measures the held object's tilt along every
planned path (FK, object up-axis fixed in the tool frame) and refuses paths over **15 deg** (`upright_violation`);
`carry_plan` then tries straight Cartesian chains at the goal orientation (direct; up-across-down at +2 / +5 cm).
`TiltGuard` aborts the attempt at runtime if the measured cup tilt exceeds **20 deg** between carry start and release.
Offline on the serve_v1 carry (start of the recorded carry -> pre-slot pose):
- free-space plans, tilt measured only: **max tilt 26.8 / 95.2 / 177.1 deg** (default run), 163.2 / 55.2 / 135.4,
  154.5 / 92.2 / 148.6 (the recorded carry reached 178.8 deg);
- with the upright check: one default run found a free-space plan at **3.1 deg** (accepted); the other two were refused
  (77.6 and 85.3 deg) and the Cartesian up-across-down chain planned at **max 2.4 / 2.6 deg**, held clearance 22.3 / 21.5 mm.
Tests: `tests/test_held_cup_model.py` (model metrics, upright maths, guard, `carry_plan` fallback order, service check).

### 8e. lid_v16 margin
The verifier's xy is measured at the shared frame **origin** (cup base, 96.5 mm below the seat). lid_v16 after 1.5 s:
origin xy 1.48 mm, tilt 0.62 deg; at the flange/bead plane the lid axis is **0.19 mm** from the cup axis (dz -0.20 mm).
96.5 mm x sin 0.62 deg = 1.04 mm: the "thin margin" is the tilt lever, not off-centre seating. During release the origin
xy moved 0.68 -> 1.17 -> 1.76 -> 1.48 mm while the seat-plane value stayed 0.19-0.20 mm. Spawned seats (check_v7): origin
offsets 0.25-0.72 mm at tilt 0.04-0.26 deg, z -0.64..-0.83 mm, y bias +0.3 mm (collider asymmetry). Not systematic beyond
that; a single trial cannot show repeatability. `lid.seat_plane_offset` now records the seat-plane numbers next to the
unchanged verifier metric (`seat_plane_after_1p5s_mm`); lid_v16 stays verified under the original pre-set metric.

**Proposed (not run) lid repeatability check:** pre-registered before launch; `--task cup_place --variant
handover_to_tray --indices 0-4 --max-attempts 1 --lid-only` (5 distinct scenes, staged lids 0.11-0.15 m away), one batch,
no retries or reruns, laptop_isaac_1 with exclusive GPU, own planner :18735 with the fixed service (attached object
checked in straight segments). Report for each trial: verified closure under the existing metric (origin xy <= 1.5 mm,
z <= 1 mm, tilt <= 3 deg, after release and after 1.5 s, grippers >= 30 mm away, cup tilt < 5 deg) and the seat-plane
xy/dz alongside; lift height, time-scaling factors, held clearance per held segment, failure stage. Summary k/5 with all
values; >= 4/5 would justify the lid in a serving run, fewer = not reliable (no tolerance change after the fact).
Wall time about 6 min of GPU.


## 9. Round 6 (offline, 2026-11-12): review 4fa8561 blockers

Independent review `/workspace/crossbot/reviews/coffee_4fa8561.md`; coordinator decision: 32 attached-object slots at full 5 mm
padding. Offline only: in-process cuRobo on the Spark (14 GiB scope, no swap), no Isaac, no shared :18733 restart.

**Capacity (blocker 3).** `tools/datagen/make_planning_config.py` now writes `attached_object: 32` (regenerated yml differs in
that one line). `curobo_service.ATTACH_SLOTS_DEFAULT` is read from the generated config; the service reports the live count
(`attach_slots`), and the collector picks the held-cup layout from it (`held_spheres.layout_for_slots`: 30-sphere profile at
32 slots, 16 at 16-29, refuse below). Cuboid cache 160 -> 256 (other arm's held object now added as obstacles).
`tests/test_held_segments.py::test_attach_slot_capacity_is_consistent`.

**Fingers checked in held segments (blocker 1).** With an object attached, `plan_waypoints` disables nothing: the fingers only
need relief against the held object, which the robot config's `self_collision_ignore` gives. The released slide-out from the
spout also plans with the fingers enabled plus the gripper gate (`check_gripper=True`).

**Held object on every held move (blocker 2).** Spout lower, all place descents (generic place, spout->handover, side place,
lift-hold diagnostic), lid lift, carry, align and seat now pass the held model. The intended contact at the end of a descent
is passed as `attach["support"]` (detected geometrically by `collect.support_under`: boxes whose top is within 6 mm of the
place height under the place xy, e.g. drip tray + plinth, table, tray; the cup under a lid seat). Supports are left out of
cuRobo's world and of the held-object gate; the gripper is still gated against them (unpadded, see below). Held cup moves are
time-scaled like the lid (<= 0.15 m/s, 0.5 m/s^2, 10 deg/s). `test_every_held_plan_passes_the_held_object` walks every
function in source order (held after `_side_pick`/a closing `ep.grip`, until an opening `ep.grip`; `run_press` closes into a
fist with nothing held) and fails if any plan call in a held phase has no held object; two mutations (spout lower, lid seat)
are caught.

**Gate (review non-blocking 1-2).** `curobo_service._held_gate` now checks the whole path densified (joint-linear) until no
checked sphere moves more than 1 mm between samples, and passes only if `certified = min - step/2 >= 0` (the box distance
field is 1-Lipschitz). It checks the held object (rigid with the tool) against padded boxes except the supports, the other
arm's spheres and the other arm's held object; and the gripper link spheres (fingers, knuckles, gripper base at the planning
lock, i.e. widest) against padded boxes, the other arm, and the supports UNPADDED (fingers legitimately come within the
5 mm planning margin of the surface they place onto, but must not enter it). Reports padded and unpadded minima.

**Spout target re-solved with fingers checked.** `tools/datagen/offline_spout_solve.py` from serve_v1's start state: side
grasp + lift (plan_grasp), upright carry, slide, lower, released slide-out, for mixes (0.8,0.6)/(0.7,0.71) x wrist spread
0/-10/+10 x target 14/17/20 mm out x 0/4/8 mm away from the wand (outlet within 22 mm of the cup axis). Independent
clearances: gripper spheres and the real gripper COLLISION MESHES (URDF FK, `tools/datagen/urdf_fk.py`, matches the planner
TCP to 4e-8 m; drive at the planning lock 0.05 rad and at the recorded serve_v1 carry grip 0.39 rad, assuming norm x 0.85)
to the unpadded steam wand, and the true cup surface to unpadded boxes. Results `docs/assets/cup_asset/round6/spout_solve.json`.

| (mix, spread) target out / away | slide | gripper gate certified (padded) | gripper spheres to wand (unpadded) | gripper meshes to wand |
|---|---|---|---|---|
| (0.8,0.6) 0 deg, 14 / 0 mm (round-5 target) | refused | -0.19 mm (wand) | 7.34 mm | 16.35 mm |
| **(0.8,0.6) 0 deg, 14 / 4 mm (chosen)** | ok, lower ok, slide-out ok | 3.08-3.09 mm (wand) | 10.51 mm | 17.44-19.54 mm |
| (0.7,0.71) -10 deg, 14 / 4 mm | ok | 3.59-3.62 | 10.25 (handle) | 17.98-20.14 |
| (0.7,0.71) +10 deg, any | carry ok, slide unplannable | | | |

Chosen: `SPOUT_PROFILE = {drop 20 mm, away 14 mm, lateral_away_from_wand 4 mm}` (sign from the wand obstacle), the collector's
first candidate. Held cup certified 4.97 mm (machine body); true cup surface 13.1 mm from the unpadded body in the slide and
3.1 mm above the plinth at the lower end (support). Outlet 14.6 mm off the cup axis (< 22 mm fill gate). The review's
"left finger 1.9-3.6 mm inside the wand" was the old configuration with fingers disabled; with the fingers enabled cuRobo
keeps them out and the gate certifies it. Sphere model, one recorded start state, offline: not a physical result.

**Lid with the held lid checked.** The cuRobo auto box fit (8-9 spheres) overshoots below the lid; at the old 15 mm align
height the skirt is only 0.6 mm above the padded cup box, so align was unplannable (0/3, cuRobo) and the seat was refused by the
gripper gate (0/3, -3.9 mm vs the padded cup). Now: explicit 32-sphere lid model (`held_spheres.lid_spheres`, fitted to the lid
mesh: skirt outer/bottom uncovered <= 3.53 mm at the sharp bottom corner, top <= 3.81 mm, nothing below the skirt), align at
22 mm (`LID_ALIGN_ABOVE_M`), seat with the cup as support. `tools/datagen/offline_lid_check.py` on lid_v16's recorded states:
lift 3/3 (gripper certified 3.82 mm, cup), carry 3/3 (held 9.58), align 3/3 (held 7.0 vs cup), seat 3/3 (gripper 2.25 mm to
the unpadded cup box, certified 1.78). `docs/assets/cup_asset/round6/lid_check*.json`. The 22 mm align is untested
physically (lid_v16 aligned at 15 mm).

**Spill PROXY limits (review non-blocking 5).** `fill.spill_limits`: proxy = atan(headspace / inner brim radius); carry
acceleration bounded at 0.5 m/s^2 -> free-surface tilt atan(a/g) = 2.92 deg; planned limit = proxy - 2.92 - 3 deg margin,
runtime abort = proxy - 2.92 - 1 deg, both capped at the empty-cup 15/20 deg. Full (10 mm headspace): proxy 15.35, plan 9.44,
abort 11.44 deg; <= 0.9 fill: 15/20. TiltGuard's limit follows the live fill. Quasi-static PROXY with an acceleration budget,
not spill-safe; no fluid simulation.

**Not changed:** base geometry; shared :18733 (still lacks every round-5/6 fix); tolerances of past runs.


## 10. Round 7 offline (2026-11-12): review 8b3ec64 F1-F3

Review `/workspace/crossbot/reviews/coffee_8b3ec64.md`. Offline only (in-process cuRobo on the Spark, 14 GiB scope, no
swap); no Isaac, no shared service restart, no geometry change.

**F1, bounded intended contact.** A held segment may declare a support only with an explicit contact spec, validated by
the planner service (`curobo_service.validate_contact`):
- identity whitelist `SUPPORT_KINDS` (table, tray, machine_drip_tray, machine_base_plinth = place; cup = lid_seat); a steam
  wand, an unknown name, a tilted box, a kind mismatch, a missing band/containment, or a band allowing more than 1 mm
  below the support top are refused (`invalid_support`) before the world is touched;
- the support stays in cuRobo's world for every link with only its top lowered by the band (`trimmed_support`, 15 mm
  place, 18 mm lid seat); it is never removed;
- gate (`contact_check`): the held object may overlap the padded full support only while its reference point is inside
  the vertical band, never below `ref_min_z`, and only with lateral containment (place: base centre inside the support
  footprint shrunk by 10 mm; lid seat: lid base within 1.5 mm of the tilt-aware cup rim centre); the gripper is gated
  against the support unpadded.
- Collector: `place_contact` / `held_on` (cup descents, lid lift off the table) and `lid_held("seat")`; the penetration
  tolerance is 1 mm (resting contact: lid_v16's lid rests 0.76 mm below the table top).

GPU probes (`docs/assets/cup_asset/round7/`, `tests/test_gpu_contact_probes.py`, opt-in, 2/2 passed in a 14 GiB scope):

| probe | result |
|---|---|
| spout lower, nominal (positive) | plans; contact 13 overlap samples, 0 violations, base 4.1 mm above the top |
| cup lowered 10 mm into the tray (negative) | refused (cuRobo, trimmed tray; the gate's own refusal is unit-tested) |
| steam wand declared as support (negative) | refused: `invalid_support` (not whitelisted) |
| lid lift off the table (positive) | 3/3 plans; contact 13 overlap samples, 0 violations |
| lid seat from the align-end state (positive) | 3/3 plans; lateral max 1.08 mm, 0 violations |
| lid seat 15 mm off-centre (negative) | 0/3: `contact_violation` (lateral containment) |
| lid seat 10 mm too deep (negative) | 0/3 (cuRobo, trimmed cup) |

lid_v16's first `lid_seat` row carries a one-frame 2.3 mm lateral transient of the lid pose (0.91 mm before, 0.97 mm
after); the positive control plans from the align-end state, as the collector does.

**F2.** `PREREG_COFFEE_ROUND7.md` revision 2: five lid trials first; serving only if >= 4/5; otherwise STOP (no partial
serving run); one attempt per case, frozen thresholds; contact rules and acceleration validity pre-registered.

**F3.** `tests/test_planner_gate_stubs.py` (stub planner, no GPU) + collector tests: all seven reviewer-surviving mutants
are killed (fingers off with attach, support empties the world, no gripper-support gate, coarse densification, other held
object ignored in world and in gate, held-vs-other-arm dropped, tilt every 5th sample; `/tmp/coffee_mut7.py`, 8/8).
`densify_path` is factored out and tested.

**Other-arm held objects.** `ep.holding` records typed entries; `_other_held` models the cup (30-sphere profile) and the
lid (32-sphere model) at their live poses; any other held type raises (fail closed). The lid stage registers holding,
and every held plan call passes the other arm's held object (AST test).

**Measured acceleration.** `held_spheres.AccelMonitor`: held-cup acceleration from the simulated pose at 60 Hz while the
TiltGuard is active (second difference, 5-sample smoothed horizontal peak, raw and 3-D peaks, phase at peak), reported
per attempt as `held_cup_accel` with `spill_proxy_budget_valid` against 0.5 m/s^2. Reporting only; no spill-safe claim.
