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
