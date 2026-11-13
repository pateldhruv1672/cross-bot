# Cup reliability round 1 (open cup, lid parked): result

Branch `integration/cup-reliability` (from multitable 97f98a0 that recorded the failures; merged the reviewed
`integration/cup-spawn-height` 4e0fc03 and its cup-size base). Pre-registration: `PREREG.md` (rev 1 dc2513d, rev 2 190d40a).
**Verdict: bar NOT met. Held-out validation stopped under its stop rule after one layout (HL1): S1 0/5, S2 0/5, S3 0/5,
with executed TrackingErrors. Kinematic planning is largely fixed; the remaining failures are physical.**

## Step 1: failure analysis of the 45 multitable 1.00x attempts (Spark, CPU PhysX, real D00154 body in all 45)
Kinematic dry run of the REAL collector skill code with in-process cuRobo (`tools/datagen/kin_dryrun.py`; no physics):
36 of 43 failures reproduce without physics, i.e. planning/geometry.
| class | n | cause | category |
|---|---|---|---|
| retrieval reach-in / lift / slide-out refused | 16 | sampler spawned the cup at the outlet +-8 mm: its held model starts 9-16 mm inside the padded machine body (fingers 7-18 mm into wand/body) | (f/g) spawn geometry |
| lid lift "None" | 7 | lid grasp yaw put a knuckle 1-8 mm into the padded cup box; lift is planned with fingers enabled | (b/e) grasp choice, staging (PARKED) |
| tray descend/carry refused | 5+ | tray modelled as a SOLID 18 mm box while the goal is the 8 mm floor (goal 10 mm inside it); descend reused the pre-carry held model | (f) collision model + stale model bug |
| table->spout: no side grasp reachable | 6 | cup on the table where no slot-yaw side grasp is reachable (other yaws are) | (a/b) grasp candidate set |
| table->spout: slide-in refused | 7 | NOT reproduced kinematically: cup tilted 2-15 deg / shifted up to 9 mm in the grasp (physics) | (c) physical grasp quality |

## Changes (all padding/sphere fidelity/finger-held-other-arm checks/bands/tolerances/verifiers unchanged)
1. table->spout: grasp at any reachable yaw, tool re-yaws about the vertical during the carry (slot yaw tried first).
2. retrieval: carry + descend to the handover planned together over placing yaws (no re-yaw first).
3. under-spout spawn v2 (distribution change): reviewed slot target (+14 mm out, 4 mm from wand) +-3 mm.
4. tray collision model = authored floor + 4 rims; tray descend uses the CURRENT held-cup pose.
5. open-cup tray skill `cup_place_open/handover_to_tray_open` (arm B; separate task block, existing job lists unchanged);
   `--open-cup` composed chain. Lid code kept, PARKED, not run or counted.
6. single-station D00154 stray physics scene / nested articulation root deactivated (as multitable).
7. Lid (parked, kept): grasp yaw ordered across the lid->cup direction + held-lift precheck.
Tests: `tests/test_cup_reliability.py` (stub planner running the real skill code) + existing suites.

## Dev (kinematic replay, not pooled with held-out)
Baseline replay: table->spout 9/15, retrieval 0/16, tray 0/14. With fixes (24-case subset that finished, retrieval on
spawn v2, tray as open cup): table->spout 7/8, retrieval 8/8, open tray 8/8 (same subset at baseline: 5/8, 0/8, 0/8).

## Held-out (laptop RTX 5080, GPU PhysX, single station, code 190d40a, layout HL1 (-0.648, 0.034, -10.9), fill empty)
| skill | result | failures |
|---|---|---|
| S1 table_to_spout (idx 40-44) | 0/5 | 2 placed but cup ended 39 / 141 mm off, tilt ~10 deg (slid/tipped on the drip tray); 2 slide-in refused after in-hand shift; 1 carry refused |
| S2 spout_to_handover (idx 40-44) | 0/5 | cup already lying on its side at record start in 4/5 (tilt 26-86 deg): INVALID resets; 2 grasp-slip, 2 TrackingError (128 / 219 deg, arm approaching a fallen cup), 1 slide-out refused |
| S3 handover_to_tray_open (idx 0-4) | 0/5 | cup knocked over / flung by the closing fingers (tilt 180 deg; fell 0.87 m and 6.9 m = left the table); 2 TrackingError in arm B approach (8 / 48 deg); 1 carry refused |
Executed violations: 4 TrackingErrors (S2 2, S3 2) -> stop rule. HL2/HR1/HR2 not run. Void: first HL1 launch at dc2513d
(2 episodes) because of the stray physics scene; recorded in PREREG rev 2.

## Root causes the held-out run exposed (physical, invisible to kinematic planning)
1. **Drip tray has no planar support for the 1.00x cup anywhere in the slot.** Offline collider check
   (`slot_support_probe.json`): every position 0-14 mm out x 0-8 mm sideways is rejected (`support_not_planar_under_
   footprint`, or overlapping the body on HL2/HR2). Cups placed or spawned there slide or tip. This is the D00154
   Collider_2 ramp already listed as a decision for Dhruv; it blocks S1 and S2 for this cup. No planner change fixes it.
2. **My spawn v2 bypassed the spawn-height helper**: it recognises an under-spout cup only within 12 mm of the outlet,
   v2 puts it 14.6 mm out, so cups started at the spec height inside the ramp hull and toppled. Integration bug (mine).
   Even when recognised, the helper would reject these positions (cause 1).
3. **Side grasp of the light open cup is physically unstable**: closing fingers push the 20 g empty cup 5 mm and the
   lift flings or tilts it (S3; also 7-16 deg in-hand tilt in S1, and the multitable slide-in failures).
4. **Arm-approach TrackingErrors** (arm B at HL1, arm A next to fallen cups): executed contact. Not yet diagnosed.

## What remains / proposals (not applied)
- Dhruv decision: flatten the D00154 drip-tray support collider as a versioned asset fix (or an alternative cup/
  machine asset from the cup_alternatives audit). Without it S1/S2 cannot meet the bar with this cup.
- Fix the helper recognition (explicit `spawn_site` marker instead of 12 mm radius) - only useful after the collider.
- Grasp physics study (finger closing speed/force, grasp height vs COM, pad friction) before any further held-out round.
- Diagnose the approach TrackingErrors from the recorded joint traces.
- Any change starts round 2 with fresh held-out indices; nothing here is training data (all excluded_from_training).
