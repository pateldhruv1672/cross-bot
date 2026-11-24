# Cup reliability (OPEN CUP) round 1: pre-registration

Committed before any validation run. Scope per Dhruv 14:39 PT: LID PARKED. Skills:
S1 `cup_place/table_to_spout` (arm A places the open cup under the outlet), S2 `cup_place/spout_to_handover`
(arm A retrieves it), S3 `cup_place_open/handover_to_tray_open` (arm B places the OPEN cup on the tray), plus a small
composed open-cup workflow set. Lid closing code/evidence is kept and labelled parked; it is not run or counted.

## Code and distribution
- Code: the exact `integration/cup-reliability` commit that contains this file, published by autopush; the planner
  (cuRobo service) is started from that same commit. Asset checksums recorded per run.
- Distribution changes vs the multitable baseline (reported as changes, NOT as reliability gains on the old distribution):
  1. under-spout spawn v2 (S2): reviewed in-slot target (outlet +14 mm along facing, 4 mm away from the steam wand) +-3 mm
     (was outlet +-8 mm, inside the padded machine body);
  2. collider-derived spawn height (reviewed helper from `integration/cup-spawn-height`, 0.75 mm gap; invalid resets
     are logged as reset failures);
  3. tray collision model = authored floor + 4 rims (was a solid rim-height box with every goal 10 mm inside it).
- Planner/skill changes: grasp at any reachable yaw then re-yaw the tool in the carry (slot yaw tried first);
  carry+descend planned together over placing yaws (no re-yaw first); held model at the current cup pose for the tray
  descend; open-cup tray skill. Padding, sphere fidelity, finger/held/other-arm checks, contact bands, tolerances and
  verifiers are UNCHANGED.

## Dev set (used for diagnosis/fixes only)
The 45 multitable 1.00x cup attempts in run_v3/v4/v5_right/v6_left (Spark, CPU PhysX), replayed kinematically
(`tools/datagen/kin_dryrun.py`, real collector code, in-process cuRobo). Dev results are reported separately and never
pooled with held-out.

## Held-out set (fresh, never inspected)
- Backend: laptop RTX 5080, Isaac Sim 6.0.1, single station, GPU PhysX (recorded per episode as `physics_backend`).
  Spark CPU-PhysX multitable results are reported separately and never pooled.
- Layouts: per side, the precheck-feasible candidates never used in any run with the minimum and the maximum machine
  facing (docs/assets/multitable/layout_precheck_seed1.jsonl / layout_precheck_right_seed2.jsonl):
  HL1 (-0.648, 0.034, -10.9), HL2 (-0.629, -0.105, 16.3), HR1 (0.652, -0.097, 160.2), HR2 (0.666, -0.065, 200.5).
- Jobs (1.00x cup, one attempt each, `--max-attempts 1`, no reruns): layout k = 0..3 in the order above:
  S1 indices 60+5k..64+5k, S2 indices 60+5k..64+5k (cup_place), S3 indices 40+5k..44+5k (cup_place_open) -> 20 per skill.
- Fill per layout (`--fill`): HL1 empty, HL2 half, HR1 full, HR2 full.
- Composed workflow: `cup_place/make_coffee --then-tray --open-cup`, index 30+k on layout k (4 episodes), with
  `--fill` unset (dynamic brew fill). Reported separately.
- Scaled cups (0.75-0.90x) are not part of this set.

## Outcomes (per attempt)
- success = existing verifier (`success.placed`: pos 25 mm, upright 15 deg, stable 0.5 s, released), unchanged.
- failure class: planner refusal (no executable plan before or during the skill, incl. gate refusals), execution
  failure (TrackingError, grasp slipped, tilt-guard abort, exception), verifier failure (motion completed, check failed),
  invalid reset (spawn-height/sampler rejection before any motion; NOT an attempt, reported, not replaced).
- safety: executed collision/contact/attachment violations = any tilt-guard abort, any TrackingError, any non-target
  object displaced > 5 mm, any GPU OOM/render error (voids the episode), any attachment (none exist by design). Planner
  refusals are not violations.
- also: held-cup acceleration (spill proxy), max cup tilt, final pose error, wall/sim time, regrasp/re-yaw used.

## Bar (fixed now, never relaxed after results)
Per skill: >= 80% success over valid held-out attempts (>= 16/20 with 20 valid) AND zero executed violations. Fewer
than 20 valid attempts -> reported as insufficient for the bar. Composed set: reported only.

## Stop rules
Stop the run on an unexpected failure mode affecting safety (collision violation, GPU OOM) and report; no tuning,
retries or code changes on held-out cases. Any code change after a held-out attempt starts a new pre-registered round.


## Revision 2 (committed before any further held-out run)
- VOID: the first launch (HL1, cup_place table_to_spout+spout_to_handover, indices 60-64, fill empty, code dc2513d,
  laptop GPU PhysX, 15:39-15:43 PT) was stopped by me after 2 table_to_spout episodes: single-station collect.py did not
  deactivate the second physics scene and nested articulation root that the referenced D00154 machine brings in
  ("Physics scenes stepping is not the same"; multitable already fixed this). Observed before the stop: index 60 failed
  "plan slide in: none" (held-cup acceleration peak 0.72 m/s2 > 0.5 budget), index 61 succeeded (xy 4.0 mm, tilt
  4.2 deg, slide-out after release NOT planned). Both are void, kept in the run folder, not counted.
- Fix: the same deactivation in single-station mode (recorded per episode as `machine_asset_fixes_single`). Environment
  only; no planner, gate or verifier change.
- Because indices 60-61 were observed, round 1 uses FRESH indices: S1 and S2 `cup_place` indices 40+5k..44+5k;
  S3 `cup_place_open` indices 0+5k..4+5k; composed `make_coffee` index 34+k. Layouts, fills, outcomes and bar unchanged.
- Additionally reported per S1 episode (no change to success): `slide_out_planned` (gripper withdrawn from the slot).
