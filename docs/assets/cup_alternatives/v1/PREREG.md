# D00512 V1 grasp/lift diagnostic grid: pre-registration (DEVELOPMENT, not held-out)

Committed before any V1 run. Approved by the coordinator 16:42 PT: V1 ONLY (table grasp/lift). No spout, serving, tray,
lid or machine-collider work; D00512 stays **candidate-unvalidated**; never pooled with D00864.

## Code / asset
- Branch `integration/d00512-grasp-v1` from the reviewed cup-reliability head f19e835 + merge of
  `integration/simready-cup-alternatives` e0813b5 (D00512 config/manifest, V0 tooling). Exact commit = the one containing
  this file; the planner (own cuRobo :18735, Spark, <=12 GiB scope, no swap) is started from it.
- D00512 = native pinned USD (configs/assets/d00512.json, source sha256 57e68a40...), referenced as-is; rigid body
  `part_00`; authored mass 224 g, friction 0.5/0.4, restitution 0.5 unchanged (150 g shell estimate unresolved).
  Fill = quasi-static payload authored on the rigid body (as V0). Reset pose keeps the authored quatf orient (e0813b5).
- Held planning model: 30 spheres fitted to the D00512 MEASURED outer profile (`HS.LAYOUT_D00512_30`): uncovered max
  1.69 mm (D00864 LAYOUT_32 2.46 mm; LAYOUT_32 on D00512 would leave 3.26 mm), overshoot top 3.0 / bottom 4.0 /
  radial 5.42 mm. Planning-only, not a physics attachment.
- Unchanged: padding, sphere fidelity, finger/held/other-arm/other-held checks, contact bands, gripper drive speeds and
  forces, friction, physics settings (laptop single station, GPU PhysX, 120 Hz).

## Grid (8 cases, one attempt each, no retries, no tuning between cases)
fill {empty, full} x arm {left, right} x placement {cup_place_open index 20, 21} (frozen job seeds; cup at the
handover spot; canonical machine layout L0; both arms reach it). Launch order: empty-left, empty-right, full-left,
full-right (indices 20-21 per launch). `collect.py --task cup_place_open --variant handover_to_tray_open --indices 20-21
--diagnostic grasp_v1 --cup-family d00512_cup --fill F --arm A --contact-log --hold-s 2 --max-attempts 1 --no-record`.

## Setup check (before the grid, no arm motion)
`--diagnostic contact_smoke`, index 20, empty, left: reset valid AND the contact report lists the cup<->table support
contact. If not, STOP (setup failure, reported), no grid.

## Per case
1. Reset validity before any arm action: after settle, xy drift <= 2 mm, tilt <= 1 deg, motion <= 0.5 mm per 0.1 s;
   otherwise INVALID reset, no arm action, reported, not replaced.
2. Radial side grasp (real `_side_pick`, SIDE_PICK_SPREAD), vertical lift 50 mm, hold 2 s, set down with the contact
   band at the measured start pose, release, retreat (fingers checked).
3. Pass = rise >= 45 mm AND slip in grasp <= 3 mm AND tilt at end of hold <= 5 deg AND cup never below 45 mm above its
   start during the hold AND set-down planned AND re-placed within 25 mm, upright <= 5 deg, stable, released.
4. Reported: TCP-object relative pose, slip, tilt, minimum hold height, grasp height/yaw, held-cup acceleration (spill
   proxy budget 0.5 m/s2), per-phase contact pairs (expected: acting-arm finger/knuckle<->cup, cup<->support, base
   mount; UNEXPECTED: any other arm-link contact), cup<->support contact during the hold (not a physical hold), final pose.

## Stop rule
Any UNEXPECTED arm-link contact or TrackingError stops the grid immediately (remaining launches not run). GPU OOM /
render errors void the affected case. No reruns.

## Claims
8 dev cases: diagnostic only. No reliability claim, no adoption, no held-out, no training data.
