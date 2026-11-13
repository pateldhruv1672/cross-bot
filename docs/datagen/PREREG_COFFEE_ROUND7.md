# Pre-registration: coffee Isaac round 7 (lid repeatability, then serving) — revision 2

Revision 2 written 2026-11-12 (offline) BEFORE any of these runs, replacing revision 1 (commit 8b3ec64), which listed the
serving run before the lid repeatability check (review 8b3ec64 F2). No round-7 run had started when it was revised.
Nothing below may change after a run starts; any change means a new pre-registration and new trials.

All runs: simulation only, privileged scripted expert, `excluded_from_training`, no hardware, execution OFF, one laptop
Isaac instance with the laptop GPU exclusive (slots registry claimed; nvidia-smi checked before launch). GPU OOM/render
errors in a run's logs void that run (reported, not repeated).

## Preconditions (all required; otherwise do not launch)
1. Coordinator go-ahead after perception's exclusive capture, and an independent review of the code commit that adds this
   revision.
2. Coffee planner :18735 restarted from that commit (`attach_slots` reports 32); laptop worktree synced to it; derived
   D00864 cup/lid in the laptop cache byte-identical (sha256) to the sandbox copies.
3. Full DB-backed suite green at that commit (disposable Neo4j :7697).

## Order (fixed)
**Step 1: Run B, lid repeatability, FIRST.** Step 2 happens only if Step 1 passes. If Step 1 fails: STOP. No serving run,
no partial (lid-less) serving run, no extra lid trials, no criterion change; report and wait for a new decision.

### Run B: 5 lid trials (Step 1)
`collect.py --task cup_place --variant handover_to_tray --indices 0-4 --max-attempts 1 --lid-only --planner-host 100.104.2.79 --port 18735`
- One batch, indices 0-4 only, one attempt per case, no retries or reruns.
- Verified closure (unchanged since lid_v16): lid frame vs cup frame z <= 1 mm, xy <= 1.5 mm, tilt <= 3 deg right after
  release AND after 1.5 s with both grippers away; no attachment, weld, fixed joint or teleport (gravity slip fit).
- **Pass bar: >= 4/5 verified closures.** Per-trial verifier values, `seat_plane_after_1p5s_mm`, the planner's contact
  reports (seat lateral/band) and failure stages are reported for all five.

### Run A: one serving run (Step 2, only if Run B >= 4/5)
`collect.py --task cup_place --variant make_coffee --indices 1 --max-attempts 1 --then-tray --planner-host 100.104.2.79 --port 18735`
- One attempt, no rerun. Stages reported individually: grasp, carry (max tilt), slide, lower, press, brew (fill), handover,
  lid lift/carry/align/seat/verify, tray.
- Spout placement: cup frame within **22 mm** (xy) of the outlet at brew start (fill gate `xy_tol` 22 mm); planned target
  14 mm out from the machine body and 4 mm away from the steam wand (`SPOUT_PROFILE`).
- Fill: `fill.source = sim_payload_brew_ramp`, reaches usable full (252.2 ml) only while upright under the outlet.
- Tilt: TiltGuard abort at the fill-dependent limit (empty 20 deg, full 11.44 deg); planned limits 15 / 9.44 deg.
- Lid verified as in Run B; placement on the tray by `cup_place.success` (unchanged config); lid still seated after the
  tray stage. Success = every stage passes; any failure is reported at its stage, no retry.

## Frozen planner contact rules (both runs; review 8b3ec64 F1)
- Supports must be whitelisted identities: table / tray / drip tray / plinth (place), cup (lid seat). Others are refused.
- Place: held object may overlap a padded support only while its base is within 15 mm above the support top, never
  more than 1 mm below the top, and with its base centre inside the support footprint shrunk by 10 mm.
- Lid seat: lid base never more than 1 mm below its seated height; overlap only within 21 mm of it and with the lid axis
  within 1.5 mm of the (tilt-aware) cup rim centre. Align height 22 mm.
- Supports stay in the planner's world for all links with only their top trimmed (15 mm place, 18 mm lid seat); the
  gripper is gated against the full support unpadded.
A plan refused by these rules is a stage failure, reported as such.

## Spill proxy validity (reported, not a success criterion)
The quasi-static spill proxy assumes held-cup horizontal acceleration <= 0.5 m/s^2. Each attempt reports the measured
peak (`held_cup_accel`: 60 Hz from the simulated cup pose, 5-sample smoothed and raw). If the smoothed peak exceeds
0.5 m/s^2 the run's spill-proxy statements are reported as INVALID for that run. No spill-safe claim in any case.

## Reporting
All runs reported in full whatever the outcome (episode reports, contact sheets, GPU log screen, contact reports,
acceleration summaries) in `docs/datagen/COFFEE_FLOW_AND_CUP.md` and on PR #65. Untested in physics before these runs:
22 mm align height, explicit lid model, fingers-enabled slide, 14/4 mm target, time-scaled cup carries, fill-dependent
tilt abort, contact rules.
