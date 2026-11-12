# Pre-registration: coffee Isaac round 7 (serving run + lid repeatability)

Written 2026-11-12 (round 6, offline) BEFORE any of these runs; code at the commit that adds this file. Nothing here may be
changed after a run starts; a change means a new pre-registration and new trials. All runs: simulation only, privileged
scripted expert, `excluded_from_training`, no hardware, single laptop Isaac instance with the laptop GPU exclusive (slots
registry claimed; nvidia-smi checked before launch; GPU OOM/render errors in the logs void the run).

## Preconditions (all required; otherwise do not launch)
1. Coordinator go-ahead after perception's exclusive capture.
2. Coffee planner :18735 restarted from this commit (32 slots; `attach_slots` reports 32); laptop worktree synced to it;
   derived D00864 cup/lid in the laptop cache byte-identical to the sandbox copies (sha256).
3. Full suite green at this commit (Neo4j :7697).

## Run A: one serving run
`collect.py --task cup_place --variant make_coffee --indices 1 --max-attempts 1 --then-tray --planner-host 100.104.2.79 --port 18735`
One attempt, no reruns. Stages reported individually: grasp, carry (max tilt), slide, lower, press, brew (fill), handover,
lid lift/carry/align/seat/verify, tray.
- Spout placement: cup frame within **22 mm** (xy) of the outlet at brew start (fill gate `xy_tol` 22 mm); target 14 mm out
  from the body and 4 mm away from the steam wand (`SPOUT_PROFILE`).
- Fill: `fill.source = sim_payload_brew_ramp`, reaches usable full (252.2 ml) only while upright under the outlet.
- Tilt: TiltGuard abort at the fill-dependent limit (empty 20 deg, full 11.44 deg); planned limits 15 / 9.44 deg.
- Lid verified: lid frame vs cup frame z <= 1 mm, xy <= 1.5 mm, tilt <= 3 deg right after release AND after 1.5 s with both
  grippers away; no attachment/weld/teleport (unchanged from lid_v16). `seat_plane_after_1p5s_mm` reported, not a criterion.
- Placement on the tray: `cup_place.success` (unchanged config), lid still seated after the tray stage.
Success = every stage passes. Any failure is reported at the stage it occurred, with no retry.

## Run B: lid repeatability (5 trials)
`collect.py --task cup_place --variant handover_to_tray --indices 0-4 --max-attempts 1 --lid-only --planner-host 100.104.2.79 --port 18735`
One batch, no reruns, indices 0-4 only. Pass bar: **>= 4/5** verified closures (criterion as in Run A). Report the per-trial
verifier values and the seat-plane offset. Fewer than 4/5: the lid is not relied on in serving; no criterion changes.

## Reporting
Both runs reported in full whatever the outcome (episode reports, contact sheets, GPU log screen), in
`docs/datagen/COFFEE_FLOW_AND_CUP.md` and on PR #65. Untested in physics before these runs: 22 mm align height, explicit lid
model, fingers-enabled slide, 14/4 mm target, time-scaled cup carries, fill-dependent tilt abort.
