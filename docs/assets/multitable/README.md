# Multi-table concurrent coffee-station recording (workstream `multitable`, 2026-11-12)

Requested by Dhruv (11:37 PT, via the dataset chat): one Isaac window on the DGX Spark with 8 xArm coffee stations, each
with a different machine pose, cups/fills and targets, all recording at once. Added 12:56 PT: machine on the RIGHT side
too, arm roles reversed. Branch `datagen/multitable` from coffee `1e7f80b` (reviewed round-7 offline code); local commits,
published only by the Spark autopush gate. No hardware, no upload, no training, no PR/merge.

## What the code does
- `scene.py`, `envs/tasks/coffee_station_task.py`: build root + world offset parameters (defaults reproduce the single
  station exactly). Each table is built under `/World/envs/env_<i>` (translation only); every reader returns
  table-local (station-frame) poses.
- `tools/datagen/collect.py`: `CROSSBOT_MULTITABLE=1` hooks only (no stage/main loop on import, `Episode.step` yields to
  the scheduler, no per-table render, station-frame `T_of`/raycasts, `episode_meta()` extracted). Experts unchanged.
- `tools/datagen/multitable.py`: builds N tables, runs the reviewed experts concurrently as greenlets; per tick ONE physics
  step + (15 Hz) ONE render for all tables; per-table EpisodeWriter/ButtonPanel/rigs; per-table context swapped into
  collect's globals before resuming a table. Planner calls pause sim time for every table.
- `crossbot/datagen/multitable.py`, `tools/datagen/multitable_precheck.py`: layout footprint check + cuRobo reach precheck
  (all 6 buttons: pre-press + 6 mm stroke; cup slot) per machine pose; infeasible poses logged, never used.
- Meta per episode: table_id, offset, machine pose/side, arm roles, layout precheck, LF-normalised setup sha256, code commit
  + dirty flag, collision_world_source, target_source, split_group (layout + scene seed), PhysX settings, asset fixes,
  partitions, lighting actually applied; per-step stage/acting_arm/fill/lid from collect. Privileged fields are labels only.

## Layouts
- Left (arm A = left): `layouts_v1.json`, 41 candidates, 20 footprint-ok, 20/20 planner-feasible, facing -17.8..+17.0 deg.
- Right (arm A = right, tray and lid staging mirrored to the left): `layouts_right_v1.json`, 41 candidates, 20 footprint-ok,
  20/20 planner-feasible, facing 157.9..201.9 deg.

## Results (Spark GB10, CPU PhysX, 8 tables, 72 RTX cameras, 1 episode per table per batch)
Successes are the recorders' own verifiers (press: travel >= 3 mm, released, machine transition, neighbours < 1.5 mm;
place: pose/upright/stable; lid: post-release relative pose). Cup/lid episodes are diagnostic (held-object fixes not yet
validated in sim) whatever their outcome.

| skill (variant) | left L0-L7 | right R0-R7 | total |
|---|---|---|---|
| power | 8/8 | 8/8 | 16/16 |
| one_cup | 7/8 | 8/8 | 15/16 |
| two_cups | 8/8 | 8/8 | 16/16 |
| hot_water_steam | 8/8 | 8/8 | 16/16 |
| rinse | 7/8 | 8/8 | 15/16 |
| ground_coffee | 8/8 | 8/8 | 16/16 |
| table_to_spout | 0/8 | 2/7 | 2/15 |
| spout_to_handover | 0/8 | 0/8 | 0/16 |
| handover_to_tray | 0/7 | 0/7 | 0/14 |

Totals: 18 batches, 141 recorded episodes, 96 verifier successes (all 6 buttons 94/96; cup place-under-outlet 2/15; remove + handover
0/16; lid + tray 0/14). One unilateral lid seating verified after release (run_v6_left batch 7 table 6, xy 1.35 mm, z -0.19 mm,
tilt 0.85 deg, stable 1.5 s), then that episode failed at `to_tray: plan descend`. 3 jobs skipped by the sampler (logged:
could not stage the lid / place target). Most cup failures are planning refusals before motion (3-frame records).

| run | batch | ok | sim s | wall s | physics ms p50/p95 | render ms p50/p95 | min MemAvailable GiB | Kit/PhysX errors | tracking failures |
|---|---|---|---|---|---|---|---|---|---|
| run_v3 | 0 | 6/8 | 8.2 | 111.6 | 21.8/34.1 | 188.9/257.2 | 22.21 | 0 | 0 |
| run_v4 | 1 | 5/8 | 9.68 | 120.3 | 24.4/39.8 | 192.1/291.5 | 22.26 | 0 | 0 |
| run_v4 | 2 | 6/8 | 8.9 | 135.7 | 24.5/40.5 | 190.3/248.5 | 22.2 | 0 | 0 |
| run_v4 | 3 | 4/8 | 19.38 | 188.4 | 18.0/36.1 | 219.5/687.9 | 14.78 | 0 | 0 |
| run_v4 | 4 | 5/8 | 11.28 | 158.8 | 24.2/39.0 | 215.2/293.6 | 15.26 | 0 | 0 |
| run_v4 | 5 | 5/8 | 7.63 | 124.6 | 24.0/38.0 | 208.5/259.4 | 14.81 | 0 | 0 |
| run_v6_left | 6 | 5/7 | 10.15 | 145.6 | 22.5/36.9 | 197.6/352.3 | 23.13 | 0 | 0 |
| run_v6_left | 7 | 5/8 | 27.09 | 267.1 | 18.2/31.6 | 241.0/269.5 | 17.61 | 0 | 0 |
| run_v6_left | 8 | 5/8 | 17.81 | 199.7 | 16.7/36.3 | 240.2/277.1 | 18.01 | 0 | 0 |
| run_v5_right | 0 | 6/8 | 8.8 | 122.0 | 21.3/34.7 | 189.4/253.3 | 22.97 | 0 | 0 |
| run_v5_right | 1 | 7/8 | 16.14 | 171.8 | 18.2/32.3 | 236.1/774.9 | 17.93 | 0 | 0 |
| run_v5_right | 2 | 6/7 | 8.33 | 112.0 | 23.3/38.0 | 203.9/258.1 | 18.72 | 0 | 0 |
| run_v5_right | 3 | 5/8 | 7.7 | 95.2 | 22.1/34.0 | 204.0/260.2 | 18.18 | 0 | 0 |
| run_v5_right | 4 | 5/7 | 11.57 | 130.8 | 22.3/37.9 | 211.1/282.7 | 18.13 | 0 | 0 |
| run_v5_right | 5 | 5/8 | 10.81 | 172.6 | 24.3/40.7 | 209.8/257.5 | 17.98 | 0 | 0 |
| run_v5_right | 6 | 5/8 | 16.33 | 182.7 | 19.9/36.9 | 247.4/280.8 | 17.84 | 0 | 0 |
| run_v5_right | 7 | 5/8 | 11.45 | 138.0 | 21.4/37.2 | 210.6/280.9 | 18.18 | 0 | 0 |
| run_v5_right | 8 | 6/8 | 14.92 | 172.2 | 19.3/37.3 | 220.5/283.5 | 17.67 | 0 | 0 |

Recordings: Spark `~/Dhruv/data/multitable/{run_v3,run_v4,run_v5_right,run_v6_left}/batch_*/t<i>__<job>/` (crossbot-episode/v1,
~25 GB). run_v4/batch_006 is ABORTED (planner hang, no manifests, not data). Build check: build_v4 (8 tables, 18.8 s build,
render p50 202 ms, all 24 rigs ready, MemAvailable 22.5 GiB, Isaac RSS 7.5 GiB).

## Findings / blockers
1. **Spark had no D00154 mesh**: without `envs/coffee_lab/assets/simready/espresso_visual` build_magnifica keeps the
   procedural proxy body, whose front boxes sit ~54 mm in front of the buttons (presses stall 64 mm short; cup pushed out
   of the slot), while the planner uses D00154 mesh-part boxes. The unmodified 1e7f80b collect.py fails identically
   (diag_ref). Fetched the pinned package here (root USD sha256 24636a64... and 67 files == laptop copy; ZIP sha differs from
   the lock because the ZIP is regenerated server-side). Any other Spark coffee run without this asset used the proxy.
2. **D00154 brings its own /World/physicsScene + articulation root** (default prim /World): a second physics scene per machine
   and a nested articulation root. Deactivated/removed in multitable builds only (meta `machine_asset_fixes`).
   The single-station pipeline still carries one stray scene.
3. **GPU PhysX hangs** inside simulate() after ~33 steps with 8 tables (with or without cameras); CPU PhysX used. Physics
   differs from the laptop's GPU runs; presses behave the same (A/B on one table).
4. **fd limit**: soft `ulimit -n` 1024 crashed RTX (cuda interop dup failed) with 8 machines: launch with `ulimit -n 65536`.
5. **Neighbour tables visible** in wrist views (run_v3 b0 only): visual-only partitions added from run_v4.
6. **Planner hang**: own cuRobo :18751 once stopped replying (0% CPU); reply timeout now aborts the run.
7. Lighting is stage-wide: one draw per batch (table 0's), recorded in every meta.
