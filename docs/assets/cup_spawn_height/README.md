# Cup spawn height (reset only): collider-derived under-spout cup start

Branch `integration/cup-spawn-height`, base `05d211c` (integration/cup-size-variants; contains multitable `97f98a0`, the
coffee integration/cup-reliability base). Code: `crossbot/datagen/spawn_height.py`; hooks in `tools/datagen/multitable.py`
(`spawn_fix`, before every `c.T.reset`), `tools/datagen/collect.py` (before `T.reset`), `envs/tasks/coffee_station_task.py`
(zero initial velocities). `CROSSBOT_SPAWN_HEIGHT=legacy` restores the spec-height start but still records the geometry.

## Method
Object = the D00864 cup's collider hulls (derived USD per scale, prim frame). Scene = the machine's colliders from the composed
stage (D00154 SimReady convex hulls, transformed exactly as built). For each (cup hull, scene hull) pair the highest
cup-origin z that still overlaps at the intended xy/yaw is one LP over the Minkowski difference; supports are hulls whose
requirement is within 10 mm of nominal; spawn = max + 0.75 mm. Footprint support classified flat / inclined planar /
non-planar; overhang, non-planar support, out-of-bound height and any non-support overlap at the spawn pose = INVALID RESET
(logged, expert not run, xy never changed). Rest/contact offsets reported separately (all unauthored -> PhysX rest 0).

## Geometric finding (offline, pxr only; `offline_v1/`, `offline_mc_v1/`)
* The support under the cup is `EspressoMesh/part_00/Colliders/Collider_2`, a 331-vertex convex hull (PhysX limit 64: cooked
  hull may be simplified) spanning plinth + drip tray. Its top under the cup is an inclined plane, 3.1 deg, falling towards
  the machine front, 3.3-6.9 mm above the spec drip-tray height (0.0426 m). It bridges over the recessed grate.
* Legacy spawn (spec height) starts 5.5-9.4 mm (vertical, uphill rim) inside that hull; cup-centre height of the ramp is
  +4.96 mm (L0), matching the recorded 2.3-5.4 mm rise.
* 1.00x at the outlet-feature xy also overlaps the body front collider `part_00/Colliders/Collider_4` by 2.1 mm laterally
  (L0, x-shift to clear 2.10 mm), at the legacy pose as well. Clearance to it at nominal xy: 0.90x 1.68 mm, 0.85x 3.58,
  0.80x 5.47, 0.75x 7.36 mm. The spout xy target is the coffee owner's; not changed here.
* Under the sampler's uniform +-8 mm jitter (4 layouts x 20 samples): invalid-reset rate 0.75x 5%, 0.80x 15%, 0.85x 35%,
  0.90x 48%, 1.00x 68% (lateral overlap with Collider_4/0; 1.00x also 6/80 non-planar footprint).

## Reset-only PhysX check (no robot): `sim_v5/` (VALID)
`tools/datagen/spawn_height_sim_check.py` at 7575550: layouts L0 (left nominal), L1 (left rotated -17.8 deg), R6 (right
mirrored, 201.9 deg) x 5 scales x 3 fills, legacy and fixed starts in separate static cells (machine built with
articulated=False: same hulls, static), one active physics scene (90 stray D00154 scenes deactivated, asserted), every
released cup checked to sit in its own cell's support column (world-spawn error 0.0 mm). 2 s settle, physics-only stepping.

| | Spark CPU PhysX (MBP) | Laptop RTX 5080 GPU PhysX (explicit GPU dynamics + broadphase) |
|---|---|---|
| fixed starts rejected (invalid reset) | 9/45: all 1.00x, overlap Collider_4 | same 9/45 |
| legacy: initial penetration (rise > 0.2 mm in 0.1 s) | 45/45, rise 4.0-10.0 mm (median 4.30) | 45/45, rise 4.1-5.0 mm (median 4.37) |
| fixed: initial penetration | 0/36; cup drops 1.8-2.7 mm | 0/36; drops 1.9-2.7 mm |
| settled tilt (both modes) | 4.17-4.22 deg | 4.17-4.22 deg |
| xy drift legacy / fixed (median, max) | 0.77 / 10.1 mm ; 0.55 / 3.1 mm | 0.72 / 4.4 mm ; 0.41 / 3.1 mm |
| settled pose fixed - legacy (paired 36) | z -0.20..+0.43 mm, tilt within 0.04 deg | z -0.18..+0.29 mm, tilt within 0.04 deg |

Conclusion: the initial-penetration hypothesis holds on both backends (geometry predicted -6.0..-6.4 mm; every legacy
cup is pushed up 4-5 mm). The fixed start removes the initial overlap and its depenetration (smaller drift), but the cup
still comes to rest on the same inclined hull at ~4.2 deg (above the 3.1 deg uncooked-plane estimate: cooked-hull
simplification or the facet kink, unverified). Spawn height cannot fix that: it is a support-collider property of the
D00154 hull, and it exceeds the proposed <=1 deg settle acceptance. Decision needed (collider fix is outside this scope).

## Invalid / superseded runs (kept as labelled history, never evidence)
* `~/Dhruv/data/cup_spawn_height/sim_cpu_v1_aborted_no_progress` (aborted, no output)
* `sim_cpu_v2_INVALID_double_offset`, and the laptop 15:08 run: cup translate = pos + cell offset under an env root that
  already carried the offset; every cell except env_000 invalid.
* `sim_cpu_v3_ABORTED_stray_scenes` (stray D00154 physics scenes not deactivated), `sim_cpu_v4_guard_too_strict`,
  laptop `sim_gpu_v4_failed_missing_scaled_assets`, `sim_gpu_v4_guard_too_strict` (no data).

## Tests
`tests/test_spawn_height.py` 32 (pure geometry, rotated/scaled/offset frames, inclined/non-planar/overhang/overlap
rejection, offsets, pxr extraction, hook, call paths, fixture-cell double-offset guard, scene count, real-asset pins);
mutation check `mutants_v1.json` 18/18 killed. Autopush full non-DB suite at 5b0e175: 452 passed, 24 skipped.
