# Drip-tray support collider `flat_v1` (D00154 stand-in, simulation only)

**ENGINEERED SIMULATION APPROXIMATION / TASK-DISTRIBUTION CHANGE.** Approved by Dhruv 2026-11-12 18:06 PT
(`cross-bot/state/decisionApprovals/2026-11-12-1806`, item 1): versioned flat-support simulation collider; preserve the
original asset and old evidence; rerun geometry/contact and cup-reliability gates; label the change; no hardware.

* Code: `crossbot/datagen/tray_support.py`; enabled in `tools/envs/coffee_station.build_magnifica` by
  `CROSSBOT_TRAY_SUPPORT=flat_v1`. Default `native` = the pinned SimReady colliders, unchanged (baseline preserved).
  Episode meta records `tray_support` (multitable + collect). Never pool `flat_v1` and `native` results.
* The asset FILE is never written (sha256 before/after in `manifest.json`); edits live on the composed stage only.

## Native problem (measured, integration/cup-spawn-height `docs/assets/cup_spawn_height`)
`part_00/Colliders/Collider_2` is one 331-vertex convex hull of the U-shaped plinth, so it bridges the drip-tray recess:
under the cup its top is a 3.1 deg ramp 3.3-6.9 mm above the visible grid; cups start 6.0-6.4 mm inside it and rest at
~4.2 deg (CPU and GPU PhysX). The visible drip grid (`part_01/mesh_drip_grid`) tops out at 0.04262 m, i.e. the spec
drip-tray height 0.0426 m the planner, sampler and spawn code already assume.

## flat_v1 construction (`manifest.json` has every number and hash)
1. Disable `part_00/Collider_2`; replace it with 5 convex pieces CLIPPED from that same hull: below the tray floor,
   behind / in front of / left / right of the visible tray (`mesh_drip_tray` xy). All pieces lie inside the original hull
   (tested), none enters the recess above the tray floor (tested). Plinth physics material kept.
2. `part_01` (tray) colliders overlapping the visible grid footprint are disabled; those wholly inside (grid slats,
   float indicator) are replaced by the slab, those straddling the grid edge keep only their parts outside the grid
   (clipped, rims/walls retained). Tray colliders wholly outside the grid are untouched.
3. Add one flat slab: xy = visible grid extent, top = visible grid top (0.04262 m, +0.016 mm vs spec), bottom = visible
   tray floor (0.01449 m), tray physics material (static 0.5 / dynamic 0.4 / restitution 0.1, same as the plinth's).
4. Every other machine collider is byte-identical (tested). The body front collider `part_00/Collider_4` stays, so the
   1.00x cup at the outlet xy is still rejected (2.1 mm lateral overlap; xy is the coffee owner's).

## Geometry check (`geometry_check.json`, no physics)
3 layouts (L0, L1 rotated, R6 mirrored+rotated) x 5 scales x nominal + 4 jitter corners (+-8 mm), D00864 empty:
* nominal xy: native = inclined 3.108 deg plane, legacy start 6.0-6.4 mm inside; **flat_v1 = flat, slab is the only
  support, legacy start gap -0.016 mm** (spec height now coincides with the support), 0.75-0.90x valid, 1.00x rejected
  (Collider_4, unchanged).
* jitter corners: unchanged lateral rejections (body), plus a few footprints that reach the tray rim (rim colliders sit
  ~1 mm above the grid, native) -> non-planar or rim-supported. The flat surface is defined within the grid; footprints
  outside it are a sampler-xy issue, not hidden here.

## Residual uncertainty (not yet verified)
* PhysX `convexHull` cooking limit (64 vertices): 16 of 40 added pieces exceed it (plinth/tray obstacles and the under-
  slab piece; the slab has 8). Cooked shapes may be simplified; to be checked in the preregistered physics run.
* No physics has been run with flat_v1. No contact, settling or cup-reliability claim is made.

Files: `manifest.json`, `geometry_check.json`, `PREREG.md`. Tool: `tools/assets/tray_support_manifest.py`.
Tests: `tests/test_tray_support.py`.
