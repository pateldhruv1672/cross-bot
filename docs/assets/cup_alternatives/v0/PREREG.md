# V0 pre-registration: open_cup_D00512 fixture check (no robot)

Registered BEFORE any run. Author: workstream cup_alternatives (Mana chat 001794524957955a802436fc38149f683d5). Coordinator go-ahead for V0 only
(chat 0017944815300400a3d435e43e64c10b001, 2026-11-12 ~15:35 PT). Adoption still requires V1-V4 + held-out.

## What runs
`tools/assets/cup_alternative_v0.py`, laptop RTX 5080, Isaac Sim at C:/isaac-sim, headless. Two separate labelled runs,
sequential, one Isaac at a time, both laptop slots claimed: `--physics cpu` (multitable recorder backend) then
`--physics gpu`. Each <= 10 min wall, ONE attempt each; on timeout the run's own process tree is stopped and partial logs
kept. Layout L0 (docs/assets/multitable/layouts_v1.json). Physics scene: TGS, CCD, setup physics_hz, explicit CPU/GPU
flags, exactly one active scene asserted. No robot, no cuRobo, no target/tolerance/solver/material/offset change.

Asset: D00512 native USD, sha256 57e68a405fadf95c8be00a1944827f12ec03f55f44fe38b63df982ece50375a4, provider mass 224 g KEPT (shell-volume estimate 150 g reported, not used).
Fills: quasi-static payload from configs/assets/d00512.json (mass, COM, principal inertia + axes). Reference in the
same run: D00864 1.00x derived open cup with its fill variants, same cells and supports.

## Cells
- table: each asset x empty/half/full, spawned by collider-derived height (plan_spawn, 0.75 mm clearance).
- drip tray: each asset x fills x {P0 = outlet xy (cup_place), P1 = P0 + 14 mm along the machine facing}.
- probe: 10 mm-radius, 5 g ball dropped 60 mm above the rim on the axis of each empty cup on the table.

## Pass criteria (per backend; reported separately, never pooled)
1. Mass readback (D00512, every released cell): |mass - config|/config <= 1e-3; COM error <= 0.5 mm under the COM-frame
   interpretation that makes the SAME-RUN D00864 reference pass; sorted principal inertia rel. error <= 1e-2.
2. Table stand 2 s (D00512 each fill): no initial penetration (rise in first 0.1 s <= 0.2 mm), xy drift <= 0.5 mm,
   tilt <= 0.5 deg, final rest within 1.5 mm of the planned base height (dz in [-1.5, +0.5] mm), speed < 1 mm/s.
3. Drip tray 2 s: the support collider is a known 3.1 deg ramp (cups rest ~4.2 deg), so tilt is REPORTED and compared,
   not gated absolutely. Per (point, fill): D00512 released iff plan_spawn accepts; if released: no initial
   penetration, xy drift <= 2.0 mm, |tilt(D00512) - tilt(D00864 same point/fill)| <= 1.5 deg when both are released,
   speed < 1 mm/s. A rejected spawn (overlap/no support) is reported as geometry, not as a pass or a physics failure.
4. Interior probe (D00512): ball centre above cup origin within 2.5 mm of (collider floor + 10 mm) AND below 0.5 H AND
   within the rim radius of the axis (i.e. it rests on the floor, not on a mouth hull). D00864 reported as reference.
5. Run integrity: exactly one active physics scene, every released cell over its own support, effective attrs match the
   requested backend; GPU run screened for GPU OOM/render errors in its log. Any violation voids that run.

Verdict per backend: ran / passed / failed per criterion; setup-blocked if the run cannot start. No retries, no tuning.
