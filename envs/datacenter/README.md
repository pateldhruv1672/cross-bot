# Datacenter env pack

AI-datacenter scenario for the generalization requirement: Go2 surveys the cold aisle, finds a unit with a fault LED,
inspects its panel; G1 opens the hall door, pulls the server on its rails, carries it to the repair bench; the xArm-7
station removes the failed DIMM, discards it, inserts a spare; G1 carries the server back, reinstalls it and checks
the status.

## Files

| File | Content |
|---|---|
| `layout.yaml` | synthetic layout: workshop 5×10 m + data hall 11.85×10 m, `hall_door` (35 N push, hold-open), 2 rows × 4 racks (Vertiv VR3307 size 0.6×1.2×2.265 m, 48U), servers at U8/16/20/40 (1U, 3.75 kg, rails 0.45 m), DIMM slots a1/b1, bench (top 0.9 m) with mat, spares tray, ESD bin, docks |
| `scenario.yaml` | `dimm_fault_b3_u20` (default), `dimm_fault_b3_u40` (above G1's hands), `standard_1u_b3_u20` (12 kg) |
| `pack.yaml` | observation ranges, rules, deployment, tasks `replace_faulty_memory` (14 steps) and `inspect_racks` |
| `tools/export_maps.py` | layout → `maps/datacenter_semantic.json` (210 entities, 296 facts) and `maps/datacenter.{pgm,yaml}` (0.05 m) |
| `tools/build_scene.py` | layout → `usd/datacenter.usda`: walls, door on a revolute joint, rack frames, 32 servers on prismatic rails with drag, status LEDs (fault LED amber), detailed board/sockets on the faulty unit; optional Vertiv VR3307 reference (visual only) |
| `tools/physics_check.py` | Isaac Sim check with scripted forces (rails, DIMM latches) |
| `tools/open_scene.py` | builds and opens the stage in a visible Isaac window, pulls the faulty unit out with 20 N and saves screenshots (`evidence/scene_laptop_20261112.json`: 354 prims, travel 0.45 m) |
| `tools/fetch_assets.py` | downloads the SimReady Vertiv rack (see `ASSETS.md`) |

## Physics check (Isaac Sim 6.0.1, laptop RTX 5080, visible window, 960 Hz TGS)

`C:/isaac-sim/python.bat envs/datacenter/tools/physics_check.py` → `envs/datacenter/evidence/physics_check_laptop_20261112.json`

| Test | Result |
|---|---|
| Server, no force, 1 s | travel 0.0 mm |
| 5 N pull along the rails, 3 s | 0.363 m (viscous rail drag 40 N·s/m) |
| 20 N pull, 3 s | 0.450 m = rail stop, no overshoot |
| DIMM, both latches closed, 3 N lift | rise 1.5 mm = designed hook clearance (1 mm) + contact offset; held |
| DIMM, both closed, lift ramp 0 → 40 N | did not escape (latches 0.07° deflection) |
| DIMM, one latch open (35°), 3 N lift | module came out (tilted out under the remaining hook) — observed only |
| DIMM, both open, 3 N lift | removed (30 mm rise) |

Limits of this check: forces are scripted, not robot contacts; rail friction is viscous only (no Coulomb break-away
measured); the latch is a spring-loaded revolute with an assumed 1 N·m/deg detent; module 0.13335×0.004×0.03125 m,
20 g; the board/sockets in the full scene ride with the chassis as geometry, the articulated socket is tested on its
own stage; server lift-off from the rails at the stop is not modelled.

## Screenshots (run `scene_v2`, `tools/open_scene.py`, visible window, scripted 20 N pull)

| Before | After a 20 N pull (faulty unit, amber LED, at the 0.45 m rail stop) |
|---|---|
| ![Rack before pull](../../docs/assets/evidence/datacenter/scene_v2_20261112/aisle_before.jpg) | ![Rack after pull](../../docs/assets/evidence/datacenter/scene_v2_20261112/aisle_after_pull.jpg) |

Overview and limits: [docs/evidence](../../docs/evidence/README.md#datacenter-rails-and-faulty-unit-pull). No robot in
these frames; no DIMM screenshot was saved.

## Not verified / decisions

* VLA skills (G1 extract/insert/pick/place, xArm remove/insert module) are untrained; nothing here ran with robots.
* G1 payload ~2 kg per arm (EDU ~3 kg), 4 kg bimanual is an estimate: the scenario uses a 3.75 kg edge-class 1U unit.
  Standard 1U (12–17 kg) and GPU servers are correctly refused. Decision for Dhruv: lighter units, a lift cart, or a
  heavier mobile manipulator.
* G1 hand height 0.55–1.35 m is an estimate and decides which U positions are reachable (U40 at 1.86 m is refused).
* Layout is synthetic; the hall door is assumed hold-open (a robot carrying a unit with two hands cannot open it).
* Nav2 map generated, not run in this scene; the xArm station is built by `scene.py` at the bench pose, not copied.
