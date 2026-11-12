# SimReady Central alternative open cups: audit (2026-11-12 ~15:45 PT)

Workstream `cup_alternatives` (Mana chat `001794524957955a802436fc38149f683d5`), requested by Dhruv via coordinator chat `0017944815300400a3d435e43e64c10b001`.
**Read-only audit on sandbox CPU.** No Isaac, cuRobo or GPU launch, no change to active worktrees or runs, no uploads, no merges.
Machine-readable companion: `/workspace/crossbot/reviews/simready_cup_alternatives.json` (all numbers, sha256 of every downloaded file).

## Bottom line
- **One catalogue cup fits and is usable on the current CPU-PhysX recorder: PalatialSim `D00512`** ("Brushed silver tapered metal drinking cup"; dark gunmetal stainless tumbler with polished rim, handleless, open). 98.0 mm tall, rim 67.5 mm, brim 199 ml / usable 173 ml (10 mm headspace). Native collider = 104 convex hulls forming an open shell (collider inner wall within 0.3-1.2 mm of the visual wall, floor 1.8 mm). CC-BY-4.0.
- Against the reported D00864 1.00x planner numbers it gains margin everywhere it matters: gripper opening 10.5 mm/side (D00864 ~7.6), body clearance 17.1 mm (13.3), estimated vertical slide margin 3.8 mm (1.6), wand 45.6 mm (41.8). The stream stays 7.2 mm inside the inner rim at the 22 mm brew tolerance (D00864 14.4).
- **Not physics-ready by badge**: provider validation `FET_004_PHYSX` (mass requirement RB.MB.001), `FET_000_PHYSX` and `FET_100_ISAAC` FAIL; collider check `FET_003_PHYSX` passes; provider grasp-and-lift benchmark was SKIPPED (no grasp identifiers). Authored mass 224 g vs 150 g implied by shell volume x 7900 kg/m3.
- **All `nvidia/simready-assets` cups use `physics:approximation = sdf`** on the render mesh. PhysX SDF colliders need the GPU solver (PxSDFDesc docs, 5.8; NVIDIA: "SDF collision is a GPU only feature"). On the CPU backend that the multitable recorder uses they are not a validated open cup. Best of them (blue plastic tumbler `dishware_plastic_cup_a01`) is a GPU-only comparison at most.
- **No open paper coffee cup in the catalogue fits**: the open paper cups are ~110 mm tall (estimated vertical budget overrun ~8 mm) and SDF-only. Lidded takeaway cups (nvidia coffeeCup a01-o01, D00864) are closed on top.
- **Asset replacement does not fix the dominant failures.** 36/43 D00864 cup failures reproduce kinematically as planner/spawn/tray geometry. D00512 only widens margins; it must pass the same unchanged gates as a separately named variant.

## Catalogue source (pinned)
- Space `nvidia/simready-central` @ `1b50edd435f5290e27bba9d776a39fdb798cf732`, host `https://nvidia-simready-central.hf.space`; live API `GET /search` (text + bbox filters + VLM captions). Index run `20261020-a3cb7f2-captions` (3,599 assets, per `docker/hf-space/search_fields.yaml`).
- 222 unique hits from 12 text queries + 11 size-filtered queries (z 75-106 mm, x/y <= 85 mm); 32 cup-like packages downloaded **without textures** (98M total) to `/workspace/crossbot/assets/alternatives/<repo>/<rev12>/<folder>`.
- Asset repos and revisions: `nvidia/simready-assets` @ `653d91e182011f357cf1644013cc94ddf194d349`; `PalatialSim/palatial-nv-asset-library` @ `69a87329036cec0440403351c12230970c4e67d8` (same pin as D00864); `ForgeCAD/simready-assets` @ `0573053fa2c9174ca2a4678a462ec4dfd3035d59`.

## Station reference (read-only from Spark `~/Dhruv/wt/cup-size-variants` @ 6c1c73d)
Drip-grid top to outlet bottom 134.6 mm (MAGNIFICA spec; the D00154 drip hull sits ~4 mm higher in Isaac). In-slot profile: slide 20 mm above the tray, cup axis 14 mm out from the body and 4 mm away from the wand, outlet 14.6 mm off the cup axis, brew tolerance 22 mm. Gripper pad gap 84 mm open; opening rule width <= 72 mm. Side grasp TCP at max(0.75 H, 66 mm), fingers +-17 mm. Serving tray 0.40 x 0.28 m (randomize) or D00951 448 x 329 mm: footprint is not limiting for any candidate.
Clearances below are **estimates**: deltas against the reported D00864 1.00x planner values with the same in-slot profile and the same sphere overshoot assumed. They are not planner runs.

## Shortlist geometry (measured on the asset's own collision geometry)
| asset | H mm | rim outer / inner mm | base mm | floor mm | brim / usable ml | max width in finger band mm (clearance/side) | fingers above rim mm | vertical slide margin mm (est.) | body / wand clearance mm (est.) | stream inside rim at 22 mm tol | colliders |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D00864 1.00x (baseline) | 100.2 | 75.1 / 72.2 | 53.1 | 9.9 | 293 / 252 | ~68.9 (~7.6) | 0 | 1.6 | 13.3 / 41.8 | 14.4 | derived slabs (open) |
| D00512 | 98.0 | 67.5 / 58.4 | 46.0 | 1.8 | 199 / 173 | 63.0 (+10.5) | 0.0 | +3.8 | 17.1 / 45.6 | 7.2 | convexHull x104 |
| dishware_plastic_cup_a01 | 99.9 | 74.1 / 60.0 | 45.5 | 2.7 | 215 / 188 | 72.5 (+5.8) | 0.0 | +1.9 | 13.8 / 42.3 | 8.0 | sdf x1 |
| dishware_glass_8oz_a01 | 100.4 | 65.7 / 60.3 | 56.2 | 3.5 | 255 / 227 | 66.1 (+9.0) | 0.0 | +1.4 | 18.0 / 46.5 | 8.2 | sdf x1 |
| D00936 | 78.9 | 68.6 / 58.8 | 69.0 | 6.2 | 179 / 153 | 127.0 (-21.5) | 4.1 | +22.9 | 16.6 / 45.1 | 7.4 | convexHull x38 |
| D00160 | 80.7 | 66.7 / 55.0 | 66.4 | 8.1 | 153 / 131 | 124.6 (-20.3) | 2.3 | +21.1 | 17.5 / 46.0 | 5.5 | convexHull x18 |
| D00956 | 96.0 | 79.5 / 67.4 | 69.3 | 7.2 | 263 / 228 | 80.2 (+1.9) | 0.0 | +5.8 | 11.1 / 39.6 | 11.7 | convexHull x39 |
| D00348 | 85.1 | 74.1 / 63.5 | 45.2 | 6.4 | 163 / 133 | 74.4 (+4.8) | 0.0 | +16.7 | 13.8 / 42.3 | 9.7 | convexHull x25 |

Mug rows measure widths including the handle; the body is 67-69 mm (about 8 mm/side when the handle is yawed off the closing axis).

## Physics as authored (provider), quasi-static liquid payload (1000 kg/m3, 10 mm headspace, no fluid simulation)
| asset | authored mass g | half / full payload g | empty COM z mm | empty tip angle deg |
|---|---|---|---|---|
| D00512 | 224.0 | 310 / 397 | 50.3 | 24.6 |
| dishware_plastic_cup_a01 | 89.7 | 185 / 277 | 41.4 | 28.8 |
| dishware_glass_8oz_a01 | 594.0 | 707 / 820 | 39.1 | 35.8 |
| D00936 | 300.0 | 375 / 452 | 33.4 | 45.6 |
| D00160 | 340.0 | 406 / 470 | 36.0 | 42.7 |
| D00956 | 30.0 | 145 / 256 | 41.0 | 40.2 |
| D00348 | 250.0 | 316 / 383 | 48.6 | 24.9 |

Authored mass vs shell volume x authored density: D00512 224 vs 150 g (1.5x); plastic a01 89.7 vs 30.5 g (2.9x); glass 8oz 594 vs 147 g (4.0x); D00936 300 vs 188 g; D00160 340 vs 180 g; D00956 30 vs 91 g (0.33x). None is consistent; pre-register a mass rule per asset and never tune it.
Friction/restitution/contact offsets (authored): D00512 static 0.5 / dynamic 0.4 / restitution 0.5, average combine, contactOffset 2 mm, restOffset 0. nvidia cups: friction/restitution on the physics material, contact offsets unauthored (engine defaults).

## Candidate verdicts
1. **D00512: recommended.** Open, handleless, realistic size, native hollow convex-hull colliders valid on CPU and GPU PhysX, margins better than D00864 on every station constraint measured. Known unknowns: mass realism (provider fails its own mass check), real friction against xArm pads, behaviour of 104 thin hulls under side-grasp squeeze on CPU PhysX, metal/reflective appearance for the cameras (perception distribution change), real lab cup still unmatched.
2. **dishware_plastic_cup_a01: GPU-only secondary.** Fits geometrically (gripper rule marginal: 5.8 mm/side at top of finger band), but its SDF collider is not valid on CPU PhysX; mass 2.9x shell estimate; non-axisymmetric rounded-square rim needs a new held model and yaw handling.
3. **dishware_glass_8oz_a01: not recommended.** SDF GPU-only, mass 4x, transparent, vertical margin ~1.4 mm.
4. **D00936 (backup D00160): handle alternative only if D00512 fails for asset-specific reasons.** Hollow convex hulls; but 79-81 mm tall puts fingers 2-4 mm above the rim at the 66 mm TCP floor (like the marginal 0.80x D00864), and the handle breaks the axisymmetric held model and needs a yaw rule.
5. Rejected: D00956 (1.9 mm/side opening clearance), D00348 (4.8 mm/side, low friction, glass); see JSON `excluded` for lidded cups, tall paper cups, short espresso cups and wide or tall glasses.

## Prepared integration (no active source touched)
Spark worktree `~/Dhruv/wt/simready-cup-alternatives`, branch `integration/simready-cup-alternatives` from `05d211c` (published cup-size-variants head), `.autopush-skip` set so nothing is tested remotely or published until the coordinator removes it. Contents: `configs/assets/d00512.json` (pinned source, sha256, licence/attribution, measured geometry, provider physics, fill variants; status `candidate-unvalidated`), `tools/assets/simready_cup_audit.py`, `docs/assets/cup_alternatives/` (this report, measurements JSON, validation plan), `tests/test_cup_alternatives.py` (pure config checks). `objects.FAMILIES`, `collect.py` and held-sphere code are NOT changed: wiring D00512 into the collector (family entry, held 30-sphere profile from the measured D00512 profile, spawn-height rule with its own contact/rest offsets) is the next step for the coffee owner after the plan below is approved.

## Proposed bounded validation (pre-registration draft; NOT run, no resources claimed)
Separately named variant `open_cup_D00512`; results never pooled with D00864 (any scale). Gates unchanged from cupReliability; no padding, tolerance, verifier or contact-offset changes; no attachment/teleport.
- **V0 fixture, no robot (CPU PhysX = recorder backend; GPU PhysX reported separately):** mass/COM/inertia readback equals authored values; 2 s stand on the table and on the D00154 drip hull (drift <= 0.5 mm, tilt <= 0.5 deg); interior probe (10 mm ball rests on the floor, not on a lid); quasi-static fill variants readback; spawn-height rule using D00512 collider base + 2 mm contact offset settles <= 1 mm.
- **V1 grasp/lift (table, one arm):** side grasp at max(0.75 H, 66 mm) = 73.5 mm, lift 100 mm, hold 3 s: slip <= 2 mm, tilt <= 5 deg, no collision/contact violations; empty and full.
- **V2 table_to_spout and V3 spout_to_handover (retrieval):** current in-slot profile and planner unchanged; gates as preregistered for cup reliability.
- **V4 place_open_cup_on_tray by the other arm.**
- Dev: 5 dev seeds per stage at layout L0 (left and right), diagnostics only. Held-out: 20 fresh seeds per skill drawn after the dev freeze (seeds not yet used anywhere), >= 80 % per-skill target, zero collision/contact/attachment violations; any failure reported plainly; no tuning on held-out.
- Resources: V0 ~1 short CPU-PhysX job on spark_isaac (or laptop GPU for the GPU column, both slots), V1-V4 one arm-cell job. Coordinator assigns once the current spawn-validation claims release.


## Process note (test gating)
Never pipe pytest into `tail` (or any filter) before `&&` when gating a commit: the pipeline returns the filter's exit
code, so a failing suite still commits (this happened at ab52ddc; fixed in 61ed203). Capture output to a file and branch
on pytest's own exit code (`pytest ... > log 2>&1; rc=$?; [ $rc -eq 0 ] && git commit ...`).
