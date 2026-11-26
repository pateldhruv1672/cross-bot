# Coffee lab assets

Every asset in the coffee-service lab, where it comes from and under which terms. Nothing here is copied into git:
SimReady packages are downloaded by `tools/envs/fetch_assets.py` into `envs/coffee_lab/assets/` (gitignored) and pinned
by `envs/coffee_lab/assets.lock.json` (source URL with dataset revision, root USD, ZIP SHA-256, shipped LICENSE files);
Isaac Sim assets are referenced from NVIDIA's Isaac Sim 6.0 content server; the G1 + Revo2 USD is a local conversion.

## SimReady props (CC-BY-4.0)

All three SimReady datasets used are published on Hugging Face under **CC-BY-4.0** (dataset cards checked 2026-11-11:
`nvidia/simready-assets`, `PalatialSim/palatial-nv-asset-library`, `ForgeCAD/simready-assets`). CC-BY requires attribution:
keep this table with any redistribution or published video/screenshot set ("3D assets: NVIDIA, PalatialSim and ForgeCAD
SimReady libraries, CC-BY-4.0").

| id | asset | source (dataset @ revision) | license | LICENSE file in package | ZIP SHA-256 |
|---|---|---|---|---|---|
| `coffee_machine` | Compact silver espresso machine with steam wand | SimReady: [PalatialSim/palatial-nv-asset-library](https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library/blob/69a87329036cec0440403351c12230970c4e67d8/D00154/simready_usd/D00154.usd) @ `69a87329036c` | CC-BY-4.0 | no | `51848b3f48da` |
| `mug_red` | Red ceramic coffee mug | SimReady: [nvidia/simready-assets](https://huggingface.co/datasets/nvidia/simready-assets/blob/653d91e182011f357cf1644013cc94ddf194d349/dishware_mug_coffee_a01/simready_usd/sm_dishware_mug_coffee_a01_01.usd) @ `653d91e18201` | CC-BY-4.0 | yes | `3575d87c3bda` |
| `mug_white` | Plain white ceramic mug | SimReady: [PalatialSim/palatial-nv-asset-library](https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library/blob/69a87329036cec0440403351c12230970c4e67d8/D00160/simready_usd/D00160.usd) @ `69a87329036c` | CC-BY-4.0 | no | `f49be9aad9d7` |
| `tray` | Wooden serving tray with cut-out handles | SimReady: [PalatialSim/palatial-nv-asset-library](https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library/blob/69a87329036cec0440403351c12230970c4e67d8/D00951/simready_usd/D00951.usd) @ `69a87329036c` | CC-BY-4.0 | no | `a38625b12726` | **Not placed since 2026-11-26** (replaced by `flat_tray`).
| `to_go_cup` | Paper to-go cup D00864 (station `mug_1` since 2026-11-26), placed as the derived OPEN cup 1.00x `D00864_derived/D00864_cup_open.usd` (configs/assets/d00864.json, fill variant empty). Attribution: To Go Cup (D00864) by Palatial Platforms, PalatialSim/palatial-nv-asset-library | SimReady: [PalatialSim/palatial-nv-asset-library](https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library/blob/69a87329036cec0440403351c12230970c4e67d8/D00864/simready_usd/D00864.usd) @ `69a87329036c` | CC-BY-4.0 | no | `b128f1de698b` |
| `flat_tray` | Flat serving tray (station `tray` since 2026-11-26) = the G1 tray: built exactly as `crossbot/robots/g1/tray_sim.py` lines 377-390 at 88a5338 from `crossbot/robots/g1/tray.py` `FLAT_TRAY` (0.329 x 0.448 m, 35 mm rim, 14 mm walls, 8 mm floor, 0.6 kg, one rigid body, light-tan wood display colour, wood physics material static 0.45 / dynamic 0.40, combine average), by `build_coffee_lab.build_flat_tray`; ArUco DICT_4X4_50 id 3, 40 mm, parented to the body | generated geometry | n/a | n/a | n/a |
| `base_cabinet` | Kitchen base cabinet with countertop (door/drawer fronts are single-sided with inward normals; rendered double-sided) | SimReady: [ForgeCAD/simready-assets](https://huggingface.co/datasets/ForgeCAD/simready-assets/blob/0573053fa2c9174ca2a4678a462ec4dfd3035d59/kitchen_base_cabinet/simready_usd/kitchen_base_cabinet.usda) @ `0573053fa2c9` | CC-BY-4.0 | no | `7554771dda89` |
| `wall_cabinet` | Two-door wall cabinet | SimReady: [nvidia/simready-assets](https://huggingface.co/datasets/nvidia/simready-assets/blob/653d91e182011f357cf1644013cc94ddf194d349/fixture_cabinet_a01/simready_usd/sm_fixture_cabinet_a01_01.usd) @ `653d91e18201` | CC-BY-4.0 | yes | `f5d67388a255` |
| `fridge` | Two-door refrigerator | SimReady: [nvidia/simready-assets](https://huggingface.co/datasets/nvidia/simready-assets/blob/653d91e182011f357cf1644013cc94ddf194d349/refrigerator_e01/simready_usd/sm_refrigerator_e01_01.usd) @ `653d91e18201` | CC-BY-4.0 | yes | `e6d14c9680af` |
| `kettle` | Stainless electric kettle | SimReady: [ForgeCAD/simready-assets](https://huggingface.co/datasets/ForgeCAD/simready-assets/blob/0573053fa2c9174ca2a4678a462ec4dfd3035d59/electric_kettle/simready_usd/electric_kettle.usda) @ `0573053fa2c9` | CC-BY-4.0 | no | `487e87584558` |
| `table` | White desk / meeting table, 0.80 x 1.80 m | SimReady: [nvidia/simready-assets](https://huggingface.co/datasets/nvidia/simready-assets/blob/653d91e182011f357cf1644013cc94ddf194d349/desk_a01/simready_usd/sm_desk_a01_01.usd) @ `653d91e18201` | CC-BY-4.0 | yes | `95204a0025f7` |
| `chair` | Wooden dining chair | SimReady: [ForgeCAD/simready-assets](https://huggingface.co/datasets/ForgeCAD/simready-assets/blob/0573053fa2c9174ca2a4678a462ec4dfd3035d59/dining_chair/simready_usd/dining_chair.usda) @ `0573053fa2c9` | CC-BY-4.0 | no | `4e86b7f5a1b4` |
| `office_chair` | Swivel office chair | SimReady: [nvidia/simready-assets](https://huggingface.co/datasets/nvidia/simready-assets/blob/653d91e182011f357cf1644013cc94ddf194d349/chair_office_fabric_manager_a01/simready_usd/sm_chair_office_fabric_manager_a01_01.usd) @ `653d91e18201` | CC-BY-4.0 | yes | `d1f995e241fc` |
| `sofa` | Two-seat sofa | SimReady: [nvidia/simready-assets](https://huggingface.co/datasets/nvidia/simready-assets/blob/653d91e182011f357cf1644013cc94ddf194d349/sofa_soft_b02/simready_usd/sm_sofa_soft_b02_01.usd) @ `653d91e18201` | CC-BY-4.0 | yes | `c29a380c5241` |
| `coffee_table` | Low coffee table | SimReady: [nvidia/simready-assets](https://huggingface.co/datasets/nvidia/simready-assets/blob/653d91e182011f357cf1644013cc94ddf194d349/furniture_table_coffee_low_a01/simready_usd/sm_furniture_table_coffee_low_a01_01.usd) @ `653d91e18201` | CC-BY-4.0 | yes | `ce7f787d9e11` |
| `trash_bin` | Lidded trash bin | SimReady: [nvidia/simready-assets](https://huggingface.co/datasets/nvidia/simready-assets/blob/653d91e182011f357cf1644013cc94ddf194d349/furniture_trashBin_lid_a01/simready_usd/sm_furniture_trashBin_lid_a01_01.usd) @ `653d91e18201` | CC-BY-4.0 | yes | `8fb57cb0fd8b` |
| `plant` | Snake plant in black pot | SimReady: [PalatialSim/palatial-nv-asset-library](https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library/blob/69a87329036cec0440403351c12230970c4e67d8/D00655/simready_usd/D00655.usd) @ `69a87329036c` | CC-BY-4.0 | no | `d2d7a989b234` |
| `monitor` | Office monitor | SimReady: [nvidia/simready-assets](https://huggingface.co/datasets/nvidia/simready-assets/blob/653d91e182011f357cf1644013cc94ddf194d349/computer_monitor_office_a01/simready_usd/sm_computer_monitor_office_a01_01.usd) @ `653d91e18201` | CC-BY-4.0 | yes | `3fef119e0a0c` |

Physics as shipped: NVIDIA packages carry SDF colliders behind a `PhysX` variant (selected `Enabled`), ForgeCAD packages
convex/primitive colliders behind `physics` (selected), PalatialSim convex hulls. Furniture is made static by the builder
(rigid bodies disabled, internal joints deactivated, articulations off); mugs and the tray stay dynamic with layout masses.
ForgeCAD nested bodies are authored with `!resetXformStack!`; the builder re-authors them as local transforms (otherwise the
cabinet drawers and doors stay at the world origin).

## People, robots (referenced, not redistributed)

| id | asset | source | terms |
|---|---|---|---|
| `person_f_business` | Isaac Sim character | isaac: `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/People/Characters/F_Business_02/F_Business_02.usd` | NVIDIA Isaac Sim asset terms |
| `person_f_medical` | Isaac Sim character | isaac: `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/People/Characters/F_Medical_01/F_Medical_01.usd` | NVIDIA Isaac Sim asset terms |
| `person_m_medical` | Isaac Sim character | isaac: `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/People/Characters/M_Medical_01/M_Medical_01.usd` | NVIDIA Isaac Sim asset terms |
| `person_m_constr` | Isaac Sim character | isaac: `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/People/Characters/male_adult_construction_05_new/male_adult_construction_05_new.usd` | NVIDIA Isaac Sim asset terms |
| `go2` | Unitree Go2 (Isaac Lab asset) | isaac: `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd` | BSD-3-Clause (Unitree), via Isaac Lab |
| `g1_revo2` | Unitree G1 29-DoF + BrainCo Revo2 hands | local: `C:/Users/Dhruv/robotics/assets/usd/g1_revo2/g1_revo2_pelvis_root/g1_revo2_pelvis_root.usda` | BSD-3-Clause (Unitree g1_with_brainco_hand URDF), converted locally |

The Isaac Sim character rigs (Reallusion `RL_BoneRoot`, 101 joints) differ from Isaac's People animation skeleton
(`Root/Pelvis`, 81 joints); the builder poses them statically (seated / arms down) on their own rig. These are visual
stand-ins with invisible capsule colliders, not animated agents.

## Built by the generator (no external asset)

Floor, walls, ceiling, ceiling light panels (UsdLux RectLight), door frames, door leaves with pull bars / push plates /
lock indicators, dock pads: procedural geometry with UsdPreviewSurface materials in `tools/envs/build_coffee_lab.py`.
The xArm-7 station is the repo's own work cell (`scene.py`, `setup.json`, UFactory xArm-7 USD under `assets/ufactory`,
see `NOTICE.md`).

## Robot assets staged in the pack (machine-independent references)

The built `usd/coffee_lab.usda` references local robot assets by a path relative to itself when the layout entry has
`pack_path` and the pack copy exists (`assets/` is gitignored like every staged asset). A stage built on one machine then
loads its robots on any machine with the same pack folder; an absolute fallback is reported as `machine_specific_src` in the
build report and the cafe host refuses a stage whose references are missing.

| Asset | Pack copy | Source | Files (sha256 of the root layer) |
|---|---|---|---|
| g1_revo2 | `assets/robots/g1_revo2/g1_revo2_pelvis_root/` | laptop `C:/Users/Dhruv/robotics/assets/usd/g1_revo2/g1_revo2_pelvis_root` (local URDF conversion) | 9 files, 13.1 MB; `g1_revo2_pelvis_root.usda` 1215ebf6…1c47bd |
