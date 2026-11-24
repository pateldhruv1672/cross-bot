---
license: cc-by-4.0   # our contributions; approved 2026-11-12 subject to source-asset audit (docs/datasets/licence_config_v1.json); third-party assets keep their licences
task_categories:
- robotics
tags:
- LeRobot
- simulation
- isaac-sim
- cross-bot
configs:
- config_name: default
  data_files: data/*/*.parquet
---

# Cross-Bot xArm-7 bimanual coffee station (RGB)  (DRAFT card, nothing uploaded yet)

> **Release status:** nothing uploaded. Exactly one RGB pilot episode is conditionally approved and blocked on the gates in `docs/datasets/pilot_candidate_v1.json`; no bulk upload.

Bimanual UFactory xArm-7 work cell operating an espresso-machine stand-in (button presses, cup to spout, handover, tray). Robot models: UFactory xArm-7 and gripper description Simulated in NVIDIA Isaac Sim 6.0 with a D435i camera model, recorded as `crossbot-episode/v1` and
converted with `tools/datasets/export_lerobot.py` (repo `pateldhruv1672/cross-bot`, see `docs/DATASETS.md`).
LeRobot dataset format v3.0, 15 Hz, 800 episodes (planned).

## Contents

- `observation.images.<cam>`: RGB video (AV1), cameras `left_wrist`, `right_wrist`, `bird_eye`, 848x480.
- No depth. The same recordings with lossless depth are in the RGB-D sibling repo.
- `observation.state`: 16 = per arm 7 joint angles [rad] + gripper [0 open, 1 closed]
- `action`: 16 = commanded joint targets + gripper, same layout
- `camera.<cam>.T_world_color`, `K_color`: per-frame colour-optical camera pose (world) and intrinsics.
- `label.episode`: [success, scripted_expert, held_out, privileged_targets, diagnostic, excluded_from_training, full_serving_success].
- `privileged.*`: simulator ground truth for evaluation only; do not use as policy input.
- `time.sim_s`, `aux.phase`, `task` (instruction). Per-episode provenance (seed, split, scene, gate result, source hashes)
  in `meta/crossbot_episodes.jsonl`; camera conventions in `meta/crossbot_cameras.json`.

Tasks: press_button (6 buttons), cup_place (table_to_spout, make_coffee chain), handover_to_tray, and serving: one arm fills an OPEN D00864 cup (empty / half / full variants) and the OTHER arm places and seats the lid. `label.episode[6]` full_serving_success is 1 only with a recorded post-release lid verification (not spawn fit, contact or attachment); per-frame `task.stage`, `task.fill_fraction`, `task.lid_state`, `task.acting_arm` (-1 / NaN = not recorded). Fill is a quasi-static payload model, not simulated fluid.

## How it was made

Scripted expert (cuRobo motion planning) in simulation; targets come from privileged simulator state unless
`label.episode[3] == 0`. Every episode passed the dataset-content gate (regular simulator clock, success label,
instruction, target source, split, not excluded, no stale first frames) and a LeRobotDataset loader QA with bit-exact
depth. Splits are by scene seed / held-out viewpoint, never by adjacent frames.

## Limitations

Simulation only, no real-robot data. The coffee machine is a stand-in model (PalatialSim D00154 scaled to a De'Longhi
envelope), not an exact Magnifica. Camera poses are ideal render-time poses (calibration id `sim-*`). Projected size about 2-4 GB.

## Attribution

3D assets: NVIDIA, PalatialSim and ForgeCAD SimReady libraries, CC-BY-4.0 (coffee machine D00154, mugs
`dishware_mug_coffee_a01` and D00160, To Go Cup D00864 by Palatial Platforms (modified: split into open cup + lid, fill variants)). Bimanual UFactory xArm-7 work cell operating an espresso-machine stand-in (button presses, cup to spout, handover, tray). Rendered with NVIDIA Isaac Sim.

## Citation

TODO (thesis citation).
