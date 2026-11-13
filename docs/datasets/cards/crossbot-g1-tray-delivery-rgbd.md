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

# Cross-Bot Unitree G1 tray delivery (RGB-D)  (DRAFT card, nothing uploaded yet)

> **Release status:** nothing uploaded; no upload authorized for this repo.

Unitree G1 29-DoF humanoid with BrainCo Revo2 hands picking up, carrying and placing a tray of cups. Robot model: Unitree g1_with_brainco_hand URDF (BSD-3-Clause) Simulated in NVIDIA Isaac Sim 6.0 with a D435i camera model, recorded as `crossbot-episode/v1` and
converted with `tools/datasets/export_lerobot.py` (repo `pateldhruv1672/cross-bot`, see `docs/DATASETS.md`).
LeRobot dataset format v3.0, 10 Hz, 400 episodes (planned).

## Contents

- `observation.images.<cam>`: RGB video (AV1), cameras `head_d435`, 848x480.
- `observation.images.<cam>_depth_raw` / `_depth_aligned`: uint16 millimetre depth images (raw: depth optical frame; aligned: colour optical frame), lossless, flagged `is_depth_map` with `depth_unit: mm` (LeRobot >= 0.7 returns float32 mm). `camera.<cam>.T_world_depth` and `K_depth` give their geometry.
- `observation.state`: 51 = 29 body joints + 22 hand joints (names in info.json)
- `action`: 44 = 29 joint position targets, 6 + 6 hand commands, base velocity command [vx, vy, wz]
- `camera.<cam>.T_world_color`, `K_color`: per-frame colour-optical camera pose (world) and intrinsics.
- `label.episode`: [success, scripted_expert, held_out, privileged_targets, diagnostic, excluded_from_training, full_serving_success].
- `privileged.*`: simulator ground truth for evaluation only; do not use as policy input.
- `time.sim_s`, `aux.phase`, `task` (instruction). Per-episode provenance (seed, split, scene, gate result, source hashes)
  in `meta/crossbot_episodes.jsonl`; camera conventions in `meta/crossbot_cameras.json`.

Tasks: carry_tray (approach, view, grasp, lift, carry, place)

## How it was made

Scripted expert (cuRobo motion planning) in simulation; targets come from privileged simulator state unless
`label.episode[3] == 0`. Every episode passed the dataset-content gate (regular simulator clock, success label,
instruction, target source, split, not excluded, no stale first frames) and a LeRobotDataset loader QA with bit-exact
depth. Splits are by scene seed / held-out viewpoint, never by adjacent frames.

## Limitations

Simulation only, no real-robot data. The coffee machine is a stand-in model (PalatialSim D00154 scaled to a De'Longhi
envelope), not an exact Magnifica. Camera poses are ideal render-time poses (calibration id `sim-*`). Projected size about 56 GB.

## Attribution

3D assets: NVIDIA, PalatialSim and ForgeCAD SimReady libraries, CC-BY-4.0 (coffee machine D00154, mugs
`dishware_mug_coffee_a01` and D00160, tray D00951). Unitree G1 29-DoF humanoid with BrainCo Revo2 hands picking up, carrying and placing a tray of cups. Rendered with NVIDIA Isaac Sim.

## Citation

TODO (thesis citation).
