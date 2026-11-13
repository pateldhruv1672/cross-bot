# Data generation, fine-tuning and evaluation pipelines

Status checked against this repository on 2026-11-11. Diagrams: `docs/diagrams/data_pipeline.mmd` (Diagram 9),
`finetune_pipeline.mmd` (Diagram 10), `architecture_full.mmd` (Diagram 11). Status: **done** = runs and was verified;
**written** = code or weights exist but were not run end to end; **todo** = does not exist yet.


> Datagen pilot evidence (contact sheets, reach study, what is superseded): [docs/datagen/EVIDENCE.md](datagen/EVIDENCE.md).

## Data generation (Diagram 9)

| Stage | Status | Where | Next step |
|---|---|---|---|
| Task + success condition (pilot: bimanual handover, proposed) | todo | - | confirm the pilot task |
| Scene randomization (object poses, lighting, textures, distractors, small camera-calibration noise; wrist mount fixed) | todo | `scene.py`, `setup.json` | randomization config + seeds |
| Scripted expert (cuRobo motion + grasp/handover state machine) | todo | - | cuRobo xArm-7 + gripper config with collision spheres |
| VR teleoperation in sim | todo | laptop `~/xarm-teleop` | connect to `sim_node` |
| Policy rollouts for recovery data | written | `sim_node.py --mode policy` | run after a policy is served |
| Recording: 3 x D435i RGB, raw + aligned depth, render-time extrinsics, state, actions, meta | done | `sim_node.py --record` | - |
| Success label from simulator ground truth (evaluator only) | todo | - | per-task checker |
| QA: visible pilot, video preview, depth validity, pose-image sync, smooth motion, grasp kept | written (manual) | `tools/probe_sync.py` | automatic per-episode report |
| Manifest SHA-256, push over Tailscale, ingest to raw/ or quarantine/ | done | `bridge/laptop/push_episodes.ps1`, `bridge/spark/ingest.py` | - |
| View A, RGB-only (LeRobot / openpi) | todo | - | converter, parallel per episode |
| View B, RGB-D: aligned depth to metric pointmap, base frame, end-effector origin, valid mask (SeeR) | todo | `pointcloud.py` (unprojection) | pointmap writer |
| Cloak wrist gripper mask | written | `integrations/cloak` (XArm7MaskRenderer) | wire into converter |
| Action spaces: joint vs gripper-frame delta (ZETA) | todo | - | both stored per step |
| Splits by scene seed, norm stats, private Hugging Face dataset + data card | todo | - | after first converted batch |

## Fine-tuning and evaluation (Diagram 10)

| Stage | Status | Where | Next step |
|---|---|---|---|
| pi0.5 DROID + Cloak-VLA weights | written (downloaded 84 GB, zipped) | Spark `~/Dhruv/checkpoints/cloak_vla` | extract, verify, serve |
| pi0.5 base weights | todo | - | download from openpi |
| Training code (openpi / Cloak, JAX) | written (installed, training untested) | Spark `~/Dhruv/cloak` | xArm-7 data config + norm stats |
| SeeR-style pointmap encoder | todo | - | check for an official release first; otherwise implement |
| Variants: Cloak zero-shot (E2), pi0.5 RGB (E1), pi0.5 RGB-D (E1), Cloak fine-tuned on flat mount (E2), joint vs gripper-frame actions (ZETA) | todo (zero-shot: weights only) | - | register canonical model IDs |
| Training runs: short GB10 pilot, LoRA, identical seeds/steps/splits | todo | - | pilot measures memory and steps/s before any long run |
| Policy server (openpi websocket) | written | `bridge/spark/serve_policy.sh` | run with Cloak-VLA |
| Closed-loop client in the visible Isaac window | written | `sim_node.py --mode policy` | check chunk shape (T, 8), latency |
| Held-out scenes, perturbations, recorded in training format | written (recorder only) | `sim_node.py --record` | evaluation scene list |
| Success per scene from sim ground truth, confidence intervals | todo | - | evaluator |
| Model registry, private Hugging Face models + eval recordings | todo | - | - |
