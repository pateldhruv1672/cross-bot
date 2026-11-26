# GR00T N1.7: xArm cup-to-spout (skill 1)

Selective fine-tune of `nvidia/GR00T-N1.7-3B` (revision 373d34e) with Isaac-GR00T 708617f on the DGX Spark:
projector, diffusion action head and VLLN trained; language and vision backbones frozen. Left arm `RELATIVE`
`NON_EEF` (a[t+k] - q[t], k = 0..15), left gripper `ABSOLUTE`. Run `run_20261126_0430_s3000`: 3000 optimizer steps,
per-step batch 4 x gradient accumulation 8, model-only checkpoints every 500; finished with exit 0 (checkpoint-3000).

## Files
| Path | What |
|---|---|
| `crossbot_xarm_c2s_config.py` | modality config used for training (registered as NEW_EMBODIMENT) |
| `data/crossbot_manifest_v1.json` | the 22 approved training runs, per-run QA, pairing, source flags (diagnostic / excluded_from_training unchanged) |
| `data/train_meta/` | training dataset metadata; `stats.json` / `relative_stats.json` refit from the 22 training parquets (identical parquet hashes) |
| `data/train_video_checks_v2.json` | training video conversion checks (66/66) |
| `data/heldout_manifest_v1.json` | 19 held-out runs (outside split_train60, dominant IK signature), source file hashes |
| `train/` | launcher, CUDA-first wrapper, conversion and prep checks used for the training run |
| `adapter_core.py` | Isaac observation -> GR00T input and GR00T output -> 16-D command (pure numpy) |
| `../eval/groot_server.py` | policy server with the `tools/eval/policy_server.py` protocol (client and harness unchanged) |
| `convert_heldout_h264.py` | held-out dataset: same pairing as training, AV1 -> H.264 on the CPU, frame/timestamp/PSNR checks |
| `verify_action_path.py` | model-free check of the adapter's action path on held-out ground truth |
| `offline_heldout_check.sh` | STAGED offline action-error check (Spark GPU) |
| `../eval/northstar/run_laptop_compare_s1.ps1`, `../eval/northstar/servers/groot_c2s_spark_servers.sh` | STAGED Isaac S1 comparison |

## Contract (see `adapter_core.py`)
- Cameras `bird_eye`, `left_wrist`, `right_wrist` from `observation.images.*`, 480x848 RGB uint8, the recorder frames as sent
  by the client. Their 1-2 frame latency behind the joint state is kept (training videos have the same latency).
- State 16-D `[L q1..q7, L grip, R q1..q7, R grip]` split into `left_arm`, `left_gripper`, `right_arm`, `right_gripper`.
- Instruction `pick up the cup from the table and place it under the coffee outlet`.
- GR00T returns absolute left-arm targets (it adds the observed left-arm state when decoding the relative prediction) and
  an absolute gripper. The adapter adds nothing and does not use the ACT delta decoding of `tools/eval/act_delta.py`.
  The right arm and gripper are held at the values latched at the first observation of the skill.
- Chunk step k is the target for the k-th following 15 Hz tick; `--execution-horizon` steps (default 8) are executed per
  inference. The client interpolates each target over 8 physics substeps.

## Normalisation statistics
The training run computed its statistics on the Spark (stats.json sha256 ea1d1869..., relative_stats.json e6dc6d30...).
The files here were refit from the same 22 parquet files with the same GR00T code on another machine; values are
expected to agree but the byte hashes differ. `groot_server.py` therefore compares the checkpoint's own statistics with
these files at start-up and refuses to serve on a mismatch (`--allow-stats-mismatch` only after inspection).

## Staged runs (one job at a time; Spark only after the current training job has released `sparkTrainClaim`)
1. Held-out dataset (laptop, CPU): `python tools/groot/convert_heldout_h264.py --src <hf dir> --manifest tools/groot/data/heldout_manifest_v1.json --train-meta tools/groot/data/train_meta --out <out> --ffmpeg <ffmpeg>`
2. Action path, no model: `PYTHONPATH=<Isaac-GR00T 708617f> python tools/groot/verify_action_path.py --data <out>`
3. Offline action error (Spark GPU): copy `<out>` to the Spark, then
   `tools/groot/offline_heldout_check.sh <run>/checkpoint-3000 <heldout dir> ~/Dhruv/sim-eval/groot_offline/heldout_v1 8`
4. Isaac S1 comparison on the same five dev scenes (laptop, visible, one Isaac at a time, laptopIsaacClaim first):
   - Spark: `tools/eval/northstar/servers/groot_c2s_spark_servers.sh <run>/checkpoint-3000 ~/Dhruv/sim-eval/policy_server.key 5 18800 8`
   - Laptop tunnel: `ssh -N -L 18800:127.0.0.1:18800 -L 18801:127.0.0.1:18801 -L 18802:127.0.0.1:18802 -L 18803:127.0.0.1:18803 -L 18804:127.0.0.1:18804 spark`
     (`<run dir>\policy.key` must equal the Spark key file)
   - `run_laptop_compare_s1.ps1 -Run <dir>\groot -Policy groot`, then `-Policy act -ActServerJson <act s1 delta server.json>`,
     then `-Policy expert`, each with `-Scenes 60001,60004,60006,60007,60018` (repeat for the other two dev batches).
