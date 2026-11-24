# LiLa-WAM adapter (Cross-Bot)

Light world action model for the coffee-serving chain (xArm-7 bimanual skills) and the G1 tray-delivery task.

- Upstream: https://github.com/teee000/LiLa-WAM at commit `339860f65d5cde9e229c037b672889bc4f70497c` (arXiv 2608.03701).
  Installed on the DGX Spark at `~/Dhruv/wam/LiLa-WAM` (not vendored here; set `LILA_WAM_ROOT` to override).
- Environment: `~/Dhruv/wam/venv-cu132` (Python 3.12, torch 2.15.0+cu132, transformers 5.0.0rc0). The README's torch
  2.7.1+cu128 runs on the GB10 but has no sm_121 kernels for flash/efficient attention and reached ~4 TFLOPs bf16 versus
  ~36 for cu132 in the same conditions, so cu132 is used. (`~/miniforge3/envs/LiLaWAM`, the README's recipe, is kept.)
- Vision encoder: frozen DINOv3 ViT-L/16 `dinov3-vitl16-pretrain-lvd1689m`, transformers format, at
  `~/Dhruv/wam/weights/dinov3-vitl16-pretrain-lvd1689m`. The official repo is gated (403 for our token); weights come from
  the ungated mirror `camenduru/dinov3-vitl16-pretrain-lvd1689m@3c276edd`, whose `model.safetensors` has the same LFS
  sha256 as the official file (`dcb2e451...`). `check_dinov3_weights.py` compares it numerically against timm's independent
  release `timm/vit_large_patch16_dinov3.lvd1689m`: max abs feature difference 5.2e-5 (fp32). Licence: DINOv3 License
  (`LICENSE.md` next to the weights). Access to the official repo can be requested on its Hugging Face page.

## Files
| file | purpose |
|---|---|
| `convert_xarm_lerobot.py` | serve100 LeRobot v3 -> LiLa-WAM HDF5, same 360/40 by-run split as ACT, 3-camera mosaic |
| `convert_g1_lerobot.py` | G1 tray batch -> HDF5, camera lag corrected, stale frames excluded as anchors, 45/5 split |
| `compute_stats.py` | min/max normalization from the train split only |
| `lila_data.py` | dataset subclass (state/vector, anchor_valid, smoke caps) over the upstream loader |
| `train_lila.py` | two-stage cosine LR, fp32 master + bf16 autocast, EMA, per-epoch validation, resumable |
| `lila_policy.py` | inference wrapper (receding horizon), shared by the server and checks |
| `../eval/policy_server_lila.py` | policy server backend with the same protocol as `policy_server.py` |
| `check_policy_server.py` | unit check of the server against recorded validation frames |
| `check_dinov3_weights.py`, `render_convert_check.py` | weight equivalence and visual conversion checks |
| `configs/*.yaml` | experiment definitions |

## Camera choice (xArm)
LiLa-WAM conditions on one image per step. All three views are kept without changing the model: each step's image is the
horizontal mosaic `[bird_eye | left_wrist | right_wrist]`, each 848x480 view resized to 256x144, total 768x144
(48x9 = 432 DINOv3 patches; the paper uses 320x240 = 300). The future-feature target (the world-model part) is the same
mosaic 24 steps (1.6 s) ahead, so it predicts all three views.

## Timing (xArm, 15 Hz)
Chunk 24 steps (1.6 s), execute 12 (0.8 s), 10 Euler flow-matching steps. G1 (10 Hz): chunk 16, execute 8.

## Usage
```
V=~/Dhruv/wam/venv-cu132/bin/python
$V tools/wam/convert_xarm_lerobot.py && $V tools/wam/compute_stats.py --train-dir <out>/train --out <out>/stats_train.json
(cd ~/Dhruv/wam/LiLa-WAM && $V utils/precompute_task_cond.py --config <cfg> --output_dir <out>/taskcond)
$V tools/wam/train_lila.py --config tools/wam/configs/xarm_serve100.yaml --smoke
$V tools/wam/train_lila.py --config tools/wam/configs/xarm_serve100.yaml
```
