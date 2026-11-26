# Cosmos-Reason2 pointing fine-tune: data provenance

## Training data
Source: wentao-yuan/robopoint-data (Apache-2.0), https://huggingface.co/datasets/wentao-yuan/robopoint-data
Subset selected by tools/cosmos_pointing/prepare_robopoint_subset.py with a fixed seed (20261125). Exact image
filenames and row ids used are recorded in robopoint_subset.json (train_ids / val_ids), generated at run time and
not committed here due to size; re-running the script with the same seed reproduces the same subset against the
same robopoint_1432k.json.

Categories mixed, per Dhruv's direction (2026-11-25): object reference (object_ref/), free-space reference
(region_ref/), and a small general-VQA slice (gqa/, text_vqa/, coco/) to resist catastrophic forgetting.

## Evaluation data (NOT used for training)
1. RoboPoint's own held-out val split (10% of the sampled subset, same source, same license).
2. behavior-1k/2025-challenge-demos (MIT), https://huggingface.co/datasets/behavior-1k/2025-challenge-demos,
   as an unseen-domain test. Built by tools/cosmos_pointing/build_behavior_eval.py; task-level sampling across
   many task-XXXX chunks so no episode used for eval overlaps another in a way that would leak the target region.
3. Our own coffee-station simulation recordings (cup-demo-runs/serve100) as a second, small test domain, if cheap.

## Model
nvidia/Cosmos-Reason2-2B, NVIDIA Open Model License (commercially usable; gated download requiring explicit
access acceptance on huggingface.co). LoRA/QLoRA fine-tune only; base weights are not redistributed here.
