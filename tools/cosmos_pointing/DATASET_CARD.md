# Cosmos-Reason2 pointing fine-tune: data provenance

## Training data
Source: wentao-yuan/robopoint-data (Apache-2.0), https://huggingface.co/datasets/wentao-yuan/robopoint-data
The archives are not fully unpacked (laptop disk budget: keep >=150 GB free). extract_hash_sample.py streams each
archive and keeps a member iff sha256("20261125:<name>") < rate * 2**256 (reproducible, order-independent):
object_ref parts 00-01 of 03 (191,819 images seen, 7,715 kept, rate 0.04), region_ref part 00 of 03 (90,139 seen,
10,838 kept, rate 0.12), text_vqa complete (25,119 seen, 3,832 kept, rate 0.15). build_train_subset.py then takes all
eligible rows for object_ref (9,325) and region_ref (12,818) and 3,000 text_vqa rows (seed 20261125); 3% held out for
validation loss. Row-id digest sha256 883d8a115b32cc79... Deviation from RoboPoint's full mix: general VQA uses
text_vqa only (no gqa/coco/VG/LLaVA) and only archive prefixes are sampled.

Categories mixed, per Dhruv's direction (2026-11-25): object reference (object_ref/), free-space reference
(region_ref/), and a small general-VQA slice (gqa/, text_vqa/, coco/) to resist catastrophic forgetting.

## Evaluation data (NOT used for training)
1. Where2Place (wentao-yuan/where2place, Apache-2.0): RoboPoint's own benchmark, 100 images with region masks.
2. behavior-1k/2025-challenge-demos (MIT), https://huggingface.co/datasets/behavior-1k/2025-challenge-demos,
   as an unseen-domain test. Built by tools/cosmos_pointing/build_behavior_eval.py: all 50 tasks, 3 episodes per task (fixed seed), masks decoded
   with the dataset's own YUV-palette scheme and eroded 2 px; object reference (unique category in view) and a lenient
   place-on surface reference taken at the start of the place skill (object still held, so no answer leakage).
3. Our own coffee-station simulation recordings (cup-demo-runs/serve100) as a second, small test domain, if cheap.

## Model
nvidia/Cosmos-Reason2-2B, NVIDIA Open Model License (commercially usable; gated download requiring explicit
access acceptance on huggingface.co). LoRA/QLoRA fine-tune only; base weights are not redistributed here.
