# pi0.5 on the xArm coffee skills: techniques from the 2025 BEHAVIOR Challenge winner

Source: I. Larchenko, G. Zarin, A. Karnatak, *Task adaptation of Vision-Language-Action model: 1st Place Solution
for the 2025 BEHAVIOR Challenge*, arXiv 2512.06951; code github.com/IliaLarchenko/behavior-1k-solution (Apache-2.0),
read at commit ca556f7 with its openpi submodule (wensi-ai/openpi, branch `behavior`, 0cc8e35). Checkpoints:
IliaLarchenko/behavior_submission.

**How it is used here.** The model, losses, flow-matching sampler, inpainting, optimizer and checkpointing are the
upstream RLC code (`b1k` package), imported from a local checkout and run unchanged. `tools/pi05/` adds only our
data pipeline, the task/stage tables (patched at import, `crossbot_pi05.install_rlc`), the entry points and the
robot-side wrapper. Framework decision (JAX vs a PyTorch port onto LeRobot 0.7 pi05) is recorded at the end; it
depends on the GPU check on the DGX Spark.

| # | Technique (RLC) | Status | What we do and why |
|---|---|---|---|
| 1 | 50 trainable task embeddings instead of the language model; no text | **Kept** | 4 task embeddings, one per skill (`num_tasks=4`). The prompt slot carries `[task_id, stage]`, as upstream. |
| 2 | Correlated flow-matching noise N(0, 0.5 I + 0.5 Σ), Σ = action correlation | **Kept** | Σ estimated on our TRAIN delta chunks (30 × 32 = 960-dim, z-scored, zero-padded dims set to identity, +1e-6 I, Cholesky stored in `norm_stats.json`); shrinkage β = 0.5 as upstream. |
| 3 | Each action-expert layer attends to a learnable linear combination of all VLM layers' KV | **Kept** | Upstream `KVCacheTransform`, identity initialisation. |
| 4 | Multi-sample flow matching: 15 action-expert passes (different t and noise) per VLM forward | **Kept** | `num_flow_samples=15`. |
| 5 | Delta actions with per-timestamp normalisation | **Kept, adapted to our robot** | Arm joints (dims 0-6, 8-14) relative to the current state, grippers (7, 15) absolute, computed in float32 (removes the bf16 rounding of the state found in the LiLa-WAM runs). Per-chunk-position mean/std, shape 30 × 16, z-score as upstream (our LiLa-WAM run used p1/p99 min-max; for pi0.5 we follow RLC). |
| 6 | FAST auxiliary loss, weight 0.05, no knowledge insulation | **Kept, adapted** | FAST tokenizer (BPE over DCT, scale 10, vocab 1024) re-trained on our delta chunks with RLC's script logic, encoding all 16 of our dims; `max_fast_tokens` = 99th percentile of token length on our data. Knowledge insulation off, as in RLC's final config. |
| 7 | Stage (System 2) prediction loss 0.1, stages from timestamps; stage voting at inference fed back as input | **Kept, adapted** | Stage = episode time split into equal parts. RLC's rule (one stage per 30 s, clipped to 5-15) gives the minimum, 5 stages, for every one of our 13-20 s skills. Voting as upstream: last 3 predictions, 2 votes to advance, 3 to skip or go back. |
| 8 | 224 × 224 RGB from 3 cameras + proprioception only | **Kept** | bird_eye, left_wrist, right_wrist (480 × 848) through openpi `resize_with_pad` to 224 × 224 (aspect kept, zero padding), identical at training (frame cache) and inference (policy server); state 16-D padded to 32. |
| 9 | Soft, correlation-aware inpainting: predict 30, execute 26, keep 4; inpaint the first 70% of denoising steps | **Kept** | Horizon 30 = 2.0 s at our 15 Hz; 26 executed; `time_threshold_inpaint=0.3`; 20 denoising steps as RLC's wrapper. |
| 10 | 1.3× cubic speed-up (26 actions in 20 steps, off while the gripper changes) | **Dropped** | Changes execution timing relative to the demonstrations; asked to skip. |
| 11 | Correction rules (reopen gripper after failed grasps; radio-task rule) | **Dropped** | BEHAVIOR-specific hand-written rules; keeping the comparison a pure learned policy. The regrasp rule could be revisited later. |
| 12 | Image augmentation (crop 95 % + resize + ±5° rotation on non-wrist cameras, colour jitter on all) | **Kept** | Upstream `preprocess_observation`. |
| 13 | Vision backbone "frozen" | **Kept as upstream** | Upstream runs SigLIP in eval mode but still updates its weights. If memory on the GB10 requires it, `PI05_FREEZE_VISION=1` truly freezes the SigLIP weights; the run notes record which setting was used. |
| 14 | EMA 0.99, AdamW, warmup 1000 + cosine 1e-4 → 1e-5 | **Kept, adapted** | Same values; the cosine decays over our step budget. |
| 15 | Train on all 50 tasks, then fine-tune 4 checkpoints on task subsets | **Dropped** | One model for our 4 skills. |
| 16 | Initialisation from openpi pi05_base | **Kept** | `gs://openpi-assets/checkpoints/pi05_base/params` through `PiBehaviorWeightLoader` (new task / stage / FAST / KV modules random). Initialising from the RLC BEHAVIOR checkpoint is a possible ablation only: its task and stage tables are sized for 50 BEHAVIOR tasks, so they would be dropped; not run unless cheap. |
| 17 | 32-dim action space, loss over all 32 dims | **Kept** | Our 16 dims are zero-padded to 32 as in openpi; the loss averages over all 32 like upstream. The per-dimension loss *names* in the training log follow BEHAVIOR's R1Pro layout; for us dims 0-6 are the left arm, 7 the left gripper, 8-14 the right arm, 15 the right gripper, 16-31 padding. |
| 18 | Training chunks | **Adapted** | Every frame is an anchor; past the episode end the last action repeats (RLC used only windows fully inside the episode). Norm statistics use the same chunks. |

**Data.** Training sample `split_train44.json`: 40 of the 90 training episodes per skill (160 episodes, about 44 %),
stratified by collection shard batch and a superset of `split_train25.json` (tools/pi05/make_train44.py, seed 0).
Validation unchanged: the 40 held-out episodes of `split.json`.

**Framework.** RLC's openpi/JAX code is the reference implementation, so it is used as is when JAX runs on the
DGX Spark (aarch64, GB10 sm_121, CUDA 13). Check: `tools/pi05/check_jax_spark.py` (GPU matmul, PiBehavior forward
and one train step at full size). Status at writing: the RLC venv on the Spark sees the GPU (jax 0.5.3,
`CudaDevice(id=0)`); the forward/train-step check was interrupted by the Spark going offline. If JAX turns out not to
be workable, the techniques above are ported onto LeRobot 0.7's PyTorch pi05 policy instead and this file is updated.

**Verified so far (CPU, tiny test model, synthetic data, separate CPU machine).** Norm statistics and correlation Cholesky,
FAST tokenizer training, the full data/transform pipeline, model initialisation with our 4 tasks × 5 stages, 4
optimizer steps through upstream `train.py`, checkpoint save/restore, offline evaluation and the robot wrapper's
receding-horizon loop with inpainting and stage voting. Not yet verified: anything on the GPU, real data, real
weights, accuracy.
