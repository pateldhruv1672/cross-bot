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
| 13 | Vision backbone "frozen" | **Kept as upstream** | Upstream runs SigLIP in eval mode but still updates its weights; we do the same (full fine-tune of the VLM, as Physical Intelligence recommends). `PI05_FREEZE_VISION=1` exists but is not used. |
| 14 | EMA 0.99, AdamW, warmup 1000 + cosine 1e-4 → 1e-5 | **Adapted: EMA dropped** | AdamW and the schedule as upstream; the cosine decays over our step budget. EMA does not fit on the DGX Spark next to the shared services: params + EMA + AdamW moments are 50.7 GB live after init and the first step exhausts memory (4 attempts at batch 8-16, 24 Nov). Without EMA a batch-16 step leaves 27 GB free. `PI05_EMA=none` in every run. |
| 19 | orbax checkpoints of the full train state | **Adapted** | Only the inference parameters are saved, in bfloat16 (the policy loads them as bfloat16 anyway), plus norm stats and the FAST tokenizer; device-to-host copies limited to 1-2 GB at a time. Writing the AdamW moments as well needs a ~38 GB host copy (unified memory) and swapped the Spark. Runs therefore cannot resume from a checkpoint (`PI05_SAVE_TRAIN_STATE=1` restores upstream behaviour). |
| 15 | Train on all 50 tasks, then fine-tune 4 checkpoints on task subsets | **Dropped** | One model for our 4 skills. |
| 16 | Initialisation from openpi pi05_base | **Kept** | `gs://openpi-assets/checkpoints/pi05_base/params` through `PiBehaviorWeightLoader` (new task / stage / FAST / KV modules random). Initialising from the RLC BEHAVIOR checkpoint is a possible ablation only: its task and stage tables are sized for 50 BEHAVIOR tasks, so they would be dropped; not run unless cheap. |
| 17 | 32-dim action space, loss over all 32 dims | **Kept** | Our 16 dims are zero-padded to 32 as in openpi; the loss averages over all 32 like upstream. The per-dimension loss *names* in the training log follow BEHAVIOR's R1Pro layout; for us dims 0-6 are the left arm, 7 the left gripper, 8-14 the right arm, 15 the right gripper, 16-31 padding. |
| 18 | Training chunks | **Adapted** | Every frame is an anchor; past the episode end the last action repeats (RLC used only windows fully inside the episode). Norm statistics use the same chunks. |

**Data.** Training sample `split_train44.json`: 40 of the 90 training episodes per skill (160 episodes, about 44 %),
stratified by collection shard batch and a superset of `split_train25.json` (tools/pi05/make_train44.py, seed 0).
Validation unchanged: the 40 held-out episodes of `split.json`.

**Framework.** RLC's openpi/JAX code is used as is, but not with its pinned JAX. On the DGX Spark (aarch64, GB10
sm_121, CUDA 13) RLC's jax 0.5.3 (CUDA 12 build) aborts inside XLA's Triton GEMM path ("Unsupported conversion from
bf16 to f16", LLVM), and with Triton GEMMs disabled reaches only ~11 bf16 TFLOPs. A separate venv
(`~/Dhruv/pi05/venv-rlc13`: RLC's dependencies + jax 0.10.2 `[cuda13]`, flax 0.12.8, orbax 0.12, jaxtyping 0.2.36)
reaches ~100 bf16 TFLOPs (torch 2.15 cu132 on the same GPU: ~95). Three small compatibility shims in
`crossbot_pi05.install_rlc`, no model changes: `jax.make_mesh` axes default to `Auto` (jax >= 0.7 defaults to
`Explicit`, which breaks RLC's vmapped image augmentation); openpi `restore_params` reads orbax 0.12's `StepMetadata`;
checkpoint saving as in row 19. No PyTorch port was needed.

**Verified on the Spark (24 Nov).** Full-size train step (3,403.8 M parameters with the RLC heads, 15 flow samples)
at batch 8 and 16; pi05_base loads; data pipeline on the real frame cache; checkpoint save and reload; offline
evaluation; policy-server parity (bit-identical actions over 120 calls with deterministic XLA ops). Accuracy and
closed-loop behaviour are measured by the screening runs (`SCREENING.md`).
