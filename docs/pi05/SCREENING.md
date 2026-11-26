# pi0.5 screening on the xArm coffee skills: what works best

Goal (Dhruv, 24 Nov): fine-tune pi0.5 on the four xArm coffee skills and find the best recipe, following Physical
Intelligence's own guidance (their pi0.5, knowledge-insulation and real-time-chunking posts, the openpi docs and
maintainer answers) and the techniques of the
2025 BEHAVIOR Challenge winner (`TECHNIQUES.md`). Short runs with equal budgets compare recipes; the winner gets one
long run.

## Common setup (all arms)
- Data: `split_train44.json` (160 training episodes, 40 per skill, 36,432 frames), validation = the 40 held-out
  episodes of `split.json`. Frame cache `~/Dhruv/pi05/cache/xarm_serve100` (224 x 224, openpi `resize_with_pad`).
- Init: openpi `pi05_base`. Full fine-tune of the VLM (SigLIP + Gemma 2B) and the action expert. No LoRA, no frozen
  weights. No EMA (does not fit, `TECHNIQUES.md` row 14).
- Actions: arm joints as deltas from the current state, grippers absolute; horizon 30 (2 s at 15 Hz).
- Batch 16, AdamW, warmup 50 + cosine 1e-4 -> 1e-5 over the arm's steps, seed 0.
- One job at a time on the DGX Spark, as a systemd user unit (`pi05-<arm>`), memguard at MemAvailable < 6 GB.
- Budget per arm: 1,000 steps (16,000 samples, about 0.44 epochs), about 2.0 h.

## Arms
| Arm | Recipe | Normalisation | Task input | Losses |
|---|---|---|---|---|
| A | RLC (BEHAVIOR winner) | per-chunk-position z-score | 4 task embeddings + stage | flow (15 samples/VLM pass, correlated noise) + FAST 0.05 + stage 0.1; KV transform |
| B | plain openpi pi0.5 | global quantile (q01/q99) | text prompt per skill | flow only, standard noise, 1 sample |
| C | A with openpi's normalisation | global quantile (q01/q99) | as A | as A (correlation re-estimated in quantile space) |
| D | LoRA of the winner | only if memory forces it | | |

## Evaluation (each arm)
1. Offline: `eval_offline.py`, 40 validation episodes, anchors every 13 frames, ground-truth stage input: L1 over 12
   and 26 executed steps in absolute units, against hold-position.
2. Closed loop (harness agent's Isaac driver, never alongside training): S1 on the 5 training runs (788, 700, 233,
   55, 246) + 5 development scenes, inpainting execution (26 of 30). Synchronous execution (no inpainting) logged as
   a variant with the same checkpoint.

## Smoke run (24 Nov, arm A recipe, 40 steps, batch 16)
| Measurement | Value |
|---|---|
| Step time | 6.8-7.1 s (2.3 samples/s); first step incl. compile about 2.5 min |
| Memory | MemAvailable floor 27 GB during steps, 21 GB during the bf16 parameter save |
| Loss (action) | 1.048 at step 0 -> 0.342 at step 35 |
| Checkpoint | 5.0 GB (bf16 params + assets); reload OK |
| Offline, 8 val episodes, 156 anchors | L1@12 0.0386 vs hold 0.0255; L1@26 0.0686 vs hold 0.0489 (worse than hold: 40 steps only) |
| Server parity (120 calls, 6 chunks) | deterministic XLA ops: max diff 0.0; default flags: max 0.006 rad (GPU non-determinism); chunk 311 ms median |

## Results
(filled in per arm)
