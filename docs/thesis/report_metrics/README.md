# Report metrics: training and evaluation (Cross-Bot, DATA 299A)

Everything in this folder is rebuilt by `python build.py` from the extracts in `raw/`.

Status (rebuilt 2026-11-25 15:4x PT):
- pi0.5 LoRA60 stopped on purpose after checkpoint 4000 (of 5000). Held-out validation loss 0.0302 / 0.0203 / 0.0184 /
  0.0167 at steps 1000-4000. Step time rose from about 11 s to about 17 s at step 2000 (cause not established).
  Checkpoint 4000 is published at https://huggingface.co/dhruv1672/crossbot-pi05-lora60-coffee.
- Closed loop (fig05/fig06, tables/closed_loop_*): pi0.5 checkpoint 3000, all 20 training-scene runs (5 scenes x 4
  skills; S2 scene 233 invalid because the scripted stage before it failed). S1 0/5, S2 2/4, S3 0/5, S4 0/5. Training
  scenes only: a check that the policy reproduces its own data, not a result. Checkpoint 4000 has no closed-loop runs yet.

## Figures (`figures/`, PNG 200 dpi + PDF)
| File | Content |
|---|---|
| fig01_pi05_training | pi0.5 LoRA60: train loss, held-out validation loss (16 episodes, every 1000 steps), LR, grad norm, s/step, GPU memory |
| fig02_act_training | ACT per-skill: total loss, L1 loss, LR (no validation loss logged during ACT training) |
| fig03_lila_training | LiLa-WAM: training loss and held-out executed-action L1 per epoch (xArm absolute/delta, G1) |
| fig04_offline_action_error | Open-loop action error vs recorded actions and hold-still baseline; ACT S1 and pi0.5 per skill, by executed steps per prediction |
| fig05_closed_loop_success | Closed-loop, stage-isolated success per skill and scene on 5 TRAINING scenes (training-scene check, not a result) |
| fig06_closed_loop_distances | Closest gripper-to-cup distance and final cup-to-goal distance (goal = same scene's demonstration) |
| fig07_data_diagnostics | Demonstration consistency: posture modes raw vs wrapped, ambiguous futures, still frames at skill end |

## Tables (`tables/`)
- `train_*_steps.csv`: per-logged-step training metrics; `train_pi05_lora60_val.csv`: held-out validation loss; `train_lila_wam_epochs.csv`.
- `offline_action_error.csv`: open-loop errors with episode split and source file.
- `closed_loop_per_run.csv`: one row per run/scene/skill (validity, success, rule check, failure, distances, button travel).
- `closed_loop_summary.csv`: successes / valid runs per method and skill with Wilson 95% intervals.
- `data_diagnostics.csv`: values measured 2026-11-25 on the train60 split.

## Caveats (state these in the report)
- Simulation only (Isaac Sim 6.0.1). Closed-loop checks use TRAINING scenes and n = 1-5 per cell: not results.
- A run counts as valid only if the scripted stages before the tested skill succeeded.
- ACT S1 closed loop used the 25% delta checkpoint; S2-S4 the 25% absolute checkpoints.
- pi0.5 offline numbers use training episodes; ACT S1 offline numbers are on 10 held-out validation episodes (and 5 training episodes).
