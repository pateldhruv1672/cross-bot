# Pre-registration: S3, S4, S5 (E1, E2), owner `policy`

Committed before any result run of this package. Author: Mana `strategy_policy` workstream, 2026-11-12.
Design: `docs/strategies/policy.md`. Changes after this commit are amendments with their own commit and reason.

## Data and split (fixed)
- Source: press QA accept candidates `~/Dhruv/data/press_qa/press_qa_v4.jsonl` (`decision == accept_candidate`,
  86 episodes, Isaac Sim, scripted cuRobo expert, privileged targets, diagnostic, `excluded_from_training`).
- Split: the existing layout-grouped QA split (train 76, held-out 10: layouts L5, R1). Leading stale frames trimmed
  (`trim_start`) as in `tools/datasets/export_press_qa.py`.
- **Held-out episodes are not loaded by any stage-0 run** (exports, smoke, measurements use `--split train`). No
  design choice (pointmap range, mask dilation, action representation) is made from data; all constants above are
  fixed a priori (R = 1.5 m, depth range 0.15-2.5 m = depth3, Cloak k = 16, fill black).

## Stage 0: runnable now (evidence class: recorded simulation data; pipeline, not performance)

| Measure | Definition | Gate (pass/fail) or report |
|---|---|---|
| M1 | FK(q) vs recorded TCP: spread of `T_rec FK(q)^-1` per arm per episode | gate: p100 < 0.1 mm and < 0.1 deg |
| M2 | gripper-frame inverse: `compose_delta(FK(q), delta)` vs `FK(q_cmd)`, every step, both arms | gate: < 1e-9 m and < 1e-9 rad |
| M3 | IK from the (float32) gripper-frame action to joints, acting arm, every 5th step | gate: p100 < 1e-5 m, < 1e-4 rad; report joint deviation from the commanded q |
| M4 | per-dimension std of joint vs gripper-frame actions | report |
| M5 | pointmap valid fraction, clipped fraction, quantization error per camera role | gate: decode error within the analytic bound everywhere; report the rest |
| M6 | wrist camera pose vs Cloak nominal flat stand (from recorded `T_world_cam`, TCP and FK) | report; hypothesis: within 10 mm / 2 deg |
| M7 | Cloak mask fraction (raw and k=16 dilated), acting vs idle wrist | report; hypothesis: acting-wrist median raw <= 1 % (Cloak reported ~0.1 % for this stand) |
| L | loader QA (`tools/datasets/qa_lerobot.py`) on each condition's export | gate: ok=true (exact state/action/geometry, exact pointmap bytes, RGB PSNR >= 30 dB vs masked/unmasked source) |
| S | SmolVLA smoke per condition: `lerobot/smolvla_base`, seed 0, 20 steps, batch 8, num_workers 4, default optimiser, train split only, model discarded | gate: exit 0 and finite loss at every logged step; report step time, peak GPU memory, logged losses. **Losses are not compared between conditions** (20 steps, one seed) |

Smoke runs only when `state/slots/spark_isaac` is empty and `nvidia-smi` shows no Isaac process, under
`systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0`. pi0.5 smoke is attempted only if the HF token has
gated access to `google/paligemma-3b-pt-224` (it did not on 2026-11-12); otherwise SmolVLA is the stated stand-in.

Stop rules (stage 0): a gate failure is reported as a failure and investigated in code; no threshold is changed after
seeing data. One rerun of a smoke is allowed only for an infrastructure cause outside the condition (OOM from another
job, killed scope), logged with both attempts. No hyperparameter changes between conditions.

## Stage 1: E1 and E2 proper (pre-registered here, NOT authorised to run)

E1 (S3, S4): train one policy per condition A0, B1, B2, G on the same train split, same seed set {0, 1, 2}, same steps,
batch and optimiser (pi0.5 if gated access exists, else SmolVLA, stated per table), checkpoint = last step (no
selection on held-out). Evaluate closed loop in Isaac on fresh held-out press scenes: >= 20 per condition, the same
scene list (seeds fixed before training) for every condition, layouts not in the train split. Primary metric: verified
press success (`verify_press`, privileged simulator state used only as the evaluator). Secondary: collisions/idle-arm
motion, time to success. Comparison: paired by scene, success difference with Wilson 95 % CIs; B2 vs A0 is the S3
question, B2 vs B1 the #70 question, G vs A0 the S4 question.

E2 (S5): Z0/Z1 Cloak zero-shot mask off/on; F0/F1 Cloak fine-tuned on flat-mount demos mask off/on; M vs A0 for the
LeRobot policy. Same held-out scene protocol. Needs the flat-mount DROID-format data listed in the design note.

Blocked by: training authorisation (none beyond smoke), Gemma access for pi0.5 (#70), depth baseline decision (#70),
dataset release (contact sheets, contact log, camera baseline fix, licence), Cloak weights extraction/serving check,
closed-loop policy client verification, cup skills for E2 tasks beyond press.


## Amendment A1 (2026-11-12 18:35 PT, before the corrected smoke run; reason: harness defect)
The first smoke run (18:24-18:30 PT, script at `4e29f65`) passed `--policy.path=lerobot/smolvla_base` without
`--policy.input_features`/`--policy.output_features`, so the policy kept the pretrained features (3 cameras, state 6,
action 6). B1 and B2 therefore did NOT feed depth3/pointmap images to the model: their logged losses and gradient norms
are identical to A0 at every logged step. That run is reported as **invalid for B1/B2** (all 5 exited 0 with finite
losses, but the condition was not exercised) and is kept with its hashes. The script now sets the policy features
explicitly per condition (images incl. depth1-3/pointmap1-3; state 16 or 20; action 16 or 14) and fails a condition
when the logged config lacks them. All five conditions are rerun once with this harness so the five remain equivalent.
Nothing else changes: same model, seed 0, 20 steps, batch 8, train split, losses not compared. This is a harness
correction, not a retry to improve results; no further reruns.
