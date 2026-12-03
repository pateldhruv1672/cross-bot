# Policy evaluation from recorded runs

Every closed-loop evaluation episode the harness recorded (127 valid episodes across ACT, GR00T N1.7, LiLa-WAM and pi0.5, plus the cuRobo expert and demo-replay references) re-analysed from its per-step logs. No new simulation: each `steps.jsonl` already holds joint states, commanded targets, gripper-tip and cup poses at 15 Hz.

Three analyses:

1. **A/B tests**: paired comparisons per scene with exact sign-flip p-values, and CUPED variance reduction (covariate: the cup's start distance to its target, fixed before the policy acts).
2. **Scripted vs model**: each fine-tuned model's joint states and trajectory against the scripted demonstrations and the scripted run of the same scene.
3. **Training vs inference distributions and drift**: the training dataset (`crossbot-serve100`, 400 demonstrations, 92,670 frames) against what the policies did in closed loop: scene novelty, joint-state distributions, per-step distance to the training data over time, and commanded actions.

## Findings

- **Success cannot rank the learned S1 policies**: all are 0/n (Wilson upper bound 20–49%). Variance reduction cannot tighten an interval around a constant zero, so the comparisons use continuous outcomes.
- **Reach separates them** (dev scenes): GR00T gets the gripper about as close to the cup as the expert (h2 +6 mm, h8 +16 mm), ACT s1 delta +101 mm, LiLa-WAM +86 mm. GR00T beats ACT and LiLa (h2: p < 0.001; h8: p = 0.010 and 0.021 after CUPED). ACT vs LiLa: no difference (≈280 scenes needed).
- **GR00T knocks the cup over** in 10/15 (h2) and 5/10 (h8) episodes. No policy moves the cup measurably toward the outlet.
- **The evaluation scenes are not out of distribution**: every dev and training-scene cup start lies inside the training spread, 2–23 mm from the nearest demonstration (demo-to-demo spacing: median 10 mm, p95 23 mm).
- **The failures are closed-loop drift**: every learned S1 policy leaves the training data during the rollout (median 74–84% of steps beyond the 99th-percentile demo-to-demo distance on dev scenes, first sustained exit after 8–14 s), while the expert stays inside (12/15 never leave). Episodes that spend longer outside the training data end further from the cup (Spearman ρ = 0.32, p = 0.013, n = 59).
- **Fine-tuning pushed the joints to their limits**: models follow the scripted joints for 2–3 s, then overshoot where the scripted run slows for the grasp and park joints at their limits (GR00T medians −6.28 on j5, +6.28 on j7; all models j2 = 2.09, j6 = 3.14), while the demonstrations stay inside the range.
- **Commands are unlike the demonstrations**: in the demonstrations no step changes a joint target by more than 0.072 rad; GR00T h8 reaches 0.48 rad (99th percentile) and LiLa-WAM 0.33 rad, consistent with discontinuities between action chunks. ACT commands targets 1–2.2 rad away from the current joint (95th percentile; demonstrations 0.04 rad), consistent with the joint-wrap / IK-branch multimodality in the demonstrations.
- **Training-scene checks (5 scenes, descriptive only; exact paired tests cannot go below p = 0.0625)**: pi0.5 completes S2 in 2/4 and ACT completes S3 in 2/4.
- **CUPED** removes up to 47% of the variance of paired reach differences on dev scenes and turns two borderline results (p = 0.033 and 0.043) into clear ones (0.010 and 0.021). On 5 scenes it cannot help: estimating θ costs a degree of freedom.

## A/B tests (S1, dev scenes, reach gap in mm)

![Paired comparisons](figures/ab_forest_reach_dev.png)

| Comparison | n | Mean A−B | 95% CI | p | Adjusted 95% CI | Adjusted p | Variance removed | Scenes for 80% power |
|---|---|---|---|---|---|---|---|---|
| ACT s1 (delta) vs GR00T N1.7 h2 | 15 | 95 | [44, 146] | <0.001 | [52, 138] | <0.001 | 35% | 5 |
| GR00T N1.7 h2 vs LiLa-WAM (delta) | 15 | -80 | [-117, -44] | <0.001 | [-112, -49] | <0.001 | 32% | 4 |
| ACT s1 (delta) vs GR00T N1.7 h8 | 10 | 83 | [6, 160] | 0.033 | [15, 151] | 0.010 | 34% | 9 |
| GR00T N1.7 h8 vs LiLa-WAM (delta) | 10 | -65 | [-130, 1] | 0.043 | [-116, -13] | 0.021 | 47% | 9 |
| ACT s1 (delta) vs LiLa-WAM (delta) | 15 | 15 | [-35, 65] | 0.530 | [-36, 66] | 0.518 | 4% | 276 |
| GR00T N1.7 h2 vs GR00T N1.7 h8 | 10 | -6 | [-30, 19] | 0.617 | [-32, 20] | 0.605 | 5% | 252 |

### Success and tipping

| Scenes | Skill | Policy | Success | 95% Wilson | Cup tipped |
|---|---|---|---|---|---|
| dev | S1 | ACT s1 (absolute) | 0/4 | 0–49% | 1 |
| dev | S1 | ACT s1 (delta) | 0/15 | 0–20% | 3 |
| dev | S1 | GR00T N1.7 h2 | 0/15 | 0–20% | 10 |
| dev | S1 | GR00T N1.7 h8 | 0/10 | 0–28% | 5 |
| dev | S1 | LiLa-WAM (delta) | 0/15 | 0–20% | 5 |
| dev | S1 | cuRobo expert | 15/15 | 80–100% | 0 |
| train | S1 | ACT s1 (delta) | 0/5 | 0–43% | 1 |
| train | S1 | ACT s1 (delta, 3-step exec) | 0/5 | 0–43% | 0 |
| train | S1 | Demo replay | 5/5 | 57–100% | 0 |
| train | S1 | LiLa-WAM (delta) | 0/5 | 0–43% | 1 |
| train | S1 | π0.5 LoRA60 ckpt3000 | 0/5 | 0–43% | 1 |
| train | S2 | ACT s2 | 0/5 | 0–43% | 0 |
| train | S2 | π0.5 LoRA60 ckpt3000 | 2/4 | 15–85% | 0 |
| train | S3 | ACT s3 | 2/4 | 15–85% | 2 |
| train | S3 | π0.5 LoRA60 ckpt3000 | 0/5 | 0–43% | 3 |
| train | S4 | ACT s4 | 0/5 | 0–43% | 1 |
| train | S4 | π0.5 LoRA60 ckpt3000 | 0/5 | 0–43% | 2 |

## Scripted vs model

### Joint states: scripted demonstrations vs fine-tuned models

![Joint states](figures/joint_states_scripted_vs_models_s1.png)

S1, left arm, every recorded frame: median [5%, 95%] in rad. xArm7 limits: j2 [−2.06, 2.09], j4 [−0.19, 3.93], j6 [−1.69, 3.14], j1/j3/j5/j7 ±6.28.

| Source | j1 | j2 | j3 | j4 | j5 | j6 | j7 |
|---|---|---|---|---|---|---|---|
| scripted demos (training) | -0.48 [-3.0, +2.4] | +0.44 [-1.0, +1.4] | +0.77 [-2.1, +3.0] | +0.73 [+0.4, +1.3] | -1.68 [-2.4, -0.0] | +1.96 [+1.5, +2.7] | +2.46 [-3.6, +3.1] |
| cuRobo expert | -0.42 [-2.8, +2.9] | +0.50 [-1.0, +1.3] | +0.83 [-2.4, +2.9] | +0.56 [+0.4, +1.2] | -1.68 [-2.6, +3.8] | +1.95 [+1.3, +2.7] | +1.52 [-3.5, +3.2] |
| GR00T N1.7 h2 | -0.55 [-2.8, -0.1] | +2.06 [+0.4, +2.1] | +3.44 [+0.3, +5.6] | +1.31 [+0.1, +2.7] | -6.28 [-6.3, -1.7] | +3.12 [+1.7, +3.1] | +6.28 [+2.6, +6.3] |
| GR00T N1.7 h8 | -0.69 [-3.0, -0.2] | +2.02 [+0.1, +2.1] | +2.45 [+0.6, +5.7] | +1.20 [+0.4, +2.9] | -6.24 [-6.3, -1.7] | +2.90 [+1.3, +3.1] | +6.28 [+1.3, +6.3] |
| ACT s1 (delta) | -1.42 [-3.8, +1.7] | +1.22 [-0.5, +2.1] | +1.65 [-1.2, +4.7] | +0.26 [-0.2, +1.2] | -2.75 [-6.3, -1.4] | +2.64 [+1.8, +3.1] | +2.79 [-0.8, +5.9] |
| ACT s1 (absolute) | -1.72 [-3.0, -0.1] | +0.33 [-0.4, +0.8] | +2.02 [+0.5, +3.3] | +0.77 [+0.4, +1.2] | -1.53 [-1.9, -0.9] | +1.95 [+1.6, +2.4] | +0.51 [-3.4, +3.2] |
| LiLa-WAM (delta) | -0.66 [-2.6, +2.8] | +1.97 [-0.0, +2.1] | +1.06 [-1.8, +5.1] | +0.92 [-0.2, +1.3] | -2.91 [-6.3, -1.2] | +3.14 [+2.0, +3.1] | -3.04 [-6.3, +6.3] |

- The scripted demonstrations keep every joint inside its range. Wrist joint 7 is bimodal: 37 of 100 demos end near −3.3 rad and 63 near +2.5 to +3.1 rad, two configurations about 2π apart.
- After fine-tuning, the models park joints at their limits: GR00T's medians are −6.28 on j5 and +6.28 on j7 (±2π), and every model reaches j2 = 2.09 and j6 = 3.14. No demonstration goes there.

### Each model run against the scripted run of the same scene

![Deviation from scripted](figures/deviation_from_scripted_s1_dev.png)

![Scene 60001 joint by joint](figures/scene_dev_S1_60001_joints.png)

| Scenes · skill | Model | Runs | Joints split (> 0.5 rad) | First joint off (> 0.25 rad) | Gripper leaves scripted path (> 5 cm) | Mean joint gap (rad) | Mean path gap (mm) |
|---|---|---|---|---|---|---|---|
| dev · S1 | ACT s1 (absolute) | 4 | 0.4 s | j7 (4/4) | 0.8 s | 2.32 | 113 |
| dev · S1 | ACT s1 (delta) | 15 | 0.6 s | j7 (11/15) | 1.4 s | 2.98 | 96 |
| dev · S1 | GR00T N1.7 h2 | 15 | 0.3 s | j7 (9/15) | 1.1 s | 3.39 | 91 |
| dev · S1 | GR00T N1.7 h8 | 10 | 0.3 s | j7 (8/10) | 1.3 s | 2.44 | 97 |
| dev · S1 | LiLa-WAM (delta) | 15 | 0.6 s | j7 (7/15) | 1.1 s | 2.71 | 107 |
| train · S1 | ACT s1 (delta) | 5 | 2.4 s | j7 (4/5) | 1.7 s | 0.81 | 84 |
| train · S1 | ACT s1 (delta, 3-step exec) | 5 | 0.6 s | j2 (3/5) | 1.0 s | 4.07 | 177 |
| train · S1 | LiLa-WAM (delta) | 5 | 0.6 s | j7 (2/5) | 0.7 s | 2.74 | 115 |
| train · S1 | π0.5 LoRA60 ckpt3000 | 5 | 0.5 s | j1 (2/5) | 0.9 s | 4.32 | 168 |
| train · S2 | ACT s2 | 5 | 0.3 s | j6 (2/5) | – | 0.90 | – |
| train · S2 | π0.5 LoRA60 ckpt3000 | 4 | 11.3 s | j4 (3/4) | – | 0.40 | – |
| train · S3 | ACT s3 | 4 | 0.3 s | j5 (2/4) | – | 1.55 | – |
| train · S3 | π0.5 LoRA60 ckpt3000 | 5 | 7.0 s | j5 (2/5) | – | 1.35 | – |
| train · S4 | ACT s4 | 5 | 0.5 s | j2 (2/5) | – | 2.29 | – |
| train · S4 | π0.5 LoRA60 ckpt3000 | 5 | 0.5 s | j7 (4/5) | – | 1.53 | – |

- The models track the scripted joints for the first 2–3 s (the approach). When the scripted run decelerates for the grasp, they keep moving in the same direction until joints hit their limits, so the gap grows to 3–5 rad and the gripper ends 90–110 mm (median) off the scripted path.
- Joint 7 (wrist roll) is the first joint to go wrong in most dev runs, consistent with the bimodal wrist configuration in the demonstrations.
- Reference: cuRobo expert on dev scenes, the replayed demonstration on training scenes (S1), and the recorded demonstration of that run for S2–S4. For S2–S4 the comparison uses motion relative to each run's own start, because the expert prefix before those skills can end in a different arm configuration than the recorded demo (up to 2 rad on one joint). Joint differences are wrapped to ±π.

## Training vs inference

### Scene novelty

![Cup start positions](figures/scene_novelty_cup_start.png)

### Drift over time

Distance from each rollout step to the nearest training state of the same skill (acting-arm joints, standardised by the training mean and spread). The dashed line is the 99th percentile of the distance between a demonstration and the nearest frame of a different demonstration.

![Drift over time](figures/drift_over_time_s1_dev.png)

| Scenes | Skill | Policy | Episodes | Steps outside training data (median) | First sustained exit (median) | Never left |
|---|---|---|---|---|---|---|
| dev | S1 | ACT s1 (absolute) | 4 | 25% | 3.3 s | 1 |
| dev | S1 | ACT s1 (delta) | 15 | 75% | 13.1 s | 0 |
| dev | S1 | GR00T N1.7 h2 | 15 | 83% | 8.5 s | 1 |
| dev | S1 | GR00T N1.7 h8 | 10 | 74% | 13.9 s | 0 |
| dev | S1 | LiLa-WAM (delta) | 15 | 76% | 13.0 s | 0 |
| dev | S1 | cuRobo expert | 15 | 0% | 12.7 s | 12 |
| train | S1 | ACT s1 (delta) | 5 | 62% | 14.4 s | 1 |
| train | S1 | ACT s1 (delta, 3-step exec) | 5 | 93% | 3.9 s | 0 |
| train | S1 | Demo replay | 5 | 0% | – | 5 |
| train | S1 | LiLa-WAM (delta) | 5 | 86% | 7.5 s | 0 |
| train | S1 | π0.5 LoRA60 ckpt3000 | 5 | 84% | 8.8 s | 0 |
| train | S2 | ACT s2 | 5 | 0% | – | 5 |
| train | S2 | π0.5 LoRA60 ckpt3000 | 4 | 0% | – | 4 |
| train | S3 | ACT s3 | 4 | 0% | 20.5 s | 3 |
| train | S3 | π0.5 LoRA60 ckpt3000 | 5 | 0% | 31.1 s | 3 |
| train | S4 | ACT s4 | 5 | 0% | – | 5 |
| train | S4 | π0.5 LoRA60 ckpt3000 | 5 | 57% | 26.7 s | 0 |

### Joint positions

![Joint distributions](figures/joint_distributions_s1_dev.png)

Share of S1 rollout steps outside the 0.5–99.5% training range, dev scenes:

| Policy | j1 | j2 | j3 | j4 | j5 | j6 | j7 |
|---|---|---|---|---|---|---|---|
| ACT s1 (absolute) | 0% | 0% | 0% | 0% | 0% | 0% | 1% |
| ACT s1 (delta) | 2% | 38% | 13% | 46% | 46% | 36% | 25% |
| GR00T N1.7 h2 | 0% | 75% | 25% | 30% | 78% | 72% | 75% |
| GR00T N1.7 h8 | 0% | 64% | 12% | 21% | 70% | 57% | 63% |
| LiLa-WAM (delta) | 3% | 56% | 13% | 23% | 51% | 66% | 33% |
| cuRobo expert | 5% | 0% | 3% | 0% | 0% | 5% | 5% |

### Commanded actions

![Action shift](figures/action_shift_s1_dev.png)

| Scenes | Policy (S1) | 95th pct target − current (rad) | 99th pct step change (rad) | Max step change (rad) |
|---|---|---|---|---|
| demos | training demos | 0.036 | 0.071 | 0.072 |
| dev | cuRobo expert | 0.036 | 0.071 | 0.071 |
| dev | GR00T N1.7 h2 | 0.139 | 0.078 | 0.145 |
| dev | ACT s1 (delta) | 1.008 | 0.110 | 1.467 |
| dev | ACT s1 (absolute) | 2.194 | 0.181 | 4.937 |
| dev | LiLa-WAM (delta) | 0.275 | 0.331 | 0.943 |
| dev | GR00T N1.7 h8 | 0.486 | 0.478 | 0.622 |
| train | Demo replay | 0.035 | 0.071 | 0.071 |
| train | ACT s1 (delta, 3-step exec) | 0.089 | 0.105 | 0.135 |
| train | ACT s1 (delta) | 1.328 | 0.128 | 1.420 |
| train | π0.5 LoRA60 ckpt3000 | 0.142 | 0.141 | 0.854 |
| train | LiLa-WAM (delta) | 0.274 | 0.331 | 0.968 |

## Method

- **Episodes**: steps under policy control only (phase `policy_*`); references use all steps. Episodes with < 100 policy steps are aborted starts and excluded (4: 6 of 10 ACT s1 absolute dev episodes, so that model has 4 valid dev episodes and appears in the success table only).
- **Reference per scene**: cuRobo expert on dev scenes (15/15), replay of the recorded demonstration on training scenes (5/5). Target = where the reference left the cup; reach gap = closest gripper-tip-to-cup distance minus the reference's.
- **Cup progress** = 1 − final / start distance to the target, clipped to [−1, 1]. **Tipped** = final tilt > 30°.
- **Paired test**: difference per shared scene, t-interval (n − 1 df), exact sign-flip p over all 2ⁿ sign patterns. **CUPED**: d_adj = d − θ(x − x̄), θ = Cov(d, x)/Var(x), x = cup start distance to target; interval with n − 2 df. Sensitivity covariate (reference duration) gives the same conclusions.
- **Drift**: 1-nearest-neighbour distance in standardised acting-arm joint space to the training frames of the same skill (S1–S3 left arm, S4 right arm). Threshold = 99th percentile of the leave-one-demonstration-out distance. Sustained exit = 8 consecutive steps (0.5 s) beyond it.
- **Training reference**: all 100 demonstrations per skill in `crossbot-serve100`. Individual models trained on subsets (pi0.5: 60 runs; GR00T: 22 single-branch runs; ACT s2–s4 and LiLa-WAM: 25% samples), so for those models the distances are a lower bound on their own shift.
- **Caveats**: training-scene runs are sanity checks on scenes the policies were trained on; GR00T h2 is a post-hoc variant; one evaluation per policy and scene, so per-scene run-to-run noise is not measured.

## Reproduce

```bash
# on each machine that holds runs (read-only on the run folders)
python tools/eval/policy_analysis/reduce_episodes.py ~/Dhruv/sim-eval/groot_c2s_s1_v1 out/spark_s1.json.gz
python tools/eval/policy_analysis/reduce_episodes.py ~/Dhruv/sim-eval/northstar/dev_c3_lila_s1 out/ns_dev_c3_lila_s1.json.gz
python tools/eval/policy_analysis/reduce_episodes.py ~/Dhruv/sim-eval/northstar/dev_c2_act_s1 out/ns_dev_c2_act_s1.json.gz
python tools/eval/policy_analysis/reduce_episodes.py ~/Dhruv/sim-eval/northstar/tsc_lila_chain out/ns_tsc_lila_chain.json.gz
python tools/eval/policy_analysis/reduce_episodes.py C:/Users/Dhruv/robotics/northstar-laptop-runs out/laptop.json.gz
python tools/eval/policy_analysis/reduce_training.py ~/Dhruv/data/crossbot-serve100 out
# anywhere
python tools/eval/policy_analysis/analyze.py --rollouts out --train out/train_serve100.npz --train-eps out/train_serve100_eps.json --out docs/thesis/policy_evaluation/results
python tools/eval/policy_analysis/make_figures.py --results docs/thesis/policy_evaluation/results/results.json --trajectories docs/thesis/policy_evaluation/results/trajectories.json --out docs/thesis/policy_evaluation/figures
```

`results/trajectories.json` (per-scene trajectories, 2.6 MB) is written by `analyze.py` and not committed.

The reduced inputs used for the numbers above are archived with the thesis data (`policy-comparison/raw_*.json.gz`, `train_serve100.npz`).
