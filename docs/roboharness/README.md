# RoboHarness baseline (crossbot/roboharness)

Faithful re-implementation of **RoboHarness** (Huang et al., arXiv 2607.18060v3): a harness that wraps heterogeneous
robot policies as skills with policy cards, routes subtasks with understanding skills and an orchestration agent,
keeps per-policy episodic memory of successful trajectories and an execution log, bridges policy handoffs with the
**Memory Bridge** (local ranking-SVM progress score + memory support + motion cost), and evolves parameters, routing
code and cards from execution evidence. It is the main baseline of the Cross-Bot thesis.

- What the paper specifies (equations, constants, settings): [PAPER_SPEC.md](PAPER_SPEC.md)
- Every deviation and unspecified choice, with reasons: [DEVIATIONS.md](DEVIATIONS.md)
- Status: train-ready and inference-ready code with unit tests and a CPU replay smoke. **Not trained, not evaluated
  in simulation yet** (training jobs own the GPUs; evaluation starts after the ACT/WAM runs finish).

## Layout
```
crossbot/roboharness/   ranksvm, state, kinematics, memory, encoders, cards, bridge, understanding, agent,
                        routing_code, evolution, policies, motion, orchestrator, team, train, run_eval, config
crossbot/roboharness/envs/   base (interface), coffee (Isaac, in multitable), behavior (OmniGibson), replay (CPU smoke)
configs/roboharness/    base.yaml, coffee_isaac.yaml, behavior_six.yaml, smoke_replay.yaml, cards/{coffee,behavior,smoke}
tests/roboharness/      bridge math, ranking SVM, memory, cards, routing code, evolution, orchestrator, team, adapters
tools/roboharness/      serve_rlc.sh (BEHAVIOR pi0.5 server), check_fk_vs_planner.py
```
One YAML file defines an experiment (`extends: base.yaml`; paper-fixed values are marked `[paper]`).

## Environments and policies
| Env | Policies (cards) | Planner for bridges |
|---|---|---|
| Isaac coffee_lab (xArm-7 bimanual, open-cup serving chain, 4 skills) | `act` (ACT per skill via tools/eval/policy_server.py), `scripted_expert_v3` (cuRobo expert, TAMP role, 5-10 % pose noise) | cuRobo service `cupdemo-mt-planner-18735` (100.104.2.79:18735, protocol client only) |
| BEHAVIOR-1K (R1Pro, tasks 0 1 5 16 18 22) | `pi05_rlc` (RLC checkpoints over websocket), `og_primitives` (OmniGibson semantic primitives) | OmniGibson cuRobo motion generator |
| Replay (CPU smoke) | `replay_a`, `replay_b` (recorded actions) | linear joint planner (bridge planned, not executed) |

## Train (offline, no policy is retrained)
All on the DGX Spark from the worktree root, Python `~/Dhruv/envs/lerobot/bin/python` (BEHAVIOR banks: `behavior` env).
```bash
export PYTHONPATH=$PWD PY=~/Dhruv/envs/lerobot/bin/python
# 1. episodic banks from each policy's successful training trajectories (FK states + SigLIP2/DINOv2/BGE embeddings)
$PY -m crossbot.roboharness.train build-banks --config configs/roboharness/coffee_isaac.yaml
# 2. select the paper-unspecified bridge settings on VALIDATION runs (held-out ranking accuracy, support coverage)
$PY -m crossbot.roboharness.train calibrate-bridge --config configs/roboharness/coffee_isaac.yaml --queries 200
#    copy the selected c_svm / k_vis / segment_radius / eps_support into the experiment YAML (reported, not hidden)
# 3. evolution phase on development scenes; saves cards, parameters, routing code and grown banks
$PY -m crossbot.roboharness.train evolve --config configs/roboharness/behavior_six.yaml      # replay/behavior envs
#    coffee: run the Isaac evaluation on dev scenes with evolution.enabled: true; state is saved to <run_dir>/state
# BEHAVIOR banks need the six tasks' demonstrations first:
conda run -n behavior python -m crossbot.roboharness.train download-behavior --config configs/roboharness/behavior_six.yaml
conda run -n behavior python -m crossbot.roboharness.train build-banks --config configs/roboharness/behavior_six.yaml
```
Expected compute: coffee banks (360 train episodes, stride 3, 3 cameras) ≈ 95k image embeddings per policy: about
15-25 min per bank on the GB10 GPU (`encoders.device: cuda`), several hours on CPU. Calibration: minutes. Evolution: as
many simulated episodes as the dev split (coffee ≈ 3-6 min per serving episode; BEHAVIOR tens of minutes per episode).

## Inference / evaluation
```bash
# CPU smoke: one recorded validation run through the whole harness (label: smoke, no policy quality claim)
$PY -m crossbot.roboharness.run_eval --config configs/roboharness/smoke_replay.yaml --split val
# Isaac coffee_lab: needs the ACT policy server (tools/eval/policy_server.py) and the free planner on :18735
$PY -m crossbot.roboharness.run_eval --config configs/roboharness/coffee_isaac.yaml            # prints command
$PY -m crossbot.roboharness.run_eval --config configs/roboharness/coffee_isaac.yaml --launch   # runs multitable
# BEHAVIOR six tasks: start the pi0.5 server, then evaluate in the behavior env (10 instances per task, SR/PS)
tools/roboharness/serve_rlc.sh 8000 &
conda run -n behavior python -m crossbot.roboharness.run_eval --config configs/roboharness/behavior_six.yaml --split test
```
Evolution protocol: as in the paper, the default evaluation keeps evolution ON and retains validated changes and memory
across the trials of the SAME task (one harness per task; nothing carries across tasks). The optional `train evolve`
phase on dev scenes plus `evolved_state: <dir>` and `evolution.enabled: false` gives a frozen-test variant; report
which one was used.

ACT server for the coffee runs: `~/Dhruv/envs/lerobot/bin/python tools/eval/policy_server.py --config <server.json>
--port 18790` with `{"name": "act", "device": "cuda", "skills": {"1": {"ckpt": ".../act_s1/checkpoints/last/pretrained_model"},
..., "4": {...}}}` (act_s1 Spark; act_s2..s4 copied from the laptop queue).

Outputs: `<run_dir>/execution_log.jsonl` (H), `episodes.jsonl`, `results.json` (per-task SR/PS, means, config hash,
agent and encoder kind), `state/` (evolved cards, parameters, routing-code history, banks).

The coffee runner plugs into `tools/datagen/multitable.py --policy-config <json>` with `{"runner": "roboharness",
"config": ..., "run_dir": ...}`; scene build, physics, recorder, completion conditions and brew rule are the ACT
evaluation's, so baselines are compared under one protocol.

## Team mode (thesis RQ1)
`crossbot.roboharness.team.TeamRunner`: one RoboHarness instance per robot; tasks offered on the Cross-Bot EventLog,
claimed first-come with fenced leases, completed with evidence. Reports team throughput. See DEVIATIONS D-TEAM-1.

## Tests
```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $PY -m pytest -q tests/roboharness
```
(`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` avoids the ROS Jazzy pytest plugins on the Spark.)

## Faithful vs deviated (summary)
Faithful: problem formulation, components, node contents, raw state + per-bank min-max normalisation, hierarchical
retrieval, signed-offset labels and their normalisation, pairwise ranking SVM objective, support region, objective
with λ = 0.2, θ = 0.9 lowered by 0.02 within 10 s, motion-planned bridge, reassessment after bridges, memory update on
success, execution log, directional grid tuning, validation-before-retention, same-task retention, pose noise.
Deviated (main): open 8B model instead of GPT-5.5 Codex, our prompts, restricted code editing, score/cost scaling for
θ and λ, coffee policy library (ACT + scripted expert), RLC π0.5 checkpoints and OmniGibson primitives on BEHAVIOR,
verifier-based stage termination, no SIMPACT/PDDLLM, team mode. Details: DEVIATIONS.md.
