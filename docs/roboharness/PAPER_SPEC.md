# RoboHarness: what the paper specifies

Source: Huang, Li, Hu, Qi, Xiao, Coates, Cao, Zhang, Zhang. *RoboHarness: Memory-Driven Orchestration of Heterogeneous
Robot Policies for Long-Horizon Planning*. arXiv 2607.18060v3 (29 Sep 2026), read in full including appendices A-D.
No official code release was found (checked 2026-11-24). Everything below is quoted or paraphrased from the paper; the
mapping to our code is in the last column.

## Problem (Sec. 3)
Policies Pi = {pi_1..pi_N}; each has achievable subtasks G_i and an unknown applicability region A_i ⊆ O × G_i.
Find subtasks tau = (g_1..g_T), assignments rho = (pi_k1..pi_kT) and bridge trajectories B = (b_1..b_{T-1}) so that
(o_t, g_t) ∈ A_kt; b_t starts from pi_kt's terminal state and should establish (o_{t+1}, g_{t+1}) ∈ A_k(t+1).
No task-specific pretraining of the orchestrator and no joint retraining of policies; online adaptation allowed.

## Components

| Paper | Specification | Code |
|---|---|---|
| Coding agent | Codex with GPT-5.5; decomposes, assigns, reassesses after each execution and after each bridge, inspects cards and code | `agent.py` (open model, D-AGENT-1) |
| Policy card | capabilities, interface requirements, constraints, assumptions, training tasks, execution statistics; updated from evidence | `cards.py`, `configs/roboharness/cards/` |
| Understanding: uncertainty | mean and variance of estimated object poses over a sliding window | `understanding.UncertaintyAssessment` |
| Understanding: visual | sim_vis(o,o') = α cos(e_sig(o), e_sig(o')) + (1-α) cos(e_dino(o), e_dino(o')); google/siglip2-base-patch16-224, facebook/dinov2-base, frozen | `encoders.py`, `memory.EpisodicBank.sim_vis` |
| Understanding: semantic | BAAI/bge-large-en-v1.5, cosine similarity of instruction/subtask vs stored descriptions | `understanding.semantic_context` |
| Understanding: input quality | exposure (mean grey, fractions below/above thresholds), sharpness (Laplacian variance), contrast (grey std), entropy (histogram); normalised and combined | `understanding.input_quality` |
| Understanding: state compatibility | distance of current state to retrieved states and local progress score (Memory Bridge machinery) | `bridge.MemoryBridge.compatibility` |
| Outputs | evidence, explicitly NOT calibrated success estimates | prompts say so |
| Memory bank M_i | successful trajectories of linked nodes; node: g(n), o(n), s~(n), z(n), text + visual embeddings | `memory.EpisodicBank`, `memory.Node` |
| Raw state | s~ = [p^T q^T θ^T]^T (EE position m, unit quaternion, joint angles rad) | `state.raw_state`, `kinematics.py` |
| Normalisation | s_t = (s~ - l_t) / max(u_t - l_t, ε) with the incoming bank's element-wise min/max at time t | `state.MinMaxNormalizer`, `EpisodicBank.normalizer` |
| Retrieval | N~ = TopK_Ktext sim_text(g, g(n)); N = TopK_Kvis over N~ of sim_vis(o, o(n)) | `EpisodicBank.retrieve` |
| Execution log H | complete chronological trace of successes and failures, incl. evolution actions and retain decisions | `memory.ExecutionLog` |
| Memory update | successful policy executions are linked and inserted into that policy's bank | `orchestrator._update_memory` |
| Bridge step 1 | anchors N_t = Retrieve_{M_k(t+1)}(g_{t+1}, ō_t) | `MemoryBridge.build` |
| Bridge step 2 | expand each anchor bidirectionally, same subtask and gripper state; (s_ij, Δt_ij) signed offsets | `EpisodicBank.expand` |
| Progress estimator | ŷ = y / max|y| ∈ [-1,1]; P = {(a,b): ŷ_a > ŷ_b}; min ½‖w‖² + C_svm Σ ξ_ab s.t. wᵀ(s_a − s_b) ≥ 1 − ξ_ab, ξ ≥ 0; f(s) = wᵀ s (ordering, not time/probability; anchor score not forced to 0) | `ranksvm.py` |
| Support region | R_conf = {s : min_{s̄∈S_ret} ‖s − s̄‖₂ ≤ ε} | `LocalProgressModel.in_support` |
| Target | s* = argmax f(s) − λ C_motion(s_t, s) s.t. s ∈ R_conf ∩ S_plan, f(s) ≥ θ; candidates sampled, filtered, ranked | `MemoryBridge.select` |
| C_motion | control steps required to reach the candidate | planner `steps` |
| Constants | λ_motion = 0.2; θ initial 0.9, lowered by 0.02 per failed round; 10 s limit | `bridge.PAPER_DEFAULTS` |
| Bridge execution | off-the-shelf motion controller from s_t to s*; agent reassesses observation and task context after it | `motion.py`, orchestrator re-routes after a bridge |
| Policy adaptation | SIMPACT (grasp poses) and PDDLLM (new logical representations) for TAMP; tuning exposed hyperparameters | `evolution.py` (D-EVO-1) |
| Harness refinement | agent fixes bugs, repairs interfaces, revises routing/coordination code; tunes retrieval counts, bridge support/score thresholds, acceptance criteria; changes evaluated by subsequent execution before retained | `routing_code.py`, `evolution.py` |
| Metadata update | cards record contexts of reliable execution and failure | `cards.PolicyCard.record`, evolution card updates |
| Directional tuning | discrete grid per parameter; agent picks increase / decrease / retain; separate module maps to grid value (not exhaustive search) | `evolution.DirectionalTuner` |
| Retention | validated changes persist across evaluation episodes; experience retained only across trials of the same task | `Evolution` per task, `run_eval` one harness per task |
| Pose noise | 5-10 % noise injected into simulator object poses | coffee expert stages (D-ENV-2) |
| Bank initialisation | each policy's bank initialised from successful trajectories of its dataset | `train build-banks` |

## BEHAVIOR-1K setting (App. D.1, D.3)
Policies available: π0.5 (their own fine-tune: action horizon 50, batch 256, LR warm-up 10k steps to 5e-5 then decay
over 20k, checkpoint at step 30k) and TAMP. Six tasks: 0 turning_on_radio, 1 picking_up_trash, 5 setting_mousetraps,
16 moving_boxes_to_storage, 18 tidying_bedroom, 22 putting_shoes_on_rack; 10 episodes per task; SR (binary) and PS
(progress score) averaged over tasks. Reported RoboHarness SR 0.43 / PS 0.66 (π0.5 0.05/0.26, RLC 0.23/0.42,
X-VLA 0.05/0.15, G0.5 PS 0.54). Per task (SR/PS): 0: 0.90/0.90, 1: 0.50/0.73, 5: 0.40/0.67, 16: 0.60/0.75,
18: 0.00/0.43, 22: 0.20/0.46.

## Ablation (Sec. 6, Fig. 4; LIBERO-Complex, 500 instances)
Removing understanding skills hurts most; removing evolution hurts; removing Memory Bridge keeps partial progress but
completes fewer tasks (86.0 % → 60.4 % success as read from the figure by the coordinator).

## Not specified by the paper
K_text, K_vis, α, ε (support), ε (normalisation), C_svm, segment length, candidate sampler and count, score scale for
θ, unit/normalisation of C_motion, outcome of a 10 s timeout, quality thresholds and weights, pose window length,
prompts, evolution trigger count, budgets and validation window, how a subtask's success is judged at run time.
Our choices are in DEVIATIONS.md.
