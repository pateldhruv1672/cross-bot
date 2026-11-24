# RoboHarness baseline: deviations from the paper

RoboHarness (arXiv 2607.18060v3) is the MAIN baseline of the Cross-Bot thesis, so it is implemented as faithfully as
our setting allows. Each entry: what differs, why, and whether it can favour or hurt the baseline.
"Unspecified" entries are choices for details the paper leaves open (PAPER_SPEC.md, last section).

## Agent and prompts
- **D-AGENT-1 Open model instead of Codex/GPT-5.5.** The agent is Cosmos-Reason2-8B served by vLLM on the DGX Spark
  (crossbot-cosmos :8001, reasoning in `message.reasoning`, max_tokens 2500). Why: thesis rule of open models, no paid
  API; the same model serves our own system, so the comparison isolates the method. Effect: an 8B reasoner writes much
  weaker code than GPT-5.5, so harness refinement by code rewriting will be less effective than in the paper; the
  backend is configurable (`agent.base_url/model`) and any OpenAI-compatible open coding model can be swapped in.
- **D-AGENT-2 Prompts are ours.** The paper publishes none. Prompts (agent.py) give the agent exactly the inputs the
  paper names (instruction, cards, understanding outputs, execution log, routing code) and ask for structured JSON.
- **D-AGENT-3 Structured, not free-form, code access.** The paper's agent can inspect policy code and edit any part of
  the harness. Ours edits one evolvable routing function (routing_code.py) in a restricted namespace, plus parameters
  and cards. Why: safety (simulation only, no arbitrary code on the shared Spark) and reproducibility.
- **D-AGENT-4 Deterministic fallback.** If the LLM reply is invalid, the current routing code decides (logged). A fully
  scripted agent exists for tests/smoke and as a labelled ablation (`agent.kind: scripted`).

## Memory and retrieval
- **D-STATE-1 Bimanual state.** s~ concatenates both arms: [p_L q_L p_R q_R θ_L θ_R] (28-D on xArm-7 and R1Pro);
  the paper describes one end effector. Gripper z kept separately as in the paper. Quaternions canonicalised (w ≥ 0).
- **D-RET-1 Text TopK ties.** All nodes of one subtask share an instruction, so text similarity ties exactly; the K_text
  cut keeps every node tied with the K_text-th score instead of an arbitrary index-order cut. Unspecified detail.
- **D-RET-2 Several cameras.** Each camera is embedded and unit embeddings are averaged per encoder (coffee: two
  wrists + bird's eye; BEHAVIOR: head + wrists). Unspecified (paper robots retrieve from "the current observation").
- **D-RET-3 Values.** K_text 256, K_vis 8, α 0.5, record stride 3 (banks) / 5 (online). Unspecified; K_vis, C_svm,
  segment radius and ε are selectable on VALIDATION runs with `train calibrate-bridge`.
- **D-MEM-1 Same dataset for two coffee policies.** ACT was trained on the scripted expert's demonstrations, so the ACT
  bank and the expert bank are initialised from the same successful training episodes (paper: each bank from its own
  dataset). Online successes then diverge per policy.

## Memory Bridge
- **D-BR-1 Score scale for θ.** f = wᵀs has no bias, so a raw threshold of 0.9 has no fixed meaning. Default
  `score_space: minmax_support`: scores are min-max normalised over the retrieved states S_ret of this construction
  before comparing with θ (0.9 = top 10 % of the local progress range). `score_space: raw` applies the paper's numbers
  literally. Paper constants λ 0.2, θ 0.9, step 0.02, 10 s are unchanged.
- **D-BR-2 C_motion units.** C_motion = control steps of the planned trajectory (paper) divided by a horizon
  (150 steps = 10 s at 15 Hz) so λ = 0.2 trades comparable magnitudes; `cost_space: raw` uses raw steps.
- **D-BR-3 Candidate sampler.** Candidates = current state, all retrieved states, and 256 joint-space perturbations of
  retrieved states (σ = 0.5 ε / √d in normalised units) rebuilt into full s~ with forward kinematics; filtered by
  support and θ, ranked by estimated cost, the top 8 motion-planned, best exact objective kept. Unspecified.
- **D-BR-4 Timeout outcome.** No acceptable candidate within 10 s: continue without a bridge (logged). Unspecified.
- **D-BR-5 When to bridge.** At every stage transition (new subtask or new policy), `run.bridge_trigger: transition`;
  `policy_switch` and `always` are available. The paper says "when needed" at transitions.
- **D-BR-6 ε and segment.** ε_support 0.15 (normalised units), segment radius 30 nodes, C_svm 1.0, max 20k pairs
  (uniform subsample beyond). Unspecified.
- **D-MP-1 Coffee planner plans to poses.** The cuRobo service plans to an end-effector POSE (fk of the sampled
  joints), one arm at a time with the other as obstacle, so the realised joints may differ from the sampled ones; the
  realised state is logged. Held objects are not attached in bridge planning (coffee cell). BEHAVIOR uses
  OmniGibson's own cuRobo generator with EE targets from s~.

## Policies and environments
- **D-POL-1 Coffee policy library.** ACT per skill (Cross-Bot cmp_v1) + the scripted cuRobo expert v3 in the TAMP role.
  The paper's LIBERO-style library (π0.5, Faster-WAM, RL OpenVLA-OFT, PDDLStream TAMP) does not exist for the xArm
  station. Same harness code; only cards/adapters differ.
- **D-POL-2 BEHAVIOR π0.5 checkpoints.** We use the public RLC checkpoints (IliaLarchenko/behavior_submission,
  checkpoint_2 for tasks 0/1/16/18/22, checkpoint_1 for task 5) instead of the authors' own π0.5 fine-tune (horizon 50,
  batch 256, 30k steps), which is not released. RLC is also one of the paper's baselines (0.23/0.42); report it next to
  RoboHarness-with-RLC. Trained on OmniGibson 3.7 / Isaac 4.5; we run 3.8 / Isaac 5.1.
- **D-POL-3 BEHAVIOR TAMP analogue.** OmniGibson StarterSemanticActionPrimitives (with cuRobo) instead of the authors'
  PDDLStream/FF TAMP; subtasks are the BDDL ground goal predicates mapped to primitive sequences.
- **D-ENV-1 Subtask success at run time.** Stage termination uses the environment's verifier (coffee: the ACT
  evaluation's own completion conditions on privileged sim state; BEHAVIOR: the benchmark's goal predicate). The same
  verifier is used for every policy and baseline; the paper's agent judges from observations. The agent still decides
  continue/retry/reroute/replan.
- **D-ENV-2 Pose noise definition.** Paper: "5-10 % noise" on simulator object poses. Ours: a horizontal offset of
  U(5 %, 10 %) × (arm-base-to-object distance) in a random direction, applied to the expert's estimated cup pose.
- **D-ENV-3 Brew wait.** After a successful press the machine is waited for with the scripted expert's rule (no policy
  acts), identical to the ACT evaluation protocol.

## Evolution
- **D-EVO-1 Policy adaptation.** SIMPACT and PDDLLM are not re-implemented. Policy adaptation = directional tuning of
  exposed parameters (coffee expert: grasp z offset, a SIMPACT-like grasp adjustment). ACT exposes none through the
  policy server.
- **D-EVO-2 Budget and validation.** Trigger after 2 consecutive failures of a subtask (same task), at most 1 proposal
  per episode and 20 in total, one pending change at a time, retained if the success rate over the next 3 episodes is
  not below the previous 3 (otherwise reverted). The paper gives no numbers.
- **D-EVO-3 Harness grids.** k_vis {4,8,16,32}, k_text {64..512}, ε {0.05..0.4}, θ_init {0.5..0.95}, λ {0.05..0.8},
  segment radius {10..60}. The paper lists these parameter kinds, not grids.

## Team mode (thesis RQ1 adaptation, requested 2026-11-24 04:40 PT)
- **D-TEAM-1 One RoboHarness per robot.** The paper is single-robot. For the concurrent multi-robot comparison each
  robot runs its own unmodified RoboHarness (own cards, banks, bridge, agent) and coordination is only the existing
  claim-first-come EventLog (offer → claim with fenced lease → accept → complete/fail). No outcome prediction, no
  negotiated handover state (the handover spot is the one the task pack fixes), no shared banks across robots.
  Metric: team throughput (completed tasks per minute) plus per-task SR/PS. `crossbot/roboharness/team.py`.

## Not yet verified (honest status)
- No closed-loop Isaac or OmniGibson episode has been run with this code (training jobs own the GPUs). The BEHAVIOR
  adapter is written against the installed OmniGibson 3.8 source but not executed; the R1Pro joint-trajectory execution
  path for bridges depends on a primitives helper and is the first thing to check in the BEHAVIOR smoke.
- numpy FK for the xArm-7 is checked against URDF zero-pose geometry only; `tools/roboharness/check_fk_vs_planner.py`
  compares it with the cuRobo service when the planner is free (it serves one client at a time).
