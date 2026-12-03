# Cross-Bot: thesis implementation plan

Thesis title (current): **Cognitive Portability in Agentic Robotics: Benchmarking High-Level Reasoning Across Heterogeneous Robot Embodiments.** Current research questions, metrics and the DATA 299B benchmarks: [docs/thesis/RESEARCH_QUESTIONS.md](docs/thesis/RESEARCH_QUESTIONS.md). Current system: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

> This file is the engineering plan written during DATA 299A and is kept as a record. Its 2026-11-24 framing ("Predict, Then Coordinate") has been replaced by the title above; outcome prediction is now RQ3 and embodiment transfer is RQ1.

This file is the engineering plan for the thesis. It turns the design we agreed (see the thesis notes and the literature review) into ordered work with dependencies and acceptance criteria. Status markers: `[x]` done and verified, `[~]` partly done, `[ ]` not started. "Verified" means checked by a test or a measured run, not just written.

---

## 0. Current plan (2026-11-24): predict, then coordinate

**Claim to test.** Robots with different bodies work *concurrently* on a stream of tasks with no central planner. Before each coordination decision (claiming a task, using a shared resource such as the tray, handover spot or machine outlet, choosing a handover state) a robot predicts the outcome from its own body-specific experience and a world model that accounts for what its teammates are doing, then commits through the durable claim/lease protocol (#50, #58).

- **RQ1** Coordination with prediction vs claim-first-come, fixed allocation, peer discussion (S8) and RoboHarness-style routing per robot. Primary metric: team throughput (tasks/hour).
- **RQ2** Predictor fidelity: rules vs a light learned world-action model (LiLa-WAM) vs multi-robot simulator lookahead (privileged oracle). Share of oracle gain recovered, calibration (Brier/ECE), decision time.
- **RQ3** Team size 2 -> 4+, a new body joining mid-run, environment change (coffee_lab -> BEHAVIOR-1K) with the same code.

**Not claimed as novel on their own:** decentralized LLM agents (DynaHMRC 2606.14882), multi-embodiment collaboration (CHORUS), outcome-aware routing/handover within one robot (RoboHarness 2607.18060), program self-repair (HiPhys-RSI), light WAMs, model-predictive lookahead.

### Work packages
| Status | Item | Where |
|---|---|---|
| `[x]` | Research questions approved, abstract draft v2 | docs/thesis/RESEARCH_QUESTIONS.md |
| `[x]` | Coffee evaluation protocol v1 + held-out scene manifest committed before any run | branch `crossbot/northstar-harness`, f5ee8e5 |
| `[~]` | ACT per skill: s1 on all 90 train episodes (Spark); s2-s4 on a seeded 25% sample, 22 episodes each (laptop, run in sequence) | ~/Dhruv/train/cmp_v1, split_train25.json |
| `[~]` | LiLa-WAM light world-action model: installed (torch cu132 for GB10), DINOv3 ViT-L/16 weights verified, xArm data converted (3 views mosaicked), training next; G1 tray model after | branch `crossbot/wam` |
| `[~]` | North Star-style harness: capability cards, program library, simulator lookahead at decision points, bounded repair loop | branch `crossbot/northstar-harness` |
| `[ ]` | Protocol v2 for concurrent robots (RQ1/RQ2 conditions, team throughput primary), committed before v2 runs | branch `crossbot/northstar-harness` |
| `[~]` | RoboHarness faithful re-implementation (main baseline), train- and inference-ready, plus one-instance-per-robot team mode; no training until other jobs finish | branch `crossbot/roboharness` |
| `[~]` | Integrate branches into one system branch; fix e2e defects (stranded task after refused takeover, missing tray precondition, runtime retriever recall 0.0) | branch `integration/thesis-system` |
| `[ ]` | Closed-loop ACT and LiLa-WAM results on held-out coffee scenes (299A baseline + preliminary result) | |
| `[ ]` | Concurrent 3-robot coffee experiments (xArm cell, G1, Go2): RQ1 + RQ2 | |
| `[ ]` | Rerun symbolic agent tests with Cosmos-Reason2 instead of Qwen | |
| `[ ]` | BEHAVIOR-1K: openpi/JAX on the Spark, RLC pi0.5 checkpoints, two-robot task wrappers, xArm-7 station import; six tasks for RQ3 | ~/Dhruv/behavior-1k |
| `[ ]` | Literature review (50+ papers, IEEE), 299A report, 12-slide deck, dated 299B plan | |

### Compute rules
DGX Spark and RTX 5080 laptop both train, one training job per device at a time; simulation and evaluation may run beside training. No memory caps on the Spark; shared services (Neo4j, SAM3, cuRobo, Cosmos-Reason2) stay up.

---

## 1. Thesis claim and what we will (and will not) claim

**Claim to test.** A team of heterogeneous robots (xArm-7 with parallel gripper, Unitree G1 with Revo2 hands, Unitree Go2) does better on long, multi-step tasks when each robot can read a shared, object-centric 4D memory that also records *verified task progress*, so one robot can continue a task another robot started, using its own controller.

**What is portable (shared):**
- Object identities, world-frame poses, relations (containment, on-top-of, moved) and events, with provenance (which robot saw it, when, from where, how confident).
- Task progress: goal, completed steps *with evidence*, remaining steps, preconditions, blockers.
- Body-tagged outcomes ("xArm failed to open drawer at 20 N"), kept separate from world facts.

**What is not portable (stays per robot):**
- Joint trajectories, low-level policies, calibration, reach/force/gripper limits. Each robot re-grounds shared facts for its own body through a capability filter.

**Claims we will not make:**
- OCC4M itself does not show cross-robot handoff; shared task continuation is *our* extension ("OCC4M-inspired").
- Running unchanged Franka-trained Cloak weights on the xArm is a deployment-generalization test, not experience transfer.
- Simulated success is not real-robot success; offline action error is not task success.
- Peer debate for task allocation overlaps EMOS; it is not, by itself, a novelty claim.

---

## 1b. Flagship scenario: lab coffee service (first test of the generalized system)

The system is general: the same memory, messaging and agent code runs on every robot and every task. This scenario is the first end-to-end test.

- **Space:** 22 x 42 ft lab (6.71 x 12.80 m) with push/pull doors, some locked. People come in and sit down.
- **Go2 (explorer):** explores and maps the lab, records doors (open/closed, push/pull side, lock evidence) and where people are sitting; keeps people locations fresh.
- **xArm-7 (barista):** makes coffee with the coffee machine and places the cup in a tray; records cup and tray location.
- **G1 (server):** gets the "coffee ready" message, picks up the tray and delivers it to the guests, using Go2's people/door memory and xArm's tray memory.

What this exercises:

| Requirement | Mechanism |
|---|---|
| G1 finds guests it never saw | shared person/seat claims from Go2, with timestamps and staleness; G1 can ask Go2 to re-check a stale seat |
| G1 finds the tray it never saw being placed | shared object claim from xArm (tray pose, cup in tray) |
| Doors | world facts (open, push/pull) vs body-conditioned evidence (Go2 cannot test a handle; G1 failed at 30 N). "Locked" is promoted to a world fact only when the attempt exceeded the door's opening force |
| Coffee goes cold | per-predicate staleness; "coffee ready" expires |
| Continuation | if xArm stops after brewing but before placing the cup, the ledger shows "brewed, not placed"; another capable robot continues instead of starting over |
| No central dispatcher | robots propose steps they can do; allocation agreed by peers; memory is context only |

Before the Isaac scene exists, a **symbolic harness** (ground-truth world, scripted observations and action outcomes) tests the memory and coordination logic end to end. It is a logic test, not evidence of physical capability.

---

## 2. Architecture

Eight layers. Lower layers do not depend on higher ones; each layer has a contract that the next one consumes.

```mermaid
flowchart TB
  subgraph L0["L0 Embodiments + simulation (Isaac Sim 6, one world frame, one clock)"]
    XA["xArm-7 bimanual<br/>2 wrist + 1 bird-eye D435i"]
    G1["G1 + Revo2<br/>head D435i"]
    GO["Go2<br/>front D435i"]
  end
  L1["L1 Sensor + data contract<br/>RGB, raw depth, aligned depth, pointmaps,<br/>intrinsics, render-time extrinsics, state, actions"]
  L2["L2 Object-centric 4D perception (OCC4M-inspired)<br/>masks -> lift to world -> track -> relations/events"]
  subgraph L3["L3 Memory"]
    LM["local memory per robot"]
    CC["common canvas (shared context)<br/>object tracks, relations, body-tagged evidence"]
    TL["task-progress ledger"]
    CF["capability filter on retrieval"]
  end
  L4["L4 Robot agents (one per robot)<br/>planner, capability manifest, skill API, recovery"]
  L5["L5 Coordination (separate from memory)<br/>peer negotiation, versioned commitments"]
  L6["L6 Skills / controllers<br/>Cloak pi0.5 (xArm), RGB-D pi0.5, G1 arm+locomotion, Go2 nav"]
  L7["L7 Evaluation harness<br/>ground truth hidden from agents, metrics, ablations"]
  L0 --> L1 --> L2 --> L3
  L3 --> L4
  L4 <--> L5
  L4 --> L6 --> L0
  L4 -. verified progress .-> TL
  L0 --> L7
  L3 --> L7
```

### Layer contracts

| Layer | Input | Output | Key rule |
|---|---|---|---|
| L0 Simulation | robot commands | rendered sensors, physics state | one scene, one clock, one world frame (simulator ground truth first; map registration later) |
| L1 Data contract | rendered sensors | episodes + live ROS 2 topics | every image paired with the pose that was *rendered*, not the current pose |
| L2 Perception | RGB + aligned depth + extrinsics | object tracks with IDs, world poses, relations, events | tracks persist while unseen; no privileged sim state |
| L3 Memory | tracks, agent reports | retrieval results per robot | world facts vs body-conditioned evidence; capability filter on read; memory is context, never a dispatcher |
| L4 Agents | retrieval + own observations | skill calls, progress reports | each robot plans and executes only its own skills |
| L5 Coordination | proposals from agents | accepted allocation (owners, dependencies, completion criteria) | bounded rounds; no central allocator; unresolved conflict is reported, not assumed |
| L6 Skills | skill call + observations | joint commands | embodiment-specific; may be learned (VLA) or classical |
| L7 Evaluation | sim ground truth | metrics | evaluator never feeds ground truth back to agents |

### Machines

- **RTX laptop (Windows, RTX 5080 16 GB):** Isaac Sim (visible window), local control, full-resolution recording.
- **DGX Spark (GB10, ~121 GB unified):** policy serving, training (LoRA scale), ROS consumers, dataset store, perception/memory services.
- **Link:** Tailscale (wireless laptop, relayed). Measured ~1.7-2.7 MB/s, 18-24 ms RTT: fine for control, previews and point-cloud previews; too slow for live full-resolution streaming, so full data is recorded locally and pushed with checksums.

---

## 3. Phases

Phases are ordered by dependency. Phases 2 and 3 can run in parallel once Phase 1 is far enough.

### Phase 0: Infrastructure (L0 + L1 plumbing)

- [x] xArm-7 bimanual scene: table, two xArm-7 + grippers on the table top (no pedestals), block, three D435i rigs.
- [x] D435i model: stereo-derived depth with documented noise, occlusion and min-range behaviour; colour-aligned depth; C alignment matching NumPy exactly on aarch64 and x86 (`tests/test_alignment.py`).
- [x] Distributed split: laptop runs Isaac, Spark serves; Tailscale link; pinned SSH; idempotent `setup.ps1` / `setup.sh`.
- [x] ROS 2 over Tailscale (Jazzy, domain 43): clock, TF, joint states, JPEG previews, camera_info, status, `/sim/command`.
- [x] Coloured point clouds for all three cameras (`/<cam>/depth/color/points`), received on the Spark.
- [x] Episode recorder: full-resolution RGB, raw depth, aligned depth per camera; render-time poses; SHA-256 manifest; push + verify on Spark.
- [x] Smoother motion: per-update target interpolation; depth processing off the render thread.
- [ ] Resolve render-lag ambiguity (1 vs 3 updates) with a non-periodic probe. **Blocks** trusting pose/image pairing for training.
- [ ] Investigate wrist-depth dropout seen in some poses in the point-cloud pilot (valid depth fell to 0-30% for a few steps).
- [ ] Remove 6-10 mm gravity sag in the DLS controller (feed-forward or higher gains, then re-measure reach error).
- [ ] **Replace the DLS step controller with cuRobo** for scripted experts and skill execution: collision-free, minimum-jerk motion generation (IK + trajectory optimization), world from cuboids/meshes and later from D435i depth. Options: (a) cuRobo service on the Spark (Linux aarch64; a CUDA PyTorch 2.10/cu130 env with sm_121 already exists there), planning once per motion and executing locally on the laptop; (b) inside Isaac on the laptop with [curobo_for_windows](https://github.com/wawatt/curobo_for_windows) (community fork, Windows support experimental, examples written for Isaac Sim 4.0). Needs an xArm-7 + gripper robot config with collision spheres generated from our URDF. Acceptance: planned trajectories collision-free in the twin, smooth (jerk-bounded), tracking error under 5 mm.
- [ ] Throughput: currently ~0.32x real time with three rigs. Options: batch the depth model, lower recording rate, skip render products not needed for a run. Never drop cameras from the data contract.
- [ ] Storage: ~1.3 MB per frame. Add MP4/lossless video for RGB and compressed 16-bit depth before collecting at scale; verify depth is bit-exact after decode.
- [ ] Remote RViz on the Spark desktop (`bridge/spark/rviz_remote.sh`) verified.

**Acceptance:** a 60 s recorded episode with all three cameras, verified lag, no depth dropout outside physically explained cases, pushed and checksum-verified on the Spark.

### Phase 1: Digital-twin fidelity (L0)

- [ ] Measure the real bench: table size/height, arm base positions and yaw, bird-eye camera pose.
- [ ] Real wrist-camera extrinsic for the UFactory Camera Stand 2 (calibrate on the real robot; the CAD gives only the 67.5 mm hole line).
- [x] **Wrist mount is fixed: flat UFactory Camera Stand 2** (lab setup, cannot change; user 2026-11-11). The gripper covers only 0.1% of the wrist image (DROID Robotiq: 19.3%), so Cloak's masking assumption is weak here; plan for fine-tuning on our own flat-mount data.
- [ ] Choose the pilot task (proposed: bimanual handover or pick-and-place of the block).

**Acceptance:** twin camera views overlay real photos within a few pixels at known poses.

### Phase 2: xArm skill layer and the RGB vs RGB-D question (L6, L1)

Purpose: get one embodiment doing real tasks, and answer whether depth helps the policy. Pipeline stages and their status: `docs/DATA_AND_TRAINING.md` (Diagrams 9 and 10).

- [~] Cloak integration (`integrations/cloak/`): xArm-7 embodiment, IK retargeting (median 1.78 mm tip error), mask renderer, mask/twin overlay checked.
- [~] Cloak-VLA checkpoint downloaded to the Spark (`cloak_VLA.zip`, `pi05_droid.zip`); not yet extracted or served.
- [ ] Serve with `bridge/spark/serve_policy.sh`; check GPU memory and inference latency on the GB10.
- [ ] Policy-mode pilot in the visible twin: check chunk shape (T, 8), latency, actions executed, recording written. This tests the pipeline only (checkpoint is DROID/Franka).
- [ ] Scripted expert for the pilot task; small visible pilot; inspect videos before scaling.
- [ ] Collect N demonstrations once, with all three cameras, randomized object poses and lighting.
- [ ] Converter: episodes -> LeRobot / openpi format; two views of the same data:
  - RGB-only (exterior + wrist RGB, state, action);
  - RGB-D (same + aligned depth -> metric pointmap per camera, SeeR-style).
- [ ] Fine-tune pi0.5 (LoRA on the Spark) on both views with identical splits, seeds and steps.
- [ ] Closed-loop evaluation in the twin, recorded in the training format, per-scene outcomes.

**Experiment E1 (RGB vs RGB-D).** Same episodes, same splits; report task success with confidence intervals; test also under camera-pose and lighting perturbations. Depth only "helps" if closed-loop success improves.

**Experiment E2 (flat mount, zero-shot vs adapted).** Released Cloak-VLA zero-shot vs pi0.5 fine-tuned on our flat-mount demonstrations, same tasks and scenes.

### Phase 3: Object-centric 4D memory, OCC4M-inspired (L2)

No executable OCC4M code is public (checked 2026-11-11), so we implement from the paper.

- [ ] Segmentation per object phrase (SAM3 or an open-vocabulary alternative); check it runs on aarch64 / GB10 or on the laptop.
- [ ] Lift masks to the world frame with our aligned depth, intrinsics and render-time extrinsics (pointmap code exists: `pointcloud.py`).
- [ ] Tracker: Hungarian association on 3D position + appearance; tracks kept while unseen; explicit lost/re-identified states.
- [ ] Relations and events: containment, on-top-of, moved, ordering in time.
- [ ] Multi-camera and multi-robot fusion into one set of tracks.

**Experiment E3 (memory accuracy).** Against simulator ground truth: ID switches, position error, persistence through occlusion, latency. Ground truth is used only for scoring.

### Phase 4 (started early, in parallel with Phase 2): Memory layer

Implemented 2026-11-11 (see `docs/MEMORY_AND_AGENTS.md`): temporal memory graph with history, provenance and world vs body scope; shared canvas with `locked` promotion and transfer verdicts; MessyMem analyzer, keyframes and visual-evidence selection; MessyNav affordance/planner/grounding; GraphRAG retrieval; retrieval benchmark with held-out paraphrases. Remaining items below.
- [x] Temporal memory graph + shared canvas + task ledger (`crossbot/memory/`).
- [x] GraphRAG retrieval and baselines (BM25, dense, hybrid, temporal); held-out benchmark: GraphRAG hit@1 0.957 template / 0.901 paraphrased.
- [ ] Learned/LLM temporal-intent classifier (rule parser misses paraphrases like "prior to its last move"); re-test on a NEW held-out set.
- [ ] Benchmark at scale (`configs/bench/scale.yaml`), with perception noise (label errors, duplicate tracks), and an answer-accuracy reader stage.
- [ ] Replace the symbolic backend with real observations: OCC4M-style tracker output -> memory facts (cross-robot entity association).: local memory, common canvas, task-progress ledger (L3)

- [ ] Claim schema: subject, property, value, confidence, source robot, sensor/viewpoint, timestamp, evidence keyframes, `claimType` (`world_fact` | `body_conditioned`), capability context.
- [ ] Promotion rule: what moves from local memory to the canvas (world facts) vs stays as tagged evidence (body-conditioned outcomes). Ambiguous outcomes ("locked" vs "too weak") are the hard case; record the attempt conditions, do not promote a guess.
- [ ] Capability manifest per robot (reach, payload, gripper/hand type, mobility, sensors) and a capability filter on retrieval.
- [ ] Task-progress ledger: goal, object IDs, verified completed steps with evidence, remaining steps, preconditions, blockers, owner history.
- [ ] Storage and API choice (graph/document store), versioning and staleness handling.

### Phase 5: Second and third embodiments (L0, L6)

- [ ] G1 + Revo2 in the same scene with a head D435i; arm policy (Cloak-style masking pilot using the hand as a two-tip gripper) + locomotion.
- [ ] Go2 with a front D435i; navigation stack + RL velocity policy.
- [ ] One world frame for all three robots (simulator first).
- [ ] Compute plan: one policy server per embodiment only while active; robots act in turns for handoff experiments; physics paused during planning if needed.

### Phase 6: Agents and coordination (L4, L5)

Implemented 2026-11-11: LangGraph per-robot agent (`crossbot/agent/graph.py`), one AgentCanvas body graph per robot system (`crossbot/bodies/agentcanvas_body.py`, only the bridge node differs); three-robot coffee scenario passes in the symbolic lab. Next: real LLM planner endpoint, Isaac/ROS bridge backends (Go2 Nav2 from go2_ros, xArm via sim_node + cuRobo, G1), peer negotiation subgraph.

- [ ] Per-robot agent runner (MAESTRO-style code agent over a robot skill API); separate contexts even if a model server is shared.
- [ ] Skill APIs per robot with explicit preconditions and success checks.
- [ ] Peer negotiation: proposals, objections, bounded rounds, explicit acceptance, versioned commitments; reallocation only on blockers or invalidated dependencies.
- [ ] Commitment record kept separate from memory (memory is context; commitments are operational state).
- [ ] Open design questions: what if debate ends without agreement? renegotiate on new opportunities or only on blockers? first task needing all three robots?

### Phase 7: Cross-robot task continuation experiments (L7) - the core result

- [ ] Task suite where one robot must stop mid-task and another continues (for example xArm starts sorting objects into a container, is "unavailable", G1 continues; Go2 scouts and reports object locations).
- [ ] Independent evaluator with ground truth hidden from agents.

**Experiment E4 (memory ablation, allocation held fixed):**
1. no shared memory;
2. shared object memory only;
3. shared objects + verified task-progress ledger.

Metrics: task completion, repeated work, handoff errors, stale-memory failures, capability violations, time to completion.

**Experiment E5 (coordination ablation, memory held fixed):** fixed allocation vs peer negotiation.

**Experiment E6 (capability filter):** naive shared retrieval vs capability-filtered retrieval.

Each condition: same seeds and scenes, enough trials for confidence intervals, recorded episodes.

### Phase 8: Sim-to-real (REQUIRED, user 2026-11-11) - runs alongside Phases 2-7, not after them

Design and status: `docs/SIM_TO_REAL.md`. The twin and the real bench are two backends of one system (same episode
format, safety filter, runner, converter, evaluation).
- [x] Episode contract v1 + validator (accepts existing sim v0 episodes); shared safety filter; runner with shadow/execute modes; fake bench tests.
- [x] Real drivers written (xArm SDK, pyrealsense2) - untested on hardware; motion double-gated.
- [x] ChArUco hand-eye (wrist) and eye-to-hand (bird) calibration, verified on synthetic data; system identification and gap metrics.
- [x] Real-to-sim overlay: twin uses measured arm bases and camera poses (verified on the composed USD stage).
- [ ] Read-only bench probe in the lab (`tools/real/probe_bench.py`); confirm third camera serial and camera positions.
- [ ] Calibrate the real bench; measure table and fixtures; apply to the twin.
- [ ] Wire the shared safety filter and v1 writer into `sim_node.py`; twin `Bench` adapter for the runner.
- [ ] Port the xarm-teleop recorder to the v1 writer (raw depth via pyrealsense2, both arms).
- [ ] System identification (same command sequence on twin and real); gap measurement; update randomization ranges.
- [ ] Shadow mode on the real bench, then guarded execution; paired twin/real evaluation.
- [ ] G1 and Go2 real backends (Unitree SDK2 / unitree_ros2; go2_ros Nav2).

### Phase 8b: Real robot experiments (formerly "optional")

- [ ] xArm SDK client + RealSense reader feeding the same L1 contract.
- [ ] Wrist extrinsic via silhouette calibration; small real pilot of the Phase 2 policy.

### Phase 9: Writing

- [ ] Literature review (running document; entries with the user's own take kept separate).
- [ ] Method, system and experiment chapters from Phases 3-7.
- [ ] Limitations chapter: what was simulated, what was not measured.

---

## 4. Dependency order (critical path)

```mermaid
flowchart LR
  P0["P0 infra<br/>lag, dropout, storage"] --> P1["P1 twin fidelity<br/>mount decision"]
  P0 --> P3["P3 4D object memory"]
  P1 --> P2["P2 xArm skills<br/>E1 RGB vs RGB-D, E2 mount"]
  P3 --> P4["P4 canvas + ledger"]
  P2 --> P5["P5 G1 + Go2"]
  P4 --> P6["P6 agents + negotiation"]
  P5 --> P6
  P6 --> P7["P7 continuation experiments<br/>E4-E6"]
  P7 --> P9["P9 writing"]
  P2 -.-> P8["P8 real xArm (optional)"]
```

## 5. Decisions already made

| Decision | Source |
|---|---|
| Robots: xArm-7 + parallel gripper, G1 + Revo2, Go2; all with D435i | user |
| Three D435i on the xArm bench (two wrist, one bird-eye); never dropped for speed | user, 2026-11-11 |
| Record once, train both RGB-only and RGB-D/pointmap on the same data | user, 2026-11-11 |
| OCC4M-style object-centric 4D memory is required | user, 2026-11-11 |
| Cross-robot task continuation is a core goal; share semantic progress, not trajectories | user, 2026-11-11 |
| Decentralized agents; memory is context, not a dispatcher | design discussion, 2026-11-10 |
| Use Cloak's concept and code for the xArm | user, 2026-11-11 |
| Laptop simulates, Spark serves/trains; wireless link for now | user, 2026-11-11 |
| Arms sit on the table top, no pedestals | user, 2026-11-11 |
| Flat UFactory wrist mount is fixed; never plan around a different mount | user, 2026-11-11 |
| Use cuRobo for motion generation (Linux service or Windows fork) | user, 2026-11-11 |
| Build a generalized memory + agent system; the coffee-service scenario is the first test case | user, 2026-11-11 |
| Thesis reframed: concurrent heterogeneous team, predict outcomes before coordination decisions (RQ1-RQ3) | user, 2026-11-24 |
| Light world-action model LiLa-WAM instead of fine-tuning the 16B Cosmos 3 WAM; simulator lookahead is the top priority | user, 2026-11-24 |
| ACT is the only policy baseline for now; s1 full data, s2-s4 on 25% samples; SmolVLA / pi0.5 LoRA later | user, 2026-11-24 |
| RoboHarness re-implemented faithfully as the main baseline; North Star (HiPhys-RSI) style program library + capability cards | user, 2026-11-24 |
| Train on both the Spark and the laptop in parallel, one job per device | user, 2026-11-24 |
| No runs labelled "pilot"; real fine-tuning and preregistered evaluation | user, 2026-11-24 |

## 6. Open questions

1. Real lab floor plan: room/door positions, door push/pull directions and which doors are locked when.
2. Pilot task for data collection (proposed: handover)?
3. Real bench measurements and real wrist-camera frame.
4. Which pi0.5 / pi0.7 checkpoint to fine-tune, and is LoRA on the Spark enough?
5. First team task that needs all three robots. (Proposed: concurrent coffee orders, xArm cell + G1 + Go2.)
6. Submission deadline, advisor and committee names, and which report page limit applies (20-30 vs 12-20 pages).
7. Primary metric confirmed as team throughput, or success rate?
8. Should Cosmos 3 Nano replace Cosmos-Reason2 as the critic/planner?
