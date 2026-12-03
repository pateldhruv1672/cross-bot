# Cross-Bot

**Cognitive Portability in Agentic Robotics: Benchmarking High-Level Reasoning Across Heterogeneous Robot Embodiments**
M.S. thesis, Applied Data Science, San José State University (DATA 299A/299B) · Dhruvkumar Patel · Advisor: Dr. Simon Shim · Committee: Dr. Guannan Liu, Dr. Taehee Jeong

Cognitive portability is the ability to reuse a robot's high-level reasoning, task representation and memory when its body changes. Cross-Bot holds the high-level agent and task representation fixed and varies the body adapter, access to prior memory and the outcome check applied to each chosen action. The testbed is a café simulated in Isaac Sim 6 with three different robots that must cooperate to serve a guest:

| Robot | Body | Role in the café |
|---|---|---|
| **Go2** | Unitree Go2 quadruped, D435i camera, lidar | Observer: explores the room, registers guests and their seats, offers `serve_coffee` |
| **xArm station** | two xArm-7 arms with grippers, overhead and wrist cameras | Claims `serve_coffee`: picks the cup, brews, stages it on the tray, offers `deliver_tray` |
| **G1** | Unitree G1 humanoid with Revo2 hands, added top RGB-D camera, lidar | Claims `deliver_tray`: walks to the station, lifts the tray, carries it to the guest's table |

Each robot has its own LangGraph agent team. The teams never call each other: they share only a temporal Neo4j memory and a claim-and-handover ledger (the EventLog).

![Isaac Sim café: overview, seating, entrance, and the onboard cameras of the xArm station, G1 and Go2](docs/media/cafe_overview.jpg)
*The Isaac Sim café. (a–c) Overview, seating and entrance; (d–f) onboard cameras of the xArm station, G1 and Go2.*

## Status at the end of DATA 299A

| Area | Result | Evidence |
|---|---|---|
| xArm agentic station | 16 runs; 118 of 132 executed skills succeeded (89.4%). Run 16 completed the whole station task and published the delivery offer | agentic runs in Isaac |
| Go2 guest registration | all three seated guests found in three of four café runs; 11 of 19 coffee offers went to distinct real guests | integrated diagnostics |
| G1 handled-tray pickup | lifts the tray as an isolated skill from a fixture start; none of 26 agentic attempts reached the pickup yet | skill check / agentic diagnostics |
| Integrated café | no run has delivered coffee end to end yet | diagnostics |
| Object grounding (B8) | LoRA-adapted Cosmos-Reason2-2B: 33.6% → 58.9% points-in-mask on the BEHAVIOR-1K evaluation set | frozen evaluation |
| Memory retrieval (B9) | time-aware GraphRAG 90.1% hit@1 on paraphrased questions vs 42.6% for BM25 | frozen evaluation |
| Embodiment swap (RQ1, B6) | not run yet; first experiment of DATA 299B | — |

Every run lists the fallbacks it used. Nothing here has run on physical robots; code is written so that it can transfer to the real robots in DATA 299B (no simulation-only shortcuts in control code).

### xArm station: run 16

The xArm team planned every step itself (Qwen3.5-35B), each step was checked, executed with cuRobo motion and verified from the robot's own sensors: pick the cup, place it under the spout, press (verified from fingertip travel and joint effort), re-pick, place at the hand-off spot, place on the tray, then offer `deliver_tray`.

![Run 16: overhead and wrist-camera frames at six skill completions](docs/media/xarm_run16_frames.jpg)

Runs 1–16 show how far each run got and why it stopped; each run used a newer build after the previous fault was fixed.

![Agentic xArm runs 1–16: furthest verified milestone and stop reason](docs/media/xarm_runs_1_16.png)

### Go2: navigation and guest registration

The Go2 navigates from its own sensors, builds an occupancy map, and segments guests with SAM 3 on its onboard camera; a live identity thread writes provisional, then validated guests to shared memory.

![Go2 sensor-only navigation, occupancy map, SAM 3 guest segmentation and an integrated café check](docs/media/go2_navigation_perception.jpg)

### G1: tray handling

The G1 walks with GR00T whole-body control and plans arm motion with cuRobo. Shown: the Revo2 rim grasp, the head view at the station, depth-edge and ArUco detection of the tray, odometry error against its uncertainty bound, and the tray-tipping failure case during a turn.

![G1 tray handling: grasp, head view, depth-edge and ArUco detection, odometry error, tipping failure](docs/media/g1_tray_handling.jpg)

## How the system works

```mermaid
flowchart LR
  subgraph SIM["Isaac Sim 6 café (RTX 5080 laptop, visible)"]
    XE["xArm station executor"]
    GE["G1 executor"]
    OE["Go2 executor"]
  end
  subgraph TEAMS["LangGraph teams (one process per robot)"]
    XT["xArm team (5 agents)"]
    GT["G1 team (7 agents)"]
    OT["Go2 team (6 agents)"]
  end
  subgraph SPARK["DGX Spark services"]
    NEO[("Neo4j: memory canvas and EventLog")]
    COS["Cosmos-Reason2 (prediction check, scene reasoning)"]
    SAM["SAM 3 segmentation"]
    CUR["cuRobo motion planners"]
  end
  LLM["Qwen3.5-35B planner (OpenRouter)"]
  XT <--> |"one command, measured result"| XE
  GT <--> |"one command, measured result"| GE
  OT <--> |"one command, measured result"| OE
  XT <--> |"facts, offers, claims"| NEO
  GT <--> |"facts, offers, claims"| NEO
  OT <--> |"facts, offers, claims"| NEO
  TEAMS --> |"plan one step"| LLM
  TEAMS --> |"check step, perceive"| COS
  TEAMS --> SAM
  XE --> CUR
  GE --> CUR
```

Every team runs the same closed decision cycle:

1. **Trigger**: an offer in the EventLog that the robot can do (or, for the Go2, its idle timer). Claiming takes a lease with a fencing token, so two robots never work on the same task.
2. **Plan one step**: the planner gets the goal, the body's skills, world rules, a reach table for this body and current facts from memory, and returns exactly one step. Code never lists options or chooses for it.
3. **Prediction check**: Cosmos-Reason2 states the expected effects and passes the step or returns it with reasons; a repeat gate blocks retrying a failed step unless something changed.
4. **Safety**: rule functions in code approve or veto (reach, payload, clearance, pose uncertainty, tray tilt).
5. **Execute**: the one agent registered for the skill sends one command to the robot in Isaac and gets measured facts back.
6. **Audit and verify**: expected effects are compared with fresh memory; dedicated verifiers (for example the G1 tray verifier) run after their skills.
7. **Outcome**: the step is classified as verified, unverified, contradicted or failed, and the planner decides the next step. When the success conditions hold in memory, the task completes in the EventLog with evidence ids.

Memory facts carry their source, observing robot, confidence and validity interval. Measured observations are admitted; language-model inferences, user statements and simulator reads are held as claims and can never overwrite a measurement. Full description: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); team API: [crossbot/agents/team/CONTRACT.md](crossbot/agents/team/CONTRACT.md).

## Research questions

| RQ | Question | Experiment (DATA 299B) |
|---|---|---|
| RQ1 (primary) | What high-level behavior survives a controlled embodiment change? | B6 embodiment swap (Go2↔G1, xArm↔G1), 30 paired episodes each; retention R and R_adj = R / (1 + A_HL) |
| RQ2 | Does transferable memory improve the receiver's decisions? | B5 memory takeover: current vs no vs stale memory, 30 pairs |
| RQ3 | Does checking the chosen action's outcome improve coordination? | B7 prediction check: off vs rule vs model critic, 30 pairs |

Metrics, hypotheses and the full B1–B9 benchmark suite: [docs/thesis/RESEARCH_QUESTIONS.md](docs/thesis/RESEARCH_QUESTIONS.md).

## Published datasets and models

| Hugging Face | What |
|---|---|
| [dhruv1672/crossbot-xarm-coffee-rgb](https://huggingface.co/datasets/dhruv1672/crossbot-xarm-coffee-rgb) | xArm coffee-station demonstrations, RGB (LeRobot format) |
| [dhruv1672/crossbot-xarm-coffee-rgbd](https://huggingface.co/datasets/dhruv1672/crossbot-xarm-coffee-rgbd) | the same demonstrations with depth |
| [dhruv1672/crossbot-coffee-serving-100-skills](https://huggingface.co/datasets/dhruv1672/crossbot-coffee-serving-100-skills) | xArm coffee serving: 100 randomised runs cut into 400 task episodes, RGB-D (LeRobot) |
| [dhruv1672/crossbot-g1-tray-delivery-rgbd](https://huggingface.co/datasets/dhruv1672/crossbot-g1-tray-delivery-rgbd) | G1 tray slide and delivery, 50 episodes, RGB-D |
| [dhruv1672/crossbot-act-s1-full-coffee](https://huggingface.co/dhruv1672/crossbot-act-s1-full-coffee) and the `crossbot-act-s*` models | ACT policies, one per station skill |
| [dhruv1672/crossbot-pi05-lora60-coffee](https://huggingface.co/dhruv1672/crossbot-pi05-lora60-coffee) | π0.5 LoRA fine-tuned on the coffee skills |

Dataset cards and provenance: [docs/datasets/](docs/datasets/). Policy comparison (paired A/B tests and training-vs-rollout drift from the recorded runs): [docs/thesis/policy_evaluation/](docs/thesis/policy_evaluation/README.md).

## Repository map

| Path | What |
|---|---|
| `crossbot/agents/team/core/` | Shared team runtime: LangGraph graph (`team.py`), planner, prediction check (`predict.py`), Neo4j team store, handover tools, live bridge to Isaac, café host |
| `crossbot/agents/team/xarm/`, `g1/`, `go2/` | The three robot teams: agents, safety rules, verifiers, customer memory |
| `crossbot/memory/`, `crossbot/retrieval/` | Temporal fact graph, write gate, filtered views, keyframes, Neo4j store; retrievers including time-aware GraphRAG |
| `crossbot/perception/` | ArUco fiducials, SAM 3 client, Cosmos grounding, depth geometry, live identity service, tray tilt |
| `crossbot/robots/` | Body controllers and executors for xArm, G1 (GR00T whole-body control, cuRobo arms) and Go2 |
| `envs/coffee_lab/` | Café environment pack: layout, maps, safety values (`safety.yaml`), asset locks |
| `tools/e2e/` | Launchers for live runs (xArm team, full café, G1 + Go2, rendezvous, Go2 customer workflow) |
| `tools/eval/` | Policy evaluation (ACT, GR00T, π0.5, LiLa-WAM) and re-analysis from recorded runs (`policy_analysis/`) |
| `tools/cosmos_pointing/`, `tools/curobo/`, `tools/datasets/` | Grounding training and evaluation, cuRobo planner services, dataset export and QA |
| `configs/` | cuRobo robot models, benchmark and sim-to-real configs |
| `tests/` | Unit and integration tests |
| `docs/` | Design, setup, datasets, results and historical records ([index](docs/README.md)) |
| `sim_node.py`, `scene.py`, `d435i_*.py`, `bridge/` | The original single xArm bench with simulated RealSense D435i cameras and the laptop–Spark bridge |

## Running

**Machines.** A Windows laptop with an RTX 5080 runs Isaac Sim 6 with the window open and the team processes. An NVIDIA DGX Spark (GB10) runs Neo4j, Cosmos-Reason2, SAM 3 and the cuRobo planners. Both are on one Tailscale network. Services, ports and installation: [docs/SETUP.md](docs/SETUP.md).

```powershell
# Laptop, from the repository root. Set OPENROUTER_API_KEY in this shell only (never in a file).
# Agentic xArm station run (team mode, one visible Isaac process); -Mode baseline runs the labelled fixed workflow
& .\tools\e2e\run_xarm_team_live.ps1 -Scene 60004 -Mode team
# Integrated café: check services and the host without launching anything
& .\tools\e2e\run_cafe.ps1 -Run C:\path\to\run_dir -Mode preflight
# G1 + Go2 full teams against one café host
& .\tools\e2e\run_fullsystem.ps1 -Run C:\path\to\run_dir -Ns test:agent_teams:<name>
```

Only one Isaac process runs per machine. Each run folder holds the host and team journals, every planner call (input, reasoning, answer), skill commands and results, and 1x multi-camera video. Stop a running host by creating `<run_dir>\live\STOP`.

### Reproducing the completed benchmarks

```bash
# B9 memory retrieval (add --store <neo4j env> to run on a disposable Neo4j)
python -m crossbot.bench.run --config configs/bench/default.yaml --out results/bench
python -m crossbot.bench.run --config configs/bench/heldout.yaml --out results/bench_heldout

# B8 grounding: Cosmos-Reason2-2B base vs LoRA on the BEHAVIOR-1K evaluation set
python tools/cosmos_pointing/build_behavior_eval.py --out behavior_eval   # builds the evaluation set (never used for training)
python tools/cosmos_pointing/eval_pointing.py --behavior <manifest in behavior_eval> --out runs/eval_base
python tools/cosmos_pointing/eval_pointing.py --behavior <manifest in behavior_eval> --lora <adapter dir> --out runs/eval_lora
```

### Tests

```bash
pip install -r requirements-crossbot.txt
pytest tests/          # memory tests that need Neo4j start one with tools/memory/neo4j_service.sh test-start
```

## Documentation

- [docs/README.md](docs/README.md): index of all documents, current and historical
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): agent teams, decision cycle, memory, EventLog, services
- [docs/thesis/RESEARCH_QUESTIONS.md](docs/thesis/RESEARCH_QUESTIONS.md): research questions, metrics and benchmarks
- [docs/SETUP.md](docs/SETUP.md): machines, services and launch
- [docs/INTEGRATION_BRANCH.md](docs/INTEGRATION_BRANCH.md): branch policy (`main` holds the consolidated thesis code)

## Third-party code and assets

Robot models, scene assets and model weights belong to their owners (NVIDIA Isaac Sim assets, UFactory, Unitree, BrainCo Revo2, Cosmos-Reason2, SAM 3, cuRobo, Qwen). See [NOTICE.md](NOTICE.md).
