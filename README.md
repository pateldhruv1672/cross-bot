# Cross-Bot

Cross-Bot is the code for the M.S. thesis **Cognitive Portability in Agentic Robotics: Benchmarking High-Level Reasoning Across Heterogeneous Robot Embodiments** (Dhruvkumar Patel, M.S. Applied Data Science, San José State University; DATA 299A/299B).

Cognitive portability is the ability to reuse a robot's high-level reasoning, task representation and memory when its body changes. The thesis holds the high-level agent and task representation fixed and varies the body adapter, access to prior memory and the outcome check applied to each chosen action. The testbed is a simulated café in Isaac Sim with three different robots:

- **xArm-7 bimanual station** (prepares coffee: pick, place, press, stage the cup on a tray),
- **Unitree G1** humanoid with Revo2 hands (carries the tray to the guest's table),
- **Unitree Go2** quadruped (observes the room, registers guests and their seats).

Each robot has its own LangGraph agent team. The teams never call each other; they share only a temporal Neo4j memory and a claim-and-handover ledger (the EventLog).

## Status (end of DATA 299A)

| Area | Result | Evidence label |
|---|---|---|
| xArm agentic station | 16 runs; 118 of 132 executed skills succeeded (89.4%); run 16 completed the whole station task, including the delivery offer | agentic run in Isaac |
| Go2 guest registration | all three seated guests found in three of four café runs; 11 of 19 coffee offers went to distinct real guests | integrated diagnostic |
| G1 handled-tray pickup | lifts the tray as an isolated skill from a fixture start; none of 26 agentic attempts reached the pickup | skill check / agentic diagnostic |
| Integrated café | no run has delivered coffee end to end yet | diagnostic |
| Object grounding | LoRA-adapted Cosmos-Reason2-2B: 33.6% to 58.9% on the BEHAVIOR-1K evaluation set | frozen evaluation |
| Memory retrieval | time-aware GraphRAG: 90.1% of paraphrased questions vs 42.6% for BM25 | frozen evaluation |
| Embodiment swap (RQ1) | not run yet; planned for DATA 299B | — |

Fallbacks used in each run are listed in the run results and in the report's fallback ledger. Nothing here has run on physical robots.

## System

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

Every team runs the same closed decision cycle: trigger (an EventLog offer, or the Go2 idle timer) → the planner picks exactly one step → prediction check → safety rules (approve or veto) → the one agent registered for that skill executes it in Isaac → audit and verifier → the measured outcome goes back to the planner. Code never lists options for the planner or chooses for it. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the team contract in [crossbot/agents/team/CONTRACT.md](crossbot/agents/team/CONTRACT.md).

## Repository map

| Path | What |
|---|---|
| `crossbot/agents/team/core/` | Shared team runtime: LangGraph graph (`team.py`), planner, prediction check (`predict.py`), Neo4j team store, handover tools, live bridge to Isaac, café host |
| `crossbot/agents/team/xarm/`, `g1/`, `go2/` | The three robot teams: agents, safety rules, verifiers, customer memory |
| `crossbot/memory/` | Temporal fact graph, write gate (evidence and provenance), filtered views, keyframes, Neo4j store |
| `crossbot/retrieval/` | Retrievers, including time-aware GraphRAG (benchmarked in `crossbot/bench/`) |
| `crossbot/perception/` | ArUco fiducials, SAM 3 client, Cosmos grounding, depth geometry, live identity service, tray tilt |
| `crossbot/robots/` | Body controllers and executors for xArm, G1 (GR00T whole-body control, cuRobo arms) and Go2 |
| `envs/coffee_lab/` | Café environment pack: layout, maps, safety values (`safety.yaml`), asset locks |
| `tools/e2e/` | Launchers for live runs: xArm team (`run_xarm_team_live.ps1`), full café (`run_cafe.ps1`), G1 + Go2 (`run_fullsystem.ps1`), rendezvous, Go2 customer workflow |
| `tools/eval/`, `tools/cosmos_pointing/`, `tools/curobo/` | Policy evaluation (ACT, GR00T, π0.5) and its re-analysis from recorded runs (`tools/eval/policy_analysis/`, results in [docs/thesis/policy_evaluation/](docs/thesis/policy_evaluation/README.md)), grounding training and evaluation, cuRobo planner services |
| `configs/` | cuRobo robot models, benchmark and sim-to-real configs |
| `tests/` | Unit and integration tests (memory tests need a test Neo4j) |
| `docs/` | Design, setup, datasets, results and historical records ([index](docs/README.md)) |
| `sim_node.py`, `scene.py`, `d435i_*.py`, `bridge/` | The original single xArm bench with simulated RealSense D435i cameras and the laptop–Spark bridge |

## Running

Machines: a Windows laptop with an RTX 5080 runs Isaac Sim 6 with the window open; an NVIDIA DGX Spark (GB10) runs Neo4j, Cosmos-Reason2, SAM 3 and the cuRobo planners; both are on one Tailscale network. Setup steps and service ports are in [docs/SETUP.md](docs/SETUP.md).

```powershell
# Laptop, from the repository root. OPENROUTER_API_KEY must be set in this shell only.
# Agentic xArm station run (team mode, one visible Isaac process):
& .\tools\e2e\run_xarm_team_live.ps1 -Scene 60004 -Mode team
# Integrated café: check services and the host without launching anything
& .\tools\e2e\run_cafe.ps1 -Run C:\path\to\run_dir -Mode preflight
```

Only one Isaac process runs per machine. Each run writes its journal, planner calls, skill results and 1x multi-camera video into its run folder.

## Documentation

- [docs/README.md](docs/README.md): index of all documents, current and historical
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): agent teams, decision cycle, memory, EventLog, services
- [docs/thesis/RESEARCH_QUESTIONS.md](docs/thesis/RESEARCH_QUESTIONS.md): research questions, metrics and benchmarks
- [docs/SETUP.md](docs/SETUP.md): machines, services and launch
- [docs/INTEGRATION_BRANCH.md](docs/INTEGRATION_BRANCH.md): branch policy (`main` holds the consolidated thesis code)

## Third-party code and assets

See [NOTICE.md](NOTICE.md).
