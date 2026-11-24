# Cross-Bot

Cross-embodiment robot agents for the thesis **Predict, Then Coordinate: Decentralized Heterogeneous Robot Teams that Choose Who Does What, and Where to Hand Over**. Robots with different bodies (xArm-7 bimanual station, Unitree G1 with Revo2 hands, Unitree Go2) work concurrently in a shared environment with no central planner; before each coordination decision (claiming a task, using a shared resource, choosing a handover state) a robot predicts its outcome, then commits through a durable claim-and-lease protocol. Research questions, metrics and the 299A/299B split: **[docs/thesis/RESEARCH_QUESTIONS.md](docs/thesis/RESEARCH_QUESTIONS.md)**. The original question (can robots with different bodies share object-centric memory and task progress, so one can continue a task another started?) is kept as RQ3, cognitive portability.

This repository currently contains the first embodiment and the infrastructure under it:

- an **Isaac Sim 6 digital twin of a bimanual xArm-7 bench** with three simulated Intel RealSense D435i cameras (two wrist, one bird's-eye), stereo-derived depth, colour-aligned depth and coloured point clouds;
- a **distributed setup**: an RTX laptop runs the simulator, a DGX Spark serves policies and stores data, connected over Tailscale with ROS 2;
- an **episode recorder** for matched RGB-only and RGB-D training;
- the **Cloak** (Stanford TML) xArm-7 embodiment as patches for zero-shot pi0.5 deployment.

The full plan is in **[TODO.md](TODO.md)**.

## Architecture (now)

```mermaid
flowchart LR
  subgraph LAP["RTX laptop (Windows)"]
    SIM["Isaac Sim 6 (visible)<br/>sim_node.py"]
    REC["recorder<br/>RGB, depth, aligned depth,<br/>render-time poses, actions"]
  end
  subgraph SPK["DGX Spark"]
    POL["Cloak pi0.5 policy server<br/>xarm7 embodiment"]
    ROSC["ROS 2 consumers, RViz"]
    DATA["datasets (SHA-256 verified)"]
  end
  SIM -- "ROS 2: clock, TF, joints,<br/>previews, point clouds" --> ROSC
  SIM <-- "websocket: observations / action chunks" --> POL
  REC -- "scp + manifest" --> DATA
```

## Repository map

| Path | What |
|---|---|
| `TODO.md` | Thesis implementation plan: architecture, phases, experiments, decisions |
| `sim_node.py` | Laptop simulator node: scene, control loop, ROS topics, recording, policy client |
| `scene.py`, `setup.json` | Bench layout (table, arms on the table top, wrist hardware, cameras). Values are estimates until measured |
| `controller.py` | Damped-least-squares Cartesian controller on the PhysX Jacobian |
| `d435i_rig.py`, `d435i_model.py`, `d435i_profile.json` | D435i rig (colour + stereo pair) and depth observation model |
| `alignment.py`, `alignment.cpp` | Depth-to-colour alignment (C library or exact NumPy fallback) |
| `pointcloud.py` | Metric pointmaps and coloured world-frame point clouds from aligned depth |
| `bridge/` | Distributed setup: shared config, laptop PowerShell scripts, Spark scripts, keys |
| `crossbot/` | Memory (temporal graph, shared canvas, MessyMem analyzer/keyframes), GraphRAG retrieval, MessyNav navigation, LangGraph agents, AgentCanvas body graphs, retrieval benchmark. See `docs/MEMORY_AND_AGENTS.md` |
| `crossbot/hal/`, `crossbot/sim2real/`, `configs/sim2real/`, `tools/real/` | Sim-to-real: shared episode contract, safety filter, runner (shadow/execute), real xArm + RealSense drivers, hand-eye calibration, real-to-sim overlay, system identification, gap metrics. See `docs/SIM_TO_REAL.md` |
| `configs/bench/`, `data/bench/` | Benchmark configs and frozen held-out paraphrases |
| `integrations/cloak/` | Cloak xArm-7 embodiment as a patch series on upstream Cloak |
| `tools/` | Runtime and render-lag probes |
| `tests/` | Alignment equality and point-cloud geometry tests |
| `camera_stream.py`, `stream.sh`, `rviz.sh`, `cameras.rviz` | Older single-machine (Spark-only) live stream |
| `probe_*.py` | Scene, reach and mount probes used while building the twin |
| `assets/ufactory/` | UFactory xArm-7 and gripper USD (from Isaac Sim assets) |
| `docs/` | Setup guide and verification record |

## Quick start

See **[docs/SETUP.md](docs/SETUP.md)**. In short:

```bash
# Spark
bridge/spark/setup.sh
bridge/spark/serve_policy.sh          # once the checkpoint is extracted
```
```powershell
# Laptop
powershell -ExecutionPolicy Bypass -File bridge\laptop\setup.ps1
powershell -ExecutionPolicy Bypass -File bridge\laptop\run_sim.ps1 --mode demo --record --seconds 20
powershell -ExecutionPolicy Bypass -File bridge\laptop\push_episodes.ps1
```

## Status

What is verified and how is in **[docs/VERIFICATION.md](docs/VERIFICATION.md)**. Not done yet: policy-mode rollout with the real checkpoint, training-data converter, render-lag confirmation, wrist depth dropout investigation, G1 and Go2, memory and agents (see TODO.md).

## Third-party code and assets

See [NOTICE.md](NOTICE.md).
