# Cognitive Portability in Agentic Robotics — Isaac Sim

A **research implementation** for controlled embodiment swapping across two
xArm7 parallel-gripper arms and a Unitree G1 with BrainCo Revo2 hands, with a
Go2 capability-mismatch baseline. The cognitive graph uses **real LangGraph**;
long-term memory is SQLite semantic/spatial/visual/episodic memory.

This machine has a working install already set up (see **Local environment
map** below). Everything in this README's "Run it" sections is copy-paste
runnable against that install, not a from-scratch setup guide.

## What's delivered, what's verified on this machine

| Component | Status |
| --- | --- |
| LangGraph `StateGraph` + SQLite checkpointing, memory system, mock benchmark | **Verified.** 17/17 unit tests pass; real `StateGraph`, not an imitation. |
| Isaac Sim 6.0.1 scene bridge, all 4 robots (xarm_left, xarm_right, g1_revo2, go2) | **Verified.** Real NVIDIA USD assets, real PhysX, booted and controlled via HTTP. |
| xArm7 joint control + camera observation | **Verified.** Joint map approved (`joint1..joint7`, `drive_joint`); wrist + overhead cameras produce real rendered PNG frames. |
| G1 + real Revo2 hands (not stock placeholder hands) | **Verified loads and renders.** Real finger joints present; head + both hand cameras produce real frames. Joint-map **not approved** for control — needs your review (see Policies). |
| `cogport benchmark --backend isaac` | **Verified.** Fails closed with `VLA_POLICY_ENDPOINT_NOT_CONFIGURED` when no policy server is attached — no fake success path exists. |
| Gemma 4 (`gemma4:e4b`) as the real VLM planner | **Verified.** Self-hosted via Ollama; correctly perceives real sim camera frames and produces valid structured skill plans end-to-end. |
| Go2 locomotion (`Go2FlatTerrainPolicy`, NVIDIA-bundled) | **Verified.** Walks a clean, stable multi-meter trajectory under a velocity command. Zero external install. |
| G1 locomotion (Holosoma `fastsac_g1_29dof.onnx`) | **Partial.** Reimplemented from the real reference source; height is now stable but it doesn't yet track the commanded direction. Not production-correct. |
| Sim2real bridge contract | **Designed and documented**, one real implementation written (`workers/real_xarm_bridge.py`). **Not yet run against physical hardware.** |
| Pi0.5 (xArm7 grasping) checkpoint + env | Downloaded, env ready. Input-map mapping mostly resolved from checkpoint/dataset evidence; gripper `scale`/`offset` is still an inference, not confirmed. `approved: false`. |
| GR00T-N1.7 (G1 BrainCo) checkpoint + env | Checkpoint downloaded (12GB); Python env now installed (`vla-groot`, Python 3.12). Not wired into a running policy server yet. Also gated on G1 Revo2 mapping review. |
| UnifoLM-VLA/VLM-Base checkpoints + env | **Installed and verified.** `unifolm_vla` + `deepspeed` + full stack (tensorflow 2.15, mujoco, dlimp, pytorch3d) all import cleanly in `vla-unifolm-win`. Needed a real CUDA Toolkit (not just the driver) for `deepspeed`'s build, plus a Windows packaging bug fix (two missing `.bat` launcher stubs in the `deepspeed` 0.16.9 sdist — patched locally). **Caveat:** unifolm-vla pins `torch==2.5.1`, which does not support the RTX 5080's `sm_120` (Blackwell) — PyTorch itself warns about this at import time. GPU tensor ops will fail until torch is upgraded (risks breaking deepspeed's compiled CUDA extensions) or inference runs CPU-only. |
| G1 balance control, hands-on grasping | Not implemented / not validated. |
| Go2 object manipulation | Not implemented (Go2 has no arm). |

A passed mock trial is not evidence that either VLA physically manipulates an
object in Isaac Sim. Inference fails closed if camera, checkpoint,
representation or joint mappings are unverified — this is enforced in code,
not just documented.

## Local environment map

| What | Where |
| --- | --- |
| cogport itself (LangGraph, CLI, benchmark) | `.venv` (Python 3.12) in the repo root |
| Isaac Sim 6.0.1 + Isaac Lab (run the scene bridge, Go2/G1 locomotion tests) | conda env `env_isaaclab_beta`, Python 3.11 |
| GR00T inference | conda env `vla-groot`, Python 3.12 |
| UnifoLM inference (install incomplete — see table above) | conda env `vla-unifolm-win`, Python 3.10 |
| Pi0.5 / LeRobot inference | conda env `vla-pi05` (set up by a parallel session) |
| Gemma 4 VLM planner | Ollama service (installed via winget), model `gemma4:e4b` |
| Vendor source (read-only references, G1 Revo2 USD, Holosoma locomotion source) | `vendor/` |
| Downloaded VLA checkpoints | `models/` |

## Run it: the mock pipeline (no GPU needed)

```bash
.venv/Scripts/python -m pip install -e '.[graph-sqlite,test,workers]'  # if not already installed
PYTHONPATH=. .venv/Scripts/python -m cogport.cli seed-memory --database data/memory.sqlite --snapshot data/seed_snapshot.json
PYTHONPATH=. .venv/Scripts/python -m cogport.cli benchmark --backend mock --embodiments xarm_left xarm_right --trials 5 --output results/mock_xarms
PYTHONPATH=. .venv/Scripts/python -m unittest discover -s tests -v
```

## Run it: the real Isaac Sim scene

```bash
# Full scene: xarm_left, xarm_right, g1_revo2 (real Revo2 hands), go2 -- all cameras
PYTHONPATH=. /c/Users/Dhruv/.conda/envs/env_isaaclab_beta/python.exe isaacsim/run_scene.py \
  --headless --port 8765 \
  --g1-usd "$PWD/vendor/g1_isaac_description/usd/g1_revo2.usd" \
  --camera-mounts configs/camera_mounts.validated.json

# In another shell, once it's up (~20-40s):
curl -s http://127.0.0.1:8765/status
curl -s "http://127.0.0.1:8765/observe?robot=xarm_left"
```

Omit `--g1-usd` to fall back to the stock G1 (no real hands, status will warn
about it). The scene bridge must be killed before relaunching on the same
port — it does not exit on its own.

## Run it: the isaac-backend benchmark

```bash
PYTHONPATH=. .venv/Scripts/python -m cogport.cli benchmark --backend isaac \
  --sim-url http://127.0.0.1:8765 --checkpoint-db data/graph_checkpoints.sqlite \
  --embodiments xarm_left xarm_right --trials 1 --output results/isaac_trial
```

Without `--policy-url`, this correctly reports `VLA_POLICY_ENDPOINT_NOT_CONFIGURED`
for pick/place skills — that's the fail-closed design working, not a bug.

## Run it: Gemma 4 as the real VLM planner

```bash
# One-time setup (already done on this machine):
#   winget install --id Ollama.Ollama
#   ollama pull gemma4:e4b

PYTHONPATH=. .venv/Scripts/python -m cogport.cli benchmark --backend mock \
  --planner vlm --vlm-endpoint http://localhost:11434/v1/chat/completions \
  --vlm-model gemma4:e4b --checkpoint-db data/graph_checkpoints.sqlite \
  --embodiments xarm_left --trials 1 --output results/gemma4_planner
```

This runs the real LangGraph graph with a genuinely self-hosted multimodal
model making the planning decisions, not the `rule`/`blind` reference planners.

## Run it: locomotion policies

```bash
# Go2 -- confirmed working, zero external install, NVIDIA-bundled policy
/c/Users/Dhruv/.conda/envs/env_isaaclab_beta/python.exe tools/locomotion_go2_walk.py

# G1 -- partial; see the docstring in this file and the status table above
/c/Users/Dhruv/.conda/envs/env_isaaclab_beta/python.exe tools/locomotion_g1_walk.py
```

Both print robot base position every 200 physics steps so you can see the
trajectory directly. See `docs/ISAAC_SIM.md` for the underlying
`Go2FlatTerrainPolicy` API and `docs/SIM2REAL.md` for how locomotion fits the
bridge contract.

## Run it: sim2real (xArm7)

```bash
# Real hardware bridge -- same /status, /observe, /command, /reset contract
# as isaacsim/run_scene.py. NOT YET RUN AGAINST PHYSICAL HARDWARE.
/c/Users/Dhruv/.conda/envs/env_isaaclab_beta/python.exe workers/real_xarm_bridge.py \
  --ip <real-xarm-controller-ip> --robot-name xarm_left --port 8765

# Then point the exact same benchmark command at it:
PYTHONPATH=. .venv/Scripts/python -m cogport.cli benchmark --backend isaac \
  --sim-url http://127.0.0.1:8765 --embodiments xarm_left --trials 1
```

See `docs/SIM2REAL.md` for the full contract, the safety invariant
(identical `configs/sim_joint_map.json` gating on both sim and real), and
what does *not* carry over automatically (ground-truth object poses, camera
calibration).

## Full physical-simulation integration instructions

1. **[G1 dual VLA / Revo2 simulation](docs/G1_DUAL_VLA.md)** — exact G1 asset,
   official UnifoLM server, GR00T BrainCo inference, mapping and safety tests.
2. **[LangGraph state and SQLite checkpointing](docs/LANGGRAPH.md)** — graph
   topology, nodes, conditions, and verified execution path.
3. **[Isaac Sim scene and cameras](docs/ISAAC_SIM.md)** — robot USDs, named
   camera mounting, joint maps, scene bridge and object verification limits.
4. **[Other policy setup](docs/POLICIES.md)** — Pi0.5 and GR00T environment notes.
5. **[Research protocol](docs/RESEARCH_PROTOCOL.md)** — experimental controls,
   metrics, snapshot hashes and data provenance.
6. **[SimReady asset setup](docs/SIMREADY.md)** — downloaded assets and licensing.
7. **[Sim2real bridge contract](docs/SIM2REAL.md)** — how the HTTP/JSON
   contract makes sim→real a config change, not a rewrite; safety invariant.
8. **[Cognitive memory quickstart](docs/MEMORY_QUICKSTART.md)** — the
   persistent SQLite semantic/spatial/visual/episodic memory API.

## What's next

Documentation here reflects infrastructure and integration work: real
simulation, real planning, real locomotion, a real sim2real seam. The
cognitive memory system (`cogport/memory.py`) and the agentic
graph/skill-selection logic itself (`cogport/langgraph_agent.py`) are
functionally complete but not yet the focus of deep iteration — that's the
next phase of work on this project.

## Repo layout

```text
cogport/langgraph_agent.py   REAL compiled LangGraph StateGraph
cogport/memory.py            Persistent semantic/spatial/episodic memory
cogport/benchmark.py         Frozen benchmark runner + metrics
cogport/planner.py           Rule ablation and remote VLM planner (OpenAI-compatible: Gemma 4 via Ollama, verified)
cogport/adapters.py          Mock and remote robot adapters (sim OR real -- see docs/SIM2REAL.md)
isaacsim/run_scene.py        Isaac Sim physics bridge and cameras (verified: all 4 robots, all cameras)
workers/policy_server.py     Pi0.5, GR00T, UnifoLM inference gateway
workers/real_xarm_bridge.py  Real xArm7 hardware bridge (sim2real; untested on physical hardware)
workers/unifolm_backend.py   Official Unitree /act request and response mapping
vendor/                      Read-only reference clones: g1_isaac_description (Revo2 USD), Isaac-GR00T, unifolm-vla, holosoma (G1 locomotion reference), IsaacSim_skills
configs/                     Skill registry, joint maps, camera mounts, policy IO configs
tools/preflight.py           Validate live scene and policies before experiments
tools/propose_g1_maps.py     Unapproved candidate G1 joint mapping
scripts/demo_mock.sh         Actual LangGraph mock-only exercise
```

## Source models and USD asset

- https://huggingface.co/zwonzis/pi05-xarm7-colored-lora — downloaded (`models/pi05-xarm7-colored-lora`)
- https://huggingface.co/JeffrinSam/GR00T-N1.7-G1-BrainCo-Pick — downloaded (`models/GR00T-N1.7-G1-BrainCo-Pick`)
- https://huggingface.co/unitreerobotics/UnifoLM-VLA-Base — downloaded (`models/UnifoLM-VLA-Base`)
- https://github.com/unitreerobotics/unifolm-vla — cloned (`vendor/unifolm-vla`)
- https://github.com/NVIDIA/Isaac-GR00T — cloned and installed into `vla-groot` env (`vendor/Isaac-GR00T`)
- https://github.com/isri-aist/g1_isaac_description — cloned (`vendor/g1_isaac_description`), real G1+Revo2 USD in active use
- https://github.com/BrainCoTech/brainco-description
- https://huggingface.co/spaces/nvidia/simready-central
- https://huggingface.co/ml6team/G1-robot-inspire-hands + https://github.com/amazon-far/holosoma — G1 locomotion ONNX + reference source (`vendor/holosoma`), partial integration
- Isaac Sim's bundled `Go2FlatTerrainPolicy` (`isaacsim.robot.policy.examples`) — zero-install Go2 locomotion, verified working

Pin versions, verify licenses before treating any result as thesis-grade
evidence. UnifoLM base weights are CC BY-NC-SA 4.0; research license
requirements differ from GR00T and the public G1 USD repository.
