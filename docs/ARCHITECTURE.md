# Cross-Bot architecture

This describes the system as it runs at the end of DATA 299A. The previous version of this document (written 2026-11-12, before the per-robot agent teams) is kept in [history/ARCHITECTURE_2026-11-12.md](history/ARCHITECTURE_2026-11-12.md).

## 1. Shape

Three robots share one café scene in Isaac Sim 6: an xArm-7 bimanual coffee station, a Unitree G1 humanoid with Revo2 hands and a Unitree Go2 quadruped. Each robot is driven by its own team of language-model and code agents, built as one LangGraph `StateGraph` in its own process (`python -m crossbot.agents.team.core.proc`). The teams never call each other. They share two things only:

- the **memory canvas**: facts with provenance in one Neo4j graph;
- the **EventLog**: handover tasks that one team offers and another claims.

Because the contract between teams is data in memory rather than function calls, a team can be replaced or moved to another body without changing the others. This is what the thesis measures.

```mermaid
flowchart TB
  subgraph T["Robot team (identical cycle for xArm, G1, Go2)"]
    TR["Trigger: EventLog offer or idle timer"] --> PL["Planner: one step as JSON"]
    PL --> PC["Prediction check"]
    PC --> SF["Safety rules"]
    SF --> WK["Skill agent (one per skill) + parallel monitors"]
    WK --> AU["Audit"]
    AU --> VF["Verifier (if the skill has one)"]
    VF --> PL
    PC -. "return with reasons" .-> PL
    SF -. "veto with reasons" .-> PL
  end
  WK <--> |"one command, measured facts"| EX["Executor in Isaac Sim"]
  T <--> |"facts, offers, claims, leases"| MEM[("Neo4j: memory canvas and EventLog")]
```

## 2. One decision cycle

Implemented in `crossbot/agents/team/core/team.py`. The cycle is closed loop: one step is decided, checked, executed and audited, and its measured outcome returns to the planner before anything else is decided.

1. **Trigger.** A handover task the robot can perform is offered in the EventLog, or (Go2) its idle duty timer fires. Claiming takes a lease with a fencing token so two robots cannot work on the same task; the planner re-checks the task's preconditions in memory before accepting.
2. **Planning one step.** The planner (Qwen3.5-35B through OpenRouter, `qwen/qwen3.5-35b-a3b`) receives the task goal and success conditions, the body's skills and capabilities, the declared world rules, a reach table computed for this body from perceived positions, current facts from memory, and the results of earlier steps. It returns exactly one step: skill, parameters, arm (if the body has more than one) and the agent that should run it. Code never lists candidate options and never chooses for the planner.
3. **Prediction check** (`core/predict.py`). A repeat gate first returns a step identical to one that just failed or was not verified, unless something relevant changed (a fresh fact about its objects, at least 0.3 m of robot motion or 0.1 m change in pose uncertainty). The predictor (Cosmos-Reason2-8B) then states the expected effects and passes the step or returns it with reasons. It never ranks or picks. If the model is unavailable the step passes and the run records `PREDICT-UNAVAILABLE`.
4. **Safety.** Rule functions in code (reach, payload, clearance, pose uncertainty, tilt, ...) approve or veto; a veto returns to the planner with reasons. Steps marked as needing consent pause the graph with LangGraph `interrupt()` until an operator answers.
5. **Execution.** The approved step is sent with LangGraph `Send` to the one agent registered for that skill, with any monitors (for example formation spacing during walks) in parallel. The worker sends one command to the robot's executor in Isaac through the live bridge (`core/live.py`) and receives measured facts back.
6. **Audit and verification.** The audit agent compares the skill's expected effects with fresh memory and records conflicts; a dedicated verifier runs next where one exists (for example the G1 tray verifier after pick, carry and place).
7. **Outcome.** The planner classifies the last step as *verified*, *unverified*, *contradicted* or *action failed* from re-observed memory and uses that record in its next prompt. When the success conditions hold in memory, it completes the task in the EventLog with evidence ids.
8. **Stopping.** No fixed step or call budget. Three failed steps in a row end the task as failed; a loop guard ends it after four identical executions in a row.

Only the planner routes the graph. Rules sit in four layers the language model cannot override: advice in the prompt, the prediction check, the safety rule functions, and gates inside each skill (pose uncertainty, clearance, tilt, arrival). Fixed workflows from earlier development are kept only as labelled baselines (`-Mode baseline` in the launchers) and are never used in team mode.

## 3. The three teams

| Team | Agents | Role in the café | Specific rules |
|---|---|---|---|
| Go2 (`crossbot/agents/team/go2/`, core agents) | planner, `go2_exploration`, `go2_customer_memory`, `go2_audit`, `go2_formation`, safety | Observer: looks around, registers guests and seats, offers `serve_coffee` | keeps off customers and doorways; map-referenced walks blocked above 1.0 m pose uncertainty; a live identity thread (SAM 3 + depth + Cosmos) writes provisional, then validated customers without waiting for the planner; `serve_coffee` is admitted only if code finds the guest present and seated |
| xArm station (`crossbot/agents/team/xarm/`) | `xarm_planner`, `xarm_monitor`, `xarm_executor`, safety, audit | Claims `serve_coffee`, makes the coffee, offers `deliver_tray` | plans skill, arm and order; `inspect` reads ArUco fixtures, Cosmos points at the cup, SAM 3 segments it, depth measures it; cuRobo plans every grasp and trajectory; press verified from fingertip travel and joint effort, placement by Cosmos + SAM 3 + depth |
| G1 (`crossbot/agents/team/g1/`) | planner, `g1_navigation`, `g1_skills`, `g1_tray_verifier`, `g1_formation`, safety, memory audit | Claims `deliver_tray`, walks, carries, places on the guest's table | decides from an added top RGB-D camera (labelled as an added sensor), its lidar and odometry; clearance from the swept volume of the next motion; tray tilt and fresh-view gates; guest table must be fresher than 60 s, otherwise it offers `locate_person` for the Go2 |

No robot commands another; every hand-off is an offer that another team decides to claim.

## 4. Memory and handover

All shared state lives in one Neo4j graph, opened per run in its own namespace (`crossbot/memory/`, `crossbot/agents/team/core/store.py`).

- **Facts** are (subject, predicate, object) triples with a validity interval, observing robot, confidence, source, scope (world fact vs body-dependent experience) and evidence ids. Functional predicates such as `on`, `held_by` and `sitting_at` close the previous value when a new one arrives, so history is kept.
- **Write path** (`memory/write_gate.py`): a fact without a source is refused. Measured sources (perception, interaction, affordance) are admitted; language-model inferences, user statements, the authored layout and privileged simulator reads are held as claims and can never supersede a measured fact. A customer counts as served only after a sensor-verified delivery to that customer's table and a measured fill for the same order.
- **Read path** (`memory/view.py`, `memory/filters.py`): decisions that allow an action read a provenance-filtered view; decisions that block an action read the full graph. Planners get the relevant facts as text with ages and freshness bounds. Time-aware GraphRAG (`crossbot/retrieval/graphrag.py`) is benchmarked but not yet wired into the live planners.
- **EventLog** (`core/handover.py`): the only channel through which work passes between robots. A task states what must become true, never how. A claim carries a lease and fencing token, the receiver re-checks preconditions with its own sensors, a lease keeper renews long tasks, and completion needs evidence ids. There is no central planner or allocator.

## 5. Perception, motion and bodies

- **Perception** (`crossbot/perception/`): Cosmos-Reason2-8B for scene reasoning and the prediction check; an optional 2B RoboPoint-adapted grounding model (`grounding_2b.py`); SAM 3 segmentation; ArUco fiducials; depth geometry. A pointed location is only a proposal and needs sensor agreement before action.
- **Motion**: cuRobo plans xArm grasps and trajectories against a collision world built from perceived poses (separate planner instance for the lowered station) and the G1 arm motions (`crossbot/robots/g1/curobo_arms.py`). The G1 walks with GR00T whole-body control; the Go2 uses its locomotion policy with lidar-based navigation.
- **Sensors**: decisions use simulated onboard RGB-D, lidar, encoders and IMU. Simulator ground truth is recorded only for scoring after the run.
- **Safety values** for the café are in `envs/coffee_lab/safety.yaml`.

## 6. Machines and services

| Machine | Runs |
|---|---|
| Windows laptop, RTX 5080 | Isaac Sim 6 (visible window), the team processes, launchers in `tools/e2e/` |
| NVIDIA DGX Spark (GB10) | Neo4j, Cosmos-Reason2 server, SAM 3 server, cuRobo planner services, training |

The machines share a Tailscale network; localhost-only services on the Spark are reached through SSH tunnels. Ports and setup: [SETUP.md](SETUP.md).

## 7. Labels and honesty rules

Every result names what produced it: *skill check* (scripted calls, no planner), *agentic run in Isaac* (full team), *diagnostic* (integrated run used to find faults, not thesis evidence) or *frozen evaluation*. Every fallback a run uses is listed in its results.
