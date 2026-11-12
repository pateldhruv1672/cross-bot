# Agent safety: bounded retries, placement surfaces, per-robot state

Issue #12 (PR #33 merged, and this follow-up) under the distributed contract of 2026-11-12: **each robot runs its own
LangGraph agent**. The only shared state is the memory canvas (objects, events, map, task ledger). Retry, safety and
escalation state belong to the robot that produced it.

## What each robot's agent enforces in code
| Rule | Where | Behaviour |
|---|---|---|
| Bounded retries | `crossbot/agent/retry.py`, `guard` node | An identical action may fail 2 times, and the same action on the same target 3 times, while the relevant memory state is unchanged. After that, proposals are suppressed and not executed. Any change to the robot, target, args or the entities named in the failure re-allows the action. |
| Terminal outcome | `assess` node | After 4 consecutive failed or suppressed attempts, or 2 suppressed or refused proposals, the outcome is `escalated`. The reason and recent failures are recorded, and an escalation event is written to the canvas. `run()` returns completed, escalated or step_limit. |
| Placement surfaces | `crossbot/core/support.py`, world `supports(target, object)`, agent guard | A placement must target a support surface, decided by semantics in this order: explicit `support` attribute, then `place_point`/`top_height`, then surface types. Placing an object on itself, support cycles and overloads are rejected. The agent refuses `support=false` targets from memory before its body acts. |
| Own execution only | `ledger_refusal` in `crossbot/agent/graph.py` | A robot may not report a step another robot has claimed, nor change a step another robot verified. A recipient claims a handed-over step itself. |
| Local state | LangGraph state + per-robot checkpointer thread | Retry counters and escalation live in the robot's own graph state and checkpoint. They survive that robot's restart and are invisible to other robots. |

## Evidence: two agent processes, xArm escalates, Go2 keeps exploring

![Two-process timeline](assets/agents/distributed_escalation_20261112_020553/timeline.png)

*Run `demo_distributed_20261112_020553`, `tools/arch/distributed_escalation_demo.py` on the DGX Spark. Data:
[docs/evidence/distributed_escalation_20261112_020553.json](evidence/distributed_escalation_20261112_020553.json).
Two OS processes, pids 154958 and 154959, each run their own agent and share only the Neo4j canvas namespace.
The xArm's action failed twice (2 failed executions); the next two proposals were suppressed and the agent escalated.
Go2 executed 9 exploration steps while the xArm was running and 7 after it escalated, all successful.
Go2's retry state stayed empty, and the canvas holds exactly one escalation event, attributed to the xArm.*

**Limits of this evidence:**
- The planners are scripted and the bodies are the symbolic lab. It shows the protocol and state isolation, not physical behaviour.
- Neo4j logged one transient lock-contention retry between the two writers. It resolved automatically.

## Evidence: real Qwen, tray on a chair
[docs/evidence/agent_safety_i12_chair.json](evidence/agent_safety_i12_chair.json), produced by `tools/arch/agent_safety_live.py`.
Setup: Qwen3.5-35B-A3B, symbolic coffee_lab world; G1 holds the tray and is told to put it on `chair_a_e1`.
- **Guarded:** Qwen proposed `place chair_a_e1` twice. Both were refused before execution and the run escalated; the tray was never on the chair.
- **Agent guard off:** the world refused the placement through `supports(target, object)`.

## Tests
- `tests/test_agent_safety.py` (12 tests):
  - repeated-failure bound
  - progress and external-change reset
  - legitimate repeats
  - chair refused, table/tray/handover accepted
  - planner step forms
  - cycles and load limits
- `tests/test_agent_locality.py` (5 tests):
  - one robot escalating does not stop Go2 or touch its state (two interleaved loops)
  - retry state is in each robot's own checkpoint and survives that robot's restart
  - a sender cannot report the recipient's execution
  - ledger rules
  - the recipient rejects an unsafe handover whatever the sender asked

## Not covered yet
- Placement checks in physics and real backends.
- `support` attributes on perception-sourced entities.
- The handover/notification protocol itself (task events, claim/ack, idempotency). Retry and safety state are already per robot, so the protocol does not need to share them.
- `crossbot/tasks/executor.py` (TaskRunner) is a centralized runner and does not meet the distributed contract; it is left for the architecture refactor.
