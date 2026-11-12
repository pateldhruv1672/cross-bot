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


## At-least-once delivery vs physical effects (`crossbot/agent/actuation.py`)
The shared EventLog (#50) delivers task events **at least once**. Its fencing tokens stop **stale store writes**,
but they cannot stop a motor command that is already running. Each robot therefore guards its own body:

| Mechanism | Behaviour |
|---|---|
| Single local actuator owner | `ActuatorGate(robot, body)` holds an OS file lock per robot, so a second process for the same robot cannot command the body. One command runs at a time. |
| Command journal | A robot-local, fsync'ed JSONL file. The **intent** is written before the body moves and the outcome after. |
| Stale commands | Before dispatch the gate checks the command's `Fence` (task, token, lease) against the EventLog, and refuses any token older than one already executed. Rejection happens before the body moves. |
| Lease loss | A watchdog re-checks the claim while the command runs. If the lease is lost or within `lease_margin_s` of ending, the gate calls `body.stop()` and waits for the acknowledgement. `safe_release()` hands the claim back only after an acknowledged stop; without an ack the robot keeps the claim and the outcome stays ambiguous. |
| Ambiguous outcomes | An intent with no outcome (crash, or a lease-loss stop) is reconciled from a **fresh** body observation and from memory newer than the intent. Effect present: recorded as done and **not repeated**. Contradicted on a fresh view: may run once more. Unknown: every side-effecting action stays blocked and the agent escalates. Only declared idempotent actions (navigation, observation, reporting) run again without proof. |
| Takeover | A robot that claims a task whose previous claimant announced `actuation:<cmd> <action> <target>` and then lost its lease runs `takeover_check()` first. The result is `already_done` (complete with evidence), `proceed`, or `blocked` (reject or ask for inspection). |

![Crash after actuation, takeover](assets/agents/takeover_crash_20261112_021717/timeline.png)

*Run `demo_takeover_20261112_021717` with `tools/arch/takeover_crash_demo.py` on the shared Neo4j EventLog. Data:
[docs/evidence/takeover_crash_20261112_021717.json](evidence/takeover_crash_20261112_021717.json).*
- Arm A's process claimed `brew_1` (token `#2`), announced `actuation: press`, pressed (the effect is written to a world-state file), and was **SIGKILLed** before writing its outcome.
- After the lease ended in database time, arm B's process claimed the task (token `#4`). Its `takeover_check` read a fresh observation of the machine and returned `already_done`, so arm B completed the task with evidence **without pressing again**. The button was pressed once.
- **Limits:** a file stands in for the machine, and the two "arms" are two processes. This is protocol evidence, not a physical handover.

Tests: `tests/test_actuation.py` (11):
- single owner (including a second OS process)
- crash after actuation before the event (in-process, and a real `SIGKILL` of a child process)
- crash before actuation, followed by one checked retry
- an unknown outcome blocks side-effecting retries while navigation still runs
- a stale command is refused before actuation, and the store refuses the stale write too
- lease loss stops the motion, and release waits for the ack
- no release without a stop ack
- takeover reconciliation (`already_done` / `proceed` / `blocked`)
- catalog effect binding
- an agent with a gate escalates instead of repeating an ambiguous press

**Integration still open (runtime / architecture workstream):**
- wrap each robot body in `ActuatorGate`
- set `fence_provider` when the robot claims a task
- publish the `actuation:` progress note before side-effecting commands
- call `takeover_check` after a claim
- implement `stop()` with an honest acknowledgement in every real or physics body (Isaac controllers, xArm SDK, WBC)

### Reading a stop result (`stop_status` / `stop_acknowledged` / `call_stop`)

One helper decides whether a body has stopped; every caller (the gate's lease watchdog, `safe_release`, the runtime's
`GuardedBody`) must use it. Only `True` (legacy) or a mapping with `acknowledged` exactly `True` counts. A dict such as
`{"acknowledged": False, "reason": "drive fault"}` is **not** an acknowledgement (before this fix the gate read any
non-empty dict as acked). Truthy strings, `1`, missing keys, exceptions and timeouts are not acknowledgements either.
An acknowledged mapping is still refused when the backend reports `quiescent` other than `True` or a residual `speed`
above `QUIESCENT_SPEED` (0.01). When quiescence is not reported it is journaled as `unknown`, never assumed. `call_stop`
prefers `body.safe_stop()` (the readiness contract) over `stop()`. Each command also reaches the backend with
`step["_cmd"] = {cmd_id, robot, task_id, token, token_version}` so an actuator-side bridge can refuse a stale session
itself. Tests: `tests/test_stop_ack.py`.

## Body contract: which adapters may take over a task (`crossbot/agent/body_contract.py`)

`ActuatorGate` can only be as safe as the body under it. A stop nobody acknowledges, or an observation that never shows
the effect again, leaves every ambiguous command blocked or, worse, lets it look finished. `run_contract(case)` drives an
adapter through five checks and returns a report the robot's own runtime can store and gate on with
`missing_capabilities(report)`. These are the five capabilities the runtime guard requires before an EventLog takeover
or a fallback (`state/pilotBackendGate`):

| capability | what the check does |
|---|---|
| `single_actuator_owner` | a second gate, and a second process, for the same robot are refused; another robot is unaffected |
| `session_fencing` | commands under a foreign claim, or with an older token than one already executed, never reach `body.execute` |
| `safe_stop_ack` | the lease runs out during a long command: `stop()` must be acknowledged within the timeout **and** the command must actually end within it; only then is the claim released, and the cut-off command stays ambiguous |
| `observe_full` | after the step, the effect is in every observation from the same adapter and from a freshly constructed one (restart); before it, the effect is not claimed |
| `ambiguous_outcome_reconciliation` | crash after actuation, before the outcome: the restarted gate reconciles to done and does not dispatch again; crash before actuation: never dispatched twice |

Checks command the body for real, so `backend="real"` raises `MotionNotAuthorized` unless the caller passes
`allow_motion=True` for that run.

![Contract matrix for the existing adapters](assets/agents/body_contract_20261112_024747/matrix.png)

*Run `body_contract_20261112_024747` (`tools/arch/body_contract_report.py`, base main 5927702), evidence
[`docs/evidence/body_contract_20261112_024747.json`](evidence/body_contract_20261112_024747.json). Neither adapter in the repo is
takeover-ready. Both lack `stop()`: their commands are instantaneous, so there is no motion to stop and no ack to give.
The `SymbolicWorld` adapter that `TaskRunner` uses observes with `delta=True`, so a second observation no longer shows
the pressed machine: a crash after the press is reconciled as **unknown**, which blocks the robot (it does not press
again, but it cannot progress either). `SymbolicLab` reports full state and reconciles correctly. These are symbolic
backends: passing says nothing about a physical stop or task success, and no physics or real-robot adapter exists yet
to test.*

A runtime that verifies a whole recipe step from a fresh observation records that on the gate's journal with
`gate.mark_reconciled(cmd_id, 'done' | 'not_done', evidence)` instead of re-verifying each command; evidence is required.

What a new backend adapter (Isaac, real xArm/G1/Go2) needs to pass: a `safe_stop()` that returns
`{"acknowledged": True, "quiescent": True, "speed": ...}` only after the controller reports zero commanded velocity, an `execute()` that returns promptly once stopped, and an `observe()` that reports
current state (not deltas) from the robot's own sensors. Tests: `tests/test_body_contract.py` (9), including bodies that
ack a stop but keep moving, never ack, finish too fast to prove a stop, or observe deltas only.

### Session binding (`crossbot.body_contract/v1.1`, review r5 2026-11-12)

A v1 report was bound only to robot, backend kind and a 7-day age, so a report copied to another adapter instance, or
replayed after a restart, still passed both the runtime's readiness check and the fallback's. v1.1 binds a report to
the **live actuator session** of the adapter that will actually be commanded:

* The adapter holds one `ContractSession(adapter_id, code_hash, session_id, session_started_at)` per construction
  (`adapter.contract_session`, or duck-typed `contract_identity()` / `contract_attest()` / `contract_verify()`).
  `instance_id` is random per construction; `session_id` names the live actuator session (bridge / ROS node GUID,
  Isaac stage instance, controller boot id) and is required; `code_hash_of(AdapterClass, ...)` hashes the adapter's
  source. The session also holds a random HMAC key that is never serialized.
* `run_contract(case, bind=live_adapter)` records `subject` (robot, backend and the live identity), the
  `tested_code_hashes` of the adapter copies the checks drove (they need restarts, so they cannot all be the live
  object), a fresh `nonce`, `report_id = sha256(canonical report)` and `hmac` = HMAC of nonce + report_id under the live
  key. The session remembers which report each nonce was bound to.
* `report_problem(report, adapter, robot, backend_kind, now, execution_mode=, privileged=)` is the **one** checker for
  the runtime (`readiness.require_backend`) and the fallback (`execution_blocker`); both keep their own copies until
  #58 and #53 switch to it. `None` means accepted; otherwise it returns the reason.

| presented report | result |
|---|---|
| same live session, physics backend, all five passed | accepted, **simulation use only** |
| symbolic backend | only for a privileged adapter in a `privileged_evaluation` run (unchanged) |
| `backend_kind == "real"`, even with a valid session | refused: no report authorizes hardware motion |
| v1 report, or v1.1 run without `bind` | refused: no session binding |
| another adapter instance, session or adapter id (same robot and backend) | refused |
| pre-restart report after the adapter restarts (new instance, session and key) | refused |
| `at` before `session_started_at`, older than 7 days or in the future | refused |
| subject `code_hash` differs from the live adapter, or the checks drove other code | refused |
| content edited after signing (report_id mismatch), or report_id recomputed (nonce bound to the original) | refused |
| nonce this session never issued, nonce reused for another report, forged or missing HMAC | refused |
| live adapter or report without a `session_id` | refused |

Reports are verifiable only inside the live process that holds the session key, which is the point: a report stored in
memory or on disk is evidence for that session and becomes useless after any restart, so the contract must be re-run.
Threat model: copied, stale and replayed reports and code drift inside one robot's runtime, not a hostile process that
already holds the live adapter object.

**Readiness is not physical authorization.** A passing, session-bound report proves protocol conformance of this adapter
code in this session on a symbolic or physics backend. It may let simulation takeover, fallback or reconciliation run
when the runtime flags are set. It never authorizes hardware motion: physical motion needs a separate per-run,
bench-present user authorization that no report can produce, and `report_problem` refuses `real` unconditionally until
that mechanism exists and is reviewed. Tests: `tests/test_body_contract_session.py`.

Adoption (after #58 / #53 land), replacing the local copies:

```python
from crossbot.agent.body_contract import report_problem
why = report_problem(contract_report(contract), body, robot, contract.get("backend_kind"), now,
                     execution_mode=execution_mode, privileged=contract.get("privileged") is True)
```

Adapters must then build a `ContractSession` and the readiness fixtures must call `run_contract(case, bind=adapter)`
with the adapter instance the runtime holds.
