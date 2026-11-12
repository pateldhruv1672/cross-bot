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

### Session binding (`crossbot.body_contract/v1.1`, review r5 and safety review of #62, 2026-11-12)

A v1 report was bound only to robot, backend kind and a 7-day age, so a report copied to another adapter instance, or
replayed after a restart, still passed the runtime's readiness check and the fallback's. v1.1 binds a report to the
**live actuator session** of the adapter that will actually be commanded, and to nothing the adapter merely declares.

**Adapter side.** Each adapter builds exactly one session at construction:

```python
self.contract_session = ContractSession(self, session_id=<live actuator session>, backend_kind="physics",
                                        current_session_id=lambda: <re-read live session id>, modules=(bridge_module,))
```

`body_contract` derives `adapter_id` (module.qualname) and `code_hash` from the adapter object itself. The hash covers
the source of every class in its MRO plus the declared bridge modules, and an adapter whose source cannot be located
cannot build a session. `backend_kind` (`symbolic` | `physics` | `real`) is fixed in the identity. `session_started_at`
is wall-clock time, and monotonic or sim time is refused. The session also holds a random HMAC key and the creating
pid; it cannot be pickled or copied, and a forked child must build its own. `session_id` (bridge / ROS node GUID, Isaac
stage instance, controller boot id) is required. `current_session_id` is re-read at every check, so a reconnect under
the same adapter object invalidates the report.

**`run_contract(case, bind=live_adapter)`:**
1. Revokes every earlier report of that session as the run starts (a crashed run leaves nothing valid).
2. Runs the five actuating checks on **isolated clones** from `case.setup()`. It refuses to drive the live adapter
   itself, and refuses with `MotionNotAuthorized`, before any command, any clone or bound adapter that declares
   `real`, an unknown kind or conflicting kinds. Each clone's identity is recorded in `tested`.
3. Runs a **non-moving live probe** on the bound adapter: its session id is still current, two fresh full observations
   (`observe_full()` preferred) answer, and an idle `safe_stop()` is acknowledged **and** quiescent within the timeout.
   `execute()` is never called on the live adapter.
4. Attests the report with a single-use run token (pass or fail): `report_id` = sha256 of the canonical report, an
   HMAC of nonce and report_id, and the `checker_hash` of `body_contract` + `actuation`. It becomes the session's
   **only** valid report.

Without `bind` the report is `crossbot.body_contract/v1.1+unbound`. `missing_capabilities` can still read it, but it is
never session evidence. Because its schema differs, the current #58/#53 checks (which require the `SCHEMA` constant)
refuse it too.

**`report_problem(report, adapter, robot, backend_kind=None, now, execution_mode=, privileged=)`** is the **one**
checker for the runtime (`readiness.require_backend`) and the fallback (`execution_blocker`). It accepts only a
genuine `ContractSession` (exact type, owned by the object that holds it; adapter-provided identity or verification is
never consulted), unwrapping `GuardedBody.b` / `ActuatorGate.body`. The backend kind comes from the session; the
adapter's `contract['backend_kind']` must agree with it; a caller's `backend_kind` may only restrict it.

| presented report | result |
|---|---|
| current report of this live session, physics, all five passed, live probe passed | accepted, **simulation use only** |
| symbolic session | only for a privileged adapter in a `privileged_evaluation` run (unchanged) |
| session `real` (whatever the caller or the declaration says), or declaration `real` vs session `physics` | refused: no report authorizes hardware motion |
| v1 report, or `v1.1+unbound` | refused: no session binding |
| another adapter instance, session, adapter id or process (fork) | refused |
| pre-restart report after a restart, or a reconnect under the same adapter object | refused |
| an earlier report after any newer run of the session (pass or fail), or while a run is in progress | refused (superseded) |
| live adapter code changed since the session was built, subject hash differs, or a different checker version | refused |
| clones of another class/code/backend kind, clones sharing the live instance or session, no clone identities | refused |
| no live probe, or a live session that cannot acknowledge an idle stop as quiescent | refused |
| `at` before the session start, in the future, or older than 8 h (wall clock and in-session monotonic) | refused |
| content edited (report_id mismatch), report_id recomputed, nonce changed or reused, forged or missing HMAC | refused |
| live adapter or report without a `session_id`; a duck-typed, subclassed or transplanted session | refused |

The maximum age is now 8 h (was 7 days). A report is in any case valid only for the life of its session, and the cap
bounds drift that a code hash cannot see (controller firmware, calibration, brakes, a long-lived sim stage) to one
bench or sim working session. The runtime runs the contract in-process at start, so a fresh report is cheap.

Reports verify only inside the live process that holds the session key. A report stored in memory or on disk (for
example `tools/arch/body_contract_report.py` output, which is unbound) is informational evidence and is useless after a
restart.

**Threat model.** Copied, stale, replayed and superseded reports, and code or checker drift, inside one robot's runtime.
It does not cover a hostile process that already holds the live session object: such code could still run
`run_contract` against a crafted case. The code-as-policy fallback sandbox rejects attribute access, so fallback
programs cannot reach the session. The used-nonce memory is bounded (256), and with latest-only validity a nonce never
needs to be remembered for verification.

**Round 3 (review of 46c9184): freshness, feature start, trackers.**
- A bound run refuses, before any check commands it, any clone without a genuine `ContractSession` and declared
  backend kind (`UndeclaredInstance`).
- The live probe requires all of the following, or the probe fails and the report is refused:
  - a declared `sensor_clock` and `now()` in that clock;
  - non-empty facts;
  - a finite capture `stamp` in that clock whose age is at most 2 s in the sensor clock. Wall time is never compared.
    The stamp must also advance between two reads, so a frozen feed or paused sim fails.
- `physics` and `real` sessions must pass `current_session_id`. Construction raises without it, and `report_problem`
  refuses a removed tracker.
- `feature_problem(report, gate, robot, ...)` gates the **start** of takeover, fallback or restart reconciliation:
  1. It runs the pure `report_problem`.
  2. Through the robot's `ActuatorGate`, holding its command lock, it re-runs the non-moving live probe. It never runs
     while a command is in flight, and never for anything that is not the gate.
  3. If that refresh fails, the feature is refused and the report is revoked until the contract is run again.

  `report_problem` stays side-effect free and repeatable; per-command or arbitrary report reads never probe.
- `method_hash_of(adapter)` catches in-memory replacement of adapter methods, at class or instance level. Helper
  modules the adapter calls must be listed in `modules=` to be covered by `code_hash`.

**Round 4 (review of 5db6565 / e6dcb21): gate coordination and residuals.**
- **G1 (fixed).** An `ActuatorGate` attaches itself to the `ContractSession` of the adapter it commands.
  `run_contract(bind=live)` checks that gate's command lock non-blocking before starting: while a command is in flight
  it raises `LiveAdapterBusy` at once, issues no stop and revokes nothing. Its live probe then holds the lock
  (non-blocking): a command that started during the clone checks makes the probe fail with no stop issued, and the
  report records `live_probe.gate` (`locked`, `busy` or `none attached`). Lease-loss stopping (`gate._stop`) does not
  take the lock and is unchanged; exceptions release the lock and drop the run token.
- **G2 (fixed in the gate).** `ActuatorGate.dispatch_guard` and `execute(step, check=)` are evaluated inside the
  command lock, after the claim fence and before the intent is journaled or the body is commanded. A refusal or a
  raising check returns `not_executed`. Callers pass the same shared `report_problem` + `probe_problem`; there is no
  second policy.
- **G3 (closed in the runtime migration).** Steps of a task that was started by actuator takeover or restart
  reconciliation, and fallback dispatches, are re-checked per command by that guard. The 600 s feature-start window
  therefore also applies to them; a longer task refuses (fail-closed), no threshold changed.
- **Unresolved, documented (not solved).**
  - G4: `method_hash_of` misses changed `__defaults__`/`__kwdefaults__`, swapped closure state, replaced properties,
    callables that already shadowed a method at build time, and module-level helpers.
  - G5: freshness trusts the adapter's capture stamps; a cached snapshot re-stamped at read time passes. Adapters must
    stamp capture time.
  - G6: any object with a non-None `.b`/`.body` counts as a wrapper; a concrete adapter that names a handle `body`
    cannot hold a session (fail-closed). Check Isaac, G1 and Go2 adapters before adoption.
  - G8: `call_stop`/`_bounded` leave a daemon thread running after a timeout. A hung `safe_stop()` (from a probe or a
    lease-loss stop) can therefore complete LATER, after the lock is released, possibly during a subsequent command.
    That stop is not journaled and not attributed. It errs on the safe side but is unresolved; an adapter bridge
    should refuse stale stop calls.
  - In-process minting through the private `_begin_run`/`_attest` remains the documented exclusion.

**Readiness is not physical authorization.** A passing, session-bound report proves protocol conformance of this
adapter code on isolated clones, plus a non-moving live probe of this session, on a symbolic or physics backend. It may
let simulation takeover, fallback or reconciliation run when the runtime flags are set. It never authorizes hardware
motion. Physical motion needs a separate per-run, bench-present user authorization that no report can produce, and
`report_problem` refuses `real` unconditionally until that mechanism exists and is reviewed.
Tests: `tests/test_body_contract_session.py` (the reviewer's probes B1-B5 and N1-N4 are regression tests there).

**Migration of #58 and #53**, in their own rebases after this lands:
1. `require_backend` becomes a thin wrapper: `why = report_problem(contract_report(contract), body, robot, None, now,
   execution_mode=mode, privileged=contract.get("privileged") is True)`, raising `BackendNotReady(why)`. It keeps the
   `observe_full`/`safe_stop` callable checks and deletes the local schema, age and kind constants.
2. `execution_blocker` calls `report_problem(report, gate, robot, ...)`, which resolves to the session of the adapter
   the gate commands (`gate.body` / `gate.body.b`). A session owned by another wrapper or inner object refuses.
3. Adapters (Isaac xArm, symbolic bodies, test FakeBodies) build one `ContractSession` with a live session id.
4. At runtime start, `run_contract(isolated_case, bind=adapter)` runs in-process before any takeover, fallback or
   reconciliation flag. `case.setup()` builds isolated instances (own stage or world), never ones attached to the
   live robot or stage. The report stays in memory.
5. Fixtures move to bound v1.1 (the fallback fixture test that asserts schema `v1` changes).
6. Negative integration tests through the real call paths (`RobotRuntime.reverify` takeover, `run_fallback`, restart
   reconciliation, `FallbackAPI._execute`), each asserting **zero `body.execute` calls** and a journaled reason:
   - I1: unbound v1.1 report;
   - I2: v1 report;
   - I3: report bound to adapter A, installed on adapter B;
   - I4: persisted report after a restart;
   - I5: report bound to an inner adapter that is not the gate's;
   - I6: later failing run in the same session;
   - I7: live code differs from the tested clones;
   - I8: session `real` while the contract dict says `physics`, with fallback flags on;
   - I9: report tampered mid-run;
   - I10: duck-typed self-verifying adapter;
   - I11: session id changes after a reconnect.

   Positive controls: repeated steps under the same session report, and symbolic only in `privileged_evaluation`.
