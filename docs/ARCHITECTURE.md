# Cross-Bot architecture: one core, swappable environments and policies

User requirement (2026-11-11 23:24): the same system must run a coffee lab and an AI datacenter (Go2 surveys the racks
and reports a faulty server, G1 pulls it and carries it to the xArm bench, the xArm-7 swaps the failed memory module,
G1 reinstalls it). Only the environment and the VLA/skill policies may change. A new robot with a sufficient robot
resume must join without code changes.

Diagram: [`docs/diagrams/architecture_generalized.mmd`](diagrams/architecture_generalized.mmd).

## Invariant vs swappable

| Layer | Invariant code | What changes per environment / robot (data only) |
|---|---|---|
| Robot description | `crossbot/core/resume.py` (schema `crossbot.robot_resume/v1`), `crossbot/robots/manifests.py` (generated) | `configs/robots/resumes/<robot>.yaml` |
| Skills | `crossbot/skills/catalog.py`, `configs/skills/catalog.yaml` (typed skills, pre/effects in memory vocabulary) | nothing; new skill kinds are catalog entries |
| Policies | `crossbot/skills/registry.py` (`crossbot.policy_registry/v1`) | `configs/skills/registries/<pack>.yaml` (+ `common.yaml`): which policy implements which skill for which robot, with status |
| Environment | `crossbot/core/envpack.py` (`crossbot.env_pack/v1`) | `envs/<pack>/pack.yaml` (scene, maps, layout priors, scenario, observation ranges, rules, concepts, deployment, task library) |
| Handover | `crossbot/tasks/handover.py` envelope; EventLog state machine in memory | `handovers:` and `duties:` in the pack |
| Agents | `crossbot/runtime` one process per robot, `crossbot/agent` RobotAgent (LangGraph) and ActuatorGate, AgentCanvas body per robot | none |
| Memory | `crossbot/memory` (Neo4j graph + vectors + spatial; memory workstream) | layout priors (`source=layout`) loaded from the pack, kept apart from observations |
| Perception, navigation, body, episode contract, evaluation | owned by their workstreams; consumed through the interfaces above | sensor files per robot, Nav2 map per pack |

Lint test `tests/test_generalization.py::test_core_is_environment_agnostic` fails if `crossbot/core`, `crossbot/skills`
or `crossbot/tasks` mention an environment or robot (coffee, server, rack, DIMM, tray, Go2, G1, xArm, H1, UR5e, ...).

## Runtime architecture (user correction 2026-11-12, issue #47)

Each robot has its own agentic system. There is **no fleet planner, allocator or sequential executor**. The only shared
state is the memory canvas (object memory, event memory and map) and the durable handover event log
(`crossbot.memory.events.EventLog`, PR #50). A shared model server is infrastructure, not a shared decision maker.

Per robot (`python -m crossbot.runtime.robot`, one OS process each):

1. **Read events** after its robot-local cursor. Delivery is at least once; event ids are deduplicated locally.
2. **Choose work itself.** It considers only offered tasks it can do according to its resume and the environment's
   policy registry. The pack's `prefer` hint is applied by each robot locally: non-preferred robots wait `defer_s`.
3. **Claim and independently verify.** After an atomic claim it re-checks the kind's preconditions in fresh shared
   memory, including per-predicate freshness. Accept records the checked atoms, fact ids and ages.
   Stale evidence leads to release and, if declared, a request for fresh evidence (for example `locate_person`).
   Unsafe evidence leads to an explicit reject; a capability-addressed task stays open to other capable robots.
4. **Plan and act with its own agent.** The recipient uses its own LangGraph agent and planner. A pack recipe is
   only a default local plan. Each command passes the robot's single `ActuatorGate` (PR #51): OS lock, durable
   intent/outcome journal, claim fence and lease watchdog with stop acknowledgment.
5. **Verify in memory, then report.** Completion requires current memory evidence. The robot that produced a result
   decides whether to offer follow-on work (`emits`) after checking the declared atoms itself.
6. **Recover conservatively.** Local checkpoints, cursors and action journals never go to Neo4j. An action whose
   outcome is uncertain is reconciled against a fresh body observation. If that does not prove the outcome, the task
   fails explicitly; side-effecting skills are never repeated blindly.

`crossbot.runtime.harness` is a test and demo harness: it starts processes, posts one external request as a person or
operator would, and reads the log. Its report asserts that it made no transition other than that offer.

`crossbot.tasks.executor.TaskRunner` remains only as the old centralized baseline used by earlier tests. Earlier
symbolic `TaskRunner` runs prove resumes, registries and environment packs, **not** this decentralized runtime.

### Handover kinds

Env packs declare `handovers:` (`crossbot.handover/v1`): typed params, required skills, preconditions, freshness,
success atoms, lease, optional default recipe, `on_stale` requests and producer-side `emits`. Payloads contain
entity/region references, not copied state; the store validates them before offer.

Coffee kinds: `serve_coffee` (external request), `deliver_tray` (offered by the coffee cell after cup-on-tray evidence)
and `locate_person` (requested by a recipient that finds customer evidence stale). Go2's continuous survey is a
standing duty, not a dispatched task.

### Evidence (symbolic protocol, 2026-11-12)

* `tests/test_decentralized_runtime.py`: duplicate/reordered delivery, crash after command before outcome, crash after
  outcome before checkpoint, ambiguous outcome, stale actuator session, lease loss, takeover re-verification, unsafe
  reject, stale-location request, Go2 duty during another robot's failure, resume-based capability checks.
* Three separate robot processes, Neo4j namespace `test:arch_rt:*`, real AgentCanvas bodies: coffee request delivered,
  no harness transition other than the request offer (`runs/arch_rt/coffee_agentcanvas_v1`).
* Model-backed robot loop (Qwen on the Spark): Go2 accepted `locate_person`, planned and verified a survey
  (`runs/arch_rt/locate_llm_v1`).

These are protocol tests on `SymbolicWorld`, not physical serving success. Physical backends must still prove
fresh observation for reconciliation and stop/ack on lease loss before takeover is enabled on real actuators.

## World backends

`crossbot/core/world.py` `SymbolicWorld` is the symbolic-kinematic backend used for proofs: facts follow memory
semantics, positions follow holder/support chains, perception is range- and wall-limited, enclosed parts are invisible
until their unit is out, doors block region paths, and every action logs the policy key and status that would run.
It does **not** simulate contact, grasping, locomotion dynamics or perception noise. A physics backend implements the
same two calls (`observe(robot)`, `execute(robot, step)` with `step = {action, target, args}`) and is registered with
`crossbot.bodies.agentcanvas_body.register_backend(name, backend)`; the integration workstream is building
`pilot_physics` on that contract.

## Evidence (2026-11-12)

* Symbolic runs, same `TaskRunner`, only `--env-pack` changed: coffee `serve_coffee` and datacenter
  `replace_faulty_memory` achieved in memory and world (`tests/test_generalization.py`, `runs/arch/*.json`).
* Real LLM (Qwen3.5-35B-A3B on the Spark, `tools/arch/run_llm_demos.sh`, summary `docs/evidence/arch_llm_runs_20261112.json`):
  coffee achieved (12 steps, 24 LLM calls, 508 s), datacenter achieved (14 steps, 26 calls, 318 s), onboarding run
  (H1 + UR5e cell, no xArm) achieved with the UR5e cell doing the module swap. The LLM planner chose the right template
  each time; once it picked an installed DIMM of another server as the spare and grounding reverted it. The per-robot
  LLM agents were unreliable on single steps (6/12 and 5/14 steps fell back to the pinned planner: dropped the
  `object` argument of `place`, stopped after the prerequisites, returned an empty plan because the ledger looked
  done, two vLLM read timeouts). Every fallback is recorded in `deviations`.
* Physics (Isaac Sim 6.0.1, visible window, laptop RTX 5080): server rails and DIMM latches,
  `envs/datacenter/evidence/physics_check_laptop_20261112.json`.

## Not verified

All VLA skills are `untrained` or `planned`; no serving or repair step has run in physics with robots; the datacenter
layout is synthetic; G1 payload/height ranges are datasheet estimates. Details in `envs/datacenter/README.md`.
