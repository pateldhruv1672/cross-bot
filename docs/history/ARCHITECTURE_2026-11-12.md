> Historical record, moved from `docs/ARCHITECTURE.md` on 2026-12-03. Relative links in it point to their original locations.

# Cross-Bot architecture (current, 2026-11-12)

This document was rebuilt on 2026-11-12 from the code on `main` (`4bfbd9e`), the verified results of the 2026-11-12 workstreams, and Dhruv's latest decisions. Earlier diagrams (`architecture_full.mmd`, `architecture_generalized.mmd`, `implementation_status.mmd`) are kept for history and marked as superseded. The detailed contracts from the previous revision are kept below under "Detailed contracts and earlier evidence".

**Legend in every diagram:** solid = merged interface or current baseline (not necessarily physically validated); dashed green = implemented on an experimental branch, not integrated into `main`; dotted amber = target, approval gate or execution disabled.

**This is not a readiness certificate.** Merged code, an installed service, validated physics and authorized hardware are four separate states. Deployment actuation, takeover and code-as-policy execution are OFF; no full training or bulk upload is authorized.

## Design principles

1. No central fleet planner, allocator or sequencer. Each robot selects and verifies its own work.
2. Three robot runtimes: the bimanual xArm cell is currently one runtime, not two independently demonstrated arm agents.
3. Shared world/task memory does not replace robot-local command journals and recovery state.
4. The learned policy is a skill implementation under the safety boundary, never a replacement for the agent or actuator gate.
5. Per-skill data gates are independent of unrelated robots. Full workflow composition is a separate held-out evaluation.
6. Sim ground truth is labeled expert/scoring input only, never a deployment observation.

## Distributed system

Independent decision loops; shared memory and durable offers, not a fleet executive.

Source: [`docs/diagrams/architecture_current_system.mmd`](diagrams/architecture_current_system.mmd)

```mermaid
flowchart TB
 REQ["Operator goal / standing duty"] --> EVENTS
 subgraph SHARED["Shared world state, NOT a central planner"]
  CANVAS[("Shared memory canvas / Neo4j<br/>objects · places · interactions · time · provenance")]
  EVENTS[("Durable EventLog<br/>offer · claim · lease · accept · progress · result")]
 end
 subgraph PEERS["Three independent robot runtimes"]
  X["xArm bimanual cell<br/>own LangGraph agent + AgentCanvas body<br/>two arms, one cell runtime today"]
  G["G1<br/>own LangGraph agent + AgentCanvas body<br/>tray handling / delivery"]
  D["Go2<br/>own LangGraph agent + AgentCanvas body<br/>survey / navigation / localization"]
 end
 CANVAS <--> X & G & D
 EVENTS <--> X & G & D
 CFG["Environment pack + resumes + skill-policy registry<br/>capabilities · task preconditions · evidence freshness"] --> PEERS
 EXP["Experimental runtime extensions [branches]<br/>progress/detector replanning · evidence selection<br/>ledger continuation · capability labels · peer discussion"]:::branch -. augment each runtime .-> PEERS
 LOCAL["Each robot owns: retry state · cursor · active-step checkpoint<br/>actuator ownership · command journal · stop/reconcile state"] --> PEERS
 MODEL["Shared Qwen / VLM inference service<br/>serves independent requests, does not allocate work"] -.-> PEERS
 GATES["One safety boundary PER ROBOT<br/>retry/support guards + ActuatorGate + session-bound contract"]
 PEERS --> GATES
 SKILLS["Robot-specific skill implementations<br/>xArm cuRobo/expert and future VLA · G1 control · Go2 Nav2"]
 GATES --> SKILLS
 SKILLS --> BACK["AgentCanvas backend / existing HAL<br/>symbolic tests · Isaac simulation · separately gated real adapters"]
 BACK --> SENSOR["Sensors → per-robot perception / tracking → local memory"]
 SENSOR --> CANVAS
 FALL["Per-robot code-as-policy subagent<br/>code MERGED, execution OFF<br/>RGB-D grounded planning, bounded API, same gate"]:::held -. allowed fallback interface .-> GATES
classDef main fill:#f4f4f5,stroke:#71717a,color:#18181b
classDef branch fill:#eef7f1,stroke:#13795b,color:#14532d,stroke-dasharray:5 3
classDef held fill:#fff7ed,stroke:#a16207,color:#713f12,stroke-dasharray:2 3
```

## Inside each robot

The same control pattern is instantiated independently for xArm cell, G1 and Go2.

Source: [`docs/diagrams/architecture_current_robot_loop.mmd`](diagrams/architecture_current_robot_loop.mmd)

```mermaid
flowchart LR
 TICK["Runtime tick / recover local state"] --> TAKE["Choose capable offer or own duty<br/>atomic claim, lease, fresh preconditions"]
 TAKE --> OBS["Observe"] --> RET["Retrieve facts + evidence frames<br/>robot capabilities / history / ledger"] --> PLAN["Own planner / LLM"]
 PLAN --> RG["Retry suppression + support-surface guard"]
 RG --> AG["ActuatorGate<br/>single owner, fencing, journal"]
 AG --> BODY["Own AgentCanvas body / bound skill"]
 BODY --> ANALYZE["Analyze outcome + measured effects"]
 ANALYZE --> REM["Remember locally → shared canvas"]
 REM --> VERIFY["Runtime verifies fresh success atoms"]
 VERIFY -->|success| NEXT["Complete own claim<br/>producer emits follow-on offer"]
 VERIFY -->|progress| OBS
 VERIFY -->|ambiguous / stale| BLOCK["Stop / reconcile / block / escalate<br/>no blind repeat of physical effects"]
 PLAN -. experimental modes .-> REPLAN["S10: every-step / progress / completion detector<br/>S11: facts / reference / none [branch]"]:::branch
 RET -. experimental context .-> CONTEXT["S1/S2: source/keyframe/evidence choices<br/>S9: capability filter + can/should labels [branch]"]:::branch
 BLOCK -. only if readiness + authorization .-> FB["Local code-policy fallback [OFF]<br/>cannot claim, complete or release tasks"]:::held
 FB -. same gate .-> AG
 CP[("Robot-local disk<br/>cursor · active task / step · retry / journal")]
 TICK <--> CP
 AG <--> CP
 DUR["Issue #11: fuller durable agent checkpoint wiring<br/>work in progress; not assumed merged"]:::branch -.-> CP
classDef main fill:#f4f4f5,stroke:#71717a,color:#18181b
classDef branch fill:#eef7f1,stroke:#13795b,color:#14532d,stroke-dasharray:5 3
classDef held fill:#fff7ed,stroke:#a16207,color:#713f12,stroke-dasharray:2 3
```

## Evidence and coordination

Observation provenance and fresh re-verification are separate from task-delivery mechanics.

Source: [`docs/diagrams/architecture_current_memory_handover.mmd`](diagrams/architecture_current_memory_handover.mmd)

```mermaid
flowchart TB
 RGBD["Per-robot RGB-D / lidar / state<br/>timestamps + calibrated frame transforms"] --> PER["SAM3 / semantic perception<br/>depth grounding + uncertainty / visibility"]
 PER --> TRACK["Association / persistent identity<br/>pose fusion, relocation checks, dynamic people"]
 TRACK --> LOCAL["Robot-local MemoryGraph<br/>objects + facts + interaction events + evidence"]
 LOCAL --> PROMOTE["SharedCanvas promotion / merge<br/>entity identity, ownership, temporal validity"]
 PROMOTE --> NEO[("Neo4j graph / vectors / spatial context<br/>observer · source · evidence · validity interval")]
 NEO --> READ["Filtered retrieval + GraphRAG / evidence selection"]
 READ --> AGENT["Each robot plans from its own view"]
 EXT["S1/S2 source retention + routines<br/>S6 tracking / containment evaluation<br/>S9 capability-conditioned context [branches]"]:::branch -. extend .-> READ
 NEO --> FRESH["Recipient checks current preconditions<br/>capability + safety + evidence age"]
 LOG[("Durable handover EventLog")]
 FRESH <--> LOG
 AGENT --> PRODUCER["Producer verifies its own task effects<br/>offers next work with entity references"]
 PRODUCER --> LOG
 LOG --> CONSUMER["Other capable robot independently claims<br/>and re-verifies; no fleet allocator"]
 EXP["S7 ledger continuation<br/>S8 claim / fixed / discussion / negotiation [branches]<br/>claim remains main default"]:::branch -. cooperative protocol variants .-> LOG
 WARN["Trust boundary: layout / simulator truth ≠ deployment observations<br/>Read-side filters merged; write defaults / full wiring not assumed fixed"]:::held -. constrains .-> NEO
classDef main fill:#f4f4f5,stroke:#71717a,color:#18181b
classDef branch fill:#eef7f1,stroke:#13795b,color:#14532d,stroke-dasharray:5 3
classDef held fill:#fff7ed,stroke:#a16207,color:#713f12,stroke-dasharray:2 3
```

## Skill-first data-to-policy path

The open-cup workflow and per-skill QA gates supersede the old lid-dependent collection diagram.

Source: [`docs/diagrams/architecture_current_skills_learning.mmd`](diagrams/architecture_current_skills_learning.mmd)

```mermaid
flowchart LR
 EXPERT["Scripted / cuRobo experts in Isaac<br/>press · pick cup · place under outlet<br/>remove cup · other arm places OPEN cup on tray"] --> REC["Versioned episode recorder<br/>RGB-D · state · actions · acting arm<br/>task phase · asset / camera / setup provenance"]
 REC --> GATE["Per-SKILL acceptance gates<br/>safe demonstrator → inspected pilot<br/>sensor / action / contact / split / licence QA"]
 GATE --> STORE["Raw storage + safe staging<br/>Spark storage chosen, throughput check pending<br/>#72 merged CODE ONLY, deployment held"]
 STORE --> EXPORT["LeRobot export + loader QA<br/>RGB baseline + B1 depth3 primary<br/>B2 pointmap ablation"]
 EXPORT --> REPR["S3–S5 representations implemented [branch]<br/>TCP-frame pointmap · gripper-frame action/state<br/>Cloak-renderer masks; loader checks pass"]:::branch
 REPR --> SMOKE["Short SmolVLA pipeline checks<br/>not a trained serving controller"]:::branch
 SMOKE --> TRAIN["TARGET: one language-conditioned multitask xArm policy<br/>pi0.5 target / Cloak transfer study<br/>full training NOT authorized"]:::held
 TRAIN --> TEST["Held-out closed-loop skill tests<br/>then separate full-workflow composition test"]:::held
 TEST --> REG["Versioned policy registry → guarded runtime skill"]:::held
 TRUTH["Simulator ground truth"] -. privileged expert generation / scoring ONLY .-> EXPERT
 TRUTH -. evaluation labels ONLY .-> TEST
 HOLD["Lid PARKED<br/>no bulk collection / upload / full training<br/>one verified RGB upload conditionally approved"]:::held -. scope .-> GATE
classDef main fill:#f4f4f5,stroke:#71717a,color:#18181b
classDef branch fill:#eef7f1,stroke:#13795b,color:#14532d,stroke-dasharray:5 3
classDef held fill:#fff7ed,stroke:#a16207,color:#713f12,stroke-dasharray:2 3
```

## Compute and transport

A shared model server or planner is infrastructure, not a central robot decision maker.

Source: [`docs/diagrams/architecture_current_machines.mmd`](diagrams/architecture_current_machines.mmd)

```mermaid
flowchart LR
 subgraph LAP["RTX 5080 laptop · Windows · 16 GB VRAM"]
  ISAAC["Isaac scenes + sensor rendering<br/>local trajectory execution / recording"]
  ROS["ROS2 images / scan / odom / TF / clock<br/>local LaserScan reduces network volume"]
 end
 subgraph SPARK["DGX Spark · GB10 · shared RAM/VRAM budget"]
  QW["Qwen / vLLM"]
  SAM["SAM3 service"]
  CU["cuRobo planning service"]
  DB[("Neo4j memory + EventLog")]
  DATA["Dataset store / conversion / short model checks<br/>Isaac jobs only when exclusively scheduled"]
 end
 ISAAC <-->|request / reply, NOT ROS| CU
 ISAAC --> ROS
 ROS <-->|Tailscale / ROS2 transport| SAM
 ROS --> DB
 QW --> DEC["Logical per-robot planners<br/>placement is infrastructure, not centralized decisions"]
 SAM --> DEC
 DB <--> DEC
 ISAAC -. recordings / checksummed transfer .-> DATA
 NET["Current path: relayed Tailscale<br/>peer relay PLAN ONLY, no config"]:::held -.-> ROS
 REAL["Real robot adapters / calibrated sensor transforms<br/>bench validation + explicit per-run approval required"]:::held
 DEC -. future guarded integration .-> REAL
classDef main fill:#f4f4f5,stroke:#71717a,color:#18181b
classDef branch fill:#eef7f1,stroke:#13795b,color:#14532d,stroke-dasharray:5 3
classDef held fill:#fff7ed,stroke:#a16207,color:#713f12,stroke-dasharray:2 3
```

## Implementation status by subsystem (2026-11-12)

| Subsystem | State | What exists / what is missing | Source |
|---|---|---|---|
| Robot-local runtime + LangGraph + AgentCanvas | Merged | Own task selection, claim/reverification, retry/support guard and producer-owned handover. Symbolic protocol evidence is not physical serving success. | crossbot/runtime/robot.py · crossbot/agent/graph.py |
| Actuation safety + session-bound reports | Merged / OFF | Single owner, durable intent/outcome, lease fencing, explicit stop acknowledgement and bound reports. Enablement issues remain; no hardware/takeover/fallback authorization. | PRs #51 #57 #59 #62 #58 |
| Local code-as-policy fallback | Merged / OFF | Per-robot subagent, RGB-D-grounded planning and bounded API through the same gate; no task ownership transitions or blind replay. | PR #53 · crossbot/fallback/ |
| Filtered temporal / spatial shared memory | Merged + integration gaps | Read-side robot/type/region/time/source filtering exists. Privileged write-default and deployment-consumer wiring must not be presented as completely fixed. | PR #61 · integration/memory-deploy-filter |
| S1/S2 memory and S6 tracking strategies | Experimental branches | Source/keyframe/analyzer/routine and tracking/containment comparisons. Synthetic/recorded evidence, including negative containment and association results; not all adopted in main. | strategy-mem 6aced9a · strategy-track 0af99bd |
| S7–S11 continuation / allocation / planning context | Experimental branches | Ledger continuation, peer deliberation, capability views, replanning modes and facts/reference comparisons. Defaults and merged runtime are distinguished from experimental variants. | strategy-share e1f4087 · alloc 662e9b9 · plan results/suite pending final verification |
| S12/S13 executive / attribution | Experimental branches | Program-level code-agent reuse and failure attribution. The attribution gate failed (0.786 vs0.90); authored recipes outperformed code agents on new tasks. | strategy-exec 21b5716 |
| Dataset export + staging | Merged / deployment held | LeRobot tooling #64 and staging hardening #72 merged. Export L1–L7 and dataset QA/source licences remain open; stage.py merge stays held. | #64 6bc71cc · #72 4bfbd9e |
| S3–S5 policy input representations | Branch / pipeline verified | All5export/loader conditions pass on train recordings; no E1/E2 policy success. Short smoke is being attempted separately, not full training. | strategy-policy stage0 4e29f65 |
| Physics skills and geometry | Partial / gated | Open-cup reliability failed held-out; lid parked. Flat tray built geometry-only, support mount alignment pending, spacing prepared offline. G1 placement/perception readiness remain below their gates. | #65 #45 #63 · flat_v1 3f19ee5 · spacing ca56550 |
| Transport and recorder performance | Partial / measured limits | Collector A reset invariance failed; no measured throughput speedup. Peer-relay planning complete, configuration and benefit untested. | collector 95f480e · issue #69 |
| Real integrated robot deployment | Blocked / not demonstrated | No trained serving policy or end-to-end physical fleet success. Real probes/calibration, adapter readiness and explicit motion approvals remain necessary. | #25 #26 #66 |

Experimental branches (`integration/strategy-*`) and their pre-registered results are tracked on the `docs/paper-strategies-status` branch (`docs/diagrams/paper_strategies_status.md`); negative and failed-gate results are kept there.

## What changed since the previous architecture document

- Each robot runs its own runtime and LangGraph agent; the centralized `TaskRunner` is only a historical baseline (#47, #58).
- Robot-local actuation safety: ActuatorGate single owner, durable intent/outcome journal, lease fencing, explicit stop acknowledgement and session-bound body-contract reports (#51, #57, #59, #62). Execution remains OFF.
- Per-robot code-as-policy fallback merged behind the same gate; it cannot claim, complete or release tasks, and its execution is OFF (#53).
- Shared memory gained read-side filtering by robot, type, region, time and provenance (#61); write-side defaults and full deployment wiring are still open.
- Data path is skill-first: per-skill gates, LeRobot export and loader QA (#64), hardened staging (#72, deployment held). Lid workflow parked; open-cup workflow is current. B1 depth3 is the primary RGB-D format, B2 pointmap an ablation.
- The laptop calls cuRobo on the Spark by request/reply, not ROS. Laptop-to-Spark traffic uses a relayed Tailscale path; a peer relay is a plan only.
- Paper strategies S1–S13 are implemented on separate branches with symbolic, synthetic or recorded-simulation evidence; they are not merged defaults.

---

## Detailed contracts and earlier evidence (previous revision, retained)

The sections below are the previous revision of this document. The runtime, handover, readiness and fallback contracts still describe merged code; evidence sections describe the state at the time they were written.


User requirement (2026-11-11 23:24): the same system must run a coffee lab and an AI datacenter (Go2 surveys the racks
and reports a faulty server, G1 pulls it and carries it to the xArm bench, the xArm-7 swaps the failed memory module,
G1 reinstalls it). Only the environment and the VLA/skill policies may change. A new robot with a sufficient robot
resume must join without code changes.

Diagram: [`docs/diagrams/architecture_generalized.mmd`](diagrams/architecture_generalized.mmd).

### Invariant vs swappable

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

### Runtime architecture (user correction 2026-11-12, issue #47)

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

#### Handover kinds

Env packs declare `handovers:` (`crossbot.handover/v1`): typed params, required skills, preconditions, freshness,
success atoms, lease, optional default recipe, `on_stale` requests and producer-side `emits`. Payloads contain
entity/region references, not copied state; the store validates them before offer.

Coffee kinds: `serve_coffee` (external request), `deliver_tray` (offered by the coffee cell after cup-on-tray evidence)
and `locate_person` (requested by a recipient that finds customer evidence stale). Go2's continuous survey is a
standing duty, not a dispatched task.

#### Evidence (symbolic protocol, 2026-11-12)

* `tests/test_decentralized_runtime.py`: duplicate/reordered delivery, crash after command before outcome, crash after
  outcome before checkpoint, ambiguous outcome, stale actuator session, lease loss, takeover re-verification, unsafe
  reject, stale-location request, Go2 duty during another robot's failure, resume-based capability checks.
* Three separate robot processes, Neo4j namespace `test:arch_rt:*`, real AgentCanvas bodies: coffee request delivered,
  no harness transition other than the request offer (`runs/arch_rt/coffee_agentcanvas_v1`).
* Model-backed robot loop (Qwen on the Spark): Go2 accepted `locate_person`, planned and verified a survey
  (`runs/arch_rt/locate_llm_v1`).

These are protocol tests on `SymbolicWorld`, not physical serving success. Physical backends must still prove
fresh observation for reconciliation and stop/ack on lease loss before takeover is enabled on real actuators.

### World backends

`crossbot/core/world.py` `SymbolicWorld` is the symbolic-kinematic backend used for proofs: facts follow memory
semantics, positions follow holder/support chains, perception is range- and wall-limited, enclosed parts are invisible
until their unit is out, doors block region paths, and every action logs the policy key and status that would run.
It does **not** simulate contact, grasping, locomotion dynamics or perception noise. A physics backend implements the
same two calls (`observe(robot)`, `execute(robot, step)` with `step = {action, target, args}`) and is registered with
`crossbot.bodies.agentcanvas_body.register_backend(name, backend)`; the integration workstream is building
`pilot_physics` on that contract.

### Evidence (2026-11-12)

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

### Not verified

All VLA skills are `untrained` or `planned`; no serving or repair step has run in physics with robots; the datacenter
layout is synthetic; G1 payload/height ranges are datasheet estimates. Details in `envs/datacenter/README.md`.


### Guarded decentralized runtime: issue #47 verification (2026-11-12)

![Actual symbolic protocol report: three robot-local processes, producer-owned handover](assets/arch_rt/coffee_guarded_v3/protocol-report.png)

**Run `coffee_guarded_v3`, base commit `92d8c97` plus the guarded working tree.** The screenshot is a browser rendering
of the actual [report.json](assets/arch_rt/coffee_guarded_v3/report.json), not an Isaac viewport. Source fingerprint and
limits are in [provenance.json](assets/arch_rt/coffee_guarded_v3/provenance.json). Three independent robot processes used
AgentCanvas bodies with pinned local recipes; the only operator/harness transition was its initial offer. The xArm
completed its seven recipe steps and offered `deliver_tray`; G1 independently accepted it and published `delivered`.
Go2 completed a standing survey. Body-call counts were xArm 7, G1 4, Go2 1; total harness wall time 6.4 s.

**This is privileged symbolic protocol evidence only.** It does not establish contact/grasping, perception-driven
manipulation, physical navigation, continuous multi-lap exploration, hardware safe-stop behavior or physical task
success. The serving cell's arm-A/arm-B subagents are not yet split. Datacenter/onboarding results elsewhere in this
document are centralized baseline results, not a demonstration of this runtime on those packs.

#### Same system, explicit backend trust boundary

The existing `crossbot/hal` owns sensor/state/actuation/episode primitives and `crossbot/sim2real` owns replay,
calibration and shadow/execution tools. Skill bodies sit above them; this runtime introduces no replacement HAL.
Deployment mode rejects bodies declaring simulator privilege. Symbolic WorldClient is explicitly privileged and the
harness opts into `privileged_evaluation`; its reports label oracle state `privileged_evaluation_ground_truth`.
Runtime handover validation uses memory entity/region IDs and store-vouched source-task references, not authored
layout object poses. Authored layouts, map occupancy, true odometry and oracle effects must remain evaluation inputs
only. Adapter calibration and controller/checkpoint changes must be explicit; stock Go2 hardware control is not
claimed equivalent to the simulation surrogate. Current CLI runs the symbolic service only; a deployment HAL-backed
skill adapter is still integration work, not a working hardware entry point.

`tests/test_decentralized_runtime.py` also replays a recorded **synthetic body transcript** with no world access.
This is not recorded real-sensor replay and cannot substitute for it.

#### Backend readiness is necessary, not a safety certificate

`crossbot/runtime/readiness.py` refuses fallback/takeover/restart reconciliation without all five capabilities of
`crossbot.body_contract/v1`, imported from `crossbot.agent.body_contract.CAPABILITIES` (PR #57; the runtime defines no
names of its own): `single_actuator_owner`, `session_fencing`, `safe_stop_ack`, `observe_full`,
`ambiguous_outcome_reconciliation`, plus callable `safe_stop()` and `observe_full()`. A backend `contract` that is a
`run_contract()` report (schema `crossbot.body_contract/v1`) counts a capability only if its result **passed**
(`missing_capabilities`); any other schema fails closed. Adapter owners may declare a capability only after concrete stale-command, lease-loss stop/ack,
crash-after-actuation and restart tests pass. Advertised flags alone are **not** integration evidence or permission.
The existing pilot currently has only a 0.5 s cmd_vel silence timeout. Its capabilities stay empty; takeover and
code-as-policy execution remain disabled. Simulator `/odom` or world-to-map transforms keep it `privileged: true`.
Only read-only probe, calibration/real-sensor replay and shadow validation may precede separately approved guarded
hardware motion. No hardware execution was authorized or performed here.

#### Per-robot fallback contract

`RobotRuntime(..., fallback=...)` invokes `fallback.run(ctx, skill, params, reason)` locally. `ctx.body.execute(step)`
is the existing ActuatorGate, with `step={action: catalog_skill, target, args}`. The result has `success`,
`failure_reason`, `facts`, `entities`, `evidence`, `cmd_id` and optional `not_executed`, `ambiguous`, `stale` flags.
The context offers `body.observe()` and `observe_full()`. The fallback returns
`{status: succeeded|failed|ambiguous|declined, reason, evidence, program_id, commands}`; it cannot transition tasks or
bypass the gate. Started/finished/blocked events record the trigger. The runtime obtains fresh observation and
re-verifies effects rather than trusting fallback status. Ambiguous/stale primary results or unresolved actuator
intent refuse fallback and automatic replay. Already-observed success is never repeated merely for low confidence.

Triggers: verification failure, escalation, no progress, low confidence and elapsed step budget. The elapsed-time
trigger is checked **after** a primary call returns; it is not an interrupting deadline or proof that a hung backend
can be stopped. Backend deadlines and acknowledged quiescence still require adapter integration tests.
`code_policy` registry entries are `planned` only and are not primary bindings or defaults.


#### Live model reliability remains OPEN

Fresh guarded `locate_llm_guarded_v2` failed verification (`unknown entities ['seating_area']`), with no `person_located`
notice. The original raw model response was not captured; its exact emitted action cannot be reconstructed from the
journal. A recorded [diagnostic repro](assets/arch_rt/coffee_guarded_v3/model-repro.json) preserves the prompt, raw model
text, parsed response, memory IDs and body calls, but happened to succeed and is not proof the baseline error vanished.
`seating_area` is a pack region and a perceived `place` memory entity. Deterministic regressions exposed two real
mismatches: navigation validation/approach poses rejected regions that are advertised as places, and the goal rendered
`None` as a quoted string rather than JSON null. These contracts are now fixed and regression-tested.

A pre-declared batch of **three**, not retry-until-success, fresh model-backed process trials after those fixes yielded
**1/3 completed** (trial 2, 21.8 s); trials 1 and 3 failed verification with truncated/invalid JSON and/or missing effects.
[Exact trial evidence](assets/arch_rt/coffee_guarded_v3/model-trials.json). Thus live model-backed planning is still an
open defect and must not be described as reliably fixed. No pinned-planner replay was used to hide these failures.


#### Final branch verification

Tested source head `5b034a9` (including merged main `d7b3363`, PR #56): **314 passed, 3 skipped in 57.60 s**.
[Exact suite output](assets/arch_rt/coffee_guarded_v3/full-suite.txt). Private disposable Neo4j
`crossbot-neo4j-test-arch:7689`, container cap 4 GiB, pytest scope cap 6 GiB. Skips are the opt-in live Cosmos endpoint,
missing `unitree_hg.msg`, and missing `kiss_icp`; no database tests were skipped. Earlier failures from the shared
`:7688` disposable container disappearing mid-suite are retained as an infrastructure incident, not a passing result.
The final pinned three-process run `coffee_final_v4` also completed with no harness transition beyond the offer:
[final-head raw report](assets/arch_rt/coffee_guarded_v3/final-head-report.json). This remains privileged symbolic
protocol evidence only. Live model reliability and physical adapter integration are still open, as documented above.


#### Review fixes (2026-11-12, head `3f08aa9`)

* **Fallback verification uses fresh evidence only.** After a fallback returns, effects are checked against a new full body
  observation in an empty graph (same strategy as crash reconciliation), and at least one positive fact is required.
  A stale matching fact already in shared memory can no longer count (`test_stale_effect_in_memory_cannot_verify_fallback`).
* **Claim loss during a fallback.** If the lease or claim was lost while the fallback ran, the robot calls stop, records
  the acknowledgment and the step as ambiguous in its local state, and makes no progress/fail/complete transition
  (`test_lease_loss_during_fallback_stops_and_makes_no_transition`).
* **Optional adapter context.** `now`, `perceive`, `map_frame`, `concepts`, `backend_mode` come only from the concrete
  adapter and are `None` when absent; `fallback_execution` is `True` only when the adapter contract says so.
  `ctx.clock` is the runtime clock and is not assumed to equal a camera or simulation clock.
* **Open, deployment item (not fixed here):** fact freshness compares the local clock with fact stamps written by other
  machines. Leases already use database time. Before deployment, add clock-skew and future-timestamp tests and fail
  closed outside a documented skew bound. No event-free lease renew API is added in this PR.

Full suite on `3f08aa9`, isolated `crossbot-neo4j-test-arch:7689`: **319 passed, 3 skipped**.


#### Symbolic region navigation (coordinator-accepted scope, 2026-11-12)

`SymbolicWorld.approach_pose` and `navigate_to` accept an authored layout **region** id. This is privileged simulator
data, used only by the symbolic protocol backend. Entity ids take precedence over a region of the same name; a region
without waypoints uses its rectangle centre, which is **not** checked against furniture (symbolic-only limitation).
In deployment, region goals must come from memory / SLAM-map places, never from authored regions, and the deployment
navigation path must not call `SymbolicWorld.approach_pose`. Tests: `test_region_navigation_matches_world_execution_contract`,
`test_symbolic_entity_navigation_preserved_and_unknown_region_rejected`,
`test_entity_takes_precedence_over_same_named_region_and_region_without_waypoints_uses_rect_centre`.


#### Safety and fallback review fixes (2026-11-12, round 2)

* **Actuation notes.** Before every command the runtime publishes progress with note `actuation:<cmd_id> <action> <target>`,
  so a later claimant's `prior_actuation`/`takeover_check` sees what may have moved (`test_actuation_note_lets_a_later_claimant_see_prior_actuation`).
* **Stop inside the lease.** Fence margin 3 s, ActuatorGate stop-ack timeout 1 s, so the stop is acknowledged before the lease can expire.
* **Measured after the action.** Post-fallback verification requires an observation `stamp` in the adapter's sensor clock
  (`body.now()`) that is not earlier than the fallback end. A missing clock or older stamp is ambiguous
  (`test_cached_observation_from_before_fallback_does_not_verify`). Protocol tests use the symbolic world clock, labelled
  `privileged_evaluation` only.
* **Negations need observed absence.** A negated effect counts only if the fresh observation saw its subject (for example the
  object seen elsewhere); otherwise it is unverified (`test_negated_effect_needs_the_subject_to_be_observed`).
* **Unacknowledged stop.** Records `stop_acked=false`, publishes `operator_alert`, and the robot refuses new claims and duties
  until an operator calls `resolve_block` (`test_unacknowledged_stop_after_claim_loss_blocks_new_work_and_alerts`).
* **Observation failure after fallback** is ambiguous: stop, local ambiguous record, no transition
  (`test_post_fallback_observation_error_is_ambiguous_without_transition`).
* **Restart without backend readiness** blocks the robot with an alert instead of exiting
  (`test_restart_without_backend_readiness_blocks_instead_of_exiting`).
* Readiness now also requires `ambiguous_outcome_reconciliation`, matching the five names of `crossbot.body_contract/v1` (PR #57).

Known, not fixed here: prior actuation is rejected even when the effect is already done, so such a task can be
claimed and rejected repeatedly until an operator reconciles it; `RetryGuard` does not wrap fallback commands.
(Restart reconciliation now records the runtime's verdict with `ActuatorGate.mark_reconciled`; see round 4.)


#### Integration review fixes (2026-11-12, round 3)

* **Observation provenance (B4).** `GuardedBody.ingest` writes backend observations with the backend's own source,
  observer, measurement stamp and provenance. A privileged backend's facts are always stored as `source=privileged_sim`,
  never relabelled as perception; it may use the runtime receipt clock only if its contract declares
  `stamp_policy: receipt_clock` (labelled in the fact evidence). A non-privileged backend fact with no source, stamp or
  provenance is refused and counted locally. Adapters map their sensor clock to unix time before reporting a stamp.
  Tests: `test_privileged_observation_keeps_privileged_provenance`, `test_unprivileged_observation_without_stamp_or_provenance_is_refused`.
* **Stop acknowledgment (B3).** Superseded by round 4: after the rebase on #59 every runtime stop path uses the canonical
  `crossbot.agent.actuation` rule only.
* **Wake hook (N3).** `RobotRuntime.wake()` interrupts the idle wait; a notifier can call it. The event log stays the
  source of truth.


#### Rebase on main `76ca8b2` (#57 body contract, #59 explicit stop ack), round 4 (2026-11-12)

Rebased (linear, no merge commits) onto main `76ca8b2`; the runtime diff against main is unchanged apart from the items below.

* **One stop rule.** Every runtime stop path reads the backend's answer through `crossbot.agent.actuation`
  (`call_stop` -> `stop_status`): only `True` or a mapping with `acknowledged is True` counts, and an acknowledged reply
  that reports `quiescent` other than `True` or a residual `speed` above 0.01 is refused; exceptions and timeouts are not
  acknowledgements. `GuardedBody.safe_stop()` returns the backend's raw reply so the `ActuatorGate` watchdog's own
  `call_stop` sees quiescence; `GuardedBody.stop()` / `stop_status()` stop with a bounded 1 s wait and record the canonical
  reading. The lease-lost branch before a command and `stop_after_claim_loss` use it; the duplicate
  `bool(result.get("acknowledged"))` rule is gone. A hanging stop no longer blocks the robot loop: it is unacknowledged,
  the step is ambiguous locally and the robot blocks with an operator alert. An unacknowledged gate or body stop during a
  primary step also blocks the robot. Tests: `test_guarded_body_stop_uses_the_canonical_rule` (10 cases),
  `test_guarded_body_stop_is_bounded_and_failures_are_not_acknowledged`, `test_gate_stop_through_guarded_body_sees_backend_quiescence`,
  `test_lease_lost_before_command_records_canonical_stop_and_sends_nothing`, `test_hanging_stop_after_claim_loss_is_bounded_unacked_and_blocks`,
  `test_non_canonical_stop_answer_after_claim_loss_blocks`.
* **Command identity.** The gate's `step["_cmd"]` (`cmd_id`, `robot`, `task_id`, `token`, `token_version`, #59) passes through
  `GuardedBody` unchanged to the backend; the `actuation:` progress note and the local action record use the gate journal's
  `cmd_id` (`test_command_identity_reaches_backend_and_matches_the_actuation_note`). The recorded-body replay compares
  commands without their per-run `_cmd` and requires it to be present.
* **Restart reconciliation.** After a step-level `done` from a fresh observation, the runtime records it with
  `ActuatorGate.mark_reconciled(cmd_id, "done", evidence)` for that step's journaled commands, instead of re-verifying each
  command with the gate's verifier (asserted in `test_crash_after_actuation_before_outcome_is_reconciled_not_repeated`).
* **N1, evidence measured after the action.** With `measured_after` (adapter sensor clock read at the action end), every fact
  used as evidence must carry a stamp **strictly** after it: the fact's own stamp, else the observation stamp. Older, equal or
  unstamped facts are dropped and reported as ambiguous (`test_n1_evidence_fact_with_its_own_older_stamp_does_not_verify`,
  `test_n1_fact_stamped_at_or_without_stamp_relative_to_action_end_does_not_verify`). The symbolic test fixture advances
  its labelled world clock by one 1 ms sensor period per full observation so a post-action reading is strictly later.
* **N2, negations need a measured subject.** A negated effect holds only if this observation measured its subject: in a usable
  (fresh) fact, or as an entity with its own fresh stamp or `measured: true`. An entity merely listed (a scene catalogue) or
  seen only in a stale fact does not count (`test_n2_negation_subject_merely_listed_as_entity_is_not_seen`). Per-entity
  `stamp`/`measured` fields are no longer passed to `MemoryGraph.add_entity` (they made `ingest` raise).
* **Readiness names** come from `body_contract.CAPABILITIES`; v1 reports are checked with `missing_capabilities`
  (`tests/test_runtime_readiness.py`).

Full suite on code head `7a2ad9a` (rebased on `76ca8b2`), private disposable `crossbot-neo4j-test-runtime` on
127.0.0.1:7689, 6 GiB pytest scope cap: **420 passed, 3 skipped** for `tests envs/coffee_lab/tests` (`tests/`: 394 passed,
3 skipped; `envs/coffee_lab/tests`: 26 passed). Skips: opt-in live Cosmos endpoint, missing `unitree_hg.msg`, missing
`kiss_icp`. Raw output: [full-suite.txt](assets/arch_rt/rebase_r4/full-suite.txt). The new stop/N1/N2/identity/reconcile
tests were also run against the rebased pre-fix code (`2694668`) in a throwaway worktree: 22 of them failed there, as expected.

Still open after round 4: live Qwen `locate_person` 1/3; all multi-robot process runs are privileged symbolic protocol
runs; `resolve_block` is operator-only by convention (no authentication/authorization of the operator yet; a pre-hardware
item); clock-skew bound; prior-actuation churn; `RetryGuard` around fallback commands. No current adapter publishes a
passing body_contract/v1 report, so takeover and fallback stay disabled. No hardware motion.


#### Round 5 (review of `13f1451`, 2026-11-12): bounded restart evidence, report-bound readiness

* **Restart reconciliation needs evidence measured after the dispatch (blocker 1).** `GuardedBody` stores the adapter
  sensor-clock reading (`backend.now()`) in each step's dispatch record (`sensor_t`, with the gate `cmd_id`). `reconcile()`
  passes the latest `sensor_t` of the step as `measured_after`, so every evidence fact needs its own (or the observation's)
  stamp strictly after the dispatch. Ambiguous instead of done: no dispatch record, a dispatch without `sensor_t` or
  `cmd_id`, no finite adapter clock now, or an adapter clock reading earlier than the dispatch. Only `done` reaches
  `mark_reconciled`, and only for that step's journaled `cmd_id`s (no task-wide marking). The reviewer probe P1 now returns
  ambiguous. Tests: `test_reviewer_probe_p1_reconcile_refuses_evidence_measured_before_dispatch`,
  `test_reconcile_without_a_bounded_dispatch_is_ambiguous` (4 cases),
  `test_dispatch_records_adapter_sensor_clock_and_restart_needs_later_evidence`.
* **Readiness needs a real body_contract/v1 report bound to this robot and backend (blocker 2).** A declared capability
  list is refused. The report must be `crossbot.body_contract/v1` with every capability passed, `report.robot` equal to the
  runtime's robot, `report.backend` equal to the adapter's declared `backend_kind`, and a valid `at` no older than 7 days.
  Policy: `symbolic` reports only for a privileged adapter in a `privileged_evaluation` runtime; `physics` accepted; `real`
  refused (no hardware authorization). Test fixtures now carry reports produced by the real `run_contract()` against
  the symbolic `Body` fixture (xArm `press(coffee_machine)`, G1 `open_door(g1_dock)`); Go2 has only idempotent skills,
  so its real report fails `ambiguous_outcome_reconciliation` and Go2 stays not-ready. The fixture `Body.observe()`
  now reports current state (required by `observe_full`) and supports the kit's long step. Tests: `tests/test_runtime_readiness.py`.
* **Session binding is NOT achieved:** body_contract/v1 reports carry no adapter-instance or session field, so a report
  cannot be bound to the actuator session in use; recency is the only time binding. Needs a schema change in
  `crossbot.agent.body_contract` (agent_safety). Open blocker for the coordinator.
* Non-blocking items fixed: a gate stop left unacknowledged during a fallback blocks the robot even if the later
  claim-loss stop is acknowledged (`test_unacked_gate_stop_during_fallback_blocks_even_if_later_stop_acks`); a
  non-finite or unparsable stamp from a non-privileged backend is refused instead of raising
  (`test_unprivileged_malformed_stamp_is_refused_not_raised`). Not changed: the primary path still verifies from canvas
  memory (reviewer probe P3 did not reproduce a defect); `resolve_block` operator authentication (N3) remains open.

Full suite on code head `f49a85c` (local, not pushed), disposable `crossbot-neo4j-test-runtime` 127.0.0.1:7689, 6 GiB scope:
**429 passed, 3 skipped** for `tests envs/coffee_lab/tests` (skips: opt-in Cosmos, `unitree_hg`, `kiss_icp`).
Raw output: [full-suite.txt](assets/arch_rt/rebase_r5/full-suite.txt). The reviewer's probe file run against `f49a85c`:
P1 now returns ambiguous and P2 raises `BackendNotReady` (both probe asserts, which assert the gap, fail); P3 unchanged.


#### Round 6 (re-review of `8ef7858`, 2026-11-12): fallback context fields from the adapter

`run_fallback` now forwards the concrete adapter's `sensor_clock` (non-empty string), `surface_normal` and `check_effect`
(callables) into the fallback context, unchanged; when the adapter does not provide them the fields are `None`, never
synthesized. Without them the r5 xArm fallback (#53) refuses every depth-world and pose-v1 primitive (fail closed).
Tests: `test_fallback_ctx_forwards_sensor_clock_normal_and_effect_check_from_adapter`,
`test_fallback_needing_a_sensor_clock_refuses_when_the_adapter_has_none` (4 cases), and the absent case in
`test_fallback_context_optional_fields_come_only_from_adapter`.
Full suite on code head `89e3834`, disposable :7689: **434 passed, 3 skipped**
([raw](assets/arch_rt/rebase_r6/full-suite.txt)).
