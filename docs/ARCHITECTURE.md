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
| Tasks | `crossbot/tasks/` decompose → allocate → execute → verify | task templates in the pack |
| Agents | `crossbot/agent` RobotAgent (LangGraph), `crossbot/bodies/agentcanvas_body.py` (AgentCanvas body graph per robot, bridge generated from the resume id) | none |
| Memory | `crossbot/memory` (Neo4j graph + vectors + spatial; memory workstream) | layout priors (`source=layout`) loaded from the pack, kept apart from observations |
| Perception, navigation, body, episode contract, evaluation | owned by their workstreams; consumed through the interfaces above | sensor files per robot, Nav2 map per pack |

Lint test `tests/test_generalization.py::test_core_is_environment_agnostic` fails if `crossbot/core`, `crossbot/skills`
or `crossbot/tasks` mention an environment or robot (coffee, server, rack, DIMM, tray, Go2, G1, xArm, H1, UR5e, ...).

## Control flow of one goal

1. **Decompose.** `LLMDecomposer` (Qwen via `crossbot.vlm.OpenAICompatibleVLM`) picks a task template from the pack
   and parameters, or writes custom steps. Output is validated: unknown skills, unknown entity ids and parameters the
   goal does not mention are rejected or reverted to defaults (recorded in `ungrounded_params_reverted_to_default`).
   `ScriptedDecomposer` is the deterministic fallback.
2. **Bind late facts from shared memory.** Template bindings such as `faulty_server: status(?x, fault)` are resolved
   from the shared canvas after the step that should reveal them (the survey). Nothing comes from the scenario file;
   if memory has no answer the step is blocked with the query that failed.
3. **Allocate.** For each step `Allocator` asks every robot in the fleet: hardware requirements of the skill vs its
   resume (arms, end-effector, mobile base, sensors, fine manipulation), parameter checks (payload vs object mass,
   grippers needed, door force), kinematics (fixed base: 3D reach from each arm base; mobile: hand height range and a
   step-in margin), holding chains (whoever picks must be able to do everything until the object is put down), a policy
   that resolves in the registry, and prerequisites (navigate, open a door by itself or a helper). Cost = travel +
   doors + nominal duration + policy-status penalty (verified_hw 0, verified_sim 2, implemented 5, untrained 20,
   planned 40) − role-hint bonus (`prefer:` in the pack, 60 s). Every refusal keeps its reasons.
4. **Execute through the robot's own agent.** The chosen robot's RobotAgent (LangGraph) runs the step through its
   AgentCanvas body. With `--agents llm` the robot's LLM agent plans the action; if it fails (malformed JSON, wrong
   action) the pinned planner runs it and the deviation is recorded. Both planners share one local memory per robot.
5. **Verify in memory.** Skill effects (e.g. `held_by(object, self)`, `inside(module, slot)`) must be present in the
   shared canvas; the ledger step becomes `done_verified` with fact ids as evidence, otherwise `blocked` and one retry
   excludes the failed robot. Task success is checked in both memory and the world backend.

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
