# Per-robot code-as-policy fallback

Issue [#52](https://github.com/pateldhruv1672/cross-bot/issues/52). User request (2026-11-12 02:21 PST): *"why isn't our IK
system utilizing the depth camera; we can use this as our fallback system if policies fail; also we should have an agent
for each robot that uses code as a policy to plan IK trajectory, so that we have a fallback system."*

## What it does

Each robot's own agent system holds its primary skill policy (VLA) and this fallback subagent. When the primary skill
fails, the robot's runtime calls `CodePolicyFallback.run(ctx, skill, params, reason)`:

1. **Write a program.** Qwen3.5-35B-A3B on the Spark (`crossbot.vlm.OpenAICompatibleVLM`) writes a short Python program
   against that robot's whitelisted API. The prompt follows the Code as Policies release (Liang et al. 2022;
   [prompts](https://code-as-policies.github.io/prompts/tabletop_ui.txt),
   [reference code](https://github.com/google-research/google-research/tree/master/code_as_policies)): an import header
   naming the API, few-shot examples written as `objects = [...]` + `# instruction` + code, then the current objects and
   instruction as the last comment. Functions the program calls but the API lacks are written by a second prompt
   (`# define function: ...`), recursively up to a depth limit (the reference's hierarchical code generation).
2. **Check and run it in a restricted interpreter** (`crossbot/fallback/sandbox.py`). The reference only bans the strings
   `import` and `__`; here an AST allowlist refuses imports, attribute access, lambda, class, with, try/except/raise,
   global, del, starred, `**`, generator expressions and names starting with `_`. Calls are allowed only to the robot API,
   a few pure builtins and functions defined in the same program. There is no builtins module, so `open`, `eval`,
   `getattr` and `__import__` do not exist. Traced step, wall-time and sequence-size budgets apply.
3. **Every primitive perceives, plans, checks and verifies.**
   * Targets come from the robot's own RGB-D: SAM 3 mask + aligned depth -> centroid, covariance, extent
     (`crossbot/perception`). `perception.perceive` refuses observations that are unmeasured, older than 2 s,
     above the uncertainty bound or in the wrong frame. It also refuses anything marked as simulator truth, layout prior,
     USD prim pose or success oracle.
   * xArm motion uses cuRobo with a collision world rebuilt from the latest depth frames (`crossbot/fallback/curobo_depth.py`):
     `curobo.perception.Mapper` fuses the frames into a TSDF and `compute_esdf()` gives a `VoxelGrid` that goes into the
     planner scene as `SceneCfg(voxel=[...])`. Both arms are removed from the depth first with `curobo.perception.RobotSegmenter`
     at their measured joints, and the other arm is also added as spheres. The target object and the held object are
     carved out by their measured extent. cuRobo 0.9 replaces the nvblox path of older cuRobo releases; `nvblox_torch` is not installed on the GB10.
   * Before execution every trajectory must pass: joint limits and speed from `crossbot.hal.contract` (the same limits as
     the real-bench safety filter), start at the measured joint state, a planner verdict naming a measured depth world,
     and a dry run of the arm spheres against the ESDF (`depth_check`).
   * Commands go only through the robot's `ActuatorGate` (`crossbot/agent/actuation.py`), which provides a single
     actuator owner, a fsync'ed intent/outcome journal, claim fencing and a watchdog stop.
   * Before the final approach the target is perceived again. If it moved more than 1 cm, the motion is replanned.
4. **Outcome.** `succeeded` requires a fresh-observation check of the skill effect. If something actuated and the effect
   is not established, the outcome is `ambiguous`, and the runtime fails the task explicitly. A new program is generated
   only when the previous one failed before any command reached the gate (refused code, refused perception or planning).
   Pick, press and place are never retried blindly.

## Robots

| Robot | API | Primitives | Status |
|---|---|---|---|
| xArm-7 cell | `robots/xarm.py` `XArmCellAPI` | `detect`, `plan_to`, `move_to`, `grasp`, `place`, `press` (along the measured face normal) | implemented; unit-tested; cuRobo depth path and physics not yet verified |
| G1 | `robots/g1.py` `G1API` | `detect` (head D435i), `grasp_tray`, `navigate_to`, `place_tray` | planned: tray controller adapter belongs to the G1 tray workstream |
| Go2 | `robots/go2.py` `Go2API` | `detect`, `navigate_to`, `explore` (Nav2 goals only, no locomotion changes) | implemented; Nav2 arrival in physics not verified |

Registry: `configs/skills/registries/coffee_lab.yaml`, kind `code_policy` (`<robot>/fallback/code_policy`). These are
never primary bindings.

## Runtime interface

The interface was agreed with the architecture workstream (#47, `crossbot/runtime/robot.py`, branch pending):

```python
result = fallback.run(ctx, skill, params, reason)
# ctx: robot, body (= ActuatorGate), observe_full(), perceive(concept, sensors, since_s), now(), note(event), concepts
# result: {status: succeeded|failed|ambiguous|declined, reason, evidence: [obs/world ids], program_id, commands: [cmd ids], programs}
```

`FallbackTrigger.decide(outcome)` maps a primary-skill outcome to a reason: `retry_escalated`, `timeout`,
`no_progress`, `low_confidence`, `out_of_distribution`, `primary_failed`, `verification_failed`.
`record_fallback_event(log, robot, result, task_id)` publishes the outcome to the shared event memory (PR #50) without
changing task state. The fallback never claims, completes or releases tasks.

## Execution gate

Actuating primitives refuse before the body moves unless all of these hold (`api.execution_blocker`):
* `ctx.body` is the robot's `ActuatorGate`;
* the backend under the gate has an acknowledged `stop()`;
* the gate has a claim fence (stale-session rejection);
* the runtime set `ctx.fallback_execution = True` for that backend.

Integration reported at 02:40 that the current pilot backend has only a 0.5 s cmd_vel silence stop, with no lease-loss
stop/ack and no stale-session rejection, so fallback execution stays disabled there. Perception, planning and dry runs
still work.

## Same system on hardware

The same code runs in simulation and on hardware (state/simToReal/sameSystemContract). Only the body under the
ActuatorGate, the sensor adapters and the calibration change. A test (`test_fallback_package_reads_no_simulator_state`)
fails if this package references USD, Isaac, layout files or success checkers. Hardware still follows: read-only probe,
recorded real-sensor replay, shadow mode, then explicitly approved guarded motion. No hardware execution is authorized.

## Evidence

* `tests/test_fallback.py`, 42 tests, all passing (logic only, fake perception, planner and body under the real
  `ActuatorGate`):
  * 21 sandbox escape attempts refused, plus budget and malformed-code cases;
  * privileged, unmeasured, stale and uncertain observations refused;
  * collision refusal: no plan, dry-run collision, non-depth world and overspeed each stop before the body;
  * failed perception fails without actuation;
  * no regeneration after actuation;
  * hierarchical helper generation;
  * the CaP prompt shape;
  * trigger rules;
  * the shared-memory fallback event;
  * the registry entries;
  * execution refused without the gate prerequisites.

**Not verified yet:**
* cuRobo `Mapper`/ESDF planning on the GB10. The Spark went offline at 02:31 PST while this was being tested.
* Live Qwen program quality.
* The visible Isaac pilot (forced primary failure, recovery from perceived targets, success counts, perceived vs
  privileged target error, time). Results and screenshots go in this document when they exist.
