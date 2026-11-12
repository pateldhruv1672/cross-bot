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

* `tests/test_fallback.py`, 62 tests, all passing (logic only, fake perception, planner and body under the real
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

### Native cuRobo smoke (synthetic, no actuation)

[Raw evidence](evidence/fallback_20261112/depth_native.json), `tools/fallback/depth_smoke.py` on the GB10,
6 GiB hard cap and no swap. One synthetic registered RGB-D frame (160×120) observed a plane and raised box:
* 32,261 occupied voxels, TSDF voxel 10 mm, ESDF voxel 20 mm.
* Latest depth integration + ESDF: 603 ms (single observed sample, not a latency benchmark).
* One short xArm trajectory planned successfully against the ESDF; native cuRobo collision query reported zero penetration.
* Known penetrating/free test spheres returned 0.0499999 m / 0 m collision cost.

This establishes native API integration and simple collision discrimination only, not task completion, full-scene
coverage, unknown-space safety, hardware calibration or dynamic-obstacle avoidance. No actuator command was sent.
The installed host GCC cannot compile Torch's Armv9 flags, so the standalone smoke disables optional `torch.compile`
before importing planner modules, retaining cuRobo CUDA/Warp kernels. Do not mistake compiler fallback for task evidence.

### Live Qwen program-generation smoke (not executed)

[Final generated programs](evidence/fallback_20261112/qwen_generation.json), `tools/fallback/qwen_smoke.py`,
Qwen3.5-35B-A3B: three generation-only cases (cup to tray, button press, Go2 navigation) passed the AST whitelist;
3.733 / 1.230 / 1.242 s in this sample. Nothing was executed. Earlier prompt versions produced refused programs
(raise, try/except, attribute access): 0/3 then 2/3 valid. These are iterative development smoke checks, not held-out
benchmark performance and not evidence the instructions complete in physics.

**Still not verified:**
* Sensor replay into the native mapper, calibrated world bounds, unknown-space coverage, fresh-world enforcement throughout execution.
* End-to-end runtime/ActuatorGate integration with concrete robot adapters.
* The visible Isaac pilot (forced primary failure, recovery from perceived targets, success counts, perceived vs
  privileged target error, time). No screenshots of a physical recovery exist yet; none are fabricated here.
* G1 tray controller and pose-v1 adapters, and insertion primitive (not implemented).

Spark connectivity was unavailable temporarily around 02:31–02:38 PST; uptime and service checks showed no reboot.
Testing resumed after the coordinator verified access. Execution on the unready pilot remains disabled.
