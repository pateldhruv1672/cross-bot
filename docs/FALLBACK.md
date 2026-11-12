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
| Go2 | `robots/go2.py` `Go2API` | `detect`, `navigate_to`, `explore` (Nav2 goals only, no locomotion changes) | implemented for `navigate_to` only (survey / explore_frontier declined, see the parameter contract); Nav2 arrival in physics not verified |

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

* `tests/test_fallback.py`, 63 tests, all passing (logic only, fake perception, planner and body under the real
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

Full branch suite after rebase on current main: **319 passed, 27 skipped**. Focused fallback suite: **63 passed**.

The AST guard is a restricted robot-program language, not an OS-level isolation boundary for arbitrary Python.
Native probes run under hard process memory caps. API/backend timeouts and execution readiness remain separate checks.

**Still not verified:**
* Sensor replay into the native mapper, calibrated world bounds, unknown-space coverage, fresh-world enforcement throughout execution.
* End-to-end runtime/ActuatorGate integration with concrete robot adapters.
* The visible Isaac pilot (forced primary failure, recovery from perceived targets, success counts, perceived vs
  privileged target error, time). No screenshots of a physical recovery exist yet; none are fabricated here.
* G1 tray controller and pose-v1 adapters, and insertion primitive (not implemented).

Spark connectivity was unavailable temporarily around 02:31–02:38 PST; uptime and service checks showed no reboot.
Testing resumed after the coordinator verified access. Execution on the unready pilot remains disabled.

## Latest full-suite audit and freeze

At code `fa821f5`, the full suite on Spark with its own disposable **crossbot-neo4j-test-fallback** database
(loopback port 7693, PR #56 tooling) passed **344 tests, 3 skipped, 67.94 s**. The container was removed after the run;
shared canvas port 7687 was not used. The remaining skips are Cosmos opt-in, Unitree HG messages and kiss_icp.
The earlier sandbox's 27 skips were 15 DB/integration, 8 unavailable robot checkpoints, 1 absent recorded simulation
episode and those 3 optional components. See [suite audit](evidence/fallback_20261112/suite_isolated_db.json).
The first Spark collection was invalid due to inherited ROS Python paths; rerun with ROS PYTHONPATH removed passed.

Prompt source is now [hash-frozen](evidence/fallback_20261112/prompt_freeze.json) for future held-out tests. All available
development logs are retained beside it. Earlier refused programs predate source auditing: their errors and timing were
retained, **their raw code was not**. No missing raw response is reconstructed. AST validity alone establishes neither
safe execution nor recovery success. No further live-model retries were run after the freeze.

## Ownership and next gates

Datagen confirmed it will reuse this native mapper, not implement a second depth-world service. After #53 lands,
datagen owns calibrated bounds, fail-closed unknown space, depth/TF/calibration freshness, robot carving/held geometry,
collision margin/swept checks, and perceived grasp/press/place/insert primitives. Perception owns pose-v1, with unknown
orientation axes explicitly unmeasured. The xArm fallback will call those shared primitives rather than duplicate them.

PR #58 runtime boundary review found missing fresh-effect timestamp/evidence flooring and a post-fallback lease check
(`robot.py:544-545` with `handover.effects_hold`, and `robot.py:543-550` at reviewed head c1f199a). The architecture owner
was notified. The reason mapping and note callback mismatch are fixed in #53; sensor-backed context wiring is still
pending. **PR #53 remains draft, all physical execution OFF, no hardware motion authorized.**

## Perception pose-v1 adapter (perception 3c814a8, not yet merged)

`perceive()` accepts `crossbot-perception/pose-v1` records only after the shared validator
`crossbot.perception.manip.validate_pose_record` passes (unimportable validator = refusal), the capture clock matches
`ctx.sensor_clock`, the record is already in `ctx.map_frame` (the sensor adapter re-expresses it with a capture-matched
transform; fallback never invents one) and no failed/truncated/unobservable quality flag is set. Targets keep T,
orientation_measured, surface normal + covariance and grasp frames labelled as unverified geometric candidates.

Covariance is uncalibrated, so sigma is only a plausibility filter. Actuating primitives (grasp, place, press) require
`provenance.covariance_calibration_id` (coverage calibration) and refuse without it; detection/verification reads do not.
Press additionally refuses a face normal whose covariance exceeds 0.05. On a merged checkout with perception's real
validator: valid record accepted; 0.1 s stale capture transform, optical-frame record and uncalibrated covariance refused
([evidence](evidence/fallback_20261112/pose_v1_contract.json)). Focused tests 70 passed + 1 real-contract test that skips
until pose-v1 lands (71/71 on the merged checkout); sandbox full suite 327 passed, 28 skipped. No frames, no actuation.


## Review fixes for #53 @28f6e68 (2026-11-12, local branch `fallback/r5-review-fixes`, rebased on main `76ca8b2`)

Execution stays OFF; no hardware, Isaac, cuRobo or model runs were made for these changes.

1. **Execution evidence is a bound body_contract/v1 report.** `execution_blocker` no longer accepts a declared capability
   list. The adapter (read through the runtime's `GuardedBody.b` when wrapped) must carry a `crossbot.body_contract/v1`
   report from `run_contract()` with every capability passed (`missing_capabilities`, main's `CAPABILITIES`; the local
   name list and the readiness fallback are removed), `report.robot` equal to the gate's robot, `report.backend` equal to
   the adapter's `backend_kind`, and a valid time no older than 7 days. Policy matches the runtime (#58 round 5):
   `symbolic` only for a privileged adapter in a `privileged_evaluation` runtime, `physics` accepted, `real` refused.
   Test fixtures carry a report from the real `run_contract()` against `FakeBody` (backend `symbolic`). The report has no
   session field, so it cannot be bound to the actuator session in use (open, schema owner agent_safety).
2. **Depth frames and the collision world are fresh and identified.** Every depth frame needs a finite capture `stamp`
   in `ctx.sensor_clock`, at most `max_age_s` (2 s) old against `ctx.now()` and not in the future; a context without a
   sensor clock, or any stale, unstamped or foreign-clock frame, refuses the world (a mixed set is refused, not
   filtered). The client names the world (`world_id`) and requires the service to return that id, the newest frame's
   stamp and the frame count; plans and dry runs must name that same world and it must still be fresh when checked.
   `curobo_depth.DepthWorld.update` refuses frames without a stamp instead of using 0.
3. **The dry run covers the arm, the other arm and the held object.** `depth_check(side, q, other_q, attach)` now loads
   the scene explicitly through the planner's own `_prep()` (depth ESDF in `side`'s base frame, the other arm's spheres
   at its measured joints, the held box as attached-object spheres), the same path `plan_*` uses, and reports its
   `scope`; the client refuses a dry run whose scope does not match. Self-collision is not part of the dry run.
   **Not GPU-validated:** this service change was not run on cuRobo in this round (no new cuRobo runs); the client checks
   are unit-tested against the fake planner only.
4. **No invented geometry.** `place()` refuses when this program has not measured a held object (a closed gripper alone
   gives no pose or size) or when the held object or the target has no measured 3-D extent. Carving and attachments use
   measured extents only; the 8 cm/10-12 cm defaults are removed.
5. **The press direction needs calibrated uncertainty.** A press needs a finite unit face normal with a valid 3x3 PSD
   covariance within `max_normal_sigma` and a coverage calibration id (the normal's own, else the record's covariance
   calibration). `ctx.surface_normal` must return `{normal, normal_cov, calibration_id}`; a bare vector is refused.
   The `if not n` numpy truth-value crash is gone.

Tests: `tests/test_fallback.py` (regressions for each blocker); 52 of them fail on the pre-fix rebased head `11a4526`.


## Round 6 (re-review of `4c030d4`, 2026-11-12): held object follows the gripper; first real cuRobo check of `depth_check`

Stacked on #58 (`arch/decentralized-runtime` `521bfad`); `crossbot/skills/registry.py` resolved once (both add
`"code_policy"`), and `fallback_policy()` prefers the robot-level `<robot>/fallback/code_policy` entry over #58's per-skill
planned placeholders.

* **Attachment at the current tool pose (reviewer probe F3).** `grasp()` records the held object relative to the tool
  (`T_tool_obj` from the measured object position and the planner's FK at the measured joints, refined after the lift).
  Every carrying plan and its dry run attach the box at `FK(q_start) * T_tool_obj`; carving uses the held object's current
  pose; no FK refuses the grasp before anything moves. Probe F3 now shows the box 2 cm below the TCP in every call
  (lift, `move_to`, place approach and descent). Tests: `test_held_object_attachment_follows_the_gripper_through_move_and_place`,
  `test_carving_uses_the_held_object_current_pose`, `test_no_forward_kinematics_refuses_grasp_before_any_command`.
* **Detach order (found by the GPU run).** The planner's `_prep()` (datagen) loads the new world and then calls `detach()`;
  when the previous call attached an object and this one does not, cuRobo 0.9.0 raises `Obstacle 'held_right' not found`
  (e.g. place's retreat after release). `curobo_depth` now detaches before every depth plan and dry run while the old
  world is still loaded, and fails closed if that is impossible. Datagen's `_prep()` itself is unchanged (owner: datagen).
* **Bounded real cuRobo check** (`tools/fallback/depth_check_gpu.py`, evidence
  [depth_check_gpu.json](evidence/fallback_20261112/depth_check_gpu.json)): in-process PlannerService + `curobo_depth`
  on the Spark GB10, synthetic top-down depth (table at 0.90 m, a cup), planner only, 14 GiB scope, about 45 s. The shared
  :18733 datagen service has no depth ops and was not used or restarted. Results come from cuRobo's
  `SceneCollision.get_sphere_distance_raw`, not from the fake planner:
  * E1 other arm: a right-arm configuration clear of the depth world whose spheres overlap the left arm (3.9 cm) reads
    collision-free without `other_q` and in collision with it (cost 0.160 m).
  * E2 attachment: TCP 8 cm above the table; no attachment: free; a cup box hanging into the table: collision (0.034 m);
    a small box clear of the table: free.
  * E4 sequence attach -> no attach -> attach: collision / free / collision, with the detach fix (raised before it).
  * E3 top-down grasp over the carved cup (pregrasp, grasp depth, 2 cm deeper): planned and dry-run collision-free; the
    lowest gripper-region sphere stays about 0.4 cm above the TCP, 5 cm above the table. No finger-link false rejection
    in these poses; contact against an uncarved surface was not exercised.
  * Not established: auto sphere-fitting of a tall 6x6x15 cm box failed in earlier runs of this script (53-56 fitted
    spheres for 16 `attached_object` slots) and succeeded in the last; the same `attach_from_scene` call is in the
    plan path, so large held objects can make planning raise (fails closed). A `num_spheres` budget in datagen's
    `_prep()` is proposed to datagen. Self-collision is not part of the dry run. The self-filter removes table points
    around each arm base (seen as an empty table near the bases in an early sample). One synthetic scene, one seed.


## Runtime-to-fallback parameter contract (audit concern 3, 2026-11-12; approved bounded fix)

**Problem fixed.** The runtime hands the fallback the CATALOG params of a recipe step (`catalog.canonical(step.skill)`,
`handover.subst(step.params, env)`), e.g. `pick {object}`, `press {device}`, `carry {object, dest}`, `survey {targets}`.
The templates expected `{arm}`, `{button}`, `{target}`, ... and `str.format` raised `KeyError` outside the program's try,
so the runtime labelled a fallback that had moved nothing `ambiguous` (audit probe c3b: every xArm skill).

**Contract** (`crossbot/fallback/api.py`): each API declares, per skill, the accepted input names for each of its
parameters (only semantically equivalent aliases), whether it is required, and its kind (entity/concept name or arm).
`CodePolicyFallback.run` normalizes the params, checks that a measured after-check exists, and builds the instruction
**before** any model, planner or body call; every mismatch is `declined` with the reason:
- missing required parameter; unknown input (never silently ignored); malformed value (non-string, empty, padded,
  control characters; arm not `left|right`); two aliases with different values;
- inputs with no equivalent here (`declined_inputs`), and skills declined in every form (`unsupported`);
- no measured verifier available from the adapter (`verification_problem`).
Post-actuation semantics are unchanged: a program that moved and whose effect is not verified is `ambiguous`, and no
program is regenerated after actuation.

**Matrix** (generated by `tools/fallback/param_contract_matrix.py` from the real catalog and the coffee_lab recipes,
duties and task templates; committed as [param_contract_matrix.json](evidence/fallback_20261112/param_contract_matrix.json),
and a test fails if it drifts from the code):

| Robot | Skill | Catalog params | Fallback | Needs from the adapter (else declined) |
|---|---|---|---|---|
| xArm | pick | object | supported; arm optional | perception |
| xArm | place | object, target | supported; arm optional | perception |
| xArm | press | device (= `button`) | supported; arm optional | `check_effect("pressed", device)` |
| xArm | move_arm_to | target | supported; arm optional; verified as TCP within 3 cm (xy) above the measured target | perception (+ planner FK) |
| xArm | handover | object, robot | **declined**: the catalog skill passes the object to another robot's gripper; this API only moves an object onto a measured place and has no receiver check. The API-native form `{object, target}` keeps working for direct callers | - |
| G1 (planned, not wired) | pick | object | supported; verified by a fresh measurement of the tray >= 4 cm above its pre-lift height, lifted by this program | perception |
| G1 | carry | object, dest (earlier native `target` accepted) | supported | `check_effect("near", dest)` and `check_effect("held_by", object)` |
| G1 | place | object, target | supported | perception |
| Go2 | navigate_to | target | supported | `check_effect("near", target)` |
| Go2 | survey | targets (list) | **declined**: a list is not reduced to one target and there is no per-target inspection check | - |
| Go2 | explore_frontier | (none) | **declined**: no region is invented and there is no coverage measurement | - |

**Arm.** The catalog never names an arm. When the request omits it, the instruction says "either arm (choose the one that
reaches it)" (place: "the arm that holds it") and verification checks the arm that actually acted (pick: the single arm
this program's `grasp()` recorded as holding the object, with a measured closed-on-object gripper; move_arm_to: an arm
whose measured TCP is above the target). An explicit arm is honoured: the other arm does not count.

**What this does NOT establish.** Today no adapter provides `check_effect`, and the runtime's symbolic fixture has no
perception service, so through the real runtime every xArm recipe step is now `declined` with an accurate reason (test
`test_runtime_hands_real_recipe_params_to_the_xarm_fallback_and_it_declines_cleanly`), instead of `ambiguous`. All
positives are in-process fakes (FakeBody / FakePlanner / fixture `check_effect`), not physics or hardware. Execution stays
OFF: no adapter sets `fallback_execution`. Not changed in this fix and still **enablement blockers**:
- inherited from main (audit concerns 1, 2): a body-reported `ambiguous` outcome is journaled as `failed`; reconciled
  `done` dedupe is keyed by action+target across tasks and runs before the fence and session guard;
- introduced by #53 (concern 4): an object held by the primary before the fallback starts is unknown to the fallback
  (`holding` starts empty): `place()` refuses it, but `move_to`/`press` plan without it and `grasp()` opens the gripper first.
