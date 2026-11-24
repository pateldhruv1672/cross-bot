# S13 / E4 pre-registration (committed before any held-out run)

Harness `python -m crossbot.experiments.strategy_exec e4` (`run_e4_scenario`). Ground truth is written in
`strategy_exec.E4_SCENARIOS` (request-level: robot, task kind, stage, cause; or None = completes; plus recovered failures).

## Dev (already run, used to develop the method)

Scenarios F0-F7 with parameter variant 0 (`mug_1`/`guest_1`). Fixed during dev: the F3 harness built `XArmCellAPI` without
a planner (harness bug, now the real fallback with a no-planner stub), root cause of a step with a fallback = primary
failure, repeated-work definition by claim token, process `error` notes associated with the robot's open task.
F8-F11 were run once on variant 0 only to check that the fault is injected (task statuses inspected, attribution output
not inspected); they are scored with the held-out set.

## Held-out (first scored run only after this commit; no method or truth change afterwards)

* F0-F7 with parameter variants 1 and 2 (`mug_2`/`guest_3`, `mug_3`/`guest_2`).
* New scenario types F8-F11 with variants 0, 1, 2: F8 xArm fault on the 3rd pick (step 5), F9 G1 fault on place,
  F10 Go2 crash during locate_person with G1 down (no surviving surveyor), F11 xArm crash after press then restart
  (reconciliation, expected to complete without repeating press).

## Metrics

* Attribution accuracy per method: exact match of robot, task kind, stage, cause and all four (completing requests:
  correct iff no attribution).
* Recovered-failure detection: every pre-registered recovered failure found (baselines by construction find none).
* E4: completed requests, handoff tasks, cross-robot continuations, repeated actuations, per scenario.

## Predictions

per_stage all-field accuracy >= 0.9 on held-out; terminal_event correct robot and cause on simple actuator faults but 0
on stage; outcome_only 0 on stage and cause. F11: completed with 0 repeated actuations. F4: 1 repeated (idempotent)
survey and 1 cross-robot continuation per run.

## Stop rules

No re-runs to improve numbers; harness errors recorded. In-process only (no Neo4j, no GPU, no hardware).
