# S12 / E9 pre-registration (committed before any held-out run)

Branch `integration/strategy-exec`; harness `python -m crossbot.experiments.strategy_exec e9`. Evidence class:
privileged symbolic world + real model calls (see S12.md).

## Frozen

* Executive prompt source hash (`strategy_exec.prompt_freeze()`): `exec_prompt_sha256 = 9fb964a45c5affe2144af5ff6e0f4daaad42130db41fc43067d4c956c08cbfc7`.
  No change to `crossbot/fallback/executive.py` prompt functions, `symbolic_skills.py` or the harness after this file is committed.
* Model: `qwen3.5-35b-a3b` on the Spark vLLM (`crossbot.vlm` defaults), `temperature = 0.0`, `seed = 1000 + episode`,
  `max_tokens = 2048`, thinking off, JSON response format; every call logged (`llm_calls.jsonl`). At most one request in flight.
* K = 3 proposals per episode, critic 1 rebuttal, reflect heartbeat 3 / axis 3, iteration cap 10, consecutive-skip cap 3.

## Splits

* **Dev (prompt development, already run):** `dev_cup_to_handover` (xArm), `dev_open_door` (G1), `dev_survey` (Go2).
  r1: xArm 1/3 code_agent (model re-assigned `params`, refused by the sandbox), G1 3/3, Go2 not runnable; fixes: prompt
  rule "never assign params/objects", `holds/where` map `self`. r2 (xArm, G1): 12/12. Dev numbers are not results.
* **Held-out (first run only after this commit):** novel kinds `brew_to_handover`, `brew_only`, `two_cups_on_tray` (xArm),
  `tray_to_table`, `cup_to_table` (G1), `survey_area` (Go2); seen kinds `serve_coffee` (xArm), `deliver_tray` (G1, after a
  fixed-executive xArm serve), `locate_person` (Go2). Three episodes each with the parameters in `strategy_exec.NOVEL/SEEN`
  (different cups/tables/areas/guests per episode).

## Conditions and order

`fixed_primitives`, `fixed_authored` (novel kinds only; oracle recipes as committed in `strategy_exec.NOVEL`),
`code_agent`, `code_agent_kdloop` (one KDLoop memory per condition run, shared across all its tasks and episodes, episodes
in order 0, 1, 2). Only the robot under test runs the condition; the other robots run `fixed_primitives`.

## Metrics

Success = the task under test `completed` by the robot under test (runtime memory check of the kind's success atoms
after a fresh observation). Per (task, condition): successes/3, model calls, prompt/completion tokens, model seconds,
actuator commands, authored lines, model calls per success; KDLoop first-success episode, distilled reuses, reflect
verdicts. Adaptation table: authored lines per novel kind (fixed) vs 0 (code agent) and the model budget; `graph_diff`
for every robot pair (xArm, G1, Go2, H1, UR5e).

## Predictions (written before the run; n = 3 per cell, no significance claims)

1. `fixed_primitives`: 0/3 on every novel kind (no recipe); 3/3 on the seen kinds.
2. `fixed_authored`: 3/3 where the authored recipe is executable in the symbolic world (not verified before the run).
3. `code_agent`: at least 2/3 on each xArm/G1 novel kind.
4. `code_agent_kdloop`: same or higher success than `code_agent` with fewer model calls per success (reuse after the first confirmation).
5. Go2 code-agent cells: `not_runnable` (body contract), 0 model calls.
6. `graph_diff`: only the `bridge` node differs between any two robots; edges identical.

## Stop rules

No episode is re-run to improve a number; a harness error is recorded as `harness_error`. If the model endpoint is
unreachable, stop and report (no substitute model). Spark: MemAvailable >= 16 GiB before starting, run under
`systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 -p CPUQuota=300%`. No physics, Isaac, GPU slot, hardware,
deployment-mode execution or enablement.
