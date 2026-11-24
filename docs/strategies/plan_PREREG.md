# Pre-registration: strategy "plan" (E7 for S10, E8 for S11)

Committed before any result run. Design: [`plan.md`](plan.md). Scenarios: [`plan_scenarios.json`](plan_scenarios.json),
sha256 `70fd87f1b67234e85976b62a45ff26a80667e65b21d3c44f7edadf415a6e6c7c` (29 scenarios: E7 4 dev + 10 held-out, E8 4 dev + 11 held-out; every scenario's oracle plan and memory
checks verified by `python -m crossbot.experiments.planning_strategies --check`, 29/29 valid, before registration).

## Evidence class

Symbolic world (`coffee_lab` env pack, `SymbolicWorld`) + real `RobotAgent` loop + live Qwen planner. Every results table
carries this label. Not Isaac, not hardware, not a trained policy.

## Conditions

* E7: `every_step` (baseline = main) | `progress` | `detector`; `memory_mode="facts"`.
* E8: `facts` (baseline = main) | `reference` | `none`; `replan="every_step"`.

## Fixed settings

* LLM: `qwen3.5-35b-a3b` at `http://100.104.2.79:8000/v1`; temperature 0.7, top_p 0.8, top_k 20 (sent explicitly, never the
  server default of 1.0), thinking off, JSON response format; max_tokens 2048 for `plan`, 256 for `complete`, 512 for
  `reference`; per-run seed = the run's seed. At most 2 concurrent requests (2 worker processes, one request at a time each).
  Every call logged (kind, settings, prompt sha256 + full prompt, raw reply, usage, finish_reason, latency).
* Agent: `max_steps=12`, default `RetryPolicy`, default `GraphRAGRetriever` (top_k 15), `analyze_with_vlm=False`, no task
  ledger (`task_id=None`), direct symbolic body.
* World setup per run: fresh `TaskRunner("coffee_lab")` world and canvas; every robot observes once; then the scenario's
  setup ops (e.g. Go2 surveys the seating area and pushes what it saw).

## Splits and runs

* **Dev:** E7 `E7-D1..D4`, E8 `E8-D1..D4`, seed 1, all 3 conditions (24 runs). Used only to find harness/implementation
  defects. Permitted after dev: bug fixes that do not change any condition's definition or prompt text, disclosed in the
  results. Not permitted: prompt or trigger changes that favour a condition, scenario edits.
* **Held-out:** E7 `E7-H1..H10`, E8 `E8-H1..H11`, seeds 1, 2, 3, all 3 conditions (E7 90 runs, E8 99 runs). Run ONCE.
  No reruns of single runs, no retries to improve numbers, no tuning on held-out.

## Metrics and analysis

* Primary E7: mean LLM calls per run and mean total tokens per run (cost), and task success (oracle) per condition.
* Primary E8: task success per condition (all E8 scenarios are memory-dependent).
* Success: k/n with Wilson 95% CI; paired exact McNemar vs the baseline condition over (scenario, seed).
* Secondary: planner/detector/reference calls, prompt/completion tokens, summed LLM latency, wall time, executed and failed
  actions, false completions (outcome `completed` with oracle failure), parse errors, truncations, outcomes, replan reasons.
* Runs with an exception in the agent (parse error, HTTP error) count as failures (outcome `error`).

## Predictions (stated before the data)

* E7-P1: `progress` and `detector` use fewer LLM calls and fewer total tokens per run than `every_step`.
* E7-P2: their success is not lower than `every_step` by more than 10 percentage points (descriptive; CIs reported; n=30 per
  condition cannot establish non-inferiority formally).
* E7-P3: `detector` has no more false completions than `every_step`.
* E8-P1: `none` succeeds less often than `facts` (the needed seat/cracked-mug information exists only in memory).
* E8-P2: `reference` vs `facts`: no directional prediction; report success and prompt tokens.

## Stop rules

* Held-out runs start only after this file and the dev results are committed.
* If the endpoint is unreachable or more than 10% of runs in a set end with harness errors (setup/infrastructure, not model
  output), stop, report the set as incomplete, fix, and rerun that whole set under a new label with disclosure.
* Spark: check MemAvailable first; wait if below 16 GiB; run under `systemd-run --user --scope -p MemoryMax=4G
  -p MemorySwapMax=0 -p CPUQuota=300%`.
* Results are reported as they come out, including negative results.


## Amendment 1 (2026-11-12 ~16:15 PT, after dev round 1, before any held-out run)

**Dev round 1** (head `1dd6aca`, main's planner rules, seed 1; evidence `docs/results/strategies/plan_dev/round1/`):
E7 1/4 success in every condition (only the already-done scenario E7-D4); E8 facts 1/4, reference 1/4, none 0/4 (only the
Go2 go-to-table scenario). Failure modes are the planner-prompt defects the e2e workstream already documented on its own dev
set, not S10/S11 effects: invented ids (the robot's region `coffee_station` used as a skill target), `place` without its
`target` argument, `move_arm_to` inserted before `pick`, navigating to the station instead of the object, 2 runaway JSON
replies cut at 2048 tokens (`every_step`), 2 parse errors. At this floor the conditions cannot be distinguished.

**Changes (apply to ALL conditions equally; no condition definition, scenario, seed, setting, split, metric or stop rule
changes):**

1. Planner rule text fixed to the e2e prompt v3 rules (`integration/agentic-memory-e2e` commit `cb562cd`, developed on that
   branch's DEV set only, never on these scenarios), selected with `RobotAgent(prompt_rules="e2e_v3")` /
   `PROMPT_RULES = "e2e_v3"` in the harness. Verified byte-identical to `cb562cd`'s `build_prompt` output; `prompt_rules="main"`
   (default) is verified byte-identical to main `1e24017`. Main's default prompt is unchanged.
2. Bug fix in the real agent (main defect surfaced by E8 dev, `none` condition): `RobotAgent.analyze` raised
   `TypeError: unhashable type: 'list'` when a step's target is a list, which is the valid form for `survey` (its first param
   `targets` is an entity list); `placement_refusal` had the same pattern for a list surface. 2 dev runs ended `error` from it.
   Fixed with a regression test (mutant fails). The symbolic world (`crossbot/core/world.py`, not owned here) still raises
   the same TypeError for a list in an object-typed param; such runs remain `error` = failure, as pre-registered.
3. Harness records `git_head` and a dirty flag at the START of a run (round 1 recorded the head at the end).

**Dev round 2** with these changes runs before the held-out set. Only harness/implementation bug fixes may follow it.


## Amendment 2 (2026-11-12 ~16:55 PT, after dev round 2, before any held-out run)

**Dev round 2** (head `cc3bbb1`, e2e_v3 rules, seed 1; evidence `docs/results/strategies/plan_dev/round2/`): still at the
floor, E7 1/4 in every condition, E8 facts 1/4, reference 1/4, none 0/4. Root causes found in the run logs are in the
**scenarios/world**, identical across conditions, not in S10/S11:

* No robot's memory ever contained the coffee machine: the env pack gives fixed devices no facts, so the planner could
  not name `coffee_machine` and used its own region `coffee_station` (all xArm brewing runs).
* With the coffee-machine fact present, main's GraphRAG still does not retrieve it for "Make a coffee in mug_N ..." (entity
  linking finds only the mug and the tray); it does for goals that name "the coffee machine".
* G1 navigates to `xarm_station` (memory: tray on xarm_station), which leaves it 0.96 m from the tray (> 0.80 m mobile
  reach), and repeats this after the "navigate first" refusal in every condition, so every delivery failed before the
  memory-dependent part of the task.

**Scenario changes** (new sha256 `d6362359b0d3413ae67598ffe97f19c9640919c867fc2b744b35513e339c126a`; conditions,
seeds, settings, metrics, splits and stop rules unchanged; held-out results not seen; edits decided from dev logs and from
initial prompt inputs only):

1. `common_setup`: world fact `on(coffee_machine, xarm_station)` added before the first observation in every scenario.
2. xArm brewing goals name the machine: "Brew a coffee in mug_N at the coffee machine and put it on the tray." (cracked-mug
   goals likewise). Checked that the initial planner prompt of every scenario contains the facts its task needs
   (coffee machine, cracked status, guest seat).
3. G1 delivery scenarios start with G1 already at the tray (`navigate_to tray` in setup); oracle plans lose that step.
   The approach trap is reported as a finding, not measured here.
4. `E7-H9` (G1, tray moved by a person while approaching) cannot keep its meaning with that start and is replaced by an
   xArm external change: while mug_1 is held, a person puts mug_3 into the coffee machine.

Scenario validity re-checked: 29/29. Dev round 3 runs with these scenarios before the held-out set.


## Amendment 3 (2026-11-12 ~17:00 PT, after dev round 3, before any held-out run)

**Dev round 3** (head `4a43841`, scenarios `d6362359…`; evidence `docs/results/strategies/plan_dev/round3/`): off the floor.
E7 every_step 4/4, progress 3/4, detector 2/4 (one `error`); E8 facts 3/4, reference 3/4, none 0/4. One defect: a
completion-detector reply was cut at the pre-registered 256 tokens (`finish_reason=length`, a long free-text `missing`
field) and the run ended `error` (E7-D2 detector).

**Change:** completion-detector `max_tokens` 256 -> 512 and its `missing` field asks for "one short sentence" (the same
truncation control the e2e v3 rules apply to the planner). Nothing else changes. The held-out sets run next, once, with
head and scenario sha recorded in the result files.
