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
