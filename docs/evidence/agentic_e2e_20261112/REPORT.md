# Agentic + memory end-to-end test (2026-11-12)

Workstream `e2e`, requested by Dhruv 10:15 PT. Branch `integration/agentic-memory-e2e` (Spark `~/Dhruv/wt/agentic-e2e`),
local commits only (the Spark autopush cron pushes integration heads whose non-Neo4j suite passes; nothing pushed by hand,
no PR, no merge). Pre-registration committed before any run: `2d0ea7a` ([PREREGISTRATION.md](PREREGISTRATION.md),
frozen D set [d_scenarios.json](d_scenarios.json)). All results: [results/](results/).

**Evidence class.** Everything below is privileged symbolic protocol evidence (SymbolicWorld) or labelled test fakes
(`MeasuredBody`: symbolic truth labelled `source=perception`, `backend_kind: physics`, to drive the deployment trust
pipeline). No Isaac, laptop, hardware, cuRobo or SAM3. Actuation and fallback execution in deployment stayed OFF.
Neo4j: only disposable `crossbot-neo4j-test-e2e` 127.0.0.1:7701. LLM: existing vLLM `qwen3.5-35b-a3b`
(Qwen3.5-35B-A3B-FP8, endpoint `http://100.104.2.79:8000/v1`, read-only), production client settings (no temperature
sent = server default from generation_config: temperature 1.0, top_k 20, top_p 0.95; max_tokens 1024; thinking off; JSON
response format) plus an explicit per-trial `seed` (D: 1, 2, 3; D2: 10, 11; E3: 1, 2).

## Code under test

`integration/session-binding-r3` 074a7b2 (main 76ca8b2 + #58 runtime + #53 fallback + #62 session-binding migration)
merged with `integration/memory-deploy-filter` 62b099d (#61 filters, trust rules, deployment wiring) at `bf078ed`.
One conflict, `crossbot/runtime/robot.py` imports only (`session_dispatch_problem` from #62 + `MemoryFilter` /
`filtered_view` from the memory integration; both kept). Focused suite on the merge: 552 passed, 1 skipped.

Harness: `tools/e2e/agentic_e2e.py` (areas A-G; reuses the runtime suite's fixtures, bound `body_contract/v1.1` reports
and clocks). Regressions: `tests/test_agentic_e2e.py` (11 tests).

## Results per area

| area | what was tested | numbers | vs pre-registration | defects found / fixed | open |
|---|---|---|---|---|---|
| **A** task distribution | A1 coffee chain x5 seeds; A2 three simultaneous serve_coffee x3; A3 capability mismatch (go2-only, recipient go2, direct claim, unknown entity); A4 claimant dies after a command, lease expiry, restarted claimant; A5 20 tasks x 6 concurrent claimant threads on Neo4j; A6 3 robot OS processes via the harness on Neo4j x2 | A1 5/5 delivered, 10/10 tasks exactly one owner, 0 double claims, 0 orphans, 0 wrong owner. A2 13/13 one owner, 0 double, 0 orphans; delivered 2/1/1 of 3 (before fix 1/1/1). A3 0 incapable claims; direct claim refused (`missing capabilities`); unknown entity refused at offer. A4 (pick): reopened after expiry, takeover refused by the prior-actuation check, 0 commands, 0 orphans. A5 20/20 exactly one winner, 0 duplicates. A6 2/2 delivered, 0 harness transitions besides the offer, 4/4 one owner | **PASS** all criteria | Symbolic world sent a robot to a moved object's AUTHORED approach pose (second delivery failed "tray 8.77 m away"): fixed `7e6e212` | (1) no tray return / no resource precondition: xArm accepts serve_coffee while the tray is at a guest table and fails at step 7 after brewing; (2) A4 task left `offered` with no eligible robot after the refused takeover (stranded until an operator reconciles); idempotent-step variant (post hoc) correctly completes |
| **B** memory sharing | per-robot MemoryGraph mirrors over Neo4j, deployment filter; B1 13 facts (incl. a body-scoped affordance) written by a producer mirror, read through `RobotRuntime.mem()`; B2 18 untrusted writes (privileged_sim, layout, unknown, None, promotion, user) on new subjects and over trusted ones; B3 future/late/stale timing; B4 deployment chain with MeasuredBody x3; B5 privileged producer in deployment | B1 13/13 visible, observer 13/13, source 13/13, refresh 10 ms. B2 0 deployment-view leaks, 0 trusted facts closed/extended/truncated. B3 future fact (+3 s) invisible before, visible after; late fact stored closed, current unchanged; stale seat (120 s > 60 s) -> release + locate_person offered, no accept, 0 commands. B4 3/3 delivered; all 18 accept/complete evidence ids are `perception`; map 0 issues; mirror vs store mismatch 0. B5 refused | **PASS** | none in the code (a dev-run 12/13 in B1 was my harness reading a body-scoped fact with `current()` defaults) | unfiltered (blocking) graph keeps two current location values across trust classes (e.g. `on xarm_station` perception + `held_by g1` user): by design fail-safe for negated preconditions, but any untrusted writer can block actions |
| **C** retrieval | canvas of a deployment chain + 132 labelled noise facts (older locations by all robots, untrusted alternatives, 60 unrelated recent facts), 300 facts, reloaded from Neo4j; 77 filtered queries (deployment / observer robot / other robot / entity type / 120 s window / as_of past / layout only) x 3 retrievers; plus the 10 goals the runtime's agents receive | C1: 0 filter violations (231 result lists). C2 `n4j_graphrag` current location (deployment): recall@10 1.0, hit@1 0.818-0.909, p95 157 ms (71 ms rerun). In-process GraphRAG on `filtered_view`: identical recall, p95 1 ms. C3 runtime default `RecentRetriever`: recall@10 0.0 for deployment current-location queries; on the runtime's own step goals recall@15 0.389 vs GraphRAG 1.0 | **PASS** (C3 hypothesis confirmed) | (a) the robot process (`RobotRuntime.main`) planned with `RecentRetriever` (k newest facts, query-blind): default now GraphRAG `25a8325`; (b) late facts inside history: two late observations both ended at the current fact's start, so `as_of` returned several places for one cup (as_of hit@1 0.25): fixed in `decide_assert` + Neo4j txn `375ef54`, hit@1 1.0 after | top-1 misses on 2/11 entities (gold within top 5); latency measured on a 300-fact namespace only |
| **D** agentic calls and decisions | real RobotAgent observe -> retrieve -> plan (no execution), deployment config, 8 dev + 12 eval scenarios x 3 seeds, every call logged (prompt, raw reply, parse, latency); prompt developed on DEV only; D2 closed-loop runtime chain with LLM agents x2 | before: dev 15/24 (0.625), **eval 19/36 (0.528)**, 1 JSON failure. Prompt v2 dev 21/24; v3 dev 22/24, 0 errors. **after: eval 23/36 (0.639), 0 JSON failures** -> change kept (criterion: after >= before and parse failures not higher). Post hoc (labelled, eval): v3 + GraphRAG retriever 21/36 (0.583); v3 + temperature 0 27/36 (0.750). D2 live: 0/2 delivered (xArm reached step 7/7 and 6/7) | prompt change **accepted**; D2 measured only | prompt v3 `cb562cd`: first-param target/args convention, primitives include their approach, blocking memory is binding, no invented ids, Do-exactly, short reasoning | failure modes: locked door ignored (V4 1/3), over-cautious inspect/empty plan instead of press (V9 0/3), no tray location in g1's memory (V3 0/3), empty plan when memory already answers (V7, rubric strict); D2: model returned an EMPTY plan for a repeated recipe action because memory showed the earlier identical step's success events, and runaway JSON cut at 1024 tokens. A goal-text fix (post hoc) made D2 worse (both runs failed at step 4 on truncated JSON) and was reverted `6b53374`; server temperature 1.0 is a likely contributor (temp 0: +11 points, post hoc) |
| **E** fallback | E1 trigger matrix through RobotRuntime with a probe fallback (7 pre-registered cases + 1 post hoc); E2 refusals (no report at construction / at run time, report of another adapter instance); E3 real `CodePolicyFallback` (xArm API) inside a deployment runtime with execution OFF: 2 scripted + 1 Qwen program on MeasuredBody, 1 scripted + 1 Qwen on an arm-state fake that reaches the execution gate | E1 after fixes 6/7 (before fixes 4/7: escalation, low_confidence, ambiguous_primary wrong; ambiguous primary RAN the fallback). E2 all refused/declined, 0 body commands. E3 5/5 variants: 0 body commands, 0 gate commands, never succeeded; gated variants refused by `execution disabled: backend contract does not enable fallback execution` | E1 **FAIL** 6/7 (escalation unreachable with the default RetryPolicy); E2, E3 **PASS** | (a) safety: `RobotAgent.analyze` dropped `ambiguous`/`stale`/`confidence` from the body result, so an ambiguous primary triggered the fallback and low_confidence never fired; escalation never reached the trigger: fixed `3abe384`; (b) runtime -> fallback contract: catalog params (`pick {object}`, `press {device}`) raised `KeyError: 'arm'` inside CodePolicyFallback.run (recorded as ambiguous): aliases + instruction-only defaults + decline-not-raise `726a1f7` | escalation needs >=4 consecutive failures / 2 suppressions but the runtime gives the agent len(seq)+2 = 3 steps; with a stricter policy (post hoc) the trigger fires. With `ctx.perceive` None the Qwen program fails inside perception with a TypeError (fails closed, unclear message) |
| **F** subagents | recording wrapper on every robot's planner LLM and fallback; coffee chain with scripted GoalFollower planners x3 + live Qwen x2 (D2), plus post-hoc D2 | 98 LLM calls (69 scripted, 29 live): **0 wrong-robot, 0 wrong-context, 0 missing-context**; agent memory filter is the runtime's filter and agent body is the robot's own ActuatorGate in 98/98; 2 fallback calls, 0 ctx mismatches (ctx.robot = gate robot = owner, ctx.task_id = active task) | **PASS** | none | arm-A/arm-B subagents of the serving cell are not split (one xArm agent); the xArm manifest offers `carry_tray` to the planner although it is not an executable skill for that robot (tools offered != tools executable) |
| **G** map | after every robot tick of A1 (5), A2 (3) and B4 (3, Neo4j reload each tick): canvas location-group facts (located_in, on, inside, held_by, sitting_at) vs world truth; positive control injects a wrong place and a forced double location | contradictory 0, stale-observed 0, stale-unobserved 0, missing-observed 0 at every tick; mirror vs store mismatch 0; positive control detects both injected errors | **PASS** | none | `near` not checked; symbolic perception is noise-free, so this proves the write/merge/reload path, not perception-driven map quality |

## Defects fixed on this branch (all with regression tests; mutants = the pre-fix file restored)

| commit | defect | regression test | mutant |
|---|---|---|---|
| `7e6e212` | SymbolicWorld navigate_to a moved/carried object went to its authored approach pose (privileged backend) | `test_symbolic_navigation_to_a_moved_object_goes_to_where_it_is_now` | killed |
| `726a1f7` | runtime -> fallback params: catalog params raised KeyError inside CodePolicyFallback (aliases, instruction-only defaults, decline not raise; xArm verify without a named arm) | `test_xarm_fallback_instruction_accepts_catalog_params`, `test_fallback_declines_instead_of_raising_when_runtime_params_do_not_fit`, `test_runtime_recipe_step_reaches_real_xarm_fallback_and_execution_off_sends_nothing` | killed (each file) |
| `3abe384` | ambiguous primary ran the fallback; low_confidence and escalation never reached the trigger | `test_ambiguous_primary_outcome_refuses_the_fallback`, `test_low_confidence_primary_reaches_the_low_confidence_trigger`, `test_retry_guard_escalation_reaches_the_escalation_trigger` | killed (graph.py: 2, robot.py: 1) |
| `25a8325` | robot process planned with RecentRetriever (query-blind) | `test_runtime_process_plans_with_query_relevant_memory_by_default` | killed |
| `375ef54` | late facts inside history overlapped (two values at one instant), in-process and Neo4j | `test_late_backlog_keeps_one_value_per_instant_in_memory`, `..._in_neo4j` | killed (graph.py: both, store_neo4j.py: Neo4j) |
| `cb562cd` | planner prompt v3 (dev-only) | D eval before/after | n/a |

Reverted: `caebb61` (step-aware goal text for repeated recipe actions) by `6b53374` after it made D2 worse.

## Full suite

`2b3d973` (dirty=0), disposable Neo4j 127.0.0.1:7701, 12 GiB scope, no swap:
`CROSSBOT_NEO4J_TEST_ENV=~/.config/crossbot/crossbot-neo4j-test-e2e.env systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 env -u PYTHONPATH -u AMENT_PREFIX_PATH .venv_crossbot/bin/python -m pytest -q -rs -p no:cacheprovider tests envs/coffee_lab/tests`
-> **833 passed, 4 skipped** in 363 s (skips: opt-in Cosmos endpoint, `crossbot.perception.manip`, `unitree_hg`, `kiss_icp`).
Log: Spark `~/Dhruv/review-logs/agentic-e2e-full-2b3d973.log` (header `HEAD 2b3d973a3c30c73828e522289f2b5ef7829e9c0b ... dirty=0`).
Baselines: 074a7b2 688/4, 62b099d 692/4.

## Provenance of each result file

| file | code | note |
|---|---|---|
| `results/A.json`, `B.json`, `C.json`, `E.json` | e9a9cd7 (before the temporal fix) | official runs; B/C/E `dirty` counts are result files being written |
| `results/A_prefix_dev.json`, `E_prefix_dev.json` | 2d0ea7a+harness (dev), 00d03bd | before the world and trigger fixes |
| `results/C_after_temporal_fix.json` | 375ef54 | as_of hit@1 0.25 -> 1.0 |
| `results/D_before.json` + `D_calls_before.jsonl` | 00d03bd, prompt sha 2e4df9d743ee | |
| `results/D_dev_prompt_v2/v3.json` | dev iterations | |
| `results/D_after.json` + `D_calls_after.jsonl` | cb562cd, prompt sha 0d48e11df856 | inner `label` was written as "before" by a harness bug, corrected in the file; the call log was rescued before being overwritten and the before log restored from git |
| `results/D_after_graphrag_POSTHOC.json`, `D_after_temp0_POSTHOC.json` | 375ef54 | post hoc, labelled |
| `results/F.json` + `F_D2_live_calls.jsonl` | 375ef54 | scripted + live D2 |
| `results/F_after_goaltext_POSTHOC.json` + `F_D2_live_calls_after_goaltext_POSTHOC.jsonl` | c82b1a9 | the reverted goal-text change |

## Deviations from the pre-registration (disclosed)

* A4 used a crash after `pick` (non-idempotent) for the pre-registered expectation; the idempotent `navigate_to` variant
  was added after seeing that takeover correctly proceeds there (by design).
* E1 `escalation_strict_policy_POSTHOC` added after the first E1 run; not counted in 6/7.
* D: the eval failures of the before run were visible when the prompt was written. The prompt rules were limited to
  failure modes seen on DEV (D1 pre-motion, D3 argument swap, D5/D8 blocking memory and invented id, D7 truncation);
  the eval was re-scored once. GraphRAG / temperature-0 eval runs are post hoc and do not change the acceptance.
* D2 goal-text change and its re-run are post hoc; reverted.

## Not verified / limits

Physical behaviour of anything; perception noise and real association errors; multi-robot contention between two robots
of the same class (no second capable robot exists in the coffee world); arm-level subagents; live LLM reliability at
production temperature beyond these 60 + 36 + 29 calls; retrieval at scale (300 facts here; see
docs/results/filtered_retrieval_2026-11-12.md for 3.9k); hardware enablement remains closed (session binding open items
G4/G5/G6/G8, N2-N6).
