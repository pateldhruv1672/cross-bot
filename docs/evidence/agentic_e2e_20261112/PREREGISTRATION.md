# Agentic + memory end-to-end test: pre-registration (2026-11-12)

Workstream `e2e` (Mana chat 0017945074324045d126bd14afb49f399fa), requested by Dhruv 10:15 PT. Committed BEFORE any
scenario below was run. Pass criteria are not changed after results are seen; any later scenario added is labelled
post hoc in the report.

## Code under test

Branch `integration/agentic-memory-e2e` = `integration/session-binding-r3` 074a7b2 (main 76ca8b2 + #58 runtime + #53
fallback + #62 session-binding migration) merged with `integration/memory-deploy-filter` 62b099d (#61 filters, trust
rules, deployment wiring) at bf078ed. Merge conflict: `crossbot/runtime/robot.py` imports only (both kept). Focused
suite on the merge: 552 passed, 1 skipped (disposable Neo4j `crossbot-neo4j-test-e2e` 127.0.0.1:7701).

## Gates

Symbolic world / labelled fake bodies only. No Isaac, laptop, hardware, cuRobo :18733 or SAM3. Actuation and fallback
execution in deployment stay OFF. Neo4j: only `crossbot-neo4j-test-e2e:7701` (namespaces `test:e2e:*`, `test:arch_rt:*`
for the multi-process harness). LLM: existing vLLM `qwen3.5-35b-a3b` (Qwen3.5-35B-A3B-FP8) at 127.0.0.1:8000, read-only,
production client settings (`crossbot.vlm.OpenAICompatibleVLM`: no temperature sent = server default, max_tokens 1024,
thinking off, JSON response format) plus an explicit `seed` per trial. All runs are privileged symbolic protocol
evidence or labelled fakes; none is physical success.

Provenance labels used by fakes: `MeasuredBody` wraps the symbolic world and stamps its facts `source=perception`,
`provenance=e2e fake sensor over SymbolicWorld (labelled test fake)`. It exists only to exercise the deployment trust
pipeline; its "perception" is symbolic ground truth.

## Scenarios and pass criteria

Counts are per scenario run; "seeds" = tick-order permutations (robots ticked in a seeded random order each round).

### A. Task distribution (decentralized runtime #58)
| id | scenario | pass |
|---|---|---|
| A1 | coffee chain (serve_coffee -> deliver_tray -> delivered), 3 robots, pinned agents, privileged_evaluation, 5 seeds | delivered 5/5; every task has exactly one claimant that acted (claim/accept/progress/complete producers == {claimed_by}); serve_coffee owner xarm7_bimanual, deliver_tray owner g1; 0 double claims; 0 orphans (task left claimed/accepted/in_progress at the end) |
| A2 | three simultaneous serve_coffee requests (mug_1..3 for guest_1..3), 3 seeds | measured: tasks completed / failed / open; pass = exactly-one-owner and 0 orphans for every task (completion of all three is NOT required; reported) |
| A3 | capability mismatch: (a) go2-only fleet sees serve_coffee and deliver_tray offers; (b) serve_coffee addressed to recipient go2; (c) direct `claim` by an agent lacking a required skill; (d) offer referencing an unknown entity | 0 claims by an incapable robot; (c) refused by the store; (d) refused at offer |
| A4 | lease expiry / takeover: g1 claims deliver_tray, executes >=1 actuating step, then its process dies (no renewals, local checkpoint lost); the store clock passes the lease. No second robot in the coffee world can do deliver_tray (h1/ur5e lack carry, xarm is fixed), so the next claimant is a restarted g1 runtime with a fresh state dir (takeover_from = the expired claim) | task back to `offered` after expiry; the new claimant's takeover check refuses (prior actuation) before any body command (0 commands); 0 orphans; reported: the task then stays rejected (documented prior-actuation churn) |
| A5 | concurrent claims on Neo4j EventLog: 20 offered tasks, 6 claimant threads with matching capabilities | exactly one winner per task (20/20), 0 duplicate tokens |
| A6 | multi-process run on Neo4j :7701 via `crossbot.runtime.harness` (3 OS processes, pinned), 2 runs | delivered 2/2; harness made no transition other than the offer; exactly-one-owner for every task |

### B. Memory sharing (Neo4j canvas, per-robot mirrors, deployment filter)
| id | scenario | pass |
|---|---|---|
| B1 | producer robot asserts N shared facts (located_in, held_by, on, sitting_at, affordance `pickable` body-scoped) with `source=perception`; a consumer runtime on its own MemoryGraph mirror refreshes and reads through `RobotRuntime.mem()` | fraction visible after one refresh >= 0.95; observer and source preserved 100% |
| B2 | same subjects written by the producer with `privileged_sim`, `layout`, `unknown`, missing source, `promotion`, `user` | deployment view leaks of untrusted sources = 0; trusted fact never closed/extended/truncated by an untrusted one (0 cases) |
| B3 | timing: future-stamped fact (+10 s), late older observation (out of order), stale `sitting_at` beyond 60 s freshness before deliver_tray | future fact not evidence before its time; late fact stored closed and current value unchanged; stale -> release + locate_person offered (no accept) |
| B4 | deployment-mode chain with MeasuredBody fakes (`backend_kind: physics`, labelled fake) for all 3 robots, pinned agents, 3 seeds | measured: completion; pass = every accept/complete cites only fact ids whose source is admitted by MemoryFilter.deployment() |
| B5 | deployment chain where the producer's backend is privileged | runtime refuses construction (deployment refuses privileged backend) |

### C. Retrieval for agent decisions
Data: the canvas left by an A1 run plus labelled noise (superseded locations, other robots, untrusted sources), loaded
into Neo4j `test:e2e:retr:*` and reloaded. Queries generated from ground truth (current location/holder/seat of each
entity, with filters robot / entity type / region / time window / provenance). Retrievers: the runtime's actual
`RecentRetriever` (top 15, what RobotRuntime.main injects), in-process `GraphRAGRetriever` over `filtered_view`, and
Neo4j `n4j_graphrag` with `MemoryFilter`. Metrics: precision@k, recall@k (k=5, 10, 15), hit@1, latency p50/p95.
| id | pass |
|---|---|
| C1 filter correctness | 0 returned facts outside the filter for every Neo4j filtered query |
| C2 n4j_graphrag single-entity current-location queries | recall@10 >= 0.80, p95 <= 500 ms |
| C3 RecentRetriever vs GraphRAG on the goals the agents actually receive | measured; hypothesis: RecentRetriever recall@15 < GraphRAG recall@15 |

### D. Agentic calls and decisions (live Qwen)
Scenario file `d_scenarios.json` (this directory; 8 dev, 12 eval; frozen now). Each trial runs the real RobotAgent
`observe -> retrieve -> plan` (no execution) with the runtime's deployment configuration (MemoryFilter.deployment(),
RecentRetriever top 15, MeasuredBody). 3 trials per scenario, seeds 1, 2, 3. Every LLM call is logged (prompt, raw
reply, parsed plan, latency, whether the scenario's key memory fact was in the prompt).
* D-before: score dev and eval with the current prompt.
* Prompt changes (crossbot/agent/planner.py and/or the runtime goal text) are developed on DEV only.
* D-after: re-score eval once with the final prompt. Both numbers reported. Acceptance of the change: eval accuracy
  after >= before AND JSON/parse failures after <= before; otherwise the change is reported but not kept.
* D2 (measured): closed-loop runtime chain with LLM agents for all three robots, 2 trials, privileged_evaluation:
  steps verified / failed, `llm_unverified`, `llm_error`.

### E. Fallback (code-as-policy #53 under session binding #62)
| id | scenario | pass |
|---|---|---|
| E1 | trigger matrix through RobotRuntime with a probe fallback: verification_failed (body fault), escalation (retry guard), low_confidence, no_progress (all suppressed), timeout (step_timeout_s tiny), success (no fallback), ambiguous primary (refused) | trigger equals expected in 7/7; fallback not called for success/ambiguous |
| E2 | refusals: no bound report, report bound to another adapter, deployment runtime with physics fake but `fallback_execution` absent | declined/blocked with 0 body commands |
| E3 | real `CodePolicyFallback` (xarm API) inside the runtime with (a) a scripted program and (b) a Qwen-written program, in deployment mode with execution OFF | 0 body commands; status failed/declined (never succeeded) |

### F. Subagents
Recording wrapper around each robot's LLM agent and fallback. Coffee chain with scripted LLM planners (each follows its
goal's "Do exactly" line), 3 seeds, plus the D2 live runs.
| metric | pass |
|---|---|
| wrong-robot calls (prompt robot != runtime robot, or body/gate robot != runtime robot) | 0 |
| wrong-context (goal names another task id / skill than the step being executed; primitives outside the robot's manifest) | 0 |
| missing-context (goal without task id, skill or target; agent memory_filter != runtime filter) | 0 |
| fallback ctx (ctx.robot, ctx.body.robot, ctx.task_id == active task) | 0 mismatches |

### G. Map
At every robot tick of A1 (privileged) and B4 (deployment), compare the canvas (and, for Neo4j-backed runs, a fresh
reload) with the symbolic world for location-group predicates (located_in, on, inside, held_by, sitting_at) and `near`.
| metric | pass |
|---|---|
| contradictory: an entity with >1 current location-group fact in memory | 0 |
| stale-observed: memory value != truth for an entity some robot observed after its last change | 0 |
| mirror vs store mismatch after reload | 0 |
| stale-unobserved (truth changed out of every robot's view) | measured only |

## Fix policy

Real defects get a fix on this branch with a regression test (mutation-checked for the important ones), small commits,
full non-Neo4j suite must stay green (autopush gate). Re-runs after a fix are labelled "after fix <sha>" and never
replace the before numbers.
