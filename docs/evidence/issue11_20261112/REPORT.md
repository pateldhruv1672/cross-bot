# Issue #11 completion (memory workstream): filtered search, durable agent checkpoints, latency at scale

Branch `integration/memory-issue11` from main `6bc71cc` (Spark worktree `~/Dhruv/wt/memory-issue11`). Preregistration
`PREREG.md` (commit 5933ab6) was committed before any measurement. Local disposable Neo4j 5.26.33 on :7690 only; no
:7687, no Isaac, no hardware, nothing enabled, no PR / issue writes. The full DB-backed suite on the exact pushed head is
recorded in `/workspace/crossbot/reviews/issue11_memory_<sha>.md` and Firebase `workstreams/memory/issueWork`.

## 1. Filtered vector / full-text search
**Already on main from #61 (57ae463):** `MemoryFilter` on every retriever; vector search chose per query between
in-index `SEARCH ... WHERE n.ns` (Neo4j >= 2026.01 with `ns` filterable, the only pre-filtered ANN path), an exact
namespace scan (small namespaces) and **HNSW candidates + namespace post-filter** widened until k survive (5.26, larger
namespaces); full-text was **Lucene over every namespace + post-filter**, widened up to the whole index; GraphRAG seeds
and `n4j_hybrid` used neo4j-graphrag `HybridCypherRetriever`, **post-filtered** and widened.

**Changed here (ee28885):**
- Namespace token `ns_tok = ns_token(ns)` written on every text-indexed :Fact / :Entity (assert_fact, upsert_entity,
  import_graph); full-text indexes are now `ON EACH [text, ns_tok]` (ensure_schema drops a text-only index once and
  backfills tokens; `ensure_ns_tokens` repairs nodes without a token or with a token copied from another namespace).
- `fulltext_search` queries `+ns_tok:<tok>^0 +text:(...)`: Lucene ranks only the namespace; the `^0` boost keeps BM25
  scores identical to a text-only query (verified against the exhaustive reference in
  `tests/test_memory_prefilter.py`). Only the optional MemoryFilter predicate is applied after Lucene, widened within the
  namespace. `n.ns = $ns` is still re-checked as a guard.
- `vector_search` auto mode: `search` (2026.x, in-index) else `exact` (namespace scan). ANN + post-filter is never chosen
  automatically; `mode="ann"` remains an explicit opt-in.
- GraphRAG seeds: pre-filtered vector + full-text legs over :Entity fused with neo4j-graphrag's naive ranker formula
  (per-leg max normalisation, union max); no library retriever, no widening.
- Remaining exception (documented): the official-library baseline `n4j_hybrid` (not used by agents) gets the
  pre-filtered full-text leg, but its vector leg (`db.index.vector.queryNodes` inside the library) cannot be filtered on
  5.26 and is still widened.
- Tests: `tests/test_memory_prefilter.py` (6, DB-backed).

## 2. Durable LangGraph agent checkpoints (a1e5561, 6165549)
- Checkpointer: official `langgraph-checkpoint-sqlite` `SqliteSaver` on `state_dir/<robot>/agent_checkpoints.sqlite`
  (WAL, synchronous=FULL; graph invoked with `durability="sync"` so every super-step is committed before the next).
- Why SQLite under the robot state dir, not Neo4j: this is per-robot execution state, which the runtime already keeps
  robot-local and never shared (state.json, journal); it must keep working when the shared Neo4j or the network is down;
  it has exactly one writer; no maintained Neo4j LangGraph checkpointer is installed; putting per-step agent scratch in
  the shared memory graph would mix execution state with world knowledge and make every robot step depend on the shared
  DB.
- `RobotAgent(checkpointer=...)`, `RobotAgent.run(...)`: with a checkpoint for the thread, an escalated thread returns
  escalated and executes nothing; otherwise retry counters, history, step count, warnings and last event are restored
  and a new pass starts at `observe` (pending nodes such as an in-flight `act` are dropped, the next action goes through
  plan and guard). Without a checkpointer behaviour is unchanged.
- `RobotRuntime(agent_checkpoints=True)` opens the saver and runs every step attempt in thread
  `robot|task|claim token|step|pinned|llm`, so a restart mid-attempt continues it while a new claim or step starts fresh.
- Tests `tests/test_agent_checkpoints.py`: real OS-process restart (child process killed with `os._exit` during the
  second `act`): the second process executes exactly 1 more attempt (control without checkpoint: 2), history spans both
  processes `[F, F, suppressed, suppressed]`, escalated; a third process executes 0 and returns escalated. Thread
  isolation and runtime wiring (one thread per step attempt, file under state_dir) also tested. First attempt found the
  default async durability lost the last steps on process death; fixed by `durability="sync"` before the test passed.

## D1 (separate, 49c0430)
`Fact.source`, `MemoryGraph.assert_fact` (omitted / None / '') and `merge_entities` now default to `unknown`, not
`perception`; the perception bridge passes `source="perception"` explicitly to merges. Tests
`tests/test_memory_source_default.py` (incl. Neo4j round trip). Effect on main: `RobotAgent.observe` facts without a
source are stored as `unknown` (MemoryFilter.deployment() refuses them); nothing on main enables deployment filtering,
and the trust-monotone supersession / consumer wiring from the local integration branch are NOT included here.

## 3. Latency at scale (preregistered, Neo4j 5.26.33, :7690, heap 1500m / page cache 768m)
Shared Fact index ~82-84k embedded facts in every build; canvas = LabWorld facts + privileged_sim twins.
| dataset | LabWorld facts | canvas facts | index facts | canvas share |
|---|---|---|---|---|
| S417 | 417 | 834 | 83,990 | 0.010 |
| S3859 | 3,859 | 7,718 | 84,342 | 0.092 |
| S20355 | 20,355 | 40,710 | 81,594 | 0.499 |

'filtered' rows pooled over the 7 non-'none' filter kinds (per-kind tables: `latency/summary_*.md`; raw rows
`latency/rows_*.jsonl.gz`; before = main 6bc71cc library, after = this branch; same DB build per dataset):

| facts | retriever | code | n | p50 ms | p95 ms | recall@10 | hit@1 | fill | violations | privileged |
|---|---|---|---|---|---|---|---|---|---|---|
| 417 | graph | before | 372 | 82.5 | 125.4 | 1.0 | 0.946 | 0.964 | 0 | 0 |
| 417 | graph | after | 372 | 42.7 | 67.7 | 1.0 | 0.946 | 0.962 | 0 | 0 |
| 417 | vector | before | 372 | 12.0 | 63.2 | 0.897 | 0.61 | 1.0 | 0 | 0 |
| 417 | vector | after | 372 | 12.3 | 60.5 | 0.897 | 0.61 | 1.0 | 0 | 0 |
| 417 | bm25 | before | 372 | 13.1 | 78.6 | 0.765 | 0.567 | 0.72 | 0 | 0 |
| 417 | bm25 | after | 372 | 3.3 | 12.6 | 0.767 | 0.578 | 0.72 | 0 | 0 |
| 417 | temporal | before | 67 | 25.8 | 95.7 | 0.933 | 1.0 | 1.0 | 0 | 0 |
| 417 | temporal | after | 372 | 17.2 | 25.5 | 0.919 | 0.858 | 1.0 | 0 | 0 |
| 417 | hybrid | after | 372 | 54.6 | 312.1 | 0.898 | 0.68 | 1.0 | 0 | 0 |
| 3859 | graph | before | 381 | 119.7 | 415.5 | 0.934 | 0.9 | 0.978 | 0 | 0 |
| 3859 | graph | after | 381 | 136.1 | 401.7 | 0.934 | 0.895 | 0.978 | 0 | 0 |
| 3859 | vector | before | 381 | 64.8 | 126.1 | 0.774 | 0.496 | 1.0 | 0 | 0 |
| 3859 | vector | after | 381 | 53.0 | 91.3 | 0.774 | 0.496 | 1.0 | 0 | 0 |
| 3859 | bm25 | before | 381 | 18.0 | 72.4 | 0.741 | 0.567 | 0.971 | 0 | 0 |
| 3859 | bm25 | after | 381 | 11.4 | 32.2 | 0.741 | 0.562 | 0.971 | 0 | 0 |
| 3859 | temporal | before | 381 | 98.6 | 154.5 | 0.81 | 0.811 | 1.0 | 0 | 0 |
| 3859 | temporal | after | 381 | 74.1 | 97.3 | 0.808 | 0.806 | 1.0 | 0 | 0 |
| 3859 | hybrid | before | 381 | 160.4 | 418.9 | 0.76 | 0.475 | 1.0 | 0 | 0 |
| 3859 | hybrid | after | 381 | 157.0 | 463.1 | 0.765 | 0.504 | 1.0 | 0 | 0 |
| 20355 | graph | before | 380 | 314.4 | 1213.7 | 0.911 | 0.884 | 0.976 | 0 | 0 |
| 20355 | graph | after | 380 | 361.8 | 1349.0 | 0.916 | 0.884 | 0.976 | 0 | 0 |
| 20355 | vector | before | 380 | 27.9 | 169.0 | 0.575 | 0.397 | 1.0 | 0 | 0 |
| 20355 | vector | after | 380 | 121.2 | 205.8 | 0.614 | 0.424 | 1.0 | 0 | 0 |
| 20355 | bm25 | before | 380 | 10.9 | 47.5 | 0.67 | 0.516 | 0.97 | 0 | 0 |
| 20355 | bm25 | after | 380 | 10.2 | 35.1 | 0.657 | 0.513 | 0.97 | 0 | 0 |
| 20355 | temporal | before | 6 | 57.0 | 189.0 | 1.0 | 1.0 | 1.0 | 0 | 0 |
| 20355 | temporal | after | 380 | 137.9 | 220.8 | 0.808 | 0.789 | 1.0 | 0 | 0 |
| 20355 | hybrid | after | 380 | 24.2 | 152.0 | 0.609 | 0.432 | 1.0 | 0 | 0 |

**Failures (reported, not retried):** before `temporal` failed at S417 after 67/372 rows and at S20355 after 6/380 rows
with Neo4j `MemoryPoolOutOfMemoryError` (1 GiB transaction memory under the preregistered heap): the post-filtered
full-text widening collected up to the whole 82k index in one transaction; before `hybrid` was therefore not reached at
S417 / S20355. After code completed every retriever at every size.

**Criteria** (C1 0 violations / leaks; C2 fill >= before - 0.01; C3 recall@10 and hit@1 >= before - 0.02):
| facts | retriever | C1 | C2 | C3 | delta fill / recall@10 / hit@1 |
|---|---|---|---|---|---|
| 417 | graph | pass | pass | pass | -0.003 / 0.0 / 0.0 |
| 417 | vector | pass | pass | pass | 0.0 / 0.0 / 0.0 |
| 417 | bm25 | pass | pass | pass | 0.0 / 0.003 / 0.011 |
| 417 | temporal | pass | n/a (before run failed: 67 of 372 rows) | n/a (before run failed: 67 of 372 rows) | - / - / - |
| 417 | hybrid | pass | n/a (before run failed: 0 of 372 rows) | n/a (before run failed: 0 of 372 rows) | - / - / - |
| 3859 | graph | pass | pass | pass | 0.0 / 0.0 / -0.005 |
| 3859 | vector | pass | pass | pass | 0.0 / 0.0 / 0.0 |
| 3859 | bm25 | pass | pass | pass | 0.0 / 0.0 / -0.005 |
| 3859 | temporal | pass | pass | pass | 0.0 / -0.001 / -0.005 |
| 3859 | hybrid | pass | pass | pass | 0.0 / 0.005 / 0.029 |
| 20355 | graph | pass | pass | pass | 0.0 / 0.005 / 0.0 |
| 20355 | vector | pass | pass | pass | 0.0 / 0.039 / 0.026 |
| 20355 | bm25 | pass | pass | pass | 0.0 / -0.013 / -0.003 |
| 20355 | temporal | pass | n/a (before run failed: 6 of 380 rows) | n/a (before run failed: 6 of 380 rows) | - / - / - |
| 20355 | hybrid | pass | n/a (before run failed: 0 of 380 rows) | n/a (before run failed: 0 of 380 rows) | - / - / - |

C4 (no namespace post-filter in agent-used retrievers on 5.26): code audit above + tests; exception n4j_hybrid vector
leg. C5: pass (tests above). C6: see the external suite record.

**Interpretation**
- Wins: full-text tails (S417 bm25 p95 78.6 -> 12.6 ms; S3859 72.4 -> 32.2) and no transaction blow-ups; temporal at
  S3859 p50 98.6 -> 74.1, p95 154.5 -> 97.3; GraphRAG at the small-share S417 p50 82.5 -> 42.7, p95 125.4 -> 67.7.
- Costs: vector at S20355 is now an exact scan of a 40.7k namespace: p50 27.9 -> 121.2 ms, p95 169.0 -> 205.8 (recall@10
  0.575 -> 0.614 because ANN missed eligible facts). GraphRAG medians at S3859 / S20355 are slightly slower
  (119.7 -> 136.1, 314.4 -> 361.8 ms), p95 about equal (415 -> 402, 1214 -> 1349).
- GraphRAG at scale is dominated by the walk, not by seeding (diagnostic, not preregistered,
  `latency/graphrag_profile_20355_after.json`, 57 queries, default filter): seed linking p50 26 ms, `_prepare` (loading
  every fact version of the seeds and neighbours) p50 586 / p95 1080 ms, ~8.8k facts loaded per query (p95 12.7k).
  Pre-filtering cannot fix that; a bounded walk (current facts plus top-n history by similarity, consolidated in one
  Cypher query) is the next change.

**Proposed acceptance targets for Dhruv (proposal only, not decided):** on the Spark, Neo4j 5.26, ~80k-fact shared
index, 0 filter violations / privileged leaks in every case:
- filtered vector / full-text / temporal p95 <= 250 ms at a >= 20k-fact namespace and <= 100 ms at 3.9k
  (after: met except temporal at 3.9k p95 97 ms just inside; vector 20k 206 ms);
- GraphRAG p95 <= 300 ms at 3.9k and <= 600 ms at >= 20k, recall@10 non-inferior within 0.02 (after: NOT met, 402 and
  1349 ms; needs the bounded walk);
- alternatively for vector at >= 20k: move the store to Neo4j >= 2026.01 for in-index filtered ANN (functionally
  verified in #61; latency at this scale not measured here).

## Not done / open
- GraphRAG walk consolidation (the latency target above); n4j_hybrid vector leg on 5.26; latency on Neo4j 2026.x;
  Qwen3-Embedding (optional, skipped: model download + full re-embedding is not cheap); MemoryFilter predicates still
  applied after the namespace pre-filter (widened within the namespace).
- Production migration: first `ensure_schema` on an existing DB drops and recreates the two full-text indexes and
  backfills `ns_tok` (one-off re-index; not run against :7687).
- Checkpoints: the robot runtime uses them by default; resume semantics are per step attempt; no hardware.
