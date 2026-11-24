# Issue #11 completion: preregistration (memory workstream), 2026-11-12 18:10 PT

Committed BEFORE any latency or quality measurement for this package. Branch `integration/memory-issue11` from main
`6bc71cc53e32c85b645a0a81c3c7bdb3c47cb533`. Nothing here enables execution; no hardware, no Isaac, no :7687.

## Scope (issue #11 items)
1. Filtered vector / full-text search: audit what #61 (merged 57ae463) does on main; replace every remaining
   post-filter-by-namespace path that agents use with a pre-filtered query; tests.
2. Durable LangGraph agent checkpoints wired into RobotRuntime / RobotAgent so retry / escalation state survives a
   process restart; real-process restart test; task semantics unchanged; nothing enabled.
3. Latency at scale: datasets below, median / p95 for GraphRAG and the filtered paths, before (main 6bc71cc library
   code) vs after (this branch), same harness, same DB build; propose (not decide) an acceptance target.
4. Separate, only if trivial: D1 (`MemoryGraph.assert_fact` omitted source defaults to 'perception').

## Datasets (fixed now)
LabWorld seed 0 (crossbot/bench/labworld.py), canvas namespace `bench:canvas` = LabWorld facts + a privileged_sim twin
of every fact (as in #61), plus distractor namespaces (other seeds / copies) sharing the same indexes, so the
shared Fact vector index holds about 80,000 embedded facts in every build:

| id | LabWorld (minutes, distractor items) | LabWorld facts | canvas share of index |
|---|---|---|---|
| S417 | (240, 40) | 417 | 0.01 |
| S3859 | (2880, 120) | 3,859 | 0.10 |
| S20355 | (16000, 120) | 20,355 (>= 20k) | 0.50 |

Queries: `LabWorld.queries(per_type=8, seed=0)`; filter kinds none, default, asof, robot, type, region, window,
combo (definitions in tools/memory/filtered_retrieval_bench.py). Server: Neo4j 5.26.33 community (the production image)
in the disposable `crossbot-neo4j-test-memory` container on :7690, heap 1500m, page cache 768m, tmpfs 4g. Embedder
BAAI/bge-small-en-v1.5 (fastembed). Python under systemd-run MemoryMax=4G, MemorySwapMax=0, CPUQuota=400%.

## Protocol
- One build per dataset with MAIN code; then `measure` with main library code (before), then with this branch
  (after; its schema migration runs on that same DB). Same harness file for both (the branch's bench tool, copied
  into an untracked main checkout; its sha256 is recorded). Warm-up 5 queries per retriever, not recorded.
- Retrievers: n4j_graphrag (graph), n4j_dense (vector, default mode), n4j_bm25 (bm25), n4j_temporal (temporal, RRF of
  bm25 + dense), n4j_hybrid (official neo4j-graphrag HybridCypherRetriever). Each filtered in Neo4j ('filtered') and
  the naive baseline ('post': unfiltered top 10 filtered in Python).
- Reported per (dataset, retriever, kind, how): n, median and p95 latency (ms), recall@10, hit@1, fill, violations,
  privileged leaks, plus pooled-over-kinds median / p95 per (dataset, retriever, how).
- No retries, no parameter tuning after the first measurement; failed or aborted runs are reported as such.

## Pass / fail criteria for the code changes (decided now)
- C1 correctness: after, 'filtered' rows: 0 filter violations and 0 privileged leaks under every non-'none' kind,
  every dataset.
- C2 completeness: after, filtered fill >= before filtered fill - 0.01 per (dataset, retriever) pooled over kinds.
- C3 quality non-inferiority: after recall@10 and hit@1 >= before - 0.02 per (dataset, retriever) pooled over kinds,
  'filtered' rows. (GraphRAG seeding changes normalisation, so this is a real test, not a formality.)
- C4 pre-filter: in the after code, no retriever used by agents (dense, bm25, hybrid_rrf, temporal, graphrag) issues
  a namespace-unfiltered index query followed by a namespace post-filter on Neo4j 5.26; verified by tests on the
  query diagnostics (`last_search.mode`) and code audit. The official-library n4j_hybrid baseline is reported
  separately if it cannot be pre-filtered.
- C5 checkpoints: a real second OS process, after the first was killed mid-run, restores the retry counters and
  escalation from the SQLite checkpoint (fewer body executions than without the checkpoint; an escalated thread
  executes nothing); in-flight `act` nodes are never replayed; existing runtime tests unchanged.
- C6 full DB-backed suite on the exact pushed SHA: exit 0, effective endpoint :7690, 0 DB skips.
Latency: no pass/fail is preregistered; a target is PROPOSED for Dhruv after the before measurement only.
