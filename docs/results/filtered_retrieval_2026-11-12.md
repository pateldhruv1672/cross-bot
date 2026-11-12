# Filtered retrieval on the Neo4j memory canvas (issue #11), 2026-11-12

> **Review round 1 (2026-11-12 04:30-04:45, commit 1ccc970)** changed provenance and region semantics; see
> "Provenance boundary and region evidence" below. Only the temporal rows at 3,859 facts could change (full-text cap)
> and were re-measured; every other number here is from the code before that commit and still applies.

Code: branch `memory/filtered-vector`. Benchmarks ran on commits 8f7cd11 (grid) and d27b1c8 (ANN->exact fallback
re-measure), rebased unchanged onto main 76ca8b2 as 78c26f7 / c046915. Server: Neo4j 5.26.33 Community, the memory
workstream's disposable container (127.0.0.1:7690) on the DGX Spark, while other workstreams' jobs ran (MemAvailable
20-35 GB). Full tables: [filtered_retrieval_2026-11-12_full.md](filtered_retrieval_2026-11-12_full.md). Raw rows:
`runs/memory/filtered_retrieval_20261112{,_fallback}/rows.jsonl` on the Spark worktree (not in git).

## What changed

- `crossbot/memory/filters.py`: `MemoryFilter(robots, entity_types, regions, t_from, t_to, as_of, sources,
  exclude_sources=('privileged_sim',))`. Evidence scope (robots, time, sources) and result scope (entity types,
  regions). **Default excludes `privileged_sim`** (simulator ground truth written by privileged backends);
  `MemoryFilter.including_privileged()` is the explicit opt-in for labelled privileged evaluation.
- Every Neo4j retriever takes `filters=` (constructor and per `search`): `n4j_dense`, `n4j_bm25`, `n4j_hybrid`
  (neo4j-graphrag `HybridCypherRetriever`, one retriever per filter predicate), `n4j_hybrid_rrf`, `n4j_temporal`,
  `n4j_graphrag` (walk never loads facts outside the evidence scope; result scope applied to what it returns).
- Region membership (`Neo4jStore.region_members`): the region entity, entities linked to it by a chain (1-5 hops)
  of location facts current at the reference time (as_of, else window end, else now) that pass the evidence filter,
  and entities whose latest qualifying :Observation at or before that time lies in the region's footprint polygon
  (review round 1; before, the current fused position was used, see below).
- `Neo4jStore.vector_search`: exact cosine over the namespace (+filter) for small namespaces, else HNSW candidates sized
  by the namespace's share of the label and widened until k survive; **one exact pass replaces further widening when
  a filtered page comes back short**; ANN candidates are re-scored exactly (index scores are quantized). On Neo4j
  >= 2026.01 the vector indexes declare `ns` filterable and the namespace filter runs inside the index
  (`SEARCH ... WHERE n.ns = $ns`; verified by the tests on a 2026.10 container, not benchmarked).
- Fixed: neo4j-graphrag hybrid widening stopped at the vector-index size although the full-text index can be larger
  (returned 1 of 10 on a clean database); single-property `ns` indexes (from the previous memory owner's work).

## Setup

`tools/memory/filtered_retrieval_bench.py` (`build`, `measure`, `report`; grid in `filtered_retrieval_grid.sh`).
Canvas `bench:canvas` = LabWorld seed 0 at the `configs/bench/scale.yaml` sizes (go2 / g1 / xarm7_bimanual observers,
perception / interaction / promotion sources, places, fixtures, doors, people, events over 4-48 simulated hours)
**plus a `privileged_sim` twin of every fact** (same subject, predicate, text, validity and embedding; observer
`isaac`), as in a simulator-evaluation canvas that holds both, plus distractor namespaces (other seeds) so the canvas is
~9-10 % of the embedded facts of the shared index. Queries: the LabWorld question set (current / previous / as-of
location, multi-hop room, person, door, contents, capability, event order; gold = the stored fact ids). For each query
and filter kind the gold set is the gold facts that pass the filter:

| kind | filter |
|---|---|
| none | `including_privileged()`: no filter at all |
| default | `MemoryFilter()`: privileged_sim excluded |
| asof | `as_of` = time in the question, else query time for present-tense questions |
| robot / type / region | observer / subject entity type / room of the first gold fact |
| window | `[valid_from, valid_to or now]` of the first gold fact |
| combo | robot + type + window |

`filtered` = filter applied by the retriever in Neo4j; `post` = naive baseline: the unfiltered retriever's top 10,
filtered afterwards in Python. Metrics per query: recall@10 and hit@1 (`crossbot.bench.metrics.per_query`), fill =
returned / min(10, eligible), violations (returned facts the filter rejects), privileged facts returned, temporal
consistency (share of returned facts valid at the question's reference time), vector exact-recall@10 against a
numpy top-10 over the eligible facts. Latency includes the query embedding (bge-small, CPU) and the driver round trips.
One run per size; GraphRAG at 3.9k was measured twice (p50 131.6 / 123.2 ms, p95 261.8 / 261.0 ms).

## Results: 3,859-fact world (canvas 7,718 facts with twins = 9.2 % of 84,342 indexed facts)

**Provenance.** Without the default exclusion every retriever returns ~5 privileged twins per query and the
twins displace the perceived gold facts:

| retriever | hit@1 none -> default | recall@10 none -> default | privileged facts / query none -> default |
|---|---|---|---|
| vector (n4j_dense) | 0.180 -> 0.297 | 0.572 -> 0.725 | 5.00 -> 0 |
| hybrid (neo4j-graphrag) | 0.153 -> 0.270 | 0.581 -> 0.739 | 4.93 -> 0 |
| graph (n4j_graphrag) | 0.009 -> 0.856 | 0.851 -> 0.856 | 5.08 -> 0 |
| temporal (n4j_temporal) | 0.441 -> 0.802 | 0.716 -> 0.734 | 4.96 -> 0 |

**Filters, in Neo4j vs post-filtering.** recall@10 / fill / latency p50, p95 ms. Violations were 0 in every cell of
every size (all retrievers, both modes).

| kind | vector filtered* | vector post | hybrid filtered | hybrid post | graph filtered | graph post | temporal filtered | temporal post |
|---|---|---|---|---|---|---|---|---|
| robot | 0.788 / 1.00 / 22, 41 | 0.595 / 0.33 / 20, 28 | 0.788 / 1.00 / 107, 201 | 0.604 / 0.33 / 27, 66 | 0.919 / 1.00 / 53, 117 | 0.851 / 0.30 / 242, 450 | 0.766 / 1.00 / 46, 61 | 0.752 / 0.29 / 71, 77 |
| type | 0.829 / 1.00 / 26, 30 | 0.644 / 0.49 / 25, 28 | 0.847 / 1.00 / 69, 113 | 0.653 / 0.45 / 27, 64 | 0.946 / 1.00 / 129, 255 | 0.856 / 0.35 / 238, 442 | 0.865 / 1.00 / 76, 109 | 0.815 / 0.40 / 72, 76 |
| region | 0.799 / 1.00 / 33, 49 | 0.629 / 0.49 / 25, 28 | 0.814 / 1.00 / 83, 192 | 0.629 / 0.48 / 27, 64 | 0.928 / 1.00 / 140, 260 | 0.923 / 0.41 / 245, 444 | 0.809 / 1.00 / 59, 108 | 0.784 / 0.30 / 71, 76 |
| window | 0.797 / 1.00 / 53, 61 | 0.572 / 0.16 / 21, 29 | 0.775 / 1.00 / 142, 189 | 0.581 / 0.19 / 27, 63 | 0.892 / 1.00 / 69, 146 | 0.851 / 0.41 / 245, 446 | 0.734 / 1.00 / 62, 80 | 0.716 / 0.42 / 70, 77 |
| asof | 0.744 / 1.00 / 43, 57 | 0.518 / 0.15 / 19, 28 | 0.714 / 1.00 / 170, 222 | 0.554 / 0.18 / 26, 64 | 0.881 / 1.00 / 66, 114 | 0.875 / 0.48 / 194, 421 | 0.720 / 1.00 / 63, 78 | 0.708 / 0.49 / 70, 76 |
| combo | 0.910 / 1.00 / 30, 44 | 0.640 / 0.13 / 19, 22 | 0.910 / 1.00 / 221, 893 | 0.649 / 0.12 / 27, 66 | 1.000 / 0.88 / 31, 88 | 0.856 / 0.18 / 231, 449 | 0.883 / 1.00 / 53, 142 | 0.811 / 0.19 / 71, 76 |
| default | 0.725 / 1.00 / 21, 28 | 0.572 / 0.50 / 20, 29 | 0.739 / 1.00 / 64, 110 | 0.581 / 0.51 / 27, 64 | 0.856 / 1.00 / 132, 262 | 0.851 / 0.49 / 241, 464 | 0.734 / 1.00 / 70, 78 | 0.716 / 0.50 / 72, 77 |

\* vector filtered from the re-measure with the ANN->exact fallback (c046915); before it, the selective filters cost
p50 / p95 113 / 545 ms (combo), 74 / 107 ms (asof), 26 / 98 ms (robot), 32 / 105 ms (region) with identical recall.
Post-filter latency for graph includes walking the privileged twins (they are not excluded there).

**Exact vs ANN (vector, forced modes, 3.9k).** default filter: exact 54 / 81 ms, ANN 28 / 35 ms; combo: exact 17 / 26 ms,
ANN 157 / 706 ms. Property predicates run before the cosine, so a selective filter makes the exact pass cheap and the
ANN widening expensive; the auto mode now takes the cheaper branch in both cases. Vector exact-recall@10 against numpy
was >= 0.994 in every filtered cell (exact mode 0.992-1.000: the twins share embeddings, so the 10th place ties).

**Temporal consistency** (share of returned facts valid at the question's reference time, 84 questions that have one):
none -> asof filter: vector 0.286 -> 1.000, hybrid 0.349 -> 1.000, graph 0.976 -> 1.000, temporal 0.980 -> 1.000.
The time-aware rerankers (graph, temporal) were already consistent; the filter makes plain vector / hybrid retrieval
time-consistent without a reranker.

**Smaller worlds** (full tables): at 417 facts all filtered retrievers fill 1.00 except graph (0.87-0.99 for
combo / robot / type / region); vector p50 4-11 ms, hybrid 12-32 ms, graph 20-35 ms, temporal 9-17 ms. At 1,343 facts
vector p50 13-23 ms after the fallback, hybrid 24-60 ms (p95 up to 314 ms for combo), graph 25-61 ms, temporal 13-25 ms.

## Namespace filtering alone (previous memory owner's grid, 2026-11-12 02:59-03:09, code = 765fb30)

Before = main d7b3363 (fixed x4 over-sample, then `WHERE ns`), after = namespace-aware search, same database states,
no privileged twins. 3,859 facts at 9.2 % of the index: dense recall@10 0.550 -> 0.725 (results returned per query
4.75 -> 10), hybrid 0.252 -> 0.739 (1.38 -> 10), BM25 0.491 -> 0.680 (4.41 -> 10), GraphRAG 0.847 -> 0.856. 1,343 facts at
1 %: dense 0.241 -> 0.759 (0.99 -> 10 returned), hybrid 0.170 -> 0.741. Raw rows: `runs/memory/filtered_search_20261112`.
(Its "after" dense latency, 22 ms at 3.9k, was the exact-only path that the cost-based choice above replaces.)

## Provenance boundary and region evidence (review round 1, commit 1ccc970)

- **Missing source = `unknown`**, in Cypher predicates and in the Python mirror (`Neo4jStore.to_fact`); it fails any
  allow-list that does not name it. Observations now store their source (always `perception`, enforced by
  `ObjectObservation.validate`); older Observation nodes without one count as `unknown`.
- **`MemoryFilter.deployment()`**: allow perception, interaction, affordance; deny privileged_sim, layout, unknown.
  Decisions: `promotion` (canvas-derived, e.g. a door promoted to locked after failed open attempts) is EXCLUDED
  because the promoted fact does not record its inputs' sources, so it could launder privileged or authored evidence;
  opt-in `deployment(allow_promotion=True)` only on a canvas with no privileged_sim / layout inputs. `user`
  (human-asserted) is excluded unless `allow_user=True`. Consumers that must use it: anything acting in deployment
  (RobotAgent retrievers in `crossbot/agent`, the runtime's `retriever_factory` on #58, fallback target lookup on
  #53). They are NOT wired yet: those callers live on unmerged branches or construct retrievers themselves.
  `MemoryFilter()` (default) remains the research / labelled-evaluation profile: it excludes only privileged_sim and
  DOES return authored `layout` facts (reviewer probe D, kept as documented behaviour; tested that deployment()
  does not).
- **Authored region outlines are allowed, authored object positions are not.** Footprints from `add_place` define a
  region (map annotation); a layout pose (`set_layout_pose`, `Entity.position` with `pose_source='layout'`) is never
  region evidence under any filter or time. Footprint membership uses only `:Observation` records that pass the
  evidence filter (observing robot, source), the latest one at or before the reference time; a historical query uses
  the view valid then.
- **One instant:** region membership is judged at as_of, else at the window end, else now; a subject that left the
  region during a window is not a member.
- `t=None` means now (open location facts, latest observation) in both Neo4j and the Python reference.
- Full-text search widens to the whole text index by default (no 50k cap) and reports `last_search["complete"]`.

**Benchmark impact.** LabWorld has no footprints, observations, layout or source-less facts, and the region answer
key never passes t=None, so only the full-text cap could change results: n4j_temporal at 3,859 facts (its BM25 leg asks
for 100 hits over an 84k index). Re-measured on 1ccc970 (canvas rebuilt by the same `build`; 04:35-04:37 PT):

| filter | before (8f7cd11) recall@10 / hit@1 / p50, p95 ms | after (1ccc970) |
|---|---|---|
| none | 0.716 / 0.441 / 72, 79 | 0.716 / 0.414 / 56, 63 |
| default | 0.734 / 0.802 / 70, 78 | 0.725 / 0.811 / 55, 58 |
| asof | 0.720 / 0.774 / 63, 78 | 0.720 / 0.786 / 48, 59 |
| robot | 0.766 / 0.793 / 46, 61 | 0.766 / 0.793 / 37, 50 |
| type | 0.865 / 0.811 / 76, 109 | 0.865 / 0.811 / 59, 110 |
| region | 0.809 / 0.907 / 59, 108 | 0.809 / 0.907 / 49, 85 |
| window | 0.734 / 0.766 / 62, 80 | 0.734 / 0.775 / 51, 64 |
| combo | 0.883 / 0.838 / 53, 142 | 0.883 / 0.838 / 40, 128 |

Fill 1.00 and 0 violations / privileged both times. The hit@1 differences (<= 0.03) also appear in `none`, where the
50k cap could not bind (its first page is ~4.4k), so they are within rebuild variance (HNSW insertion order), not an
effect of the change; latency was lower because the Spark was less loaded. Rows: `runs/memory/filtered_retrieval_20261112_r2`.

## Limits (read before citing)

- **neo4j-graphrag hybrid cannot filter inside its query.** It ranks the label globally and cuts to top_k before the
  retrieval query's filter, so a selective filter widens top_k towards the whole index: p50 64-221 ms, p95 up to
  893 ms at 3.9k facts in an 84k index. With filters prefer `n4j_hybrid_rrf` / `n4j_temporal` (filtered BM25 + filtered
  dense, p50 46-76 ms here). Neo4j 2026.x in-index filtering helps `vector_search` but not this library query.
- **GraphRAG is walk-local:** with combo filters it can return fewer than 10 (fill 0.88) because only facts near the
  seeds are candidates; recall was still the highest. Its unfiltered latency is unchanged (123-132 ms p50, 261 ms p95 at
  3.9k facts): the walk consolidation in the issue (one Cypher query, validity prefilter, hub fan-out cap) is NOT done.
- Synthetic LabWorld only; privileged twins duplicate the perceived facts' text (worst case for leakage). Real
  privileged facts from the runtime (#58, unmerged) carry `source='privileged_sim'`, which is what the default excludes.
  The benchmark has no layout facts, footprints, observations or real-scene data: it does not measure layout leakage
  (that is covered by tests, not benchmarked) or real-scene retrieval quality. `layout` facts are excluded by
  `MemoryFilter.deployment()`, not by the default.
- One seed per size, one run (graph twice); the Spark was shared. Latency includes the CPU query embedding.
- Durable LangGraph checkpoints and Qwen3-Embedding from issue #11 are not addressed here.

## Reproduce

```bash
export CROSSBOT_NEO4J_TEST_NAME=crossbot-neo4j-test-memory CROSSBOT_NEO4J_TEST_PORT=7690
tools/memory/neo4j_service.sh test-start      # export the printed CROSSBOT_NEO4J_TEST_ENV
OUT=runs/memory/filtered_retrieval_$(date +%Y%m%d) tools/memory/filtered_retrieval_grid.sh   # ~21 min on the Spark
python -m pytest -q tests/test_memory_filters.py tests/test_memory_filtered_search.py
```
