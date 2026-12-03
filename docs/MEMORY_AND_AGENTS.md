# Memory, retrieval and agents

> **Current system.** The live robots run per-robot LangGraph teams (`crossbot/agents/team/`) described in [ARCHITECTURE.md](ARCHITECTURE.md) and [../crossbot/agents/team/CONTRACT.md](../crossbot/agents/team/CONTRACT.md). The memory layers, write gate and retrieval benchmark below are still in use; the single-agent loop in `crossbot/agent/` is the earlier design, kept for the benchmarks.

How Cross-Bot's robots remember, retrieve and act, which published work each part comes from, and how retrieval is
benchmarked. Code: `crossbot/`. Tests: `tests/test_crossbot.py`, `tests/test_memory_spatial.py`, `tests/test_memory_neo4j.py` (needs `tools/memory/neo4j_service.sh test-start`). Benchmark: `crossbot/bench/`, configs in `configs/bench/`.

## Architecture

```mermaid
flowchart TB
  subgraph R1["each robot (G1, bimanual xArm-7, Go2): same agent code"]
    LG["LangGraph agent<br/>observe -> retrieve -> plan -> act -> analyze -> remember"]
    LM[("local memory graph")]
    AC["AgentCanvas body graph<br/>request -> robot bridge -> perceive"]
    LG <--> LM
    LG -- "act / observe" --> AC
  end
  AC --> ROB["robot or Isaac twin<br/>(symbolic backend in tests)"]
  LM -- "push (world facts + body evidence)" --> CV[("shared canvas<br/>temporal memory graph + task ledger")]
  CV -- "GraphRAG retrieval<br/>capability-filtered view" --> LG
```

| Layer | What | Where |
|---|---|---|
| Agent loop | LangGraph `StateGraph`, identical for all robots; any LangGraph checkpointer can be passed to `build()` (no SQLite dependency) | `crossbot/agent/graph.py` |
| Body | One AgentCanvas graph per robot system; only the bridge node differs (`graph_diff` = adaptation cost) | `crossbot/bodies/agentcanvas_body.py` |
| Memory store | **Neo4j 5.26** property graph on the DGX Spark: reified temporal facts, HNSW vector + full-text indexes, cartesian-3d points (map frame); Python facade `MemoryGraph(store, namespace)` | `crossbot/memory/store_neo4j.py`, `graph.py` |
| Spatial memory | Map-frame observations (frame-checked, with covariance), per-sensor pose fusion (view bias does not average away), entity merge, relocation gate, located_in from region footprints, OCC4M-style possibly_moved | `crossbot/memory/spatial.py` |
| Layout priors | Coffee-lab semantic map imported as `source='layout'` facts and pose priors | `crossbot/memory/layout.py`, `tools/memory/load_coffee_lab.py` |
| Shared memory | Shared canvas: merge of all robots' facts, `locked` promotion rule, cross-body transfer verdicts, task ledger | `crossbot/memory/canvas.py` |
| Retrieval | GraphRAG (entity linking + time-aware graph walk + relation awareness), in Neo4j via `neo4j-graphrag` hybrid seed search + Cypher expansion; baselines BM25, dense, hybrid, temporal (in Neo4j and in-process) | `crossbot/retrieval/` |
| Visual evidence | MessyMem two-stage keyframe selection over the retrieved facts' evidence | `crossbot/memory/retriever.py`, `keyframes.py` |
| Learning from doing | MessyMem interaction analyzer (failed grasp vs locked, contents, outcomes) | `crossbot/memory/analyzer.py` |
| Interactive navigation | MessyNav affordance reasoner (can / should move), planner, VLM pointing + depth grounding | `crossbot/nav/` |
| Capabilities | Per-robot manifests written into prompts and used for transfer verdicts | `crossbot/robots/manifests.py` |

Diagram sources (Mermaid): `docs/diagrams/implementation_status.mmd` (done vs pending), `model.mmd` (one robot, components by paper), `paper_strategies.mmd` (paper -> strategy -> experiment E-Mem, E1-E9). The same diagrams are in the Google Doc review (2026-11-11 section).

## Storage: Neo4j graph memory (replaces the SQLite op log, 2026-11-11)

User requirement (2026-11-11 23:04): no SQLite; graph-based memory with vector search. The canonical store is
**Neo4j 5.26.33 Community** (Docker `neo4j:5.26.33-community`, arm64) on the DGX Spark. Every robot reads and writes
the same graph over Tailscale; `MemoryGraph` keeps an in-process mirror of its namespace for fast agent reads.

| | |
|---|---|
| Service | container `crossbot-neo4j`, restart unless-stopped, bolt `127.0.0.1:7687` and `100.104.2.79:7687` (Tailscale) only, browser `127.0.0.1:7474` only; heap 3 GB, page cache 2 GB; data `~/Dhruv/neo4j/data` |
| Credentials | generated into `~/.config/crossbot/neo4j.env` (Spark, 600) and copied to `~/.crossbot/neo4j.env` (laptop, user-only ACL); never in git or logs |
| Operations | `tools/memory/neo4j_service.sh start / stop / status / backup` (Community = offline dump, brief downtime) and `test-start / test-stop / test-status` (disposable tmpfs container for tests and benchmarks: **one per agent**, named by `CROSSBOT_NEO4J_TEST_NAME` on loopback port `CROSSBOT_NEO4J_TEST_PORT`, default `crossbot-neo4j-test` on 7688; `test-start` reuses a running container and never removes it; each agent stops only its own). Tests find it through `CROSSBOT_NEO4J_TEST_ENV` (credentials file written by `test-start`) and optional `CROSSBOT_NEO4J_TEST_URI` (`crossbot/memory/testdb.py`), and refuse port 7687 / the shared URI |
| Namespaces | `shared` (canvas + layout priors), `robot:<id>` (local memory), `bench:*` / `test:*` (the only ones `wipe_namespace` accepts) |
| Laptop check | `neo4j` driver from a user venv (`~/.crossbot/venv_neo4j`, not Isaac's Python): connect 0.07 s, median round trip 40 ms over the DERP relay, wrong password rejected, port 7474 not reachable |

### Schema

```mermaid
flowchart LR
  F[":Fact<br/>predicate, value / obj_json<br/>valid_from, valid_to, superseded_by<br/>observer, confidence, source<br/>scope, body, capability_context<br/>evidence, text, embedding"]
  S[":Entity:Object|Fixture|Door|Person|Place|Robot|Event|Task|Step|Keyframe<br/>id, label, aliases, attrs, text, embedding<br/>position point(cartesian-3d, map), pos_cov, extent<br/>n_obs, last_seen, pose_confidence, presence<br/>Place: footprint polygon, bbox, z_range"]
  O[":Entity (object of the fact)"]
  OB[":Observation<br/>robot, sensor, stamp, frame_id = map, source_frame<br/>position point, cov, orientation, extent<br/>label, score, track_id, identity_confidence, model"]
  PS[":PoseSegment<br/>closed pose history"]
  KF[":Keyframe"]
  F -- SUBJECT --> S
  F -- OBJECT --> O
  S -. "ON / INSIDE / LOCATED_IN / HELD_BY / SITTING_AT / CONNECTS / PART_OF / NEXT / TARGET<br/>{fact_id} current-state edges, same transaction" .-> O
  OB -- OF --> S
  OB -- EVIDENCE --> KF
  PS -- OF --> S
  LT[":LedgerTask"] -- HAS_STEP --> LS[":LedgerStep<br/>status, evidence, history"]
```

Constraints and indexes (created idempotently by `Neo4jStore.ensure_schema`): uniqueness on `(ns, id)` for Entity,
Fact, Observation, LedgerTask; range indexes on Fact `(ns, predicate)`, `(ns, valid_from)`, Entity `(ns, type)`,
Observation `(ns, stamp)`; point indexes on Entity and Observation `position`; full-text indexes
`crossbot_fact_text`, `crossbot_entity_text`; HNSW cosine vector indexes `crossbot_fact_vec`, `crossbot_entity_vec`,
`crossbot_keyframe_vec` (384 d, BAAI/bge-small-en-v1.5 via fastembed; model name and text hash stored per node, so
embeddings are recomputed only when a fact's text changes, e.g. when it is closed).

**Temporal semantics, enforced in one transaction.** `assert_fact` locks the subject node, reads its open facts and
applies `decide_assert` (the same function the in-memory graph uses): a functional predicate closes the previous
value (`valid_to`, `superseded_by`); the location group (`located_in, on, inside, held_by, sitting_at`) is mutually
exclusive; the same value re-observed extends the fact (evidence, `also_observed_by`); a late-arriving older value is
stored already closed (found by the 8-writer concurrency test: without it a subject could hold two current
locations). Current-state edges are created and deleted in the same transaction, so `MATCH (cup)-[:ON]->(x)` is
always the current answer and history stays in the reified facts.

### Spatial model

- **Frames.** Every stored position is in `map` (coffee lab: origin SW interior floor corner, +x east, +y north, z up,
  metres). `ingest_observation(obs, transform)` requires `Transform(parent='map', child=obs.frame_id)` for any other
  frame and raises `FrameError` otherwise; the transform's stamp must be within 0.1 s of the observation.
- **Observations.** The perception -> memory contract v1 (`spatial.ObjectObservation`, Firebase
  `pilot/interfaces/perceptionMemory`): robot, sensor, stamp, frame, position, mandatory covariance or std, optional
  orientation and extent, label, score, track id, global entity id + identity confidence, evidence ids, model. An
  identity below 0.5 confidence becomes a separate candidate entity; it is never merged silently.
- **Fusion.** Static-object update with full 3x3 covariance, `MemoryGraph(fusion="per_sensor")` by default. Views from
  one robot/sensor stream share that viewpoint's bias (visible-surface centroid, depth bias), so they are not independent:
  perception measured one cube collapsing to 1.1 mm sigma after 116 Kalman updates while the three cameras' means differ
  by 16.7 mm. Each stream keeps sufficient statistics (information-weighted mean, mean view-correlated covariance, mean
  independent covariance, n); a stream contributes `P_s = C_dependent + C_independent / n` and streams are fused as
  independent estimates. `ObjectObservation.independent_std` (scalar or per-axis, e.g. perception's
  `measurement_sigma_m`) declares the share of the covariance that does average down; without it the whole covariance
  is treated as view bias. Results are order-independent and clamped to `min_std_m` (3 mm). `fusion="kalman"` treats
  every view as independent. Streams persist on the Neo4j entity as `pos_streams` (JSON); older estimates without
  streams are read as one legacy stream. Relocation: a visible-surface centroid can sit anywhere on the object, so the
  chi-square gate (99.9 %, 3 dof) tests the innovation against `P + R + diag((extent_max/2)^2)` (largest observed size,
  a lower bound of the object) and the minimum move is `max(0.15 m, extent_max/2)`. A gate-failing observation is held
  as a relocation candidate (`pending`, persisted as `pos_pending`) and not fused; the move is committed when a second
  gate-failing observation agrees with it (one is enough if view evidence already marked the object `possibly_moved` or
  `missing`), and an observation at the old place discards the candidate. On commit the old estimate becomes a
  `:PoseSegment` and the old location fact is closed, both dated to the candidate's first sighting.
  Perception's Go2 v5 replay (`runs/perception/pilot_v5_go2_r`, 1,377 observations): before, 9 relocations, and two
  chairs ended at a single leg-only view 0.39 m from perception's estimate (ent_chair_0003 n=1, ent_chair_0010 n=30);
  after, 0 relocations and every entity within 1 mm of perception's own estimate.
  Replay of the real SAM 3 cube run (`runs/perception/xarm_demo_s5_r3`, 115 resolved views, 3 cameras): Kalman
  sigma 1.3 mm (xy error vs authored pose 3.1 mm); per-sensor sigma 7.9 mm (xy error 2.9 mm), identical under shuffled
  view order. Regression tests: `test_repeated_views_do_not_collapse_uncertainty`, `test_cross_view_bias_stays_consistent`,
  `test_independent_share_averages_down`, `test_fusion_is_order_independent`.
- **Entity merge.** `MemoryGraph.merge_entities(keep, retire, t)` is called when perception decides B is A. Identity:
  `B same_as A` fact and `SAME_AS` edge, `B.merged_into = A`, B's names become A's aliases, and later observations or
  views naming B are redirected to A (`canonical()`). Pose: B's sensor streams are pooled into A's (never a relocation),
  B's estimate is kept for history with status `merged` and excluded from views, `nearest`, `entities_in` and the Neo4j
  point queries, so it never goes `missing`. Facts: B's open functional facts are closed; values A lacks move to A with
  `transferred_from`; open relations pointing at B are re-asserted to A with `repointed_from`. Idempotent; nothing is
  deleted.
- **Dynamic entities (people).** Entities whose type is in `MemoryGraph(dynamic_types=("person",))` are tracked, not
  fused: the pose is the information-weighted mean of the observations from the last `track_window_s` (2.5 s), and its
  covariance is their average, so it never shrinks with view count. A gate failure (same size-aware gate) is a move at
  once, dated to that observation, with no confirmation hold. They never become `possibly_moved`/`missing`. Two
  consecutive in-view misses, or `stale_after_s` (10 s) without an observation (`refresh_dynamic(now)`, also run on every
  view), make them `last_seen`: a `presence last_seen` fact carrying the age and position, while the pose stays where they
  were last seen. `last_seen_age(eid, now)` gives the age. Re-detection asserts `presence confirmed`. Perception passes
  `ingest_observation(..., entity_type="person")`; an existing generic `object` entity is upgraded. A merge keeps the
  newer sighting. Seated vs standing is not modelled: perception's centroid is the visible legs, 0.1-0.35 m in front of
  the seat. Window persisted as `pos_recent`. Go2 v5 replay: 7 people, 0 relocations, last-window positions 0-13 cm from
  perception's long-run means (expected: these are deliberately not long-run), sigma 4-25 cm.
- **Regions.** Places carry polygon footprints; `located_in` is the smallest region containing the fused position,
  asserted only when it contradicts the current containment chain or after a relocation (a cup on a tray keeps
  `on tray`). Queries: `nearest(position)` = Cypher `point.distance` over the point index; `entities_in(region)` =
  `point.withinBBox` prefilter + polygon test.
- **Negative evidence (OCC4M-style).** `ingest_view(ViewObservation)` (camera pose, FOV, range, seen and occluded
  ids): an estimate inside the frustum that was neither detected nor occluded loses confidence (x0.5 per miss):
  `presence = possibly_moved`, then `missing` below 0.2, written as facts by the observing robot (cross-robot). A
  later detection sets `presence = confirmed`. Depth occlusion is the perception side's job.
- **Layout priors.** `tools/memory/load_coffee_lab.py` reads the semantic map at run time into `shared` with
  `source='layout'`, confidence 0.6 (0.5 where a door's far side is inferred: the map has no "leads to" field, so
  storage/fire-exit/corridor come from door labels and the main entrance -> corridor from the user's photo). Poses are
  priors (`presence = layout`, `n_obs = 0`) replaced by the first real observation. People are not imported.

Example (live store, 2026-11-11): *where is the tray pickup and which door leads to the corridor?*

```cypher
MATCH (tp:Entity {ns:'shared', id:'tray_pickup'})-[:LOCATED_IN]->(area:Place)
MATCH (d:Door {ns:'shared'})-[:CONNECTS]->(:Place {ns:'shared', id:'corridor'})
RETURN tp.label, tp.position, area.id, d.id, d.position, point.distance(tp.position, d.position) AS dist ORDER BY dist
```
```
tray pickup spot  (5.40, 10.98, 0.90)  coffee_station  side_door      (6.706, 6.40, 1.067)  4.77 m  source layout, conf 0.5
tray pickup spot  (5.40, 10.98, 0.90)  coffee_station  main_entrance  (1.45, 0.00, 1.067)  11.67 m source layout, conf 0.5
```

### Event memory and task handover (`crossbot/memory/events.py`, issue #47)

Each robot runs its own agent system. Robots share only the memory canvas (objects, map) and this event memory. There
is no central planner, allocator or sequencer: `EventLog` persists events and enforces the handover state machine
atomically, and each robot's own runtime (architecture workstream, `crossbot/runtime/**`) decides what to do. The task
payload is opaque to the store; its envelope (`crossbot.handover/v1`) and per-pack kinds belong to the architecture
workstream and can be enforced with `EventLog(validator=...)`.

- **Storage.** It reuses the canvas namespace in Neo4j, with no parallel store. The task is the existing `:LedgerTask`
  node with handover fields: `status, task_kind, recipient, required_capabilities, created_by, claimed_by, claim_token,
  lease_until, version, rejected_by, expires_at, payload_json, supersedes`. The task links to its events through
  `-[:HAS_EVENT]->(:TaskEvent {seq, kind, producer, stamp, payload_json, evidence, refs, causes, to_agents, broadcast,
  text})`. Other edges: `(:TaskEvent)-[:CAUSED_BY]->(:TaskEvent)`, `(:TaskEvent)-[:ABOUT]->(:Entity)` and
  `(:LedgerTask)-[:SUPERSEDES]->(:LedgerTask)`. A per-namespace `(:EventCounter)` holds the sequence.
- **State machine.**
  - Happy path: `offered -claim-> claimed -accept-> accepted -progress-> in_progress -complete|fail-> completed|failed`.
    `accept` must carry the preconditions the claimant re-verified, for example `{preconditions_checked: [{atom,
    fact_ids, age_s}], checked_at}`. `complete` requires evidence ids.
  - `release` and lease expiry return the task to `offered`, and the claim token changes.
  - Reject by a fixed recipient makes the task `rejected`. Reject on a capability-addressed task leaves it `offered`,
    and it is no longer offered to that robot.
  - `update` is allowed only while `offered`. Otherwise the producer cancels and re-offers with `supersedes`.
  - Expiry produces `expired`, and the producer can `cancel`.
  - Only the current claimant with the current token can move an active task, so the producer can never complete the
    recipient's work. Leases and expiry use Neo4j `timestamp()`, never robot clocks.
- **Delivery.**
  - Event ids are idempotent: a duplicate submit returns the stored result.
  - Claims are atomic. A repeated claim by the holder returns its token, which allows restart recovery.
  - Sequence numbers are allocated under one counter lock inside the writing transaction. They become visible in order,
    so a cursor never skips an event.
  - Delivery is at least once. `poll(agent, capabilities, after_seq)` returns events addressed to the agent, events on
    tasks it produced, and broadcasts it is capable of.
  - `LocalCursor` (a robot-local JSON file) and `EventConsumer` dedupe by event id and mark an event only after the
    handler returns.
  - `publish(kind, ...)` stores notification events (`cup_ready`, `tray_ready`, `delivered`) on the same sequence
    without changing task state.
  - Notifier callbacks are wake-up hints only; integration carries them on a ROS topic.
- **Freshness.** Re-observing an open functional fact extends it and records `capability_context.last_confirmed`.
  Readers judge freshness by `max(valid_from, last_confirmed)`.
- **Tests.** `tests/test_memory_events.py` covers:
  - typed refusals that write nothing;
  - out-of-order and stale-token transitions;
  - duplicate delivery;
  - eight concurrent claimants with one winner, both in memory and on Neo4j;
  - lease expiry, takeover and fencing;
  - targeted versus capability-addressed reject;
  - expiry, cancel and supersede;
  - notices and audiences;
  - a dense, ordered sequence under concurrent writers;
  - separate OS processes on Neo4j, where the producer exits and the recipient crashes mid-stream and restarts, with
    every task completed exactly once.

### Retrieval pipeline on Neo4j (`crossbot/retrieval/neo4j_retrievers.py`)

```mermaid
flowchart LR
  Q[query] --> E[bge-small embedding] & L[stop-word tokens, Lucene-escaped]
  E & L --> H["neo4j-graphrag HybridCypherRetriever<br/>entity vector + full-text index, ns filter"]
  H --> SL["seed linking: 0.55 hybrid + 0.30 cosine + name mention"]
  SL --> C["Cypher expansion: facts of seeds (in + out), quantified-path containment chain,<br/>relational neighbours, NEXT chains; vector.similarity.cosine per fact"]
  C --> RK["relation-aware x time-aware rerank<br/>(as-of time, previous version, events)"]
  RK --> TOP["top-k facts + provenance"]
```

Baselines on the same stored data: `n4j_bm25` (Lucene BM25 full-text), `n4j_dense` (HNSW), `n4j_hybrid`
(neo4j-graphrag HybridCypherRetriever, naive max-normalised fusion), `n4j_hybrid_rrf`, `n4j_temporal`.

**Filtered retrieval (issue #11).** Every Neo4j retriever takes a `MemoryFilter` (`crossbot/memory/filters.py`):

```python
from crossbot.memory.filters import MemoryFilter
r = REGISTRY["n4j_graphrag"](); r.index(MemoryGraph(store, "shared"))
r.search("where is the white cup", t_now, 10)                                   # default: privileged_sim excluded
r.search(q, t_now, 10, filters=MemoryFilter(robots=["g1"], entity_types=["object"], regions=["kitchen"],
                                            t_from=t_now - 600, t_to=t_now))
r.search(q, t_now, 10, filters=MemoryFilter(as_of=t))                           # facts current at t only
r.search(q, t_now, 10, filters=MemoryFilter.deployment())                       # REQUIRED for anything acting in deployment
MemoryFilter.including_privileged()                                             # labelled privileged evaluation only
```

`MemoryFilter.deployment()` admits measured sources only (perception, interaction, affordance) and denies
privileged_sim, layout and unknown (a missing source is `unknown`, never perception); `promotion` and `user` are
explicit opt-ins. The default `MemoryFilter()` is the research profile and still returns authored layout facts.

Robots, time window / `as_of` and sources are the *evidence* scope (facts and observations outside it are invisible:
not returned, not walked, not used for region membership); entity types and regions are the *result* scope. Region
membership at one instant (as_of, else window end, else now) = location-fact chains current then + the latest
qualifying :Observation inside a footprint polygon (`Neo4jStore.region_members`). Authored region outlines define
regions; authored object poses never count as being in one. Results,
latency and limits: [docs/results/filtered_retrieval_2026-11-12.md](results/filtered_retrieval_2026-11-12.md).

### Result on Neo4j (2026-11-11 23:38, DGX Spark, code c2b9b58 + the `--store` runner committed in 85fbf82, held-out seeds 10-12, 324 questions x 2 wordings)

Each world was imported into Neo4j and **reloaded from Neo4j**; the in-process retrievers then ran on the reloaded
graph. No retriever was tuned on these seeds (the Neo4j seed linker was checked on development seed 1 only).

| retriever | hit@1 template / paraphrase | MRR | stale above gold | latency mean / p95 |
|---|---|---|---|---|
| BM25 in-process / **Neo4j full-text** | 0.438 / 0.426 · **0.494 / 0.481** | 0.629 / 0.620 · 0.657 / 0.653 | 0.421 · 0.372 | 0.04 ms · 2.9 ms / 5.3 ms |
| dense in-process / **Neo4j HNSW** | 0.506 / 0.528 · **0.488 / 0.528** | 0.683 / 0.693 · 0.673 / 0.691 | 0.432 · 0.453 | 17 ms · 3.4 ms / 5 ms |
| hybrid RRF in-process / Neo4j RRF | 0.494 / 0.472 · 0.537 / 0.534 | 0.679 / 0.662 · 0.704 / 0.699 | 0.428 · 0.393 | 0.2 ms · 10 ms / 14 ms |
| neo4j-graphrag HybridCypherRetriever (naive) | 0.463 / 0.469 | 0.657 / 0.654 | 0.435 | 4.2 ms / 6 ms |
| temporal rerank in-process / Neo4j | 0.858 / 0.781 · 0.870 / 0.799 | 0.898 / 0.824 · 0.903 / 0.837 | 0.000 / 0.056 both | 0.1 ms · 10 ms / 14 ms |
| GraphRAG without time, in-process / Neo4j | 0.525 / 0.525 · 0.525 / 0.525 | 0.728 · 0.728 | 0.481 · 0.477 | 0.4 ms · 40 ms / 57 ms |
| **GraphRAG time-aware, in-process / Neo4j** | 0.957 / 0.901 · **0.954 / 0.901** | 0.975 / 0.925 · **0.973 / 0.924** | 0.000 / 0.056 both | 0.4 ms · **40 ms / 57 ms** |

The in-process retrievers on the Neo4j-reloaded graph reproduce the earlier result (fd89a21) exactly, except BM25
template hit@1 0.441 -> 0.438 (one question; tie order). Neo4j GraphRAG differs from the reference by one template
question (seed linking uses the hybrid index score instead of in-process IDF overlap).

**Scale** (`configs/bench/scale.yaml`, seed 0, template wording, 2026-11-11 23:41):

| facts | GraphRAG in-process hit@1 / median latency | Neo4j GraphRAG hit@1 / median / p95 latency | Neo4j temporal hit@1 / median |
|---|---|---|---|
| 417 | 0.953 / 0.4 ms | 0.944 / 41 ms / 58 ms | 0.822 / 9.5 ms |
| 1,343 | 0.741 / 0.9 ms | 0.741 / 65 ms / 106 ms | 0.634 / 10.5 ms |
| 3,859 | 0.856 / 7.9 ms | 0.856 / 151 ms / 314 ms | 0.802 / 15 ms |

Run commands:

```bash
export CROSSBOT_NEO4J_TEST_NAME=crossbot-neo4j-test-memory CROSSBOT_NEO4J_TEST_PORT=7690   # your own container
tools/memory/neo4j_service.sh test-start      # prints CROSSBOT_NEO4J_TEST_ENV=...; export it for tests
.venv_crossbot/bin/python -m crossbot.bench.run --config configs/bench/heldout.yaml --store ~/.config/crossbot/neo4j-test.env \
  --retrievers bm25,dense,hybrid,temporal,graphrag_notemporal,graphrag,n4j_bm25,n4j_dense,n4j_hybrid,n4j_hybrid_rrf,n4j_temporal,n4j_graphrag_notemporal,n4j_graphrag --name neo4j
.venv_crossbot/bin/python -m pytest -q tests/test_memory_neo4j.py tests/test_memory_spatial.py tests/test_crossbot.py
```
Summaries: `docs/results/bench_heldout_neo4j_2026-11-11.md`, `docs/results/bench_scale_neo4j_2026-11-11.md`.

### Limits of the Neo4j memory (read before citing)

- **Latency.** Neo4j GraphRAG issues 4-6 Cypher queries per question: 40 ms median on 400-fact worlds, 151 ms median /
  314 ms p95 on 3.9k facts, measured on the Spark under load from other jobs; from the laptop add about 40 ms per
  query round trip (DERP relay). Hub entities (rooms) pull every historical fact that points at them. Next steps:
  push the walk into one Cypher query, prefilter incoming facts by validity at the walk time, cap hub fan-out.
- **Namespace pre-filtering (#11 completion).** Every agent-used query is restricted to its namespace before ranking:
  full-text through the namespace token `ns_tok` inside the Lucene query, vector through in-index `SEARCH ... WHERE
  n.ns` on Neo4j >= 2026.01 or an exact scan of the namespace on 5.26, GraphRAG seeds through both. The
  `MemoryFilter` predicates (robot, type, region, time, source) are applied after, widened within the namespace until k
  pass. Only the official-library `n4j_hybrid` baseline keeps a namespace post-filter on its vector leg (5.26 cannot
  filter `db.index.vector.queryNodes`). Latency before/after at 417 / 3.9k / 20k facts:
  [docs/evidence/issue11_20261112/REPORT.md](evidence/issue11_20261112/REPORT.md).
- **Durable agent checkpoints (#11).** `RobotRuntime` gives its LangGraph agents a robot-local SQLite checkpointer
  (`state_dir/<robot>/agent_checkpoints.sqlite`, official `SqliteSaver`, WAL, synchronous durability). One thread per
  step attempt (robot | task | claim token | step | agent). After a process restart the same attempt continues its
  retry counters, history and escalation: an escalated attempt executes nothing, and a node that was in flight (e.g.
  `act`) is never replayed outside the guard. New claims or steps start fresh, so task semantics are unchanged.
- **Mirror.** `MemoryGraph` keeps an in-process mirror; another process's writes appear after `reload()` (the store
  is consistent; the mirror can be stale). Writes always go through Neo4j transactions.
- **Not verified end to end:** live perception (Isaac sensors -> SAM3 -> map-frame observations -> memory) is a later
  integration step owned by the perception workstream; spatial tests use synthetic observations. Real association
  errors (duplicate tracks, wrong identities) are not exercised.
- **Layout priors** are a placeholder arrangement authored by the coffee_env workstream; door far sides are partly
  inferred (see above). Fusion assumes static objects between observations; no motion model for carried objects.
- Neo4j Community is GPLv3 (server image run unmodified); see `NOTICE.md`.

## Where each idea comes from, and what we changed

| Source | Taken | Changed for several robots |
|---|---|---|
| **MessyMem** (Banwasi et al., arXiv 2609.15976, CC BY 4.0) | node/property format, interaction analyzer prompt and schema (task_success, failure_reason, property_updates, contents_updates), keyframe triggers and metadata, two-stage retrieval prompts, closed-loop planner (execute first step, replan) | facts keep **history** (validity intervals) instead of overwriting; every fact has an **observer robot**; body-dependent properties (pickable, pushable, accessible, failed open) are **body-conditioned evidence**, never world facts; `locked` becomes a world fact only by a promotion rule (force above the door's opening force, or two different bodies failed with contact); identities are kept across tasks |
| **MessyNav** (Llontop et al., arXiv 2611.07417, CC BY 4.0) | two-question affordance prompt (can / should), "objects that function together", interactive-navigation planner, pointing prompt, depth deprojection | robot limits come from each robot's **manifest**; a robot without an arm (Go2) can never be labelled able to move objects (enforced in code, not only in the prompt) and gets `request_help`; affordance labels are stored as that robot's body-conditioned facts |
| **AgentCanvas** (Zhou et al., arXiv 2606.30111, Apache-2.0, commit 086e119) | typed node graph, the robot/simulator as a node, graph JSON as the artifact | one body graph per robot system; the reasoning graph (LangGraph) is held fixed, so the body-graph diff is a concrete adaptation cost |
| **LangGraph** | `StateGraph`, conditional routing, checkpointers | the per-robot agent loop |
| **GraphRAG** (idea) | retrieve by linking the query to graph entities and expanding along relations | robot memory is already a graph, so retrieval walks it directly (no document chunking or community summaries) and is time-aware |

## What go2_ros (branches teach_repair, exploer_plus) had and lacked

It had a real world-memory layer (rooms, objects, facts in JSONL plus a Kuzu graph, confidence-based promotion, name
de-duplication), periodic VLM checkpoints, frontier and object explorers, Nav2 integration and LangGraph supervisors.
It lacked the mechanisms that make MessyMem and MessyNav work: no interaction analyzer (failed actions never updated
memory), no keyframes or two-stage visual retrieval, no affordance stage, and promotion by confidence alone (a
body-dependent result could become a permanent world fact). Its Go2 Nav2 / frontier-exploration stack is a candidate
**Go2 bridge backend** for the body graph; its memory is replaced by the temporal graph here.

## Retrieval benchmark

**Data.** `crossbot/bench/labworld.py` simulates the lab minute by minute: people arrive, sit, move and leave;
objects move between surfaces and cabinets; doors open and close; G1 finds a locked door through a failed pull;
the xArm brews coffee and puts the cup on the tray; G1 carries the tray to a guest; G1 inspects cabinets. Each robot
records only what it observes and each change is observed with probability 0.9, so memory can be stale. Queries
are generated from the **memory** with gold fact ids: current location, location at a clock time, previous location,
which room (multi-hop), people, doors, cabinet contents, capability evidence, event order.

**Held-out protocol.** Retriever development used world seeds 0-2 and template wording. Reported numbers use seeds
10-12 (never inspected during development), scored on the template wording AND on a frozen set of paraphrases
written by an independent LLM (`data/bench/paraphrases_heldout.json`, gpt-5-mini, prompt stored in the file).

**Metrics.** hit@k (any correct evidence in the top k), recall@k (all required facts, e.g. every link of a multi-hop
chain), MRR, nDCG@10, **stale_above_gold** (a superseded version of the same fact outranks the correct one: the
temporal-consistency error), latency, context tokens. Outputs per run: config, environment (git revision, versions,
host), per-query JSONL, summary CSV and Markdown.

```bash
.venv_crossbot/bin/python -m crossbot.bench.run --config configs/bench/heldout.yaml --out results/bench
.venv_crossbot/bin/python -m crossbot.bench.paraphrase --config configs/bench/heldout.yaml --out data/bench/new.json   # new held-out wording
```

### Result (2026-11-11, DGX Spark, git fd89a21, seeds 10-12, 324 questions x 2 wordings)

| retriever | wording | hit@1 | recall@10 | MRR | stale above gold |
|---|---|---|---|---|---|
| BM25 | template / paraphrase | 0.441 / 0.426 | 0.740 / 0.734 | 0.630 / 0.620 | 0.421 / 0.425 |
| dense (bge-small) | template / paraphrase | 0.506 / 0.528 | 0.799 / 0.799 | 0.683 / 0.693 | 0.432 / 0.397 |
| hybrid (RRF) | template / paraphrase | 0.494 / 0.472 | 0.785 / 0.776 | 0.679 / 0.662 | 0.428 / 0.425 |
| hybrid + temporal rerank | template / paraphrase | 0.858 / 0.781 | 0.884 / 0.836 | 0.898 / 0.824 | 0.000 / 0.056 |
| GraphRAG without time | template / paraphrase | 0.525 / 0.525 | 0.981 / 0.979 | 0.728 / 0.730 | 0.481 / 0.470 |
| **GraphRAG (time-aware)** | template / paraphrase | **0.957 / 0.901** | **0.994 / 0.957** | **0.975 / 0.925** | **0.000 / 0.056** |

Reading: without time handling every method returns stale versions about 40-50% of the time; graph structure alone
lifts recall (multi-hop chains, events) but not the top answer; time-aware reranking fixes staleness; GraphRAG with
time is best on every question type. Full per-type table: `docs/results/bench_heldout_2026-11-11.md`.

**Limits (read before citing).**
- Synthetic, templated world written by the same author as the retrievers; GraphRAG uses the same graph schema the
  generator writes. Real perception noise (wrong labels, duplicate tracks, missed associations) is absent.
- Small memories (about 400 facts per world). Scale results (up to 3.9k facts) are in the Neo4j section above.
- Time intent is parsed by rules: paraphrases such as "prior to its last move" are missed (previous-location hit@1
  0.70 on paraphrases). Not patched against the held-out set; replace with a learned/LLM intent classifier and
  re-test on a NEW held-out set.
- Door and event-order questions are still weak for every method (n = 9 and 24).
- No end-to-end answer accuracy yet (retrieval only); a reader stage is the next metric.
- Reproducibility: GraphRAG and temporal results are identical across x86 (sandbox) and aarch64 (Spark); BM25/dense
  differ by up to about 1 point (float summation order, ONNX on different CPUs). Run with PYTHONHASHSEED=0 for
  identical tie-breaking on one machine.
