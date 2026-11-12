# Write-side provenance audit (follow-up 2, LOCAL integration), 2026-11-12

Branch `integration/memory-deploy-filter` (Spark `~/Dhruv/wt/memory-deploy-integration`), not pushed, no PR, no
comment; original branches untouched (#61 92fbe98, #58 521bfad, #53 f404f74). All gates OFF, no simulations.

## Result
- Commits: cb339ac (memory: absent source = unknown; scoped stale located_in close), ee07f91 (agent: privileged
  action outcomes), f5371cc (tests); this report is a docs-only commit on top.
- Final suite on **f5371cc, dirty=0**, own fresh disposable Neo4j :7690:
  `env -u PYTHONPATH .venv_crossbot/bin/python -m pytest -q -p no:cacheprovider tests envs` -> **664 passed, 4 skipped**
  (previous integration head 60ebd30: 656/4; plain merge 74b1a99: 633/4). Log: Spark
  `~/Dhruv/review-logs/memory-integration-full-f5371cc.log`. No existing test needed changes or relabelling.
- Mutation checks: restoring `source or "perception"` fails 4 of the 5 omitted-source / sync tests (the fifth, the
  unknown negated blocker, passes either way because blocks read the full graph); disabling the stale-location close
  fails both located_in tests.

## Source vs caller (production writers of facts)
| writer | provenance now | before |
|---|---|---|
| `MemoryGraph.assert_fact` (no `source`, None, '') | **unknown** | perception |
| `Fact` dataclass default | **unknown** | perception |
| `MemoryGraph.merge_entities` (same_as) default | **unknown**; caller states it | perception |
| `perception/memory_bridge` merges | perception (explicit) | default |
| `ingest_observation` presence / located_in, `ingest_view`, `mark_last_seen` | perception (explicit; only perception observations pass `ObjectObservation.validate`) | same |
| `add_place` part_of, `memory/layout.py` | layout (explicit) | same |
| `SharedCanvas._promote_locked` | promotion (explicit) | same |
| `SharedCanvas.push`, `merge_entities` re-pointing | copies the fact's own source | same, but omitted sources used to arrive as perception |
| `nav/affordance.record` | affordance (explicit) | same |
| `runtime GuardedBody.ingest` (#58) | privileged adapter -> privileged_sim; otherwise the observation's own source, missing -> refused | same |
| `RobotAgent.observe` | privileged adapter -> privileged_sim; else own source; else unknown | **perception by omission** (fixed in 337e94a) |
| `RobotAgent.analyze` body-reported effects | privileged adapter -> privileged_sim; else result source, else interaction | **interaction even for simulator outcomes** |
| `RobotAgent.analyze` did / target / outcome / next, `memory/analyzer.apply_analysis` | privileged adapter -> privileged_sim; else interaction | interaction |
| `RobotAgent` escalation event records | interaction (the agent's own action record, not world state) | same |
| `runtime fresh_effects` scratch graphs | backend provenance, untrusted ones only block | perception by omission (fixed in 337e94a) |
| `Neo4jStore.to_fact` (deserialised node without source) | unknown | unknown since #61 |
| `Neo4jStore.import_graph` / `assert_fact` | writes the fact's source as is | same |

Research / test fixtures that omit a source were NOT relabelled: they now carry `unknown`, which the default
(research) filter admits and `MemoryFilter.deployment()` refuses. 40 such writes in 9 files: `crossbot/bench/labworld.py`
(8; synthetic benchmark world, so the #61 benchmark rows are unaffected because they use the default filter),
tests/test_memory_neo4j.py 7, test_crossbot.py 6, test_memory_filters.py 6, test_decentralized_runtime.py 5,
test_memory_events.py 3, test_deployment_memory_integration.py 3 (deliberate), test_memory_filtered_search.py 1,
test_memory_spatial.py 1.

## Tests added (f5371cc)
- omitted / None / '' source -> unknown; deployment filter rejects it.
- runtime deployment, sitting_at written without a source: claimed, never accepted, **zero commands**.
- unknown `held_by(tray, go2)` (no source) still makes `not held_by` unsafe: reject, zero commands.
- local -> SharedCanvas push keeps unknown (deployment view empty); through Neo4j: pushed facts and a raw node without a
  source property reload as unknown; `n4j_dense` with deployment() returns nothing, default still does.
- action outcomes: privileged body -> every analyzed fact privileged_sim (even if the body labels it perception);
  unprivileged -> interaction.
- stale located_in (in-process and Neo4j-backed): coordinate-derived `located_in room_a` is closed when admitted views
  drift the fused position out of every region without a detected move (persisted); an authored located_in of another
  entity and a non-location fact stay; region membership then excludes the entity.

## Stale coordinate-derived located_in: scope and limits
Closed only when: the new observation passed `ingest_observation` (perception only), no move was detected, the fused
position lies outside every known region, and the open fact is `located_in` with `capability_context.from_coordinates`
whose region no longer contains the point. Not handled: hysteresis at region borders (an entity jittering on a boundary
alternates between a located_in and none); positions inside a different region still use the existing
consistency logic; located_in asserted by layout / interaction are never closed by this rule.

## Still open (not in this package)
Session binding (#62) blocks enablement; agent escalation records stay interaction; benchmark fixtures stay unknown;
integration branch unreviewed.
