# Deployment memory filter: consumer integration (LOCAL, unmerged), 2026-11-12

Branch `integration/memory-deploy-filter` (Spark worktree `~/Dhruv/wt/memory-deploy-integration`), **not pushed**,
no PR. Original PRs untouched: #61 memory @92fbe98 (draft), #58 runtime @521bfad (draft), #53 fallback @f404f74
(draft, already stacked on 521bfad). Gates: everything OFF, no hardware, no simulations; protocol fixtures only.

## Merge record
| step | SHA | result |
|---|---|---|
| base github/main | 76ca8b2 | |
| merge #61 92fbe98 | 07f853a | clean |
| merge #53 f404f74 (contains #58 521bfad) | 74b1a99 | clean |
| memory: filtered_view + bridge guard | 68be389 | |
| runtime/agent wiring | 337e94a | |
| fallback unknown-provenance refusal | 4b3cf6a | |
| tests | 60ebd30 | |

Suites (`env -u PYTHONPATH .venv_crossbot/bin/python -m pytest -q -p no:cacheprovider tests envs`, fresh disposable
Neo4j :7690, dirty=0): plain merge 74b1a99 **633 passed, 4 skipped**; integration head 60ebd30 **656 passed, 4 skipped**
(+23 new, none broken). Logs: Spark `~/Dhruv/review-logs/memory-integration-{baseline-74b1a99,full-60ebd30}.log`.
Patches for owner adoption: `~/Dhruv/review-logs/memory-integration-patches/0001-0004`. `git apply --check`: all four
apply to f404f74; 0001-0002 apply to 521bfad (0002 needs #61's filters.py at import time); only 0001 applies to 92fbe98.
Adoption order: #61, then #58 (+0001, 0002), then #53 (+0003, 0004).

## Actuation-facing memory lookups traced (deployment mode)
| lookup | before | now |
|---|---|---|
| RobotRuntime preconditions `check_atoms` (claim/accept) | full canvas | positive atoms: `filtered_view(canvas, deployment())`; negated atoms: full canvas |
| success check, emit conditions | full canvas | same split |
| effect checks after primary skill / LLM run (`effects_hold`) | full canvas | same split (negated effects block on any evidence) |
| navigation prerequisite `current(me, near)` (skip navigate) | full canvas | filtered view |
| `fresh_effects` (post-fallback verification from a NEW observation) | observed facts written as default `perception` | backend provenance kept; untrusted facts verify nothing, still block negations |
| RobotAgent planning retrieval (any retriever; in-process GraphRAG walk) + self state | full canvas | filtered view (walk sees only admitted facts) |
| Neo4j retrievers (dense/BM25/hybrid/RRF/temporal/GraphRAG expansion) | #61 filters | unchanged; deployment callers pass `MemoryFilter.deployment()` |
| fallback target lookup `perceive` (live adapter records, not memory) | privileged markers, robot, sensor, time, frame, sigma | + unknown provenance (no source, no provenance) refused |
| `placement_refusal`, takeover/prior-actuation checks | full canvas | unchanged (they only BLOCK) |
| payload `memory_ids` (entity identity whitelist) | entities | unchanged: identity, not evidence; an entity known only from layout still fails positive preconditions |
`privileged_evaluation` (labelled protocol mode) uses `MemoryFilter.including_privileged()`: its world facts are
privileged_sim by construction. TaskRunner (SymbolicWorld executor) keeps `memory_filter=None` (research tool).

## Provenance write-path audit
- `spatial.ObjectObservation.validate` raises unless source == 'perception'; `ingest_observation` stores it (#61). No
  privileged/layout observation can be written. Correction to my earlier wording: Observation.source is always
  perception because the write path refuses everything else, not because anything is relabelled.
- `perception/memory_bridge.to_spatial` hard-codes 'perception' for pipeline results: it now REFUSES records whose
  provenance names simulator truth / layout / USD / oracle or are flagged privileged (test). Records with empty
  provenance are still treated as pipeline output (the bridge's input type is the SAM3+depth pipeline result).
- `GuardedBody.ingest` (#58): privileged adapter -> privileged_sim; missing source / stamp / provenance refused. OK.
- **Found and fixed: `RobotAgent.observe` laundered** body facts without a source to 'perception' (Fact default) and
  pushed them to the canvas (`self.agent.observe({})` runs at every runtime start). Now privileged adapter ->
  privileged_sim, else the fact's/observation's own source, else 'unknown' (test: deployment canvas has no
  'perception' facts from an unlabelled body; privileged_evaluation canvas is all privileged_sim).
- **Found and fixed: `fresh_effects`** asserted observed facts with the default 'perception'.
- `SharedCanvas.push` copies fact sources unchanged; pose sources: 'layout' when status layout, else 'perception'
  (local poses only come from ingest_observation or set_layout_pose). Not changed.
- **Remaining:** `MemoryGraph.assert_fact(source='perception')` default still applies to any direct caller that omits
  the source (LabWorld, tests, ad-hoc tools). Making it required / 'unknown' touches the whole API; recommended
  follow-up for the memory owner. Known now-covered callers on the actuation path pass an explicit source.

## Tests added (all end with zero body commands where an action is involved)
- runtime deployment, deliver_tray preconditions whose key fact is layout / missing source / privileged_sim /
  promotion / unknown / stamped in the future: claimed, never accepted, `memory has no ...`, body.calls == [].
  Positive control (all perceived) is accepted and commands the body; mutation check: with `mem()` unfiltered, all
  four provenance negatives fail.
- untrusted `held_by(tray, go2)` (layout / missing / privileged) still makes `not held_by` unsafe -> reject, 0 commands.
- privileged_evaluation still accepts privileged_sim facts.
- planning retrieval and in-process GraphRAG walk return only measured facts.
- fresh_effects: layout / unknown observed facts cannot verify navigate_to; perceived can.
- fallback grasp with unknown / layout / privileged_sim / authored / other-robot / stale target: failed, no steps,
  no commands.
- footprint observation selection when the newest view is excluded (privileged, unknown, other robot) and future
  views: falls back to the latest ADMITTED view at or before t; Neo4j == Python reference.
- perception bridge refuses privileged-marked records.

## Not done / limits
Protocol fixtures only (symbolic world as a non-privileged deployment-style body); no real adapter exists. Session
binding (#62) still blocks any enablement. The integration branch is not pushed or reviewed.
