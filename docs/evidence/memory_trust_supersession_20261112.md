# Trust-monotone supersession (review round 3, LOCAL integration), 2026-11-12

Branch `integration/memory-deploy-filter` (Spark `~/Dhruv/wt/memory-deploy-integration`), not pushed, no PR or comment.
Original branches untouched (#61 92fbe98, #58 521bfad, #53 f404f74). All gates OFF, no simulations, no hardware.

## Rule (B1)
`graph.decide_assert` is the single supersession rule for both `MemoryGraph.assert_fact` (in-process) and
`Neo4jStore.assert_fact` (inside the subject-locked transaction). It now receives the NEW fact's source:
- **trusted** = measured provenance: perception, interaction, affordance (`filters.MEASURED_SOURCES`);
- `may_supersede(new, old)` = new is trusted, or old is untrusted. So an untrusted fact (unknown, privileged_sim,
  layout, promotion, user, ...) never **closes** a trusted one, a trusted late-arriving fact is never **truncated**
  by an untrusted later one, and **extend** (same value re-observed) requires the same source, so freshness
  (`last_confirmed`), evidence and observers never cross provenance.
- Trusted evidence still supersedes anything (positive control below).
- Consequence (documented): across trust classes a subject may hold two current values of one exclusive group
  (trusted `held_by(cup, g1)` and unknown `on(cup, table)`). The deployment view sees only the trusted one; blocking
  checks on the full graph see both. Research views (default filter) can show both and must not assume uniqueness
  across classes.
- Other closers are trusted-only by construction: `retract` is called by `ingest_observation` (perception only) for
  relocation and the coordinate located_in rule.

## N1 (out-of-order observations)
An observation older than the entity's newest fused one (`prev.last_seen`) is stored as an `:Observation` (history,
footprint queries at its own time) but is neither fused nor used for any location fact; result carries
`out_of_order: True`. A new in-order view is fused normally.

## Commits and suite
- 2636f4f memory (decide_assert / store / ingest), 092b66a tests, then this docs commit (+ view.py docstring).
- Full suite `env -u PYTHONPATH .venv_crossbot/bin/python -m pytest -q -p no:cacheprovider tests envs` on own fresh
  disposable Neo4j :7690: **092b66a dirty=0: 681 passed, 4 skipped** (f5371cc: 664/4). Re-run on the docs head is
  recorded in the integration state. Log: Spark `~/Dhruv/review-logs/memory-integration-full-092b66a.log`.
- Mutation: `may_supersede -> True` fails 13 of 15 B1 tests (the 2 passing are the positive controls); disabling
  the out-of-order guard fails both N1 tests.

## Regression tests (tests/test_deployment_memory_integration.py)
- Reviewer P4c, in-process and Neo4j (and after reload): trusted held_by(cup, g1) + untrusted on(cup, table) with source
  omitted / unknown / privileged_sim / layout / promotion: the hold stays open and `not held_by(cup, *)` blocks pick.
- Positive control (in-process + Neo4j): a perceived on(cup, table) closes held_by at its stamp and pick passes.
- extract_unit `not inside(unit, slot_1)`: untrusted held_by (omitted / privileged / layout) cannot verify it
  ("memory still has inside"); a perceived held_by closes inside and verifies.
- No freshness laundering via extend; trusted late facts not truncated by untrusted later ones.
- Runtime end to end: trusted tray held_by go2, then unknown / privileged on(tray, table_b): deliver_tray rejected as
  unsafe, **zero body commands**.
- N1 in-process + Neo4j: late outside view ignored for fusion and located_in, still recorded; next in-order view fused.

## Open items (not fixed here; tied to #62 session binding / adapter identity before any enablement)
- N2 no border hysteresis for coordinate located_in (documented).
- N3 privileged detection is self-declared and structural (`contract['privileged']` through b/body/inner); an adapter
  behind another attribute or without a contract is treated as unprivileged, so its outcomes become `interaction`.
  Must come from the bound session identity (#62 backend_kind) instead.
- N4 keyword denylists: `view.pose_source` (only 'layout' / 'privileged' / 'isaac' observers), bridge
  `PRIVILEGED_MARKERS` substrings, fallback accepting any record with some provenance but no source. Replace with
  allow-lists of measured sources tied to the adapter identity.
- N5 `nav/affordance.record` labels every output 'affordance' (admitted) regardless of the provenance of the frames
  and labels it came from.
- N6 escalation records stay `interaction`; research fixtures carry `unknown`.
- Research/default views may show two current values across trust classes (see Rule).


## Round 4: merge_entities (B1-M), 2026-11-12
- Finding (reviewer, `/workspace/crossbot/reviews/memory_integration_b1_6b98d21.md`): `merge_entities` closed the
  retired entity's facts with `retract()` and transferred one only if keep had ANY open fact of the same group,
  ignoring trust. A privileged_sim / unknown `on(cup, table)` on keep therefore dropped a trusted `held_by(cup_b, g1)`
  and pick(cup) passed.
- Fix (6d9105b): the transfer check counts only keep facts that `may_supersede` the retired fact; otherwise the retired
  fact moves to keep through `assert_fact` (so `decide_assert` applies) with its own source, valid_from, evidence and
  `transferred_from`. **Merge obeys the same trust rule as assert_fact**: an untrusted fact never causes a trusted one
  to be closed, by assertion or by merge. A trusted retired fact is closed without transfer only when keep already holds
  a trusted value of the same group (pre-existing keep-wins rule, both trusted; unchanged). Repointing of facts that
  point AT the retired entity already went through `assert_fact`.
- Tests (449f748): reviewer probe as regression, keep source privileged_sim / omitted x merge source perception /
  omitted, in-process, Neo4j and reload: hold transferred (source perception, original time), pick(cup) blocked;
  positive control (trusted keep `on`): hold closed without transfer, pick passes (mem + Neo4j); runtime end to end:
  untrusted `on(tray, table_b)` + merged perceived `held_by(tray_b, go2)` -> deliver_tray rejected unsafe, **zero
  body commands** (both trust variants). Mutation (trust term removed from the check): 9 of 11 fail, the 2 positive
  controls pass.
- Suite: **449f748 dirty=0: 692 passed, 4 skipped** on own fresh :7690 (log
  `~/Dhruv/review-logs/memory-integration-full-449f748.log`); docs head re-run recorded in the integration state.
- Open items N2-N6 unchanged (see above), tied to #62.
