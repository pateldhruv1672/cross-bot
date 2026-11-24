# Merge log: integration/thesis-system

Branch `integration/thesis-system`, created 2026-11-24 04:10 PT on the DGX Spark from `github/main` `fbd60c7` in worktree `~/Dhruv/wt/thesis-system`. Every merge is a real `git merge --no-ff` of the **remote** ref (history kept, no squash, no rebase). Live worktrees of other agents (notably `~/Dhruv/wt/policy-eval`, pushed by the sync agent) were not touched.

Testing: after each merge the touched packages' tests ran on the merged tree (`pytest -q -rs`), Neo4j tests against a disposable container (`crossbot-neo4j-test-integrate2` 127.0.0.1:7713 for focused runs, `crossbot-neo4j-test-integrate` 127.0.0.1:7712 for full suites in clean detached snapshot worktrees). Every log starts with `EFFECTIVE_TEST_URI` and a `verify_connectivity OK` line; skip reasons are listed (`-rs`). Logs: Spark `~/Dhruv/integ/logs/<label>.log` (exit code in `<label>.rc`; pytest's own exit code, never piped).

## Merges in order

### 1. `crossbot/policy-eval` (tip `059ad98`) -> `c7f2822`

- Conflicts: none
- Notes: Brings serve100-spark-eval (4114cf6), cup-reliability, flat-tray-support (flat_v1/flat_v2), cup-spawn-height, coffee/cup-flow, datagen/pipeline lineage: the scripted expert v3 chain, policy server/client, replay contract and training queue.

### 2. `integration/agentic-memory-e2e` (tip `d20a29d`) -> `0b0218d`

- Conflicts: crossbot/fallback/{agent,api,robots/xarm}.py, tests/test_fallback.py, tests/test_session_binding_integration.py: both sides fixed the runtime->fallback parameter contract (e2e 726a1f7 aliases/instruction_defaults vs main 2d26c0e reviewed ParamContractError contract with verification_problem). Kept main's reviewed contract (stricter: declines unknown/conflicting params, verifier check before generation). Whole-file 'ours' dropped e2e 60ebd30's 6 untrusted-target regression tests in test_fallback.py; re-appended verbatim. crossbot/runtime/robot.py: import-only conflict, kept MemoryFilter/filtered_view imports from e2e.
- Notes: Two e2e regression tests (tests/test_agentic_e2e.py) asserted the e2e alias API; adapted to main's contract: instruction() takes normalize_params() output; template-mismatch test supplies ctx.perceive so the template mismatch (not missing verifier) is what declines ('do not fit'). Intent of both tests preserved.
- Tests: focused 17 files: 604 passed/2 failed/1 skipped (perception.manip absent) before test adaptation; after: test_agentic_e2e+test_fallback_param_contract 50 passed; Neo4j :7713 verified

### 3. `integration/memory-issue11` (tip `924fda9`) -> `54cfca1`

- Conflicts: crossbot/agent/graph.py (RobotAgent signature: memory_filter from e2e vs checkpointer from #11: kept both); crossbot/runtime/robot.py (deployment MemoryFilter construction + durable checkpointer block: kept both; pinned run: thread_id from #11 + escalated flag from e2e: kept both); crossbot/memory/graph.py (comment/docstring only, same behaviour 'unknown' default: kept HEAD wording)
- Tests: focused 20 files on :7713: 617 passed, 1 failed (test_memory_prefilter vector-seed mode: pre-existing on the branch, fixed in a follow-up commit), 1 skipped (crossbot.perception.manip absent). After fixes: prefilter+held_segments 17 passed.

### fix. `(follow-up commits)`

- Notes: Pre-existing defects found by the tests after merges 1 and 3: GraphRAG vector-seed diagnostics overwritten by the full-text leg (memory-issue11); test_held_segments AST extraction missing _fx (policy-eval).

### 4. `integration/strategy-share` (tip `e1f4087`)

- Conflicts: crossbot/agent/graph.py RobotAgent.__init__ signature/body (memory_filter+checkpointer vs capability): kept all three; crossbot/runtime/robot.py RobotRuntime signature (agent_checkpoints vs continuation): kept both.
- Tests: focused 21 files on :7713: 633 passed, 1 skipped (crossbot.perception.manip absent), 0 failed

### 5. `integration/strategy-plan` (tip `d4193e1`)

- Conflicts: crossbot/agent/planner.py: prompt rules were hard-coded (main side = e2e v3 text) vs a selectable $rules/$loop_note template (strategy-plan, 'main' = pre-e2e text, 'e2e_v3' = cb562cd). Took the template and added DEFAULT_RULES='e2e_v3' so the default prompt stays byte-identical to the e2e-accepted prompt (checked by diffing build_prompt output before/after the merge: IDENTICAL). crossbot/agent/graph.py (5 hunks): AgentState kept S9 capability + S10/S11 fields + _privileged_body; RobotAgent.__init__ takes memory_filter, checkpointer, capability, replan, memory_mode, detector_llm, reference_llm, prompt_rules (default DEFAULT_RULES); retrieve(): S11 'none' early return then the filtered-view indexing; analyze(): provenance src (main) + survey list-target guard (strategy-plan); run(): checkpoint resume (main) + S10 queue state init for non-default modes. llm_calls/config/completion annotations are now emitted in every mode, because the harness's every_step+e2e_v3 condition is now the default mode.
- Tests: focused 23 files on :7713: 656 passed, 1 skipped (crossbot.perception.manip absent), 0 failed. tests/test_strategy_plan.py::test_prompt_rules_fixed_base updated to the new default (asserts 'main' still selectable and DEFAULT_RULES=='e2e_v3').

### 6. `integration/strategy-alloc` (tip `662e9b9`)

- Conflicts: crossbot/runtime/robot.py RobotRuntime signature: kept agent_checkpoints, continuation and allocation/allocation_options.
- Tests: focused 24 files on :7713: 670 passed, 1 skipped (crossbot.perception.manip absent), 0 failed

### 7. `integration/strategy-exec` (tip `21b5716`) -> `d9f264c`

- Conflicts: none
- Tests: snapshot worktree at d9f264c on :7712: test_attribution, test_strategy_exec, test_fallback, test_decentralized_runtime, test_agentic_e2e: 248 passed, 1 skipped (crossbot.perception.manip absent)

### 8. `integration/strategy-mem` (tip `6aced9a`)

- Conflicts: crossbot/memory/graph.py MemoryGraph.assert_fact: main passes source to decide_assert (trust-monotone supersession, #11/e2e) vs S2 write_mode=='rewrite' hook: kept both, rewrite now acts on the trust-checked decision.
- Notes: tests/test_strategy_mem.py::test_record_interaction_matches_agent_analyze failed after the merge (stub agent lacked _interaction_source; crossbot/bench/memworld.record_interaction mirrored the pre-#11 analyze). Updated record_interaction to analyze's provenance rules (body facts keep their own source, else 'interaction'; survey list-target guard) and gave the stub an unprivileged source. Bench facts carry no source, so recorded S1/S2 results are unaffected.
- Tests: memory set 13 files on :7713: 297 passed, 2 failed (above) -> after fix strategy_mem+source_default+agentic_e2e 32 passed

### 9. `integration/strategy-track` (tip `0af99bd`) -> `90c18df`

- Conflicts: none
- Tests: test_perception, test_s6_tracking, test_deployment_memory_integration, test_memory_source_default on :7713: 114 passed

### 10. `integration/strategy-policy` (tip `0265f5b`) -> `9590280`

- Conflicts: none
- Tests: test_policy_inputs, test_lerobot_export, test_skill_dataset: 52 passed, 6 skipped (lerobot not installed in the test venv)

### 11. `integration/dataset-pilot-licence` (tip `b45459f`) -> `a63210f`

- Conflicts: none
- Tests: docs/config only; no Python references the changed files

### 12. `docs/paper-strategies-status` (tip `4eef592`) -> `86e26af`

- Conflicts: none
- Tests: docs only

### 13. `g1/tray-carry` (tip `9c9e76e`) -> `5c5f2fb`

- Conflicts: none
- Notes: Follow-up commit adds the untracked G1 two-table slide sources from ~/Dhruv/wt/g1-table-pilot40 (recorded the public G1 dataset) byte for byte, sha256 list in docs/integration/g1_two_tables_sources.sha256; that worktree was not modified.
- Tests: 11 G1/tray/perception/runtime test files on :7713: 227 passed, 3 skipped (mug_red/mug_white SimReady USDs not present on the Spark checkout)

### 14. `(defect fixes)` -> `4a6f4b4`

- Notes: A4/A2/C3 fixes, see commit message and the Defects section.

### 15. `crossbot/policy-eval (new tip)` (tip `6e07a18`) -> `f695429`

- Conflicts: none
- Tests: config-only (tools/train/cmp_v1/*.json)

## Defects from the agentic e2e test, fixed here (commit `4a6f4b4`)

Source: `docs/evidence/agentic_e2e_20261112/REPORT.md`. Regression tests: `tests/test_integration_defects.py` (5 tests); each fix was mutated back (alert removed / tray preconditions removed / RecentRetriever as default) and the matching tests failed, then the fix was restored.

| defect | fix | regression test |
|---|---|---|
| A4 stranded takeover: after a refused takeover (prior claimant may have actuated) the task stayed offered with no robot able to take it, without notice | `RobotRuntime.reverify` (restart policy) now publishes one `operator_alert` linked to the task (`kind: takeover_refused`, previous claimant, unverified prior actions; deterministic event id so later refusals do not repeat it). Safety unchanged: nothing is replayed | `test_a4_refused_takeover_is_escalated_once_not_silently_stranded`, `test_a4_idempotent_prior_step_still_continues_without_alert` |
| A2 no resource precondition: the xArm accepted serve_coffee while the tray was at a guest table, brewed, then failed at the last step | env pack data: `serve_coffee.preconditions` += `on(tray, xarm_station)`, `not held_by(tray, *)` (checked on accept from fresh memory, positive atom needs trusted evidence in deployment) | `test_a2_cell_does_not_accept_serve_coffee_while_the_tray_is_away`, `test_a2_tray_preconditions_come_from_the_env_pack` |
| C3 RecentRetriever recall@10 0.0 vs GraphRAG 1.0 | the process entry already defaulted to GraphRAG (e2e `25a8325`); the library default is now explicit: `RobotRuntime(retriever_factory=None)` uses `planning_retriever('graphrag')` over the runtime's filtered memory view. RecentRetriever only when a harness passes it | `test_c3_runtime_default_retriever_is_graphrag_over_the_filtered_view` |

Consequences handled in the same commit:
- The pre-registered symbolic harnesses S7/E4, S8/E5 and S12 pin their recorded `serve_coffee` preconditions (`crossbot/experiments/prereg_pack.py`) so reruns reproduce what was recorded. Without the pin, E4's private-memory baseline changed (g1 has no tray evidence in its own memory and now refuses serve_coffee).
- `tests/test_strategy_share.py::test_ledger_main_measures_the_stranded_takeover_defect`: E4 main condition is now `escalated` with 1 operator alert (recorded held-out results, `stranded`, are pre-fix).
- `tests/test_decentralized_runtime.py::test_runtime_replays_recorded_body_without_world_access`: the replay of a transcript recorded from the privileged symbolic world runs as `privileged_evaluation`; in deployment the positive tray precondition correctly refuses `unknown`-source evidence.
- Known limitation: a robot that cannot see the tray releases serve_coffee up to 3 times and then rejects it (existing release policy); no tray-return task exists yet.

## Integration decisions worth reviewing

- Fallback parameter contract: main's reviewed contract kept over the e2e alias version (merge 2).
- Planner prompt: `crossbot/agent/planner.py` `DEFAULT_RULES = 'e2e_v3'`, byte-identical to the prompt accepted on agentic-memory-e2e; strategy-plan's pre-e2e `'main'` rules stay selectable (merge 5). RobotAgent now always reports `llm_calls`, `config` and `completion`.
- Strategy S2 rewrite mode acts on the trust-checked supersession decision (merge 8).
- G1 two-table slide sources were untracked on the Spark; committed byte for byte (`148cacc`).

## Final full suite

`f695429` (clean detached snapshot, dirty=0), disposable Neo4j `bolt://127.0.0.1:7712` (verify_connectivity OK), `pytest -q -rs tests envs/coffee_lab/tests`: **1450 passed, 0 failed, 23 skipped**, 531.9 s, RC=0. Log Spark `~/Dhruv/integ/logs/full_f695429.log` (sha256 `55c20564201e33a621795263b92acc0e346b8a9e86a46e05647f9c91258c9959`). No Neo4j skips. Skip reasons: 7 Windows path semantics; 6 LeRobot not installed in the test venv; 3 SimReady mug USDs not present on the Spark checkout; 2 opt-in GPU contact probes; 1 opt-in live Cosmos endpoint; torch, unitree_hg, kiss_icp, crossbot.perception.manip not importable (1 each).

The 6 LeRobot-skipped tests were run separately in the LeRobot env (`~/Dhruv/envs/lerobot/bin/python`): `test_lerobot_export.py test_policy_inputs.py test_skill_dataset.py` **58 passed, 0 skipped**, RC=0 (`~/Dhruv/integ/logs/lerobot_tests_f695429.log`).

Not run: Isaac Sim / GPU closed-loop runs (nothing physical was claimed by this integration), the opt-in GPU probes and the live Cosmos endpoint test.

## Not merged, with reasons

- `g1/tray-carry-backup-8d19024` (superseded): Backup ref; all its patches are in g1/tray-carry (patch-id).
- `perception/manip-pose` (superseded): Both patches are in perception/v3-validation (patch-id).
- `integration/d00512-grasp-v1` (keep experimental): D00512 cup grasp V1: staged, never run on held-out; conflicts with the merged chain in tools/datagen/collect.py. Not needed by expert v3.
- `integration/collector-throughput` (keep experimental): Collector speed flags (default off); benchmark blocked, feature A fails the untouched-table invariance; conflicts in multitable.py.
- `integration/simready-cup-alternatives` (keep experimental): Ancestor of d00512-grasp-v1; cup alternatives study, not used by expert v3.
- `integration/spacing-ablation-v2` (keep experimental): Approved base-spacing ablation, offline-prepared and gated, not run; conflicts in multitable.py.
- `integration/cup-size-variants` (keep experimental): Ancestor of spacing-ablation-v2; scaled-cup variants with open lid-fit and small-cup grasp blockers.
- `integration/laptop-cupcheck` (keep experimental): Laptop one-table diagnostic replay; conflicts in multitable.py.
- `perception/v3-validation` (keep experimental): Outlet-v4 perception readiness bar not met; merges cleanly, not on the scripted-chain path.
- `nav2/rolling-global-costmap` (keep experimental): Go2 Nav2 fix; merges cleanly; outside the coffee chain (ready when the Go2 is integrated).
- `pilot/continuous-exploration` (keep experimental): Go2 exploration pilot; merges cleanly; outside the coffee chain.
- `integration/render-oom-guard` (keep experimental): Issue #68: independent review found it not merge-ready (stale base, guard fails open without nvidia-smi).
- `integration/press-qa-v1` (local only): parked press QA work, conflicts in multitable.py.
- `crossbot/wam`, `crossbot/northstar-harness`: waiting for their agents to mark a commit ready; `crossbot/roboharness`: outside this task's list.

### Late merge: `main` moved during the integration

`github/main` advanced from `fbd60c7` to `e5004d4` at 05:10 PT (PR #74: approved thesis research questions; README.md, TODO.md, docs/thesis/RESEARCH_QUESTIONS.md, docs only). Merged into the integration branch as `dfdffaf` without conflicts; no code changed, so the full-suite result at `f695429` stands for the code.

### 16. `crossbot/roboharness` (tip `8c62e33`, marked ready-for-training in parallelRun/roboharness) -> `a343c5d`

- Conflicts: none (3 commits on top of policy-eval `6e07a18`; 49 files: crossbot/roboharness, configs/docs/tests/tools for it, and a 3-line opt-in hook in `tools/datagen/multitable.py` that loads the RoboHarness runner when a policy config says `runner: roboharness`).
- Tests: tests/roboharness + test_multitable_layout + test_planner_gate_stubs on :7713: 64 passed, 1 failed, 1 skipped. The failure (`test_orchestrator_team.py::test_episode_success_with_bridges_and_memory_update`, 4 stages instead of 2) also fails at the branch tip in the crossbot venv and passes in the LeRobot env: the first route hinged on a 0.003 score margin of the fake banks' state compatibility (numpy 2.4 vs 2.2). Fixed in the test only (`77f8bb0`: card stats make policy a the clear first choice, as the reroute test already does); tests/roboharness then 41 passed, 1 skipped in both envs. Skip: `sklearn` not installed (reference comparison for the ranking-SVM solver).
- Full suite at `77f8bb0` (clean snapshot, dirty=0, Neo4j bolt://127.0.0.1:7712 verify_connectivity OK): **1491 passed, 0 failed, 24 skipped**, 493.7 s, RC=0; 0 Neo4j skips; skips as in the previous full suite plus the sklearn one. Log Spark `~/Dhruv/integ/logs/full_77f8bb0.log` (sha256 `576d6aebaf5b65df4c7e7de1dc910645d919ed158f95ba00a648aa6a2b0c3f4f`).
- Not verified by this merge (from the branch's own status): no Isaac or OmniGibson closed-loop episode, FK vs cuRobo cross-check, RLC server.

No PR was opened, main was not changed, nothing was force-pushed or deleted.
