# Branch audit for integration/thesis-system

Audited 2026-11-24 04:1x PT on the DGX Spark against `github/main` = `fbd60c7ae779ddb6cd417deb421497ab57eec9b5` (verified with `git fetch github`). 65 remote branches besides main: 33 have commits not on main, 32 are fully contained in main. `ahead`/`behind` are commit counts relative to main; `unmerged patches` counts commits whose patch is not on main (`git cherry`). `contained in` lists branches whose tip is a descendant (anc) or that hold every unmerged patch (patch-id).

Classes: **merged now** (merged into `integration/thesis-system` with full history), **contained** (its tip is an ancestor of a merged branch, so it is in the integration branch too), **superseded** (every patch is already in another branch), **keep experimental** (not needed by the integrated coffee chain now, or not ready; reason given).

| branch | ahead | behind | unmerged patches | last commit | contained in | class | in integration HEAD | reason |
|---|---:|---:|---:|---|---|---|---|---|
| `crossbot/policy-eval` | 84 | 79 | 81 | 2026-11-24 | - | merged now | yes | Eval + training tooling; brings the scripted expert v3 chain (serve100) lineage. Merged remote ref; live worktree untouched. |
| `integration/agentic-memory-e2e` | 48 | 34 | 35 | 2026-11-12 | - | merged now | yes | Agentic + memory e2e fixes and harness; fallback contract conflict resolved to main's reviewed contract. |
| `g1/tray-carry` | 42 | 79 | 42 | 2026-11-12 | - | merged now | yes | G1 tray carry/release stack (dev32); plus the untracked two-table slide sources that recorded the public G1 dataset, committed separately. |
| `integration/strategy-plan` | 9 | 22 | 9 | 2026-11-12 | - | merged now | yes | S10 replan modes / completion detector + S11 memory modes; planner rule sets. |
| `docs/paper-strategies-status` | 8 | 22 | 8 | 2026-11-12 | - | merged now | yes | Strategy status docs + diagram. |
| `integration/memory-issue11` | 7 | 4 | 7 | 2026-11-12 | - | merged now | yes | Namespace pre-filtered search, durable LangGraph checkpoints (#11). |
| `integration/strategy-policy` | 7 | 16 | 6 | 2026-11-12 | - | merged now | yes | S3-S5 policy-input conditions in the LeRobot exporter (default off). |
| `integration/strategy-exec` | 5 | 22 | 5 | 2026-11-12 | - | merged now | yes | S12 executive conditions + S13 attribution. |
| `integration/strategy-mem` | 4 | 22 | 4 | 2026-11-12 | - | merged now | yes | S1/S2 memory write strategies + memory bench. |
| `integration/strategy-share` | 4 | 13 | 4 | 2026-11-12 | - | merged now | yes | S7 continuation (restart/state/ledger) + S9 capability view, defaults off. |
| `integration/strategy-alloc` | 3 | 22 | 3 | 2026-11-12 | - | merged now | yes | S8 allocation strategies (claim default). |
| `integration/strategy-track` | 2 | 22 | 2 | 2026-11-12 | - | merged now | yes | S6 tracking / containment. |
| `integration/dataset-pilot-licence` | 1 | 4 | 1 | 2026-11-12 | - | merged now | yes | Licence/attribution config, pilot candidate record (docs/config). |
| `crossbot/serve100-spark-eval` | 78 | 79 | 75 | 2026-11-13 | crossbot/policy-eval(anc) | contained in another (merged with it) | yes | Ancestor of crossbot/policy-eval: merged with it (expert v3 chain, flat_v2 tray, chain fix knobs). |
| `integration/cup-reliability` | 59 | 79 | 57 | 2026-11-12 | crossbot/policy-eval(anc), crossbot/serve100-spark-eval(anc), integration/d00512-grasp-v1(anc) | contained in another (merged with it) | yes | Ancestor of policy-eval/serve100: merged with them. |
| `integration/flat-tray-support` | 51 | 79 | 50 | 2026-11-12 | crossbot/policy-eval(anc), crossbot/serve100-spark-eval(anc) | contained in another (merged with it) | yes | Ancestor of policy-eval: merged with it (flat_v1/flat_v2 opt-in tray collider). |
| `integration/cup-spawn-height` | 49 | 79 | 48 | 2026-11-12 | crossbot/policy-eval(anc), crossbot/serve100-spark-eval(anc), integration/cup-reliability(anc), integration/d00512-grasp-v1(anc) … | contained in another (merged with it) | yes | Ancestor of policy-eval: merged with it. |
| `coffee/cup-flow` | 26 | 79 | 25 | 2026-11-12 | crossbot/policy-eval(anc), crossbot/serve100-spark-eval(anc), integration/collector-throughput(anc), integration/cup-reliability(anc) … | contained in another (merged with it) | yes | Ancestor of policy-eval: merged with it. |
| `integration/memory-deploy-filter` | 17 | 42 | 15 | 2026-11-12 | integration/agentic-memory-e2e(anc) | contained in another (merged with it) | yes | Ancestor of agentic-memory-e2e: merged with it. |
| `integration/session-binding-r3` | 10 | 41 | 0 | 2026-11-12 | integration/agentic-memory-e2e(anc) | contained in another (merged with it) | yes | Ancestor of agentic-memory-e2e (its unique patches are already on main via #62). |
| `datagen/pipeline` | 7 | 99 | 7 | 2026-11-12 | coffee/cup-flow(anc), crossbot/policy-eval(anc), crossbot/serve100-spark-eval(anc), integration/collector-throughput(anc) … | contained in another (merged with it) | yes | Ancestor of policy-eval: merged with it. |
| `g1/tray-carry-backup-8d19024` | 11 | 93 | 11 | 2026-11-12 | g1/tray-carry(patch) | superseded | no | Backup ref; all its patches are in g1/tray-carry (patch-id). |
| `perception/manip-pose` | 2 | 93 | 2 | 2026-11-12 | perception/v3-validation(patch) | superseded | no | Both patches are in perception/v3-validation (patch-id). |
| `integration/d00512-grasp-v1` | 65 | 79 | 62 | 2026-11-12 | - | keep experimental | no | D00512 cup grasp V1: staged, never run on held-out; conflicts with the merged chain in tools/datagen/collect.py. Not needed by expert v3. |
| `integration/collector-throughput` | 46 | 79 | 45 | 2026-11-12 | - | keep experimental | no | Collector speed flags (default off); benchmark blocked, feature A fails the untouched-table invariance; conflicts in multitable.py. |
| `integration/simready-cup-alternatives` | 42 | 79 | 41 | 2026-11-12 | integration/d00512-grasp-v1(anc) | keep experimental | no | Ancestor of d00512-grasp-v1; cup alternatives study, not used by expert v3. |
| `integration/spacing-ablation-v2` | 41 | 79 | 40 | 2026-11-12 | - | keep experimental | no | Approved base-spacing ablation, offline-prepared and gated, not run; conflicts in multitable.py. |
| `integration/cup-size-variants` | 39 | 79 | 38 | 2026-11-12 | integration/spacing-ablation-v2(anc) | keep experimental | no | Ancestor of spacing-ablation-v2; scaled-cup variants with open lid-fit and small-cup grasp blockers. |
| `integration/laptop-cupcheck` | 37 | 79 | 36 | 2026-11-12 | - | keep experimental | no | Laptop one-table diagnostic replay; conflicts in multitable.py. |
| `perception/v3-validation` | 22 | 79 | 22 | 2026-11-12 | - | keep experimental | no | Outlet-v4 perception readiness bar not met; merges cleanly, not on the scripted-chain path. |
| `nav2/rolling-global-costmap` | 16 | 79 | 14 | 2026-11-12 | - | keep experimental | no | Go2 Nav2 fix; merges cleanly; outside the coffee chain (ready when the Go2 is integrated). |
| `pilot/continuous-exploration` | 16 | 79 | 15 | 2026-11-12 | - | keep experimental | no | Go2 exploration pilot; merges cleanly; outside the coffee chain. |
| `integration/render-oom-guard` | 2 | 4 | 2 | 2026-11-12 | - | keep experimental | no | Issue #68: independent review found it not merge-ready (stale base, guard fails open without nvidia-smi). |

Note: `crossbot/policy-eval` gained one commit (`6e07a18`, training queue config) during the integration; it was merged as well (`f695429`), so its current tip is in the integration branch.

## Branches already contained in main (0 ahead)

`agents/actuation-safety`, `agents/body-contract`, `agents/local-safety`, `agents/retry-placement`, `agents/session-binding`, `agents/stop-ack`, `arch/decentralized-runtime`, `arch/generalized-core`, `coffee/station-option-a`, `dataset/lerobot-export`, `docs/architecture-current`, `docs/task-screenshots`, `exp/base-spacing`, `fallback/code-as-policy`, `fix/staging-hardening`, `go2/pretrained-candidates`, `go2/stock-controller`, `memory/dynamic-person`, `memory/event-handover`, `memory/filtered-vector`, `memory/fusion-merge`, `memory/relocation-gate`, `memory/requirements-numpy`, `memory/test-db-isolation`, `perception/continuous-ingest`, `perception/evidence-docs`, `perception/frontier-vlm`, `perception/go2-v5-memory`, `perception/per-robot-scoping`, `perception/person-dynamic`, `pilot/ros-bridge`, `sensors/imu-odom-deskew`

## Local-only Spark branches (never pushed), for the record

- `integration/g1-table-pilot40`: same tip as `g1/tray-carry` (`9c9e76e`). Its worktree held the **untracked** two-table slide sources that recorded the public G1 dataset; they are now committed on this branch byte for byte (sha256 list in `docs/integration/g1_two_tables_sources.sha256`). The worktree itself was not modified.
- `integration/press-qa-v1`: 8 commits not in the integration branch (parked press QA work on top of collector-throughput); conflicts in `tools/datagen/multitable.py`; keep experimental.
- `datagen/multitable`: fully contained in the integration branch.
- `backup/*`, `*-pre-rebase*`, `prep/*`, `local/staging-hardening`, `fallback/r5-review-fixes`: backups / review preparation; not integrated.

## In-flight branches of the parallel agents (not merged yet)

- `crossbot/wam` (LiLa-WAM adapter, `ac2c2a1`): status `waiting-gpu-for-smoke`, not marked ready.
- `crossbot/northstar-harness` (North Star harness, `cfe593e`): status `M2 smoke running`, not marked ready.
- `crossbot/roboharness`: **merged** at `8c62e33` (status ready-for-training) as `a343c5d` (see MERGE_LOG.md, entry 16).
`crossbot/wam` and `crossbot/northstar-harness` will be merged when their status nodes mark a commit ready.
