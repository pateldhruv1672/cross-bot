# Paper strategies: implementation status (2026-11-12)

Companion to [`paper_strategies.mmd`](paper_strategies.mmd). Audited against `main` @ `1e24017` and the named branches, by searching the code and reading the result files. **Done** means implemented with evidence; **partial** means building blocks exist but the stated comparison has not been run.

**Summary:** 1/14 strategies done (S0), 9 partial, 4 not started. 1/10 experiments run (E-Mem); E1-E9 not run.

| ID | Strategy | Status | Evidence |
|---|---|---|---|
| S0 | GraphRAG time-aware vs BM25, dense, hybrid, temporal | **Done** | `crossbot/retrieval/{retrievers,graphrag,neo4j_retrievers}.py`; `docs/results/bench_heldout_2026-11-11.md`, `bench_heldout_neo4j_2026-11-11.md`, `bench_scale_neo4j_2026-11-11.md`. Filtered retrieval (#61, unmerged): `docs/results/filtered_retrieval_2026-11-12.md` |
| S1 | Memory ablation: scene graph / + analyzer / + keyframes / full | Partial | Components on main (`crossbot/memory/analyzer.py`, keyframes, graph); no ablation harness or results. Runtime builds agents with `analyze_with_vlm=False` |
| S2 | Keep source frames vs rewrite; evidence-gated writes; routine reversal | Partial | `source_frame` stored per observation (`crossbot/memory/graph.py`); Filter implementation on `memory/filtered-vector` (#61); trust-class supersession and deployment consumer wiring are separate, unmerged work on `integration/memory-deploy-filter` and `integration/agentic-memory-e2e`. No rewrite baseline, no routine reversal |
| S3 | EEF-origin pointmap encoder vs RGB-only pi0.5 | Not started | Design docs only (`docs/DATA_AND_TRAINING.md`, `finetune_pipeline.mmd`); depth baseline choice open in #70 |
| S4 | Gripper-frame state/actions vs joint space | Not started | Docs only |
| S5 | Mask on vs off; zero-shot vs fine-tuned flat-mount | Not started | Docs only |
| S6 | Persistent object tracks vs stateless re-detection; containment | Partial | Tracks/association on main (`crossbot/perception/association.py`, `memory/spatial.py`, `memory_bridge.py`); no stateless baseline, no ID-switch/PRA metrics |
| S7 | Shared memory: none / objects / objects + task ledger | Partial | Shared canvas + EventLog ledger on main; no ablation modes |
| S8 | Fixed allocation vs discussion with resumes vs peer negotiation | Partial | Legacy `TaskRunner` (fixed), robot resumes (`crossbot/core/resume.py`), decentralized claim/lease (`crossbot/memory/events.py`, `runtime/robot.py`); no discussion or negotiation protocol |
| S9 | Capability-filtered retrieval; per-body can/should labels | Partial | Body-scoped facts, affordances (`crossbot/nav/affordance.py`), capability checks; retrieval filters (#61) are trust/region filters, not capability filters |
| S10 | Replan every step vs progress-triggered vs completion detector | Partial | Only the replan-every-step agent loop (`crossbot/agent/graph.py`); no progress trigger or completion detector |
| S11 | Facts in prompt vs generated reference vs none | Not started | No comparison; prompt development runs only (`integration/agentic-memory-e2e`, area D) |
| S12 | Code-agent executive vs fixed primitives; graph diff | Partial | Code-as-policy fallback merged in #53 (`crossbot/fallback/`, execution OFF); `graph_diff` in `crossbot/bodies/agentcanvas_body.py`; no KDLoop, no comparison |
| S13 | Per-stage failure attribution | Partial | Per-stage outcomes in `tools/datagen/episode_report.py` (coffee collector, `integration/cup-reliability`, unmerged); no cross-robot attribution |

| Experiment | Status | Notes |
|---|---|---|
| E-Mem retrieval | **Run** | Synthetic lab benchmark. Scale run (330 queries, Neo4j): GraphRAG hit@1 0.85, MRR 0.86, stale-above-gold 0.09; BM25 0.38 / 0.54 / 0.45 |
| E1 depth for policy | Not run | No policy trained |
| E2 flat-mount transfer | Not run | |
| E3 object memory | Not run | |
| E4 cross-robot continuation | Not run | Symbolic takeover/lease protocol tests only (e2e area A); not the experiment |
| E5 coordination | Not run | Symbolic concurrent-task tests only |
| E6 capability-aware sharing | Not run | |
| E7 planner calls vs cost | Not run | |
| E8 memory to policy | Not run | |
| E9 adaptation cost | Not run | `graph_diff` exists; no KDLoop budget |

All evidence above is simulation or symbolic; nothing has run on hardware.
