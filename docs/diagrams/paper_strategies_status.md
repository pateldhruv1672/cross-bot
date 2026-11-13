# Paper strategies: implementation status (2026-11-12)

Companion to [`paper_strategies.mmd`](paper_strategies.mmd). Audited against `main` @ `1e24017` and the named branches, by searching the code and reading the result files. **Done** means implemented with evidence; **partial** means building blocks exist but the stated comparison has not been run.

**Verified update (16:07 PT):** S1/S2 comparisons now have synthetic symbolic results at `integration/strategy-mem` @ `6aced9a` (publication pending at last check). S12/S13 and E9 have privileged-symbolic results at published `integration/strategy-exec` @ `21b5716`; E4 has attribution/continuation evidence only. These are not physics, hardware or paper-equivalent readiness. Other rows retain the earlier audit until their owner reports are verified. Negative results and failed gates are retained.

| ID | Strategy | Status | Evidence |
|---|---|---|---|
| S0 | GraphRAG time-aware vs BM25, dense, hybrid, temporal | **Done** | `crossbot/retrieval/{retrievers,graphrag,neo4j_retrievers}.py`; `docs/results/bench_heldout_2026-11-11.md`, `bench_heldout_neo4j_2026-11-11.md`, `bench_scale_neo4j_2026-11-11.md`. Filtered retrieval (#61, merged read-side only at `57ae463`; write default still perception): `docs/results/filtered_retrieval_2026-11-12.md` |
| S1 | Memory ablation | Implemented + synthetic held-out run | `integration/strategy-mem` @ `6aced9a`: prereg `96c800a` before results `1dc4652`; full vs graph answer accuracy +0.146 [0.120,0.175]. Scripted analyzer, captioned keyframes, fixed-rule reader; no pixels/LLM reader. |
| S2 | Keep-source, evidence gate, routines | Synthetic comparisons run; trust supersession incomplete | Same branch/prereg. Keep-source history +0.679, current state 0 change. Gate current-answer effect -0.021 [-0.079,+0.033], person subgroup post-hoc -0.175. Recent routines vs frozen +0.263; only 13/40 changes adapt within 6h. Trust-class supersession untested. |
| S3 | EEF-origin pointmap encoder vs RGB-only pi0.5 | Not started | Design docs only (`docs/DATA_AND_TRAINING.md`, `finetune_pipeline.mmd`); depth baseline choice open in #70 |
| S4 | Gripper-frame state/actions vs joint space | Not started | Docs only |
| S5 | Mask on vs off; zero-shot vs fine-tuned flat-mount | Not started | Docs only |
| S6 | Persistent object tracks vs stateless re-detection; containment | Partial | Tracks/association on main (`crossbot/perception/association.py`, `memory/spatial.py`, `memory_bridge.py`); no stateless baseline, no ID-switch/PRA metrics |
| S7 | Shared memory: none / objects / objects + task ledger | Partial | Shared canvas + EventLog ledger on main; no ablation modes |
| S8 | Fixed allocation vs discussion with resumes vs peer negotiation | Partial | Legacy `TaskRunner` (fixed), robot resumes (`crossbot/core/resume.py`), decentralized claim/lease (`crossbot/memory/events.py`, `runtime/robot.py`); no discussion or negotiation protocol |
| S9 | Capability-filtered retrieval; per-body can/should labels | Partial | Body-scoped facts, affordances (`crossbot/nav/affordance.py`), capability checks; retrieval filters (#61) are trust/region filters, not capability filters |
| S10 | Replan every step vs progress-triggered vs completion detector | Partial | Only the replan-every-step agent loop (`crossbot/agent/graph.py`); no progress trigger or completion detector |
| S11 | Facts in prompt vs generated reference vs none | Not started | No comparison; prompt development runs only (`integration/agentic-memory-e2e`, area D) |
| S12 | Code-agent executive, program-level KDLoop | Implemented + symbolic comparison, negative result | `integration/strategy-exec` @ `21b5716`, prereg `3b8b976`. New tasks code 6/15, loop 7/15, authored recipes 13/15; known tasks code 0/6 vs fixed 6/6. 41 Qwen calls. Loop adapts programs, not the full paper agent design. Deployment OFF. |
| S13 | Per-stage failure attribution | Implemented; pre-registered target FAILED | Same branch/prereg, 28 held-out symbolic runs: 0.786 vs predicted 0.90, recovered failures 6/7. Post-hoc timeline fix `d4c9524` gives 0.857 but needs a fresh held-out set. In-process event log, no distributed DB/physics evidence. |

| Experiment | Status | Notes |
|---|---|---|
| E-Mem retrieval | **Run** | Synthetic lab benchmark. Scale run (330 queries, Neo4j): GraphRAG hit@1 0.85, MRR 0.86, stale-above-gold 0.09; BM25 0.38 / 0.54 / 0.45 |
| E1 depth for policy | Not run | No policy trained |
| E2 flat-mount transfer | Not run | |
| E3 object memory | Not run | |
| E4 cross-robot continuation | Partial symbolic run | S13 attribution/continuation above; G1 finishes after Go2 crash 2/3, repeats survey once each; G1 restart stalls; xArm restart reconciles 3/3. S7 ablation not yet verified. |
| E5 coordination | Not run | Symbolic concurrent-task tests only |
| E6 capability-aware sharing | Not run | |
| E7 planner calls vs cost | Not run | |
| E8 memory to policy | Not run | |
| E9 adaptation cost | Symbolic run | S12 figures above; graph diff only bridge node differs; program-loop cache ignores parameters (known defect), no claim of paper-faithful KDLoop. |

All evidence above is simulation or symbolic; nothing has run on hardware.

## Verification of new strategy packages

S1/S2: exact-head suite 764 passed, 5 optional skips; log `a928e7de...` has no DB skip lines but omits effective DB address, so endpoint not independently attested. S12/S13: exact clean published head, 779 passed, 5 optional skips, log `96176392...` records disposable `bolt://127.0.0.1:7710` connectivity. No GPU/Isaac/hardware runs. All execution stays OFF.
