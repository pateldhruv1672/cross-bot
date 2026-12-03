# Thesis research questions

**Title:** Cognitive Portability in Agentic Robotics: Benchmarking High-Level Reasoning Across Heterogeneous Robot Embodiments

This is the current framing (end of DATA 299A). It replaces the 2026-11-24 framing "Predict, Then Coordinate", kept in [../history/RESEARCH_QUESTIONS_2026-11-24.md](../history/RESEARCH_QUESTIONS_2026-11-24.md).

## Gap

Supporting several robots is not the same as measuring what is reused after an embodiment change. The benchmark separates the portable parts (planner, task schema, evidence-linked memory) from the embodiment-specific parts (controllers, reachability, safety adapters) and measures retained performance, the changes needed to transfer, and the value of prior memory. Checking an action's outcome before execution is an explicit ablation, not a claim of priority.

## Research questions

| RQ | Question | Hypothesis | DATA 299A work | DATA 299B evaluation |
|---|---|---|---|---|
| RQ1 (primary) | What high-level behavior survives a controlled embodiment change? | A fixed planner and task schema retain performance on capability-overlap tasks, measured by paired success, capability violations, recovery and adaptation cost. | Same planner, task schema and memory interface on three bodies; capability manifests and skill bindings for Go2, xArm and G1; component baselines; metrics defined. No swap run yet. | B6 embodiment swap, 30 paired episodes per pair |
| RQ2 | Does transferable memory improve the receiver's decisions? | Current, provenance-linked shared memory improves matched takeovers versus local-only or stale memory. | Temporal Neo4j memory with provenance and the EventLog; Go2 guest records reached the xArm team through shared memory in integrated diagnostics; retrieval benchmark B9 completed. | B5 memory takeover, 30 paired takeovers |
| RQ3 | Does checking the chosen action's outcome improve coordination? | Prediction reduces failed takeovers versus prediction off with the same planner, controllers and safety. | Rule check and model-critic path implemented in every team; in xArm run 16 the model predictor was unreachable and all 11 checks fell back. | B7 prediction check, 30 paired episodes |

## Metrics

- **Task success** with Wilson 95% intervals; paired conditions use the exact McNemar test, secondary contrasts the Holm correction.
- **Retention** R = success on the target body divided by success on the source body (reported only when source success is above zero).
- **High-level adaptation cost** A_HL: changes to the planner prompt, task schema, team graph or memory schema needed before the target body can run the task. Body-adapter changes are counted separately as A_body. Each swap reports (R, A_HL) and R_adj = R / (1 + A_HL).
- **Capability-violation rate** V: share of planner steps that request a skill, argument or payload the body's capability manifest does not provide. Valid refusals are counted separately.
- **Failure recovery**, **memory utility** U (current vs no memory) and the stale-memory penalty, **progress score** (furthest verified milestone of K), **skill success**, retrieval hit@k and MRR, calibration (Brier, ECE) for the prediction check, and action error against a hold-still baseline for learned policies.

## Benchmarks

| ID | Question | Design | Primary metric | DATA 299A status |
|---|---|---|---|---|
| B1 | xArm station repeatability (RQ1 source baseline) | Frozen run-16 build, 10 perturbed seeds | Task success | 16 development runs; one success (run 16) |
| B2 | Closed-loop skill policies | Expert, ACT, π0.5, GR00T, LiLa-WAM; 15 + 15 seeds | Skill success | Development seeds measured |
| B3 | Go2 customer registration | 20 random guest layouts | Recall, precision | 3 of 4 runs found all guests |
| B4 | G1–Go2 rendezvous | Negotiated vs independent, 10 runs each | Two-leg completion | One negotiated run completed |
| B5 | Memory takeover (RQ2) | Current vs none vs stale memory; 30 pairs | Takeover success | Canvas built; not run |
| B6 | Embodiment swap (RQ1) | Go2↔G1, xArm↔G1; 30 pairs each | R, R_adj | Not run |
| B7 | Prediction check (RQ3) | Off vs rule vs model critic; 30 pairs | Failed takeovers | Implemented; not run |
| B8 | Visual grounding | Cosmos-2B base vs LoRA; 1,741 queries | Points in mask | Done: 33.6% → 58.9% |
| B9 | Memory retrieval | Retrievers on 324 + 669 questions | hit@1 | Done: GraphRAG 90.1% vs BM25 42.6% |

Every benchmark fixes the code version, seeds and scoring script before its first episode and logs every exclusion.
