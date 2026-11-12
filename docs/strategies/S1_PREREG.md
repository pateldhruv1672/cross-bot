# S1 pre-registration (memory ablation)

Committed BEFORE any held-out run. Design: `S1.md`. Code: the commit that adds this file (branch `integration/strategy-mem`,
base main `1e24017`).

**Development (not reported as results).** Seeds 0, 1, 2 (`configs/bench/strategies/s1_dev.yaml`) were run while building the
harness. Changes made after looking at dev output: keyframes moved from fact-graph entities into the KeyframeBank with the
`candidate_pool` stage (as on main), visual-detail questions name the object, outcome questions also accept the effect
fact, and the reader for those kinds. No parameter in `WorldParams` was tuned to favour a condition.

**Held-out.** Seeds 20-24, never generated before this commit (S0 used 0-2 and 10-12). One run of
`configs/bench/strategies/s1_heldout.yaml`, template wording, 20 questions per type (fewer where the world has fewer).

| fixed | value |
|---|---|
| world | `WorldParams` defaults: 240 min, 40 distractor objects, 8 people, p_obs 0.9, p_success 0.85, p_silent 0.5, vlm_error 0.05, kf_blank 0.1, 12 visual details, no S2 noise |
| conditions | S1_scene_graph, S1_analyzer, S1_keyframes, S1_full |
| retrievers | bm25, temporal, graphrag (in-process); top-10 to the reader; frame selection 8 -> 4 |
| reader | deterministic (`memworld.read`, `visual_read`, `answer`); visual answer overrides facts for outcome and visual-detail questions only |

**Primary metric:** answer correctness (`answer`), GraphRAG, all question types, paired by (world, question).
**Primary contrasts** (`contrasts` P1-P5 in the config): full - scene graph; analyzer - scene graph; keyframes - scene graph;
full - analyzer; full - keyframes. Paired bootstrap over questions, 2000 resamples, 95% CI. Reading: CI above 0 = helps,
below 0 = hurts, containing 0 = no detectable effect at this n. **Secondary:** hit@1, per-type answer (action outcome,
visual detail, contents, capability), the same contrast for BM25 and temporal, frame_hit, memory current-location accuracy.
No multiple-comparison correction; secondary results are descriptive.

**Expected direction (stated before the run):** analyzer helps action-outcome and capability questions (silent body
failures); keyframes help visual-detail and outcome questions; location questions are unchanged by either. Contents may get
WORSE with the analyzer (a cabinet snapshot goes stale while objects keep moving).

**Stop rules.** One held-out run; no changes to code, parameters, questions or reader after it starts. If it crashes from an
implementation bug, the fix is committed with a note and the WHOLE held-out run repeated; the crash and fix are reported.
No retries to improve numbers, no seed swaps, no dropping questions. Optional secondary run: the same config with
`--store` (disposable Neo4j :7705, memory imported and re-loaded, adds `n4j_graphrag`); reported separately, labelled.

**Not tested here:** real VLM analyzer accuracy, real images, an LLM reader, paraphrased wording, the runtime agents (which
currently run with `analyze_with_vlm=False`), physical robots.
