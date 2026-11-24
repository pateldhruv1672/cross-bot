# S2 pre-registration (keep source vs rewrite, evidence-gated writes, routine reversal)

Committed BEFORE any held-out run. Design: `S2.md`. Code: the commit that adds this file (branch `integration/strategy-mem`,
base main `1e24017`).

**Development (not reported as results).** Seeds 0, 1, 2 with `configs/bench/strategies/s2_dev.yaml`. Changes made after
looking at dev output: in routine worlds a seated person leaves instead of switching seats (so a habit is observable), the
people event rate is 0.35/min and routine objects are chosen 8x more often for moves (dev memories had too few episodes to
learn any routine). Gate and routine parameters were set before the first dev run and not changed.

**Held-out.** Seeds 20-24, never generated before this commit. One run of `configs/bench/strategies/s2_heldout.yaml`.

| fixed | value |
|---|---|
| world | S1 defaults + 720 min, misdetect 0.06/min (confidence 0.30-0.55, with evidence), inference 0.04/min (no evidence, confidence 0.75), 20% of true observations low-confidence (0.35-0.55), routines on (8 people, 8 objects, p_habit 0.75, half switch at 50%) |
| gate | min confidence 0.6, corroboration window 1800 s, same-observer separation 120 s, evidence required, trusted = perception, interaction, affordance |
| routines | consolidation every 15 min, min 3 episodes, windowed: window 5, reverse at >= 3 votes |
| conditions | S2_append_open, S2_append_gated, S2_rewrite_open, S2_rewrite_gated, S2_routine_none, S2_routine_frozen, S2_routine_cumulative |
| retrievers / reader | as S1 (bm25, temporal, graphrag; deterministic reader; keyframes on in all S2 conditions) |

**Primary metric:** answer correctness, GraphRAG, paired by (world, question), bootstrap 2000, 95% CI.
**Primary contrasts:** H1a append vs rewrite on history questions (previous location, as-of location, previous routine);
H2a gated vs open (append) on current-state questions (current location, person, room); H3a-c windowed routine vs none,
frozen, cumulative on routine questions. **Checks / secondary:** H1b (append vs rewrite on current state, expected ~0),
H1c, H2b (stale-above-gold), H2c (all types), H2d (gate cost on history), H3d; memory-level current-location accuracy and
wrong rate, routine final accuracy, reversal latency, never-reversed, false flips (descriptive, n = 5 worlds).

**Expected direction (stated before the run):** H1a positive and large (rewrite keeps no history), H1b ~0. H2: the gate
removes inference claims and most misdetections but delays low-confidence true changes; the sign on current-state
answers is NOT predicted (dev seeds showed both signs per world). H3: windowed > frozen and > none; windowed vs cumulative
not predicted. Rewrite memories cannot learn routines from storage (one stored value per subject): reported, not hidden.

**Stop rules:** as S1 (one run, no changes after it starts, crash -> fix + full rerun reported, no retries or seed swaps).
Optional `--store` secondary run as S1 (rewrite memories are imported as plain facts).

**Not tested here:** the trust-monotone supersession of `integration/memory-deploy-filter` (unmerged; not re-implemented),
real noise rates, real routines, an LLM reader, hardware.
