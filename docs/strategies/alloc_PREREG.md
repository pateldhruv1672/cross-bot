# S8 / E5 pre-registration: allocation strategies (symbolic)

Committed before any held-out run. Code: integration/strategy-alloc (this commit). Design: `docs/strategies/alloc.md`.

## Evidence class
Symbolic: privileged SymbolicWorld (coffee_lab) bodies through the real `RobotRuntime`, in-memory EventLog, discrete-
event virtual time (`crossbot/experiments/alloc_e5.py`). Not physics, not hardware, no real concurrency.

## Conditions and fixed parameters
`claim` (reference, main's default), `fixed`, `discussion_det`, `discussion_llm`, `negotiation_det`, `negotiation_llm`.
window_s 5, stall_s 45, commit_grace_s 10, counter_margin_s 5, tick 1 s, horizon 1200 s virtual, pack defer_s 5,
claim jitter 0, go2 survey duty every 20 s (pack). Estimate as in the design note. No parameter changes after this
commit.

## Scenarios and split
Fleets F3 (go2, g1, xarm7_bimanual) and F4 (+ h1); workloads nominal, burst, dropout (`scenario(seed, fleet, workload)`).
- Dev (used while building the protocols and harness, reported only as dev): seeds 0-9.
- Held-out deterministic conditions (claim, fixed, discussion_det, negotiation_det): seeds 1000-1029 x 2 fleets x 3
  workloads = 720 runs.
- Held-out LLM conditions (discussion_llm, negotiation_llm): seeds 1000-1009 x 2 fleets x 3 workloads = 120 runs
  (model-call budget). Endpoint: shared vLLM (`CROSSBOT_VLM_*` from ~/.config/crossbot/vllm.env on the Spark), model
  recorded per call, temperature 0.0, request seed 1234 + stable per-robot offset, max_tokens 512, thinking off,
  JSON response format, at most 2 concurrent requests, every call logged (prompt, response, latency, usage).

## Metrics
Primary: operator completion rate (completed operator-requested tasks / operator tasks within the horizon); serve
delivered (deliver_tray completed -> `delivered` event); mean operator latency over completed operator tasks
(virtual s); conflicts (double active claims, contradictory commits, commit not honoured, multi-actor tasks, refused
claims, stall fallbacks); allocation messages; LLM calls/errors/invalid/wall s/tokens.
Secondary: allocation latency (offer -> first claim), makespan, all-task completion, assignment (kind -> robot).

## Predictions (stated before the held-out runs)
- P1 dropout: `fixed` has lower operator completion than `claim`, `discussion_det` and `negotiation_det` (it cannot
  reassign work addressed to an offline robot).
- P2 overhead: discussion and negotiation send >0 allocation messages per task (claim/fixed send 0); negotiation has
  higher mean allocation latency than claim in nominal (counter window).
- P3 conflicts: deterministic variants: 0 double active claims, 0 contradictory commits, 0 commit-not-honoured.
- No directional prediction for latency/completion differences between claim, discussion and negotiation in nominal
  and burst, or for the LLM variants (exploratory; stalls/invalid answers reported as they occur).

## Analysis
Per (workload, fleet, condition): means over seeds; paired difference vs `claim` with a percentile bootstrap 95% CI
(10,000 resamples, numpy seed 0) for operator completion, and for mean operator latency on seeds where both
conditions completed every operator task (n reported). Counts for conflicts/messages/LLM. Dev results are reported
separately and never pooled with held-out.

## Stop rules
Each planned scenario runs once; harness errors are recorded, not retried. No tuning or code changes on held-out
results; if a defect is found during held-out runs, stop, record it, and report the affected runs as invalid (any
re-run is a new, separately labelled run at a new commit). If the vLLM endpoint is unreachable for 30 min, the
remaining LLM runs are reported as not run with the reason.

## Not tested here
Real concurrency (simultaneous claims/commits under the Neo4j store), physical execution, Isaac, LLM wall time in the
virtual timeline, multi-task bundles/swaps in negotiation, robots that deliberate while executing (a busy robot is
silent until its task ends).
