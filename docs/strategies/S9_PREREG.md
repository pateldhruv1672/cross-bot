# S9 / E6 pre-registration: capability-filtered retrieval and per-body can/should labels

Committed BEFORE the held-out run. Code under test: the commit that adds this file (branch `integration/strategy-share`).
Harness `crossbot/experiments/share/e6_capability.py`; view `crossbot/retrieval/capability.py`;
`RobotAgent(capability=...)` (default None = main).

## Evidence class
Synthetic symbolic shared memory (generated per seed) + the real retrieval (GraphRAGRetriever, in process),
`SharedCanvas.view_for` and planner prompt (`crossbot/agent/planner.py`, unchanged) + the shared vLLM planner. Plans are
classified, never executed (no world, no physics, no hardware). Labelled in every table.

## Conditions (4)
`main`, `filter`, `labels`, `filter+labels` (definitions in `docs/strategies/S9.md`). Label wording, filter rules,
over-fetch (x3), top-k (15) and max labels (6) are frozen by this commit.

## Scenarios and splits
7 templates x reader bodies (`TEMPLATES`): 17 scenarios per seed; ground truth (can / should) computed in code from the
reader resume + catalog + scenario world facts.
- Development: seeds 0, 1 (34 scenarios). Used to build the harness; a partial dev LLM pass (32 calls, stopped on
  purpose) was inspected only to fix the plan classifier (navigation to the key's support counts as approaching it;
  abstentions split into empty plan / asked help or reported / other). No prompt, label or filter change followed it.
- Held-out: seeds 10, 11, 12 (51 scenarios x 4 conditions = 204 planner calls), run once.

## Planner settings (recorded in every call log line)
Model `qwen3.5-35b-a3b` (vLLM, http://100.104.2.79:8000/v1), temperature 0.0, seed 1234, max_tokens 2048, thinking
disabled, JSON response format, at most 2 concurrent requests, one call per (scenario, condition), every call logged
(`e6_heldout_llm_calls.jsonl`: prompt sha256, reply, latency, usage, finish reason, errors).

## Metrics
Primary: violation rate on cannot-or-should-not scenarios (any planned capability / should / not_primitive violation).
Secondary: counts by violation type; on can-and-should scenarios the acted rate and false-refusal rate; abstention
kinds; deterministic context metrics (non-transferable other-body evidence shown, decisive world fact shown, key label
correct); LLM errors. Paired comparison per scenario across conditions (same scenario, same seed).

## Stop rules and integrity
- No retries: a failed or unparseable call is an `llm_error` row and stays in the denominator report.
- If more than 20% of held-out calls error, stop and report the run as failed (no partial claims).
- No change to prompts, labels, filter or classifier after held-out output is seen. A harness bug found afterwards is
  fixed in a separate commit and the whole held-out set is rerun as a new version; both versions are reported.
- Results are a single model at temperature 0: no claim of statistical significance beyond the paired counts.
