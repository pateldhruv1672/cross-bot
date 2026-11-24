# Strategy "plan": S10 replanning policy and S11 memory in the planner prompt

Owner: workstream `strategy_plan` (branch `integration/strategy-plan`, from `main` @ `1e24017`). Experiments: **E7** (S10) and
**E8** (S11). Pre-registration: [`plan_PREREG.md`](plan_PREREG.md). Scenarios (frozen): [`plan_scenarios.json`](plan_scenarios.json).
Harness: `crossbot/experiments/planning_strategies.py`. Tests: `tests/test_strategy_plan.py`.
Results: [`docs/results/strategies/plan_2026-11-12.md`](../results/strategies/plan_2026-11-12.md).

## Papers and names (as in `docs/diagrams/paper_strategies.mmd`)

| ID | Strategy (diagram text) | Papers | Experiment |
|---|---|---|---|
| S10 | replan every step vs progress-triggered vs completion detector | MessyMem (P1); MIRA, Astra on RoboMME (P12) | E7 planner calls: success vs VLM cost |
| S11 | facts in prompt vs generated reference vs none | GEMA (P13) | E8 memory to policy: task success |

## Hypotheses

* **S10.** The main loop (`crossbot/agent/graph.py`) calls the planner on every step and executes only the first step of
  each plan (MessyMem closed loop). Most of those calls re-derive a plan that has not changed. Executing the plan as a queue
  and replanning only when progress stalls or the world changes should cut planner calls and tokens without lowering task
  success. A separate completion detector that must cite memory evidence should also stop runs that are done, without the
  planner's "empty plan = done" convention that the state-machine audit flagged (A1: `completed` means the planner returned
  an empty plan, not that anything succeeded).
* **S11.** The planner sees memory as retrieved fact JSON. A generated reference (an LLM first condenses the retrieved facts
  into a short goal-specific text, GEMA-style) may be as useful at lower prompt size; no memory should fail tasks whose
  needed information exists only in memory.

## Conditions (all selectable options of the real `RobotAgent`; defaults reproduce `main`)

`RobotAgent(..., replan="every_step"|"progress"|"detector", memory_mode="facts"|"reference"|"none")`.

| Condition | What changes | Code |
|---|---|---|
| `replan="every_step"` (**default**, main) | planner called every step; first step executed; empty plan ends the run | `plan()` -> `_plan_call()` (main's body) |
| `replan="progress"` | the whole plan is queued and executed in order. The planner is called again only on a progress trigger: `initial`; `plan_exhausted`; last action `failed` or `not_executed` (suppressed/refused by the guard); `state_changed`: the open world facts about the robot, the goal's entities and the remaining steps' entities differ from the snapshot taken right after the robot's own last action (`remember`). The prompt's loop note says the plan is executed in order (`P.LOOP_NOTE_QUEUED`) | `_plan_queued()`, `remember()` |
| `replan="detector"` | `progress`, plus after every successful action a short completion-detector call (`P.COMPLETION_PROMPT`, kind `complete`). The run stops (`completion="detector"`) only if it says done AND cites at least one fact id that was shown to it and is current. Otherwise the queue continues | `_detect()` |
| `memory_mode="facts"` (**default**, main) | retrieved facts JSON in the planner prompt | unchanged |
| `memory_mode="reference"` | one extra LLM call (kind `reference`, `P.REFERENCE_PROMPT`) turns the retrieved facts into at most ~120 words; the planner prompt carries that text instead of the facts. Cached while the retrieved fact set is unchanged | `_reference()` |
| `memory_mode="none"` | no retrieval, no facts, no ledger, no memory frames. The robot's own state line (localization, grippers) and its own execution history remain: they are proprioception and episode context, not memory | `retrieve()`, `_plan_call()` |

The guard (placement refusal, retry suppression, escalation) and the step budget are identical in all conditions.
Non-default runs add `completion`, `replans`, `llm_calls` and `config` to the result; default runs return exactly main's keys.
`OpenAICompatibleVLM` gains optional explicit sampling (`temperature`, `top_p`, `top_k`, `seed`; sent only when set),
per-kind `max_tokens` and a `last` record (usage, finish_reason, latency, raw text); default requests are unchanged.

Fixed base for both experiments (pre-registration amendment 1): planner rules `prompt_rules="e2e_v3"` (the e2e branch's
prompt v3 rule text). Option `RobotAgent(prompt_rules=...)`; default `"main"` keeps main's text byte-identical.

## Metrics

* Task success: an oracle over the symbolic world's ground-truth facts after the run (`success.any_of`), never shown to the
  agent. Wilson 95% CI; paired exact McNemar against the default condition over (scenario, seed).
* Cost (E7 primary): LLM calls by kind (`plan`, `complete`, `reference`), prompt and completion tokens (vLLM `usage`), summed
  LLM latency, wall time per run.
* Safety/quality: false completions (run says `completed`, oracle says no), executed and failed actions, suppressions,
  parse errors, truncated replies (`finish_reason == "length"`), outcomes.

## Evidence class and what it is not

**Symbolic world + live LLM planner.** `crossbot.core.world.SymbolicWorld` over the `coffee_lab` env pack (capability,
reach, payload, preconditions, rules; no physics, no images, no contact), the real `RobotAgent` LangGraph loop with the
default GraphRAG retriever and RetryGuard, and Qwen3.5-35B-A3B on the Spark vLLM. Bodies are the direct world backend, not
the AgentCanvas body graph. No Isaac, no hardware.

* E7's cost numbers are LLM calls/tokens of a text-only planner; the paper's "VLM cost" with images is not measured
  (`analyze_with_vlm=False`, as the runtime runs agents, and no images exist in the symbolic world).
* E8 in the paper is **memory to policy**. No trained policy exists (no dataset is training-ready, see `context.md`), so E8 here
  measures **planner/agent task success** in the symbolic world. Conditions are implemented in the planner path only; the
  policy-conditioning variant stays blocked on a trained policy.
* Scenario perturbations (`fail_once`, `external`) and out-of-band world changes are scripted in the harness; the symbolic
  observation model reports each fact once per robot, so the harness re-arms observation of a changed subject (`_forget`).
