# Cross-Bot LangGraph robot teams: core contract (v1)

Owner: core (`crossbot/agents/team/core/`, branch `agents/team-core`, merged into `agents/langgraph-teams`).
Robot teams (`crossbot/agents/team/<robot>/`) build ONLY on this API. Need a change in core? Write a request under
Firebase `cross-bot/state/parallelRun/agentTeams/split/requests/<your-key>`; do not edit core files.

## 1. Shape of a robot
One OS process per robot (`python -m crossbot.agents.team.core.proc`). It holds one `RobotTeam` = one LangGraph
`StateGraph(TeamState)`:

```
START -> <planner> --Command(goto)--> <safety> --veto--> <planner>
                                        \--ok (approval: interrupt())--> Send(<worker for the skill>) + Send(<every fanout monitor>)  [parallel]
         workers + monitors -> <audit> -> [<verifier> if the skill is in its spec.after] -> <planner> ... -> END
```
* The planner is the supervisor and the only node that routes with `Command(goto=...)`.
* Every other agent is its own compiled subgraph (`Agent.build()`, schema `AgentIO{inp, out, work}`): it receives the
  team state as `inp` and returns a team-state update as `out`.
* No central planner between robots. Robots coordinate ONLY through (a) the Store (shared memory) and (b) handover tasks
  on the EventLog (`HandoverTools`).
* Persistence: SQLite checkpointer per robot (`state_dir/<robot>/team_checkpoints.sqlite`); one thread per handled task
  (`<robot>|<task_id>|<n>`); a restarted process resumes its unfinished thread from the checkpoint.

## 2. Team factory (what each team module exports)
```python
# crossbot/agents/team/xarm/__init__.py   (likewise g1, go2)
from crossbot.agents.team.core import AgentSpec, PlannerAgent, ExecutorAgent, MonitorAgent, SafetyNode, MemoryAuditNode, VerifierAgent, RobotTeam
def build_team(ctx) -> RobotTeam:
    planner = XarmPlanner(AgentSpec("xarm_planner", "planner", "...", model="qwen3.5-35b-a3b"), ctx)
    agents = [XarmMonitor(AgentSpec("xarm_monitor", "monitor", "...", model="cosmos-reason2-8b", fanout=True), ctx),
              XarmExecutor(AgentSpec("xarm_executor", "executor", "...", handles=["*"]), ctx),
              XarmSafety(AgentSpec("xarm_safety", "safety", "..."), ctx, rules=[per_arm_reach]),
              MemoryAuditNode(AgentSpec("xarm_audit", "audit", "..."), ctx)]
    return RobotTeam(ctx, planner, agents)
```
Launch: `--teams xarm7_bimanual=crossbot.agents.team.xarm:build_team g1=crossbot.agents.team.g1:build_team go2=crossbot.agents.team.go2:build_team`.
Robot ids are resume ids: `xarm7_bimanual`, `g1`, `go2`. Agent names: unique, `[A-Za-z0-9_-]+` (no dots).
Team rules enforced by `RobotTeam`: exactly one `SafetyNode`, exactly one `MemoryAuditNode`, >= 1 executor/worker.

## 3. AgentSpec
`AgentSpec(name, role, description="", tools=[], model=None, handles=[], fanout=False, after=[])`
* `role` in `planner | executor | worker | monitor | safety | audit | verifier`.
* `handles`: skills routed to this executor/worker (`"*"` = catch-all; a specific handler wins, e.g. G1 navigation
  `handles=["navigate_to", "carry", "open_door"]`).
* `fanout=True`: runs in parallel (`Send`) alongside EVERY execution (monitor, customer memory, safety watch).
* `after=[skills]` (verifier): runs after those skills, before the planner sees the result (e.g. G1 tray verifier
  `after=["place", "carry"]`).
* `model`: documentation of the model the agent uses (`qwen3.5-35b-a3b`, `cosmos-reason2-8b`, `sam3`, or None = code).

## 4. TeamState (shared by every node; `crossbot/agents/team/core/state.py`)
Scalars (ONE writer per superstep): `robot, mode ("task"|"duty"), task {task_id, kind, env, payload, token, status},
phase (intake|running|completed|failed|declined|released|idle), step {skill, params, arm, agent, why}, plan, reasoning,
feedback, result, verdict {ok, vetoes, approval}, planner_calls, fails_in_row, outcome`.
Append-only (safe for parallel writers): `history, route, vetoes, observations, audits, handovers`; merged dict: `scratch`.
* `history` entries: `{skill, params, arm, ok, why, executed, agent, evidence, backend}` (written by audit, safety vetoes,
  planner rejections/offers). This is what the planner reasons over.
* `route` entries: `{agent, role, t, note}`; use `self.visit(note)` to produce one (also journalled).
* Team-specific data: put it in `scratch` (e.g. `scratch["tray_level_deg"]`) or in the Store.

## 5. Base classes (override what you need)
| Class | Default behaviour | Override |
|---|---|---|
| `PlannerAgent` | claim decision (Qwen, JSON `{claim, why}`), fresh precondition re-check -> accept, closed-loop goal planning one step per call (reuses `runtime/task_planner.build_prompt` + team + handover-kind block), routes step to `handler_for(skill)`, `offer_handover` steps, completes with evidence when success atoms hold, then pack-declared follow-ons it did not offer itself (labelled `pack_emits_fallback`) | `prompt(state, check)`, `decide_claim(state)`, `duty_step(state)` + `duty_every_s`, limits `max_exec/max_calls/max_fails` |
| `ExecutorAgent` | fencing check (claim token still mine), `ctx.body.execute(catalog, skill, params)`, progress event (renews lease) | `run(state)` -> `{"result": {...success, failure_reason, backend, evidence}}` |
| `MonitorAgent` | `ctx.body.observe()` -> facts into shared memory | `run(state)` with Cosmos / SAM 3; return `{"observations": [...]}` |
| `SafetyNode(spec, ctx, rules=[...], approval_rules=[...])` | base vetoes: skill on body + args are memory entities, claim current, `state_dir/<robot>/STOP` file, catalog preconditions that are memory facts (e.g. place needs held_by) | add `rules` `(step, state, ctx) -> reason|None` (per-arm reach, people clearance, tilt); `approval_rules` -> interrupt; `explain()` may use an LLM for wording only |
| `MemoryAuditNode` | effects vs fresh memory, audit record `("robot", id, "audit")`, conflicts `("world", "conflicts")`, history entry, fails_in_row | `run(state)` (keep the history entry) |
| `VerifierAgent` | runs `check(state) -> reason|None` after `spec.after` skills, failure -> planner feedback | `check(state)` |
| `Agent` | one node calling `run(state)` | `graph(g)` for multi-node subgraphs over `AgentIO` |

Safety is hard: a veto never reaches a worker; a rule that raises is a veto (fail closed). The LLM cannot override it.

## 6. TeamContext `ctx` (every agent has `self.ctx`)
`robot, pack, catalog, registry, resume, caps, canvas (SharedCanvas, Neo4j ns), log (HandoverLog), body (BodyAdapter),
store (Neo4jTeamStore), planner (QwenPlanner), state_dir, execution_mode, approvals, extra{}`; helpers `journal(kind, **kw)`,
`refresh()`, `mem()` (provenance-filtered view for actuation decisions), `memory_ids()`.

## 7. Shared memory: `Neo4jTeamStore` (LangGraph `BaseStore`)
* `("world",)`: shared world facts of the canvas. `store.search(("world",), filter={"subject": "guest_1", "predicate": "sitting_at"})`;
  `store.put(("world",), key, {"subject", "predicate", "obj", "source", "evidence"?, "confidence"?})` (source REQUIRED:
  perception | interaction | privileged_sim ...); `put(..., None)` retracts fact `key`.
* `("world", <name>, ...)`: shared items any robot reads/writes (e.g. `("world", "customers")` registry, `("world", "conflicts")`).
* `("robot", <id>, ...)`: a robot's own memory (others may read).
* `("handover",)`: read-only view of handover tasks (`get(task_id)`, `search(filter={"status": "offered"})`). Writes raise.

## 8. Handover tools (`HandoverTools(ctx)`; the only cross-robot coordination)
`open_offers()`, `kinds_text()`, `offer(kind, params, cause, evidence, recipient, vouched)`, `claim(task)`,
`check_preconditions(task)`, `accept(task, token, env)`, `progress(task, token, payload, n)`, `complete(task, token, outcome, evidence)`,
`fail / release / reject`, `publish(kind, payload, ...)`, `still_mine(task, token)`. All journalled; the EventLog refuses
illegal transitions (lease, token, fencing). Kinds/params/success atoms come from the env pack (`envs/coffee_lab/pack.yaml`);
`serve_coffee` (xArm-type), `deliver_tray` (G1-type), `locate_person` (Go2-type).
Planner step to offer: `{"skill": "offer_handover", "params": {"kind": "deliver_tray", "cup": "mug_1", "person": "guest_1"}}`.

## 9. Models
* Planner (one per robot): `QwenPlanner()` -> Qwen3.5-35B-A3B-FP8, `CROSSBOT_QWEN_URL` (default `http://127.0.0.1:8002/v1`,
  laptop: `http://100.104.2.79:8002/v1`), model `qwen3.5-35b-a3b`, thinking OFF. `ask(prompt)`, `ask_json(prompt, key)`.
* Vision: Cosmos-Reason2-8B `:8001`, SAM 3 `:18741/:18742` (laptop: ssh spark tunnel). Teams own their vision clients
  (put handles in `ctx.extra`).

## 10. Bodies (symbolic first, then live)
`BodyAdapter(client, robot, canvas)`: `execute(catalog, skill, params)`, `observe(full=False)`, `ingest(out, facts)`,
`safe_stop()`; provenance `privileged_sim` on the symbolic world (labelled privileged_evaluation), the result's own source on
live executors. Live: `launch --backend live --live-dir D --live-route g1=g1_exec xarm7_bimanual=xarm_exec`
(`runtime/physics_bridge.LiveWorldServer`, cmd/res protocol). Isaac only on the laptop, one process, `laptopIsaacClaim`.

## 11. Running
```
cd <worktree>; env -u PYTHONPATH ~/Dhruv/xarm_bimanual/.venv_crossbot/bin/python -m crossbot.agents.team.core.launch \
   --out ~/Dhruv/sim-eval/agent_teams/<run> [--teams ...] [--request serve_coffee] [--events '[{"at_s":30,"set_fact":["guest_2","sitting_at","table_b"]}]']
```
Outputs: `summary.json` (agent counts, agents that ran, visits per agent, planner calls, vetoes, handovers), `report.json`
(timeline, tasks, ground truth), `local/<robot>/{team_journal.jsonl, planner_calls/*.txt}`, `logs/<robot>.log`.
Disposable Neo4j namespace `test:agent_teams:*`, wiped after the run unless `--keep-ns`.
Example team for any robot: `crossbot.agents.team.core.example:build_team` (5 generic agents; proves the API, not a robot's team).

## 12. Labels
The example team and pack `emits` fallback are labelled in journals. The old recipe runtime (`crossbot.runtime.harness
--agents pinned|llm`) and `envs/coffee_lab/baselines/scripted_recipes.yaml` stay as the baseline; nothing in core reads recipes.
