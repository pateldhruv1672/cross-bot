# CENTRALIZED BASELINE ONLY (user architecture correction 2026-11-12, issue #47).
# Kept for historical generalization tests; NEVER launch this as the fleet runtime.
# Runtime: python -m crossbot.runtime.robot (one process per robot).
# Launch/monitor-only symbolic harness: python -m crossbot.runtime.harness.
"""TaskRunner: goal -> task graph -> allocation -> execution through each robot's LangGraph agent and AgentCanvas
body graph -> verification in shared memory -> task ledger with evidence. Nothing here names a robot or a site.

Execution of one step:
  1. resolve late-bound variables from the SHARED MEMORY (e.g. which unit a survey found faulty); if memory lacks the
     answer, every robot re-observes once, then the step blocks with the reason;
  2. allocate (crossbot.tasks.allocate) with the current world state; prerequisite actions (navigate, open a door,
     a helper opening a door) are prepended;
  3. run the chosen robot's RobotAgent (LangGraph) for those actions. mode='pinned': the agent's planner returns the
     allocated actions (deterministic); mode='llm': the agent's own LLM plans from its prompt (manifest, memory,
     ledger) and the runner falls back to pinned (recorded as a deviation) if the step's effects are not verified;
  4. verify every effect of the skill against the shared memory (not the simulator) and mark the ledger step
     done_verified with the supporting fact ids as evidence, or blocked with the reason.
"""
from __future__ import annotations
import itertools, json, time
from typing import Any, Dict, List, Optional, Tuple

from ..agent.graph import RobotAgent
from ..core.capability import skill_gaps
from ..core.envpack import load_envpack
from ..core.resume import load_resumes
from ..core.world import SymbolicWorld, WorldBackend, parse_atom
from ..memory.canvas import SharedCanvas
from ..robots.manifests import manifest_for
from ..skills.catalog import load_catalog
from ..skills.registry import load_registry
from .allocate import Allocator
from .graph import TaskGraph, substitute, unresolved

_RUN_IDS = itertools.count()


def mem_holds(g, s, p, o="*") -> List[str]:
    """ids of CURRENT memory facts matching (s, p, o); '*' matches anything."""
    out = []
    for f in list(g.facts.values()):
        if f.valid_to is None and f.predicate == p and (s == "*" or f.subject == s):
            ov = tuple(f.obj) if isinstance(f.obj, list) else f.obj
            if o == "*" or ov == o or str(ov) == str(o):
                out.append(f.id)
    return out


def mem_query(g, query: str) -> List[str]:
    """pred(?x, b) or pred(a, ?x) over current memory facts -> values of ?x (sorted, unique)."""
    _, p, a, b = parse_atom(query)
    vals = set()
    for f in list(g.facts.values()):
        if f.valid_to is not None or f.predicate != p or f.scope != "world":
            continue
        if a.startswith("?") and (b is None or f.obj == b):
            vals.add(f.subject)
        elif b is not None and b.startswith("?") and f.subject == a and isinstance(f.obj, str):
            vals.add(f.obj)
    return sorted(vals)


class PinnedPlanner:
    """LLM stand-in for the agent's plan node: returns the allocated actions one per call, then an empty plan."""
    def __init__(self):
        self.queue: Dict[str, List[Dict[str, Any]]] = {}
        self.calls = 0

    def json(self, prompt: str, images=None, kind: str = "") -> Dict[str, Any]:
        self.calls += 1
        robot = prompt.split('robot "')[1].split('"')[0]
        q = self.queue.get(robot) or []
        return {"plan": [q.pop(0)] if q else [], "ledger_updates": []}


class _DirectBody:
    def __init__(self, backend, robot):
        self.b, self.r = backend, robot

    def observe(self):
        return self.b.observe(self.r)

    def execute(self, step):
        return self.b.execute(self.r, step)


class _RecentRetriever:
    """Light retriever for unit tests (GraphRAG is the default). Returns the most recent current facts."""
    class Hit:
        def __init__(self, fid): self.fact_id = fid

    def index(self, g):
        self.g = g

    def search(self, q, t, k):
        fs = sorted((f for f in self.g.facts.values() if f.valid_to is None), key=lambda f: f.valid_from, reverse=True)[:k]
        return [self.Hit(f.id) for f in fs]


class TaskRunner:
    def __init__(self, pack, registry=None, resumes=None, catalog=None, mode: str = "pinned", agent_llm=None,
                 variant: Optional[str] = None, overrides=None, deployments: Optional[Dict[str, Any]] = None, canvas=None,
                 use_agentcanvas: bool = True, retriever_factory=None, log=None, exclude_robots=()):
        self.pack = load_envpack(pack) if isinstance(pack, str) else pack
        self.catalog = catalog or load_catalog()
        self.registry = load_registry(registry or self.pack.registry) if (registry is None or isinstance(registry, str)) else registry
        self.resumes = resumes or load_resumes()
        self.world = SymbolicWorld(self.pack, self.resumes, self.catalog, self.registry, variant, overrides, deployments, exclude_robots)
        self.alloc = Allocator(self.world, self.catalog, self.registry)
        self.canvas = canvas if canvas is not None else SharedCanvas()
        self.mode, self.agent_llm = mode, agent_llm
        self.pinned = PinnedPlanner()
        self.log = log or (lambda *a: None)
        self._clock = itertools.count(1)
        backend = WorldBackend(self.world)
        self.body_kind = "direct"
        bodies = {}
        if use_agentcanvas:
            try:
                from ..bodies.agentcanvas_body import AgentCanvasBody, register_backend
                name = f"world_{next(_RUN_IDS)}"
                register_backend(name, backend)
                bodies = {r: AgentCanvasBody(r, backend=name) for r in self.world.R}
                self.body_kind = "agentcanvas"
            except ImportError:
                bodies = {}
        for r in self.world.R:
            bodies.setdefault(r, _DirectBody(backend, r))
        self.manifests = {r: manifest_for(self.resumes[r], self.registry, self.catalog) for r in self.world.R}
        rf = retriever_factory or (lambda: None)
        clock = lambda: 1.7e9 + next(self._clock)
        self.agents = {r: RobotAgent(self.manifests[r], bodies[r], self.canvas, self.pinned, retriever=rf(), analyze_with_vlm=False, clock=clock)
                       for r in self.world.R}
        self.llm_agents = {}
        if agent_llm is not None:
            self.llm_agents = {r: RobotAgent(self.manifests[r], bodies[r], self.canvas, agent_llm, retriever=rf(), analyze_with_vlm=False, clock=clock)
                               for r in self.world.R}
            for r in self.world.R:                       # one robot = one local memory, whichever planner drives it
                self.llm_agents[r].local = self.agents[r].local

    # ---------------- helpers ----------------
    def observe_all(self):
        for r, a in self.agents.items():
            a.observe({})

    def chains(self, g: TaskGraph) -> Dict[str, List[str]]:
        """step id -> the steps that continue its holding chain (same object, held_by(object, self) precondition)."""
        out = {}
        for s in g.topo():
            spec = self.catalog.get(s.skill)
            held = [c for c in spec.effects if c.pred == "held_by" and c.b == "self" and not c.negated]
            if not held:
                continue
            obj = s.params.get(held[0].a)
            chain, cur = [], s
            while True:
                nxt = [d for d in g.dependents(cur.id) if any(c.pred == "held_by" and c.b == "self" and d.params.get(c.a) == obj
                                                             for c in self.catalog.get(d.skill).pre)]
                if not nxt:
                    break
                cur = nxt[0]; chain.append(cur.id)
            out[s.id] = chain
        return out

    def verify(self, skill: str, params: Dict[str, Any], robot: str) -> Tuple[bool, List[str], List[str]]:
        spec = self.catalog.get(skill)
        ev, missing = [], []
        for c in spec.effects:
            if c.derived:
                continue
            p, a, b = c.bind(params, robot)
            for v in (a if isinstance(a, list) else [a]):
                ids = mem_holds(self.canvas.g, v, p, "*" if b is None else (b if b != "*" else "*"))
                if c.negated:
                    if ids:
                        missing.append(f"memory still has {p}({v}, {b})")
                elif not ids:
                    missing.append(f"memory has no {p}({v}, {b})")
                else:
                    f = self.canvas.g.facts[ids[-1]]
                    ev.append(f"{f.id}: {p}({v}, {b}) observed by {f.observer}")
        return not missing, ev, missing

    def _run_agent(self, robot: str, actions: List[Dict[str, Any]], task_id: str, label: str, use_llm: bool):
        if use_llm and robot in self.llm_agents:
            a0 = actions[-1]
            goal = (f"Task step '{label}'. Do exactly this and nothing else: action \"{a0['action']}\" with target \"{a0.get('target')}\" "
                    f"and args {json.dumps(a0.get('args') or {})}."
                    + (f" First do: {', '.join(x['action'] + '(' + str(x.get('target')) + ')' for x in actions[:-1])}." if len(actions) > 1 else "")
                    + " When it has succeeded (see history), return an empty plan.")
            return self.llm_agents[robot].run(goal, task_id=task_id, max_steps=len(actions) + 1)
        self.pinned.queue[robot] = [{"step": i + 1, "action": x["action"], "target": x.get("target"), "args": x.get("args") or {}}
                                    for i, x in enumerate(actions)]
        return self.agents[robot].run(f"Task step '{label}': " + "; ".join(f"{x['action']}({x.get('target')})" for x in actions),
                                      task_id=task_id, max_steps=len(actions) + 1)

    # ---------------- main loop ----------------
    def run(self, graph: TaskGraph, decomposition: Optional[Dict[str, Any]] = None, use_llm_agents: bool = False) -> Dict[str, Any]:
        t_start = time.time()
        g, w = graph, self.world
        self.canvas.ledger_open(g.task_id, g.goal, [s.id for s in g.steps], by="task_runner")
        self.observe_all()
        env: Dict[str, Any] = dict(g.params)
        chains = self.chains(g)
        report = {"env_pack": self.pack.name, "variant": w.variant, "registry": self.registry.source, "goal": g.goal, "graph": g.to_dict(),
                  "decomposition": decomposition, "fleet": list(w.R), "body": self.body_kind, "mode": "llm" if use_llm_agents else "pinned",
                  "capability_table": self.alloc.capability_table(g.steps), "steps": [], "bindings": {}, "deviations": []}
        done, blocked = set(), {}
        for s in g.topo():
            if any(a in blocked or a not in done for a in s.after):
                blocked[s.id] = "a prerequisite step did not complete"; self.canvas.ledger_update(g.task_id, s.id, "blocked", "task_runner", [blocked[s.id]])
                report["steps"].append({"id": s.id, "status": "blocked", "reason": blocked[s.id]}); continue
            # 1. bindings that are due
            for var, b in g.bindings.items():
                if var in env or (b["after"] not in done):
                    continue
                q = substitute(b["query"], env)
                vals = mem_query(self.canvas.g, q)
                if not vals:
                    self.observe_all(); vals = mem_query(self.canvas.g, q)
                if vals:
                    env[var] = vals[0]
                    report["bindings"][var] = {"query": q, "value": vals[0], "all": vals, "source": "shared memory"}
            params = substitute(s.params, env)
            need = unresolved(params)
            if need:
                blocked[s.id] = f"unresolved variables {need}: memory has no answer to " + "; ".join(substitute(g.bindings[v]["query"], env) for v in need if v in g.bindings)
                self.canvas.ledger_update(g.task_id, s.id, "blocked", "task_runner", [blocked[s.id]])
                report["steps"].append({"id": s.id, "skill": s.skill, "status": "blocked", "reason": blocked[s.id]}); continue
            skill = self.catalog.canonical(s.skill)
            tail = [(self.catalog.canonical(g.step(x).skill), substitute(g.step(x).params, env)) for x in chains.get(s.id, [])]
            entry = {"id": s.id, "skill": skill, "params": params, "attempts": []}
            excluded: Dict[str, str] = {}
            ok = False
            for attempt in range(2):
                al = self.alloc.allocate(skill, params, tail, exclude=excluded, prefer=s.prefer)
                rec = {"chosen": al["chosen"] and {k: al["chosen"][k] for k in ("robot", "est_s", "preferred", "policy")},
                       "candidates": [(c["robot"], c["est_s"]) for c in al["candidates"]], "refused": al["refused"]}
                entry["attempts"].append(rec)
                if al["chosen"] is None:
                    break
                rid = al["chosen"]["robot"]
                self.canvas.ledger_update(g.task_id, s.id, "in_progress", rid)
                fp = self.catalog.get(skill).first_param()
                tgt_in_args = fp is None or isinstance(params.get(fp), list)       # lists (survey targets) travel in args
                main = {"robot": rid, "action": skill, "target": None if tgt_in_args else params.get(fp),
                        "args": {k: v for k, v in params.items() if tgt_in_args or k != fp}}
                seq = al["chosen"]["prerequisites"] + [main]
                runs = []
                for robot, grp in itertools.groupby(seq, key=lambda x: x["robot"]):
                    grp = list(grp)
                    use_llm = use_llm_agents and robot == rid
                    try:
                        out = self._run_agent(robot, grp, g.task_id, s.id, use_llm)
                    except Exception as e:                       # e.g. malformed LLM JSON: record, fall back to pinned
                        if not use_llm:
                            raise
                        report["deviations"].append({"step": s.id, "robot": robot, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                        out = self._run_agent(robot, [x for x in grp if not self._done_action(x)], g.task_id, s.id, False)
                        use_llm = False
                    hist = out.get("history", [])
                    runs.append({"robot": robot, "actions": [f"{x['action']}({x.get('target')})" for x in grp],
                                 "history": [{"action": h["action"], "target": h.get("target"), "success": h["success"], "failure_reason": h.get("failure_reason")} for h in hist],
                                 "agent": "llm" if use_llm else "pinned", "warnings": out.get("warnings", [])})
                    if use_llm:
                        good, _, _ = self.verify(skill, params, rid) if robot == rid else (True, [], [])
                        if not good:
                            report["deviations"].append({"step": s.id, "robot": robot, "llm_history": runs[-1]["history"], "warnings": out.get("warnings", [])})
                            out = self._run_agent(robot, [x for x in grp if not self._done_action(x)], g.task_id, s.id, False)
                            runs.append({"robot": robot, "actions": "pinned fallback", "history": [{"action": h["action"], "target": h.get("target"), "success": h["success"], "failure_reason": h.get("failure_reason")} for h in out.get("history", [])], "agent": "pinned"})
                rec["runs"] = runs
                good, ev, missing = self.verify(skill, params, rid)
                if good:
                    self.canvas.ledger_update(g.task_id, s.id, "done_verified", rid, ev)
                    rec["evidence"] = ev; ok = True; entry["robot"] = rid; break
                fails = [h for r_ in runs for h in r_["history"] if not h["success"]]
                rec["failure"] = missing + [f"{h['action']}({h['target']}): {h['failure_reason']}" for h in fails]
                excluded[rid] = '; '.join(rec['failure'])[:300]
            if ok:
                done.add(s.id); entry["status"] = "done_verified"
            else:
                last = entry["attempts"][-1] if entry["attempts"] else {}
                reason = ("no capable robot: " + json.dumps(last.get("refused"))) if not last.get("chosen") else "; ".join(last.get("failure", []))
                blocked[s.id] = reason; entry["status"] = "blocked"; entry["reason"] = reason
                self.canvas.ledger_update(g.task_id, s.id, "blocked", "task_runner", [reason[:500]])
            report["steps"].append(entry)
            self.log(f"[{s.id}] {entry['status']} " + (entry.get("robot") or entry.get("reason", "")[:160]))
        # success conditions: memory (what the team knows) and ground truth (what is true in the world)
        succ = []
        for c in g.success:
            neg, p, a, b = parse_atom(substitute(c, env))
            succ.append({"condition": substitute(c, env), "memory": bool(mem_holds(self.canvas.g, a, p, b if b else "*")) != neg,
                         "world": w.facts.holds(a, p, b if b else "*") != neg})
        report["success"] = succ
        report["achieved"] = bool(succ) and all(x["memory"] and x["world"] for x in succ)
        report["ledger"] = json.loads(json.dumps(self.canvas.ledger.get(g.task_id), default=str))
        report["world_log"] = w.log
        report["sim_time_s"] = round(w.t, 1)
        report["wall_s"] = round(time.time() - t_start, 2)
        report["agent_plan_calls"] = {"pinned": self.pinned.calls}
        return report

    def _done_action(self, x) -> bool:
        return x["action"] == "navigate_to" and self.world.facts.holds(x["robot"], "near", x.get("target"))
