"""Agent base classes. Every agent is its own compiled LangGraph subgraph (AgentIO schema: inp = the team state it was
given, out = the team-state update it returns); the parent RobotTeam graph wraps it in a node. Subclass and override
run() (one-node agent) or graph() (multi-node agent with its own tools).

    PlannerAgent      the robot's ONE reasoning planner (Qwen3.5-35B) and the team supervisor: Command(goto=...)
    ExecutorAgent     runs one skill through the body (symbolic world or live Isaac executor); fenced by the claim
    MonitorAgent      fan-out alongside execution: fresh observation into shared memory (override for Cosmos / SAM 3)
    SafetyNode        HARD rule checks before anything moves; the LLM may explain a veto but can never override one
    MemoryAuditNode   expected effects vs fresh memory after each step; provenance-tagged audit + conflict flags
    VerifierAgent     optional post-step check for named skills (e.g. tray carried level and placed at the right table)
"""
from __future__ import annotations
import json, time
from typing import Any, Callable, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from .spec import AgentSpec


class AgentIO(TypedDict, total=False):
    inp: Dict[str, Any]      # the team state handed to this agent
    out: Dict[str, Any]      # the update it returns to the team state
    work: Dict[str, Any]     # agent-internal scratch between its own nodes


class Agent:
    def __init__(self, spec: AgentSpec, ctx):
        self.spec, self.ctx = spec, ctx

    @property
    def name(self) -> str:
        return self.spec.name

    # ---- override one of these ----
    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """One-node agent: read the team state, return a team-state update."""
        return {}

    def graph(self, g: StateGraph) -> str:
        """Multi-node agents: add nodes over AgentIO and return the entry node name; the exit node must write io['out'].
        Default: a single node calling run()."""
        g.add_node("run", lambda io: {"out": self.run(io["inp"]) or {}})
        g.add_edge("run", END)
        return "run"

    # ---- framework ----
    def build(self):
        g = StateGraph(AgentIO)
        entry = self.graph(g)
        g.add_edge(START, entry)
        return g.compile(name=self.name)

    def visit(self, note: str = "", **kw) -> Dict[str, Any]:
        rec = {"agent": self.name, "role": self.spec.role, "t": round(time.time(), 3), "note": note[:300], **kw}
        self.ctx.journal("route", **rec)
        return rec


class ExecutorAgent(Agent):
    """Runs state['step'] on the body. Fencing: refuses to dispatch if the claim token is no longer current.
    approach_first (OPT-IN, issue F4; off by default and in every team with a Navigation agent): a spatial skill
    (pre reach/near(self, target)) on a target a mobile robot is not near in memory is preceded by navigate_to(target),
    the baseline runtime's semantics (runtime/robot.prereqs). Every use is recorded as fallback F4.
    The planner's arm choice (step['arm']) is passed to the body, which checks THAT arm (issue F3)."""
    approach_first = False

    def approach_target(self, step) -> Optional[str]:
        if not self.approach_first or not getattr(self.ctx.resume, "mobile", False) or "navigate_to" not in self.ctx.caps:
            return None
        if step["skill"] in ("navigate_to", "carry", "survey", "explore_frontier"):
            return None
        params = dict(step.get("params") or {})
        spec = self.ctx.catalog.get(step["skill"])
        tgt = next((params.get(c.b) for c in spec.pre if c.pred in ("reach", "near") and c.a == "self" and c.b in params), None)
        if not isinstance(tgt, str):
            return None
        near = self.ctx.mem().current(self.ctx.robot, "near")
        return None if (near is not None and near.obj == tgt) else tgt

    def run(self, state):
        from .handover import HandoverTools
        step, task = state["step"], state.get("task") or {}
        ho = HandoverTools(self.ctx)
        if task.get("token"):
            lost = ho.still_mine(task, task["token"])
            if lost:
                return {"result": {"success": False, "failure_reason": "not executed: " + lost, "not_executed": True, "skill": step["skill"]},
                        "route": [self.visit("fenced: " + lost, skill=step["skill"])]}
        pre = None
        tgt = self.approach_target(step)
        if tgt:
            self.ctx.fallback("F4", f"{self.name}.approach_first", f"navigate_to({tgt}) inserted before {step['skill']} (not chosen by the planner)",
                              task=task.get("task_id"))
            pre = self.ctx.body.execute(self.ctx.catalog, "navigate_to", {"target": tgt})
            if isinstance(pre, dict):
                pre["task_id"] = task.get("task_id")
            self.ctx.refresh()
        if pre is not None and not pre["success"]:
            rec = {**pre, "skill": step["skill"], "failure_reason": f"approach navigate_to({tgt}) failed: {pre.get('failure_reason')}", "approach": pre}
        else:
            rec = self.ctx.body.execute(self.ctx.catalog, step["skill"], dict(step.get("params") or {}), arm=step.get("arm"))
            if isinstance(rec, dict):           # explicit task attribution of the body call record (core/served.py placement receipts)
                rec["task_id"] = task.get("task_id")
            for fb in rec.get("fallbacks") or []:
                self.ctx.fallback(fb.get("id"), fb.get("where"), fb.get("why"), task=task.get("task_id"), skill=step["skill"])
            if pre is not None:
                rec["approach"] = {"target": tgt, "success": True, "evidence": pre.get("evidence")}
        n = sum(1 for h in state.get("history") or [] if h.get("executed")) + 1
        if task.get("token"):
            try:
                ho.progress(task, task["token"], {"step": n, "skill": step["skill"], "params": step.get("params"), "ok": rec["success"],
                                                  "agent": self.name, "approach": tgt}, n)
            except Exception as e:                    # lease lost mid-step: audit will see the fencing failure next time
                rec["progress_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        note = ("approach " + tgt + " + " if tgt else "") + ("ok" if rec["success"] else "failed: " + str(rec.get("failure_reason")))
        return {"result": rec, "route": [self.visit(note, skill=step["skill"])]}


class MonitorAgent(Agent):
    """Fresh observation written to shared memory while the step runs (provenance from the backend)."""
    def run(self, state):
        obs = self.ctx.body.observe(full=False)
        rec = {"agent": self.name, "t": round(time.time(), 3), "n_facts": obs.get("n_facts", 0),
               "during": (state.get("step") or {}).get("skill")}
        return {"observations": [rec], "route": [self.visit(f"observed {rec['n_facts']} facts")]}


Rule = Callable[[Dict[str, Any], Dict[str, Any], Any], Optional[str]]   # (step, state, ctx) -> veto reason | None


class SafetyNode(Agent):
    """Hard checks before a step can move the robot. `rules` (veto) and `approval_rules` (needs a human/operator OK,
    handled by the team graph with interrupt()). Base rules (always on): skill on this body, arguments are known memory
    entities, claim still current, operator stop file, catalog preconditions that are direct memory facts (held_by ...).
    Subclasses append embodiment rules (per-arm reach, people clearance, tilt/grip limits). An optional explain() may
    use an LLM to word the veto for the planner; it cannot change the verdict."""
    SPATIAL = ("reach", "near")

    def __init__(self, spec, ctx, rules: Optional[List[Rule]] = None, approval_rules: Optional[List[Rule]] = None):
        super().__init__(spec, ctx)
        self.rules: List[Rule] = [self.rule_skill_and_args, self.rule_claim, self.rule_stop, self.rule_memory_preconditions,
                                  self.rule_localisation, self.rule_clearance, self.rule_partner_gate] + list(rules or [])
        self._last_checks: Dict[str, Any] = {}
        self.approval_rules: List[Rule] = list(approval_rules or [])

    # ---- base rules ----
    @staticmethod
    def rule_skill_and_args(step, state, ctx):
        from ....runtime import task_planner as TPL
        return TPL.validate_step(step, ctx.catalog, ctx.caps, ctx.memory_ids())

    @staticmethod
    def rule_claim(step, state, ctx):
        from .handover import HandoverTools
        task = state.get("task") or {}
        return HandoverTools(ctx).still_mine(task, task["token"]) if task.get("token") else None

    @staticmethod
    def rule_stop(step, state, ctx):
        p = ctx.state_dir / ctx.robot / "STOP"
        return f"operator stop file present ({p})" if p.exists() else None

    @classmethod
    def rule_memory_preconditions(cls, step, state, ctx):
        """Catalog preconditions that are plain memory facts (not derived geometry): e.g. place needs held_by(object, self)."""
        spec = ctx.catalog.get(step["skill"])
        g = ctx.mem()
        for c in spec.pre:
            if c.derived or c.pred in cls.SPATIAL:
                continue
            pred, a, b = c.bind(dict(step.get("params") or {}), ctx.robot)
            for subj in (a if isinstance(a, list) else [a]):
                f = g.current(subj, pred) if hasattr(g, "current") else None
                holds = f is not None and (b in (None, "*") or f.obj == b)
                if c.negated and holds:
                    return f"precondition {c} fails: memory says {pred}({subj}, {f.obj})"
                if not c.negated and not holds:
                    return f"precondition {c} fails: memory has {pred}({subj}, {getattr(f, 'obj', None)})"
        return None

    # ---- safety envelope (core.clearance; Dhruv 2026-11-26): clearance disk + localisation limit + safe areas ----
    WALK_SKILLS = ("navigate_to", "carry", "explore_frontier", "go_to_safe_area")

    def _own_pose(self):
        """Own pose + sigma from the robot's own published estimate (shared memory at_position of this robot)."""
        best = None
        g = self.ctx.mem()
        for f in (g.facts.values() if hasattr(g, "facts") else []):
            if f.subject == self.ctx.robot and f.predicate == "at_position" and getattr(f, "valid_to", None) is None and isinstance(f.obj, list):
                if best is None or (getattr(f, "t", 0) or 0) >= (getattr(best, "t", 0) or 0):
                    best = f
        if best is None:
            return None, 0.0
        sig = getattr(best, "position_std", None) or (getattr(best, "attrs", None) or {}).get("position_std") or 0.0
        return [float(best.obj[0]), float(best.obj[1])], float(sig)

    def _robots(self):
        ids = set()
        for eid, e in (getattr(getattr(self.ctx, "canvas", None), "g", None).entities.items() if getattr(self.ctx, "canvas", None) else []):
            if getattr(e, "type", "") == "robot":
                ids.add(eid)
        return ids or {"g1", "go2", "xarm7_bimanual"}

    def _target_xy(self, step):
        from . import clearance as CL
        p = dict(step.get("params") or {})
        if p.get("approach"):
            return [float(p["approach"][0]), float(p["approach"][1])], "approach"
        if p.get("goal"):
            return [float(p["goal"][0]), float(p["goal"][1])], "goal"
        tgt = p.get("target") or p.get("dest") or p.get("door")
        if self.ctx.extra.get("stops_at_waiting_points") and isinstance(tgt, str):
            tb = None
            try:
                tb = next((e for e in self.ctx.pack.load_priors().entities if e.id == tgt and e.type == "table"), None)
            except Exception:
                pass
            if tb is not None and tb.pos is not None:      # this body stops at a waiting point chosen now (core.clearance)
                own, sig = self._own_pose()
                wp = CL.waiting_point(self.ctx, list(tb.pos)[:2], self._robots(), sig)
                self.ctx.extra.setdefault("planned_wp", {})[tgt] = wp
                return (wp["xy"], f"waiting point at {tgt}") if wp else (None, None)
        if isinstance(tgt, str) and tgt.startswith("safe_area_"):
            m = CL.pack_map(self.ctx.pack)
            env = CL.envelope(self.ctx.pack)
            for z in (m.safe_areas(float(env["safe_area_min_clear_m"]), float(env["safe_area_separation_m"])) if m else []):
                if z["id"] == tgt:
                    return z["xy"], "safe area"
        try:
            pri = {(e["id"] if isinstance(e, dict) else e.id): (e if isinstance(e, dict) else dict(e.__dict__)) for e in self.ctx.pack.load_priors().entities}
            a = (pri.get(tgt) or {}).get("approach")
            if a:
                return [float(a[0]), float(a[1])], "map approach of " + str(tgt)
        except Exception:
            pass
        return None, None

    def rule_localisation(self, step, state, ctx):
        """C2: with own pose sigma above the pack limit no walk is allowed, safe areas included (coordinator F3a-4, 2026-11-28: the
        robot stands still, re-anchors from its own sensors and reports). The old safe-area exception only with the pack's
        safe_area_walk_above_limit: true (needs Dhruv's approval)."""
        if step.get("skill") not in self.WALK_SKILLS:
            return None
        from . import clearance as CL
        env = CL.envelope(ctx.pack)
        xy, sig = self._own_pose()
        tgt = (step.get("params") or {}).get("target") or ""
        lim_ = CL.sigma_limit(env, ctx.robot)
        self._last_checks["localisation"] = {"sigma_m": round(sig, 3), "limit_m": lim_}
        if xy is not None and sig > lim_:
            if bool(env.get("safe_area_walk_above_limit")) and str(tgt).startswith("safe_area_"):
                return None
            if bool(env.get("safe_area_walk_above_limit")):
                z = CL.nearest_safe_area(ctx, xy, self._robots(), sig)
                return (f"C2 localisation: own pose sigma {sig:.2f} m > {lim_} m; walk to a safe area first "
                        f"({z['id'] if z else 'none found'} at {z['xy'] if z else '-'}) and re-anchor there")
            return (f"C2 localisation: own pose sigma {sig:.2f} m > {lim_} m: no walk of any kind (safe areas included); "
                    f"stand still, re-anchor from your own sensors (look around) and report; steps that do not walk remain allowed")
        return None

    def rule_clearance(self, step, state, ctx):
        """C1: the walk target keeps this robot's clearance disk (pack safety.yaml radius, widened by own + partners' sigma) free of
        furniture (map prior), people and other robots' published poses, so the robot can turn in place there."""
        if step.get("skill") not in self.WALK_SKILLS:
            return None
        from . import clearance as CL
        xy, how = self._target_xy(step)
        if xy is None:
            self._last_checks["clearance"] = {"skipped": "target has no known stopping point (executor keeps distance)"}
            return None
        _, sig = self._own_pose()
        viol, info = CL.check_point(ctx, xy, sig, self._robots(), what=f"{how} {xy}")
        self._last_checks["clearance"] = {**info, "violations": viol}
        if viol and how != "safe area":
            z = CL.nearest_safe_area(ctx, xy, self._robots(), sig)
            viol = viol + ([f"nearest free safe area: {z['id']} at {z['xy']}"] if z else [])
        return "; ".join(viol) if viol else None

    def rule_partner_gate(self, step, state, ctx):
        """F1 formation gate (pack data: a handover kind's `departure_requires_partner`): a walk to the kind's destination is allowed
        only when the robot that claimed the partner kind (e.g. accompany, leader = me) is near the meeting place in shared memory.
        Run fs_1126_d: the planner believed an unclaimed accompany offer was accepted and left alone."""
        if step.get("skill") not in self.WALK_SKILLS:
            return None
        t = state.get("task") or {}
        k = ctx.pack.handovers.get(t.get("kind")) if t.get("kind") else None
        gate = getattr(k, "departure_requires_partner", None) if k is not None else None
        if not gate:
            return None
        from ....tasks import handover as H
        env = {**dict(t.get("env") or {}), "self": ctx.robot}
        dest = H.subst(str(gate.get("destination", "$then")), env)
        tgt = (step.get("params") or {}).get("target") or (step.get("params") or {}).get("dest")
        if tgt != dest:
            return None
        meet = H.subst(str(gate.get("at")), env)
        partner = None
        for x in ctx.log.tasks():
            p = x.get("payload") or {}
            if gate.get("partner_kind") in (p.get("kind"), x.get("task_kind")) and (p.get("params") or {}).get("leader") == ctx.robot \
                    and x.get("claimed_by") and x.get("status") not in ("failed", "released", "rejected", "expired"):
                partner = x.get("claimed_by")
        if partner is None:
            ask = json.dumps({"kind": gate.get("partner_kind"), "leader": ctx.robot, "meet": meet, "then": dest})
            offered = any(gate.get("partner_kind") in ((x.get("payload") or {}).get("kind"), x.get("task_kind"))
                          and ((x.get("payload") or {}).get("params") or {}).get("leader") == ctx.robot
                          and x.get("status") not in ("failed", "released", "rejected", "expired") for x in ctx.log.tasks())
            return (f"F1 partner gate: no robot has claimed your {gate.get('partner_kind')} request yet (an offer is not an acceptance). "
                    + ("It is offered: wait at " + meet + " (step wait) until a partner claims it and arrives."
                       if offered else f"Ask for one with the step offer_handover, params {ask}, then wait at {meet}."))
        g = ctx.mem()
        near = any(f.subject == partner and f.predicate == "near" and f.obj == meet and getattr(f, "valid_to", None) is None
                   for f in (g.facts.values() if hasattr(g, "facts") else []))
        return None if near else f"F1 partner gate: {partner} claimed {gate.get('partner_kind')} but memory does not say it is near {meet} yet; wait"

    def explain(self, step, vetoes: List[str]) -> str:
        return "; ".join(vetoes)

    def run(self, state):
        step = state["step"]
        vetoes = []
        for r in self.rules:
            try:
                why = r(step, state, self.ctx)
            except Exception as e:                          # a crashing rule is a veto (fail closed)
                why = f"safety rule {getattr(r, '__name__', r)} crashed: {type(e).__name__}: {e}"
            if why:
                vetoes.append(why)
        approval = None
        if not vetoes:
            for r in self.approval_rules:
                why = r(step, state, self.ctx)
                if why:
                    approval = why; break
        verdict = {"ok": not vetoes, "vetoes": vetoes, "approval": approval, "skill": step.get("skill")}
        self.ctx.journal("safety_check", agent=self.name, skill=step.get("skill"), params=step.get("params"), ok=not vetoes, vetoes=vetoes,
                         rules=[getattr(r, "__name__", str(r)) for r in self.rules], envelope=dict(self._last_checks))
        self._last_checks = {}
        out = {"verdict": verdict, "route": [self.visit("veto: " + "; ".join(vetoes) if vetoes else ("needs approval: " + approval if approval else "ok"),
                                                       skill=step.get("skill"))]}
        if vetoes:
            msg = self.explain(step, vetoes)
            out["vetoes"] = [{"agent": self.name, "step": step, "reasons": vetoes, "t": time.time()}]
            out["history"] = [{"skill": step.get("skill"), "params": step.get("params"), "arm": step.get("arm"), "ok": False,
                               "why": "VETOED by safety before execution: " + msg, "executed": False}]
            out["feedback"] = "Safety vetoed your last step: " + msg
        return out


class MemoryAuditNode(Agent):
    """After a step: do the skill's catalog effects now hold in FRESH shared memory? Writes an audit record with provenance
    to ('robot', <id>, 'audit') and flags conflicts (body said success but memory disagrees, or the reverse) to
    ('world', 'conflicts') for every robot to see. Returns the history entry the planner reasons over."""
    def run(self, state):
        from ....tasks import handover as H
        step, res = state["step"], state.get("result") or {}
        self.ctx.refresh()
        ok, ev, missing = H.effects_hold(self.ctx.mem(), self.ctx.catalog, step["skill"], dict(step.get("params") or {}), self.ctx.robot,
                                         block_g=self.ctx.canvas.g)
        physics = bool(res.get("success"))
        conflict = None
        if physics and not ok:
            conflict = f"body reported success but memory lacks: {'; '.join(missing)}"
        elif ok and not physics and not res.get("not_executed"):
            conflict = f"body reported failure ({res.get('failure_reason')}) but the effects already hold in memory"
        known = self.ctx.memory_ids()
        unreg = sorted({str(f.get("obj")) for f in (res.get("facts_seen") or []) if isinstance(f.get("obj"), str) and f.get("obj") not in known
                        and "_" in str(f.get("obj"))})
        if unreg:
            self.ctx.journal("unregistered_refs", agent=self.name, refs=unreg[:20],
                             reason="facts name entities with no provenance-backed registration; planners/safety will not use them")
        key = f"{(state.get('task') or {}).get('task_id', 'duty')}:{len(state.get('history') or [])}:{int(time.time() * 1000)}"
        rec = {"agent": self.name, "skill": step["skill"], "params": step.get("params"), "arm": res.get("arm"), "physics_ok": physics, "effects_ok": bool(ok),
               "unregistered_refs": unreg[:20],
               "missing": missing, "evidence": list(ev or []), "backend": res.get("backend"), "conflict": conflict, "t": time.time()}
        if self.ctx.store is not None:
            self.ctx.store.put(("robot", self.ctx.robot, "audit"), key, rec)
            if conflict:
                self.ctx.store.put(("world", "conflicts"), key, {**rec, "robot": self.ctx.robot})
        why = "; ".join([x for x in [res.get("failure_reason")] if x] + list(missing))
        entry = {"skill": step["skill"], "params": step.get("params"), "arm": step.get("arm"), "ok": physics and bool(ok),
                 "why": why[:300] or None, "executed": not res.get("not_executed"), "agent": step.get("agent"), "evidence": list(ev or [])[:5],
                 "backend": res.get("backend")}
        hb = (res.get("measured") or {}).get("handed_back") if isinstance(res.get("measured"), dict) else None
        if hb:          # the executor ended the step early so the planner can decide (Go2 F6-6): not a failure, not a fails-in-row count
            entry["handed_back"] = str(hb)[:300]
            entry["why"] = str(hb)[:300]
        fr = 0 if entry["ok"] else int(state.get("fails_in_row") or 0) + (0 if hb else 1)
        return {"history": [entry], "audits": [rec], "fails_in_row": fr,
                "feedback": ("Memory audit: " + conflict) if conflict else "",
                "route": [self.visit(("conflict: " + conflict) if conflict else ("verified" if entry["ok"] else "step failed: " + why), skill=step["skill"])]}


class VerifierAgent(Agent):
    """Post-step check for the skills in spec.after. Override check(); a failed check becomes planner feedback."""
    def check(self, state) -> Optional[str]:
        return None

    def run(self, state):
        why = self.check(state)
        return {"feedback": ("Verifier " + self.name + ": " + why) if why else state.get("feedback", ""),
                "route": [self.visit("failed: " + why if why else "ok", skill=(state.get("step") or {}).get("skill"))]}
