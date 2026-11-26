"""The xArm station team: Monitor, Planner, Executor, Safety, Memory audit (5 agents) on the core API.
No recipe: the planner plans from the goal, the skill catalog, the pack's world rules, per-arm reach and shared memory,
and replans after every result. Safety is hard code (per-arm reach, gripper/held-object state, placement support,
dispense-without-receptacle, symbolic collision label); the audit checks catalog AND rule-derived effects in fresh memory."""
from __future__ import annotations
import json, math, time
from typing import Any, Dict, List, Optional

from ..core.agents import ExecutorAgent, MemoryAuditNode, MonitorAgent, SafetyNode
from ..core.team import PlannerAgent, OFFER
from .geometry import StationModel, current_facts
from .station import evaluate, distance

PRIMS = ("pick", "place", "press")


def holding_of(state, model) -> Dict[str, Optional[str]]:
    h = dict(((state.get("scratch") or {}).get("holding")) or {})
    return {a: h.get(a) for a in model.arms}


def station_view(ctx, model, state):
    g = ctx.mem()
    facts = current_facts(g)
    holding = holding_of(state, model)
    ids = model.station_ids(ctx.memory_ids() | set(model.pri))
    held_mem = sorted(s for s, p, o in facts if p == "held_by" and o == ctx.robot)
    unknown = [o for o in held_mem if o not in holding.values()]
    return facts, holding, ids, model.points(facts, holding, ids), model.attrs(ids), unknown


class XarmPlanner(PlannerAgent):
    max_exec, max_calls, max_fails = 14, 24, 3

    def __init__(self, spec, ctx, model):
        super().__init__(spec, ctx)
        self.model = model

    def body_text(self, state) -> str:
        facts, holding, ids, pts, attrs, unknown = station_view(self.ctx, self.model, state)
        rows = []
        for arm, a in self.model.arms.items():
            r = sorted(f"{e} ({distance(a, pts[e]):.2f} m)" for e in ids if e in pts and distance(a, pts[e]) <= a.reach)
            rows.append(f"- arm '{arm}' (reach {a.reach:.2f} m) holds {holding[arm] or 'nothing'}; reaches now: {', '.join(r) or 'nothing'}")
        both = [e for e in ids if e in pts and all(distance(a, pts[e]) <= a.reach for a in self.model.arms.values())
                and attrs.get(e, {}).get("support")]
        return (f"{self.ctx.robot} is a fixed station with {len(self.model.arms)} arms. Every pick, place and press is done by ONE named arm "
                f"(give \"arm\"), and only at entities that arm reaches. An arm holding something cannot press and cannot pick. "
                f"There is no hand-to-hand pass in the air: to move an object from one arm to the other, one arm places it on a surface "
                f"both arms reach and the other arm picks it there. Pressing a device only has the effect a world rule describes if the "
                f"rule's other conditions hold at the moment of the press.\n" + "\n".join(rows) +
                f"\nSurfaces both arms reach: {', '.join(both) or 'none'}" + (f"\nUNRESOLVED: memory says you hold {unknown} but no arm is recorded for it." if unknown else ""))

    def prompt(self, state, check) -> str:
        from ....runtime import task_planner as TPL
        t, k = state["task"], self.kind(state)
        prims = [s for s in PRIMS if s in self.ctx.caps]
        fb = state.get("feedback") or ""
        hist = state.get("history") or []
        if not check.ok and hist:
            fb += " Memory check: the goal is NOT yet verified (missing: " + "; ".join(check.missing + check.stale) + ")."
        base = TPL.build_prompt(self.ctx.robot, t["kind"], k, t["env"], TPL.skills_text(self.ctx.catalog, prims), TPL.rules_text(self.ctx.pack),
                                self.body_text(state), TPL.facts_text(self.ctx.mem()), hist, fb.strip())
        return base + (f"\n\nYOUR TEAM (agents inside this robot; you are its planner):\n{self.team_text()}\n"
                       f"Each step goes to the safety agent first (hard checks it can veto), then to the executor; the memory audit then "
                       f"checks that the expected effects really happened. Use the fewest steps.\n\n"
                       f"OTHER ROBOTS work only through handover tasks. Kinds you may offer (step "
                       f'{{"skill": "{OFFER}", "params": {{"kind": "<kind>", "<param>": "<entity id>"}}}}):\n'
                       f"{self.ho.kinds_text(exclude=[t['kind']])}\n"
                       f"When your own goal holds and a follow-on is needed for the person (e.g. carrying the result to them), offer it once, "
                       f"then return an empty plan.")


class XarmSafety(SafetyNode):
    """Hard checks. Base rules (skill/args, claim, stop file, memory preconditions) + station_rule (per-arm reach,
    gripper state, held object, payload, placement support/occupancy, press preconditions from world rules,
    collision clearance). Arm missing: resolved only when exactly one arm passes every check (journalled)."""

    def __init__(self, spec, ctx, model, live: bool = False):
        self.model, self.live = model, live
        super().__init__(spec, ctx, rules=[self.station_rule])

    def _clearance(self, step):
        if self.live:
            return None            # live: the primitive's own cuRobo plan must prove clearance; unknown is a veto
        return True                # symbolic world: no swept-volume model (labelled in the verdict)

    def check(self, step, state):
        facts, holding, ids, pts, attrs, unknown = station_view(self.ctx, self.model, state)
        if unknown:
            return [f"gripper state unknown: memory says {self.ctx.robot} holds {unknown} but no arm is recorded; reconcile first"]
        def placement_ok(obj, target):
            a = attrs.get(target, {})
            if a.get("support") is not True or target == obj:
                return False
            if a.get("_type") in ("device", "surface", "object"):
                return not any(s != obj and p in ("on", "inside") and o == target for s, p, o in facts)
            return True
        return evaluate(step, arms=self.model.arms, points=pts, occupied=holding, facts=facts, attrs=attrs,
                        lease_ok=True, stopped=False, clearance=self._clearance,
                        press_requirements=lambda d: not self.model.activation(d, facts)[0], placement_ok=placement_ok)

    def station_rule(self, step, state, ctx):
        if step.get("skill") not in PRIMS:
            return f"{step.get('skill')} is not a station primitive (pick, place, press)"
        errs = self.check(step, state)
        if errs and step.get("skill") == "press":
            facts = current_facts(ctx.mem())
            errs += self.model.activation(step["params"].get("device"), facts)[0]
        return "; ".join(errs) or None

    def run(self, state):
        step = dict(state["step"])
        resolved = None
        if step.get("skill") in PRIMS and step.get("arm") not in self.model.arms:
            ok_arms = [a for a in self.model.arms if not self.check({**step, "arm": a}, state)]
            if len(ok_arms) == 1:
                resolved = ok_arms[0]; step["arm"] = resolved
        out = super().run({**state, "step": step})
        if resolved:
            out["step"] = step
            self.ctx.journal("arm_resolved_by_safety", agent=self.name, skill=step["skill"], arm=resolved)
        v = out.get("verdict") or {}
        if v.get("ok") and step.get("skill") == "press":
            unmet, eff = self.model.activation(step["params"]["device"], current_facts(self.ctx.mem()))
            out["scratch"] = {"expect_rule_effects": sorted([list(e) for e in eff])}
        elif v.get("ok"):
            out["scratch"] = {"expect_rule_effects": []}
        out["verdict"] = {**v, "clearance": "live: required from primitive" if self.live else "symbolic: no swept-volume model (not a collision check)"}
        self.ctx.journal("safety_verdict", agent=self.name, step=step, ok=v.get("ok"), vetoes=v.get("vetoes"))
        return out


class XarmExecutor(ExecutorAgent):
    """Calls ONE primitive through the skill layer with the arm the safety agent approved."""
    approach_first = False

    def run(self, state):
        step = dict(state["step"])
        arm = step.get("arm")
        orig = self.ctx.body.execute

        def execute(catalog, skill, params, _o=orig):
            return _o(catalog, skill, {**params, "arm": arm} if arm else params)
        self.ctx.body.execute = execute
        try:
            out = super().run(state)
        finally:
            self.ctx.body.execute = orig
        if "result" in out:
            out["result"] = {**out["result"], "arm": arm}
            if self.ctx.body.privileged and not self.ctx.extra.get("world_checks_selected_arm"):
                note_fallback(self.ctx, "F3", "symbolic world reach check",
                              f"world checks the nearest arm, not the selected arm '{arm}'; xarm_safety checked '{arm}' before dispatch "
                              f"(request filed: agentTeams/split/requests/xarmTeam/F3)", (state.get("task") or {}).get("task_id"))
        self.ctx.journal("executor_call", agent=self.name, step=step, success=(out.get("result") or {}).get("success"),
                         failure_reason=(out.get("result") or {}).get("failure_reason"))
        return out


class XarmMonitor(MonitorAgent):
    """Bird-eye station monitor. Symbolic: the body observation; live: the skill layer's look (ArUco fixtures, Cosmos-pointed
    SAM 3 cup + depth) through the same observe(). Change detection: fact-level diff against its previous snapshot."""
    def __init__(self, spec, ctx, model):
        super().__init__(spec, ctx)
        self.model, self.prev = model, None

    def run(self, state):
        out = super().run(state)
        self.ctx.refresh()
        ids = set(self.model.station_ids(self.ctx.memory_ids() | set(self.model.pri))) | {self.ctx.robot}
        now = {f for f in current_facts(self.ctx.mem()) if f[0] in ids}
        added = sorted(map(list, now - self.prev)) if self.prev is not None else []
        removed = sorted(map(list, self.prev - now)) if self.prev is not None else []
        self.prev = now
        rec = (out.get("observations") or [{}])[0]
        rec.update(changes_added=added[:20], changes_removed=removed[:20])
        self.ctx.journal("monitor_changes", agent=self.name, during=rec.get("during"), added=added[:20], removed=removed[:20])
        return out


class XarmAudit(MemoryAuditNode):
    """Expected (catalog + world-rule) effects vs fresh memory; updates the per-arm gripper record only on verified
    effects; writes verified effects with provenance to ('world', 'verified_effects') and conflicts to ('world', 'conflicts')."""
    def __init__(self, spec, ctx, model):
        super().__init__(spec, ctx)
        self.model = model

    def run(self, state):
        out = super().run(state)
        step, res = state["step"], state.get("result") or {}
        entry = out["history"][0]
        g = self.ctx.mem()
        missing_rule = []
        for s, p, o in ((state.get("scratch") or {}).get("expect_rule_effects") or []):
            f = g.current(s, p)
            if f is None or str(f.obj) != str(o):
                missing_rule.append(f"{p}({s}, {o}) (world rule effect of {step['skill']})")
        holding = holding_of(state, self.model)
        if missing_rule:
            entry = {**entry, "ok": False, "why": "; ".join([x for x in [entry.get("why")] if x] + ["expected but not observed: " + "; ".join(missing_rule)])[:400]}
            conflict = f"{step['skill']}{json.dumps(step.get('params'))} reported {'success' if res.get('success') else 'failure'} but memory lacks " + "; ".join(missing_rule)
            key = f"{(state.get('task') or {}).get('task_id', 'duty')}:rule:{int(time.time() * 1000)}"
            if self.ctx.store is not None:
                self.ctx.store.put(("world", "conflicts"), key, {"robot": self.ctx.robot, "agent": self.name, "conflict": conflict, "t": time.time()})
            out["feedback"] = ((out.get("feedback") or "") + " Memory audit: " + conflict).strip()
            out["fails_in_row"] = int(state.get("fails_in_row") or 0) + 1
        elif entry.get("ok"):
            arm, obj = step.get("arm"), (step.get("params") or {}).get("object")
            if step["skill"] == "pick" and arm in holding:
                holding[arm] = obj
            elif step["skill"] == "place" and arm in holding:
                holding[arm] = None
            if self.ctx.store is not None:
                key = f"{(state.get('task') or {}).get('task_id', 'duty')}:{len(state.get('history') or [])}:{int(time.time() * 1000)}"
                self.ctx.store.put(("world", "verified_effects"), key, {"robot": self.ctx.robot, "agent": self.name, "skill": step["skill"],
                                   "params": step.get("params"), "arm": arm, "evidence": entry.get("evidence"), "backend": res.get("backend"),
                                   "source": "memory_audit", "t": time.time()})
        out["history"] = [entry]
        out["scratch"] = {"holding": holding, "expect_rule_effects": []}
        self.ctx.journal("audit", agent=self.name, step=step, ok=entry.get("ok"), why=entry.get("why"), holding=holding)
        return out


# ---------------- fallbacks (Dhruv 2026-11-25 22:04): every fallback is fixed or labelled, never silent ----------------
import os as _os
from langgraph.graph import END as _END
from langgraph.types import Command as _Command

PACK_EMITS_BASELINE = _os.environ.get("CROSSBOT_TEAM_PACK_EMITS", "0") == "1"     # F1 baseline flag (old behaviour)


def note_fallback(ctx, fid, where, why, task=None):
    ctx.journal("fallback", id=fid, where=where, why=why, task=task)
    if ctx.store is not None:
        ctx.store.put(("robot", ctx.robot, "fallbacks"), f"{fid}:{int(time.time() * 1000)}",
                      {"id": fid, "where": where, "why": why, "task": task, "t": time.time()})


class XarmPlannerNoEmits(XarmPlanner):
    """F1: in team mode the pack's emits rule never offers work. The planner itself decides, from the goal and who it
    serves, whether a follow-on is needed and offers it through HandoverTools. If its goal holds and it has offered
    nothing, it is asked ONCE (generic question, no kind named) before completing. CROSSBOT_TEAM_PACK_EMITS=1 restores
    the core default (pack emits after completion), labelled as fallback F1."""

    def finish(self, state, check):
        t = state["task"]
        if PACK_EMITS_BASELINE:
            note_fallback(self.ctx, "F1", "xarm_planner.finish", "baseline flag CROSSBOT_TEAM_PACK_EMITS=1: pack emits may offer follow-ons", t["task_id"])
            return super().finish(state, check)
        offered = [h for h in state.get("handovers") or [] if h.get("op") == "offer"]
        sc = state.get("scratch") or {}
        if not offered and not sc.get("followon_asked"):
            return _Command(goto=self.spec.name, update={
                "scratch": {"followon_asked": True},
                "feedback": ("Your own goal now holds in memory. Before you finish: think about who this task is for and whether "
                             "anything must still happen for them that your body cannot do (your body is fixed in place). If so, "
                             "offer that work now as ONE handover with the right parameters; if nothing is needed, return an empty plan."),
                "route": [self.visit("goal verified; asking planner about follow-on work before completing")]})
        ev = sorted({fid for c in check.checked for fid in c.get("fact_ids", [])[:1]})
        recs = [self.ho.complete(t, t["token"], {"env": t["env"], "steps": len([h for h in state.get("history") or [] if h.get("executed")]),
                                                 "followons_offered_by_planner": [h.get("kind") for h in offered]}, ev)]
        if not offered:
            self.ctx.journal("no_followon_offered", task=t["task_id"], reason="planner decided no follow-on was needed")
        return _Command(goto=_END, update={"phase": "completed", "outcome": {"status": "completed", "evidence": ev,
                                                                             "followons": [h.get("kind") for h in offered]},
                                           "handovers": recs, "route": [self.visit("goal verified; completed (pack emits off)")]})
