"""Safety agent (G1). Hard rule checks on every Planner decision BEFORE anything moves or any protocol transition is
sent. Code only: the planner model cannot override a veto, it only receives the reasons and plans again.

Rules (each veto names the rule):
  S1 capability      the skill is one of this body's skills; parameters match the skill catalog; entities are in memory.
  S2 phase           before a task is accepted only observation and navigation are allowed (no contact, no carrying).
  S3 protocol        claim only an offered task this body can do; accept only when Memory audit verified every precondition
                     fresh within the task's bounds; complete only when the goal holds in memory; the claim is still ours.
  S4 hands           pick only with free hands and an object nobody holds; carry / place only what this robot holds.
  S5 near            manipulate only what memory says the robot is near (the object or target itself).
  S6 fresh target    carry / place to a target that a freshness-bounded task fact chose (e.g. the guest's table) only if
                     that fact is still fresh AND still names this target; a stale fact must be refreshed first.
  S7 people          the destination approach point keeps the resume's human stop distance from every person in memory.
  S8 tray            no new motion while the last Tray verifier verdict demands a stop (tilt above the stop limit) or
                     failed with the tray in hand, except putting it down.
  S9 no-op           no navigate_to a place memory already says the robot is near (prevents move loops)."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from crossbot.core.world import parse_atom
from crossbot.tasks import handover as H

from .. import memory as M
from ..rules import MOBILITY_SKILLS, OBSERVATION_SKILLS
from ..state import G1State, SafetyOut, msg

AGENT = "safety"
TEAM_ACTIONS = ("claim", "accept", "complete", "release", "request_observation")
ENTITY_TYPES = ("entity", "object", "device", "robot", "door", "slot")


def build(ctx, limits):
    pri = M.priors(ctx.pack)

    def skill_rules(state: G1State, skill: str, params: Dict[str, Any]) -> List[str]:
        why: List[str] = []
        phase, task = state.get("phase") or "idle", state.get("task") or {}
        if skill not in ctx.caps:
            return [f"S1 capability: {skill!r} is not one of my skills {ctx.caps}"]
        spec = ctx.catalog.get(skill)
        if set(params) != set((spec.params or {}).keys()):
            return [f"S1 capability: {skill} takes {sorted(spec.params)}, got {sorted(params)}"]
        known = ctx.memory_ids()
        for k2, v in params.items():
            kind = str(spec.params.get(k2))
            vals = v if isinstance(v, list) else [v]
            if kind in ENTITY_TYPES + ("entity_list",) and any((not isinstance(x, str)) or x not in known for x in vals):
                why.append(f"S1 capability: {k2}={v} is not an entity or region in memory")
        if why:
            return why
        if phase != "accepted" and skill not in OBSERVATION_SKILLS + ("navigate_to",):
            why.append(f"S2 phase: task not accepted yet (phase {phase}); only observation and navigation are allowed")
        g = ctx.mem()
        held_by_me = sorted(f.subject for f in M.current(g) if f.predicate == "held_by" and f.obj == ctx.me)
        obj = params.get("object")
        if skill == "pick":
            if held_by_me:
                why.append(f"S4 hands: already holding {held_by_me}")
            h = M.value(g, obj, "held_by")
            if h is not None:
                why.append(f"S4 hands: {obj} is held by {h}")
        if skill in ("carry", "place") and M.value(g, obj, "held_by") != ctx.me:
            why.append(f"S4 hands: I do not hold {obj} (held_by = {M.value(g, obj, 'held_by')})")
        if skill in ("pick", "place", "press", "inspect"):
            tgt = params.get("target") if skill == "place" else (obj or params.get("device") or params.get("target"))
            near = M.value(g, ctx.me, "near")
            if tgt and near != tgt:
                why.append(f"S5 near: memory has near({ctx.me}, {near}), not near({ctx.me}, {tgt}); go to {tgt} itself first")
        if skill in ("carry", "place") and task.get("kind") in ctx.pack.handovers:
            k = ctx.pack.handovers[task["kind"]]
            target = params.get("dest") if skill == "carry" else params.get("target")
            for a in k.preconditions or []:
                neg, p, s, o = parse_atom(a)
                if neg or p not in (k.freshness_s or {}):
                    continue
                r = M.freshness_check(g, [a], task["params"], k.freshness_s, block_g=ctx.canvas.g)
                var = str(o)[1:] if str(o).startswith("?") else None
                if not var:
                    continue
                chosen, before = r.env.get(var), (task.get("env") or {}).get(var)
                places_goal = skill == "place" and any(parse_atom(x)[1] == "on" and parse_atom(x)[2] == obj and str(parse_atom(x)[3]) == "$" + var
                                                       for x in k.success or [])
                if not (target in (chosen, before) or places_goal):
                    continue                              # a waypoint, not the destination that fact chose
                if r.stale or r.missing:
                    why.append(f"S6 fresh target: {target} was chosen by {H.subst(a, task['params'])}, which is now "
                               + "; ".join(r.stale + r.missing) + " - refresh it before moving the tray there")
                elif chosen != target:
                    why.append(f"S6 fresh target: fresh memory binds {var}={chosen} ({H.subst(a, task['params'])}), not {target}")
        if skill == "navigate_to" and M.value(g, ctx.me, "near") == params.get("target"):
            why.append(f"S9 no-op: memory already has near({ctx.me}, {params.get('target')}); moving there again changes nothing")
        if skill in MOBILITY_SKILLS:
            dest = params.get("dest") or params.get("target") or params.get("door")
            ap = M.approach(pri, dest) or M.position(g, pri, dest)
            if ap:
                for f in M.current(g):
                    e = ctx.canvas.g.entities.get(f.subject)
                    if f.predicate == "at_position" and e is not None and getattr(e, "type", "") == "person":
                        d = M.dist2(ap, f.obj)
                        if d < limits.human_stop_distance_m:
                            why.append(f"S7 people: destination point {tuple(round(x, 2) for x in ap[:2])} is {d:.2f} m from {f.subject} (< {limits.human_stop_distance_m} m)")
        tray = state.get("tray") or {}
        if tray.get("stop") or (tray.get("verdict") == "fail" and held_by_me):
            if skill != "place":
                why.append(f"S8 tray: last tray verdict {tray.get('verdict')} (stop={tray.get('stop')}); only putting the tray down is allowed")
        return why

    def protocol_rules(state: G1State, d: Dict[str, Any]) -> List[str]:
        a, phase, task, audit = d.get("action"), state.get("phase") or "idle", state.get("task") or {}, state.get("audit") or {}
        if a == "claim":
            offer = next((o for o in state.get("offers") or [] if o["task"] == d.get("task")), None)
            if phase != "idle":
                return [f"S3 protocol: already working on {task.get('id')} (phase {phase})"]
            if offer is None:
                return [f"S3 protocol: {d.get('task')} is not an offered task I can see"]
            if offer["capability_gaps"]:
                return [f"S3 protocol: capability gaps {offer['capability_gaps']}"]
            return []
        if not task:
            return [f"S3 protocol: {a} needs an active task"]
        st = audit.get("task_status") or {}
        if st.get("claimed_by") not in (None, ctx.me):
            return [f"S3 protocol: the claim is no longer mine (claimed_by {st.get('claimed_by')}, status {st.get('status')})"]
        if a == "accept":
            pre = audit.get("preconditions") or {}
            if phase != "claimed":
                return [f"S3 protocol: accept only from claimed (phase {phase})"]
            if not pre.get("ok"):
                return ["S3 protocol: preconditions not verified fresh: " + "; ".join(pre.get("missing", []) + pre.get("stale", []))]
            return []
        if a == "complete":
            suc = audit.get("success") or {}
            if phase != "accepted":
                return [f"S3 protocol: complete only after accept (phase {phase})"]
            if not suc.get("ok"):
                return ["S3 protocol: goal not verified in memory: " + "; ".join(suc.get("missing", []) + suc.get("stale", []))]
            return []
        if a == "request_observation":
            k = ctx.pack.handovers.get(d.get("kind"))
            if k is None:
                return [f"S3 protocol: unknown handover kind {d.get('kind')!r}"]
            if (task.get("requested") or {}).get("kind") == d.get("kind") and (audit.get("requested_observation") or {}).get("status") not in ("completed", "failed", "rejected", "expired", "cancelled"):
                return [f"S3 protocol: a {d.get('kind')} request is already open ({task['requested']['task']}); wait for it"]
            return []
        return []

    def check(state: G1State):
        d = state.get("decision") or {}
        a = d.get("action")
        if a == "skill":
            skill, params = d.get("skill"), dict(d.get("params") or {})
            why = skill_rules(state, skill, params)
            nxt = "navigation" if skill in MOBILITY_SKILLS else "skill"
            step = {"skill": skill, "params": params}
        elif a in TEAM_ACTIONS:
            why, nxt, step = protocol_rules(state, d), "handover", state.get("step") or {}
        else:
            why, nxt, step = [f"unknown action {a!r}"], "planner", state.get("step") or {}
        if why:
            ctx.note(AGENT, "veto", action=a, skill=d.get("skill"), params=d.get("params"), reason="; ".join(why)[:500])
            return Command(graph=Command.PARENT, goto="planner",
                           update={"notes": [msg(AGENT, f"VETO of {a} {d.get('skill') or ''}{d.get('params') or ''}: " + " | ".join(why), veto=True)]})
        ctx.note(AGENT, "allow", action=a, skill=d.get("skill"), params=d.get("params"))
        return Command(graph=Command.PARENT, goto=nxt, update={"step": step})

    g = StateGraph(G1State, output_schema=SafetyOut)
    g.add_node("check", check)
    g.add_edge(START, "check")
    return g.compile()
