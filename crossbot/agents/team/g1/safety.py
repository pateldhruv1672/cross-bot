"""Safety agent (G1): hard rule checks on every step BEFORE it reaches Navigation or the skill layer. Code only; the
planner model cannot override a veto (core SafetyNode), it receives the reasons and plans again.

Core base rules (always on): skill on this body + arguments are REGISTERED memory entities or regions (F5: an id only
referenced by a fact is not enough; Memory audit gets it registered from an observation first), claim still mine,
operator STOP file, catalog preconditions that are memory facts.
G1 rules:
  S2 phase        while the task is claimed but not accepted (refreshing stale memory) only observation and walking.
  S4 hands        pick only with free hands and an object nobody holds.
  S5 near         pick / place / inspect only what memory says the robot is near (the object or target itself).
  S6 fresh target carry / place to the destination a freshness-bounded task fact chose (the guest's table) only while that
                  fact is still fresh AND still names this destination.
  S7 people       the destination approach point keeps the resume's human stop distance from every person in memory.
  S8 tray         no new motion while the last Tray verifier verdict demands a stop (tilt over the stop limit) or failed
                  with the tray in hand, except putting it down.
  S9 no-op        no navigate_to a place memory already says the robot is near, nor to a person sitting at the table the
                  robot is already near (carry verified arrival there: place next, no second loaded walk).
  S10 live body   only skills the live G1 executor runs (rules.live_skills); survey/inspect are not live on the G1, so a fresh
                  customer observation is requested from the Go2 (locate_person handover) instead.
  S11 loaded walk while holding the tray the only way to move is carry(object, dest) (the executor's loaded-walk skill),
                  never navigate_to.
  S13 demo        one-coffee demo (CROSSBOT_G1_DEMO_TABLE): carry/place only to the configured table; replaces S6 there.
  S12 approach    on the live body a walk must end at a map approach pose (the executor checks arrival against it): a
                  target without one (a station, a person) is refused with the objects or table that do have one."""
from __future__ import annotations

from typing import Any, Dict, Optional

from crossbot.agents.team.core import SafetyNode
from crossbot.core.world import parse_atom
from crossbot.runtime import task_planner as TPL
from crossbot.tasks import handover as H

from . import memory as M
from .rules import MOBILITY_SKILLS, OBSERVATION_SKILLS, live_skills, demo_table


class G1Safety(SafetyNode):
    def __init__(self, spec, ctx, limits):
        self.limits, self.pri = limits, M.priors(ctx.pack)
        super().__init__(spec, ctx, rules=[self.s2_phase, self.s4_hands, self.s5_near, self.s6_fresh_target, self.s7_people,
                                           self.s8_tray, self.s9_noop, self.s10_live_body, self.s11_loaded_walk,
                                           self.s12_approach])

    def s2_phase(self, step, state, ctx) -> Optional[str]:
        if state.get("phase") == "refreshing" and step.get("skill") not in OBSERVATION_SKILLS + ("navigate_to",):
            return "S2 phase: the task is claimed but not accepted (preconditions being refreshed); only observing and walking are allowed"
        return None

    def s4_hands(self, step, state, ctx) -> Optional[str]:
        if step.get("skill") != "pick":
            return None
        g, obj = ctx.mem(), (step.get("params") or {}).get("object")
        mine = sorted(f.subject for f in M.current(g) if f.predicate == "held_by" and f.obj == ctx.robot)
        if mine:
            return f"S4 hands: already holding {mine}"
        h = M.value(g, obj, "held_by")
        return f"S4 hands: {obj} is held by {h}" if h is not None else None

    def s5_near(self, step, state, ctx) -> Optional[str]:
        sk, p = step.get("skill"), step.get("params") or {}
        if sk not in ("pick", "place", "inspect", "press"):
            return None
        tgt = p.get("target") if sk in ("place", "inspect") else (p.get("object") or p.get("device"))
        near = M.value(ctx.mem(), ctx.robot, "near")
        return None if (not tgt or near == tgt) else f"S5 near: memory has near({ctx.robot}, {near}), not near({ctx.robot}, {tgt}); go to {tgt} itself first"

    def s6_fresh_target(self, step, state, ctx) -> Optional[str]:
        sk, p, task = step.get("skill"), step.get("params") or {}, state.get("task") or {}
        if sk not in ("carry", "place") or task.get("kind") not in ctx.pack.handovers:
            return None
        if demo_table():                                   # S13: demo destination is the configured table only
            target = p.get("dest") if sk == "carry" else p.get("target")
            return None if target == demo_table() else (f"S13 demo destination: this run delivers only to the configured table "
                                                         f"{demo_table()} (demo fixture), not {target}")
        k = ctx.pack.handovers[task["kind"]]
        target, obj = (p.get("dest") if sk == "carry" else p.get("target")), p.get("object")
        g = ctx.mem()
        params = (task.get("payload") or {}).get("params") or task.get("env") or {}
        for a in k.preconditions or []:
            neg, pred, s, o = parse_atom(a)
            if neg or pred not in (k.freshness_s or {}) or not str(o).startswith("?"):
                continue
            var = str(o)[1:]
            r = M.freshness_check(g, [a], params, k.freshness_s, block_g=ctx.canvas.g)
            chosen, before = r.env.get(var), (task.get("env") or {}).get(var)
            places_goal = sk == "place" and any(parse_atom(x)[1] == "on" and parse_atom(x)[2] == obj and str(parse_atom(x)[3]) == "$" + var
                                                for x in k.success or [])
            if not (target in (chosen, before) or places_goal):
                continue                                  # a waypoint, not the destination that fact chose
            if r.stale or r.missing:
                return (f"S6 fresh target: {target} was chosen by {H.subst(a, params)}, which is now " + "; ".join(r.stale + r.missing)
                        + "; refresh it before taking the tray there")
            if chosen != target:
                return f"S6 fresh target: fresh memory binds {var}={chosen} ({H.subst(a, params)}), not {target}"
        return None

    def s7_people(self, step, state, ctx) -> Optional[str]:
        if step.get("skill") not in MOBILITY_SKILLS:
            return None
        p = step.get("params") or {}
        dest = p.get("dest") or p.get("target") or p.get("door")
        ap = M.approach(self.pri, dest)
        if not ap:
            return None                                   # walking up to a person or object itself: the walk policy keeps distance
        g = ctx.mem()
        for f in M.current(g):
            e = ctx.canvas.g.entities.get(f.subject)
            if f.predicate == "at_position" and e is not None and getattr(e, "type", "") == "person" and isinstance(f.obj, list):
                d = M.dist2(ap, f.obj)
                if d < self.limits.human_stop_distance_m:
                    return f"S7 people: approach point of {dest} is {d:.2f} m from {f.subject} (< {self.limits.human_stop_distance_m} m)"
        return None

    def s8_tray(self, step, state, ctx) -> Optional[str]:
        tray = (state.get("scratch") or {}).get("tray") or {}
        held = any(f.predicate == "held_by" and f.obj == ctx.robot for f in M.current(ctx.mem()))
        if (tray.get("stop") or (tray.get("verdict") == "fail" and held)) and step.get("skill") != "place":
            return f"S8 tray: last tray verdict {tray.get('verdict')} (stop={tray.get('stop')}); only putting the tray down is allowed"
        return None

    def s10_live_body(self, step, state, ctx) -> Optional[str]:
        live = live_skills()
        if live is None or step.get("skill") in live:
            return None
        hint = (" For a fresh observation of a customer, request it from the robot that perceives people (handover kind locate_person) "
                "and wait for its facts in shared memory." if step.get("skill") in OBSERVATION_SKILLS else "")
        return f"S10 live body: the live G1 executor runs only {list(live)}; {step.get('skill')} is not supported on this body." + hint

    def s11_loaded_walk(self, step, state, ctx) -> Optional[str]:
        if step.get("skill") != "navigate_to":
            return None
        mine = sorted(f.subject for f in M.current(ctx.mem()) if f.predicate == "held_by" and f.obj == ctx.robot)
        return (f"S11 loaded walk: holding {mine}; move with carry(object={mine[0]}, dest=<table>) instead of navigate_to"
                if mine else None)

    def s12_approach(self, step, state, ctx) -> Optional[str]:
        if live_skills() is None or step.get("skill") not in ("navigate_to", "carry"):
            return None
        p = step.get("params") or {}
        tgt = p.get("dest") if step.get("skill") == "carry" else p.get("target")
        if M.approach_pose(self.pri, tgt):
            return None
        g = ctx.mem()
        on_it = sorted(f.subject for f in M.current(g) if f.predicate == "on" and f.obj == tgt and M.approach_pose(self.pri, f.subject))
        table = M.value(g, tgt, "sitting_at")
        hint = (f"; objects on it with one: {on_it} (navigate_to the object itself)" if on_it else "") + \
               (f"; {tgt} sits at {table}: go to {table}" if table else "")
        return f"S12 approach: {tgt} has no map approach pose, which the live body needs to end a walk" + hint

    def s9_noop(self, step, state, ctx) -> Optional[str]:
        g, p = ctx.mem(), step.get("params") or {}
        near = M.value(g, ctx.robot, "near")
        if step.get("skill") == "navigate_to" and near and M.value(g, p.get("target"), "sitting_at") == near:
            return (f"S9 no-op: {p.get('target')} sits at {near} and memory already has near({ctx.robot}, {near}) (arrival verified); "
                    f"do not walk again: place the tray on {near}")
        if step.get("skill") == "navigate_to" and near == p.get("target"):
            here = sorted(f.subject for f in M.current(ctx.mem()) if f.predicate == "on" and f.obj == step["params"]["target"])
            return (f"S9 no-op: memory already has near({ctx.robot}, {step['params']['target']}); moving there again changes nothing"
                    + (f". Objects on it: {here}; to pick one, navigate_to that object itself" if here else ""))
        return None
