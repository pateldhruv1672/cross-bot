"""Tray verifier agent (G1). Confirms from the robot's own sensing that the tray was picked, carried level and placed
at the right table. Code only.

Checks per step (object = the step's object, e.g. the tray; load = what memory has on it, e.g. the cup):
  pick   held by this robot; both hands in contact (executor telemetry); level (IMU + joint-FK hand pose telemetry);
         load still on it.
  carry  still held; max tilt during the walk under the limit; load still on it; arrived (Navigation report).
  place  on the target; no longer held; load still on it; the target is where the person currently is (fresh memory).
Held / on / released come from the body's own report of the step (not from shared memory, which the Memory audit checks
in parallel). Telemetry comes from the live G1 executor (cross-bot/state/parallelRun/agentTeams/split/requests/g1Team). A check without
telemetry is UNMEASURED, never passed; the symbolic world has no IMU, FK or contact data."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from langgraph.config import get_store
from langgraph.graph import END, START, StateGraph

from crossbot.core.world import parse_atom
from crossbot.tasks import handover as H

from .. import memory as M
from ..state import G1State, TrayOut, msg

AGENT = "tray_verifier"


def _check(name: str, ok: Optional[bool], detail: str) -> Dict[str, Any]:
    return {"check": name, "result": "pass" if ok is True else "fail" if ok is False else "unmeasured", "detail": detail}


def build(ctx, limits):
    pri = M.priors(ctx.pack)

    def verify(state: G1State):
        ex, nav, task = state.get("exec") or {}, state.get("nav") or {}, state.get("task") or {}
        skill, params = ex.get("skill"), ex.get("params") or {}
        obj = params.get("object")
        ctx.refresh()
        g = ctx.mem()
        tele = ex.get("telemetry") or {}
        load = sorted(f.subject for f in M.current(g) if f.predicate == "on" and f.obj == obj)
        expected_load = []                                    # what the task says rides on this object: on(?x, obj) atoms
        k = ctx.pack.handovers.get(task.get("kind")) if task.get("kind") else None
        for a in (list(k.preconditions or []) if k else []):
            neg, p, s, o = parse_atom(H.subst(a, task.get("params") or {}))
            if not neg and p == "on" and o == obj and not str(s).startswith(("?", "$")):
                expected_load.append(s)
        rep = (ex.get("raw") or {}).get("facts") or []          # what the robot's own body reported for this step
        rep_val = lambda s, p: next((f.get("obj") for f in rep if f.get("subject") == s and f.get("predicate") == p), None)
        holder = rep_val(obj, "held_by") if rep else M.value(g, obj, "held_by")
        checks: List[Dict[str, Any]] = []
        if not ex.get("ok"):
            checks.append(_check("skill", False, f"{skill} failed: {ex.get('reason')}"))
        tilt = tele.get("tray_tilt_deg_max", tele.get("tray_tilt_deg"))
        tilt_ok = None if tilt is None else float(tilt) <= limits.tray_tilt_max_deg
        hands = tele.get("hands_in_contact")
        need = int(((pri.get(obj) or {}).get("attrs") or {}).get("min_grippers") or limits.min_hands_on_tray)
        if skill == "pick":
            checks.append(_check("held", holder == ctx.me, f"held_by({obj}) = {holder}"))
            checks.append(_check("hands_in_contact", None if hands is None else int(hands) >= need, f"{hands} of {need} hands (contact telemetry)"))
            checks.append(_check("level", tilt_ok, f"tilt {tilt} deg, limit {limits.tray_tilt_max_deg} (IMU + joint-FK hand pose)"))
        elif skill == "carry":
            checks.append(_check("held", holder == ctx.me, f"held_by({obj}) = {holder}"))
            checks.append(_check("level_during_walk", tilt_ok, f"max tilt {tilt} deg, limit {limits.tray_tilt_max_deg}"))
            checks.append(_check("arrived", nav.get("arrived"), str(nav.get("arrival_detail"))))
        elif skill == "place":
            target = params.get("target")
            on = rep_val(obj, "on") if rep else M.value(g, obj, "on")
            checks.append(_check("on_target", on == target, f"on({obj}) = {on}, target {target} (body report)"))
            checks.append(_check("released", holder != ctx.me and on == target, f"held_by({obj}) = {holder}, on = {on} (body report)"))
            person = (task.get("params") or {}).get("person")
            if person:
                f = M.latest(g, person, "sitting_at")
                bound = ((ctx.pack.handovers.get(task.get("kind")).freshness_s or {}) if task.get("kind") in ctx.pack.handovers else {}).get("sitting_at")
                fresh = None if f is None else (bound is None or M.age_s(f) <= bound)
                checks.append(_check("right_table", (f is not None and f.obj == target and bool(fresh)),
                                     f"memory: sitting_at({person}, {getattr(f, 'obj', None)}) age {M.age_s(f) if f else None} s (bound {bound}); placed at {target}"))
            checks.append(_check("level_at_release", tilt_ok, f"tilt {tilt} deg"))
        if obj and expected_load and skill in ("pick", "carry", "place"):
            missing = [x for x in expected_load if x not in load]
            checks.append(_check("load_on_tray", not missing, f"on {obj}: {load}; expected {expected_load}"))
        fails = [c for c in checks if c["result"] == "fail"]
        verdict = {"t": time.time(), "skill": skill, "object": obj, "checks": checks,
                   "verdict": "fail" if fails else ("verified" if all(c["result"] == "pass" for c in checks) else "pass_with_unmeasured"),
                   "telemetry": tele, "stop": bool(tilt is not None and float(tilt) > limits.tray_tilt_stop_deg)}
        get_store().put(("robot", ctx.me, "tray"), f"{skill}-{int(verdict['t'] * 1000)}", verdict)
        ctx.note(AGENT, "verdict", skill=skill, ok=verdict["verdict"], reason="; ".join(f"{c['check']}={c['result']}" for c in checks)[:300])
        text = f"{skill}({obj}): {verdict['verdict']} - " + "; ".join(f"{c['check']} {c['result']} ({c['detail']})" for c in checks)
        return {"tray": verdict, "notes": [msg(AGENT, text[:600])]}

    g = StateGraph(G1State, output_schema=TrayOut)
    g.add_node("verify", verify)
    g.add_edge(START, "verify")
    g.add_edge("verify", END)
    return g.compile()
