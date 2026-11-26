"""Navigation agent (G1). Moves the robot: route to a station, table or region from the map and memory, doors on the
way, then an arrival check. Calls the walk skills of the G1 skill layer (navigate_to, carry, open_door); it does not
decide where to go (the Planner does) and never bypasses Safety.

route    destination point = the map's approach pose of the target (else its position in memory); start = the robot's
         at_position in memory; doors whose position lies within route_door_margin_m of the straight segment are on
         the route; a door memory says is closed is opened first (navigate to it, open_door) when the body can.
move     one walk skill through the body backend.
arrive   arrival check from what the backend reported: near(self, target) and the distance from the reported position
         to the destination point (within arrival_tolerance_m)."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

from langgraph.graph import END, START, StateGraph

from .. import memory as M
from .. import skills as S
from ..state import G1State, NavOut, msg

AGENT = "navigation"


def seg_dist(p, a, b) -> float:
    ax, ay, bx, by, px, py = a[0], a[1], b[0], b[1], p[0], p[1]
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def build(ctx, limits):
    pri = M.priors(ctx.pack)

    def route(state: G1State):
        st = state.get("step") or {}
        skill, params = st.get("skill"), st.get("params") or {}
        target = params.get("dest") or params.get("target") or params.get("door")
        g = ctx.mem()
        start = M.position(g, pri, ctx.me)
        ap = M.approach(pri, target)
        dest = ap or M.position(g, pri, target)
        doors: List[Dict[str, Any]] = []
        if start and dest and skill != "open_door":
            for eid, e in ctx.canvas.g.entities.items():
                if getattr(e, "type", "") != "door":
                    continue
                p = M.position(g, pri, eid)
                if p and seg_dist(p, start, dest) <= limits.route_door_margin_m:
                    doors.append({"door": eid, "state": M.value(g, eid, "door_state"), "dist_to_route_m": round(seg_dist(p, start, dest), 2)})
        nav = {"t": time.time(), "skill": skill, "target": target, "start": start, "dest_point": dest,
               "dest_kind": "approach pose (map)" if ap else "entity position (no approach pose; arrival = near fact only)",
               "length_m": round(M.dist2(start, dest), 2) if start and dest else None, "doors_on_route": doors,
               "speed_limit_mps": min(limits.max_base_speed_mps, float(ctx.resume.locomotion.nav_speed_mps))}
        ctx.note(AGENT, "route", skill=skill, params=params, reason=f"{nav['length_m']} m, doors {[d['door'] for d in doors]}")
        return {"nav": nav}

    def move(state: G1State):
        st, nav = state.get("step") or {}, dict(state.get("nav") or {})
        hist, notes = [], []
        for d in nav.get("doors_on_route") or []:
            if d.get("state") == "closed":
                if "open_door" not in ctx.caps:
                    notes.append(msg(AGENT, f"door {d['door']} on the route is closed and this body cannot open doors"))
                    continue
                for sk, pr in (("navigate_to", {"target": d["door"]}), ("open_door", {"door": d["door"]})):
                    r = S.run(ctx, sk, pr)
                    if r["raw"].get("success"):
                        ctx.body.ingest(r["raw"], r["raw"].get("facts") or [])
                    hist.append({"id": f"nav-{int(r['t0'] * 1000)}-{sk}", "agent": AGENT, "skill": sk, "params": pr, "ok": r["ok"], "reason": r["reason"]})
                    ctx.note(AGENT, "door", skill=sk, params=pr, ok=r["ok"], reason=r["reason"])
        ex = S.run(ctx, st["skill"], st["params"])
        ctx.note(AGENT, "move", skill=st["skill"], params=st["params"], ok=ex["ok"], reason=ex["reason"])
        hist.append({"id": f"exec-{int(ex['t0'] * 1000)}", "agent": AGENT, "skill": ex["skill"], "params": ex["params"], "ok": ex["ok"],
                     "reason": ex["reason"], "backend": ex["backend"]})
        return {"exec": ex, "history": hist, "notes": notes}

    def arrive(state: G1State):
        ex, nav = state.get("exec") or {}, dict(state.get("nav") or {})
        target = nav.get("target")
        facts = (ex.get("raw") or {}).get("facts") or []
        near = any(f.get("subject") == ctx.me and f.get("predicate") == "near" and f.get("obj") == target for f in facts)
        pos = next((f.get("obj") for f in facts if f.get("subject") == ctx.me and f.get("predicate") == "at_position"), None)
        dist = round(M.dist2(pos, nav["dest_point"]), 2) if (pos and nav.get("dest_point")) else None
        use_dist = dist is not None and str(nav.get("dest_kind", "")).startswith("approach")
        arrived = bool(ex.get("ok") and near and (not use_dist or dist <= limits.arrival_tolerance_m))
        nav.update(arrived=arrived, arrival_detail=f"near({ctx.me}, {target}) reported={near}; position {pos}, {dist} m from the {nav.get('dest_kind')}"
                                                    + (f" (tolerance {limits.arrival_tolerance_m} m)" if use_dist else ""))
        ctx.note(AGENT, "arrival", ok=arrived, reason=nav["arrival_detail"])
        notes = [] if arrived else [msg(AGENT, f"{ex.get('skill')} to {target}: NOT arrived - {nav['arrival_detail']}; {ex.get('reason') or ''}")]
        return {"nav": nav, "notes": notes}

    g = StateGraph(G1State, output_schema=NavOut)
    g.add_node("route", route)
    g.add_node("move", move)
    g.add_node("arrive", arrive)
    g.add_edge(START, "route")
    g.add_edge("route", "move")
    g.add_edge("move", "arrive")
    g.add_edge("arrive", END)
    return g.compile()
