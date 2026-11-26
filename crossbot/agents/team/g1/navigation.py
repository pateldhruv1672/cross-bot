"""Navigation agent (G1): moves the robot. Route to a station, table or person from the map and memory, doors on the way,
then an arrival check. It runs the walk skills of the G1 skill layer (navigate_to, carry, open_door); WHERE to go is the
Planner's decision, and every move has passed Safety first.

  route   destination = the map's approach pose of the target (else its position in memory); start = the robot's last
          at_position; doors within route_door_margin_m of the straight segment are on the route.
  move    a door memory says is closed is opened first (navigate to it, open_door), then the walk skill itself.
  arrive  near(self, target) reported by the body, and (when the map has an approach pose) the reported position within
          arrival_tolerance_m of it. Only the body's report counts; Memory audit checks shared memory afterwards."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List

from langgraph.graph import END

from crossbot.agents.team.core import ExecutorAgent

from . import memory as M
from . import skills as S


def seg_dist(p, a, b) -> float:
    ax, ay, bx, by, px, py = a[0], a[1], b[0], b[1], p[0], p[1]
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


class G1Navigation(ExecutorAgent):
    def __init__(self, spec, ctx, limits):
        super().__init__(spec, ctx)
        self.limits, self.pri = limits, M.priors(ctx.pack)

    def graph(self, g):
        g.add_node("route", self.route)
        g.add_node("move", self.move)
        g.add_node("arrive", self.arrive)
        g.add_edge("route", "move")
        g.add_edge("move", "arrive")
        g.add_edge("arrive", END)
        return "route"

    def route(self, io):
        st = io["inp"]["step"]
        skill, params = st["skill"], st.get("params") or {}
        target = params.get("dest") or params.get("target") or params.get("door")
        self.ctx.refresh()
        g = self.ctx.mem()
        start = M.position(g, self.pri, self.ctx.robot)
        ap = M.approach(self.pri, target)
        dest = ap or M.position(g, self.pri, target)
        doors: List[Dict[str, Any]] = []
        if start and dest and skill != "open_door":
            for eid, e in self.ctx.canvas.g.entities.items():
                if getattr(e, "type", "") != "door":
                    continue
                p = M.position(g, self.pri, eid)
                if p and seg_dist(p, start, dest) <= self.limits.route_door_margin_m:
                    doors.append({"door": eid, "state": M.value(g, eid, "door_state"), "dist_to_route_m": round(seg_dist(p, start, dest), 2)})
        nav = {"t": time.time(), "skill": skill, "target": target, "start": start, "dest_point": dest,
               "dest_kind": "approach" if ap else "position", "length_m": round(M.dist2(start, dest), 2) if start and dest else None,
               "doors_on_route": doors, "speed_limit_mps": min(self.limits.max_base_speed_mps, float(self.ctx.resume.locomotion.nav_speed_mps))}
        return {"work": {"nav": nav, "visits": [self.visit(f"route {skill} -> {target}: {nav['length_m']} m, doors {[d['door'] for d in doors]}")]}}

    def move(self, io):
        w, state = dict(io["work"]), io["inp"]
        nav, pre = w["nav"], []
        for d in nav["doors_on_route"]:
            if d.get("state") != "closed":
                continue
            if "open_door" not in self.ctx.caps:
                w["visits"].append(self.visit(f"door {d['door']} closed on the route; this body cannot open doors")); continue
            for sk, pr in (("navigate_to", {"target": d["door"]}), ("open_door", {"door": d["door"]})):
                r = S.execute(self.ctx, state, sk, pr, self.name)
                pre.append({"skill": sk, "params": pr, "ok": r["success"], "why": r.get("failure_reason")})
                w["visits"].append(self.visit(f"door {d['door']}: {sk} {'ok' if r['success'] else 'failed: ' + str(r.get('failure_reason'))}"))
        st = state["step"]
        w["rec"] = {**S.execute(self.ctx, state, st["skill"], dict(st.get("params") or {}), self.name), "door_steps": pre}
        return {"work": w}

    def arrive(self, io):
        w = dict(io["work"])
        nav, rec = dict(w["nav"]), w["rec"]
        target, me = nav["target"], self.ctx.robot
        facts = rec.get("facts") or []
        near = any(f.get("subject") == me and f.get("predicate") == "near" and f.get("obj") == target for f in facts)
        pos = next((f.get("obj") for f in facts if f.get("subject") == me and f.get("predicate") == "at_position"), None)
        dist = round(M.dist2(pos, nav["dest_point"]), 2) if (pos and nav.get("dest_point")) else None
        use_dist = dist is not None and nav["dest_kind"] == "approach"
        arrived = bool(rec["success"] and near and (not use_dist or dist <= self.limits.arrival_tolerance_m))
        nav.update(arrived=arrived, arrival=f"near({me}, {target}) reported={near}; position {pos}" +
                   (f", {dist} m from the approach pose (tolerance {self.limits.arrival_tolerance_m} m)" if use_dist else ""))
        if rec["success"] and not arrived:                 # the body says done but the arrival check disagrees: not a success
            rec = {**rec, "success": False, "failure_reason": "arrival check failed: " + nav["arrival"]}
        self.ctx.store.put(("robot", me, "nav"), f"{int(time.time() * 1000)}", nav) if self.ctx.store is not None else None
        visits = w["visits"] + [self.visit(("arrived: " if arrived else "NOT arrived: ") + nav["arrival"], skill=nav["skill"])]
        return {"out": {"result": rec, "route": visits, "scratch": {"nav": nav}}}


class G1Skills(ExecutorAgent):
    """The G1 skill-layer worker for every non-walking skill (pick, place, survey, inspect, ...). No decisions."""
    def run(self, state):
        st = state["step"]
        rec = S.execute(self.ctx, state, st["skill"], dict(st.get("params") or {}), self.name)
        return {"result": rec, "route": [self.visit(("ok" if rec["success"] else "failed: " + str(rec.get("failure_reason"))), skill=st["skill"])]}
