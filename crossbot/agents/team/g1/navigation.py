"""Navigation agent (G1): moves the robot. Since the g1_top_cam change (g1TopCamera/teamLayer) it never chooses a stance at a
table: approach(table, side) and carry(object, dest, side) end at the stance computed from the table the robot PERCEIVES
(topview.stance: measured edge + executor place standoff; ledger G1-T3); the authored layout approach for tables is the
labelled baseline CROSSBOT_G1_AUTHORED_APPROACH=1 (G1-T9). Every remaining code decision is journalled as a fallback
(G1-T1 path, G1-T2 pickup stance, G1-T4 start pose, G1-T5 doors; rules.CODE_DECISIONS).

Earlier description: Route to a station, table or person from the map and memory, doors on the way,
then an arrival check. It runs the walk skills of the G1 skill layer (navigate_to, carry, open_door); WHERE to go is the
Planner's decision, and every move has passed Safety first.

  route   destination = the map's approach pose of the target (else its position in memory); start = the robot's last
          at_position; A* on the occupancy map (crossbot.robots.g1.carry_route) gives lab-frame [x, y] waypoints; doors near
          the route are listed. The route is ALWAYS passed to the skill layer as params.route (F10: the executor never plans
          its own route in team mode). Map: the env pack's authored occupancy grid (labelled evaluation input; a live
          SLAM/Nav2 map in deployment). No route -> the step still goes, and fallback F10 is journalled, never silent.
  move    a door memory says is closed is opened first (navigate to it, open_door), then the walk skill itself.
  arrive  near(self, target) reported by the body, and (when the map has an approach pose) the reported position within
          arrival_tolerance_m of it. Only the body's report counts; Memory audit checks shared memory afterwards."""
from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List

from langgraph.graph import END

from crossbot.agents.team.core import ExecutorAgent

from . import memory as M
from . import topview as TV
from .rules import start_pose_file, authored_approach_baseline
from . import skills as S


def seg_dist(p, a, b) -> float:
    ax, ay, bx, by, px, py = a[0], a[1], b[0], b[1], p[0], p[1]
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def snap_free(m, p, max_m: float = 0.8):
    """Nearest free cell of the inflated grid to p (robots stand next to furniture, inside its inflation), within max_m."""
    from crossbot.robots.g1 import carry_route as CR
    c0 = CR._cell(m, p)
    free = m["free"]
    r = int(math.ceil(max_m / m["res"]))
    best = None
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            c = (c0[0] + dy, c0[1] + dx)
            if 0 <= c[0] < free.shape[0] and 0 <= c[1] < free.shape[1] and free[c]:
                d = dy * dy + dx * dx
                if best is None or d < best[0]:
                    best = (d, c)
    if best is None:
        return None
    return tuple(float(v) for v in CR._pt(m, best[1]))


def reachable_near(m, start_xy, goal_xy, max_m: float = 2.0):
    """Free cell connected to start (flood fill on the inflated grid) closest to goal, within max_m of it."""
    from collections import deque
    from crossbot.robots.g1 import carry_route as CR
    free = m["free"]
    s, g = CR._cell(m, start_xy), CR._cell(m, goal_xy)
    if not (0 <= s[0] < free.shape[0] and 0 <= s[1] < free.shape[1]) or not free[s]:
        return None
    lim = (max_m / m["res"]) ** 2
    seen, q, best = {s}, deque([s]), None
    while q:
        c = q.popleft()
        d = (c[0] - g[0]) ** 2 + (c[1] - g[1]) ** 2
        if d <= lim and (best is None or d < best[0]):
            best = (d, c)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + dy, c[1] + dx)
            if n not in seen and 0 <= n[0] < free.shape[0] and 0 <= n[1] < free.shape[1] and free[n]:
                seen.add(n); q.append(n)
    return None if best is None else tuple(float(v) for v in CR._pt(m, best[1]))


class G1Navigation(ExecutorAgent):
    def __init__(self, spec, ctx, limits):
        super().__init__(spec, ctx)
        self.limits, self.pri = limits, M.priors(ctx.pack)
        self._map = None

    def _is_table(self, eid) -> bool:
        e = self.ctx.canvas.g.entities.get(eid)
        typ = getattr(e, "type", None) or ((self.pri.get(eid) or {}).get("type"))
        return str(typ or "") == "table" or str(eid or "").startswith("table")

    def plan_route(self, start, dest):
        """A* waypoints [[x, y], ...] in the lab frame from start to dest; (None, reason) if no route."""
        from crossbot.robots.g1 import carry_route as CR
        if not start or not dest:
            return None, f"no start ({start}) or destination ({dest}) position in memory or map"
        try:
            if self._map is None:
                self._map = CR.load_map()
            s = snap_free(self._map, start[:2], 1.2)
            if s is None:
                return None, f"start {start[:2]} is not near free space"
            d = reachable_near(self._map, s, dest[:2])       # stations sit inside their inflation: nearest REACHABLE free cell
            if d is None:
                return None, f"no free cell reachable from {s} near {dest[:2]}"
            pts = CR.plan(s, d, self._map)
            wps = [[round(float(x), 3), round(float(y), 3)] for x, y in pts]
            wps[-1] = [round(float(dest[0]), 3), round(float(dest[1]), 3)]
            return wps, None
        except Exception as e:
            return None, f"{type(e).__name__}: {e}"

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
        own = getattr(self, "_own_pose", None)
        if own:                                            # this robot's own last body report (executor pelvis pose, its G1-S3 fallback)
            start = own["pos"][:2]
            self.ctx.journal("start_pose", source=f"own body report after {own.get('skill')} (executor robot_pose_lab; executor fallback G1-S3)",
                             pose=own["pos"], age_s=round(time.time() - own["t"], 1))
        else:
            start = M.position(g, self.pri, self.ctx.robot)
        if start is None and start_pose_file():            # strict live runs: no symbolic observation before the first result
            try:
                rp = json.loads(open(start_pose_file(), encoding="utf-8").read()).get("robot_pose_lab")
                if rp:
                    start = [float(rp[0]), float(rp[1])]
                    self.ctx.journal("start_pose", source="executor ready.json robot_pose_lab (measured; pelvis odometry stand-in)", pose=rp)
            except Exception as e:
                self.ctx.journal("start_pose_error", reason=f"{type(e).__name__}: {str(e)[:200]}")
        stance = None
        if skill == "approach" or (skill == "carry" and params.get("side")):
            cobs = TV.cited_obs(self.ctx)                     # the frame the step was decided and checked on (never a newer view)
            tid, side = (params.get("table"), params.get("side")) if skill == "approach" else (params.get("dest"), params.get("side"))
            stance = TV.stance(cobs, tid, side) if cobs is not None else {"error": "no cited top-camera observation"}
            stance["view_age_s"] = TV.age_s(cobs)
            stance["frame_id"] = (cobs or {}).get("frame_id")
            target = tid
            ap = stance.get("stance")
            if ap:
                self.ctx.fallback("G1-T3", f"g1_navigation {skill}({tid}, {side})", "stance geometry from the perceived edge and the executor's "
                                  f"place standoff: {ap}", stance=stance)
        elif authored_approach_baseline() or not self._is_table(target):
            ap = M.approach_pose(self.pri, target)
            if ap and self._is_table(target):
                self.ctx.fallback("G1-T9", f"g1_navigation {skill}({target})", "authored table approach pose (labelled baseline flag)")
            elif ap:
                self.ctx.fallback("G1-T2", f"g1_navigation {skill}({target})", "authored approach pose of a non-table target "
                                  "(the executor's pick admission requires the tray pickup pose)")
        else:
            ap = None                                      # team mode: no authored pose for a table (Safety S12 refuses this step)
        dest = ap or (None if stance is not None else M.position(g, self.pri, target))
        e = self.ctx.canvas.g.entities.get(target)
        reg = self.ctx.canvas.g.regions.get(target)
        if dest is None and reg is not None and getattr(reg, "polygon", None):   # a region: its map polygon's centroid
            pts = [(float(v["x"]), float(v["y"])) if isinstance(v, dict) else (float(v[0]), float(v[1])) for v in reg.polygon]
            dest = [sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)]
        if dest is None and getattr(e, "type", "") == "person":     # a person without a measured position: their table, from fresh memory
            f = M.latest(g, target, "sitting_at")
            if f is not None and isinstance(f.obj, str):
                dest = M.approach(self.pri, f.obj) or M.position(g, self.pri, f.obj)
        doors: List[Dict[str, Any]] = []
        if start and dest and skill != "open_door":
            for eid, e in self.ctx.canvas.g.entities.items():
                if getattr(e, "type", "") != "door":
                    continue
                p = M.position(g, self.pri, eid)
                if p and seg_dist(p, start, dest) <= self.limits.route_door_margin_m:
                    doors.append({"door": eid, "state": M.value(g, eid, "door_state"), "dist_to_route_m": round(seg_dist(p, start, dest), 2)})
        wps, why = (self.plan_route(start, dest) if skill != "open_door" else (None, "open_door: no route"))
        if stance is not None and stance.get("error"):
            why = "no stance: " + stance["error"]
        if wps:
            self.ctx.fallback("G1-T1", f"g1_navigation {skill}({target})", f"path geometry by A* on the authored occupancy grid ({len(wps)} waypoints)")
        if start is not None and skill != "open_door":
            self.ctx.fallback("G1-T4", f"g1_navigation {skill}({target})", "route start from the own last body report / ready.json pose "
                              "(executor pelvis pose, its G1-S3)")
        nav = {"t": time.time(), "skill": skill, "target": target, "start": start, "dest_point": dest, "stance": stance,
               "dest_kind": "approach" if ap else "position", "straight_m": round(M.dist2(start, dest), 2) if start and dest else None,
               "route": wps, "route_error": why, "route_m": round(sum(math.dist(a, b) for a, b in zip(wps, wps[1:])), 2) if wps else None,
               "map": "env pack occupancy grid (authored; labelled evaluation input; ledger G1-T1)",
               "doors_on_route": doors, "speed_limit_mps": min(self.limits.max_base_speed_mps, float(self.ctx.resume.locomotion.nav_speed_mps))}
        note = (f"route {skill} -> {target}: {len(wps)} waypoints, {nav['route_m']} m (straight {nav['straight_m']} m), doors {[d['door'] for d in doors]}"
                if wps else f"route {skill} -> {target}: NO route ({why})")
        return {"work": {"nav": nav, "visits": [self.visit(note)]}}

    def move(self, io):
        w, state = dict(io["work"]), io["inp"]
        nav, pre = w["nav"], []
        for d in nav["doors_on_route"]:
            if d.get("state") != "closed":
                continue
            if "open_door" not in self.ctx.caps:
                w["visits"].append(self.visit(f"door {d['door']} closed on the route; this body cannot open doors")); continue
            self.ctx.fallback("G1-T5", f"g1_navigation move -> {nav['target']}", f"door {d['door']} closed on the route: opened by code first")
            for sk, pr in (("navigate_to", {"target": d["door"]}), ("open_door", {"door": d["door"]})):
                r = S.execute(self.ctx, state, sk, pr, self.name)
                pre.append({"skill": sk, "params": pr, "ok": r["success"], "why": r.get("failure_reason")})
                w["visits"].append(self.visit(f"door {d['door']}: {sk} {'ok' if r['success'] else 'failed: ' + str(r.get('failure_reason'))}"))
        st = state["step"]
        extra = {}
        if st["skill"] in ("approach", "carry") and nav.get("stance") is not None and not (nav["stance"] or {}).get("stance"):
            w["rec"] = {"op": "execute", "skill": st["skill"], "params": dict(st.get("params") or {}), "success": False, "not_executed": True,
                        "failure_reason": "not executed: " + str(nav.get("route_error")), "facts": [], "telemetry": {}, "evidence": [],
                        "door_steps": pre, "route_passed": False}
            return {"work": w}
        if nav.get("route") and st["skill"] in ("navigate_to", "carry", "approach"):
            # agreed live payload (cross-bot/state/parallelRun/e2eLive/g1Commands): route = coffee_lab-frame [x, y] waypoints,
            # approach = [x, y, yaw_deg] the walk must end at, arrival = tolerances the executor must meet
            extra = {"route": nav["route"]}
            if nav.get("dest_kind") == "approach" and nav.get("dest_point"):
                extra["approach"] = [round(float(v), 3) for v in nav["dest_point"][:3]]
            if nav.get("stance"):
                extra["stance_source"] = "perceived: g1_top_cam table edge + executor place standoff (G1-T3)"
                extra["stance"] = (nav["stance"] or {}).get("stance")
            extra["arrival"] = {"pos_tol_m": self.limits.arrival_tolerance_m, "yaw_tol_deg": self.limits.arrival_yaw_tolerance_deg}
        if not extra and st["skill"] in ("navigate_to", "carry", "approach"):
            self.ctx.journal("fallback", id="F10", where=f"g1_navigation {st['skill']} {st.get('params')}",
                             why="no route passed (" + str(nav.get("route_error")) + "); the skill layer decides the path")
        w["rec"] = {**S.execute(self.ctx, state, st["skill"], dict(st.get("params") or {}), self.name, extra_args=extra), "door_steps": pre,
                    "route_passed": bool(extra)}
        return {"work": w}

    def arrive(self, io):
        w = dict(io["work"])
        nav, rec = dict(w["nav"]), w["rec"]
        target, me = nav["target"], self.ctx.robot
        facts = rec.get("facts") or []
        near = any(f.get("subject") == me and f.get("predicate") == "near" and f.get("obj") == target for f in facts)
        pos = next((f.get("obj") for f in facts if f.get("subject") == me and f.get("predicate") == "at_position"), None)
        if pos is None:                                    # live executor: the near fact carries the measured pose; else measured.robot_pose_lab
            pos = next((f.get("position") for f in facts if f.get("subject") == me and f.get("predicate") == "near" and f.get("position")), None)
            meas = ((rec.get("physics") or {}).get("measured") or {})
            pose = meas.get("robot_pose_lab")
            if pose is not None and (pos is None or len(pos) < 3 or len(pose) > len(pos)):
                pos = pose
        if pos is not None and len(pos) >= 2:             # own measured pose for the next route start (memory skips physics-source poses)
            self._own_pose = {"pos": [float(v) for v in pos], "t": time.time(), "skill": nav.get("skill"), "seq": rec.get("seq")}
        dist = round(M.dist2(pos, nav["dest_point"]), 2) if (pos and nav.get("dest_point")) else None
        use_dist = dist is not None and nav["dest_kind"] == "approach"
        dyaw = None
        ap = nav.get("dest_point")
        if use_dist and ap is not None and len(ap) >= 3 and pos is not None and len(pos) >= 4:      # pose [x, y, z, yaw] from the executor
            dyaw = round(abs((float(pos[3]) - float(ap[2]) + 180.0) % 360.0 - 180.0), 1)
        yaw_ok = dyaw is None or dyaw <= self.limits.arrival_yaw_tolerance_deg
        arrived = bool(rec["success"] and near and (not use_dist or dist <= self.limits.arrival_tolerance_m) and yaw_ok)
        nav.update(arrived=arrived, arrival_yaw_err_deg=dyaw, arrival=f"near({me}, {target}) reported={near}; position {pos}" +
                   (f", {dist} m from the approach pose (tolerance {self.limits.arrival_tolerance_m} m)" if use_dist else "") +
                   (f", heading error {dyaw} deg (tolerance {self.limits.arrival_yaw_tolerance_deg} deg)" if dyaw is not None else ""))
        if rec["success"] and not arrived:                 # the body says done but the arrival check disagrees: not a success
            rec = {**rec, "success": False, "failure_reason": "arrival check failed: " + nav["arrival"]}
        self.ctx.store.put(("robot", me, "nav"), f"{int(time.time() * 1000)}", nav) if self.ctx.store is not None else None
        visits = w["visits"] + [self.visit(("arrived: " if arrived else "NOT arrived: ") + nav["arrival"], skill=nav["skill"])]
        return {"out": {"result": rec, "route": visits, "scratch": {"nav": nav}}}


class G1Skills(ExecutorAgent):
    """The G1 skill-layer worker for every non-walking skill (pick, place, survey, inspect, ...). No decisions."""
    # the executor's ego commands (G1 skill layer 005d362, g1TopCamera/skillLayer/unloadedPrimitives): exact parameter sets
    EGO_COMMANDS = {"look_around": ("angle_deg",), "advance": ("bearing_deg", "distance_m")}

    def run(self, state):
        st = state["step"]
        params = dict(st.get("params") or {})
        if st["skill"] in self.EGO_COMMANDS:
            # map the planner's chosen step to the executor command (coordinator 03:30 / 05:30, E2): its own numbers, plus
            # frame_id = the LIVE frame Safety S19 verified (<= 0.5 s, nothing worse than the cited frame) and cited_frame_id = the
            # frame the decision was made on. Every executor gate runs on frame_id. No choice, no substitution; a missing number or
            # a missing live frame stays missing (the executor refuses it).
            cf = self.ctx.extra.get("g1_cited_frame") or {}
            live = (self.ctx.extra.get("g1_live") or {}).get("geometry") or {}
            params = {k: params[k] for k in self.EGO_COMMANDS[st["skill"]] if k in params}
            params["frame_id"] = live.get("frame_id")
            params["cited_frame_id"] = cf.get("frame_id")
            self.ctx.journal("ego_command", skill=st["skill"], params=params, cited_kind=cf.get("kind"), cited_age_s=TV.age_s(cf.get("obs")),
                             live_age_s=TV.age_s(live or None), planner_params=st.get("params"))

        rec = S.execute(self.ctx, state, st["skill"], params, self.name)
        return {"result": rec, "route": [self.visit(("ok" if rec["success"] else "failed: " + str(rec.get("failure_reason"))), skill=st["skill"])]}
