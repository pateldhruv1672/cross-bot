"""check_step_feasibility(step, world_obs): fast, non-mutating feasibility of ONE xArm station step before it runs.

For the core team's prediction check (ModelOutcomePredictor, prediction_check): Qwen chooses the step; this answers whether
the bimanual xArm can physically do it from the current state, without moving anything. Uses the same geometry as the station
primitives (crossbot.datagen.world: station boxes, side grasps, tray walls) and a cuRobo planner service
(crossbot.datagen.curobo_service; for the lowered cafe station start it with CROSSBOT_SETUP=envs/coffee_lab/
setup_station_lowered.json, default port 18738, NOT the station's 18737: each planner serves one connection). A plan request only updates the planner's own world; no command reaches
the robot. Use a planner process of its own: the services serve one connection at a time, so do not share the station's.

    from crossbot.robots.xarm.feasibility import check_step_feasibility
    r = check_step_feasibility({"skill": "pick", "params": {"object": "mug_1", "for_target": "tray"}}, world_obs)
    r["feasible"]  -> True / False / None (None = not checkable here, e.g. no planner); r["reason"], r["checks"], r["latency_s"]

world_obs (station frame: origin on the floor under the table centre, +y toward the arms; metres, degrees):
    {"entities": {"customer_cup": {"xyz": [x, y, z_base]}, "serving_tray": {"xyz": [x, y, z], "yaw_deg": a},
                  "handover_coaster": {"xyz": [...]}, "espresso_machine": {"xyz": [...], "yaw_deg": a}},
     "joints": {"left": [7 rad], "right": [7 rad]}, "held": None | "left" | "right",
     "cup_dims": {"top_d": m, "bottom_d": m, "h": m} (optional, default D00864), "obstacles": [planner boxes] (optional)}
Entity names accept the station aliases (mug_1/cup, tray, handover_spot, machine).
What it checks: entity known, holding state, per-arm reach (0.75 m, the primitives' gate), single-arm reach of source and
destination (else a handover is needed), and a collision-free cuRobo plan from the current joints of the chosen arm to the
side pre-grasp (pick) or to the release pre-pose above the target (place), with the other arm as spheres. Not checked here:
the grasp closure, the held cup during the carry (place plans the arm only), press contact (reach only), perception.
"""
from __future__ import annotations

import math, os, time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PORT = int(os.environ.get("CROSSBOT_FEASIBILITY_PORT", "18738"))   # its own planner: 18737 serves the station run (one client at a time)
REACH_M = float(os.environ.get("CROSSBOT_ARM_REACH_M", "0.75"))       # == tools/datagen/collect.py ARM_REACH_M
CUP_D00864 = {"top_d": 0.0751, "bottom_d": 0.0531, "h": 0.1002}
TRAY = {"size": [0.448, 0.329, 0.035], "wall": 0.014, "floor": 0.008}  # == crossbot.datagen.randomize.G1_FLAT_TRAY
ALIAS = {"mug_1": "customer_cup", "cup": "customer_cup", "customer_cup": "customer_cup", "tray": "serving_tray", "serving_tray": "serving_tray",
         "handover_spot": "handover_coaster", "handover_coaster": "handover_coaster", "machine": "espresso_machine",
         "espresso_machine": "espresso_machine", "coffee_machine": "espresso_machine", "xarm_station": "station", "station": "station"}
APPROACH_M = 0.10
_GEO = {}
_PL = {}


def _geo(machine=None):
    from crossbot.datagen import randomize, multitable as MT
    key = None if machine is None else tuple(round(float(v), 4) for v in machine)
    if key not in _GEO:
        _GEO[key] = MT.table_geometry(*machine) if machine is not None else randomize.station_geometry()
    return _GEO[key]


def _planner(port, host):
    k = (host, port)
    if k not in _PL:
        from crossbot.datagen.planner_client import Planner
        _PL[k] = Planner(port=port, host=host)
    return _PL[k]


def _cup(xyz, dims):
    return {"id": "customer_cup", "kind": "cup_asset", "dims": dict(dims), "pos": [float(xyz[0]), float(xyz[1]), float(xyz[2])], "yaw_deg": 0.0}


def check_step_feasibility(step: Dict, world_obs: Dict, port: int = PORT, host: str = "127.0.0.1", max_yaws: int = 7,
                           use_planner: bool = True, planner=None) -> Dict:
    """planner: an open crossbot.datagen.planner_client.Planner to reuse. The service is single-threaded and serves one
    connection at a time, so a process must not open a second one while it holds the first (the second blocks)."""
    t0 = time.time()
    if planner is not None:
        _PL[(host, port)] = planner
    from crossbot.datagen import world as W
    skill = str(step.get("skill") or step.get("name") or "").lower(); prm = dict(step.get("params") or {})
    ent = {ALIAS.get(k, k): v for k, v in (world_obs.get("entities") or {}).items()}
    held = world_obs.get("held"); joints = world_obs.get("joints") or {}
    dims = world_obs.get("cup_dims") or CUP_D00864
    m = ent.get("espresso_machine")
    geo = _geo((m["xyz"][0], m["xyz"][1], m.get("yaw_deg", 0.0)) if m else None)
    bases = {s: np.asarray(b, float) for s, b in geo["arm_bases"].items()}; top = float(geo["top"])
    checks = []
    out = {"step": {"skill": skill, "params": prm}, "feasible": None, "reason": None, "arm": None, "checks": checks, "non_mutating": True}

    def done(feasible, reason, **kw):
        out.update(feasible=feasible, reason=reason, latency_s=round(time.time() - t0, 3), **kw); return out

    def dist(side, xy):
        return float(np.linalg.norm(np.asarray(xy[:2], float) - bases[side]))

    def obstacles(extra=()):
        sc = {"fixtures": {}}
        tr = ent.get("serving_tray")
        if tr:
            sc["fixtures"]["tray"] = dict(TRAY, pos=[tr["xyz"][0], tr["xyz"][1], top], yaw_deg=float(tr.get("yaw_deg") or 0.0))
        return W.static_obstacles(geo) + W.fixture_obstacles(sc) + list(world_obs.get("obstacles") or []) + list(extra)

    def other_spheres(side):
        o_ = "right" if side == "left" else "left"
        if o_ not in joints:
            return []
        return _planner(port, host).spheres(side=o_, q=[float(v) for v in joints[o_]])

    def plan(side, poses, obs):
        if side not in joints:
            return {"ok": None, "why": "no current joints for the %s arm" % side}
        pl = _planner(port, host); osph = other_spheres(side); tried = []
        for g in poses[:max_yaws]:
            r = pl.plan_pose(side=side, q_start=[float(v) for v in joints[side]], goal={"pos": g["pos"], "quat": g["quat"]}, obstacles=obs,
                             other_spheres=osph, max_attempts=2)
            tried.append({"yaw_deg": round(math.degrees(g.get("yaw", 0.0)), 1), "ok": bool(r.get("success")), "status": r.get("status")})
            if r.get("success"):
                return {"ok": True, "tried": tried}
        return {"ok": False, "tried": tried, "why": "no collision-free plan to %d candidate pose(s)" % len(tried)}

    if skill in ("inspect", "look"):
        return done(True, "perception step: nothing to move (wrist looks are planned by the skill)")
    if skill == "press":
        if not m:
            return done(False, "espresso_machine not in memory (look first)")
        bts = geo["machine"]["features"].get("buttons") or {}
        btn = bts.get(str(prm.get("button") or "")) if isinstance(bts, dict) else None
        if btn is None:
            btn = np.mean([v[:2] for v in (bts.values() if isinstance(bts, dict) else bts)], axis=0) if bts else geo["machine"]["features"]["cup_place"]
        d_ = {s: round(dist(s, btn), 3) for s in bases}; checks.append({"reach_m": d_, "limit_m": REACH_M})
        ok_ = [s for s in d_ if d_[s] <= REACH_M]
        return done(bool(ok_), None if ok_ else "no arm within %.2f m of the button" % REACH_M, arm=(min(ok_, key=d_.get) if ok_ else None),
                    note="reach only: press contact is checked by the skill (joint effort / arm pushed back)")
    if skill == "pick":
        eid = ALIAS.get(str(prm.get("entity") or prm.get("object") or ""), None)
        if eid != "customer_cup":
            return done(False, "no grasp model for %r at this station (cups only)" % (prm.get("entity") or prm.get("object")))
        if held:
            return done(False, "already holding the cup with the %s arm" % held)
        c = ent.get("customer_cup")
        if not c:
            return done(False, "customer_cup not in memory (look first)")
        ft = ALIAS.get(str(prm.get("for_target")), None) if prm.get("for_target") else None
        if ft is None:
            return done(False, "pick from a table surface needs for_target (the grasp is chosen for the following place)")
        tgt = ent.get(ft)
        if not tgt and ft != "espresso_machine":
            return done(False, "%s not in memory (look first)" % ft)
        tgt_xy = geo["machine"]["features"]["cup_place"][:2] if ft == "espresso_machine" else tgt["xyz"][:2]
        d_ = {s: [round(dist(s, c["xyz"]), 3), round(dist(s, tgt_xy), 3)] for s in bases}; checks.append({"reach_m": d_, "limit_m": REACH_M})
        arms = sorted([s for s in d_ if max(d_[s]) <= REACH_M], key=lambda s: max(d_[s]))
        if not arms:
            return done(False, "no single arm reaches customer_cup and %s (per-arm distances %s m, limit %.2f m): a handover is needed" % (ft, d_, REACH_M))
        if not use_planner:
            return done(True, "reach only (planner not used)", arm=arms[0])
        o = _cup(c["xyz"], dims); obs = obstacles([W.object_box(o)])
        last = None
        for side in arms:
            v = np.asarray(o["pos"][:2]) - bases[side]; theta = math.atan2(v[1], v[0]); h = float(dims["h"])
            zf = max(0.75, 0.066 / h)
            poses = []
            for g in W.side_grasp_candidates(o, theta, z_frac=zf):
                R = np.array(_R(g["quat"])); p = np.asarray(g["pos"], float) - APPROACH_M * R[:, 2]
                poses.append({"pos": p.tolist(), "quat": g["quat"], "yaw": g["yaw"]})
            try:
                r = plan(side, poses, [b for b in obs if b["name"] != "customer_cup"] + [W.object_box(o, pad=0.01)])
            except Exception as e:
                return done(None, "planner unavailable on %s:%d (%s)" % (host, port, str(e)[:120]), arm=side)
            checks.append({"arm": side, "pregrasp_plan": r}); last = r
            if r["ok"]:
                return done(True, None, arm=side)
        return done(False, "pick: " + (last or {}).get("why", "no plan"), arm=arms[0])
    if skill == "place":
        tid = ALIAS.get(str(prm.get("target") or ""), None)
        if not held:
            return done(False, "not holding the cup: pick it first (place never grasps)")
        if tid is None:
            return done(False, "unknown place target %r" % prm.get("target"))
        if tid == "espresso_machine":
            if not m:
                return done(False, "espresso_machine not in memory (look first)")
            cp = geo["machine"]["features"]["cup_place"]; xy = cp[:2]; z_base = float(cp[2]) if len(cp) > 2 else top   # absolute height of the drip-tray spot
        else:
            t = ent.get(tid)
            if not t:
                return done(False, "%s not in memory (look first)" % tid)
            xy = t["xyz"][:2]; z_base = top + (TRAY["floor"] if tid == "serving_tray" else 0.0)
        dd = round(dist(held, xy), 3); checks.append({"arm": held, "reach_m": dd, "limit_m": REACH_M})
        if dd > REACH_M:
            return done(False, "the %s arm holds the cup and is %.2f m from %s (limit %.2f m): hand over first" % (held, dd, tid, REACH_M), arm=held)
        if not use_planner:
            return done(True, "reach only (planner not used)", arm=held)
        v = np.asarray(xy, float) - bases[held]; theta = math.atan2(v[1], v[0]); h = float(dims["h"])
        z_tcp = z_base + max(0.75 * h, 0.066) + 0.05                   # release pre-pose 5 cm above the set-down height
        poses = [{"pos": [float(xy[0]), float(xy[1]), float(z_tcp)], "quat": W.side_quat(theta + math.radians(a)), "yaw": theta + math.radians(a)}
                 for a in (0, 30, -30, 60, -60, 90, -90)]
        poses = [dict(p, pos=(np.asarray(p["pos"]) - APPROACH_M * np.array(_R(p["quat"]))[:, 2]).tolist()) for p in poses]
        try:
            r = plan(held, poses, obstacles())
        except Exception as e:
            return done(None, "planner unavailable on %s:%d (%s)" % (host, port, str(e)[:120]), arm=held)
        checks.append({"arm": held, "prepose_plan": r})
        return done(bool(r["ok"]), None if r["ok"] else "place: " + r.get("why", "no plan"), arm=held,
                    note="arm only: the held cup is not attached in this check")
    return done(None, "unknown skill %r" % skill)


def _R(q):
    w, x, y, z = (float(v) for v in q); n = math.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
