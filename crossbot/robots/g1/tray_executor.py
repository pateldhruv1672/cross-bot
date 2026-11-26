"""Live executor for the G1 tray skills (pick / carry / place) inside the G1 tray scene (tray_sim.py --executor-dir).

File protocol (Firebase cross-bot/state/parallelRun/e2eLive/protocol): the bridge writes cmd/<seq>.json, this executor runs ONE
command at a time and writes res/<seq>.json atomically; ready.json whenever idle; STOP in the run dir ends the run.

Scene vs coffee lab: the executor runs the existing G1 tray scene (flat tray with four cups on a narrow pick counter, destination
counter of the same shape place_d farther along the robot's heading). The scene is placed in the coffee-lab frame by one rigid
transform that puts the destination tray pose on the commanded table's tray_place point (envs/coffee_lab/layout.yaml
deliveries) with the robot facing that table's robot_pose yaw. So carry is a short straight walk (place_d), not the lab route,
and the destination is the scene's counter (top 0.784 m), not the 0.759 m lab desk. Both are stated in every result.

Facts are only what the robot measured: contact forces on the tray from the hands (held_by), hand-FK tray estimate composed
with the torso pose (the torso pose is the sim link state standing in for leg/IMU odometry, labelled) for positions, and the
non-hand support force on the tray (on). Simulator ground truth goes into "measured" with a truth_ prefix, for scoring only.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np

DELIVERIES = {                 # envs/coffee_lab/layout.yaml deliveries: tray_place (top-surface point) and robot_pose
    "table_a": {"tray_place": (1.55, 2.68), "robot_pose": (1.55, 1.95, 90.0)},
    "table_b": {"tray_place": (5.15, 2.68), "robot_pose": (5.15, 1.95, 90.0)},
    "table_c": {"tray_place": (3.85, 6.73), "robot_pose": (5.25, 7.00, 180.0)},
}
SKILLS = ("navigate_to", "pick", "carry", "place")
PICK_TARGETS = ("tray", "xarm_station", "pick_counter", "tray_pickup")   # navigate_to targets that mean the tray pickup approach pose
ROUTE_END_TOL_M = 0.10       # params.route must end within this of the target approach pose (else refused, robot not moved)
ARRIVE_TOL_M, ARRIVE_TOL_YAW_DEG = 0.50, 15.0   # navigate_to success: measured pelvis pose vs approach pose
PICK_POSE_TOL_M, PICK_POSE_TOL_YAW_DEG = 0.15, 10.0
POSE_SOURCE = "Isaac pelvis root state (odometry stand-in, fallback G1-S3)"


def _valid_number(v, limit):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) <= limit and math.isfinite(v)


def route_bad(route):
    """None if route is a finite non-empty list of [x, y] coffee_lab waypoints, else the refusal reason."""
    if not isinstance(route, list) or not route:
        return "params.route must be a non-empty list of [x, y] coffee_lab waypoints"
    if len(route) > 500:
        return f"params.route has {len(route)} waypoints (max 500)"
    for i, w in enumerate(route):
        if not (isinstance(w, (list, tuple)) and len(w) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) <= 10000 and math.isfinite(v) for v in w)):
            return f"params.route[{i}] = {w!r}: each waypoint must be [x, y] with finite numbers (coffee_lab frame, m)"
    return None
G = 9.81


def _yaw(R) -> float:
    return math.atan2(R[1, 0], R[0, 0])


class LabFrame:
    """scene -> coffee_lab rigid transform (2D + yaw): destination tray pose -> table tray_place, heading -> robot yaw."""

    def __init__(self, T_dest_scene, table: str, identity: bool = False):
        d = DELIVERIES[table]
        self.table = table
        self.identity = identity
        self.p0 = np.asarray(T_dest_scene, float)[:2, 3].copy()
        self.yaw_scene = _yaw(np.asarray(T_dest_scene, float))
        self.yaw_lab = math.radians(d["robot_pose"][2])
        self.dyaw = self.yaw_lab - self.yaw_scene
        c, s = math.cos(self.dyaw), math.sin(self.dyaw)
        self.R = np.array([[c, -s], [s, c]])
        self.q0 = np.array(d["tray_place"], float)
        if identity:                       # lab layout: the scene frame IS the coffee_lab frame
            self.p0 = np.zeros(2); self.q0 = np.zeros(2); self.R = np.eye(2); self.dyaw = 0.0

    def xyz(self, p) -> list:
        p = np.asarray(p, float)
        xy = self.R @ (p[:2] - self.p0) + self.q0
        return [round(float(xy[0]), 4), round(float(xy[1]), 4), round(float(p[2]), 4)]

    def yaw_deg(self, R) -> float:
        y = _yaw(np.asarray(R, float)) + self.dyaw
        return round(math.degrees(math.atan2(math.sin(y), math.cos(y))), 2)


class Executor:
    def __init__(self, run_dir: str, table: str, robot: str = "g1", name: str = "g1", scene_note: str = ""):
        if table not in DELIVERIES:
            raise SystemExit(f"--executor-table {table!r} not in {sorted(DELIVERIES)}")
        self.d = Path(os.path.expanduser(run_dir))
        (self.d / "cmd").mkdir(parents=True, exist_ok=True); (self.d / "res").mkdir(exist_ok=True)
        self.table, self.robot, self.name, self.scene_note = table, robot, name, scene_note
        self.tables = [table]               # lab layout: every table with a destination counter
        self.dest_table = None              # table chosen by the accepted carry
        self.route_fallback = "off"         # F10: "off" (team mode, params.route required) | "baseline" (executor A*)
        self.pose_fn = None                 # sim: () -> [x, y, yaw_deg] coffee_lab pelvis pose [x, y, z, yaw_deg]
        self.approach_fn = None             # sim (lab layout): (target, loaded) -> ([x, y], yaw_deg) approach pose
        self.layout = "local"
        self._fb = []                       # fallbacks used by the active command: [{id, where, why}]
        self.active: Optional[dict] = None
        self.done_seqs = {p.stem for p in (self.d / "res").glob("*.json")}
        self.state = "idle_before_pick"          # idle_before_pick | holding | at_table | delivered | failed
        self.last_poll = 0.0; self.last_ready = 0.0
        self.lab: Optional[LabFrame] = None
        self.sim_t = 0.0
        self.log = open(self.d / "executor_log.jsonl", "a")
        self._log({"ev": "start", "table": table, "scene": scene_note})

    # ---------- io ----------
    def _log(self, rec):
        rec = {"t_wall": round(time.time(), 3), "sim_t": round(self.sim_t, 3), **rec}
        self.log.write(json.dumps(rec) + "\n"); self.log.flush()

    def _atomic(self, path: Path, obj):
        tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(obj, indent=1)); tmp.replace(path)

    def stopped(self) -> bool:
        return (self.d / "STOP").exists()

    def ready(self):
        self._atomic(self.d / "ready.json", {"executor": self.name, "robot": self.robot, "skills": list(SKILLS),
                                              "t_wall": time.time(), "sim_t": round(self.sim_t, 3), "state": self.state,
                                              "table": self.table, "tables": self.tables, "busy": self.active is not None, "scene": self.scene_note,
                                              "robot_pose_lab": self._pose(), "robot_pose_source": POSE_SOURCE, "frame": "coffee_lab",
                                              "approach_poses": self._approaches(), "contract": self.contract()})

    def _pose(self):
        try:
            return self.pose_fn() if self.pose_fn else None
        except Exception:  # noqa: BLE001  physics not stepped yet
            return None

    def _approaches(self):
        if self.approach_fn is None:
            return None
        out = {}
        for t_ in ("tray",) + tuple(self.tables):
            try:
                xy, yd = self.approach_fn(t_, False)
                out[t_] = {"xy": xy, "yaw_deg": yd}
            except Exception:  # noqa: BLE001
                pass
        return out

    def contract(self):
        return {"targets": list(PICK_TARGETS) + list(self.tables), "route": "params.route = [[x, y], ...] coffee_lab frame, finite, 1..500 points, ends within route_end_tol_m of the target approach pose; executor prepends its current position and never generates or extends routes in team mode",
                "approach_pose": "Caller approach [x,y,yaw_deg] must agree with the authored pickup/table robot_pose; arrival accepts equal or stricter limits.",
                "route_end_tol_m": ROUTE_END_TOL_M, "arrive_tol_m": ARRIVE_TOL_M, "arrive_tol_yaw_deg": ARRIVE_TOL_YAW_DEG,
                "pick_pose_tol_m": PICK_POSE_TOL_M, "pick_pose_tol_yaw_deg": PICK_POSE_TOL_YAW_DEG,
                "navigate_to": "idle (no tray): walk params.route, local align (<= route_end_tol_m) to the approach pose, success only if the measured pose is within arrive tolerances; navigate_to while holding is refused; carry is the only loaded walk and place follows directly"}

    def _route_end_check(self, route, tgt, loaded):
        if self.approach_fn is None or not route:
            return "lab approach or route unavailable"
        try:
            xy, yd = self.approach_fn(tgt, loaded)
        except Exception as ex:  # noqa: BLE001
            return f"approach pose for {tgt!r} unavailable: {ex}"
        d = math.hypot(float(route[-1][0]) - xy[0], float(route[-1][1]) - xy[1])
        if d > ROUTE_END_TOL_M:
            return (f"params.route ends at {list(route[-1])}, {d:.2f} m from the {tgt} approach pose {xy} (yaw {yd} deg); "
                    f"it must end within {ROUTE_END_TOL_M} m. Robot not moved")
        return None

    def _check_approach(self, c, pr, tgt, route):
        """Use a pack-authored target, and never accept a command that widens the arrival gate."""
        if self.approach_fn is None:
            return "lab approach unavailable"
        try:
            xy, yd = self.approach_fn(tgt, False)
        except (KeyError, ValueError, TypeError):
            return f"no authored approach for {tgt!r}"
        ap = pr.get("approach")
        if ap is not None:
            if not isinstance(ap, list) or len(ap) != 3 or route_bad([ap[:2]]) or not _valid_number(ap[2], 360):
                return "params.approach must be finite [x, y, yaw_deg]"
            if math.hypot(ap[0] - xy[0], ap[1] - xy[1]) > 0.01 or abs((ap[2] - yd + 180) % 360 - 180) > 1:
                return f"params.approach does not match the authored approach for {tgt!r}: {xy + [yd]}"
        elif c.get("skill") == "navigate_to":
            return "navigate_to needs params.approach [x,y,yaw_deg] for this scene"
        lim = pr.get("arrival", {"pos_tol_m": ARRIVE_TOL_M, "yaw_tol_deg": ARRIVE_TOL_YAW_DEG})
        if not isinstance(lim, dict) or any(not _valid_number(lim.get(k), mx) or lim[k] <= 0 for k, mx in (("pos_tol_m", ARRIVE_TOL_M), ("yaw_tol_deg", ARRIVE_TOL_YAW_DEG))):
            return f"params.arrival needs positive limits no greater than {ARRIVE_TOL_M} m / {ARRIVE_TOL_YAW_DEG} deg"
        if ap is not None:
            current = self._pose()
            if current is None:
                return "measured pelvis pose unavailable; cannot check route start"
            if math.hypot(route[0][0] - current[0], route[0][1] - current[1]) > 0.5:
                return "params.route starts more than 0.5 m from the measured pelvis; recompute from ready.json"
        bad = self._route_end_check(route, tgt, False)
        if not bad:
            c["_arrival"] = {"xy": xy, "yaw_deg": yd, **{k: float(lim[k]) for k in ("pos_tol_m", "yaw_tol_deg")}}
        return bad

    def _pick_pose_check(self):
        if self.approach_fn is None or self.pose_fn is None:
            return None
        p = self._pose(); xy, yd = self.approach_fn("tray", False)
        if p is None:
            return "pick refused: measured pelvis pose unavailable"
        d = math.hypot(p[0] - xy[0], p[1] - xy[1]); dy = abs((p[3] - yd + 180.0) % 360.0 - 180.0)
        if d > PICK_POSE_TOL_M or dy > PICK_POSE_TOL_YAW_DEG:
            return (f"pick needs the robot at the tray approach pose {xy} yaw {yd} (tol {PICK_POSE_TOL_M} m, {PICK_POSE_TOL_YAW_DEG} deg); "
                    f"measured {p} is {d:.2f} m / {dy:.1f} deg away: navigate_to(tray) first")
        return None

    def _nav_accept(self, c, pr, tgt):
        """navigate_to admission. Returns (bad, cmd); cmd None = already finished here (no-op success)."""
        if self.layout != "lab":
            return "navigate_to needs the lab layout (--executor-layout lab); the local executor scene has no coffee_lab route", c
        if tgt is None:
            return f"navigate_to needs params.target (one of {list(PICK_TARGETS) + list(self.tables)})", c
        if tgt not in PICK_TARGETS and tgt not in self.tables:
            return f"navigate_to target {tgt!r} unknown in this executor scene (targets {list(PICK_TARGETS) + list(self.tables)})", c
        if self.state != "idle_before_pick":
            return f"navigate_to {tgt!r} refused in state {self.state}; only carry may move a loaded robot", c
        route = pr.get("route")
        if not route:
            return ("navigate_to needs params.route ([x, y] coffee_lab waypoints from the G1 Navigation agent); "
                    "the executor never plans routes for navigate_to"), c
        rb = route_bad(route)
        if rb:
            return rb, c
        return self._check_approach(c, pr, tgt, route), c

    def poll(self, sim_t: float):
        """Cheap: called every loop iteration; touches the disk at most every 0.25 s wall."""
        self.sim_t = sim_t
        now = time.time()
        if now - self.last_poll < 0.25:
            return
        self.last_poll = now
        if self.active is None:
            for p in sorted((self.d / "cmd").glob("*.json")):
                if p.stem in self.done_seqs:
                    continue
                try:
                    c = json.loads(p.read_text())
                except Exception:          # noqa: BLE001  partially written: next poll
                    break
                self._accept(c)
                break
            if self.active is None and now - self.last_ready >= 2.0:
                self.ready(); self.last_ready = now

    def _accept(self, c):
        seq = str(c.get("seq")); skill = c.get("skill"); raw_params = c.get("params", {})
        pr = raw_params if isinstance(raw_params, dict) else {}
        c["_t0"], c["_w0"] = self.sim_t, time.time()
        self._log({"ev": "cmd", "cmd": c})
        obj = pr.get("object", "tray"); tgt = pr.get("target") if skill in ("navigate_to", "place") else pr.get("dest")
        bad = None
        if c.get("robot") not in (None, self.robot):
            bad = f"command for robot {c.get('robot')!r}, this executor drives {self.robot!r}"
        elif not isinstance(raw_params, dict):
            bad = "params must be a JSON object"
        elif skill not in SKILLS:
            bad = f"skill {skill!r} not supported by the G1 live executor (supports {list(SKILLS)})"
        elif obj != "tray":
            bad = f"object {obj!r}: the G1 executor scene only has the tray"
        elif skill in ("carry", "place") and tgt not in self.tables:
            bad = f"{skill} target {tgt!r}: not a delivery point in this executor scene (has {self.tables})"
        elif skill == "place" and self.dest_table is not None and tgt != self.dest_table:
            bad = f"place target {tgt!r}: the robot carried the tray to {self.dest_table}"
        elif skill == "carry" and self.layout == "lab" and pr.get("route") is None and self.route_fallback != "baseline":
            bad = ("carry needs params.route (lab-frame [x, y] waypoints from the G1 Navigation agent; F10). The executor's own "
                   "route planner is a labelled baseline only (--route-fallback baseline)")
        elif skill == "carry" and pr.get("route") is not None and route_bad(pr.get("route")):
            bad = route_bad(pr.get("route"))
        elif skill == "pick" and self.state != "idle_before_pick":
            bad = f"pick refused in state {self.state} (one delivery per executor run)"
        elif skill == "carry" and self.state != "holding":
            bad = f"carry refused in state {self.state}: tray not held"
        elif skill == "place" and self.state != "at_table":
            bad = f"place refused in state {self.state}: not at {self.table} holding the tray"
        if bad is None and skill == "navigate_to":
            bad, _ = self._nav_accept(c, pr, tgt)
        if bad is None and skill == "carry" and self.layout == "lab" and pr.get("route") is not None:
            bad = self._check_approach(c, pr, tgt, pr["route"])
        if bad is None and skill == "pick" and self.layout == "lab":
            bad = self._pick_pose_check()
        if bad:
            self.active = c
            self.finish(False, bad, [], {}, [])
            return
        if skill == "carry":
            self.dest_table = tgt
        self.active = c

    def note_fallback(self, fid: str, where: str, why: str):
        """Record a fallback used by the active command; it is listed in the result (never silent)."""
        if not any(f["id"] == fid and f["where"] == where for f in self._fb):
            self._fb.append({"id": fid, "where": where, "why": why})
            self._log({"ev": "fallback", "id": fid, "where": where, "why": why})

    def allow(self, skill: str) -> bool:
        return self.active is not None and self.active.get("skill") == skill

    def finish(self, ok: bool, reason, facts, measured, evidence):
        c = self.active
        if c is None:
            return
        seq = str(c.get("seq"))
        measured = dict(measured)
        if "robot_pose_lab" not in measured:
            measured["robot_pose_lab"] = self._pose(); measured["robot_pose_source"] = POSE_SOURCE
        res = {"seq": seq, "skill": c.get("requested_skill") or c.get("skill"), "executed_as": c.get("skill"),
               "success": bool(ok), "failure_reason": None if ok else str(reason), "facts": facts,
               "measured": {**measured, "scene_note": self.scene_note}, "evidence": evidence,
               "fallbacks": list(self._fb), "mode": {"layout": self.layout, "route_fallback": self.route_fallback},
               "sim_t0": round(c["_t0"], 3), "sim_t1": round(self.sim_t, 3), "wall_s": round(time.time() - c["_w0"], 2)}
        self._atomic(self.d / "res" / f"{seq}.json", res)
        self.done_seqs.add(seq)
        self._fb = []
        self._log({"ev": "res", "res": res})
        print("EXE_RES " + json.dumps(res), flush=True)
        self.active = None
        self.ready(); self.last_ready = time.time()

    def fail_state(self, reason: str):
        """The robot can no longer act (fell, grasp refused, scene invalid, release blocked)."""
        if self.state != "failed":
            self._log({"ev": "failed", "reason": reason})
        self.state = "failed"
        if self.active is not None:
            self.finish(False, reason, [], {}, [])

    def close(self):
        self._log({"ev": "stop"}); self.log.close()


def support_check(hand_N: dict, net_N, tray_mass: float, tol: float = 0.35) -> dict:
    """Physics measurement from tray contacts: hand contact forces and the non-hand support force (net minus hands).
    At rest on a support with the hands off: hands ~0 and non-hand support z ~ tray weight (cups press down on the tray,
    the support carries tray + cups, so net = + tray weight)."""
    hl = np.asarray(hand_N.get("left", np.zeros(3)), float); hr = np.asarray(hand_N.get("right", np.zeros(3)), float)
    net = np.asarray(net_N, float)
    sup = net - hl - hr
    w = tray_mass * G
    return {"hand_left_N": round(float(np.linalg.norm(hl)), 2), "hand_right_N": round(float(np.linalg.norm(hr)), 2),
            "net_z_N": round(float(net[2]), 2), "support_z_N": round(float(sup[2]), 2), "tray_weight_N": round(w, 2),
            "hands_off": bool(np.linalg.norm(hl) < 1.0 and np.linalg.norm(hr) < 1.0),
            "supported": bool(abs(float(sup[2]) - w) <= tol * w)}
