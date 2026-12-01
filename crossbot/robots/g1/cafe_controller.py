"""Non-blocking G1 tray controller for the shared café host (crossbot/agents/team/LIVE_CAFE.md, agents/team-core).

Contract (one command at a time, stepped by the host's physics loop, never blocks):
    setup(stage, world, lab_frame) / start(cmd) -> None | result / step(sim_t, dt) -> None | result / cameras() / stop()
Result = the live executor res protocol (seq, skill, success, failure_reason, facts with a measured source, measured incl.
robot_pose_lab and truth_* for scoring only, evidence, sim_t0/sim_t1) plus fallbacks [{id, where, why}].

What lives here: command admission, café table scope from envs/coffee_lab/layout.yaml, caller-routed walking (F10: the route
comes from G1 Navigation; the executor never plans in team mode), arrival gates, tray-loss detection, stable-release gate and
more than one delivery per process. What does NOT live here: whole-body control. Every physical action goes through a G1Body
binding (GR00T lower policy, arm IK, Revo2 hands, contact sensing) that the café host provides. The standalone tray-counter
executor (tray_sim.py + tray_executor.py) is unchanged and stays the labelled baseline.
"""
from __future__ import annotations

import math
import os
from typing import Optional, Protocol

import numpy as np

from crossbot.robots.g1.tray_executor import route_bad, support_check

ROBOT = "g1"
SKILLS = ("navigate_to", "pick", "carry", "place", "look_around", "advance")
EGO_SKILLS = ("look_around", "advance")      # unloaded, ego-relative, frame-bound (crossbot/robots/g1/ego_motion.py)
PICK_TARGETS = ("tray", "xarm_station", "pick_counter", "tray_pickup")
ROUTE_END_TOL_M = 0.10                      # route must end within this of the authored approach pose
ROUTE_START_TOL_M = 0.50                    # route must start within this of the measured pelvis
ARRIVE_TOL_M, ARRIVE_TOL_YAW_DEG = 0.50, 15.0
PICK_POSE_TOL_M, PICK_POSE_TOL_YAW_DEG = 0.15, 10.0
V_MIN, STALL_S, STALL_M = 0.08, 20.0, 0.05
# Loaded motion is not certified (2026-11-28, coordinator review of the clearance gate, Dhruv 01:26 "start the fixes"): with the
# tray held, the head camera and the MID-360 cannot observe the volume that loaded walking, turning, placing or releasing would
# sweep (offline screen: cross-bot/state/.../fullCafeTrial/e2eDiag4/readiness/g1/clearanceFollowup). Until a loaded-motion gate
# certifies that volume, carry and place are refused at admission and a picked tray is held in place. A labelled limitation,
# reported in ready.json and every result; never a silent fallback.
LOADED_MOTION_CERTIFIED = False
LOADED_MOTION_LIMITATION = {"id": "G1-L1", "where": "carry, place (admission)",
                            "why": "loaded motion not certified: swept volume not observable with onboard sensors"}  # GR00T barely steps below ~0.08 m/s (f10_lab_1125 stall)
TRAY_LOST_N, TRAY_LOST_S = 0.5, 1.0         # both hands below this force for this long = tray lost
HELD_N = 1.0
MAX_TABLE_STANDOFF_M, MAX_FACING_ERR_DEG = 1.0, 25.0


class G1Body(Protocol):
    """Whole-body binding the café host must provide (not implemented in this module)."""

    pose_source: str        # e.g. "Isaac pelvis root state (odometry stand-in)"; labelled in every result
    pose_fallback: Optional[dict]   # {id, where, why} when the pose is a simulator read (G1-S3), else None

    def setup(self, stage, world, lab_frame) -> None: ...
    def pose_lab(self) -> Optional[list]: ...                       # [x, y, z, yaw_deg] coffee_lab frame
    def fallen(self) -> bool: ...
    def drive(self, vx: float, vy: float, wz: float, posture: str) -> None: ...   # posture "hold" | "carry"
    def hand_contacts_N(self) -> dict: ...                          # {"left": N, "right": N}
    def begin_pick(self, target: str) -> None: ...                  # approach + grasp + lift at the current pose
    def pick_step(self, sim_t: float) -> Optional[dict]: ...        # None while running; {ok, reason, measured, fallbacks}
    def begin_place(self, table: dict) -> None: ...                 # final approach + lower + release + retreat
    def place_step(self, sim_t: float) -> Optional[dict]: ...       # None while running; {ok, reason, measured{hand_N, net_N,
                                                                    #  tray_mass, release, tray_lab, tray_speed}, fallbacks}
    def cameras(self) -> list: ...
    def stop(self) -> None: ...


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def load_cafe_tables(layout: dict, scope=None) -> tuple[dict, dict, dict]:
    """Delivery tables from layout.yaml, plus the tray pickup pose. A table whose authored robot_pose cannot reach its
    tray_place (too far or not facing it) is reported as out of scope, never silently corrected."""
    def find(d, k):
        if isinstance(d, dict):
            if k in d:
                return d[k]
            for v in d.values():
                r = find(v, k)
                if r is not None:
                    return r
        if isinstance(d, list):
            for v in d:
                r = find(v, k)
                if r is not None:
                    return r
        return None
    pickup = [float(v) for v in find(layout, "tray_pickup_robot_pose")]
    ok, out = {}, {}
    for d in layout.get("deliveries") or []:
        tb = d["table"]
        if scope and tb not in scope:
            continue
        rx, ry, ryaw = (float(v) for v in d["robot_pose"]); tx, ty = (float(v) for v in d["tray_place"])
        dist = math.hypot(tx - rx, ty - ry)
        facing = abs(_wrap_deg(math.degrees(math.atan2(ty - ry, tx - rx)) - ryaw))
        rec = {"table": tb, "tray_place": [tx, ty], "approach": [rx, ry, ryaw], "standoff_m": round(dist, 3),
               "facing_err_deg": round(facing, 1)}
        if dist > MAX_TABLE_STANDOFF_M or facing > MAX_FACING_ERR_DEG:
            out[tb] = {**rec, "reason": f"layout robot_pose is {dist:.2f} m from tray_place and {facing:.0f} deg off facing it"}
        else:
            ok[tb] = rec
    missing = [t for t in (scope or []) if t not in ok and t not in out]
    for t in missing:
        out[t] = {"table": t, "reason": "not a delivery in layout.yaml"}
    return ok, out, {"xy": pickup[:2], "yaw_deg": pickup[2]}


class G1CafeController:
    robot = ROBOT
    skills = SKILLS

    def __init__(self, body: G1Body, layout: dict, tables=None, route_fallback: str = "off", tray_mass_kg: float = 2.18):
        self.body = body
        self.tables, self.tables_out, self.pickup = load_cafe_tables(layout, tables)
        try:      # safe areas (core.clearance, open floor from the occupancy map): walking-only targets for recovery / restart
            from crossbot.agents.team.core.clearance import safe_area_targets
            self.tables_out.update(safe_area_targets())
        except Exception:
            pass
        self.route_fallback = route_fallback     # "off" (team mode) | "baseline" (executor A*, reported as F10)
        self.tray_mass = tray_mass_kg
        self.state = "idle"                       # idle (no tray) -> holding -> at_table -> idle (next delivery) | failed
        self.dest = None
        self.deliveries = 0
        self.active = None
        self._fb = []
        self._job = None
        self.sim_t = 0.0
        self.speed_factor = 1.0                   # set_speed(f) from the robot's own agent; 0 = hold locally
        self.hold = None                          # latched after a successful pick while loaded motion is not certified

    def limitations(self) -> list:
        return [] if LOADED_MOTION_CERTIFIED else [dict(LOADED_MOTION_LIMITATION)]

    def set_speed(self, factor: float) -> None:
        self.speed_factor = max(0.0, min(1.0, float(factor)))

    # ---------------- contract ----------------
    def setup(self, stage, world, lab_frame) -> None:
        self.body.setup(stage, world, lab_frame)

    def cameras(self) -> list:
        return list(self.body.cameras())

    def entities(self) -> dict:
        """{pack id: prim path} of every physical object this controller acts on (host identity check)."""
        f = getattr(self.body, "entities", None)
        return dict(f() or {}) if f else {}

    def stop(self) -> None:
        if self.active is not None:
            self._finish(False, "controller stopped by the host", [], {})
        self.body.stop()

    def ready(self) -> dict:
        """What the core live bridge reads (core-bridge-g1): skills, accepted params, state, pose."""
        tabs = sorted(self.tables)
        return {"executor": ROBOT, "robot": ROBOT, "skills": list(SKILLS), "state": self.state, "busy": self.active is not None,
                "accepts": {"navigate_to": {"target": list(PICK_TARGETS) + tabs + sorted(k for k, v in self.tables_out.items() if "approach" in v)},
                            "pick": {"object": ["tray"]},
                            "carry": {"object": ["tray"], "dest": tabs}, "place": {"object": ["tray"], "target": tabs},
                            "look_around": {}, "advance": {}},     # no enumerated constraints: frame ids move (E4b); see frames
                "frames": self._frames_info(),
                "ranges": {"look_around": {"angle_deg": {"abs_min": 1.0, "abs_max": 90.0, "units": "deg", "sign": "counter-clockwise positive"},
                                           "frame_age_s": {"max": self._max_age()}},
                           "advance": {"bearing_deg": {"min": -180.0, "max": 180.0, "units": "deg"}, "distance_m": {"min": 0.05, "max": 1.0, "units": "m"},
                                       "frame_age_s": {"max": self._max_age()}}},
                "params_note": {"frame_id": "live frame the step is checked on: any held, published frame no older than frame_age_s.max at admission (all gates run on it)",
                                "cited_frame_id": "frame the decision was made on: logged with whether it is still held, never gated on"},
                "pose_estimate": self._pose_estimate(), "held_frames": self._held_info(),
                "tables_out_of_scope": self.tables_out, "deliveries": self.deliveries,
                "robot_pose_lab": self._pose(), "robot_pose_source": self.body.pose_source, "frame": "coffee_lab",
                "approach_poses": {"tray": self.pickup, **{t: {"xy": r["approach"][:2], "yaw_deg": r["approach"][2]}
                                                           for t, r in self.tables.items()}},
                "loaded_motion": {"certified": LOADED_MOTION_CERTIFIED, "refuses": [] if LOADED_MOTION_CERTIFIED else ["carry", "place"],
                                  "reason": None if LOADED_MOTION_CERTIFIED else LOADED_MOTION_LIMITATION["why"]},
                "limitations": self.limitations(), "hold": self.hold,
                "sensors_added": self.sensors_added(), "top_view": self.top_view_latest}

    _host_pub = None                              # TopViewPublisher when driven by the cafe host (host_tick)

    def host_tick(self, sim_t: float, dt: float, exec_dir) -> None:
        """Called by the cafe host's executor slot on EVERY host tick (cafe_host_core, optional hook): publishes the ADDED top
        camera into exec_dir exactly as DirBridge does (shared TopViewPublisher). Never raises; never blocks (SAM 3 stays
        asynchronous). No-op without the top camera."""
        try:
            if not self.sensors_added():
                return
            from pathlib import Path as _Path
            if self._host_pub is None or self._host_pub.d != _Path(exec_dir):
                self._host_pub = TopViewPublisher(self, exec_dir)
            self.sim_t = sim_t
            self._host_pub.tick(sim_t, dt)
        except Exception as ex:  # noqa: BLE001  e.g. the publisher could not be built: publish 'unavailable', keep control running
            try:
                from pathlib import Path as _Path
                import json as _json, time as _time
                obs = {"status": "unavailable", "why": [f"host_tick error {type(ex).__name__}: {ex}"], "sensor": "g1_top_cam", "added_sensor": True,
                       "t_wall": _time.time(), "sectors": None, "people": {"status": "unavailable"}, "tables": {"status": "unavailable"}}
                self.top_view_latest = obs
                p = _Path(exec_dir) / "top_view.json"; tmp = p.with_suffix(".tmp")
                tmp.write_text(_json.dumps(obs, default=str), encoding="utf-8"); tmp.replace(p)
            except Exception:  # noqa: BLE001
                pass

    # ---------------- ADDED top camera: observation only (crossbot/robots/g1/top_camera.py) ----------------
    top_view_latest = None                        # set by the bridge after it writes the frame files
    frame_store = None                            # top_camera.FrameStore set by the bridge: held frames (ring >= 180 s + pinned)

    @staticmethod
    def _max_age() -> float:
        from crossbot.robots.g1.top_camera import OBS_MAX_AGE_S
        return OBS_MAX_AGE_S

    def _frame(self, frame_id=None):
        """Latest frame, or a held frame by id: the body's in-memory ring first, then the bridge's frame store."""
        fr = self.body.top_view_frame(frame_id) if callable(getattr(self.body, "top_view_frame", None)) else None
        if fr is None and frame_id is not None and self.frame_store is not None:
            fr = self.frame_store.get(frame_id)
        return fr

    def _history_frames(self, fr, window_sim_s: float, max_frames: int = 60) -> list:
        """The executor's OWN held frames (body ring + frame store) up to window_sim_s sim older than `fr`, newest first; read-only.
        Frame store metadata is read first so only frames inside the window are loaded."""
        import json as _json
        try:
            t0 = float(fr["t_sim"])
        except Exception:  # noqa: BLE001
            return []
        seen_ids, out = {fr.get("frame_id")}, []
        ids_fn = getattr(self.body, "top_view_frame_ids", None)
        ring = [self.body.top_view_frame(i) for i in ids_fn()] if callable(ids_fn) else []
        for f in reversed([f for f in ring if f is not None]):
            if f.get("frame_id") not in seen_ids:
                seen_ids.add(f.get("frame_id")); out.append(f)
        st = self.frame_store
        if st is not None:
            for fid in reversed(list(st.order)):
                if fid in seen_ids or len(out) >= max_frames:
                    continue
                try:
                    ts = float(_json.loads((st.d / f"{fid}_meta.json").read_text(encoding="utf-8")).get("t_sim"))
                except Exception:  # noqa: BLE001
                    continue
                if 0.0 < t0 - ts <= window_sim_s:
                    g = st.get(fid)
                    if g is not None:
                        seen_ids.add(fid); out.append(g)
        return out[:max_frames]

    def _frames_info(self) -> dict:
        """Informational only (composeFixesV5 E4b): recent published and pinned frame ids. Not a constraint: admission is the
        authority (frame held and published, no older than ranges.*.frame_age_s.max when the command is admitted)."""
        if self.frame_store is None:
            return {"recent_published": [], "pinned": [], "informational": True, "why": "no frame store (top camera off or no bridge)"}
        return {"recent_published": self.frame_store.recent(10), "pinned": sorted(self.frame_store.pins), "informational": True,
                "authority": "executor admission: held + published + age <= 0.5 s at admission (unchanged)"}

    def _held_info(self):
        return None if self.frame_store is None else self.frame_store.info()

    def _pose_estimate(self) -> dict:
        f = getattr(self.body, "pose_estimate", None)
        pe = f() if callable(f) else None
        if pe is None:
            s = self.body.pose_sigma() if callable(getattr(self.body, "pose_sigma", None)) else None
            if s is None:
                return {"sigma_xy_m": None, "sigma_yaw_deg": None, "source": self.body.pose_source, "t": self.sim_t,
                        "why": "no own-pose uncertainty on this body (simulator-pose mode)"}
            pe = {"sigma_xy_m": s["xy_m"], "sigma_yaw_deg": s["yaw_deg"], "source": self.body.pose_source, "t": self.sim_t}
        return pe

    def _pin(self, fid, why):
        if self.frame_store is None or not isinstance(fid, str) or not fid:
            return None
        if not self.frame_store.published(fid) and self._frame(fid) is None:
            return False                                  # unknown id: nothing to hold
        return self.frame_store.pin(fid, why)

    def sensors_added(self) -> list:
        f = getattr(self.body, "top_view_frame", None)
        if not callable(f) or not getattr(self.body, "top_cam_on", False):
            return []
        from crossbot.robots.g1.top_camera import TOP_CAM
        return [{"name": TOP_CAM["name"], "label": TOP_CAM["label"], "observation": "top_view.json"}]

    def observation(self, now_wall=None, frame_id=None, sim_now=None):
        """Top-camera observation of the latest (or the given held) frame with that frame's perception result; no decision,
        no ranking. None when the camera is not enabled. 'missing' / 'stale' / 'invalid' carry no free-space claims."""
        if not self.sensors_added():
            return None
        from crossbot.robots.g1.top_camera import build_observation
        fr = self._frame(frame_id)
        if frame_id is not None and fr is None:
            return {"status": "missing", "why": f"frame {frame_id} is not held by the executor", "frame_id": frame_id, "sensor": "g1_top_cam", "added_sensor": True}
        perc = self.body.top_perception(fr["frame_id"]) if fr is not None and callable(getattr(self.body, "top_perception", None)) else None
        return build_observation(fr, now_wall, perception=perc, sim_now=sim_now)

    def coverage(self, step: dict, frame_id=None, now_wall=None) -> dict:
        """Read-only coverage of ONE requested step on a held frame (crossbot/robots/g1/top_perception.evaluate_step), with the
        footprint of the robot's current state (tray held -> loaded footprint). Evidence for the safety veto, not a ranking."""
        import time as _time
        from crossbot.robots.g1.top_perception import _evaluate, coverage_history, HISTORY_WINDOW_SIM_S
        from crossbot.robots.g1 import carry_clearance as CC
        if not self.sensors_added():
            return {"step": step, "status": "unknown", "why": "top camera not enabled on this executor"}
        now = _time.time() if now_wall is None else float(now_wall)
        fr = self._frame(frame_id)
        if fr is None:
            return {"step": step, "status": "unknown", "frame_id": frame_id, "frame_age_s": None, "held": False,
                    "why": f"frame {frame_id} is not held by the executor" if frame_id else "no top-camera frame captured yet"}
        self._pin(fr["frame_id"], "coverage_req")
        # E1/E3: coverage of ANY held frame, evaluated on that frame's own content (its age does not blank the evidence);
        # the age is reported as frame_age_s and the unchanged 0.5 s bound is applied at admission, not here
        from crossbot.robots.g1.top_camera import build_observation
        perc = self.body.top_perception(fr["frame_id"]) if callable(getattr(self.body, "top_perception", None)) else None
        obs = build_observation(fr, float(fr.get("t_wall") or now), perception=perc)
        loaded = self.state in ("holding", "at_table")
        foot = CC.footprint() if loaded else CC.footprint(tray_x=0.0, tray_depth=0.0, tray_len=0.0, hand_out=0.0)
        res, S, seen = _evaluate(step, obs, fr, foot)
        if (step or {}).get("kind") == "turn":         # simClockTurnDiag: diagnostic-only history for unloaded in-place turns
            if loaded:
                res["history"] = {"diagnostic_only": True, "status": "not_applicable", "why": "loaded: history diagnostic is for unloaded in-place turns only"}
            elif S is None:
                res["history"] = {"diagnostic_only": True, "status": "unknown", "why": "current-frame coverage unknown"}
            else:
                res["history"] = coverage_history(S, seen, fr, self._history_frames(fr, HISTORY_WINDOW_SIM_S))
        age = now - float(fr.get("t_wall") or now)
        res.update({"frame_age_s": round(age, 3), "admissible_age_now": age <= self._max_age(), "max_age_s": self._max_age(), "held": True,
                    "published": self.frame_store.published(fr["frame_id"]) if self.frame_store is not None else None,
                    "age_note": "coverage computed on the frame's own content; the 0.5 s age bound is enforced at command admission"})
        res.update({"footprint": "loaded (tray held)" if loaded else "unloaded", "controller_state": self.state,
                    "loaded_motion_certified": LOADED_MOTION_CERTIFIED})
        return res

    def start(self, cmd: dict) -> Optional[dict]:
        if self.active is not None:
            return self._res(cmd, False, f"busy with seq {self.active.get('seq')}", [], {})
        pr = cmd.get("params") if isinstance(cmd.get("params"), dict) else None
        self.active, self._fb = cmd, []
        bad = self._admit(cmd, pr)
        if bad:
            adm = (self.active or {}).get("_ego")
            return self._finish(False, bad, [], {"ego": {"admission": adm.get("checks")}} if adm else {})
        sk = cmd["skill"]
        if sk == "navigate_to":
            tgt = pr["target"]
            ap = self._approach(tgt)
            self._start_route(pr["route"], ap, loaded=False)
        elif sk == "pick":
            self.body.begin_pick("tray"); self._job = {"kind": "pick", "t0": self.sim_t}
        elif sk == "carry":
            ap = self._approach(pr["dest"]); route = pr.get("route")
            if not route:     # baseline only (admission refuses this in team mode)
                from crossbot.robots.g1.carry_route import plan
                p = self._pose()
                route = plan(np.array(p[:2]), np.array(ap["xy"])).tolist()
                self._fallback("F10", "carry: route", "params.route absent; executor planned its own route (--route-fallback baseline)")
            self.dest = pr["dest"]
            self._start_route(route, ap, loaded=True)
        elif sk == "place":
            self.body.begin_place(self.tables[pr["target"]]); self._job = {"kind": "place", "t0": self.sim_t}
        elif sk in EGO_SKILLS:
            self._start_ego(sk, pr)
        return None

    def step(self, sim_t: float, dt: float) -> Optional[dict]:
        self.sim_t = sim_t
        j = self._job
        if self.active is None or j is None:
            return None
        if self.body.fallen():
            self.state = "failed"
            return self._finish(False, f"robot fell during {self.active['skill']}", [], {})
        if j["kind"] == "route":
            return self._route_step(j, sim_t, dt)
        if j["kind"] == "pick":
            out = self.body.pick_step(sim_t)
            return None if out is None else self._pick_done(out)
        if j["kind"] == "place":
            out = self.body.place_step(sim_t)
            return None if out is None else self._place_done(out)
        if j["kind"] == "ego":
            return self._ego_step(j, sim_t, dt)
        return None

    # ---------------- admission ----------------
    def _admit(self, cmd, pr) -> Optional[str]:
        sk = cmd.get("skill")
        if cmd.get("robot") not in (None, ROBOT):
            return f"command for robot {cmd.get('robot')!r}; this controller drives {ROBOT!r}"
        if pr is None:
            return "params must be a JSON object"
        if sk not in SKILLS:
            return f"skill {sk!r} not supported by the G1 café controller (supports {list(SKILLS)})"
        if self.state == "failed":
            return "controller state failed: no further commands accepted"
        if sk in ("pick", "carry", "place") and pr.get("object", "tray") != "tray":
            return f"object {pr.get('object')!r}: the G1 café controller handles the tray only"
        p = self._pose()
        if p is None:
            return "measured pelvis pose unavailable"
        if sk == "navigate_to":
            tgt = pr.get("target")
            if self.state != "idle":
                return f"navigate_to refused in state {self.state}; only carry moves a loaded robot"
            if tgt not in PICK_TARGETS and tgt not in self.tables and not (tgt in self.tables_out and "approach" in self.tables_out[tgt]):
                return self._table_reason(tgt, "navigate_to target")
            return self._route_checks(pr, tgt, p, required=True)
        if sk == "pick":
            if self.state != "idle":
                return f"pick refused in state {self.state}"
            d = math.hypot(p[0] - self.pickup["xy"][0], p[1] - self.pickup["xy"][1]); dy = abs(_wrap_deg(p[3] - self.pickup["yaw_deg"]))
            if d > PICK_POSE_TOL_M or dy > PICK_POSE_TOL_YAW_DEG:
                return f"pick needs the robot at the tray approach pose {self.pickup} (measured {p}, {d:.2f} m / {dy:.1f} deg): navigate_to(tray) first"
            return None
        if sk in EGO_SKILLS:
            if self.state in ("holding", "at_table") and not LOADED_MOTION_CERTIFIED:
                return f"{sk} refused: {LOADED_MOTION_LIMITATION['why']} (G1-L1); the tray stays held where it was picked"
            if self.state != "idle":
                return f"{sk} refused in state {self.state}"
            return self._ego_admit(sk, pr)
        if sk in ("carry", "place") and not LOADED_MOTION_CERTIFIED:
            return f"{sk} refused: {LOADED_MOTION_LIMITATION['why']} (G1-L1); the tray stays held where it was picked"
        if sk == "carry":
            dest = pr.get("dest")
            if self.state != "holding":
                return f"carry refused in state {self.state}: tray not held"
            if dest not in self.tables:
                return self._table_reason(dest, "carry dest")
            if pr.get("route") is None and self.route_fallback != "baseline":
                return "carry needs params.route from the G1 Navigation agent (F10); executor route planning is a labelled baseline only"
            return self._route_checks(pr, dest, p, required=False)
        if sk == "place":
            tgt = pr.get("target")
            if self.state != "at_table" or tgt != self.dest:
                return f"place {tgt!r} refused in state {self.state} (carried to {self.dest})"
        return None

    def _table_reason(self, t, what):
        if t in self.tables_out:
            return f"{what} {t!r} out of scope: {self.tables_out[t].get('reason')}"
        return f"{what} {t!r} unknown (targets {list(PICK_TARGETS) + sorted(self.tables)})"

    def _approach(self, tgt) -> dict:
        if tgt in PICK_TARGETS:
            return {"xy": list(self.pickup["xy"]), "yaw_deg": self.pickup["yaw_deg"]}
        a = (self.tables.get(tgt) or self.tables_out[tgt])["approach"]   # out-of-placement-scope tables: walking only
        return {"xy": a[:2], "yaw_deg": a[2]}

    def _route_checks(self, pr, tgt, p, required) -> Optional[str]:
        route = pr.get("route")
        if route is None and not required:
            return None
        rb = route_bad(route)
        if rb:
            return rb
        ap = self._approach(tgt)
        given = pr.get("approach")
        if given is not None:
            if not (isinstance(given, list) and len(given) == 3 and not route_bad([given[:2]])):
                return "params.approach must be [x, y, yaw_deg]"
            if math.hypot(given[0] - ap["xy"][0], given[1] - ap["xy"][1]) > 0.01 or abs(_wrap_deg(given[2] - ap["yaw_deg"])) > 1.0:
                return f"params.approach {given} does not match the authored approach for {tgt!r}: {ap}"
        lim = pr.get("arrival") or {}
        tol_m = float(lim.get("pos_tol_m", ARRIVE_TOL_M)); tol_y = float(lim.get("yaw_tol_deg", ARRIVE_TOL_YAW_DEG))
        if not (0 < tol_m <= ARRIVE_TOL_M and 0 < tol_y <= ARRIVE_TOL_YAW_DEG):
            return f"params.arrival must be positive and no wider than {ARRIVE_TOL_M} m / {ARRIVE_TOL_YAW_DEG} deg"
        if math.hypot(route[0][0] - p[0], route[0][1] - p[1]) > ROUTE_START_TOL_M:
            return f"params.route starts {math.hypot(route[0][0] - p[0], route[0][1] - p[1]):.2f} m from the measured pelvis {p[:2]}; recompute from ready.robot_pose_lab"
        e = math.hypot(route[-1][0] - ap["xy"][0], route[-1][1] - ap["xy"][1])
        if e > ROUTE_END_TOL_M:
            return f"params.route ends {e:.2f} m from the {tgt} approach {ap['xy']} (tolerance {ROUTE_END_TOL_M} m). Robot not moved"
        self.active["_arrival"] = {**ap, "pos_tol_m": tol_m, "yaw_tol_deg": tol_y}
        return None

    # ---------------- unloaded look_around / advance (frame-bound, veto-only gates) ----------------
    def _pose_now(self) -> Optional[dict]:
        p = self.body.pose_lab(); s = self.body.pose_sigma() if callable(getattr(self.body, "pose_sigma", None)) else None
        if p is None or s is None:
            return None
        return {"x": p[0], "y": p[1], "yaw_deg": p[3], "sigma_xy_m": s["xy_m"], "sigma_yaw_deg": s["yaw_deg"]}

    def _fresh_sim_now(self, sim_t=None):
        """sim time for the executor's freshness checks when CROSSBOT_G1_FRESHNESS_CLOCK=sim, else None (wall clock, default)."""
        from crossbot.robots.g1.top_camera import freshness_clock
        if freshness_clock() != "sim":
            return None
        try:
            return float(self.sim_t if sim_t is None else sim_t)
        except (TypeError, ValueError):
            return float("nan")                      # unusable clock: every sim-clock check refuses (fail closed)

    def _cited_observation(self, frame_id, now_wall, sim_now=None):
        """The cited frame's observation, carrying the RGB/depth files the bridge published for it (None if unpublished)."""
        obs = self.observation(now_wall, frame_id, sim_now=sim_now)
        if obs is None:
            return None
        files = self.frame_store.files(obs.get("frame_id")) if self.frame_store is not None and obs.get("frame_id") else None
        if files:                                       # any held, published frame (E1), not only the newest
            obs["rgb"], obs["depth"] = dict(files["rgb"], t_sim=obs.get("t_sim"), t_wall=obs.get("t_wall")), files["depth"]
        else:
            for pub in (self.top_view_latest, getattr(self, "top_view_perceived", None)):
                if pub and pub.get("frame_id") == obs.get("frame_id") and pub.get("rgb"):
                    obs["rgb"], obs["depth"] = pub["rgb"], pub.get("depth")
        return obs

    def _ego_admit(self, sk, pr) -> Optional[str]:
        import time as _time
        from crossbot.robots.g1 import ego_motion as EM
        if not self.sensors_added():
            return f"{sk} refused: needs the top-camera observation (top_camera=True); none on this executor"
        now = _time.time()
        fid = pr.get("frame_id"); cfid = pr.get("cited_frame_id")
        self._pin(fid, f"command {self.active.get('seq')} frame_id"); self._pin(cfid, f"command {self.active.get('seq')} cited_frame_id")
        cfr = self._frame(cfid) if isinstance(cfid, str) else None
        cited = {"cited_frame_id": cfid, "held": cfr is not None, "logged_only": True,
                 "age_s": None if cfr is None else round(now - float(cfr.get("t_wall") or now), 3),
                 "same_as_frame_id": cfid == fid if cfid else None,
                 "note": None if cfid else "command carries no cited_frame_id (decision frame not logged)"}
        sim_now = self._fresh_sim_now()
        obs = self._cited_observation(fid, now, sim_now) if fid else None
        frame = self._frame(fid) if fid else None
        res = EM.admit(sk, pr, obs, frame, self._pose_now(), now, cited=cited, sim_now=sim_now)
        self.active["_ego"] = res
        return None if res["ok"] else res["why"]

    def _start_ego(self, sk, pr):
        from crossbot.robots.g1 import ego_motion as EM
        p = self._pose(); adm = self.active.get("_ego") or {}
        step = adm.get("step") or EM.step_of(sk, pr)
        turn = float(step.get("angle_deg", step.get("bearing_deg", 0.0)))
        dist = float(step.get("distance_m", 0.0))
        self._job = {"kind": "ego", "skill": sk, "phase": "turn" if abs(turn) >= 1.0 else ("walk" if dist > 0 else "still"),
                     "yaw0": p[3], "xy0": list(p[:2]), "start_xy": list(p[:2]), "yaw_goal": _wrap_deg(p[3] + turn), "turn_left_deg": turn,
                     "dist_goal_m": dist, "dist_left_m": dist, "t0": None, "t_phase": None, "prog": None, "last_frame": pr.get("frame_id"),
                     "admission": adm.get("checks"), "timeout_s": 10.0 + abs(turn) / math.degrees(EM.WZ_TURN) * 2.0 + dist / EM.V_ADVANCE * 2.0}

    def _ego_meas(self, j):
        p = self._pose()
        return {"ego": {"skill": j["skill"], "phase": j["phase"], "turned_deg": round(_wrap_deg(p[3] - j["yaw0"]), 2),
                        "moved_m": round(math.hypot(p[0] - j["start_xy"][0], p[1] - j["start_xy"][1]), 3), "admission": j["admission"],
                        "stop": j.get("stop"), "stop_ages": j.get("stop_ages"), "frames_checked": j.get("frames_checked", 0),
                        "freshness_clock": j.get("clock", "wall")},
                "speed_factor": self.speed_factor}

    def _ego_step(self, j, sim_t, dt):
        import time as _time
        from crossbot.robots.g1 import ego_motion as EM
        if j["t0"] is None:
            j["t0"] = j["t_phase"] = sim_t; j["prog"] = (sim_t, list(self._pose()[:2])); j["last_ok_wall"] = _time.time()
            j["last_ok_sim"] = sim_t; j["clock"] = "sim" if self._fresh_sim_now(sim_t) is not None else "wall"
        if self.speed_factor <= 0.0:                # local hold: stand still, pause clocks
            self.body.drive(0.0, 0.0, 0.0, "hold"); j["t0"] += dt; j["t_phase"] += dt; return None
        if sim_t - j["t0"] > j["timeout_s"]:
            self.body.drive(0.0, 0.0, 0.0, "hold")
            return self._finish(False, f"{j['skill']} timeout after {j['timeout_s']:.0f} s in phase {j['phase']}", [], self._ego_meas(j))
        p = self._pose()
        j["turn_left_deg"] = _wrap_deg(j["yaw_goal"] - p[3])
        if j["phase"] == "walk":
            j["dist_left_m"] = max(0.0, j["dist_goal_m"] - math.hypot(p[0] - j["xy0"][0], p[1] - j["xy0"][1]))
        if j["phase"] in ("turn", "walk"):
            now = _time.time(); fr = self.body.top_view_frame()
            sim_now = self._fresh_sim_now(sim_t)
            if fr is not None and fr.get("frame_id") != j.get("obs_fid"):        # build the observation once per new frame
                j["obs"], j["obs_fid"] = self.observation(now, fr["frame_id"], sim_now=sim_now), fr.get("frame_id")
            obs = j.get("obs")
            sig = (self._pose_now() or {}).get("sigma_xy_m", 0.0)
            if fr is not None and fr.get("frame_id") != j.get("last_frame"):
                j["frames_checked"] = j.get("frames_checked", 0) + 1
            why = EM.watch(j, obs, fr, now, sig, sim_now=sim_now)
            if why:
                self.body.drive(0.0, 0.0, 0.0, "hold"); j["stop"] = why
                o_ = obs or {}                           # newest observation at the stop, both clocks (v14Release record)
                j["stop_ages"] = {"frame_id": o_.get("frame_id"), "status": o_.get("status"),
                                  "wall_age_s": None if o_.get("t_wall") is None else round(now - float(o_["t_wall"]), 3),
                                  "sim_age_s": None if o_.get("t_sim") is None else round(float(sim_t) - float(o_["t_sim"]), 3)}
                return self._finish(False, f"{j['skill']} {why}", [], self._ego_meas(j))
        f = self.speed_factor
        if j["phase"] == "turn":
            e = j["turn_left_deg"]
            if abs(e) <= 3.0:
                j["phase"], j["t_phase"] = ("walk" if j["dist_goal_m"] > 0 else "still"), sim_t
                j["xy0"] = list(p[:2]); j["prog"] = (sim_t, list(p[:2]))
                self.body.drive(0.0, 0.0, 0.0, "hold"); return None
            self.body.drive(0.0, 0.0, float(np.clip(math.radians(e) * 1.2, -EM.WZ_TURN, EM.WZ_TURN)) * f, "hold"); return None
        if j["phase"] == "walk":
            if j["dist_left_m"] <= 0.02:
                j["phase"], j["t_phase"] = "still", sim_t; self.body.drive(0.0, 0.0, 0.0, "hold"); return None
            yerr = math.radians(_wrap_deg(j["yaw_goal"] - p[3]))
            self.body.drive(max(V_MIN, min(EM.V_ADVANCE, j["dist_left_m"])) * f, 0.0, float(np.clip(1.2 * yerr, -0.2, 0.2)), "hold")
            t0, xy0 = j["prog"]
            if math.hypot(p[0] - xy0[0], p[1] - xy0[1]) >= STALL_M:
                j["prog"] = (sim_t, list(p[:2]))
            elif sim_t - t0 > STALL_S:
                self.body.drive(0.0, 0.0, 0.0, "hold")
                return self._finish(False, f"advance stalled: moved < {STALL_M} m in {STALL_S:.0f} s", [], self._ego_meas(j))
            return None
        self.body.drive(0.0, 0.0, 0.0, "hold")
        if sim_t - j["t_phase"] >= 1.0:
            m = self._ego_meas(j)
            return self._finish(True, None, [{"s": ROBOT, "p": "moved", "o": j["skill"], "source": "proprioception",
                                              "turned_deg": m["ego"]["turned_deg"], "moved_m": m["ego"]["moved_m"]}], m)
        return None

    # ---------------- walking ----------------
    def _start_route(self, route, ap, loaded):
        from crossbot.robots.g1.carry_route import PurePursuit
        p = self._pose()
        pts = [np.array(p[:2], float)]
        for w in route:
            q = np.array([float(w[0]), float(w[1])])
            if np.linalg.norm(q - pts[-1]) > 0.02:
                pts.append(q)
        P = np.array(pts); L = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))) if len(P) > 1 else 0.0
        self._job = {"kind": "route", "loaded": loaded, "stage": "route" if len(P) > 1 else "turn", "t0": self.sim_t,
                     "pp": PurePursuit(P, v_max=0.15, wz_max=0.4, v_min=V_MIN) if len(P) > 1 else None,
                     "route": np.round(P, 3).tolist(), "length_m": round(L, 2), "goal": ap,
                     "gate": self.active.get("_arrival") or {**ap, "pos_tol_m": ARRIVE_TOL_M, "yaw_tol_deg": ARRIVE_TOL_YAW_DEG},
                     "timeout_s": 60.0 + 3.0 * L / 0.15, "prog": (self.sim_t, list(p[:2])), "low_since": None, "tilt_note": None}

    def _route_step(self, j, sim_t, dt):
        p = self._pose(); yaw = math.radians(p[3]); posture = "carry" if j["loaded"] else "hold"
        if not j.get("clock_started"):               # the host steps a controller only while it is busy, so the sim time seen
            j["t0"], j["prog"], j["clock_started"] = sim_t, (sim_t, j["prog"][1]), True   # in start() can be stale: start clocks here
        f = self.speed_factor
        if f <= 0.0:                                 # local hold: stand still and pause the route clocks (timeout, stall)
            self.body.drive(0.0, 0.0, 0.0, posture)
            j["t0"] += dt; j["prog"] = (j["prog"][0] + dt, j["prog"][1]); j["held_s"] = round(j.get("held_s", 0.0) + dt, 3)
            if j.get("t_stage") is not None:
                j["t_stage"] += dt
            return None
        if j["loaded"]:
            h = self.body.hand_contacts_N()
            if all(float(h.get(s, 0.0)) < TRAY_LOST_N for s in ("left", "right")):
                j["low_since"] = j["low_since"] if j["low_since"] is not None else sim_t
                if sim_t - j["low_since"] > TRAY_LOST_S:
                    self.body.drive(0.0, 0.0, 0.0, posture); self.state = "failed"
                    return self._finish(False, f"tray lost during carry: both hand contacts < {TRAY_LOST_N} N since t={j['low_since']:.2f}", [], self._route_meas(j))
            else:
                j["low_since"] = None
        if sim_t - j["t0"] > j["timeout_s"]:
            return self._route_fail(j, f"route timeout after {j['timeout_s']:.0f} s in stage {j['stage']}")
        gx, gy = j["goal"]["xy"]; gyaw = math.radians(j["goal"]["yaw_deg"])
        if j["stage"] == "route":
            if not j["pp"].done:
                vx, wz = j["pp"].step(np.array(p[:2]), yaw)
                self.body.drive(vx * f, 0.0, float(np.clip(wz * f, -0.4, 0.4)), posture)
                t0, xy0 = j["prog"]
                if math.hypot(p[0] - xy0[0], p[1] - xy0[1]) >= STALL_M:
                    j["prog"] = (sim_t, list(p[:2]))
                elif sim_t - t0 > STALL_S:
                    return self._route_fail(j, f"route stalled: moved < {STALL_M} m in {STALL_S:.0f} s")
                return None
            j["stage"], j["t_stage"], j["route_s"] = ("align" if not j["loaded"] else "turn"), sim_t, round(sim_t - j["t0"], 2)
        if j["stage"] == "align":          # unloaded only: short holonomic correction (<= ROUTE_END_TOL_M + walking error)
            ex, ey = gx - p[0], gy - p[1]; c, s = math.cos(yaw), math.sin(yaw)
            exr, eyr = c * ex + s * ey, -s * ex + c * ey; dist = math.hypot(ex, ey)
            if dist > ROUTE_END_TOL_M + 0.12:
                return self._route_fail(j, "route tracking ended too far from the approach for a local alignment")
            vx = 0.0 if abs(exr) <= 0.02 else math.copysign(min(max(0.08, abs(exr)), 0.15), exr)
            vy = 0.0 if abs(eyr) <= 0.02 else math.copysign(min(max(0.06, 1.2 * abs(eyr)), 0.10), eyr)
            yerr = math.atan2(math.sin(gyaw - yaw), math.cos(gyaw - yaw))
            self.body.drive(vx, vy, float(np.clip(1.2 * yerr, -0.4, 0.4)), posture)
            if dist <= 0.05 and abs(yerr) <= math.radians(3.0) or sim_t - j["t_stage"] > 25.0:
                j["stage"], j["t_stage"] = "still", sim_t
            return None
        if j["stage"] == "turn":           # loaded: turn in place to the table heading (no extra loaded walking)
            yerr = math.atan2(math.sin(gyaw - yaw), math.cos(gyaw - yaw))
            self.body.drive(0.0, 0.0, float(np.clip(1.2 * yerr, -0.4, 0.4)), posture)
            if abs(yerr) <= math.radians(3.0) or sim_t - j["t_stage"] > 25.0:
                j["stage"], j["t_stage"] = "still", sim_t
            return None
        if j["stage"] == "still":
            self.body.drive(0.0, 0.0, 0.0, posture)
            if sim_t - j["t_stage"] >= 1.0:
                return self._arrive(j)
        return None

    def _route_fail(self, j, why):
        self.body.drive(0.0, 0.0, 0.0, "carry" if j["loaded"] else "hold")   # stand and keep holding; never stop control
        if j["loaded"]:
            self.state = "failed"
        return self._finish(False, why, [], self._route_meas(j))

    def _route_meas(self, j):
        return {"route": {k: v for k, v in j.items() if k not in ("pp", "prog", "low_since")}, "hand_contact_N": self.body.hand_contacts_N(),
                "speed_factor": self.speed_factor}

    def _arrive(self, j):
        p = self._pose(); g = j["gate"]
        pe = math.hypot(p[0] - g["xy"][0], p[1] - g["xy"][1]); ye = abs(_wrap_deg(p[3] - g["yaw_deg"]))
        tol_m, tol_y = g["pos_tol_m"], g["yaw_tol_deg"]
        tgt = self.active["params"].get("target") if self.active["skill"] == "navigate_to" else self.dest
        if tgt in PICK_TARGETS:
            tol_m, tol_y = min(tol_m, PICK_POSE_TOL_M), min(tol_y, PICK_POSE_TOL_YAW_DEG)
        ok = pe <= tol_m and ye <= tol_y
        meas = {**self._route_meas(j), "arrive_err_m": round(pe, 3), "arrive_err_yaw_deg": round(ye, 2),
                "tolerance": {"pos_m": tol_m, "yaw_deg": tol_y}, "approach_pose": g}
        facts = [{"s": ROBOT, "p": "near", "o": tgt, "source": "proprioception", "position": p[:2]}] if ok else []
        if j["loaded"]:
            h = self.body.hand_contacts_N(); held = all(float(h.get(s, 0.0)) > HELD_N for s in ("left", "right"))
            ok = ok and held
            if held:
                facts.append({"s": "tray", "p": "held_by", "o": ROBOT, "source": "interaction"})
            self.state = "at_table" if ok else "failed"
            why = None if ok else ("tray not held at arrival" if not held else f"arrival {pe:.2f} m / {ye:.1f} deg outside {tol_m} m / {tol_y} deg")
        else:
            why = None if ok else f"arrival {pe:.2f} m / {ye:.1f} deg outside {tol_m} m / {tol_y} deg"
        return self._finish(ok, why, facts, meas)

    # ---------------- manipulation results (body-owned motion, gated here) ----------------
    def _pick_done(self, out):
        for f in out.get("fallbacks") or []:
            self._fallback(f["id"], f["where"], f["why"])
        h = self.body.hand_contacts_N(); held = all(float(h.get(s, 0.0)) > HELD_N for s in ("left", "right"))
        ok = bool(out.get("ok")) and held
        self.state = "holding" if ok else "failed"
        why = None if ok else (out.get("reason") or f"tray not held by both hands (contact N {h})")
        facts = [{"s": "tray", "p": "held_by", "o": ROBOT, "source": "interaction"}] if ok else []
        if ok and not LOADED_MOTION_CERTIFIED:      # hold in place: no base motion, no lowering, no release (G1-L1)
            self.hold = {"latched": True, "since_sim_t": round(self.sim_t, 3), "why": LOADED_MOTION_LIMITATION["why"],
                         "end_state": "holding the tray at the pickup pose, base command zero"}
            latch = getattr(self.body, "latch_hold", None)
            if callable(latch):
                latch(self.hold["why"])
        return self._finish(ok, why, facts, {**(out.get("measured") or {}), "hand_contact_N": h})

    def _place_done(self, out):
        """on(tray, table) only with measured release evidence: both hands off (< 1 N), the table carrying the tray weight
        (tray + cups) within 35 % and the tray at rest. Missing evidence is a failure, never assumed."""
        for f in out.get("fallbacks") or []:
            self._fallback(f["id"], f["where"], f["why"])
        m = out.get("measured") or {}
        mass = float(m.get("tray_mass", self.tray_mass)); w = mass * 9.81
        if m.get("support_contact_N") is not None:              # PhysX contact report tray <-> table (preferred)
            hn = m.get("hand_N") or {}
            mag = {s_: float(np.linalg.norm(np.atleast_1d(np.asarray(hn.get(s_, 0.0), float)))) for s_ in ("left", "right")}
            sc = {"source": "tray-table contact report", "support_N": round(float(m["support_contact_N"]), 2), "tray_weight_N": round(w, 2),
                  "hands_off": all(v < HELD_N for v in mag.values()), "supported": abs(float(m["support_contact_N"]) - w) <= 0.35 * w,
                  "hand_N": mag}
        elif m.get("net_N") is not None and m.get("hand_N") is not None:
            sc = {"source": "net tray contact minus hands", **support_check(m["hand_N"], m["net_N"], mass)}
        else:
            sc = {"source": "missing", "hands_off": False, "supported": False}
        speed = m.get("tray_speed")
        stable = speed is not None and float(speed) < 0.01
        ok = bool(out.get("ok")) and bool(sc.get("hands_off")) and bool(sc.get("supported")) and stable
        why = None if ok else (out.get("reason") or f"release not verified: support {sc}, tray speed {speed}")
        facts = [{"s": "tray", "p": "on", "o": self.dest, "source": "interaction", "position": m.get("tray_lab")}] if ok else []
        if ok:
            self.deliveries += 1; self.state = "idle"; self.dest = None
        else:
            self.state = "failed"
        return self._finish(ok, why, facts, {**m, "support": sc, "stable": stable})

    # ---------------- results ----------------
    def _pose(self):
        try:
            p = self.body.pose_lab()
            return p if p is not None and len(p) == 4 and all(math.isfinite(float(v)) for v in p) else None
        except Exception:  # noqa: BLE001
            return None

    def _fallback(self, fid, where, why):
        if not any(f["id"] == fid and f["where"] == where for f in self._fb):
            self._fb.append({"id": fid, "where": where, "why": why})

    def _res(self, cmd, ok, why, facts, meas):
        return {"seq": str(cmd.get("seq")), "robot": ROBOT, "skill": cmd.get("skill"), "success": bool(ok),
                "failure_reason": None if ok else str(why), "facts": facts, "measured": meas, "evidence": [],
                "fallbacks": [], "sim_t0": round(self.sim_t, 3), "sim_t1": round(self.sim_t, 3)}

    def _finish(self, ok, why, facts, meas):
        c = self.active
        if self.body.pose_fallback:
            f = self.body.pose_fallback; self._fallback(f["id"], f["where"], f["why"])
        meas = {**meas, "robot_pose_lab": self._pose(), "robot_pose_source": self.body.pose_source,
                "controller_state": self.state, "deliveries": self.deliveries}
        res = {"seq": str(c.get("seq")), "robot": ROBOT, "skill": c.get("skill"), "success": bool(ok),
               "failure_reason": None if ok else str(why), "facts": facts, "measured": meas, "evidence": [],
               "fallbacks": list(self._fb), "limitations": self.limitations(), "hold": self.hold,
               "mode": {"route_fallback": self.route_fallback, "host": "cafe"},
               "sim_t0": round(float((self._job or {}).get("t0", self.sim_t)), 3), "sim_t1": round(self.sim_t, 3)}
        self.active, self._job, self._fb = None, None, []
        return res


def from_layout_file(body: G1Body, path: Optional[str] = None, tables=None, route_fallback: str = "off") -> G1CafeController:
    import yaml
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "envs", "coffee_lab", "layout.yaml")
    with open(path, encoding="utf-8") as f:
        return G1CafeController(body, yaml.safe_load(f), tables=tables, route_fallback=route_fallback)


class TopViewPublisher:
    """The ADDED top camera's publication for one controller, shared by every driver of the controller (composeFixesV5
    v12Run1): DirBridge (one-robot runs, offline harnesses) and the cafe host's executor slot (cafe_host_core calls
    G1CafeController.host_tick). Writes into the executor directory: top/<frame_id>_* (FrameStore: ring >= 180 s + pinned
    frames), top_view.json (newest frame, freshness re-evaluated at most every 0.5 s, unchanged 0.5 s bound),
    top_view_perceived.json (newest frame the SAM 3 worker finished: geometry + people incl. declares/unresolved + tables
    of that frame) and coverage_res/ answers. Never blocks: SAM 3 runs in the body's asynchronous PerceptionWorker; a tick
    writes files only for a NEW frame (bounded by the camera rate) and small JSON documents. Any exception is contained:
    it is logged and top_view.json is published as status 'unavailable', so consumers refuse."""

    def __init__(self, controller, exec_dir):
        import json as _json
        from pathlib import Path as _Path
        from crossbot.robots.g1.top_camera import FrameStore
        self.json, self.d, self.c = _json, _Path(exec_dir), controller
        self.d.mkdir(parents=True, exist_ok=True)
        self.top_last_id = None
        self.store = FrameStore(self.d / "top")
        self.c.frame_store = self.store
        self.errors = 0

    def _atomic(self, path, obj):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.json.dumps(obj, default=str, indent=1), encoding="utf-8"); tmp.replace(path)

    def _log(self, rec):
        try:
            with open(self.d / "top_view_log.jsonl", "a", encoding="utf-8") as f:
                f.write(self.json.dumps(rec, default=str) + "\n")
        except Exception:  # noqa: BLE001  logging never stops control
            pass

    def unavailable(self, why: str):
        """Publish an explicit unavailable view (never a stale or empty 'ok')."""
        import time as _time
        obs = {"status": "unavailable", "why": [why], "sensor": "g1_top_cam", "added_sensor": True, "t_wall": _time.time(),
               "sectors": None, "people": {"status": "unavailable", "why": why}, "tables": {"status": "unavailable", "why": why}}
        self.c.top_view_latest = obs
        try:
            self._atomic(self.d / "top_view.json", obs)
        except Exception as ex:  # noqa: BLE001
            self._log({"ev": "unavailable_write_error", "error": f"{type(ex).__name__}: {ex}"})
        return obs

    def publish_top_view(self, now_wall=None):
        """Publish each NEW top-camera frame once: top/<frame_id>_rgb.png, top/<frame_id>_depth.npy (float32 metres) and
        top_view.json (atomic). Between frames only the freshness is re-evaluated (at most every 0.5 s): once the latest frame is
        older than its bound the observation is republished as 'stale' with no free-space claims, never replaced by an older
        image. Returns the observation or None (camera not enabled)."""
        import time as _time
        if not self.c.sensors_added():
            return None
        now = _time.time() if now_wall is None else float(now_wall)
        fr = self.c.body.top_view_frame()
        fid = (fr or {}).get("frame_id")
        if fid is None and self.c.top_view_latest and now - getattr(self, "top_last_write", 0.0) < 0.5:
            return self.c.top_view_latest
        if fid is not None and fid == self.top_last_id:
            last = self.c.top_view_latest or {}
            if now - getattr(self, "top_last_write", 0.0) < 0.5:
                return last
            age = now - float(last.get("t_wall") or 0.0)
            obs = dict(last, age_s=round(age, 3))
            if age > float(last.get("max_age_s") or 0.5) and last.get("status") == "ok":
                obs.update(status="stale", why=[f"frame is {age:.2f} s old (> {last.get('max_age_s')} s); no newer frame captured"], sectors=None)
        else:
            self.store_missed(fid, now)                     # frames captured since the last publish tick, oldest first
            obs = self.c.observation(now)
            if obs.get("status") == "ok":
                files = self.store.put(fr)
                obs["rgb"] = dict(files["rgb"], t_sim=obs["t_sim"], t_wall=obs["t_wall"]); obs["depth"] = files["depth"]
                self.write_frame_obs(fid, obs, stage="capture")
            self.store.prune(now)
            if fid is not None:
                self.top_last_id = fid
        self.c.top_view_latest = obs
        self._atomic(self.d / "top_view.json", obs)
        self.top_last_write = now
        return obs

    def store_missed(self, newest_fid, now_wall) -> int:
        """Store (files + _obs.json) every ring frame captured after the last published one and before `newest_fid`: when two
        frames arrive between publish ticks the older one would otherwise never be stored and could not be cited. Each is
        evaluated at its own capture time (status at capture), exactly like the newest. Needs body.top_view_frame_ids()."""
        ids_fn = getattr(self.c.body, "top_view_frame_ids", None)
        if not callable(ids_fn):
            return 0
        last = self.top_last_id or ""                   # nothing published yet: every ring frame older than the newest
        from crossbot.robots.g1.top_camera import build_observation
        n = 0
        for fid in ids_fn():
            if fid is None or fid <= last or fid == newest_fid or self.store.published(fid):
                continue
            fr = self.c.body.top_view_frame(fid)
            if fr is None:
                continue
            perc = self.c.body.top_perception(fid) if callable(getattr(self.c.body, "top_perception", None)) else None
            obs = build_observation(fr, float(fr.get("t_wall") or now_wall), perception=perc)
            if obs.get("status") != "ok":
                self._log({"ev": "missed_frame_not_stored", "frame_id": fid, "status": obs.get("status"), "why": obs.get("why")})
                continue
            files = self.store.put(fr)
            obs["rgb"] = dict(files["rgb"], t_sim=obs.get("t_sim"), t_wall=obs.get("t_wall")); obs["depth"] = files["depth"]
            self.write_frame_obs(fid, obs, stage="capture (stored late: captured between publish ticks)")
            n += 1
        return n

    OBS_USE = ("planning context cited by frame_id (T13-1 option B): this frame's observation as published at capture; "
               "never satisfies the live 0.5 s check at dispatch or admission")

    def write_frame_obs(self, fid, obs, stage: str):
        """top/<frame_id>_obs.json: the frame's observation AS PUBLISHED AT CAPTURE (status and geometry evaluated at the frame's
        own capture time, never re-aged), the same contract as top_view.json / top_view_perceived.json (people incl. declares /
        unresolved and tables once the SAM 3 worker finished THIS frame). Kept and pruned together with the frame's other files."""
        import time as _time
        doc = dict(obs)
        doc.update({"frame_obs": {"stage": stage, "written_wall": _time.time(), "use": self.OBS_USE,
                                  "status_at_capture": obs.get("status"), "evaluated_at_t_wall": obs.get("t_wall")}})
        self._atomic(self.store.d / f"{fid}_obs.json", doc)

    def complete_frame_obs(self, now_wall=None, max_per_tick: int = 3) -> int:
        """Every frame the worker finished (not just the newest): rewrite its _obs.json with people/tables of that frame, its
        geometry evaluated at capture time. Bounded per tick; a frame no longer held is skipped."""
        done = self.c.body.top_perception_completed() if callable(getattr(self.c.body, "top_perception_completed", None)) else []
        merged = self.__dict__.setdefault("obs_merged", set())
        n = 0
        from crossbot.robots.g1.top_camera import build_observation
        for fid in done:
            if fid in merged or n >= max_per_tick:
                continue
            if not self.store.published(fid):
                if fid in self.store.t_wall or (self.store.order and fid < self.store.order[-1]):
                    merged.add(fid)                     # pruned, or never stored (not ok at capture): nothing to complete
                continue
            fr = self.c._frame(fid)
            if fr is None:
                merged.add(fid); continue
            t_cap = float(fr.get("t_wall") or 0.0)
            obs = build_observation(fr, t_cap, perception=self.c.body.top_perception(fid))
            files = self.store.files(fid)
            if files:
                obs["rgb"] = dict(files["rgb"], t_sim=obs.get("t_sim"), t_wall=obs.get("t_wall")); obs["depth"] = files["depth"]
            self.write_frame_obs(fid, obs, stage="capture+perception")
            merged.add(fid); n += 1
        return n

    def publish_perceived(self, now_wall=None):
        """When the worker has finished a NEWER frame than the last perceived one, publish that frame's full observation (geometry +
        people + tables of the same frame) to top_view_perceived.json, citing the frame files written when it was new."""
        done = self.c.body.top_perception_completed() if callable(getattr(self.c.body, "top_perception_completed", None)) else []
        if not done or done[-1] == getattr(self, "perceived_last", None):
            return None
        import time as _time
        fid = done[-1]
        fr = self.c._frame(fid)
        if fr is None:
            return None
        now = _time.time() if now_wall is None else float(now_wall)
        from crossbot.robots.g1.top_camera import build_observation
        obs = build_observation(fr, float(fr.get("t_wall") or now), perception=self.c.body.top_perception(fid))   # this frame's content
        age = now - float(fr.get("t_wall") or now)
        obs["age_s"] = round(age, 3)
        if obs.get("status") == "ok" and age > float(obs.get("max_age_s") or 0.5):
            # E7: the frame's people/tables stay published with capture time and latency; the consumer judges their freshness.
            # Its geometry is not live: no free-space claims (sectors withheld), status stale.
            obs.update(status="stale", why=[f"frame is {age:.2f} s old (> {obs.get('max_age_s')} s): geometry withheld; people/tables are this frame's, judge by capture_t_wall"],
                       sectors=None)
        files = self.store.files(fid)
        if files:                                       # the frame's own files, whatever its age (consumers check t_wall)
            obs["rgb"] = dict(files["rgb"], t_sim=obs.get("t_sim"), t_wall=obs.get("t_wall")); obs["depth"] = files["depth"]
        prov = getattr(self.c.body, "top_segmenter_provenance", None)
        if callable(prov):                              # SAM 3 required (perceptionPolicy 2026-12-01): which segmenter made people/tables
            obs["segmenter"] = prov()
        self.perceived_last = fid
        self.c.top_view_perceived = obs
        self._atomic(self.d / "top_view_perceived.json", obs)
        return obs

    def answer_coverage(self, now_wall=None):
        """coverage_req/<id>.json {step, frame_id?} -> coverage_res/<id>.json (read-only; one step per request). Answers for ANY
        held frame (ring >= 180 s or pinned) with frame_age_s; requesting a frame pins it (E1/E3)."""
        req_d = self.d / "coverage_req"
        if not req_d.is_dir():
            return 0
        n = 0
        (self.d / "coverage_res").mkdir(exist_ok=True)
        for p in sorted(req_d.glob("*.json")):
            out_p = self.d / "coverage_res" / p.name
            if out_p.exists():
                continue
            try:
                req = self.json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001  partially written: next tick
                continue
            res = self.c.coverage(dict(req.get("step") or {}), req.get("frame_id"), now_wall)
            res["request"] = p.stem
            self._atomic(out_p, res); n += 1
        return n

    def tick(self, sim_t: float, dt: float, now_wall=None):
        """One publication tick; never raises."""
        if not self.c.sensors_added():
            return None
        out = None
        try:
            out = self.publish_top_view(now_wall)
            self.publish_perceived(now_wall)
            self.complete_frame_obs(now_wall)
        except Exception as ex:  # noqa: BLE001  an observation failure never stops control; consumers see 'unavailable'
            self.errors += 1
            self._log({"ev": "publish_error", "sim_t": sim_t, "error": f"{type(ex).__name__}: {ex}"})
            out = self.unavailable(f"top-view publish error {type(ex).__name__}: {ex}")
        try:
            self.answer_coverage(now_wall)
        except Exception as ex:  # noqa: BLE001  a coverage failure is reported to the requester, never as an observation
            self._log({"ev": "coverage_error", "error": f"{type(ex).__name__}: {ex}"})
        return out


class DirBridge:
    """File protocol (cross-bot/state/parallelRun/e2eLive/protocol) around one controller: <run>/cmd/<seq>.json in,
    <run>/res/<seq>.json out (atomic), ready.json while idle, STOP ends. Lets the controller run in the existing one-robot
    Isaac process today and under the café host later (the host polls the same directories)."""

    def __init__(self, run_dir: str, controller: G1CafeController):
        import json as _json
        from pathlib import Path as _Path
        self.json, self.d, self.c = _json, _Path(run_dir), controller
        for sub in ("cmd", "res"):
            (self.d / sub).mkdir(parents=True, exist_ok=True)
        self.done, self.last_ready, self.log = set(), 0.0, open(self.d / "controller_log.jsonl", "a", encoding="utf-8")
        self.pub = TopViewPublisher(controller, self.d)  # shared with the cafe host's executor slot (host_tick)
        self.store = self.pub.store
        self.ready()

    def _atomic(self, path, obj):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.json.dumps(obj, default=str, indent=1), encoding="utf-8"); tmp.replace(path)

    def ready(self):
        import time as _time
        self._atomic(self.d / "ready.json", {**self.c.ready(), "t_wall": _time.time(), "sim_t": round(self.c.sim_t, 3)})
        self.last_ready = _time.time()

    def stopped(self) -> bool:
        return (self.d / "STOP").exists()

    def _write(self, res):
        self._atomic(self.d / "res" / f"{res['seq']}.json", res)
        self.done.add(res["seq"]); self.log.write(self.json.dumps({"ev": "res", "res": res}, default=str) + "\n"); self.log.flush()
        print("EXE_RES " + self.json.dumps(res, default=str), flush=True)
        self.ready()

    def publish_top_view(self, now_wall=None):
        return self.pub.publish_top_view(now_wall)

    def publish_perceived(self, now_wall=None):
        return self.pub.publish_perceived(now_wall)

    def answer_coverage(self, now_wall=None):
        return self.pub.answer_coverage(now_wall)

    def tick(self, sim_t: float, dt: float):
        import time as _time
        self.c.sim_t = sim_t
        self.pub.tick(sim_t, dt)                        # contained: errors publish an 'unavailable' view (TopViewPublisher)
        if self.c.active is None:
            for p in sorted((self.d / "cmd").glob("*.json")):
                if p.stem in self.done:
                    continue
                try:
                    cmd = self.json.loads(p.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001  partially written: next tick
                    break
                cmd.setdefault("seq", p.stem)
                self.log.write(self.json.dumps({"ev": "cmd", "cmd": cmd}, default=str) + "\n"); self.log.flush()
                try:
                    res = self.c.start(cmd)
                except Exception as ex:  # noqa: BLE001  never crash the physics loop: fail the command, keep stepping
                    res = self._crash(ex)
                if res is not None:
                    self._write(res)
                break
            if self.c.active is None and _time.time() - self.last_ready >= 2.0:
                self.ready()
            return
        try:
            res = self.c.step(sim_t, dt)
        except Exception as ex:  # noqa: BLE001
            res = self._crash(ex)
        if res is not None:
            self._write(res)

    def _crash(self, ex):
        import traceback as _tb
        self.log.write(self.json.dumps({"ev": "error", "trace": _tb.format_exc()}) + "\n"); self.log.flush()
        if self.c.active is None:
            return None
        self.c.state = "failed"
        return self.c._finish(False, f"controller error: {ex!r}", [], {})

    def close(self):
        self.c.stop(); self.log.close()
