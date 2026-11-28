"""Unloaded look_around / advance: admission and in-motion veto checks (pure Python, no Isaac, no decisions).

The team's planner (Qwen) chooses ONE step and cites the top-camera frame it decided on; this module only answers whether that
step may run now. Every check is a veto with the existing rules, nothing here proposes, ranks or substitutes a step:
  frame      the cited frame is the executor's latest ok observation, fresh (<= 0.5 s, top_camera.check_fresh), and the robot
             has not moved since it (own pose estimate: <= 0.05 m, <= 3 deg);
  pose       own pose uncertainty within the 0.60 m sigma gate and 5 deg yaw sigma (same limits as the loaded clearance gate);
  coverage   every sample of the space the step newly enters (footprint + 0.30 m person margin, heights 0.15/0.45/0.80/1.15 m)
             was observed by the cited frame's top camera or MID-360 (unobserved > 0 refuses; same rule as the loaded gate);
  clearance  returns 0.10-1.80 m high, minus the robot's own body and arms (link positions from its own encoders), keep
             >= 0.50 m + 2 sigma from the pelvis at every in-place turn pose and at the start and end pose (stop disk), and
             >= 0.30 m + 2 sigma from the footprint edge along the straight segment (straight passing rule). Unknown returns are
             treated as people (the stricter class); no map classification is used here.
Loaded motion stays refused before any of this (G1-L1, in cafe_controller).
"""
import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from crossbot.robots.g1 import top_camera as TC
from crossbot.robots.g1 import top_perception as TP

MAX_ADVANCE_M = 1.0              # one step; the planner can issue another after re-observing
MAX_TURN_DEG = 90.0
V_ADVANCE = 0.15                 # route walking speed (PurePursuit v_max)
WZ_TURN = 0.30                   # <= the controller's 0.4 rad/s limit
POSE_SKEW_M, POSE_SKEW_DEG = 0.05, 3.0
SIGMA_MAX_M, SIGMA_YAW_MAX_DEG = 0.60, 5.0
STOP_DISK_M, PASS_M = 0.50, 0.30
BAND_Z = (0.10, 1.80)
SELF_R = 0.10                    # arm links
HAND_R = 0.14                    # Revo2 hand incl. raised fingers (fingers reach ~0.10 m above the wrist line)
HAND_TIP_M = 0.17                # Revo2 hand beyond wrist_yaw_link
ARM_CHAINS = [("left_shoulder_pitch_link", "left_elbow_link", "left_wrist_yaw_link"),
              ("right_shoulder_pitch_link", "right_elbow_link", "right_wrist_yaw_link")]
UNLOADED_FOOT = None


def unloaded_footprint():
    global UNLOADED_FOOT
    if UNLOADED_FOOT is None:
        from crossbot.robots.g1 import carry_clearance as CC
        UNLOADED_FOOT = np.asarray(CC.footprint(tray_x=0.0, tray_depth=0.0, tray_len=0.0, hand_out=0.0), float)
    return UNLOADED_FOOT


def self_segments(model, q: Dict[str, float], T_base_pelvis: np.ndarray, base_h: float) -> List[List[List[float]]]:
    """Arm segments (shoulder-elbow-wrist-hand tip) in the base frame, z up from the floor, from the robot's own encoders."""
    segs = []
    for chain in ARM_CHAINS:
        pts = []
        for ln in chain:
            T = T_base_pelvis @ model.transform("pelvis", ln, q); pts.append(T[:3, 3].copy())
        T = T_base_pelvis @ model.transform("pelvis", chain[-1], q); pts.append(T[:3, 3] + T[:3, 0] * HAND_TIP_M)
        for k, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
            r = HAND_R if k == len(pts) - 2 else SELF_R
            segs.append([[float(a[0]), float(a[1]), float(a[2] + base_h)], [float(b[0]), float(b[1]), float(b[2] + base_h)], r])
    return segs


def _seg_dist(P, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; L2 = max(float(d @ d), 1e-12)
    t = np.clip(((P - a) @ d) / L2, 0.0, 1.0); return np.linalg.norm(P - (a + t[:, None] * d), axis=1)


def own_body_mask(P: np.ndarray, frame: Dict) -> np.ndarray:
    """True for points (base frame, z up from the floor) on the robot's own body: inside the unloaded torso footprint + 0.02 m,
    or within the arm/hand segment radius of the frame's encoder-FK segments. One definition for clearance and observation
    sectors (composeReal0530 E6)."""
    P = np.asarray(P, float)
    if not len(P):
        return np.zeros(0, bool)
    own = TP._inside_poly(P[:, :2], TP._grow(unloaded_footprint(), 0.02))
    for sg in frame.get("self_segments_base") or []:
        own |= _seg_dist(P, sg[0], sg[1]) < (float(sg[2]) if len(sg) > 2 else SELF_R)
    return own


def obstacle_points(frame: Dict) -> Dict:
    """Returns 0.10-1.80 m high from the frame's top depth and MID-360 (base frame, z up from the floor), with the robot's own
    torso footprint and arm segments removed. Reports how many returns were removed as own body."""
    zb = float(frame.get("base_height_m") or 0.0)
    depth = np.asarray(frame["depth"], float); K = np.asarray(frame["K"], float); T = np.asarray(frame["T_base_cam"], float)
    pc = TC.depth_points(depth, K, stride=4); P = (T[:3, :3] @ pc.T).T + T[:3, 3]; P[:, 2] += zb
    src = [np.zeros(len(P), int)]
    lid = frame.get("lidar") or {}
    if lid.get("xyz_base") is not None:
        L = np.asarray(lid["xyz_base"], float).copy(); L[:, 2] += zb; P = np.vstack([P, L]); src.append(np.ones(len(L), int))
    src = np.concatenate(src)
    k = (P[:, 2] > BAND_Z[0]) & (P[:, 2] < BAND_Z[1]); P, src = P[k], src[k]
    own = own_body_mask(P, frame)
    return {"points": P[~own], "source": src[~own], "own_removed": int(own.sum()), "self_segments": len(frame.get("self_segments_base") or [])}


def _poly_dist(P2, poly):
    """Distance from 2D points to a convex polygon (0 inside)."""
    poly = np.asarray(poly, float); d = np.full(len(P2), np.inf)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]; e = b - a; L2 = max(float(e @ e), 1e-12)
        t = np.clip(((P2 - a) @ e) / L2, 0, 1); d = np.minimum(d, np.linalg.norm(P2 - (a + t[:, None] * e), axis=1))
    inside = TP._inside_poly(P2, poly); d[inside] = 0.0
    return d


def clearance(step: Dict, P: np.ndarray, sigma_xy: float) -> Dict:
    """Stop disk at turn/start/end poses, straight-passing margin along the straight segment (all in the cited frame)."""
    poses = TP.step_poses(step)
    n_turn = 0
    if step.get("kind") == "turn":
        n_turn = len(poses)
    elif step.get("kind") == "advance" and step.get("turn_first", True) and abs(float(step.get("bearing_deg", 0.0))) >= 1.0:
        n_turn = sum(1 for p in poses if abs(p[0]) < 1e-9 and abs(p[1]) < 1e-9)   # in-place turn poses before walking
    disk = STOP_DISK_M + 2 * sigma_xy; pas = PASS_M + 2 * sigma_xy
    worst = {"stop_disk": None, "straight": None}; fails = []
    if not len(P):
        return {"ok": True, "why": None, "worst": worst, "gates": {"stop_disk_m": round(disk, 3), "straight_m": round(pas, 3)}, "n_points": 0}
    P2 = P[:, :2]
    for i, (x, y, yaw) in enumerate(poses):
        if i == 0 and n_turn == 0 and len(poses) > 1:
            continue                                         # start of a straight step: where the robot already stands
        disk_pose = i < n_turn or i == len(poses) - 1        # turning in place and stopping: stop disk
        if disk_pose:
            dm = float(np.min(np.hypot(P2[:, 0] - x, P2[:, 1] - y)))
            if worst["stop_disk"] is None or dm < worst["stop_disk"]:
                worst["stop_disk"] = round(dm, 3)
            if dm < disk:
                fails.append(f"return {dm:.2f} m from the pelvis at pose ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg) < stop disk {disk:.2f} m"); break
        else:
            dm = float(np.min(_poly_dist(P2, TP._placed(unloaded_footprint(), x, y, yaw))))
            if worst["straight"] is None or dm < worst["straight"]:
                worst["straight"] = round(dm, 3)
            if dm < pas:
                fails.append(f"return {dm:.2f} m from the footprint edge at ({x:.2f}, {y:.2f}) < straight margin {pas:.2f} m"); break
    return {"ok": not fails, "why": "; ".join(fails) or None, "worst": worst, "n_points": int(len(P)),
            "gates": {"stop_disk_m": round(disk, 3), "straight_m": round(pas, 3)}}


def step_of(skill: str, params: Dict) -> Dict:
    if skill == "look_around":
        return {"kind": "turn", "angle_deg": float(params["angle_deg"])}
    return {"kind": "advance", "bearing_deg": float(params.get("bearing_deg", 0.0)), "distance_m": float(params["distance_m"]), "turn_first": True}


def params_bad(skill: str, params: Dict) -> Optional[str]:
    try:
        if skill == "look_around":
            a = float(params["angle_deg"])
            if not (math.isfinite(a) and 1.0 <= abs(a) <= MAX_TURN_DEG):
                return f"look_around angle_deg must be 1..{MAX_TURN_DEG} deg in magnitude"
        else:
            d = float(params["distance_m"]); b = float(params.get("bearing_deg", 0.0))
            if not (math.isfinite(d) and 0.05 <= d <= MAX_ADVANCE_M and math.isfinite(b) and abs(b) <= 180.0):
                return f"advance needs 0.05 <= distance_m <= {MAX_ADVANCE_M} and |bearing_deg| <= 180"
    except (KeyError, TypeError, ValueError) as ex:
        return f"{skill} params invalid: {ex}"
    if not params.get("frame_id"):
        return f"{skill} needs params.frame_id: the live top-camera frame (<= {TC.OBS_MAX_AGE_S} s) the step is checked on"
    if params.get("cited_frame_id") is not None and not isinstance(params.get("cited_frame_id"), str):
        return f"{skill} params.cited_frame_id must be a frame id string (the frame the decision was made on)"
    return None


def admit(skill: str, params: Dict, obs: Optional[Dict], frame: Optional[Dict], pose_now: Optional[Dict], now_wall: float,
          cited: Optional[Dict] = None, sim_now: Optional[float] = None) -> Dict:
    """All admission checks for one unloaded look_around / advance. Returns {ok, why, checks}; first failing check refuses.
    Every gate runs on params.frame_id (the live frame, composeReal0530 E2); params.cited_frame_id (the frame the decision was
    made on) is only logged in checks.cited with whether it is still held, never gated on."""
    checks = {"cited": cited or {"cited_frame_id": params.get("cited_frame_id"), "logged_only": True}}
    bad = params_bad(skill, params)
    if bad:
        return {"ok": False, "why": bad, "checks": checks}
    fid = params["frame_id"]
    why = TC.check_fresh(obs, now_wall, TC.OBS_MAX_AGE_S, frame_id=fid, sim_now=sim_now)
    checks["frame"] = {"frame_id": fid, "latest": (obs or {}).get("frame_id"), "age_s": (obs or {}).get("age_s"), "ok": why is None, "why": why}
    checks["frame"]["clock"] = "sim" if sim_now is not None else "wall"          # journaled at admission in both modes
    if sim_now is not None:
        checks["frame"]["age_wall_s"] = (obs or {}).get("age_wall_s")
    if why:
        return {"ok": False, "why": f"{skill} refused: {why}", "checks": checks}
    if frame is None or frame.get("frame_id") != fid:
        return {"ok": False, "why": f"{skill} refused: frame {fid} not held by the executor", "checks": checks}
    pe, pn = frame.get("pose_est") or {}, pose_now or {}
    try:
        dxy = math.hypot(pn["x"] - pe["x"], pn["y"] - pe["y"]); dyaw = abs((pn["yaw_deg"] - pe["yaw_deg"] + 180) % 360 - 180)
        sig, sig_y = float(pn["sigma_xy_m"]), float(pn["sigma_yaw_deg"])
    except (KeyError, TypeError):
        return {"ok": False, "why": f"{skill} refused: own pose estimate missing for the frame or now", "checks": checks}
    checks["pose"] = {"moved_since_frame_m": round(dxy, 3), "turned_since_frame_deg": round(dyaw, 2), "sigma_xy_m": sig, "sigma_yaw_deg": sig_y,
                      "limits": {"skew_m": POSE_SKEW_M, "skew_deg": POSE_SKEW_DEG, "sigma_xy_m": SIGMA_MAX_M, "sigma_yaw_deg": SIGMA_YAW_MAX_DEG}}
    if dxy > POSE_SKEW_M or dyaw > POSE_SKEW_DEG:
        return {"ok": False, "why": f"{skill} refused: robot moved {dxy:.2f} m / {dyaw:.1f} deg since frame {fid}; re-observe", "checks": checks}
    if sig > SIGMA_MAX_M or sig_y > SIGMA_YAW_MAX_DEG:
        return {"ok": False, "why": f"{skill} refused: own pose sigma {sig:.2f} m / {sig_y:.1f} deg outside {SIGMA_MAX_M} m / {SIGMA_YAW_MAX_DEG} deg", "checks": checks}
    step = step_of(skill, params)
    cov = TP.evaluate_step(step, obs, frame, unloaded_footprint())
    checks["coverage"] = {k: cov.get(k) for k in ("status", "why", "samples", "unseen", "seen_fraction", "unseen_regions")}
    if cov.get("status") != "ok":
        return {"ok": False, "why": f"{skill} refused: coverage unknown: {cov.get('why')}", "checks": checks}
    if cov["unseen"] > 0:
        return {"ok": False, "why": f"{skill} refused: space the step enters not observed: {cov['unseen']} of {cov['samples']} samples unseen "
                                     f"(seen {cov['seen_fraction']:.3f}; rule: none unseen)", "checks": checks}
    ob = obstacle_points(frame)
    cl = clearance(step, ob["points"], sig)
    checks["clearance"] = {**cl, "own_removed": ob["own_removed"], "self_segments": ob["self_segments"]}
    if not cl["ok"]:
        return {"ok": False, "why": f"{skill} refused: {cl['why']}", "checks": checks}
    return {"ok": True, "why": None, "checks": checks, "step": step}


def watch(job: Dict, obs: Optional[Dict], frame: Optional[Dict], now_wall: float, sigma_xy: float,
          sim_now: Optional[float] = None) -> Optional[str]:
    """During motion, on each NEW frame: stop when observations go stale or a return enters what is left of the step
    (stop disk while turning, straight margin along the remaining distance). Returns the stop reason or None.
    sim_now None (default): freshness in wall time (today's rule). sim_now given (CROSSBOT_G1_FRESHNESS_CLOCK=sim): the same
    OBS_MAX_AGE_S in sim time, plus a wall watchdog: no new frame for > WATCHDOG_NO_FRAME_WALL_S wall stops the motion."""
    if sim_now is None:
        if obs is None or obs.get("status") != "ok":
            if now_wall - float(job.get("last_ok_wall", now_wall)) > TC.OBS_MAX_AGE_S:
                return f"top-camera observation not ok for > {TC.OBS_MAX_AGE_S} s during motion: {(obs or {}).get('status')}"
            return None
        if now_wall - float(obs.get("t_wall") or 0.0) > TC.OBS_MAX_AGE_S:
            return f"top-camera observation older than {TC.OBS_MAX_AGE_S} s during motion"
        job["last_ok_wall"] = float(obs["t_wall"])
    else:
        fid = (frame or {}).get("frame_id")
        if fid is not None and fid != job.get("wd_fid"):
            job["wd_fid"], job["wd_wall"] = fid, now_wall
        if now_wall - float(job.setdefault("wd_wall", now_wall)) > TC.WATCHDOG_NO_FRAME_WALL_S:
            return f"no new top-camera frame for > {TC.WATCHDOG_NO_FRAME_WALL_S} s wall during motion (watchdog)"
        _, bad_now = TC.sim_age(sim_now, sim_now)
        if bad_now:                                    # controller sim clock itself unusable: stop (fail closed)
            return f"sim clock unusable during motion: {bad_now}"
        if obs is None or obs.get("status") != "ok":
            since, bad = TC.sim_age(sim_now, job.get("last_ok_sim", sim_now))
            if bad or since > TC.OBS_MAX_AGE_S:
                return f"top-camera observation not ok for > {TC.OBS_MAX_AGE_S} s (sim time) during motion: {(obs or {}).get('status')}" + (f" ({bad})" if bad else "")
            return None
        age, bad = TC.sim_age(sim_now, obs.get("t_sim"))
        if bad:
            return f"top-camera observation refused during motion: {bad}"
        if age > TC.OBS_MAX_AGE_S:
            return f"top-camera observation older than {TC.OBS_MAX_AGE_S} s (sim time) during motion"
        job["last_ok_sim"] = float(obs["t_sim"])
    if frame is None or frame.get("frame_id") == job.get("last_frame"):
        return None
    job["last_frame"] = frame.get("frame_id")
    P = obstacle_points(frame)["points"]
    if job["phase"] == "turn":
        rem = {"kind": "turn", "angle_deg": job["turn_left_deg"]} if abs(job["turn_left_deg"]) >= 1.0 else None
    else:
        rem = {"kind": "advance", "bearing_deg": 0.0, "distance_m": max(0.05, job["dist_left_m"]), "turn_first": False}
    if rem is None:
        return None
    cl = clearance(rem, P, sigma_xy)
    return None if cl["ok"] else f"stopped: {cl['why']} (new frame {frame.get('frame_id')})"
