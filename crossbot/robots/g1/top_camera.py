"""G1 top-of-head RGB-D camera (ADDED sensor) and the executor-side observation contract.

Dhruv 2026-11-28 02:22: one more camera on top of the G1 head for a holistic view, used to navigate through the agent system
(cross-bot/state/parallelRun/g1TopCamera). The stock G1 has only the head D435 and the MID-360; this camera is an ADDED,
simulation-only sensor and is labelled as such in every observation.

This module has no Isaac imports. It defines the sensor (mount, intrinsics, depth units), turns captured frames into a
timestamped observation for the planner and Cosmos, and checks freshness. It never chooses or ranks a navigation step:
the observation reports what the sensors measured per bearing (nearest return, how far the floor was observed, what bounds
it); the team's planner chooses, Cosmos checks that choice on the referenced RGB frame, and the safety agent applies the rules.
Poses come from the robot's own estimate (leg-inertial odometry + joint encoders); simulator truth is never used here.
"""
import hashlib
import math
import time
from typing import Dict, Optional, Sequence

import numpy as np

TOP_CAM = {
    "name": "g1_top_cam",
    "added": True,
    "label": "ADDED sensor (simulation): RGB-D camera on top of the G1 head; not on the stock G1 (head D435 + MID-360 only)",
    "parent_link": "torso_link",                 # the head is rigid on the torso in the G1 model
    "xyz_parent_m": (0.03, 0.0, 0.55),           # head top is at torso z 0.487 m (asset bounds); 6 cm above it
    "pitch_down_deg": 35.0,                      # optical axis below horizontal
    "width": 640, "height": 480, "hfov_deg": 100.0,
    "clip_m": (0.10, 12.0),
    "rate_hz": 5.0,
    "depth_units": "metres, float32, distance to the image plane along the optical axis; 0 or non-finite = no return",
    "optical_frame": "x right, y down, z forward (OpenCV)",
}
SECTOR_DEG = 30.0
FLOOR_Z_M = 0.08                 # returns below this height above the floor are floor
TOP_Z_M = 1.80                   # returns above this are not obstacles to the G1 base / arms
OBS_MAX_AGE_S = 0.5              # default freshness bound for motion decisions (consumers may be stricter)


def intrinsics(spec: Dict = TOP_CAM) -> np.ndarray:
    W, H = int(spec["width"]), int(spec["height"])
    fx = (W / 2.0) / math.tan(math.radians(spec["hfov_deg"]) / 2.0)
    return np.array([[fx, 0.0, W / 2.0], [0.0, fx, H / 2.0], [0.0, 0.0, 1.0]])


def vfov_deg(spec: Dict = TOP_CAM) -> float:
    K = intrinsics(spec)
    return math.degrees(2 * math.atan((spec["height"] / 2.0) / K[1, 1]))


def T_parent_optical(spec: Dict = TOP_CAM) -> np.ndarray:
    """Optical frame (x right, y down, z forward) in the parent link (x forward, y left, z up), pitched down."""
    p = math.radians(spec["pitch_down_deg"])
    fwd = np.array([math.cos(p), 0.0, -math.sin(p)]); right = np.array([0.0, -1.0, 0.0]); down = np.cross(fwd, right)
    T = np.eye(4); T[:3, :3] = np.column_stack([right, down, fwd]); T[:3, 3] = spec["xyz_parent_m"]
    return T


def T_parent_usdcam(spec: Dict = TOP_CAM) -> np.ndarray:
    """USD camera frame (looks along -Z, +Y up) in the parent link; same pose as the optical frame."""
    T = T_parent_optical(spec).copy(); T[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0]); return T


def depth_points(depth: np.ndarray, K: np.ndarray, stride: int = 4, rng=(0.15, 12.0)) -> np.ndarray:
    """Optical-frame points from a depth image (metres to the image plane)."""
    d = np.asarray(depth, float)[::stride, ::stride]
    v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]]; u = u * stride + 0.5; v = v * stride + 0.5
    ok = np.isfinite(d) & (d > rng[0]) & (d < rng[1])
    z = d[ok]
    return np.stack([(u[ok] - K[0, 2]) / K[0, 0] * z, (v[ok] - K[1, 2]) / K[1, 1] * z, z], 1)


def sectors(points_base: Sequence[np.ndarray], max_range: float = 8.0, sector_deg: float = SECTOR_DEG) -> list:
    """Per-bearing summary in the robot base frame (x forward, y left, z up from the floor). For each sector: the nearest
    obstacle return (floor < FLOOR_Z_M and returns above TOP_Z_M excluded), how far the floor itself was observed (evidence of
    free floor), and what bounds the sector ('return', 'observed_floor_end' or 'unobserved'). Measurement only: no ranking."""
    P = np.vstack([p for p in points_base if p is not None and len(p)]) if any(p is not None and len(p) for p in points_base) else np.zeros((0, 3))
    out = []
    n = int(round(360.0 / sector_deg))
    if len(P):
        r = np.hypot(P[:, 0], P[:, 1]); b = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
        keep = (r > 0.05) & (r < max_range)
        P, r, b = P[keep], r[keep], b[keep]
    for i in range(n):
        c = -180.0 + (i + 0.5) * sector_deg
        if len(P):
            m = ((b - c + 180.0) % 360.0 - 180.0) >= -sector_deg / 2
            m &= ((b - c + 180.0) % 360.0 - 180.0) < sector_deg / 2
            obst = m & (P[:, 2] >= FLOOR_Z_M) & (P[:, 2] <= TOP_Z_M)
            flo = m & (P[:, 2] < FLOOR_Z_M)
            nearest = float(r[obst].min()) if obst.any() else None
            floor_to = float(np.percentile(r[flo], 95)) if flo.sum() >= 5 else None
            n_pts = int(m.sum())
        else:
            nearest, floor_to, n_pts = None, None, 0
        bound = "return" if nearest is not None else ("observed_floor_end" if floor_to is not None else "unobserved")
        out.append({"bearing_deg": round(c, 1), "nearest_return_m": None if nearest is None else round(nearest, 3),
                    "floor_observed_to_m": None if floor_to is None else round(floor_to, 3), "bounded_by": bound, "points": n_pts})
    return out


def build_observation(frame: Dict, now_wall: Optional[float] = None, max_age_s: float = OBS_MAX_AGE_S, perception: Optional[Dict] = None) -> Dict:
    """frame (from the body): frame_id, t_sim, t_wall, rgb (HxWx3 uint8) and depth (HxW float32) captured on the SAME render
    step, K, T_base_cam (optical, from the robot's own joint encoders), pose_est {x, y, yaw_deg, sigma_xy_m, sigma_yaw_deg,
    t_sim, source}, lidar {xyz_base (N,3) in the base frame, t_sim, frame_id} or None, base_height_m (pelvis above the floor,
    from leg FK). Returns the observation dict (no file paths; the bridge adds them)."""
    now = time.time() if now_wall is None else float(now_wall)
    if not frame:
        return {"status": "missing", "why": "no top-camera frame captured yet", "sensor": TOP_CAM["name"], "added_sensor": True}
    why = []
    rgb, depth = frame.get("rgb"), frame.get("depth")
    if rgb is None or depth is None:
        why.append("RGB or depth image missing")
    elif tuple(np.shape(rgb)[:2]) != tuple(np.shape(depth)[:2]):
        why.append(f"RGB {np.shape(rgb)[:2]} and depth {np.shape(depth)[:2]} sizes differ")
    if frame.get("rgb_frame_id") is not None and frame.get("rgb_frame_id") != frame.get("frame_id"):
        why.append("RGB and depth come from different frames")
    age = now - float(frame.get("t_wall") or 0.0)
    if age > max_age_s:
        why.append(f"frame is {age:.2f} s old (> {max_age_s} s)")
    if frame.get("t_wall") and age < -0.05:
        why.append("frame timestamp is in the future")
    pe = frame.get("pose_est") or {}
    if not pe or not all(np.isfinite([pe.get("x", np.nan), pe.get("y", np.nan), pe.get("yaw_deg", np.nan)])):
        why.append("own pose estimate missing or not finite")
    status = "ok" if not why else ("stale" if any("old" in w for w in why) and len(why) == 1 else "invalid")
    K = np.asarray(frame.get("K", intrinsics()), float)
    obs = {"status": status, "why": why or None, "sensor": TOP_CAM["name"], "added_sensor": True, "label": TOP_CAM["label"],
           "frame_id": frame.get("frame_id"), "t_sim": frame.get("t_sim"), "t_wall": frame.get("t_wall"), "age_s": round(age, 3),
           "max_age_s": max_age_s,
           "intrinsics": {"K": np.round(K, 4).tolist(), "width": int(np.shape(depth)[1]) if depth is not None else None,
                          "height": int(np.shape(depth)[0]) if depth is not None else None, "hfov_deg": TOP_CAM["hfov_deg"],
                          "vfov_deg": round(vfov_deg(), 2), "model": "pinhole, no distortion (simulated)"},
           "mount": {"parent_link": TOP_CAM["parent_link"], "xyz_parent_m": list(TOP_CAM["xyz_parent_m"]),
                     "pitch_down_deg": TOP_CAM["pitch_down_deg"], "T_parent_optical": np.round(T_parent_optical(), 6).tolist(),
                     "T_base_optical": None if frame.get("T_base_cam") is None else np.round(np.asarray(frame["T_base_cam"], float), 6).tolist(),
                     "optical_frame": TOP_CAM["optical_frame"]},
           "depth_units": TOP_CAM["depth_units"],
           "pose_est": pe or None,
           "provenance": {"camera": "Isaac RTX render of the added g1_top_cam (rgb + distance_to_image_plane on one render product)",
                          "lidar": "MID-360 RTX lidar (stock sensor)" if frame.get("lidar") else None,
                          "pose": pe.get("source") or "leg-inertial odometry + joint encoders (own sensors)",
                          "simulator_truth_used": False}}
    obs["people"], obs["tables"] = _semantic(perception, "people", pe), _semantic(perception, "tables", pe)
    if status != "ok":
        obs["sectors"] = None                           # no free-space claims from a frame that is stale, invalid or missing
        obs["people"] = {"status": "unknown", "why": "frame not ok: " + "; ".join(why)}
        obs["tables"] = {"status": "unknown", "why": "frame not ok: " + "; ".join(why)}
        return obs
    T = np.asarray(frame["T_base_cam"], float); zb = float(frame.get("base_height_m") or 0.0)
    pc = depth_points(depth, K); pb = (T[:3, :3] @ pc.T).T + T[:3, 3]; pb[:, 2] += zb
    pts = [pb]
    lid = frame.get("lidar") or {}
    lid_age = None
    if lid.get("xyz_base") is not None:
        lid_age = float(frame.get("t_sim") or 0.0) - float(lid.get("t_sim") or 0.0)
        if 0.0 <= lid_age <= max_age_s:
            pl = np.asarray(lid["xyz_base"], float).copy(); pl[:, 2] += zb; pts.append(pl)
    obs["lidar"] = None if not lid else {"frame_id": lid.get("frame_id"), "t_sim": lid.get("t_sim"), "age_vs_camera_s": None if lid_age is None else round(lid_age, 3),
                                         "used": lid_age is not None and 0.0 <= lid_age <= max_age_s, "points": 0 if lid.get("xyz_base") is None else int(len(lid["xyz_base"]))}
    obs["sectors"] = sectors(pts)
    obs["sector_frame"] = "robot base (x forward, y left, z up from the floor), bearings in degrees, counter-clockwise from forward"
    return obs


def _semantic(perception: Optional[Dict], key: str, pose_est: Optional[Dict] = None) -> Dict:
    """people / tables of THIS frame from the perception worker; explicit 'pending' / 'unavailable' otherwise (never an empty
    list standing in for unknown). A segmented frame with nobody in it is {'status': 'ok', 'items': []}."""
    if perception is None:
        return {"status": "unavailable", "why": "no perception worker on this executor"}
    if perception.get("status") != "ok":
        return {"status": perception.get("status", "unknown"), "why": perception.get("why")}
    sec = dict(perception.get(key) or {"status": "unknown", "why": "no " + key + " in the perception result"})
    sec.update({"segmenter": perception.get("segmenter"), "latency_s": perception.get("latency_s"), "frame_id": perception.get("frame_id"),
                "source": "SAM 3 masks on this frame's RGB + this frame's depth (team perception path, crossbot.perception.sam3_client)"})
    if key == "tables" and sec.get("status") == "ok":
        from crossbot.robots.g1.top_perception import PLACE_STANDOFF_M, team_tables
        sec["detail"] = sec.pop("items", [])
        sec["items"] = team_tables(sec["detail"], pose_est, perception.get("frame_id"))
        sec["place_standoff_m"] = PLACE_STANDOFF_M
        sec["place_standoff_source"] = "delivery_stance.STANCE_D: pelvis to table edge, validated pickup stance mirrored for placement"
    if key == "people" and sec.get("status") == "ok":
        sec["range_note"] = "range_m/bearing_deg: median of the visible body surface (about one body radius nearer than the centre); nearest_point_m for clearance"
    return sec


def check_fresh(obs: Optional[Dict], now_wall: Optional[float] = None, max_age_s: float = OBS_MAX_AGE_S, frame_id=None,
                require_people: bool = False) -> Optional[str]:
    """For consumers (safety, Cosmos check): None if the observation may support a motion decision now, else the reason to
    refuse. Missing, stale, invalid, or a different frame than the one the decision cites all refuse; there is no fallback."""
    now = time.time() if now_wall is None else float(now_wall)
    if not obs:
        return "no top-camera observation"
    if obs.get("status") != "ok":
        return f"top-camera observation {obs.get('status')}: {obs.get('why')}"
    if obs.get("t_wall") is None or now - float(obs["t_wall"]) > max_age_s:
        return f"top-camera observation older than {max_age_s} s"
    if frame_id is not None and obs.get("frame_id") != frame_id:
        return f"decision cites frame {frame_id}, latest is {obs.get('frame_id')}"
    if not (obs.get("rgb") or {}).get("path"):
        return "no RGB frame file for this observation"
    if require_people and (obs.get("people") or {}).get("status") != "ok":
        return f"people for frame {obs.get('frame_id')} are {(obs.get('people') or {}).get('status')}: {(obs.get('people') or {}).get('why')}"
    return None


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()
