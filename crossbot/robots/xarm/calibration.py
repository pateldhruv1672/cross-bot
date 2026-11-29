"""xArm station calibration from the robot's own cameras (F8-8, Dhruv 2026-11-29 13:50: use the bird-eye and wrist cameras
together). Pure numpy; no simulator access.

Reference: the bird-eye camera (fixed, declared mount) solves the existing fixed ArUco tags: tag 2 beside the handover coaster
and tags 0/1 on the machine top (crossbot.perception.fiducials). Each arm then looks at the same tags with its wrist camera from
2-3 poses; the wrist camera pose comes from the arm's joint FK times the camera mount. If the arm's FK frame is off (base
mount, kinematics, mount offset), the wrist-solved tags are off by the same error. A 2D rigid fit about the arm base,
    bird_eye ~= base + R(yaw) (wrist_fk - base) + t,
over every tag corner of every view gives the per-arm correction (yaw, t) and the fit residual. Applied to positions that
come from that arm's FK (its TCP, its wrist camera), it puts them in the bird-eye frame; its inverse turns a station-frame
target into the FK-frame goal the planner needs. Height is not fitted (tags are solved on their known support planes); the
per-view PnP camera offset is reported for z as a diagnostic only."""
from __future__ import annotations
import math
from typing import Dict, List, Optional, Sequence
import numpy as np


def tag_corners(T_world_tag, size: float) -> np.ndarray:
    """World corners (4x3) of a square marker of edge `size` with pose T_world_tag (marker frame: x right, y up, z out)."""
    s = float(size) / 2; T = np.asarray(T_world_tag, float)
    P = np.array([[-s, s, 0, 1], [s, s, 0, 1], [s, -s, 0, 1], [-s, -s, 0, 1]], float)
    return (T @ P.T).T[:, :3]


def fit_rigid2d(src: np.ndarray, dst: np.ndarray, center: Sequence[float], fit_yaw: bool = True) -> Dict:
    """Least-squares 2D rigid transform dst ~= c + R (src - c) + t (rotation about c). fit_yaw False: translation only.
    Returns yaw (deg), t (m), residuals."""
    src = np.asarray(src, float)[:, :2]; dst = np.asarray(dst, float)[:, :2]; c = np.asarray(center, float)[:2]
    if len(src) < 2:
        raise ValueError("need at least 2 points")
    a = src - c; b = dst - c; am = a.mean(0); bm = b.mean(0); A = a - am; B = b - bm
    H = A.T @ B; yaw = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1]) if fit_yaw else 0.0
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    t = bm - R @ am
    res = np.linalg.norm((A @ R.T + am @ R.T + t) - b, axis=1)
    return {"yaw_deg": math.degrees(yaw), "t_m": t.tolist(), "center": c.tolist(), "rms_m": float(np.sqrt(np.mean(res ** 2))),
            "max_m": float(res.max()), "n_points": int(len(src)), "residuals_m": res.tolist()}


def _R(yaw_deg):
    y = math.radians(float(yaw_deg)); return np.array([[math.cos(y), -math.sin(y)], [math.sin(y), math.cos(y)]])


def apply(cal: Optional[Dict], p) -> np.ndarray:
    """FK-frame point -> station (bird-eye) frame. cal None -> unchanged."""
    p = np.asarray(p, float).copy()
    if not cal:
        return p
    c = np.asarray(cal["center"], float); p[:2] = c + _R(cal["yaw_deg"]) @ (p[:2] - c) + np.asarray(cal["t_m"], float)
    return p


def inverse(cal: Optional[Dict], p) -> np.ndarray:
    """Station-frame point -> FK-frame goal (what the planner must be asked for so the arm really reaches p)."""
    p = np.asarray(p, float).copy()
    if not cal:
        return p
    c = np.asarray(cal["center"], float); p[:2] = c + _R(cal["yaw_deg"]).T @ (p[:2] - np.asarray(cal["t_m"], float) - c)
    return p


def rotate_vec(cal: Optional[Dict], v, inv: bool = False) -> np.ndarray:
    v = np.asarray(v, float).copy()
    if cal:
        R = _R(cal["yaw_deg"]); v[:2] = (R.T if inv else R) @ v[:2]
    return v


def quat_yaw(q_wxyz, yaw_deg: float) -> List[float]:
    """World-frame yaw rotation applied to a wxyz quaternion: qz(yaw) * q."""
    h = math.radians(float(yaw_deg)) / 2; a = np.array([math.cos(h), 0.0, 0.0, math.sin(h)]); b = np.asarray(q_wxyz, float)
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def apply_T(cal: Optional[Dict], T) -> np.ndarray:
    """FK-frame 4x4 pose -> station frame (position by apply(), orientation pre-rotated by the fitted yaw)."""
    T = np.asarray(T, float).copy()
    if not cal:
        return T
    T[:3, 3] = apply(cal, T[:3, 3]); Rz = np.eye(3); Rz[:2, :2] = _R(cal["yaw_deg"]); T[:3, :3] = Rz @ T[:3, :3]
    return T


def solve_arm(be_tags: Dict[int, np.ndarray], views: Sequence[Dict], sizes: Dict[int, float], base_xy: Sequence[float],
              min_points: int = 8, min_yaw_span_m: float = 0.15) -> Dict:
    """be_tags: {tag id: T_world_tag from the bird-eye}. views: [{"name", "T_fk_cam", "dets": [{"id", "T_world_tag" (solved
    with T_fk_cam), "T_world_tag_pnp" (optional)}]}]. Returns the fit plus per-tag / per-view diagnostics, or {"ok": False}."""
    src, dst, lab = [], [], []
    per_view = []
    for v in views:
        used = []
        for d in v.get("dets") or []:
            i = int(d["id"])
            if i not in be_tags or i not in sizes:
                continue
            cw = tag_corners(d["T_world_tag"], sizes[i]); cb = tag_corners(be_tags[i], sizes[i])
            src += list(cw); dst += list(cb); lab += [(v.get("name"), i)] * 4; used.append(i)
            # camera pose solved from the bird-eye tag and the wrist PnP (diagnostic; includes height)
            if d.get("T_world_tag_pnp") is not None and v.get("T_fk_cam") is not None:
                T_cam_tag = np.linalg.inv(np.asarray(v["T_fk_cam"], float)) @ np.asarray(d["T_world_tag_pnp"], float)
                T_cam_solved = np.asarray(be_tags[i], float) @ np.linalg.inv(T_cam_tag)
                dp = T_cam_solved[:3, 3] - np.asarray(v["T_fk_cam"], float)[:3, 3]
                Rr = T_cam_solved[:3, :3] @ np.asarray(v["T_fk_cam"], float)[:3, :3].T
                per_view.append({"view": v.get("name"), "tag": i, "cam_offset_mm": [round(float(x) * 1e3, 1) for x in dp],
                                 "cam_yaw_deg": round(math.degrees(math.atan2(Rr[1, 0], Rr[0, 0])), 2)})
        v["used_tags"] = used
    if len(src) < min_points:
        return {"ok": False, "why": "only %d tag corners seen by this arm's wrist camera (need %d)" % (len(src), min_points),
                "views": [{"name": v.get("name"), "tags": v.get("used_tags")} for v in views]}
    # yaw about the arm base needs tags spread apart: from one 50 mm tag a 0.3 deg bird-eye yaw noise is 3 mm at 0.5 m
    tag_xy = {i: np.asarray(be_tags[i], float)[:2, 3] for (_, i) in lab}
    span = max((float(np.linalg.norm(tag_xy[a_] - tag_xy[b_])) for a_ in tag_xy for b_ in tag_xy), default=0.0)
    fit_yaw = span >= min_yaw_span_m
    f = fit_rigid2d(np.array(src), np.array(dst), base_xy, fit_yaw=fit_yaw)
    by_tag: Dict[str, List[float]] = {}
    for (vn, i), r in zip(lab, f["residuals_m"]):
        by_tag.setdefault(str(i), []).append(r)
    raw = np.linalg.norm(np.array(src)[:, :2] - np.array(dst)[:, :2], axis=1)
    out = {"ok": True, "yaw_deg": round(f["yaw_deg"], 3), "t_m": [round(float(x), 5) for x in f["t_m"]], "center": [round(float(x), 4) for x in f["center"]],
           "residual_rms_m": round(f["rms_m"], 5), "residual_max_m": round(f["max_m"], 5), "n_points": f["n_points"], "n_views": len(views),
           "raw_offset_mean_mm": round(float(raw.mean()) * 1e3, 2), "residual_by_tag_mm": {k: round(float(np.sqrt(np.mean(np.square(v)))) * 1e3, 2) for k, v in by_tag.items()},
           "views": [{"name": v.get("name"), "tags": v.get("used_tags")} for v in views], "camera_pose_check": per_view,
           "yaw_fitted": fit_yaw, "tag_span_m": round(span, 3), "model": "rotation about the arm base + translation" if fit_yaw else "translation only (tags seen by this arm span < %.2f m)" % min_yaw_span_m,
           "height": "not fitted (tags solved on their known support planes); camera_pose_check carries the PnP height offset per view"}
    pz = [pv["cam_offset_mm"][2] for pv in per_view]
    if pz:
        out["pnp_dz_mean_mm"] = round(float(np.mean(pz)), 1)
    return out
