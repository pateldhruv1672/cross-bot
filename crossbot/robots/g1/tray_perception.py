"""Tray and cup state from the G1 head D435i: SAM 3 masks + colour-aligned depth -> tray frame, tilt and cups.

Everything here is geometry on perceived data (numpy only, no simulator state):
- estimate_tray_pose: back-projected tray-mask points (in torso_link, via the camera's static mount extrinsic) ->
  T_torso_tray with the tray frame of tray.TraySpec (floor-underside centre, x forward, y along the long side, z up).
  Dominant plane = tray floor top (RANSAC), floor underside = plane - bottom thickness; orientation and centre from the
  minimum-area rectangle of the in-plane footprint (rim tops included), long side -> y. A footprint shorter than the
  spec on an axis (occlusion, cropping) is flagged and that axis' centre falls back to the visible-edge side.
- tray_state: perceived tray tilt in the world (gravity) frame and cup presence (cup-mask centroids inside the tray
  footprint, above its floor).
Measurement only; callers report perceived-vs-privileged error separately from task success."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from crossbot.perception.geometry import backproject, erode, transform_points
from crossbot.perception.types import CameraIntrinsics

from .tray import TraySpec


@dataclass
class TrayEstimate:
    T: np.ndarray                     # 4x4 tray frame in the frame of the input points
    n_points: int
    n_floor: int
    plane_rms_m: float
    footprint_m: tuple                # measured (x, y) extent of the visible footprint
    partial: Dict[str, bool] = field(default_factory=dict)   # axis -> footprint shorter than spec (occluded/cropped)
    rim_check_m: Optional[float] = None   # rim-top height above the floor top (spec: height - bottom)
    resolved_by_prior: Dict[str, bool] = field(default_factory=dict)   # partial axis whose kept edge the prior chose

    def to_json(self):
        return {"T": np.round(self.T, 5).tolist(), "n_points": self.n_points, "n_floor": self.n_floor,
                "plane_rms_m": round(self.plane_rms_m, 5), "footprint_m": [round(v, 4) for v in self.footprint_m],
                "partial": self.partial, "resolved_by_prior": self.resolved_by_prior,
                "rim_check_m": None if self.rim_check_m is None else round(self.rim_check_m, 4)}


def mask_points(depth_m, K: CameraIntrinsics, mask, T_frame_optical, erode_px: int = 2, max_m: float = 3.0):
    """Mask pixels with valid depth -> points in the target frame (T_frame_optical maps optical -> frame)."""
    m = erode(mask, erode_px) if erode_px else np.asarray(mask, bool)
    z = np.asarray(depth_m, float).copy()
    z[(z > max_m)] = 0.0
    P, _, _ = backproject(z, K, m)
    return transform_points(T_frame_optical, P) if len(P) else P


def fit_plane_ransac(P, up=np.array([0.0, 0.0, 1.0]), iters: int = 300, tol: float = 0.004, min_up: float = 0.8, seed: int = 0):
    """Plane with the most inliers among those whose normal is within acos(min_up) of `up`. Returns (n, d, inliers)
    with n . p + d = 0, n pointing along `up`."""
    rng = np.random.default_rng(seed)
    best = (None, None, np.zeros(len(P), bool))
    if len(P) < 3:
        return best
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        if n @ up < 0:
            n = -n
        if n @ up < min_up:
            continue
        d = -n @ a
        inl = np.abs(P @ n + d) < tol
        if inl.sum() > best[2].sum():
            best = (n, d, inl)
    n, d, inl = best
    if n is None:
        return best
    # least-squares refinement on the inliers
    Q = P[inl]; c = Q.mean(0)
    # 3x3 scatter eigen-decomposition: a full SVD of (N,3) would allocate an N x N matrix (~25 GB at 46k points)
    w, V = np.linalg.eigh((Q - c).T @ (Q - c))
    n = V[:, 0] if V[:, 0] @ up > 0 else -V[:, 0]
    d = -n @ c
    inl = np.abs(P @ n + d) < tol
    return n, d, inl


def _hull(pts):
    pts = np.unique(np.round(pts, 5), axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in pts[::-1]:
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return np.array(lo[:-1] + hi[:-1])


def min_area_rect(pts2):
    """(centre, unit axis u, half extents (along u, along v)) of the minimum-area enclosing rectangle."""
    H = _hull(pts2)
    best = None
    for i in range(len(H)):
        e = H[(i + 1) % len(H)] - H[i]
        ne = np.linalg.norm(e)
        if ne < 1e-9:
            continue
        u = e / ne; v = np.array([-u[1], u[0]])
        a, b = H @ u, H @ v
        area = (a.max() - a.min()) * (b.max() - b.min())
        if best is None or area < best[0]:
            best = (area, u, v, (a.min(), a.max()), (b.min(), b.max()))
    _, u, v, (a0, a1), (b0, b1) = best
    c = u * (a0 + a1) / 2 + v * (b0 + b1) / 2
    return c, u, v, ((a1 - a0) / 2, (b1 - b0) / 2), (a0, a1, b0, b1)


def estimate_tray_pose(P, spec: TraySpec = TraySpec(), up=np.array([0.0, 0.0, 1.0]), forward=np.array([1.0, 0.0, 0.0]),
                       prior: Optional[np.ndarray] = None, partial_tol: float = 0.02) -> Optional[TrayEstimate]:
    """Tray frame from tray-mask points P (N,3) in a frame where `up` is roughly gravity-up and `forward` points from
    the robot to the tray. `prior` (4x4) resolves which visible edge to trust on a partially seen axis."""
    P = np.asarray(P, float)
    if len(P) < 200:
        return None
    n, d, inl = fit_plane_ransac(P, up)
    if n is None or inl.sum() < 100:
        return None
    h = P @ n + d                                   # height above the floor top
    rms = float(np.sqrt(np.mean(h[inl] ** 2)))
    keep = (h > -0.01) & (h < spec.height - spec.bottom + 0.012)   # floor .. rim top (drops cups above the rim)
    rim = h[(h > 0.02) & keep]
    rim_top = float(np.percentile(rim, 95)) if len(rim) > 30 else None
    # in-plane 2D coordinates
    e1 = forward - (forward @ n) * n; e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    Q = P[keep]; o = -d * n                          # a point on the plane
    q2 = np.stack([(Q - o) @ e1, (Q - o) @ e2], 1)
    c2, u, v, (hu, hv), (a0, a1, b0, b1) = min_area_rect(q2)
    # long side -> tray y; x points away from the robot (+e1), y = n x x (robot left), right-handed with z = n
    x2 = v if hu > hv else u
    if x2[0] < 0:
        x2 = -x2
    y2 = np.array([-x2[1], x2[0]])
    ax, ay = q2 @ x2, q2 @ y2
    xlim, ylim = (float(ax.min()), float(ax.max())), (float(ay.min()), float(ay.max()))
    hx, hy = (xlim[1] - xlim[0]) / 2, (ylim[1] - ylim[0]) / 2
    cx_r, cy_r = (xlim[0] + xlim[1]) / 2, (ylim[0] + ylim[1]) / 2
    partial = {"x": bool(2 * hx < spec.depth_x - partial_tol), "y": bool(2 * hy < spec.length_y - partial_tol)}
    # partially seen axis: keep the edge closer to the prior (else the edge nearer the robot for x, both for y)
    if partial["x"]:
        if prior is not None:
            px = (prior[:3, 3] - o) @ (e1 * x2[0] + e2 * x2[1])
            cx_r = xlim[0] + spec.depth_x / 2 if abs(xlim[0] + spec.depth_x / 2 - px) < abs(xlim[1] - spec.depth_x / 2 - px) else xlim[1] - spec.depth_x / 2
        else:
            cx_r = xlim[0] + spec.depth_x / 2     # near edge is visible from the head camera
    if partial["y"] and prior is not None:
        py = (prior[:3, 3] - o) @ (e1 * y2[0] + e2 * y2[1])
        cy_r = ylim[0] + spec.length_y / 2 if abs(ylim[0] + spec.length_y / 2 - py) < abs(ylim[1] - spec.length_y / 2 - py) else ylim[1] - spec.length_y / 2
    xa = e1 * x2[0] + e2 * x2[1]
    ya = e1 * y2[0] + e2 * y2[1]
    za = np.cross(xa, ya)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = xa, ya, za
    T[:3, 3] = o + xa * cx_r + ya * cy_r - n * spec.bottom      # floor top -> floor underside
    resolved = {a: bool(partial[a] and prior is not None) for a in ("x", "y")}
    return TrayEstimate(T, int(len(P)), int(inl.sum()), rms, (2 * hx, 2 * hy), partial,
                        None if rim_top is None else rim_top, resolved)


def mask_border(mask, margin_px: int = 2) -> Dict[str, bool]:
    """Which image borders the mask touches (within margin_px): a touched border means the object may be cut there."""
    m = np.asarray(mask, bool)
    if not m.any():
        return {"top": False, "bottom": False, "left": False, "right": False}
    k = max(1, int(margin_px))
    return {"top": bool(m[:k].any()), "bottom": bool(m[-k:].any()), "left": bool(m[:, :k].any()), "right": bool(m[:, -k:].any())}


def mask_iou(a, b) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def tilt_deg(T_world_tray) -> float:
    z = np.asarray(T_world_tray, float)[:3, 2]
    return math.degrees(math.acos(max(-1.0, min(1.0, z[2] / np.linalg.norm(z)))))


def roll_pitch(T_world_tray):
    """Tray tilt as (roll about tray x, pitch about tray y) in radians, gravity frame."""
    R = np.asarray(T_world_tray, float)[:3, :3]
    zt = R.T @ np.array([0.0, 0.0, 1.0])      # world up in the tray frame
    return math.atan2(zt[1], zt[2]), math.atan2(-zt[0], zt[2])


def cups_on_tray(cup_points: Sequence[np.ndarray], T_frame_tray, spec: TraySpec = TraySpec(), margin: float = 0.01,
                 min_points: int = 30) -> List[dict]:
    """Each cup mask's points (same frame as T_frame_tray) -> centroid in the tray frame and whether it is on the tray."""
    Ti = np.linalg.inv(np.asarray(T_frame_tray, float))
    out = []
    for pts in cup_points:
        pts = np.asarray(pts, float)
        if len(pts) < min_points:
            out.append({"n": int(len(pts)), "on_tray": False, "reason": "too_few_points"}); continue
        c = transform_points(Ti, np.median(pts, 0))[0]
        on = bool(abs(c[0]) < spec.depth_x / 2 + margin and abs(c[1]) < spec.length_y / 2 + margin
                  and spec.bottom - margin < c[2] < 0.20)
        out.append({"n": int(len(pts)), "centroid_tray": np.round(c, 4).tolist(), "on_tray": on})
    return out


def pose_error(T_est, T_ref) -> dict:
    """Position error (m, and per axis in the reference tray frame), yaw and tilt-axis angle errors (deg)."""
    T_est, T_ref = np.asarray(T_est, float), np.asarray(T_ref, float)
    dp = T_est[:3, 3] - T_ref[:3, 3]
    dR = T_ref[:3, :3].T @ T_est[:3, :3]
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2))))
    yaw = math.degrees(math.atan2(dR[1, 0], dR[0, 0]))
    zang = math.degrees(math.acos(max(-1.0, min(1.0, T_est[:3, 2] @ T_ref[:3, 2]))))
    return {"pos_m": float(np.linalg.norm(dp)), "pos_tray_m": np.round(T_ref[:3, :3].T @ dp, 4).tolist(),
            "rot_deg": ang, "yaw_deg": yaw, "normal_deg": zang}
