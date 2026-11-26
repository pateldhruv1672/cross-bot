"""Tray tilt from the G1 head D435i, and its fusion with the hand-FK tilt.

Inputs are the robot's own signals only: colour-aligned depth + RGB, the colour intrinsics, the head camera pose from
forward kinematics (torso_link -> d435_link mount, waist joints, IMU orientation of the pelvis), and a predicted tray
footprint from the hand FK. Simulator ground truth is never an input; callers may log it next to the estimate for scoring.

Pipeline per frame: predicted tray footprint (projected into the image, dilated) [optionally intersected with a SAM 3
tray mask or a tray-colour mask] -> valid depth -> back-projection to torso_link -> RANSAC plane with a gravity prior +
least-squares refinement -> points above the plane (mugs, rims) and below it are outliers -> tray normal -> roll/pitch.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# colour optical frame (+Z forward, +Y down) in d435_link (x forward, y left, z up)
R_LINK_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def head_camera_fk(model, waist_q: dict, pelvis_quat_xyzw, optical_offset_link=(0.0, 0.0, 0.0)):
    """(T_torso_optical, R_world_torso) from the URDF mount, waist joint angles and the pelvis IMU orientation."""
    T_tl = np.asarray(model.transform("torso_link", "d435_link", {}), float)
    T_lo = np.eye(4); T_lo[:3, :3] = R_LINK_OPTICAL; T_lo[:3, 3] = optical_offset_link
    T_pt = np.asarray(model.transform("pelvis", "torso_link", waist_q), float)
    R_wt = quat_xyzw_to_R(pelvis_quat_xyzw) @ T_pt[:3, :3]
    return T_tl @ T_lo, R_wt


def tilt_xy_from_normal(n) -> np.ndarray:
    """(rx, ry): rotations about the frame's x and y axes that take +z to the unit normal n (exact for single-axis tilt)."""
    n = np.asarray(n, float); n = n / np.linalg.norm(n)
    return np.array([math.atan2(-n[1], n[2]), math.atan2(n[0], n[2])])


def heading_frame(R_world_torso) -> np.ndarray:
    """Gravity-aligned frame with the torso's heading: z up, x = torso forward projected on the ground plane."""
    f = np.asarray(R_world_torso, float)[:, 0].copy(); f[2] = 0.0
    f = f / (np.linalg.norm(f) or 1.0)
    z = np.array([0.0, 0.0, 1.0]); y = np.cross(z, f)
    return np.column_stack([f, y, z])                       # world <- heading


def footprint_mask(K, T_torso_optical, T_torso_tray_pred, half_x: float, half_y: float, top_z: float,
                   wh, margin: float = 0.03) -> np.ndarray:
    """Pixels inside the projected (dilated) tray rectangle at the tray-top height. Convex quad test, numpy only."""
    w, h = int(wh[0]), int(wh[1])
    hx, hy = half_x + margin, half_y + margin
    C = np.array([[hx, hy, top_z, 1], [-hx, hy, top_z, 1], [-hx, -hy, top_z, 1], [hx, -hy, top_z, 1]], float).T
    Po = np.linalg.inv(T_torso_optical) @ np.asarray(T_torso_tray_pred, float) @ C
    if np.any(Po[2] <= 0.05):
        return np.zeros((h, w), bool)
    u = K[0, 0] * Po[0] / Po[2] + K[0, 2]; v = K[1, 1] * Po[1] / Po[2] + K[1, 2]
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    sgn = None; inside = np.ones((h, w), bool)
    for i in range(4):
        x0, y0, x1, y1 = u[i], v[i], u[(i + 1) % 4], v[(i + 1) % 4]
        cr = (x1 - x0) * (vv - y0) - (y1 - y0) * (uu - x0)
        s = np.sign((x1 - x0) * (v[(i + 2) % 4] - y0) - (y1 - y0) * (u[(i + 2) % 4] - x0))
        inside &= (cr * s) >= 0
    return inside


def tray_colour_mask(rgb, min_rg: float = 1.08, min_sat: float = 0.12) -> np.ndarray:
    """Optional fallback colour cue for the wooden tray: warm (R > G > B), moderately saturated, not near-white."""
    x = np.asarray(rgb, float)[..., :3] / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    return (r > g * min_rg) & (g >= b) & (sat > min_sat) & (mx < 0.97)


def backproject(depth_m, K, mask, T_frame_optical, max_m: float = 2.0, stride: int = 2) -> np.ndarray:
    z = np.asarray(depth_m, float)[::stride, ::stride]
    m = np.asarray(mask, bool)[::stride, ::stride] & np.isfinite(z) & (z > 0.1) & (z < max_m)
    vv, uu = np.nonzero(m)
    vv = vv * stride; uu = uu * stride; zz = z[m]
    P = np.stack([(uu - K[0, 2]) * zz / K[0, 0], (vv - K[1, 2]) * zz / K[1, 1], zz, np.ones_like(zz)])
    return (np.asarray(T_frame_optical, float) @ P)[:3].T


def fit_plane(P, up, iters: int = 200, tol: float = 0.004, min_up: float = 0.85, seed: int = 0):
    """RANSAC (gravity-prior normals only) + least squares on the inliers. Returns (n, d, inlier mask, rms) or None."""
    P = np.asarray(P, float)
    if len(P) < 50:
        return None
    up = np.asarray(up, float) / np.linalg.norm(up)
    rng = np.random.default_rng(seed)
    best_n, best_d, best_c = None, None, -1
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        if n @ up < 0:
            n = -n
        if n @ up < min_up:
            continue
        d = -n @ a
        cnt = int((np.abs(P @ n + d) < tol).sum())
        if cnt > best_c:
            best_n, best_d, best_c = n, d, cnt
    if best_n is None:
        return None
    n, d = best_n, best_d
    for _ in range(2):                                      # least-squares refinement on the inliers
        inl = np.abs(P @ n + d) < tol
        if inl.sum() < 3:
            return None
        Q = P[inl]; c = Q.mean(0)
        w, V = np.linalg.eigh((Q - c).T @ (Q - c))
        n = V[:, 0] if V[:, 0] @ up > 0 else -V[:, 0]
        d = -n @ c
    r = P @ n + d
    inl = np.abs(r) < tol
    return n, d, inl, float(np.sqrt(np.mean(r[inl] ** 2)))


@dataclass
class CameraTilt:
    stamp_s: float
    ok: bool
    normal_torso: Optional[np.ndarray] = None
    rp_heading: Optional[np.ndarray] = None                 # roll/pitch (rad) in the gravity-aligned heading frame
    n_points: int = 0
    n_inliers: int = 0
    rms_m: float = float("nan")
    above_frac: float = float("nan")                        # share of footprint points above the plane (mugs, rims)
    reason: str = ""

    def record(self) -> dict:
        return {"t": round(self.stamp_s, 3), "ok": self.ok, "n_pts": self.n_points, "n_inl": self.n_inliers,
                "rms_mm": None if not math.isfinite(self.rms_m) else round(1000 * self.rms_m, 2),
                "above_frac": None if not math.isfinite(self.above_frac) else round(self.above_frac, 3),
                "rp_deg": None if self.rp_heading is None else np.round(np.degrees(self.rp_heading), 3).tolist(),
                "reason": self.reason}


class CameraTiltSensor:
    """Rate-limited, stale-frame-aware tray tilt from head RGB-D frames.

    Call update() after the simulator (or driver) has produced a new frame. A frame whose depth equals the previous one
    (renderer did not advance) is dropped as stale; frames closer than min_period_s to the last accepted one are skipped."""

    def __init__(self, K, half_x: float, half_y: float, floor_z: float, min_period_s: float = 1.0 / 15.0,
                 min_inliers: int = 300, max_rms_m: float = 0.004, margin_m: float = 0.03, use_colour: bool = False,
                 segmenter=None, concept: str = "tray"):
        self.K = np.asarray(K, float); self.hx, self.hy, self.zf = half_x, half_y, floor_z
        self.min_period_s, self.min_inliers, self.max_rms_m, self.margin = min_period_s, min_inliers, max_rms_m, margin_m
        self.use_colour, self.seg, self.concept = use_colour, segmenter, concept
        self.last_t = -1e9; self._sig = None; self.n_stale = 0; self.n_skipped = 0; self.last: Optional[CameraTilt] = None

    def _signature(self, depth):
        d = np.asarray(depth)
        return hash(d[::37, ::29].tobytes())

    def update(self, stamp_s: float, rgb, depth_m, T_torso_optical, R_world_torso, T_torso_tray_pred) -> Optional[CameraTilt]:
        if stamp_s - self.last_t < self.min_period_s - 1e-6:
            self.n_skipped += 1
            return None
        sig = self._signature(depth_m)
        if sig == self._sig:
            self.n_stale += 1
            return None
        self._sig = sig
        self.last_t = stamp_s
        est = self.estimate(stamp_s, rgb, depth_m, T_torso_optical, R_world_torso, T_torso_tray_pred)
        self.last = est
        return est

    def estimate(self, stamp_s, rgb, depth_m, T_torso_optical, R_world_torso, T_torso_tray_pred) -> CameraTilt:
        h, w = np.asarray(depth_m).shape[:2]
        m = footprint_mask(self.K, T_torso_optical, T_torso_tray_pred, self.hx, self.hy, self.zf, (w, h), self.margin)
        if self.seg is not None:
            try:
                dets = sorted([d for d in self.seg.segment(rgb, [self.concept]) if d.concept == self.concept], key=lambda d: -d.score)
                if dets:
                    m = m & np.asarray(dets[0].mask, bool)
            except Exception as ex:  # noqa: BLE001  segmentation failure -> footprint-only fallback, recorded
                self.seg_error = str(ex)
        if self.use_colour:
            m = m & tray_colour_mask(rgb)
        P = backproject(depth_m, self.K, m, T_torso_optical)
        up = np.asarray(R_world_torso, float).T @ np.array([0.0, 0.0, 1.0])
        if len(P) < self.min_inliers:
            return CameraTilt(stamp_s, False, n_points=len(P), reason="too_few_points")
        fit = fit_plane(P, up)
        if fit is None:
            return CameraTilt(stamp_s, False, n_points=len(P), reason="no_plane")
        n, d, inl, rms = fit
        above = float(np.mean((P @ n + d) > 0.004))
        nw = np.asarray(R_world_torso, float) @ n
        rp = tilt_xy_from_normal(heading_frame(R_world_torso).T @ nw)
        ok = bool(inl.sum() >= self.min_inliers and rms <= self.max_rms_m)
        return CameraTilt(stamp_s, ok, n, rp, len(P), int(inl.sum()), rms, above, "" if ok else "low_confidence")


@dataclass
class TiltFuser:
    """Hand-FK tilt at control rate, corrected by the low-rate camera.

    The camera measures the tray (including in-hand slip); FK measures the hands. The fuser estimates their difference
    b = cam(t_k) - fk(t_k) at each confident camera stamp t_k (FK interpolated from a short history, so camera latency is
    handled) and low-pass filters it: fused(t) = fk(t) + b. Camera updates older than max_age_s are ignored and b is held.
    mode 'camera' uses only the last confident camera value (zero-order hold) and falls back to FK when it is stale."""
    gain: float = 0.5
    max_age_s: float = 0.5
    max_bias: float = math.radians(20.0)
    mode: str = "fused"
    hist: list = field(default_factory=list)
    bias: np.ndarray = field(default_factory=lambda: np.zeros(2))
    cam_e: Optional[np.ndarray] = None
    cam_t: float = -1e9
    n_cam: int = 0
    n_rejected: int = 0

    def add_fk(self, t: float, e_fk) -> None:
        self.hist.append((float(t), np.asarray(e_fk, float).copy()))
        if len(self.hist) > 200:
            del self.hist[:len(self.hist) - 200]

    def fk_at(self, t: float) -> Optional[np.ndarray]:
        if not self.hist:
            return None
        ts = np.array([h[0] for h in self.hist])
        if t <= ts[0]:
            return self.hist[0][1]
        if t >= ts[-1]:
            return self.hist[-1][1]
        i = int(np.searchsorted(ts, t)); t0, e0 = self.hist[i - 1]; t1, e1 = self.hist[i]
        a = (t - t0) / max(t1 - t0, 1e-9)
        return (1 - a) * e0 + a * e1

    def add_camera(self, t_stamp: float, e_cam, ok: bool, now: float) -> None:
        if not ok or e_cam is None or now - t_stamp > self.max_age_s:
            self.n_rejected += 1
            return
        e_cam = np.asarray(e_cam, float)
        fk = self.fk_at(t_stamp)
        if fk is None:
            self.n_rejected += 1
            return
        b = np.clip(e_cam - fk, -self.max_bias, self.max_bias)
        self.bias = (1 - self.gain) * self.bias + self.gain * b
        self.cam_e, self.cam_t = e_cam, t_stamp
        self.n_cam += 1

    def fused(self, t: float, e_fk) -> np.ndarray:
        e_fk = np.asarray(e_fk, float)
        if self.mode == "camera":
            return self.cam_e.copy() if (self.cam_e is not None and t - self.cam_t <= self.max_age_s) else e_fk
        return e_fk + self.bias

    def record(self, t: float) -> dict:
        return {"bias_mrad": np.round(1000 * self.bias, 2).tolist(),
                "cam_mrad": None if self.cam_e is None else np.round(1000 * self.cam_e, 2).tolist(),
                "cam_age_s": None if self.cam_e is None else round(t - self.cam_t, 3), "n_cam": self.n_cam,
                "n_rej": self.n_rejected}
