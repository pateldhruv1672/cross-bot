"""Manipulation-grade perception: measured 6D object poses, grasp-relevant frames and depth collision geometry from a
robot's OWN RGB-D cameras (SAM 3 masks + colour-aligned depth). Requirement: user 2026-11-12 02:18 ("why isn't our IK
system utilizing the depth camera") and 02:21 (perception-driven IK as the per-robot code-as-policy fallback).

Everything here is observation infrastructure owned per robot stream: every result carries robot_id/sensor_id, stamp,
frame and covariance, and nothing chooses goals. Simulator ground truth (object prims, layout.yaml) is never read here;
tools/perception/eval_manip.py compares against it offline.

Estimators work on map-frame (world) points of one object mask. Shapes are taken from the measurement, not from an
authored size, except for optional bounds (e.g. a mug radius between 2.5 and 6 cm):

  cylinder_handle   upright cup/mug: axis = support normal (+z), circle fit in xy, rim height, handle yaw if the handle
                    is visible (else yaw is reported free: symmetry "yaw")
  planar_box        tray, mat, flat box top: plane fit + minimum-area rectangle -> centre, normal, long axis, size;
                    180 deg symmetric about the normal; short-edge rim grasp frames
  planar_disc       handover marker: plane + centroid; in-plane yaw free
  surface_point     machine button / spout / handle point: robust centroid + local surface normal (oriented toward the
                    camera); press direction = -normal

Covariance (6x6, order x y z rx ry rz, small-angle rotation about map axes, m^2 / rad^2) = bootstrap spread of the fit
+ a per-view depth-bias floor along the viewing ray (does not average down with more points) + camera pose sigma.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, asdict, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import backproject, erode, transform_points, depth_layer, is_rigid
from .types import RGBDFrame, FrameRejected

POSE_SCHEMA = "crossbot-perception/pose-v1"
CLOUD_SCHEMA = "crossbot-perception/collision-cloud-v1"
FREE = None     # marker for an unobservable rotation DOF (variance reported as math.pi**2)


# --------------------------------------------------------------------------------------------------------- records
@dataclass(frozen=True)
class PoseObservation:
    obs_id: str
    robot_id: str
    sensor_id: str
    stamp_s: float
    clock: str
    frame: str                                   # map frame of T (e.g. "world"); in_frame() re-expresses it
    concept: str
    estimator: str
    T: Tuple[Tuple[float, ...], ...]             # 4x4 frame <- object
    cov6: Tuple[Tuple[float, ...], ...]          # 6x6 (x y z rx ry rz) in `frame` axes
    symmetry: str                                # none | yaw | yaw180 | none
    dims_m: Tuple[float, ...]                    # estimator-specific measured size (see estimators)
    grasp_frames: Tuple[Tuple[str, Tuple[Tuple[float, ...], ...]], ...]   # (name, 4x4 frame <- grasp)
    n_points: int
    residual_m: float
    quality: Tuple[str, ...]
    measured: bool
    source_frames: Tuple[Tuple[str, float], ...]  # (sensor_id, stamp) of the frames used
    provenance: Tuple[Tuple[str, Any], ...] = ()
    surface_normal: Optional[Tuple[float, float, float]] = None
    surface_normal_cov: Optional[Tuple[Tuple[float, ...], ...]] = None
    valid_depth_px: int = 0
    capture_transform: Tuple[Tuple[str, Any], ...] = ()
    calibration_id: str = "unknown"              # camera calibration the extrinsics came from (frame.source["calibration_id"])
    target_source: str = "perceived"             # always "perceived" here; privileged/layout targets are produced elsewhere
    orientation_measured: Tuple[bool, bool, bool] = (True, True, True)   # rx ry rz observable; False -> variance pi^2,
                                                                          # the rotation part of T is a canonical choice, NOT a measurement
    schema: str = POSE_SCHEMA

    @property
    def T_np(self) -> np.ndarray:
        return np.asarray(self.T, float)

    @property
    def position(self) -> np.ndarray:
        return self.T_np[:3, 3]

    @property
    def sigma_pos_m(self) -> np.ndarray:
        return np.sqrt(np.diag(np.asarray(self.cov6, float))[:3])

    @property
    def sigma_rot_deg(self) -> np.ndarray:
        return np.degrees(np.sqrt(np.diag(np.asarray(self.cov6, float))[3:]))

    def grasp(self, name: str) -> np.ndarray:
        return np.asarray(dict(self.grasp_frames)[name], float)

    def in_frame(self, T_new_old, new_frame: str) -> "PoseObservation":
        """Re-express in another frame (e.g. an arm base: T_base_world). Covariance rotated with R."""
        A = np.asarray(T_new_old, float); Rn = A[:3, :3]
        J = np.zeros((6, 6)); J[:3, :3] = Rn; J[3:, 3:] = Rn
        C = J @ np.asarray(self.cov6, float) @ J.T
        if not is_rigid(A):
            raise FrameRejected("frame conversion is not rigid")
        flags = self.orientation_measured
        if not all(flags) and not np.allclose(Rn, np.eye(3)):
            flags = (False, False, False)     # conservative component flags after rotating a free axis
            C[3:, :] = 0; C[:, 3:] = 0; C[3:, 3:] = np.eye(3) * math.pi ** 2
        normal = None if self.surface_normal is None else tuple(Rn @ np.asarray(self.surface_normal))
        nc = None if self.surface_normal_cov is None else _tup(Rn @ np.asarray(self.surface_normal_cov) @ Rn.T)
        return replace(self, frame=new_frame, T=_tup(A @ self.T_np), cov6=_tup(C), orientation_measured=flags,
                       surface_normal=normal, surface_normal_cov=nc,
                       grasp_frames=tuple((n, _tup(A @ np.asarray(g, float))) for n, g in self.grasp_frames))

    def to_record(self) -> Dict[str, Any]:
        d = asdict(self)
        d["axes_frame"] = self.frame
        d["grasp_frames"] = {n: {"T": g, "orientation_measured": list(self.orientation_measured),
                                  "axes_frame": self.frame, "status": "geometric_candidate_not_verified_grasp"}
                             for n, g in self.grasp_frames}
        d["source_frames"] = [{"sensor_id": s, "stamp_s": t, "clock": self.clock,
                               "calibration_id": self.calibration_id, "transform": dict(self.capture_transform)}
                              for s, t in self.source_frames]
        d["quality"] = {"flags": list(self.quality), "valid_depth_px": self.valid_depth_px,
                        "fitting_residual_m": self.residual_m}
        d["provenance"] = dict(self.provenance)
        d["orientation_measured"] = list(self.orientation_measured)
        d["units"] = {"T": "m (translation); rotation unitless", "stamp_s": f"s ({self.clock} clock, capture time of the colour image)",
                      "cov6": {"pos_pos": "m^2", "pos_rot": "m*rad", "rot_rot": "rad^2"}}
        d["conventions"] = {"T": "T_frame_object: maps object-frame points into `frame` (p_frame = T @ p_object)",
                            "handedness": "right-handed", "cov6_order": "x y z rx ry rz",
                            "rotation_error": "small-angle rotation vector of R_true @ R_est^T, about `frame` axes",
                            "unmeasured_rotation": "orientation_measured[k] false -> variance pi^2; T's rotation on that axis is a canonical choice, never a measurement"}
        return d


def _tup(a) -> Tuple[Tuple[float, ...], ...]:
    return tuple(tuple(float(v) for v in row) for row in np.asarray(a, float))


def _pose_id(robot, sensor, stamp, concept, T) -> str:
    h = hashlib.sha1(json.dumps([robot, sensor, round(float(stamp), 6), concept,
                                 np.round(np.asarray(T, float)[:3, 3], 4).tolist()]).encode()).hexdigest()[:16]
    return "pose_" + h


# --------------------------------------------------------------------------------------------------------- math
def rot_from_axes(x, z) -> np.ndarray:
    z = np.asarray(z, float); z = z / np.linalg.norm(z)
    x = np.asarray(x, float); x = x - z * (x @ z); x = x / np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def make_T(R, t) -> np.ndarray:
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t; return T


def rotvec(R) -> np.ndarray:
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2)); a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if math.pi - a < 1e-6:                     # 180 deg: axis from the symmetric part
        M = (R + np.eye(3)) / 2; k = int(np.argmax(np.diag(M))); ax = M[:, k] / math.sqrt(max(M[k, k], 1e-12))
        return ax * a
    return w / (2 * math.sin(a)) * a


def fit_plane(P: np.ndarray, iters: int = 200, thr: float = 0.004, rng=None):
    """RANSAC + least-squares plane. Returns (n, d, inlier mask) with n . p + d = 0."""
    rng = rng or np.random.default_rng(0)
    n_best, best = None, None
    N = len(P)
    if N < 3:
        raise ValueError("plane needs >= 3 points")
    for _ in range(iters):
        s = P[rng.choice(N, 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn; inl = np.abs((P - s[0]) @ n) < thr
        if best is None or inl.sum() > best.sum():
            best, n_best = inl, n
    Q = P[best]; c = Q.mean(0)
    n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
    inl = np.abs((P - c) @ n) < thr
    return n, -float(n @ c), inl


def fit_circle(xy: np.ndarray, r_bounds=(0.0, np.inf), iters: int = 150, thr: float = 0.003, rng=None):
    """RANSAC (3-point) + algebraic least squares circle (works on the visible arc). Returns (c, r, inliers)."""
    rng = rng or np.random.default_rng(0)
    def ls(Q):
        A = np.c_[2 * Q, np.ones(len(Q))]; b = (Q ** 2).sum(1)
        s = np.linalg.lstsq(A, b, rcond=None)[0]; c = s[:2]
        return c, math.sqrt(max(s[2] + c @ c, 0.0))
    best, bc = None, None
    N = len(xy)
    for _ in range(iters):
        try:
            c, r = ls(xy[rng.choice(N, 3, replace=False)])
        except np.linalg.LinAlgError:
            continue
        if not (r_bounds[0] <= r <= r_bounds[1]):
            continue
        inl = np.abs(np.linalg.norm(xy - c, axis=1) - r) < thr
        if best is None or inl.sum() > best.sum():
            best, bc = inl, (c, r)
    if best is None:
        raise ValueError("no circle within radius bounds")
    c, r = ls(xy[best])
    inl = np.abs(np.linalg.norm(xy - c, axis=1) - r) < thr
    return c, r, inl


def min_area_rect(xy: np.ndarray):
    """Minimum-area enclosing rectangle via convex hull edges. Returns (centre, long-axis unit vector, (L, W))."""
    pts = np.unique(np.round(xy, 6), axis=0)
    hull = _hull(pts)
    best = None
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]; ne = np.linalg.norm(e)
        if ne < 1e-9:
            continue
        u = e / ne; v = np.array([-u[1], u[0]])
        a, b = pts @ u, pts @ v
        area = (a.max() - a.min()) * (b.max() - b.min())
        if best is None or area < best[0]:
            best = (area, u, v, (a.min(), a.max()), (b.min(), b.max()))
    _, u, v, (a0, a1), (b0, b1) = best
    c = u * (a0 + a1) / 2 + v * (b0 + b1) / 2
    L, W = a1 - a0, b1 - b0
    return (c, u, (L, W)) if L >= W else (c, v, (W, L))


def _hull(p):
    p = p[np.lexsort((p[:, 1], p[:, 0]))]
    def half(q):
        h = []
        for x in q:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (x[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (x[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(x)
        return h
    lo, up = half(p), half(p[::-1])
    return np.array(lo[:-1] + up[:-1])


def robust_2d_extent(xy, u, v, lo=0.2, hi=99.8):
    a, b = xy @ u, xy @ v
    return np.percentile(a, [lo, hi]), np.percentile(b, [lo, hi])


# --------------------------------------------------------------------------------------------------------- estimators
@dataclass
class EstimatorConfig:
    up: Tuple[float, float, float] = (0.0, 0.0, 1.0)      # support normal in the map frame (table plane, gravity up)
    r_bounds_m: Tuple[float, float] = (0.02, 0.07)        # cylinder radius bounds (cup/mug)
    handle_gap_m: float = 0.006                           # points this far outside the circle are handle candidates
    handle_min_points: int = 25
    plane_thr_m: float = 0.004
    circle_thr_m: float = 0.003
    min_points: int = 60
    bootstrap: int = 12
    max_fit_points: int = 3000            # bound geometry and bootstrap CPU/memory


def _boot(P, fn, B, rng):
    """Bootstrap the fit: returns list of 4x4 results (failures skipped)."""
    out = []
    for _ in range(B):
        try:
            out.append(fn(P[rng.integers(0, len(P), len(P))])[0])
        except Exception:
            continue
    return out


def _cov_from(T0, Ts, free_rot=()):
    if len(Ts) < 4:
        return None
    E = []
    R0 = T0[:3, :3]
    for T in Ts:
        e = np.r_[T[:3, 3] - T0[:3, 3], rotvec(T[:3, :3] @ R0.T)]
        E.append(e)
    E = np.asarray(E)
    C = np.cov(E.T) + np.eye(6) * 1e-10
    for k in free_rot:
        C[3 + k, :] = 0; C[:, 3 + k] = 0; C[3 + k, 3 + k] = math.pi ** 2
    return C


def est_cylinder_handle(P: np.ndarray, cfg: EstimatorConfig):
    """Upright cup. Object frame: origin on the axis at the observed rim (NOT an inferred hidden bottom), z = up, x = toward
    the handle when seen. dims = (radius, height). Grasp frames: 'rim_top' (axis at rim height, z down = top-down
    approach), 'side' (axis at mid-height, approach x from the side opposite the handle)."""
    up = np.asarray(cfg.up, float)
    h = P @ up
    xy_basis = rot_from_axes(np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0]), up)
    Q = P @ xy_basis                      # columns: in-plane x, y, height
    # Fit the circle to the OUTLINE of the xy projection, not to all points: from above the camera mostly sees the
    # rim/interior (points inside the circle) and from the side only an arc. Outline = outer points per angular bin
    # around a rough centre; RANSAC then rejects handle bins.
    c0 = np.median(Q[:, :2], 0)
    for _ in range(2):
        d = Q[:, :2] - c0; ang_ = np.arctan2(d[:, 1], d[:, 0]); rr = np.linalg.norm(d, axis=1)
        bins = np.floor((ang_ + np.pi) / (2 * np.pi) * 72).astype(int) % 72
        outline = []
        for b in np.unique(bins):
            sel = bins == b
            if sel.sum() < 3:
                continue
            thr_r = np.percentile(rr[sel], 90)
            outline.append(Q[sel][rr[sel] >= thr_r, :2].mean(0))
        outline = np.asarray(outline)
        c2, r, _ = fit_circle(outline, cfg.r_bounds_m, thr=cfg.circle_thr_m)
        c0 = c2
    rad = np.linalg.norm(Q[:, :2] - c2, axis=1)
    body = rad <= r + cfg.handle_gap_m
    bottom = float(np.percentile(h[body], 1)); top = float(np.percentile(h[body], 99))
    handle = (rad > r + cfg.handle_gap_m) & (rad < r + 0.06) & (h > bottom + 0.15 * (top - bottom))
    sym, xdir = "yaw", np.array([1.0, 0, 0])
    if handle.sum() >= cfg.handle_min_points:
        d = Q[handle, :2].mean(0) - c2
        if np.linalg.norm(d) > 1e-6:
            xdir = np.r_[d / np.linalg.norm(d), 0.0]; sym = "none"
    centre = xy_basis @ np.r_[c2, top]
    R = rot_from_axes(xy_basis @ xdir, up)
    T = make_T(R, centre)
    grasp = {"rim_top": make_T(rot_from_axes(R[:, 0], -up), xy_basis @ np.r_[c2, top]),
             "side": make_T(rot_from_axes(up, -R[:, 0]), xy_basis @ np.r_[c2, (top + bottom) / 2])}
    res = float(np.median(np.abs(np.linalg.norm(outline - c2, axis=1) - r)))
    return T, {"dims": (r, top - bottom), "symmetry": sym, "grasp": grasp, "residual": res,
               "n_handle": int(handle.sum()), "inlier_frac": float(body.mean())}


def est_planar_box(P: np.ndarray, cfg: EstimatorConfig):
    """Tray / mat / box top. Object frame: centre of the measured top rectangle, z = plane normal (toward up), x = long
    axis. dims = (length, width). 180 deg symmetric about z. Grasp frames 'rim_+x' and 'rim_-x' at the short-edge
    midpoints (z down approach; x pointing outward)."""
    n, d, inl = fit_plane(P, thr=cfg.plane_thr_m)
    up = np.asarray(cfg.up, float)
    if n @ up < 0:
        n, d = -n, -d                      # flip the whole plane (n . p + d = 0), not just its normal
    Q = P[inl]
    B = rot_from_axes(np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0]), n)
    q = (Q - Q.mean(0)) @ B
    c2, u, (L, W) = min_area_rect(q[:, :2])
    v = np.array([-u[1], u[0]])
    (a0, a1), (b0, b1) = robust_2d_extent(q[:, :2], u, v)          # robust size (outlier pixels at mask edges)
    c2 = u * (a0 + a1) / 2 + v * (b0 + b1) / 2; L, W = a1 - a0, b1 - b0
    if u @ np.array([1.0, 0]) < 0:
        u = -u                                                     # canonical sign; yaw180 symmetric anyway
    centre = Q.mean(0) + B @ np.r_[c2, 0.0]
    xw = B @ np.r_[u, 0.0]
    R = rot_from_axes(xw, n); T = make_T(R, centre)
    grasp = {}
    for s, name in ((1, "rim_+x"), (-1, "rim_-x")):
        p = centre + s * R[:, 0] * L / 2
        grasp[name] = make_T(rot_from_axes(s * R[:, 0], -n), p)
    res = float(np.median(np.abs(Q @ n + d)))
    return T, {"dims": (L, W), "symmetry": "yaw180", "grasp": grasp, "residual": res, "inlier_frac": float(inl.mean())}


def est_planar_disc(P: np.ndarray, cfg: EstimatorConfig):
    """Handover marker / spot. Object frame: plane centroid, z = normal; in-plane yaw free. dims = (diameter,)."""
    n, d, inl = fit_plane(P, thr=cfg.plane_thr_m)
    if n @ np.asarray(cfg.up, float) < 0:
        n, d = -n, -d                      # flipping only n moved the centre by 2d along the normal (z off by ~1.8 m)
    Q = P[inl]; c = Q.mean(0); c = c - n * ((c @ n) + d)
    R = rot_from_axes(np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0]), n)
    q = (Q - c) @ R
    # A pixel-sampled disc is perspective-biased: fit its boundary instead of calling the visible-point median a centre.
    boundary = _hull(q[:, :2])
    c2, radius, _ = fit_circle(boundary, thr=cfg.circle_thr_m)
    c = c + R[:, :2] @ c2
    diam = 2 * radius
    T = make_T(R, c)
    return T, {"dims": (diam,), "symmetry": "yaw", "grasp": {"place": make_T(rot_from_axes(R[:, 0], -n), c)},
               "residual": float(np.median(np.abs(Q @ n + d))), "inlier_frac": float(inl.mean())}


def est_surface_point(P: np.ndarray, cfg: EstimatorConfig, toward: Optional[np.ndarray] = None):
    """Button / spout / small feature. Object frame: robust centroid, z = local outward surface normal (oriented toward
    the camera position `toward`), x = up projected (stable roll). Grasp frame 'press': at the centroid, z = -normal
    (push direction)."""
    c = np.median(P, 0)
    w, V = np.linalg.eigh(np.cov((P - c).T) + np.eye(3) * 1e-12)
    n = V[:, 0]
    if toward is not None and (np.asarray(toward, float) - c) @ n < 0:
        n = -n
    up = np.asarray(cfg.up, float)
    xref = up if abs(up @ n) < 0.9 else np.array([1.0, 0, 0])
    R = rot_from_axes(xref, n); T = make_T(R, c)
    flat = float(math.sqrt(max(w[0], 0.0)))
    return T, {"dims": tuple(float(2 * math.sqrt(max(x, 0.0))) for x in w[::-1]), "symmetry": "yaw",
               "grasp": {"press": make_T(rot_from_axes(R[:, 0], -n), c)}, "residual": flat, "inlier_frac": 1.0}


ESTIMATORS: Dict[str, Callable] = {"cylinder_handle": est_cylinder_handle, "planar_box": est_planar_box,
                                   "planar_disc": est_planar_disc, "surface_point": est_surface_point}
FREE_ROT = {"yaw": (2,), "yaw180": (), "none": ()}     # rotation about map z (after the up-aligned frame)

# concept -> estimator (env packs can extend; SAM 3 prompt text is the concept)
DEFAULT_KINDS = {"cup": "cylinder_handle", "mug": "cylinder_handle", "coffee cup": "cylinder_handle",
                 "tray": "planar_box", "serving tray": "planar_box", "mat": "planar_box",
                 "handover marker": "planar_disc", "orange octagon marker": "planar_disc",
                 "button": "surface_point", "coffee machine button": "surface_point", "spout": "surface_point",
                 "cup handle": "surface_point"}


# --------------------------------------------------------------------------------------------------------- points
def mask_points(frame: RGBDFrame, mask: np.ndarray, erode_px: int = 2, layer: bool = True):
    """Mask + aligned depth -> map-frame points (N,3) of the visible surface, nearest consistent depth layer."""
    if frame.depth_m is None:
        raise FrameRejected("RGB-only frame: no metric geometry")
    if not is_rigid(frame.T_map_optical) or abs(frame.pose_stamp_s - frame.stamp_s) > 0.02:
        raise FrameRejected("invalid or stale capture-time optical transform")
    if frame.depth_stamp_s is not None and abs(frame.depth_stamp_s - frame.stamp_s) > 0.02:
        raise FrameRejected("RGB/depth capture stamps differ > 20 ms")
    m = erode(mask, erode_px) if erode_px else np.asarray(mask, bool)
    pts, uv, _ = backproject(frame.depth_m, frame.intrinsics, m, frame.depth_model)
    if len(pts) and layer:
        keep, _ = depth_layer(pts[:, 2], frame.depth_model)
        pts = pts[keep]
    zmed = float(np.median(pts[:, 2])) if len(pts) else float("nan")
    return transform_points(frame.T_map_optical, pts), zmed


def truncation_points(frame: RGBDFrame, mask: np.ndarray, border_px: int = 3, reach_px: int = 4,
                      nearer_m: float = 0.02) -> Tuple[np.ndarray, Dict[str, int]]:
    """Map-frame points on the mask boundary where the visible footprint may be CUT, not the object's real edge:
    (a) pixels within border_px of the image edge, (b) boundary pixels with a nearer valid depth just outside the
    mask (an occluder). Returns (points, counts)."""
    m = np.asarray(mask, bool); H, W = m.shape
    z = np.nan_to_num(np.asarray(frame.depth_m, float), nan=0.0, posinf=0.0)
    edge = m & ~erode(m, 1)
    at_border = np.zeros_like(m); at_border[:border_px] = at_border[-border_px:] = True
    at_border[:, :border_px] = at_border[:, -border_px:] = True
    cut_border = edge & at_border
    occl = np.zeros_like(m)
    for dy, dx in ((0, reach_px), (0, -reach_px), (reach_px, 0), (-reach_px, 0)):
        sh_m = np.roll(np.roll(m, dy, 0), dx, 1); sh_z = np.roll(np.roll(z, dy, 0), dx, 1)
        occl |= edge & ~sh_m & (sh_z > frame.depth_model.min_m) & (z > 0) & (sh_z < z - nearer_m)
    occl &= ~at_border
    sel = (cut_border | occl) & (z > 0)
    pts, _, _ = backproject(z, frame.intrinsics, sel, frame.depth_model)
    return transform_points(frame.T_map_optical, pts), {"border_px": int(cut_border.sum()), "occluded_px": int(occl.sum())}


def _apply_truncation(T, info, kind, TB, C, min_pts=5, tol=0.012):
    """Flag + inflate the covariance along object axes whose footprint is cut. Box: per in-plane axis, cut points
    near either end. Disc: any cut point makes the in-plane centre unobservable. Returns flags."""
    flags = []
    if len(TB) == 0 or kind not in ("planar_box", "planar_disc", "cylinder_handle"):
        return flags
    loc = (TB - T[:3, 3]) @ T[:3, :3]
    if kind == "planar_box":
        L, Wd = info["dims"]
        for k, (half, name) in enumerate(((L / 2, "x"), (Wd / 2, "y"))):
            cut = int((np.abs(loc[:, k]) > half - tol).sum())
            if cut >= min_pts:
                d = T[:3, k]; s = max(half, 0.03)
                C[:3, :3] += np.outer(d, d) * s ** 2
                flags += [f"truncated_extent_{name}", f"unobservable_centre_{name}"]
    elif kind == "planar_disc":
        if len(TB) >= min_pts:
            s = max(info["dims"][0] / 2, 0.03)
            for k in (0, 1):
                C[:3, :3] += np.outer(T[:3, k], T[:3, k]) * s ** 2
            flags += ["truncated_extent_xy", "unobservable_centre_xy"]
    elif kind == "cylinder_handle" and len(TB) >= min_pts:
        flags.append("truncated_view_cylinder")       # outline fit tolerates partial arcs; flagged for consumers
    return flags


def estimate_pose(frame: RGBDFrame, mask: np.ndarray, concept: str, kind: Optional[str] = None,
                  cfg: Optional[EstimatorConfig] = None, provenance: Optional[Dict[str, Any]] = None,
                  rng=None) -> PoseObservation:
    cfg = cfg or EstimatorConfig(); rng = rng or np.random.default_rng(0)
    kind = kind or DEFAULT_KINDS.get(concept, "surface_point")
    P, zmed = mask_points(frame, mask)
    valid_depth_px = len(P)
    qual = []
    if len(P) > cfg.max_fit_points:
        P = P[rng.choice(len(P), cfg.max_fit_points, replace=False)]
    if len(P) < cfg.min_points:
        raise FrameRejected(f"{concept}: {len(P)} depth points < {cfg.min_points}")
    cam = np.asarray(frame.T_map_optical, float)[:3, 3]
    fn = ESTIMATORS[kind]
    f = (lambda Q: fn(Q, cfg, cam)) if kind == "surface_point" else (lambda Q: fn(Q, cfg))
    T, info = f(P)
    Ts = _boot(P, f, cfg.bootstrap, rng)
    if kind != "surface_point":                                    # keep bootstrap samples on the same symmetry branch
        Ts = [_align_sym(T, Tb, info["symmetry"]) for Tb in Ts]
    free_axes = FREE_ROT.get(info["symmetry"], ())
    # Unknown roll about an arbitrary surface normal cannot be represented as just world rz. Conservatively mark
    # all world rotation components unknown unless the free axis aligns with world z. Keep the measured normal in T.
    if free_axes and abs(T[2, 2]) < 0.999:
        free_axes = (0, 1, 2)
    normal = normal_cov = None
    if kind in ("planar_box", "planar_disc", "surface_point"):
        normal = tuple(float(v) for v in T[:3, 2])
        normals = np.asarray([Tb[:3, 2] * (1 if Tb[:3, 2] @ T[:3, 2] >= 0 else -1) for Tb in Ts])
        if len(normals) >= 4:
            normal_cov = _tup(np.cov(normals.T) + (np.eye(3) - np.outer(normal, normal)) * math.radians(1.0) ** 2)
        else:
            normal_cov = _tup(np.eye(3))
            qual.append("normal_covariance_unavailable")
    C = _cov_from(T, Ts, free_axes)
    if C is None:
        C = np.diag([1e-4] * 3 + [math.pi ** 2] * 3); qual.append("bootstrap_failed")
        free_axes = (0, 1, 2)
    # per-view depth bias floor along the viewing ray (does not average down) + camera pose sigma
    ray = T[:3, 3] - cam; ray /= max(np.linalg.norm(ray), 1e-9)
    sz = float(frame.depth_model.sigma_z(np.array([zmed]))[0])
    C[:3, :3] += np.outer(ray, ray) * sz ** 2 + np.eye(3) * frame.pose_sigma_m ** 2
    TB, tcounts = truncation_points(frame, mask)
    tflags = _apply_truncation(T, info, kind, TB, C)
    qual += tflags
    if tflags and kind in ("planar_box", "planar_disc"):
        qual.append("dims_are_visible_lower_bound")
    if info.get("inlier_frac", 1.0) < 0.6:
        qual.append("low_inlier_fraction")
    if kind == "cylinder_handle":
        qual.append("origin_is_visible_rim; height_is_visible_lower_bound")
        if info["symmetry"] == "yaw":
            qual.append("handle_not_visible")
    obs_T = _tup(T)
    return PoseObservation(obs_id=_pose_id(frame.robot_id, frame.sensor_id, frame.stamp_s, concept, T),
                           robot_id=frame.robot_id, sensor_id=frame.sensor_id, stamp_s=float(frame.stamp_s),
                           clock=frame.clock, frame=frame.map_frame, concept=concept, estimator=kind, T=obs_T,
                           cov6=_tup(C), symmetry=info["symmetry"], dims_m=tuple(float(x) for x in info["dims"]),
                           grasp_frames=tuple((k, _tup(v)) for k, v in info["grasp"].items()), n_points=int(len(P)),
                           residual_m=float(info["residual"]), quality=tuple(qual), measured=True,
                           source_frames=((frame.sensor_id, float(frame.stamp_s)),),
                           provenance=tuple(sorted((provenance or {}).items())) + (("depth_median_m", round(zmed, 4)),
                                      ("cut_border_px", tcounts["border_px"]), ("cut_occluded_px", tcounts["occluded_px"])),
                           surface_normal=normal, surface_normal_cov=normal_cov, valid_depth_px=valid_depth_px,
                           capture_transform=tuple({"parent_frame": frame.map_frame,
                              "child_frame": frame.optical_frame or frame.sensor_id + "_color_optical_frame",
                              "T_parent_child": _tup(frame.T_map_optical), "stamp_s": float(frame.pose_stamp_s),
                              "clock": frame.clock, "calibration_id": str((frame.source or {}).get("calibration_id", "unknown"))}.items()),
                           calibration_id=str((frame.source or {}).get("calibration_id", "unknown")),
                           orientation_measured=tuple(k not in free_axes for k in range(3)))


def _align_sym(T0, T, sym):
    if sym == "yaw180":
        Rz = np.diag([-1.0, -1.0, 1.0])
        T2 = T.copy(); T2[:3, :3] = T[:3, :3] @ Rz
        if np.linalg.norm(rotvec(T2[:3, :3] @ T0[:3, :3].T)) < np.linalg.norm(rotvec(T[:3, :3] @ T0[:3, :3].T)):
            return T2
    return T


# --------------------------------------------------------------------------------------------------------- collision
def collision_cloud(frames: Sequence[RGBDFrame], voxel_m: float = 0.01, stride: int = 2, max_range_m: float = 2.0,
                    exclude_spheres: Sequence[Tuple[Sequence[float], float]] = (), exclude_masks: Optional[Dict[str, np.ndarray]] = None,
                    workspace_min=None, workspace_max=None) -> Dict[str, Any]:
    """Depth -> map-frame occupied voxels for collision checking. exclude_spheres: robot self-collision spheres
    (map frame, e.g. cuRobo's sphere model at the frame's joint state) and exclude_masks: per-sensor masks of objects
    the robot is about to grasp/attach. Returns voxel centres + per-sensor provenance. Rebuildable, never truth."""
    pts_all, prov = [], []
    for f in frames:
        z = np.asarray(f.depth_m, float)
        m = np.zeros(z.shape, bool); m[::stride, ::stride] = True
        m &= np.isfinite(z) & (z > f.depth_model.min_m) & (z < min(max_range_m, f.depth_model.max_m))
        if exclude_masks and f.sensor_id in exclude_masks:
            m &= ~np.asarray(exclude_masks[f.sensor_id], bool)
        p, _, _ = backproject(z, f.intrinsics, m, f.depth_model)
        P = transform_points(f.T_map_optical, p)
        n0 = len(P)
        for c, r in exclude_spheres:
            P = P[np.linalg.norm(P - np.asarray(c, float), axis=1) > r]
        if workspace_min is not None:
            P = P[np.all(P >= np.asarray(workspace_min), 1) & np.all(P <= np.asarray(workspace_max), 1)]
        pts_all.append(P); prov.append({"sensor_id": f.sensor_id, "stamp_s": float(f.stamp_s), "points": int(n0), "kept": int(len(P))})
    P = np.concatenate(pts_all) if pts_all else np.zeros((0, 3))
    keys = np.floor(P / voxel_m).astype(np.int64)
    uniq, counts = np.unique(keys, axis=0, return_counts=True) if len(keys) else (np.zeros((0, 3), np.int64), np.zeros(0, int))
    centres = (uniq + 0.5) * voxel_m
    return {"schema": CLOUD_SCHEMA, "frame": frames[0].map_frame if frames else None, "voxel_m": voxel_m,
            "centres": centres, "counts": counts, "sources": prov}


def curobo_camera_observation(frame: RGBDFrame) -> Dict[str, Any]:
    """Raw synced RGB-D for cuRobo's volumetric mapper (curobo.perception / CameraObservation): depth in metres
    (float32, 0 = invalid), 3x3 intrinsics, camera pose map <- optical as position + quaternion (w, x, y, z), stamp."""
    T = np.asarray(frame.T_map_optical, float)
    R = T[:3, :3]
    if np.trace(R) > 0:
        a = 2 * math.sqrt(1 + np.trace(R)); q = np.array([a / 4, (R[2, 1] - R[1, 2]) / a, (R[0, 2] - R[2, 0]) / a, (R[1, 0] - R[0, 1]) / a])
    else:
        k = int(np.argmax(np.diag(R))); j = (k + 1) % 3; l = (k + 2) % 3
        a = 2 * math.sqrt(max(1 + R[k, k] - R[j, j] - R[l, l], 1e-12))
        q = np.zeros(4); q[k + 1] = a / 4; q[0] = (R[l, j] - R[j, l]) / a
        q[j + 1] = (R[j, k] + R[k, j]) / a; q[l + 1] = (R[l, k] + R[k, l]) / a
    d = np.nan_to_num(np.asarray(frame.depth_m, np.float32), nan=0.0, posinf=0.0)
    return {"robot_id": frame.robot_id, "sensor_id": frame.sensor_id, "stamp_s": float(frame.stamp_s),
            "frame": frame.map_frame, "depth_m": d, "rgb": frame.rgb, "intrinsics": frame.intrinsics.K,
            "position": T[:3, 3].copy(), "quaternion_wxyz": q / np.linalg.norm(q)}


# --------------------------------------------------------------------------------------------------------- tracking
@dataclass
class TrackConfig:
    roi_margin_m: float = 0.04       # keep depth points within this distance of the previous object region
    max_motion_m: float = 0.08       # larger jumps -> lost (re-detect with SAM 3)
    min_points: int = 60


def track_pose(frame: RGBDFrame, prev: PoseObservation, cfg: Optional[TrackConfig] = None,
               ecfg: Optional[EstimatorConfig] = None) -> Optional[PoseObservation]:
    """Fast per-frame refresh WITHOUT segmentation (wrist-camera rate during approach): project the previous object
    region into the new frame, take the depth points inside its padded bounding volume, refit with the same estimator.
    Returns None when lost (too few points or a jump beyond max_motion_m) -> caller re-detects with SAM 3."""
    cfg = cfg or TrackConfig(); ecfg = ecfg or EstimatorConfig()
    if prev.robot_id != frame.robot_id or prev.frame != frame.map_frame:
        raise FrameRejected("tracking needs the previous pose transformed into this map frame using its capture-time TF")
    T = prev.T_np; dims = prev.dims_m
    if prev.estimator == "cylinder_handle":
        half = np.array([dims[0] + 0.05, dims[0] + 0.05, dims[1] / 2 + 0.01]); ctr = T @ np.r_[0, 0, -dims[1] / 2, 1]
    elif prev.estimator == "planar_box":
        half = np.array([dims[0] / 2, dims[1] / 2, 0.01]) + cfg.roi_margin_m * np.array([1, 1, 0.25]); ctr = T[:, 3]
    else:
        half = np.full(3, max(dims) / 2 if dims else 0.03) + cfg.roi_margin_m; ctr = T[:, 3]
    z = np.asarray(frame.depth_m, float)
    pts, uv, _ = backproject(z, frame.intrinsics, None, frame.depth_model)
    P = transform_points(frame.T_map_optical, pts)
    local = (P - ctr[:3]) @ T[:3, :3]
    sel = np.all(np.abs(local) <= half, 1)
    if prev.estimator == "planar_box":
        sel &= local[:, 2] > -0.006                      # top surface only, not the table under the rim
    if prev.estimator == "cylinder_handle":
        sel &= local[:, 2] > -dims[1] / 2 + 0.004         # above the support plane
    if sel.sum() < cfg.min_points:
        return None
    m = np.zeros(z.shape, bool); m[uv[sel, 1], uv[sel, 0]] = True
    try:
        o = estimate_pose(frame, m, prev.concept, prev.estimator, ecfg, provenance={"tracked_from": prev.obs_id})
    except (FrameRejected, ValueError):
        return None
    if np.linalg.norm(o.position - prev.position) > cfg.max_motion_m:
        return None
    return o


# --------------------------------------------------------------------------------------------------------- service API
@dataclass
class ManipConfig:
    kinds: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_KINDS))
    max_frame_age_s: float = 0.5
    min_score: float = 0.4
    estimator: EstimatorConfig = field(default_factory=EstimatorConfig)


class ManipPerception:
    """Per-robot callable primitives for robot-local consumers (code-as-policy fallback, datagen perceived-target
    mode, G1 tray). One instance per robot; it only sees that robot's own camera frames.

      detect(concept, frames)          -> [PoseObservation]  (SAM 3 masks + depth; sorted by score)
      track(prev, frame)               -> PoseObservation | None (no segmentation; None = re-detect)
      collision(frames, exclude_spheres) -> collision-cloud-v1 voxels
      camera_observations(frames)      -> raw synced RGB-D dicts for cuRobo's mapper
    """

    def __init__(self, robot_id: str, segmenter=None, cfg: Optional[ManipConfig] = None, clock=None):
        self.robot_id, self.seg, self.cfg = robot_id, segmenter, cfg or ManipConfig()
        self.clock = clock

    def _own(self, frames):
        own = [f for f in frames if f.robot_id == self.robot_id]
        if len(own) != len(frames):
            raise ValueError(f"ManipPerception({self.robot_id}) got frames from another robot")
        return own

    def detect(self, concept: str, frames: Sequence[RGBDFrame], now: Optional[float] = None,
               kind: Optional[str] = None) -> List[PoseObservation]:
        if self.seg is None:
            raise RuntimeError("no segmenter (SAM 3) configured")
        out = []
        for f in self._own(frames):
            if now is not None and (now - f.stamp_s > self.cfg.max_frame_age_s or f.stamp_s > now + 0.02):
                continue
            for d in self.seg.segment(f.rgb, [concept]):
                if d.concept != concept or d.score < self.cfg.min_score:
                    continue
                try:
                    o = estimate_pose(f, d.mask, concept, kind or self.cfg.kinds.get(concept), self.cfg.estimator,
                                      provenance={"segmenter": getattr(self.seg, "name", ""), "score": round(float(d.score), 3)})
                except (FrameRejected, ValueError):
                    continue
                o = o.in_frame(np.linalg.inv(f.T_map_optical), f.optical_frame or f.sensor_id + "_color_optical_frame")
                out.append(o)
        return sorted(out, key=lambda o: -dict(o.provenance).get("score", 0))

    def track(self, prev: PoseObservation, frame: RGBDFrame) -> Optional[PoseObservation]:
        self._own([frame])
        return track_pose(frame, prev, ecfg=self.cfg.estimator)

    def collision(self, frames: Sequence[RGBDFrame], **kw) -> Dict[str, Any]:
        return collision_cloud(self._own(frames), **kw)

    def camera_observations(self, frames: Sequence[RGBDFrame]) -> List[Dict[str, Any]]:
        return [curobo_camera_observation(f) for f in self._own(frames)]


# --------------------------------------------------------------------------------------------------------- contract
REQUIRED_POSE_FIELDS = ("schema", "obs_id", "robot_id", "sensor_id", "stamp_s", "clock", "frame", "concept", "estimator",
                        "T", "cov6", "symmetry", "orientation_measured", "axes_frame", "quality", "measured",
                        "source_frames", "calibration_id", "target_source")


def validate_pose_record(rec: Dict[str, Any]) -> List[str]:
    """Shared perception <-> planning contract (crossbot-perception/pose-v1). [] when valid. Consumers (datagen
    perceived-target mode, code-as-policy fallback, G1 tray) must refuse records that fail it."""
    errs = [f"missing {k}" for k in REQUIRED_POSE_FIELDS if k not in rec]
    if errs:
        return errs
    conv = rec.get("conventions") or {}
    if not str(conv.get("T", "")).startswith("T_frame_object") or conv.get("handedness") != "right-handed":
        errs.append("conventions must declare T_frame_object and right-handed")
    cu = (rec.get("units") or {}).get("cov6") or {}
    if cu != {"pos_pos": "m^2", "pos_rot": "m*rad", "rot_rot": "rad^2"}:
        errs.append("units.cov6 blocks must be m^2 / m*rad / rad^2")
    if rec.get("axes_frame") != rec["frame"]:
        errs.append("axes_frame must equal frame")
    if not rec.get("clock") or not rec["source_frames"] or any(not isinstance(sf, dict) or not {"sensor_id", "stamp_s", "clock", "calibration_id"} <= sf.keys() for sf in rec["source_frames"]):
        errs.append("source_frames need sensor_id, stamp_s, clock, calibration_id")
    for sf in rec["source_frames"]:
        if not isinstance(sf, dict):
            continue
        tf = sf.get("transform") or {}
        if not {"parent_frame", "child_frame", "T_parent_child", "stamp_s", "clock", "calibration_id"} <= tf.keys():
            errs.append("source frame lacks capture-time transform")
            continue
        if abs(float(tf["stamp_s"]) - float(sf["stamp_s"])) > 0.02 or tf["clock"] != sf["clock"] or tf["calibration_id"] != sf["calibration_id"]:
            errs.append("stale or mismatched source transform")
        if not is_rigid(tf["T_parent_child"]):
            errs.append("source transform not rigid")
    q = rec.get("quality")
    if not isinstance(q, dict) or not {"valid_depth_px", "fitting_residual_m", "flags"} <= q.keys():
        errs.append("quality needs valid_depth_px, fitting_residual_m, flags")
    if rec["schema"] != POSE_SCHEMA:
        errs.append(f"schema {rec['schema']!r}")
    if rec["target_source"] != "perceived":
        errs.append("target_source must be 'perceived'")
    if not rec["measured"]:
        errs.append("measured is false")
    T = np.asarray(rec["T"], float); C = np.asarray(rec["cov6"], float)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)) or not np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-5):
        errs.append("T is not a finite rigid 4x4")
    if C.shape != (6, 6) or not np.all(np.isfinite(C)) or not np.allclose(C, C.T, atol=1e-12) \
            or np.min(np.linalg.eigvalsh(C)) < -1e-12 or np.min(np.diag(C)[:3]) <= 0:
        errs.append("cov6 must be a finite symmetric PSD 6x6 with positive position variance")
    om = list(rec["orientation_measured"])
    if len(om) != 3:
        errs.append("orientation_measured needs 3 flags")
    else:
        for k, ok in enumerate(om):
            if not ok and C.shape == (6, 6) and C[3 + k, 3 + k] < math.pi ** 2 - 1e-9:
                errs.append(f"rotation {k} unmeasured but variance {C[3 + k, 3 + k]:.3g} < pi^2")
    if not isinstance(rec.get("grasp_frames", {}), dict):
        errs.append("grasp_frames must be optional {name: {T, orientation_measured, axes_frame}}")
    else:
        for name, gf in rec.get("grasp_frames", {}).items():
            if not isinstance(gf, dict) or not {"T", "orientation_measured", "axes_frame"} <= gf.keys():
                errs.append(f"grasp {name} lacks observability metadata")
    if rec.get("surface_normal") is not None:
        n = np.asarray(rec["surface_normal"], float); nc = np.asarray(rec.get("surface_normal_cov"), float)
        if n.shape != (3,) or not np.isclose(np.linalg.norm(n), 1.0, atol=1e-5) or nc.shape != (3, 3) or not np.all(np.isfinite(nc)):
            errs.append("invalid surface normal/covariance")
    if not rec["source_frames"]:
        errs.append("source_frames empty")
    return errs
