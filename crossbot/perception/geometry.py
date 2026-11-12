"""Metric geometry from a mask + registered depth: back-projection, robust centroid, extent and uncertainty."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .types import CameraIntrinsics, DepthModel, FrameRejected

CHI2_3_99 = 11.345   # chi-square 3 dof, 99%


def is_rigid(T, tol: float = 1e-4) -> bool:
    T = np.asarray(T, float)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        return False
    R = T[:3, :3]
    return (np.allclose(R @ R.T, np.eye(3), atol=tol) and abs(np.linalg.det(R) - 1.0) < tol
            and np.allclose(T[3], [0, 0, 0, 1], atol=tol))


def transform_points(T, pts) -> np.ndarray:
    pts = np.asarray(pts, float).reshape(-1, 3)
    T = np.asarray(T, float)
    return pts @ T[:3, :3].T + T[:3, 3]


def erode(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """3x3 binary erosion (numpy only). Removes boundary pixels where colour and depth edges disagree."""
    m = np.asarray(mask, bool)
    for _ in range(max(0, int(iterations))):
        p = np.pad(m, 1, constant_values=False)
        out = np.ones_like(m)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                out &= p[dy:dy + m.shape[0], dx:dx + m.shape[1]]
        m = out
    return m


def backproject(depth_m: np.ndarray, K: CameraIntrinsics, mask: Optional[np.ndarray] = None,
                dm: Optional[DepthModel] = None):
    """Pixels inside mask with valid depth -> (N,3) points in the colour optical frame, plus (N,2) pixel coords and
    the count of mask pixels. Invalid: 0, NaN, inf, outside [min_m, max_m]."""
    z = np.asarray(depth_m, np.float64)
    if z.shape != (K.height, K.width):
        raise FrameRejected(f"depth shape {z.shape} != intrinsics {(K.height, K.width)}")
    m = np.ones_like(z, bool) if mask is None else np.asarray(mask, bool)
    if m.shape != z.shape:
        raise FrameRejected(f"mask shape {m.shape} != depth shape {z.shape}")
    valid = np.isfinite(z) & (z > 0)
    if dm is not None:
        valid &= (z >= dm.min_m) & (z <= dm.max_m)
    sel = m & valid
    v, u = np.nonzero(sel)
    zz = z[v, u]
    x = (u + 0.0 - K.cx) * zz / K.fx      # pixel centres: u integer index == pixel centre convention of the renderer
    y = (v + 0.0 - K.cy) * zz / K.fy
    return np.stack([x, y, zz], 1), np.stack([u, v], 1), int(m.sum())


def project(T_map_optical, K: CameraIntrinsics, p_map):
    """Map point -> (u, v, z_optical). z <= 0 means behind the camera."""
    T_om = np.linalg.inv(np.asarray(T_map_optical, float))
    p = transform_points(T_om, p_map)[0]
    if p[2] <= 1e-9:
        return float("nan"), float("nan"), float(p[2])
    return float(K.fx * p[0] / p[2] + K.cx), float(K.fy * p[1] / p[2] + K.cy), float(p[2])


def measure_object(depth_m, K: CameraIntrinsics, mask, T_map_optical, dm: DepthModel, *, erode_px: int = 2,
                   min_points: int = 30, mad_k: float = 3.0, min_band_m: float = 0.02, pose_sigma_m: float = 0.0,
                   return_points: bool = False, view_k_ray: float = 0.5, view_k_lat: float = 0.25) -> Dict:
    """Robust visible-surface geometry of one masked object.

    1. erode the mask (colour/depth edge bleed), keep valid in-range depth;
    2. depth inliers: |z - median(z)| <= max(mad_k * 1.4826 * MAD(z), min_band_m) (rejects background seen through or
       around the object and foreground occluders);
    3. centroid = mean of inliers transformed to the map frame; extent = 2-98 percentile per map axis;
    4. covariance = sample covariance / n (centroid standard error, inflated x4 for spatially correlated stereo noise)
       + per-point stereo depth noise along the mean viewing ray / n_eff + pose_sigma^2 I  (= cov_measurement)
       + view-dependence of a surface centroid: (0.5 * size)^2 along the ray, (0.25 * size)^2 across it (= cov).
    The centroid is of the VISIBLE SURFACE, not the object's volumetric centre or a grasp point."""
    if not is_rigid(T_map_optical):
        raise FrameRejected("T_map_optical is not a rigid transform")
    mask = np.asarray(mask, bool)
    out = {"n_mask_px": int(mask.sum()), "quality": [], "measured": False, "centroid": None, "cov": None,
           "extent": None, "n_points": 0, "n_inliers": 0, "valid_fraction": 0.0, "depth_median": None,
           "extent_lower_bound": False}
    if out["n_mask_px"] == 0:
        out["quality"].append("empty_mask"); return out
    ys, xs = np.nonzero(mask)
    if xs.min() == 0 or ys.min() == 0 or xs.max() == K.width - 1 or ys.max() == K.height - 1:
        out["quality"].append("mask_touches_image_border"); out["extent_lower_bound"] = True
    m2 = erode(mask, erode_px) if erode_px > 0 else mask
    if m2.sum() < max(10, 0.1 * mask.sum()):
        m2 = mask
        out["quality"].append("too_thin_to_erode")
    pts, uv, n_m = backproject(depth_m, K, m2, dm)
    out["n_points"] = int(len(pts))
    out["valid_fraction"] = float(len(pts) / max(1, n_m))
    if len(pts) < min_points:
        out["quality"].append("insufficient_valid_depth"); return out
    z = pts[:, 2]
    layer, mixed = depth_layer(z, dm, min_band_m)
    zl = z[layer]
    med = float(np.median(zl)); mad = float(np.median(np.abs(zl - med)))
    band = max(mad_k * 1.4826 * mad, min_band_m)
    inl = layer & (np.abs(z - med) <= band)
    P = pts[inl]
    out["n_inliers"] = int(len(P)); out["depth_median"] = med
    if len(P) < min_points:
        out["quality"].append("insufficient_inliers"); return out
    if out["valid_fraction"] < 0.3:
        out["quality"].append("low_valid_depth_fraction")
    if mixed or len(P) < 0.6 * len(pts):
        out["quality"].append("mixed_depth_layers")   # mask covers background / an occluder as well
    if med > 0.8 * dm.max_m:
        out["quality"].append("near_max_range")
    Pm = transform_points(T_map_optical, P)
    c = Pm.mean(0)
    n = len(Pm)
    n_eff = max(1.0, n / 25.0)          # stereo noise is spatially correlated (~5x5 px matching window)
    S = np.cov(Pm.T) if n > 3 else np.zeros((3, 3))
    cov = 4.0 * S / n
    R = np.asarray(T_map_optical, float)[:3, :3]
    ray = R @ (P.mean(0) / max(np.linalg.norm(P.mean(0)), 1e-9))
    sz = float(np.sqrt(np.mean(np.square(dm.sigma_z(P[:, 2])))))
    cov_meas = cov + (sz ** 2 / n_eff) * np.outer(ray, ray) + (pose_sigma_m ** 2) * np.eye(3) + 1e-6 * np.eye(3)
    lo = np.percentile(Pm, 2, axis=0); hi = np.percentile(Pm, 98, axis=0)
    ext = hi - lo
    # view dependence: a visible-surface centroid moves with the viewpoint by up to ~half the object size (mostly along
    # the viewing ray). This term makes centroids of one object from different views statistically compatible.
    e = float(np.median(ext))
    cov = cov_meas + (view_k_ray * e) ** 2 * np.outer(ray, ray) + (view_k_lat * e) ** 2 * (np.eye(3) - np.outer(ray, ray))
    out.update({"measured": True, "centroid": c, "cov": cov, "cov_measurement": cov_meas, "extent": ext, "aabb_min": lo,
                "aabb_max": hi, "sigma_z_point_m": sz})
    if out["valid_fraction"] < 0.5:
        out["extent_lower_bound"] = True
    if return_points:
        out["points_map"] = Pm; out["pixels"] = uv[inl]
    return out


def depth_layer(z: np.ndarray, dm: DepthModel, min_gap_m: float = 0.02):
    """Split depths into layers at gaps larger than max(min_gap_m, 4 sigma_z) and keep the most populated layer. When
    the two largest layers are within 20 % in size, keep the NEARER one (mask bleed is usually background) and report
    mixed=True. Continuous slanted surfaces stay one layer."""
    order = np.argsort(z); zs = z[order]
    gaps = np.diff(zs)
    thr = np.maximum(min_gap_m, 4.0 * dm.sigma_z(zs[:-1]))
    cuts = np.nonzero(gaps > thr)[0]
    if len(cuts) == 0:
        return np.ones(len(z), bool), False
    bounds = np.concatenate([[0], cuts + 1, [len(zs)]])
    sizes = np.diff(bounds)
    rank = np.argsort(-sizes)
    best = rank[0]; mixed = False
    if len(rank) > 1 and sizes[rank[1]] >= 0.8 * sizes[best]:
        best = min(rank[0], rank[1]); mixed = True          # lower index = nearer
    elif len(rank) > 1 and sizes[rank[1]] >= 0.25 * sizes[best]:
        mixed = True
    keep = np.zeros(len(z), bool)
    keep[order[bounds[best]:bounds[best + 1]]] = True
    return keep, mixed


def mahalanobis2(a, Sa, b, Sb) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    S = np.asarray(Sa, float) + np.asarray(Sb, float)
    try:
        return float(d @ np.linalg.solve(S, d))
    except np.linalg.LinAlgError:
        return float("inf")
