"""Depth odometry for the Go2 (translation only): frame-to-frame alignment of the robot's own depth points, projected to the
ground plane in a height band, with heading taken from the IMU attitude (yaw error < 1 deg in the cafe runs). Corrects the
translation of leg-inertial odometry, which keeps counting steps when the feet slip or the robot is blocked (run go2_a1: the
estimate advanced 0.96 m while the robot moved 0.13 m against a standing person). No map and no simulator state."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np


class DepthTranslationOdometry:
    def __init__(self, z_band=(0.12, 1.6), max_points=1500, iters=20, trim=0.8, max_shift=0.6, min_points=150,
                 max_resid=0.04, min_inliers=0.55):
        self.zb, self.max_points, self.iters, self.trim = z_band, max_points, iters, trim
        self.max_shift, self.min_points, self.max_resid, self.min_inliers = max_shift, min_points, max_resid, min_inliers
        self.prev = None            # (points xy relative to the base, heading-aligned), base estimate xy at that frame
        self.rng = np.random.default_rng(0)

    def _xy(self, pts_world: np.ndarray, base_xy) -> Optional[np.ndarray]:
        p = np.asarray(pts_world, float)
        p = p[(p[:, 2] > self.zb[0]) & (p[:, 2] < self.zb[1])]
        if len(p) < self.min_points:
            return None
        if len(p) > self.max_points:
            p = p[self.rng.choice(len(p), self.max_points, replace=False)]
        return p[:, :2] - np.asarray(base_xy[:2], float)[None, :]

    def update(self, pts_world: np.ndarray, base_xy, yaw: float = 0.0, max_dyaw_deg: float = 8.0) -> Optional[Dict[str, Any]]:
        """pts_world: this frame's depth points through the CURRENT estimate (yaw from the IMU). Returns the translation
        correction to add to the estimate (how far the leg-odometry displacement since the last frame was wrong), or None.
        Rigid 2D alignment about the robot (rotation within +-4 deg absorbs the camera latency while steering; heading itself
        stays with the IMU); skipped while turning faster than max_dyaw_deg between frames."""
        from scipy.spatial import cKDTree
        cur = self._xy(pts_world, base_xy)
        out = None
        b_now = np.asarray(base_xy[:2], float)
        if self.prev is not None and abs((yaw - self.prev[2] + np.pi) % (2 * np.pi) - np.pi) > np.radians(max_dyaw_deg):
            self.prev = (cur, b_now, yaw) if cur is not None else None
            return {"ok": False, "skipped": "turning", "dx": 0.0, "dy": 0.0, "inliers": 0.0, "resid": 0.0, "n": 0}
        if cur is not None and self.prev is not None:
            ref, ref_base = self.prev[0], self.prev[1]
            ref_rel = ref + ref_base[None, :] - b_now[None, :]          # reference points relative to the CURRENT base estimate
            tree = cKDTree(ref_rel)
            R = np.eye(2); t = np.zeros(2)
            for _ in range(self.iters):
                src = cur @ R.T + t
                d, i = tree.query(src, k=1, distance_upper_bound=0.5)
                ok = np.isfinite(d)
                if ok.sum() < self.min_points * 0.5:
                    break
                dd = d[ok]; keep = dd <= np.quantile(dd, self.trim)
                A = cur[ok][keep]; B = ref_rel[i[ok][keep]]
                ma, mb = A.mean(0), B.mean(0)
                Hm = (A - ma).T @ (B - mb)
                th = math.atan2(Hm[0, 1] - Hm[1, 0], Hm[0, 0] + Hm[1, 1])
                th = max(-math.radians(4.0), min(math.radians(4.0), th))
                Rn = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
                tn = mb - Rn @ ma
                done = np.linalg.norm(tn - t) < 1e-4 and abs(th - math.atan2(R[1, 0], R[0, 0])) < 1e-5
                R, t = Rn, tn
                if done:
                    break
            d, i = tree.query(cur @ R.T + t, k=1, distance_upper_bound=0.5)
            ok = np.isfinite(d)
            inl = float((d[ok] < 0.05).sum()) / max(len(cur), 1)
            resid = float(np.median(d[ok])) if ok.any() else 1.0
            good = inl >= self.min_inliers and resid <= self.max_resid and np.linalg.norm(t) <= self.max_shift
            # the robot's true position is where the reference sees it: estimate + t (rotation about the robot only)
            out = {"ok": bool(good), "dx": float(t[0]), "dy": float(t[1]), "dth_deg": round(math.degrees(math.atan2(R[1, 0], R[0, 0])), 2),
                   "inliers": round(inl, 3), "resid": round(resid, 4), "n": int(len(cur))}
        if cur is not None:
            corr = np.array([out["dx"], out["dy"]]) if out and out["ok"] else np.zeros(2)
            self.prev = (cur, b_now + corr, yaw)
        return out
