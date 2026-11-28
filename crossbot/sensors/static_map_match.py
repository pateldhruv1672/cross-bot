"""Absolute re-anchoring for the Go2 from its own head depth: scan-to-map on STATIC structure only (walls, counters, fixed
tables in the layout prior's occupancy map). Movable chairs are removed from the map (cells within `seat_exclusion_m` of a mapped
seat) and so are depth points near seats; the caller removes points inside SAM 3 person masks. No scene change, no fiducials.

A correction is accepted only when (a) enough points lie on static structure after alignment, (b) the residual is small, (c) the
optimum is not at the search window edge, and (d) the fit is constrained in both x and y (score rises when the pose is shifted
along either axis), so a single straight wall cannot produce a correction along itself. The returned sigma comes from the
match quality. Inputs: robot-frame depth points through the ESTIMATED pose, the estimated pose, the map prior (fallback L1)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml


class StaticMapMatcher:
    def __init__(self, map_yaml, seat_exclusion_m=0.30, z_band=(0.15, 1.3), clip_m=0.30, inlier_m=0.06,
                 min_inliers=250, min_inlier_frac=0.45, max_resid_m=0.035, min_curv=0.006, step_xy=0.03, step_yaw_deg=1.0,
                 yaw_window_deg=3.0, max_points=1500):
        import cv2
        mp = Path(map_yaml)
        m = yaml.safe_load(mp.read_text())
        img = cv2.imread(str(mp.parent / m["image"]), cv2.IMREAD_GRAYSCALE)
        self.res, self.ox, self.oy = float(m["resolution"]), float(m["origin"][0]), float(m["origin"][1])
        self.h, self.w = img.shape
        occ = img < 50
        self.seats = []
        sem = next(iter(sorted(mp.parent.glob("*_semantic.json"))), None)
        if sem is not None:
            d = json.loads(sem.read_text())
            for s_ in d.get("seats") or []:
                if s_.get("pos"):
                    self.seats.append((float(s_["pos"][0]), float(s_["pos"][1])))
        self.seat_excl = float(seat_exclusion_m)
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        X = self.ox + (xx + 0.5) * self.res; Y = self.oy + (self.h - 1 - yy + 0.5) * self.res
        movable = np.zeros_like(occ)
        for sx, sy in self.seats:
            movable |= (X - sx) ** 2 + (Y - sy) ** 2 <= self.seat_excl ** 2
        self.static = occ & ~movable
        self._movable = movable
        # distance to the SURFACE of static structure (its boundary cells): depth only sees surfaces, and a field that is zero inside
        # thick obstacles would let points slide into walls and tables without cost
        free = img >= 250                     # only faces toward free floor are visible (not wall backs facing unknown space)
        edge = self.static & (cv2.dilate(free.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        self.edge = edge
        self.dt = np.minimum(cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5) * self.res, clip_m).astype(np.float32)
        self.zb, self.clip, self.inlier_m = z_band, clip_m, inlier_m
        self.min_inliers, self.min_frac, self.max_resid, self.min_curv = min_inliers, min_inlier_frac, max_resid_m, min_curv
        self.step, self.yaw_w, self.yaw_step, self.max_points = step_xy, yaw_window_deg, step_yaw_deg, max_points
        self.rng = np.random.default_rng(0)

    def _d(self, xy):
        c = ((xy[..., 0] - self.ox) / self.res).astype(np.int32)
        r = (self.h - 1 - ((xy[..., 1] - self.oy) / self.res)).astype(np.int32)
        ok = (c >= 0) & (c < self.w) & (r >= 0) & (r < self.h)
        v = np.full(xy.shape[:-1], self.clip, np.float32)
        v[ok] = self.dt[r[ok], c[ok]]
        return v

    def match(self, pts_world: np.ndarray, base_xy, sigma_xy: float) -> Dict[str, Any]:
        p = np.asarray(pts_world, float)
        p = p[np.isfinite(p).all(1) & (p[:, 2] > self.zb[0]) & (p[:, 2] < self.zb[1])]
        if self.seats and len(p):
            S = np.asarray(self.seats)
            dseat = np.min(np.linalg.norm(p[:, None, :2] - S[None, :, :], axis=2), axis=1)
            p = p[dseat > self.seat_excl + 0.05]
        if len(p) < self.min_inliers:
            return {"ok": False, "reason": f"only {len(p)} static-candidate points"}
        if len(p) > self.max_points:
            p = p[self.rng.choice(len(p), self.max_points, replace=False)]
        b = np.asarray(base_xy[:2], float)
        rel = p[:, :2] - b
        win = min(0.9, max(0.15, 2.5 * float(sigma_xy) + 0.1))
        g = np.arange(-win, win + 1e-9, self.step)
        gx, gy = np.meshgrid(g, g); offs = np.stack([gx.ravel(), gy.ravel()], 1)
        best = None
        for dyaw in np.radians(np.arange(-self.yaw_w, self.yaw_w + 1e-9, self.yaw_step)):
            c, s = math.cos(dyaw), math.sin(dyaw)
            rr = rel @ np.array([[c, s], [-s, c]])
            sc = self._d(b[None, None, :] + offs[:, None, :] + rr[None, :, :]).mean(axis=1)
            i = int(np.argmin(sc))
            if best is None or sc[i] < best[0]:
                best = (float(sc[i]), offs[i].copy(), float(dyaw), sc.reshape(gx.shape))
        sc0, off, dyaw, grid = best
        c, s = math.cos(dyaw), math.sin(dyaw)
        aligned = b + off + rel @ np.array([[c, s], [-s, c]])
        d = self._d(aligned)
        inl = d < self.inlier_m
        n_in, frac = int(inl.sum()), float(inl.mean())
        resid = float(np.median(d[inl])) if n_in else 1.0
        # constraint in both axes: score rise when shifted 0.1 m along x and along y from the optimum
        def rise(dv):
            return float(np.mean(self._d(aligned + dv) ) - np.mean(d))
        cx = min(rise(np.array([0.1, 0.0])), rise(np.array([-0.1, 0.0])))
        cy = min(rise(np.array([0.0, 0.1])), rise(np.array([0.0, -0.1])))
        edge = max(abs(off[0]), abs(off[1])) >= win - 1e-6
        reason = None
        if n_in < self.min_inliers: reason = f"{n_in} points on static structure (< {self.min_inliers})"
        elif frac < self.min_frac: reason = f"inlier fraction {frac:.2f} (< {self.min_frac})"
        elif resid > self.max_resid: reason = f"residual {resid:.3f} m"
        elif edge: reason = "optimum at the search window edge"
        elif cx < self.min_curv or cy < self.min_curv: reason = f"under-constrained (rise x {cx:.4f}, y {cy:.4f})"
        sig = max(0.15, 1.5 * resid + 0.02 + self.step)   # go2_a15: true error 0.15 m right after accepted matches if reason is None else None
        return {"ok": reason is None, "reason": reason, "dx": round(float(off[0]), 3), "dy": round(float(off[1]), 3),
                "dyaw_deg": round(math.degrees(dyaw), 2), "inliers": n_in, "inlier_frac": round(frac, 3), "resid_m": round(resid, 4),
                "rise_x": round(cx, 4), "rise_y": round(cy, 4), "window_m": round(win, 2), "n": int(len(p)), "sigma_xy_m": sig}


class LayeredMapMatcher(StaticMapMatcher):
    """Static-map scan matcher over height-banded prior maps (one occupancy layer per z band, e.g. base furniture below
    1.1 m and wall units above). Each scan point is scored against the layer of its own height band, so geometry that is
    set back at one height (wall cabinets above deeper base cabinets) is no longer read as a point inside an obstacle.
    Search, scoring and every acceptance threshold are those of StaticMapMatcher; yaw_window_deg is the search range only."""

    def __init__(self, layers, base_map_yaml, **kw):
        super().__init__(base_map_yaml, z_band=(min(b[0] for _, b in layers), max(b[1] for _, b in layers)), **kw)
        import cv2
        self.layers = []
        for yml, band in layers:
            mp = Path(yml); m = yaml.safe_load(mp.read_text())
            img = cv2.imread(str(mp.parent / m["image"]), cv2.IMREAD_GRAYSCALE)
            assert img.shape == (self.h, self.w) and abs(float(m["resolution"]) - self.res) < 1e-9, "layers must share the base grid"
            occ = img < 50
            static = occ & ~self._movable
            free = img >= 250
            edge = static & (cv2.dilate(free.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            dt = np.minimum(cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5) * self.res, self.clip).astype(np.float32)
            self.layers.append((tuple(band), dt))

    def _dl(self, xy, li):
        c = ((xy[..., 0] - self.ox) / self.res).astype(np.int32)
        r = (self.h - 1 - ((xy[..., 1] - self.oy) / self.res)).astype(np.int32)
        ok = (c >= 0) & (c < self.w) & (r >= 0) & (r < self.h)
        v = np.full(xy.shape[:-1], self.clip, np.float32)
        D = np.stack([dt for _, dt in self.layers])
        L = np.broadcast_to(li, xy.shape[:-1])
        v[ok] = D[L[ok], r[ok], c[ok]]
        return v

    def match(self, pts_world, base_xy, sigma_xy):
        p = np.asarray(pts_world, float)
        p = p[np.isfinite(p).all(1)]
        li = np.full(len(p), -1, int)
        for k, (band, _) in enumerate(self.layers):
            li[(p[:, 2] > band[0]) & (p[:, 2] <= band[1])] = k
        p, li = p[li >= 0], li[li >= 0]
        if self.seats and len(p):
            S = np.asarray(self.seats)
            keep = np.min(np.linalg.norm(p[:, None, :2] - S[None, :, :], axis=2), axis=1) > self.seat_excl + 0.05
            p, li = p[keep], li[keep]
        if len(p) < self.min_inliers:
            return {"ok": False, "reason": f"only {len(p)} static-candidate points"}
        if len(p) > self.max_points:
            sel = self.rng.choice(len(p), self.max_points, replace=False); p, li = p[sel], li[sel]
        b = np.asarray(base_xy[:2], float); rel = p[:, :2] - b
        win = min(0.9, max(0.15, 2.5 * float(sigma_xy) + 0.1))
        g = np.arange(-win, win + 1e-9, self.step); gx, gy = np.meshgrid(g, g); offs = np.stack([gx.ravel(), gy.ravel()], 1)
        best = None
        for dyaw in np.radians(np.arange(-self.yaw_w, self.yaw_w + 1e-9, self.yaw_step)):
            c, s = math.cos(dyaw), math.sin(dyaw)
            rr = rel @ np.array([[c, s], [-s, c]])
            sc = self._dl(b[None, None, :] + offs[:, None, :] + rr[None, :, :], li[None, :]).mean(axis=1)
            i = int(np.argmin(sc))
            if best is None or sc[i] < best[0]:
                best = (float(sc[i]), offs[i].copy(), float(dyaw))
        sc0, off, dyaw = best
        c, s = math.cos(dyaw), math.sin(dyaw)
        aligned = b + off + rel @ np.array([[c, s], [-s, c]])
        d = self._dl(aligned, li)
        inl = d < self.inlier_m; n_in, frac = int(inl.sum()), float(inl.mean())
        resid = float(np.median(d[inl])) if n_in else 1.0
        def rise(dv):
            return float(np.mean(self._dl(aligned + dv, li)) - np.mean(d))
        cx = min(rise(np.array([0.1, 0.0])), rise(np.array([-0.1, 0.0])))
        cy = min(rise(np.array([0.0, 0.1])), rise(np.array([0.0, -0.1])))
        edge = max(abs(off[0]), abs(off[1])) >= win - 1e-6
        reason = None
        if n_in < self.min_inliers: reason = f"{n_in} points on static structure (< {self.min_inliers})"
        elif frac < self.min_frac: reason = f"inlier fraction {frac:.2f} (< {self.min_frac})"
        elif resid > self.max_resid: reason = f"residual {resid:.3f} m"
        elif edge: reason = "optimum at the search window edge"
        elif cx < self.min_curv or cy < self.min_curv: reason = f"under-constrained (rise x {cx:.4f}, y {cy:.4f})"
        sig = max(0.15, 1.5 * resid + 0.02 + self.step)
        return {"ok": reason is None, "reason": reason, "dx": round(float(off[0]), 3), "dy": round(float(off[1]), 3),
                "dyaw_deg": round(math.degrees(dyaw), 2), "inliers": n_in, "inlier_frac": round(frac, 3), "resid_m": round(resid, 4),
                "rise_x": round(cx, 4), "rise_y": round(cy, 4), "window_m": round(win, 2), "n": int(len(p)), "sigma_xy_m": sig,
                "layers": [list(bd) for bd, _ in self.layers], "per_layer_points": [int((li == k).sum()) for k in range(len(self.layers))]}
