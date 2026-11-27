"""Scan-to-scan registration for a robot standing at one place: the MID-360's own earlier scans of the same static structure
are the reference, so the in-place displacement is measured to about a centimetre, far finer than scan-to-map against the
5 cm occupancy grid (g1pick4_r1 offline: map fixes at the station were 5-13 cm off truth). 2D point-to-plane ICP on points in
the given height band, outside `min_range_m` of the sensor (own arms, the tray and the station top stay out), trimmed by a
shrinking correspondence gate. Only line-like reference points (walls, table edges) take part, so a perfect self-match pairs
about 0.27 of the points (retry4 scans, [::4] subsample); the inlier gate sits below that. Inputs are world points through the ESTIMATED pose; the result is the shift (dx, dy, dyaw about
`base_xy`) that moves the current estimate onto the reference frame. No simulator state."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy.spatial import cKDTree


class ScanRegistrar2D:
    def __init__(self, z_band=(0.3, 2.4), min_range_m=1.0, max_range_m=12.0, k_normal=8, gates=(0.20, 0.10, 0.06, 0.04),
                 iters_per_gate=6, min_pairs=200, min_inlier_frac=0.15, max_rms_m=0.025, min_eig=0.15, voxel_m=0.02):
        self.zb, self.rmin, self.rmax = z_band, float(min_range_m), float(max_range_m)
        self.k, self.gates, self.ipg = int(k_normal), tuple(gates), int(iters_per_gate)
        self.min_pairs, self.min_frac, self.max_rms, self.min_eig, self.vox = int(min_pairs), float(min_inlier_frac), float(max_rms_m), float(min_eig), float(voxel_m)
        self.ref = None

    def _filter(self, pts, sensor_xy):
        p = np.asarray(pts, float)
        p = p[np.isfinite(p).all(1) & (p[:, 2] > self.zb[0]) & (p[:, 2] < self.zb[1])]
        r = np.linalg.norm(p[:, :2] - np.asarray(sensor_xy, float)[None, :2], axis=1)
        p = p[(r > self.rmin) & (r < self.rmax)][:, :2]
        if len(p) and self.vox > 0:
            _, idx = np.unique(np.floor(p / self.vox).astype(np.int64), axis=0, return_index=True)
            p = p[np.sort(idx)]
        return p

    def set_reference(self, clouds: Sequence[np.ndarray], sensor_xy) -> int:
        q = self._filter(np.vstack(clouds), sensor_xy)
        if len(q) < self.min_pairs:
            self.ref = None
            return len(q)
        tree = cKDTree(q)
        _, nb = tree.query(q, k=min(self.k, len(q)))
        nrm = np.zeros_like(q); ok = np.zeros(len(q), bool)
        for i in range(len(q)):
            c = q[nb[i]] - q[nb[i]].mean(0)
            w, v = np.linalg.eigh(c.T @ c)
            if w[1] > 1e-9 and w[0] / w[1] < 0.1:          # locally a line (wall / table edge): normal = smallest eigenvector
                nrm[i] = v[:, 0]; ok[i] = True
        self.ref = {"q": q[ok], "n": nrm[ok], "tree": cKDTree(q[ok])} if ok.sum() >= self.min_pairs else None
        return int(ok.sum())

    def register(self, pts, base_xy, sensor_xy) -> Dict[str, Any]:
        if self.ref is None:
            return {"ok": False, "reason": "no reference"}
        p0 = self._filter(pts, sensor_xy)
        if len(p0) < self.min_pairs:
            return {"ok": False, "reason": f"only {len(p0)} points beyond {self.rmin} m"}
        b = np.asarray(base_xy, float)[:2]
        tx = ty = th = 0.0
        q, n, tree = self.ref["q"], self.ref["n"], self.ref["tree"]
        res = None
        for gate in self.gates:
            for _ in range(self.ipg):
                c, s = math.cos(th), math.sin(th)
                rel = p0 - b
                p = np.c_[c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]] + b + [tx, ty]
                d, j = tree.query(p, distance_upper_bound=gate)
                m = np.isfinite(d)
                if m.sum() < self.min_pairs:
                    return {"ok": False, "reason": f"{int(m.sum())} pairs within {gate} m"}
                pm, qm, nm = p[m], q[j[m]], n[j[m]]
                r = np.einsum("ij,ij->i", pm - qm, nm)
                perp = np.c_[-(pm[:, 1] - b[1] - ty), pm[:, 0] - b[0] - tx]
                J = np.c_[nm, np.einsum("ij,ij->i", nm, perp)]
                H = J.T @ J; g = J.T @ r
                delta = -np.linalg.solve(H + 1e-9 * np.eye(3), g)
                tx += delta[0]; ty += delta[1]; th += delta[2]
                res = (r, H, m)
                if np.abs(delta[:2]).max() < 1e-4 and abs(delta[2]) < 1e-5:
                    break
        r, H, m = res
        rms = float(np.sqrt(np.mean(r ** 2))); frac = float(m.mean())
        eig = np.linalg.eigvalsh(H[:2, :2] / max(len(r), 1))
        out = {"dx": round(float(tx), 4), "dy": round(float(ty), 4), "dyaw_deg": round(math.degrees(th), 3), "pairs": int(m.sum()),
               "inlier_frac": round(frac, 3), "rms_m": round(rms, 4), "min_eig": round(float(eig[0]), 3)}
        why = None
        if frac < self.min_frac: why = f"inlier fraction {frac:.2f} < {self.min_frac}"
        elif rms > self.max_rms: why = f"rms {rms:.3f} m > {self.max_rms}"
        elif eig[0] < self.min_eig: why = f"under-constrained (min eigen {eig[0]:.2f} < {self.min_eig})"
        out["ok"] = why is None
        if why: out["reason"] = why
        return out
