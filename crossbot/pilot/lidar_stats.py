"""What a robot's lidar actually sees in the scene: per-scan statistics in the world frame and a top-down figure.
Pure NumPy (+ OpenCV for the figure); the launcher feeds scans from crossbot.sensors.isaac_rig."""
from __future__ import annotations

import numpy as np


def to_world(xyz, T):
    xyz = np.asarray(xyz, np.float64)
    return xyz @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]


def scan_stats(pts_w, robot_xy, near_r=1.5, low_z=(0.05, 1.0), floor_z=0.05) -> dict:
    """Counts for one scan in the world frame: all returns, floor returns, returns within ``near_r`` m (horizontal) of
    the robot between ``low_z`` (chair / table / low-obstacle band), and their nearest horizontal distance."""
    p = np.asarray(pts_w, np.float64)
    if p.size == 0:
        return {"n": 0, "floor": 0, "near_low": 0, "near_low_min_xy_m": None, "z_min": None, "z_max": None}
    d = np.hypot(p[:, 0] - robot_xy[0], p[:, 1] - robot_xy[1])
    low = (p[:, 2] > low_z[0]) & (p[:, 2] < low_z[1]) & (d < near_r)
    return {"n": int(len(p)), "floor": int((p[:, 2] < floor_z).sum()), "near_low": int(low.sum()),
            "near_low_min_xy_m": round(float(d[low].min()), 3) if low.any() else None,
            "z_min": round(float(p[:, 2].min()), 3), "z_max": round(float(p[:, 2].max()), 3)}


def topdown(path, m, layers, robots=(), px_per_m=60, z_band=(0.05, 2.0)):
    """Top-down PNG: the Nav2 map (grey = occupied) with world-frame points of each layer ``(pts_w, bgr)``, only points in
    ``z_band`` (floor and ceiling hits removed), and robot markers ``(x, y, bgr, label)``."""
    import cv2
    occ, res, (ox, oy) = m["occupied"], m["res"], m["origin"]
    h, w = occ.shape
    W, H = int(w * res * px_per_m), int(h * res * px_per_m)
    img = np.full((H, W, 3), 255, np.uint8)
    # occupied row 0 is the map's lowest y (preflight.load_map); image row 0 is the top (highest y)
    big = cv2.resize(np.flipud(occ).astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_NEAREST)
    img[big > 0] = (200, 200, 200)

    def px(x, y):
        return ((np.asarray(x) - ox) * px_per_m).astype(int), (H - 1 - (np.asarray(y) - oy) * px_per_m).astype(int)
    for pts, bgr in layers:
        p = np.asarray(pts)
        if p.size == 0:
            continue
        p = p[(p[:, 2] > z_band[0]) & (p[:, 2] < z_band[1])]
        u, v = px(p[:, 0], p[:, 1])
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        img[v[ok], u[ok]] = bgr
    for x, y, bgr, label in robots:
        u, v = px(x, y)
        cv2.circle(img, (int(u), int(v)), 9, bgr, 2, cv2.LINE_AA)
        cv2.putText(img, label, (int(u) + 11, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)
    return {"path": str(path), "size": [W, H]}
