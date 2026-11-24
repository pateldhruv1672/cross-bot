"""Tray perception geometry on synthetic point clouds (no simulator): known tray poses, cup occlusion, sensor noise."""
import math

import numpy as np
import pytest

from crossbot.robots.g1 import tray_perception as TP
from crossbot.robots.g1.tray import TraySpec

SPEC = TraySpec()


def _R(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def synth(T, rng, noise=0.002, crop_x=None, drop_end=None):
    lx, ly, h, wt, bt = SPEC.depth_x, SPEC.length_y, SPEC.height, SPEC.wall, SPEC.bottom
    g = rng.uniform([-lx / 2 + wt, -ly / 2 + wt], [lx / 2 - wt, ly / 2 - wt], (6000, 2))
    pts = [np.c_[g, np.full(len(g), bt)]]
    g = rng.uniform([-lx / 2, -ly / 2], [lx / 2, ly / 2], (20000, 2))
    g = g[(np.abs(g[:, 0]) > lx / 2 - wt) | (np.abs(g[:, 1]) > ly / 2 - wt)]
    pts.append(np.c_[g, np.full(len(g), h)])
    z = rng.uniform(bt, h, 1500); y = rng.uniform(-ly / 2 + wt, ly / 2 - wt, 1500)
    pts.append(np.c_[np.full(1500, lx / 2 - wt), y, z])                 # far inner wall
    P = np.vstack(pts)
    for cx, cy, r in [(0.08, 0.10, 0.05), (-0.08, 0.10, 0.05), (0.08, -0.10, 0.04), (-0.08, -0.10, 0.04)]:
        P = P[(P[:, 0] - cx) ** 2 + (P[:, 1] - cy) ** 2 > r * r]      # cups hide the floor under them
    if drop_end is not None:
        P = P[P[:, 1] * drop_end < ly / 2 - 0.03]
    P = P @ T[:3, :3].T + T[:3, 3] + rng.normal(0, noise, (len(P), 3))
    if crop_x is not None:
        P = P[P[:, 0] < crop_x]
    return P


def test_full_view_accuracy():
    rng = np.random.default_rng(1)
    worst = np.zeros(3)
    for _ in range(25):
        T = np.eye(4); T[:3, :3] = _R(*rng.uniform(-0.05, 0.05, 2), rng.uniform(-0.25, 0.25))
        T[:3, 3] = [0.3 + rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), -0.01]
        est = TP.estimate_tray_pose(synth(T, rng))
        e = TP.pose_error(est.T, T)
        worst = np.maximum(worst, [e["pos_m"], abs(e["yaw_deg"]), e["normal_deg"]])
        assert not est.partial["x"] and not est.partial["y"]
        assert abs(est.rim_check_m - (SPEC.height - SPEC.bottom)) < 0.006
    assert worst[0] < 0.006 and worst[1] < 1.0 and worst[2] < 0.6, worst


def test_cropped_far_edge_keeps_near_edge():
    rng = np.random.default_rng(2)
    T = np.eye(4); T[:3, 3] = [0.3, 0.0, -0.01]
    est = TP.estimate_tray_pose(synth(T, rng, crop_x=0.40))
    assert est.partial["x"] and not est.partial["y"]
    assert TP.pose_error(est.T, T)["pos_m"] < 0.008


def test_occluded_end_uses_prior_edge():
    rng = np.random.default_rng(3)
    T = np.eye(4); T[:3, 3] = [0.3, 0.02, -0.01]
    prior = T.copy(); prior[1, 3] += 0.01
    est = TP.estimate_tray_pose(synth(T, rng, drop_end=1), prior=prior)
    assert est.partial["y"]
    assert TP.pose_error(est.T, T)["pos_m"] < 0.008


def test_too_few_points_returns_none():
    assert TP.estimate_tray_pose(np.zeros((10, 3))) is None


def test_cups_on_tray_and_tilt():
    T = np.eye(4); T[:3, :3] = _R(math.radians(5), 0, 0); T[:3, 3] = [0.3, 0, 0.8]
    assert abs(TP.tilt_deg(T) - 5.0) < 1e-6
    roll, pitch = TP.roll_pitch(T)
    assert abs(math.degrees(roll) - 5.0) < 1e-6 and abs(pitch) < 1e-9
    rng = np.random.default_rng(4)
    on = rng.normal([0.08, 0.10, 0.05], 0.01, (200, 3)) @ T[:3, :3].T + T[:3, 3]
    off = rng.normal([0.08, 0.40, 0.05], 0.01, (200, 3)) @ T[:3, :3].T + T[:3, 3]
    r = TP.cups_on_tray([on, off, on[:5]], T)
    assert [c["on_tray"] for c in r] == [True, False, False]


def test_plane_fit_memory_is_linear_in_points():
    """Regression: refinement must not build an N x N matrix (full SVD used ~25 GB at 46k points)."""
    import tracemalloc
    rng = np.random.default_rng(1)
    P = np.c_[rng.uniform(-0.3, 0.3, (60000, 2)), rng.normal(0, 0.001, 60000)]
    tracemalloc.start()
    n, d, inl = TP.fit_plane_ransac(P, iters=20)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert abs(n[2]) > 0.999 and inl.mean() > 0.95
    assert peak < 200e6, peak
