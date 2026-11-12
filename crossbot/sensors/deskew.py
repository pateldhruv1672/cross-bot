"""Per-point motion compensation (deskew) for spinning / scanning lidars.

A lidar scan is collected over 100 ms while the robot moves; projecting every point with one sensor pose smears the
cloud (on the Go2 in the laptop pilot 1.3 % of world points ended below the floor). Each point carries its own time
(scan stamp + t_offset), so with the sensor pose as a function of time every point can be placed exactly:

    p_world = T_world_sensor(t_i) p_i                  (points_to_world)
    p_ref   = T_world_sensor(t_ref)^-1 T_world_sensor(t_i) p_i   (deskew: one consistent sensor frame at t_ref)

Poses come from a PoseHistory (simulator link poses each physics step, or an odometry/IMU estimate on hardware).
Rotation is interpolated by slerp, translation linearly. Pure NumPy.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    """(N,3,3) -> (N,4) wxyz, w >= 0."""
    R = np.asarray(R, float).reshape(-1, 3, 3)
    q = np.empty((len(R), 4))
    tr = np.trace(R, axis1=1, axis2=2)
    for i, m in enumerate(R):
        if tr[i] > 0:
            s = np.sqrt(tr[i] + 1.0) * 2
            q[i] = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            q[i] = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            q[i] = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            q[i] = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    return q


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (q[:, i] for i in range(4))
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - w * z); R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y); R[:, 2, 1] = 2 * (y * z + w * x); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _slerp(q0: np.ndarray, q1: np.ndarray, u: np.ndarray) -> np.ndarray:
    d = np.sum(q0 * q1, axis=1)
    q1 = np.where(d[:, None] < 0, -q1, q1)
    d = np.abs(d)
    out = np.empty_like(q0)
    lin = d > 0.9995
    out[lin] = q0[lin] + u[lin, None] * (q1[lin] - q0[lin])
    th = np.arccos(np.clip(d[~lin], -1, 1))
    s = np.sin(th)
    out[~lin] = (np.sin((1 - u[~lin]) * th) / s)[:, None] * q0[~lin] + (np.sin(u[~lin] * th) / s)[:, None] * q1[~lin]
    return out / np.linalg.norm(out, axis=1, keepdims=True)


class PoseHistory:
    """Time-stamped 4x4 poses (strictly increasing times), interpolated at arbitrary query times."""

    def __init__(self, max_len: int = 4000):
        self.max_len = max_len
        self._t: list = []
        self._T: list = []
        self._cache = None

    def add(self, t: float, T: np.ndarray) -> None:
        if self._t and t <= self._t[-1]:
            if t == self._t[-1]:
                self._T[-1] = np.asarray(T, float)
                self._cache = None
            return
        self._t.append(float(t))
        self._T.append(np.asarray(T, float))
        if len(self._t) > self.max_len:
            del self._t[0], self._T[0]
        self._cache = None

    def __len__(self):
        return len(self._t)

    @property
    def span(self):
        return (self._t[0], self._t[-1]) if self._t else (None, None)

    def _arrays(self):
        if self._cache is None:
            Ts = np.stack(self._T)
            self._cache = (np.asarray(self._t), Ts[:, :3, 3], _mat_to_quat(Ts[:, :3, :3]))
        return self._cache

    def covers(self, t0: float, t1: float, tol: float = 1e-6) -> bool:
        return bool(self._t) and self._t[0] <= t0 + tol and self._t[-1] >= t1 - tol

    def at(self, tq: Sequence[float]) -> np.ndarray:
        """(N,4,4) poses at times tq (clamped to the stored span)."""
        ts, P, Q = self._arrays()
        tq = np.clip(np.asarray(tq, float).ravel(), ts[0], ts[-1])
        if len(ts) == 1:
            return np.repeat(self._T[0][None], len(tq), axis=0)
        i = np.clip(np.searchsorted(ts, tq, side="right") - 1, 0, len(ts) - 2)
        u = (tq - ts[i]) / np.maximum(ts[i + 1] - ts[i], 1e-12)
        out = np.tile(np.eye(4), (len(tq), 1, 1))
        out[:, :3, :3] = _quat_to_mat(_slerp(Q[i], Q[i + 1], u))
        out[:, :3, 3] = P[i] + u[:, None] * (P[i + 1] - P[i])
        return out


def points_to_world(xyz: np.ndarray, t_abs: np.ndarray, history: PoseHistory, bins: int = 0) -> np.ndarray:
    """Each sensor-frame point with the sensor pose at its own time. bins > 0 groups points into that many time
    bins (one pose each) to bound cost for large clouds; 0 = exact per point."""
    xyz = np.asarray(xyz, float)
    t_abs = np.asarray(t_abs, float).ravel()
    if bins and len(t_abs) > bins:
        edges = np.linspace(t_abs.min(), t_abs.max(), bins + 1)
        k = np.clip(np.searchsorted(edges, t_abs, side="right") - 1, 0, bins - 1)
        Ts = history.at(0.5 * (edges[:-1] + edges[1:]))[k]
    else:
        Ts = history.at(t_abs)
    return np.einsum("nij,nj->ni", Ts[:, :3, :3], xyz) + Ts[:, :3, 3]


def deskew(xyz: np.ndarray, t_abs: np.ndarray, history: PoseHistory, t_ref: float, bins: int = 0) -> np.ndarray:
    """Points re-expressed in the sensor frame at t_ref (one rigid snapshot of the scan)."""
    pw = points_to_world(xyz, t_abs, history, bins)
    Tr = history.at([t_ref])[0]
    return (pw - Tr[:3, 3]) @ Tr[:3, :3]
