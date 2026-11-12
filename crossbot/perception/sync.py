"""Capture-time synchronisation: colour/depth pairing, camera_info consistency and transform lookup AT the image
stamp (interpolated between bracketing samples, never extrapolated, never "latest")."""
from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from .geometry import is_rigid
from .types import FrameRejected, RGBDFrame


def _quat_from_R(R):
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2; w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s; y = (R[0, 2] - R[2, 0]) / s; z = (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s; y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = np.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s; y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s; y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    q = np.array([w, x, y, z]); return q / np.linalg.norm(q)


def _R_from_quat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _slerp(q0, q1, a):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1 = -q1; d = -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0); return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)


class TransformBuffer:
    """Time-indexed parent<-child poses. lookup(t) interpolates between the samples bracketing t when they are at most
    max_gap_s apart; an exact sample within tol_s is returned as is; anything else raises FrameRejected."""

    def __init__(self, max_gap_s: float = 0.1, tol_s: float = 1e-3, maxlen: int = 2000):
        self.max_gap_s, self.tol_s, self.maxlen = max_gap_s, tol_s, maxlen
        self._t: Dict[Tuple[str, str], List[float]] = {}
        self._T: Dict[Tuple[str, str], List[np.ndarray]] = {}

    def add(self, parent: str, child: str, stamp_s: float, T) -> None:
        T = np.asarray(T, float)
        if not is_rigid(T, 1e-3):
            raise FrameRejected(f"non-rigid transform {parent}->{child} at {stamp_s}")
        k = (parent, child)
        ts = self._t.setdefault(k, []); Ts = self._T.setdefault(k, [])
        i = bisect.bisect_left(ts, stamp_s)
        if i < len(ts) and abs(ts[i] - stamp_s) < 1e-12:
            Ts[i] = T; return
        ts.insert(i, float(stamp_s)); Ts.insert(i, T)
        if len(ts) > self.maxlen:
            del ts[0]; del Ts[0]

    def lookup(self, parent: str, child: str, stamp_s: float) -> np.ndarray:
        k = (parent, child)
        ts = self._t.get(k)
        if not ts:
            raise FrameRejected(f"no transform {parent}->{child}")
        i = bisect.bisect_left(ts, stamp_s)
        for j in (i - 1, i):
            if 0 <= j < len(ts) and abs(ts[j] - stamp_s) <= self.tol_s:
                return self._T[k][j].copy()
        if i == 0 or i == len(ts):
            raise FrameRejected(f"transform {parent}->{child} at {stamp_s:.4f} outside buffered range "
                                f"[{ts[0]:.4f}, {ts[-1]:.4f}] (no extrapolation)")
        t0, t1 = ts[i - 1], ts[i]
        if t1 - t0 > self.max_gap_s:
            raise FrameRejected(f"transform gap {t1 - t0:.3f} s > {self.max_gap_s} s around {stamp_s:.4f}")
        a = (stamp_s - t0) / (t1 - t0)
        A, B = self._T[k][i - 1], self._T[k][i]
        q = _slerp(_quat_from_R(A[:3, :3]), _quat_from_R(B[:3, :3]), a)
        T = np.eye(4); T[:3, :3] = _R_from_quat(q); T[:3, 3] = (1 - a) * A[:3, 3] + a * B[:3, 3]
        return T


def check_frame(f: RGBDFrame, max_pose_dt_s: float = 1e-3, max_depth_dt_s: float = 1e-3) -> None:
    """Reject frames whose images, intrinsics, pose or stamps disagree. Raises FrameRejected."""
    K = f.intrinsics
    if f.rgb is None or f.rgb.ndim != 3 or f.rgb.shape[:2] != (K.height, K.width):
        raise FrameRejected(f"{f.key}: rgb shape {None if f.rgb is None else f.rgb.shape} != intrinsics {(K.height, K.width)}")
    if f.depth_m is not None:
        if f.depth_m.shape != (K.height, K.width):
            raise FrameRejected(f"{f.key}: depth not registered to colour ({f.depth_m.shape})")
        if f.depth_stamp_s is not None and abs(f.depth_stamp_s - f.stamp_s) > max_depth_dt_s:
            raise FrameRejected(f"{f.key}: depth stamp {f.depth_stamp_s} vs colour {f.stamp_s}")
    if abs(f.pose_stamp_s - f.stamp_s) > max_pose_dt_s:
        raise FrameRejected(f"{f.key}: pose stamp {f.pose_stamp_s} != capture stamp {f.stamp_s}")
    if not is_rigid(f.T_map_optical, 1e-3):
        raise FrameRejected(f"{f.key}: T_map_optical not rigid")


@dataclass
class _Msg:
    stamp_s: float
    data: object


class RGBDPairer:
    """Bounded pairing of colour and aligned-depth messages by stamp (|dt| <= slop_s). Unpaired messages older than the
    newest by more than horizon_s are dropped and counted. Never blocks; queues are bounded."""

    def __init__(self, slop_s: float = 0.005, horizon_s: float = 0.5, maxlen: int = 30):
        self.slop_s, self.horizon_s = slop_s, horizon_s
        self.color: Deque[_Msg] = deque(maxlen=maxlen)
        self.depth: Deque[_Msg] = deque(maxlen=maxlen)
        self.stats = {"paired": 0, "dropped_color": 0, "dropped_depth": 0}

    def push_color(self, stamp_s, img):
        self.color.append(_Msg(float(stamp_s), img)); return self._match()

    def push_depth(self, stamp_s, depth):
        self.depth.append(_Msg(float(stamp_s), depth)); return self._match()

    def _match(self):
        out = []
        for c in list(self.color):
            best = None
            for d in self.depth:
                dt = abs(d.stamp_s - c.stamp_s)
                if dt <= self.slop_s and (best is None or dt < abs(best.stamp_s - c.stamp_s)):
                    best = d
            if best is not None:
                out.append((c.stamp_s, c.data, best.stamp_s, best.data))
                self.color.remove(c); self.depth.remove(best); self.stats["paired"] += 1
        newest = max([m.stamp_s for m in self.color] + [m.stamp_s for m in self.depth] + [float("-inf")])
        for q, key in ((self.color, "dropped_color"), (self.depth, "dropped_depth")):
            while q and q[0].stamp_s < newest - self.horizon_s:
                q.popleft(); self.stats[key] += 1
        return out
