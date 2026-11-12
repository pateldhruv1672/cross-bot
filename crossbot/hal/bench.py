"""Bench interface: what the runner needs from a robot station, identical for the Isaac twin and the real bench.

read_state()  -> arm -> {q (7 rad), gripper (0..1), gripper_raw, t, tcp_T_base (4x4), tcp_world (3,), error_code}
read_frames() -> (frames: cam -> {rgb, depth_mm, aligned_mm}, T_world_cam: cam -> 4x4 colour optical, t_sensor: cam -> s)
send(cmd)     -> arm -> {q, gripper}   (already safety-filtered)
hold()        -> keep the current pose
meta()        -> episode meta fields (cameras with intrinsics/serials, arms, calibration id, source)
"""
from __future__ import annotations
import time
from typing import Any, Dict, Optional
import numpy as np
from .contract import ARMS, XARM_CAMERAS


class FakeBench:
    """Deterministic stand-in for tests: first-order joint response, small synthetic images, fixed camera poses."""
    def __init__(self, cams=XARM_CAMERAS, h: int = 48, w: int = 64, tau_s: float = 0.1, clock=time.time, source: str = "fake"):
        self.cams, self.h, self.w, self.tau, self.clock, self.source = cams, h, w, tau_s, clock, source
        self.q = {a: np.radians([0, -30, 0, 30, 0, 60, 0]) for a in ARMS}
        self.g = {a: 0.0 for a in ARMS}
        self.target = {a: None for a in ARMS}
        self.sent = []
        self._t = clock(); self.error_code = 0

    def _advance(self):
        now = self.clock(); dt = max(0.0, now - self._t); self._t = now
        k = 1 - np.exp(-dt / self.tau) if self.tau > 0 else 1.0
        for a in ARMS:
            if self.target[a] is not None:
                self.q[a] = self.q[a] + k * (self.target[a]["q"] - self.q[a]); self.g[a] = self.g[a] + k * (self.target[a]["gripper"] - self.g[a])

    def read_state(self):
        self._advance(); now = self.clock(); out = {}
        for i, a in enumerate(ARMS):
            T = np.eye(4); T[:3, 3] = [(-0.25 if a == "left" else 0.25) + 0.05 * self.q[a][0], 0.10, 1.10]
            out[a] = {"q": self.q[a].copy(), "gripper": float(self.g[a]), "gripper_raw": float(self.g[a]), "t": now, "tcp_T_base": T,
                      "tcp_world": T[:3, 3].copy(), "error_code": self.error_code}
        return out

    def read_frames(self):
        now = self.clock(); frames, Tw, ts = {}, {}, {}
        for i, c in enumerate(self.cams):
            frames[c] = {"rgb": np.full((self.h, self.w, 3), 40 * i, np.uint8), "depth_mm": np.full((self.h, self.w), 800 + i, np.uint16),
                         "aligned_mm": np.full((self.h, self.w), 800 + i, np.uint16)}
            T = np.eye(4); T[:3, 3] = [0.1 * i, 0, 1.5]; Tw[c] = T; ts[c] = now
        return frames, Tw, ts

    def send(self, cmd):
        self.sent.append(cmd)
        for a, c in cmd.items():
            self.target[a] = {"q": np.asarray(c["q"], float), "gripper": float(c["gripper"])}

    def hold(self):
        for a in ARMS:
            self.target[a] = None

    def meta(self):
        K = {"fx": 50.0, "fy": 50.0, "cx": self.w / 2, "cy": self.h / 2, "width": self.w, "height": self.h}
        return {"source": self.source, "robot": "xarm7_bimanual", "arms": list(ARMS), "calibration_id": "fake",
                "cameras": {c: {"serial": None, "K_color": K, "K_depth": K} for c in self.cams}}

    def close(self):
        pass
