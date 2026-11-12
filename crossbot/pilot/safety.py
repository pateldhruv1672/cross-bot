"""Safety logic for the pilot: when the G1 may be released from its dock pin, fall detection, stop requests.

Nothing here touches the simulator; the launcher feeds measured values in and acts on the decisions.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


def tilt_deg_from_quat_xyzw(q) -> float:
    """Angle between the body z axis and world z, from a unit quaternion (x, y, z, w)."""
    x, y, z, w = (float(a) for a in q)
    up_z = 1.0 - 2.0 * (x * x + y * y)          # R[2, 2]
    return math.degrees(math.acos(max(-1.0, min(1.0, up_z))))


def yaw_from_quat_xyzw(q) -> float:
    x, y, z, w = (float(a) for a in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


@dataclass
class ReleaseGate:
    """Decides when the pinned G1 may be freed: only after the balance controller has run on the real (pinned) robot
    for ``min_ticks`` consecutive good ticks. A tick is good when every controller output is finite, the leg joints
    track their targets within ``max_leg_err`` rad, joint speeds stay below ``max_qd`` rad/s and the pelvis is within
    ``max_tilt_deg`` of upright. Never ready before ``min_ticks``; fails after ``timeout_s`` without readiness or at
    the first non-finite output (the pin then stays engaged)."""

    min_ticks: int = 25                 # 0.5 s at 50 Hz
    max_leg_err: float = 0.12
    max_qd: float = 1.5
    max_tilt_deg: float = 8.0
    timeout_s: float = 5.0
    state: str = "waiting"              # waiting | ready | failed
    reason: str = ""
    good: int = 0
    ticks: int = 0
    last: dict = field(default_factory=dict)

    def update(self, t: float, outputs_finite: bool, q_legs, target_legs, qd, tilt_deg: float) -> str:
        if self.state != "waiting":
            return self.state
        self.ticks += 1
        q_legs, target_legs, qd = (np.asarray(a, float) for a in (q_legs, target_legs, qd))
        err = float(np.max(np.abs(q_legs - target_legs))) if q_legs.size else 0.0
        vmax = float(np.max(np.abs(qd))) if qd.size else 0.0
        self.last = {"t": round(float(t), 3), "leg_err_max": round(err, 4), "qd_max": round(vmax, 3), "tilt_deg": round(float(tilt_deg), 2),
                     "good_ticks": self.good}
        if not outputs_finite or not (np.all(np.isfinite(q_legs)) and np.all(np.isfinite(qd))):
            self.state, self.reason = "failed", f"non-finite controller output or joint state at t={t:.2f}s"
            return self.state
        ok = err <= self.max_leg_err and vmax <= self.max_qd and tilt_deg <= self.max_tilt_deg
        self.good = self.good + 1 if ok else 0
        self.last["good_ticks"] = self.good
        if self.good >= self.min_ticks:
            self.state, self.reason = "ready", f"{self.good} consecutive good ticks (leg err {err:.3f} rad, qd {vmax:.2f} rad/s)"
        elif t >= self.timeout_s:
            self.state = "failed"
            self.reason = (f"not ready after {t:.1f}s: leg err {err:.3f} (max {self.max_leg_err}), qd {vmax:.2f} (max {self.max_qd}), "
                           f"tilt {tilt_deg:.1f} deg (max {self.max_tilt_deg})")
        return self.state


@dataclass
class FallMonitor:
    """Latches a fall when the base drops below ``min_height`` m or tilts beyond ``max_tilt_deg``, or the state is
    non-finite. The launcher then stops that robot's controller (damping) and records the event."""

    robot: str
    min_height: float
    max_tilt_deg: float
    fell_at: Optional[float] = None
    reason: str = ""

    def check(self, t: float, height: float, tilt_deg: float) -> bool:
        if self.fell_at is not None:
            return True
        if not (math.isfinite(height) and math.isfinite(tilt_deg)):
            self.fell_at, self.reason = t, "non-finite base state"
        elif height < self.min_height:
            self.fell_at, self.reason = t, f"base height {height:.3f} m < {self.min_height} m"
        elif tilt_deg > self.max_tilt_deg:
            self.fell_at, self.reason = t, f"tilt {tilt_deg:.1f} deg > {self.max_tilt_deg} deg"
        return self.fell_at is not None


G1_FALL = dict(min_height=0.50, max_tilt_deg=35.0)      # pelvis; standing ~0.74 m
GO2_FALL = dict(min_height=0.15, max_tilt_deg=50.0)     # base; standing ~0.30-0.35 m


class StopRequest:
    """Soft stop: create the file ``STOP`` in the run directory (or call ``request``). Robots get zero velocity and
    hold their arms while the balance controllers keep running; the run then ends after ``grace_s``."""

    def __init__(self, run_dir: str, grace_s: float = 2.0):
        self.path = os.path.join(run_dir, "STOP")
        self.grace_s = grace_s
        self.at: Optional[float] = None
        self.reason = ""

    def request(self, t: float, reason: str):
        if self.at is None:
            self.at, self.reason = t, reason

    def poll(self, t: float) -> bool:
        if self.at is None and os.path.exists(self.path):
            self.request(t, "STOP file")
        return self.at is not None

    def finished(self, t: float) -> bool:
        return self.at is not None and t >= self.at + self.grace_s
