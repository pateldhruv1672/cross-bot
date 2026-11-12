"""Motion checks every fallback trajectory must pass before it reaches the ActuatorGate.

check_trajectory(): joint limits and per-step joint speed against the robot's limits (xArm: crossbot.hal.contract, the
same constants the real-bench safety filter uses), finite values, start continuity with the measured joint state, and
an explicit collision verdict from the planner that names the collision world it checked against. A trajectory planned
without a depth-derived world ("world_source" not measured depth) is refused: authored or layout obstacles are not
deployment inputs.
"""
from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

DEPTH_SOURCES = ("depth_tsdf_esdf", "depth_voxels")


def check_trajectory(traj: Dict[str, Any], limits: np.ndarray, max_vel: float, q_now: Sequence[float],
                     start_tol: float = 0.05, max_vel_scale: float = 1.0) -> Optional[str]:
    if not traj or not traj.get("q"):
        return "empty trajectory"
    q = np.asarray(traj["q"], float)
    if q.ndim != 2 or q.shape[1] != limits.shape[0]:
        return f"trajectory shape {q.shape} does not match {limits.shape[0]} joints"
    if not np.isfinite(q).all():
        return "non-finite joint values"
    lo, hi = limits[:, 0], limits[:, 1]
    bad = np.where((q < lo - 1e-6) | (q > hi + 1e-6))
    if bad[0].size:
        return f"joint {int(bad[1][0]) + 1} outside limits at waypoint {int(bad[0][0])}"
    if np.max(np.abs(q[0] - np.asarray(q_now, float)[:q.shape[1]])) > start_tol:
        return "trajectory does not start at the measured joint state"
    dt = float(traj.get("dt") or 0)
    if dt <= 0:
        return "trajectory has no time step"
    if q.shape[0] > 1:
        v = np.max(np.abs(np.diff(q, axis=0))) / dt
        if v > max_vel * max_vel_scale + 1e-9:
            return f"joint speed {math.degrees(v):.0f} deg/s above limit {math.degrees(max_vel * max_vel_scale):.0f} deg/s"
    return None


def check_collision_verdict(plan: Dict[str, Any]) -> Optional[str]:
    """The planner must state it collision-checked against a measured depth world, with a world id and stamp."""
    w = plan.get("world") or {}
    if w.get("source") not in DEPTH_SOURCES:
        return f"collision world source {w.get('source')!r} is not a measured depth world"
    if not w.get("id") or w.get("n_frames", 0) < 1:
        return "collision world has no id or no integrated depth frames"
    if plan.get("collision_free") is not True:
        return "planner did not confirm the trajectory collision-free"
    return None
