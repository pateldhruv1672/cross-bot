"""Stance rule for the arm raise and the grasp at the G1 station (coordinator 09:2x, record stationLowered/stanceDriftRule).

The earlier 5 cm pelvis test measured the wrong thing: with planted feet the GR00T Balance policy shifts the pelvis back to
balance the arms (quasi-static, g1pick7_r2). This rule watches the feet instead, from the robot's own sensors only:
  - foot positions = estimated pelvis pose (leg-inertial odometry corrected by the standing MID-360 scan-to-scan fixes)
    composed with the leg kinematics (joint encoders);
  - stop if a foot moves more than foot_max_m (2 cm), measured as the change of the left-to-right foot vector, or a step is taken (a foot rises more than step_lift_m above
    its own tilt-corrected height at the reference, measured against the lower foot);
  - allow the pelvis to shift relative to the feet up to rel_max_m (12 cm);
  - stop if the lidar-referenced base (midpoint of the feet) moves more than base_max_m (5 cm).
Truth is never an input."""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np


def _rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


class StanceDriftRule:
    def __init__(self, foot_max_m=0.02, step_lift_m=0.012, rel_max_m=0.12, base_max_m=0.05):
        self.foot_max, self.step_lift, self.rel_max, self.base_max = foot_max_m, step_lift_m, rel_max_m, base_max_m
        self.ref = None

    @staticmethod
    def _world(pose_xy, yaw_rad, feet_b):
        R = _rz(yaw_rad)
        return {k: np.asarray(pose_xy, float)[:2] + R @ np.asarray(v, float)[:2] for k, v in feet_b.items()}

    def set_reference(self, pose_xy, yaw_rad, feet_b: Dict[str, Sequence[float]], feet_h: Optional[Dict[str, float]] = None):
        fw = self._world(pose_xy, yaw_rad, feet_b)
        self.ref = {"feet_w": fw, "mid_w": (fw["left"] + fw["right"]) / 2.0,
                    "rel_b": -(np.asarray(feet_b["left"], float)[:2] + np.asarray(feet_b["right"], float)[:2]) / 2.0,
                    "h": {k: float(v) for k, v in feet_h.items()} if feet_h else None}

    def _lift(self, feet_h):
        """Step (coordinator 10:3x, stationLowered/stanceDriftRule/stepDefinition): a foot rising more than step_lift above its
        own tilt-corrected height at the reference. Heights are pelvis-relative, so each foot's rise is measured against the
        lower foot's change (the supporting foot stays on the floor), which keeps a pelvis squat or rise out of it. A static
        height difference between the feet (g1pick11_r2: left foot resting 2 cm higher) is not a step."""
        if not feet_h:
            return 0.0
        if self.ref.get("h") is None:                     # no reference heights: the old absolute difference
            return abs(float(feet_h["left"]) - float(feet_h["right"]))
        d = {k: float(feet_h[k]) - self.ref["h"][k] for k in self.ref["h"]}
        lo = min(d.values())
        return max(v - lo for v in d.values())

    def check(self, pose_xy, yaw_rad, feet_b: Dict[str, Sequence[float]], feet_h: Optional[Dict[str, float]] = None) -> dict:
        if self.ref is None:
            raise RuntimeError("no reference")
        fw = self._world(pose_xy, yaw_rad, feet_b)
        # foot motion (coordinator 10:5x, stationLowered/stanceDriftRule/footMotionDefinition): change of the left-to-right foot
        # vector since the reference; common-mode pose or tilt error moves both feet alike and cancels, a sliding or stepping foot
        # changes it. Motion of both feet together is covered by the base (feet midpoint) check below.
        foot_abs = {k: float(np.linalg.norm(fw[k] - self.ref["feet_w"][k])) for k in fw}
        foot = {"interfoot": float(np.linalg.norm((fw["left"] - fw["right"]) - (self.ref["feet_w"]["left"] - self.ref["feet_w"]["right"])))}
        mid = (fw["left"] + fw["right"]) / 2.0
        base = float(np.linalg.norm(mid - self.ref["mid_w"]))
        rel_b = -(np.asarray(feet_b["left"], float)[:2] + np.asarray(feet_b["right"], float)[:2]) / 2.0
        rel = float(np.linalg.norm(rel_b - self.ref["rel_b"]))
        lift = self._lift(feet_h)
        why = []
        if lift > self.step_lift: why.append(f"step: foot lifted {lift * 100:.1f} cm")
        if foot["interfoot"] > self.foot_max: why.append(f"foot moved {foot['interfoot'] * 100:.1f} cm (left-to-right foot vector)")
        if base > self.base_max: why.append(f"base moved {base * 100:.1f} cm")
        if rel > self.rel_max: why.append(f"pelvis shifted {rel * 100:.1f} cm relative to the feet")
        return {"foot_m": {k: round(v, 4) for k, v in foot.items()}, "foot_abs_m": {k: round(v, 4) for k, v in foot_abs.items()}, "base_m": round(base, 4), "pelvis_rel_feet_m": round(rel, 4),
                "lift_m": round(lift, 4), "ok": not why, "why": why}
