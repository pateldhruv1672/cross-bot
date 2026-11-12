"""Damped-least-squares IK for the G1 arms on URDF kinematics (frames from g1_29dof_mode_15_brainco_hand.urdf).

Ported from Simwright `teleop/retarget_g1.solve_arm` (same author; verified in Isaac teleop with 3.5 mm median wrist
error) and extended from wrist position + soft orientation to a full 6-D pose target. Targets are expressed in the
`torso_link` frame, so the solution is independent of where the legs put the pelvis.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .model import ARM_JOINTS, WRIST_LINK, G1Model, axis_angle, default_model, homogeneous, rpy_matrix

BASE_LINK = "torso_link"


def rot_log(R: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of a rotation matrix, robust near 0 and pi."""
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    if a < math.pi - 1e-6:
        v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        return v * (a / (2.0 * math.sin(a)))
    # near pi: axis from the symmetric part
    B = (R + np.eye(3)) / 2.0
    i = int(np.argmax(np.diag(B)))
    axis = B[:, i] / math.sqrt(max(B[i, i], 1e-12))
    return axis * a


def quat_xyzw_to_matrix(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0, 0.0, 0.0, 0.0]
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    q = np.array(q)
    return q if q[3] >= 0 else -q


def pose_matrix(pos, quat_xyzw=None, R=None) -> np.ndarray:
    if R is None:
        R = np.eye(3) if quat_xyzw is None else quat_xyzw_to_matrix(quat_xyzw)
    return homogeneous(np.asarray(R, float), np.asarray(pos, float))


class ArmIK:
    """7-DoF arm IK from torso_link to a tool frame (default: {side}_wrist_yaw_link; pass tool_offset for a TCP)."""

    def __init__(self, side: str, model: Optional[G1Model] = None, tool_link: Optional[str] = None,
                 tool_offset: Optional[np.ndarray] = None):
        if side not in ("left", "right"):
            raise ValueError(side)
        self.side, self.model = side, model or default_model()
        self.joint_names = ARM_JOINTS[side]
        self.tool_link = tool_link or WRIST_LINK[side]
        chain = self.model.chain(BASE_LINK, self.tool_link)
        names = [j.name for j in chain if j.type in ("revolute", "continuous")]
        if names != self.joint_names:
            raise ValueError(f"unexpected actuated chain to {self.tool_link}: {names}")
        # (fixed origin transform, axis or None) per URDF joint
        self._chain = [(homogeneous(rpy_matrix(*j.rpy), j.xyz), np.array(j.axis, float) / np.linalg.norm(j.axis)
                        if j.type in ("revolute", "continuous") else None) for j in chain]
        self.tool_offset = np.eye(4) if tool_offset is None else np.asarray(tool_offset, float)
        self.lo, self.hi = self.model.limits(self.joint_names)

    def fk(self, q, with_jacobian: bool = False):
        """Tool pose in torso_link (4x4); optionally the 6x7 geometric Jacobian [v; w] in torso_link."""
        T = np.eye(4)
        origins, axes, k = [], [], 0
        for Tf, ax in self._chain:
            T = T @ Tf
            if ax is not None:
                origins.append(T[:3, 3].copy())
                axes.append(T[:3, :3] @ ax)
                T = T @ homogeneous(axis_angle(ax, float(q[k])), np.zeros(3))
                k += 1
        T = T @ self.tool_offset
        if not with_jacobian:
            return T
        p = T[:3, 3]
        J = np.zeros((6, 7))
        for i in range(7):
            J[:3, i] = np.cross(axes[i], p - origins[i])
            J[3:, i] = axes[i]
        return T, J

    def solve(self, target: np.ndarray, q0=None, iters: int = 100, rot_weight: float = 0.5, damping: float = 1e-4,
              max_step: float = 0.4, tol_pos: float = 1e-4, tol_rot: float = 1e-3, position_only: bool = False):
        """Damped least squares (dq = J^T (J J^T + damping I)^-1 e) to a full pose target (4x4 in torso_link).
        Joint limits are enforced by clamping every step; warm-start with the previous solution (q0) for continuity.
        rot_weight trades 1 rad of orientation error against `rot_weight` m of position error.
        Returns (q, info) with info = {pos_err [m], rot_err [rad], iters, converged}."""
        q = np.zeros(7) if q0 is None else np.clip(np.array(q0, float), self.lo, self.hi)
        target = np.asarray(target, float)
        it = 0
        for it in range(1, iters + 1):
            T, J = self.fk(q, with_jacobian=True)
            ep = target[:3, 3] - T[:3, 3]
            er = rot_log(target[:3, :3] @ T[:3, :3].T)
            if np.linalg.norm(ep) < tol_pos and (position_only or np.linalg.norm(er) < tol_rot):
                break
            if position_only:
                e, Jt = ep, J[:3]
            else:
                e, Jt = np.r_[ep, rot_weight * er], np.vstack([J[:3], rot_weight * J[3:]])
            dq = Jt.T @ np.linalg.solve(Jt @ Jt.T + damping * np.eye(len(e)), e)
            n = np.abs(dq).max()
            if n > max_step:
                dq *= max_step / n
            q = np.clip(q + dq, self.lo, self.hi)
        T = self.fk(q)
        ep = float(np.linalg.norm(target[:3, 3] - T[:3, 3]))
        er = float(np.linalg.norm(rot_log(target[:3, :3] @ T[:3, :3].T)))
        return q, {"pos_err": ep, "rot_err": er, "iters": it,
                   "converged": ep < 1e-3 and (position_only or er < 1e-2)}
