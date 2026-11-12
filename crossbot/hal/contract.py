"""Cross-Bot episode contract v1 and robot constants shared by simulation and the real bench.

Units are SI everywhere: metres, radians, seconds. Poses are 4x4 homogeneous matrices. Camera poses are the
colour OPTICAL frame (+Z forward, +Y down) in the world frame, at the time the image was captured (rendered in sim,
exposed on hardware). Gripper is stored twice: normalized (0 = open, 1 = closed) and in the source's raw unit.
"""
from __future__ import annotations
import math
from typing import Dict, Tuple
import numpy as np

SCHEMA = "crossbot-episode/v1"
ARMS = ("left", "right")
XARM_CAMERAS = ("left_wrist", "right_wrist", "bird_eye")

# xArm-7 joint limits, read from the official UFactory Isaac USD (assets/ufactory/xarm7/xarm7.usd, 2026-11-11);
# they match the UFactory datasheet. Max joint speed in the USD: 179.9 deg/s.
XARM7_LIMITS_DEG: Tuple[Tuple[float, float], ...] = (
    (-360.0, 360.0), (-117.972, 120.0), (-360.0, 360.0), (-10.9996, 225.0), (-360.0, 360.0), (-97.0, 180.0), (-360.0, 360.0))
XARM7_LIMITS_RAD = np.radians(np.array(XARM7_LIMITS_DEG))
XARM7_MAX_VEL_RAD_S = math.radians(179.9)

# Gripper units. Real xArm gripper: position 850 = open, 0 = closed (xarm-teleop GRIPPER_OPEN_POS / CLOSE_POS).
# Twin: drive joint 0.0 rad = open, 0.85 rad = closed (controller.py, xarm_gripper.urdf).
REAL_GRIPPER_OPEN, REAL_GRIPPER_CLOSED = 850.0, 0.0
SIM_GRIPPER_OPEN, SIM_GRIPPER_CLOSED = 0.0, 0.85


def gripper_norm_from_real(pos: float) -> float:
    return float(np.clip((REAL_GRIPPER_OPEN - pos) / (REAL_GRIPPER_OPEN - REAL_GRIPPER_CLOSED), 0.0, 1.0))


def gripper_real_from_norm(g: float) -> float:
    return float(REAL_GRIPPER_OPEN - np.clip(g, 0.0, 1.0) * (REAL_GRIPPER_OPEN - REAL_GRIPPER_CLOSED))


def gripper_norm_from_sim(drive: float) -> float:
    return float(np.clip((drive - SIM_GRIPPER_OPEN) / (SIM_GRIPPER_CLOSED - SIM_GRIPPER_OPEN), 0.0, 1.0))


def gripper_sim_from_norm(g: float) -> float:
    return float(SIM_GRIPPER_OPEN + np.clip(g, 0.0, 1.0) * (SIM_GRIPPER_CLOSED - SIM_GRIPPER_OPEN))


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """xArm TCP convention (to verify on hardware): R = Rz(yaw) @ Ry(pitch) @ Rx(roll), angles in radians."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def matrix_to_rpy(R: np.ndarray) -> Tuple[float, float, float]:
    pitch = math.asin(-max(-1.0, min(1.0, R[2, 0])))
    if abs(math.cos(pitch)) > 1e-8:
        return math.atan2(R[2, 1], R[2, 2]), pitch, math.atan2(R[1, 0], R[0, 0])
    return math.atan2(-R[1, 2], R[1, 1]), pitch, 0.0


def xarm_tcp_to_T(pose_mm_deg) -> np.ndarray:
    """xArm get_position() [x, y, z mm, roll, pitch, yaw deg] -> 4x4 in metres (arm base frame)."""
    x, y, z, r, p, yw = [float(v) for v in pose_mm_deg[:6]]
    T = np.eye(4); T[:3, :3] = rpy_to_matrix(*np.radians([r, p, yw])); T[:3, 3] = np.array([x, y, z]) / 1000.0
    return T


def T_to_xarm_tcp(T: np.ndarray):
    r, p, y = np.degrees(matrix_to_rpy(T[:3, :3]))
    return [*(T[:3, 3] * 1000.0).tolist(), float(r), float(p), float(y)]


def is_rigid(T, tol: float = 1e-4) -> bool:
    T = np.asarray(T, float)
    if T.shape != (4, 4):
        return False
    R = T[:3, :3]
    return bool(np.allclose(R @ R.T, np.eye(3), atol=tol) and abs(np.linalg.det(R) - 1) < tol and np.allclose(T[3], [0, 0, 0, 1], atol=tol))


REQUIRED_META = ("schema", "episode", "source", "robot", "cameras", "arms", "record_hz", "calibration_id", "created")
