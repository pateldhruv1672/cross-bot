"""Robot navigation profiles (configs/nav2/robots.yaml) and small rigid-transform helpers (no ROS imports)."""
from __future__ import annotations
import math
from pathlib import Path
from typing import Any, Dict, Sequence
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
PROFILES = REPO / "configs" / "nav2" / "robots.yaml"
ROBOTS = ("go2", "g1")


def load_profiles(path: Path = PROFILES) -> Dict[str, Dict[str, Any]]:
    with open(path) as f:
        return yaml.safe_load(f)


def profile(robot: str, path: Path = PROFILES) -> Dict[str, Any]:
    p = load_profiles(path)
    if robot not in p:
        raise KeyError(f"unknown robot {robot!r}; known: {sorted(p)}")
    return p[robot]


def rpy_matrix(rpy: Sequence[float]) -> np.ndarray:
    """URDF convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def transform(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(rpy)
    T[:3, 3] = xyz
    return T


def quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (x, y, z, w), w >= 0."""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return -q if q[3] < 0 else q


def base_from_footprint(prof: Dict[str, Any]) -> np.ndarray:
    return transform([0.0, 0.0, prof["base_height"]], [0.0, 0.0, 0.0])


def sensor_in_footprint(prof: Dict[str, Any], sensor: str) -> np.ndarray:
    s = prof[sensor]
    return base_from_footprint(prof) @ transform(s["xyz"], s["rpy"])


def footprint_polygon(prof: Dict[str, Any], n_circle: int = 16) -> np.ndarray:
    """Footprint as an (N, 2) polygon in base_footprint; circular robots are approximated by an n-gon."""
    if "footprint" in prof:
        return np.asarray(prof["footprint"], dtype=float)
    r = float(prof["robot_radius"])
    a = np.linspace(0, 2 * math.pi, n_circle, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)
