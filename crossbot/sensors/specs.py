"""Sensor-suite specs for the real robots, loaded from configs/robots/<robot>_sensors.yaml.

Every mount is the fixed joint from the official Unitree URDF (parent link, xyz, rpy). URDF rpy is a fixed-axis
X-Y-Z rotation: R = Rz(yaw) @ Ry(pitch) @ Rx(roll). Pure NumPy so it runs inside Isaac Sim, in rclpy nodes and in tests.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs" / "robots"
VALID_KINDS = {"lidar", "lidar_imu", "rgbd_camera", "camera", "imu", "joint_encoders", "foot_force"}
VALID_STATUS = {"official", "official_example", "community_observed", "estimate", "sim_only"}


def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = map(float, rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def matrix_to_quat_wxyz(m: np.ndarray) -> List[float]:
    m = np.asarray(m, dtype=float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return [float(v) for v in q]


def rpy_to_quat_wxyz(rpy: Sequence[float]) -> List[float]:
    return matrix_to_quat_wxyz(rpy_to_matrix(rpy))


def quat_wxyz_to_matrix(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def transform(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy_to_matrix(rpy)
    T[:3, 3] = np.asarray(xyz, dtype=float)
    return T


@dataclass
class Topic:
    name: str
    type: str
    frame_id: Optional[str]
    rate_hz: Optional[float]
    status: str
    source: str
    notes: str = ""


@dataclass
class Sensor:
    key: str
    kind: str
    model: str
    parent_link: str
    child_link: str
    xyz: List[float]
    rpy: List[float]
    mount_status: str
    mount_source: str
    spec: Dict = field(default_factory=dict)
    topics: List[Topic] = field(default_factory=list)
    noise: Dict = field(default_factory=dict)
    isaac: Dict = field(default_factory=dict)

    @property
    def T_parent_sensor(self) -> np.ndarray:
        return transform(self.xyz, self.rpy)

    @property
    def quat_wxyz(self) -> List[float]:
        return rpy_to_quat_wxyz(self.rpy)


@dataclass
class Suite:
    robot: str
    description: str
    urdf: Dict
    ros: Dict
    sensors: Dict[str, Sensor]
    joints: Dict
    raw: Dict

    def topics(self) -> List[Topic]:
        return [t for s in self.sensors.values() for t in s.topics] + [Topic(**t) for t in self.ros.get("state_topics", [])]


def load_suite(robot: str, path: Optional[Path] = None) -> Suite:
    import yaml
    p = Path(path) if path else CONFIG_DIR / f"{robot}_sensors.yaml"
    raw = yaml.safe_load(p.read_text())
    sensors = {}
    for key, s in raw["sensors"].items():
        m = s["mount"]
        sensors[key] = Sensor(key=key, kind=s["kind"], model=s["model"], parent_link=m["parent_link"],
                              child_link=m["child_link"], xyz=[float(v) for v in m["xyz"]],
                              rpy=[float(v) for v in m["rpy"]], mount_status=m["status"], mount_source=m["source"],
                              spec=s.get("spec", {}), topics=[Topic(**t) for t in s.get("topics", [])],
                              noise=s.get("noise", {}), isaac=s.get("isaac", {}))
    return Suite(robot=raw["robot"], description=raw["description"], urdf=raw["urdf"], ros=raw["ros"],
                 sensors=sensors, joints=raw.get("joints", {}), raw=raw)


def validate_suite(suite: Suite) -> List[str]:
    """Returns a list of problems (empty = valid)."""
    errs = []
    names = {}
    for s in suite.sensors.values():
        if s.kind not in VALID_KINDS:
            errs.append(f"{s.key}: unknown kind {s.kind}")
        if s.mount_status not in VALID_STATUS:
            errs.append(f"{s.key}: mount status {s.mount_status}")
        if len(s.xyz) != 3 or len(s.rpy) != 3:
            errs.append(f"{s.key}: mount xyz/rpy must have 3 values")
        if s.mount_status != "sim_only" and not str(s.mount_source).startswith("http") and s.mount_status != "estimate":
            errs.append(f"{s.key}: mount source must be a URL")
        for t in s.topics + [Topic(**t) for t in suite.ros.get("state_topics", [])]:
            if not t.name.startswith("/"):
                errs.append(f"{t.name}: topic must be absolute")
            if t.status not in VALID_STATUS:
                errs.append(f"{t.name}: status {t.status}")
            if t.status != "estimate" and not str(t.source).startswith("http"):
                errs.append(f"{t.name}: source must be a URL")
            if "/" not in t.type:
                errs.append(f"{t.name}: type {t.type} must be pkg/msg/Name")
    for t in suite.topics():
        if t.name in names and names[t.name] != t.type:
            errs.append(f"{t.name}: two types {names[t.name]} / {t.type}")
        names[t.name] = t.type
    return errs
