"""Numpy forward kinematics for the bimanual xArm-7 station, giving the end-effector block of s~ (paper App. C.2).

Reads the same URDF the cuRobo planner uses (configs/curobo/xarm7_gripper.urdf, frame link_tcp) and the arm base frames
from setup.json (crossbot.datagen.curobo_service.arm_bases), so EE poses agree with the planner's `fk` op. Pure numpy:
memory banks can be built offline without the cuRobo service or a GPU.
"""
from __future__ import annotations
import json, math, os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / "configs/curobo/xarm7_gripper.urdf"
ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]


def _rpy(r, p, y):
    cr, sr, cp, s_p, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * s_p * sr - sy * cr, cy * s_p * cr + sy * sr],
                     [sy * cp, sy * s_p * sr + cy * cr, sy * s_p * cr - cy * sr],
                     [-s_p, cp * sr, cp * cr]])


def _axis_angle(ax, th):
    ax = np.asarray(ax, float); ax = ax / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def T_from(pos, quat):
    w, x, y, z = quat
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = pos
    return T


def R_to_quat(R) -> np.ndarray:
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2; w = 0.25 * s
        x, y, z = (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z]); q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


@dataclass
class _Joint:
    name: str; type: str; parent: str; child: str; T: np.ndarray; axis: np.ndarray


class ChainFK:
    """Serial chain from base_link to tip_link of a URDF (revolute/fixed joints)."""
    def __init__(self, urdf: Path = URDF, base_link: str = "link_base", tip_link: str = "link_tcp"):
        root = ET.parse(str(urdf)).getroot()
        by_child = {}
        for j in root.findall("joint"):
            o = j.find("origin"); a = j.find("axis")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0").split() if o is not None else [0, 0, 0])]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0").split() if o is not None else [0, 0, 0])]
            T = np.eye(4); T[:3, :3] = _rpy(*rpy); T[:3, 3] = xyz
            ax = np.array([float(v) for v in a.get("xyz").split()]) if a is not None else np.array([0, 0, 1.0])
            jj = _Joint(j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"), T, ax)
            by_child[jj.child] = jj
        chain, link = [], tip_link
        while link != base_link:
            if link not in by_child:
                raise ValueError(f"{tip_link} is not connected to {base_link} in {urdf}")
            chain.append(by_child[link]); link = by_child[link].parent
        self.chain = chain[::-1]
        self.joint_names = [j.name for j in self.chain if j.type in ("revolute", "continuous", "prismatic")]

    def __call__(self, q: Sequence[float]) -> np.ndarray:
        q = list(q); T = np.eye(4); k = 0
        for j in self.chain:
            T = T @ j.T
            if j.type in ("revolute", "continuous"):
                R = np.eye(4); R[:3, :3] = _axis_angle(j.axis, q[k]); T = T @ R; k += 1
        return T


def load_bases(setup_path: Optional[Path] = None) -> Dict[str, np.ndarray]:
    """Arm base frames in the station frame, identical to curobo_service.arm_bases (incl. CROSSBOT_ARM_BASE_X)."""
    setup = json.load(open(setup_path or (ROOT / "setup.json")))
    top = float(setup["table"]["top_height"]); out = {}
    bx = os.environ.get("CROSSBOT_ARM_BASE_X")
    ov = dict(zip(("left", "right"), (float(v) for v in bx.split(",")))) if bx else {}
    for s, a in setup["arms"].items():
        yaw = math.radians(float(a["yaw_deg"])); x = ov.get(s, a["base_xy"][0])
        out[s] = T_from([x, a["base_xy"][1], top + float(a.get("pedestal_height", 0.0))], [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    return out


class BimanualXArmFK:
    """EE poses (station frame) of both xArm-7 arms from the 16-D dataset state [L q1-7, L grip, R q1-7, R grip]."""
    SIDES = ("left", "right")

    def __init__(self, urdf: Path = URDF, setup_path: Optional[Path] = None):
        self.fk = ChainFK(urdf)
        self.bases = load_bases(setup_path)

    def ee(self, side: str, q7: Sequence[float]) -> Dict[str, List[float]]:
        T = self.bases[side] @ self.fk(q7)
        return {"pos": T[:3, 3].tolist(), "quat": R_to_quat(T[:3, :3]).tolist()}

    def split16(self, x16: Sequence[float]) -> Tuple[List[np.ndarray], List[float]]:
        x = np.asarray(x16, float)
        return [x[0:7], x[8:15]], [float(x[7]), float(x[15])]

    def raw_state(self, x16: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """(s~ (28,), z (2,)): [p_L q_L p_R q_R theta_L theta_R] and the two normalised gripper values."""
        from .state import raw_state
        qs, z = self.split16(x16)
        ee = [self.ee(s, q) for s, q in zip(self.SIDES, qs)]
        return raw_state(ee, qs), np.asarray(z, float)
