"""Unitree G1 29-DoF + BrainCo Revo2 kinematic model, parsed from the official URDF.

Source: unitree_ros `robots/g1_with_brainco_hand/g1_29dof_mode_15_brainco_hand.urdf` (vendored unchanged in
`data/`). Nothing here is hand-typed: joint limits, joint frames, mimic ratios and sensor mounts are read from that file.

Joint orders used in Cross-Bot:
* BODY_JOINTS: the 29 body motors in Unitree motor-index order (unitree_sdk2 `G1JointIndex` 0..28, `rt/lowcmd`,
  `rt/arm_sdk`; also the MuJoCo order used by GR00T-WholeBodyControl). This is the canonical order of every 29-vector
  in `crossbot.robots.g1`.
* Policy orders (AGILE's breadth-first Isaac Lab order, etc.) are mapped by name inside the policy wrappers.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

URDF_PATH = Path(__file__).resolve().parent / "data" / "g1_29dof_mode_15_brainco_hand.urdf"

LEG_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right")
              for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
WAIST_JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM_JOINTS = {s: [f"{s}_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                              "wrist_roll", "wrist_pitch", "wrist_yaw")] for s in ("left", "right")}
BODY_JOINTS = LEG_JOINTS + WAIST_JOINTS + ARM_JOINTS["left"] + ARM_JOINTS["right"]
UPPER_JOINTS = WAIST_JOINTS + ARM_JOINTS["left"] + ARM_JOINTS["right"]      # 17: free for IK / VLA (AGILE mode)
BODY_INDEX = {n: i for i, n in enumerate(BODY_JOINTS)}
GROUPS = {"legs": LEG_JOINTS, "waist": WAIST_JOINTS, "left_arm": ARM_JOINTS["left"], "right_arm": ARM_JOINTS["right"]}

# Fixed sensor frames on the real G1 (as described by the URDF), for the sensors workstream.
SENSOR_LINKS = ("mid360_link", "d435_link", "imu_in_torso", "imu_in_pelvis")
# Wrist end-effector frames: wrist_yaw_link is the last actuated arm link; {side}_base_link is the Revo2 palm base.
WRIST_LINK = {s: f"{s}_wrist_yaw_link" for s in ("left", "right")}
PALM_LINK = {s: f"{s}_base_link" for s in ("left", "right")}


@dataclass(frozen=True)
class Joint:
    name: str
    type: str
    parent: str
    child: str
    xyz: tuple
    rpy: tuple
    axis: tuple
    lower: float
    upper: float
    effort: float
    velocity: float
    mimic: Optional[tuple] = None          # (leader joint, multiplier, offset)

    @property
    def actuated(self) -> bool:
        return self.type in ("revolute", "continuous", "prismatic") and self.mimic is None and self.upper > self.lower


def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: R = Rz(y) @ Ry(p) @ Rx(r)."""
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(axis, q: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * (K @ K)


def homogeneous(R: np.ndarray, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def _floats(s, n, default=0.0):
    if s is None:
        return tuple([default] * n)
    v = [float(x) for x in s.split()]
    if len(v) != n:
        raise ValueError(f"expected {n} numbers, got {s!r}")
    return tuple(v)


def parse_inertials(path=URDF_PATH) -> dict:
    """link -> (mass [kg], centre of mass in the link frame [m])."""
    out = {}
    for link in ET.parse(str(path)).getroot().findall("link"):
        i = link.find("inertial")
        if i is None or i.find("mass") is None:
            continue
        o = i.find("origin")
        out[link.get("name")] = (float(i.find("mass").get("value")), np.array(_floats(o.get("xyz") if o is not None else None, 3)))
    return out


def parse_urdf(path=URDF_PATH) -> dict:
    root = ET.parse(str(path)).getroot()
    joints = {}
    for j in root.findall("joint"):
        o, a, lim, m = j.find("origin"), j.find("axis"), j.find("limit"), j.find("mimic")
        mimic = None
        if m is not None:
            mimic = (m.get("joint"), float(m.get("multiplier", 1.0)), float(m.get("offset", 0.0)))
        joints[j.get("name")] = Joint(
            name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"),
            xyz=_floats(o.get("xyz") if o is not None else None, 3), rpy=_floats(o.get("rpy") if o is not None else None, 3),
            axis=_floats(a.get("xyz") if a is not None else None, 3) if a is not None else (1.0, 0.0, 0.0),
            lower=float(lim.get("lower", 0.0)) if lim is not None else 0.0,
            upper=float(lim.get("upper", 0.0)) if lim is not None else 0.0,
            effort=float(lim.get("effort", 0.0)) if lim is not None else 0.0,
            velocity=float(lim.get("velocity", 0.0)) if lim is not None else 0.0,
            mimic=mimic)
    return joints


class G1Model:
    """Joint table + forward kinematics over the URDF tree (any link relative to any ancestor link)."""

    def __init__(self, urdf_path=URDF_PATH):
        self.urdf_path = Path(urdf_path)
        self.joints = parse_urdf(self.urdf_path)
        self.by_child = {j.child: j for j in self.joints.values()}
        self.children = {}
        for j in self.joints.values():
            self.children.setdefault(j.parent, []).append(j)
        self.inertials = parse_inertials(self.urdf_path)
        self._grav_cache = {}
        self._origin = {n: homogeneous(rpy_matrix(*j.rpy), j.xyz) for n, j in self.joints.items()}
        self._axis = {n: np.array(j.axis, float) / (np.linalg.norm(j.axis) or 1.0) for n, j in self.joints.items()}
        missing = [n for n in BODY_JOINTS if n not in self.joints]
        if missing:
            raise ValueError(f"URDF lacks G1 body joints: {missing}")

    # ----- tables -----
    def limits(self, names) -> tuple[np.ndarray, np.ndarray]:
        return (np.array([self.joints[n].lower for n in names]), np.array([self.joints[n].upper for n in names]))

    def velocity_limits(self, names) -> np.ndarray:
        return np.array([self.joints[n].velocity for n in names])

    def effort_limits(self, names) -> np.ndarray:
        return np.array([self.joints[n].effort for n in names])

    def chain(self, base: str, tip: str) -> list[Joint]:
        """Joints from `base` link down to `tip` link, in order (raises if tip is not below base)."""
        out, link = [], tip
        while link != base:
            j = self.by_child.get(link)
            if j is None:
                raise ValueError(f"{tip} is not a descendant of {base}")
            out.append(j)
            link = j.parent
        return out[::-1]

    def transform(self, base: str, tip: str, q: Optional[dict] = None) -> np.ndarray:
        """4x4 pose of link `tip` in the frame of ancestor link `base`; unspecified joints are at 0.
        Mimic joints follow their leader (multiplier * leader + offset)."""
        q = q or {}
        T = np.eye(4)
        for j in self.chain(base, tip):
            T = T @ homogeneous(rpy_matrix(*j.rpy), j.xyz)
            if j.type in ("revolute", "continuous"):
                v = q.get(j.name)
                if v is None and j.mimic is not None and j.mimic[0] in q:
                    v = j.mimic[1] * q[j.mimic[0]] + j.mimic[2]
                if v:
                    T = T @ homogeneous(axis_angle(j.axis, v), np.zeros(3))
        return T

    def subtree_poses(self, root_link: str, q: Optional[dict] = None, T_root: Optional[np.ndarray] = None) -> dict:
        """Poses of `root_link` and every link below it, in the frame where root_link sits at T_root (default I)."""
        q = q or {}
        out = {root_link: np.eye(4) if T_root is None else T_root}
        stack = [root_link]
        while stack:
            parent = stack.pop()
            for j in self.children.get(parent, []):
                T = out[parent] @ self._origin[j.name]
                if j.type in ("revolute", "continuous"):
                    v = q.get(j.name)
                    if v is None and j.mimic is not None and j.mimic[0] in q:
                        v = j.mimic[1] * q[j.mimic[0]] + j.mimic[2]
                    if v:
                        T = T.copy()
                        T[:3, :3] = T[:3, :3] @ axis_angle(self._axis[j.name], v)
                out[j.child] = T
                stack.append(j.child)
        return out

    def descendants(self, link: str) -> list:
        out, stack = [], [link]
        while stack:
            l = stack.pop()
            out.append(l)
            stack.extend(j.child for j in self.children.get(l, []))
        return out

    def gravity_torques(self, base: str, joint_names, q: dict, g_base) -> np.ndarray:
        """Joint torques that hold the subtrees below `joint_names` (a serial chain starting at link `base`) static
        against gravity g_base (gravity vector in the base frame, m/s^2). Uses the URDF masses and centres of mass,
        including everything mounted below the chain (e.g. the Revo2 hand). Sign convention: the returned torque is
        the one the motor must apply (a feed-forward term, e.g. LowCmd motor_cmd[i].tau on the real G1).
        One forward-kinematics pass over the subtree; each joint uses the mass and centre of mass of its subtree."""
        first = self.joints[joint_names[0]]
        poses = self.subtree_poses(first.parent, q, self.transform(base, first.parent, q))
        g = np.asarray(g_base, float)
        key = tuple(joint_names)
        if key not in self._grav_cache:
            self._grav_cache[key] = [[l for l in self.descendants(self.joints[n].child) if l in self.inertials]
                                     for n in joint_names]
        tau = np.zeros(len(joint_names))
        for k, (name, links) in enumerate(zip(joint_names, self._grav_cache[key])):
            j = self.joints[name]
            M_, mc = 0.0, np.zeros(3)
            for l in links:
                m, c = self.inertials[l]
                T = poses[l]
                M_ += m
                mc += m * (T[:3, :3] @ c + T[:3, 3])
            Tj = poses[j.child]                      # the child frame shares the joint origin and axis
            o, a = Tj[:3, 3], Tj[:3, :3] @ self._axis[name]
            tau[k] = -float(a @ np.cross(mc - M_ * o, g))
        return tau

    def sensor_mounts(self) -> dict:
        """Fixed sensor frames: parent link, URDF origin, and pose in pelvis at zero waist angles."""
        out = {}
        for link in SENSOR_LINKS:
            j = self.by_child[link]
            out[link] = {"parent": j.parent, "joint": j.name, "xyz": list(j.xyz), "rpy": list(j.rpy),
                         "T_parent": self.transform(j.parent, link).tolist(),
                         "T_pelvis_zero_waist": self.transform("pelvis", link).tolist()}
        return out


@lru_cache(maxsize=1)
def default_model() -> G1Model:
    return G1Model()
