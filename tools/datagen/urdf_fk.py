"""Minimal URDF forward kinematics + collision-mesh loading (stdlib xml + numpy + trimesh) for offline clearance checks of
the real gripper meshes (the planner only sees fitted spheres). Revolute/prismatic/fixed joints and mimic joints."""
from __future__ import annotations
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List
import numpy as np


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def _T(xyz, rpy):
    T = np.eye(4); T[:3, :3] = _rpy(*rpy); T[:3, 3] = xyz; return T


def _axis_T(axis, q, kind):
    T = np.eye(4); a = np.asarray(axis, float); a = a / max(np.linalg.norm(a), 1e-12)
    if kind in ("revolute", "continuous"):
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); T[:3, :3] = np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * K @ K
    elif kind == "prismatic":
        T[:3, 3] = a * q
    return T


class URDF:
    def __init__(self, path, package_root):
        self.root = ET.parse(path).getroot(); self.pkg = Path(package_root); self.joints = {}; self.child = {}
        for j in self.root.findall("joint"):
            o = j.find("origin"); ax = j.find("axis"); m = j.find("mimic")
            d = {"name": j.get("name"), "type": j.get("type"), "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
                 "xyz": [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()],
                 "rpy": [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()],
                 "axis": [float(v) for v in (ax.get("xyz") if ax is not None else "1 0 0").split()],
                 "mimic": (m.get("joint"), float(m.get("multiplier", 1)), float(m.get("offset", 0))) if m is not None else None}
            self.joints[d["name"]] = d; self.child[d["child"]] = d

    def link_poses(self, q: Dict[str, float], root="link_base") -> Dict[str, np.ndarray]:
        out = {root: np.eye(4)}

        def pose(link):
            if link in out:
                return out[link]
            j = self.child[link]; v = q.get(j["name"], 0.0)
            if j["mimic"]:
                v = q.get(j["mimic"][0], 0.0) * j["mimic"][1] + j["mimic"][2]
            T = pose(j["parent"]) @ _T(j["xyz"], j["rpy"]) @ _axis_T(j["axis"], v, j["type"])
            out[link] = T; return T
        for l in self.child:
            pose(l)
        return out

    def collision_vertices(self, link: str):
        import trimesh
        for l in self.root.findall("link"):
            if l.get("name") != link:
                continue
            pts = []
            for c in l.findall("collision"):
                g = c.find("geometry/mesh"); o = c.find("origin")
                if g is None:
                    continue
                fn = g.get("filename").replace("package://", ""); m = trimesh.load(str(self.pkg / fn), force="mesh")
                s = [float(v) for v in g.get("scale", "1 1 1").split()]
                T = _T([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()], [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()])
                V = np.asarray(m.vertices) * s; pts.append(V @ T[:3, :3].T + T[:3, 3])
            return np.concatenate(pts) if pts else np.zeros((0, 3))
        return np.zeros((0, 3))
