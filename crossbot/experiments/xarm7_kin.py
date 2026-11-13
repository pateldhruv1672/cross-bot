"""xArm-7 (+ xArm gripper TCP) forward kinematics and damped-least-squares IK from the URDF used by the cuRobo planner
(configs/curobo/xarm7_gripper_single.urdf). Pure NumPy, no simulator, no collision model.

Used as an OFFLINE CPU kinematic proxy (base-spacing ablation v2, stage 1b): it answers "does a joint-limit-respecting
configuration reach this TCP pose from this base pose", nothing about collisions, planning or dynamics. It is not a
substitute for the cuRobo stage-2 check (collision-aware planning from HOME with the other arm as obstacle).
"""
from __future__ import annotations
import math, xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / "configs" / "curobo" / "xarm7_gripper_single.urdf"
TIP = "link_tcp"


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(a, t):
    a = np.asarray(a, float) / np.linalg.norm(a); x, y, z = a; c, s = math.cos(t), math.sin(t); C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


class Chain:
    def __init__(self, urdf: Path = URDF, base: str = "link_base", tip: str = TIP):
        t = ET.parse(str(urdf)).getroot(); by_child = {j.find("child").get("link"): j for j in t.findall("joint")}
        seq, link = [], tip
        while link != base:
            j = by_child[link]; seq.append(j); link = j.find("parent").get("link")
        self.joints = []
        for j in reversed(seq):
            o = j.find("origin"); xyz = [float(v) for v in (o.get("xyz") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy") if o is not None else "0 0 0").split()]
            T = np.eye(4); T[:3, :3] = _rpy(*rpy); T[:3, 3] = xyz
            ax = j.find("axis"); lim = j.find("limit")
            self.joints.append({"name": j.get("name"), "type": j.get("type"), "T": T,
                                "axis": [float(v) for v in ax.get("xyz").split()] if ax is not None else None,
                                "lim": (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None and j.get("type") == "revolute" else None})
        self.active = [j for j in self.joints if j["type"] == "revolute"]
        self.lower = np.array([j["lim"][0] for j in self.active]); self.upper = np.array([j["lim"][1] for j in self.active])

    def fk(self, q: Sequence[float], base_T: Optional[np.ndarray] = None, frames: bool = False):
        T = np.eye(4) if base_T is None else np.array(base_T, float); k = 0; pts = [T[:3, 3].copy()]
        for j in self.joints:
            T = T @ j["T"]
            if j["type"] == "revolute":
                R = np.eye(4); R[:3, :3] = _axis_angle(j["axis"], float(q[k])); T = T @ R; k += 1
            pts.append(T[:3, 3].copy())
        return (T, np.array(pts)) if frames else T


def rot_err(Rg, R):
    """Rotation vector of Rg R^T (world frame)."""
    E = Rg @ R.T; c = max(-1.0, min(1.0, (np.trace(E) - 1) / 2)); th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    v = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    if abs(math.sin(th)) < 1e-6:          # ~180 deg
        w, V = np.linalg.eigh((E + np.eye(3)) / 2); a = V[:, np.argmax(w)]; return a * th
    return v * th / (2 * math.sin(th))


def quat_to_R(q):
    w, x, y, z = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def ik(chain: Chain, base_T, pos, quat, seeds: List[Sequence[float]], pos_tol=1e-3, rot_tol_deg=0.5, iters=400, lam=0.05) -> Dict:
    """DLS IK with joint-limit clamping from several seeds. Returns the converged solution with the largest joint-limit
    margin (deg), or the best error if none converged."""
    Rg = quat_to_R(quat); pg = np.asarray(pos, float); best = None; sols = []
    for s0 in seeds:
        q = np.clip(np.array(s0, float), chain.lower, chain.upper)
        for _ in range(iters):
            T = chain.fk(q, base_T); e = np.r_[pg - T[:3, 3], rot_err(Rg, T[:3, :3])]
            if np.linalg.norm(e[:3]) < pos_tol and math.degrees(np.linalg.norm(e[3:])) < rot_tol_deg:
                break
            J = np.zeros((6, 7)); h = 1e-6
            for i in range(7):
                dq = q.copy(); dq[i] += h; Td = chain.fk(dq, base_T)
                J[:3, i] = (Td[:3, 3] - T[:3, 3]) / h; J[3:, i] = rot_err(Td[:3, :3], T[:3, :3]) / h
            dqs = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
            n = np.linalg.norm(dqs)
            if n > 0.3:
                dqs *= 0.3 / n
            q = np.clip(q + dqs, chain.lower, chain.upper)
        T = chain.fk(q, base_T); pe = float(np.linalg.norm(pg - T[:3, 3])); re = math.degrees(float(np.linalg.norm(rot_err(Rg, T[:3, :3]))))
        margin = float(np.degrees(np.min(np.minimum(q - chain.lower, chain.upper - q))))
        r = {"ok": pe < pos_tol and re < rot_tol_deg, "pos_err_mm": pe * 1000, "rot_err_deg": re, "q": q.tolist(), "joint_margin_deg": margin}
        sols.append(r)
        if best is None or (r["ok"] and (not best["ok"] or r["joint_margin_deg"] > best["joint_margin_deg"])) or (not best["ok"] and not r["ok"] and pe < best["pos_err_mm"] / 1000):
            best = r
    best = dict(best); best["seeds_converged"] = sum(s["ok"] for s in sols); best["seeds_tried"] = len(sols)
    return best


def seeds(home_rad: Sequence[float], n_random: int = 8, seed: int = 0, chain: Optional[Chain] = None) -> List[List[float]]:
    rng = np.random.default_rng(seed); c = chain or Chain()
    lo = np.maximum(c.lower, -math.pi); hi = np.minimum(c.upper, math.pi)
    return [list(home_rad)] + [list(rng.uniform(lo, hi)) for _ in range(n_random)]


def base_T(setup: Dict, side: str) -> np.ndarray:
    a = setup["arms"][side]; y = math.radians(float(a["yaw_deg"])); T = np.eye(4)
    T[:3, :3] = [[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]]
    T[:3, 3] = [a["base_xy"][0], a["base_xy"][1], float(setup["table"]["top_height"]) + float(a.get("pedestal_height", 0.0))]
    return T


def seg_dist(p1, q1, p2, q2) -> float:
    """Minimum distance between segments p1q1 and p2q2."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2; a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-12 and e < 1e-12:
        return float(np.linalg.norm(r))
    if a < 1e-12:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e < 1e-12:
            t, s = 0.0, np.clip(-c / a, 0, 1)
        else:
            b = d1 @ d2; den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, np.clip(-c / a, 0, 1)
            elif t > 1:
                t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm(p1 + d1 * s - (p2 + d2 * t)))


def polyline_min_dist(A: np.ndarray, B: np.ndarray) -> float:
    return min(seg_dist(A[i], A[i + 1], B[j], B[j + 1]) for i in range(len(A) - 1) for j in range(len(B) - 1))
