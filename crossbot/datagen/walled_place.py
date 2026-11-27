"""Placing a held cup inside a walled support (a tray with walls): choose the placing tool yaw so the gripper body clears
the walls, from the PERCEIVED support pose and its declared dimensions (scene fixture: pos, yaw_deg, size [L, W, wall
height], wall, floor). Nothing here is specific to one scene.

Side grasp convention (crossbot/datagen/world.py side_quat): tool +z = approach (horizontal, world yaw theta), tool +x =
up. The gripper body (gripper base, link7, finger links: the cuRobo collision spheres of configs/curobo/xarm7_gripper.yml,
placed with configs/curobo/xarm7_gripper_single.urdf, fingers at the zero drive angle = widest) is rigid in the TCP frame,
so its clearance to the walls at the release pose is a function of the TCP position and the approach yaw only.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BODY_LINKS = ("xarm_gripper_base_link", "link7", "left_outer_knuckle", "right_outer_knuckle", "left_inner_knuckle",
              "right_inner_knuckle", "left_finger", "right_finger")
FINGER_LINKS = ("left_finger", "right_finger", "left_inner_knuckle", "right_inner_knuckle")   # straddle the cup: inside the walls with it
MIN_CLEAR_M = 0.012            # wanted gripper-body clearance to every wall at the release pose (planner margin + tracking)


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


@lru_cache(maxsize=1)
def body_spheres_in_tcp() -> Tuple[Tuple[str, Tuple[float, float, float], float], ...]:
    """(link, centre in the TCP frame, radius) for the gripper-body collision spheres."""
    import yaml
    urdf = ET.fromstring((ROOT / "configs/curobo/xarm7_gripper_single.urdf").read_text())
    J = {}
    for j in urdf.findall("joint"):
        o = j.find("origin"); T = np.eye(4)
        T[:3, :3] = _rpy(*[float(v) for v in o.get("rpy").split()]); T[:3, 3] = [float(v) for v in o.get("xyz").split()]
        J[j.find("child").get("link")] = (j.find("parent").get("link"), T)
    def in_gripper_base(link):          # link frame in the gripper base frame (zero joint angles)
        T = np.eye(4); l = link
        while l not in ("xarm_gripper_base_link", "link_eef", "link7"):
            p, Tj = J[l]; T = Tj @ T; l = p
        return T
    T_tcp_gb = np.linalg.inv(J["link_tcp"][1])          # gripper base in the TCP frame
    y = yaml.safe_load((ROOT / "configs/curobo/xarm7_gripper.yml").read_text())
    sph = (y.get("robot_cfg") or y)["kinematics"]["collision_spheres"]
    out = []
    for ln in BODY_LINKS:
        T = T_tcp_gb @ (np.eye(4) if ln in ("xarm_gripper_base_link", "link7") else in_gripper_base(ln))
        for s in sph.get(ln, []):
            c = T @ np.array(list(s["center"]) + [1.0])
            out.append((ln, tuple(float(v) for v in c[:3]), float(s["radius"])))
    return tuple(out)


def tool_R(theta: float) -> np.ndarray:
    d = np.array([math.cos(theta), math.sin(theta), 0.0]); x = np.array([0.0, 0.0, 1.0]); return np.stack([x, np.cross(d, x), d], axis=1)


def wall_boxes(tray: Dict) -> List[Dict]:
    """The four walls of a walled fixture as oriented boxes (centre xy, half extents, yaw, z range)."""
    L, W, H = [float(v) for v in tray["size"]]; w = float(tray.get("wall", 0.012)); z0 = float(tray["pos"][2])
    yaw = math.radians(float(tray.get("yaw_deg") or 0.0)); c, s = math.cos(yaw), math.sin(yaw); out = []
    for k, (cx, cy, sx, sy) in enumerate([(0, W / 2 - w / 2, L, w), (0, -W / 2 + w / 2, L, w), (L / 2 - w / 2, 0, w, W), (-L / 2 + w / 2, 0, w, W)]):
        out.append({"name": f"wall_{k}", "c": np.array([tray["pos"][0] + c * cx - s * cy, tray["pos"][1] + s * cx + c * cy]),
                    "h": np.array([sx / 2, sy / 2]), "yaw": yaw, "z0": z0, "z1": z0 + H})
    return out


def _sd_box(p, b) -> float:
    cs, sn = math.cos(b["yaw"]), math.sin(b["yaw"]); d = p[:2] - b["c"]
    q = np.array([abs(cs * d[0] + sn * d[1]) - b["h"][0], abs(-sn * d[0] + cs * d[1]) - b["h"][1], abs(p[2] - (b["z0"] + b["z1"]) / 2) - (b["z1"] - b["z0"]) / 2])
    return float(np.linalg.norm(np.maximum(q, 0)) + min(float(q.max()), 0.0))


def body_clearance(tray: Dict, tcp: Sequence[float], theta: float) -> Dict:
    """Minimum gripper-body clearance (m) to the walls with the TCP at `tcp` and approach yaw theta, and the closest pair."""
    R = tool_R(theta); p0 = np.asarray(tcp, float); best = (9.0, None, None)
    for ln, c, r in body_spheres_in_tcp():
        w = p0 + R @ np.asarray(c)
        for b in wall_boxes(tray):
            d = _sd_box(w, b) - r
            if d < best[0]:
                best = (d, ln, b["name"])
    return {"clear_m": round(best[0], 4), "link": best[1], "wall": best[2]}


def walled_support(sc: Dict, goal_xy: Sequence[float]) -> Optional[Dict]:
    """The scene fixture with walls whose inner area contains the goal, if any (the tray today)."""
    t = (sc.get("fixtures") or {}).get("tray")
    if not t:
        return None
    L, W, _ = [float(v) for v in t["size"]]; w = float(t.get("wall", 0.012)); yaw = math.radians(float(t.get("yaw_deg") or 0.0))
    dx, dy = goal_xy[0] - t["pos"][0], goal_xy[1] - t["pos"][1]
    u, v = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
    return t if (abs(u) < L / 2 - w and abs(v) < W / 2 - w) else None


def rank_place_yaws(tray: Dict, goal_xyz_tcp: Sequence[float], base_yaw: float, offsets_deg: Sequence[int], min_clear: float = MIN_CLEAR_M) -> List[Dict]:
    """Placing yaw offsets ordered by gripper-body clearance to the walls at the release pose (TCP above the goal):
    clear ones first (most clearance first), then the rest. base_yaw = the pick approach yaw (rad)."""
    rows = []
    for dd in offsets_deg:
        th = base_yaw + math.radians(dd); cl = body_clearance(tray, goal_xyz_tcp, th)
        rows.append(dict(cl, dd=int(dd), theta_deg=round(math.degrees(th), 1), ok=cl["clear_m"] >= min_clear))
    return sorted(rows, key=lambda r: (not r["ok"], -r["clear_m"]))


def release_shift(tray: Dict, goal_xyz_tcp: Sequence[float], theta: float, cup_radius: float, min_clear: float = MIN_CLEAR_M,
                  step: float = 0.005, max_shift: float = 0.12) -> Optional[Dict]:
    """Fallback: move the release point along the approach direction (away from the arm) until the gripper body clears the
    walls, keeping the cup itself at least min_clear inside the inner walls. None when no shift works."""
    d = np.array([math.cos(theta), math.sin(theta), 0.0]); L, W, _ = [float(v) for v in tray["size"]]; w = float(tray.get("wall", 0.012))
    yaw = math.radians(float(tray.get("yaw_deg") or 0.0)); g = np.asarray(goal_xyz_tcp, float)
    for k in range(1, int(max_shift / step) + 1):
        p = g + d * k * step; dx, dy = p[0] - tray["pos"][0], p[1] - tray["pos"][1]
        u, v = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
        if abs(u) > L / 2 - w - cup_radius - min_clear or abs(v) > W / 2 - w - cup_radius - min_clear:
            return None
        cl = body_clearance(tray, p, theta)
        if cl["clear_m"] >= min_clear:
            return dict(cl, shift_m=round(k * step, 3), xy=[round(float(p[0]), 4), round(float(p[1]), 4)])
    return None



# ------------------------------------------------------------------------------------- whole-arm clearance ranking
# The wrist (link6, rotated about the tool axis by joint 7) can hang lower than the gripper body, so ranking by the gripper
# body alone can prefer a yaw whose wrist grazes a wall. rank_place_yaws_arm solves the arm (URDF IK, joint limits, several
# seeds as a stand-in for the planner's redundancy choice) and measures every collision sphere of the arm against the walls.
@lru_cache(maxsize=1)
def _arm():
    import yaml
    urdf = ET.fromstring((ROOT / "configs/curobo/xarm7_gripper_single.urdf").read_text())
    J = {}
    for j in urdf.findall("joint"):
        o = j.find("origin"); T = np.eye(4)
        T[:3, :3] = _rpy(*[float(v) for v in o.get("rpy").split()]); T[:3, 3] = [float(v) for v in o.get("xyz").split()]
        lim = j.find("limit")
        J[j.find("child").get("link")] = {"parent": j.find("parent").get("link"), "T": T, "type": j.get("type"),
                                          "lim": (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else None}
    y = yaml.safe_load((ROOT / "configs/curobo/xarm7_gripper.yml").read_text())
    return J, (y.get("robot_cfg") or y)["kinematics"]["collision_spheres"]


_CHAIN = ("link1", "link2", "link3", "link4", "link5", "link6", "link7", "link_eef", "xarm_gripper_base_link", "link_tcp")


def _Rz(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _fk(q, Tb):
    J, _ = _arm(); F = {"link_base": Tb.copy()}; T = Tb.copy(); k = 0
    for l in _CHAIN:
        T = T @ J[l]["T"]
        if J[l]["type"] == "revolute":
            R = np.eye(4); R[:3, :3] = _Rz(q[k]); T = T @ R; k += 1
        F[l] = T.copy()
    return F


def _arm_spheres(F):
    J, S = _arm(); out = []
    for ln, sl in S.items():
        if ln == "link_base":
            continue
        if ln in F:
            Tl = F[ln]
        else:
            jj = J[ln]; Tl = (F[jj["parent"]] if jj["parent"] in F else F["xarm_gripper_base_link"] @ J[jj["parent"]]["T"]) @ jj["T"]
        for s in sl:
            out.append((ln, (Tl @ np.array(list(s["center"]) + [1.0]))[:3], float(s["radius"])))
    return out


def _ik_all(Tg, Tb, seeds, iters=120):
    J, _ = _arm(); lim = np.array([J[l]["lim"] for l in _CHAIN[:7]]); sols = []
    for q0 in seeds:
        q = np.clip(np.array(q0, float), lim[:, 0], lim[:, 1])
        for _ in range(iters):
            F = _fk(q, Tb); T = F["link_tcp"]; pt = T[:3, 3]; ep = Tg[:3, 3] - pt
            Re = Tg[:3, :3] @ T[:3, :3].T; ang = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) / 2
            if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(ang) < 2e-4:
                break
            Jm = np.zeros((6, 7))
            for k, l in enumerate(_CHAIN[:7]):
                z = F[l][:3, 2]; Jm[:3, k] = np.cross(z, pt - F[l][:3, 3]); Jm[3:, k] = z
            dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + 0.03 ** 2 * np.eye(6), np.concatenate([ep, ang]))
            q = np.clip(q + np.clip(dq, -0.25, 0.25), lim[:, 0], lim[:, 1])
        F = _fk(q, Tb); T = F["link_tcp"]; Re = Tg[:3, :3] @ T[:3, :3].T
        if np.linalg.norm(Tg[:3, 3] - T[:3, 3]) < 0.002 and math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Re) - 1) / 2)))) < 1.0:
            sols.append((q, F))
    return sols


def rank_place_yaws_arm(tray: Dict, goal_xyz_tcp: Sequence[float], base_yaw: float, offsets_deg: Sequence[int], arm_base_xy: Sequence[float],
                        arm_base_yaw_deg: float, arm_base_z: float, home_q: Sequence[float], min_clear: float = MIN_CLEAR_M, n_seeds: int = 8) -> List[Dict]:
    """Placing yaw offsets ordered by whole-arm clearance to the walls at the release pose (best IK solution per yaw).
    Yaws with no IK solution come last. All inputs in the same (station) frame."""
    J, _ = _arm(); lim = np.array([J[l]["lim"] for l in _CHAIN[:7]])
    Tb = np.eye(4); Tb[:3, :3] = _Rz(math.radians(arm_base_yaw_deg)); Tb[:3, 3] = [arm_base_xy[0], arm_base_xy[1], arm_base_z]
    rng = np.random.default_rng(0); home = np.asarray(home_q, float)
    seeds = [home] + [np.clip(home + rng.normal(0, 1.0, 7), lim[:, 0], lim[:, 1]) for _ in range(n_seeds - 1)]
    walls = wall_boxes(tray); rows = []
    for dd in offsets_deg:
        th = base_yaw + math.radians(dd); Tg = np.eye(4); Tg[:3, :3] = tool_R(th); Tg[:3, 3] = goal_xyz_tcp
        best = None
        for q, F in _ik_all(Tg, Tb, seeds):
            m = (9.0, None, None)
            for ln, c, r in _arm_spheres(F):
                for b in walls:
                    d = _sd_box(c, b) - r
                    if d < m[0]:
                        m = (d, ln, b["name"])
            if best is None or m[0] > best[0]:
                best = m
        rows.append({"dd": int(dd), "theta_deg": round(math.degrees(th), 1), "ik": best is not None,
                     "clear_m": round(best[0], 4) if best else None, "link": best[1] if best else None, "wall": best[2] if best else None,
                     "ok": bool(best and best[0] >= min_clear)})
    return sorted(rows, key=lambda r: (not r["ok"], not r["ik"], -(r["clear_m"] or -9)))
