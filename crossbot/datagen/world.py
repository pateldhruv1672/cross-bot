"""Planning world and grasp/press poses for the coffee station (pure numpy; station frame, metres, quats wxyz)."""
from __future__ import annotations
import math
from typing import Dict, List
import numpy as np


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return [w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2]


def down_quat(yaw_rad: float):
    """Tool +z (approach) pointing to world -z, fingers' closing axis rotated by yaw about world z (controller.down_quat)."""
    return qmul([math.cos(yaw_rad / 2), 0, 0, math.sin(yaw_rad / 2)], [0.0, 1.0, 0.0, 0.0])


def yaw_quat(deg):
    h = math.radians(deg) / 2
    return [math.cos(h), 0.0, 0.0, math.sin(h)]


def static_obstacles(geo: Dict) -> List[Dict]:
    """Table slab, Magnifica body (incl. drip tray), TARION stand pole; boxes slightly inflated where safe."""
    top = geo["top"]; L, W = geo["table_size"]
    out = [{"name": "table", "dims": [L, W, 0.04], "pos": [0, 0, top - 0.02]}]
    m = geo["machine"]; w, d, h = m["dims"]; prot = float(geo["magnifica_spec"]["drip_tray"]["protrude"])
    yaw = math.radians(m["facing"]); f = np.array([math.cos(yaw), math.sin(yaw)])
    q = yaw_quat(m["facing"] + 90.0)      # box x = machine width (right), y = depth (front)
    out.append({"name": "machine_body", "dims": [w, d, h], "pos": [m["pos"][0], m["pos"][1], top + h / 2], "quat": q})
    tray_c = np.array(m["pos"]) + f * (d / 2 + prot / 2)
    out.append({"name": "machine_drip_tray", "dims": [0.21, prot + 0.01, 0.034], "pos": [tray_c[0], tray_c[1], top + 0.017], "quat": q})
    st = geo.get("stand")
    if st:
        pts = np.array(st["joints"])
        for i in range(len(pts) - 1):
            c = (pts[i] + pts[i + 1]) / 2; seg = pts[i + 1] - pts[i]; Lg = float(np.linalg.norm(seg))
            ang = math.degrees(math.atan2(seg[1], seg[0]))
            horiz = abs(seg[2]) < 0.7 * Lg
            dims = [Lg + 0.04, 0.05, 0.05] if horiz else [0.05, 0.05, Lg + 0.04]
            out.append({"name": f"stand_{i}", "dims": dims, "pos": c.tolist(), "quat": yaw_quat(ang) if horiz else [1, 0, 0, 0]})
    return out


def fixture_obstacles(sc: Dict) -> List[Dict]:
    out = []; fx = sc.get("fixtures", {})
    if "tray" in fx:
        t = fx["tray"]; Lt, Wt, Ht = t["size"]
        out.append({"name": "tray", "dims": [Lt, Wt, Ht], "pos": [t["pos"][0], t["pos"][1], t["pos"][2] + Ht / 2], "quat": yaw_quat(t["yaw_deg"])})
    return out


def object_box(o: Dict, name=None, pad=0.005) -> Dict:
    d = o["dims"]
    if o["kind"] in ("cup", "mug", "cylinder"):
        dia = max(d.get("top_d", 0), d.get("d", 0), d.get("bottom_d", 0)); h = d["h"]
        dims = [dia + pad, dia + pad + (0.05 if o["kind"] == "mug" else 0), h + pad]
    else:
        dims = [d["x"] + pad, d["y"] + pad, d["z"] + pad]; h = d["z"]
    return {"name": name or o["id"], "dims": dims, "pos": [o["pos"][0], o["pos"][1], o["pos"][2] + h / 2], "quat": yaw_quat(o["yaw_deg"])}


def grasp_candidates(o: Dict, n_yaw: int = 8) -> List[Dict]:
    """Top-down grasp poses (TCP = pad centre between the fingertips) around the object's grasp height."""
    g = o["grasp"]; x, y, z0 = o["pos"]; z = z0 + g["z"]
    if g.get("axis_yaw_free", 1.0) > 0.5:       # round: any closing direction (mug: keep fingers off the handle side)
        yaws = [2 * math.pi * k / n_yaw for k in range(n_yaw)]
        if o["kind"] == "mug":
            hy = math.radians(o["yaw_deg"]); yaws = [hy + math.pi / 2 + a for a in (-0.35, 0.0, 0.35, math.pi - 0.35, math.pi, math.pi + 0.35)]
    else:
        base = math.radians(o["yaw_deg"] + g.get("axis_yaw_deg", 0.0))
        yaws = [base, base + math.pi]
    # xArm gripper: fingers close along the gripper base y axis; down_quat(yaw) rotates that axis to world yaw+90
    return [{"pos": [x, y, z], "quat": down_quat(a - math.pi / 2), "yaw": a} for a in yaws]
