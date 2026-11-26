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
    out += machine_obstacles(geo)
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


def _mesh_parts():
    import json as _json
    from pathlib import Path as _P
    p = _P(__file__).resolve().parents[2] / "configs" / "datagen" / "machine_collision_D00154.json"
    return _json.loads(p.read_text()) if p.exists() else None


def machine_obstacles(geo: Dict, recess: float = 0.10) -> List[Dict]:
    """Espresso stand-in as boxes for the planner. Preferred: one box per mesh part of D00154 (portafilter + handle,
    group head, control housing, body, drip tray, steam wand, ...), normalised to the machine envelope the same way
    coffee_station.build_magnifica scales the visual, so the free space under the portafilter (the cup slot) and the
    vertical control face match what Isaac collides with. Fallback (no parts file): three-box recess model."""
    m = geo["machine"]; top = geo["top"]
    w, d, h = m["dims"]; fy = math.radians(m["facing"]); f = np.array([math.cos(fy), math.sin(fy)]); c = np.array(m["pos"], float)
    r = np.array([math.cos(fy - math.pi / 2), math.sin(fy - math.pi / 2)])
    q = yaw_quat(m["facing"] + 90.0)                 # box x = machine width (-r), y = depth (f)
    mp = _mesh_parts(); src = geo.get("mesh_source")
    if mp and src:
        lo, hi = np.array(src["overall_lo"], float), np.array(src["overall_hi"], float)
        s = np.array([w, d, h], float) / (hi - lo); cx = (lo[0] + hi[0]) / 2
        front = c + f * d / 2; out = []
        for name, b in mp["parts"].items():
            plo, phi = np.array(b["lo"], float), np.array(b["hi"], float)
            X = ((plo[0] + phi[0]) / 2 - cx) * s[0]; Yf = ((plo[1] + phi[1]) / 2 - lo[1]) * s[1]; Z = ((plo[2] + phi[2]) / 2 - lo[2]) * s[2]
            dims = ((phi - plo) * s).tolist()
            xy = front - f * Yf - r * X
            out.append({"name": "machine_" + name.replace("mesh_", ""), "dims": dims, "pos": [float(xy[0]), float(xy[1]), top + float(Z)], "quat": q})
        return out
    spec = geo["magnifica_spec"]
    head_z0 = spec["spout"]["z"] + 0.01; dt = spec["drip_tray"]
    return [
        {"name": "machine_back", "dims": [w, d - recess, h], "pos": [*(c - f * recess / 2).tolist(), top + h / 2], "quat": q},
        {"name": "machine_head", "dims": [w, recess, h - head_z0], "pos": [*(c + f * (d / 2 - recess / 2)).tolist(), top + head_z0 + (h - head_z0) / 2], "quat": q},
        {"name": "machine_drip_tray", "dims": [2 * dt["half_width"], recess + dt["protrude"], dt["height"]],
         "pos": [*(c + f * (d / 2 - recess / 2 + dt["protrude"] / 2)).tolist(), top + dt["height"] / 2], "quat": q},
    ]


def side_quat(theta: float):
    """Tool +z (approach) horizontal at world yaw theta; finger closing axis horizontal; tool +x points UP, which keeps
    the wrist D435i (67.5 mm along +x on the left stand) above the gripper instead of under it. A lift is +x."""
    d = np.array([math.cos(theta), math.sin(theta), 0.0]); x = np.array([0.0, 0.0, 1.0]); y = np.cross(d, x)
    R = np.stack([x, y, d], axis=1)
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1) * 2; return [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2; q = [0.0] * 4
    q[0] = (R[k, j] - R[j, k]) / s; q[1 + i] = s / 4; q[1 + j] = (R[j, i] + R[i, j]) / s; q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


def side_grasp_candidates(o: Dict, theta: float, spread_deg=(0, -15, 15, -30, 30, -45, 45), z_frac: float = 0.75) -> List[Dict]:
    """Horizontal side grasps whose approach points along world yaw `theta` (e.g. into the machine), so the cup can be
    slid under the spout without re-grasping. TCP at z_frac of the object's height."""
    x, y, z0 = o["pos"]; h = o["dims"].get("h", o["dims"].get("z", 0.1))
    return [{"pos": [x, y, z0 + z_frac * h], "quat": side_quat(theta + math.radians(dd)), "yaw": theta + math.radians(dd)} for dd in spread_deg]


TRAY_FLOOR_M = 0.008      # == coffee_station_task tray base box == randomize.TRAY_BASE_M
TRAY_RIM_M = 0.012        # rim thickness (coffee_station_task)


def fixture_obstacles(sc: Dict) -> List[Dict]:
    out = []; fx = sc.get("fixtures", {})
    if "tray" in fx:
        # cup-reliability round 1 (model correction, not a padding change): the authored tray (envs/tasks/
        # coffee_station_task.py) is an 8 mm floor plus four 12 mm rims of full height. It used to be one SOLID box of rim
        # height, which put every tray goal (on the floor, randomize.TRAY_BASE_M) 10 mm inside the obstacle: all lidded-cup
        # tray descends were unplannable. Floor keeps the name "tray" (whitelisted place support); rims are obstacles.
        t = fx["tray"]; Lt, Wt, Ht = t["size"]; yaw = math.radians(t["yaw_deg"]); q = yaw_quat(t["yaw_deg"])
        c, s = math.cos(yaw), math.sin(yaw); base = float(t.get("floor", TRAY_FLOOR_M)); rim = float(t.get("wall", TRAY_RIM_M))   # cafe flat tray: 14 mm walls
        out.append({"name": "tray", "dims": [Lt, Wt, base], "pos": [t["pos"][0], t["pos"][1], t["pos"][2] + base / 2], "quat": q})
        for k, (cx, cy, sx, sy) in enumerate([(0, Wt / 2 - rim / 2, Lt, rim), (0, -Wt / 2 + rim / 2, Lt, rim),
                                              (Lt / 2 - rim / 2, 0, rim, Wt), (-Lt / 2 + rim / 2, 0, rim, Wt)]):
            out.append({"name": f"tray_rim_{k}", "dims": [sx, sy, Ht], "pos": [t["pos"][0] + c * cx - s * cy, t["pos"][1] + s * cx + c * cy, t["pos"][2] + Ht / 2], "quat": q})
    return out


def object_box(o: Dict, name=None, pad=0.005) -> Dict:
    d = o["dims"]
    if o["kind"] in ("cup", "mug", "cylinder", "cup_asset", "lid_asset"):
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


def button_frame(feats: Dict, b: str):
    """Cap-centre point and outward unit normal of button b. Front-face buttons (features carry a horizontal
    `button_normal`) are pushed along -normal; legacy top-mounted buttons fall back to +z."""
    p = np.array(feats["buttons"][b], float)
    n = feats.get("button_normal")
    n = np.array(n, float) if n is not None else np.array([0.0, 0.0, 1.0])
    return p, n / np.linalg.norm(n)


def press_poses(feats: Dict, facing_deg: float, b: str, standoff: float = 0.06, depth: float = 0.0045):
    """(quats, pre, push) for pressing button b with closed fingers.
    Vertical face: tool z along -normal (horizontal push), tool +x up (wrist D435i above the gripper), so the finger
    closing axis (tool y) lies along the button row and the closed tips (about +-10 mm) cannot reach a neighbour.
    Legacy top buttons: tool down, closing axis across the row."""
    p, n = button_frame(feats, b)
    if abs(n[2]) < 0.5:
        th = math.atan2(-n[1], -n[0])
        quats = [side_quat(th + d) for d in (0.0, math.radians(8), -math.radians(8))]
    else:
        row = math.radians(facing_deg)
        quats = [down_quat(row + dk) for dk in (0.0, math.pi, math.pi / 8, -math.pi / 8)]
    return quats, p + n * standoff, p - n * depth


# Approach into the brew recess: a * (into the machine) + b * (lateral, coming from the arm's side). Straight in (b = 0)
# is blocked by the portafilter handle (#60 check_station_reach: 18.8 mm short); #60 reached the cup pose with (0.8, 0.6).
SPOUT_MIXES = ((0.8, 0.6), (0.7, 0.71), (0.9, 0.44), (0.6, 0.8))


def spout_approach_dir(machine: Dict, arm_base_xy, target_xy, mix=SPOUT_MIXES[0]):
    """Unit horizontal direction (3-vector) of the tool axis / slide for reaching the cup slot diagonally."""
    fy = math.radians(machine["facing"]); f = np.array([math.cos(fy), math.sin(fy), 0.0]); into = -f
    lat = np.array([-f[1], f[0], 0.0])
    s = float(np.sign(np.dot(np.r_[np.asarray(target_xy, float)[:2] - np.asarray(arm_base_xy, float)[:2], 0.0], lat))) or 1.0
    d = mix[0] * into + mix[1] * s * lat
    return d / np.linalg.norm(d)
