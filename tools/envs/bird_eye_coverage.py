"""Bird-eye D435i coverage of the coffee station (pure geometry, no Isaac).

Projects station points through the calibrated D435i colour intrinsics (d435i_profile.json, unchanged) at the pose
derived from the TARION stand forward kinematics (coffee_station.stand_pose). Used to choose stand joint angles and,
in tests, to keep the whole tray, the handover spot and the machine interaction points inside the image with margin and
the stand tubes out of the image. The rendered RGB/depth check lives in tools/envs/check_station_reach.py (--bird-eye).
"""
import json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import coffee_station as cs                      # noqa: E402
from d435i_model import intrinsics               # noqa: E402

PROFILE = json.loads((ROOT / "d435i_profile.json").read_text())
KC = intrinsics(PROFILE)["color"]
WIDTH, HEIGHT = int(PROFILE["width"]), int(PROFILE["height"])
TARION_MAX_HEIGHT_M = 1.00        # retailer spec: height range 14-100 cm


def optical_frame(cam, look_at, up_hint=(0, 1, 0)):
    """Rows = optical x (right), y (down), z (forward) in the station frame."""
    z = np.asarray(look_at, float) - np.asarray(cam, float); z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up_hint, float)); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def project(points, cam, look_at, up_hint=(0, 1, 0)):
    R = optical_frame(cam, look_at, up_hint)
    P = (np.asarray(points, float) - np.asarray(cam, float)) @ R.T
    u = KC["fx"] * P[:, 0] / P[:, 2] + KC["cx"]
    v = KC["fy"] * P[:, 1] / P[:, 2] + KC["cy"]
    return np.stack([u, v, P[:, 2]], 1)


def margin_px(uvz):
    """Smallest distance (px) to the image border; negative = outside or behind the camera."""
    u, v, z = uvz[:, 0], uvz[:, 1], uvz[:, 2]
    m = np.minimum.reduce([u, WIDTH - u, v, HEIGHT - v])
    return np.where(z > 0, m, -1e9)


def station_points(setup, layout):
    """Named point sets in the station frame (z absolute)."""
    st = layout["xarm_station"]
    top = float(setup["table"]["top_height"])
    items = {i["id"]: i for i in st["items"]}
    assets = layout["assets"]
    pts = {}
    tr = items["tray"]; d = assets[tr["asset"]]["dims"]
    yaw = math.radians(float(tr.get("facing", 0.0)) - float(assets[tr["asset"]].get("front_yaw", 0.0)))   # as coffee_layout
    c, s_ = math.cos(yaw), math.sin(yaw)
    cx, cy = tr["pos"]
    pts["tray_corners"] = [[cx + c * sx * d[0] / 2 - s_ * sy * d[1] / 2, cy + s_ * sx * d[0] / 2 + c * sy * d[1] / 2, top + z]
                           for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, d[2])]
    hs = st["handover_spot"]; r = float(hs["radius"])
    pts["handover"] = [[hs["pos"][0] + r * math.cos(t), hs["pos"][1] + r * math.sin(t), top] for t in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
    m = items["coffee_machine"]
    f = cs.magnifica_features([m["pos"][0], m["pos"][1], top], m.get("facing", 0))
    pts["machine_cup"] = [f["spout"], f["cup_place"]]
    pts["machine_buttons"] = list(f["buttons"].values())
    pts["mugs"] = [[i["pos"][0], i["pos"][1], top + 0.05] for k, i in items.items() if k.startswith("mug_")]
    return pts


def stand_samples(sp, skip_near_camera_m=0.12):
    """Points along the stand tubes (clamp -> tip), excluding the ball head next to the camera."""
    J = [np.asarray(p, float) for p in sp["joints"]]
    cam = np.asarray(sp["camera"], float)
    out = []
    for a, b in zip(J[:-1], J[1:]):
        for t in np.linspace(0, 1, 12):
            p = a + t * (b - a)
            if np.linalg.norm(p - cam) > skip_near_camera_m:
                out.append(p)
    return out


def coverage(setup, layout):
    sp = cs.stand_pose(setup)
    cam, look = sp["camera"], sp["look_at"]
    res = {"camera": cam, "look_at": look, "height_above_table": sp["height_above_table"], "sets": {}}
    for name, P in station_points(setup, layout).items():
        res["sets"][name] = float(margin_px(project(P, cam, look)).min())
    S = stand_samples(sp)
    res["stand_in_image_px"] = float(margin_px(project(S, cam, look)).max()) if S else -1e9
    return res
