"""xArm coffee station hardware that is not in the repo work cell: the TARION TKA01-L bird-eye camera stand and a
procedural De'Longhi Magnifica (ESAM3300) built from the manufacturer's outer dimensions.

Stand: geometry and pose live in setup.json["bird_eye_stand"] (station frame = scene.py frame: origin on the floor under
the table centre, +y towards the arms / back edge, z up). `stand_pose(setup)` is forward kinematics of the stand;
the bird-eye D435i pose in setup.json["cameras"]["bird_eye"] is DERIVED from it:
    python tools/envs/coffee_station.py --write-setup      (rewrites only cameras.bird_eye pos / look_at / source)
Nothing else in the repo duplicates the camera pose.

Magnifica: no Magnifica model exists in NVIDIA SimReady (searched 2026-11-11); this is a clearly labelled procedural
stand-in with the real outer dimensions (279 W x 389 D x 367 H mm) and the features the arms interact with (front
spout recess over the drip tray, top-front buttons, two front dials, steam wand). Feature positions inside the body are
estimates from photos, not manufacturer drawings.
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# ------------------------------------------------------------------ TARION TKA01-L stand
def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def stand_pose(setup):
    """Forward kinematics of the TARION stand. Returns joint points, camera position, look-at target (station frame)."""
    s = setup["bird_eye_stand"]
    t = setup["table"]
    top = float(t["top_height"])
    half_d = float(t["size"][1]) / 2
    half_w = float(t["size"][0]) / 2
    c = s["clamp"]
    inset = float(s["clamp_inset_m"])
    if c["edge"] == "back":
        base = np.array([float(c["along"]), half_d - inset])
    elif c["edge"] == "front":
        base = np.array([float(c["along"]), -half_d + inset])
    elif c["edge"] == "left":
        base = np.array([-half_w + inset, float(c["along"])])
    elif c["edge"] == "right":
        base = np.array([half_w - inset, float(c["along"])])
    else:
        raise ValueError("bird_eye_stand.clamp.edge must be back|front|left|right")
    target = np.array(s["look_at"], float)
    L = [float(x) for x in s["segments_m"]]
    elev = [math.radians(float(x)) for x in s["segment_elevation_deg"]]
    yaw = math.atan2(target[1] - base[1], target[0] - base[0]) if s.get("reach_toward_target", True) else math.radians(float(s["yaw_deg"]))
    h = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    p0 = np.array([base[0], base[1], top + float(s["clamp_height_m"])])
    pts = [p0]
    for Li, ei in zip(L, elev):
        pts.append(pts[-1] + Li * (math.cos(ei) * h + math.sin(ei) * np.array([0, 0, 1.0])))
    tip = pts[-1]
    look = _unit(target - tip)
    cam = tip + look * float(s["ball_head_m"])          # ball head + camera body along the viewing direction
    return {"clamp_xy": base.tolist(), "joints": [p.tolist() for p in pts], "tip": tip.tolist(), "camera": cam.tolist(),
            "look_at": target.tolist(), "yaw_deg": math.degrees(yaw), "height_above_table": float(cam[2] - top),
            "max_height_above_table": float(s["clamp_height_m"] + sum(L) + s["ball_head_m"])}


def write_setup(path=ROOT / "setup.json"):
    setup = json.loads(Path(path).read_text(encoding="utf-8"))
    sp = stand_pose(setup)
    cam = setup["cameras"]["bird_eye"]
    cam["pos"] = [round(v, 4) for v in sp["camera"]]
    cam["look_at"] = [round(v, 4) for v in sp["look_at"]]
    cam["source"] = ("derived from setup.json bird_eye_stand (TARION TKA01-L forward kinematics, tools/envs/coffee_station.py "
                     "--write-setup); stand segment lengths and joint angles are estimates, not measured")
    Path(path).write_text(json.dumps(setup, indent=1) + "\n", encoding="utf-8")
    return sp


# ------------------------------------------------------------------ De'Longhi Magnifica (procedural)
MAGNIFICA = {
    "dims": [0.279, 0.389, 0.367],          # W, D, H (De'Longhi ESAM3300: 11.0 x 15.3 x 14.4 in)
    "recess": {"half_width": 0.072, "depth": 0.105, "z": [0.032, 0.175]},
    "spout": {"y_from_front": 0.048, "z": 0.150},        # outlet bottom; max cup height 10.9 cm above the grid
    "drip_tray": {"half_width": 0.105, "protrude": 0.035, "height": 0.032},
    "buttons": {"y_from_front": 0.035, "x": [-0.085, -0.051, -0.017, 0.017, 0.051, 0.085]},
    "dials": {"x": [-0.098, 0.098], "z_from_top": 0.065},
    "mass_kg": 10.5,
}


def magnifica_features(pos, facing_deg, spec=MAGNIFICA):
    """World positions of the parts the arms use (pos = footprint centre on the table top)."""
    w, d, hgt = spec["dims"]
    yaw = math.radians(facing_deg)
    f = np.array([math.cos(yaw), math.sin(yaw)])              # front direction
    r = np.array([math.cos(yaw - math.pi / 2), math.sin(yaw - math.pi / 2)])   # machine's right
    c = np.asarray(pos[:2], float)
    z0 = float(pos[2])
    front = c + f * d / 2
    spout = front - f * spec["spout"]["y_from_front"]
    out = {"front_centre": front.tolist() + [z0], "spout": spout.tolist() + [z0 + spec["spout"]["z"]],
           "cup_place": spout.tolist() + [z0 + spec["drip_tray"]["height"]],
           "buttons": [(front - f * spec["buttons"]["y_from_front"] + r * x).tolist() + [z0 + hgt] for x in spec["buttons"]["x"]],
           "top": z0 + hgt}
    return out


def build_magnifica(stage, path, mats, spec=MAGNIFICA, collide=True):
    """Procedural Magnifica in its own frame: origin at the bottom centre, front facing local -y."""
    from pxr import UsdGeom, UsdPhysics, Gf
    import build_coffee_lab as b
    w, d, h = spec["dims"]
    yf = -d / 2
    rc = spec["recess"]; rw, rd, (rz0, rz1) = rc["half_width"], rc["depth"], rc["z"]
    base_h = spec["drip_tray"]["height"]
    UsdGeom.Xform.Define(stage, path)
    box = lambda name, c, s, m, col=collide: b._box(stage, f"{path}/{name}", c, s, mats[m], collide=col)
    # body around the spout recess: black sides and back, silver front and top
    box("body_rear", (0, (yf + rd + d / 2) / 2, (base_h + h) / 2), (w, d / 2 - yf - rd, h - base_h), "black")
    box("body_front_left", (-(w / 2 + rw) / 2, yf + rd / 2, (base_h + h) / 2), (w / 2 - rw, rd, h - base_h), "silver")
    box("body_front_right", ((w / 2 + rw) / 2, yf + rd / 2, (base_h + h) / 2), (w / 2 - rw, rd, h - base_h), "silver")
    box("body_over_recess", (0, yf + rd / 2, (rz1 + h) / 2), (2 * rw, rd, h - rz1), "silver")
    box("plinth", (0, 0, base_h / 2), (w, d, base_h), "black")
    box("top_panel", (0, yf + 0.06, h + 0.002), (w - 0.01, 0.11, 0.004), "silver", False)
    box("recess_back", (0, yf + rd - 0.002, (rz0 + rz1) / 2), (2 * rw, 0.004, rz1 - rz0), "darkgrey", False)
    dt = spec["drip_tray"]
    box("drip_tray", (0, yf + (rd - dt["protrude"]) / 2, base_h / 2 + 0.001), (2 * dt["half_width"], rd + dt["protrude"], base_h), "silver")
    box("drip_grid", (0, yf + (rd - dt["protrude"]) / 2, base_h + 0.002), (2 * dt["half_width"] - 0.012, rd + dt["protrude"] - 0.012, 0.003), "darkgrey", False)
    sp = spec["spout"]
    box("spout_block", (0, yf + sp["y_from_front"], rz1 - 0.012), (0.07, 0.05, 0.024), "silver")
    for k, x in enumerate((-0.012, 0.012)):
        b._cyl(stage, f"{path}/spout_{k}", (x, yf + sp["y_from_front"], sp["z"] + 0.006), 0.005, 0.03, "Z", mats["silver"])
    for k, x in enumerate(spec["buttons"]["x"]):
        b._cyl(stage, f"{path}/button_{k}", (x, yf + spec["buttons"]["y_from_front"], h + 0.006), 0.0075, 0.006, "Z", mats["black"], collide=collide)
    for k, x in enumerate(spec["dials"]["x"]):
        b._cyl(stage, f"{path}/dial_{k}", (x, yf - 0.007, h - spec["dials"]["z_from_top"]), 0.017, 0.014, "Y", mats["silver"])
    b._cyl(stage, f"{path}/steam_wand", (w / 2 - 0.03, yf - 0.018, 0.16), 0.005, 0.16, "Z", mats["silver"])
    b._cyl(stage, f"{path}/steam_knob", (w / 2 - 0.03, yf - 0.012, 0.30), 0.012, 0.03, "Z", mats["black"])
    box("bean_lid", (-w / 2 + 0.075, d / 2 - 0.12, h + 0.006), (0.11, 0.14, 0.008), "black", False)
    box("badge", (0, yf - 0.0015, h - 0.025), (0.06, 0.002, 0.012), "black", False)
    return path


# ------------------------------------------------------------------ TARION stand geometry
def build_stand(stage, path, setup, mats):
    """Steel C-clamp on the table edge, three 30 mm tubes with gear joints, ball head. Static colliders."""
    from pxr import UsdGeom, UsdPhysics, Gf
    import build_coffee_lab as b
    sp = stand_pose(setup)
    s = setup["bird_eye_stand"]
    top = float(setup["table"]["top_height"])
    UsdGeom.Xform.Define(stage, path)
    cx, cy = sp["clamp_xy"]
    tth = float(setup["table"]["size"][2])
    b._box(stage, f"{path}/clamp_top", (cx, cy, top + s["clamp_height_m"] / 2), (0.06, 0.075, s["clamp_height_m"]), mats["stand"])
    out = 1.0 if s["clamp"]["edge"] in ("back", "right") else -1.0
    ax = 1 if s["clamp"]["edge"] in ("back", "front") else 0
    e = [0.0, 0.0]; e[ax] = out * (s["clamp_inset_m"] + 0.012)
    b._box(stage, f"{path}/clamp_spine", (cx + e[0], cy + e[1], top - tth / 2), (0.06 if ax else 0.02, 0.02 if ax else 0.06, tth + 0.1), mats["stand"])
    b._box(stage, f"{path}/clamp_jaw", (cx, cy, top - tth - 0.03), (0.06, 0.075, 0.012), mats["stand"])
    r = float(s["tube_diameter_m"]) / 2
    pts = [np.array(p) for p in sp["joints"]]
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        seg = p1 - p0; L = float(np.linalg.norm(seg)); mid = (p0 + p1) / 2
        cyl = UsdGeom.Cylinder.Define(stage, f"{path}/tube_{i}")
        cyl.CreateRadiusAttr(r); cyl.CreateHeightAttr(L); cyl.CreateAxisAttr("Z")
        zax = seg / L
        q = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*map(float, zax))).GetQuat()
        xf = UsdGeom.Xformable(cyl); xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, mid)))
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q))
        b._bind(cyl.GetPrim(), mats["stand"]); UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
        b._cyl(stage, f"{path}/gear_joint_{i}", tuple(p1), r + 0.012, 0.05, "X" if abs(zax[2]) > 0.7 else "Z", mats["stand"], collide=True)
    tip = np.array(sp["tip"]); cam = np.array(sp["camera"])
    b._cyl(stage, f"{path}/ball_head", tuple((tip + cam) / 2), 0.018, float(np.linalg.norm(cam - tip)) * 0.9, "Z", mats["stand"])
    return sp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-setup", action="store_true")
    a = ap.parse_args()
    if a.write_setup:
        print(json.dumps(write_setup(), indent=1))
    else:
        print(json.dumps(stand_pose(json.loads((ROOT / "setup.json").read_text(encoding="utf-8"))), indent=1))
