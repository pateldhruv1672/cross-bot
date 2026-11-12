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
    # Top-front control panel. Functions from the Magnifica (ESAM) operating instructions, control panel items 1-11:
    # on/off, one cup, two cups, hot water/steam, rinse/descale, ground coffee; left knob = coffee quantity, right
    # knob = grind quantity (strength). Order left->right follows the manual figure; spacing and sizes are ESTIMATES.
    "buttons": {"y_from_front": 0.035, "labels": ["power", "one_cup", "two_cups", "hot_water_steam", "rinse", "ground_coffee"],
                "x": [-0.0775, -0.0465, -0.0155, 0.0155, 0.0465, 0.0775], "radius": 0.0075, "cap_height": 0.006,
                "travel_m": 0.004, "pressed_below_m": -0.003, "stiffness_n_per_m": 800.0, "damping": 4.0, "preload_m": 0.0015},
    "dials": {"labels": ["coffee_quantity", "coffee_strength"], "x": [-0.110, 0.110], "z_from_top": 0.065},
    "mass_kg": 10.5,
}


def magnifica_features(pos, facing_deg, spec=MAGNIFICA):
    """World positions of the parts the arms use (pos = footprint centre on the table top, facing = front direction)."""
    w, d, hgt = spec["dims"]
    yaw = math.radians(facing_deg)
    f = np.array([math.cos(yaw), math.sin(yaw)])              # front direction
    r = np.array([math.cos(yaw - math.pi / 2), math.sin(yaw - math.pi / 2)])   # machine's right (operator's left->right is -r)
    c = np.asarray(pos[:2], float)
    z0 = float(pos[2])
    front = c + f * d / 2
    spout = front - f * spec["spout"]["y_from_front"]
    bt = spec["buttons"]
    # machine-local +x (the operator's right when facing the machine) is -r in the world
    buttons = {lab: (front - f * bt["y_from_front"] - r * x).tolist() + [z0 + hgt + bt["cap_height"]] for lab, x in zip(bt["labels"], bt["x"])}
    return {"front_centre": front.tolist() + [z0], "spout": spout.tolist() + [z0 + spec["spout"]["z"]],
            "cup_place": spout.tolist() + [z0 + spec["drip_tray"]["height"]], "buttons": buttons, "top": z0 + hgt,
            "footprint_corners": [(c + sx * (-r) * w / 2 + sy * f * d / 2).tolist() for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]}


def build_magnifica(stage, path, mats, spec=MAGNIFICA, collide=True, articulated=True):
    """Procedural Magnifica in its own frame: origin at the bottom centre, front facing local -y.
    articulated=True: fixed-base articulation (Body fixed to the world) with one prismatic, spring-returned link per
    button: <path>/btn_<label> on joint <path>/btn_<label>_joint (axis local z, 0 = rest, -travel = fully pressed)."""
    from pxr import UsdGeom, UsdPhysics, Gf, Sdf
    import build_coffee_lab as b
    w, d, h = spec["dims"]
    yf = -d / 2
    rc = spec["recess"]; rw, rd, (rz0, rz1) = rc["half_width"], rc["depth"], rc["z"]
    base_h = spec["drip_tray"]["height"]
    root = UsdGeom.Xform.Define(stage, path)
    body = UsdGeom.Xform.Define(stage, path + "/Body")
    bp = path + "/Body"
    box = lambda name, c, s, m, col=collide: b._box(stage, f"{bp}/{name}", c, s, mats[m], collide=col)
    box("body_rear", (0, (yf + rd + d / 2) / 2, (base_h + h) / 2), (w, d / 2 - yf - rd, h - base_h), "black")
    box("body_front_left", (-(w / 2 + rw) / 2, yf + rd / 2, (base_h + h) / 2), (w / 2 - rw, rd, h - base_h), "silver")
    box("body_front_right", ((w / 2 + rw) / 2, yf + rd / 2, (base_h + h) / 2), (w / 2 - rw, rd, h - base_h), "silver")
    box("body_over_recess", (0, yf + rd / 2, (rz1 + h) / 2), (2 * rw, rd, h - rz1), "silver")
    box("plinth", (0, 0, base_h / 2), (w, d, base_h), "black")
    box("top_panel", (0, yf + 0.06, h + 0.0015), (w - 0.01, 0.11, 0.003), "silver", False)
    box("recess_back", (0, yf + rd - 0.002, (rz0 + rz1) / 2), (2 * rw, 0.004, rz1 - rz0), "darkgrey", False)
    dt = spec["drip_tray"]
    box("drip_tray", (0, yf + (rd - dt["protrude"]) / 2, base_h / 2 + 0.001), (2 * dt["half_width"], rd + dt["protrude"], base_h), "silver")
    box("drip_grid", (0, yf + (rd - dt["protrude"]) / 2, base_h + 0.002), (2 * dt["half_width"] - 0.012, rd + dt["protrude"] - 0.012, 0.003), "darkgrey", False)
    sp = spec["spout"]
    box("spout_block", (0, yf + sp["y_from_front"], rz1 - 0.012), (0.07, 0.05, 0.024), "silver")
    for k, x in enumerate((-0.012, 0.012)):
        b._cyl(stage, f"{bp}/spout_{k}", (x, yf + sp["y_from_front"], sp["z"] + 0.006), 0.005, 0.03, "Z", mats["silver"])
    for lab, x in zip(spec["dials"]["labels"], spec["dials"]["x"]):
        b._cyl(stage, f"{bp}/dial_{lab}", (x, yf - 0.007, h - spec["dials"]["z_from_top"]), 0.017, 0.014, "Y", mats["silver"])
    b._cyl(stage, f"{bp}/steam_wand", (w / 2 - 0.03, yf - 0.018, 0.16), 0.005, 0.16, "Z", mats["silver"])
    b._cyl(stage, f"{bp}/steam_knob", (w / 2 - 0.03, yf - 0.012, 0.30), 0.012, 0.03, "Z", mats["black"])
    box("bean_lid", (-w / 2 + 0.075, d / 2 - 0.12, h + 0.006), (0.11, 0.14, 0.008), "black", False)
    # Real espresso mesh, explicitly a stand-in (not an exact Magnifica). Preserve its portafilter, steam wand and
    # textured fascia. Replace only the obsolete procedural body visuals/colliders; the labelled pressable controls
    # below remain our task interface. Normalized outer dimensions follow the ESAM3300 envelope.
    import coffee_layout as cl
    lay = cl.load()
    try:
        file = b._asset_file(lay, "espresso_visual") if "espresso_visual" in lay["assets"] else None
    except FileNotFoundError:
        file = None            # proxy builds without downloaded assets keep the dimensioned body
    if file is not None:
        import os
        lo, hi, mpu = b._asset_bounds(file)
        scale = np.array(spec["dims"], float) / (np.array(hi) - np.array(lo))
        for child in list(body.GetPrim().GetChildren()):
            stage.RemovePrim(child.GetPath())
        visual = stage.DefinePrim(bp + "/EspressoMesh", "Xform")
        rp = stage.GetRootLayer().realPath
        visual.GetReferences().AddReference(os.path.relpath(file, Path(rp).parent).replace(os.sep, "/") if rp else Path(file).as_posix())
        b._select_physics_variant(visual)
        b._localize_reset_xforms(visual)
        off = (-(lo[0] + hi[0]) / 2 * scale[0], -(lo[1] + hi[1]) / 2 * scale[1], -lo[2] * scale[2])
        b._xf(visual, tuple(map(float, off)), 0.0, tuple(map(float, scale)))
        b._apply_physics_mode(stage, visual, "static", None)
        root.GetPrim().SetCustomDataByKey("crossbot:visual_model", "PalatialSim D00154 espresso machine, CC-BY-4.0; scaled stand-in, NOT DeLonghi Magnifica")
    bt = spec["buttons"]
    if not articulated:
        for lab, x in zip(bt["labels"], bt["x"]):
            b._cyl(stage, f"{bp}/btn_{lab}", (x, yf + bt["y_from_front"], h + bt["cap_height"] / 2), bt["radius"], bt["cap_height"], "Z", mats["black"], collide=collide)
        return path
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    root.GetPrim().CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(float(spec["mass_kg"]))
    m = UsdGeom.Xformable(body.GetPrim()).ComputeLocalToWorldTransform(0)
    t = m.ExtractTranslation(); q = m.ExtractRotationQuat()
    fj = UsdPhysics.FixedJoint.Define(stage, path + "/WorldFixed")
    fj.CreateBody1Rel().SetTargets([body.GetPath()])
    fj.CreateLocalPos0Attr(Gf.Vec3f(*map(float, t))); fj.CreateLocalRot0Attr(Gf.Quatf(float(q.GetReal()), *map(float, q.GetImaginary())))
    fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0)); fj.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    for lab, x in zip(bt["labels"], bt["x"]):
        lp = f"{path}/btn_{lab}"
        link = UsdGeom.Xform.Define(stage, lp)
        b._xf(link, (x, yf + bt["y_from_front"], h))
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(0.02)
        b._cyl(stage, f"{lp}/cap", (0, 0, bt["cap_height"] / 2), bt["radius"], bt["cap_height"], "Z", mats["black"], collide=True)
        b._tag(link.GetPrim(), f"magnifica_{lab}", "machine_button", label=lab)
        j = UsdPhysics.PrismaticJoint.Define(stage, lp + "_joint")
        j.CreateBody0Rel().SetTargets([body.GetPath()]); j.CreateBody1Rel().SetTargets([link.GetPath()])
        j.CreateAxisAttr("Z")
        j.CreateLocalPos0Attr(Gf.Vec3f(x, yf + bt["y_from_front"], h)); j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
        j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0)); j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        j.CreateLowerLimitAttr(-bt["travel_m"]); j.CreateUpperLimitAttr(0.0)
        drv = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
        drv.CreateTypeAttr("force"); drv.CreateTargetPositionAttr(bt["preload_m"])   # rests against the upper stop
        drv.CreateStiffnessAttr(bt["stiffness_n_per_m"]); drv.CreateDampingAttr(bt["damping"])
        j.GetPrim().SetCustomDataByKey("crossbot:pressed_below_m", float(bt["pressed_below_m"]))
    return path


def button_states(stage, machine_path):
    """{label: (displacement_m, pressed)} from the live rigid-body poses (call while playing)."""
    from omni.physx import get_physx_interface
    out = {}
    bt = MAGNIFICA["buttons"]
    pb = get_physx_interface().get_rigidbody_transformation(machine_path + "/Body")
    zb = np.array(pb["position"]); qb = pb["rotation"]
    x, y, z, w = qb
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    for lab, bx in zip(bt["labels"], bt["x"]):
        p = np.array(get_physx_interface().get_rigidbody_transformation(f"{machine_path}/btn_{lab}")["position"])
        rest = zb + R @ np.array([bx, -MAGNIFICA["dims"][1] / 2 + bt["y_from_front"], MAGNIFICA["dims"][2]])
        dz = float((R.T @ (p - rest))[2])
        out[lab] = (dz, dz <= bt["pressed_below_m"])
    return out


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
    # D435i body (90 x 25 x 25 mm) on the ball head, long axis horizontal, looking at the target
    # The body sits BEHIND the optical centre (front glass 2 mm behind it) so the simulated D435i never sees its own housing;
    # long axis along the image x axis (same optical frame convention as the rig: up_hint +y).
    look = np.array(sp["look_at"]) - cam; look /= np.linalg.norm(look)
    xo = np.cross(look, [0.0, 1.0, 0.0]); xo /= np.linalg.norm(xo)
    zl = -look; yl = np.cross(zl, xo)
    centre = cam - look * (0.0125 + 0.002)
    body = UsdGeom.Cube.Define(stage, f"{path}/d435i_body"); body.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(body); xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, centre)))
    m = Gf.Matrix3d(*map(float, np.stack([xo, yl, zl]).ravel()))     # rows = local axes in the world (USD row-vector form)
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(m.ExtractRotation().GetQuat()); xf.AddScaleOp().Set(Gf.Vec3f(0.090, 0.025, 0.025))
    b._bind(body.GetPrim(), mats["stand"])
    return sp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-setup", action="store_true")
    a = ap.parse_args()
    if a.write_setup:
        print(json.dumps(write_setup(), indent=1))
    else:
        print(json.dumps(stand_pose(json.loads((ROOT / "setup.json").read_text(encoding="utf-8"))), indent=1))
