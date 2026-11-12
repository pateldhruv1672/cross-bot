"""Build the coffee-service lab USD from envs/coffee_lab/layout.yaml.

    full (assets + xArm station + people + robots; run with Isaac Sim's python, e.g. inside open_coffee_lab.py):
        from build_coffee_lab import build; build()
    proxy (no downloaded assets, no Isaac: boxes with the same footprints; used by tests and on machines without assets):
        python tools/envs/build_coffee_lab.py --proxy

Outputs envs/coffee_lab/usd/coffee_lab.usda (and xarm_station.usda in full mode). Everything is generated; edit the
layout, not the USD. Physics: PhysX scene at 200 Hz (TGS, CCD), static colliders for the shell and furniture, rigid
cups/tray, doors as fixed-base articulations (frame link fixed to the world + hinged panel), locked doors have hinge
limits [0, 0]. Every prim that matters carries customData crossbot:id / crossbot:semantic for perception ground truth.
"""
import argparse, json, math, os, sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coffee_layout as cl

PHYSICS_HZ = 200


# ---------------------------------------------------------------- helpers
def _xf(prim_or_schema, pos=(0, 0, 0), yaw=0.0, scale=None):
    xf = UsdGeom.Xformable(prim_or_schema)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    if yaw:
        xf.AddRotateZOp().Set(float(yaw))
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))
    return xf


def _material(stage, name, color, roughness=0.6, metallic=0.0, emissive=None):
    path = f"/World/Looks/{name}"
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if emissive is not None:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _box(stage, path, centre, size, mat=None, collide=True, yaw=0.0, color=None):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    _xf(c, centre, yaw, size)
    if color is not None:
        c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if mat is not None:
        _bind(c.GetPrim(), mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c


def _cyl(stage, path, centre, radius, height, axis="Z", mat=None, collide=False):
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(float(radius)); c.CreateHeightAttr(float(height)); c.CreateAxisAttr(axis)
    _xf(c, centre)
    if mat is not None:
        _bind(c.GetPrim(), mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c


def _tag(prim, ident, semantic=None, **extra):
    prim.SetCustomDataByKey("crossbot:id", ident)
    if semantic:
        prim.SetCustomDataByKey("crossbot:semantic", semantic)
    for k, v in extra.items():
        prim.SetCustomDataByKey(f"crossbot:{k}", v)


def _quat_yaw(deg):
    h = math.radians(deg) / 2
    return Gf.Quatf(math.cos(h), 0.0, 0.0, math.sin(h))


# ---------------------------------------------------------------- shell
def build_shell(stage, lay, mats):
    W, L = lay["room"]["size"]
    t, H = lay["room"]["wall_thickness"], lay["room"]["wall_height"]
    m = lay["room"]["outside_floor_margin"]
    floor = _box(stage, "/World/Room/Floor", (W / 2, L / 2, -0.05), (W + 2 * (t + m), L + 2 * (t + m), 0.1), mats["floor"])
    _tag(floor.GetPrim(), "floor", "floor")
    for i, w in enumerate(cl.wall_boxes(lay)):
        cx, cy, cz, sx, sy, sz = w["box"]
        b = _box(stage, f"/World/Room/Walls/{w['wall']}_{i:02d}", (cx, cy, cz), (sx, sy, sz), mats["wall"])
        _tag(b.GetPrim(), f"wall_{w['wall']}", "wall")
    if lay["room"].get("ceiling", True):
        c = _box(stage, "/World/Room/Ceiling", (W / 2, L / 2, H + 0.05), (W + 2 * t, L + 2 * t, 0.1), mats["ceiling"])
        _tag(c.GetPrim(), "ceiling", "ceiling")
    li = lay["room"]["lights"]
    nx, ny = li["grid"]
    px, py = li["panel_size"]
    for i in range(nx):
        for j in range(ny):
            x, y = W * (i + 0.5) / nx, L * (j + 0.5) / ny
            r = UsdLux.RectLight.Define(stage, f"/World/Room/Lights/panel_{i}_{j}")
            r.CreateWidthAttr(float(px)); r.CreateHeightAttr(float(py))
            r.CreateIntensityAttr(float(li["intensity"]))
            r.CreateEnableColorTemperatureAttr(True); r.CreateColorTemperatureAttr(float(li["temperature"]))
            _xf(r, (x, y, H - 0.02))                       # RectLight emits along its local -Z (down)
            _box(stage, f"/World/Room/Lights/fixture_{i}_{j}", (x, y, H - 0.008), (px + 0.04, py + 0.04, 0.016), mats["fixture"], collide=False)
    dome = UsdLux.DomeLight.Define(stage, "/World/Room/Fill")
    dome.CreateIntensityAttr(250.0)


# ---------------------------------------------------------------- doors
def build_door(stage, lay, d, mats):
    dp = lay["door_physics"]
    g = cl.door_geometry(lay, d)
    t = lay["room"]["wall_thickness"]
    w, h, pt, fw = d["width"], d["height"], dp["panel_thickness"], dp["frame_width"]
    s = g["open_sign"]                      # local +y (= z x latch) points to the swing side when s > 0
    root = f"/World/Doors/{d['id']}"
    door = UsdGeom.Xform.Define(stage, root)
    _tag(door.GetPrim(), d["id"], "door", locked=bool(d["locked"]), push_from=g["push_from"], pull_from=g["pull_from"],
         opens="in" if d["swing"] == "in" else "out", label=d.get("label", d["id"]))
    UsdPhysics.ArticulationRootAPI.Apply(door.GetPrim())
    pose = (float(g["hinge"][0]), float(g["hinge"][1]), 0.0)
    # Frame link: jambs + head across the wall thickness, fixed to the world.
    frame = UsdGeom.Xform.Define(stage, root + "/Frame")
    _xf(frame, pose, g["yaw_deg"])
    UsdPhysics.RigidBodyAPI.Apply(frame.GetPrim())
    UsdPhysics.MassAPI.Apply(frame.GetPrim()).CreateMassAttr(15.0)
    ty = -s * t / 2                         # wall body lies on the side away from the swing direction
    _box(stage, root + "/Frame/jamb_hinge", (-fw / 2, ty, (h + fw) / 2), (fw, t, h + fw), mats["frame"])
    _box(stage, root + "/Frame/jamb_latch", (w + fw / 2, ty, (h + fw) / 2), (fw, t, h + fw), mats["frame"])
    _box(stage, root + "/Frame/head", (w / 2, ty, h + fw / 2), (w + 2 * fw, t, fw), mats["frame"])
    fj = UsdPhysics.FixedJoint.Define(stage, root + "/WorldFixed")
    fj.CreateBody1Rel().SetTargets([frame.GetPath()])
    fj.CreateLocalPos0Attr(Gf.Vec3f(*pose)); fj.CreateLocalRot0Attr(_quat_yaw(g["yaw_deg"]))
    fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0)); fj.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    # Panel link.
    panel = UsdGeom.Xform.Define(stage, root + "/Panel")
    _xf(panel, pose, g["yaw_deg"])
    UsdPhysics.RigidBodyAPI.Apply(panel.GetPrim())
    UsdPhysics.MassAPI.Apply(panel.GetPrim()).CreateMassAttr(float(dp["panel_mass"]))
    gap = 0.004
    _box(stage, root + "/Panel/leaf", (w / 2, -s * pt / 2, h / 2 + 0.006), (w - 2 * gap, pt, h - 0.012 - gap), mats["door"])
    hx = w - 0.09
    pull_y, push_y = s * 1.0, -s * 1.0      # pull hardware on the swing-side face, push plate on the other face
    _cyl(stage, root + "/Panel/pull_bar", (hx, pull_y * 0.055, 1.05), 0.0125, 0.32, "Z", mats["metal"], collide=True)
    for k, zz in enumerate((0.92, 1.18)):
        _cyl(stage, root + f"/Panel/pull_standoff_{k}", (hx, pull_y * 0.0275, zz), 0.008, 0.055, "Y", mats["metal"])
    _box(stage, root + "/Panel/push_plate", (hx - 0.01, -s * (pt + 0.0015), 1.10), (0.10, 0.003, 0.30), mats["metal"], collide=False)
    if d["locked"]:
        for k, yy in enumerate((s * 0.006, -s * (pt + 0.006))):
            _box(stage, root + f"/Panel/lock_indicator_{k}", (w - 0.06, yy, 1.32), (0.05, 0.012, 0.08), mats["lock"], collide=False)
    hinge = UsdPhysics.RevoluteJoint.Define(stage, root + "/Hinge")
    hinge.CreateBody0Rel().SetTargets([frame.GetPath()]); hinge.CreateBody1Rel().SetTargets([panel.GetPath()])
    hinge.CreateAxisAttr("Z")
    hinge.CreateLocalPos0Attr(Gf.Vec3f(0, 0, h / 2)); hinge.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
    hinge.CreateLocalPos1Attr(Gf.Vec3f(0, 0, h / 2)); hinge.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    lo, hi = g["limits_deg"]
    hinge.CreateLowerLimitAttr(float(lo)); hinge.CreateUpperLimitAttr(float(hi))
    if not d["locked"]:   # door closer: weak spring to the closed position plus damping
        drv = UsdPhysics.DriveAPI.Apply(hinge.GetPrim(), "angular")
        drv.CreateTypeAttr("force"); drv.CreateTargetPositionAttr(0.0)
        drv.CreateStiffnessAttr(float(dp["closer_stiffness"])); drv.CreateDampingAttr(float(dp["closer_damping"]))
    return root


# ---------------------------------------------------------------- props
def _asset_file(lay, asset_id):
    lock = json.loads((cl.ENV_DIR / "assets.lock.json").read_text(encoding="utf-8"))
    if asset_id not in lock:
        raise FileNotFoundError(f"asset {asset_id} not fetched; run tools/envs/fetch_assets.py")
    f = cl.ENV_DIR / "assets" / "simready" / asset_id / lock[asset_id]["root_usd"]
    if not f.exists():
        raise FileNotFoundError(f"{f} missing; run tools/envs/fetch_assets.py")
    return f


def _select_physics_variant(prim):
    vs = prim.GetVariantSets()
    names = vs.GetNames()
    if "PhysX" in names:
        vs.GetVariantSet("PhysX").SetVariantSelection("Enabled")
    if "physics" in names:
        vs.GetVariantSet("physics").SetVariantSelection("physics")


def _asset_bounds(path):
    st = Usd.Stage.Open(str(path))
    dp = st.GetDefaultPrim()
    _select_physics_variant(dp)
    rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(dp).ComputeAlignedRange()
    return np.array(rng.GetMin()), np.array(rng.GetMax()), UsdGeom.GetStageMetersPerUnit(st)


def _apply_physics_mode(stage, root_prim, mode, mass=None):
    """static: every rigid body disabled (static colliders), joints and articulations off.
    dynamic: keep the asset's own rigid body; optionally override its mass."""
    bodies = []
    for p in Usd.PrimRange(root_prim):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(p)
            if mode == "static":
                UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
        if p.IsA(UsdPhysics.Joint) and mode == "static":
            UsdPhysics.Joint(p).CreateJointEnabledAttr(False)
        if p.HasAPI(UsdPhysics.ArticulationRootAPI) and mode == "static":
            p.CreateAttribute("physxArticulation:articulationEnabled", Sdf.ValueTypeNames.Bool).Set(False)
    if mode == "dynamic":
        if not bodies:
            UsdPhysics.RigidBodyAPI.Apply(root_prim)
            bodies = [root_prim]
        if mass is not None and len(bodies) == 1:
            UsdPhysics.MassAPI.Apply(bodies[0]).CreateMassAttr(float(mass))
    return len(bodies)


def place_prop(stage, lay, p, usd_dir, proxy, mats):
    a = lay["assets"][p["asset"]]
    path = f"/World/Props/{p['id']}"
    holder = UsdGeom.Xform.Define(stage, path)
    _xf(holder, p["pos"], p["asset_yaw"])
    _tag(holder.GetPrim(), p["id"], p.get("semantic"), asset=p["asset"], physics=p.get("physics", "static"))
    dims = a["dims"]
    if proxy:
        b = _box(stage, path + "/proxy", (0, 0, dims[2] / 2), dims, mats["proxy"])
        if p.get("physics") == "dynamic":
            UsdPhysics.RigidBodyAPI.Apply(holder.GetPrim())
            UsdPhysics.MassAPI.Apply(holder.GetPrim()).CreateMassAttr(float(p.get("mass", 1.0)))
        return path
    f = _asset_file(lay, p["asset"])
    lo, hi, mpu = _asset_bounds(f)
    s = mpu / 1.0
    inner = stage.DefinePrim(path + "/asset", "Xform")
    inner.GetReferences().AddReference(os.path.relpath(f, usd_dir).replace("\\", "/"))
    _select_physics_variant(inner)
    off = (-(lo[0] + hi[0]) / 2 * s, -(lo[1] + hi[1]) / 2 * s, -lo[2] * s)
    _xf(inner, off, 0.0, (s, s, s) if abs(s - 1.0) > 1e-9 else None)
    _apply_physics_mode(stage, inner, p.get("physics", "static"), p.get("mass"))
    return path


# ---------------------------------------------------------------- xArm station
def build_station_layer(lay, usd_dir):
    """Write xarm_station.usda from the repo's scene.py (Isaac pxr with PhysxSchema required)."""
    sys.path.insert(0, str(cl.ROOT))
    import scene   # noqa: E402  (repo root work cell)
    out = usd_dir / "xarm_station.usda"
    st = Usd.Stage.CreateNew(str(out)) if not out.exists() else Usd.Stage.Open(str(out))
    if out.exists():
        st.GetRootLayer().Clear()
    scene.build(st)
    for p in ("/World/Floor", "/World/physicsScene", "/World/Dome", "/World/Key"):
        st.RemovePrim(p)
    scene.add_wrist_hardware(st)
    setup = scene.SETUP
    home = [float(v) for v in setup.get("home_joints_deg", [0] * 7)]
    rel_arm = os.path.relpath(scene.ARM_USD, usd_dir).replace("\\", "/")
    for side in setup["arms"]:
        prim = st.GetPrimAtPath(f"/World/{side}")
        prim.GetReferences().ClearReferences()
        prim.GetReferences().AddReference(rel_arm)
        for jp in Usd.PrimRange(prim):     # hold the arm at its home pose
            n = jp.GetName()
            if jp.IsA(UsdPhysics.RevoluteJoint) and n.startswith("joint") and n[5:].isdigit() and 1 <= int(n[5:]) <= 7:
                q = home[int(n[5:]) - 1]
                UsdPhysics.DriveAPI.Apply(jp, "angular").CreateTargetPositionAttr(q)
                jp.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(q)
    for name, (parent, pos, quat) in scene.camera_poses().items():
        cam = UsdGeom.Camera.Define(st, f"{parent}/{name}_d435i")
        cam.CreateFocalLengthAttr(15.26); cam.CreateHorizontalApertureAttr(20.955); cam.CreateVerticalApertureAttr(11.86)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 20.0))
        xf = UsdGeom.Xformable(cam); xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*map(float, quat)))
    st.GetRootLayer().customLayerData = {"crossbot:source": "scene.py + setup.json (calibration: %s)" % setup.get("calibration_id")}
    st.GetRootLayer().Save()
    return out


def place_station(stage, lay, usd_dir, proxy, mats):
    p, yaw = cl.station_pose(lay)
    setup = cl.station_setup(lay)
    root = UsdGeom.Xform.Define(stage, "/World/XArmStation")
    _xf(root, (p[0], p[1], 0.0), yaw)
    _tag(root.GetPrim(), "xarm_station", "xarm_station")
    if proxy:
        t = setup["table"]
        _box(stage, "/World/XArmStation/table_proxy", (0, 0, t["top_height"] / 2), (t["size"][0], t["size"][1], t["top_height"]), mats["proxy"])
        for side, a in setup["arms"].items():
            _cyl(stage, f"/World/XArmStation/{side}_base_proxy", (a["base_xy"][0], a["base_xy"][1], t["top_height"] + 0.15), 0.06, 0.3, "Z", mats["proxy"])
        return
    layer = build_station_layer(lay, usd_dir)
    inner = stage.DefinePrim("/World/XArmStation/cell", "Xform")
    inner.GetReferences().AddReference("./" + layer.name)


# ---------------------------------------------------------------- people and robots
def _isaac_url(lay, rel):
    root = os.environ.get("CROSSBOT_ISAAC_ASSETS_ROOT", lay["isaac_assets_root"])
    return root.rstrip("/") + "/" + rel


def _bake_skel_pose(stage, prim_path, anim_url, frac):
    """Author a static SkelAnimation sampled from anim_url at fraction `frac` of its time range and bind it."""
    from pxr import UsdSkel
    src = Usd.Stage.Open(anim_url)
    anim_prim = next(p for p in src.Traverse() if p.IsA(UsdSkel.Animation))
    anim = UsdSkel.Animation(anim_prim)
    t0, t1 = src.GetStartTimeCode(), src.GetEndTimeCode()
    samples = anim.GetRotationsAttr().GetTimeSamples()
    if samples:
        t0, t1 = samples[0], samples[-1]
    t = Usd.TimeCode(t0 + frac * (t1 - t0))
    dst = UsdSkel.Animation.Define(stage, prim_path + "/pose")
    dst.CreateJointsAttr(anim.GetJointsAttr().Get())
    dst.CreateTranslationsAttr(anim.GetTranslationsAttr().Get(t))
    dst.CreateRotationsAttr(anim.GetRotationsAttr().Get(t))
    dst.CreateScalesAttr(anim.GetScalesAttr().Get(t))
    char = stage.GetPrimAtPath(prim_path + "/character")
    skels = [p for p in Usd.PrimRange(char, Usd.TraverseInstanceProxies()) if p.IsA(UsdSkel.Skeleton)]
    if not skels:
        raise RuntimeError(f"{prim_path}: no Skeleton in character")
    for sk in skels:
        sk_over = stage.OverridePrim(sk.GetPath())
        UsdSkel.BindingAPI.Apply(sk_over).CreateAnimationSourceRel().SetTargets([dst.GetPath()])
    return float(t.GetValue())


def place_people(stage, lay):
    props = {p["id"]: p for p in cl.all_props(lay)}
    out = []
    for pp in lay.get("people", []):
        a = lay["assets"][pp["asset"]]
        if pp.get("seat"):
            s = props[pp["seat"]]
            yaw = float(s.get("facing", 0.0))
            back = float(pp.get("sit_back", 0.10))          # hip sits slightly behind the chair centre
            pos = np.array(s["pos"][:2]) - back * np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
            pos = [float(pos[0]), float(pos[1]), float(pp.get("sit_z", 0.0))]
        else:
            yaw = float(pp.get("facing", 0.0)); pos = [float(pp["pos"][0]), float(pp["pos"][1]), 0.0]
        path = f"/World/People/{pp['id']}"
        holder = UsdGeom.Xform.Define(stage, path)
        _xf(holder, pos, yaw + float(pp.get("asset_yaw_offset", 90.0)))   # Isaac characters face their local +y
        _tag(holder.GetPrim(), pp["id"], "person", pose=pp["pose"], seat=pp.get("seat") or "")
        ch = stage.DefinePrim(path + "/character", "Xform")
        ch.GetReferences().AddReference(_isaac_url(lay, a["path"]))
        anim = lay["assets"]["anim_sit" if pp["pose"] == "sit" else "anim_idle"]["path"]
        t = _bake_skel_pose(stage, path, _isaac_url(lay, anim), float(pp.get("anim_frac", 1.0 if pp["pose"] == "sit" else 0.0)))
        # kinematic capsule so physics queries and PhysX lidars see the person; invisible to cameras
        cap = UsdGeom.Capsule.Define(stage, path + "/collider")
        hgt = 1.15 if pp["pose"] == "sit" else 1.70
        cap.CreateRadiusAttr(0.2); cap.CreateHeightAttr(hgt - 0.4); cap.CreateAxisAttr("Z")
        _xf(cap, (0, 0, hgt / 2))
        UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
        UsdGeom.Imageable(cap).CreateVisibilityAttr("invisible")
        out.append((pp["id"], t))
    return out


def _robot_defaults(name):
    """Default standing joint targets (rad) and PD gains per joint-name pattern."""
    if name == "go2":   # Isaac Lab UNITREE_GO2_CFG init_state and actuator gains
        pos = {"FL_hip_joint": 0.1, "RL_hip_joint": 0.1, "FR_hip_joint": -0.1, "RR_hip_joint": -0.1,
               "FL_thigh_joint": 0.8, "FR_thigh_joint": 0.8, "RL_thigh_joint": 1.0, "RR_thigh_joint": 1.0,
               "FL_calf_joint": -1.5, "FR_calf_joint": -1.5, "RL_calf_joint": -1.5, "RR_calf_joint": -1.5}
        return pos, {k: 25.0 for k in pos}, {k: 0.5 for k in pos}
    desc = json.loads((cl.ROOT / "configs/policies/agile_g1_velocity_height.json").read_text(encoding="utf-8"))
    names = desc["joint_names"]
    pos = dict(zip(names, desc["default_joint_pos"]))
    kp = dict(zip(names, desc["default_joint_stiffness"])) if isinstance(desc.get("default_joint_stiffness"), list) else {}
    kd = dict(zip(names, desc["default_joint_damping"])) if isinstance(desc.get("default_joint_damping"), list) else {}
    return pos, kp, kd


def place_robots(stage, lay):
    docks = {d["id"]: d for d in lay["docks"]}
    out = {}
    for name, r in lay["robots"].items():
        a = lay["assets"][r["asset"]]
        d = docks[r["dock"]]
        src = _isaac_url(lay, a["path"]) if a["source"] == "isaac" else os.environ.get(a.get("env", ""), a["path"])
        path = f"/World/Robots/{name}"
        holder = UsdGeom.Xform.Define(stage, path)
        _xf(holder, (d["pos"][0], d["pos"][1], 0.0), d["facing"])
        _tag(holder.GetPrim(), name, "robot", dock=d["id"])
        rp = stage.DefinePrim(path + "/robot", "Xform")
        rp.GetReferences().AddReference(src)
        pos, kp, kd = _robot_defaults(name)
        n_set = 0
        for jp in Usd.PrimRange(rp):
            if not jp.IsA(UsdPhysics.RevoluteJoint) or jp.GetName() not in pos:
                continue
            deg = math.degrees(pos[jp.GetName()])
            drv = UsdPhysics.DriveAPI.Apply(jp, "angular")
            drv.CreateTargetPositionAttr(deg)
            if jp.GetName() in kp:   # Nm/rad -> Nm/deg
                drv.CreateStiffnessAttr(float(kp[jp.GetName()]) * math.pi / 180)
                drv.CreateDampingAttr(float(kd.get(jp.GetName(), 1.0)) * math.pi / 180)
            jp.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(deg)
            n_set += 1
        # lift so the lowest geometry touches the floor at the default pose (approximation: rest-pose bounds)
        rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(rp).ComputeAlignedRange()
        dz = 0.0 if rng.IsEmpty() else -rng.GetMin()[2] + float(r.get("spawn_clearance", 0.02))
        _xf(rp, (0, 0, dz))
        out[name] = {"src": src, "joints_set": n_set, "lift_m": round(dz, 3)}
    return out


def build_docks(stage, lay):
    for d in lay["docks"]:
        b = _box(stage, f"/World/Docks/{d['id']}", (d["pos"][0], d["pos"][1], 0.0015), (d["size"][0], d["size"][1], 0.003),
                 None, collide=False, yaw=d["facing"], color=d["color"])
        _tag(b.GetPrim(), d["id"], "dock", robot=d["robot"])


# ---------------------------------------------------------------- top level
def build(out_dir=None, proxy=False, people=True, robots=True, layout=None):
    lay = cl.load(layout or cl.LAYOUT)
    usd_dir = Path(out_dir or cl.ENV_DIR / "usd")
    usd_dir.mkdir(parents=True, exist_ok=True)
    out = usd_dir / ("coffee_lab_proxy.usda" if proxy else "coffee_lab.usda")
    if out.exists():
        out.unlink()
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0); UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World"); stage.SetDefaultPrim(world.GetPrim())
    ps = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
    ps.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); ps.CreateGravityMagnitudeAttr(9.81)
    for k, v in (("physxScene:timeStepsPerSecond", PHYSICS_HZ), ):
        ps.GetPrim().CreateAttribute(k, Sdf.ValueTypeNames.UInt).Set(v)
    ps.GetPrim().CreateAttribute("physxScene:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    ps.GetPrim().CreateAttribute("physxScene:solverType", Sdf.ValueTypeNames.Token).Set("TGS")
    rm = lay["room"]["materials"]
    mats = {
        "floor": _material(stage, "Floor", rm["floor"]["color"], rm["floor"]["roughness"]),
        "wall": _material(stage, "Wall", rm["wall"]["color"], rm["wall"]["roughness"]),
        "ceiling": _material(stage, "Ceiling", rm["ceiling"]["color"], rm["ceiling"]["roughness"]),
        "door": _material(stage, "DoorWood", (0.55, 0.39, 0.25), 0.5),
        "frame": _material(stage, "DoorFrame", (0.30, 0.31, 0.33), 0.4, 0.6),
        "metal": _material(stage, "BrushedSteel", (0.78, 0.78, 0.80), 0.3, 1.0),
        "lock": _material(stage, "LockRed", (0.75, 0.08, 0.06), 0.4, 0.0, (0.35, 0.02, 0.0)),
        "fixture": _material(stage, "LightPanel", (0.95, 0.95, 0.95), 0.3, 0.0, (1.0, 0.98, 0.94)),
        "proxy": _material(stage, "Proxy", (0.62, 0.62, 0.66), 0.7),
    }
    build_shell(stage, lay, mats)
    for d in lay["doors"]:
        build_door(stage, lay, d, mats)
    place_station(stage, lay, usd_dir, proxy, mats)
    for p in cl.all_props(lay):
        place_prop(stage, lay, p, usd_dir, proxy, mats)
    build_docks(stage, lay)
    report = {"usd": str(out), "proxy": proxy, "props": len(cl.all_props(lay)), "doors": len(lay["doors"])}
    if not proxy and people:
        report["people"] = place_people(stage, lay)
    if not proxy and robots:
        report["robots"] = place_robots(stage, lay)
    stage.GetRootLayer().customLayerData = {"crossbot:layout": "envs/coffee_lab/layout.yaml", "crossbot:generator": "tools/envs/build_coffee_lab.py",
                                            "crossbot:layout_status": "placeholder arrangement until the real floor plan arrives"}
    stage.GetRootLayer().Save()
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", action="store_true", help="box proxies instead of SimReady assets; no xArm station, people or robots")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-people", action="store_true")
    ap.add_argument("--no-robots", action="store_true")
    a = ap.parse_args()
    print(json.dumps(build(a.out, a.proxy, not a.no_people, not a.no_robots), indent=1))
