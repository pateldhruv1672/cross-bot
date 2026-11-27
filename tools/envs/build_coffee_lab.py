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
    import coffee_doors
    return coffee_doors.build_door(stage, lay, d, mats)


# ---------------------------------------------------------------- props
def _asset_file(lay, asset_id):
    lock = json.loads((cl.ENV_DIR / "assets.lock.json").read_text(encoding="utf-8"))
    if asset_id not in lock:
        raise FileNotFoundError(f"asset {asset_id} not fetched; run tools/envs/fetch_assets.py")
    rel = lock[asset_id].get("derived_usd") if lay["assets"][asset_id].get("derived") else lock[asset_id]["root_usd"]
    f = cl.ENV_DIR / "assets" / "simready" / asset_id / rel      # derived: a validated derivative of the package (e.g. open cup)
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
    """static: every rigid body disabled (static colliders), the asset's joints deactivated, articulations off.
    dynamic: keep the asset's own rigid body; optionally override its mass."""
    bodies, joints = [], []
    for p in Usd.PrimRange(root_prim):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(p)
            if mode == "static":
                UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
        if p.IsA(UsdPhysics.Joint):
            joints.append(p)
        if p.HasAPI(UsdPhysics.ArticulationRootAPI) and mode == "static":
            p.CreateAttribute("physxArticulation:articulationEnabled", Sdf.ValueTypeNames.Bool).Set(False)
    if mode == "static":
        for j in joints:
            j.SetActive(False)
    if mode == "dynamic":
        if not bodies:
            UsdPhysics.RigidBodyAPI.Apply(root_prim)
            bodies = [root_prim]
        if mass is not None and len(bodies) == 1:
            UsdPhysics.MassAPI.Apply(bodies[0]).CreateMassAttr(float(mass))
    return len(bodies)


def _localize_reset_xforms(root_prim):
    """Some SimReady packages (ForgeCAD) author nested rigid bodies with !resetXformStack! and a transform that is a
    world pose in the asset's own frame. Referenced anywhere but the origin, those parts (drawers, doors) would stay
    at the world origin. Re-author them as ordinary local transforms relative to their parent."""
    fixed = 0
    for p in Usd.PrimRange(root_prim):
        if p == root_prim or not p.IsA(UsdGeom.Xformable):
            continue
        xf = UsdGeom.Xformable(p)
        if not xf.GetResetXformStack():
            continue
        M = xf.GetLocalTransformation()
        T = Gf.Matrix4d(1.0)
        q = p.GetParent()
        while q and q != root_prim:
            T = T * UsdGeom.Xformable(q).GetLocalTransformation() if q.IsA(UsdGeom.Xformable) else T
            q = q.GetParent()
        local = M * T.GetInverse()
        xf.ClearXformOpOrder()
        xf.SetResetXformStack(False)
        xf.AddTransformOp(opSuffix="local").Set(local)
        fixed += 1
    return fixed


def _double_sided(root_prim):
    for p in Usd.PrimRange(root_prim):
        if p.IsA(UsdGeom.Mesh):
            UsdGeom.Mesh(p).CreateDoubleSidedAttr(True)


def place_prop(stage, lay, p, usd_dir, proxy, mats):
    a = lay["assets"][p["asset"]]
    path = f"/World/Props/{p['id']}"
    holder = UsdGeom.Xform.Define(stage, path)
    _xf(holder, p["pos"], p["asset_yaw"])
    _tag(holder.GetPrim(), p["id"], p.get("semantic"), asset=p["asset"], physics=p.get("physics", "static"))
    dims = a["dims"]
    if a["source"] == "procedural" and a.get("builder") == "build_coffee_lab.build_flat_tray":
        build_flat_tray(stage, path, a, usd_dir, p.get("mass", a.get("mass")))
        return path
    if a["source"] == "procedural":
        import coffee_station
        inner = path + "/asset"
        coffee_station.build_magnifica(stage, inner, mats)
        f = coffee_station.magnifica_features(p["pos"], float(p.get("facing", 0.0)))
        holder.GetPrim().SetCustomDataByKey("crossbot:spout", Gf.Vec3d(*map(float, f["spout"])))
        holder.GetPrim().SetCustomDataByKey("crossbot:cup_place", Gf.Vec3d(*map(float, f["cup_place"])))
        holder.GetPrim().SetCustomDataByKey("crossbot:model", a.get("desc", ""))
        return path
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
    if a.get("derived", {}).get("fill_variant"):
        inner.GetVariantSets().GetVariantSet("fill").SetVariantSelection(a["derived"]["fill_variant"])
    _localize_reset_xforms(inner)
    off = (-(lo[0] + hi[0]) / 2 * s, -(lo[1] + hi[1]) / 2 * s, -lo[2] * s)
    _xf(inner, off, 0.0, (s, s, s) if abs(s - 1.0) > 1e-9 else None)
    _apply_physics_mode(stage, inner, p.get("physics", "static"), p.get("mass"))
    if a.get("double_sided"):
        _double_sided(inner)
    return path


# ---------------------------------------------------------------- flat serving tray (procedural)
ARUCO_MODULES, ARUCO_BORDER = 6, 1          # 4x4 data + black border = 6 modules; 1 white quiet-zone module (crossbot/perception/fiducials.py)
ARUCO_LIFT_M = 0.0006


def aruco_png(dictionary, tag_id, out_dir, px_per_module=60):
    """Printed sticker texture, same generator as crossbot/perception/fiducials.marker_png."""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    mk = cv2.aruco.generateImageMarker(d, int(tag_id), ARUCO_MODULES * px_per_module)
    b = ARUCO_BORDER * px_per_module
    img = cv2.copyMakeBorder(mk, b, b, b, b, cv2.BORDER_CONSTANT, value=255)
    p = Path(out_dir) / f"aruco_{dictionary.lower()}_id{tag_id}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), img)
    return p


def build_flat_tray(stage, path, a, usd_dir, mass):
    """The G1 tray, built exactly as the G1 tray experiments build it (crossbot/robots/g1/tray_sim.py lines 377-390 at
    88a5338, the runs where the G1 picked the tray up and walked: f10_lab_1125, walk40, the two-table slide batch):
    TraySpec FLAT_TRAY from crossbot/robots/g1/tray.py, one rigid body at the holder (MassAPI = FLAT_TRAY.mass, CCD), five
    unit cubes scaled to bottom / wall_front / wall_back / wall_left / wall_right with box colliders and the light-tan wood
    display colour (0.55, 0.36, 0.20), no render material, and the same physics material (static 0.45, dynamic 0.40,
    restitution 0, friction combine 'average', bound strongerThanDescendants on every part). Tray frame as in tray_sim:
    origin = centre of the floor underside, local +x = depth (0.329 m), local +y = long side (0.448 m); the layout turns it
    with front_yaw. Only addition: the ArUco sticker for the xArm (no physics), parented to the body."""
    from crossbot.robots.g1.tray import FLAT_TRAY as TRAY
    want = (TRAY.depth_x, TRAY.length_y, TRAY.height)
    if any(abs(float(x) - y) > 1e-9 for x, y in zip(a["dims"], want)) or abs(float(a["wall"]) - TRAY.wall) > 1e-9 \
            or abs(float(a["floor"]) - TRAY.bottom) > 1e-9 or abs(float(mass) - TRAY.mass) > 1e-9:
        raise ValueError(f"layout flat_tray {a['dims']}, wall {a['wall']}, floor {a['floor']}, mass {mass} != G1 FLAT_TRAY {TRAY}")
    tp = stage.GetPrimAtPath(path)
    UsdPhysics.RigidBodyAPI.Apply(tp)
    UsdPhysics.MassAPI.Apply(tp).CreateMassAttr(TRAY.mass)
    tp.AddAppliedSchema("PhysxRigidBodyAPI")
    tp.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    # tray_sim material("/World/Materials/wood", 0.45, 0.40): kept under the tray so the prop stays self-contained
    m_wood = UsdShade.Material.Define(stage, path + "/Materials/wood")
    api = UsdPhysics.MaterialAPI.Apply(m_wood.GetPrim())
    api.CreateStaticFrictionAttr(0.45); api.CreateDynamicFrictionAttr(0.40); api.CreateRestitutionAttr(0.0)
    m_wood.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
    m_wood.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("average")
    wood = (0.55, 0.36, 0.20)
    Lx, Ly, H, t, b = TRAY.depth_x, TRAY.length_y, TRAY.height, TRAY.wall, TRAY.bottom
    parts = [("bottom", (Lx, Ly, b), (0, 0, b / 2)),
             ("wall_front", (t, Ly, H), (Lx / 2 - t / 2, 0, H / 2)), ("wall_back", (t, Ly, H), (-Lx / 2 + t / 2, 0, H / 2)),
             ("wall_left", (Lx, t, H), (0, Ly / 2 - t / 2, H / 2)), ("wall_right", (Lx, t, H), (0, -Ly / 2 + t / 2, H / 2))]
    for n, sz, pos in parts:                       # tray_sim box(): unit cube, translate, scale, displayColor, collider
        c = UsdGeom.Cube.Define(stage, f"{path}/{n}")
        c.CreateSizeAttr(1.0)
        c.AddTranslateOp().Set(Gf.Vec3d(*pos))
        c.AddScaleOp().Set(Gf.Vec3f(*sz))
        c.CreateDisplayColorAttr([wood])
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(m_wood, UsdShade.Tokens.strongerThanDescendants, "physics")
    tp.SetCustomDataByKey("crossbot:model", a.get("desc", ""))
    tp.SetCustomDataByKey("crossbot:tray_dims", Gf.Vec3d(Lx, Ly, H))
    tp.SetCustomDataByKey("crossbot:tray_build", "crossbot/robots/g1/tray_sim.py:377-390 @88a5338 (TraySpec FLAT_TRAY)")
    fid = a.get("fiducial")
    if fid:
        tex = aruco_png(fid["dictionary"], fid["id"], Path(usd_dir) / "textures")
        s = float(fid["size"]); e = s * (ARUCO_MODULES + 2 * ARUCO_BORDER) / ARUCO_MODULES / 2
        tp = f"{path}/aruco_tag_{fid['id']}"
        mesh = UsdGeom.Mesh.Define(stage, tp)
        mesh.CreatePointsAttr([Gf.Vec3f(-e, -e, 0), Gf.Vec3f(e, -e, 0), Gf.Vec3f(e, e, 0), Gf.Vec3f(-e, e, 0)])
        mesh.CreateFaceVertexCountsAttr([4]); mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4); mesh.SetNormalsInterpolation("vertex")
        mesh.CreateDoubleSidedAttr(False)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
        _xf(mesh, (float(fid["xy"][0]), float(fid["xy"][1]), b + ARUCO_LIFT_M), float(fid.get("yaw", 0.0)))
        mat = UsdShade.Material.Define(stage, tp + "/mat")
        sh = UsdShade.Shader.Define(stage, tp + "/mat/surface"); sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95); sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        rd = UsdShade.Shader.Define(stage, tp + "/mat/st"); rd.CreateIdAttr("UsdPrimvarReader_float2")
        rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tx = UsdShade.Shader.Define(stage, tp + "/mat/tex"); tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(os.path.relpath(tex, usd_dir).replace("\\", "/"))
        tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        mesh.GetPrim().SetCustomDataByKey("crossbot:fiducial", {"dictionary": fid["dictionary"], "id": int(fid["id"]), "size_m": s,
                                                               "frame": "OpenCV marker frame = quad frame; parent = tray body"})
    return path


# ---------------------------------------------------------------- xArm station
def build_station_layer(lay, usd_dir):
    """Write xarm_station.usda from the repo's scene.py (Isaac pxr with PhysxSchema required)."""
    sys.path.insert(0, str(cl.ROOT))
    # the station cell is built from the layout's station setup (café: envs/coffee_lab/setup_station_lowered.json); scene.py
    # reads CROSSBOT_SETUP, so set it before the import and refuse a different one set by the caller
    want = str((cl.ROOT / lay["xarm_station"]["setup"]).resolve())
    have = os.environ.get("CROSSBOT_SETUP")
    if have and str(Path(have).resolve()) != want:
        raise SystemExit(f"CROSSBOT_SETUP={have} differs from the layout's station setup {want}")
    os.environ["CROSSBOT_SETUP"] = want
    import scene   # noqa: E402  (repo root work cell)
    if abs(float(scene.SETUP["table"]["top_height"]) - float(cl.station_setup(lay)["table"]["top_height"])) > 1e-9:
        raise SystemExit("scene.py was imported with another setup than the layout's station setup")
    out = usd_dir / "xarm_station.usda"
    st = Usd.Stage.CreateNew(str(out)) if not out.exists() else Usd.Stage.Open(str(out))
    if out.exists():
        st.GetRootLayer().Clear()
    scene.build(st)
    for p in ("/World/Floor", "/World/physicsScene", "/World/Dome", "/World/Key"):
        st.RemovePrim(p)
    scene.add_wrist_hardware(st)
    setup = scene.SETUP
    import coffee_station
    smats = {k: _material(st, k, c, r, m) for k, c, r, m in (("stand", (0.05, 0.05, 0.055), 0.45, 0.4),)}
    coffee_station.build_stand(st, "/World/BirdEyeStand", setup, smats)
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


def _handover_marker(stage, lay, setup):
    """Marked cup handover spot on the station table (thin non-colliding disc, station frame)."""
    h = lay["xarm_station"].get("handover_spot")
    if not h:
        return
    m = _material(stage, "HandoverMark", (0.90, 0.45, 0.15), 0.6)
    _cyl(stage, "/World/XArmStation/handover_spot", (h["pos"][0], h["pos"][1], setup["table"]["top_height"] + 0.0006), h["radius"], 0.0012, "Z", m)
    _tag(stage.GetPrimAtPath("/World/XArmStation/handover_spot"), "handover_spot", "handover_spot")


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
        import coffee_station
        coffee_station.build_stand(stage, "/World/XArmStation/BirdEyeStand", setup, mats)
        _handover_marker(stage, lay, setup)
        return
    layer = build_station_layer(lay, usd_dir)
    inner = stage.DefinePrim("/World/XArmStation/cell", "Xform")
    inner.GetReferences().AddReference("./" + layer.name)
    _handover_marker(stage, lay, setup)


# ---------------------------------------------------------------- people and robots
def _isaac_url(lay, rel):
    root = os.environ.get("CROSSBOT_ISAAC_ASSETS_ROOT", lay["isaac_assets_root"])
    return root.rstrip("/") + "/" + rel


def _rot_from_to(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]); axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def _pose_character(stage, path, pose):
    """Pose an Isaac (Reallusion-rigged) character with a static SkelAnimation by aiming limb bones.

    Isaac's People animations use a different skeleton (Root/Pelvis/..., 81 joints) than the character rigs
    (RL_BoneRoot/Hip/..., 101 joints) and are retargeted at runtime by omni.anim; a static scene needs no runtime,
    so the pose is authored directly: thighs forward (sit) and arms down, minimal rotations from the rest pose."""
    from pxr import UsdSkel
    char = stage.GetPrimAtPath(path + "/character")
    skp = next((p for p in Usd.PrimRange(char) if p.IsA(UsdSkel.Skeleton)), None)
    if skp is None:
        raise RuntimeError(f"{path}: no Skeleton in character")
    sk = UsdSkel.Skeleton(skp)
    jt = sk.GetJointsAttr().Get()
    topo = UsdSkel.Topology(jt)
    names = [str(j).split("/")[-1] for j in jt]
    idx = {n: i for i, n in enumerate(names)}
    L = [np.array(m, float).T for m in sk.GetRestTransformsAttr().Get()]   # column-vector local transforms

    def worlds():
        W = [None] * len(L)
        for i in range(len(L)):
            par = topo.GetParent(i)
            W[i] = L[i] if par < 0 else W[par] @ L[i]
        return W

    W0 = worlds()
    P = lambda W, n: W[idx[n]][:3, 3]
    up = np.array([0.0, 0.0, 1.0]) if P(W0, "Head")[2] > P(W0, "Hip")[2] else np.array([0.0, 1.0, 0.0])
    left = P(W0, "L_Thigh") - P(W0, "R_Thigh"); left -= up * np.dot(left, up); left /= np.linalg.norm(left)
    fwd = np.cross(left, up)

    def aim(bone, child, d):
        W = worlds()
        i, c = idx[bone], idx[child]
        v = W[c][:3, 3] - W[i][:3, 3]
        Rw = _rot_from_to(v, np.asarray(d, float)) @ W[i][:3, :3]
        par = topo.GetParent(i)
        L[i][:3, :3] = W[par][:3, :3].T @ Rw if par >= 0 else Rw

    n = lambda v: np.asarray(v, float) / np.linalg.norm(v)
    for s, side in (("L", 1.0), ("R", -1.0)):
        out = left * side
        if pose == "sit":
            aim(f"{s}_Thigh", f"{s}_Calf", n(fwd * math.cos(math.radians(8)) - up * math.sin(math.radians(8)) + out * 0.08))
            aim(f"{s}_Calf", f"{s}_Foot", n(-up + fwd * 0.08))
            aim(f"{s}_Upperarm", f"{s}_Forearm", n(-up * 0.85 + fwd * 0.42 + out * 0.10))
            aim(f"{s}_Forearm", f"{s}_Hand", n(fwd * 0.85 + up * 0.02 - out * 0.35))
        else:
            aim(f"{s}_Upperarm", f"{s}_Forearm", n(-up + out * 0.16 + fwd * 0.04))
            aim(f"{s}_Forearm", f"{s}_Hand", n(-up * 0.92 + fwd * 0.30 - out * 0.05))
    W = worlds()
    ankle0 = (P(W0, "L_Foot") + P(W0, "R_Foot")) / 2
    ankle = (P(W, "L_Foot") + P(W, "R_Foot")) / 2
    root = idx["Hip"]
    L[root][:3, 3] += up * float(np.dot(ankle0 - ankle, up))       # keep the feet on the floor
    hip = worlds()[root][:3, 3]
    anim = UsdSkel.Animation.Define(stage, path + "/pose")
    anim.CreateJointsAttr(jt)
    mats = [Gf.Matrix4d(*[float(x) for x in m.T.flatten()]) for m in L]
    anim.CreateTranslationsAttr([Gf.Vec3f(*m.ExtractTranslation()) for m in mats])
    anim.CreateRotationsAttr([Gf.Quatf(m.ExtractRotationQuat()) for m in mats])
    anim.CreateScalesAttr([Gf.Vec3h(1, 1, 1)] * len(mats))
    UsdSkel.BindingAPI.Apply(skp).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
    return {"hip_height": round(float(np.dot(hip, up)), 3), "fwd": [round(float(v), 3) for v in fwd]}


def place_people(stage, lay):
    props = {p["id"]: p for p in cl.all_props(lay)}
    out = {}
    for pp in lay.get("people", []):
        a = lay["assets"][pp["asset"]]
        if pp.get("seat"):
            s = props[pp["seat"]]
            yaw = float(s.get("facing", 0.0))
            back = float(pp.get("sit_back", 0.06))          # hip sits slightly behind the chair centre
            pos = np.array(s["pos"][:2]) - back * np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
            pos = [float(pos[0]), float(pos[1]), 0.0]
        else:
            yaw = float(pp.get("facing", 0.0)); pos = [float(pp["pos"][0]), float(pp["pos"][1]), 0.0]
        path = f"/World/People/{pp['id']}"
        holder = UsdGeom.Xform.Define(stage, path)
        _xf(holder, pos, yaw + float(a.get("front_yaw_offset", 90.0)))   # Isaac characters face their local -y
        _tag(holder.GetPrim(), pp["id"], "person", pose=pp["pose"], seat=pp.get("seat") or "")
        ch = stage.DefinePrim(path + "/character", "Xform")
        ch.GetReferences().AddReference(_isaac_url(lay, a["path"]))
        try:
            out[pp["id"]] = _pose_character(stage, path, pp["pose"])
        except Exception as e:   # keep the person (rest pose) and report
            out[pp["id"]] = {"pose_error": repr(e)}
        cap = UsdGeom.Capsule.Define(stage, path + "/collider")   # PhysX-visible body, invisible to cameras
        hgt = 1.25 if pp["pose"] == "sit" else 1.70
        cap.CreateRadiusAttr(0.2); cap.CreateHeightAttr(hgt - 0.4); cap.CreateAxisAttr("Z")
        _xf(cap, (0, 0, hgt / 2))
        UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
        UsdGeom.Imageable(cap).CreateVisibilityAttr("invisible")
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


def _local_robot_src(a, usd_dir):
    """Machine-independent first: a pack copy (a['pack_path'], relative to envs/coffee_lab, gitignored like every staged asset)
    is referenced RELATIVE to the output stage, so the built USD works on any machine with the same pack folder. Otherwise the
    env override / layout path, which is absolute and machine-specific (reported, so a stage built on one machine is not
    silently launched on another without its robot)."""
    pp = a.get("pack_path")
    if pp and (cl.ENV_DIR / pp).exists() and usd_dir is not None:
        return os.path.relpath(cl.ENV_DIR / pp, usd_dir).replace("\\", "/"), False
    src = os.environ.get(a.get("env", ""), a["path"])
    if pp:
        print(f"WARNING robot asset: pack copy {cl.ENV_DIR / pp} missing; referencing machine-specific {src}", flush=True)
    return src, True


def place_robots(stage, lay, usd_dir=None):
    """Robots at their docks. spawn_z puts the root link (G1 pelvis / Go2 base) at that height with the default
    joint targets; pinned: true keeps the URDF world fixed joint (a docking gantry) until a controller frees it by
    setting physics:jointEnabled = false on that joint (see docs/COFFEE_LAB.md)."""
    docks = {d["id"]: d for d in lay["docks"]}
    out = {}
    for name, r in lay["robots"].items():
        a = lay["assets"][r["asset"]]
        d = docks[r["dock"]]
        src, machine_specific = (_isaac_url(lay, a["path"]), False) if a["source"] == "isaac" else _local_robot_src(a, usd_dir)
        path = f"/World/Robots/{name}"
        holder = UsdGeom.Xform.Define(stage, path)
        _xf(holder, (d["pos"][0], d["pos"][1], 0.0), d["facing"])
        _tag(holder.GetPrim(), name, "robot", dock=d["id"], pinned=bool(r.get("pinned", False)))
        rp = stage.DefinePrim(path + "/robot", "Xform")
        rp.GetReferences().AddReference(src)
        root_link = next((p for p in Usd.PrimRange(rp) if p.GetName() in ("pelvis", "base") and p.HasAPI(UsdPhysics.RigidBodyAPI)), None)
        for p in Usd.PrimRange(rp):   # Isaac Lab robot configs run G1 and Go2 without self-collision
            if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                p.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(bool(r.get("self_collisions", False)))
        pins = []
        for jp in Usd.PrimRange(rp):   # URDF imports may pin the base to the world
            if jp.IsA(UsdPhysics.FixedJoint):
                j = UsdPhysics.Joint(jp)
                b0 = j.GetBody0Rel().GetTargets(); b1 = j.GetBody1Rel().GetTargets()
                b0_rigid = bool(b0) and stage.GetPrimAtPath(b0[0]).HasAPI(UsdPhysics.RigidBodyAPI)
                if b1 and b1[0].name in ("pelvis", "base") and not b0_rigid:
                    pins.append(jp)
        for jp in pins:
            UsdPhysics.Joint(jp).CreateJointEnabledAttr(bool(r.get("pinned", False)))
        pos, kp, kd = _robot_defaults(name)
        n_set = n_hand = 0
        for jp in Usd.PrimRange(rp):
            if not jp.IsA(UsdPhysics.RevoluteJoint):
                continue
            jn = jp.GetName()
            if jn in pos:
                deg = math.degrees(pos[jn])
                drv = UsdPhysics.DriveAPI.Apply(jp, "angular")
                drv.CreateTargetPositionAttr(deg)
                if jn in kp:   # Nm/rad -> Nm/deg
                    drv.CreateStiffnessAttr(float(kp[jn]) * math.pi / 180)
                    drv.CreateDampingAttr(float(kd.get(jn, 1.0)) * math.pi / 180)
                jp.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(deg)
                n_set += 1
            elif jn.endswith(("_metacarpal_joint", "_proximal_joint")) and any(f in jn for f in ("thumb", "index", "middle", "ring", "pinky")):
                drv = UsdPhysics.DriveAPI.Apply(jp, "angular")   # the raw Revo2 asset ships limp finger drives (Simwright)
                if (drv.GetStiffnessAttr().Get() or 0.0) < 1.0 * math.pi / 180:
                    drv.CreateStiffnessAttr(5.0 * math.pi / 180); drv.CreateDampingAttr(0.5 * math.pi / 180)
                n_hand += 1
        dz = 0.0
        if root_link is not None and r.get("spawn_z") is not None:
            z_rest = UsdGeom.XformCache().GetLocalToWorldTransform(root_link).ExtractTranslation()[2]
            dz = float(r["spawn_z"]) - float(z_rest)
        _xf(rp, (0, 0, dz))
        out[name] = {"src": src, "machine_specific_src": machine_specific, "joints_set": n_set, "finger_drives": n_hand, "root_link": str(root_link.GetPath()) if root_link else None,
                     "spawn_z": r.get("spawn_z"), "pinned": bool(r.get("pinned", False)), "pin_joints": [str(p.GetPath()) for p in pins]}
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
    # CPU dynamics with the CPU multi-box-pruning broadphase. Measured on the RTX 5080 laptop (Isaac Sim 6.0.1):
    # with the default GPU broadphase the G1+Revo2 scene stepped at 10-56 physics steps/s; with MBP at ~500.
    ps.GetPrim().CreateAttribute("physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool).Set(False)
    ps.GetPrim().CreateAttribute("physxScene:broadphaseType", Sdf.ValueTypeNames.Token).Set("MBP")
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
        "maple": _material(stage, "Maple", (0.80, 0.62, 0.40), 0.45),
        "glass": _material(stage, "VisionGlass", (0.05, 0.06, 0.07), 0.05, 0.3),
        "steel": _material(stage, "KickPlate", (0.72, 0.72, 0.74), 0.35, 1.0),
        "brushed": _material(stage, "BrushedSteelLever", (0.80, 0.80, 0.82), 0.28, 1.0),
        "closer": _material(stage, "CloserSilver", (0.62, 0.63, 0.65), 0.4, 0.7),
        "closer_black": _material(stage, "ReaderBlack", (0.04, 0.04, 0.045), 0.35),
        "frame_white": _material(stage, "FrameWhite", (0.92, 0.92, 0.90), 0.5),
        "sign": _material(stage, "RoomSign", (0.15, 0.17, 0.20), 0.5),
        "led_red": _material(stage, "LedRed", (0.9, 0.05, 0.03), 0.3, 0.0, (4.0, 0.1, 0.05)),
        "led_green": _material(stage, "LedGreen", (0.05, 0.9, 0.1), 0.3, 0.0, (0.1, 4.0, 0.2)),
        "card": _material(stage, "BadgeCard", (0.93, 0.93, 0.95), 0.4),
        "silver": _material(stage, "ApplianceSilver", (0.74, 0.75, 0.77), 0.32, 0.85),
        "black": _material(stage, "GlossBlack", (0.03, 0.03, 0.035), 0.25),
        "darkgrey": _material(stage, "GridGrey", (0.16, 0.16, 0.17), 0.5, 0.5),
        "stand": _material(stage, "StandBlack", (0.05, 0.05, 0.055), 0.45, 0.4),
    }
    build_shell(stage, lay, mats)
    for d in lay["doors"]:
        build_door(stage, lay, d, mats)
        if d.get("style") == "maple_vision":   # corridor ceiling light in front of the entrance
            g = cl.door_geometry(lay, d)
            cp = g["centre"] - g["normal_in"] * 1.4
            lt = UsdLux.RectLight.Define(stage, f"/World/Room/Lights/corridor_{d['id']}")
            lt.CreateWidthAttr(1.2); lt.CreateHeightAttr(0.3); lt.CreateIntensityAttr(9000.0)
            lt.CreateEnableColorTemperatureAttr(True); lt.CreateColorTemperatureAttr(4000.0)
            _xf(lt, (float(cp[0]), float(cp[1]), 2.68))
    place_station(stage, lay, usd_dir, proxy, mats)
    for p in cl.all_props(lay):
        place_prop(stage, lay, p, usd_dir, proxy, mats)
    build_docks(stage, lay)
    import coffee_doors
    for card in lay.get("badge_cards", []):
        coffee_doors.build_badge_card(stage, lay, card, mats)
    report = {"usd": str(out), "proxy": proxy, "props": len(cl.all_props(lay)), "doors": len(lay["doors"])}
    if not proxy and people:
        report["people"] = place_people(stage, lay)
    if not proxy and robots:
        report["robots"] = place_robots(stage, lay, usd_dir)
    foreign = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene) and p.GetPath() != ps.GetPath()]
    for p in foreign:   # referenced robots/assets may carry their own PhysicsScene; one scene steps everything
        p.SetActive(False)
    report["deactivated_physics_scenes"] = [str(p.GetPath()) for p in foreign]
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
