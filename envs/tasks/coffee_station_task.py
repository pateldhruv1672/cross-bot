"""Isaac Sim task layer for the bimanual xArm-7 coffee-station data generation.

Builds on the shared pieces and does not modify them:
  * scene.py (work cell, arms, wrist stands) and setup.json      -- xArm twin core
  * tools/envs/coffee_station.py (articulated Magnifica, TARION stand) -- coffee_env workstream
and adds what episodes need: procedural task objects (cups, mugs, jars, cartons, boxes), tray / mat / counter-spot
fixtures, physics materials (finger pads, objects), per-episode appearance randomization (lights, table colour, camera
jitter) and ground-truth readers (object poses, button travel, finger contacts).

Station frame = scene.py frame (origin on the floor under the table centre, +y to the arm bases, z up). Everything lives
under /World; per-episode objects under /World/Task so a reset deletes one subtree.
"""
from __future__ import annotations
import math, sys
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, PhysxSchema

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tools" / "envs"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import scene                                   # noqa: E402  (xArm twin core)
import coffee_station as cs                    # noqa: E402  (coffee_env workstream)
import build_coffee_lab as bcl                 # noqa: E402

MACHINE_PATH = "/World/Magnifica"
TASK_PATH = "/World/Task"
TABLE_COLORS = {"maple": (0.62, 0.45, 0.27), "oak": (0.55, 0.40, 0.24), "walnut": (0.30, 0.19, 0.11),
                "white_laminate": (0.85, 0.85, 0.83), "grey_laminate": (0.45, 0.46, 0.47)}


def _quat_yaw(deg):
    h = math.radians(deg) / 2
    return Gf.Quatd(math.cos(h), 0, 0, math.sin(h))


def _set_pose(prim, pos, yaw_deg=0.0):
    xf = UsdGeom.Xformable(prim); xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, pos)))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(_quat_yaw(yaw_deg))


def physics_material(stage, path, static, dynamic, restitution=0.0, combine="max"):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static); api.CreateDynamicFrictionAttr(dynamic); api.CreateRestitutionAttr(restitution)
    px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
    px.CreateFrictionCombineModeAttr(combine); px.CreateRestitutionCombineModeAttr("min")
    return mat


def bind_physics_material(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def _visual_material(stage, path, rgb, rough=0.5, metal=0.0):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader"); sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, rgb)))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metal))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _frustum_mesh(stage, path, r_bot, r_top, h, n=32, open_top=True, wall=0.003):
    """Tapered cup: outer wall + inner wall + rim + bottom (visual). Points in the object frame, base at z=0."""
    pts, faces, counts = [], [], []
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    def ring(r, z): return [(r * math.cos(a), r * math.sin(a), z) for a in ang]
    rings = [ring(r_bot, 0.0), ring(r_top, h)]
    if open_top:
        rings += [ring(r_top - wall, h), ring(r_bot - wall, wall)]
    for rg in rings: pts += rg
    nr = len(rings)
    for k in range(nr - 1):
        for i in range(n):
            j = (i + 1) % n
            faces += [k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i]; counts.append(4)
    c0 = len(pts); pts.append((0, 0, 0.0)); faces_b = []
    for i in range(n):
        j = (i + 1) % n; faces += [c0, (i + 0) % n, j][::-1]; counts.append(3)
    last = (nr - 1) * n; c1 = len(pts); pts.append((0, 0, wall if open_top else h))
    for i in range(n):
        j = (i + 1) % n; faces += [c1, last + i, last + j] if open_top else [c1, n + i, n + j]; counts.append(3)
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr([Gf.Vec3f(*p) for p in pts]); m.CreateFaceVertexIndicesAttr(faces); m.CreateFaceVertexCountsAttr(counts)
    m.CreateDoubleSidedAttr(True)
    return m


def _collider(prim, approx="convexHull"):
    UsdPhysics.CollisionAPI.Apply(prim)
    if prim.IsA(UsdGeom.Mesh):
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approx)


class CoffeeStationTask:
    """Owns the station stage. Call build() once, then reset(scene_dict) before each episode (timeline stopped)."""

    def __init__(self, stage, root: str = "/World", offset=(0.0, 0.0, 0.0), shared: bool = True):
        """root: prim under which this station is built ('/World' = the single-station layout). offset: world translation
        of `root` (multi-table data generation puts each table under /World/envs/env_<i> at a world offset; everything
        inside stays in the station frame, and the ground-truth readers below return station-frame poses). shared: this
        instance also owns the stage-wide physics scene, lights and floor (exactly one instance per stage)."""
        self.stage = stage
        self.arms: Dict[str, str] = {}
        self.geo = None
        self.root = root; self.offset = np.asarray(offset, float).reshape(3); self.shared = bool(shared)
        self.machine_path = root + "/Magnifica"; self.task_path = root + "/Task"

    # ------------------------------------------------------------------ static scene
    def build(self, geo: Dict):
        st = self.stage; self.geo = geo
        self.arms = scene.build(st, self.root, self.shared); scene.add_wrist_hardware(st, self.root)
        mats = {k: bcl._material(st, k, c, 0.4) for k, c in (("silver", (0.74, 0.75, 0.77)), ("black", (0.03, 0.03, 0.035)),
                                                             ("darkgrey", (0.16, 0.16, 0.17)), ("stand", (0.05, 0.05, 0.055)))}
        m = geo["machine"]; top = geo["top"]
        holder = UsdGeom.Xform.Define(st, self.machine_path)
        asset_yaw = float(m["facing"]) - (-90.0)          # stand-in front faces local -y (front_yaw -90 in layout.yaml)
        bcl._xf(holder, (m["pos"][0], m["pos"][1], top), asset_yaw)
        cs.build_magnifica(st, self.machine_path + "/asset", mats, articulated=True)
        self.stand = cs.build_stand(st, self.root + "/BirdEyeStand", scene.SETUP, mats)
        # physics materials: grippy finger pads, ordinary objects, table
        self.mat_finger = physics_material(st, self.root + "/PhysicsMaterials/finger", 1.2, 1.0)
        self.mat_object = physics_material(st, self.root + "/PhysicsMaterials/object", 0.8, 0.7, combine="average")
        self.mat_table = physics_material(st, self.root + "/PhysicsMaterials/table", 0.6, 0.5, combine="average")
        bind_physics_material(st.GetPrimAtPath(self.root + "/Table"), self.mat_table)
        self.finger_prims = []
        for side, path in self.arms.items():
            for prim in Usd.PrimRange(st.GetPrimAtPath(path)):
                n = prim.GetName().lower()
                if ("finger" in n or "knuckle" in n) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    bind_physics_material(prim, self.mat_finger); self.finger_prims.append(prim.GetPath().pathString)
        UsdGeom.Xform.Define(st, self.task_path)
        return self.arms

    # ------------------------------------------------------------------ per-episode content
    def clear(self):
        if self.stage.GetPrimAtPath(self.task_path):
            self.stage.RemovePrim(self.task_path)
        UsdGeom.Xform.Define(self.stage, self.task_path)

    def _fixture_box(self, path, size, pos, yaw, rgb, collide=True):
        cube = UsdGeom.Cube.Define(self.stage, path); cube.CreateSizeAttr(1.0)
        _set_pose(cube.GetPrim(), pos, yaw)
        UsdGeom.Xformable(cube).AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*map(float, rgb))])
        if collide:
            _collider(cube.GetPrim()); bind_physics_material(cube.GetPrim(), self.mat_table)
        return cube

    def add_fixtures(self, sc: Dict):
        fx = sc["fixtures"]; st = self.stage
        if "tray" in fx and fx["tray"].get("model") == "g1_flat_tray":
            # G1 FLAT_TRAY exactly as the G1 recordings build it (crossbot/robots/g1/tray_sim.py:377-390 @88a5338): one rigid
            # body with mass and CCD, five wood boxes (bottom + four walls), wood physics material mu 0.45/0.40, restitution 0,
            # friction combine average. Box parts in the tray frame; here the 0.448 m side lies along the tray-frame x.
            t = fx["tray"]; Lx, Ly, H = [float(v) for v in t["size"]]; tw, b = float(t["wall"]), float(t["floor"])
            root = self.task_path + "/tray"
            tray = UsdGeom.Xform.Define(st, root); _set_pose(tray.GetPrim(), t["pos"], t["yaw_deg"])
            tp = tray.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(tp)
            UsdPhysics.MassAPI.Apply(tp).CreateMassAttr(float(t["mass"]))
            PhysxSchema.PhysxRigidBodyAPI.Apply(tp).CreateEnableCCDAttr(bool(t.get("ccd", True)))
            mu_s, mu_d = t.get("mu", [0.45, 0.40])
            m_wood = physics_material(st, self.task_path + "/PhysicsMaterials/tray_wood", float(mu_s), float(mu_d), 0.0, combine="average")
            wood = tuple(float(v) for v in t.get("rgb", (0.55, 0.36, 0.20)))
            parts = [("bottom", (Lx, Ly, b), (0, 0, b / 2)),
                     ("wall_front", (tw, Ly, H), (Lx / 2 - tw / 2, 0, H / 2)), ("wall_back", (tw, Ly, H), (-Lx / 2 + tw / 2, 0, H / 2)),
                     ("wall_left", (Lx, tw, H), (0, Ly / 2 - tw / 2, H / 2)), ("wall_right", (Lx, tw, H), (0, -Ly / 2 + tw / 2, H / 2))]
            for n, sz, pos in parts:
                c = UsdGeom.Cube.Define(st, f"{root}/{n}"); c.CreateSizeAttr(1.0)
                c.AddTranslateOp().Set(Gf.Vec3d(*pos)); c.AddScaleOp().Set(Gf.Vec3f(*sz))
                c.CreateDisplayColorAttr([Gf.Vec3f(*wood)])
                UsdPhysics.CollisionAPI.Apply(c.GetPrim())
                UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(m_wood, UsdShade.Tokens.strongerThanDescendants, "physics")
            tp.SetCustomDataByKey("crossbot:tray_model", "g1_flat_tray")
        elif "tray" in fx:              # BASELINE fixture_v1: old static procedural fixture tray (colliders only, no rigid body)
            t = fx["tray"]; L, W, H = t["size"]; root = self.task_path + "/tray"
            UsdGeom.Xform.Define(st, root); _set_pose(st.GetPrimAtPath(root), t["pos"], t["yaw_deg"])
            wood = (0.55, 0.38, 0.22)
            self._fixture_box(root + "/base", (L, W, 0.008), (0, 0, 0.004), 0, wood)
            for k, (cx, cy, sx, sy) in enumerate([(0, W / 2 - 0.006, L, 0.012), (0, -W / 2 + 0.006, L, 0.012), (L / 2 - 0.006, 0, 0.012, W), (-L / 2 + 0.006, 0, 0.012, W)]):
                self._fixture_box(root + f"/rim_{k}", (sx, sy, H), (cx, cy, H / 2), 0, wood)
            UsdPhysics.CollisionAPI.Apply(st.GetPrimAtPath(root + "/base").GetPrim())
        if "mat" in fx:
            mt = fx["mat"]; s = mt["size"]
            self._fixture_box(self.task_path + "/mat", s, (mt["pos"][0], mt["pos"][1], mt["pos"][2] + s[2] / 2), mt["yaw_deg"], mt["rgb"])
        if "spot" in fx:
            sp = fx["spot"]
            c = UsdGeom.Cylinder.Define(st, self.task_path + "/spot"); c.CreateRadiusAttr(sp["radius"]); c.CreateHeightAttr(0.001); c.CreateAxisAttr("Z")
            _set_pose(c.GetPrim(), (sp["pos"][0], sp["pos"][1], sp["pos"][2] + 0.0006)); c.CreateDisplayColorAttr([Gf.Vec3f(0.92, 0.92, 0.9)])

        if "handover_spot" in fx:     # serving workflow: cork coaster where arm A leaves the cup for arm B
            hs = fx["handover_spot"]
            c = UsdGeom.Cylinder.Define(st, self.task_path + "/handover_spot"); c.CreateRadiusAttr(hs["radius"]); c.CreateHeightAttr(0.002); c.CreateAxisAttr("Z")
            _set_pose(c.GetPrim(), (hs["pos"][0], hs["pos"][1], hs["pos"][2] + 0.0011)); c.CreateDisplayColorAttr([Gf.Vec3f(0.62, 0.45, 0.30)])

    def add_object(self, o: Dict) -> str:
        st = self.stage; path = f"{self.task_path}/{o['id']}"
        if o.get("asset"):
            return self._add_asset(o, path)
        root = UsdGeom.Xform.Define(st, path); _set_pose(root.GetPrim(), o["pos"], o["yaw_deg"])
        prim = root.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSolverPositionIterationCountAttr(16)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(o["mass"]))
        vis = _visual_material(st, path + "/Looks/mat", o["rgb"], rough=0.35 if o["kind"] == "mug" else 0.6)
        d = o["dims"]; k = o["kind"]
        if k == "cup":
            v = _frustum_mesh(st, path + "/visual", d["bottom_d"] / 2, d["top_d"] / 2, d["h"])
            c = _frustum_mesh(st, path + "/collider", d["bottom_d"] / 2, d["top_d"] / 2, d["h"], n=24, open_top=False)
        elif k in ("mug", "cylinder"):
            v = _frustum_mesh(st, path + "/visual", d["d"] / 2, d["d"] / 2, d["h"], open_top=(k == "mug"))
            c = _frustum_mesh(st, path + "/collider", d["d"] / 2, d["d"] / 2, d["h"], n=24, open_top=False)
            if k == "mug":   # handle: visual + its own box collider, on local +x
                hb = UsdGeom.Cube.Define(st, path + "/handle"); hb.CreateSizeAttr(1.0)
                UsdGeom.XformCommonAPI(hb).SetTranslate(Gf.Vec3d(d["d"] / 2 + 0.012, 0, d["h"] * 0.55))
                UsdGeom.XformCommonAPI(hb).SetScale(Gf.Vec3f(0.024, 0.010, d["h"] * 0.55))
                UsdShade.MaterialBindingAPI.Apply(hb.GetPrim()).Bind(vis); _collider(hb.GetPrim())
            else:            # jar lid
                lid = UsdGeom.Cylinder.Define(st, path + "/lid"); lid.CreateRadiusAttr(d["d"] / 2 + 0.002); lid.CreateHeightAttr(0.012); lid.CreateAxisAttr("Z")
                UsdGeom.XformCommonAPI(lid).SetTranslate(Gf.Vec3d(0, 0, d["h"] - 0.006)); lid.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.85, 0.85)])
        else:
            v = UsdGeom.Cube.Define(st, path + "/visual"); v.CreateSizeAttr(1.0)
            UsdGeom.XformCommonAPI(v).SetTranslate(Gf.Vec3d(0, 0, d["z"] / 2)); UsdGeom.XformCommonAPI(v).SetScale(Gf.Vec3f(d["x"], d["y"], d["z"]))
            c = None; _collider(v.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(v.GetPrim()).Bind(vis)
        if c is not None:
            UsdGeom.Imageable(c).MakeInvisible(); _collider(c.GetPrim(), "convexHull")
        bind_physics_material(prim, self.mat_object)
        prim.SetCustomDataByKey("crossbot:semantic", o["family"]); prim.SetCustomDataByKey("crossbot:role", o["role"])
        return path

    def _add_asset(self, o: Dict, path: str) -> str:
        """Pinned scanned asset (configs/assets/<id>.json): reference the derived USD, which carries its own rigid body,
        colliders, physics material and (cup) mass properties per fill variant. Nothing is overridden here: no mass, no
        friction, no scale. pos[2] is the object's base on its support; the asset frame may sit below it (the lid file
        is authored in the cup frame, flange bottom 93.3 mm up), so the frame is offset by asset['frame_base_z']."""
        a = o["asset"]; st = self.stage
        prim = st.DefinePrim(path, "Xform"); prim.GetReferences().AddReference(a["usd"])
        if a.get("fill"):
            prim.GetVariantSets().GetVariantSet("fill").SetVariantSelection(a["fill"])
        p = list(o["pos"]); p[2] = float(p[2]) - float(a.get("frame_base_z", 0.0))
        _set_pose(prim, p, o["yaw_deg"])
        if o.get("zero_initial_velocity"):          # spawn_height reset: explicit zero initial velocities (reset only)
            from crossbot.datagen.spawn_height import zero_velocities
            zero_velocities(prim)
        prim.SetCustomDataByKey("crossbot:semantic", o["family"]); prim.SetCustomDataByKey("crossbot:role", o["role"])
        prim.SetCustomDataByKey("crossbot:asset", f"{a['id']}@{a['revision']}")
        return path

    def apply_appearance(self, sc: Dict, rig_paths: Dict[str, str], rig_nominal: Dict[str, tuple], lights: bool = True):
        """lights=False: leave the stage-wide dome/key light alone (multi-table: one lighting draw per batch, applied by
        the driver and recorded in every episode's meta)."""
        st = self.stage; L = sc["lighting"]
        if lights:
            self.apply_lighting(L)
        top = UsdGeom.Gprim(st.GetPrimAtPath(self.root + "/Table/Top"))
        top.GetDisplayColorAttr().Set([Gf.Vec3f(*TABLE_COLORS[sc["table_texture"]])])
        self._jitter_rigs(sc, rig_paths, rig_nominal)

    def apply_lighting(self, L: Dict):
        st = self.stage
        dome = UsdLux.DomeLight(st.GetPrimAtPath("/World/Dome")); key = UsdLux.DistantLight(st.GetPrimAtPath("/World/Key"))
        dome.GetIntensityAttr().Set(float(scene.SETUP.get("lighting", {}).get("dome", 450)) * L["scale"])
        key.GetIntensityAttr().Set(float(scene.SETUP.get("lighting", {}).get("key", 1200)) * L["scale"])
        for lt in (dome, key):
            lt.CreateEnableColorTemperatureAttr(True); lt.CreateColorTemperatureAttr(float(L["temp_k"]))
        UsdGeom.XformCommonAPI(key).SetRotate(Gf.Vec3f(-35, 15, float(L["yaw_deg"])))

    def _jitter_rigs(self, sc, rig_paths, rig_nominal):
        st = self.stage
        for name, path in rig_paths.items():          # camera-pose jitter within calibration tolerance
            pos, q = rig_nominal[name]; j = sc["camera_jitter"][name]
            r = Gf.Rotation(Gf.Vec3d(1, 0, 0), j["rot_deg"][0]) * Gf.Rotation(Gf.Vec3d(0, 1, 0), j["rot_deg"][1]) * Gf.Rotation(Gf.Vec3d(0, 0, 1), j["rot_deg"][2])
            qn = Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:])))
            qj = (qn * r.GetQuat()).GetNormalized()
            xf = UsdGeom.Xformable(st.GetPrimAtPath(path)); xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(*[float(a) + float(b) for a, b in zip(pos, j["pos"])]))
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(qj)

    @staticmethod
    def _clear_bird_eye_lens(st, body_path):
        """build_stand centres the 25 mm-deep D435i body ON the camera point, so the bird-eye rig (same point) renders the
        inside of the cube (all-black frames, datagen probe 2026-11-12). Slide the body 16 mm back along the view axis:
        its front face then sits 3.5 mm behind the optical centre, as on the real camera."""
        from pxr import Gf, UsdGeom
        sp = cs.stand_pose(scene.SETUP)
        cam = np.array(sp["camera"], float); look = np.array(sp["look_at"], float) - cam; look /= np.linalg.norm(look)
        prim = st.GetPrimAtPath(body_path)
        if not prim.IsValid():
            return
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                op.Set(Gf.Vec3d(*map(float, cam - 0.016 * look)))
                break

    def reset(self, sc: Dict, rig_paths=None, rig_nominal=None, lights: bool = True) -> List[str]:
        self.clear(); self.add_fixtures(sc)
        paths = [self.add_object(o) for o in sc["objects"]]
        if rig_paths:
            self.apply_appearance(sc, rig_paths, rig_nominal, lights=lights)
        return paths

    # ------------------------------------------------------------------ ground truth readers (timeline playing)
    def button_travel(self) -> Dict[str, float]:
        """Press depth per button in metres (>= 0) from the coffee_env helper."""
        return {lab: max(0.0, -dz) for lab, (dz, _) in cs.button_states(self.stage, self.machine_path + "/asset").items()}

    def body_pose(self, path: str):
        """Rigid-body pose in the STATION frame (world pose minus this table's offset; tables are only translated)."""
        from omni.physx import get_physx_interface
        t = get_physx_interface().get_rigidbody_transformation(path)
        x, y, z, w = t["rotation"]
        return {"pos": [float(v) - float(o) for v, o in zip(t["position"], self.offset)], "quat": [float(w), float(x), float(y), float(z)]}
