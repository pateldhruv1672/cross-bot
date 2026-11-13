"""Brew-time fill on the live PhysX scene (fixture check, NO robot): does PhysX apply MassAPI edits made while simulating,
and does the cup stay put? Cup in the 'dynamic' variant on a table; the fill steps 0 -> 1 in 0.05 increments (same code
path as the collector: crossbot.datagen.fill payload + baked level meshes); after each step the PhysX property query must
return the new mass/COM. Renders a top view at 50 % and 100 %.

    C:/isaac-sim/python.bat tools/assets/brew_fill_check.py --out runs/cup_asset/brew_fill_check_v1
"""
import argparse, json, math, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--headless", action="store_true"); ap.add_argument("--out", default="runs/cup_asset/brew_fill_check_v1")
a, _ = ap.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless, "width": 1280, "height": 720})
import numpy as np, omni.usd, omni.timeline
from pxr import Usd, UsdGeom, UsdPhysics, UsdLux, Gf, Sdf, PhysxSchema, PhysicsSchemaTools
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from crossbot.datagen.objects import asset_config
from crossbot.datagen import fill as FILL
OUT = (ROOT / a.out).resolve(); OUT.mkdir(parents=True, exist_ok=True)
cfg = asset_config("D00864"); CUP = str(Path(cfg["cache_dir"]) / cfg["derived"]["cup"]).replace("\\", "/"); TOP = 0.90
omni.usd.get_context().new_stage(); app.update(); st = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdPhysics.Scene.Define(st, "/physicsScene").CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
PhysxSchema.PhysxSceneAPI.Apply(st.GetPrimAtPath("/physicsScene")).CreateTimeStepsPerSecondAttr(120)
UsdLux.DomeLight.Define(st, "/World/Dome").CreateIntensityAttr(700)
k = UsdLux.DistantLight.Define(st, "/World/Key"); k.CreateIntensityAttr(1500); UsdGeom.XformCommonAPI(k).SetRotate(Gf.Vec3f(-40, 20, 0))
tb = UsdGeom.Cube.Define(st, "/World/Table"); tb.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(tb).SetScale(Gf.Vec3f(0.6, 0.6, 0.04))
UsdGeom.XformCommonAPI(tb).SetTranslate(Gf.Vec3d(0, 0, TOP - 0.02)); tb.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.42, 0.28)]); UsdPhysics.CollisionAPI.Apply(tb.GetPrim())
cup = st.DefinePrim("/World/cup", "Xform"); cup.GetReferences().AddReference(CUP); cup.GetVariantSets().GetVariantSet("fill").SetVariantSelection("dynamic")
xf = UsdGeom.Xformable(cup); xf.ClearXformOpOrder(); xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0, 0, TOP))
for _ in range(30): app.update()


def set_fill(frac, shown):
    p = FILL.payload(cfg, frac); api = UsdPhysics.MassAPI(cup); R = np.asarray(p["principal_axes"], float)
    if np.linalg.det(R) < 0: R[:, 0] *= -1
    q = Gf.Matrix4d(Gf.Matrix3d(*R.flatten().tolist()).GetTranspose(), Gf.Vec3d(0)).ExtractRotationQuat()
    api.GetMassAttr().Set(float(p["mass_kg"])); api.GetCenterOfMassAttr().Set(Gf.Vec3f(*map(float, p["com_m"])))
    api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*map(float, p["principal_inertia"])))
    api.GetPrincipalAxesAttr().Set(Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*map(float, q.GetImaginary()))))
    idx = FILL.visual_level_index(frac)
    if shown is not None and shown != idx: UsdGeom.Imageable(st.GetPrimAtPath(f"/World/cup/liquid_levels/level_{shown:02d}")).MakeInvisible()
    if idx is not None: UsdGeom.Imageable(st.GetPrimAtPath(f"/World/cup/liquid_levels/level_{idx:02d}")).MakeVisible()
    return p, idx


def query():
    from omni.physx import get_physx_property_query_interface
    from omni.physx.bindings._physx import PhysxPropertyQueryMode
    res = {}
    def cb(r): res.update({"mass": float(r.mass), "com": [float(v) for v in r.center_of_mass], "inertia": [float(v) for v in r.inertia]})
    get_physx_property_query_interface().query_prim(stage_id=omni.usd.get_context().get_stage_id(), query_mode=PhysxPropertyQueryMode.QUERY_RIGID_BODY_WITH_COLLIDERS,
                                                    prim_id=PhysicsSchemaTools.sdfPathToInt(Sdf.Path("/World/cup")), rigid_body_fn=cb, timeout_ms=2000)
    return res


def snap(name):
    from isaacsim.core.utils.viewports import set_camera_view
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
    set_camera_view(eye=[0.0, -0.12, TOP + 0.30], target=[0.0, 0.0, TOP + 0.05]); [app.update() for _ in range(30)]
    capture_viewport_to_file(get_active_viewport(), str(OUT / f"{name}.png")); [app.update() for _ in range(10)]


tl = omni.timeline.get_timeline_interface(); tl.play()
from omni.physx import get_physx_interface
px = get_physx_interface()
for _ in range(60): app.update()
p0 = np.array(px.get_rigidbody_transformation("/World/cup")["position"])
rows = []; shown = None
for i in range(0, 21):
    frac = i / 20.0; p, shown = set_fill(frac, shown)
    for _ in range(30): app.update()                         # 0.25 s
    q = query(); pos = np.array(px.get_rigidbody_transformation("/World/cup")["position"])
    rows.append({"fraction": frac, "set_mass": round(p["mass_kg"], 6), "physx_mass": round(q.get("mass", float("nan")), 6),
                 "set_com_z_mm": round(p["com_m"][2] * 1000, 2), "physx_com_z_mm": round(q.get("com", [0, 0, float("nan")])[2] * 1000, 2) if q else None,
                 "visible_level": shown, "cup_drift_mm": round(float(np.linalg.norm(pos - p0)) * 1000, 3)})
    if not a.headless and i in (10, 20): snap(f"top_fill_{int(frac*100):03d}")
ok = all(abs(r["set_mass"] - r["physx_mass"]) < 1e-5 and abs(r["set_com_z_mm"] - (r["physx_com_z_mm"] or 0)) < 0.05 for r in rows) and max(r["cup_drift_mm"] for r in rows) < 0.5
rep = {"label": "fixture check, no robot; quasi-static payload model, no fluid", "ok": ok, "rows": rows}
(OUT / "report.json").write_text(json.dumps(rep, indent=1)); print("BREW_CHECK_DONE", json.dumps({"ok": ok, "first": rows[0], "mid": rows[10], "last": rows[-1]}), flush=True)
tl.stop(); import os; os._exit(0)
