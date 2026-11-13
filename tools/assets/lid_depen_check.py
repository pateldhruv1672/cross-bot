"""Does physxRigidBody:maxDepenetrationVelocity apply to the derived lid? (fixture check, NO robot)

Two lids start 4 mm interpenetrating a table slab: A = the derived lid (PhysxRigidBodyAPI applied, cap 0.1 m/s),
B = the same lid with the PhysxRigidBodyAPI token removed on the stage (the round-3 state: attribute authored, API not
applied). The peak upward speed while the overlap resolves shows whether the cap is honoured.

    C:/isaac-sim/python.bat tools/assets/lid_depen_check.py --out runs/cup_asset/lid_depen_check_v1
"""
import argparse, json, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--headless", action="store_true"); ap.add_argument("--out", default="runs/cup_asset/lid_depen_check_v1")
a, _ = ap.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless})
import numpy as np, omni.usd, omni.timeline
from pxr import UsdGeom, UsdPhysics, Gf, PhysxSchema
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from crossbot.datagen.objects import asset_config
OUT = (ROOT / a.out).resolve(); OUT.mkdir(parents=True, exist_ok=True)
cfg = asset_config("D00864"); LID = str(Path(cfg["cache_dir"]) / cfg["derived"]["lid"]).replace("\\", "/"); BASE = cfg["lid"]["flange_bottom_z_m"]; TOP = 0.9
omni.usd.get_context().new_stage(); app.update(); st = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdPhysics.Scene.Define(st, "/physicsScene").CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
PhysxSchema.PhysxSceneAPI.Apply(st.GetPrimAtPath("/physicsScene")).CreateTimeStepsPerSecondAttr(120)
tb = UsdGeom.Cube.Define(st, "/World/Table"); tb.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(tb).SetScale(Gf.Vec3f(0.6, 0.4, 0.04))
UsdGeom.XformCommonAPI(tb).SetTranslate(Gf.Vec3d(0, 0, TOP - 0.02)); UsdPhysics.CollisionAPI.Apply(tb.GetPrim())
rows = {}
for name, x, keep in (("A_api_applied", -0.12, True), ("B_api_removed", 0.12, False)):
    p = st.DefinePrim(f"/World/{name}", "Xform"); p.GetReferences().AddReference(LID)
    xf = UsdGeom.Xformable(p); xf.ClearXformOpOrder(); xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(x, 0, TOP - BASE - 0.004))
    if not keep:
        p.RemoveAppliedSchema("PhysxRigidBodyAPI")
    rows[name] = {"applied_schemas": [str(s) for s in p.GetAppliedSchemas()],
                  "maxDepenetrationVelocity_attr": p.GetAttribute("physxRigidBody:maxDepenetrationVelocity").Get()}
for _ in range(20): app.update()
tl = omni.timeline.get_timeline_interface(); tl.play()
from omni.physx import get_physx_interface
px = get_physx_interface(); prev = {n: None for n in rows}; vmax = {n: 0.0 for n in rows}; zs = {n: [] for n in rows}
for k in range(120):                     # 1 s at the app rate; physics 120 Hz
    app.update()
    for n in rows:
        z = float(px.get_rigidbody_transformation(f"/World/{n}")["position"][2]); zs[n].append(z)
for n in rows:
    z = np.array(zs[n]); dz = np.diff(z)
    rows[n].update({"z_start_mm": round((z[0] - (TOP - BASE)) * 1000, 2), "z_end_mm": round((z[-1] - (TOP - BASE)) * 1000, 2),
                    "max_rise_per_frame_mm": round(float(dz.max()) * 1000, 3), "max_height_mm": round(float((z.max() - (TOP - BASE)) * 1000), 2)})
rep = {"label": "fixture check; frame = app update (physics 120 Hz, frames may contain >1 substep)", "rows": rows}
(OUT / "report.json").write_text(json.dumps(rep, indent=1)); print("DEPEN_DONE", json.dumps(rep), flush=True)
tl.stop(); import os; os._exit(0)
