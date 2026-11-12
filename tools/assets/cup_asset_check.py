"""D00864 derived cup/lid checks in Isaac Sim (fixture tests, NO robot, NOT manipulation evidence).

    C:/isaac-sim/python.bat tools/assets/cup_asset_check.py [--headless] --out runs/cup_asset/check_v1

1. renders: empty / half / full open cups, the lid alone, cup + seated lid (viewport captures)
2. mass properties PhysX actually uses (property query) vs configs/assets/d00864.json
3. standing stability per fill variant (2 s)
4. open interior: a 10 mm sphere dropped into the empty cup must come to rest on the synthesized floor
5. lid fit: the lid is SPAWNED (fixture test, labelled; not a robot placement) 5 mm above its seated pose with lateral
   offsets 0..4 mm; after settling, seated = flange over the bead (height within 1 mm of the scanned pose, tilt < 3 deg)
6. lid retention: on a seated lid (cup held kinematic), a lateral force is ramped 0.05 -> 2 N; the dislodging force
   (lid moved > 3 mm relative to the cup or tilted > 10 deg) is reported. Gravity-only slip fit: no snap is modelled.
"""
import argparse, json, math, sys, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--headless", action="store_true"); ap.add_argument("--out", default="runs/cup_asset/check_v1")
ap.add_argument("--scale", type=float, default=1.0, help="D00864 size variant (configs/assets/d00864_s<100s>.json); 1.0 = reference")
ap.add_argument("--physics", choices=["gpu", "cpu"], default="gpu", help="cpu = PhysX CPU dynamics + MBP (the multitable recorder's backend)")
a, _ = ap.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless, "width": 1280, "height": 720})
import numpy as np, omni.usd, omni.timeline
from pxr import Usd, UsdGeom, UsdPhysics, UsdLux, Gf, Sdf, PhysxSchema
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from crossbot.datagen.objects import asset_config
OUT = (ROOT / a.out).resolve(); OUT.mkdir(parents=True, exist_ok=True)
cfg = asset_config("D00864", a.scale); cache = Path(cfg["cache_dir"])
CUP = str(cache / cfg["derived"]["cup"]).replace("\\", "/"); LID = str(cache / cfg["derived"]["lid"]).replace("\\", "/")
LID_BASE = cfg["lid"]["flange_bottom_z_m"]; TOP = 0.90
omni.usd.get_context().new_stage(); app.update(); st = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdPhysics.Scene.Define(st, "/physicsScene").CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
_psa = PhysxSchema.PhysxSceneAPI.Apply(st.GetPrimAtPath("/physicsScene")); _psa.CreateTimeStepsPerSecondAttr(120)
if a.physics == "cpu":
    _psa.CreateEnableGPUDynamicsAttr().Set(False); _psa.CreateBroadphaseTypeAttr().Set("MBP")
UsdLux.DomeLight.Define(st, "/World/Dome").CreateIntensityAttr(700)
k = UsdLux.DistantLight.Define(st, "/World/Key"); k.CreateIntensityAttr(1500); UsdGeom.XformCommonAPI(k).SetRotate(Gf.Vec3f(-40, 20, 0))
tb = UsdGeom.Cube.Define(st, "/World/Table"); tb.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(tb).SetScale(Gf.Vec3f(1.6, 0.9, 0.04))
UsdGeom.XformCommonAPI(tb).SetTranslate(Gf.Vec3d(0, 0, TOP - 0.02)); tb.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.42, 0.28)]); UsdPhysics.CollisionAPI.Apply(tb.GetPrim())


def add(path, usd, pos, fill=None, kinematic=False):
    p = st.DefinePrim(path, "Xform"); p.GetReferences().AddReference(usd)
    if fill: p.GetVariantSets().GetVariantSet("fill").SetVariantSelection(fill)
    xf = UsdGeom.Xformable(p); xf.ClearXformOpOrder(); xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*pos))
    if kinematic: UsdPhysics.RigidBodyAPI(p).CreateKinematicEnabledAttr(True)
    return path


objs = {}
for i, f in enumerate(("empty", "half", "full")):
    objs[f"cup_{f}"] = add(f"/World/cup_{f}", CUP, (-0.30 + 0.15 * i, 0.20, TOP), fill=f)
objs["lid_alone"] = add("/World/lid_alone", LID, (0.25, 0.20, TOP - LID_BASE))
OFFS = [0.0, 0.001, 0.002, 0.003, 0.004]
for i, d in enumerate(OFFS):                      # lid fit: cups kinematic (fixtures), lids dynamic, spawned 5 mm high
    x = -0.40 + 0.16 * i
    objs[f"fitcup_{i}"] = add(f"/World/fitcup_{i}", CUP, (x, -0.15, TOP), fill="empty", kinematic=True)
    objs[f"fitlid_{i}"] = add(f"/World/fitlid_{i}", LID, (x + d, -0.15, TOP + 0.005))
probe = UsdGeom.Sphere.Define(st, "/World/probe_ball"); probe.CreateRadiusAttr(0.010)
UsdGeom.XformCommonAPI(probe).SetTranslate(Gf.Vec3d(-0.30, 0.20, TOP + 0.16)); UsdPhysics.CollisionAPI.Apply(probe.GetPrim())
UsdPhysics.RigidBodyAPI.Apply(probe.GetPrim()); UsdPhysics.MassAPI.Apply(probe.GetPrim()).CreateMassAttr(0.005)
for _ in range(30): app.update()


def snap(name, eye, target):
    from isaacsim.core.utils.viewports import set_camera_view
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
    set_camera_view(eye=list(eye), target=list(target)); [app.update() for _ in range(40)]
    capture_viewport_to_file(get_active_viewport(), str(OUT / f"{name}.png")); [app.update() for _ in range(15)]


rep = {"labels": "fixture tests in an otherwise empty scene; no robot; lid placements here are SPAWNED, not manipulated",
       "cup_usd": CUP, "lid_usd": LID, "asset": f"{cfg['id']}@{cfg['revision']}", "scale": float(cfg.get("scale", 1.0)), "config": cfg.get("config_file"),
       "physics_backend": "PhysX CPU dynamics, MBP broadphase, TGS default solver, 120 Hz" if a.physics == "cpu" else "PhysX scene defaults (GPU dynamics), 120 Hz",
       "derived_usd_sha256": cfg["derived"].get("outputs_sha256")}
if not a.headless:
    snap("render_cups_top", (-0.15, 0.02, TOP + 0.38), (-0.15, 0.20, TOP + 0.05))
    snap("render_cups_side", (-0.15, -0.25, TOP + 0.12), (-0.15, 0.20, TOP + 0.05))
    snap("render_lid_alone", (0.25, 0.02, TOP + 0.18), (0.25, 0.20, TOP + 0.01))
tl = omni.timeline.get_timeline_interface(); tl.play()
from omni.physx import get_physx_interface, get_physx_simulation_interface
px = get_physx_interface()


def pose(path):
    t = px.get_rigidbody_transformation(path); x, y, z, w = t["rotation"]
    return np.array(t["position"], float), np.array([w, x, y, z], float)


def tilt(q):
    w, x, y, z = q; return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))


for _ in range(10): app.update()
# 2. mass properties actually used by PhysX
mp = {}
try:
    from omni.physx import get_physx_property_query_interface
    from omni.physx.bindings._physx import PhysxPropertyQueryRigidBodyResponse, PhysxPropertyQueryMode
    from pxr import PhysicsSchemaTools
    stage_id = omni.usd.get_context().get_stage_id()
    for name in ("cup_empty", "cup_half", "cup_full", "lid_alone"):
        res = {}
        def cb(r, res=res):
            res.update({"mass": r.mass, "com": list(r.center_of_mass), "inertia": list(r.inertia), "result": str(r.result)})
        get_physx_property_query_interface().query_prim(stage_id=stage_id, query_mode=PhysxPropertyQueryMode.QUERY_RIGID_BODY_WITH_COLLIDERS,
                                                        prim_id=PhysicsSchemaTools.sdfPathToInt(Sdf.Path(objs[name])), rigid_body_fn=cb, timeout_ms=2000)
        mp[name] = res
except Exception as ex:
    mp["error"] = repr(ex)[:300]
rep["physx_mass_properties"] = mp
rep["config_fill_variants"] = cfg["fill_variants"]; rep["config_lid_mass_kg"] = cfg["lid"]["mass_kg"]
cmpm = {}
for name, cfgm in (("cup_empty", cfg["fill_variants"]["empty"]["payload_mass_kg"]), ("cup_half", cfg["fill_variants"]["half"]["payload_mass_kg"]),
                   ("cup_full", cfg["fill_variants"]["full"]["payload_mass_kg"]), ("lid_alone", cfg["lid"]["mass_kg"])):
    m_ = mp.get(name, {}).get("mass")
    cmpm[name] = {"physx_kg": m_, "config_kg": cfgm, "rel_err": None if m_ is None else abs(m_ - cfgm) / cfgm}
for name, fv in (("cup_empty", "empty"), ("cup_half", "half"), ("cup_full", "full")):
    com_ = mp.get(name, {}).get("com")
    if com_ is not None:       # the query reports the COM in world: subtract the spawn position
        sp_ = np.array([-0.30 + 0.15 * ("empty", "half", "full").index(fv), 0.20, TOP])
        cmpm[name]["com_err_mm"] = round(float(np.linalg.norm(np.asarray(com_) - sp_ - np.asarray(cfg["fill_variants"][fv]["payload_com_m"]))) * 1000, 3)
rep["mass_readback_vs_config"] = cmpm
p0 = {n: pose(p) for n, p in objs.items()}
T0 = time.time()
for _ in range(240): app.update()          # ~2 s
p1 = {n: pose(p) for n, p in objs.items()}
rep["standing_2s"] = {n: {"drift_mm": round(float(np.linalg.norm(p1[n][0][:2] - p0[n][0][:2])) * 1000, 2), "z_mm": round(float(p1[n][0][2] - TOP) * 1000, 2),
                          "tilt_deg": round(tilt(p1[n][1]), 2)} for n in ("cup_empty", "cup_half", "cup_full", "lid_alone")}
pb = np.array(px.get_rigidbody_transformation("/World/probe_ball")["position"])
rep["open_interior_probe"] = {"ball_center_z_above_table_mm": round(float(pb[2] - TOP) * 1000, 2), "expected_floor_plus_radius_mm": round(cfg["interior"]["floor_z_m"] * 1000 + 10.0, 2),
                              "ball_xy_offset_from_cup_axis_mm": round(float(np.linalg.norm(pb[:2] - p1["cup_empty"][0][:2])) * 1000, 2),
                              "note": "ball 10 mm radius dropped 160 mm above the empty cup axis; resting near floor+radius means the mouth is open and the floor collides"}
fit = []
for i, d in enumerate(OFFS):
    c_, _ = p1[f"fitcup_{i}"]; l_, lq = p1[f"fitlid_{i}"]; rel = l_ - c_
    seated = abs(rel[2]) <= 0.001 and tilt(lq) < 3.0 and np.linalg.norm(rel[:2]) <= 0.0015
    fit.append({"spawn_lateral_offset_mm": d * 1000, "lid_rel_cup_mm": [round(float(v) * 1000, 2) for v in rel], "tilt_deg": round(tilt(lq), 2), "seated": bool(seated)})
rep["lid_fit_spawned"] = fit
if not a.headless:
    snap("render_lid_fit_row", (-0.08, -0.48, TOP + 0.20), (-0.08, -0.15, TOP + 0.08))
    snap("render_seated_closeup", (-0.40, -0.27, TOP + 0.14), (-0.40, -0.15, TOP + 0.09))
# 6. retention: push the first seated lid sideways with a ramped force (cup kinematic)
ret = {"note": "gravity-only slip fit; the scan has no snap undercut"}
idx = next((i for i, f in enumerate(fit) if f["seated"]), None)
if idx is not None:
    lp = objs[f"fitlid_{idx}"]; cp = objs[f"fitcup_{idx}"]; base_rel = pose(lp)[0] - pose(cp)[0]
    from omni.physx import get_physx_simulation_interface
    sim = get_physx_simulation_interface(); from pxr import PhysicsSchemaTools as PST
    lid_id = PST.sdfPathToInt(Sdf.Path(lp)); stage_id = omni.usd.get_context().get_stage_id()
    hist = []
    for F_ in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0):
        for _ in range(30):        # 0.25 s per step
            l_, _ = pose(lp); com = l_ + np.array([0, 0, cfg["lid"]["ceiling_z_m"]])
            sim.apply_force_at_pos(stage_id, lid_id, carb_vec := __import__("carb").Float3(F_, 0.0, 0.0), __import__("carb").Float3(*map(float, com)), "Force")
            app.update()
        l_, lq = pose(lp); rel = l_ - pose(cp)[0] - base_rel
        hist.append({"force_N": F_, "lid_displacement_mm": [round(float(v) * 1000, 2) for v in rel], "tilt_deg": round(tilt(lq), 2)})
        if np.linalg.norm(rel) > 0.003 or tilt(lq) > 10:
            ret["dislodged_at_N"] = F_; break
    ret["ramp"] = hist; ret["lid_weight_N"] = round(cfg["lid"]["mass_kg"] * 9.81, 4)
rep["lid_retention"] = ret
(OUT / "report.json").write_text(json.dumps(rep, indent=1, default=float)); print("CHECK_DONE", json.dumps(rep, default=float)[:6000], flush=True)
tl.stop(); import os; os._exit(0)
