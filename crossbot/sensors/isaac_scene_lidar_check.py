"""Lidar check in the coffee-lab scene (headless, Spark): stand-in G1 torso / Go2 base prims or a static G1 asset
(--g1usd), physics rate override (--physhz), and alternative profile USDs (--l1usd). Prints DIAG {json} with points per
scan, elevation range and histogram, range limits and time-offset span per lidar. Used to find the physics-rate
aliasing of 180 Hz L1 firings and the G1 head-mesh occlusion of the MID-360 (docs/SENSORS.md).

    cd ~/Dhruv/xarm_bimanual && env -u PYTHONPATH ~/Dhruv/IsaacSim/_build/linux-aarch64/release/python.sh \
      crossbot/sensors/isaac_scene_lidar_check.py --physhz 200 --g1usd <g1_revo2_pelvis_root.usda>
"""

import argparse, json, sys, time
from pathlib import Path
ROOT = Path.cwd()
ap = argparse.ArgumentParser(); ap.add_argument("--unbind", default=""); ap.add_argument("--usd", default="envs/coffee_lab/usd/coffee_lab_proxy.usda")
ap.add_argument("--scans", type=int, default=6); a, _ = ap.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "enable_motion_bvh": True})
import numpy as np, omni.usd, omni.timeline
from pxr import Usd, UsdGeom, UsdShade, Gf
sys.path.insert(0, str(ROOT))
ctx = omni.usd.get_context(); ctx.open_stage(str(ROOT / a.usd))
for _ in range(30): app.update()
stage = ctx.get_stage()
fb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(stage.GetPrimAtPath("/World/Room/Floor")).ComputeAlignedRange()
lo, hi = np.array(fb.GetMin()), np.array(fb.GetMax())
cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
ap2 = {}
rep = {"stage_tcps": stage.GetTimeCodesPerSecond(), "tl_tcps": omni.timeline.get_timeline_interface().get_time_codes_per_seconds()}
import carb
s = carb.settings.get_settings()
for kk in ("/app/runLoops/main/rateLimitFrequency", "/app/runLoops/main/rateLimitEnabled", "/persistent/simulation/minFrameRate", "/app/player/useFixedTimeStepping", "/exts/isaacsim.core.simulation_manager/default_physics_dt"):
    rep[kk] = s.get(kk)
for p in Usd.PrimRange(stage.GetPrimAtPath("/World")):
    if p.GetTypeName() == "PhysicsScene":
        rep["physicsScene"] = {str(at.GetName()): at.Get() for at in p.GetAttributes() if "Steps" in at.GetName() or "timeStep" in at.GetName()}
if "--tcps" in sys.argv:
    v = float(sys.argv[sys.argv.index("--tcps") + 1]); stage.SetTimeCodesPerSecond(v); omni.timeline.get_timeline_interface().set_time_codes_per_second(v); rep["set_tcps"] = v
rep.update({"floor_bbox": [lo.round(2).tolist(), hi.round(2).tolist()]})
if "--nophys" in sys.argv:
    stage.RemovePrim("/World/physicsScene"); rep["removed_physics"] = True
if "--phys60" in sys.argv:
    stage.GetPrimAtPath("/World/physicsScene").GetAttribute("physxScene:timeStepsPerSecond").Set(60); rep["phys"] = 60
if "--physhz" in sys.argv:
    v = int(sys.argv[sys.argv.index("--physhz") + 1]); stage.GetPrimAtPath("/World/physicsScene").GetAttribute("physxScene:timeStepsPerSecond").Set(v); rep["phys"] = v
if "--phys1000" in sys.argv:
    stage.GetPrimAtPath("/World/physicsScene").GetAttribute("physxScene:timeStepsPerSecond").Set(1000); rep["phys"] = 1000
if a.unbind:
    n = 0
    for p in Usd.PrimRange(stage.GetPrimAtPath(a.unbind)):
        if p.HasAPI(UsdShade.MaterialBindingAPI):
            UsdShade.MaterialBindingAPI(p).UnbindAllBindings(); n += 1
    rep["unbound"] = n
from crossbot.sensors.specs import load_suite
from crossbot.sensors.isaac_rig import attach_lidar
if "--g1usd" in sys.argv:
    g1p = stage.DefinePrim("/World/DiagG1", "Xform"); g1p.GetReferences().AddReference(sys.argv[sys.argv.index("--g1usd") + 1])
    UsdGeom.XformCommonAPI(UsdGeom.Xformable(g1p)).SetTranslate(Gf.Vec3d(cx + 0.6, cy, 0.785))
    from pxr import UsdPhysics
    nrb = 0
    for p in Usd.PrimRange(g1p):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False); nrb += 1
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    ph = stage.GetPrimAtPath("/World/DiagG1/Physics")
    if ph.IsValid(): ph.SetActive(False)
    rep["g1_static_bodies"] = nrb
    for _ in range(20): app.update()
    rep["g1_mid360_prims"] = [str(p.GetPath()) for p in Usd.PrimRange(g1p) if "mid360" in p.GetName() or "head" in p.GetName()][:12]
for r, link, z in (("Diag_g1", "torso_link", 0.80), ("Diag_go2", "base", 0.32)):
    UsdGeom.Xform.Define(stage, f"/World/{r}")
    UsdGeom.XformCommonAPI(UsdGeom.Xform.Define(stage, f"/World/{r}/{link}")).SetTranslate(Gf.Vec3d(cx + (0.6 if "g1" in r else -0.6), cy, z))
import copy
s_m = load_suite("g1").sensors["mid360"]; s_l = copy.deepcopy(load_suite("go2").sensors["l1"])
if "--level" in sys.argv: s_l.rpy = [0.0, 0.0, 0.0]
if "--zup" in sys.argv:
    s_l.xyz = [0.0, 0.0, 1.0]
rigs = {}
if "--only-l1" not in sys.argv: rigs["mid360"] = attach_lidar(stage, "/World/DiagG1" if "--g1usd" in sys.argv else "/World/Diag_g1", s_m)
if "--g1usd" in sys.argv: rep["mid360_prim"] = rigs["mid360"].path; rep["mount_check"] = rigs["mid360"].mount_check
if "--l1usd" in sys.argv:
    import crossbot.sensors.isaac_rig as IR
    _orig = IR.write_assets
    alt = Path(sys.argv[sys.argv.index("--l1usd") + 1]).resolve()
    IR.write_assets = lambda d: dict(_orig(d), Unitree_L1=alt)
    rep["l1usd"] = str(alt)
rigs["l1"] = attach_lidar(stage, "/World/Diag_go2", s_l)
tl = omni.timeline.get_timeline_interface(); tl.play()
ts = []
got = {k: [] for k in rigs}; t0 = time.time()
while min(len(v) for v in got.values()) < a.scans + 2 and time.time() - t0 < 300:
    app.update(); ts.append(tl.get_current_time())
    for k, rg in rigs.items(): got[k] += rg.fetch()
for k, scans in got.items():
    sc = scans[2:]
    rep[k+'_scan_sizes'] = [len(s.xyz) for s in sc]; rep[k+'_scan_sizes_all'] = [len(s.xyz) for s in scans]
    _x = np.concatenate([s.xyz for s in sc]); _r = np.linalg.norm(_x, axis=1); _e = np.degrees(np.arcsin(_x[:, 2] / np.maximum(_r, 1e-9)))
    rep[k+'_elev_hist_10deg'] = np.histogram(_e, bins=np.arange(-10, 100, 10))[0].tolist(); rep[k+'_range_min'] = round(float(_r.min()), 3)
    xyz = np.concatenate([s.xyz for s in sc]); r = np.linalg.norm(xyz, axis=1)
    el = np.degrees(np.arcsin(xyz[:, 2] / np.maximum(r, 1e-9)))
    to = np.concatenate([s.t_offset_ns for s in sc])
    rep[k] = {"pts_per_scan": round(len(xyz) / len(sc), 1), "elev_min_max": [round(float(el.min()), 2), round(float(el.max()), 2)],
              "range_max": round(float(r.max()), 2), "t_offset_span_ms": round(float(to.max() - to.min()) / 1e6, 1)}
rep["sim_dt_per_update_ms"] = round(float(np.median(np.diff(ts))) * 1e3, 2)
print("DIAG", json.dumps(rep), flush=True)
app.close()
