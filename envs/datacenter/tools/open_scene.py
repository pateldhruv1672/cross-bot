"""Open the datacenter stage in a visible Isaac window, pull the faulty server out with a scripted force and save
viewport screenshots (scene overview, aisle close-up before/after the pull).

  <isaac>/python.bat envs/datacenter/tools/open_scene.py [--out envs/datacenter/runs/scene_<stamp>] [--hold 5]
"""
import argparse, json, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None)
ap.add_argument("--hold", type=float, default=3.0)
ap.add_argument("--server", default="srv_b3_u20")
a = ap.parse_args()
from isaacsim import SimulationApp                     # noqa: E402
app = SimulationApp({"headless": False, "width": 1600, "height": 900})
import carb, numpy as np, omni.usd, omni.timeline     # noqa: E402
from pxr import UsdGeom, UsdLux, Sdf, Gf, PhysicsSchemaTools   # noqa: E402
from omni.physx import get_physx_interface, get_physx_simulation_interface   # noqa: E402
from isaacsim.core.utils.viewports import set_camera_view     # noqa: E402
from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file   # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_scene as B                                # noqa: E402
OUT = Path(a.out or HERE.parent / "runs" / ("scene_" + time.strftime("%Y%m%d_%H%M%S"))); OUT.mkdir(parents=True, exist_ok=True)
usd = OUT / "datacenter.usda"
stage0, info = B.build(usd)
ctx = omni.usd.get_context(); ctx.open_stage(str(usd))
t0 = time.time()
while time.time() - t0 < 5 or ctx.get_stage_loading_status()[2] > 0:
    app.update()
stage = ctx.get_stage(); sid = ctx.get_stage_id()
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(900.0)
for i, (x, y) in enumerate([(4, 3), (11, 3), (11, 7), (2.5, 8)]):
    l = UsdLux.SphereLight.Define(stage, f"/World/Lamp{i}"); l.CreateIntensityAttr(60000.0); l.CreateRadiusAttr(0.3)
    UsdGeom.Xformable(l).AddTranslateOp().Set(Gf.Vec3d(x, y, 2.7))
vp = get_active_viewport()
shots = []


def shot(name, eye, target, frames=40):
    set_camera_view(eye=np.array(eye), target=np.array(target), camera_prim_path="/OmniverseKit_Persp")
    for _ in range(frames):
        app.update()
    p = str(OUT / f"{name}.png"); capture_viewport_to_file(vp, p)
    for _ in range(10):
        app.update()
    shots.append(p)


srv = next(v for k, v in info["servers"].items() if k == a.server)
c = srv["centre"]
shot("overview", [16.5, -3.5, 7.5], [8.0, 5.0, 0.5])
dd = srv["pull_dir"]
eye = [c[0] + 1.1, c[1] + dd[1] * 2.0, c[2] + 0.5]          # in the aisle in front of the unit
shot("aisle_before", eye, [c[0], c[1] + dd[1] * 0.3, c[2]])
tl = omni.timeline.get_timeline_interface(); tl.play()
px, ps = get_physx_interface(), get_physx_simulation_interface()
for _ in range(10):
    app.update()
p0 = np.array(px.get_rigidbody_transformation(srv["path"])["position"])
d = np.array(srv["pull_dir"], float)
t1 = time.time()
while time.time() - t1 < 4.0:
    pc = np.array(px.get_rigidbody_transformation(srv["path"])["position"])
    ps.apply_force_at_pos(sid, PhysicsSchemaTools.sdfPathToInt(srv["path"]), carb.Float3(*(20.0 * d)), carb.Float3(*(pc + d * 0.27)), "Force")
    app.update()
p1 = np.array(px.get_rigidbody_transformation(srv["path"])["position"])
shot("aisle_after_pull", eye, [c[0], c[1] + dd[1] * 0.3, c[2]], frames=5)
tl.pause()
rep = {"stage": str(usd), "server": a.server, "pull_force_n": 20.0, "travel_m": round(float(np.dot(p1 - p0, d)), 4), "screenshots": shots,
       "prims": sum(1 for _ in stage.Traverse())}
(OUT / "scene_report.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep), flush=True)
t2 = time.time()
while time.time() - t2 < a.hold:
    app.update()
app.close()
