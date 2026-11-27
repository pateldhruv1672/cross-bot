"""Rebuild the café USD from envs/coffee_lab/layout.yaml and capture screenshots of the xArm station (wide, operator side,
south edge close-up, toe space under the south edge, low side view), with the station heights measured on the built stage.

    <isaac python> tools/envs/station_shots.py --out <dir> [--no-rebuild]
Writes <out>/<name>.png and <out>/station_shots.json (measured top height, arm base heights, absolute-path scan of the USDs).
"""
import argparse, json, os, re, sys, time, traceback
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--no-rebuild", action="store_true")
args = ap.parse_args()
from isaacsim import SimulationApp   # noqa: E402
app = SimulationApp({"headless": False, "width": 1600, "height": 900})
import numpy as np                                   # noqa: E402
import omni.usd                                      # noqa: E402
from pxr import Usd, UsdGeom                         # noqa: E402
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import build_coffee_lab as bcl                       # noqa: E402
import coffee_layout as cl                           # noqa: E402
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True); REP = {"errors": []}
def save(): (OUT / "station_shots.json").write_text(json.dumps(REP, indent=1, default=str), encoding="utf-8")
def pump(n=1):
    for _ in range(n): app.update()
lay = cl.load(); setup = cl.station_setup(lay); REP["layout_setup"] = lay["xarm_station"]["setup"]; REP["setup_top_height"] = setup["table"]["top_height"]
if not args.no_rebuild:
    t0 = time.time()
    try:
        REP["build"] = bcl.build(people=True, robots=True)
    except Exception:
        REP["errors"].append(traceback.format_exc()); save(); raise
    REP["build_s"] = round(time.time() - t0, 1)
usd_dir = cl.ENV_DIR / "usd"; scan = {}
for f in sorted(usd_dir.glob("*.usd*")):
    txt = f.read_text(encoding="utf-8", errors="ignore") if f.suffix == ".usda" else ""
    hits = sorted(set(re.findall(r"(/home/[^\s@\"']+|[A-Za-z]:[\\/][^\s@\"']+)", txt)))
    scan[f.name] = hits[:20]
REP["absolute_path_scan"] = scan; save()
ctx = omni.usd.get_context(); ctx.open_stage(str(usd_dir / "coffee_lab.usda")); t0 = time.time(); pump(5)
while True:
    msg, a, b = ctx.get_stage_loading_status()
    if b == 0 and time.time() - t0 > 5: break
    if time.time() - t0 > 600: REP["errors"].append("stage load timeout"); break
    pump(1)
stage = ctx.get_stage(); REP["load_s"] = round(time.time() - t0, 1)
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
def bb(path):
    p = stage.GetPrimAtPath(path)
    if not p: return None
    r = cache.ComputeWorldBound(p).ComputeAlignedRange(); return [list(map(float, r.GetMin())), list(map(float, r.GetMax()))]
meas = {}
for p in Usd.PrimRange(stage.GetPrimAtPath("/World/XArmStation")):
    s = p.GetPath().pathString
    if s.endswith("/Table/Top") or re.search(r"/Table/Leg\d$", s) or re.search(r"/(left|right)/link_base$", s):
        meas[s] = bb(s)
REP["measured"] = meas
top = [v for k, v in meas.items() if k.endswith("/Table/Top")]
REP["measured_top_z"] = round(top[0][1][2], 4) if top else None
bases = {k.split("/")[-2]: round(v[0][2], 4) for k, v in meas.items() if k.endswith("link_base") and v}
REP["measured_arm_base_min_z"] = bases
for pid in ("tray", "mug_1"):
    REP[f"{pid}_bbox"] = bb(f"/World/Props/{pid}")
save()
from isaacsim.core.utils.viewports import set_camera_view                       # noqa: E402
from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file  # noqa: E402
vp = get_active_viewport()
def shot(name, eye, target, ceiling=True, settle=120):
    c = stage.GetPrimAtPath("/World/Room/Ceiling")
    if c: UsdGeom.Imageable(c).MakeVisible() if ceiling else UsdGeom.Imageable(c).MakeInvisible()
    set_camera_view(eye=np.array(eye, float), target=np.array(target, float), camera_prim_path="/OmniverseKit_Persp")
    pump(settle); f = OUT / f"{name}.png"; capture_viewport_to_file(vp, str(f)); pump(30)
    REP.setdefault("shots", []).append({"name": name, "file": str(f), "eye": eye, "target": target}); save()
sx, sy = lay["xarm_station"]["pos"]; t = float(setup["table"]["top_height"]); edge = sy - setup["table"]["size"][1] / 2
shot("station_wide", (sx - 1.55, sy - 2.25, t + 1.15), (sx, sy, t - 0.15))
shot("station_operator_view", (sx + 0.55, sy - 1.55, t + 0.85), (sx, sy, t))
shot("south_edge_closeup", (sx - 0.35, edge - 0.85, t + 0.12), (sx - 0.1, edge, t - 0.05))
shot("toe_space_under_south_edge", (sx, edge - 1.05, 0.32), (sx, edge + 0.3, 0.30))
shot("toe_space_low_side", (sx - 1.35, edge - 0.55, 0.40), (sx - 0.2, edge + 0.15, 0.32))
REP["done"] = True; save(); app.close()
