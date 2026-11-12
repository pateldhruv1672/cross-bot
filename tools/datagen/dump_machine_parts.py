"""Dump per-mesh AABBs of the espresso stand-in (D00154) for the planner collision model
(configs/datagen/machine_collision_D00154.json). Run with Isaac python from the repo root."""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.getcwd(); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools", "envs"))
try:
    from pxr import Usd, UsdGeom
except ImportError:
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})
    from pxr import Usd, UsdGeom
import coffee_layout as cl, build_coffee_lab as b
lay = cl.load(); f = b._asset_file(lay, "espresso_visual"); print("FILE", f)
st = Usd.Stage.Open(str(f)); cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
out = []
for p in st.Traverse():
    if p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Gprim):
        bb = cache.ComputeWorldBound(p).ComputeAlignedRange()
        if bb.IsEmpty(): continue
        lo, hi = bb.GetMin(), bb.GetMax()
        out.append({"path": str(p.GetPath()), "lo": [round(v, 4) for v in lo], "hi": [round(v, 4) for v in hi], "purpose": UsdGeom.Imageable(p).ComputePurpose()})
print("PARTS", json.dumps(out[:200]))
print("MPU", UsdGeom.GetStageMetersPerUnit(st), "UP", UsdGeom.GetStageUpAxis(st))
