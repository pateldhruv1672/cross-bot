"""Rear overhang of the xArm-7 base casting past the table back edge, from the casting-only USD geometry.

The earlier probe (check_station_reach.py base_offsets, report b783cc8: 18.1 mm) looked for `<arm>/link_base`, did not
find it, fell back to the arm ROOT prim and took the bounds of its non-link children (gripper, Looks, world,
root_joint), so its number was not the casting. This tool composes each arm exactly as scene.build does
(ARM_USD referenced at /World/<side>, translate base_xy + table top, orient yaw_deg) and measures ONLY the geometry
under the prim named `link_base` (visual and collision meshes reported separately), using the transformed mesh points
(tight, not a transformed AABB). Pure pxr, no Isaac needed:

    python tools/envs/measure_base_overhang.py [--out docs/assets/coffee_station/base_overhang.json]

Also reports, as an ANALYTIC estimate (not USD), where the UFactory mounting plate (185 x 136 mm, centred on the base)
would sit if it is rotated with the arm yaw vs axis-aligned: the plate is not part of the USD asset.
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom, Gf

ROOT = Path(__file__).resolve().parents[2]
ARM_USD = ROOT / "assets/ufactory/xarm7/xarm7.usd"
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=""); ap.add_argument("--setup", default=str(ROOT / "setup.json"))
a = ap.parse_args()
setup = json.loads(Path(a.setup).read_text())
top = float(setup["table"]["top_height"]); back = float(setup["table"]["size"][1]) / 2


def quat_from_yaw(deg):
    h = math.radians(deg) / 2; return (math.cos(h), 0.0, 0.0, math.sin(h))


stage = Usd.Stage.CreateInMemory(); UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
for side, cfg in setup["arms"].items():
    arm = stage.DefinePrim(f"/World/{side}", "Xform"); arm.GetReferences().AddReference(str(ARM_USD))
    xf = UsdGeom.Xformable(arm); xf.ClearXformOpOrder()
    bx, by = cfg["base_xy"]; ph = float(cfg.get("pedestal_height", 0.0))
    xf.AddTranslateOp().Set(Gf.Vec3d(bx, by, top + ph))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*quat_from_yaw(cfg["yaw_deg"])))
cache = UsdGeom.XformCache(Usd.TimeCode.Default())


def mesh_points_world(prim):
    pts = []
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Mesh):
            v = UsdGeom.Mesh(p).GetPointsAttr().Get()
            if v is None or len(v) == 0:
                continue
            M = np.array(cache.GetLocalToWorldTransform(p))      # row-vector convention
            P = np.c_[np.array(v, float), np.ones(len(v))] @ M
            pts.append((str(p.GetPath()), P[:, :3]))
        elif p.IsA(UsdGeom.Gprim) and not p.IsA(UsdGeom.Mesh):
            rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "proxy", "guide"]).ComputeWorldBound(p).ComputeAlignedRange()
            if not rng.IsEmpty():
                lo, hi = np.array(rng.GetMin()), np.array(rng.GetMax())
                pts.append((str(p.GetPath()) + " (gprim AABB)", np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])))
    return pts


rep = {"tool": "tools/envs/measure_base_overhang.py", "arm_usd": str(ARM_USD.relative_to(ROOT)), "table_back_edge_y_m": back,
       "table_top_z_m": top, "method": "max world y of transformed mesh points under the prim named link_base", "arms": {}}
for side, cfg in setup["arms"].items():
    root = stage.GetPrimAtPath(f"/World/{side}")
    lbs = [p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if p.GetName() == "link_base"]
    entry = {"base_xy": cfg["base_xy"], "yaw_deg": cfg["yaw_deg"], "link_base_prims": [str(p.GetPath()) for p in lbs]}
    if not lbs:
        entry["error"] = "no prim named link_base"; rep["arms"][side] = entry; continue
    groups = {}
    for lb in lbs:       # the frame prim world/link_base has no geometry; the casting meshes are world/visuals/link_base
        for path, P in mesh_points_world(lb):   # and world/collisions/link_base (instance proxies of /meshes/link_base*)
            key = "collision" if "/collisions/" in path else ("visual" if "/visuals/" in path else "other")
            groups.setdefault(key, []).append((path, P))
    for key, items in groups.items():
        P = np.vstack([p for _, p in items])
        ymax = float(P[:, 1].max()); imax = int(np.argmax(P[:, 1]))
        entry[key] = {"meshes": [r for r, _ in items], "n_points": int(len(P)),
                      "x_range_m": [round(float(P[:, 0].min()), 4), round(float(P[:, 0].max()), 4)],
                      "y_range_m": [round(float(P[:, 1].min()), 4), round(ymax, 4)],
                      "z_range_m": [round(float(P[:, 2].min()), 4), round(float(P[:, 2].max()), 4)],
                      "rearmost_point_m": [round(float(v), 4) for v in P[imax]],
                      "rear_overhang_past_back_edge_m": round(ymax - back, 4)}
        d = np.linalg.norm(P[:, :2] - np.asarray(cfg["base_xy"], float), axis=1)
        entry[key]["max_radius_from_base_axis_m"] = round(float(d.max()), 4)
        low = P[P[:, 2] < top + 0.02]       # footprint where it meets the table (lowest 2 cm)
        if len(low):
            entry[key]["footprint_lowest_2cm_y_max_m"] = round(float(low[:, 1].max()), 4)
            entry[key]["footprint_lowest_2cm_overhang_m"] = round(float(low[:, 1].max()) - back, 4)
        # transformed-AABB value (what a BBoxCache world bound reports) for comparison with tight points
        bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "proxy", "guide"])
        rngs = [bb.ComputeWorldBound(stage.GetPrimAtPath(pth)).ComputeAlignedRange() for pth, _ in items]
        entry[key]["transformed_aabb_overhang_m"] = round(max(float(r_.GetMax()[1]) for r_ in rngs) - back, 4)
    # analytic mounting plate (not in the USD): 185 x 136 mm, centred on the base, either axis-aligned or yawed with the arm
    hx, hy = 0.185 / 2, 0.136 / 2; th = math.radians(cfg["yaw_deg"])
    corners = np.array([[sx * hx, sy * hy] for sx in (-1, 1) for sy in (-1, 1)])
    Rz = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    by = cfg["base_xy"][1]
    entry["mounting_plate_analytic_not_usd"] = {
        "axis_aligned_136mm_along_y_back_edge_overhang_m": round(by + hy - back, 4),
        "rotated_with_arm_yaw_back_edge_overhang_m": round(by + float((corners @ Rz.T)[:, 1].max()) - back, 4),
        "note": "plate orientation on the real bench is unknown/unmeasured; the USD asset has no plate"}
    rep["arms"][side] = entry
print(json.dumps(rep, indent=1))
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
