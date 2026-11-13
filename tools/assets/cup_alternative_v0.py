"""V0 fixture check for the SimReady alternative open cup D00512 (NO robot, NO cuRobo, NO motion command).

Pre-registered in docs/assets/cup_alternatives/v0/PREREG.md (commit it BEFORE running). Same-run reference: D00864 1.00x
derived open cup. One physics backend per invocation (run CPU and GPU as separate labelled runs, one Isaac at a time):

    C:/isaac-sim/python.bat tools/assets/cup_alternative_v0.py --headless --physics cpu --out runs/cup_alternatives/v0_cpu
    C:/isaac-sim/python.bat tools/assets/cup_alternative_v0.py --headless --physics gpu --out runs/cup_alternatives/v0_gpu

Lessons applied from the spawn-height fixture (integration/cup-spawn-height 4e0fc03): every cell is its own env root and
poses are authored in the PARENT frame (no double env offset, world-position guard per cell); exactly ONE active physics
scene (the D00154 SimReady scenes and nested articulation roots are stripped and the active list is asserted); explicit
CPU/GPU PhysX flags with effective-attribute readback; per-cell own-support guard before release; zero initial velocity.

Cells: (a) stand on the table, D00512 and D00864 x empty/half/full; (b) stand on the D00154 drip tray at the outlet xy
(P0) and 14 mm out along the machine facing (P1, the collector's in-slot offset), D00512 and D00864 x fills; (c) open
interior probe: 10 mm-radius ball dropped on the axis of each empty cup on the table. Spawn heights are collider-derived
(crossbot.datagen.spawn_height.plan_spawn, 0.75 mm geometric clearance, each asset's own authored offsets); a rejected
spawn is recorded and never released. D00512 fills = quasi-static payload authored on its rigid body (mass, COM,
principal inertia + axes from configs/assets/d00512.json); D00864 fills = its derived 'fill' variant. Nothing tuned.
"""
import argparse, functools, hashlib, json, math, os, subprocess, sys, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--headless", action="store_true"); ap.add_argument("--out", required=True)
ap.add_argument("--physics", choices=["gpu", "cpu"], required=True); ap.add_argument("--settle-s", type=float, default=2.0)
ap.add_argument("--layout", default="L0")
a, _ = ap.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless, "width": 1280, "height": 720})
import numpy as np, omni.usd, omni.timeline
from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf, PhysxSchema
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "envs"), str(ROOT / "tools" / "datagen")]
import build_coffee_lab as bcl, coffee_station as cs, scene
bcl._asset_bounds = functools.lru_cache(maxsize=None)(bcl._asset_bounds)
from crossbot.datagen import multitable as MT, objects as OBJ, spawn_height as SH
T0 = time.time()
def say(*m): print("V0", round(time.time() - T0, 1), *m, flush=True)
OUT = Path(a.out).expanduser().resolve(); OUT.mkdir(parents=True, exist_ok=True)
CFG512 = OBJ.asset_config("D00512"); CFG864 = OBJ.asset_config("D00864")
USD512 = str(Path(CFG512["cache_dir"]) / "D00512" / "simready_usd" / "D00512.usd").replace("\\", "/")
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if sha(USD512) != CFG512["source_usd_sha256"]:
    raise SystemExit(f"D00512 root USD sha256 mismatch at {USD512}")
LAY = next(l for f in ("docs/assets/multitable/layouts_v1.json", "docs/assets/multitable/layouts_right_v1.json")
           for l in json.loads((ROOT / f).read_text())["layouts"] if l["id"] == a.layout)
GEO = MT.table_geometry(*LAY["pose"]); TOP = float(GEO["top"]); CP = list(GEO["machine"]["features"]["cup_place"])
fy = math.radians(float(GEO["machine"]["facing"])); FRONT = np.array([math.cos(fy), math.sin(fy)])
P1 = [CP[0] + 0.014 * FRONT[0], CP[1] + 0.014 * FRONT[1], CP[2]]

omni.usd.get_context().new_stage(); app.update(); st = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
ps = UsdPhysics.Scene.Define(st, "/World/physicsScene"); ps.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); ps.CreateGravityMagnitudeAttr(9.81)
HZ = int(scene.SETUP["rates"]["physics_hz"])
px = PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim()); px.CreateTimeStepsPerSecondAttr(HZ); px.CreateEnableCCDAttr(True); px.CreateSolverTypeAttr("TGS")
if a.physics == "cpu":
    px.CreateEnableGPUDynamicsAttr().Set(False); px.CreateBroadphaseTypeAttr().Set("MBP")
else:
    px.CreateEnableGPUDynamicsAttr().Set(True); px.CreateBroadphaseTypeAttr().Set("GPU")
    px.CreateGpuTotalAggregatePairsCapacityAttr().Set(1 << 15); px.CreateGpuFoundLostAggregatePairsCapacityAttr().Set(1 << 15)
    px.CreateGpuFoundLostPairsCapacityAttr().Set(1 << 20); px.CreateGpuMaxRigidContactCountAttr().Set(1 << 21); px.CreateGpuMaxRigidPatchCountAttr().Set(1 << 19)
mats = {k: bcl._material(st, k, c, 0.4) for k, c in (("silver", (0.74, 0.75, 0.77)), ("black", (0.03, 0.03, 0.035)), ("darkgrey", (0.16, 0.16, 0.17)), ("stand", (0.05, 0.05, 0.055)))}

def rigid_body(path):
    for p in Usd.PrimRange(st.GetPrimAtPath(path)):
        if p.HasAPI(UsdPhysics.RigidBodyAPI): return str(p.GetPath())
    raise SystemExit(f"no rigid body under {path}")

def set_payload_512(body, fv):
    m = UsdPhysics.MassAPI.Apply(st.GetPrimAtPath(body))
    w, x, y, z = fv["principal_axes_wxyz"]
    m.CreateMassAttr().Set(float(fv["payload_mass_kg"])); m.CreateCenterOfMassAttr().Set(Gf.Vec3f(*map(float, fv["payload_com_m"])))
    m.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*map(float, fv["principal_inertia"]))); m.CreatePrincipalAxesAttr().Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))

def reset_pose(path, local_pos):
    """SH.author_reset_pose semantics (parent frame, yaw 0), but the orient op keeps the precision an asset already
    authored: D00512's default prim carries an identity xformOp:orient of type quatf, and adding a double-precision
    orient op over it raises (V0 CPU attempt 1, 16:08 PT, before any physics step)."""
    prim = st.GetPrimAtPath(path); xf = UsdGeom.Xformable(prim); xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, local_pos)))
    at = prim.GetAttribute("xformOp:orient")
    if at and at.IsValid() and str(at.GetTypeName()) == "quatf":
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    else:
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))

cells, k, nested = [], 0, []
def new_cell(machine):
    global k
    root = f"/World/env_{k:03d}"; off = np.array([3.0 * (k % 8), 3.0 * (k // 8), 0.0]); k += 1
    UsdGeom.Xform.Define(st, root); UsdGeom.Xformable(st.GetPrimAtPath(root)).AddTranslateOp().Set(Gf.Vec3d(*off))
    tb = UsdGeom.Cube.Define(st, root + "/Table"); tb.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(tb).SetScale(Gf.Vec3f(2.0, 1.2, 0.04))
    UsdGeom.XformCommonAPI(tb).SetTranslate(Gf.Vec3d(0, 0, TOP - 0.02)); UsdPhysics.CollisionAPI.Apply(tb.GetPrim())
    if machine:
        h = UsdGeom.Xform.Define(st, root + "/Magnifica"); bcl._xf(h, (GEO["machine"]["pos"][0], GEO["machine"]["pos"][1], TOP), float(GEO["machine"]["facing"]) + 90.0)
        cs.build_magnifica(st, root + "/Magnifica/asset", mats, articulated=False)
        for pr in Usd.PrimRange(st.GetPrimAtPath(root + "/Magnifica")):
            if pr.HasAPI(UsdPhysics.ArticulationRootAPI): pr.RemoveAPI(UsdPhysics.ArticulationRootAPI); nested.append(str(pr.GetPath()))
    return root, off

def add_cup(root, off, asset, fill, xy, support_paths, tag):
    usd = USD512 if asset == "D00512" else OBJ.asset_block("d00864_cup", fill, 1.0)["usd"]
    obj = SH.object_shapes_from_usd(usd)
    sup = []
    for sp in support_paths: sup += SH.collision_shapes(st, sp, translate=off)
    sup = SH.near(sup, xy, 0.09)
    rec = SH.plan_spawn(obj, sup, xy, float(TOP if "table" in tag else CP[2]), clearance=SH.DEFAULT_CLEARANCE_M)
    cell = {"cell": int(root[-3:]), "root": root, "offset": off.tolist(), "asset": asset, "fill": fill, "kind": tag, "xy": [float(v) for v in xy],
            "spawn_plan": rec, "usd": usd}
    if not rec.get("ok"):
        cell["released"] = False; say("cell", cell["cell"], asset, fill, tag, "REJECTED", rec.get("reason")); return cell
    pos = [float(xy[0]), float(xy[1]), float(rec["spawn_base_z"])]
    p = st.DefinePrim(root + "/cup", "Xform"); p.GetReferences().AddReference(usd)
    if asset == "D00864": p.GetVariantSets().GetVariantSet("fill").SetVariantSelection(fill)
    reset_pose(root + "/cup", pos)
    body = rigid_body(root + "/cup"); cell["body"] = body
    if asset == "D00512" and fill != "empty": set_payload_512(body, CFG512["fill_variants"][fill])
    wpos = SH.world_position(st, root + "/cup"); allsup = []
    for sp in support_paths: allsup += SH.collision_shapes(st, sp)
    own = SH.over_own_support(wpos, SH.near(allsup, wpos[:2], 0.09))
    cell.update({"spawn_pos": pos, "world_spawn": wpos.round(6).tolist(), "world_spawn_err_mm": round(float(np.linalg.norm(wpos - (np.asarray(pos) + off))) * 1000, 4), "over_own_support": own})
    if cell["world_spawn_err_mm"] > 0.01 or not own["ok"]:
        raise SystemExit(f"cell {cell['cell']}: cup not above its own cell's support: {cell['world_spawn']} {own}")
    SH.zero_velocities(st.GetPrimAtPath(body)); cell["released"] = True
    expect = {"D00512": CFG512, "D00864": CFG864}[asset]["fill_variants"][fill]; cell["expected"] = expect
    say("cell", cell["cell"], asset, fill, tag, "released z", round(pos[2], 5)); return cell

TXY = [0.0, -0.30]          # table cells: well inside the 2.0 x 1.2 m table, no machine in these cells
for asset in ("D00512", "D00864"):
    for fill in ("empty", "half", "full"):
        r, o = new_cell(False); cells.append(add_cup(r, o, asset, fill, TXY, [r + "/Table"], "table"))
for asset in ("D00512", "D00864"):
    for fill in ("empty", "half", "full"):
        for name, pt in (("tray_P0_outlet", CP), ("tray_P1_14mm_out", P1)):
            r, o = new_cell(True); cells.append(add_cup(r, o, asset, fill, pt[:2], [r + "/Magnifica"], name))
probes = []
for asset in ("D00512", "D00864"):
    r, o = new_cell(False); c = add_cup(r, o, asset, "empty", TXY, [r + "/Table"], "table_probe"); cells.append(c)
    if c["released"]:
        H = CFG512["cup"]["h"] if asset == "D00512" else CFG864["cup"]["h"]
        b = UsdGeom.Sphere.Define(st, r + "/probe_ball"); b.CreateRadiusAttr(0.010)
        UsdGeom.XformCommonAPI(b).SetTranslate(Gf.Vec3d(TXY[0], TXY[1], c["spawn_pos"][2] + H + 0.060)); UsdPhysics.CollisionAPI.Apply(b.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(b.GetPrim()); UsdPhysics.MassAPI.Apply(b.GetPrim()).CreateMassAttr(0.005)
        probes.append((c, r + "/probe_ball", H))
SCENES = SH.physics_scene_report(st, "/World/physicsScene")
say("physics scenes active", SCENES["active_scenes"], "deactivated", len(SCENES["deactivated"]), "nested roots removed", len(nested))
if not SCENES["ok"]: raise SystemExit(f"expected exactly one active physics scene, got {SCENES['active_scenes']}")
for _ in range(10): app.update()
from omni.physx import get_physx_interface
PX = get_physx_interface()
tl = omni.timeline.get_timeline_interface(); tl.play(); app.update()
live = [c for c in cells if c["released"]]
def pose(path):
    t = PX.get_rigidbody_transformation(path); x, y, z, w = t["rotation"]
    return np.asarray(t["position"], float), [w, x, y, z]
# mass properties PhysX uses
mp_err = None
try:
    from omni.physx import get_physx_property_query_interface
    from omni.physx.bindings._physx import PhysxPropertyQueryMode
    from pxr import PhysicsSchemaTools
    sid = omni.usd.get_context().get_stage_id()
    for c in live:
        res = {}
        def cb(r, res=res): res.update({"mass": r.mass, "com": list(r.center_of_mass), "inertia": list(r.inertia), "result": str(r.result)})
        get_physx_property_query_interface().query_prim(stage_id=sid, query_mode=PhysxPropertyQueryMode.QUERY_RIGID_BODY_WITH_COLLIDERS,
                                                        prim_id=PhysicsSchemaTools.sdfPathToInt(Sdf.Path(c["body"])), rigid_body_fn=cb, timeout_ms=2000)
        p, q = pose(c["body"]); R = np.array(Gf.Matrix3d(Gf.Rotation(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))).GetTranspose())   # body->world (column vectors)
        ex = c["expected"]; rb = {"raw": res}
        if "mass" in res:
            com = np.asarray(res["com"], float)
            rb["mass_rel_err"] = abs(res["mass"] - ex["payload_mass_kg"]) / ex["payload_mass_kg"]
            rb["com_err_mm_if_world"] = round(float(np.linalg.norm(R.T @ (com - p) - np.asarray(ex["payload_com_m"]))) * 1000, 4)
            rb["com_err_mm_if_local"] = round(float(np.linalg.norm(com - np.asarray(ex["payload_com_m"]))) * 1000, 4)
            rb["inertia_rel_err_sorted"] = float(np.max(np.abs(np.sort(res["inertia"]) - np.sort(ex["principal_inertia"])) / np.sort(ex["principal_inertia"])))
        c["mass_readback"] = rb
except Exception as e:
    mp_err = repr(e)[:400]; say("mass query failed", mp_err)
for c in live:
    p0 = pose(c["body"])[0] - np.asarray(c["offset"]); c["_z0"] = p0[2]; c["_zmax"] = p0[2]; c["_hist"] = []
    c["spawn_readback_err_mm"] = round(float(np.linalg.norm(p0[:2] - np.asarray(c["spawn_pos"][:2]))) * 1000, 3)
n = int(a.settle_s * HZ)
from isaacsim.core.simulation_manager import SimulationManager
say("stepping", n, "physics steps", len(live), "released cups,", len(probes), "probe balls")
for i in range(n):
    SimulationManager.step(steps=1)
    for c in live:
        p, q = pose(c["body"]); p = p - np.asarray(c["offset"])
        if i < int(0.1 * HZ): c["_zmax"] = max(c["_zmax"], p[2])
        if i >= n - 3: c["_hist"].append((p, q))
for c in live:
    (p1, q1), (p2, q2) = c["_hist"][-2], c["_hist"][-1]; dt = 1.0 / HZ
    c.update({"rise_first_0p1s_mm": round((c["_zmax"] - c["_z0"]) * 1000, 3), "initial_penetration_detected": bool(c["_zmax"] - c["_z0"] > 0.0002),
              "settled_xyz": [round(float(v), 5) for v in p2], "settled_tilt_deg": round(SH.tilt_deg(q2), 3),
              "dz_spawn_to_settled_mm": round((p2[2] - c["spawn_pos"][2]) * 1000, 3),
              "xy_drift_mm": round(float(np.linalg.norm(p2[:2] - np.asarray(c["spawn_pos"][:2]))) * 1000, 3),
              "settle_speed_mps": round(float(np.linalg.norm(p2 - p1)) / dt, 6),
              "settle_ang_speed_dps": round(math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(q1, q2)))))) / dt, 4)})
    for kk in ("_z0", "_zmax", "_hist"): c.pop(kk, None)
probe_rep = []
for c, bp, H in probes:
    b = np.asarray(PX.get_rigidbody_transformation(bp)["position"], float) - np.asarray(c["offset"])
    cz = c["settled_xyz"][2]; cfg = CFG512 if c["asset"] == "D00512" else CFG864
    floor = (cfg.get("base_z_m", 0.0) + cfg["interior"]["floor_above_base_m"]) if c["asset"] == "D00512" else cfg["interior"]["floor_z_m"]
    probe_rep.append({"asset": c["asset"], "ball_center_above_cup_origin_mm": round((b[2] - cz) * 1000, 3), "expected_floor_plus_radius_mm": round((floor + 0.010) * 1000, 3),
                      "ball_xy_from_cup_axis_mm": round(float(np.linalg.norm(b[:2] - np.asarray(c["settled_xyz"][:2]))) * 1000, 3), "cup_height_mm": round(H * 1000, 2)})
tl.stop()
offs = {}
for asset in ("D00512", "D00864"):
    c = next((c for c in live if c["asset"] == asset), None)
    if c:
        for pr in Usd.PrimRange(st.GetPrimAtPath(c["root"] + "/cup")):
            if pr.HasAPI(UsdPhysics.CollisionAPI):
                api = PhysxSchema.PhysxCollisionAPI(pr); offs[asset] = {"restOffset": str(api.GetRestOffsetAttr().Get()), "contactOffset": str(api.GetContactOffsetAttr().Get())}; break
eff = {nm: (lambda at: None if at is None or not at.IsValid() else str(at.Get()))(px.GetPrim().GetAttribute(nm)) for nm in (
    "physxScene:enableGPUDynamics", "physxScene:broadphaseType", "physxScene:timeStepsPerSecond", "physxScene:enableCCD", "physxScene:solverType",
    "physxScene:gpuTotalAggregatePairsCapacity", "physxScene:gpuMaxRigidContactCount")}
try:
    import carb; cs_ = carb.settings.get_settings(); eff["carb:/physics/suppressReadback"] = str(cs_.get("/physics/suppressReadback")); eff["carb:/physics/cudaDevice"] = str(cs_.get("/physics/cudaDevice"))
except Exception as e: eff["carb_error"] = repr(e)[:120]
head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
rep = {"label": "V0 fixture check, no robot, no cuRobo, no motion command; static D00154 colliders (articulated=False)", "repo_head": head,
       "physics_backend": f"PhysX {'CPU dynamics, MBP broadphase' if a.physics == 'cpu' else 'GPU dynamics, GPU broadphase (explicit)'}, TGS, CCD, {HZ} Hz",
       "physics_scene_effective_attrs": eff, "physics_scenes": {**SCENES, "deactivated_count": len(SCENES["deactivated"])}, "nested_articulation_roots_removed": len(nested),
       "layout": LAY, "cup_place": CP, "p1_14mm_out": P1, "table_top": TOP, "d00512_usd": USD512, "d00512_sha256": sha(USD512),
       "offset_attrs_on_cups": offs, "mass_query_error": mp_err, "probe": probe_rep, "cells": cells, "wall_s": round(time.time() - T0, 1)}
(OUT / "v0.json").write_text(json.dumps(rep, indent=1, default=float))
print("V0 done", len(cells), "cells", len(live), "released", flush=True)
app.close()
