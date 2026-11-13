"""Reset-only PhysX check of the under-spout cup spawn height (NO robot, NO motion command, fixture test).

QUEUED: run only after an Isaac slot is free and claimed (cross-bot/state/slots), one heavy Isaac at a time.

    ~/Dhruv/IsaacSim/python.sh tools/datagen/spawn_height_sim_check.py --headless --physics cpu --out runs/cup_spawn_height/sim_cpu_v1
    C:/isaac-sim/python.bat tools/datagen/spawn_height_sim_check.py --headless --physics gpu --out runs/cup_spawn_height/sim_gpu_v1

For representative layout poses (left nominal, left rotated, right mirrored, right rotated) x scales 0.75/0.80/0.85/0.90/1.00
x fills empty/half/full, one static machine per cup (each cell its own env root, 3 m apart; machine built by
coffee_station.build_magnifica with articulated=False: same D00154 convex-hull colliders, static Body) and the cup
released twice, in separate cells: LEGACY (spec drip-tray height, the recorded behaviour) and FIXED
(crossbot.datagen.spawn_height, 0.75 mm geometric clearance). Zero initial velocities in both. Physics scene as
scene.build (TGS, CCD, SETUP physics_hz) with the multitable CPU/GPU switch. Per cup: spawn pose, max rise in the first
0.1 s (rise > 0.2 mm = initial penetration of the COOKED hulls), settled xyz/tilt after 2 s, finite-difference speeds,
xy drift, outlet-axis offset, rejected spawns listed (never released). Labelled fixture evidence only.
"""
import argparse, json, math, os, sys, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--headless", action="store_true"); ap.add_argument("--out", required=True)
ap.add_argument("--physics", choices=["gpu", "cpu"], default="cpu")
ap.add_argument("--scales", default="0.75,0.80,0.85,0.90,1.00"); ap.add_argument("--settle-s", type=float, default=2.0)
ap.add_argument("--layouts", default="L0,L1,R6")
ap.add_argument("--tray-support", choices=["native", "flat_v1"], default="native", help="crossbot.datagen.tray_support version (flat_v1 = approved engineered approximation)")
ap.add_argument("--jitter-mm", default="0,0", help="cup xy offset from cup_place in mm (preregistered cells only)")
a, _ = ap.parse_known_args()
import os as _os
_os.environ["CROSSBOT_TRAY_SUPPORT"] = a.tray_support          # read by coffee_station.build_magnifica
from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless, "width": 1280, "height": 720})
import numpy as np, omni.usd, omni.timeline
from pxr import Usd, UsdGeom, UsdPhysics, Gf, PhysxSchema
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "envs"), str(ROOT / "tools" / "datagen")]
import build_coffee_lab as bcl, coffee_station as cs, scene
import functools
bcl._asset_bounds = functools.lru_cache(maxsize=None)(bcl._asset_bounds)      # same file every cell: open its stage once
T0 = time.time()
def say(*m):
    print("SIMCHECK", round(time.time() - T0, 1), *m, flush=True)
from crossbot.datagen import multitable as MT, objects as OBJ, spawn_height as SH
from tools.datagen.spawn_height_report import layouts as all_layouts
OUT = Path(a.out).expanduser().resolve(); OUT.mkdir(parents=True, exist_ok=True)
omni.usd.get_context().new_stage(); app.update(); st = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
ps = UsdPhysics.Scene.Define(st, "/World/physicsScene"); ps.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); ps.CreateGravityMagnitudeAttr(9.81)
HZ = int(scene.SETUP["rates"]["physics_hz"])
px = PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim()); px.CreateTimeStepsPerSecondAttr(HZ); px.CreateEnableCCDAttr(True); px.CreateSolverTypeAttr("TGS")
if a.physics == "cpu":
    px.CreateEnableGPUDynamicsAttr().Set(False); px.CreateBroadphaseTypeAttr().Set("MBP")
else:                                   # explicit, not defaults: GPU dynamics + GPU broadphase, multitable's GPU capacities
    px.CreateEnableGPUDynamicsAttr().Set(True); px.CreateBroadphaseTypeAttr().Set("GPU")
    px.CreateGpuTotalAggregatePairsCapacityAttr().Set(1 << 15); px.CreateGpuFoundLostAggregatePairsCapacityAttr().Set(1 << 15)
    px.CreateGpuFoundLostPairsCapacityAttr().Set(1 << 20); px.CreateGpuMaxRigidContactCountAttr().Set(1 << 21); px.CreateGpuMaxRigidPatchCountAttr().Set(1 << 19)
mats = {k: bcl._material(st, k, c, 0.4) for k, c in (("silver", (0.74, 0.75, 0.77)), ("black", (0.03, 0.03, 0.035)), ("darkgrey", (0.16, 0.16, 0.17)), ("stand", (0.05, 0.05, 0.055)))}
want = [s.strip() for s in a.layouts.split(",") if s.strip()]
lays = [l for l in all_layouts() if l["id"] in want]
scales = [float(s) for s in a.scales.split(",") if s.strip()]
cells, k = [], 0
nested_roots = []
for lay in lays:
    geo = MT.table_geometry(*lay["pose"]); cp = geo["machine"]["features"]["cup_place"]
    for s in scales:
        for fill in ("empty", "half", "full"):
            blk = OBJ.asset_block("d00864_cup", fill, s)
            for mode in ("legacy", "fixed"):
                root = f"/World/env_{k:03d}"; off = np.array([3.0 * (k % 12), 3.0 * (k // 12), 0.0]); k += 1
                UsdGeom.Xform.Define(st, root); UsdGeom.Xformable(st.GetPrimAtPath(root)).AddTranslateOp().Set(Gf.Vec3d(*off))
                tb = UsdGeom.Cube.Define(st, root + "/Table"); tb.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(tb).SetScale(Gf.Vec3f(2.0, 1.2, 0.04))
                UsdGeom.XformCommonAPI(tb).SetTranslate(Gf.Vec3d(0, 0, geo["top"] - 0.02)); UsdPhysics.CollisionAPI.Apply(tb.GetPrim())
                h = UsdGeom.Xform.Define(st, root + "/Magnifica"); bcl._xf(h, (geo["machine"]["pos"][0], geo["machine"]["pos"][1], geo["top"]), float(geo["machine"]["facing"]) + 90.0)
                cs.build_magnifica(st, root + "/Magnifica/asset", mats, articulated=False)
                for pr in Usd.PrimRange(st.GetPrimAtPath(root + "/Magnifica")):       # nested SimReady articulation roots (as multitable)
                    if pr.HasAPI(UsdPhysics.ArticulationRootAPI):
                        pr.RemoveAPI(UsdPhysics.ArticulationRootAPI); nested_roots.append(str(pr.GetPath()))
                _jx, _jy = [float(v) / 1000 for v in a.jitter_mm.split(",")]
                o = {"id": "cup", "role": "target", "yaw_deg": 0.0, "pos": [cp[0] + _jx, cp[1] + _jy, cp[2]], "asset": blk}
                sc = {"objects": [o]}
                os.environ[SH.MODE_ENV] = "legacy" if mode == "legacy" else "collider"
                rec = SH.apply_under_spout_spawn(sc, st, root + "/Magnifica", cp, table_offset=off)
                cell = {"cell": k - 1, "root": root, "layout": lay["id"], "pose": lay["pose"], "scale": s, "fill": fill, "mode": mode,
                        "spawn_height": rec, "spawn_pos": o["pos"], "cup_place": cp, "offset": off.tolist()}
                if mode == "fixed" and not rec.get("ok"):
                    cell["released"] = False; cells.append(cell); say("cell", k - 1, lay["id"], s, fill, mode, "REJECTED", rec.get("reason")); continue      # invalid reset: never released
                p = st.DefinePrim(root + "/cup", "Xform"); p.GetReferences().AddReference(blk["usd"])
                p.GetVariantSets().GetVariantSet("fill").SetVariantSelection(fill)
                SH.author_reset_pose(st, root + "/cup", o["pos"], 0.0)          # parent env root already carries `off`
                wpos = SH.world_position(st, root + "/cup")
                own = SH.over_own_support(wpos, SH.near(SH.collision_shapes(st, root + "/Magnifica"), wpos[:2], 0.09))
                cell["world_spawn"] = wpos.round(6).tolist(); cell["world_spawn_err_mm"] = round(float(np.linalg.norm(wpos - (np.asarray(o["pos"]) + off))) * 1000, 4)
                cell["over_own_support"] = own
                if cell["world_spawn_err_mm"] > 0.01 or not own["ok"]:
                    raise SystemExit(f"cell {k - 1}: released cup not above its own cell's support: {cell['world_spawn']} {own}")
                SH.zero_velocities(p)
                cell["released"] = True; cells.append(cell)
                say("cell", k - 1, lay["id"], s, fill, mode, "ok" if rec.get("ok") else rec.get("reason"))
SCENES = SH.physics_scene_report(st, "/World/physicsScene")
say("physics scenes", len(SCENES["deactivated"]), "stray deactivated; active", SCENES["active_scenes"], "nested articulation roots removed", len(nested_roots))
if not SCENES["ok"]:
    raise SystemExit(f"expected exactly one active physics scene, got {SCENES['active_scenes']}")
for _ in range(10): app.update()
from omni.physx import get_physx_interface
PX = get_physx_interface()
tl = omni.timeline.get_timeline_interface(); tl.play(); app.update()
live = [c for c in cells if c["released"]]
def pose(c):
    t = PX.get_rigidbody_transformation(c["root"] + "/cup"); x, y, z, w = t["rotation"]
    return np.asarray(t["position"], float) - np.asarray(c["offset"]), [w, x, y, z]
for c in live:
    p0 = pose(c)[0]
    c["spawn_readback_err_mm"] = round(float(np.linalg.norm(p0 - np.asarray(c["spawn_pos"]))) * 1000, 3)
    c["_z0"] = p0[2]; c["_zmax"] = c["_z0"]; c["_hist"] = []
n = int(a.settle_s * HZ)
from isaacsim.core.simulation_manager import SimulationManager
say("stepping", n, "physics steps (SimulationManager.step, no render)", len(live), "released cups")
for i in range(n):
    SimulationManager.step(steps=1)
    if i % 60 == 0:
        say("step", i)
    for c in live:
        p, q = pose(c)
        if i < int(0.1 * HZ):
            c["_zmax"] = max(c["_zmax"], p[2])
        if i >= n - 3:
            c["_hist"].append((p, q))
for c in live:
    (p1, q1), (p2, q2) = c["_hist"][-2], c["_hist"][-1]
    dt = 1.0 / HZ
    c.update({"rise_first_0p1s_mm": round((c["_zmax"] - c["spawn_pos"][2]) * 1000, 3), "initial_penetration_detected": bool(c["_zmax"] - c["spawn_pos"][2] > 0.0002),
              "settled_xyz": [round(float(v), 5) for v in p2], "settled_tilt_deg": round(SH.tilt_deg(q2), 3),
              "dz_spawn_to_settled_mm": round((p2[2] - c["spawn_pos"][2]) * 1000, 3),
              "xy_drift_mm": round(float(np.linalg.norm(p2[:2] - np.asarray(c["spawn_pos"][:2]))) * 1000, 3),
              "outlet_axis_offset_mm": round(float(np.linalg.norm(p2[:2] - np.asarray(c["cup_place"][:2]))) * 1000, 3),
              "settle_speed_mps": round(float(np.linalg.norm(p2 - p1)) / dt, 6),
              "settle_ang_speed_dps": round(math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(q1, q2)))))) / dt, 4)})
    for kk in ("_z0", "_zmax", "_hist"):
        c.pop(kk, None)
tl.stop()
cup_prim = st.GetPrimAtPath(live[0]["root"] + "/cup") if live else None
offs = {}
if cup_prim is not None:
    for pr in Usd.PrimRange(cup_prim):
        if pr.HasAPI(UsdPhysics.CollisionAPI):
            api = PhysxSchema.PhysxCollisionAPI(pr)
            offs = {"cup_restOffset_attr": str(api.GetRestOffsetAttr().Get()), "cup_contactOffset_attr": str(api.GetContactOffsetAttr().Get())}; break
import subprocess
head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
eff = {n: (lambda at: None if at is None or not at.IsValid() else str(at.Get()))(px.GetPrim().GetAttribute(n)) for n in (
    "physxScene:enableGPUDynamics", "physxScene:broadphaseType", "physxScene:timeStepsPerSecond", "physxScene:enableCCD", "physxScene:solverType",
    "physxScene:gpuTotalAggregatePairsCapacity", "physxScene:gpuMaxRigidContactCount")}
rep = {"tray_support": a.tray_support, "jitter_mm": a.jitter_mm, "physics_scene_effective_attrs": eff, "physics_scenes": {**SCENES, "deactivated_count": len(SCENES["deactivated"])}, "nested_articulation_roots_removed": len(nested_roots),
       "machine_build": "coffee_station.build_magnifica(articulated=False): static D00154 convex-hull colliders (collector: same hulls on a fixed articulation link)",
       "stepping": "SimulationManager.step(steps=1) per physics step (physics only, no render)", "label": "reset-only fixture check; no robot, no motion command; static machine colliders (articulated=False)",
       "physics_backend": f"PhysX {'CPU dynamics, MBP broadphase' if a.physics == 'cpu' else 'GPU dynamics, GPU broadphase (explicit)'}, TGS, CCD, {HZ} Hz", "repo_head": head,
       "offset_attrs_on_cup": offs, "cells": cells}
(OUT / "sim_check.json").write_text(json.dumps(rep, indent=1, default=float))
print("SIMCHECK done", len(cells), "cells", len(live), "released", flush=True)
app.close()
