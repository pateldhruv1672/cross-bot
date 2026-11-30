"""Multi-table concurrent coffee-station data generation: N copies of the xArm station in ONE Isaac window.

Each table i is the unchanged single-station scene (scene.py cell, D00154 machine, bird-eye stand, 3 D435i rigs) built
under /World/envs/env_<i> with a world offset and its own coffee-machine pose (docs/assets/multitable/layouts_v1.json,
selected from a planner reach precheck: tools/datagen/multitable_precheck.py). All experts are the reviewed experts of
tools/datagen/collect.py, imported (CROSSBOT_MULTITABLE=1) rather than copied. They run concurrently as greenlets under
a cooperative scheduler: Episode.step() applies that table's joint targets and yields; the scheduler then does ONE
SimulationManager.step for all tables and, on 15 Hz record ticks, ONE RenderingManager.render; every table then records
its own frame (per-table EpisodeWriter, ButtonPanel, rigs). Before resuming table i the scheduler installs table i's
context (geo, CoffeeStationTask, arms, rigs, offset) into collect's module globals, so all expert code runs unchanged in
the table-local station frame (planner targets, obstacles, button features, object poses and T_world_cam are table-local;
the offset is in meta). Planner calls block the whole simulation (sim time pauses), so concurrency never changes the
physics an expert sees.

    ./isaac.sh tools/datagen/multitable.py --stage build --tables 8 --port 18751 --out ~/Dhruv/data/multitable/build_v1
    ./isaac.sh tools/datagen/multitable.py --stage batch --tables 8 --batches 1 --port 18751 --out ~/Dhruv/data/multitable/batch_v1
"""
import argparse, json, math, os, subprocess, sys, time, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["build", "batch"], required=True)
ap.add_argument("--tables", type=int, default=8); ap.add_argument("--batches", type=int, default=1); ap.add_argument("--start-batch", type=int, default=0)
ap.add_argument("--layouts", default="docs/assets/multitable/layouts_v1.json", help="comma list of layout files; tables take the first N layouts in order")
ap.add_argument("--index-base", type=int, default=7000, help="job index = base + 16*batch + table (distinct per run family so seeds/names do not repeat)")
ap.add_argument("--out", required=True); ap.add_argument("--port", type=int, default=18751); ap.add_argument("--planner-host", default="127.0.0.1")
ap.add_argument("--headless", action="store_true"); ap.add_argument("--hold-s", type=float, default=0.0, help="keep the window open after the stage")
ap.add_argument("--no-record", action="store_true"); ap.add_argument("--min-avail-gib", type=float, default=4.0)
ap.add_argument("--max-ticks", type=int, default=120 * 600, help="per batch (sim 10 min)")
ap.add_argument("--physics", choices=["gpu", "cpu"], default="cpu", help="cpu: PhysX CPU dynamics + MBP broadphase (build_v2: GPU simulate() hung after 33 steps with 8 tables)")
ap.add_argument("--broadphase", default="MBP", help="CPU physics broadphase: MBP|SAP")
ap.add_argument("--planner-timeout-s", type=float, default=180.0, help="a planner reply slower than this aborts the run (run_v4 batch 6: :18751 hung, reply never came)")
ap.add_argument("--table-plan", default="", help="explicit per-table plan JSON (layout, task, variant, index, fill, scale, baseline); runs ONE batch")
ap.add_argument("--no-partitions", action="store_true", help="omit the visual-only walls between table cells")
ap.add_argument("--no-rigs", action="store_true", help="diagnostic only: build without the D435i rigs (never for recording)")
ap.add_argument("--policy-config", default="", help="closed-loop eval: run a trained policy (tools/eval/policy_client.py) instead of the scripted expert")
ap.add_argument("--harness-config", default="", help="North Star harness (tools/eval/northstar/harness.py): plan rows with role real/imagination")
a, _ = ap.parse_known_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless, "width": 1600, "height": 900})
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "envs"), str(ROOT / "tools" / "datagen")]
deps = Path.home() / "Dhruv/envs/multitable_deps"
if deps.exists():
    sys.path.insert(0, str(deps))
import greenlet
import numpy as np, omni.usd, omni.timeline
from pxr import Gf, UsdGeom
os.environ["CROSSBOT_MULTITABLE"] = "1"
import collect as CL                                   # experts, Episode, episode_meta (no stage built in MULTI mode)
import scene, controller as C
import coffee_station as cs
from d435i_rig import D435iRig
from envs.tasks.coffee_station_task import CoffeeStationTask
from crossbot.datagen import config, randomize, multitable as MT
from crossbot.datagen import objects as OBJ
from crossbot.datagen import lid as LIDM
from crossbot.hal.episode import EpisodeWriter
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.experimental.prims import Articulation, XformPrim

OUT = Path(a.out).expanduser().resolve(); OUT.mkdir(parents=True, exist_ok=True)


class PlannerTimeout(RuntimeError):
    pass
LOG = open(OUT / "run_log.jsonl", "a")
import faulthandler, signal
_STACKS = open(OUT / "stacks.txt", "a")
if hasattr(signal, "SIGUSR1"):        # POSIX only (the Windows laptop has no SIGUSR1)
    faulthandler.register(signal.SIGUSR1, file=_STACKS, all_threads=True)      # kill -USR1 <pid> dumps every Python stack


def log(kind, **kw):
    rec = {"t": round(time.time(), 3), "kind": kind, **kw}; LOG.write(json.dumps(rec, default=str) + "\n"); LOG.flush()
    print("MT", json.dumps(rec, default=str)[:1200], flush=True)


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()


CODE = {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")), "base": "coffee/cup-flow 1e7f80b (reviewed round-7 offline code)"}
SETUP_SHA_LF = MT.setup_sha_lf()


def meminfo():
    if not os.path.exists("/proc/meminfo"):      # Windows: same fields from psutil (system RAM; GPU memory is sampled by nvidia-smi)
        import psutil
        vm, sw = psutil.virtual_memory(), psutil.swap_memory(); g = 1024 ** 3
        return {"avail_gib": round(vm.available / g, 2), "used_gib": round((vm.total - vm.available) / g, 2), "swap_used_gib": round(sw.used / g, 2),
                "rss_gib": round(psutil.Process().memory_info().rss / g, 2)}
    d = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":"); d[k] = int(v.split()[0]) / 1048576
    rss = 0.0
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            rss = int(line.split()[1]) / 1048576
    return {"avail_gib": round(d["MemAvailable"], 2), "used_gib": round(d["MemTotal"] - d["MemAvailable"], 2), "swap_used_gib": round(d["SwapTotal"] - d["SwapFree"], 2), "rss_gib": round(rss, 2)}


def kit_log_path():
    try:
        import carb
        return carb.settings.get_settings().get("/log/file")
    except Exception:
        return None


ERR_PATTERNS = ("PhysX error", "out of memory", "OUT_OF_MEMORY", "VK_ERROR", "CUDA error", "cudaError", "device lost", "DEVICE_LOST", "Failed to allocate")


def scan_kit_log(path, start):
    """Lines matching GPU/render error patterns appended to the Kit log since byte offset `start`."""
    if not path or not os.path.exists(path):
        return start, ["kit log not found"]
    with open(path, "rb") as f:
        f.seek(start); data = f.read()
    hits = [l for l in data.decode("utf-8", "replace").splitlines() if any(p.lower() in l.lower() for p in ERR_PATTERNS)]
    return start + len(data), hits


# ------------------------------------------------------------------------------------------------ build
ALL_LAYOUTS = [l for f in a.layouts.split(",") for l in json.loads((ROOT / f).read_text())["layouts"]]
# NOT "--plan": collect.py's argparse (parsed again on import) would prefix-match it to --planner-host
PLAN = json.loads(Path(a.table_plan).expanduser().read_text()) if a.table_plan else None
if PLAN:                       # plan mode: tables and their layouts come from the plan (layouts may repeat across tables)
    by_id = {l["id"]: l for l in ALL_LAYOUTS}; a.tables = len(PLAN["tables"]); a.batches = 1
    layouts = [by_id[t["layout"]] for t in PLAN["tables"]]
else:
    layouts = ALL_LAYOUTS[: a.tables]
if len(layouts) < a.tables:
    raise SystemExit(f"only {len(layouts)} feasible layouts in {a.layouts}")
offsets = MT.offsets(a.tables)
cfg = CL.cfg
cfg["tasks"]["press_button"]["variants"].setdefault("ground_coffee", {"weight": 0.0, "machine_state": {"power": True}, "expect": {"ground_coffee": True}})
cfg["tasks"]["press_button"]["instructions"].setdefault("ground_coffee", ["press the ground coffee button", "select ground coffee on the coffee machine",
                                                                           "switch the machine to pre-ground coffee"])
stage = omni.usd.get_context().get_stage()
SETUP = scene.SETUP


class LocalArm(C.ArmController):
    """ArmController whose TCP pose is in the table's station frame (world minus the table offset)."""
    def __init__(self, art, g, off):
        super().__init__(art, g); self.off = np.asarray(off, float)

    def tcp_pose(self):
        t, q, p = super().tcp_pose(); return t - self.off, q, p - self.off


class Ctx:
    pass


ctxs = []
t_build = time.time()
for i in range(a.tables):
    lay = layouts[i]; off = np.array(offsets[i], float); root = f"/World/envs/env_{i}"
    env = UsdGeom.Xform.Define(stage, root); xf = UsdGeom.Xformable(env); xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, off)))
    geo = MT.table_geometry(*lay["pose"]); geo["stand"] = cs.stand_pose(SETUP)
    T = CoffeeStationTask(stage, root=root, offset=off, shared=(i == 0)); arms = T.build(geo)
    from crossbot.datagen import sim_fidelity as _SF
    SIM_FIDELITY = _SF.apply(stage, list(arms.values()))     # SIM-ONLY 64/4 solver iterations (labelled)
    # The pinned D00154 SimReady USD carries its own /World/physicsScene and an articulation root (/World/part_00); its
    # default prim is /World, so every referenced machine adds a second physics scene ("Physics scenes stepping is not
    # the same", GPU broadphase errors) and a nested articulation root inside the machine articulation. With 8 tables
    # that is 8 stray scenes. Deactivate the stray scenes and drop the nested roots (multitable only; logged in meta).
    from pxr import Usd, UsdPhysics
    stray = [p for p in Usd.PrimRange(stage.GetPrimAtPath(T.machine_path)) if p.IsA(UsdPhysics.Scene)]
    nested = [p for p in Usd.PrimRange(stage.GetPrimAtPath(T.machine_path)) if p.HasAPI(UsdPhysics.ArticulationRootAPI) and p.GetPath() != stage.GetPrimAtPath(T.machine_path + "/asset").GetPath()]
    for p in stray:
        p.SetActive(False)
    for p in nested:
        p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    ASSET_FIXES = {"deactivated_stray_physics_scenes": [str(p.GetPath()).replace(root, "<env>") for p in stray],
                   "removed_nested_articulation_roots": [str(p.GetPath()).replace(root, "<env>") for p in nested]}
    cps = scene.camera_poses(root)
    rigs = {} if a.no_rigs else {n: D435iRig(stage, f"{pp}/d435i_{n}", pos, q, fps=CL.REC_HZ, seed=1000 + 10 * i + k) for k, (n, (pp, pos, q)) in enumerate(cps.items())
            if not (PLAN and PLAN["tables"][i].get("role") == "imagination" and n != "bird_eye")}   # imagination tables (harness lookahead): bird-eye only; rigs carry no physics
    c = Ctx(); c.i = i; c.fix = (PLAN["tables"][i].get("fix") or {}) if PLAN else {}; c.fix_label = (PLAN["tables"][i].get("label") or "") if PLAN else ""; c.role = (PLAN["tables"][i].get("role") or "real") if PLAN else "real"; c.root = root; c.offset = off; c.layout = lay; c.geo = geo; c.T = T; c.arms = arms; c.rigs = rigs; c.sim_fidelity = SIM_FIDELITY
    c.rig_nominal = {n: (pos, q) for n, (pp, pos, q) in cps.items()}; c.S = randomize.SceneSampler(cfg, geo)
    c.make_ctl = (lambda o: (lambda path: LocalArm(Articulation(path), XformPrim(f"{path}/gripper/xarm_gripper_base_link"), o)))(off)
    ctxs.append(c)
# GPU broadphase capacities: 8 tables overflow the PhysX defaults (build_v1: totalAggregatePairsCapacity needed 1053,
# foundLostAggregatePairsCapacity 1420 -> "the simulation will miss interactions"). Raised with large headroom.
from pxr import PhysxSchema
_psa = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/physicsScene"))
PHYSX_GPU = {"gpuTotalAggregatePairsCapacity": 1 << 15, "gpuFoundLostAggregatePairsCapacity": 1 << 15, "gpuFoundLostPairsCapacity": 1 << 20,
             "gpuMaxRigidContactCount": 1 << 21, "gpuMaxRigidPatchCount": 1 << 19}
_psa.CreateGpuTotalAggregatePairsCapacityAttr().Set(PHYSX_GPU["gpuTotalAggregatePairsCapacity"])
_psa.CreateGpuFoundLostAggregatePairsCapacityAttr().Set(PHYSX_GPU["gpuFoundLostAggregatePairsCapacity"])
_psa.CreateGpuFoundLostPairsCapacityAttr().Set(PHYSX_GPU["gpuFoundLostPairsCapacity"])
_psa.CreateGpuMaxRigidContactCountAttr().Set(PHYSX_GPU["gpuMaxRigidContactCount"])
_psa.CreateGpuMaxRigidPatchCountAttr().Set(PHYSX_GPU["gpuMaxRigidPatchCount"])
if a.physics == "cpu":
    _psa.CreateEnableGPUDynamicsAttr().Set(False); _psa.CreateBroadphaseTypeAttr().Set(a.broadphase)
PHYSX_GPU["mode"] = a.physics; PHYSX_GPU["broadphase"] = a.broadphase if a.physics == "cpu" else "GPU"
# floor under all tables, overview camera for the window
span = np.ptp(np.array(offsets)[:, :2], axis=0) + np.array([4.0, 4.0])
UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/Floor")).SetScale(Gf.Vec3f(float(span[0]), float(span[1]), 0.02))
# Visual-only partitions between cells (no collider, no mass): run_v3 wrist views showed the NEIGHBOURING table's robots
# moving in the background. Walls at the grid mid-lines, 1.9 m tall, matte light grey.
PARTITIONS = None
if not a.no_partitions and a.tables > 1:
    offs = np.array(offsets); xs = sorted(set(offs[:, 0].tolist())); ys = sorted(set(offs[:, 1].tolist()))
    hx, hy = 1.3, 1.2; H_ = 1.9; walls = []
    X0, X1 = xs[0] - hx, xs[-1] + hx; Y0, Y1 = ys[0] - hy, ys[-1] + hy
    for k in range(len(xs) - 1):
        walls.append(("x", (xs[k] + xs[k + 1]) / 2, (Y0 + Y1) / 2, 0.02, Y1 - Y0))
    for k in range(len(ys) - 1):
        walls.append(("y", (X0 + X1) / 2, (ys[k] + ys[k + 1]) / 2, X1 - X0, 0.02))
    for n_, (ax, cx, cy, sx, sy) in enumerate(walls):
        w_ = UsdGeom.Cube.Define(stage, f"/World/Partitions/wall_{n_}"); w_.CreateSizeAttr(1.0)
        api_ = UsdGeom.XformCommonAPI(w_); api_.SetTranslate(Gf.Vec3d(float(cx), float(cy), H_ / 2)); api_.SetScale(Gf.Vec3f(float(sx), float(sy), H_))
        w_.CreateDisplayColorAttr([Gf.Vec3f(0.74, 0.74, 0.73)])
    PARTITIONS = {"height_m": H_, "rgb": [0.74, 0.74, 0.73], "walls": [[round(v, 3) if isinstance(v, float) else v for v in w] for w in walls], "collision": False}
cam = UsdGeom.Camera.Define(stage, "/World/OverviewCam"); cam.GetFocalLengthAttr().Set(16.0)
eye = np.array([0.0, -float(span[1]) / 2 - 2.2, 8.5]); look = np.array([0.0, 0.0, 0.9])
cxf = UsdGeom.Xformable(cam); cxf.ClearXformOpOrder(); cxf.AddTranslateOp().Set(Gf.Vec3d(*map(float, eye)))
cxf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*map(float, scene.look_quat(look - eye, [0, 0, 1]))))
vp = None
if not a.headless:
    try:
        from omni.kit.viewport.utility import get_active_viewport
        vp = get_active_viewport(); vp.camera_path = "/World/OverviewCam"
    except Exception as ex:
        log("viewport_error", error=repr(ex))
for _ in range(10):
    app.update()
log("built", asset_fixes=ASSET_FIXES, partitions=PARTITIONS, tables=a.tables, s=round(time.time() - t_build, 1), offsets=offsets, layouts=[l["id"] for l in layouts], code=CODE, mem=meminfo(),
    rigs=sum(len(c.rigs) for c in ctxs), render_cameras=3 * sum(len(c.rigs) for c in ctxs))

tl = omni.timeline.get_timeline_interface()
KIT_LOG = kit_log_path(); kit_off = os.path.getsize(KIT_LOG) if KIT_LOG and os.path.exists(KIT_LOG) else 0


SIZE_DEFAULTS = {k: getattr(CL, k) for k in ("ACFG", "HELD_LAYOUT", "LID_FRAME_BASE", "LIDDED_H", "LID_GRIP", "LID_SPHERE_LAYOUT", "LID_SEAT_PLANE_Z")}


def size_context(scale):
    """Collector globals for a D00864 size variant: asset config, held-cup and held-lid sphere models generated from the
    SCALED profile, lid frame base, lidded height, lid grip dims, seat plane. 1.00x = the collector's own defaults."""
    if scale is None or abs(float(scale) - 1.0) < 1e-9:
        return dict(SIZE_DEFAULTS, scale=1.0)
    from crossbot.datagen import held_spheres as HS_
    cfg = OBJ.asset_config("D00864", scale)
    return {"scale": float(scale), "ACFG": cfg, "HELD_LAYOUT": HS_.scaled_layout(SIZE_DEFAULTS["HELD_LAYOUT"], scale),
            "LID_FRAME_BASE": cfg["lid"]["flange_bottom_z_m"], "LIDDED_H": cfg["lid"]["top_z_m"], "LID_GRIP": cfg["lid_grip"],
            "LID_SPHERE_LAYOUT": HS_.scaled_layout(HS_.LID_LAYOUT, scale, HS_.LID_LAYOUT_LENGTH_KEYS),
            "LID_SEAT_PLANE_Z": LIDM.SEAT_PLANE_Z * float(scale)}


def install(c):
    CL.FIX = dict(getattr(c, "fix", None) or {})        # cup-rootcause-mt6: this table's fix knobs (empty = baseline)
    CL.geo, CL.S, CL.T, CL.arms, CL.rigs, CL.rig_nominal = c.geo, c.S, c.T, c.arms, c.rigs, c.rig_nominal
    CL.ENV_OFFSET = c.offset; CL._make_ctl = c.make_ctl
    for k, v in (getattr(c, "size", None) or dict(SIZE_DEFAULTS)).items():
        if k != "scale":
            setattr(CL, k, v)

SPAWN_LIFT_M = float(os.environ.get("MT_SPAWN_LIFT_M", "0.0"))      # diag: +6 mm made the slide worse (29/65 mm vs 15/20 mm)


def adjust_spout_cup(sc):
    """DISABLED by default (MT_SPOUT_ADJUST=1 to enable; diagnostic only). It was motivated by cups being pushed out of the
    slot, which turned out to be the PROCEDURAL proxy body (the D00154 mesh was not fetched on the Spark): with the real
    mesh the sampler pose is stable (<1 mm drift, diag_mesh_t2_cpu_adj0) and this adjustment THROWS the cup out
    (180/400 mm, diag_mesh_t2_cpu_adj1). Original note: CPU-PhysX spawn fix (multitable only; the sampler is unchanged). randomize.SceneSampler puts an under-spout D00864
    cup within 8 mm of the outlet FEATURE, which overlaps the machine body by ~4 mm (round 6: 'cup 3.9-4.2 mm into body
    block'); at reset PhysX pushes it out (diag: 28 mm on GPU, 94 mm on CPU in 2 s). Start such cups at the reviewed
    in-slot target instead (collect.spout_targets(profile=True): 14 mm out from the body, 4 mm away from the wand, the
    pose the to_spout expert places to), keeping the sampled jitter clipped to 4 mm. Logged in scene and meta.
    Needs the table's context installed."""
    tgt = next((o for o in sc.get("objects", []) if o.get("role") == "target" and (o.get("asset") or {}).get("part") == "cup"), None)
    if tgt is None or os.environ.get("MT_SPOUT_ADJUST", "0") != "1":     # OFF: see note above
        return None
    f = CL.geo["machine"]["features"]; sp = np.array(f["cup_place"][:2], float); z0 = float(f["cup_place"][2])
    if abs(float(tgt["pos"][2]) - z0) > 1e-6 or np.linalg.norm(np.asarray(tgt["pos"][:2], float) - sp) > 0.012:
        return None
    spot = CL.spout_targets(sp.tolist(), z0, np.zeros(3), np.array([1.0, 0.0, 0.0]), CL._machine_dir(), True, CL._wand_xy())[0]
    jit = np.asarray(tgt["pos"][:2], float) - sp; n = float(np.linalg.norm(jit))
    if n > 0.004:
        jit = jit * 0.004 / n
    new = [float(spot[0] + jit[0]), float(spot[1] + jit[1]), float(tgt["pos"][2]) + SPAWN_LIFT_M]
    rec = {"object": tgt["id"], "sampled": [round(float(v), 4) for v in tgt["pos"]], "start": [round(v, 4) for v in new],
           "rule": "under-spout cup start moved from the outlet feature to the reviewed in-slot target (spout_targets profile=True) + sampled jitter clipped to 4 mm, released SPAWN_LIFT_M above the spec drip-tray top (the D00154 mesh drip-tray hull sits above the spec height: diag cup rose 3.5 mm)",
           "spawn_lift_m": SPAWN_LIFT_M}
    tgt["pos"] = new; sc.setdefault("multitable_adjustments", []).append(rec)
    return rec


def spawn_fix(c, sc):
    """Collider-derived under-spout cup reset height (crossbot.datagen.spawn_height, reset only): replaces the spec
    drip-tray height by the D00864 collider base resting 0.75 mm above the highest point of the machine's support
    collider under its footprint; xy/yaw untouched. Call after fill/scale are final, before T.reset. Records
    sc['spawn_height']; ok=False is an INVALID RESET (logged, expert not run). CROSSBOT_SPAWN_HEIGHT=legacy keeps the
    spec height (pre-fix behaviour) but still records the geometry."""
    from crossbot.datagen import spawn_height as SH_
    try:
        rec = SH_.apply_under_spout_spawn(sc, c.T.stage, c.T.machine_path, CL.geo["machine"]["features"]["cup_place"], table_offset=c.offset)
    except Exception as e:                      # never silently fall back: an unverifiable reset is an invalid reset
        rec = {"ok": False, "reason": "exception: " + repr(e), "mode": os.environ.get(SH_.MODE_ENV, "collider")}; sc["spawn_height"] = rec
    if rec is not None:
        log("spawn_height", table=c.i, **{k: rec.get(k) for k in ("ok", "reason", "mode", "legacy_signed_gap_m", "spawn_base_z", "spawn_signed_gap_m",
                                                                  "delta_from_nominal_m", "active_supports", "support_surface", "solver_rest_separation_m",
                                                                  "expected_rest_tilt_deg", "active_supports_over_hull_vertex_limit", "applied_pos")})
    return rec


def cup_size_meta(c, sc, plan_row):
    """Per-episode size-variant record: scale, derived asset sha256 (cup + lid), payload mass/COM/inertia and fill volume,
    lid model, held-object sphere layouts actually used, and the matched-seed group / 1.00x baseline it pairs with."""
    cup = next((o for o in sc.get("objects", []) if (o.get("asset") or {}).get("part") == "cup" and o.get("role") == "target"), None)
    lid = next((o for o in sc.get("objects", []) if o.get("role") == "lid"), None)
    sz = c.size or {}
    if cup is None:
        return {"scale": c.scale, "note": "no D00864 cup in this scene"}
    a_ = cup["asset"]
    return {"scale": c.scale, "variant_explicit": True, "asset_config": a_.get("asset_config"), "cup_usd_sha256": a_.get("derived_usd_sha256"),
            "lid_usd_sha256": (lid or {}).get("asset", {}).get("derived_usd_sha256"), "fill": a_.get("fill"), "fill_volume_ml": a_.get("liquid_volume_ml"),
            "payload_mass_kg": a_.get("payload_mass_kg"), "payload_com_m": a_.get("payload_com_m"), "principal_inertia": a_.get("principal_inertia"),
            "dims_m": cup.get("dims"), "lid_model": (lid or {}).get("asset", {}).get("lid_model"), "lid_mass_kg": (lid or {}).get("asset", {}).get("mass_kg"),
            "held_cup_layout": sz.get("HELD_LAYOUT"), "held_lid_layout": sz.get("LID_SPHERE_LAYOUT") or "held_spheres.LID_LAYOUT (1.00x)",
            "lid_frame_base_m": sz.get("LID_FRAME_BASE"), "lidded_height_m": sz.get("LIDDED_H"),
            "matched_seed_group": (plan_row or {}).get("group"), "baseline_1x": (plan_row or {}).get("baseline"),
            "rules": "uniform scale about the cup base centre; scanned thicknesses scale, assumed 0.4 mm paper wall physical; full headspace s x 10 mm; shell mass = 1.00x areal density x scaled area; liquid 1000 kg/m3 quasi-static"}


def MT_sample(c, job):
    with MT.mirrored_lid_regions(c.geo):
        return c.S.sample(job)


def screenshot(name):
    p = OUT / name
    try:
        from omni.kit.viewport.utility import capture_viewport_to_file
        capture_viewport_to_file(vp, str(p))
        for _ in range(8):
            app.update()
    except Exception as ex:
        log("screenshot_error", error=repr(ex))
    try:          # the whole X display as a second, independent capture (Linux only)
        if os.name == "nt":
            raise OSError("no X display on Windows")
        subprocess.run(["bash", "-lc", f"DISPLAY=${{DISPLAY:-:1}} import -window root {OUT / ('x11_' + name)} 2>/dev/null || true"], timeout=30)
    except Exception:
        pass
    return str(p)


def home_all(eps):
    for ep in eps.values():
        for s in ep.ctl:
            c = ep.ctl[s]; full = c.q().copy(); full[c.arm_idx] = CL.HOME; full[c.grip_idx] = 0.0
            c.a.set_dof_positions(full.reshape(1, -1)); c.a.set_dof_position_targets(full.reshape(1, -1))


# ------------------------------------------------------------------------------------------------ stage 1: build check
if a.no_rigs and a.stage != "build":
    raise SystemExit("--no-rigs is a build diagnostic only")
if a.stage == "build":
    log("phase", name="reset_tables"); eps = {}
    for c in ctxs:
        install(c)
        sc = MT_sample(c, config.Job("press_button", "one_cup", 7000 + (0 if os.environ.get("MT_BUILD_SAME_SEED") else c.i), "train"))
        c.build_sc = sc if "error" not in sc else None
        _bs = [float(x) for x in os.environ.get("MT_BUILD_SCALES", "").split(",") if x.strip()]
        c.scale = _bs[c.i % len(_bs)] if _bs else 1.0; c.size = size_context(c.scale)
        if c.build_sc and abs(c.scale - 1.0) > 1e-9:          # spawn-drift check of the size variants (same seed per table)
            for o_ in sc["objects"]:
                if o_.get("family") in OBJ.ASSET_FAMILIES:
                    OBJ.set_scale(o_, c.scale)
        if c.build_sc:
            c.adjust = adjust_spout_cup(sc)
            spawn_fix(c, sc)
            c.T.reset(sc, {n: rg.path for n, rg in c.rigs.items()}, c.rig_nominal, lights=(c.i == 0))
    log("phase", name="play"); tl.play(); app.update(); app.update()
    log("phase", name="episodes")
    for c in ctxs:
        install(c); eps[c.i] = CL.Episode(config.Job("press_button", "power", 0, "train"), {"objects": [], "goal": {}}, None)
    home_all(eps); log("phase", name="home_set", mem=meminfo())
    step_ms, render_ms, fetch_ms, got = [], [], [], None
    for k in range(240):
        if k % 15 == 0:
            log("tick", k=k, last_step_ms=round(step_ms[-1], 1) if step_ms else None, last_render_ms=round(render_ms[-1], 1) if render_ms else None, mem=meminfo())
        for c in ctxs:
            for s, (q, g) in eps[c.i].tgt.items():
                eps[c.i].ctl[s].apply(q, g)
        t0 = time.perf_counter(); SimulationManager.step(steps=1); dt_ = (time.perf_counter() - t0) * 1e3
        step_ms.append(dt_)
        if k % CL.SUB == 0:
            t0 = time.perf_counter(); RenderingManager.render(); dt_ = (time.perf_counter() - t0) * 1e3
            render_ms.append(dt_)
            if k >= 120:
                t0 = time.perf_counter(); got = sum(rg.fetch() is not None for c in ctxs for rg in c.rigs.values()); fetch_ms.append((time.perf_counter() - t0) * 1e3)
    from omni.physx import get_physx_interface
    place = []
    for c in ctxs:
        install(c)
        mb = np.array(get_physx_interface().get_rigidbody_transformation(c.T.machine_path + "/asset/Body")["position"])
        tcp = {s: [round(float(v), 4) for v in eps[c.i].ctl[s].tcp_pose()[0]] for s in eps[c.i].ctl}
        cup = None
        if c.build_sc and c.build_sc["objects"]:
            o0 = c.build_sc["objects"][0]
            cup = {"id": o0["id"], "start": [round(v, 4) for v in o0["pos"]], "adjust": c.adjust, "physx_local": [round(v, 4) for v in c.T.body_pose(f"{c.T.task_path}/{o0['id']}")["pos"]]}
        place.append({"table": c.i, "scale": getattr(c, "scale", 1.0), "offset": c.offset.tolist(), "layout": c.layout["id"], "machine_body_local": (mb - c.offset).round(4).tolist(),
                      "machine_expected_xy_facing": [*c.geo["machine"]["pos"], c.geo["machine"]["facing"]], "tcp_local_at_home": tcp, "cup_local": cup,
                      "button_travel_mm": {b_: round(v * 1000, 2) for b_, v in c.T.button_travel().items()}})
    shot = screenshot("build_overview.png")
    kit_off, hits = scan_kit_log(KIT_LOG, kit_off)
    pct = lambda v, q: round(float(np.percentile(v, q)), 1) if v else None
    log("build_check", mem=meminfo(), physics_gpu_capacities=PHYSX_GPU, physics_step_ms={"p50": pct(step_ms[120:], 50), "p95": pct(step_ms[120:], 95), "first": [round(v, 1) for v in step_ms[:3]]},
        render_ms={"p50": pct(render_ms[8:], 50), "p95": pct(render_ms[8:], 95), "first": [round(v, 1) for v in render_ms[:3]], "n": len(render_ms)},
        fetch_all_rigs_ms={"p50": pct(fetch_ms, 50), "p95": pct(fetch_ms, 95)}, rigs_ready_last=got, placement=place, screenshot=shot, kit_log=KIT_LOG, kit_errors=hits[:20], kit_error_count=len(hits))
    t_end = time.time() + a.hold_s
    while time.time() < t_end:
        app.update()
    LOG.close(); os._exit(0)

# ------------------------------------------------------------------------------------------------ stage 2+: concurrent batches
SKILLS = [("press_button", "power"), ("press_button", "one_cup"), ("press_button", "two_cups"), ("press_button", "hot_water_steam"),
          ("press_button", "rinse"), ("press_button", "ground_coffee"), ("cup_place", "table_to_spout"), ("cup_place", "spout_to_handover"),
          ("cup_place", "handover_to_tray")]
SKILL_NAME = {"table_to_spout": "pick_cup + place_cup_under_outlet", "spout_to_handover": "remove_cup_from_machine + place_cup_on_handover_table",
              "handover_to_tray": "seat_lid (unilateral: cup NOT held by the other arm) + place_lidded_cup_in_tray"}
FILLS = ("empty", "half", "full")


def assignment(b, i):
    if PLAN:
        t = PLAN["tables"][i]; return t["task"], t["variant"], t.get("fill")
    task, var = SKILLS[(i + 8 * b) % len(SKILLS)]
    needs_cup = task == "cup_place" or cfg["tasks"][task]["variants"][var].get("needs_cup_under_spout")
    return task, var, (FILLS[(b + i) % 3] if needs_cup else None)


class MemoryPressure(RuntimeError):
    pass



def _load_policy():
    if not a.policy_config:
        return None
    sys.path.insert(0, str(ROOT / "tools" / "eval"))
    if json.load(open(a.policy_config)).get("runner") == "roboharness":     # RoboHarness baseline (crossbot/roboharness)
        from crossbot.roboharness.envs.coffee import CoffeeRoboHarnessRun
        return CoffeeRoboHarnessRun(a.policy_config)
    import policy_client
    return policy_client.PolicyRun(a.policy_config)


_POLICY = None
_HARNESS = None


def table_run(c, ep):
    try:
        wr, ep.w = ep.w, None
        ep.phase = "settle_start"; ep.step(30)
        cup0 = None
        if ep.obj_path and ep.sc["objects"][0].get("role") == "target":
            o0 = ep.sc["objects"][0]; bp = CL.T.body_pose(ep.obj_path); pz = bp["pos"]
            f = CL.geo["machine"]["features"]["cup_place"]
            cup0 = {"spawn": [round(float(v), 4) for v in o0["pos"]], "at_record_start": [round(float(v), 4) for v in pz],
                    "drift_xy_mm": round(float(np.linalg.norm(np.asarray(pz[:2]) - np.asarray(o0["pos"][:2]))) * 1000, 1),
                    "axis_to_outlet_mm": round(float(np.linalg.norm(np.asarray(pz[:2]) - np.asarray(f[:2]))) * 1000, 1)}
            cup0.update(settle_metrics(ep, o0, bp))
        shr = ep.sc.get("spawn_height")
        if shr is not None and not shr.get("ok", False):
            SCHED.switch("warm_done")
            return {"ok": False, "failure": "invalid_reset: spawn_height " + str(shr.get("reason")), "invalid_reset": True, "cup_start": cup0,
                    "note": "reset rejected before the expert ran; counted and logged, never dropped"}
        SCHED.switch("warm_done")
        ep.w = wr; t0 = time.time()
        global _POLICY, _HARNESS
        if a.policy_config and _POLICY is None:
            _POLICY = _load_policy()
        if a.harness_config and _HARNESS is None:
            sys.path.insert(0, str(ROOT / "tools" / "eval" / "northstar")); import harness as _H; _HARNESS = _H.HarnessRun(a.harness_config)
        try:
            if _HARNESS is not None:
                res = _HARNESS.imagine(c, ep) if c.role == "imagination" else _HARNESS.run(c, ep)
            else:
                res = _POLICY.run(ep) if _POLICY is not None else CL.run_expert(ep)
        except MemoryPressure:
            raise
        except Exception as e:
            res = {"ok": False, "failure": "exception: " + repr(e), "trace": traceback.format_exc()[-1500:]}
        res["wall_s"] = round(time.time() - t0, 1); res["cup_start"] = cup0
    except MemoryPressure as e:
        res = {"ok": False, "failure": "aborted: " + str(e), "aborted": True}
    return res


def settle_metrics(ep, o0, bp):
    """Reset-settle record (station frame): spawn->settled dz, tilt, and finite-difference speeds over the last two
    15 Hz track samples (if recorded during the settle). Labels/diagnostics only."""
    from crossbot.datagen import spawn_height as SH_
    out = {"settled_xyz": [round(float(v), 5) for v in bp["pos"]], "settled_tilt_deg": round(SH_.tilt_deg(bp["quat"]), 3),
           "dz_spawn_to_settled_mm": round((float(bp["pos"][2]) - float(o0["pos"][2])) * 1000, 2)}
    tr = [p for p in getattr(ep, "track", []) if p is not None]
    if len(tr) >= 2:
        dt = CL.SUB / CL.PHYS_HZ
        out["settle_speed_mps"] = round(float(np.linalg.norm(np.subtract(tr[-1]["pos"], tr[-2]["pos"]))) / dt, 5)
        q0, q1 = np.asarray(tr[-2]["quat"], float), np.asarray(tr[-1]["quat"], float)
        out["settle_ang_speed_dps"] = round(math.degrees(2 * math.acos(min(1.0, abs(float(q0 @ q1))))) / dt, 3)
    shr = ep.sc.get("spawn_height") or {}
    if shr:
        out["spawn_height"] = {k: shr.get(k) for k in ("ok", "mode", "legacy_signed_gap_m", "spawn_signed_gap_m", "required_origin_z_contact",
                                                        "solver_rest_separation_m", "support_surface", "expected_rest_tilt_deg")}
    return out


SCHED = greenlet.getcurrent()
ABORT = None
from crossbot.datagen.planner_client import Planner as _Planner


class TimedPlanner(_Planner):
    """Planner client whose replies time out. A late reply would desynchronise the single connection, so a timeout aborts
    the whole run (every table's next physics step raises); the planner service must then be restarted."""
    def call(self, op, **kw):
        global ABORT
        self.c.send({"op": op, **kw})
        if not self.c.poll(a.planner_timeout_s):
            ABORT = ABORT or f"planner timeout: no reply to {op} within {a.planner_timeout_s} s"
            raise PlannerTimeout(ABORT)
        out = self.c.recv()
        return out["result"] if set(out) <= {"result", "_s"} and "result" in out else out


try:
    CL.pl.c.close()
except Exception:
    pass
class _LazyPlanner:
    """CROSSBOT_LAZY_PLANNER=1: connect only on the first planner call (learned-only stages never call it; a call with the
    planner down then fails loudly at that point instead of at startup)."""
    def __init__(self, *ar): self._ar = ar; self._p = None
    def call(self, *ar, **kw): return self.__getattr__('call')(*ar, **kw)   # bound early by wrappers; connect on use
    def __getattr__(self, n):
        if self._p is None: self._p = TimedPlanner(*self._ar)
        return getattr(self._p, n)
CL.pl = _LazyPlanner(a.port, a.planner_host) if os.environ.get('CROSSBOT_LAZY_PLANNER') else TimedPlanner(a.port, a.planner_host)
_plain_call = CL.pl.call


def _retry_call(op, **kw):
    """chain1 (opt-in per-table knob FIX["plan_retry"] = N, default 0 = previous behaviour): cuRobo's planning is
    stochastic; a request that fails WITHOUT a reason (status None: no trajectory found, e.g. the slide-out of chain6
    that succeeded from the same kind of state in chain5) is sent again, unchanged, up to N times. Gate/clearance
    refusals carry a status text and are never retried; every returned plan passed the planner's own checks."""
    r = _plain_call(op, **kw); k = 0
    if op == "plan_pose" and isinstance(r, dict) and str(r.get("how") or "").startswith("plan_pose (unranked"):    # fixBuild3w
        CL._fallback("XARM-POSE-UNRANKED", "plan_pose", "no ranked IK solution plannable (%s); cuRobo plan_pose (inside the joint windows)" % str(r.get("ranked"))[:160])
    n = int((getattr(CL, "FIX", None) or {}).get("plan_retry", 0) or 0) if op in ("plan_waypoints", "plan_pose", "plan_grasp") else 0
    while k < n and isinstance(r, dict) and not r.get("success") and str(r.get("status") or r.get("error") or "none").lower() == "none" and not ABORT:
        r = _plain_call(op, **kw); k += 1
    if k and isinstance(r, dict):
        r["plan_retries"] = k; RETRIES.append({"op": op, "retries": k, "ok": bool(r.get("success"))})
    return r


RETRIES = []
CL.pl.call = _retry_call


def _mt_yield():
    SCHED.switch("step")
    if ABORT:                 # raised at the expert's next physics step; experts that swallow it re-raise on their next step
        raise MemoryPressure(ABORT)


CL._MT_YIELD = _mt_yield
stop_reason = None
for b in ([int(PLAN["batch"])] if PLAN else range(a.start_batch, a.start_batch + a.batches)):
    if stop_reason:
        break
    bdir = OUT / f"batch_{b:03d}"; bdir.mkdir(exist_ok=True)
    tl.stop(); app.update()
    scs, jobs, fills = {}, {}, {}
    for c in ctxs:
        install(c)
        task, var, fill = assignment(b, c.i); idx = PLAN["tables"][c.i]["index"] if PLAN else a.index_base + 16 * b + c.i
        c.scale = float(PLAN["tables"][c.i].get("scale", 1.0)) if PLAN else 1.0; c.size = size_context(c.scale); install(c)
        j = config.Job(task, var, idx, config.split_of(task, var, idx, cfg["splits"])); sc = MT_sample(c, j)
        if "error" in sc:
            log("sampler_error", table=c.i, job=j.name, error=sc["error"]); continue
        if CL.a.open_cup:      # lid parked: no staged lid in the scene (same rule as collect._main)
            sc["objects"] = [o_ for o_ in sc["objects"] if o_.get("role") != "lid"]; sc.pop("lid", None); sc["open_cup"] = True
        if var == "make_coffee" and not fill and sc["objects"] and (sc["objects"][0].get("asset") or {}).get("part") == "cup":
            OBJ.set_fill(sc["objects"][0], "dynamic")      # starts empty, fills while the machine brews (same rule as collect._main)
        adj = adjust_spout_cup(sc)
        if fill:
            for o_ in sc["objects"]:
                if (o_.get("asset") or {}).get("part") == "cup" and o_["role"] == "target":
                    OBJ.set_fill(o_, fill)
        if abs(c.scale - 1.0) > 1e-9:        # same seed/placement, size variant swapped in (cup AND lid, same factor)
            for o_ in sc["objects"]:
                if o_.get("family") in OBJ.ASSET_FAMILIES:
                    OBJ.set_scale(o_, c.scale)
        spawn_fix(c, sc)
        c.T.reset(sc, {n: rg.path for n, rg in c.rigs.items()}, c.rig_nominal, lights=False)
        if CL.FIDUCIALS:      # visual-only ArUco stickers (no physics); rebuilt every reset because reset() clears the task path
            from crossbot.perception import fiducials as FID
            _tr = (sc.get("fixtures") or {}).get("tray") or {}
            sc["fiducials"] = FID.add_tags(c.T.stage, c.T.task_path + "/fiducials", c.geo, sc, ROOT / "assets" / "fiducials",
                                           parent_prims={"tray": c.T.task_path + "/tray"} if _tr.get("model") == "g1_flat_tray" else None)
        scs[c.i], jobs[c.i], fills[c.i] = sc, j, fill
    lighting = scs[min(scs)]["lighting"]; ctxs[0].T.apply_lighting(lighting)      # ONE stage-wide light per batch
    if vp is not None:          # before play: tables reset, no physics stepped yet
        screenshot(f"overview_b{b:03d}_start.png")
    log("phase", name="batch_play", batch=b); tl.play(); app.update(); app.update()
    if CL.TAG_PREVIEW:     # fiducial preview: every table's rig frames + viewport shots, then stop (no expert, nothing recorded)
        CL.app, CL.stage = app, stage
        for _ in range(4):
            RenderingManager.render(); [rg.fetch() for c in ctxs for rg in c.rigs.values()]
        for c in ctxs:
            if c.i in scs:
                install(c); CL._tag_preview(Path(CL.TAG_PREVIEW) / f"t{c.i}__{jobs[c.i].name}", scs[c.i])
        log("tag_preview_done", batch=b); stop_reason = "tag preview"; break
    eps, gls, writers, results = {}, {}, {}, {}
    for c in ctxs:
        if c.i not in scs:
            continue
        install(c); j, sc = jobs[c.i], scs[c.i]
        meta = CL.episode_meta(j, 0, sc)
        held = j.task == "cup_place"
        meta.update({
            "multitable": {"table_id": c.i, "n_tables": a.tables, "batch": b, "env_root": c.root, "table_offset_world_m": c.offset.tolist(),
                           "frame_convention": "every pose, target, obstacle and T_world_cam in this episode is TABLE-LOCAL (station frame); world = local + table_offset_world_m (translation only)",
                           "layout_id": c.layout["id"], "machine_pose_local": {"x": c.layout["pose"][0], "y": c.layout["pose"][1], "facing_deg": c.layout["pose"][2]},
                           "layout_precheck": c.layout.get("precheck"), "scheduler": "cooperative greenlets: one physics step + one render per tick for all tables; planner calls pause sim time for every table",
                           "lighting_applied": lighting, "lighting_note": "stage-wide dome/key light shared by all tables: this batch applied table %d's draw; scene.lighting of other tables NOT applied" % min(scs),
                           "fill_override": fills[c.i], "rootcause_fix": {"label": c.fix_label, "knobs": c.fix}, "physx": PHYSX_GPU, "machine_asset_fixes": ASSET_FIXES, "sim_fidelity": getattr(c, "sim_fidelity", None), "cell_partitions": PARTITIONS, "spawn_adjustments": sc.get("multitable_adjustments", [])},
            "spawn_height": sc.get("spawn_height"),
            "tray_support": __import__("crossbot.datagen.tray_support", fromlist=["mode"]).mode(),
            "arm_roles": {"A": c.S.arm_a(), "B": "right" if c.S.arm_a() == "left" else "left", "rule": "A = arm nearest the control panel (SceneSampler.arm_a)"},
            "machine_side": c.layout.get("side", "left"), "mirrored_fixture_regions": c.geo.get("mirrored"),
            "cup_size": cup_size_meta(c, sc, PLAN["tables"][c.i] if PLAN else None),
            "table_id": c.i, "table_offset_world_m": c.offset.tolist(), "setup_sha256_lf": SETUP_SHA_LF, "code": CODE,
            "split_group": MT.split_group(j.seed, c.layout["id"]), "scene_seed": j.seed,
            "skill": {"task": j.task, "variant": j.variant, "name": SKILL_NAME.get(j.variant, "press_button(%s)" % j.variant) if j.task == "press_button" or j.variant in SKILL_NAME else j.variant},
            "privileged_fields": "object_pose, buttons, machine, lid pose, task-state fields are simulator ground truth: labels/verification only, never policy inputs",
        })
        if held:
            meta.update({"diagnostic": "held_object_pre_validation", "purpose": "diagnostic attempt: held-object planner fixes (1e7f80b) not yet validated in sim; no training claim",
                         "excluded_from_training": True})
        if j.variant == "handover_to_tray":
            meta["lid_mode"] = "unilateral lid seating by arm B, cup standing on the handover spot (NOT held by the other arm); a synchronized hold+lid expert does not exist at 1e7f80b"
        w = None if (a.no_record or getattr(c, "role", "real") == "imagination") else EpisodeWriter(str(bdir), f"t{c.i}__{j.name}", meta)
        ep = CL.Episode(j, sc, w); eps[c.i] = ep; writers[c.i] = w
        gls[c.i] = greenlet.greenlet(lambda c=c, ep=ep: table_run(c, ep), parent=SCHED)
    home_all(eps)
    log("batch_start", batch=b, tables={i: jobs[i].name for i in eps}, fills=fills, mem=meminfo())

    alive = set(gls); tick = 0; step_ms, render_ms, round_ms = [], [], []; flushed = False; mem_min = 1e9; t_batch = time.time(); abort_tick = None
    while alive:
        t_round = time.perf_counter(); vals = {}
        for i in sorted(alive):
            install(ctxs[i]); v = gls[i].switch()
            if gls[i].dead:
                results[i] = v; alive.discard(i)
            else:
                vals[i] = v
        round_ms.append((time.perf_counter() - t_round) * 1e3)
        if not vals:
            break
        if set(vals.values()) == {"warm_done"}:
            for _ in range(4):
                RenderingManager.render(); [rg.fetch() for i in vals for rg in ctxs[i].rigs.values()]
            flushed = True; continue
        if set(vals.values()) != {"step"}:
            raise RuntimeError(f"scheduler desync at tick {tick}: {vals}")
        t0 = time.perf_counter(); SimulationManager.step(steps=1); step_ms.append((time.perf_counter() - t0) * 1e3); tick += 1
        if tick % CL.SUB == 0 and any(eps[i].w is not None for i in vals):
            t0 = time.perf_counter(); RenderingManager.render(); render_ms.append((time.perf_counter() - t0) * 1e3)
        if tick % 120 == 0:
            m = meminfo(); mem_min = min(mem_min, m["avail_gib"])
            log("tick", batch=b, tick=tick, alive=sorted(alive), mem=m, render_ms_p50=round(float(np.median(render_ms[-32:])), 1) if render_ms else None,
                round_ms_p50=round(float(np.median(round_ms[-240:])), 1))
            if m["avail_gib"] < a.min_avail_gib:
                stop_reason = ABORT = f"memory pressure: {m['avail_gib']} GiB available < {a.min_avail_gib}"
        if ABORT and abort_tick is None:
            abort_tick = tick
        if ABORT and tick >= abort_tick + 1200 and alive:
            raise RuntimeError(f"tables {sorted(alive)} did not stop within 10 s sim after abort: {ABORT}")
        if tick >= a.max_ticks and alive and not ABORT:
            stop_reason = ABORT = f"batch exceeded {a.max_ticks} ticks"
    # finalize every table (same bookkeeping as collect._main)
    summary = []; tracking = 0
    for i in sorted(eps):
        install(ctxs[i]); ep, w, res = eps[i], writers[i], results.get(i) or {"ok": False, "failure": "no result"}
        res.update({"table": i, "role": getattr(ctxs[i], "role", "real"), "fix_label": ctxs[i].fix_label, "fix": ctxs[i].fix, "episode": jobs[i].name, "task": jobs[i].task, "variant": jobs[i].variant, "fill": fills[i], "layout": ctxs[i].layout["id"],
                    "sim_s": round(ep.k / CL.PHYS_HZ, 2), "frames": len(ep.track), "recorded": w is not None})
        res["held_cup_accel"] = ep.accel.summary(); res["grasp_diag"] = getattr(ep, "grasp_diag", None)
        res["machine_collision_model"] = (CL.W._mesh_parts() or {}).get("model_version", "aabb_v0"); res["plan_retries"] = list(RETRIES)
        if "TrackingError" in str(res.get("failure")) or "did not reach the end of the planned trajectory" in str(res.get("failure")):
            tracking += 1
        if w is not None:
            extra_man = {"serving": ep.serving} if ep.lid_path else None
            if ep.lid_path and ep.serving is None:
                extra_man = {"serving": LIDM.serving_manifest(False, {"reached_release": False, "lid_state": ep.lid_state})}
            man = w.close("success" if res["ok"] else "failure", success=res["ok"], failure_mode=res.get("failure"),
                          notes=json.dumps({k: v for k, v in res.items() if k != "trace"}, default=str)[:2000], extra_manifest=extra_man)
            res["bytes"] = man["total_bytes"]; res["dir"] = str(w.dir)
        summary.append(res); log("episode", **{k: v for k, v in res.items() if k != "trace"})
    pct = lambda v, q: round(float(np.percentile(v, q)), 1) if v else None
    kit_off, hits = scan_kit_log(KIT_LOG, kit_off)
    stats = {"batch": b, "ticks": tick, "sim_s": round(tick / CL.PHYS_HZ, 2), "wall_s": round(time.time() - t_batch, 1),
             "physics_step_ms": {"p50": pct(step_ms, 50), "p95": pct(step_ms, 95)}, "render_ms": {"p50": pct(render_ms, 50), "p95": pct(render_ms, 95), "n": len(render_ms)},
             "round_ms_incl_experts_record_planner": {"p50": pct(round_ms, 50), "p95": pct(round_ms, 95), "max": pct(round_ms, 100)},
             "mem_end": meminfo(), "mem_min_avail_gib": mem_min if mem_min < 1e9 else None, "kit_error_count": len(hits), "kit_errors": hits[:20],
             "ok": sum(1 for r in summary if r.get("ok")), "n": len(summary), "tracking_failures": tracking, "stop_reason": stop_reason}
    (bdir / "summary.json").write_text(json.dumps({"stats": stats, "episodes": summary}, indent=1, default=str))
    if vp is not None:          # after the results are final (app.update steps the playing timeline)
        screenshot(f"overview_b{b:03d}_end.png")
    log("batch_done", **stats)
    if ABORT:
        stop_reason = stop_reason or ABORT
    if hits:
        stop_reason = stop_reason or f"{len(hits)} GPU/render error lines in the Kit log"
    if tracking >= 2:
        stop_reason = stop_reason or f"tracking failures on {tracking} tables"
log("run_done", stop_reason=stop_reason)
tl.stop()
t_end = time.time() + a.hold_s
while time.time() < t_end:
    app.update()
LOG.close(); os._exit(0)
