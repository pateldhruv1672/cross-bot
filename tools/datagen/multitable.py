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
ap.add_argument("--stage", choices=["build", "batch", "probe"], required=True)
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
# collector-throughput fixes (docs/assets/collector_throughput): every flag defaults to the unchanged behaviour
ap.add_argument("--job-list", default="", help="multi-generation job list JSON {layouts: [layout per table], generations: [[{task, variant, index, fill, scale} per table]]}: generation g of table i replaces assignment(g, i)")
ap.add_argument("--require-split", default="", help="refuse to start unless every job's split is this value (benchmarks: train)")
ap.add_argument("--pack", choices=["barrier", "continuous"], default="barrier", help="A: continuous = reset only a finished table and start its next generation at once (crossbot.datagen.packing)")
ap.add_argument("--light-epoch", type=int, default=1, help="A: generations per stage-wide lighting epoch in --pack continuous (1 = barrier lighting, 0 = one draw per run)")
ap.add_argument("--async-depth", action="store_true", help="B: D435i surrogate + alignment on per-rig worker threads (crossbot.datagen.async_record)")
ap.add_argument("--async-depth-queue", type=int, default=3, help="B: max frames in flight per rig and steps pending per episode writer (back-pressure)")
ap.add_argument("--drop-color-depth-annotator", action="store_true", help="C: no distance_to_image_plane annotator on the colour sensors (never read)")
ap.add_argument("--pause-finished-renders", action="store_true", help="C: barrier mode only: disable render-product updates of tables whose episode ended")
ap.add_argument("--enhanced-determinism", action="store_true", help="A support: PhysX scene enableEnhancedDeterminism (results independent of actors added elsewhere); a physics config change, recorded in meta")
ap.add_argument("--no-contact-log", action="store_true", help="press-qa-v1: do NOT record per-step PhysX robot contacts (episodes then fail the press content gate)")
ap.add_argument("--instrument", action="store_true", help="D: planner call log (op, status, _s, client wall, request bytes, table), record timing, table-busy fraction")
ap.add_argument("--probe", choices=["invariance", "render"], default="invariance", help="--stage probe: tools/datagen/multitable_probe.py")
ap.add_argument("--probe-reset", choices=["none", "table0", "views", "prims", "writes"], default="none"); ap.add_argument("--probe-ticks", type=int, default=600)
ap.add_argument("--probe-reset-tick", type=int, default=240); ap.add_argument("--probe-out", default="")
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
JOBS = json.loads(Path(a.job_list).expanduser().read_text()) if a.job_list else None
if JOBS and PLAN:
    raise SystemExit("--job-list and --table-plan are exclusive")
if a.pack == "continuous" and not a.no_contact_log and not a.no_record:
    raise SystemExit("press-qa-v1: the per-step contact log is wired into the barrier loop only; use --pack barrier or --no-contact-log")
if a.pack == "continuous" and PLAN:
    raise SystemExit("--pack continuous needs several generations (--batches or --job-list), not a one-batch --table-plan")
if a.pause_finished_renders and a.pack != "barrier":
    raise SystemExit("--pause-finished-renders is for barrier mode only")
if JOBS:                       # job-list mode: one layout per table for the whole run, one job per table per generation
    from crossbot.datagen import packing as PK_
    by_id = {l["id"]: l for l in ALL_LAYOUTS}; _errs = PK_.check_job_list(JOBS, set(by_id))
    if _errs:
        raise SystemExit(f"--job-list invalid: {_errs[:5]}")
    a.tables = len(JOBS["layouts"]); a.batches = len(JOBS["generations"]); a.start_batch = 0
    layouts = [by_id[l] for l in JOBS["layouts"]]
elif PLAN:                       # plan mode: tables and their layouts come from the plan (layouts may repeat across tables)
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
RIG_KW = {"color_depth": False} if a.drop_color_depth_annotator else {}      # C: unread annotator dropped (flag only)
t_build = time.time()
for i in range(a.tables):
    lay = layouts[i]; off = np.array(offsets[i], float); root = f"/World/envs/env_{i}"
    env = UsdGeom.Xform.Define(stage, root); xf = UsdGeom.Xformable(env); xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, off)))
    geo = MT.table_geometry(*lay["pose"]); geo["stand"] = cs.stand_pose(SETUP)
    T = CoffeeStationTask(stage, root=root, offset=off, shared=(i == 0)); arms = T.build(geo)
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
    rigs = {} if a.no_rigs else {n: D435iRig(stage, f"{pp}/d435i_{n}", pos, q, fps=CL.REC_HZ, seed=1000 + 10 * i + k, **RIG_KW) for k, (n, (pp, pos, q)) in enumerate(cps.items())}
    c = Ctx(); c.i = i; c.root = root; c.offset = off; c.layout = lay; c.geo = geo; c.T = T; c.arms = arms; c.rigs = rigs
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

# press-qa-v1 per-step robot contact log: PhysxContactReportAPI (threshold 0) on every rigid link of both arms of every
# table; polled after EVERY physics step, routed per table (crossbot.datagen.contact_log), written on record ticks.
from crossbot.datagen import contact_log as CLG
from crossbot.datasets import skills as SKD
CONTACT_ROUTER = None; CONTACT_INFO = None
if not a.no_contact_log and not a.no_record:
    from pxr import Usd as _Usd, UsdPhysics as _UP
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools as _PST
    _n_bodies = 0
    for c_ in ctxs:
        for _ap in c_.arms.values():
            for p_ in _Usd.PrimRange(stage.GetPrimAtPath(_ap)):
                if p_.HasAPI(_UP.RigidBodyAPI):
                    _api = PhysxSchema.PhysxContactReportAPI.Apply(p_); _api.CreateThresholdAttr().Set(0.0); _n_bodies += 1
    if _n_bodies == 0:
        raise SystemExit("contact log: no rigid arm links found under the arm roots")
    CONTACT_ROUTER = CLG.ContactRouter(); _CSI = get_physx_simulation_interface()
    ARM_ROOTS_LOCAL = {s: CLG.table_of(p)[1] for s, p in ctxs[0].arms.items()}
    CONTACT_INFO = {"version": CLG.VERSION, "bodies_with_contact_report": _n_bodies, "threshold": 0.0, "arm_roots_local": ARM_ROOTS_LOCAL,
                    "polled": "after every physics step; pairs summed per record interval (8 physics steps at 120 Hz / 15 Hz)",
                    "classes": "press_target | mount | self | scene are expected; any other kind is UNEXPECTED"}

    def poll_contacts():
        headers, data = _CSI.get_contact_report()
        for h in headers:
            imp = 0.0
            for k_ in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                v_ = data[k_].impulse; imp += math.sqrt(v_[0] * v_[0] + v_[1] * v_[1] + v_[2] * v_[2])
            CONTACT_ROUTER.add(str(_PST.intToSdfPath(h.actor0)), str(_PST.intToSdfPath(h.actor1)), imp)
        CONTACT_ROUTER.tick()

    def _contact_hook(ep):
        g = ep.sc.get("goal") or {}
        return CLG.step_record(CONTACT_ROUTER.drain(CUR["table"]), ARM_ROOTS_LOCAL, g.get("arm"), g.get("button") if g.get("type") == "press" else None)
    CL._CONTACT_HOOK = _contact_hook

_psa.CreateGpuFoundLostPairsCapacityAttr().Set(PHYSX_GPU["gpuFoundLostPairsCapacity"])
_psa.CreateGpuMaxRigidContactCountAttr().Set(PHYSX_GPU["gpuMaxRigidContactCount"])
_psa.CreateGpuMaxRigidPatchCountAttr().Set(PHYSX_GPU["gpuMaxRigidPatchCount"])
if a.physics == "cpu":
    _psa.CreateEnableGPUDynamicsAttr().Set(False); _psa.CreateBroadphaseTypeAttr().Set(a.broadphase)
PHYSX_GPU["mode"] = a.physics; PHYSX_GPU["broadphase"] = a.broadphase if a.physics == "cpu" else "GPU"
if a.enhanced_determinism:     # PhysX: without it, adding actors can change the numerics of unrelated actors (A probe seq_v1)
    _psa.CreateEnableEnhancedDeterminismAttr().Set(True); PHYSX_GPU["enhanced_determinism"] = True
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


CUR = {"table": None, "batch": None}          # D: which table's expert is running (planner call attribution)


def install(c):
    CUR["table"] = c.i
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
    try:          # the whole X display as a second, independent capture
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
    if JOBS:
        t = JOBS["generations"][b][i]; return t["task"], t["variant"], t.get("fill")
    task, var = SKILLS[(i + 8 * b) % len(SKILLS)]
    needs_cup = task == "cup_place" or cfg["tasks"][task]["variants"][var].get("needs_cup_under_spout")
    return task, var, (FILLS[(b + i) % 3] if needs_cup else None)


def job_for(b, i):
    """(task, variant, fill, index, scale) of batch/generation b on table i: the one job identity both --pack modes use."""
    task, var, fill = assignment(b, i)
    if PLAN:
        return task, var, fill, PLAN["tables"][i]["index"], float(PLAN["tables"][i].get("scale", 1.0))
    if JOBS:
        t = JOBS["generations"][b][i]; return task, var, fill, int(t["index"]), float(t.get("scale", 1.0))
    return task, var, fill, a.index_base + 16 * b + i, 1.0


GENS = [int(PLAN["batch"])] if PLAN else list(range(a.start_batch, a.start_batch + a.batches))
if a.require_split:            # refuse before anything is reset: benchmarks must never touch held-out seeds
    _want = SKD.normalize_split(a.require_split)       # layout-grouped policy: table i always runs layout i
    _bad = [(b, i, config.Job(*job_for(b, i)[:2], job_for(b, i)[3], "?").name) for b in GENS for i in range(a.tables)
            if SKD.layout_split(layouts[i]["id"]) != _want]
    if _bad:
        raise SystemExit(f"--require-split {a.require_split}: {len(_bad)} jobs are not in that split, e.g. {_bad[:3]}")


class MemoryPressure(RuntimeError):
    pass


def table_run(c, ep):
    try:
        wr, ep.w = ep.w, None
        ep.phase = "settle_start"; ep.step(30)
        cup0 = None
        if ep.obj_path and ep.sc["objects"][0].get("role") == "target":
            o0 = ep.sc["objects"][0]; pz = CL.T.body_pose(ep.obj_path)["pos"]
            f = CL.geo["machine"]["features"]["cup_place"]
            cup0 = {"spawn": [round(float(v), 4) for v in o0["pos"]], "at_record_start": [round(float(v), 4) for v in pz],
                    "drift_xy_mm": round(float(np.linalg.norm(np.asarray(pz[:2]) - np.asarray(o0["pos"][:2]))) * 1000, 1),
                    "axis_to_outlet_mm": round(float(np.linalg.norm(np.asarray(pz[:2]) - np.asarray(f[:2]))) * 1000, 1)}
        SCHED.switch("warm_done")
        ep.w = wr; t0 = time.time()
        try:
            res = CL.run_expert(ep)
        except MemoryPressure:
            raise
        except Exception as e:
            res = {"ok": False, "failure": "exception: " + repr(e), "trace": traceback.format_exc()[-1500:]}
        res["wall_s"] = round(time.time() - t0, 1); res["cup_start"] = cup0
    except MemoryPressure as e:
        res = {"ok": False, "failure": "aborted: " + str(e), "aborted": True}
    return res


SCHED = greenlet.getcurrent()
ABORT = None
from crossbot.datagen.planner_client import Planner as _Planner


class TimedPlanner(_Planner):
    """Planner client whose replies time out. A late reply would desynchronise the single connection, so a timeout aborts
    the whole run (every table's next physics step raises); the planner service must then be restarted."""
    def call(self, op, **kw):
        global ABORT
        if PLOG is not None:           # D: same wire bytes, plus op/status/_s/wall/request size/table per call
            out, rec = TP.instrumented_call(self.c, {"op": op, **kw}, a.planner_timeout_s, PLOG, CUR["table"], CUR["batch"])
            log_quiet("planner_call", **rec)
            if out is None:
                ABORT = ABORT or f"planner timeout: no reply to {op} within {a.planner_timeout_s} s"
                raise PlannerTimeout(ABORT)
            return out["result"] if set(out) <= {"result", "_s"} and "result" in out else out
        self.c.send({"op": op, **kw})
        if not self.c.poll(a.planner_timeout_s):
            ABORT = ABORT or f"planner timeout: no reply to {op} within {a.planner_timeout_s} s"
            raise PlannerTimeout(ABORT)
        out = self.c.recv()
        return out["result"] if set(out) <= {"result", "_s"} and "result" in out else out


from crossbot.datagen import throughput as TP
PLOG = TP.PlannerLog() if a.instrument else None
TIMER = TP.Timer()


def log_quiet(kind, **kw):
    LOG.write(json.dumps({"t": round(time.time(), 3), "kind": kind, **kw}, default=str) + "\n")


try:
    CL.pl.c.close()
except Exception:
    pass
CL.pl = TimedPlanner(a.port, a.planner_host)
if a.instrument:               # D: record() wall time (measurement only)
    _record0 = CL.Episode.record

    def _timed_record(self):
        t0 = time.perf_counter()
        try:
            return _record0(self)
        finally:
            TIMER.add("record_write" if self.w is not None else "record_bookkeeping", time.perf_counter() - t0)
    CL.Episode.record = _timed_record
RW = None
if a.async_depth:              # B: per-rig FIFO workers; record() submits, AsyncFrameWriter keeps step order
    from crossbot.datagen import async_record as AR
    RW = AR.RigWorkers(max_inflight=a.async_depth_queue)
    for c in ctxs:
        for n, rg in c.rigs.items():
            RW.register(rg, f"t{c.i}/{n}")
    CL._process_frame = RW.process_frame


def set_rig_updates(c, enabled):
    """C (barrier only): enable/disable the RTX render products of table c (replicator HydraTexture.set_updates_enabled)."""
    for rg in c.rigs.values():
        for s in rg.sensors.values():
            ht = getattr(getattr(s, "_hydra_texture", None), "hydra_texture", None)
            if ht is None or not hasattr(ht, "set_updates_enabled"):
                raise RuntimeError("render-product pause unsupported: CameraSensor._hydra_texture.hydra_texture.set_updates_enabled missing")
            ht.set_updates_enabled(bool(enabled))


if a.pause_finished_renders:
    set_rig_updates(ctxs[0], True)          # fails here, before any batch, if this Isaac build lacks the API


def _mt_yield():
    SCHED.switch("step")
    if ABORT:                 # raised at the expert's next physics step; experts that swallow it re-raise on their next step
        raise MemoryPressure(ABORT)


CL._MT_YIELD = _mt_yield


def prepare_table(c, b):
    """Sample and reset table c for batch/generation b (timeline stopped in barrier mode; playing for a packed refill).
    Returns (job, scene, fill) or None after a sampler error (the table then has no episode in b)."""
    install(c)
    task, var, fill, idx, scale = job_for(b, c.i)
    c.scale = scale; c.size = size_context(c.scale); install(c)
    # press-qa-v1: ONE split policy (configs/datasets/splits_v1.json): the machine layout decides train/heldout for every
    # skill; held-out layouts also get the sampler's held-out colours/families (job split "test"), so train never sees them
    j = config.Job(task, var, idx, "test" if SKD.layout_split(c.layout["id"]) == "heldout" else "train"); sc = MT_sample(c, j)
    if "error" in sc:
        log("sampler_error", table=c.i, job=j.name, error=sc["error"]); return None
    adjust_spout_cup(sc)
    if fill:
        for o_ in sc["objects"]:
            if (o_.get("asset") or {}).get("part") == "cup" and o_["role"] == "target":
                OBJ.set_fill(o_, fill)
    if abs(c.scale - 1.0) > 1e-9:        # same seed/placement, size variant swapped in (cup AND lid, same factor)
        for o_ in sc["objects"]:
            if o_.get("family") in OBJ.ASSET_FAMILIES:
                OBJ.set_scale(o_, c.scale)
    c.T.reset(sc, {n: rg.path for n, rg in c.rigs.items()}, c.rig_nominal, lights=False)
    return j, sc, fill


def start_episode(c, b, j, sc, fill, lighting, light_table, bdir, packing=None):
    """Episode meta + writer + Episode for table c (same meta in both --pack modes; packed mode adds `packing`)."""
    install(c)
    meta = CL.episode_meta(j, 0, sc)
    # press-qa-v1: scene.lighting = the lighting actually rendered (one stage-wide draw per batch/epoch); the table's own
    # sampled draw is kept as scene.lighting_sampled. Earlier recorders left the stale per-table draw in scene.lighting.
    meta["scene"] = dict(sc, lighting=lighting, lighting_sampled=sc.get("lighting"), lighting_applied_from_table=light_table)
    meta.update({"split": SKD.layout_split(c.layout["id"]), "split_policy": SKD.split_policy()["policy"], "split_job": j.split})
    if CONTACT_INFO is not None:
        meta["contact_log"] = CONTACT_INFO
    held = j.task == "cup_place"
    meta.update({
        "multitable": {"table_id": c.i, "n_tables": a.tables, "batch": b, "env_root": c.root, "table_offset_world_m": c.offset.tolist(),
                       "frame_convention": "every pose, target, obstacle and T_world_cam in this episode is TABLE-LOCAL (station frame); world = local + table_offset_world_m (translation only)",
                       "layout_id": c.layout["id"], "machine_pose_local": {"x": c.layout["pose"][0], "y": c.layout["pose"][1], "facing_deg": c.layout["pose"][2]},
                       "layout_precheck": c.layout.get("precheck"), "scheduler": "cooperative greenlets: one physics step + one render per tick for all tables; planner calls pause sim time for every table",
                       "lighting_applied": lighting, "lighting_note": "stage-wide dome/key light shared by all tables: this batch applied table %d's draw; scene.lighting of other tables NOT applied" % light_table,
                       "fill_override": fill, "physx": PHYSX_GPU, "machine_asset_fixes": ASSET_FIXES, "cell_partitions": PARTITIONS, "spawn_adjustments": sc.get("multitable_adjustments", [])},
        "arm_roles": {"A": c.S.arm_a(), "B": "right" if c.S.arm_a() == "left" else "left", "rule": "A = arm nearest the control panel (SceneSampler.arm_a)"},
        "machine_side": c.layout.get("side", "left"), "mirrored_fixture_regions": c.geo.get("mirrored"),
        "cup_size": cup_size_meta(c, sc, PLAN["tables"][c.i] if PLAN else None),
        "table_id": c.i, "table_offset_world_m": c.offset.tolist(), "setup_sha256_lf": SETUP_SHA_LF, "code": CODE,
        "split_group": f"layout:{c.layout['id']}", "scene_group": MT.split_group(j.seed, c.layout["id"]), "scene_seed": j.seed,
        "skill": {"task": j.task, "variant": j.variant, "name": SKILL_NAME.get(j.variant, "press_button(%s)" % j.variant) if j.task == "press_button" or j.variant in SKILL_NAME else j.variant},
        "privileged_fields": "object_pose, buttons, machine, lid pose, task-state fields are simulator ground truth: labels/verification only, never policy inputs",
    })
    if packing is not None:
        meta["multitable"]["packing"] = packing
    if THROUGHPUT_FLAGS:
        meta["multitable"]["collector_throughput_flags"] = THROUGHPUT_FLAGS
    if held:
        meta.update({"diagnostic": "held_object_pre_validation", "purpose": "diagnostic attempt: held-object planner fixes (1e7f80b) not yet validated in sim; no training claim",
                     "excluded_from_training": True})
    if j.variant == "handover_to_tray":
        meta["lid_mode"] = "unilateral lid seating by arm B, cup standing on the handover spot (NOT held by the other arm); a synchronized hold+lid expert does not exist at 1e7f80b"
    w = None if a.no_record else EpisodeWriter(str(bdir), f"t{c.i}__{j.name}", meta)
    if w is not None and RW is not None:
        w = AR.AsyncFrameWriter(w, a.async_depth_queue)
    return CL.Episode(j, sc, w), w


def finalize_table(i, ep, w, res, j, fill):
    """Same bookkeeping as collect._main. Returns (summary row, tracking failure?)."""
    install(ctxs[i]); res = res or {"ok": False, "failure": "no result"}
    res.update({"table": i, "episode": j.name, "task": j.task, "variant": j.variant, "fill": fill, "layout": ctxs[i].layout["id"],
                "sim_s": round(ep.k / CL.PHYS_HZ, 2), "frames": len(ep.track), "recorded": w is not None})
    res["held_cup_accel"] = ep.accel.summary()
    trk = "TrackingError" in str(res.get("failure")) or "did not reach the end of the planned trajectory" in str(res.get("failure"))
    if w is not None:
        extra_man = {"serving": ep.serving} if ep.lid_path else None
        if ep.lid_path and ep.serving is None:
            extra_man = {"serving": LIDM.serving_manifest(False, {"reached_release": False, "lid_state": ep.lid_state})}
        man = w.close("success" if res["ok"] else "failure", success=res["ok"], failure_mode=res.get("failure"),
                      notes=json.dumps({k: v for k, v in res.items() if k != "trace"}, default=str)[:2000], extra_manifest=extra_man)
        res["bytes"] = man["total_bytes"]; res["dir"] = str(w.dir)
    log("episode", **{k: v for k, v in res.items() if k != "trace"})
    return res, trk


THROUGHPUT_FLAGS = {k: v for k, v in (("pack", a.pack if a.pack != "barrier" else None), ("light_epoch", a.light_epoch if a.pack != "barrier" else None),
                                      ("async_depth_queue", a.async_depth_queue if a.async_depth else None),
                                      ("drop_color_depth_annotator", True if a.drop_color_depth_annotator else None),
                                      ("pause_finished_renders", True if a.pause_finished_renders else None), ("instrument", True if a.instrument else None),
                                      ("enhanced_determinism", True if a.enhanced_determinism else None),
                                      ("job_list", a.job_list or None)) if v is not None}
pct = lambda v, q: round(float(np.percentile(v, q)), 1) if v else None


def instr_stats(busy, batch=None):
    """D: planner/record/busy measurements for the summary (None when --instrument is off)."""
    if not a.instrument:
        return None
    calls = PLOG.calls if batch is None else [r for r in PLOG.calls if r.get("batch") == batch]
    return {"planner": PLOG.summary(calls), "record": TIMER.summary(), "table_busy_fraction": busy.fraction(), "busy_ticks": busy.ticks,
            "async_depth": RW.stats() if RW is not None else None}


stop_reason = None
if a.stage == "probe":
    exec(compile((ROOT / "tools/datagen/multitable_probe.py").read_text(), "multitable_probe.py", "exec"))
    LOG.close(); os._exit(0)
if a.pack == "continuous":
    exec(compile((ROOT / "tools/datagen/multitable_packed.py").read_text(), "multitable_packed.py", "exec"))
for b in ([] if a.pack == "continuous" else GENS):
    if stop_reason:
        break
    CUR["batch"] = b
    bdir = OUT / f"batch_{b:03d}"; bdir.mkdir(exist_ok=True)
    tl.stop(); app.update()
    scs, jobs, fills = {}, {}, {}
    for c in ctxs:
        p = prepare_table(c, b)
        if p is None:
            continue
        jobs[c.i], scs[c.i], fills[c.i] = p
    if a.pause_finished_renders:
        for c in ctxs:
            set_rig_updates(c, True)
    lighting = scs[min(scs)]["lighting"]; ctxs[0].T.apply_lighting(lighting)      # ONE stage-wide light per batch
    log("phase", name="batch_play", batch=b); tl.play(); app.update(); app.update()
    eps, gls, writers, results = {}, {}, {}, {}
    for c in ctxs:
        if c.i not in scs:
            continue
        ep, w = start_episode(c, b, jobs[c.i], scs[c.i], fills[c.i], lighting, min(scs), bdir); eps[c.i] = ep; writers[c.i] = w
        gls[c.i] = greenlet.greenlet(lambda c=c, ep=ep: table_run(c, ep), parent=SCHED)
    if CONTACT_ROUTER is not None:
        CONTACT_ROUTER.buf.clear()       # nothing from the reset/previous batch leaks into the first recorded step
    home_all(eps)
    log("batch_start", batch=b, tables={i: jobs[i].name for i in eps}, fills=fills, mem=meminfo())
    alive = set(gls); tick = 0; step_ms, render_ms, round_ms = [], [], []; flushed = False; mem_min = 1e9; t_batch = time.time(); abort_tick = None
    busy = TP.BusyMeter(a.tables)
    while alive:
        t_round = time.perf_counter(); vals = {}
        for i in sorted(alive):
            install(ctxs[i]); v = gls[i].switch()
            if gls[i].dead:
                results[i] = v; alive.discard(i)
                if a.pause_finished_renders:
                    set_rig_updates(ctxs[i], False)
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
        if CONTACT_ROUTER is not None:
            poll_contacts()
        busy.tick(len(vals))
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
        res, trk = finalize_table(i, eps[i], writers[i], results.get(i), jobs[i], fills[i])
        tracking += trk; summary.append(res)
    kit_off, hits = scan_kit_log(KIT_LOG, kit_off)
    stats = {"batch": b, "ticks": tick, "sim_s": round(tick / CL.PHYS_HZ, 2), "wall_s": round(time.time() - t_batch, 1),
             "physics_step_ms": {"p50": pct(step_ms, 50), "p95": pct(step_ms, 95)}, "render_ms": {"p50": pct(render_ms, 50), "p95": pct(render_ms, 95), "n": len(render_ms)},
             "round_ms_incl_experts_record_planner": {"p50": pct(round_ms, 50), "p95": pct(round_ms, 95), "max": pct(round_ms, 100)},
             "mem_end": meminfo(), "mem_min_avail_gib": mem_min if mem_min < 1e9 else None, "kit_error_count": len(hits), "kit_errors": hits[:20],
             "ok": sum(1 for r in summary if r.get("ok")), "n": len(summary), "tracking_failures": tracking, "stop_reason": stop_reason}
    if a.instrument:
        stats["instrument"] = instr_stats(busy, b)
        stats["sums_s"] = {"physics": round(sum(step_ms) / 1e3, 3), "render": round(sum(render_ms) / 1e3, 3), "rounds": round(sum(round_ms) / 1e3, 3)}
    (bdir / "summary.json").write_text(json.dumps({"stats": stats, "episodes": summary}, indent=1, default=str))
    log("batch_done", **stats)
    if ABORT:
        stop_reason = stop_reason or ABORT
    if hits:
        stop_reason = stop_reason or f"{len(hits)} GPU/render error lines in the Kit log"
    if tracking >= 2:
        stop_reason = stop_reason or f"tracking failures on {tracking} tables"
if RW is not None:
    RW.close()
log("run_done", stop_reason=stop_reason)
tl.stop()
t_end = time.time() + a.hold_s
while time.time() < t_end:
    app.update()
LOG.close(); os._exit(0)
