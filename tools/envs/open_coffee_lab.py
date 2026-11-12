"""Open the coffee lab in a VISIBLE Isaac Sim window, check physics, capture screenshots.

    C:/isaac-sim/python.bat tools/envs/open_coffee_lab.py [--rebuild] [--check] [--shots] [--hold SECONDS]
                                                          [--no-people] [--no-robots]

--rebuild  regenerate envs/coffee_lab/usd/*.usda from layout.yaml (needs fetched assets)
--check    play physics: drop/settle test for movable props, robot spawn test, door swing tests, frame rate
--shots    capture overview / kitchenette / seating / door / dock screenshots to envs/coffee_lab/runs/<stamp>/
--hold     keep the window open this many seconds at the end (watching); 0 closes immediately
Results: envs/coffee_lab/runs/<stamp>/report.json
"""
import argparse, json, math, os, sys, time, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--rebuild", action="store_true")
ap.add_argument("--check", action="store_true")
ap.add_argument("--shots", action="store_true")
ap.add_argument("--hold", type=float, default=0.0)
ap.add_argument("--no-people", action="store_true")
ap.add_argument("--no-robots", action="store_true")
ap.add_argument("--check-seconds", type=float, default=6.0)
args = ap.parse_args()

from isaacsim import SimulationApp   # noqa: E402

app = SimulationApp({"headless": False, "width": 1920, "height": 1080})

import numpy as np                                   # noqa: E402
import omni.kit.app, omni.timeline, omni.usd         # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Sdf    # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_coffee_lab as bcl                       # noqa: E402
import coffee_layout as cl                           # noqa: E402

STAMP = time.strftime("%Y%m%d_%H%M%S")
RUN = cl.ENV_DIR / "runs" / STAMP
RUN.mkdir(parents=True, exist_ok=True)
REPORT = {"stamp": STAMP, "errors": []}


def log(*a):
    print("[coffee_lab]", *a, flush=True)


def save():
    (RUN / "report.json").write_text(json.dumps(REPORT, indent=1, default=str), encoding="utf-8")


def pump(n=1):
    for _ in range(n):
        app.update()


lay = cl.load()
usd = cl.ENV_DIR / "usd" / "coffee_lab.usda"
if args.rebuild or not usd.exists():
    t0 = time.time()
    try:
        REPORT["build"] = bcl.build(people=not args.no_people, robots=not args.no_robots)
    except Exception:
        REPORT["errors"].append({"build_full": traceback.format_exc()})
        log("full build failed, retrying without people:\n" + traceback.format_exc())
        REPORT["build"] = bcl.build(people=False, robots=not args.no_robots)
    REPORT["build_s"] = round(time.time() - t0, 1)
    save()

ctx = omni.usd.get_context()
ctx.open_stage(str(usd))
t0 = time.time()
pump(5)
while True:
    msg, files_loaded, total = ctx.get_stage_loading_status()
    if total == 0 and time.time() - t0 > 5:
        break
    if time.time() - t0 > 600:
        REPORT["errors"].append("stage load timeout 600 s")
        break
    pump(1)
REPORT["load_s"] = round(time.time() - t0, 1)
stage = ctx.get_stage()
log("stage loaded in", REPORT["load_s"], "s")

from isaacsim.core.utils.viewports import set_camera_view          # noqa: E402
from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file   # noqa: E402

vp = get_active_viewport()


def shot(name, eye, target, ceiling=True, settle=90):
    c = stage.GetPrimAtPath("/World/Room/Ceiling")
    if c:
        UsdGeom.Imageable(c).MakeVisible() if ceiling else UsdGeom.Imageable(c).MakeInvisible()
    set_camera_view(eye=np.array(eye, float), target=np.array(target, float), camera_prim_path="/OmniverseKit_Persp")
    pump(settle)
    f = RUN / f"{name}.png"
    capture_viewport_to_file(vp, str(f))
    pump(20)
    REPORT.setdefault("shots", []).append(str(f))
    log("shot", f)


W, L = lay["room"]["size"]
SHOTS = [
    ("overview", (W + 3.4, -3.6, 10.5), (W / 2, L / 2 - 0.6, 0.0), False),
    ("overview_top", (W / 2, L / 2, 21.0), (W / 2, L / 2 + 0.001, 0.0), False),
    ("kitchenette_xarm", (3.9, 8.7, 2.05), (1.75, 11.45, 0.95), True),
    ("seating", (5.9, 9.2, 2.4), (3.1, 3.2, 0.5), True),
    ("seating_guests", (3.3, 1.0, 1.55), (2.0, 3.6, 0.7), True),
    ("door_main_entrance", (2.9, 2.3, 1.55), (1.15, 0.0, 1.05), True),
    ("door_side", (4.3, 7.6, 1.55), (6.7, 6.3, 1.05), True),
    ("door_storage_locked", (4.4, 10.2, 1.6), (5.6, 12.8, 1.1), True),
    ("door_fire_exit_locked", (2.2, 8.1, 1.55), (0.0, 9.2, 1.05), True),
    ("g1_dock", (3.4, 9.3, 1.5), (4.95, 10.85, 0.75), True),
    ("go2_dock", (1.9, 3.0, 1.1), (0.5, 1.7, 0.25), True),
]


def rb_pose(path):
    from omni.physx import get_physx_interface
    t = get_physx_interface().get_rigidbody_transformation(path)
    if not t or not t.get("ret_val", True):
        return None
    return np.array(t["position"], float), np.array(t["rotation"], float)   # rotation xyzw


def yaw_of(q):
    x, y, z, w = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def find_body(root, names):
    p0 = stage.GetPrimAtPath(root)
    if not p0:
        return None
    for p in Usd.PrimRange(p0):
        if p.GetName() in names and p.HasAPI(UsdPhysics.RigidBodyAPI):
            return str(p.GetPath())
    return None


def check_physics():
    tl = omni.timeline.get_timeline_interface()
    movable = {p["id"]: None for p in cl.all_props(lay) if p.get("physics") == "dynamic"}
    bodies = {}
    for pid in movable:
        root = f"/World/Props/{pid}"
        b = None
        for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                b = str(p.GetPath()); break
        bodies[pid] = b
    robots = {"g1": find_body("/World/Robots/g1", {"pelvis"}), "go2": find_body("/World/Robots/go2", {"base"})}
    panels = {d["id"]: f"/World/Doors/{d['id']}/Panel" for d in lay["doors"]}
    rest_yaw = {d["id"]: cl.door_geometry(lay, d)["yaw_deg"] for d in lay["doors"]}
    tl.play()
    pump(10)
    start = {k: rb_pose(v) for k, v in {**bodies, **{f"robot_{k}": v for k, v in robots.items() if v}}.items() if v}
    t0 = time.time(); frames = 0; sim_t0 = tl.get_current_time()
    trace = {k: [] for k in start}
    while time.time() - t0 < args.check_seconds:
        app.update(); frames += 1
        if frames % 10 == 0:
            for k in start:
                ps = rb_pose(bodies.get(k) or robots.get(k.replace("robot_", "")))
                if ps is not None:
                    trace[k].append([round(float(v), 4) for v in ps[0]])
    wall = time.time() - t0
    sim = tl.get_current_time() - sim_t0
    REPORT["fps"] = {"render_frames_per_s": round(frames / wall, 1), "sim_seconds": round(sim, 2), "wall_seconds": round(wall, 2),
                     "real_time_factor": round(sim / wall, 2) if wall else None}
    res = {}
    for k, ps0 in start.items():
        ps1 = rb_pose(bodies.get(k) or robots.get(k.replace("robot_", "")))
        if ps0 is None or ps1 is None:
            res[k] = "no pose"; continue
        up = Gf.Rotation(Gf.Quatd(float(ps1[1][3]), *map(float, ps1[1][:3]))).TransformDir(Gf.Vec3d(0, 0, 1))
        res[k] = {"start": [round(float(v), 4) for v in ps0[0]], "end": [round(float(v), 4) for v in ps1[0]],
                  "dz_m": round(float(ps1[0][2] - ps0[0][2]), 4), "dxy_m": round(float(np.linalg.norm(ps1[0][:2] - ps0[0][:2])), 4),
                  "tilt_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, up[2])))), 1), "z_trace": [p[2] for p in trace[k]][::3]}
    REPORT["settle"] = res
    # Door tests: drive each hinge toward 70 deg (in its opening direction) for 2 s, then release.
    doors = {}
    for d in lay["doors"]:
        g = cl.door_geometry(lay, d)
        hp = stage.GetPrimAtPath(f"/World/Doors/{d['id']}/Hinge")
        drv = UsdPhysics.DriveAPI.Apply(hp, "angular")
        drv.CreateTypeAttr("force")
        drv.CreateStiffnessAttr(5.0); drv.CreateDampingAttr(1.0)
        sign = g["open_sign"] if g["open_sign"] else 1.0
        drv.CreateTargetPositionAttr(float(sign * 70.0))
        doors[d["id"]] = (drv, d)
    pump(5)
    t1 = time.time()
    while time.time() - t1 < 2.5:
        app.update()
    opened = {}
    for k, (drv, d) in doors.items():
        ps = rb_pose(panels[k])
        ang = ((yaw_of(ps[1]) - rest_yaw[k] + 180) % 360) - 180 if ps is not None else None
        opened[k] = round(ang, 1) if ang is not None else None
    for k, (drv, d) in doors.items():   # release: back to the door closer (unlocked) / no drive (locked)
        drv.CreateTargetPositionAttr(0.0)
        drv.CreateStiffnessAttr(float(lay["door_physics"]["closer_stiffness"]) if not d["locked"] else 0.0)
        drv.CreateDampingAttr(float(lay["door_physics"]["closer_damping"]) if not d["locked"] else 0.0)
    t1 = time.time()
    while time.time() - t1 < 4.0:
        app.update()
    closed = {}
    for k in doors:
        ps = rb_pose(panels[k])
        closed[k] = round(((yaw_of(ps[1]) - rest_yaw[k] + 180) % 360) - 180, 1) if ps is not None else None
    REPORT["doors"] = {k: {"locked": doors[k][1]["locked"], "angle_after_open_push_deg": opened[k], "angle_after_release_4s_deg": closed[k],
                           "push_from": cl.door_geometry(lay, doors[k][1])["push_from"]} for k in doors}
    tl.pause()


try:
    if args.shots:
        pump(120)   # let RTX textures stream in
        for name, eye, target, ceil in SHOTS:
            shot(name, eye, target, ceil)
        save()
    if args.check:
        check_physics()
        save()
        if args.shots:   # one more after physics: did anything move or fall?
            shot("after_physics_kitchenette", (3.9, 8.7, 2.05), (1.75, 11.45, 0.95), True)
            shot("after_physics_overview", (W + 3.4, -3.6, 10.5), (W / 2, L / 2 - 0.6, 0.0), False)
except Exception:
    REPORT["errors"].append(traceback.format_exc())
    log(traceback.format_exc())
save()
log("report", RUN / "report.json")
if args.hold > 0:
    set_camera_view(eye=np.array((W + 3.4, -3.6, 10.5)), target=np.array((W / 2, L / 2 - 0.6, 0.0)), camera_prim_path="/OmniverseKit_Persp")
    t1 = time.time()
    while time.time() - t1 < args.hold and app.is_running():
        app.update()
app.close()
