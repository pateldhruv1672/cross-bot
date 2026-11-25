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
ap.add_argument("--omap", action="store_true", help="also generate Isaac's collider-based occupancy map and compare it with the exported one")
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
    ("v2_station_operator_left", (4.55, 9.95, 1.75), (5.40, 11.20, 0.98), True),
    ("v2_station_operator_right", (6.35, 9.95, 1.75), (5.30, 11.20, 0.98), True),
    ("v2_station_top", (5.45, 11.23, 2.70), (5.45, 11.2301, 0.9), False),   # ceiling hidden: the old 3.2 m eye sat above it
    ("v2_station_side_back_edge", (3.70, 11.65, 1.02), (5.45, 11.65, 0.93), False),
    ("v2_station_cup_spout", (5.33, 10.62, 1.20), (4.86, 11.21, 0.99), True),
    ("v2_station_machine", (5.30, 10.70, 1.40), (4.80, 11.21, 1.05), True),
    ("v2_station_tray", (5.85, 10.15, 1.55), (5.70, 11.15, 0.92), True),
    ("v2_overview", (W + 3.4, -3.6, 10.5), (W / 2, L / 2 - 0.6, 0.0), False),
    ("v2_door_outside", (1.45, -3.45, 1.20), (1.45, 0.0, 1.12), True),
    ("v2_door_inside", (1.45, 2.2, 1.25), (1.45, 0.0, 1.12), True),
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


def measure_fps(seconds):
    from omni.physx import get_physx_interface
    steps = {"n": 0, "dt": 0.0}

    def on_step(dt):
        steps["n"] += 1; steps["dt"] += dt
    sub = get_physx_interface().subscribe_physics_step_events(on_step)
    t0 = time.time(); frames = 0
    while time.time() - t0 < seconds:
        app.update(); frames += 1
    wall = time.time() - t0
    sub = None
    return {"render_fps": round(frames / wall, 1), "physics_steps": steps["n"], "sim_seconds": round(steps["dt"], 3),
            "real_time_factor": round(steps["dt"] / wall, 3), "wall_seconds": round(wall, 2)}


def check_physics():
    tl = omni.timeline.get_timeline_interface()
    REPORT["fps_idle"] = measure_fps(5.0)      # rendering only, timeline stopped
    bodies = {}
    for p in cl.all_props(lay):
        if p.get("physics") != "dynamic":
            continue
        for q in Usd.PrimRange(stage.GetPrimAtPath(f"/World/Props/{p['id']}")):
            if q.HasAPI(UsdPhysics.RigidBodyAPI):
                bodies[p["id"]] = str(q.GetPath()); break
    for name, link in (("g1", {"pelvis"}), ("go2", {"base"}), ("g1_left_ankle", {"left_ankle_roll_link"}), ("g1_right_ankle", {"right_ankle_roll_link"}),
                       ("go2_FL_foot", {"FL_foot"}), ("go2_RR_foot", {"RR_foot"}), ("go2_FL_calf", {"FL_calf"})):
        b = find_body(f"/World/Robots/{name.split('_')[0]}", link)
        if b:
            bodies["robot_" + name] = b
    single = [d for d in lay["doors"] if len(cl.door_geometry(lay, d)["leaves"]) == 1]   # badge door: tools/envs/door_test.py
    panels = {d["id"]: f"/World/Doors/{d['id']}/Panel" for d in single}
    rest_yaw = {d["id"]: cl.door_geometry(lay, d)["yaw_deg"] for d in single}
    tl.play()
    pump(2)
    start = {k: rb_pose(v) for k, v in bodies.items()}
    REPORT["fps_first_seconds_playing"] = measure_fps(4.0)       # includes collider cooking
    mid = {k: rb_pose(v) for k, v in bodies.items()}
    REPORT["fps_playing"] = measure_fps(args.check_seconds)
    res = {}
    for k, ps0 in start.items():
        ps1 = rb_pose(bodies[k])
        if ps0 is None or ps1 is None:
            res[k] = "no pose"; continue
        up = Gf.Rotation(Gf.Quatd(float(ps1[1][3]), *map(float, ps1[1][:3]))).TransformDir(Gf.Vec3d(0, 0, 1))
        res[k] = {"start": [round(float(v), 4) for v in ps0[0]], "after_4s": [round(float(v), 4) for v in mid[k][0]] if mid.get(k) is not None else None,
                  "end": [round(float(v), 4) for v in ps1[0]],
                  "dz_m": round(float(ps1[0][2] - ps0[0][2]), 4), "dxy_m": round(float(np.linalg.norm(ps1[0][:2] - ps0[0][:2])), 4),
                  "tilt_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, up[2])))), 1)}
    REPORT["settle"] = res
    REPORT["settle_sim_seconds"] = round(REPORT["fps_first_seconds_playing"]["sim_seconds"] + REPORT["fps_playing"]["sim_seconds"], 2)
    save()
    # Door tests: drive each hinge toward 70 deg in its opening direction, then release to the door closer.
    doors = {}
    for d in single:
        g = cl.door_geometry(lay, d)
        hp = stage.GetPrimAtPath(f"/World/Doors/{d['id']}/Hinge")
        drv = UsdPhysics.DriveAPI.Apply(hp, "angular")
        drv.CreateTypeAttr("force"); drv.CreateStiffnessAttr(5.0); drv.CreateDampingAttr(1.0)
        drv.CreateTargetPositionAttr(float((g["open_sign"] or 1.0) * 70.0))
        doors[d["id"]] = (drv, d)
    push = measure_fps(4.0)
    opened = {k: door_angle(panels[k], rest_yaw[k]) for k in doors}
    for k, (drv, d) in doors.items():
        drv.CreateTargetPositionAttr(-5.0 * (cl.door_geometry(lay, d)["open_sign"] or 1.0) if not d["locked"] else 0.0)
        drv.CreateStiffnessAttr(float(lay["door_physics"]["closer_stiffness"]) if not d["locked"] else 0.0)
        drv.CreateDampingAttr(float(lay["door_physics"]["closer_damping"]) if not d["locked"] else 0.0)
    rel = measure_fps(8.0)
    closed = {k: door_angle(panels[k], rest_yaw[k]) for k in doors}
    REPORT["doors"] = {k: {"locked": doors[k][1]["locked"], "push_from": cl.door_geometry(lay, doors[k][1])["push_from"],
                           "angle_after_open_drive_deg": opened[k], "angle_after_release_deg": closed[k]} for k in doors}
    REPORT["door_test_sim_seconds"] = {"open_drive": push["sim_seconds"], "release": rel["sim_seconds"]}
    tl.pause()


def isaac_omap():
    """isaacsim.asset.gen.omap on the static colliders (people, robots, movable props deactivated), compared with
    envs/coffee_lab/maps/coffee_lab.pgm inside the room. Door cells are excluded (closed panels vs free doorways)."""
    import omni.physx
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.asset.gen.omap", True)
    from isaacsim.asset.gen.omap.bindings import _omap
    import export_maps as em
    tl = omni.timeline.get_timeline_interface()
    tl.stop(); pump(2)
    off = ["/World/People", "/World/Robots"] + [f"/World/Props/{p['id']}" for p in cl.all_props(lay) if p.get("physics") == "dynamic"]
    for p in off:
        if stage.GetPrimAtPath(p):
            stage.GetPrimAtPath(p).SetActive(False)
    tl.play(); pump(10)
    grid, origin, res = em.rasterize(lay)
    z0, z1 = lay["map"]["obstacle_z"]
    gen = _omap.Generator(omni.physx.get_physx_interface(), ctx.get_stage_id())
    gen.update_settings(res, 4, 5, 6)
    W, L = lay["room"]["size"]; t = lay["room"]["wall_thickness"]
    # 2D mode: rays in the horizontal slice through `origin`; min/max bounds are relative to origin, z = 0 (Isaac docs)
    z_slice = float(lay["map"].get("isaac_omap_slice_z", 0.30))
    seed = np.array(lay["map"].get("isaac_omap_seed", [3.3, 9.0]), float)   # flood-fill start: a free point in the room
    gen.set_transform((float(seed[0]), float(seed[1]), z_slice), (origin[0] - seed[0], origin[1] - seed[1], 0.0),
                      (origin[0] + grid.shape[1] * res - seed[0], origin[1] + grid.shape[0] * res - seed[1], 0.0))
    gen.generate2d()
    buf = np.array(gen.get_buffer(), dtype=np.float32).astype(np.int32)
    dims = gen.get_dimensions(); mn = gen.get_min_bound()
    vals, cnt = np.unique(buf, return_counts=True)
    log("omap values", dict(zip(vals.tolist(), cnt.tolist())), "dims", list(dims), "min", list(mn), "slice z", z_slice)
    np.save(RUN / "omap_raw.npy", buf)
    (RUN / "omap_raw.json").write_text(json.dumps({"dims": list(dims), "min_bound": list(mn), "res": res, "values": {"occupied": 4, "free": 5, "unknown": 6}}))
    omap = buf.reshape(dims[1], dims[0])     # rows along y
    tl.stop()
    for p in off:
        if stage.GetPrimAtPath(p):
            stage.GetPrimAtPath(p).SetActive(True)
    ny, nx = min(omap.shape[0], grid.shape[0]), min(omap.shape[1], grid.shape[1])
    ys = origin[1] + (np.arange(ny) + 0.5) * res; xs = origin[0] + (np.arange(nx) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    inside = (X > 0.05) & (X < W - 0.05) & (Y > 0.05) & (Y < L - 0.05)
    for d in lay["doors"]:
        g = cl.door_geometry(lay, d)
        c = g["centre"]
        inside &= ~((abs(X - c[0]) < d["width"] / 2 + 0.3 + 0.9 * abs(g["normal_in"][0])) & (abs(Y - c[1]) < d["width"] / 2 + 0.3 + 0.9 * abs(g["normal_in"][1])))
    a = (grid[:ny, :nx] == em.OCC) & inside
    # The generator's buffer is row-major along y with x mirrored relative to the map frame (checked against the
    # walls and furniture on 2026-11-11). Its 2D slice sees legs/walls at slice z, the exported map projects whole
    # footprints, so the meaningful check is: every collider cell Isaac finds is an obstacle in the exported map.
    o_all = np.fliplr(omap[:ny, :nx]) == 4
    omap_bool = o_all & inside
    near = a.copy()
    for dr in (-1, 0, 1):
        for dk in (-1, 0, 1):
            near |= np.roll(np.roll(a, dr, 0), dk, 1)
    best = {"isaac_occ_cells_in_room": int(omap_bool.sum()), "layout_occ_cells_in_room": int(a.sum()),
            "isaac_cells_within_1_cell_of_layout_obstacle": round(float((omap_bool & near).sum() / max(1, omap_bool.sum())), 3),
            "slice_z": z_slice}
    from PIL import Image
    vis = np.full((ny, nx, 3), 255, np.uint8)
    vis[a & omap_bool] = (40, 40, 40); vis[a & ~omap_bool] = (220, 60, 40); vis[omap_bool & ~a] = (40, 110, 230); vis[~inside] = (200, 200, 200)
    Image.fromarray(np.flipud(vis)).resize((nx * 3, ny * 3), Image.NEAREST).save(RUN / "omap_compare.png")
    best.update({"dims": list(dims), "min_bound": list(mn), "legend": "black both, red layout only, blue Isaac only, grey excluded (outside/doors)"})
    REPORT["omap_vs_layout"] = best
    log("omap", best)


def door_angle(panel, rest):
    ps = rb_pose(panel)
    return None if ps is None else round(((yaw_of(ps[1]) - rest + 180) % 360) - 180, 1)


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
            shot("after_physics_xarm_corner", (3.3, 8.9, 2.3), (5.45, 11.35, 0.95), True)
            shot("after_physics_overview", (W + 3.4, -3.6, 10.5), (W / 2, L / 2 - 0.6, 0.0), False)
    if args.omap:
        isaac_omap()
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
