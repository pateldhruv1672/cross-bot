"""Moving-lidar check: G1 MID-360 and Go2 L1 carried along known trajectories through a room with pillars, in Isaac
Sim 6 (RTX lidar, 200 Hz physics). Measures how far world-projected points land from the true surfaces with one pose
per scan versus per-point deskew (crossbot.sensors.deskew), and saves every scan with the ground-truth sensor pose
history for the odometry evaluation (crossbot/sensors/eval_odometry.py).

    <isaac python> crossbot/sensors/isaac_motion_check.py --headless --seconds 30 --out runs/sensors/motion
    (omit --headless for a visible window)

The robots are kinematic stand-ins: link prims (G1 torso_link, Go2 base) whose pose is set every update. The
trajectories: G1 a 1.5 m-radius circle at 0.5 m/s with a 0.05 m, 2 Hz vertical bob (gait); Go2 a 1.2 m figure-eight at
0.6 m/s with +-3 deg roll/pitch wobble at 3 Hz. Pose history = the pose set before each update, stamped with the simulation time after it (the time it is rendered).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=30.0)
ap.add_argument("--headless", action="store_true")
ap.add_argument("--physhz", type=int, default=200)
ap.add_argument("--speed", type=float, default=1.0, help="scale both trajectories' speed")
ap.add_argument("--out", default=str(ROOT / "runs/sensors/motion"))
ap.add_argument("--ros", action="store_true", help="also publish /clock, /livox/lidar, /utlidar/cloud (sim time)")
ap.add_argument("--draw", action="store_true", help="draw each robot's latest deskewed scan in the viewport")
ap.add_argument("--screenshot", default="", help="save viewport PNGs at these sim times, e.g. 10,20 (into --out)")
a, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": a.headless, "enable_motion_bvh": True, "width": 1280, "height": 720})

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

sys.path.insert(0, str(ROOT))
from crossbot.sensors.deskew import PoseHistory, points_to_world  # noqa: E402
from crossbot.sensors.isaac_rig import attach_lidar  # noqa: E402
from crossbot.sensors.specs import load_suite, rpy_to_matrix  # noqa: E402

stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.Xform.Define(stage, "/World")
ps = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
ps.GetPrim().CreateAttribute("physxScene:timeStepsPerSecond", __import__("pxr").Sdf.ValueTypeNames.UInt).Set(a.physhz)
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(800.0)

LO, HI = np.array([-5.0, -4.0, 0.0]), np.array([5.0, 4.0, 3.0])
PILLARS = [((-2.6, -2.4, 0.0), (-2.2, -2.0, 3.0)), ((2.2, 1.8, 0.0), (2.8, 2.4, 3.0)), ((-0.3, 2.6, 0.0), (0.3, 3.2, 1.0)),
           ((3.3, -3.0, 0.0), (3.9, -2.4, 0.75)), ((-4.2, 0.5, 0.0), (-3.6, 1.5, 1.8))]


def box(path, lo, hi):
    c = UsdGeom.Cube.Define(stage, path); c.GetSizeAttr().Set(1.0)
    x = UsdGeom.XformCommonAPI(c)
    x.SetTranslate(Gf.Vec3d(*map(float, (np.add(lo, hi) / 2)))); x.SetScale(Gf.Vec3f(*map(float, np.subtract(hi, lo))))


wall = 0.1
for i, (ax, sd) in enumerate([(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)]):
    lo, hi = LO.copy() - wall, HI.copy() + wall
    if sd < 0:
        hi[ax] = LO[ax]
    else:
        lo[ax] = HI[ax]
    box(f"/World/room_{i}", lo, hi)
for i, (lo, hi) in enumerate(PILLARS):
    box(f"/World/pillar_{i}", lo, hi)


def residual(pw):
    """Distance from each point to the nearest true surface (room inner faces, pillar boxes)."""
    d_room = np.min(np.concatenate([pw - LO, HI - pw], axis=1), axis=1)
    d = np.abs(d_room)
    for lo, hi in PILLARS:
        lo, hi = np.array(lo), np.array(hi)
        q = np.maximum(np.maximum(lo - pw, pw - hi), 0.0)
        outside = np.linalg.norm(q, axis=1)
        inside = np.min(np.concatenate([pw - lo, hi - pw], axis=1), axis=1)
        dp = np.where(outside > 0, outside, inside)
        d = np.minimum(d, np.abs(dp))
    return d


def T_from(p, rpy):
    T = np.eye(4); T[:3, :3] = rpy_to_matrix(rpy); T[:3, 3] = p
    return T


def g1_pose(t):  # torso_link: circle r 1.5 m about (-0.5, 0), heading tangent, gait bob
    s = a.speed; r, v = 1.5, 0.5 * s
    th = v * t / r
    p = np.array([-0.5 + r * np.cos(th), r * np.sin(th), 0.80 + 0.025 * np.sin(2 * np.pi * 2.0 * t)])
    return T_from(p, [0.0, 0.0, th + np.pi / 2])


def go2_pose(t):  # base: figure-eight, heading along velocity, roll/pitch wobble
    s = a.speed; A, w = 1.2, 0.6 * s / 1.2
    x, y = 1.0 + A * np.sin(w * t), -0.8 + A * np.sin(w * t) * np.cos(w * t)
    dx, dy = A * w * np.cos(w * t), A * w * np.cos(2 * w * t)
    wob = np.radians(3.0) * np.sin(2 * np.pi * 3.0 * t)
    return T_from([x, y, 0.32], [wob, 0.5 * wob, np.arctan2(dy, dx)])


ROBOTS = {"g1": ("/World/G1", "torso_link", g1_pose, "mid360"), "go2": ("/World/Go2", "base", go2_pose, "l1")}
links = {}
for r, (root, link, f, _) in ROBOTS.items():
    UsdGeom.Xform.Define(stage, root)
    lx = UsdGeom.Xform.Define(stage, f"{root}/{link}")
    links[r] = lx
    body = UsdGeom.Cube.Define(stage, f"{root}/{link}/marker"); body.GetSizeAttr().Set(0.12)  # visible marker, below lidar


def set_pose(r, T):
    xf = UsdGeom.Xformable(links[r])
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(Gf.Matrix4d(*T.T.ravel().tolist()))


for r, (_, _, f, _) in ROBOTS.items():
    set_pose(r, f(0.0))
suites = {"g1": load_suite("g1"), "go2": load_suite("go2")}
rigs = {r: attach_lidar(stage, root, suites[r].sensors[k]) for r, (root, _, _, k) in ROBOTS.items()}
T_ls = {r: suites[r].sensors[k].T_parent_sensor for r, (_, _, _, k) in ROBOTS.items()}
hist = {r: PoseHistory(max_len=20000) for r in ROBOTS}

pubs = node = clock_pub = None
if a.ros:
    from isaacsim.core.experimental.utils.app import enable_extension
    enable_extension("isaacsim.ros2.bridge"); app.update()
    import rclpy
    from rosgraph_msgs.msg import Clock
    from builtin_interfaces.msg import Time
    from crossbot.sensors.isaac_rig import LidarRosPublisher
    rclpy.init(); node = rclpy.create_node("crossbot_motion_check")
    pubs = {r: LidarRosPublisher(node, suites[r].sensors[k]) for r, (_, _, _, k) in ROBOTS.items()}
    clock_pub = node.create_publisher(Clock, "/clock", 10)

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
draw = None
if a.draw or a.screenshot:
    from isaacsim.core.experimental.utils.app import enable_extension
    enable_extension("isaacsim.util.debug_draw"); app.update()
    from isaacsim.util.debug_draw import _debug_draw
    draw = _debug_draw.acquire_debug_draw_interface()
    cam = UsdGeom.Camera.Define(stage, "/World/ViewCam")
    UsdGeom.XformCommonAPI(cam).SetTranslate(Gf.Vec3d(-0.5, -9.5, 8.0))
    UsdGeom.XformCommonAPI(cam).SetRotate(Gf.Vec3f(48.0, 0.0, 0.0))
    cam.CreateFocalLengthAttr(14.0)
    try:
        from omni.kit.viewport.utility import get_active_viewport
        get_active_viewport().camera_path = "/World/ViewCam"
    except Exception as e:  # headless without a viewport
        print("no viewport:", e)
    for i in range(6):  # hide the ceiling so the scene is visible from above
        if i == 5:
            UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/room_{i}")).MakeInvisible()
shots = sorted(float(s) for s in a.screenshot.split(",") if s.strip())
COLORS = {"g1": (0.95, 0.55, 0.1, 1.0), "go2": (0.1, 0.75, 0.95, 1.0)}
scans = {r: [] for r in ROBOTS}
tl = omni.timeline.get_timeline_interface(); tl.play()
t0 = time.time(); upd = 0
while True:
    t = float(tl.get_current_time())
    posed = {}
    for r, (_, _, f, _) in ROBOTS.items():
        posed[r] = f(t); set_pose(r, posed[r])
    app.update(); upd += 1
    # A pose authored before app.update() is what the renderer (and the RTX lidar) uses for the frame that update
    # produces, i.e. at the time after the update. Stamping it with the time before the update shifts the ground
    # truth by one render frame; measured: residuals 7.1 / 29.7 mm (median / p95, G1) with the earlier stamp versus
    # 2.9 / 11.7 mm with this one, the latter matching the static accuracy (2.4 / 10 mm).
    t_new = float(tl.get_current_time())
    for r in ROBOTS:
        hist[r].add(t_new, posed[r] @ T_ls[r])
    if clock_pub is not None:
        tn = float(tl.get_current_time()); clock_pub.publish(Clock(clock=Time(sec=int(tn), nanosec=int((tn % 1) * 1e9))))
    latest = {}
    for r, rig in rigs.items():
        for sc in rig.fetch():
            scans[r].append(sc)
            latest[r] = sc
            if pubs is not None:
                pubs[r].publish(sc)
    if draw is not None and latest:
        for r, sc in latest.items():
            ts = sc.stamp_ns * 1e-9
            if hist[r].covers(ts, ts + 0.1):
                pw = points_to_world(sc.xyz, ts + sc.t_offset_ns * 1e-9, hist[r], bins=50)[::2]
                if r == "g1":
                    draw.clear_points()
                draw.draw_points([tuple(map(float, p)) for p in pw], [COLORS[r]] * len(pw), [3.0] * len(pw))
    if shots and t_new >= shots[0]:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        capture_viewport_to_file(get_active_viewport(), str(out / f"view_t{shots[0]:05.1f}.png"))
        shots.pop(0)
    if node is not None:
        rclpy.spin_once(node, timeout_sec=0.0)
    if t >= a.seconds or time.time() - t0 > 900:
        break

rep = {"sim_seconds": round(float(tl.get_current_time()), 2), "updates": upd, "wall_s": round(time.time() - t0, 1),
       "physics_hz": a.physhz, "speed_scale": a.speed, "headless": a.headless}
for r, lst in scans.items():
    lst = [s for s in lst if s.stamp_ns * 1e-9 > 0.5 and hist[r].covers(s.stamp_ns * 1e-9, s.stamp_ns * 1e-9 + 0.1)]
    res1, res2, below1, below2, n = [], [], 0, 0, 0
    np.savez_compressed(out / f"{r}_poses.npz", t=np.array(hist[r]._t), T=np.stack(hist[r]._T))
    for i, s in enumerate(lst):
        ts = s.stamp_ns * 1e-9
        ta = ts + s.t_offset_ns * 1e-9
        T1 = hist[r].at([ts])[0]
        p1 = s.xyz @ T1[:3, :3].T + T1[:3, 3]
        p2 = points_to_world(s.xyz, ta, hist[r])
        res1.append(residual(p1)); res2.append(residual(p2))
        below1 += int((p1[:, 2] < -0.05).sum()); below2 += int((p2[:, 2] < -0.05).sum()); n += len(p1)
        np.savez_compressed(out / f"{r}_scan_{i:04d}.npz", xyz=s.xyz, t_offset_ns=s.t_offset_ns, stamp_ns=s.stamp_ns,
                            frame_id=s.frame_id)
    e1, e2 = np.concatenate(res1), np.concatenate(res2)
    rep[r] = {"scans": len(lst), "points_per_scan": round(n / max(len(lst), 1), 1),
              "single_pose": {"median_m": round(float(np.median(e1)), 4), "p95_m": round(float(np.percentile(e1, 95)), 4),
                              "below_floor_frac": round(below1 / n, 5)},
              "deskewed": {"median_m": round(float(np.median(e2)), 4), "p95_m": round(float(np.percentile(e2, 95)), 4),
                           "below_floor_frac": round(below2 / n, 5)}}
(out / "report.json").write_text(json.dumps(rep, indent=2))
print("MOTION", json.dumps(rep), flush=True)
tl.stop()
if node is not None:
    node.destroy_node(); rclpy.shutdown()
app.close()
