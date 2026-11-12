"""Cross-Bot integration pilot in the coffee lab, in a VISIBLE Isaac Sim window (laptop, Isaac Sim 6.0.1).

    C:/isaac-sim/python.bat tools/pilot/coffee_pilot.py [--lower gr00t|agile] [--g1 SCHEDULE] [--go2 SCHEDULE]
        [--no-cameras] [--cam-hz 10] [--hold SECONDS] [--max-wall SECONDS] [--out DIR]

What runs (all real physics, PhysX 200 Hz, CPU MBP broadphase from the scene):
  * G1 29-DoF + Revo2: crossbot.robots.g1.wbc.G1WholeBodyController at 50 Hz (GR00T WBC lower body by default, IK
    upper body, arm gravity feed-forward, Revo2 sim backend). The G1 starts pinned to its dock by
    /World/Robots/g1/robot/Physics/root_joint; the pin is released only after crossbot.pilot.safety.ReleaseGate
    reports the balance controller ready on the pinned robot. Fingertip zero-range joints are locked at 0, finger
    joints get armature 1e-3 kg m^2 and kp 2 / kd 0.05 (the fixes from crossbot/robots/g1/isaac_check.py).
  * Go2: crossbot.robots.go2.locomotion.Go2FlatVelocityPolicy at 50 Hz with the training DC-motor actuator model
    applied as joint torques every physics step (Isaac Lab DCMotorCfg), standard mass (no randomization).
  * Cameras (recording only): G1 head D435i at the URDF d435_link mount using the repo's D435i rig (d435i_rig.py,
    documented observation model + colour alignment), and two fixed external scene cameras (not robot sensors).
Everything is recorded to runs/pilot/<stamp>/ (see crossbot/pilot/recorder.py). Soft stop: create the file STOP in the
run directory. Commands from agents / bridges: append JSON lines to <run>/commands.jsonl (crossbot/pilot/hooks.py);
they act during 'external' schedule phases. Results: <run>/summary.json.
"""
import argparse, json, math, os, subprocess, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--lower", default="gr00t", choices=["gr00t", "agile"])
ap.add_argument("--g1", default=None, help="G1 schedule after release (crossbot/pilot/schedule.py)")
ap.add_argument("--go2", default=None, help="Go2 schedule")
ap.add_argument("--no-g1", action="store_true")
ap.add_argument("--no-go2", action="store_true")
ap.add_argument("--no-cameras", action="store_true")
ap.add_argument("--no-lidar", action="store_true", help="skip the robots' lidars (crossbot.sensors: G1 MID-360, Go2 L1)")
ap.add_argument("--no-go2-cam", action="store_true", help="skip the Go2 front D435i rig")
ap.add_argument("--cam-hz", type=float, default=10.0)
ap.add_argument("--ros", default="none", choices=["none", "go2", "g1"],
                help="bridge one robot to ROS 2 (crossbot/pilot/ros_io.py): /clock, lidar, /odom, IMU, /ground_truth/odom, /cmd_vel in")
ap.add_argument("--ros-lidar-mode", default="cloud15", choices=["cloud15", "cloud10", "scan10"],
                help="what crosses to Nav2: cloud15 (default, driver-like re-cut PointCloud2), cloud10 (native 10 Hz PointCloud2), "
                     "scan10 (LaserScan made on the laptop, port of pointcloud_to_laserscan; Nav2 launch with scan_source:=external)")
ap.add_argument("--ros-timeout", type=float, default=0.5, help="drop /cmd_vel after this many sim seconds without a message")
ap.add_argument("--go2-yaw-deg", type=float, default=None, help="override the Go2 dock yaw (session layer only; layout file untouched)")
ap.add_argument("--ros-cam-hz", type=float, default=2.0, help="RGB-D keyframes published to ROS per sim second (compressed)")
ap.add_argument("--duration", type=float, default=0.0, help="minimum sim seconds to run (for externally commanded runs)")
ap.add_argument("--go2-actuator", default="dcmotor", choices=["dcmotor", "implicit"])
ap.add_argument("--go2-sim-shaper", default="", help="SIM-ONLY, default off: surrogate deadband shaper config (crossbot/pilot/command_shaper.py, "
                "e.g. configs/pilot/go2_sim_shaper.json) applied to ROS /cmd_vel for the Go2; needs --ros go2 and Nav2's scan_guard")
ap.add_argument("--gate-timeout", type=float, default=5.0)
ap.add_argument("--hold", type=float, default=0.0, help="keep the window open (robots keep balancing, not recorded)")
ap.add_argument("--max-wall", type=float, default=900.0)
ap.add_argument("--usd", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--headless", action="store_true", help="only for debugging; the pilot is meant to be watched")
args = ap.parse_args()

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools", "envs"))

from isaacsim import SimulationApp  # noqa: E402

# RTX lidar needs motion BVH (crossbot/sensors/isaac_rig.py contract); without it the lidar crashes the renderer
app = SimulationApp({"headless": args.headless, "width": 1600, "height": 900, "enable_motion_bvh": not args.no_lidar})

import numpy as np  # noqa: E402
import omni.physx  # noqa: E402
if args.ros != "none":
    from isaacsim.core.experimental.utils.app import enable_extension  # noqa: E402
    enable_extension("isaacsim.ros2.bridge"); app.update()
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from crossbot.pilot import lidar_stats as LS  # noqa: E402
from crossbot.pilot import hooks as HK, metrics as MT, preflight as PF, recorder as RC, safety as SF, schedule as SC  # noqa: E402
from crossbot.robots.g1 import model as M, wbc as W  # noqa: E402
from crossbot.robots.g1.ik import quat_xyzw_to_matrix, rot_log  # noqa: E402
from crossbot.robots.go2.locomotion import Go2FlatVelocityPolicy, VelocityCommand  # noqa: E402

STAMP = time.strftime("%Y%m%d_%H%M%S")
RUN = os.path.abspath(args.out or os.path.join(REPO, "runs", "pilot", STAMP))
os.makedirs(RUN, exist_ok=True)
USD = args.usd or os.path.join(REPO, "envs", "coffee_lab", "usd", "coffee_lab.usda")
G1_ROOT, GO2_ROOT = "/World/Robots/g1/robot", "/World/Robots/go2/robot"
G1_PIN = G1_ROOT + "/Physics/root_joint"
PHYS_HZ, CTRL_HZ = 200, 50
DEC = PHYS_HZ // CTRL_HZ
REPORT = {"stamp": STAMP, "run_dir": RUN, "args": vars(args), "errors": [], "events": []}
# a ROS-bridged robot stands, then takes /cmd_vel for the rest of the run (phase 'done' accepts external commands)
g1_sched = SC.Schedule(args.g1 or ("stand:2" if args.ros == "g1" else SC.DEFAULT_G1))
go2_sched = SC.Schedule(args.go2 or ("stand:2" if args.ros == "go2" else SC.DEFAULT_GO2))


def log(*a):
    print("[pilot]", *a, flush=True)


def git(*cmd):
    try:
        return subprocess.run(["git", *cmd], cwd=REPO, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:
        return f"unavailable: {e}"


def pump(n=1):
    for _ in range(n):
        app.update()


def npy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy().astype(np.float64).copy()
    return np.array(x, dtype=np.float64, copy=True)


def T_from(pos, quat_xyzw):
    T = np.eye(4); T[:3, :3] = quat_xyzw_to_matrix(quat_xyzw); T[:3, 3] = pos
    return T


RX180 = np.diag([1.0, -1.0, -1.0, 1.0])          # USD camera (-Z fwd, +Y up) <-> optical (+Z fwd, +Y down)
C_LINK_TO_USDCAM = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # columns: cam x,y,z in link (x fwd, z up)


def quat_wxyz_from_R(R):
    """Unit quaternion (w, x, y, z) of a proper rotation matrix (Shepperd's method)."""
    R = np.asarray(R, float)
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0); w = 0.25 * s
        x, y, z = (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]); x = 0.25 * s
        w, y, z = (R[2, 1] - R[1, 2]) / s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]); y = 0.25 * s
        w, x, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]); z = 0.25 * s
        w, x, y = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s
    q = np.array([w, x, y, z]); q /= np.linalg.norm(q)
    return [float(v) for v in (q if q[0] >= 0 else -q)]


def look_at_R(eye, target):
    z = np.asarray(eye, float) - np.asarray(target, float); z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


# ------------------------------------------------------------------------------------------------ stage
ctx = omni.usd.get_context()
if not os.path.exists(USD):
    raise SystemExit(f"{USD} missing: build it with tools/envs/open_coffee_lab.py --rebuild")
ctx.open_stage(USD)
t0 = time.time(); pump(5)
while True:
    msg, loaded, total = ctx.get_stage_loading_status()
    if total == 0 and time.time() - t0 > 5:
        break
    if time.time() - t0 > 600:
        REPORT["errors"].append("stage load timeout"); break
    pump(1)
stage = ctx.get_stage()
REPORT["load_s"] = round(time.time() - t0, 1)
log("stage loaded", REPORT["load_s"], "s")

session = stage.GetSessionLayer()            # every edit goes to the session layer; the .usda on disk is untouched


def session_set(prim_path, attr, value, tname):
    with Usd.EditContext(stage, session):
        p = stage.GetPrimAtPath(prim_path)
        a = p.GetAttribute(attr) or p.CreateAttribute(attr, tname)
        a.Set(value)


def find(root, pred):
    p0 = stage.GetPrimAtPath(root)
    return [p for p in Usd.PrimRange(p0) if pred(p)] if p0 else []


def art_root(root):
    r = find(root, lambda p: p.HasAPI(UsdPhysics.ArticulationRootAPI))
    return str(r[0].GetPath()) if r else None


use_g1 = not args.no_g1 and bool(stage.GetPrimAtPath(G1_ROOT))
use_go2 = not args.no_go2 and bool(stage.GetPrimAtPath(GO2_ROOT))
if use_g1:
    pin = stage.GetPrimAtPath(G1_PIN)
    REPORT["g1_pin"] = {"path": G1_PIN, "exists": bool(pin), "enabled_at_start": bool(pin.GetAttribute("physics:jointEnabled").Get()) if pin else None}
    if not pin or not REPORT["g1_pin"]["enabled_at_start"]:
        REPORT["errors"].append("G1 dock pin missing or already disabled: refusing to run the G1 (no release gate possible)")
        use_g1 = False
locked = []
if use_g1:   # fingertip joints with lower == upper (left ones at 1 rad while sitting at 0): lock at 0
    for p in find(G1_ROOT, lambda p: p.IsA(UsdPhysics.RevoluteJoint)):
        j = UsdPhysics.RevoluteJoint(p)
        lo, hi = j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()
        if lo is not None and hi is not None and abs(hi - lo) < 1e-6:
            session_set(str(p.GetPath()), "physics:lowerLimit", 0.0, Sdf.ValueTypeNames.Float)
            session_set(str(p.GetPath()), "physics:upperLimit", 0.0, Sdf.ValueTypeNames.Float)
            locked.append((p.GetName(), round(float(lo), 3)))
REPORT["g1_locked_zero_range_joints"] = locked
G1_ART = art_root(G1_ROOT) if use_g1 else None
GO2_ART = art_root(GO2_ROOT) if use_go2 else None
if use_go2 and args.go2_yaw_deg is not None:
    _gp = GO2_ROOT.rsplit("/", 1)[0]
    session_set(_gp, "xformOp:rotateZ", float(args.go2_yaw_deg), Sdf.ValueTypeNames.Float)
    REPORT["go2_dock_yaw_override_deg"] = float(args.go2_yaw_deg)
# Go2 contact counter for evaluation (/ground_truth/collisions): PhysX contact reports on every Go2 rigid body except
# the feet; a contact counts when the other body is not part of the Go2 and not the floor. Evaluation only.
CONTACTS = {"count": 0, "by_body": {}, "errors": None, "enabled": False}
if use_go2:
    try:
        from pxr import PhysxSchema
        _n = 0
        for _pr in Usd.PrimRange(stage.GetPrimAtPath(GO2_ROOT)):
            if _pr.HasAPI(UsdPhysics.RigidBodyAPI) and "foot" not in _pr.GetName().lower():
                with Usd.EditContext(stage, session):
                    _api = PhysxSchema.PhysxContactReportAPI.Apply(_pr)
                    _api.CreateThresholdAttr().Set(0.0)
                _n += 1
        CONTACTS["bodies"] = _n
    except Exception:
        CONTACTS["errors"] = traceback.format_exc()[-600:]
REPORT["articulations"] = {"g1": G1_ART, "go2": GO2_ART}
log("articulations", REPORT["articulations"], "locked", len(locked))

# ------------------------------------------------------------------------------------------------ cameras
cams = {}           # name -> dict(kind, sensor/rig, T fn)
CAM_STATUS = {}
model = M.default_model()
mount = model.sensor_mounts()["d435_link"]
T_torso_d435 = np.array(mount["T_parent"], float)
T_torso_rig = T_torso_d435.copy(); T_torso_rig[:3, :3] = T_torso_d435[:3, :3] @ C_LINK_TO_USDCAM
torso_prim = None
if use_g1:
    tp = find(G1_ROOT, lambda p: p.GetName() == "torso_link" and p.HasAPI(UsdPhysics.RigidBodyAPI))
    torso_prim = str(tp[0].GetPath()) if tp else None
ROOM_CENTRE_XY = (3.353, 6.40)      # coffee lab 22 x 42 ft interior centre (envs/coffee_lab/layout.yaml room)


def robot_start_xy(root):
    try:
        p = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(root)).ExtractTranslation()
        return float(p[0]), float(p[1])
    except Exception:
        return None


def view_from_centre(xy, dist, eye_z, tgt_z):
    """Eye placed `dist` m from the robot toward the room centre, so the view stays inside the room whatever the layout."""
    dx, dy = ROOM_CENTRE_XY[0] - xy[0], ROOM_CENTRE_XY[1] - xy[1]
    n = math.hypot(dx, dy) or 1.0
    return (xy[0] + dist * dx / n, xy[1] + dist * dy / n, eye_z), (xy[0], xy[1], tgt_z)


START_XY = {"g1": robot_start_xy(G1_ART) if use_g1 else None, "go2": robot_start_xy(GO2_ART) if use_go2 else None}
SCENE_CAMS = {}
if START_XY["g1"]:
    SCENE_CAMS["scene_g1"] = view_from_centre(START_XY["g1"], 2.1, 2.1, 0.85)
if START_XY["go2"]:
    SCENE_CAMS["scene_go2"] = view_from_centre(START_XY["go2"], 3.0, 2.4, 0.2)
REPORT["robot_start_xy"] = START_XY
if not args.no_cameras:
    try:
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
        for name, (eye, tgt) in SCENE_CAMS.items():
            if (name == "scene_g1" and not use_g1) or (name == "scene_go2" and not use_go2):
                continue
            path = f"/World/PilotCameras/{name}"
            R = look_at_R(eye, tgt)
            xf = UsdGeom.Xform.Define(stage, path)
            xf.AddTranslateOp().Set(Gf.Vec3d(*eye))
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*quat_wxyz_from_R(R)))
            cam = RtxCamera(f"{path}/cam", tick_rate=args.cam_hz, translations=np.zeros(3), orientations=np.array([1.0, 0, 0, 0]))
            u = UsdGeom.Camera(stage.GetPrimAtPath(f"{path}/cam"))
            Wc, Hc, hfov = 640, 360, 80.0
            ha = 2 * 10.0 * math.tan(math.radians(hfov / 2))
            u.GetFocalLengthAttr().Set(10.0); u.GetHorizontalApertureAttr().Set(ha); u.GetVerticalApertureAttr().Set(ha * Hc / Wc)
            u.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = eye
            fx = Wc / 2 / math.tan(math.radians(hfov / 2))
            cams[name] = {"kind": "scene", "sensor": CameraSensor(cam, resolution=(Hc, Wc), annotators=["rgb"]), "T_world_optical": T @ RX180,
                          "K": {"fx": fx, "fy": fx, "cx": Wc / 2, "cy": Hc / 2, "width": Wc, "height": Hc}}
            CAM_STATUS[name] = "external scene camera (not a robot sensor), RGB 640x360, 80 deg HFOV"
        if use_g1 and torso_prim:
            import d435i_rig as RIG
            p = T_torso_rig[:3, 3]
            rig = RIG.D435iRig(stage, f"{torso_prim}/pilot_head_d435i", p, quat_wxyz_from_R(T_torso_rig[:3, :3]), args.cam_hz, 0)
            T_rig_color = np.eye(4); T_rig_color[0, 3] = RIG.PROFILE["rgb_to_depth_offset_m"]
            cams["g1_head_d435i"] = {"kind": "rig", "rig": rig, "T_rig_color_optical": T_rig_color @ RX180, "K": RIG.K,
                                     "align_backend": RIG.ALIGN_BACKEND, "robot": "g1", "link": "torso_link", "T_link_rig": T_torso_rig}
            CAM_STATUS["g1_head_d435i"] = ("D435i rig (d435i_rig.py, documented observation model, colour-aligned depth) at the G1 URDF "
                                           f"d435_link mount on torso_link {np.round(p, 4).tolist()}, pitch {mount['rpy'][1]:.4f} rad; "
                                           f"{RIG.W}x{RIG.H}; alignment backend {RIG.ALIGN_BACKEND}")
        if use_go2 and not args.no_go2_cam:
            # Go2 front D435i (user addition on the real robot): mount from the sensors suite (configs/robots/go2_sensors.yaml,
            # d435: base -> d435_link, status estimate). Used to find customers (serving workflow step 1).
            import d435i_rig as RIG
            from crossbot.sensors.specs import load_suite
            sen = load_suite("go2").sensors["d435"]
            T_base_rig = np.array(sen.T_parent_sensor, float).copy()
            T_base_rig[:3, :3] = T_base_rig[:3, :3] @ C_LINK_TO_USDCAM
            rig = RIG.D435iRig(stage, f"{GO2_ART}/pilot_front_d435i", T_base_rig[:3, 3], quat_wxyz_from_R(T_base_rig[:3, :3]), args.cam_hz, 1)
            T_rig_color = np.eye(4); T_rig_color[0, 3] = RIG.PROFILE["rgb_to_depth_offset_m"]
            cams["go2_front_d435i"] = {"kind": "rig", "rig": rig, "T_rig_color_optical": T_rig_color @ RX180, "K": RIG.K,
                                       "align_backend": RIG.ALIGN_BACKEND, "robot": "go2", "link": sen.parent_link, "T_link_rig": T_base_rig}
            CAM_STATUS["go2_front_d435i"] = (f"D435i rig on Go2 {sen.parent_link} at the sensors-suite mount {list(sen.xyz)} rpy {list(sen.rpy)} "
                                             f"(estimate, user-added camera); {RIG.W}x{RIG.H}")
    except Exception:
        REPORT["errors"].append({"cameras": traceback.format_exc()})
        log("camera setup failed:\n" + traceback.format_exc())
REPORT["cameras"] = CAM_STATUS

# ------------------------------------------------------------------------------------------------ lidars (sensors workstream API)
LIDARS = {}         # name -> dict(rig, sensor, robot)
if not args.no_lidar:
    try:
        from crossbot.sensors.isaac_rig import attach_lidar
        from crossbot.sensors.specs import load_suite
        for name, robot, root, suite, key in (("g1_mid360", "g1", G1_ROOT, "g1", "mid360"), ("go2_l1", "go2", GO2_ROOT, "go2", "l1")):
            if (robot == "g1" and not use_g1) or (robot == "go2" and not use_go2):
                continue
            sen = load_suite(suite).sensors[key]
            LIDARS[name] = {"rig": attach_lidar(stage, root, sen), "sensor": sen, "robot": robot, "scans": 0, "points": 0, "stats": [], "accum": []}
        REPORT["lidars"] = {k: {"path": v["rig"].path, "frame_id": v["rig"].frame_id, "parent_link": v["sensor"].parent_link,
                                "xyz": v["sensor"].xyz, "rpy": v["sensor"].rpy, "model": v["sensor"].model,
                                "mount_check": getattr(v["rig"], "mount_check", None)} for k, v in LIDARS.items()}
        log("lidars", REPORT["lidars"])
    except Exception:
        REPORT["errors"].append({"lidar_setup": traceback.format_exc()})
        log("lidar setup failed:\n" + traceback.format_exc())

ROS = None
if args.ros != "none":
    try:
        from crossbot.pilot.ros_io import PilotRos
        _lid = next((v["sensor"] for v in LIDARS.values() if v["robot"] == args.ros), None)
        ROS = PilotRos(args.ros, _lid, timeout_s=args.ros_timeout, lidar_mode=args.ros_lidar_mode)
        # perception input: the bridged robot's RGB-D camera, compressed + throttled (Tailscale DERP ~2 MB/s)
        _cam = {"go2": "go2_front_d435i", "g1": "g1_head_d435i"}[args.ros]
        if _cam in cams:
            _opt = f"{_cam}_color_optical_frame"
            ROS.add_camera(_cam, {"go2_front_d435i": "/go2/front_d435i", "g1_head_d435i": "/g1/head_d435i"}[_cam], _opt,
                           cams[_cam]["K"]["color"] if "color" in cams[_cam]["K"] else cams[_cam]["K"], hz=args.ros_cam_hz)
            cams[_cam]["ros_sink"] = ROS.camera_sink(_cam)
            cams[_cam]["ros_static"] = (cams[_cam]["T_link_rig"] @ cams[_cam]["T_rig_color_optical"], _opt)
        REPORT["ros"] = {"robot": args.ros, "topics": ROS.tp, "lidar": getattr(ROS.lidar, "topic", None),
                         "domain_id": os.environ.get("ROS_DOMAIN_ID"), "rmw": os.environ.get("RMW_IMPLEMENTATION")}
        log("ros", REPORT["ros"])
    except Exception:
        REPORT["errors"].append({"ros_setup": traceback.format_exc()})
        log("ros setup failed:\n" + traceback.format_exc())

from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
_vp = view_from_centre(START_XY["g1"] or START_XY["go2"] or ROOM_CENTRE_XY, 2.3, 1.75, 0.8)
set_camera_view(eye=np.array(_vp[0]), target=np.array(_vp[1]), camera_prim_path="/OmniverseKit_Persp")

if ROS is not None:
    ROS.cloud_log_path = os.path.join(RUN, "ros_cloud_pub.jsonl")     # publish-side lidar log, written as it goes

# SIM-ONLY surrogate command shaper (default off; coordinator decision 2026-11-12). Never on the hardware path.
SHAPER, GUARD_STALE = None, None
if args.go2_sim_shaper:
    from crossbot.pilot.command_shaper import ShaperConfig, SurrogateCommandShaper, guard_is_stale as GUARD_STALE
    if ROS is None or args.ros != "go2":
        raise SystemExit("--go2-sim-shaper needs --ros go2 (it shapes Nav2's /cmd_vel behind scan_guard)")
    SHAPER = SurrogateCommandShaper(ShaperConfig.load(args.go2_sim_shaper))
    REPORT["go2_sim_shaper"] = {"enabled": True, "config": args.go2_sim_shaper, **SHAPER.report()}
    log("go2 SIM-ONLY command shaper ON", REPORT["go2_sim_shaper"])
else:
    REPORT["go2_sim_shaper"] = {"enabled": False}

# ------------------------------------------------------------------------------------------------ recorder + hooks
policy_dir = os.environ.get("CROSSBOT_G1_POLICY_DIR", os.path.join(os.path.expanduser("~"), "Dhruv", "policies", "g1"))
policy_files = {}
for rel in ("gr00t_wbc/GR00T-WholeBodyControl-Balance.npz", "gr00t_wbc/GR00T-WholeBodyControl-Walk.npz", "agile/Velocity-Height-G1-History-v0.npz"):
    policy_files["g1/" + rel] = RC.sha256(os.path.join(policy_dir, rel))
policy_files["go2/go2_flat_policy.npz"] = RC.sha256(os.path.join(os.path.expanduser("~"), "Dhruv", "policies", "go2", "go2_flat_policy.npz"))
meta = {"schema": "crossbot-pilot/v1", "stamp": STAMP, "git_head": git("rev-parse", "HEAD"), "git_dirty": git("status", "--porcelain")[:2000],
        "usd": USD, "usd_sha256": RC.sha256(USD), "layout_status": "placeholder floor plan (docs/COFFEE_LAB.md)",
        "physics_hz": PHYS_HZ, "controller_hz": CTRL_HZ, "g1_lower": args.lower, "g1_schedule": g1_sched.spec, "go2_schedule": go2_sched.spec,
        "go2_actuator": args.go2_actuator, "go2_mass": "standard (no randomization)",
        "go2_sim_shaper": REPORT["go2_sim_shaper"], "policy_sha256": policy_files,
        "cameras": {k: {"status": CAM_STATUS.get(k), "K": v.get("K")} for k, v in cams.items()},
        "workstreams": HK.workstream_status(REPO),
        "lidars": {k: {"model": v["sensor"].model, "parent_link": v["sensor"].parent_link, "xyz": v["sensor"].xyz, "rpy": v["sensor"].rpy,
                       "frame_id": v["rig"].frame_id, "mount_source": v["sensor"].mount_source} for k, v in LIDARS.items()},
        "not_claimed": ["coffee manipulation", "navigation (Nav2) control", "agent control", "robot sensor suites (lidar, IMU noise)",
                        "real-robot behaviour"]}
rec = RC.EpisodeRecorder(RUN, meta)
if ROS is not None:
    ROS.publish_meta({"run": os.path.basename(RUN), "created_wall": rec.meta["created_wall"], "robot": args.ros,
                      "note": "created_wall = unix time of the recorder start, just before sim t=0 (laptop clock, NTP)"})
inbox = HK.CommandInbox(os.path.join(RUN, "commands.jsonl"))
live = HK.LiveState(os.path.join(RUN, "live_state.json"))
stop = SF.StopRequest(RUN)

# ------------------------------------------------------------------------------------------------ play + bind
tl = omni.timeline.get_timeline_interface()
tl.play()
if use_go2 and CONTACTS.get("bodies"):
    try:
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools
        _floorish = ("floor", "ground", "dock")

        def _on_contacts(headers, data):
            for h in headers:
                if int(h.type) != 0:          # 0 = CONTACT_FOUND
                    continue
                a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
                mine, other = (a0, a1) if a0.startswith(GO2_ROOT) else (a1, a0)
                if not mine.startswith(GO2_ROOT) or other.startswith(GO2_ROOT) or any(k in other.lower() for k in _floorish):
                    continue
                CONTACTS["count"] += 1
                key = mine.rsplit("/", 1)[-1] + "|" + other.rsplit("/", 1)[-1]
                CONTACTS["by_body"][key] = CONTACTS["by_body"].get(key, 0) + 1
        CONTACTS["_sub"] = get_physx_simulation_interface().subscribe_contact_report_events(_on_contacts)
        CONTACTS["enabled"] = True
    except Exception:
        CONTACTS["errors"] = traceback.format_exc()[-600:]
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402


class Handle:
    def __init__(self, root):
        self.root, self.art, self.valid = root, None, False

    def bind(self):
        view = None
        for _ in range(300):
            view = SimulationManager.get_physics_sim_view()
            if view is not None:
                break
            app.update()
        self.backend = SimulationManager.get_backend() or "numpy"
        self.art = view.create_articulation_view(self.root)
        assert self.art is not None and self.art.count == 1, f"articulation {self.root} not found"
        raw_q, raw_g = self.art.get_dof_positions(), self.art.get_dof_stiffnesses()
        self.dev, self.gdev = getattr(raw_q, "device", None), getattr(raw_g, "device", None)
        if self.backend == "torch":
            import torch
            self.torch = torch
            self.idx0 = torch.tensor([0], dtype=torch.int32, device=self.dev)
        else:
            self.idx0 = np.array([0], dtype=np.int32)
        self.dofs = list(self.art.shared_metatype.dof_names)
        self.links = list(self.art.shared_metatype.link_names)
        self.dof = {n: i for i, n in enumerate(self.dofs)}
        self.valid = True
        return self

    def ten(self, a, gain=False):
        a = np.ascontiguousarray(a, dtype=np.float32)
        return self.torch.as_tensor(a, device=self.gdev if gain else self.dev) if self.backend == "torch" else a

    def state(self):
        tr, vel = npy(self.art.get_root_transforms())[0], npy(self.art.get_root_velocities())[0]
        return npy(self.art.get_dof_positions())[0], npy(self.art.get_dof_velocities())[0], tr, vel


H = {}
pump(2)
if use_g1:
    H["g1"] = Handle(G1_ART).bind()
if use_go2:
    H["go2"] = Handle(GO2_ART).bind()
log("bound", {k: (len(h.dofs), h.backend) for k, h in H.items()})
for name, L_ in LIDARS.items():
    L_["link_idx"] = H[L_["robot"]].links.index(L_["sensor"].parent_link)

# ------------------------------------------------------------------------------------------------ G1 setup (pinned)
S = {"steps": 0, "sim_t": 0.0, "err": None, "released": False, "release_requested": False, "release_t": None, "g1_dead": False,
     "go2_dead": False, "g1_ticks": 0, "go2_ticks": 0, "last_phase": {}, "g1_ms": [], "go2_ms": []}
if use_g1:
    g = H["g1"]
    ctrl = W.G1WholeBodyController(args.lower)
    missing = [n for n in M.BODY_JOINTS if n not in g.dof]
    if missing:
        raise SystemExit(f"G1 USD lacks body joints {missing}")
    g.body = np.array([g.dof[n] for n in M.BODY_JOINTS])
    g.hand_names = [n for n in ctrl.hands.joint_targets() if n in g.dof]
    g.hand = np.array([g.dof[n] for n in g.hand_names])
    g.L = {n: g.links.index(n) for n in ("pelvis", "torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link", "left_ankle_roll_link")}
    q = npy(g.art.get_dof_positions()); q[0, g.body] = ctrl.lower.default_q      # pinned: safe to set the start pose
    g.art.set_dof_positions(g.ten(q), g.idx0); g.art.set_dof_velocities(g.ten(np.zeros_like(q)), g.idx0)
    g.targets = q.copy(); g.art.set_dof_position_targets(g.ten(g.targets), g.idx0)
    g.kp, g.kd = npy(g.art.get_dof_stiffnesses()), npy(g.art.get_dof_dampings())
    g.kp[0, g.hand], g.kd[0, g.hand] = 2.0, 0.05
    arm = npy(g.art.get_dof_armatures()); arm[0, g.hand] = 1e-3; g.art.set_dof_armatures(g.ten(arm), g.idx0)
    g.art.set_dof_stiffnesses(g.ten(g.kp, gain=True), g.idx0); g.art.set_dof_dampings(g.ten(g.kd, gain=True), g.idx0)
    g.ff = np.zeros_like(q)
    gate = SF.ReleaseGate(timeout_s=args.gate_timeout)
    g1_fall = SF.FallMonitor("g1", **SF.G1_FALL)
    q_def = ctrl.lower.default_q
    WR = {"home": {s: ctrl.wrist_pose(s, q_def) for s in ("left", "right")},
          "reach": {"right": ctrl.ik["right"].fk(np.array([-0.6, -0.3, 0.2, 0.9, 0.0, 0.3, 0.0])),
                    "left": ctrl.ik["left"].fk(np.array([-0.6, 0.3, -0.2, 0.9, 0.0, 0.3, 0.0]))}}
    REPORT["g1_wrist_targets_torso"] = {k: {s: np.round(T[:3, 3], 4).tolist() for s, T in v.items()} for k, v in WR.items()}
if use_go2:
    o = H["go2"]
    pol = Go2FlatVelocityPolicy()
    o.pol_names = [n for n in o.dofs]
    missing = [n for n in pol.joint_names if n not in o.dof]
    if missing:
        raise SystemExit(f"Go2 USD lacks policy joints {missing}")
    o.idx = np.array([o.dof[n] for n in pol.joint_names])     # policy order -> articulation index
    q = npy(o.art.get_dof_positions())
    o.targets = q.copy(); o.targets[0, o.idx] = pol.default_joint_pos
    o.art.set_dof_position_targets(o.ten(o.targets), o.idx0)
    o.kp, o.kd = npy(o.art.get_dof_stiffnesses()), npy(o.art.get_dof_dampings())
    if args.go2_actuator == "dcmotor":     # explicit actuator: PhysX drive gains 0, torques from the DC-motor model
        o.kp[0, o.idx] = 0.0; o.kd[0, o.idx] = 0.0
    else:
        o.kp[0, o.idx] = pol.kp; o.kd[0, o.idx] = pol.kd
    o.art.set_dof_stiffnesses(o.ten(o.kp, gain=True), o.idx0); o.art.set_dof_dampings(o.ten(o.kd, gain=True), o.idx0)
    o.tau = np.zeros_like(q)
    o.pt = pol.default_joint_pos.copy()        # targets in policy order
    go2_fall = SF.FallMonitor("go2", **SF.GO2_FALL)
    # Static-map forward guard (Nav2 map + people discs): refuses forward motion into known obstacles at runtime,
    # from the measured pose and heading; it never steers. Scripted walk phases are not edited up front.
    _, _, tr0, _ = o.state()
    try:
        import coffee_layout as CL
        lay = CL.load()
        seats = {p["id"]: p["pos"] for p in CL.all_props(lay)}
        discs = []
        for pp in lay.get("people", []):
            xy = pp.get("pos") or seats.get(pp.get("seat"))
            if xy is not None:
                discs.append((float(xy[0]), float(xy[1]), 0.30))
        mp = PF.with_discs(PF.load_map(os.path.join(REPO, "envs", "coffee_lab", "maps", "coffee_lab.yaml")), discs)
        guard = PF.ForwardGuard(mp, radius=0.40, stop_distance=0.30)
        REPORT["go2_guard"] = {"start_xy": np.round(tr0[:2], 3).tolist(), "start_yaw_deg": round(math.degrees(SF.yaw_from_quat_xyzw(tr0[3:7])), 1),
                               "people_discs": discs, "radius_m": 0.40, "stop_distance_m": 0.30}
    except Exception:
        guard = None
        REPORT["errors"].append({"go2_guard": traceback.format_exc()})


def g1_tick(t):
    g = H["g1"]
    qq, qd, tr, vel = g.state()
    R = quat_xyzw_to_matrix(tr[3:7])
    st = W.RobotState(tr[3:7], R.T @ vel[3:6], qq[g.body], qd[g.body])
    tilt = SF.tilt_deg_from_quat_xyzw(tr[3:7])
    released = S["released"]
    ts = t - S["release_t"] if released else None
    phase, tin = (g1_sched.at(ts) if released else (None, 0.0))
    pname = "gate" if not released else (phase.name if phase else "done")
    ext = (((ROS.command(t) if ROS is not None and args.ros == "g1" else None) or inbox.command("g1", t))
           if pname in ("external", "done") else None)
    if ROS is not None and args.ros == "g1":
        ROS.body_state(t, tr[:3], tr[3:7], R.T @ vel[:3], R.T @ vel[3:6], R)
    cmd = W.BaseCommand()
    up = W.UpperBodyCommand("hold")
    hand_change_t = None
    if stop.at is not None or S["g1_dead"]:
        pname = "stopped" if stop.at is not None else pname
    elif phase is not None and phase.name == "walk":
        cmd = W.BaseCommand(vx=phase.vx, vy=phase.vy, wz=phase.wz)
    elif ext is not None:
        cmd = W.BaseCommand(vx=ext["vx"], vy=ext["vy"], wz=ext["wz"])
    if stop.at is None and phase is not None:
        if phase.name in ("reach", "hands"):
            grasp = SC.hand_grasp(tin) if phase.name == "hands" else "open"
            up = W.UpperBodyCommand("ee", left_pose=WR["reach"]["left"], right_pose=WR["reach"]["right"], left_hand=grasp, right_hand=grasp)
            if phase.name == "hands":
                hand_change_t = max(t0_ for _, t0_ in SC.HAND_CYCLE if tin >= t0_)
        elif phase.name == "home":
            up = W.UpperBodyCommand("ee", left_pose=WR["home"]["left"], right_pose=WR["home"]["right"], left_hand="open", right_hand="open")
    t_c = time.perf_counter()
    out = ctrl.step(cmd, st, up)
    S["g1_ms"].append((time.perf_counter() - t_c) * 1000)
    finite = bool(np.all(np.isfinite(out.q_target)) and np.all(np.isfinite(out.tau_ff)))
    g.targets[0, g.body] = out.q_target
    for n, v in out.hand_targets.items():
        if n in g.dof:
            g.targets[0, g.dof[n]] = v
    if S["g1_ticks"] % 50 == 0:
        g.kp[0, g.body] = out.kp; g.kd[0, g.body] = out.kd
        g.art.set_dof_stiffnesses(g.ten(g.kp, gain=True), g.idx0); g.art.set_dof_dampings(g.ten(g.kd, gain=True), g.idx0)
    if finite:
        g.art.set_dof_position_targets(g.ten(g.targets), g.idx0)
        g.ff[0, g.body] = out.tau_ff
        g.art.set_dof_actuation_forces(g.ten(g.ff, gain=True), g.idx0)
    lt = npy(g.art.get_link_transforms())[0]
    Tt = T_from(lt[g.L["torso_link"], :3], lt[g.L["torso_link"], 3:7])
    werr, rerr = {}, {}
    tgt = WR["reach"] if (phase is not None and phase.name in ("reach", "hands")) else (WR["home"] if phase is not None and phase.name == "home" else None)
    for s in ("left", "right"):
        Tw = np.linalg.inv(Tt) @ T_from(lt[g.L[f"{s}_wrist_yaw_link"], :3], lt[g.L[f"{s}_wrist_yaw_link"], 3:7])
        if tgt is not None:
            werr[s] = round(float(np.linalg.norm(Tw[:3, 3] - tgt[s][:3, 3])) * 1000, 2)
            rerr[s] = round(math.degrees(float(np.linalg.norm(rot_log(tgt[s][:3, :3] @ Tw[:3, :3].T)))), 2)
    hand_q = qq[g.hand]; hand_t = g.targets[0, g.hand]
    r = {"t": round(t, 4), "phase": pname, "pinned": not released, "cmd": out.info["cmd"], "upper_mode": up.mode,
         "pos": tr[:3], "quat_xyzw": tr[3:7], "lin_vel_w": vel[:3], "ang_vel_b": st.root_ang_vel_b, "tilt_deg": round(tilt, 3),
         "yaw": SF.yaw_from_quat_xyzw(tr[3:7]), "q": st.joint_pos, "qd": st.joint_vel, "q_target": out.q_target, "kp": out.kp, "kd": out.kd,
         "tau_ff": out.tau_ff, "hand_cmd": {s: ctrl.hands.cmd[s] for s in ("left", "right")}, "hand_q": hand_q, "hand_target": hand_t,
         "hand_err_rad_max": round(float(np.max(np.abs(hand_q - hand_t))), 4) if len(hand_q) else None,
         "hand_settled": hand_change_t is not None and tin - hand_change_t >= 0.8,
         "wrist_err_mm": werr, "wrist_rot_err_deg": rerr, "tracking": bool(phase is not None and ((phase.name == "reach" and tin >= 1.5) or phase.name == "hands")),
         "ankle_z": round(float(lt[g.L["left_ankle_roll_link"], 2]), 4), "policy": out.info.get("gr00t_policy"), "finite": finite}
    if not released:
        gs = gate.update(t, finite, qq[g.body][:12], out.q_target[:12], qd[g.body], tilt)
        r["gate"] = dict(gate.last, state=gs)
        if gs == "ready" and not S["release_requested"]:
            S["release_requested"] = True
            rec.event(t, "gate_ready", reason=gate.reason, last=gate.last)
        elif gs == "failed" and not S["g1_dead"]:
            S["g1_dead"] = True
            rec.event(t, "gate_failed", reason=gate.reason, last=gate.last)
            REPORT["errors"].append(f"G1 controller initialization failed: {gate.reason}; pin kept engaged")
    else:
        if g1_fall.check(t, float(tr[2]), tilt) and not S["g1_dead"]:
            S["g1_dead"] = True
            g.kp[0, g.body] = 0.0; g.kd[0, g.body] = 2.0     # damping mode
            g.art.set_dof_stiffnesses(g.ten(g.kp, gain=True), g.idx0); g.art.set_dof_dampings(g.ten(g.kd, gain=True), g.idx0)
            g.ff[:] = 0; g.art.set_dof_actuation_forces(g.ten(g.ff, gain=True), g.idx0)
            rec.event(t, "g1_fall", reason=g1_fall.reason)
    if not finite and released:
        S["g1_dead"] = True; rec.event(t, "g1_nonfinite_output")
    S["last_phase"]["g1"] = pname
    S["g1_last"] = {"pos": np.round(tr[:3], 3).tolist(), "yaw_deg": round(math.degrees(r["yaw"]), 1), "phase": pname, "pinned": not released,
                    "tilt_deg": round(tilt, 1), "wrist_err_mm": werr}
    rec.tick("g1", r)
    S["g1_ticks"] += 1


def go2_tick(t):
    sh_info = None
    o = H["go2"]
    qq, qd, tr, vel = o.state()
    R = quat_xyzw_to_matrix(tr[3:7])
    lin_b, ang_b, grav_b = R.T @ vel[:3], R.T @ vel[3:6], R.T @ np.array([0.0, 0.0, -1.0])
    tilt = SF.tilt_deg_from_quat_xyzw(tr[3:7])
    phase, tin = go2_sched.at(t)
    pname = phase.name if phase else "done"
    vx = vy = wz = 0.0
    if stop.at is not None:
        pname = "stopped"
    elif phase is not None and phase.name != "external":
        vx, vy, wz = phase.vx, phase.vy, phase.wz
    elif SHAPER is not None:
        # SIM-ONLY surrogate shaper (default off): ROS /cmd_vel only; watchdog (no fresh /cmd_vel) and scan_guard (not ok /
        # not heard) stops override it and give exact zero. Commands.jsonl is not used in this mode.
        raw = ROS.command(t)
        stale, why = GUARD_STALE(ROS.guard_state, t, SHAPER.cfg.guard_state_max_age_s)
        (vx, vy, wz), sh_info = SHAPER.shape(None if raw is None else (raw["vx"], raw["vy"], raw["wz"]), watchdog_stop=raw is None,
                                             scan_stale=stale)
        sh_info.update(shaped=[vx, vy, wz], stale_reason=why if stale else "")
        if stale and not S.get("go2_shaper_stale"):
            rec.event(t, "go2_shaper_override_scan_stale", reason=why)
        S["go2_shaper_stale"] = stale
    else:
        ext = (ROS.command(t) if ROS is not None and args.ros == "go2" else None) or inbox.command("go2", t)
        if ext is not None:
            vx, vy, wz = ext["vx"], ext["vy"], ext["wz"]
    cmd_req = list(sh_info["requested"] or [0.0, 0.0, 0.0]) if sh_info else [vx, vy, wz]
    guarded = False
    if guard is not None and not S["go2_dead"]:
        vx, vy, wz, guarded = guard.filter(t, tr[:2], SF.yaw_from_quat_xyzw(tr[3:7]), vx, vy, wz)
        if guarded and not S.get("go2_guarded"):
            rec.event(t, "go2_forward_guard", **guard.events[-1]) if guard.events else None
        S["go2_guarded"] = guarded
    if ROS is not None and args.ros == "go2":
        ROS.body_state(t, tr[:3], tr[3:7], lin_b, ang_b, R)
    cmd = VelocityCommand(vx, vy, wz)
    act = None
    if not S["go2_dead"]:
        t_c = time.perf_counter()
        o.pt = pol.step(lin_b, ang_b, grav_b, cmd, qq[o.idx], qd[o.idx])
        S["go2_ms"].append((time.perf_counter() - t_c) * 1000)
        act = pol.last_action.copy()
        o.targets[0, o.idx] = o.pt
        if args.go2_actuator == "implicit":
            o.art.set_dof_position_targets(o.ten(o.targets), o.idx0)
        if go2_fall.check(t, float(tr[2]), tilt):
            S["go2_dead"] = True
            rec.event(t, "go2_fall", reason=go2_fall.reason)
    r = {"t": round(t, 4), "phase": pname, "phase_key": f"{go2_sched.phases.index(phase)}:{pname}" if phase else pname,
         "cmd": [vx, vy, wz], "cmd_requested": cmd_req, "guarded": guarded, "cmd_clamped": cmd.clamped(pol.command_ranges).as_array(), "sport_request": cmd.to_sport_request(),
         "pos": tr[:3], "quat_xyzw": tr[3:7], "yaw": SF.yaw_from_quat_xyzw(tr[3:7]), "lin_vel_b": lin_b, "ang_vel_b": ang_b,
         "gravity_b": grav_b, "tilt_deg": round(tilt, 3), "joint_names": pol.joint_names if S["go2_ticks"] == 0 else None,
         "q": qq[o.idx], "qd": qd[o.idx], "action": act, "q_target": o.pt, "tau": o.tau[0, o.idx], "dead": S["go2_dead"]}
    if sh_info is not None:
        r["sim_shaper"] = sh_info          # requested (raw /cmd_vel) / shaped / override; achieved = lin_vel_b, ang_vel_b
    
    S["last_phase"]["go2"] = pname
    S["go2_last"] = {"pos": np.round(tr[:3], 3).tolist(), "yaw_deg": round(math.degrees(r["yaw"]), 1), "phase": pname, "tilt_deg": round(tilt, 1),
                     "cmd": [vx, vy, wz], "meas_body": [round(float(lin_b[0]), 3), round(float(lin_b[1]), 3), round(float(ang_b[2]), 3)]}
    rec.tick("go2", r)
    S["go2_ticks"] += 1


def go2_torque():
    o = H["go2"]
    qq, qd = npy(o.art.get_dof_positions())[0], npy(o.art.get_dof_velocities())[0]
    if S["go2_dead"]:
        tau = -2.0 * qd[o.idx]                                  # damping only
    else:
        tau = pol.pd_torque(o.pt, qq[o.idx], qd[o.idx])
    o.tau[0, o.idx] = tau
    o.art.set_dof_actuation_forces(o.ten(o.tau, gain=True), o.idx0)


def on_step(dt):
    try:
        S["steps"] += 1
        t = S["steps"] / PHYS_HZ
        S["sim_t"] = t
        if any(not h.valid for h in H.values()):
            return
        if use_go2 and args.go2_actuator == "dcmotor":
            go2_torque()
        if S["steps"] % DEC:
            return
        stop.poll(t)
        inbox.poll(t)
        if use_go2:
            go2_tick(t)
        if use_g1:
            g1_tick(t)
    except Exception:
        S["err"] = traceback.format_exc()


sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)


# ------------------------------------------------------------------------------------------------ release
def release_g1():
    g = H["g1"]
    q0, qd0, tr0, _ = g.state()
    t = S["sim_t"]
    for h in H.values():
        h.valid = False
    session_set(G1_PIN, "physics:jointEnabled", False, Sdf.ValueTypeNames.Bool)
    diag = {"t_release": round(t, 3), "pelvis_before": np.round(tr0[:3], 4).tolist()}
    pump(1)
    for name, h in H.items():
        try:
            x = npy(h.art.get_dof_positions())
            ok = bool(np.all(np.isfinite(x)))
            diag[f"{name}_view_after"] = "valid" if ok else "non-finite"
        except Exception as e:
            diag[f"{name}_view_after"] = f"invalid ({type(e).__name__}: {str(e)[:120]}) -> rebind"
            h.bind()
            if name == "g1":
                q = npy(h.art.get_dof_positions()); q[0] = q0
                h.art.set_dof_positions(h.ten(q), h.idx0)
                h.art.set_dof_velocities(h.ten(np.zeros_like(q)), h.idx0)
                h.art.set_dof_stiffnesses(h.ten(h.kp, gain=True), h.idx0); h.art.set_dof_dampings(h.ten(h.kd, gain=True), h.idx0)
                h.art.set_dof_position_targets(h.ten(h.targets), h.idx0)
            else:
                h.art.set_dof_stiffnesses(h.ten(h.kp, gain=True), h.idx0); h.art.set_dof_dampings(h.ten(h.kd, gain=True), h.idx0)
        h.valid = True
    S["released"] = True
    S["release_t"] = S["sim_t"]
    REPORT["g1_release"] = diag
    rec.event(S["sim_t"], "g1_released", **diag)
    log("G1 released", diag)


# ------------------------------------------------------------------------------------------------ main loop
cap_period = 1.0 / args.cam_hz
last_cap = -1e9
wall0 = time.time()
sim_at_wall0 = 0.0
frames = 0
release_check = None


def lidar_fetch(t):
    for name, L_ in LIDARS.items():
        try:
            scans = L_["rig"].fetch()
            if not scans:
                continue
            h = H[L_["robot"]]
            lt = npy(h.art.get_link_transforms())[0]
            tr = npy(h.art.get_root_transforms())[0]
            T = T_from(lt[L_["link_idx"], :3], lt[L_["link_idx"], 3:7]) @ L_["sensor"].T_parent_sensor
            for sc in scans:
                pw = LS.to_world(sc.xyz, T)
                st = LS.scan_stats(pw, tr[:2])
                st.update({"stamp_ns": int(sc.stamp_ns), "frame_id": sc.frame_id})
                if len(sc.xyz):
                    rr = np.linalg.norm(sc.xyz, axis=1)
                    el = np.degrees(np.arcsin(np.clip(sc.xyz[:, 2] / np.maximum(rr, 1e-9), -1, 1)))
                    st.update({"elev_deg": [round(float(el.min()), 2), round(float(el.max()), 2)],
                               "range_m": [round(float(rr.min()), 3), round(float(rr.max()), 3)],
                               "t_span_ms": round(float(np.ptp(np.asarray(sc.t_offset_ns))) / 1e6, 2)})
                L_["scans"] += 1; L_["points"] += st["n"]; L_["stats"].append(dict(st, t=round(t, 3)))
                if L_["scans"] % 5 == 1 and len(pw):
                    L_["accum"].append(pw[:: max(1, len(pw) // 4000)])
                rec.cloud(name, t, {"xyz": sc.xyz, "t_offset_ns": np.asarray(sc.t_offset_ns)}, T, info=st)
            if ROS is not None and L_["robot"] == args.ros:
                ROS.scans(scans)
        except Exception as e:
            if len(REPORT["errors"]) < 50:
                REPORT["errors"].append(f"lidar {name}: {type(e).__name__}: {e}")


def capture(t):
    for name, c in cams.items():
        try:
            if c["kind"] == "scene":
                d, _ = c["sensor"].get_data("rgb")
                if d is None:
                    continue
                rgb = np.array(d.numpy()[..., :3], dtype=np.uint8)
                rec.frame(name, t, {"rgb": rgb}, c["T_world_optical"])
            else:
                raw = c["rig"].fetch()
                if raw is None:
                    continue
                h = H[c["robot"]]
                if "link_idx" not in c:
                    c["link_idx"] = h.links.index(c["link"])
                lt = npy(h.art.get_link_transforms())[0]
                Tl = T_from(lt[c["link_idx"], :3], lt[c["link_idx"], 3:7])
                rec.frame(name, t, raw, Tl @ c["T_link_rig"] @ c["T_rig_color_optical"], process=c["rig"].process, sink=c.get("ros_sink"))
        except Exception as e:
            if len(REPORT["errors"]) < 50:
                REPORT["errors"].append(f"capture {name}: {type(e).__name__}: {e}")


t_end = max((args.gate_timeout + g1_sched.total) if use_g1 else 0.0, go2_sched.total if use_go2 else 0.0) + 1.0
log("schedules", {"g1": g1_sched.spec, "go2": go2_sched.spec, "t_end_upper_bound": t_end})
rec.event(0.0, "start", g1_schedule=g1_sched.spec, go2_schedule=go2_sched.spec, cameras=list(cams))
try:
    while app.is_running():
        app.update(); frames += 1
        t = S["sim_t"]
        if ROS is not None:
            ROS.clock(t)
            if not S.get("ros_static_sent") and t > 0.0 and H.get(args.ros) is not None:
                # world (coffee-lab frame = memory 'map') -> SLAM map (robot start footprint), and base -> camera optical
                _, _, _tr0, _ = H[args.ros].state()
                yaw0 = SF.yaw_from_quat_xyzw(_tr0[3:7])
                Tw = np.eye(4); Tw[:2, :2] = [[math.cos(yaw0), -math.sin(yaw0)], [math.sin(yaw0), math.cos(yaw0)]]; Tw[:2, 3] = _tr0[:2]
                st = [(Tw, "world", "map")]
                for c_ in cams.values():
                    if "ros_static" in c_:
                        st.append((c_["ros_static"][0], ROS.tp["base_frame"], c_["ros_static"][1]))
                ROS.static_tf(st)
                S["ros_static_sent"] = True
                REPORT.setdefault("ros", {})["world_to_map"] = {"xy": np.round(_tr0[:2], 4).tolist(), "yaw": round(yaw0, 5), "t": round(t, 3),
                    "note": "SLAM map origin = robot start footprint; declared from the simulator start pose (hardware: calibrate)"}
            ROS.flush_cameras()
            if CONTACTS.get("enabled"):
                ROS.collisions(CONTACTS["count"])
            ROS.spin()
        if S["err"]:
            REPORT["errors"].append({"step_callback": S["err"]}); rec.event(t, "error", trace=S["err"][-2000:]); stop.request(t, "controller exception")
            S["err"] = None
        if use_g1 and S["release_requested"] and not S["released"]:
            release_g1()
            release_check = {"t": S["sim_t"], "z0": None}
        if release_check is not None and use_g1 and S["sim_t"] - release_check["t"] > 0.5 and "pelvis_moved" not in REPORT.get("g1_release", {}):
            _, _, trn, veln = H["g1"].state()
            REPORT["g1_release"]["pelvis_after_0p5s"] = np.round(trn[:3], 4).tolist()
            REPORT["g1_release"]["pelvis_moved"] = bool(np.linalg.norm(trn[:3] - np.array(REPORT["g1_release"]["pelvis_before"])) > 1e-4 or np.linalg.norm(veln) > 1e-4)
            rec.event(S["sim_t"], "release_check", **{k: v for k, v in REPORT["g1_release"].items() if k != "t"})
        if LIDARS:
            lidar_fetch(t)
        if cams and t - last_cap >= cap_period - 1e-9:
            capture(t); last_cap = t
        g1_done = (not use_g1) or S["g1_dead"] or (S["released"] and S["sim_t"] - S["release_t"] >= g1_sched.total and t >= args.duration)
        go2_done = (not use_go2) or S["go2_dead"] or t >= max(go2_sched.total, args.duration)
        live.maybe_write(time.time(), {"t": round(t, 3), "wall": time.time(), "run": RUN, "g1": S.get("g1_last"), "go2": S.get("go2_last"),
                                        "stop": stop.at, "inbox": {"accepted": inbox.accepted, "rejected": len(inbox.rejected)}})
        if (g1_done and go2_done and t > 1.0) or stop.finished(t):
            break
        if time.time() - wall0 > args.max_wall:
            REPORT["errors"].append(f"wall-clock limit {args.max_wall}s reached at sim t={t:.2f}s"); break
except Exception:
    REPORT["errors"].append({"main_loop": traceback.format_exc()})
wall = time.time() - wall0
REPORT["timing"] = {"sim_seconds": round(S["sim_t"], 3), "wall_seconds": round(wall, 2), "real_time_factor": round(S["sim_t"] / max(wall, 1e-6), 3),
                    "render_fps": round(frames / max(wall, 1e-6), 1), "physics_steps": S["steps"],
                    "g1_controller_ms_median": round(float(np.median(S["g1_ms"])), 3) if S["g1_ms"] else None,
                    "go2_policy_ms_median": round(float(np.median(S["go2_ms"])), 3) if S["go2_ms"] else None}
log("timing", REPORT["timing"])
if SHAPER is not None:
    REPORT["go2_sim_shaper"].update(SHAPER.report())
if ROS is not None:
    REPORT.setdefault("ros", {}).update(ROS.report())
    try:
        ROS.dump_cloud_log(os.path.join(RUN, "ros_cloud_pub.jsonl"))
    except Exception as e:
        REPORT["errors"].append(f"cloud publish log: {e}")
    ROS.close()

# ------------------------------------------------------------------------------------------------ hold + close
sub_keep = sub
if args.hold > 0 and app.is_running():
    log(f"holding {args.hold}s (robots keep balancing on zero commands; not recorded)")
    stop.request(S["sim_t"], "end of pilot (hold)")
    th = time.time()
    while time.time() - th < args.hold and app.is_running():
        app.update()
sub = None; sub_keep = None
rec.event(S["sim_t"], "end", stop=stop.reason or None)
rec.close()


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


try:
    if use_go2:
        g2 = read_jsonl(os.path.join(RUN, "states", "go2.jsonl"))
        REPORT["go2"] = {"phases": MT.go2_phase_summary(g2), "guard_events": guard.events if guard is not None else None, "fell": go2_fall.fell_at, "fall_reason": go2_fall.reason, "ticks": len(g2),
                         "schedule": go2_sched.spec, "actuator": args.go2_actuator}
    if use_g1:
        g1r = read_jsonl(os.path.join(RUN, "states", "g1.jsonl"))
        REPORT["g1"] = {"lower": args.lower, "gate": {"state": gate.state, "reason": gate.reason, "last": gate.last}, "fell": g1_fall.fell_at,
                        "fall_reason": g1_fall.reason, **MT.g1_summary(g1r), "schedule": g1_sched.spec}
        pinned = [r for r in g1r if r["pinned"]]
        if pinned:
            REPORT["g1"]["ankle_z_pinned_last"] = pinned[-1]["ankle_z"]
except Exception:
    REPORT["errors"].append({"metrics": traceback.format_exc()})
try:
    if cams:
        REPORT["preview"] = RC.build_preview(RUN, [c for c in ("scene_g1", "g1_head_d435i", "scene_go2") if c in cams], fps=args.cam_hz)
except Exception:
    REPORT["errors"].append({"preview": traceback.format_exc()})
try:
    if LIDARS:
        lsum = {}
        for name, L_ in LIDARS.items():
            st = L_["stats"]
            free = [x for x in st if not (L_["robot"] == "g1" and S["release_t"] is not None and x["t"] < S["release_t"])]
            lsum[name] = {"scans": L_["scans"], "points_per_scan_mean": round(L_["points"] / max(1, L_["scans"]), 1),
                          "scan_rate_hz": round(L_["scans"] / max(S["sim_t"], 1e-6), 2),
                          "floor_points_mean": round(float(np.mean([x["floor"] for x in st])), 1) if st else None,
                          "near_low_points_mean": round(float(np.mean([x["near_low"] for x in free])), 1) if free else None,
                          "near_low_min_xy_m": min([x["near_low_min_xy_m"] for x in free if x["near_low_min_xy_m"] is not None], default=None),
                          "z_range_m": [min([x["z_min"] for x in st if x["z_min"] is not None], default=None),
                                        max([x["z_max"] for x in st if x["z_max"] is not None], default=None)]}
        REPORT["lidar"] = lsum
        mp = PF.load_map(os.path.join(REPO, "envs", "coffee_lab", "maps", "coffee_lab.yaml"))
        colors = {"g1_mid360": (200, 90, 20), "go2_l1": (20, 120, 230)}
        layers = [(np.concatenate(L_["accum"]) if L_["accum"] else np.zeros((0, 3)), colors.get(n, (0, 0, 0))) for n, L_ in LIDARS.items()]
        rb = []
        for n, L_ in LIDARS.items():
            last = S.get(f"{L_['robot']}_last")
            if last:
                rb.append((last["pos"][0], last["pos"][1], colors.get(n, (0, 0, 0)), n))
        REPORT["lidar_topdown"] = LS.topdown(os.path.join(RUN, "lidar_topdown.png"), mp, layers, rb)
except Exception:
    REPORT["errors"].append({"lidar_summary": traceback.format_exc()})
REPORT["go2_contacts"] = {k: v for k, v in CONTACTS.items() if k != "_sub"}
try:   # final viewport screenshot (the visible Isaac window)
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
    capture_viewport_to_file(get_active_viewport(), os.path.join(RUN, "viewport_end.png"))
    for _ in range(20):
        app.update()
    REPORT["viewport_end"] = os.path.exists(os.path.join(RUN, "viewport_end.png"))
except Exception:
    REPORT["errors"].append({"viewport_capture": traceback.format_exc()[-400:]})
REPORT["frames"] = rec.meta.get("frames"); REPORT["frames_dropped"] = rec.meta.get("frames_dropped"); REPORT["write_errors"] = rec.meta.get("write_errors")
REPORT["inbox"] = {"accepted": inbox.accepted, "rejected": inbox.rejected[:10]}
REPORT["workstreams"] = meta["workstreams"]
with open(os.path.join(RUN, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(REPORT, f, indent=1, default=RC._json_default)
print("PILOT_SUMMARY " + json.dumps({k: REPORT.get(k) for k in ("run_dir", "timing", "g1_release", "errors")}, default=RC._json_default)[:4000], flush=True)
tl.stop()
app.close()
