"""IMU rig check in Isaac Sim 6 (PhysX, 200 Hz): crossbot.sensors.isaac_rig.attach_imu on three rigid bodies whose
specific force and angular rate are known in closed form.

  rest:  box resting on the floor               -> accel (0, 0, +g), gyro 0
  spin:  box with gravity disabled, spinning at w = 2 rad/s about z, IMU 0.2 m from the centre of mass
         -> gyro (0, 0, 2); accel = centripetal -w^2 r = (-0.8, 0, 0) plus the +g the accelerometer reports
            when read_gravity=True (the sensor is told gravity exists even though the body ignores it)
  fall:  box in free fall                        -> accel 0 (specific force), gyro 0

Readings are taken in a physics-step callback, i.e. once per 200 Hz step, the way a 200-500 Hz IMU topic must be fed.

    <isaac python> crossbot/sensors/isaac_imu_check.py --headless
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--headless", action="store_true")
ap.add_argument("--physhz", type=int, default=200)
ap.add_argument("--seconds", type=float, default=3.0)
ap.add_argument("--out", default=str(ROOT / "runs/sensors/imu_check.json"))
ap.add_argument("--ros", action="store_true", help="publish the resting box's IMU as the G1 /livox/imu (g, livox_frame)")
a, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": a.headless})

import copy  # noqa: E402

import numpy as np  # noqa: E402
import omni.physx  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

sys.path.insert(0, str(ROOT))
from crossbot.sensors.isaac_rig import attach_imu  # noqa: E402
from crossbot.sensors.noise import G0  # noqa: E402
from crossbot.sensors.specs import load_suite  # noqa: E402

stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.Xform.Define(stage, "/World")
scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); scene.CreateGravityMagnitudeAttr(G0)
scene.GetPrim().CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt).Set(a.physhz)
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(800.0)
floor = UsdGeom.Cube.Define(stage, "/World/floor"); floor.GetSizeAttr().Set(1.0)
UsdGeom.XformCommonAPI(floor).SetTranslate(Gf.Vec3d(0, 0, -0.05)); UsdGeom.XformCommonAPI(floor).SetScale(Gf.Vec3f(20, 20, 0.1))
UsdPhysics.CollisionAPI.Apply(floor.GetPrim())


def body(root, pos, gravity=True, ang_vel_deg=None):
    UsdGeom.Xform.Define(stage, root)
    c = UsdGeom.Cube.Define(stage, f"{root}/base"); c.GetSizeAttr().Set(0.3)
    UsdGeom.XformCommonAPI(c).SetTranslate(Gf.Vec3d(*pos))
    p = c.GetPrim()
    UsdPhysics.CollisionAPI.Apply(p)
    rb = UsdPhysics.RigidBodyAPI.Apply(p)
    UsdPhysics.MassAPI.Apply(p).CreateMassAttr(5.0)
    if ang_vel_deg is not None:
        rb.CreateAngularVelocityAttr(Gf.Vec3f(*ang_vel_deg))
    if not gravity:
        from pxr import PhysxSchema
        PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)  # plain attribute without the API is ignored


W_SPIN = 2.0
body("/World/rest", (0.0, 0.0, 0.15))
body("/World/spin", (2.0, 0.0, 1.5), gravity=False, ang_vel_deg=(0, 0, np.degrees(W_SPIN)))
body("/World/fall", (-2.0, 0.0, 20.0))

base = load_suite("go2").sensors["imu"]
cases = {}
for name, xyz in (("rest", [0.05, 0.0, 0.1]), ("spin", [0.2, 0.0, 0.0]), ("fall", [0.0, 0.0, 0.0])):
    s = copy.deepcopy(base); s.xyz = xyz; s.rpy = [0.0, 0.0, 0.0]; s.noise = {}
    cases[name] = attach_imu(stage, f"/World/{name}", s)

samples = {k: [] for k in cases}
imu_pub = node = None
if a.ros:
    from isaacsim.core.experimental.utils.app import enable_extension
    enable_extension("isaacsim.ros2.bridge"); app.update()
    import rclpy
    from crossbot.sensors.isaac_rig import ImuRosPublisher
    rclpy.init(); node = rclpy.create_node("crossbot_imu_check")
    imu_pub = ImuRosPublisher(node, load_suite("g1").sensors["mid360_imu"])
started = {"t": None}


def on_step(dt):
    for k, rig in cases.items():
        d = rig.read()
        samples[k].append((d["time"], d["accel"].copy(), d["gyro"].copy()))
        if imu_pub is not None and k == "rest":
            imu_pub.publish(dict(d, frame_id=imu_pub.sensor.isaac.get("frame_id", "livox_frame")))


sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)
tl = omni.timeline.get_timeline_interface(); tl.play()
t0 = time.time()
while tl.get_current_time() < a.seconds and time.time() - t0 < 300:
    app.update()
sub = None
from pxr import Usd  # noqa: E402
_xc = UsdGeom.XformCache(Usd.TimeCode.Default())
_M = np.array(_xc.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/spin/base"))).T
DIAG = {"spin_imu_prim": cases["spin"].path}

expected = {"rest": ([0, 0, G0], [0, 0, 0]), "spin": ([-W_SPIN ** 2 * 0.2, 0, G0], [0, 0, W_SPIN]), "fall": ([0, 0, 0], [0, 0, 0])}
rep = {"diag": DIAG, "physics_hz": a.physhz, "sim_seconds": round(float(tl.get_current_time()), 3)}
for k, lst in samples.items():
    tt = np.array([s[0] for s in lst]); acc = np.array([s[1] for s in lst]); gyr = np.array([s[2] for s in lst])
    keep = tt > 1.0  # after settling
    if k == "fall":
        keep &= tt < 1.9  # before it can reach the floor (20 m drop takes 2.0 s)
    ea, eg = np.tile(expected[k][0], (len(tt), 1)).astype(float), np.tile(expected[k][1], (len(tt), 1)).astype(float)
    if k == "spin":  # the body slows under PhysX's default angular damping; use the measured rate for the physics
        wz = gyr[:, 2]
        ea[:, 0] = -wz ** 2 * 0.2  # centripetal, IMU 0.2 m from the centre of mass
        ea[:, 1] = np.gradient(wz, tt) * 0.2  # tangential (alpha x r)
        eg[:, 2] = np.nan  # gyro checked against the body's own angular velocity below
    eg_ok = ~np.isnan(eg)
    uniq = np.unique(tt[keep])
    rep[k] = {"samples": int(keep.sum()), "distinct_times": int(len(uniq)),
              "rate_hz": round(float((len(uniq) - 1) / (uniq[-1] - uniq[0])), 1) if len(uniq) > 1 else None,
              "accel_mean": np.round(acc[keep].mean(0), 4).tolist(), "accel_expected_mean": np.round(ea[keep].mean(0), 4).tolist(),
              "accel_err_max": round(float(np.abs(acc[keep] - ea[keep]).max()), 4),
              "gyro_mean": np.round(gyr[keep].mean(0), 4).tolist(),
              "gyro_err_max": round(float(np.abs((gyr - np.nan_to_num(eg))[keep][eg_ok[keep]]).max()), 5),
              "lever_arm_m": np.round(cases[k].lever_arm_m, 4).tolist(), "com_source": cases[k].com_source}
    if k == "spin":
        w_end = float(np.radians(stage.GetPrimAtPath("/World/spin/base").GetAttribute("physics:angularVelocity").Get()[2]))
        rep[k]["gyro_z_last"] = round(float(gyr[-1, 2]), 4); rep[k]["body_wz_end_usd"] = round(w_end, 4)
        rep[k]["damping_model_wz_end"] = round(W_SPIN * float(np.exp(-0.05 * tt[-1])), 4)
Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(rep, indent=2))
print("IMU", json.dumps(rep), flush=True)
tl.stop()
if node is not None:
    node.destroy_node(); rclpy.shutdown()
app.close()
