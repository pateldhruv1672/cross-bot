"""Headless end-to-end check of the sensor rig on the Spark: G1 (MID-360 on torso_link) and Go2 (L1 on base) mounted
on stand-in link prims in a known box room, fetched through isaac_rig and published on the real-robot topics.

Checks: points per second, returns agree with the analytic room after transforming sensor-frame points with the
URDF mount and link pose, and that ROS messages leave Isaac with the drivers' frame ids and field layouts
(a separate subscriber, crossbot/sensors/ros_contract_probe.py, verifies them on the wire).

    ROS_DOMAIN_ID=77 RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DISTRO=jazzy \
      ~/Dhruv/IsaacSim/_build/linux-aarch64/release/python.sh crossbot/sensors/isaac_rig_smoke.py --seconds 8
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=8.0, help="simulated seconds")
ap.add_argument("--no-ros", action="store_true")
ap.add_argument("--out", default=str(ROOT / "runs/sensors/rig_smoke.json"))
a, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "enable_motion_bvh": True})

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

sys.path.insert(0, str(ROOT))
from crossbot.sensors.isaac_rig import LidarRosPublisher, attach_lidar  # noqa: E402
from crossbot.sensors.ros_contract import ScanRechunker  # noqa: E402
from crossbot.sensors.specs import load_suite, transform  # noqa: E402

stage = omni.usd.get_context().get_stage()
UsdGeom.Xform.Define(stage, "/World")
lo, hi = np.array([-4.0, -3.0, 0.0]), np.array([4.0, 3.0, 3.0])
ctr, ext, wall = (lo + hi) / 2, hi - lo, 0.1
for i, (axis, side) in enumerate([(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)]):
    c = ctr.copy(); c[axis] = (lo if side < 0 else hi)[axis] + side * wall / 2
    size = ext + 2 * wall; size[axis] = wall
    cube = UsdGeom.Cube.Define(stage, f"/World/wall_{i}"); cube.GetSizeAttr().Set(1.0)
    x = UsdGeom.XformCommonAPI(cube); x.SetTranslate(Gf.Vec3d(*map(float, c))); x.SetScale(Gf.Vec3f(*map(float, size)))

# stand-in robots: link prims at known poses (a real scene passes the imported robot root instead)
LINKS = {"g1": ("/World/G1", "torso_link", [0.5, -0.5, 0.80]), "go2": ("/World/Go2", "base", [-1.5, 1.0, 0.32])}
for robot, (root, link, pos) in LINKS.items():
    UsdGeom.Xform.Define(stage, root)
    lx = UsdGeom.Xform.Define(stage, f"{root}/{link}")
    UsdGeom.XformCommonAPI(lx).SetTranslate(Gf.Vec3d(*pos))

suites = {"g1": load_suite("g1"), "go2": load_suite("go2")}
rigs = {"g1": attach_lidar(stage, "/World/G1", suites["g1"].sensors["mid360"]),
        "go2": attach_lidar(stage, "/World/Go2", suites["go2"].sensors["l1"])}

node = pubs = clock_pub = None
if not a.no_ros:
    from isaacsim.core.experimental.utils.app import enable_extension
    enable_extension("isaacsim.ros2.bridge"); app.update()
    import rclpy
    from rosgraph_msgs.msg import Clock
    rclpy.init(); node = rclpy.create_node("crossbot_sensor_rig_smoke")
    pubs = {r: LidarRosPublisher(node, suites[r].sensors[k]) for r, k in (("g1", "mid360"), ("go2", "l1"))}
    clock_pub = node.create_publisher(Clock, "/clock", 10)
rechunk = ScanRechunker(1.0 / suites["go2"].sensors["l1"].isaac["republish_hz"])

stats = {r: {"scans": 0, "points": 0, "errs": [], "stamps": []} for r in rigs}
go2_msgs = []
tl = omni.timeline.get_timeline_interface(); tl.play()
t0 = time.time(); updates = 0
while True:
    app.update(); updates += 1
    sim_t = tl.get_current_time()
    if clock_pub is not None:
        from builtin_interfaces.msg import Time
        clock_pub.publish(type(clock_pub.msg_type())(clock=Time(sec=int(sim_t), nanosec=int((sim_t % 1) * 1e9))))
    for r, rig in rigs.items():
        root, link, pos = LINKS[r]
        s = rig.sensor
        T = transform(pos, [0, 0, 0]) @ s.T_parent_sensor
        for scan in rig.fetch():
            st = stats[r]; st["scans"] += 1; st["points"] += len(scan.xyz); st["stamps"].append(scan.stamp_ns)
            pw = (T[:3, :3] @ scan.xyz.T).T
            o = T[:3, 3]
            rng = np.linalg.norm(pw, axis=1); d = pw / rng[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                tt = np.where(d > 0, (hi - o) / d, np.where(d < 0, (lo - o) / d, np.inf)).min(axis=1)
            st["errs"].append(np.abs(rng - tt))
            if pubs is not None:
                if r == "g1":
                    pubs[r].publish(scan)
                else:  # Go2 software republishes the cloud at ~15 Hz
                    rechunk.push(scan.stamp_ns * 1e-9 + scan.t_offset_ns * 1e-9, scan.xyz, emitter=scan.emitter)
        if r == "go2" and pubs is not None:
            from crossbot.sensors.isaac_rig import LidarScan
            for t_end, xyz, ex, t_rel in rechunk.pop(sim_t):
                go2_msgs.append(len(xyz))
                pubs["go2"].publish(LidarScan(xyz.astype(np.float32), (t_rel * 1e9).astype(np.int64),
                                              ex.get("emitter", np.zeros(len(xyz), np.int32)),
                                              int((t_end - 1.0 / 15) * 1e9), rig.frame_id))
    if node is not None:
        rclpy.spin_once(node, timeout_sec=0.0)
    if sim_t >= a.seconds or time.time() - t0 > 600:
        break

rep = {"sim_seconds": round(float(tl.get_current_time()), 3), "updates": updates, "wall_s": round(time.time() - t0, 1)}
for r, st in stats.items():
    e = np.concatenate(st["errs"]) if st["errs"] else np.zeros(0)
    span = (st["stamps"][-1] - st["stamps"][0]) / 1e9 if len(st["stamps"]) > 1 else 0
    rep[r] = {"sensor": rigs[r].sensor.model, "prim": rigs[r].path, "frame_id": rigs[r].frame_id, "scans": st["scans"],
              "points_per_scan_mean": round(st["points"] / max(st["scans"], 1), 1),
              "scan_rate_hz_from_stamps": round((len(st["stamps"]) - 1) / span, 2) if span else None,
              "range_abs_err_m_median": round(float(np.median(e)), 4) if len(e) else None,
              "range_abs_err_m_p99": round(float(np.percentile(e, 99)), 4) if len(e) else None}
rep["go2_republished_msgs"] = len(go2_msgs)
rep["go2_points_per_msg_mean"] = round(float(np.mean(go2_msgs)), 1) if go2_msgs else None
Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(rep, indent=2))
print("RIG", json.dumps(rep), flush=True)
tl.stop()
if node is not None:
    node.destroy_node(); rclpy.shutdown()
app.close()
