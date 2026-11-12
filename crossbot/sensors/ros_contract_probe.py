"""Subscribe to a robot's lidar/IMU topics and report what arrives (type, frame_id, rate, fields, point counts).
Same check works against the simulator and against the real robot.

    source /opt/ros/jazzy/setup.bash && /usr/bin/python3 crossbot/sensors/ros_contract_probe.py --robot g1 --seconds 10
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import rclpy  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import Imu, PointCloud2  # noqa: E402

from crossbot.sensors.specs import load_suite  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--robot", choices=["g1", "go2"], required=True)
ap.add_argument("--seconds", type=float, default=10.0)
ap.add_argument("--out", default="")
a, rest = ap.parse_known_args()
suite = load_suite(a.robot)
want = {t.name: t for s in suite.sensors.values() for t in s.topics
        if t.type in ("sensor_msgs/msg/PointCloud2", "sensor_msgs/msg/Imu")}
rclpy.init(args=rest)
node = rclpy.create_node(f"{a.robot}_contract_probe")
seen = {n: {"count": 0, "frames": set(), "fields": None, "point_step": None, "width": []} for n in want}


def cb(name):
    def f(m):
        s = seen[name]; s["count"] += 1; s["frames"].add(m.header.frame_id)
        if isinstance(m, PointCloud2):
            s["fields"] = [(x.name, x.offset, x.datatype) for x in m.fields]; s["point_step"] = m.point_step
            s["width"].append(m.width)
    return f


for n, t in want.items():
    node.create_subscription(PointCloud2 if t.type.endswith("PointCloud2") else Imu, n, cb(n), qos_profile_sensor_data)
t0 = time.time()
while time.time() - t0 < a.seconds:
    rclpy.spin_once(node, timeout_sec=0.05)
dur = time.time() - t0
rep = {}
for n, s in seen.items():
    t = want[n]
    rep[n] = {"count": s["count"], "rate_hz_wall": round(s["count"] / dur, 2), "frame_ids": sorted(s["frames"]),
              "frame_ok": s["frames"] == {t.frame_id} if s["count"] else None, "point_step": s["point_step"],
              "fields": s["fields"], "points_per_msg_mean": round(sum(s["width"]) / len(s["width"]), 1) if s["width"] else None}
print(json.dumps(rep, indent=1))
if a.out:
    Path(a.out).write_text(json.dumps(rep, indent=2))
