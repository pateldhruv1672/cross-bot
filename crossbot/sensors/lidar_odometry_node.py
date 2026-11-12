"""ROS 2 node: estimated odometry from the robot's own lidar (KISS-ICP, crossbot.sensors.lidar_odometry).

Subscribes to the robot's real lidar topic (G1 /livox/lidar in the livox_ros_driver2 layout, Go2 /utlidar/cloud in
the unilidar layout), publishes nav_msgs/Odometry and optionally the odom -> base TF. Base frame defaults to the lidar's
parent link from the suite (G1 torso_link, Go2 base); the static base<-sensor mount comes from the suite YAML.
With --base-frame <other> (e.g. pelvis) the sensor pose is mapped through TF (robot_state_publisher) at each scan.

Measured in simulation (docs/SENSORS.md): G1 MID-360 0.29 % drift over 15.8 m; Go2 L1 fails (its downward-looking
dome sees mostly the floor), so the Go2 needs leg-inertial odometry (on hardware: /sportmodestate from its onboard
estimator).

    source /opt/ros/jazzy/setup.bash
    ~/Dhruv/envs/ros_py312/bin/python crossbot/sensors/lidar_odometry_node.py --robot g1 --use-sim-time --tf
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import PointCloud2  # noqa: E402

from crossbot.sensors.deskew import _mat_to_quat  # noqa: E402
from crossbot.sensors.lidar_odometry import LidarOdometry  # noqa: E402
from crossbot.sensors.specs import load_suite  # noqa: E402

LIDAR = {"g1": "mid360", "go2": "l1"}


def cloud_to_xyz_t(msg: PointCloud2):
    """(N,3) xyz and per-point seconds since header.stamp, for the Livox and unilidar layouts."""
    names = {f.name: f for f in msg.fields}
    dt = {7: np.float32, 8: np.float64, 2: np.uint8, 4: np.uint16, 6: np.uint32}
    dtype = np.dtype({"names": [f.name for f in msg.fields], "formats": [dt[f.datatype] for f in msg.fields],
                      "offsets": [f.offset for f in msg.fields], "itemsize": msg.point_step})
    a = np.frombuffer(bytes(msg.data), dtype=dtype, count=msg.width * msg.height)
    xyz = np.stack([a["x"], a["y"], a["z"]], axis=1).astype(np.float64)
    stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
    if "timestamp" in names:  # livox: absolute ns
        t = (a["timestamp"].astype(np.float64) - stamp_ns) * 1e-9
    elif "time" in names:  # unilidar: seconds relative to header.stamp
        t = a["time"].astype(np.float64)
    else:
        t = np.zeros(len(xyz))
    ok = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) > 0)
    return xyz[ok], t[ok], stamp_ns * 1e-9


class LidarOdometryNode(Node):
    def __init__(self, a):
        super().__init__(f"{a.robot}_lidar_odometry")
        if a.use_sim_time:
            self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        sen = load_suite(a.robot).sensors[LIDAR[a.robot]]
        self.sensor_frame = sen.isaac.get("frame_id", sen.child_link)
        self.base_frame = a.base_frame or sen.parent_link
        self.odom_frame = a.odom_frame
        self.static_mount = self.base_frame == sen.parent_link
        T_bs = sen.T_parent_sensor if self.static_mount else np.eye(4)
        self.odo = LidarOdometry(T_bs, voxel_size=a.voxel, min_range=a.min_range, max_range=a.max_range)
        topic = next(t.name for t in sen.topics if t.type == "sensor_msgs/msg/PointCloud2")
        self.create_subscription(PointCloud2, topic, self.on_cloud, qos_profile_sensor_data)
        self.pub = self.create_publisher(Odometry, a.odom_topic, 10)
        self.tfb = None
        if a.tf:
            from tf2_ros import TransformBroadcaster
            self.tfb = TransformBroadcaster(self)
        self.tf_buffer = None
        if not self.static_mount:
            from tf2_ros import Buffer, TransformListener
            self.tf_buffer = Buffer(); self.tf_listener = TransformListener(self.tf_buffer, self)
        self.T_bs0 = None
        self.last = None
        self.log = open(a.log, "w") if a.log else None
        self.get_logger().info(f"{topic} -> {a.odom_topic} ({self.odom_frame} -> {self.base_frame})")

    def _T_base_sensor(self, stamp):
        from rclpy.time import Time
        tr = self.tf_buffer.lookup_transform(self.base_frame, self.sensor_frame, Time(seconds=stamp))
        q, p = tr.transform.rotation, tr.transform.translation
        from crossbot.sensors.specs import quat_wxyz_to_matrix
        T = np.eye(4); T[:3, :3] = quat_wxyz_to_matrix([q.w, q.x, q.y, q.z]); T[:3, 3] = [p.x, p.y, p.z]
        return T

    def on_cloud(self, msg):
        xyz, t, stamp = cloud_to_xyz_t(msg)
        if len(xyz) < 100:
            return
        mid, T_ob, T_s0_s = self.odo.update(xyz, t, stamp)
        if not self.static_mount:
            try:
                T_bs = self._T_base_sensor(mid)
            except Exception as e:  # TF not yet available
                self.get_logger().warn(f"no TF {self.base_frame}<-{self.sensor_frame}: {e}", throttle_duration_sec=5.0)
                return
            if self.T_bs0 is None:
                self.T_bs0 = T_bs
            T_ob = self.T_bs0 @ T_s0_s @ np.linalg.inv(T_bs)
        q = _mat_to_quat(T_ob[:3, :3])[0]
        sec = int(mid)
        od = Odometry()
        od.header.stamp.sec, od.header.stamp.nanosec = sec, int((mid - sec) * 1e9) % 1000000000
        od.header.frame_id, od.child_frame_id = self.odom_frame, self.base_frame
        p = od.pose.pose.position; p.x, p.y, p.z = (float(v) for v in T_ob[:3, 3])
        o = od.pose.pose.orientation; o.w, o.x, o.y, o.z = (float(v) for v in q)
        if self.last is not None and mid > self.last[0]:
            dt = mid - self.last[0]
            dT = np.linalg.inv(self.last[1]) @ T_ob  # body-frame motion
            v = od.twist.twist.linear; v.x, v.y, v.z = (float(x) for x in dT[:3, 3] / dt)
            w = od.twist.twist.angular
            R = dT[:3, :3]
            w.x, w.y, w.z = (float(x) for x in np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * dt))
        od.pose.covariance[0] = od.pose.covariance[7] = od.pose.covariance[14] = 0.01 ** 2
        od.pose.covariance[21] = od.pose.covariance[28] = od.pose.covariance[35] = np.radians(0.5) ** 2
        self.pub.publish(od)
        if self.tfb is not None:
            tr = TransformStamped(); tr.header = od.header; tr.child_frame_id = self.base_frame
            tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z = p.x, p.y, p.z
            tr.transform.rotation = od.pose.pose.orientation
            self.tfb.sendTransform(tr)
        if self.log is not None:
            self.log.write(" ".join(f"{v:.9f}" for v in [mid, *T_ob[:3, 3], *q]) + "\n"); self.log.flush()
        self.last = (mid, T_ob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", choices=sorted(LIDAR), required=True)
    ap.add_argument("--base-frame", default=None)
    ap.add_argument("--odom-frame", default="odom")
    ap.add_argument("--odom-topic", default="/odom")
    ap.add_argument("--tf", action="store_true", help="also broadcast odom -> base")
    ap.add_argument("--use-sim-time", action="store_true")
    ap.add_argument("--voxel", type=float, default=0.25)
    ap.add_argument("--min-range", type=float, default=0.3)
    ap.add_argument("--max-range", type=float, default=30.0)
    ap.add_argument("--log", default="", help="write 'stamp x y z qw qx qy qz' per estimate")
    a, rest = ap.parse_known_args()
    rclpy.init(args=rest)
    rclpy.spin(LidarOdometryNode(a))


if __name__ == "__main__":
    main()
