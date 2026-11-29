"""ROS 2 node for the deterministic navigation test world (crossbot/nav_stack/world.py).

Run with the ROS 2 Jazzy system interpreter (rclpy is not in .venv_crossbot):
    source /opt/ros/jazzy/setup.bash && /usr/bin/python3 -m crossbot.nav_stack.world_node --ros-args -p robot:=go2
It is the /clock source (sim time advances 0.02 s per tick; real_time_factor scales the wall rate) and publishes, with the
real robots' message types: the lidar PointCloud2 in the lidar frame, sensor_msgs/Imu, nav_msgs/Odometry leg odometry
(twist in the base frame), plus ground truth for evaluation (/ground_truth/odom in frame "world", /ground_truth/collisions).
It subscribes to geometry_msgs/Twist on the cmd_vel topic. It does not publish TF: the launch file publishes the static
sensor mounts and robot_localization publishes odom -> base_footprint, exactly as on the robot.
"""
from __future__ import annotations
import math
import numpy as np
import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from builtin_interfaces.msg import Time
from rosgraph_msgs.msg import Clock
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, PointCloud2, PointField
from std_msgs.msg import Header, Int32

from .profiles import profile, footprint_polygon
from .world import Plant, Sensors, default_lab, footprint_collides

DT = 0.02


DT_NS = 20_000_000


def stamp_ns(t_ns: int) -> Time:
    """Exact integer-nanosecond stamp (summing float seconds once made /clock jump back 1 s at whole seconds)."""
    return Time(sec=t_ns // 1_000_000_000, nanosec=t_ns % 1_000_000_000)


def yaw_quat(yaw: float):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


class WorldNode(Node):
    def __init__(self):
        super().__init__("nav_test_world")
        robot = self.declare_parameter("robot", "go2").value
        self.prof = profile(robot)
        topics = self.prof["topics"]
        self.cloud_topic = self.declare_parameter("cloud_topic", topics["cloud"]).value
        self.imu_topic = self.declare_parameter("imu_topic", topics["imu"]).value
        self.odom_topic = self.declare_parameter("odom_topic", topics["odom"]).value
        cmd_topic = self.declare_parameter("cmd_vel_topic", topics["cmd_vel"]).value
        self.lidar_frame = self.declare_parameter("lidar_frame", self.prof["lidar"]["frame"]).value
        self.imu_frame = self.declare_parameter("imu_frame", self.prof["imu"]["frame"]).value
        seed = int(self.declare_parameter("seed", 0).value)
        x0 = float(self.declare_parameter("start_x", 1.0).value)
        y0 = float(self.declare_parameter("start_y", 1.0).value)
        yaw0 = float(self.declare_parameter("start_yaw", 0.0).value)
        rtf = float(self.declare_parameter("real_time_factor", 1.0).value)
        # fail-safe test: no lidar clouds for `duration` sim seconds from `t0` ("none" = never)
        drop = str(self.declare_parameter("cloud_dropout", "none").value)
        self.dropout = tuple(float(v) for v in drop.split(",")) if drop not in ("", "none") else None

        self.boxes = default_lab()
        self.box_arr = np.array([b.as_row() for b in self.boxes])
        self.poly = footprint_polygon(self.prof)
        self.plant = Plant(limits=self.prof["limits"], tau=self.prof["sim"]["tracking_tau"], x=x0, y=y0, yaw=yaw0)
        self.sensors = Sensors(self.prof, seed=seed)
        self.t_ns = 0
        self.k = 0
        self.lidar_every = max(1, int(round(1.0 / (self.prof["lidar"]["rate_hz"] * DT))))
        self.odom_pose = np.zeros(3)      # dead-reckoned leg odometry pose (drifts, like the real one)
        self.collisions = 0
        self.in_collision = False

        qos_sensor = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.pub_cloud = self.create_publisher(PointCloud2, self.cloud_topic, qos_sensor)
        self.pub_imu = self.create_publisher(Imu, self.imu_topic, 50)
        self.pub_odom = self.create_publisher(Odometry, self.odom_topic, 50)
        self.pub_gt = self.create_publisher(Odometry, "/ground_truth/odom", 50)
        self.pub_col = self.create_publisher(Int32, "/ground_truth/collisions", 10)
        self.create_subscription(Twist, cmd_topic, self.on_cmd, 10)
        self.timer = self.create_timer(DT / rtf, self.tick)
        self.get_logger().info(f"test world: {robot}, start ({x0:.2f}, {y0:.2f}, {yaw0:.2f}), lidar {len(self.sensors.dirs)} rays "
                               f"@ {self.prof['lidar']['rate_hz']} Hz -> {self.cloud_topic} [{self.lidar_frame}]")

    def on_cmd(self, m: Twist):
        self.plant.set_cmd(m.linear.x, m.linear.y, m.angular.z)

    def tick(self):
        acc = self.plant.step(DT)
        self.t_ns += DT_NS
        self.k += 1
        st = stamp_ns(self.t_ns)
        self.pub_clock.publish(Clock(clock=st))
        base = self.prof["base_frame"]

        tw = self.sensors.odom_twist(self.plant.v)
        c, s = math.cos(self.odom_pose[2]), math.sin(self.odom_pose[2])
        self.odom_pose += [(c * tw[0] - s * tw[1]) * DT, (s * tw[0] + c * tw[1]) * DT, tw[2] * DT]
        o = Odometry(header=Header(stamp=st, frame_id="odom"), child_frame_id=base)
        o.pose.pose.position.x, o.pose.pose.position.y = float(self.odom_pose[0]), float(self.odom_pose[1])
        q = yaw_quat(self.odom_pose[2])
        o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z, o.pose.pose.orientation.w = q
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = float(tw[0]), float(tw[1]), float(tw[2])
        sd = self.prof["sim"]["odom_noise_std"]
        cov = [0.0] * 36
        cov[0], cov[7], cov[35] = (2 * sd[0]) ** 2, (2 * sd[1]) ** 2, (2 * sd[2]) ** 2
        cov[14] = cov[21] = cov[28] = 1e3
        o.twist.covariance = cov
        o.pose.covariance = [1e3 if i % 7 == 0 else 0.0 for i in range(36)]
        self.pub_odom.publish(o)

        imu = Imu(header=Header(stamp=st, frame_id=self.imu_frame))
        qy = yaw_quat(self.plant.yaw)
        imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w = qy
        imu.orientation_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.05]
        imu.angular_velocity.z = self.sensors.gyro_z(float(self.plant.v[2]))
        gstd = self.prof["sim"]["gyro_noise_std"]
        imu.angular_velocity_covariance = [gstd ** 2, 0.0, 0.0, 0.0, gstd ** 2, 0.0, 0.0, 0.0, (2 * gstd) ** 2]
        imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = float(acc[0]), float(acc[1]), 9.80665
        imu.linear_acceleration_covariance = [0.04, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.04]
        self.pub_imu.publish(imu)

        g = Odometry(header=Header(stamp=st, frame_id="world"), child_frame_id=base)
        g.pose.pose.position.x, g.pose.pose.position.y = self.plant.x, self.plant.y
        g.pose.pose.orientation.x, g.pose.pose.orientation.y, g.pose.pose.orientation.z, g.pose.pose.orientation.w = qy
        g.twist.twist.linear.x, g.twist.twist.linear.y, g.twist.twist.angular.z = (float(v) for v in self.plant.v)
        self.pub_gt.publish(g)

        hits = footprint_collides(self.poly, self.plant.x, self.plant.y, self.plant.yaw, self.boxes)
        if hits and not self.in_collision:
            self.collisions += 1
            self.get_logger().warn(f"collision with {hits} at ({self.plant.x:.2f}, {self.plant.y:.2f})")
        self.in_collision = bool(hits)
        if self.k % 25 == 0:
            self.pub_col.publish(Int32(data=self.collisions))

        dropped = self.dropout is not None and self.dropout[0] <= self.t_ns * 1e-9 < self.dropout[0] + self.dropout[1]
        if self.k % self.lidar_every == 0 and not dropped:
            pts = self.sensors.lidar_points(self.plant, self.box_arr)
            data = np.zeros((len(pts), 4), np.float32)
            data[:, :3] = pts
            data[:, 3] = 100.0
            pc = PointCloud2(header=Header(stamp=st, frame_id=self.lidar_frame), height=1, width=len(pts),
                             fields=[PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                                     for i, n in enumerate("x y z intensity".split())],
                             is_bigendian=False, point_step=16, row_step=16 * len(pts), is_dense=True, data=data.tobytes())
            self.pub_cloud.publish(pc)


def main(args=None):
    rclpy.init(args=args)
    n = WorldNode()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
