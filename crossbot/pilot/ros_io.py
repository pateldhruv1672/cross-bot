"""ROS 2 I/O for the visible pilot: publish what the real robot publishes, consume Nav2's /cmd_vel.

One robot is bridged per run (``--ros go2|g1``) with the real robots' un-namespaced topics, matching
launch/nav_<robot>.launch.py (configs/nav2/robots.yaml):

* ``/clock``                          sim time (rosgraph_msgs/Clock); run Nav2 with use_sim_time:=true
* lidar                               crossbot.sensors LidarRosPublisher (Go2 /utlidar/cloud re-cut to ~15 Hz with
                                      ScanRechunker; G1 /livox/lidar), stamped in sim time
* ``/odom``                           leg-odometry stand-in: body-frame twist of the simulated base with the scale
                                      errors of docs/NAVIGATION.md's test world, pose = dead reckoning of that twist.
                                      The EKF fuses the twist only. NOT ground truth.
* IMU (``/utlidar/imu`` or ``/imu``)  gyro from the base angular velocity + gravity in the base frame (Livox/Unitree
                                      style, orientation unset). Articulation-derived until the sensors IMU rig is wired.
* ``/ground_truth/odom``              simulator pose, frame ``world``: evaluation only, never consumed by Nav2
* ``/cmd_vel`` (subscribed)           geometry_msgs/Twist -> CmdVelGate: clamped to the Nav2 limits, dropped after
                                      ``timeout_s`` without a new message (robot stands). The pilot's ForwardGuard still
                                      applies on the Go2; no teleport, no pose writes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

LIMITS = {   # docs/NAVIGATION.md velocity limits (vx min, vx max, |vy|, |wz|)
    "go2": (-0.30, 0.60, 0.30, 1.0),
    "g1": (-0.25, 0.40, 0.25, 0.6),
}
TOPICS = {
    "go2": {"odom": "/odom", "imu": "/utlidar/imu", "cmd_vel": "/cmd_vel", "imu_frame": "imu", "base_frame": "base_link"},
    "g1": {"odom": "/odom", "imu": "/imu", "cmd_vel": "/cmd_vel", "imu_frame": "imu_in_pelvis", "base_frame": "pelvis"},
}
ODOM_SCALE = {"go2": (1.03, 0.98, 1.02), "g1": (1.05, 0.96, 1.03)}   # NAVIGATION.md test-world leg-odometry errors


class CmdVelGate:
    """Latest /cmd_vel per robot, clamped, with a staleness timeout (sim seconds)."""

    def __init__(self, timeout_s: float = 0.5):
        self.timeout = float(timeout_s)
        self.last: Dict[str, dict] = {}
        self.received = 0
        self.clamped = 0
        self.rejected = 0

    def set(self, robot: str, vx: float, vy: float, wz: float, t: float) -> bool:
        if robot not in LIMITS:
            raise ValueError(f"unknown robot {robot!r}")
        v = [float(vx), float(vy), float(wz)]
        if not all(math.isfinite(x) for x in v):
            self.rejected += 1
            return False
        lo, hi, vyl, wzl = LIMITS[robot]
        c = [min(max(v[0], lo), hi), min(max(v[1], -vyl), vyl), min(max(v[2], -wzl), wzl)]
        self.clamped += c != v
        self.last[robot] = {"vx": c[0], "vy": c[1], "wz": c[2], "received": float(t), "raw": v, "source": "ros_cmd_vel"}
        self.received += 1
        return True

    def command(self, robot: str, t: float) -> Optional[dict]:
        c = self.last.get(robot)
        if c is None or not (0.0 <= t - c["received"] <= self.timeout):
            return None
        return c


@dataclass
class LegOdometry:
    """Dead reckoning of a (scaled) body twist, the way leg odometry drifts. Pose starts at the origin of `odom`."""
    scale: tuple = (1.0, 1.0, 1.0)
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    t: Optional[float] = None
    twist: tuple = (0.0, 0.0, 0.0)

    def update(self, t: float, v_body_xy, wz: float):
        vx, vy, w = v_body_xy[0] * self.scale[0], v_body_xy[1] * self.scale[1], wz * self.scale[2]
        if self.t is not None:
            dt = max(0.0, t - self.t)
            c, s = math.cos(self.yaw + 0.5 * w * dt), math.sin(self.yaw + 0.5 * w * dt)
            self.x += (c * vx - s * vy) * dt
            self.y += (s * vx + c * vy) * dt
            self.yaw = math.atan2(math.sin(self.yaw + w * dt), math.cos(self.yaw + w * dt))
        self.t = t
        self.twist = (vx, vy, w)
        return self


class Rechunk:
    """LidarScans -> fixed-period LidarScans (Go2 ~15 Hz /utlidar/cloud from the 10 Hz simulated rotor) through the
    sensors workstream's ScanRechunker. A chunk is emitted once points past its end have arrived; its stamp is the
    chunk start and per-point offsets are relative to it (the real driver's convention)."""

    def __init__(self, period_s: float):
        from crossbot.sensors.ros_contract import ScanRechunker
        self.r = ScanRechunker(period_s)
        self.period = float(period_s)
        self.frame_id = None

    def feed(self, scans):
        from crossbot.sensors.isaac_rig import LidarScan
        latest = None
        for sc in scans:
            if not len(sc.xyz):
                continue
            t_abs = sc.stamp_ns * 1e-9 + np.asarray(sc.t_offset_ns, np.float64) * 1e-9
            self.r.push(t_abs, sc.xyz, emitter=np.asarray(sc.emitter))
            self.frame_id = sc.frame_id
            latest = float(t_abs.max()) if latest is None else max(latest, float(t_abs.max()))
        if latest is None:
            return []
        out = []
        for end, xyz, ex, t_rel in self.r.pop(latest):
            out.append(LidarScan(np.asarray(xyz, np.float32), np.round(np.asarray(t_rel) * 1e9).astype(np.int64),
                                 np.asarray(ex.get("emitter", np.zeros(len(xyz), np.int32))), int(round((end - self.period) * 1e9)),
                                 self.frame_id))
        return out


def _stamp(t: float):
    from builtin_interfaces.msg import Time
    sec = int(math.floor(t))
    return Time(sec=sec, nanosec=min(int(round((t - sec) * 1e9)), 999_999_999))


def _quat_z(yaw: float):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


class PilotRos:
    """rclpy side. Create after enabling isaacsim.ros2.bridge; call spin() once per app frame."""

    def __init__(self, robot: str, lidar_sensor=None, timeout_s: float = 0.5, rechunk_hz: Optional[float] = 15.0):
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from rosgraph_msgs.msg import Clock
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Imu
        from geometry_msgs.msg import Twist
        self.rclpy, self.robot = rclpy, robot
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node(f"crossbot_pilot_{robot}")
        tp = TOPICS[robot]
        self.tp = tp
        self.Clock, self.Odometry, self.Imu = Clock, Odometry, Imu
        self.pub_clock = self.node.create_publisher(Clock, "/clock", 10)
        self.pub_odom = self.node.create_publisher(Odometry, tp["odom"], 20)
        self.pub_gt = self.node.create_publisher(Odometry, "/ground_truth/odom", 10)
        self.pub_imu = self.node.create_publisher(Imu, tp["imu"], qos_profile_sensor_data)
        self.gate = CmdVelGate(timeout_s)
        self.now = 0.0
        self.node.create_subscription(Twist, tp["cmd_vel"], self._on_cmd, 10)
        self.odo = LegOdometry(ODOM_SCALE[robot])
        self.lidar = None
        self.rechunker = None
        self.counts = {"clock": 0, "odom": 0, "imu": 0, "cloud": 0, "gt": 0}
        if lidar_sensor is not None:
            from crossbot.sensors.isaac_rig import LidarRosPublisher
            self.lidar = LidarRosPublisher(self.node, lidar_sensor)
            if robot == "go2" and rechunk_hz:
                self.rechunker = Rechunk(1.0 / rechunk_hz)

    def _on_cmd(self, msg):
        self.gate.set(self.robot, msg.linear.x, msg.linear.y, msg.angular.z, self.now)

    def command(self, t: float):
        return self.gate.command(self.robot, t)

    def clock(self, t: float):
        self.now = t
        m = self.Clock(); m.clock = _stamp(t)
        self.pub_clock.publish(m); self.counts["clock"] += 1

    def body_state(self, t: float, pos, quat_xyzw, v_body, w_body, R_world_base):
        """Odometry, ground truth and IMU from the simulated base (v_body/w_body in the base frame)."""
        self.odo.update(t, v_body[:2], w_body[2])
        o = self.Odometry(); o.header.stamp = _stamp(t); o.header.frame_id = "odom"; o.child_frame_id = "base_footprint"
        o.pose.pose.position.x, o.pose.pose.position.y = self.odo.x, self.odo.y
        qx, qy, qz, qw = _quat_z(self.odo.yaw)
        o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z, o.pose.pose.orientation.w = qx, qy, qz, qw
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = self.odo.twist
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.02 ** 2; cov[35] = 0.03 ** 2; cov[14] = cov[21] = cov[28] = 1e3
        o.twist.covariance = cov
        self.pub_odom.publish(o); self.counts["odom"] += 1
        g = self.Odometry(); g.header.stamp = _stamp(t); g.header.frame_id = "world"; g.child_frame_id = self.tp["base_frame"]
        g.pose.pose.position.x, g.pose.pose.position.y, g.pose.pose.position.z = map(float, pos[:3])
        g.pose.pose.orientation.x, g.pose.pose.orientation.y, g.pose.pose.orientation.z, g.pose.pose.orientation.w = map(float, quat_xyzw)
        g.twist.twist.linear.x, g.twist.twist.linear.y, g.twist.twist.linear.z = map(float, v_body)
        g.twist.twist.angular.x, g.twist.twist.angular.y, g.twist.twist.angular.z = map(float, w_body)
        self.pub_gt.publish(g); self.counts["gt"] += 1
        i = self.Imu(); i.header.stamp = _stamp(t); i.header.frame_id = self.tp["imu_frame"]
        i.orientation_covariance[0] = -1.0
        i.angular_velocity.x, i.angular_velocity.y, i.angular_velocity.z = map(float, w_body)
        grav_b = np.asarray(R_world_base).T @ np.array([0.0, 0.0, 9.81])
        i.linear_acceleration.x, i.linear_acceleration.y, i.linear_acceleration.z = map(float, grav_b)
        self.pub_imu.publish(i); self.counts["imu"] += 1

    def scans(self, scans):
        if self.lidar is None:
            return
        out = scans if self.rechunker is None else self.rechunker.feed(scans)
        for sc in out:
            self.lidar.publish(sc); self.counts["cloud"] += 1

    def spin(self):
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def report(self):
        return {"robot": self.robot, "topics": self.tp, "published": dict(self.counts), "cmd_vel_received": self.gate.received,
                "cmd_vel_clamped": self.gate.clamped, "cmd_vel_rejected": self.gate.rejected, "timeout_s": self.gate.timeout}

    def close(self):
        try:
            self.node.destroy_node()
        except Exception:
            pass
