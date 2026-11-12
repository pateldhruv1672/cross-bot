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


def encode_compressed_depth(depth_mm: np.ndarray) -> bytes:
    """compressed_depth_image_transport payload for 16UC1: 12-byte ConfigHeader (format PNG=1, depthParam 0,0) + PNG."""
    import struct
    import cv2
    d = np.ascontiguousarray(depth_mm, dtype=np.uint16)
    ok, png = cv2.imencode(".png", d)
    if not ok:
        raise ValueError("png encode failed")
    return struct.pack("<iff", 1, 0.0, 0.0) + png.tobytes()


def decode_compressed_depth(data: bytes) -> np.ndarray:
    import cv2
    return cv2.imdecode(np.frombuffer(data[12:], np.uint8), cv2.IMREAD_UNCHANGED)


def encode_jpeg_rgb(rgb: np.ndarray, quality: int = 85) -> bytes:
    import cv2
    ok, jpg = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("jpeg encode failed")
    return jpg.tobytes()


class Throttle:
    """Latest-only, at most `hz` per (sim) second. offer() may run on any thread; take() on the publishing thread."""

    def __init__(self, hz: float):
        import threading
        self.period = 1.0 / float(hz)
        self.last_t = -1e9
        self.item = None
        self.lock = threading.Lock()
        self.offered = self.accepted = 0

    def offer(self, t: float, item) -> bool:
        with self.lock:
            self.offered += 1
            if t - self.last_t < self.period - 1e-9:
                return False
            self.last_t, self.item = t, (t, item)
            self.accepted += 1
            return True

    def take(self):
        with self.lock:
            it, self.item = self.item, None
            return it


def T_to_tf(T, parent: str, child: str, t: float):
    from geometry_msgs.msg import TransformStamped
    T = np.asarray(T, float)
    m = TransformStamped(); m.header.stamp = _stamp(t); m.header.frame_id = parent; m.child_frame_id = child
    m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = map(float, T[:3, 3])
    w, x_, y_, z_ = _quat_wxyz(T[:3, :3])
    m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = x_, y_, z_, w
    return m


def _quat_wxyz(R):
    R = np.asarray(R, float)
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2; return (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; return ((R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    if R[1, 1] > R[2, 2]:
        s = math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; return ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s)
    s = math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; return ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s)


def _stamp(t: float):
    from builtin_interfaces.msg import Time
    sec = int(math.floor(t))
    return Time(sec=sec, nanosec=min(int(round((t - sec) * 1e9)), 999_999_999))


def _quat_z(yaw: float):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


class PilotRos:
    """rclpy side. Create after enabling isaacsim.ros2.bridge; call spin() once per app frame."""

    LIDAR_MODES = ("cloud15", "cloud10", "scan10")

    def __init__(self, robot: str, lidar_sensor=None, timeout_s: float = 0.5, rechunk_hz: Optional[float] = 15.0,
                 lidar_mode: str = "cloud15"):
        """lidar_mode (what crosses the laptop->Spark link; default unchanged):
        cloud15  PointCloud2 /utlidar/cloud re-cut to ~15 Hz (the real Go2 driver's rate)
        cloud10  PointCloud2 at the simulated rotor's native 10 Hz (whole rotations, no re-cut)
        scan10   LaserScan /scan made HERE by crossbot.pilot.laser_projection (port of pointcloud_to_laserscan 2.0.2, same
                 params and static transform as the Spark node; equivalence checked), one per 10 Hz rotation; the Spark Nav2
                 launch then runs with scan_source:=external and no cloud crosses the link."""
        if lidar_mode not in self.LIDAR_MODES:
            raise ValueError(f"lidar_mode must be one of {self.LIDAR_MODES}")
        self.lidar_mode = lidar_mode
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
        # Nav2 scan_guard state (crossbot/nav_stack/scan_guard.py): used by the SIM-ONLY command shaper as a stop override
        import json as _json
        from std_msgs.msg import String
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
        self.guard_state = None
        self.node.create_subscription(String, "/scan_guard/state", lambda m: setattr(self, "guard_state", _json.loads(m.data)),
                                      QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
        # publish-side record of every lidar cloud (scan-link diagnosis: matched by stamp against the Spark-side probe)
        self.cloud_log = []
        self.odo = LegOdometry(ODOM_SCALE[robot])
        self.lidar = None
        self.rechunker = None
        self.counts = {"clock": 0, "odom": 0, "imu": 0, "cloud": 0, "gt": 0}
        self.pub_scan = None
        if lidar_sensor is not None:
            if lidar_mode == "scan10":
                from sensor_msgs.msg import LaserScan
                from crossbot.pilot.laser_projection import CloudToScan
                self.LaserScan, self.c2s = LaserScan, CloudToScan.for_robot(robot)
                self.pub_scan = self.node.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)   # as the real node
                self.counts["scan"] = 0
            else:
                from crossbot.sensors.isaac_rig import LidarRosPublisher
                self.lidar = LidarRosPublisher(self.node, lidar_sensor)
            if robot == "go2" and rechunk_hz and lidar_mode == "cloud15":
                self.rechunker = Rechunk(1.0 / rechunk_hz)

    # ------------------------------------------------------------------ RGB-D cameras (perception input)
    def add_camera(self, name: str, ns: str, optical_frame: str, K: dict, hz: float = 2.0, jpeg_quality: int = 85):
        """Publishes <ns>/color/image_raw/compressed (JPEG), <ns>/aligned_depth_to_color/image_raw/compressedDepth
        (16UC1 mm, PNG) and <ns>/color/camera_info, throttled to `hz` sim-Hz, latest-only, stamped at capture."""
        from sensor_msgs.msg import CompressedImage, CameraInfo
        from rclpy.qos import qos_profile_sensor_data
        if not hasattr(self, "cams"):
            self.cams = {}
        self.cams[name] = {"ns": ns, "frame": optical_frame, "K": K, "q": jpeg_quality, "thr": Throttle(hz), "published": 0,
                           "rgb": self.node.create_publisher(CompressedImage, ns + "/color/image_raw/compressed", qos_profile_sensor_data),
                           "depth": self.node.create_publisher(CompressedImage, ns + "/aligned_depth_to_color/image_raw/compressedDepth", qos_profile_sensor_data),
                           "info": self.node.create_publisher(CameraInfo, ns + "/color/camera_info", qos_profile_sensor_data)}
        self.CompressedImage, self.CameraInfo = CompressedImage, CameraInfo

    def camera_sink(self, name: str):
        """Recorder sink (writer thread): offer the processed frame; publish happens in flush_cameras() on the main thread."""
        def sink(cam, sim_t, data, T):
            if data is not None and "rgb" in data and data.get("aligned_mm") is not None:
                self.cams[name]["thr"].offer(sim_t, (data["rgb"], data["aligned_mm"]))
        return sink

    def flush_cameras(self):
        for name, c in getattr(self, "cams", {}).items():
            it = c["thr"].take()
            if it is None:
                continue
            t, (rgb, dep) = it
            H, W = rgb.shape[:2]
            m = self.CompressedImage(); m.header.stamp = _stamp(t); m.header.frame_id = c["frame"]
            m.format = "rgb8; jpeg compressed bgr8"; m.data = encode_jpeg_rgb(rgb, c["q"])
            d = self.CompressedImage(); d.header = m.header; d.format = "16UC1; compressedDepth png"
            d.data = encode_compressed_depth(dep)
            ci = self.CameraInfo(); ci.header = m.header; ci.width, ci.height = W, H; ci.distortion_model = "plumb_bob"
            K = c["K"]; fx, fy, cx, cy = float(K["fx"]), float(K["fy"]), float(K["cx"]), float(K["cy"])
            ci.d = [0.0] * 5; ci.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]; ci.r = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
            ci.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
            c["rgb"].publish(m); c["depth"].publish(d); c["info"].publish(ci); c["published"] += 1

    def collisions(self, count: int):
        """/ground_truth/collisions (std_msgs/Int32): cumulative Go2 contact count from PhysX contact reports.
        Evaluation only, like /ground_truth/odom; never an input to navigation or agents."""
        from std_msgs.msg import Int32
        self.pub_col = getattr(self, "pub_col", None) or self.node.create_publisher(Int32, "/ground_truth/collisions", 10)
        self.pub_col.publish(Int32(data=int(count)))

    def publish_meta(self, meta: dict):
        """Latched /pilot/meta (std_msgs/String JSON): run id and created_wall (unix time of the recorder start, just
        before sim t=0), so live consumers can map sim stamps to unix time (memory clock rule) without file access."""
        import json
        from std_msgs.msg import String
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_meta = getattr(self, "pub_meta", None) or self.node.create_publisher(String, "/pilot/meta", qos)
        self.meta = dict(meta)
        self.pub_meta.publish(String(data=json.dumps(self.meta)))

    def static_tf(self, transforms):
        """Latched /tf_static (TRANSIENT_LOCAL); transforms = [(T 4x4, parent, child)]."""
        from tf2_msgs.msg import TFMessage
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_static = getattr(self, "pub_static", None) or self.node.create_publisher(TFMessage, "/tf_static", qos)
        self.static = getattr(self, "static", []) + [T_to_tf(T, p, ch, self.now) for T, p, ch in transforms]
        self.pub_static.publish(TFMessage(transforms=self.static))
        self.static_frames = [(m.header.frame_id, m.child_frame_id) for m in self.static]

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
        if self.lidar is None and self.pub_scan is None:
            return
        import time as _time
        out = scans if self.rechunker is None else self.rechunker.feed(scans)
        for sc in out:
            w0 = _time.time()
            if self.pub_scan is not None:
                self.pub_scan.publish(self.c2s.to_msg(self.LaserScan, sc.xyz, sc.stamp_ns * 1e-9)); self.counts["scan"] += 1
            else:
                self.lidar.publish(sc); self.counts["cloud"] += 1
            rec = (round(sc.stamp_ns * 1e-9, 6), round(self.now, 4), round(w0, 4), round(_time.time() - w0, 5), int(len(sc.xyz)))
            self.cloud_log.append(rec)
            if getattr(self, "cloud_log_path", None):        # incremental: survives a simulator crash (live7)
                if getattr(self, "_cloud_f", None) is None:
                    self._cloud_f = open(self.cloud_log_path, "a", encoding="utf-8")
                self._cloud_f.write('{"stamp": %s, "sim_t": %s, "wall": %s, "publish_s": %s, "points": %d, "msg": "%s"}\n'
                                    % (rec + ("scan" if self.pub_scan is not None else "cloud",)))
                if len(self.cloud_log) % 10 == 0:
                    self._cloud_f.flush()

    def dump_cloud_log(self, path: str):
        """JSON lines: stamp (header, sim s), sim_t at publish, wall time (laptop clock), publish call duration, points.
        With cloud_log_path set the log is already written incrementally; this only flushes it."""
        import json as _json
        if getattr(self, "_cloud_f", None) is not None:
            self._cloud_f.flush()
            return
        with open(path, "w", encoding="utf-8") as f:
            for st, t, w, dt, n in self.cloud_log:
                f.write(_json.dumps({"stamp": st, "sim_t": t, "wall": w, "publish_s": dt, "points": n}) + "\n")

    def spin(self):
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def report(self):
        cams = {n: {"ns": c["ns"], "frame": c["frame"], "offered": c["thr"].offered, "accepted": c["thr"].accepted, "published": c["published"]}
                for n, c in getattr(self, "cams", {}).items()}
        return {"robot": self.robot, "lidar_mode": self.lidar_mode, "topics": self.tp, "published": dict(self.counts), "cameras": cams,
                "static_tf": getattr(self, "static_frames", []), "cmd_vel_received": self.gate.received,
                "cmd_vel_clamped": self.gate.clamped, "cmd_vel_rejected": self.gate.rejected, "timeout_s": self.gate.timeout}

    def close(self):
        try:
            self.node.destroy_node()
        except Exception:
            pass
