"""Isaac Sim 6 side of the sensor suites: attach the real robots' lidars and IMUs at their URDF mounts and fetch data
in the frames/stamps/layouts of the real ROS drivers.

Minimal contract (runs inside Isaac Sim 6 python; SimulationApp must be created with "enable_motion_bvh": True):

    from crossbot.sensors.specs import load_suite
    from crossbot.sensors.isaac_rig import attach_lidar, attach_imu
    suite = load_suite("g1")                                   # or "go2"
    lidar = attach_lidar(stage, robot_root="/World/G1", sensor=suite.sensors["mid360"])
    imu = attach_imu(stage, robot_root="/World/G1", sensor=suite.sensors["mid360_imu"])
    ... timeline.play(); each app.update():
    for scan in lidar.fetch():   # zero or more complete scans since the last call
        scan.xyz        # (N,3) float32, metres, in the sensor frame (= scan.frame_id)
        scan.t_offset_ns  # (N,) per-point time since scan.stamp_ns
        scan.stamp_ns   # sim time of the first point of the scan
        scan.frame_id   # "livox_frame" (G1) / "utlidar_lidar" (Go2), as published by the real drivers
    imu.read()          # dict gyro [rad/s], accel [m/s^2], quat_wxyz, time; noise per the suite YAML

The lidar is an OmniLidar prim created as a child of the URDF parent link prim (found by name under robot_root), with
the URDF fixed-joint translation and rotation, so it moves with the robot. Profiles: assets/lidar_configs.
ROS publishing helpers (rclpy inside Isaac after enabling isaacsim.ros2.bridge) are in LidarRosPublisher.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .lidar_profiles import write_assets
from .noise import G0, ImuNoiseModel
from .ros_contract import LAYOUTS, spherical_to_xyz, livox_cloud_columns, unilidar_cloud_columns, to_ros_pointcloud2
from .specs import Sensor, rpy_to_quat_wxyz

ROOT = Path(__file__).resolve().parents[2]
_QUEUES: Dict[str, List] = {}
_WRITER_REGISTERED = False


@dataclass
class LidarScan:
    xyz: np.ndarray
    t_offset_ns: np.ndarray
    emitter: np.ndarray
    stamp_ns: int
    frame_id: str


def find_link_prim(stage, robot_root: str, link_name: str, required: bool = True) -> Optional[str]:
    """Path of the first prim named link_name below robot_root (URDF importers keep link names as prim names)."""
    from pxr import Usd
    root = stage.GetPrimAtPath(robot_root)
    if not root.IsValid():
        raise ValueError(f"robot root {robot_root} not found")
    for prim in Usd.PrimRange(root):
        if prim.GetName() == link_name:
            return str(prim.GetPath())
    if required:
        raise ValueError(f"link {link_name} not found under {robot_root}")
    return None


def _mount_prim(stage, robot_root: str, sensor: Sensor, suffix: str):
    """Where to create the sensor prim and with which local pose.

    If the robot asset already has the sensor link (URDF importers keep fixed-joint links such as mid360_link / radar),
    the sensor is created as an identity child of that link, so it follows the asset exactly and never replaces the
    link prim. The asset's link pose is compared with the suite mount (returned as mount_check). Otherwise it is
    created under the parent link with the suite's URDF transform."""
    from pxr import Usd, UsdGeom
    child = find_link_prim(stage, robot_root, sensor.child_link, required=False)
    if child is not None:
        parent = find_link_prim(stage, robot_root, sensor.parent_link)
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        Tp = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent))).T
        Tc = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(child))).T
        rel = np.linalg.inv(Tp) @ Tc
        want = sensor.T_parent_sensor
        check = {"source": "asset link", "pos_err_m": float(np.linalg.norm(rel[:3, 3] - want[:3, 3])),
                 "rot_err_deg": float(np.degrees(np.arccos(np.clip((np.trace(rel[:3, :3].T @ want[:3, :3]) - 1) / 2, -1, 1))))}
        return f"{child}/{suffix}", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], check
    parent = find_link_prim(stage, robot_root, sensor.parent_link)
    return f"{parent}/{sensor.child_link}", list(sensor.xyz), list(rpy_to_quat_wxyz(sensor.rpy)), {"source": "suite mount"}


def _register_writer():
    global _WRITER_REGISTERED
    if _WRITER_REGISTERED:
        return
    import omni.replicator.core as rep
    from omni.replicator.core import Writer
    from isaacsim.sensors.experimental.rtx import parse_generic_model_output_data

    class CrossbotLidarWriter(Writer):
        def __init__(self, key: str = "", max_queue: int = 8):
            self.data_structure = "renderProduct"
            self.annotators = [rep.annotators.get("GenericModelOutput")]
            self.key, self.max_queue = key, max_queue
            _QUEUES.setdefault(key, [])

        def write(self, data):
            for _rp, rp in data.get("renderProducts", {}).items():
                raw = rp.get("GenericModelOutput")
                if isinstance(raw, dict):
                    raw = raw.get("data")
                if raw is None:
                    continue
                g = parse_generic_model_output_data(raw)
                if g.numElements == 0:
                    continue
                q = _QUEUES[self.key]
                q.append((np.array(g.x, dtype=np.float32), np.array(g.y, dtype=np.float32),
                          np.array(g.z, dtype=np.float32), np.array(g.timeOffsetNs, dtype=np.int64),
                          np.array(getattr(g, "emitterId", np.zeros(0)), dtype=np.int32), int(g.timestampNs)))
                del q[:-self.max_queue]

    rep.WriterRegistry.register(CrossbotLidarWriter)
    _WRITER_REGISTERED = True


class LidarRig:
    def __init__(self, stage, robot_root: str, sensor: Sensor, name: Optional[str] = None):
        from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor
        prof = sensor.isaac.get("profile")
        if not prof:
            raise ValueError(f"{sensor.key}: no isaac.profile in the suite YAML")
        usda = write_assets(ROOT / "assets" / "lidar_configs")[prof]
        self.path, xyz, quat, self.mount_check = _mount_prim(stage, robot_root, sensor, name or "rtx_lidar")
        self.sensor = sensor
        self.frame_id = sensor.isaac.get("frame_id", sensor.child_link)
        self.lidar = Lidar.create(self.path, usd_path=str(usda), translations=np.array([xyz]),
                                  orientations=np.array([quat]), aux_output_level="BASIC",
                                  accumulate_outputs=True)
        self.runtime = LidarSensor(self.lidar, annotators=[])
        _register_writer()
        self.key = self.path
        self.runtime.attach_writer("CrossbotLidarWriter", key=self.key)

    def fetch(self) -> List[LidarScan]:
        q = _QUEUES.get(self.key, [])
        out = []
        while q:
            az, el, r, t, em, ts = q.pop(0)
            ok = r > 0
            out.append(LidarScan(spherical_to_xyz(az[ok], el[ok], r[ok]).astype(np.float32), t[ok],
                                 em[ok] if len(em) == len(ok) else np.zeros(int(ok.sum()), np.int32), ts, self.frame_id))
        return out


def attach_lidar(stage, robot_root: str, sensor: Sensor, name: Optional[str] = None) -> LidarRig:
    return LidarRig(stage, robot_root, sensor, name)


class ImuRig:
    def __init__(self, stage, robot_root: str, sensor: Sensor, seed: Optional[int] = None):
        from isaacsim.sensors.experimental.physics import IMU, IMUSensor
        self.path, xyz, quat, self.mount_check = _mount_prim(stage, robot_root, sensor, "imu_sensor")
        self.sensor = sensor
        self.frame_id = sensor.isaac.get("frame_id", sensor.child_link)
        self.runtime = IMUSensor(IMU.create(self.path, translations=np.array([xyz]), orientations=np.array([quat])))
        self.noise = ImuNoiseModel.from_spec(sensor.noise, seed=seed) if sensor.noise else None
        self._last_t = None

    def read(self) -> dict:
        d = self.runtime.get_data(read_gravity=True)
        t = float(d["time"])
        gyro, acc = np.array(d["angular_velocity"], float), np.array(d["linear_acceleration"], float)
        if self.noise is not None and self._last_t is not None and t > self._last_t:
            gyro, acc = self.noise.apply(gyro, acc, t - self._last_t)
        self._last_t = t
        return {"gyro": gyro, "accel": acc, "quat_wxyz": np.array(d["orientation"], float), "time": t,
                "frame_id": self.frame_id}


def attach_imu(stage, robot_root: str, sensor: Sensor, seed: Optional[int] = None) -> ImuRig:
    return ImuRig(stage, robot_root, sensor, seed)


class LidarRosPublisher:
    """Publishes LidarScans exactly like the real driver: G1 /livox/lidar (livox_ros_driver2 PointXYZRTLT,
    header.stamp = time of the first point, per-point timestamp = offset ns); Go2 /utlidar/cloud (unilidar layout,
    re-cut to ~15 Hz with ScanRechunker by the caller if wanted). Uses rclpy (Isaac: enable isaacsim.ros2.bridge)."""

    def __init__(self, node, sensor: Sensor):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2
        self.sensor = sensor
        self.layout = LAYOUTS[sensor.isaac["layout"]]
        topic = next(t for t in sensor.topics if t.type == "sensor_msgs/msg/PointCloud2").name
        self.pub = node.create_publisher(PointCloud2, topic, qos_profile_sensor_data)
        self.topic = topic

    def publish(self, scan: LidarScan):
        if self.sensor.isaac["layout"] == "livox":
            n_lines = 4
            cols = livox_cloud_columns(scan.xyz, scan.t_offset_ns, scan.emitter % n_lines)
            stamp = scan.stamp_ns * 1e-9
        else:
            cols = unilidar_cloud_columns(scan.xyz, scan.t_offset_ns * 1e-9, scan.emitter)
            stamp = scan.stamp_ns * 1e-9
        self.pub.publish(to_ros_pointcloud2(self.layout, cols, scan.frame_id, stamp))


def imu_to_ros(msg_cls, reading: dict, stamp_s: float, accel_in_g: bool):
    """sensor_msgs/Imu like the real drivers: Livox /livox/imu reports acceleration in g, orientation unset."""
    from builtin_interfaces.msg import Time
    m = msg_cls()
    sec = int(stamp_s)
    m.header.stamp = Time(sec=sec, nanosec=int((stamp_s - sec) * 1e9) % 1000000000)
    m.header.frame_id = reading["frame_id"]
    a = reading["accel"] / G0 if accel_in_g else reading["accel"]
    m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = (float(v) for v in reading["gyro"])
    m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = (float(v) for v in a)
    return m
