"""ROS 2 topic contract of the real robots, and binary PointCloud2 layouts identical to the real drivers.

Pure NumPy (no rclpy import at module level) so it is testable anywhere; to_ros_pointcloud2() builds a
sensor_msgs/msg/PointCloud2 when rclpy messages are importable.

Layouts (verified from source):
* Livox livox_ros_driver2 (xfer_format 0, /livox/lidar): x,y,z float32 @0,4,8; intensity float32 @12; tag uint8
  @16; line uint8 @17; timestamp float64 @18; point_step 26 (struct LivoxPointXyzrtlt is #pragma pack(1)).
  Source: https://github.com/Livox-SDK/livox_ros_driver2/blob/master/src/lddc.cpp (InitPointcloud2MsgHeader) and
  src/comm/comm.h. The per-point timestamp is the point's offset_time in ns (relative to the packet base time).
  IMU: /livox/imu, frame "livox_frame" (hard-coded in InitImuMsg), linear_acceleration in g (Livox SDK2
  LivoxLidarImuRawPoint is in g; the driver copies it unscaled).
* Unitree L1 (unilidar_sdk ROS 2 PointType): x,y,z float32 @0,4,8; intensity float32 @16; ring uint16 @20;
  time float32 @24; point_step 32. The Go2 onboard /utlidar/cloud layout has not been checked on hardware.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

INT8, UINT8, INT16, UINT16, INT32, UINT32, FLOAT32, FLOAT64 = 1, 2, 3, 4, 5, 6, 7, 8
_NP = {INT8: "i1", UINT8: "u1", INT16: "<i2", UINT16: "<u2", INT32: "<i4", UINT32: "<u4", FLOAT32: "<f4",
       FLOAT64: "<f8"}


@dataclass(frozen=True)
class CloudLayout:
    name: str
    fields: Tuple[Tuple[str, int, int], ...]  # (name, offset, datatype)
    point_step: int
    source: str

    def dtype(self) -> np.dtype:
        return np.dtype({"names": [f[0] for f in self.fields], "formats": [_NP[f[2]] for f in self.fields],
                         "offsets": [f[1] for f in self.fields], "itemsize": self.point_step})


LIVOX_XYZRTLT = CloudLayout(
    "livox_ros_driver2 PointXYZRTLT",
    (("x", 0, FLOAT32), ("y", 4, FLOAT32), ("z", 8, FLOAT32), ("intensity", 12, FLOAT32), ("tag", 16, UINT8),
     ("line", 17, UINT8), ("timestamp", 18, FLOAT64)),
    26, "https://github.com/Livox-SDK/livox_ros_driver2/blob/master/src/lddc.cpp")

UNILIDAR_XYZIRT = CloudLayout(
    "unilidar_sdk PointType",
    (("x", 0, FLOAT32), ("y", 4, FLOAT32), ("z", 8, FLOAT32), ("intensity", 16, FLOAT32), ("ring", 20, UINT16),
     ("time", 24, FLOAT32)),
    32, "https://github.com/unitreerobotics/unilidar_sdk (unitree_lidar_ros2 PointType)")

LAYOUTS = {"livox": LIVOX_XYZRTLT, "unilidar": UNILIDAR_XYZIRT}


def pack_points(layout: CloudLayout, **cols) -> bytes:
    """Pack columns (each length N) into the layout's byte buffer. Missing columns are zero."""
    n = len(next(iter(cols.values()))) if cols else 0
    arr = np.zeros(n, dtype=layout.dtype())
    for k, v in cols.items():
        if k not in arr.dtype.names:
            raise KeyError(f"{k} not in {layout.name}")
        arr[k] = np.asarray(v)
    return arr.tobytes()


def unpack_points(layout: CloudLayout, data: bytes) -> np.ndarray:
    return np.frombuffer(bytes(data), dtype=layout.dtype())


def livox_cloud_columns(xyz: np.ndarray, t_offset_ns: np.ndarray, line: np.ndarray,
                        intensity: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Columns for /livox/lidar. The timestamp column must hold ABSOLUTE point times in ns: livox_ros_driver2
    (src/lddc.cpp InitPointcloud2Msg) writes pkg.points[i].offset_time, which is absolute (its CustomMsg path
    subtracts base_time from the same value), and sets header.stamp = base_time (first point). Callers pass
    stamp_ns + per-point offsets (LidarRosPublisher does). tag 0 here."""
    n = len(xyz)
    return {"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
            "intensity": np.zeros(n) if intensity is None else intensity, "tag": np.zeros(n),
            "line": np.asarray(line) % 4, "timestamp": np.asarray(t_offset_ns, dtype=np.float64)}


def unilidar_cloud_columns(xyz: np.ndarray, t_offset_s: np.ndarray, ring: np.ndarray,
                           intensity: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    n = len(xyz)
    return {"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
            "intensity": np.zeros(n) if intensity is None else intensity, "ring": np.asarray(ring),
            "time": np.asarray(t_offset_s, dtype=np.float32)}


def spherical_to_xyz(az_deg: np.ndarray, el_deg: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Isaac RTX GMO spherical output (azimuth from +x about +z, elevation from the xy-plane) -> sensor-frame xyz."""
    a, e = np.radians(az_deg), np.radians(el_deg)
    ce = np.cos(e)
    return np.stack([r * ce * np.cos(a), r * ce * np.sin(a), r * np.sin(e)], axis=1)


class ScanRechunker:
    """Re-cuts a stream of time-stamped points into fixed-period clouds, e.g. the Go2's ~15 Hz /utlidar/cloud
    (Unitree's LiDAR service doc shows ~1,400 points per message at ~67 ms spacing) from a 10 Hz simulated rotor.

    push(t_abs_s, xyz, extras) appends points with absolute times; pop() returns finished chunks
    [(t_end_s, xyz, extras, t_rel_s)] whose points all lie in [t_start, t_end); t_rel_s is relative to the chunk start.
    """

    def __init__(self, period_s: float, t0: Optional[float] = None):
        self.period = float(period_s)
        self.t0 = t0
        self.t = np.zeros(0)
        self.xyz = np.zeros((0, 3))
        self.extras: Dict[str, np.ndarray] = {}

    def push(self, t_abs: np.ndarray, xyz: np.ndarray, **extras):
        t_abs = np.asarray(t_abs, dtype=np.float64)
        order = np.argsort(t_abs, kind="stable")
        if self.t0 is None and len(t_abs):
            self.t0 = float(t_abs[order[0]])
        self.t = np.concatenate([self.t, t_abs[order]])
        self.xyz = np.concatenate([self.xyz, np.asarray(xyz, dtype=np.float64)[order]])
        for k, v in extras.items():
            self.extras[k] = np.concatenate([self.extras.get(k, np.zeros(0, dtype=np.asarray(v).dtype)),
                                             np.asarray(v)[order]])

    def pop(self, now: float) -> List[Tuple[float, np.ndarray, Dict[str, np.ndarray], np.ndarray]]:
        out = []
        if self.t0 is None:
            return out
        while self.t0 + self.period <= now:
            end = self.t0 + self.period
            m = self.t < end
            keep = ~m
            out.append((end, self.xyz[m], {k: v[m] for k, v in self.extras.items()}, self.t[m] - self.t0))
            self.t, self.xyz = self.t[keep], self.xyz[keep]
            self.extras = {k: v[keep] for k, v in self.extras.items()}
            self.t0 = end
        return out


def to_ros_pointcloud2(layout: CloudLayout, cols: Dict[str, np.ndarray], frame_id: str, stamp_s: float):
    """sensor_msgs/msg/PointCloud2 with the exact field layout (needs rclpy messages)."""
    from builtin_interfaces.msg import Time
    from sensor_msgs.msg import PointCloud2, PointField
    n = len(cols["x"])
    msg = PointCloud2()
    sec = int(stamp_s)
    msg.header.stamp = Time(sec=sec, nanosec=int(round((stamp_s - sec) * 1e9)) % 1000000000)
    msg.header.frame_id = frame_id
    msg.height, msg.width = 1, n
    msg.fields = [PointField(name=f, offset=o, datatype=d, count=1) for f, o, d in layout.fields]
    msg.is_bigendian = False
    msg.point_step = layout.point_step
    msg.row_step = layout.point_step * n
    msg.data = pack_points(layout, **cols)
    msg.is_dense = True
    return msg
