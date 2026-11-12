"""Laptop-side LaserScan from the Go2 L1 cloud: a line-for-line port of ros-perception pointcloud_to_laserscan 2.0.2
(PointCloudToLaserScanNode::cloudCallback, the node the Spark runs), with the SAME parameters (crossbot.nav_stack.params
.scan, i.e. configs/nav2/<robot>/scan.yaml) and the SAME static transform (target_frame base_footprint <- lidar frame,
crossbot.nav_stack.profiles.sensor_in_footprint, i.e. the static TFs launch_desc publishes).

Why: in live7b 35.9 % of the L1 PointCloud2 messages (~1,400 points each, 15 Hz) were lost between the laptop simulator
and the Spark (Tailscale relay); a LaserScan (720 float ranges) is ~10x smaller. The real node is not available in Isaac
Sim's bundled ROS 2 libraries on Windows, hence the port. Equivalence with the real node is checked on recorded clouds
(tools/pilot/scan_port_equivalence.py, evidence in docs/assets/pilot/scan_port_equivalence/).

Port details kept on purpose: LaserScan fields are float32 (angle_min/max/increment, ranges), the ray count is
ceil(float32 span / float32 increment), the cloud transform is applied in float32 (tf2_sensor_msgs uses Eigen float),
range and angle are computed in double from the float32 point, a point is rejected for NaN, z outside
[min_height, max_height], range outside [range_min, range_max] or angle outside [angle_min, angle_max], and each ray keeps
the minimum range (int truncation of (angle - angle_min) / increment). header.stamp = cloud stamp,
header.frame_id = target_frame.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np


class CloudToScan:
    def __init__(self, params: Dict, T_target_cloud: np.ndarray):
        p = params
        self.target_frame = str(p["target_frame"])
        self.min_h, self.max_h = float(p["min_height"]), float(p["max_height"])
        self.range_min, self.range_max = float(p["range_min"]), float(p["range_max"])
        self.angle_min = np.float32(p["angle_min"])
        self.angle_max = np.float32(p["angle_max"])
        self.angle_inc = np.float32(p["angle_increment"])
        self.scan_time = np.float32(p["scan_time"])
        self.use_inf = bool(p["use_inf"])
        self.inf_eps = float(p["inf_epsilon"])
        self.n = int(math.ceil(np.float32(self.angle_max - self.angle_min) / self.angle_inc))
        T = np.asarray(T_target_cloud, dtype=np.float64)
        self.R = T[:3, :3].astype(np.float32)
        self.t = T[:3, 3].astype(np.float32)

    @staticmethod
    def for_robot(robot: str = "go2") -> "CloudToScan":
        from crossbot.nav_stack.params import scan as scan_params
        from crossbot.nav_stack.profiles import profile, sensor_in_footprint
        prof = profile(robot)
        return CloudToScan(scan_params(prof)["pointcloud_to_laserscan"]["ros__parameters"], sensor_in_footprint(prof, "lidar"))

    def ranges(self, xyz_cloud: np.ndarray) -> np.ndarray:
        """float32 ranges (len self.n) from points in the cloud frame (N x 3)."""
        fill = np.inf if self.use_inf else self.range_max + self.inf_eps
        out = np.full(self.n, fill, dtype=np.float32)
        P = np.asarray(xyz_cloud, dtype=np.float32).reshape(-1, 3)
        if not len(P):
            return out
        Q = (P @ self.R.T + self.t).astype(np.float32)              # float32, like tf2_sensor_msgs (Eigen float)
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        ok = ~(np.isnan(x) | np.isnan(y) | np.isnan(z))
        ok &= ~((z > self.max_h) | (z < self.min_h))
        rng = np.hypot(x.astype(np.float64), y.astype(np.float64))
        ok &= ~((rng < self.range_min) | (rng > self.range_max))
        ang = np.arctan2(y.astype(np.float64), x.astype(np.float64))
        ok &= ~((ang < float(self.angle_min)) | (ang > float(self.angle_max)))
        idx = ((ang[ok] - float(self.angle_min)) / float(self.angle_inc)).astype(np.int64)   # C++ int truncation (>= 0 here)
        r = rng[ok]
        keep = idx < self.n                                           # angle == angle_max would index past the end in C++
        idx, r = idx[keep], r[keep]
        # minimum per ray; a float32 ray value is replaced when the double range is smaller (same order-independent result)
        best = np.full(self.n, np.inf)
        np.minimum.at(best, idx, r)
        hit = best < out.astype(np.float64)
        out[hit] = best[hit].astype(np.float32)
        return out

    def to_msg(self, msg_cls, xyz_cloud: np.ndarray, stamp_s: float):
        from builtin_interfaces.msg import Time
        m = msg_cls()
        sec = int(math.floor(stamp_s))
        m.header.stamp = Time(sec=sec, nanosec=min(999_999_999, int(round((stamp_s - sec) * 1e9))))
        m.header.frame_id = self.target_frame
        m.angle_min, m.angle_max, m.angle_increment = float(self.angle_min), float(self.angle_max), float(self.angle_inc)
        m.time_increment, m.scan_time = 0.0, float(self.scan_time)
        m.range_min, m.range_max = self.range_min, self.range_max
        m.ranges = self.ranges(xyz_cloud).tolist()
        return m
