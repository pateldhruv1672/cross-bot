"""Estimated lidar odometry with KISS-ICP (Vizzo et al., RA-L 2023; github.com/PRBonn/kiss-icp, pip kiss-icp 1.3.0).

The real G1 has no onboard odometry topic; lidar(-inertial) odometry on the MID-360 is how it is localised in
practice, and the same estimator runs on the Go2's L1 so both robots get odometry from their own sensors instead
of simulator ground truth. KISS-ICP deskews each scan with per-point times under a constant-velocity model and
registers it point-to-point against a local voxel map.

Frames: odom = the base frame at the first scan. The sensor pose from ICP (T_s0_s) is mapped to the base with the
static base<-sensor mount: T_odom_base = T_base_sensor @ T_s0_s @ T_base_sensor^-1. KISS-ICP's deskew references
mid-scan, so the pose is stamped at scan start + (min+max)/2 of the point times (checked against ground truth in
crossbot/sensors/eval_odometry.py).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class LidarOdometry:
    def __init__(self, T_base_sensor: Optional[np.ndarray] = None, voxel_size: float = 0.25, min_range: float = 0.3,
                 max_range: float = 30.0, deskew: bool = True, max_threads: int = 4):
        from kiss_icp.config import KISSConfig
        from kiss_icp.kiss_icp import KissICP
        cfg = KISSConfig()
        cfg.data.max_range, cfg.data.min_range, cfg.data.deskew = float(max_range), float(min_range), bool(deskew)
        cfg.mapping.voxel_size = float(voxel_size)
        cfg.registration.max_num_threads = int(max_threads)
        self.config = cfg
        self.icp = KissICP(cfg)
        self.T_bs = np.eye(4) if T_base_sensor is None else np.asarray(T_base_sensor, float)
        self.T_sb = np.linalg.inv(self.T_bs)
        self.frames = 0

    def update(self, xyz: np.ndarray, t_offset_s: np.ndarray, stamp_s: float):
        """One scan: sensor-frame points (N,3) and per-point times since stamp_s. Returns (stamp, T_odom_base, T_s0_s)."""
        xyz = np.ascontiguousarray(xyz, dtype=np.float64)
        t = np.ascontiguousarray(t_offset_s, dtype=np.float64).ravel()
        if not self.config.data.deskew:
            t = np.zeros(0)
        self.icp.register_frame(xyz, t if len(t) else np.zeros(len(xyz)))
        self.frames += 1
        T_s0_s = self.icp.last_pose.copy()
        mid = stamp_s + (0.5 * (float(t.min()) + float(t.max())) if len(t) else 0.0)
        return mid, self.T_bs @ T_s0_s @ self.T_sb, T_s0_s

    @property
    def velocity_body(self):
        """Last inter-scan motion (4x4, sensor frame) from KISS-ICP's constant-velocity model."""
        return self.icp.last_delta.copy()
