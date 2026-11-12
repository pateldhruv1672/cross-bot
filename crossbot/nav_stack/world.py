"""Deterministic test world for the navigation stack (pure NumPy, no ROS).

A rectangular lab (12.80 x 6.71 m, the coffee-lab footprint) with walls, a ceiling and a few box obstacles; a kinematic
robot plant that tracks body-frame velocity commands with a first-order lag and acceleration limits (a stand-in for the
locomotion policy, not a dynamics model); noisy leg odometry and IMU; and a 3D lidar simulated by ray casting the
robot's real scan pattern from its URDF mount. crossbot/nav_stack/world_node.py wraps this in a ROS 2 node.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .profiles import transform

LAB_X, LAB_Y, LAB_CEILING = 12.80, 6.71, 3.0
WALL_T = 0.10


@dataclass
class Box:
    name: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    height: float

    def as_row(self) -> List[float]:
        return [self.xmin, self.ymin, 0.0, self.xmax, self.ymax, self.height]


def default_lab() -> List[Box]:
    """Walls plus obstacles. World frame: origin at a lab corner, +x along the 12.80 m side, +z up."""
    w = [Box("wall_south", -WALL_T, -WALL_T, LAB_X + WALL_T, 0.0, LAB_CEILING),
         Box("wall_north", -WALL_T, LAB_Y, LAB_X + WALL_T, LAB_Y + WALL_T, LAB_CEILING),
         Box("wall_west", -WALL_T, 0.0, 0.0, LAB_Y, LAB_CEILING),
         Box("wall_east", LAB_X, 0.0, LAB_X + WALL_T, LAB_Y, LAB_CEILING)]
    o = [Box("pillar", 3.80, 3.10, 4.20, 3.50, LAB_CEILING),
         Box("counter", 6.50, 2.20, 7.10, 4.40, 1.40),
         Box("shelving", 9.50, 6.00, 11.50, LAB_Y, 2.00),
         Box("crate_stack", 2.00, 5.00, 2.80, 6.00, 1.20),
         Box("low_box", 11.60, 0.40, 12.30, 1.00, 0.45)]   # below the G1 head lidar's view near the robot
    return w + o


def lidar_directions(lidar: Dict, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Unit ray directions (N, 3) in the lidar frame. pattern "grid": fixed azimuth x elevation grid. pattern
    "non_repetitive" (Livox MID-360, Unitree L1): points_per_frame directions drawn uniformly over the field of view's
    solid angle each frame, so coverage builds up over time as with the real sensors' non-repetitive scanning."""
    a0, a1 = lidar["fov_azimuth_deg"]
    if lidar.get("pattern", "grid") == "non_repetitive":
        rng = rng if rng is not None else np.random.default_rng(0)
        n = int(lidar["points_per_frame"])
        e0, e1 = np.deg2rad(lidar["fov_elevation_deg"])
        A = np.deg2rad(rng.uniform(a0, a1, n))
        E = np.arcsin(rng.uniform(math.sin(e0), math.sin(e1), n))
        return np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
    e0, e1 = lidar["fov_elevation_deg"]
    az = np.deg2rad(np.arange(a0, a1, lidar["azimuth_step_deg"]))
    el = np.deg2rad(np.arange(e0, e1 + 1e-9, lidar["elevation_step_deg"]))
    A, E = np.meshgrid(az, el, indexing="xy")
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    return d


def raycast(origin: np.ndarray, dirs: np.ndarray, boxes: np.ndarray, ceiling: Optional[float] = LAB_CEILING) -> np.ndarray:
    """First-hit distance for rays from one origin against axis-aligned boxes, the floor (z=0) and the ceiling.
    Returns (N,) distances, inf where nothing is hit."""
    o = np.asarray(origin, float)
    D = np.asarray(dirs, float)
    best = np.full(len(D), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(np.abs(D) > 1e-12, 1.0 / D, np.inf * np.sign(D + 1e-300))
        if len(boxes):
            bmin = boxes[:, None, :3]
            bmax = boxes[:, None, 3:]
            t1 = (bmin - o) * inv[None]
            t2 = (bmax - o) * inv[None]
            # a zero direction component: inside the slab -> (-inf, inf), outside -> no hit
            zero = np.abs(D)[None] <= 1e-12
            inside = (o >= bmin) & (o <= bmax)
            t1 = np.where(zero, np.where(inside, -np.inf, np.inf), t1)
            t2 = np.where(zero, np.inf, t2)
            tnear = np.max(np.minimum(t1, t2), -1)
            tfar = np.min(np.maximum(t1, t2), -1)
            hit = (tnear <= tfar) & (tnear > 1e-6)
            tb = np.where(hit, tnear, np.inf).min(0)
            best = np.minimum(best, tb)
        tf = np.where(D[:, 2] < -1e-12, -o[2] / D[:, 2], np.inf)
        best = np.minimum(best, tf)
        if ceiling is not None:
            tc = np.where(D[:, 2] > 1e-12, (ceiling - o[2]) / D[:, 2], np.inf)
            best = np.minimum(best, tc)
    return best


def yaw_T(x: float, y: float, z: float, yaw: float) -> np.ndarray:
    return transform([x, y, z], [0.0, 0.0, yaw])


@dataclass
class Plant:
    """Kinematic stand-in for the locomotion controller: body-frame velocity tracking with lag and accel limits."""
    limits: Dict
    tau: float
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    cmd: np.ndarray = field(default_factory=lambda: np.zeros(3))
    cmd_age: float = 1e9
    cmd_timeout: float = 0.5

    def set_cmd(self, vx: float, vy: float, wz: float) -> None:
        lo, hi = self.limits["vx"]
        self.cmd = np.array([min(max(vx, lo), hi), float(np.clip(vy, -self.limits["vy"], self.limits["vy"])),
                             float(np.clip(wz, -self.limits["wz"], self.limits["wz"]))])
        self.cmd_age = 0.0

    def step(self, dt: float) -> np.ndarray:
        """Advance dt seconds; returns the body-frame acceleration used (for the IMU)."""
        self.cmd_age += dt
        target = self.cmd if self.cmd_age <= self.cmd_timeout else np.zeros(3)
        dv = (target - self.v) * min(1.0, dt / max(self.tau, 1e-6))
        amax = np.asarray(self.limits["acc"], float) * dt
        dv = np.clip(dv, -amax, amax)
        v_old = self.v.copy()
        self.v = self.v + dv
        vm = 0.5 * (v_old + self.v)
        yaw_mid = self.yaw + 0.5 * vm[2] * dt
        c, s = math.cos(yaw_mid), math.sin(yaw_mid)
        self.x += (c * vm[0] - s * vm[1]) * dt
        self.y += (s * vm[0] + c * vm[1]) * dt
        self.yaw = math.atan2(math.sin(self.yaw + vm[2] * dt), math.cos(self.yaw + vm[2] * dt))
        acc = dv / dt
        # body-frame centripetal terms of a planar rigid body
        return np.array([acc[0] - vm[2] * vm[1], acc[1] + vm[2] * vm[0], 0.0])


class Sensors:
    """Noisy leg odometry twist, IMU and lidar for one robot profile, seeded for reproducibility."""

    def __init__(self, prof: Dict, seed: int = 0):
        self.prof = prof
        self.rng = np.random.default_rng(seed)
        sim = prof["sim"]
        self.scale = np.asarray(sim["odom_scale_error"], float)
        self.odom_std = np.asarray(sim["odom_noise_std"], float)
        self.gyro_bias = float(sim["gyro_bias"])
        self.gyro_std = float(sim["gyro_noise_std"])
        lid = prof["lidar"]
        self.dirs = lidar_directions(lid, self.rng)
        self.non_repetitive = lid.get("pattern", "grid") == "non_repetitive"
        self.T_base_lidar = transform(lid["xyz"], lid["rpy"])
        self.T_base_imu = transform(prof["imu"]["xyz"], prof["imu"]["rpy"])

    def odom_twist(self, v_body: np.ndarray) -> np.ndarray:
        return v_body * (1.0 + self.scale) + self.rng.normal(0.0, self.odom_std)

    def gyro_z(self, wz: float) -> float:
        return wz + self.gyro_bias + float(self.rng.normal(0.0, self.gyro_std))

    def lidar_points(self, plant: Plant, boxes: np.ndarray) -> np.ndarray:
        """Points (M, 3) in the lidar frame: ray-cast hits within the sensor range, with range noise."""
        lid = self.prof["lidar"]
        if self.non_repetitive:
            self.dirs = lidar_directions(lid, self.rng)
        T_w_lidar = yaw_T(plant.x, plant.y, self.prof["base_height"], plant.yaw) @ self.T_base_lidar
        R = T_w_lidar[:3, :3]
        dw = self.dirs @ R.T
        r = raycast(T_w_lidar[:3, 3], dw, boxes)
        ok = np.isfinite(r) & (r >= lid["range_min"]) & (r <= lid["range_max"])
        r = r[ok] + self.rng.normal(0.0, lid["range_noise_std"], ok.sum())
        return (self.dirs[ok] * r[:, None]).astype(np.float32)


def footprint_collides(poly_body: np.ndarray, x: float, y: float, yaw: float, boxes: Sequence[Box], step: float = 0.02) -> List[str]:
    """Names of boxes the footprint (polygon in base_footprint) overlaps at pose (x, y, yaw)."""
    c, s = math.cos(yaw), math.sin(yaw)
    Rw = np.array([[c, -s], [s, c]])
    pts = []
    n = len(poly_body)
    for i in range(n):
        a, b = poly_body[i], poly_body[(i + 1) % n]
        k = max(2, int(np.linalg.norm(b - a) / step))
        pts.append(a + (b - a) * np.linspace(0, 1, k, endpoint=False)[:, None])
    P = np.concatenate(pts) @ Rw.T + [x, y]
    hits = []
    for bx in boxes:
        inside = (P[:, 0] > bx.xmin) & (P[:, 0] < bx.xmax) & (P[:, 1] > bx.ymin) & (P[:, 1] < bx.ymax)
        corners = np.array([[bx.xmin, bx.ymin], [bx.xmax, bx.ymin], [bx.xmax, bx.ymax], [bx.xmin, bx.ymax]])
        local = (corners - [x, y]) @ Rw
        if inside.any() or point_in_polygon(local, poly_body).any():
            hits.append(bx.name)
    return hits


def point_in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-300) + x1)
        inside ^= cond
    return inside


def box_distance(px: np.ndarray, py: np.ndarray, bx: Box) -> np.ndarray:
    """Unsigned 2D distance from points to the boundary of a box footprint."""
    dx = np.maximum.reduce([bx.xmin - px, np.zeros_like(px), px - bx.xmax])
    dy = np.maximum.reduce([bx.ymin - py, np.zeros_like(py), py - bx.ymax])
    out = np.hypot(dx, dy)
    inside = (dx == 0) & (dy == 0)
    d_in = np.minimum.reduce([px - bx.xmin, bx.xmax - px, py - bx.ymin, bx.ymax - py])
    return np.where(inside, d_in, out)


def surface_distance(px: np.ndarray, py: np.ndarray, boxes: Sequence[Box]) -> np.ndarray:
    return np.min(np.stack([box_distance(px, py, b) for b in boxes]), 0)


def perimeter_samples(boxes: Sequence[Box], spacing: float = 0.05, margin: float = 0.01) -> Tuple[np.ndarray, List[str]]:
    """Points along every box edge that lie inside the lab (inner wall faces and obstacle sides)."""
    pts, names = [], []
    for b in boxes:
        cs = [(b.xmin, b.ymin), (b.xmax, b.ymin), (b.xmax, b.ymax), (b.xmin, b.ymax)]
        for i in range(4):
            a, c = np.array(cs[i]), np.array(cs[(i + 1) % 4])
            k = max(2, int(np.linalg.norm(c - a) / spacing))
            seg = a + (c - a) * np.linspace(0, 1, k)[:, None]
            keep = (seg[:, 0] >= -margin) & (seg[:, 0] <= LAB_X + margin) & (seg[:, 1] >= -margin) & (seg[:, 1] <= LAB_Y + margin)
            # drop points buried inside another box (e.g. a shelf back against the wall)
            for o in boxes:
                if o is not b:
                    keep &= ~((seg[:, 0] > o.xmin + margin) & (seg[:, 0] < o.xmax - margin) & (seg[:, 1] > o.ymin + margin) & (seg[:, 1] < o.ymax - margin))
            pts.append(seg[keep]); names += [b.name] * int(keep.sum())
    return np.concatenate(pts), names
