"""Leg-inertial odometry from the robot's OWN sensors: joint encoders (positions) + IMU (gyro, accelerometer).

No simulator state is read here. Used by the café Go2 (and usable by any legged robot given its leg kinematics) so that
navigation, telemetry and the rendezvous gap rule use an estimated pose with an uncertainty, not the simulator root pose
(Dhruv 2026-11-26 13:55: robot-centric observability).

Model (standard contact-aided leg odometry, e.g. Bloesch et al. RSS 2012, simplified to a filter-free estimator):
  * attitude: gyro integration with a complementary correction of roll/pitch toward the accelerometer's gravity
    direction when the specific force is close to g (yaw is gyro-only and drifts);
  * body velocity: for every leg in stance the foot is assumed static, so v_base = -(d/dt p_foot) - w x p_foot, with
    p_foot from forward kinematics of the measured joint angles; stance = feet whose body-frame height (gravity-aligned)
    is within `stance_band_m` of the lowest foot (a trotting gait has two), or a foot-force threshold when given;
  * position: integrate R_wb v_base in the plane; height from the stance feet;
  * uncertainty: planar sigma grows with distance travelled (`drift_frac`, measured per robot) and time; yaw sigma
    from gyro noise/bias random walk. The rendezvous gap rule widens its thresholds by these sigmas.

The initial pose is the robot's dock pose from the map (a known start, like a charging dock), not the simulator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np


@dataclass
class LegGeometry:
    hip_xyz: Dict[str, Sequence[float]]       # hip (abduction) joint position in the base frame
    thigh_y: Dict[str, float]                 # lateral offset hip -> thigh joint
    l_thigh: float
    l_calf: float
    foot_radius: float = 0.0
    source: str = ""


# Unitree Go2 (go2_description URDF, unitree_ros): hip joints at (+-0.1934, +-0.0465, 0), thigh joint 0.0955 m outboard,
# thigh and calf 0.213 m, foot sphere radius 0.022 m. Robot self-knowledge, not simulator state.
GO2 = LegGeometry(hip_xyz={"FL": (0.1934, 0.0465, 0.0), "FR": (0.1934, -0.0465, 0.0), "RL": (-0.1934, 0.0465, 0.0), "RR": (-0.1934, -0.0465, 0.0)},
                  thigh_y={"FL": 0.0955, "FR": -0.0955, "RL": 0.0955, "RR": -0.0955}, l_thigh=0.213, l_calf=0.213, foot_radius=0.022,
                  source="Unitree go2_description URDF (hip offsets, 0.0955 thigh offset, 0.213 thigh/calf, 0.022 foot)")


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def foot_positions(geo: LegGeometry, q: Dict[str, float]) -> Dict[str, np.ndarray]:
    """Body-frame foot centres from joint angles {'<leg>_hip_joint', '<leg>_thigh_joint', '<leg>_calf_joint'}."""
    out = {}
    for leg, h in geo.hip_xyz.items():
        a, b, c = q[f"{leg}_hip_joint"], q[f"{leg}_thigh_joint"], q[f"{leg}_calf_joint"]
        p = np.array(h, float) + _rx(a) @ (np.array([0.0, geo.thigh_y[leg], 0.0]) + _ry(b) @ (np.array([0, 0, -geo.l_thigh]) + _ry(c) @ np.array([0, 0, -geo.l_calf])))
        out[leg] = p - np.array([0, 0, geo.foot_radius])
    return out


def _quat_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


@dataclass
class LegInertialOdometry:
    geo: LegGeometry
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    stance_band_m: float = 0.02
    accel_gain: float = 0.02
    drift_frac: float = 0.10            # planar sigma per metre travelled; measured ~8 % in the café (rv_1126_f), kept conservative
    sigma_rate: float = 0.002           # planar sigma growth per sqrt(s) while standing
    yaw_rate_sigma: float = 0.003       # rad/s gyro bias random walk
    q_att: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    var_xy: float = 0.0
    var_yaw: float = 0.0
    var0: float = 0.0
    t_run: float = 0.0
    z: float = 0.0
    dist: float = 0.0
    n: int = 0
    _t: Optional[float] = None
    _feet: Optional[Dict[str, np.ndarray]] = None
    v_body: np.ndarray = field(default_factory=lambda: np.zeros(3))
    stance: tuple = ()

    def reset(self, x: float, y: float, yaw: float, sigma_xy: float = 0.05, sigma_yaw: float = math.radians(2.0)):
        self.x, self.y, self.yaw = float(x), float(y), float(yaw)
        self.q_att = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        self.var_xy, self.var_yaw, self._t, self._feet, self.dist = sigma_xy ** 2, sigma_yaw ** 2, None, None, 0.0
        self.var0, self.t_run = sigma_xy ** 2, 0.0

    def update(self, t: float, q: Dict[str, float], gyro: Sequence[float], accel: Sequence[float],
               foot_force: Optional[Dict[str, float]] = None, force_threshold: float = 15.0,
               leg_load: Optional[Dict[str, float]] = None, load_frac: float = 0.5) -> None:
        """leg_load: per-leg load indicator from the robot's own motors (e.g. |knee torque|); stance = legs carrying at least
        load_frac of the most loaded leg. Preferred over foot height: in a low-clearance trot all four feet stay within a
        couple of centimetres, and averaging swing legs in cancels the velocity over a gait cycle (measured: estimate stuck
        while the robot walked 5.6 m, run rv_1126_d)."""
        feet = foot_positions(self.geo, q)
        w = np.asarray(gyro, float); a = np.asarray(accel, float)
        if self._t is None:
            self._t, self._feet = t, feet
            return
        dt = t - self._t
        if dt <= 0:
            return
        # attitude: gyro integration + accelerometer roll/pitch correction
        dq = np.concatenate([[1.0], 0.5 * w * dt]); self.q_att = _quat_mul(self.q_att, dq); self.q_att /= np.linalg.norm(self.q_att)
        R = _quat_to_R(self.q_att)
        an = np.linalg.norm(a)
        if abs(an - 9.81) < 1.0:
            g_meas_w = R @ (a / an)                   # specific force at rest points up (+z) in the world
            err = np.cross(g_meas_w, np.array([0.0, 0.0, 1.0]))
            err[2] = 0.0                              # accelerometer cannot observe yaw
            corr = self.accel_gain * err
            self.q_att = _quat_mul(np.concatenate([[1.0], 0.5 * corr]), self.q_att); self.q_att /= np.linalg.norm(self.q_att)
            R = _quat_to_R(self.q_att)
        self.yaw = math.atan2(R[1, 0], R[0, 0])
        # stance and body velocity
        hz = {k: (R @ p)[2] for k, p in feet.items()}
        if foot_force:
            st = tuple(k for k in feet if float(foot_force.get(k, 0.0)) > force_threshold)
        elif leg_load:
            mx = max(float(v) for v in leg_load.values()) or 1e-9
            st = tuple(k for k in feet if float(leg_load.get(k, 0.0)) >= load_frac * mx)
        else:
            lo = min(hz.values()); st = tuple(k for k in feet if hz[k] <= lo + self.stance_band_m)
        vs = [-(feet[k] - self._feet[k]) / dt - np.cross(w, feet[k]) for k in st]
        self.v_body = np.mean(vs, axis=0) if vs else self.v_body
        self.stance = st
        vw = R @ self.v_body
        dx, dy = vw[0] * dt, vw[1] * dt
        self.x += dx; self.y += dy
        ds = math.hypot(dx, dy); self.dist += ds
        if st:
            self.z = -float(np.mean([hz[k] for k in st]))
        # height for the fall check: the leg reaching lowest touches the ground (independent of the stance guess, which
        # flickers during in-place turns; run fs_1126_a: stance-mean z reached -0.18 m and declared a false fall)
        self.height_kin = -float(min(hz.values()))
        # drift grows linearly with distance (sigma = drift_frac * distance), not as a sum of per-step squares (which vanishes
        # at 200 Hz: run rv_1126_f reported 0.05 m while the error was 0.34 m after 4 m)
        ext = getattr(self, "ext_var", None)             # set by an exteroceptive checker (depth odometry) when present
        self.var_xy = (ext if ext is not None else self.var0 + (self.drift_frac * self.dist) ** 2) + self.sigma_rate ** 2 * self.t_run
        self.t_run += dt
        self.var_yaw += (self.yaw_rate_sigma ** 2) * dt
        self._t, self._feet, self.n = t, feet, self.n + 1

    def R_wb(self) -> np.ndarray:
        return _quat_to_R(self.q_att)

    def estimate(self) -> dict:
        return {"x": round(self.x, 4), "y": round(self.y, 4), "z": round(self.z, 4), "yaw_deg": round(math.degrees(self.yaw), 2),
                "sigma_xy_m": round(math.sqrt(self.var_xy), 4), "sigma_yaw_deg": round(math.degrees(math.sqrt(self.var_yaw)), 3),
                "dist_m": round(self.dist, 3), "stance": list(self.stance), "source": "leg-inertial odometry (joint encoders + IMU)"}
