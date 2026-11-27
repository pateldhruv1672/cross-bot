"""G1 leg-inertial odometry from the robot's OWN sensors: 29 joint encoders + the pelvis IMU (gyro, accelerometer).

Replaces fallback G1-S3 (pelvis pose read from Isaac) for walking: the café G1 body (crossbot/robots/g1/cafe_body.py,
odometry="leg") feeds this estimator every physics step and uses its pose for route following, arrival and the lower-body
policy observation (attitude from the IMU filter, angular rate from the gyro). No simulator state is read here.

Model (contact-aided leg odometry, Bloesch et al. RSS 2012, simplified; same structure as the Go2's
crossbot/sensors/leg_odometry.py, written for a biped):
  * attitude: gyro integration with a complementary roll/pitch correction toward the accelerometer's gravity direction
    when the specific force is close to g; yaw is gyro-only;
  * feet: the sole centre of each foot (URDF g1_29dof_mode_15_brainco_hand: the four contact spheres of <side>_ankle_roll_link
    sit at z -0.03 m with radius 0.005 m, x -0.05..0.12 m; sole centre (0.035, 0, -0.035)) by forward kinematics of the
    measured leg joints (crossbot.robots.g1.model.G1Model);
  * stance: feet whose gravity-aligned height is within `stance_band_m` of the lower foot (a biped has one or two);
    the pelvis velocity is v = -(d/dt p_foot) - w x p_foot averaged over stance feet;
  * position: integrate R_wb v in the plane; height = -(stance foot height) (pelvis above the floor);
  * scale: kinematic translation x `scale` (measured: Isaac run g1_sb1 2026-11-27, the kinematic estimate covered 1.2x the
    true distance while walking at 0.3 m/s in the café, i.e. stance-foot slip on the simulated floor; scale 0.83);
  * uncertainty (systematic errors accumulate linearly): u = drift_frac * distance + turn_frac * |rotation|,
    sigma_xy^2 = sigma0^2 + u^2 + (distance since the last anchor * sigma_yaw)^2 + rate^2 * time
    (turn_frac: in-place turning moved the estimate 0.05-0.09 m/s while the robot moved 0.02-0.03 m/s, g1_sb1);
  * absolute correction: correct() applies a static-structure scan-to-map fix (crossbot/sensors/static_map_match.py) from
    the head depth and restarts the uncertainty from the match quality.

The initial pose is a known start from the map (the G1 dock), never the simulator (listed as L-DOCK by the caller).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np

from crossbot.sensors.leg_odometry import _quat_mul, _quat_to_R

SOLE_IN_ANKLE_ROLL = np.array([0.035, 0.0, -0.035])        # URDF contact spheres: x -0.05..0.12, z -0.03 - 0.005
FOOT_LINK = {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"}
LEG_CHAIN = {s: [f"{s}_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
             for s in ("left", "right")}


def foot_positions(model, q: Dict[str, float]) -> Dict[str, np.ndarray]:
    """Pelvis-frame sole centres from the measured leg joint angles."""
    out = {}
    for s, link in FOOT_LINK.items():
        T = model.transform("pelvis", link, {n: float(q[n]) for n in LEG_CHAIN[s]})
        out[s] = T[:3, :3] @ SOLE_IN_ANKLE_ROLL + T[:3, 3]
    return out


@dataclass
class G1LegOdometry:
    model: object
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    z: float = 0.75
    stance_band_m: float = 0.015
    accel_gain: float = 0.02
    drift_frac: float = 0.10             # m of sigma per metre walked after the scale correction (g1_sb1 residual)
    turn_frac: float = 0.12              # m of sigma per rad of net rotation (g1_sb1/sb2 replay at 0.5 s: covers 97-99 %)
    scale: float = 0.83                  # kinematic translation scale (g1_sb1: estimate 1.2x the true distance)
    u: float = 0.0
    dist_anchor: float = 0.0
    wz_lp: float = 0.0                   # low-passed yaw rate (tau 0.5 s): the gait's yaw oscillation is not rotation
    blend_rate: float = 0.20             # m/s at which a blended correction is fed into the estimate
    pend: np.ndarray = field(default_factory=lambda: np.zeros(2))
    sigma_rate: float = 0.002            # planar sigma growth per sqrt(s)
    yaw_rate_sigma: float = 0.002        # rad/s, gyro bias random walk + integration error
    q_att: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    var0: float = 0.0
    var_xy: float = 0.0
    var_yaw: float = 0.0
    t_run: float = 0.0
    dist: float = 0.0
    n: int = 0
    gyro: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v_body: np.ndarray = field(default_factory=lambda: np.zeros(3))
    stance: tuple = ()
    height_kin: float = 0.75
    # zero-velocity update: both feet static in the body frame and specific force ~g for zupt_hold_s -> the pelvis is not
    # translating; hold the position and learn the gyro bias (g1pick3_r3: the G1 stood still to 0.1 mm for 9 s while the
    # estimate moved 0.038 m/s north, which a static stance can only produce through the -w x foot term)
    zupt: bool = True
    zupt_foot_v: float = 0.01            # m/s, every foot in the body frame
    zupt_acc_tol: float = 0.3            # m/s^2 around g
    zupt_hold_s: float = 0.3
    zupt_bias_gain: float = 0.005
    zupt_w_max: float = 0.08             # rad/s: no zero-velocity update while the body turns (g1pick5_r1: an in-place turn pivots on
                                         # planted feet, the feet stay static in the body frame and the turn was learned as bias)
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    still_s: float = 0.0
    zupt_active: bool = False
    _t: Optional[float] = None
    _feet: Optional[Dict[str, np.ndarray]] = None

    def reset(self, x: float, y: float, yaw: float, sigma_xy: float = 0.05, sigma_yaw: float = math.radians(2.0),
              q_att_wxyz: Optional[Sequence[float]] = None):
        self.x, self.y, self.yaw = float(x), float(y), float(yaw)
        self.q_att = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]) if q_att_wxyz is None else np.asarray(q_att_wxyz, float)
        self.var0, self.var_xy, self.var_yaw = sigma_xy ** 2, sigma_xy ** 2, sigma_yaw ** 2
        self._t, self._feet, self.dist, self.t_run = None, None, 0.0, 0.0
        self.u, self.dist_anchor = 0.0, 0.0

    def correct(self, dx: float, dy: float, dyaw: float, sigma_xy: float, sigma_yaw: Optional[float] = None,
                blend: bool = False) -> None:
        """Absolute fix from the robot's own exteroception (scan-to-map): shift the estimate, restart the uncertainty.
        blend=True feeds the shift in at `blend_rate` (no pose jump for a route follower); until it is fed in, the remaining
        shift is added to sigma, so the reported uncertainty still covers the error."""
        if blend:
            # dx, dy are the shift the CURRENT estimate needs (the matcher sees the estimate without the pending part), so the
            # newest measurement replaces the pending shift on each corrected axis; adding it double-counted every correction
            # still being fed in (g1pick3_r2: the estimate kept moving 0.44 m for 10 s after the G1 stopped)
            self.pend = np.array([float(dx) if dx else float(self.pend[0]), float(dy) if dy else float(self.pend[1])])
        else:
            self.x += float(dx); self.y += float(dy)
            self.pend = np.zeros(2)                    # the direct fix measured the estimate without the pending part
        if dyaw:
            c, s = math.cos(dyaw / 2), math.sin(dyaw / 2)
            self.q_att = _quat_mul(np.array([c, 0.0, 0.0, s]), self.q_att); self.q_att /= np.linalg.norm(self.q_att)
            R = _quat_to_R(self.q_att); self.yaw = math.atan2(R[1, 0], R[0, 0])
        self.var0, self.u, self.dist_anchor, self.t_run = float(sigma_xy) ** 2, 0.0, 0.0, 0.0
        if sigma_yaw is not None:
            self.var_yaw = float(sigma_yaw) ** 2
        self.var_xy = self.var0

    def level_from_accel(self, accel: Sequence[float]) -> None:
        """Roll/pitch from the accelerometer while standing still (yaw kept): call once before walking."""
        a = np.asarray(accel, float); a = a / max(np.linalg.norm(a), 1e-9)
        roll, pitch = math.atan2(a[1], a[2]), math.atan2(-a[0], math.hypot(a[1], a[2]))
        cy, sy, cp, sp, cr, sr = math.cos(self.yaw / 2), math.sin(self.yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2), math.cos(roll / 2), math.sin(roll / 2)
        self.q_att = np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])

    def update(self, t: float, q: Dict[str, float], gyro: Sequence[float], accel: Sequence[float]) -> None:
        feet = foot_positions(self.model, q)
        w = np.asarray(gyro, float); a = np.asarray(accel, float)
        self.gyro = w; self.accel = a                      # last raw IMU sample (logged for offline attitude replay)
        if getattr(self, "imu_log", None) is not None:     # optional full-rate raw IMU record (own sensor) for offline replay
            self.imu_log.write("%.5f %.6f %.6f %.6f %.5f %.5f %.5f\n" % (t, w[0], w[1], w[2], a[0], a[1], a[2]))
        if getattr(self, "policy_ahrs", None) is not None and self._t is not None:
            self.policy_ahrs.update(w, a, t - self._t, yaw0=self.yaw)
        if self._t is None:
            self._t, self._feet = t, feet
            if getattr(self, "policy_ahrs", None) is not None:
                self.policy_ahrs.update(w, a, 0.0, yaw0=self.yaw)
            return
        dt = t - self._t
        if dt <= 0:
            return
        if self.zupt:
            fv = max(float(np.linalg.norm(feet[k] - self._feet[k])) / dt for k in feet)
            still = (fv < self.zupt_foot_v and abs(float(np.linalg.norm(a)) - 9.81) < self.zupt_acc_tol
                     and float(np.linalg.norm(w - self.gyro_bias)) < self.zupt_w_max)
            self.still_s = self.still_s + dt if still else 0.0
            self.zupt_active = self.still_s >= self.zupt_hold_s
            if self.zupt_active:
                # roll/pitch-rate bias only: with the feet 0.7 m below the IMU these drive the -w x foot term; yaw is left to the gyro
                self.gyro_bias[:2] = (1.0 - self.zupt_bias_gain) * self.gyro_bias[:2] + self.zupt_bias_gain * w[:2]
                # yaw-rate offset too (g1pick11_r1: a standing G1 read 0.022 rad/s and the heading drifted 1.5 deg/s); it is removed
                # below as a rotation about world z, which leaves the gravity direction the walking policy reads unchanged
                self.gyro_bias[2] = (1.0 - self.zupt_bias_gain) * self.gyro_bias[2] + self.zupt_bias_gain * w[2]
        # the calibrated rate feeds only the leg-velocity term; the attitude keeps the raw gyro as before, because the walking
        # policy reads this attitude (state_est) and a seeded bias in it changed its gait (g1pick9_r1: the G1 ran 2.5 m during the
        # 3 s start settle instead of ~1.1 m)
        w_att = w
        w = w - self.gyro_bias                            # stored calibration and/or zero-velocity estimate
        dq = np.concatenate([[1.0], 0.5 * w_att * dt]); self.q_att = _quat_mul(self.q_att, dq); self.q_att /= np.linalg.norm(self.q_att)
        if self.gyro_bias[2] != 0.0:                       # heading only: rotate about world z by -bias_z dt
            hz = -0.5 * float(self.gyro_bias[2]) * dt
            self.q_att = _quat_mul(np.array([math.cos(hz), 0.0, 0.0, math.sin(hz)]), self.q_att); self.q_att /= np.linalg.norm(self.q_att)
        R = _quat_to_R(self.q_att)
        an = np.linalg.norm(a)
        if abs(an - 9.81) < 1.0:
            g_w = R @ (a / an)
            err = np.cross(g_w, np.array([0.0, 0.0, 1.0])); err[2] = 0.0
            self.q_att = _quat_mul(np.concatenate([[1.0], 0.5 * self.accel_gain * err]), self.q_att); self.q_att /= np.linalg.norm(self.q_att)
            R = _quat_to_R(self.q_att)
        self.yaw = math.atan2(R[1, 0], R[0, 0])
        hz = {k: (R @ p)[2] for k, p in feet.items()}
        lo = min(hz.values())
        st = tuple(k for k in feet if hz[k] <= lo + self.stance_band_m)
        vs = [-(feet[k] - self._feet[k]) / dt - np.cross(w, feet[k]) for k in st]
        if vs:
            self.v_body = np.mean(vs, axis=0)
        if self.zupt and self.zupt_active:
            self.v_body = np.zeros(3)
        self.stance = st
        vw = R @ self.v_body
        pn = float(np.linalg.norm(self.pend))
        if pn > 0.0:                                   # blended correction (not counted as walked distance)
            st_ = min(pn, self.blend_rate * dt) / pn * self.pend
            self.x += float(st_[0]); self.y += float(st_[1]); self.pend = self.pend - st_
        dx, dy = self.scale * vw[0] * dt, self.scale * vw[1] * dt
        self.x += dx; self.y += dy
        ds = math.hypot(dx, dy)
        self.dist += ds; self.dist_anchor += ds
        a_lp = min(1.0, dt / 0.5)
        self.wz_lp += a_lp * (float(w[2]) - self.wz_lp)
        # rotation term on the low-passed rate (g1_sb2: integrating the raw |gyro z| counted the gait's +-0.3 rad/s yaw sway as
        # turning and blew sigma up to 0.97 m while the error stayed below 0.4 m)
        self.u += self.drift_frac * ds + self.turn_frac * abs(self.wz_lp) * dt
        self.z = -float(np.mean([hz[k] for k in st])) if st else self.z
        self.height_kin = -float(lo)
        self.t_run += dt
        self.var_yaw += (self.yaw_rate_sigma ** 2) * dt
        self.var_xy = (math.sqrt(self.var0 + self.u ** 2 + self.dist_anchor ** 2 * self.var_yaw + self.sigma_rate ** 2 * self.t_run)
                       + float(np.linalg.norm(self.pend))) ** 2
        self._t, self._feet, self.n = t, feet, self.n + 1

    def R_wb(self) -> np.ndarray:
        return _quat_to_R(self.q_att)

    def root_xyzw(self) -> np.ndarray:
        """Pelvis pose as [x, y, z, qx, qy, qz, qw] (Isaac root-transform layout) from the estimate."""
        w, x, y, z = self.q_att
        return np.array([self.x, self.y, self.z, x, y, z, w], float)

    def estimate(self) -> dict:
        return {"x": round(self.x, 4), "y": round(self.y, 4), "z": round(self.z, 4), "yaw_deg": round(math.degrees(self.yaw), 2),
                "sigma_xy_m": round(math.sqrt(self.var_xy), 4), "sigma_yaw_deg": round(math.degrees(math.sqrt(self.var_yaw)), 3),
                "dist_m": round(self.dist, 3), "u_m": round(self.u, 4), "stance": list(self.stance), "height_kin_m": round(self.height_kin, 3),
                "source": "G1 leg-inertial odometry (joint encoders + pelvis IMU)"}
