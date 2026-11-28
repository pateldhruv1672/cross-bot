"""Attitude for the G1 lower-body policy from the pelvis IMU only (gyro + accelerometer): Mahony complementary filter with
online gyro-bias estimation. Simulator truth is never read here.

Why (g1-cafe-groot-walk-hold, g1-dock-true-attitude, 2026-11-27): the leg odometry's attitude integrates the RAW gyro (its
calibrated bias feeds only the velocity term) and pulls toward the accelerometer with a 0.25 s time constant. The simulated
pelvis IMU has a pitch-rate offset of 0.062-0.077 rad/s (measured against truth on wh1, g1walkin2_r1, g1walkin3_r1; stored
calibration 0.0647), and the strong accelerometer pull lets every foot impact tilt the estimate (accelerometer-only tilt peaks
38-83 deg in those logs). Fed to GR00T, that estimate (2.5 deg RMS, pitch peaks 10-13 deg) made the G1 step continuously at
zero command; with true attitude it stood still.

This filter: bias-corrected gyro integration, a weak accelerometer correction (kp 0.5 rad/s, i.e. ~2 s), used only when the
specific force is within --acc-tol of g, and slow bias learning (ki 0.01) from the same correction, seeded with the stored
calibration. Yaw is not observable from gravity; callers keep yaw from the odometry."""
from __future__ import annotations
import math
import numpy as np


def _qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class MahonyAHRS:
    def __init__(self, kp: float = 2.0, ki: float = 0.05, acc_tol: float = 2.0, bias0=None, g: float = 9.81,
                 kp_start: float = 5.0, t_start: float = 2.0, w_gate: float = 0.3):
        # v2 (offline on cafe_ahrs_r1's 200 Hz IMU log): v1 (kp 0.5, ki 0.01, no start gain, no gating) started 6-9 deg off in pitch
        # (levelled while the robot was still settling) and kept a 0.66 deg pitch offset from a slowly learned bias
        self.kp, self.ki, self.acc_tol, self.g = float(kp), float(ki), float(acc_tol), float(g)
        self.kp_start, self.t_start, self.w_gate = float(kp_start), float(t_start), w_gate
        self.t = 0.0
        self.first = []                                  # first IMU samples (gyro, accel) for static-tick levelling
        self.level_info = None
        self.q = None                                    # w, x, y, z
        self.bias = np.zeros(3) if bias0 is None else np.asarray(bias0, float).copy()
        self.gyro_c = np.zeros(3)
        self.n_acc = 0

    def level(self, accel, yaw: float = 0.0) -> None:
        a = np.asarray(accel, float); a = a / max(np.linalg.norm(a), 1e-9)
        roll, pitch = math.atan2(a[1], a[2]), math.atan2(-a[0], math.hypot(a[1], a[2]))
        cy, sy, cp, sp, cr, sr = (math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2),
                                  math.cos(roll / 2), math.sin(roll / 2))
        self.q = np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])

    def update(self, gyro, accel, dt: float, yaw0: float = 0.0) -> None:
        w = np.asarray(gyro, float); a = np.asarray(accel, float)
        if len(self.first) < 40:
            self.first.append((w.copy(), a.copy()))
        if self.q is None:
            self.level(a, yaw0); self.gyro_c = w - self.bias
            return
        if dt <= 0:
            return
        self.t += dt
        start = self.t < self.t_start                    # high gain while the robot settles after spawn / power-up
        e = np.zeros(3); an = float(np.linalg.norm(a))
        moving = self.w_gate is not None and float(np.linalg.norm(w - self.bias)) >= self.w_gate
        if abs(an - self.g) < self.acc_tol and (start or not moving):
            v = _R(self.q).T @ np.array([0.0, 0.0, 1.0])  # gravity direction predicted in the body frame
            e = np.cross(a / an, v)
            self.bias = self.bias - self.ki * e * dt
            self.n_acc += 1
        self.gyro_c = w - self.bias
        wc = self.gyro_c + (self.kp_start if start else self.kp) * e
        self.q = _qmul(self.q, np.concatenate([[1.0], 0.5 * wc * dt])); self.q /= np.linalg.norm(self.q)

    def level_from_static(self, yaw: float, w_max: float = 0.1, a_tol: float = 0.5, min_n: int = 3) -> dict:
        """Re-level roll/pitch from the mean accelerometer of the static samples seen so far (|gyro| < w_max, |a| within a_tol
        of g). Returns what was used; with fewer than min_n static samples nothing changes."""
        st = [a for w, a in self.first if float(np.linalg.norm(w)) < w_max and abs(float(np.linalg.norm(a)) - self.g) < a_tol]
        info = {"n_samples": len(self.first), "n_static": len(st), "levelled": False}
        if len(st) >= min_n:
            self.level(np.mean(st, axis=0), yaw); info["levelled"] = True
        self.level_info = info
        return info

    def roll_pitch(self):
        R = _R(self.q)
        return math.atan2(R[2, 1], R[2, 2]), -math.asin(max(-1.0, min(1.0, R[2, 0])))

    def xyzw_with_yaw(self, yaw: float) -> np.ndarray:
        """Policy attitude: this filter's roll/pitch with the caller's yaw (x, y, z, w)."""
        roll, pitch = self.roll_pitch()
        cy, sy, cp, sp, cr, sr = (math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2),
                                  math.cos(roll / 2), math.sin(roll / 2))
        w = cr * cp * cy + sr * sp * sy; x = sr * cp * cy - cr * sp * sy; y = cr * sp * cy + sr * cp * sy; z = cr * cp * sy - sr * sp * cy
        return np.array([x, y, z, w])
