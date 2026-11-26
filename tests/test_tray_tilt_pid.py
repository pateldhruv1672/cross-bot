import math
import numpy as np
from crossbot.robots.g1 import tray as TR


def _rx(a):
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def _grasp():
    Tl = np.eye(4); Tl[:3, 3] = [0.0, 0.25, -0.02]
    Tr = np.eye(4); Tr[:3, 3] = [0.0, -0.25, -0.02]
    return {"left": Tl, "right": Tr}


def test_tilt_error_and_counter_rotation():
    T = np.eye(4); T[:3, 3] = [0.3, 0.0, 0.1]
    Tm = T.copy(); Tm[:3, :3] = _rx(0.05)
    e = TR.tilt_error_from_fk(T, [Tm, Tm])
    assert abs(e[0] - 0.05) < 1e-6 and abs(e[1]) < 1e-6
    Tc = TR.apply_tilt_correction(T, [0.05, 0.0])
    assert np.allclose(Tc[:3, 3], T[:3, 3])
    assert abs(TR.tilt_error_from_fk(T, [Tc])[0] + 0.05) < 1e-6


def test_hand_pid_counter_rotates_and_holds_spacing():
    g = _grasp(); T = np.eye(4); T[:3, 3] = [0.3, 0.0, 0.1]
    Tt = T.copy(); Tt[:3, :3] = _rx(0.03)
    meas = {k: Tt @ g[k] for k in g}
    meas["left"] = meas["left"].copy(); meas["left"][2, 3] += 0.004       # left hand 4 mm high
    pid = TR.HandLevelPID(1.0, 0.0, 0.0, kp_rel=1.0, ki_rel=0.0, ang_rate=100.0, rel_rate=100.0)
    Tn, off = pid.step(T, meas, g, 0.0, np.eye(3), 0.02)
    assert TR.tilt_error_from_fk(T, [Tn])[0] < -0.02                     # target rotated against the measured roll
    assert off["left"][2] < 0 < off["right"][2]                           # lower left, raise right
    assert pid.last["hh_off_mm"][1] > 3.0


def test_hand_pid_limits_antiwindup_rate():
    g = _grasp(); T = np.eye(4)
    Tt = T.copy(); Tt[:3, :3] = _rx(0.5)
    meas = {k: Tt @ g[k] for k in g}
    pid = TR.HandLevelPID(5.0, 5.0, 0.0, ang_max=0.1, ang_rate=0.5)
    _, _ = pid.step(T, meas, g, 0.0, np.eye(3), 0.02)
    assert abs(pid.ang.u[0]) <= 0.5 * 0.02 + 1e-9                         # rate limited first step
    for _ in range(500):
        pid.step(T, meas, g, 0.0, np.eye(3), 0.02)
    assert abs(pid.ang.u[0]) <= 0.1 + 1e-9
    assert abs(pid.ang.i[0]) < 0.05                                         # integral frozen while saturated


def test_hand_pid_feedforward_and_bad_input():
    g = _grasp(); T = np.eye(4); meas = {k: T @ g[k] for k in g}
    pid = TR.HandLevelPID(0.0, 0.0, 0.0, kff=0.1, ang_rate=100.0)
    pid.step(T, meas, g, 0.4, np.eye(3), 0.02)
    assert abs(pid.last["ff"][0] - 40.0) < 1e-6
    bad = {k: v.copy() for k, v in meas.items()}; bad["left"][0, 3] = float("nan")
    Tn, off = TR.HandLevelPID(1, 0, 0).step(T, bad, g, 0.0, np.eye(3), 0.02)
    assert off is None and np.allclose(Tn, T)
