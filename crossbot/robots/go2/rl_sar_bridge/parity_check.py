"""Parity: rl_sar C++ bridge vs the Python re-implementation on random LowState-like sequences."""
import sys, numpy as np
sys.path.insert(0, ".")
from crossbot.robots.go2 import candidates as C
from crossbot.robots.go2.locomotion import GO2_SDK_MOTOR_ORDER
from crossbot.robots.go2.sport_interface import VelocityCommand

def quat_rotate_inverse(q, v):
    w, x, y, z = q; u = np.array([x, y, z]); v = np.asarray(v)
    return v * (2 * w * w - 1) - np.cross(u, v) * w * 2 + u * np.dot(u, v) * 2

rng = np.random.default_rng(0)
for name in ["rl_sar_robot_lab", "rl_sar_himloco"]:
    py = C.load(name, runtime="python"); br = C.load(name); py.reset(); br.reset()
    names = list(GO2_SDK_MOTOR_ORDER); worst_a = worst_q = 0.0
    for k in range(200):
        q = br.default + rng.normal(0, 0.2, 12); dq = rng.normal(0, 2, 12)
        qu = rng.normal(0, 1, 4); qu[0] = abs(qu[0]) + 2; qu /= np.linalg.norm(qu)
        gyro = rng.normal(0, 0.5, 3); cmd = VelocityCommand(*rng.uniform(-1, 1, 3))
        g = quat_rotate_inverse(qu, [0, 0, -1.0])
        tp = py.act(names, q, dq, np.zeros(3), gyro, g, cmd)
        tb = br.act(names, q, dq, np.zeros(3), gyro, g, cmd, quat_wxyz=qu)
        worst_q = max(worst_q, float(np.abs(tp - tb).max()))
        worst_a = max(worst_a, float(np.abs(py.actions - br.last["actions"]).max()))
    print(f"PARITY {name}: steps=200 max|dq_target|={worst_q:.2e} rad max|d_action|={worst_a:.2e} kp={br.last['kp'][0]} kd={br.last['kd'][0]}")
    br.close()
