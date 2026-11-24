
import numpy as np, json, sys
sys.path.insert(0, ".")
from crossbot.robots.g1.ik import ArmIK
from crossbot.robots.g1 import tray as TR
TRAY = TR.FLAT_TRAY
g = TR.TrayCarry.nominal_grasp(TRAY)
res = {}
for ty in (0.017, 0.010, 0.025):
  for tx in (0.302, 0.306, 0.310):
    T_tt = np.eye(4); T_tt[:3, 3] = (tx, ty, 0.008)
    for s_, sy in (("left", 1.0), ("right", -1.0)):
        ik = ArmIK(s_)
        def pose(off):
            Tw = T_tt @ g[s_]; Tw = Tw.copy(); Tw[:3, 3] += T_tt[:3, :3] @ (np.asarray(off) * np.array([1.0, sy, 1.0])); return Tw
        seeds = [np.array([-0.1, 0.35 * sy, 0.46 * sy, 0.74, -0.95 * sy, 1.0, -1.0 * sy]), np.array([0.2, 0.52 * sy, 0.06 * sy, 0.53, -1.47 * sy, 0.79, -0.94 * sy])]
        qg = min((ik.solve(pose([0, 0, 0.01]), q0=q0, iters=400) for q0 in seeds), key=lambda r: r[1]["pos_err"])[0]
        for out in (0.0, 0.01, 0.02, 0.03):
            for down in (0.015, 0.025, 0.035, 0.045):
                q, inf = ik.solve(pose([0, out, -down]), q0=qg, iters=400)
                res.setdefault(f"{s_}|out{int(out*1000)}|down{int(down*1000)}", []).append(round(1000 * inf["pos_err"], 1))
for k, v in res.items():
    print(k, "max", max(v), "min", min(v))
