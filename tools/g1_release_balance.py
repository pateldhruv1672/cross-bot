
import json, sys, numpy as np
exec(open("tools/g1_release_sweep.py").read().split("cases = [")[0])
from scipy.spatial import ConvexHull
foot_local = np.array([[-0.05, 0.025, -0.035], [-0.05, -0.025, -0.035], [0.12, 0.03, -0.035], [0.12, -0.03, -0.035]])  # URDF sole contact spheres (centre - radius)
feet = {"left_ankle_roll_link": foot_local, "right_ankle_roll_link": foot_local}
qall = dict(zip(bn, s["body_q"])); qall.update(hq)
Tp = np.eye(4); Tp[:3, :3] = RP.quat_xyzw_to_matrix(s["imu_sim"]["quat_xyzw"]) if hasattr(RP, "quat_xyzw_to_matrix") else quat_xyzw_to_matrix(s["imu_sim"]["quat_xyzw"]); Tp[:3, 3] = s["pelvis"]
poses = m.subtree_poses("pelvis", qall, Tp)
M = 0.0; mc = np.zeros(3)
for l, (ms, c) in m.inertials.items():
    if l in poses:
        T = poses[l]; M += ms; mc += ms * (T[:3, :3] @ c + T[:3, 3])
com = mc / M
F = np.vstack([(poses[l][:3, :3] @ feet[l].T).T + poses[l][:3, 3] for l in feet])
zmin = F[:, 2].min(); sole = F[F[:, 2] < zmin + 0.006][:, :2]
h = ConvexHull(sole); eq = h.equations          # a x + b y + c <= 0 inside
d = -(eq[:, :2] @ com[:2] + eq[:, 2])           # distance to each edge (positive inside)
json.dump({"total_mass_kg": round(M, 2), "com_world": np.round(com, 4).tolist(), "sole_z": round(float(zmin), 4),
                  "support_polygon_area_cm2": round(h.volume * 1e4, 1), "com_margin_to_support_edge_mm": round(1000 * float(d.min()), 1),
                  "com_minus_support_centroid_mm": np.round(1000 * (com[:2] - sole.mean(0)), 1).tolist(), "index": i, "phase": s["phase"], "note": "static, measured joints + sim pelvis pose, URDF masses incl. hands, sole = 4 URDF contact spheres per foot; tray load not included (resting on the stand)"}, open(sys.argv[4], "w"), indent=1); print(open(sys.argv[4]).read())
