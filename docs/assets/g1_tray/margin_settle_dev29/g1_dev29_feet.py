
import json, glob, sys, numpy as np
sys.path.insert(0, ".")
from crossbot.robots.g1.model import default_model, BODY_JOINTS
from crossbot.robots.g1.ik import quat_xyzw_to_matrix
m = default_model()
ep = glob.glob("runs/g1_tray/margin_settle_dev29/episodes/*")[0]
meta = json.load(open(ep + "/meta.json")); rows = [json.loads(l) for l in open(ep + "/steps.jsonl")]
bn = meta["body_joint_names"]
def feet(s):
    q = dict(zip(bn, s["body_q"])); Tp = np.eye(4); Tp[:3, :3] = quat_xyzw_to_matrix(s["imu_sim"]["quat_xyzw"]); Tp[:3, 3] = s["pelvis"]
    return {sd: (Tp @ m.transform("pelvis", f"{sd}_ankle_roll_link", q))[:3, 3] for sd in ("left", "right")}, Tp
ph = {}
for i, s in enumerate(rows): ph.setdefault(s["phase"], []).append(i)
print({k: (v[0], v[-1]) for k, v in ph.items()})
for name in ("p_squat",):
    idx = ph[name]; F0, _ = feet(rows[idx[0]]); lift = slip = 0; tilt = 0
    for i in idx + ph.get("p_retreat", [])[:1]:
        F, Tp = feet(rows[i])
        lift = max(lift, max(1000 * (F[s][2] - F0[s][2]) for s in F)); slip = max(slip, max(1000 * np.linalg.norm(F[s][:2] - F0[s][:2]) for s in F))
        tilt = max(tilt, float(np.degrees(np.arccos(np.clip(Tp[2, 2], -1, 1)))))
    print(name, "steps", len(idx), "foot lift max mm", round(lift, 2), "foot slip max mm", round(slip, 2), "pelvis tilt max deg", round(tilt, 2))
    print("first t", rows[idx[0]]["t_sensor"]["sim_s"], "last t", rows[idx[-1]]["t_sensor"]["sim_s"])
# also retreat distance in world from pelvis
r = ph.get("p_retreat", []); 
if r: print("retreat pelvis xy start/end", np.round(rows[r[0]]["pelvis"][:2], 3).tolist(), np.round(rows[r[-1]]["pelvis"][:2], 3).tolist(), "steps", len(r))
