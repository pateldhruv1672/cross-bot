
import json, sys, numpy as np
exec(open("tools/g1_release_state.py").read().split("out = {}")[0])
from crossbot.robots.g1.ik import rot_log
idx = [int(x) for x in sys.argv[3].split(",")]
base = None
for i in idx:
    s = rows[i]; Twt, q = world_torso(s); Tw_tray, err, tt = tray_world(s, Twt, q); Ti = np.linalg.inv(np.linalg.inv(Twt) @ Tw_tray)
    out = {"i": i, "phase": s["phase"]}
    for sd, sl in (("left", slice(15, 22)), ("right", slice(22, 29))):
        Wa = Ti @ iks[sd].fk(np.array(s["body_q"][sl])); Wt = Ti @ iks[sd].fk(np.array(s["action"]["q_target"][sl]))
        if base is None or sd not in base:
            base = base or {}; base[sd] = (Wa.copy(), Wt.copy())
        ra = rot_log(Wa[:3, :3] @ base[sd][0][:3, :3].T); rt = rot_log(Wt[:3, :3] @ base[sd][1][:3, :3].T)
        out[sd] = {"z_act": round(1000 * Wa[2, 3], 1), "z_tgt": round(1000 * Wt[2, 3], 1),
                   "rot_act_deg_xyz_tray": np.round(np.degrees(ra), 1).tolist(), "rot_tgt_deg_xyz_tray": np.round(np.degrees(rt), 1).tolist(),
                   "xy_act": [round(1000 * Wa[0, 3], 1), round(1000 * Wa[1, 3], 1)]}
    print(json.dumps(out))
