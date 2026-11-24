
import json, sys, numpy as np
src = open("tools/g1_release_state.py").read().split("out = {}")[0]
exec(src)
HP = RP.hand_points()
for i in [int(x) for x in sys.argv[3].split(",")]:
    s = rows[i]; Twt, q = world_torso(s); Tw_tray, err, tt = tray_world(s, Twt, q)
    Ttt = np.linalg.inv(Twt) @ Tw_tray; Ti = np.linalg.inv(Ttt); hq = dict(zip(hn, s["hand_q"]))
    obs = RP.tray_boxes(FLAT_TRAY)
    res_ = {}
    for sd in ("left", "right"):
        P = RP.collision_points(sd, s["arms"][sd]["q"], hq, Ti)
        links = RP.links_for(sd); n = [len(HP[l]) for l in links]
        k = 0; per = []
        for l, mm_ in zip(links, n):
            Q = P[k:k + mm_]; k += mm_
            if any(x in l for x in ("index_distal", "middle_distal", "base_link", "wrist_yaw")):
                per.append((l.replace(sd + "_", ""), np.round(1000 * Q.mean(0), 1).tolist(), round(1000 * float(Q[:, 2].max()), 1)))
        res_[sd] = per
    print(i, s["phase"], json.dumps(res_))
