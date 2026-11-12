
import json, sys, numpy as np
exec(open("tools/g1_unload_offline_lib.py").read())
from crossbot.robots.g1 import release_plan as RP
from crossbot.robots.g1.tray import FLAT_TRAY
TRc = json.load(open("/tmp/train31a_trace.json")); S = json.load(open("runs/g1_tray/train_diag31a/summary.json"))
boxes = RP.tray_boxes(FLAT_TRAY)
hn = None
out = {}
for R_ in S["results"]:
    k = R_["trace_key"]; trk = TRc[k]; seed = R_["seed"]
    if seed == 20: continue
    rs = [r for r in trk if r["phase"] == "in" and "q_body" in r]; tin = rs[0]["t"]
    res = []
    for r in rs:
        if int(round((r["t"] - tin) * 100)) % 10: continue
        Ttt, _ = T_torso_tray_from(r["q_body"], r["wrist_in_tray"]["left"], r["wrist_in_tray"]["right"])
        row = {"t": round(r["t"] - tin, 2)}
        for sd in ("left", "right"):
            hq = {}
            q = np.array(r["q_body"][ARM_SL[sd]])
            names = [n for n in RP.links_for(sd)]
            qd = {nn: float(v) for nn, v in zip(ARM_JOINTS[sd], q)}
            poses = m.subtree_poses(f"{sd}_shoulder_pitch_link", qd, m.transform("torso_link", f"{sd}_shoulder_pitch_link", qd))
            Tit = np.linalg.inv(Ttt)
            best = (9, None, None)
            hp = RP.hand_points()
            for n in names:
                if n not in poses or "elbow" in n or "wrist_roll" in n or "wrist_pitch" in n: continue
                T_ = Tit @ poses[n]; Pn = hp[n] @ T_[:3, :3].T + T_[:3, 3]
                for b in boxes:
                    d = float(RP.box_signed_distance(Pn, b).min())
                    if d < best[0]:
                        best = (d, n, b.name)
            row[sd] = (round(1000 * best[0], 1), best[1], best[2], round(1000 * r["wrist_in_tray"][sd][1], 1), round(1000 * r["wrist_in_tray"][sd][2], 1))
        res.append(row)
    out[seed] = res
    print(seed, "closeL", round(1000 * [r for r in trk if r["phase"] == "close"][-1]["wrist_in_tray"]["left"][1], 1))
    for row in res: print("   ", row)
json.dump(out, open("/tmp/train31a_geo.json", "w"), indent=1)
