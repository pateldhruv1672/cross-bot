
import json, sys, numpy as np, time
sys.path.insert(0, "."); sys.argv = sys.argv
exec(open("tools/g1_release_state.py").read().split("out = {}")[0])
i = int(sys.argv[3].split(",")[0])
s = rows[i]; Twt, q = world_torso(s); Tw_tray, err, tt = tray_world(s, Twt, q); Ttt = np.linalg.inv(Twt) @ Tw_tray
hq = dict(zip(hn, s["hand_q"]))
ctx = RP.ReleaseContext(T_torso_tray=Ttt, q_arm={sd: s["arms"][sd]["q"] for sd in ("left", "right")}, hand_q=hq,
                        pelvis_height=float(s["pelvis"][2]), tray=FLAT_TRAY,
                        tray_vs_dest_xy=tuple(np.array(res["place"]["tray_vs_dest_mm"][:2]) / 1000.0))
cases = [("down", 0.0, (0.06,)), ("back", 0.0, (0.22,)), ("outboard", 0.0, (0.12,)), ("finger_axis", 0.0, (0.25,))]
cases += [("down+back", 0.0, (0.012, 0.22)), ("down+back", 0.0, (0.012, 0.25)), ("down+back", 0.0, (0.008, 0.25)), ("down+back", 0.0, (0.02, 0.25)), ("down+outboard", 0.0, (0.012, 0.12)), ("down+finger_axis", 0.0, (0.012, 0.25)), ("down+down", 0.0, (0.02, 0.02))]
cases += [("squat", dh, ()) for dh in (-0.02, -0.03, -0.035, -0.04, -0.05, -0.06, -0.08)]
cases += [("squat+back", dh, (0.22,)) for dh in (-0.01, -0.02)] + [("squat+back", dh, (0.25,)) for dh in (-0.01, -0.02)] + [("squat+outboard", -0.015, (0.12,)), ("squat+finger_axis", -0.015, (0.25,))]
drift = [(-0.05, dx, pp) for dx in (-0.3, 0.3) for pp in (-60.0, 60.0)]      # 50 mm squat with +-15 mm x and +-3 deg pitch
out = []
for st, dh, d in cases:
    t0 = time.time(); p = RP.plan_withdrawal(ctx, st, dh=dh, dists=d, start_tol_m=0.004)
    sm = p.summary(); sm["wall_s"] = round(time.time() - t0, 1); out.append(sm); print(json.dumps(sm), flush=True)
for dh, dx, pp in drift:
    p = RP.plan_withdrawal(ctx, "squat", dh=dh, start_tol_m=0.004, squat_dx_per_m=dx, squat_pitch_deg_per_m=pp)
    sm = p.summary(); out.append(sm); print(json.dumps(sm), flush=True)
json.dump({"robot": robot, "index": i, "phase": s["phase"], "t": s["t_sensor"]["sim_s"],
           "T_torso_tray": Ttt.tolist(), "pelvis_z": float(s["pelvis"][2]), "plans": out}, open(sys.argv[4], "w"), indent=1)
