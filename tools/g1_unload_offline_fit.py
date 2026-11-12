
exec(open("tools/g1_unload_offline_lib.py").read())
import time as _t
res = {"per_seed": {}}
Kinv = 1.0 / KP
fits = []      # rows: (seed, side, joint, dq_meas, dq_unit) for wrist joints; dq_unit = -Kinv*g*F
allj = []      # seed0 all joints
ul = {r["trace_key"]: r["place"]["unload_log"] for r in SUM["results"]}
for key, trk in TR.items():
    t0 = ul[key][0][0]; t1 = ul[key][-1][0]
    ticks = [r for r in trk if r["phase"] in ("p_unload", "retreat_blocked", "placed_done") and r["t"] >= t0 - 1e-6 and "q_body" in r][::5]
    per = []
    for rr in ticks:
        Ttt, _ = T_torso_tray_from(rr["q_body"], rr["wrist_in_tray"]["left"], rr["wrist_in_tray"]["right"])
        for sd in ("left", "right"):
            qa = np.array(rr["q_body"][ARM_SL[sd]]); F = contact_force(rr, sd)
            pen, i, P = floor_pen(sd, qa, Ttt); g = grad_z(sd, qa, Ttt, i)
            dqw = np.array(rr["wrist_err_mrad"][sd]) / 1000.0
            unit = -Kinv * g * F
            for j in range(3):
                fits.append((key, sd, j + 4, float(dqw[j]), float(unit[j + 4]), rr["t"]))
            per.append({"t": rr["t"], "side": sd, "F": round(F, 3), "pen_act_mm": round(1000 * pen, 2), "pt": i, "g": np.round(g, 4).tolist(), "dq_wrist": np.round(dqw, 4).tolist()})
    res["per_seed"][key] = per
# seed 0, all 7 joints from the episode (commanded q_target)
tr0 = TR["after_s0_k0"]
for i, s in enumerate(rows):
    if s["phase"] not in ("p_unload", "retreat_blocked") or s["t_sensor"]["sim_s"] < ul["after_s0_k0"][0][0] - 1e-6:
        continue
    rr = min(tr0, key=lambda r: abs(r["t"] - s["t_sensor"]["sim_s"]))
    Ttt, _ = T_torso_tray_from(rr["q_body"], rr["wrist_in_tray"]["left"], rr["wrist_in_tray"]["right"])
    for sd in ("left", "right"):
        qa = np.array(s["body_q"][ARM_SL[sd]]); qt = np.array(s["action"]["q_target"][ARM_SL[sd]]); F = contact_force(rr, sd)
        pen, k, P = floor_pen(sd, qa, Ttt); g = grad_z(sd, qa, Ttt, k)
        for j in range(7):
            allj.append((sd, j, float(qa[j] - qt[j]), float(-Kinv[j] * g[j] * F)))
fits = np.array([(f[3], f[4]) for f in fits]); allj_a = np.array([(a[2], a[3]) for a in allj])
def fit(D):
    y, x = D[:, 0], D[:, 1]
    s0 = float(x @ y / (x @ x)); r0 = y - s0 * x
    A = np.c_[x, np.ones_like(x)]; (s1, b1), *_ = np.linalg.lstsq(A, y, rcond=None); r1 = y - A @ [s1, b1]
    return {"n": len(y), "s_noint": round(s0, 3), "rms_noint_mrad": round(1000 * float(np.sqrt(np.mean(r0 ** 2))), 2),
            "s": round(float(s1), 3), "b_mrad": round(1000 * float(b1), 2), "rms_mrad": round(1000 * float(np.sqrt(np.mean(r1 ** 2))), 2),
            "corr": round(float(np.corrcoef(x, y)[0, 1]), 3), "y_rms_mrad": round(1000 * float(np.sqrt(np.mean(y ** 2))), 2)}
res["fit_wrist_all_seeds"] = fit(fits)
res["fit_seed0_all_joints"] = fit(allj_a)
for j in range(7):
    D = np.array([(a[2], a[3]) for a in allj if a[1] == j]); res[f"fit_seed0_joint{j}"] = fit(D)
json.dump(res, open("/tmp/g1_off_fit.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "per_seed"}, indent=1))
for key, per in res["per_seed"].items():
    print(key, [(p["t"], p["side"], p["F"], p["pen_act_mm"]) for p in per[:2]], [(p["t"], p["side"], p["F"], p["pen_act_mm"]) for p in per[-2:]])
