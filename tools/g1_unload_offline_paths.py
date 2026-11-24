
exec(open("tools/g1_unload_offline_lib.py").read())
from crossbot.robots.g1.ik import axis_angle
ul = {r["trace_key"]: r["place"]["unload_log"] for r in SUM["results"]}
TVD = {r["trace_key"]: tuple(np.array(r["place"]["tray_vs_dest_mm"][:2]) / 1000.0) for r in SUM["results"]}
AXIS = sys.argv[1]; BETAS = sys.argv[2].split(",")
def prof(beta, d_mm):
    a, b, d1 = [float(x) for x in beta.split("/")]
    return a * min(d_mm, d1) + b * max(0.0, d_mm - d1)
S_SET = [1.04, 1.4, 1.6, 1.8, 2.2]
DMAX = 20
def rotz_axis(f):
    a = np.cross([0, 0, 1.0], f); return a / np.linalg.norm(a)
out = {}
for key, trk in TR.items():
    log = ul[key]; t0 = log[0][0]; r0 = min([r for r in trk if "q_body" in r], key=lambda r: abs(r["t"] - t0))
    seed_res = {"t0": r0["t"], "F0": {sd: round(contact_force(r0, sd), 3) for sd in ("left", "right")}}
    for sd in ("left", "right"):
        qa0 = np.array(r0["q_body"][ARM_SL[sd]]); F0 = contact_force(r0, sd)
        base = {}
        for s_ in S_SET:
            qc0, Ttt0 = q_cmd_from_actual(r0, sd, s=s_)
            base[s_] = (qc0, Ttt0, ContactModel(sd, qa0, qc0, Ttt0, F0, s=s_))
        qc0, Ttt0, cm = base[1.6]
        Ti = np.linalg.inv(Ttt0)
        Wt0 = Ti @ IK[sd].fk(qc0)                       # commanded wrist pose in the TRAY frame
        Pa = points(sd, qa0, Ttt0); tip = Pa[cm.i0]
        f = tip[:2] - Wt0[:2, 3]; lever = float(np.linalg.norm(f)); f = np.r_[f / lever, 0.0]; ax = rotz_axis(f) if AXIS == "finger" else np.array([0.0, 1.0, 0.0])
        boxes_other = [b for b in TRAY_BOXES if b.name != "tray_floor"] + RP.stand_boxes(TVD[key])
        lo, hi = IK[sd].lo, IK[sd].hi
        seed_res[sd] = {"contact_point_lever_mm": round(1000 * lever, 1), "finger_dir_tray": np.round(f[:2], 3).tolist(), "c0_mm_per_N_s1.6": round(1000 * cm.c0, 2)}
        for beta in BETAS:
            q = qc0.copy(); prev = q.copy(); rec = []; fail = None
            for d_mm in np.arange(0, DMAX + 0.001, 0.5):
                d = d_mm / 1000.0; alpha = np.radians(prof(beta, d_mm))
                R = axis_angle(ax, alpha)
                Wt = np.eye(4); Wt[:3, :3] = R @ Wt0[:3, :3]; Wt[:3, 3] = Wt0[:3, 3] - np.array([0, 0, d])
                q, inf = IK[sd].solve(Ttt0 @ Wt, q0=q, iters=200, rot_weight=2.0)
                jump = float(np.max(np.abs(q - prev))); prev = q.copy()
                T_, J = IK[sd].fk(q, with_jacobian=True); smin = float(np.linalg.svd(J, compute_uv=False)[-1])
                lim = float(min(np.min(q - lo), np.min(hi - q)))
                Fs = {s_: base[s_][2].force(q)[0] for s_ in S_SET}
                Fh, k, u = cm.force(q)
                # predicted actual configuration (s=1.6) and clearance to walls / stand / ground
                g = grad_z(sd, q, Ttt0, k) if Fh > 0 else np.zeros(7)
                q_act = q - 1.6 * (1.0 / KP) * g * Fh
                Pq = points(sd, q_act, Ttt0)
                c_other, o_other = RP.min_clearance(Pq, boxes_other)
                # adverse 0.5 deg orientation error (fingertips up): contact interference + lever*sin(0.5 deg)
                F_adv = max(0.0, (u + abs(float(f[0])) * lever * np.sin(np.radians(0.5))) / cm.c0)
                r = {"d_mm": float(d_mm), "alpha_deg": round(float(np.degrees(alpha)), 2), "pos_err_mm": round(1000 * inf["pos_err"], 2),
                     "rot_err_deg": round(float(np.degrees(inf["rot_err"])), 3), "jump_rad": round(jump, 4), "sigma_min": round(smin, 4),
                     "limit_margin_rad": round(lim, 4), "F": {str(s_): round(v, 3) for s_, v in Fs.items()}, "F_adv_s1.6": round(F_adv, 3),
                     "floor_interference_mm": round(1000 * u, 2), "other_clear_mm": round(1000 * c_other, 1), "other_obj": o_other}
                rec.append(r)
                if fail is None:
                    if inf["pos_err"] > 0.002: fail = f"IK pos {1000 * inf['pos_err']:.1f} mm"
                    elif np.degrees(inf["rot_err"]) > 0.5: fail = f"IK rot {np.degrees(inf['rot_err']):.2f} deg"
                    elif jump > 0.05: fail = f"joint jump {jump:.3f} rad"
                    elif lim < 0.02: fail = f"joint limit margin {lim:.3f} rad"
                    elif c_other < 0.003: fail = f"clearance {1000 * c_other:.1f} mm to {o_other}"
                    if fail: fail = f"{fail} at {d_mm} mm"
            # separation per compliance scale, and margin feasibility
            def dsep(fn):
                for r in rec:
                    if fn(r) <= 0.5: return r["d_mm"]
                return None
            sep = {str(s_): dsep(lambda r, s_=s_: r["F"][str(s_)]) for s_ in S_SET}
            sep["adv_s1.6"] = dsep(lambda r: r["F_adv_s1.6"])
            feas_to = rec[-1]["d_mm"] if fail is None else float(fail.split(" at ")[1].split(" ")[0]) - 0.5
            seed_res[sd][f"beta={beta}"] = {"d_sep_mm": sep, "feasible_to_mm": feas_to, "first_violation": fail,
                "F_at_15mm": rec[30]["F"], "sigma_min_min": min(r["sigma_min"] for r in rec if r["d_mm"] <= 18),
                "limit_margin_min": min(r["limit_margin_rad"] for r in rec if r["d_mm"] <= 18),
                "rot_err_max_deg": max(r["rot_err_deg"] for r in rec if r["d_mm"] <= 18),
                "other_clear_min_mm": min(r["other_clear_mm"] for r in rec if r["d_mm"] <= 18), "rec": rec}
            print(key, sd, beta, sep, "feasible_to", feas_to, fail, "smin", seed_res[sd][f"beta={beta}"]["sigma_min_min"], flush=True)
    out[key] = seed_res
json.dump(out, open(f"/tmp/g1_off_paths_{AXIS}_prof.json", "w"))
