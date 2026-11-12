
exec(open("tools/g1_unload_offline_lib.py").read())
from crossbot.robots.g1 import tray as TRm
TR27 = json.load(open("/tmp/dev27_trace.json")); S27 = json.load(open("runs/g1_tray/tilt_squat_dev27/summary.json"))
CAP = 0.02

def sigma(sd, q):
    return float(np.linalg.svd(IK[sd].fk(q, with_jacobian=True)[1], compute_uv=False)[-1])

def solve(sd, Wt, q, mode):
    qn, info = IK[sd].solve(Wt, q0=q, iters=200, rot_weight=2.0)
    if mode == "cap":
        dq = qn - q; m_ = float(np.max(np.abs(dq)))
        if m_ > CAP:
            qn = q + dq * (CAP / m_)
            T_ = IK[sd].fk(qn); info = {"pos_err": float(np.linalg.norm(T_[:3, 3] - Wt[:3, 3])), "rot_err": float(np.linalg.norm(rot_log(Wt[:3, :3] @ T_[:3, :3].T)))}
    elif mode == "damp":
        # adaptive damping near singularity: re-solve with damping lambda^2 = (s0^2 - s^2) when sigma < s0
        s = sigma(sd, q); s0 = 0.04
        if s < s0:
            qn, info = IK[sd].solve(Wt, q0=q, iters=200, rot_weight=2.0, damping=max(1e-4, s0 ** 2 - s ** 2))
    return qn, info

from crossbot.robots.g1.ik import rot_log
out = {}
for R_ in S27["results"]:
    key = R_["trace_key"]; pl = R_["place"]; trk = [r for r in TR27[key] if "q_body" in r]
    tl = pl["tilt_log"]; ul = pl["unload_log"]; fdir = pl["tilt_finger_dir"]
    clear_t = next(u[0] for u in ul if u[3] is not None and u[3] <= 0.5)
    clear_d = next(u[2] for u in ul if u[3] is not None and u[3] <= 0.5)
    t0 = ul[0][0]; r0 = min(trk, key=lambda r: abs(r["t"] - t0))
    seq = [(x[0], x[1] / 1000.0) for x in tl]
    # extend to the separation point if the run aborted early (servo: hold 0.2 s at clear, then +3 mm at 0.2 mm/tick)
    d_sep = clear_d / 1000.0 + 0.003
    while seq[-1][1] < d_sep - 1e-9:
        seq.append((round(seq[-1][0] + 0.02, 2), min(d_sep, seq[-1][1] + 0.0002)))
    res = {"clear_t": clear_t, "clear_d_mm": clear_d, "d_sep_mm": round(1000 * d_sep, 1), "ticks": len(seq), "extended_ticks": len(seq) - len(tl)}
    for sd in ("left", "right"):
        qc0, Ttt0 = q_cmd_from_actual(r0, sd, s=1.6)
        W0 = np.linalg.inv(Ttt0) @ IK[sd].fk(qc0); axis = TRm.tilt_axis(fdir[sd])
        for mode in ("dev27", "freeze", "cap", "damp", "freeze+cap"):
            q = qc0.copy(); worst = {"jump": 0.0, "pos": 0.0, "rot": 0.0, "smin": 9.0, "lim": 9.0}; guard = None
            for (t, d) in seq:
                rr = min(trk, key=lambda r: abs(r["t"] - t))
                Ttt, _ = T_torso_tray_from(rr["q_body"], rr["wrist_in_tray"]["left"], rr["wrist_in_tray"]["right"]) if abs(rr["t"] - t) < 0.011 else (Ttt, None)
                dd = d if mode in ("dev27", "cap", "damp") or t < clear_t else d   # translation always follows the servo
                alpha_d = d if (mode in ("dev27", "cap", "damp") or t < clear_t) else clear_d / 1000.0
                Wt = TRm.tilt_unload_target(W0, dd, axis)
                # tilt angle evaluated at alpha_d (frozen after the measured clear for the freeze variants)
                if alpha_d != dd:
                    W_a = TRm.tilt_unload_target(W0, alpha_d, axis); Wt = W_a.copy(); Wt[:3, 3] = W0[:3, 3] - np.array([0, 0, dd])
                Wt = Ttt @ Wt
                qn, info = solve(sd, Wt, q, "cap" if mode in ("cap", "freeze+cap") else ("damp" if mode == "damp" else "plain"))
                g = TRm.tilt_ik_guard(info, q, qn, IK[sd].lo, IK[sd].hi)
                worst["jump"] = max(worst["jump"], float(np.max(np.abs(qn - q)))); worst["pos"] = max(worst["pos"], 1000 * info["pos_err"])
                worst["rot"] = max(worst["rot"], float(np.degrees(info["rot_err"]))); worst["smin"] = min(worst["smin"], sigma(sd, qn))
                worst["lim"] = min(worst["lim"], float(min(np.min(qn - IK[sd].lo), np.min(IK[sd].hi - qn))))
                if g and guard is None:
                    guard = f"{g} at d={1000 * d:.1f} mm t={t}"
                q = qn
            res[f"{sd}|{mode}"] = {"guard": guard, "jump_max": round(worst["jump"], 4), "pos_max_mm": round(worst["pos"], 3), "rot_max_deg": round(worst["rot"], 3),
                                   "sigma_min": round(worst["smin"], 4), "limit_margin": round(worst["lim"], 3)}
            print(key, sd, mode, res[f"{sd}|{mode}"], flush=True)
    out[key] = res
json.dump(out, open("/tmp/g1_dev27_replay.json", "w"), indent=1)
