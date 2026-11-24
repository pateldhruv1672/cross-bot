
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


from crossbot.robots.g1.ik import rot_log, axis_angle
rng = np.random.default_rng(27)
R_ = [r for r in S27["results"] if r["trace_key"] == sys.argv[1]][0]; sd = sys.argv[2]; N = int(sys.argv[3])
key = R_["trace_key"]; pl = R_["place"]; trk = [r for r in TR27[key] if "q_body" in r]
tl = pl["tilt_log"]; ul = pl["unload_log"]; fdir = pl["tilt_finger_dir"]
clear_t = next(u[0] for u in ul if u[3] is not None and u[3] <= 0.5); clear_d = next(u[2] for u in ul if u[3] is not None and u[3] <= 0.5)
t0 = ul[0][0]; r0 = min(trk, key=lambda r: abs(r["t"] - t0))
seq = [(x[0], x[1] / 1000.0) for x in tl]; d_sep = clear_d / 1000.0 + 0.003
while seq[-1][1] < d_sep - 1e-9:
    seq.append((round(seq[-1][0] + 0.02, 2), min(d_sep, seq[-1][1] + 0.0002)))
Tseq = []
for (t, d) in seq:
    rr = min(trk, key=lambda r: abs(r["t"] - t)); Tseq.append(T_torso_tray_from(rr["q_body"], rr["wrist_in_tray"]["left"], rr["wrist_in_tray"]["right"])[0])
qc0, Ttt0 = q_cmd_from_actual(r0, sd, s=1.6); axis = TRm.tilt_axis(fdir[sd])
modes = sys.argv[4].split(",")
stats = {m: {"abort": 0, "jumps": [], "smin": [], "reasons": []} for m in modes}
for k in range(N):
    dq0 = rng.normal(0, 0.01, 7) if k else np.zeros(7)
    dR = axis_angle(rng.normal(size=3), np.radians(rng.normal(0, 0.3))) if k else np.eye(3)
    dp = rng.normal(0, 0.001, 3) if k else np.zeros(3)
    Toff = np.eye(4); Toff[:3, :3] = dR; Toff[:3, 3] = dp
    q00 = np.clip(qc0 + dq0, IK[sd].lo, IK[sd].hi)
    W0 = np.linalg.inv(Toff @ Ttt0) @ IK[sd].fk(q00)
    for mode in modes:
        q = q00.copy(); jm = 0.0; sm = 9.0; guard = None
        for (t, d), Ttt in zip(seq, Tseq):
            Ttt = Toff @ Ttt
            freeze = mode.startswith("freeze") and t >= clear_t
            Wt = TRm.tilt_unload_target(W0, clear_d / 1000.0 if freeze else d, axis)
            Wt[:3, 3] = W0[:3, 3] - np.array([0, 0, d])
            Wt = Ttt @ Wt
            qn, info = solve(sd, Wt, q, "cap" if mode.endswith("cap") else "plain")
            g = TRm.tilt_ik_guard(info, q, qn, IK[sd].lo, IK[sd].hi)
            jm = max(jm, float(np.max(np.abs(qn - q)))); sm = min(sm, sigma(sd, qn))
            if g and guard is None:
                guard = f"{g} @d={1000 * d:.1f}"
            q = qn
        s_ = stats[mode]; s_["jumps"].append(jm); s_["smin"].append(sm)
        if guard: s_["abort"] += 1; s_["reasons"].append(guard)
summary = {m: {"draws": N, "guard_aborts": s["abort"], "jump_max_p50": round(float(np.median(s["jumps"])), 4), "jump_max_p95": round(float(np.percentile(s["jumps"], 95)), 4),
               "jump_max_max": round(float(np.max(s["jumps"])), 4), "sigma_min_min": round(float(np.min(s["smin"])), 4), "sigma_min_p50": round(float(np.median(s["smin"])), 4),
               "reasons": s["reasons"][:4]} for m, s in stats.items()}
print(key, sd, json.dumps(summary))
json.dump(summary, open(f"/tmp/g1_mc_{key}_{sd}.json", "w"), indent=1)
