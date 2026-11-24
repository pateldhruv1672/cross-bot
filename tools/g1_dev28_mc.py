
import sys, json
exec(open("tools/g1_unload_offline_lib.py").read())
from crossbot.robots.g1 import tray as TRm
from crossbot.robots.g1.ik import rot_log, axis_angle
TRC = json.load(open(sys.argv[1])); SUMM = json.load(open(sys.argv[2])); key = sys.argv[3]; sd = sys.argv[4]
N = int(sys.argv[5]); scales = [float(x) for x in sys.argv[6].split(",")]; modes = sys.argv[7].split(",")
CAP = 0.02
def sigma(q): return float(np.linalg.svd(IK[sd].fk(q, with_jacobian=True)[1], compute_uv=False)[-1])
R_ = [r for r in SUMM["results"] if r["trace_key"] == key][0]; pl = R_["place"]; trk = [r for r in TRC[key] if "q_body" in r]
tl = pl["tilt_log"]; ul = pl["unload_log"]; fdir = pl["tilt_finger_dir"]
clear_t = next(u[0] for u in ul if u[3] is not None and u[3] <= 0.5); clear_d = next(u[2] for u in ul if u[3] is not None and u[3] <= 0.5) / 1000.0
t0 = ul[0][0]; r0 = min(trk, key=lambda r: abs(r["t"] - t0))
seq = [(x[0], x[1] / 1000.0) for x in tl]; d_sep = clear_d + 0.003
while seq[-1][1] < d_sep - 1e-9:
    seq.append((round(seq[-1][0] + 0.02, 2), min(d_sep, seq[-1][1] + 0.0002)))
Tseq = []
for (t, d) in seq:
    rr = min(trk, key=lambda r: abs(r["t"] - t)); Tseq.append(T_torso_tray_from(rr["q_body"], rr["wrist_in_tray"]["left"], rr["wrist_in_tray"]["right"])[0])
qc0, Ttt0 = q_cmd_from_actual(r0, sd, s=1.6); axis = TRm.tilt_axis(fdir[sd]); nT = len(seq)
def run(mode, q00, Toff, drift_axis, drift_deg):
    W0 = np.linalg.inv(Toff @ Ttt0) @ IK[sd].fk(q00); q = q00.copy(); why = None; jm = 0.0; sm = 9.0; pe = 0.0; re_ = 0.0; capped = 0; Tclear = None
    for i, ((t, d), T) in enumerate(zip(seq, Tseq)):
        Td = np.eye(4); Td[:3, :3] = axis_angle(drift_axis, np.radians(drift_deg * i / max(1, nT - 1)))
        Tt = Toff @ T @ Td
        post = t >= clear_t
        if mode == "cap" or not post:
            Wt = Tt @ TRm.tilt_unload_target(W0, d, axis)
        elif mode == "freeze_cap":
            Wa = TRm.tilt_unload_target(W0, clear_d, axis); Wa[:3, 3] = W0[:3, 3] - np.array([0, 0, d]); Wt = Tt @ Wa
        elif mode == "torso_cap":
            if Tclear is None:
                Tclear = IK[sd].fk(q); dclr = d
            Wt = Tclear.copy(); Wt[:3, 3] = Tclear[:3, 3] - Tt[:3, 2] * (d - dclr)
        qn, info = IK[sd].solve(Wt, q0=q, iters=200, rot_weight=2.0)
        qn, c = TRm.cap_joint_step(q, qn, CAP)
        if c:
            info = TRm.pose_error(Wt, IK[sd].fk(qn)); capped += 1
        g = TRm.tilt_ik_guard(info, q, qn, IK[sd].lo, IK[sd].hi)
        jm = max(jm, float(np.max(np.abs(qn - q)))); sm = min(sm, sigma(qn)); pe = max(pe, 1000 * info["pos_err"]); re_ = max(re_, float(np.degrees(info["rot_err"])))
        if g and why is None:
            why = f"{g} @d={1000 * d:.1f}"
            break
        q = qn
    return why, jm, sm, pe, re_, capped
out = {}
for k_s in scales:
    rng = np.random.default_rng(28)
    st = {m: {"abort": 0, "sm": [], "pe": [], "re": [], "jm": [], "reasons": []} for m in modes}
    for j in range(N):
        nom = (j == 0)
        dq0 = np.zeros(7) if nom else rng.normal(0, 0.01 * k_s, 7)
        dR = np.eye(3) if nom else axis_angle(rng.normal(size=3), np.radians(rng.normal(0, 0.3 * k_s)))
        dp = np.zeros(3) if nom else rng.normal(0, 0.001 * k_s, 3)
        da = rng.normal(size=3); dd = 0.0 if nom else rng.normal(0, 0.3 * k_s)
        Toff = np.eye(4); Toff[:3, :3] = dR; Toff[:3, 3] = dp
        q00 = np.clip(qc0 + dq0, IK[sd].lo, IK[sd].hi)
        for m in modes:
            why, jm, sm, pe, re_, cp = run(m, q00, Toff, da, dd)
            s = st[m]; s["sm"].append(sm); s["pe"].append(pe); s["re"].append(re_); s["jm"].append(jm)
            if why: s["abort"] += 1; s["reasons"].append(("nominal " if nom else "") + why)
    out[str(k_s)] = {m: {"draws": N, "aborts": s["abort"], "nominal_abort": bool(s["reasons"] and s["reasons"][0].startswith("nominal")),
                         "sigma_min_min": round(min(s["sm"]), 4), "sigma_min_p50": round(float(np.median(s["sm"])), 4),
                         "rot_err_max_deg": round(max(s["re"]), 3), "rot_err_p95_deg": round(float(np.percentile(s["re"], 95)), 3),
                         "pos_err_max_mm": round(max(s["pe"]), 3), "jump_max": round(max(s["jm"]), 4), "reasons": s["reasons"][:3]} for m, s in st.items()}
    print(key, sd, "scale", k_s, json.dumps(out[str(k_s)]), flush=True)
json.dump(out, open(f"/tmp/g1_mc28_{key}_{sd}.json", "w"), indent=1)
