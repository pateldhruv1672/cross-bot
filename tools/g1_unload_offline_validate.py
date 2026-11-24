
exec(open("tools/g1_unload_offline_lib.py").read())
ul = {r["trace_key"]: r["place"]["unload_log"] for r in SUM["results"]}
out = {}
for key, trk in TR.items():
    log = ul[key]; t0 = log[0][0]
    r0 = min([r for r in trk if "q_body" in r], key=lambda r: abs(r["t"] - t0))
    res = {"t0": r0["t"]}
    for s_band in (0.6, S_COMPLIANCE, 1.6):
        series = {}
        for sd in ("left", "right"):
            qc0, Ttt0 = q_cmd_from_actual(r0, sd, s=s_band)
            qa0 = np.array(r0["q_body"][ARM_SL[sd]]); F0 = contact_force(r0, sd)
            cm = ContactModel(sd, qa0, qc0, Ttt0, F0, s=s_band)
            W0 = IK[sd].fk(qc0); zt = Ttt0[:3, 2]; q = qc0.copy(); pts = []
            for (t, st, dz_mm, fm) in log:
                Wt = W0.copy(); Wt[:3, 3] -= zt * dz_mm / 1000.0
                q, inf = IK[sd].solve(Wt, q0=q, iters=100)
                rr = min(trk, key=lambda r: abs(r["t"] - t))
                Fh, k, u = cm.force(q)
                pts.append((t, dz_mm, round(Fh, 3), round(contact_force(rr, sd), 3), round(float(np.degrees(inf["rot_err"])), 2)))
            series[sd] = {"c0_mm_per_N": round(1000 * cm.c0, 3), "F0": round(F0, 3), "pts": pts}
        # error stats
        e = [p[2] - p[3] for sd in series for p in series[sd]["pts"]]
        res[f"s={s_band}"] = {"rms_N": round(float(np.sqrt(np.mean(np.square(e)))), 3), "mean_N": round(float(np.mean(e)), 3),
                              "c0": {sd: series[sd]["c0_mm_per_N"] for sd in series},
                              "end": {sd: series[sd]["pts"][-1] for sd in series}, "series": series}
    out[key] = res
    print(key, {k: (v["rms_N"], v["mean_N"], v["c0"], v["end"]) for k, v in res.items() if k.startswith("s=")})
# seed 0: reproduced commanded path vs the recorded q_target
s0 = out["after_s0_k0"]; 
json.dump(out, open("/tmp/g1_off_validate.json", "w"))
