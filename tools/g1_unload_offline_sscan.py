
exec(open("tools/g1_unload_offline_lib.py").read())
ul = {r["trace_key"]: r["place"]["unload_log"] for r in SUM["results"]}
scan = {}
for s_band in (1.0, 1.2, 1.4, 1.5, 1.6, 1.7, 1.8, 2.0, 2.2):
    tot = []; per = {}
    for key, trk in TR.items():
        log = ul[key]; t0 = log[0][0]; r0 = min([r for r in trk if "q_body" in r], key=lambda r: abs(r["t"] - t0)); e = []
        for sd in ("left", "right"):
            qc0, Ttt0 = q_cmd_from_actual(r0, sd, s=s_band); qa0 = np.array(r0["q_body"][ARM_SL[sd]]); F0 = contact_force(r0, sd)
            cm = ContactModel(sd, qa0, qc0, Ttt0, F0, s=s_band); W0 = IK[sd].fk(qc0); zt = Ttt0[:3, 2]; q = qc0.copy()
            for (t, st, dz_mm, fm) in log[::3]:
                Wt = W0.copy(); Wt[:3, 3] -= zt * dz_mm / 1000.0; q, inf = IK[sd].solve(Wt, q0=q, iters=100)
                rr = min(trk, key=lambda r: abs(r["t"] - t)); e.append(cm.force(q)[0] - contact_force(rr, sd))
        per[key] = round(float(np.sqrt(np.mean(np.square(e)))), 3); tot += e
    scan[s_band] = {"rms_all": round(float(np.sqrt(np.mean(np.square(tot)))), 3), "mean_all": round(float(np.mean(tot)), 3), "per_seed": per}
    print(s_band, scan[s_band])
json.dump(scan, open("/tmp/g1_off_sscan.json", "w"))
