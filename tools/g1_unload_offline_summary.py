
exec(open("tools/g1_unload_offline_lib.py").read())
from crossbot.robots.g1.ik import rot_log
d = json.load(open("/tmp/g1_off_paths_finger_prof.json"))
summ = {}
for prof in ("0.4/1.2/6", "0.5/1.0/4", "0.4/1.0/5"):
    for key, v in d.items():
        for sd in ("left", "right"):
            x = v[sd][f"beta={prof}"]; rec = x["rec"]
            ds = x["d_sep_mm"]; dmax = min(20.0, (max([ds[k] for k in ("1.8", "adv_s1.6") if ds[k] is not None] or [20]) + 3.0))
            seg = [r for r in rec if r["d_mm"] <= dmax]
            Fp = [r["F"]["1.6"] for r in seg]
            mono = all(Fp[i + 1] <= Fp[i] + 1e-6 for i in range(len(Fp) - 1))
            sep_i = next((i for i, r in enumerate(seg) if r["F"]["1.6"] <= 0.5), None)
            after = [-r["floor_interference_mm"] for r in seg[sep_i:]] if sep_i is not None else []
            summ[f"{prof}|{key}|{sd}"] = {"d_sep": ds, "checked_to_mm": dmax, "alpha_at_15": [r["alpha_deg"] for r in rec if r["d_mm"] == 15.0][0],
                "F_at_15": [r["F"] for r in rec if r["d_mm"] == 15.0][0], "F_monotone_s1.6": mono,
                "floor_gap_mono_after_sep": all(after[i + 1] >= after[i] - 1e-6 for i in range(len(after) - 1)),
                "rot_err_max_deg": max(r["rot_err_deg"] for r in seg), "pos_err_max_mm": max(r["pos_err_mm"] for r in seg),
                "jump_max_rad": max(r["jump_rad"] for r in seg), "sigma_min": min(r["sigma_min"] for r in seg),
                "limit_margin_min": min(r["limit_margin_rad"] for r in seg), "other_clear_min_mm": min(r["other_clear_mm"] for r in seg),
                "other_obj": min(seg, key=lambda r: r["other_clear_mm"])["other_obj"]}
json.dump(summ, open("/tmp/g1_off_summary.json", "w"), indent=1)
for k, v in summ.items():
    print(k, v["d_sep"]["1.6"], v["d_sep"]["1.8"], v["d_sep"]["adv_s1.6"], v["d_sep"]["2.2"], "to", v["checked_to_mm"], "a15", v["alpha_at_15"], "mono", v["F_monotone_s1.6"], v["floor_gap_mono_after_sep"], "rot", v["rot_err_max_deg"], "pos", v["pos_err_max_mm"], "jump", v["jump_max_rad"], "smin", v["sigma_min"], "lim", v["limit_margin_min"], "clear", v["other_clear_min_mm"], v["other_obj"])
# dev26 commanded rotation in the tray frame from SERVO START (not from the preload ramp) to the end
tr0 = TR["after_s0_k0"]
for sd in ("left", "right"):
    base = None
    for i in (229, 230, 237, 244):
        s = rows[i]; rr = min(tr0, key=lambda r: abs(r["t"] - s["t_sensor"]["sim_s"]))
        Ttt, _ = T_torso_tray_from(rr["q_body"], rr["wrist_in_tray"]["left"], rr["wrist_in_tray"]["right"])
        W = np.linalg.inv(Ttt) @ IK[sd].fk(np.array(s["action"]["q_target"][ARM_SL[sd]]))
        if base is None: base = W
        print("dev26 cmd", sd, i, s["t_sensor"]["sim_s"], "rot deg vs step229", np.round(np.degrees(rot_log(W[:3, :3] @ base[:3, :3].T)), 2).tolist())
