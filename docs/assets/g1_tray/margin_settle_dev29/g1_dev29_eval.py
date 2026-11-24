
exec(open("tools/g1_unload_offline_lib.py").read())
from crossbot.robots.g1.ik import rot_log
TR27 = json.load(open("/tmp/dev29_trace.json")); S27 = json.load(open("runs/g1_tray/margin_settle_dev29/summary.json"))
res = {}
def ankles(r):
    Ttt, err = T_torso_tray_from(r["q_body"], r["wrist_in_tray"]["left"], r["wrist_in_tray"]["right"])
    q = dict(zip(BODY_JOINTS, r["q_body"])); Ti = np.linalg.inv(Ttt)
    Tpt = m.transform("pelvis", "torso_link", q)
    return {s: (Ti @ np.linalg.inv(Tpt) @ m.transform("pelvis", f"{s}_ankle_roll_link", q))[:3, 3] for s in ("left", "right")}, Ttt, err
for R_ in S27["results"]:
    key = R_["trace_key"]; trk = [r for r in TR27[key] if "q_body" in r]; pl = R_["place"]; o = {}
    ul = pl["unload_log"]; tl = pl.get("tilt_log") or []
    first_clear = next((u for u in ul if u[3] is not None and u[3] <= 0.5), None)
    un = [r for r in trk if r["phase"] == "p_unload"]
    tray0 = np.array(un[0]["tray"])
    o["R0"] = {"contact_start_N": ul[0][3], "first_clear": first_clear, "end": ul[-1], "servo_ticks": len(ul),
               "tray_move_unload_mm": round(1000 * max(np.linalg.norm(np.array(r["tray"]) - tray0) for r in un), 2),
               "ik_pos_max_mm": max(max(x[3], x[6]) for x in tl if len(x) >= 9) if tl else None,
               "ik_rot_max_deg": max(max(x[4], x[7]) for x in tl if len(x) >= 9) if tl else None,
               "jump_max_rad": max(max(x[5], x[8]) for x in tl if len(x) >= 9) if tl else None, "abort": pl.get("retreat_blocked"),
               "last_tilt": tl[-4:]}
    # torso-tray drift during unload
    a0, T0, _ = ankles(un[0]); a1, T1, _ = ankles(un[-1])
    o["torso_tray_change_unload"] = {"dpos_mm": np.round(1000 * (T1[:3, 3] - T0[:3, 3]), 1).tolist(), "drot_deg": np.round(np.degrees(rot_log(T1[:3, :3] @ T0[:3, :3].T)), 2).tolist()}
    sl = pl.get("squat_log") or []
    if sl:
        t0 = sl[0][0]; reach = next((x for x in sl if x[4] is not None and x[4] >= 73.0), None)
        sq = [r for r in trk if r["phase"] == "p_squat"]
        A0, _, _ = ankles(sq[0]); lift = slip = 0.0
        for r in sq:
            A, _, _ = ankles(r)
            lift = max(lift, max(1000 * (A[s][2] - A0[s][2]) for s in A)); slip = max(slip, max(1000 * np.linalg.norm(A[s][:2] - A0[s][:2]) for s in A))
        fm = [x[8] for x in sl if x[8] is not None]
        o["R1"] = {"t_start": t0, "reach_73mm": reach, "time_to_73mm_s": None if reach is None else round(reach[0] - t0, 2),
                   "final": sl[-1], "lead_max_mm": round(max(x[1] - (x[4] or 0) for x in sl), 1), "drift_max_mm": max(x[5] for x in sl),
                   "pitch_max_deg": max(x[6] for x in sl), "min_measured_descent_mm": min(x[4] for x in sl if x[4] is not None),
                   "rise_max_mm": round(max([0.0] + [-(x[4]) for x in sl if x[4] is not None]), 1),
                   "foot_lift_max_mm_recon": round(lift, 1), "foot_slip_max_mm_recon": round(slip, 1)}
        o["R2"] = {"contact_max_N": max(fm) if fm else None, "n_missing_contact": sum(1 for x in sl if x[8] is None), "tray_move_max_mm": max(x[7] for x in sl)}
    o["R3"] = pl.get("release_log")
    ret = [r for r in trk if r["phase"] == "p_retreat"]; st = [r for r in trk if r["phase"] == "p_stand"]; fin = trk[-1]
    if ret:
        p0 = np.array(ret[0]["pelvis"][:2]); p1 = np.array((st[0] if st else ret[-1])["pelvis"][:2])
        rel_t = pl["release_log"][-1]["t"]; trel = min(trk, key=lambda r: abs(r["t"] - rel_t))
        trz = np.array(trel["tray"])
        after = [r for r in trk if r["t"] >= rel_t]
        rl = pl.get("retreat_log") or []
        o["R4"] = {"retreat_done": pl.get("retreat_done"), "retreat_log_last": rl[-1:] , "contact_max_retreat_N": max([x[4] for x in rl if x[4] is not None] or [None]) if rl else None,
                   "retreat_stopped": pl.get("retreat_stopped"), "base_retreat_m": round(float(np.linalg.norm(p1 - p0)), 3),
                   "retreat_s": round(ret[-1]["t"] - ret[0]["t"], 2),
                   "tray_move_release_to_end_mm": round(1000 * max(np.linalg.norm(np.array(r["tray"]) - trz) for r in after), 2),
                   "pelvis_z_end": round(fin["pelvis"][2], 4), "final_phase": pl.get("final_phase"),
                   "contact_max_after_release_N": round(max([max(np.linalg.norm(r["tray_contact_N"]["left"]), np.linalg.norm(r["tray_contact_N"]["right"])) for r in after if r.get("tray_contact_N")] or [0]), 3)}
    else:
        ab = [r for r in trk if r["phase"] in ("retreat_blocked", "placed_done")]
        o["post_abort"] = {"hold_s": round(ab[-1]["t"] - ab[0]["t"], 2), "pelvis_z_range_mm": [round(1000 * min(r["pelvis"][2] for r in ab), 1), round(1000 * max(r["pelvis"][2] for r in ab), 1)],
                           "tray_move_mm": round(1000 * max(np.linalg.norm(np.array(r["tray"]) - tray0) for r in un + ab), 2),
                           "contact_max_N": round(max([max(np.linalg.norm(r["tray_contact_N"]["left"]), np.linalg.norm(r["tray_contact_N"]["right"])) for r in ab if r.get("tray_contact_N")] or [0]), 3),
                           "upright_min": round(min(r["pelvis_up"] for r in ab), 5)}
    o["R5"] = {"tray_vs_dest_mm": pl["tray_vs_dest_mm"], "tilt_deg": pl["tray_tilt_deg"], "cups": pl["cups_upright"]}
    o["R6"] = {"spill": R_["spill_ratio_max"]}
    o["tilt_capped_ticks"] = pl.get("tilt_capped_ticks"); o["tilt_clear"] = pl.get("tilt_clear"); o["settle_ready"] = pl.get("settle_ready"); o["place_blocked"] = pl.get("place_blocked")
    o["place_detail"] = {k_: pl.get(k_) for k_ in ("arrive_err", "place_shift_mm", "place_remaining_mm", "held_fk_vs_priv_mm", "drop_mm")}
    o["fell"] = bool(min(r["pelvis"][2] for r in trk) < 0.4)
    res[key] = o
    print(key, json.dumps(o, default=float)[:2500]); print()
json.dump(res, open("/tmp/dev29_eval_raw.json", "w"), default=float, indent=1)
