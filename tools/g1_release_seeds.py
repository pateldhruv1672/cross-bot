
import json, sys, numpy as np
exec(open("tools/g1_release_sweep.py").read().split("cases = [")[0])
trs = json.load(open(run + "/trace.json")); summ_all = {r["trace_key"]: r for r in summ["results"]}
def unload_end(key):
    rr = [r for r in trs[key] if r["phase"] == "p_unload"][-1]
    return rr, np.array(rr["wrist_in_tray"]["left"]), np.array(rr["wrist_in_tray"]["right"])
_, l0, r0 = unload_end("after_s0_k0")
COM = np.array([0.0, (0.61 * 0.10 * 2 - 0.18 * 0.10 * 2) / 2.18])   # layout payload CoM in the tray frame (privileged)
res_out = {}
for key in ("after_s0_k0", "after_s1_k1", "after_s2_k2"):
    rr, l, r_ = unload_end(key)
    dmean = 0.5 * ((l - l0) + (r_ - r0))           # wrists moved by dmean in the tray frame => tray moved -dmean rel. hands
    T = Ttt.copy(); T[:3, 3] = Ttt[:3, 3] - Ttt[:3, :3] @ dmean
    dxy = tuple(np.array(summ_all[key]["place"]["tray_vs_dest_mm"][:2]) / 1000.0)
    c = RP.ReleaseContext(T_torso_tray=T, q_arm=ctx.q_arm, hand_q=hq, pelvis_height=ctx.pelvis_height, tray=FLAT_TRAY, tray_vs_dest_xy=dxy)
    need = None
    for dh in [-x / 1000 for x in range(20, 85, 5)]:
        if RP.plan_withdrawal(c, "squat", dh=dh, start_tol_m=0.004).feasible:
            need = dh; break
    p50 = RP.plan_withdrawal(c, "squat", dh=-0.05, start_tol_m=0.004)
    p65 = RP.plan_withdrawal(c, "squat", dh=-0.065, start_tol_m=0.004)
    drift65 = {f"dx{dx:+.1f}_pitch{pt:+.0f}": RP.plan_withdrawal(c, "squat", dh=-0.065, start_tol_m=0.004, squat_dx_per_m=dx, squat_pitch_deg_per_m=pt).reason
               for dx in (-0.3, -0.15, 0.15, 0.3) for pt in (-45.0, 45.0)}
    res_out[key] = {"approximate_state": key != "after_s0_k0", "state_note": "seed 0: recorded episode state; seeds 1-2: seed-0 arm/hand joints with the tray shifted to match their recorded wrist-in-tray positions (no episode for them)", "wrist_offset_vs_s0_mm": np.round(1000 * dmean, 1).tolist(),
                    "left_right_wrist_z_in_tray_mm": [round(1000 * l[2], 1), round(1000 * r_[2], 1)],
                    "min_feasible_squat_mm": None if need is None else round(-1000 * need), "squat50": p50.summary(), "squat65": p65.summary(),
                    "squat65_drift_per_metre": drift65,
                    "tray_vs_dest_mm": [round(1000 * v, 1) for v in dxy],
                    "tray_com_support_margin_mm": round(1000 * RP.tray_support_margin(COM, dxy), 1)}
    print(key, json.dumps(res_out[key]), flush=True)
json.dump(res_out, open(sys.argv[4], "w"), indent=1)
