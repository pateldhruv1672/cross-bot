"""Frozen evaluator for the pre-registered G1 held-out batches (dev30; v2 for dev31 adds the grasp-check refusal as a failure; v3 adds the scene-settling refusal as a failure). Written and committed BEFORE the run.
Reads runs/<run>/summary.json + trace.json (+ the episode of the recorded robot) and applies the unchanged R0-R6
criteria per seed. Evaluation-only: privileged tray pose / destination, PhysX contact view, sim root state (pelvis,
base velocity/displacement), sim link poses (feet). Usage: python tools/g1_heldout_eval.py runs/g1_tray/<run> out.json"""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from crossbot.robots.g1 import tray as TR  # noqa: E402

LIM = {"R0_sep_mm": 15.0 + 3.0, "tray_mm": 2.0, "ik_pos_mm": 2.0, "R1_desc_mm": 73.0, "R1_s": 4.0, "lead_mm": 10.0,
       "drift_mm": 10.0, "pitch_deg": 3.0, "foot_mm": 5.0, "R2_N": 0.5, "R4_m": 0.300, "rise_z": 0.735,
       "R5_mm": 20.0, "R5_tilt": 2.0, "cups": 4, "R6": 1.0}


def episode_feet(run):
    """Exact feet (IMU + FK) for the recorded robot in p_squat; None if no episode."""
    eps = glob.glob(run + "/episodes/*")
    if not eps:
        return None
    from crossbot.robots.g1.ik import quat_xyzw_to_matrix
    from crossbot.robots.g1.model import default_model
    m = default_model(); meta = json.load(open(eps[0] + "/meta.json")); bn = meta["body_joint_names"]
    rows = [json.loads(l) for l in open(eps[0] + "/steps.jsonl")]
    out = []
    for s in rows:
        if s["phase"] != "p_squat":
            continue
        q = dict(zip(bn, s["body_q"])); Tp = np.eye(4); Tp[:3, :3] = quat_xyzw_to_matrix(s["imu_sim"]["quat_xyzw"]); Tp[:3, 3] = s["pelvis"]
        out.append({sd: (Tp @ m.transform("pelvis", f"{sd}_ankle_roll_link", q))[:3, 3].tolist() for sd in ("left", "right")})
    return {"episode": eps[0], "seed": meta.get("seed"), "motion": TR.foot_motion(out) if out else None}


def evaluate(run):
    S = json.load(open(run + "/summary.json")); T = json.load(open(run + "/trace.json")); res = []
    for R_ in S["results"]:
        k = R_["trace_key"]; pl = R_["place"] or {}; trk = T.get(k, []); o = {"trace_key": k, "seed": R_.get("seed"), "guard_stops": {}}
        for g in ("place_blocked", "retreat_blocked", "retreat_stopped"):
            if pl.get(g):
                o["guard_stops"][g] = pl[g]
        # v2 (dev31): pre-lift grasp check; a refused grasp is a failure of the seed (never lifted)
        gc = pl.get("grasp_check")
        o["grasp_check"] = gc
        if pl.get("grasp_refused") or (gc is not None and not gc.get("ok")):
            o["guard_stops"]["grasp_refused"] = (gc or {}).get("reasons")
        # v3 (dev32): scene-settling validity refusal before any task motion is a failure of the seed
        if pl.get("scene_invalid"):
            o["guard_stops"]["scene_invalid"] = pl["scene_invalid"]
        ul = pl.get("unload_log") or []; tl = pl.get("tilt_log") or []
        un = [r for r in trk if r["phase"] == "p_unload"]
        tr0 = np.array(un[0]["tray"]) if un else None
        sep = bool(ul) and ul[-1][1] == "separated"
        tm = round(1000 * max(np.linalg.norm(np.array(r["tray"]) - tr0) for r in un), 2) if un else None
        ikp = max([max(x[3], x[6]) for x in tl if len(x) >= 9] or [0.0])
        o["R0"] = {"pass": bool(sep and not pl.get("retreat_blocked") and tm is not None and tm <= LIM["tray_mm"] and ikp <= LIM["ik_pos_mm"]
                               and ul[-1][2] <= LIM["R0_sep_mm"]),
                   "separated_mm": ul[-1][2] if sep else None, "first_clear": next((u for u in ul if u[3] is not None and u[3] <= 0.5), None),
                   "tray_move_mm": tm, "ik_pos_max_mm": ikp, "ik_rot_max_deg": max([max(x[4], x[7]) for x in tl if len(x) >= 9] or [0.0]),
                   "jump_max_rad": max([max(x[5], x[8]) for x in tl if len(x) >= 9] or [0.0]), "capped_ticks": pl.get("tilt_capped_ticks"),
                   "tilt_clear": pl.get("tilt_clear")}
        sl = pl.get("squat_log") or []
        if sl and o["R0"]["pass"]:
            t0 = sl[0][0]; reach = next((x for x in sl if x[4] is not None and x[4] >= LIM["R1_desc_mm"]), None)
            sq = [r for r in trk if r["phase"] == "p_squat"]
            try:
                fm = TR.foot_motion([r.get("feet") for r in sq]); foot_err = None
            except (ValueError, TypeError, AttributeError) as ex:
                fm, foot_err = None, f"foot trace unavailable: {ex}"
            r1 = {"time_to_73mm_s": None if reach is None else round(reach[0] - t0, 2), "final_descent_mm": sl[-1][4],
                  "lead_max_mm": round(max(x[1] - (x[4] or 0) for x in sl), 1), "drift_max_mm": max(x[5] for x in sl),
                  "pitch_max_deg": max(x[6] for x in sl), "rise_max_mm": round(max([0.0] + [-(x[4]) for x in sl if x[4] is not None]), 1),
                  "foot_lift_mm": None if fm is None else round(1000 * fm["lift_m"], 2), "foot_slip_mm": None if fm is None else round(1000 * fm["slip_m"], 2),
                  "foot_error": foot_err, "squat_aborted": pl.get("retreat_blocked")}
            r1["pass"] = bool(reach is not None and r1["time_to_73mm_s"] <= LIM["R1_s"] and r1["lead_max_mm"] <= LIM["lead_mm"] + 1e-6
                              and r1["drift_max_mm"] <= LIM["drift_mm"] and r1["pitch_max_deg"] <= LIM["pitch_deg"] and r1["rise_max_mm"] == 0
                              and fm is not None and 1000 * fm["lift_m"] <= LIM["foot_mm"] and 1000 * fm["slip_m"] <= LIM["foot_mm"])
            o["R1"] = r1
            c = [x[8] for x in sl if x[8] is not None]
            o["R2"] = {"contact_max_N": max(c) if c else None, "missing": sum(1 for x in sl if x[8] is None), "tray_move_max_mm": max(x[7] for x in sl)}
            o["R2"]["pass"] = bool(c and o["R2"]["missing"] == 0 and max(c) <= LIM["R2_N"] and o["R2"]["tray_move_max_mm"] <= LIM["tray_mm"])
            rl = pl.get("release_log") or []
            o["R3"] = {"pass": bool(rl and rl[-1]["release_clear"][0] and rl[-1]["hands_clear"][0]), "detail": rl}
            rd = pl.get("retreat_done")
            if rl:
                rel_t = rl[-1]["t"]; trel = min(trk, key=lambda r: abs(r["t"] - rel_t)); after = [r for r in trk if r["t"] >= rel_t]
                tmv = round(1000 * max(np.linalg.norm(np.array(r["tray"]) - np.array(trel["tray"])) for r in after), 2)
            else:
                tmv = None
            o["R4"] = {"retreat_done": rd, "retreat_stopped": pl.get("retreat_stopped"), "tray_move_release_to_end_mm": tmv,
                       "pelvis_z_end": round(trk[-1]["pelvis"][2], 4), "final_phase": pl.get("final_phase")}
            o["R4"]["pass"] = bool(rd and rd["along_mm"] >= 1000 * LIM["R4_m"] and not pl.get("retreat_stopped") and tmv is not None
                                   and tmv <= LIM["tray_mm"] and o["R4"]["pelvis_z_end"] >= LIM["rise_z"])
        else:
            for x in ("R1", "R2", "R3", "R4"):
                o[x] = {"pass": False, "why": "not reached"}
        d = pl.get("tray_vs_dest_mm") or [None, None]
        o["R5"] = {"dx_mm": d[0], "dy_mm": d[1], "tilt_deg": pl.get("tray_tilt_deg"), "cups": pl.get("cups_upright"), "settle_ready": pl.get("settle_ready")}
        o["R5"]["pass"] = bool(d[0] is not None and abs(d[0]) <= LIM["R5_mm"] and abs(d[1]) <= LIM["R5_mm"]
                               and pl.get("tray_tilt_deg") is not None and pl["tray_tilt_deg"] <= LIM["R5_tilt"] and pl.get("cups_upright") == LIM["cups"])
        sp = R_.get("spill_ratio_max")
        o["R6"] = {"spill": sp, "pass": bool(sp is not None and sp < LIM["R6"])}
        o["fell"] = bool(trk and min(r["pelvis"][2] for r in trk) < 0.4)
        o["release_R0_R4"] = all(o[x]["pass"] for x in ("R0", "R1", "R2", "R3", "R4")) and not o["fell"] and "grasp_refused" not in o["guard_stops"] and "scene_invalid" not in o["guard_stops"]
        o["full_R0_R6"] = o["release_R0_R4"] and o["R5"]["pass"] and o["R6"]["pass"]
        res.append(o)
    ep = episode_feet(run)
    if ep and ep["motion"]:
        rec = next((o for o in res if o.get("seed") == ep["seed"] and "R1" in o and o["R1"].get("foot_slip_mm") is not None), None)
        if rec:
            ep["trace_vs_episode_mm"] = {"lift": round(abs(rec["R1"]["foot_lift_mm"] - 1000 * ep["motion"]["lift_m"]), 2),
                                         "slip": round(abs(rec["R1"]["foot_slip_mm"] - 1000 * ep["motion"]["slip_m"]), 2)}
    return {"criteria_limits": LIM, "robots": res, "episode_foot_check": ep,
            "release_pass": f"{sum(o['release_R0_R4'] for o in res)}/{len(res)}", "full_pass": f"{sum(o['full_R0_R6'] for o in res)}/{len(res)}"}


if __name__ == "__main__":
    out = evaluate(sys.argv[1].rstrip("/"))
    json.dump(out, open(sys.argv[2], "w"), indent=1, default=float)
    for o in out["robots"]:
        print(o["trace_key"], o.get("seed"), {x: o[x]["pass"] for x in ("R0", "R1", "R2", "R3", "R4", "R5", "R6")}, "release", o["release_R0_R4"], "full", o["full_R0_R6"], o["guard_stops"] or "")
    print("release", out["release_pass"], "full", out["full_pass"], "episode_check", (out["episode_foot_check"] or {}).get("trace_vs_episode_mm"))
