"""Summaries of a pilot run from the per-tick records: commanded vs measured motion per phase (Go2), standing and
wrist tracking (G1). Values are measured from the simulator state; nothing is inferred from commands alone."""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def go2_phase_summary(recs: List[dict], settle_s: float = 1.0) -> Dict[str, dict]:
    """Per phase (in order of appearance): commanded vx/vy/wz, measured mean body velocities after ``settle_s``,
    displacement in the base frame at phase start, yaw change. ``recs`` need t, phase, cmd [vx,vy,wz], pos [x,y,z],
    yaw, lin_vel_b, ang_vel_b."""
    out: Dict[str, dict] = {}
    order: List[str] = []
    by: Dict[str, List[dict]] = {}
    for r in recs:
        key = r["phase_key"] if "phase_key" in r else r["phase"]
        if key not in by:
            by[key] = []; order.append(key)
        by[key].append(r)
    for key in order:
        rows = by[key]
        t0 = rows[0]["t"]
        steady = [r for r in rows if r["t"] - t0 >= settle_s] or rows
        p0, p1 = np.array(rows[0]["pos"][:2]), np.array(rows[-1]["pos"][:2])
        yaw0 = rows[0]["yaw"]
        d = p1 - p0
        fwd = d[0] * math.cos(yaw0) + d[1] * math.sin(yaw0)
        lat = -d[0] * math.sin(yaw0) + d[1] * math.cos(yaw0)
        dyaw = sum(_wrap(rows[i + 1]["yaw"] - rows[i]["yaw"]) for i in range(len(rows) - 1))
        dur = rows[-1]["t"] - t0 + 0.02
        cmd = rows[0]["cmd"]
        out[key] = {"phase": rows[0]["phase"], "seconds": round(dur, 2), "cmd_vx": cmd[0], "cmd_vy": cmd[1], "cmd_wz": cmd[2],
                    "meas_vx_steady": round(float(np.mean([r["lin_vel_b"][0] for r in steady])), 3),
                    "meas_vy_steady": round(float(np.mean([r["lin_vel_b"][1] for r in steady])), 3),
                    "meas_wz_steady": round(float(np.mean([r["ang_vel_b"][2] for r in steady])), 3),
                    "forward_m": round(float(fwd), 3), "lateral_m": round(float(lat), 3), "yaw_change_deg": round(math.degrees(dyaw), 1),
                    "yaw_rate_achieved_ratio": (round(math.degrees(dyaw) / math.degrees(cmd[2] * dur), 3) if abs(cmd[2]) > 1e-6 else None),
                    "base_z_mean": round(float(np.mean([r["pos"][2] for r in rows])), 3),
                    "tilt_max_deg": round(float(max(r["tilt_deg"] for r in rows)), 1)}
    return out


def g1_summary(recs: List[dict]) -> dict:
    free = [r for r in recs if not r.get("pinned", True)]
    out = {"ticks": len(recs), "ticks_free": len(free)}
    if not free:
        return out
    out["pelvis_z_mean_free"] = round(float(np.mean([r["pos"][2] for r in free])), 4)
    out["pelvis_z_min_free"] = round(float(np.min([r["pos"][2] for r in free])), 4)
    out["tilt_max_deg_free"] = round(float(max(r["tilt_deg"] for r in free)), 2)
    out["xy_drift_m"] = round(float(np.linalg.norm(np.subtract(free[-1]["pos"][:2], free[0]["pos"][:2]))), 4)
    for side in ("left", "right"):
        e = [r["wrist_err_mm"][side] for r in free if r.get("wrist_err_mm") and r["wrist_err_mm"].get(side) is not None and r.get("tracking")]
        if e:
            out[f"{side}_wrist_err_mm_median"] = round(float(np.median(e)), 2)
            out[f"{side}_wrist_err_mm_max"] = round(float(np.max(e)), 2)
    h = [r["hand_err_rad_max"] for r in free if r.get("hand_err_rad_max") is not None and r.get("hand_settled")]
    if h:
        out["hand_tracking_err_rad_median"] = round(float(np.median(h)), 4)
        out["hand_tracking_err_rad_max"] = round(float(np.max(h)), 4)
    return out
