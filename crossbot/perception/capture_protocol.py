"""Viewpoint capture protocol for evaluation-only perception captures (pure logic, no simulator imports).

Each viewpoint is processed in a fixed order and gets exactly one outcome:
  1. return to HOME by a JOINT-SPACE move to the fixed HOME joint vector (collision-checked straight joint path,
     never a gripper-pose goal, so it cannot land in another IK branch); if that is impossible, a logged, UNRECORDED simulator harness reset to HOME.
     Every planned-home failure and every reset is written to the viewpoint record (`home_attempt`, `harness_reset`)
     as provenance. Resets are EVALUATION-ONLY capture harness actions: they are not deployment recovery evidence and
     must never be cited as such. A reset that does not restore HOME -> `home_failed` (nothing else attempted);
  2. start-state check: the arm's collision spheres at the measured joints against the physical (unpadded) world
     boxes and the other arm. Penetration -> `bad_start_state` (no planning attempted). Intrusion only into the
     planner padding is recorded as a flag (`start_in_padding`) so a later planning failure is reported as confounded;
  3. plan (the caller may try roll variants about the optical axis, never another view direction or position);
     failure -> `infeasible_by_plan`;
  4. execute, then compare the MEASURED camera pose with the requested one (position and optical-axis angle,
     roll-independent) and the measured joints with the planned final joints. Out of tolerance ->
     `tracking_failure`: the view is NOT recorded (a camera 537 mm off its goal is not a valid view);
  5. otherwise record a stationary burst -> `recorded`.
No substitution: a failed viewpoint is never replaced by another pose. Evaluation labels are not used here.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA = "crossbot-perception/capture-protocol-v1"
OUTCOMES = ("recorded", "infeasible_by_plan", "bad_start_state", "tracking_failure", "home_failed")


@dataclass(frozen=True)
class ReachTolerance:
    pos_m: float = 0.020          # measured camera position vs requested
    axis_deg: float = 3.0         # measured optical axis vs requested
    joint_rad: float = 0.05       # measured joints vs planned final joints (max abs)
    penetration_m: float = 0.002  # sphere penetration into a physical box / other arm counted as collision


def quat_wxyz_to_R(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def pose_error(T_want, T_act) -> Tuple[float, float]:
    """(position error m, optical-axis angle deg); roll about the optical axis is ignored."""
    A, B = np.asarray(T_want, float), np.asarray(T_act, float)
    za, zb = A[:3, 2] / np.linalg.norm(A[:3, 2]), B[:3, 2] / np.linalg.norm(B[:3, 2])
    return float(np.linalg.norm(A[:3, 3] - B[:3, 3])), float(np.degrees(np.arccos(np.clip(za @ zb, -1.0, 1.0))))


def sphere_box_signed(center, radius, box, pad: float = 0.0) -> float:
    """Signed clearance (m) between a sphere and an oriented box {pos, quat(wxyz), dims(full)}; negative = penetration."""
    R = quat_wxyz_to_R(box.get("quat", (1, 0, 0, 0)))
    p = R.T @ (np.asarray(center, float) - np.asarray(box["pos"], float))
    h = np.asarray(box["dims"], float) / 2.0 + pad
    q = np.abs(p) - h
    outside = np.linalg.norm(np.maximum(q, 0.0))
    inside = min(float(np.max(q)), 0.0)
    return float(outside + inside - radius)


def start_state_report(arm_spheres: Sequence[Sequence[float]], boxes: Sequence[Dict[str, Any]],
                       other_spheres: Sequence[Sequence[float]] = (), tol: ReachTolerance = ReachTolerance(),
                       planner_pad: float = 0.005) -> Dict[str, Any]:
    """Physical collision (unpadded boxes, other arm) and planner-padding intrusion of the arm at its measured joints."""
    worst, worst_name, pad_hits = np.inf, None, []
    for (x, y, z, r) in arm_spheres:
        for b in boxes:
            d = sphere_box_signed((x, y, z), r, b)
            if d < worst:
                worst, worst_name = d, b.get("name", "?")
            if sphere_box_signed((x, y, z), r, b, pad=planner_pad * float(b.get("pad_scale", 1.0))) < 0 and b.get("name") not in pad_hits:
                pad_hits.append(b.get("name", "?"))
        for (u, v, w, s) in other_spheres:
            d = float(np.linalg.norm(np.array([x - u, y - v, z - w])) - r - s)
            if d < worst:
                worst, worst_name = d, "other_arm"
    collides = bool(np.isfinite(worst) and worst < -tol.penetration_m)
    return {"min_clearance_m": None if not np.isfinite(worst) else round(float(worst), 4), "closest": worst_name,
            "collides": collides, "start_in_padding": bool(pad_hits), "padding_hits": pad_hits}


@dataclass
class ViewpointOps:
    """Callables supplied by the simulator harness. All poses world frame, 4x4."""
    go_home: Callable[[], Any]                                    # planned return home: bool or {"ok", "status", ...}
    reset_home: Callable[[], Any]                                 # UNRECORDED sim harness reset: None or {"ok", "q_err_rad"}
    start_state: Callable[[], Tuple[list, list, list]]            # (arm spheres, physical boxes, other-arm spheres)
    plan: Callable[[Dict[str, Any]], Dict[str, Any]]              # {"success", "status", "traj", "q_goal", "roll", "T_want"}
    execute: Callable[[Dict[str, Any]], None]
    measured: Callable[[], Tuple[np.ndarray, np.ndarray]]         # (T_world_optical measured, q measured)
    record: Callable[[Dict[str, Any], Dict[str, Any]], None]      # (viewpoint, outcome record) -> burst


def joint_path(q0, q1, max_step_rad: float = 0.02) -> np.ndarray:
    """Straight joint-space path from q0 to the FIXED joint target q1 (endpoints included). Ending exactly at q1 means
    HOME is reached in the same IK branch by construction (no pose goal, no IK)."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    n = max(1, int(np.ceil(np.max(np.abs(q1 - q0)) / max_step_rad)))
    return q0 + (q1 - q0) * np.linspace(0.0, 1.0, n + 1)[:, None]


def path_report(qs, spheres_at: Callable[[Sequence[float]], list], boxes, other_spheres=(),
                tol: ReachTolerance = ReachTolerance()) -> Dict[str, Any]:
    """Collision check of every waypoint (arm spheres at q vs physical boxes and the other arm)."""
    for k, q in enumerate(qs):
        r = start_state_report(spheres_at(q), boxes, other_spheres, tol)
        if r["collides"]:
            return {"clear": False, "first_collision_index": k, "n": len(qs), "closest": r["closest"],
                    "min_clearance_m": r["min_clearance_m"]}
    return {"clear": True, "n": len(qs)}


def same_branch(q, q_ref, tol_rad: float = 0.05) -> bool:
    return bool(np.max(np.abs(np.asarray(q, float) - np.asarray(q_ref, float))) <= tol_rad)


def run_viewpoints(viewpoints: Sequence[Dict[str, Any]], ops: ViewpointOps,
                   tol: ReachTolerance = ReachTolerance(), log: Callable[[Dict[str, Any]], None] = lambda r: None) -> List[Dict[str, Any]]:
    out = []
    for vp in viewpoints:
        rec: Dict[str, Any] = {"schema": SCHEMA, "viewpoint_id": vp["id"], "set": vp.get("set"), "tolerance": asdict(tol)}
        h = ops.go_home()
        h = dict(h) if isinstance(h, dict) else {"ok": bool(h)}
        rec["home_attempt"] = h
        if h.get("ok"):
            rec["home"] = "planned"
        else:
            r_ = ops.reset_home()
            r_ = dict(r_) if isinstance(r_, dict) else {"ok": True}
            rec["home"] = "harness_reset_unrecorded"
            rec["harness_reset"] = dict(r_, evaluation_only=True, deployment_recovery_evidence=False)
            if not r_.get("ok", True):
                rec["outcome"] = "home_failed"; out.append(rec); log(rec); continue
        arm, boxes, other = ops.start_state()
        ss = start_state_report(arm, boxes, other, tol); rec["start_state"] = ss
        if ss["collides"]:
            rec["outcome"] = "bad_start_state"; out.append(rec); log(rec); continue
        p = ops.plan(vp)
        rec["plan"] = {k: p.get(k) for k in ("success", "status", "roll")}
        if not p.get("success"):
            rec["outcome"] = "infeasible_by_plan"
            rec["confounded_by_start_padding"] = ss["start_in_padding"]
            out.append(rec); log(rec); continue
        ops.execute(p)
        T_meas, q_meas = ops.measured()
        pos_e, ax_e = pose_error(p["T_want"], T_meas)
        q_goal = np.asarray(p.get("q_goal", q_meas), float)
        j_e = float(np.max(np.abs(np.asarray(q_meas, float) - q_goal))) if q_goal.size else 0.0
        rec["reach"] = {"pos_err_m": round(pos_e, 4), "axis_err_deg": round(ax_e, 3), "joint_err_rad": round(j_e, 4),
                        "T_meas": np.asarray(T_meas, float).round(5).tolist()}
        if pos_e > tol.pos_m or ax_e > tol.axis_deg or j_e > tol.joint_rad:
            rec["outcome"] = "tracking_failure"; out.append(rec); log(rec); continue
        rec["outcome"] = "recorded"
        ops.record(vp, rec); out.append(rec); log(rec)
    return out


def summarize(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    s = {o: 0 for o in OUTCOMES}
    for r in records:
        s[r["outcome"]] = s.get(r["outcome"], 0) + 1
    s["n"] = len(records)
    s["home_resets"] = sum(r.get("home") == "harness_reset_unrecorded" for r in records)
    s["harness_reset_viewpoints"] = [r["viewpoint_id"] for r in records if r.get("home") == "harness_reset_unrecorded"]
    s["excluded_tracking_failure"] = [r["viewpoint_id"] for r in records if r["outcome"] == "tracking_failure"]
    s["excluded_other"] = [r["viewpoint_id"] for r in records if r["outcome"] not in ("recorded", "tracking_failure")]
    s["infeasible_confounded_by_start_padding"] = sum(bool(r.get("confounded_by_start_padding")) for r in records)
    s["note"] = "harness resets are evaluation-only capture actions, not deployment recovery evidence"
    return s
