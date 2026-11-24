"""Lid handling for the D00864 serving task: grasp choice, proprioceptive pre-grasp correction, task-state records.

Pure functions (no Isaac, no cuRobo) so the decisions are unit-tested.

Finger kinematics (xarm7.usd, xarm_gripper_base_link frame, +z toward the tool): the outer knuckle pivots at
(y 35.0, z 59.1) mm and carries the finger at (y 70.46, z 101.14) mm (L = 55.0 mm, 40.1 deg from the tool axis); the
inner knuckle keeps the finger parallel. Closing by theta moves each finger inward by L(sin 40.1 - sin(40.1 - theta)) AND
toward the tool tip by L(cos(40.1 - theta) - cos 40.1): the fingertips DESCEND while closing (3.0 mm at the 81.2 mm
flange, 6.2 mm at the 71 mm dome). Open (theta 0): inner faces 89 mm apart, tips 10 mm above the TCP (link_tcp).
NOTE: the normalized gripper value g under a force-limited squeeze is NOT a width measure (the 71 mm sleeve grasp holds at
g 0.455 = 22 deg, while contact geometry gives 11.4 deg); an earlier reading of the lid_v3/v4 stalls as flange contact
was wrong: by geometry they were on the dome.

Grasp choice (by analysis after lid_v1-v8): outside the flange. Contact band 0-7.2 mm with the widest lip at the bottom
(squeeze pushes the lid down, the lip catches the pads on lift); the dome tapers inward going up (wedge) and lid_v3/v4
popped out of it on lift. lid_v8 (flange, tips 3.5 mm up before closing) jammed the descending tips into the table
(stall at g 0.05) and the lid was flicked out when the lift freed them: the pre-close tip height must include the
closing arc (3.0 mm) and the arm drop observed while closing (2.7 mm in lid_v8).
"""
from __future__ import annotations
import math
from typing import Dict, List, Optional
import numpy as np

GRIPPER_OPEN_GAP_M = 0.089          # finger collision inner faces at drive 0 (y +-0.0445 in xarm_gripper_base_link)
TCP_BEYOND_TIP_M = 0.010            # finger collision ends at z 0.162; TCP (link_tcp) at 0.172: in a top-down grasp the
                                    # fingertips are 10 mm ABOVE the TCP with the gripper open
KNUCKLE_L_M = math.hypot(0.07046 - 0.035, 0.10114 - 0.0591)
KNUCKLE_DEG0 = math.degrees(math.atan2(0.07046 - 0.035, 0.10114 - 0.0591))
ARM_DROP_WHILE_CLOSING_M = 0.0027   # measured, lid_v8 (TCP 0.8944 -> 0.8917 during the close)

LID = {"flange_outer_bottom_d": 0.0812, "flange_outer_top_d": 0.0786, "flange_top_z": 0.0071,
       "dome_d_bottom": 0.0712, "dome_d_top": 0.0672, "dome_top_z": 0.0181, "dome_bottom_z": 0.0077}


def finger_closure(width_m: float) -> Dict:
    """Drive angle at which the inner faces are `width_m` apart, and how far the tips have descended (toward the TCP)."""
    dy = (GRIPPER_OPEN_GAP_M - width_m) / 2
    s = math.sin(math.radians(KNUCKLE_DEG0)) - dy / KNUCKLE_L_M
    if not -1.0 <= s <= 1.0:
        raise ValueError(f"width {width_m} outside the finger range")
    a = math.degrees(math.asin(s)); theta = KNUCKLE_DEG0 - a
    dz = KNUCKLE_L_M * (math.cos(math.radians(a)) - math.cos(math.radians(KNUCKLE_DEG0)))
    return {"theta_deg": theta, "tip_descent_m": dz}


# Contact-surface taper (deg from vertical, narrowing upward = squeezing pushes the lid UP) of the DERIVED colliders:
# flange outer above its 0.7 mm bulge 17-45 deg (0.5 mm bands, measured); dome hull 7 deg (after the lid_v13 collider fix;
# the earlier single cap hull made it 32 deg). Finger friction 1.2 (max-combined), so both hold statically; the smaller
# taper is preferred because every lift so far (v8-v13) ejected the lid from a tapered contact.
TAPER_DEG = {"flange": 17.0, "dome": 7.0}


def lid_dims(scale: float = 1.0) -> Dict:
    """LID grip dims of a uniformly scaled D00864 lid (the derived surface is an exact uniform scale of the scan)."""
    return {k: v * float(scale) for k, v in LID.items()}


def choose_lid_grasp(lid: Dict = None, arm_drop_m: float = 0.0) -> Dict:
    """Pre-close fingertip band (above the lid base) per candidate so that after the closing arc (and an optional arm drop;
    0 since the pre-close check measures the settled TCP, lid_v12/v13: drop 0.2 mm) the tips keep off the table/flange and
    keep >= 2 mm (flange) / 3 mm (dome) of contact. Choice: smallest contact taper among options with positive margins.
    lid: grip dims (default the 1.00x LID); margins and taper limits are physical and do not scale."""
    lid = lid or LID; opts = {}
    f = finger_closure(lid["flange_outer_bottom_d"])
    c_lo, c_hi = 0.0005, lid["flange_top_z"] - 0.002
    lo, hi = c_lo + f["tip_descent_m"] + arm_drop_m, c_hi + f["tip_descent_m"]
    opts["flange"] = {"width_m": lid["flange_outer_bottom_d"], **f, "contact_band_m": [c_lo, c_hi], "tip_band_m": [lo, hi],
                      "vertical_margin_m": max(0.0, hi - lo) / 2, "lateral_margin_m": (GRIPPER_OPEN_GAP_M - lid["flange_outer_bottom_d"]) / 2,
                      "taper_deg": TAPER_DEG["flange"]}
    d = finger_closure(lid["dome_d_bottom"])
    c_lo, c_hi = lid["dome_bottom_z"] + 0.0005, lid["dome_top_z"] - 0.003
    lo, hi = c_lo + d["tip_descent_m"] + arm_drop_m, c_hi + d["tip_descent_m"]
    opts["dome"] = {"width_m": lid["dome_d_bottom"], **d, "contact_band_m": [c_lo, c_hi], "tip_band_m": [lo, hi],
                    "vertical_margin_m": max(0.0, hi - lo) / 2, "lateral_margin_m": (GRIPPER_OPEN_GAP_M - lid["dome_d_bottom"]) / 2,
                    "taper_deg": TAPER_DEG["dome"]}
    ok = [k for k, o in opts.items() if o["vertical_margin_m"] > 0.0005 and o["lateral_margin_m"] > 0.002]
    best = min(ok, key=lambda k: opts[k]["taper_deg"]) if ok else None
    return {"choice": best, "options": opts}


def lid_grasp_tcp_z(lid_base_z: float, option: Optional[str] = None, lid: Dict = None) -> float:
    """TCP height for the chosen lid grasp: fingertips at the centre of its pre-close band (tips 10 mm above the TCP)."""
    r = choose_lid_grasp(lid); k = option or r["choice"]; band = r["options"][k]["tip_band_m"]
    return float(lid_base_z + 0.5 * (band[0] + band[1]) - TCP_BEYOND_TIP_M)


def flange_grasp_tcp_z(lid_base_z: float, tip_above_base: Optional[float] = None) -> float:
    """TCP height for the outside-flange grasp: fingertips `tip_above_base` above the lid base (default: band centre)."""
    band = choose_lid_grasp()["options"]["flange"]["tip_band_m"]
    t = 0.5 * (band[0] + band[1]) if tip_above_base is None else tip_above_base
    return float(lid_base_z + t - TCP_BEYOND_TIP_M)


def pregrasp_offset(commanded: List[float], measured: List[float], limit_m: float = 0.012) -> np.ndarray:
    """Tracking offset measured at a contact-free pre-grasp: what has to be added to a commanded TCP target so the
    measured TCP lands on it (static sag + steady-state error of the simulated drives). Fails closed when implausible."""
    off = np.asarray(commanded, float) - np.asarray(measured, float)
    if not np.all(np.isfinite(off)) or float(np.linalg.norm(off)) > limit_m:
        raise ValueError(f"pre-grasp tracking offset {np.round(off * 1000, 1).tolist()} mm exceeds {limit_m * 1000:.0f} mm")
    return off


def grasp_ready(measured_tcp, target_tcp, lid_base_z: float, lateral_tol: float, tip_band: List[float]) -> Dict:
    """Go/no-go before closing on the lid, from the measured TCP only (tips 10 mm above the TCP, open gripper)."""
    m = np.asarray(measured_tcp, float); t = np.asarray(target_tcp, float)
    lat = float(np.linalg.norm(m[:2] - t[:2])); tip = float(m[2] + TCP_BEYOND_TIP_M - lid_base_z)
    ok = lat <= lateral_tol and tip_band[0] <= tip <= tip_band[1]
    return {"ok": bool(ok), "lateral_err_m": lat, "tip_above_lid_base_m": tip, "tip_band_m": list(tip_band), "lateral_tol_m": lateral_tol}


# ---- seat-plane offset (round 5 analysis) ---------------------------------------------------------------------------
SEAT_PLANE_Z = 0.0965       # flange/bead contact height in the shared cup/lid frame (bead 97.2-100.2, flange 93.3-100.4 mm)


def seat_plane_offset(cup_pos, cup_quat, lid_pos, lid_quat, axis_xy=(6.2e-5, -3.365e-4), z_plane: float = None) -> Dict:
    """Where the lid's axis point at the seat plane sits relative to the cup's, in the cup frame. The verifier's xy is
    measured at the shared frame ORIGIN (cup base, 96.5 mm below the seat), where a small tilt adds ~1.7 mm per degree:
    lid_v16 1.48 mm at the origin = 0.19 mm at the seat with 0.62 deg tilt."""
    z_plane = SEAT_PLANE_Z if z_plane is None else z_plane          # scaled lids pass SEAT_PLANE_Z * scale
    Rc = _R(cup_quat); Rl = _R(lid_quat); p = Rc.T @ (np.asarray(lid_pos, float) - np.asarray(cup_pos, float)); R = Rc.T @ Rl
    a = np.array([axis_xy[0], axis_xy[1], z_plane]); q = R @ a + p
    return {"xy_m": float(np.hypot(*(q[:2] - a[:2]))), "dz_m": float(q[2] - z_plane), "origin_xy_m": float(np.hypot(*p[:2])),
            "tilt_deg": math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))}


def _R(q):
    w, x, y, z = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# ---- carry with the lid held (round 4) -----------------------------------------------------------------------------
# lid_v15 trace (15 Hz): the lid stayed at 1.1-1.2 deg to the tool axis (no slip in the pinch) while the TCP reached
# v_xy 0.46 m/s, a_xy 2.5 m/s^2 and a tool rotation rate of 24-33 deg/s, then escaped in the frame where v_xy was
# 0.56 m/s and the tool rotated at 69 deg/s (tracking error 6.9 deg). Limits are set well inside the held envelope:
# v <= 0.15 m/s (~1/3 of the last held speed), a <= 0.5 m/s^2 (1/5 of the held peak), rotation <= 10 deg/s (~1/3).
CARRY_LIMITS = {"v_max": 0.15, "a_max": 0.5, "w_max_deg": 10.0}


def _quat_angle_deg(q1, q2):
    d = abs(float(np.dot(np.asarray(q1, float), np.asarray(q2, float))))
    return math.degrees(2 * math.acos(min(1.0, d)))


def time_scale_factor(pos, quat, dt: float, v_max: float = CARRY_LIMITS["v_max"], a_max: float = CARRY_LIMITS["a_max"],
                      w_max_deg: float = CARRY_LIMITS["w_max_deg"]) -> Dict:
    """Uniform time scaling s >= 1 for a TCP path sampled every `dt` s: speeds scale by 1/s, accelerations by 1/s^2,
    rotation rates by 1/s. Returns s and the original/scaled peaks."""
    P = np.asarray(pos, float); n = len(P)
    if n < 2:
        return {"s": 1.0, "v": 0.0, "a": 0.0, "w_deg": 0.0}
    V = np.diff(P, axis=0) / dt; v = float(np.linalg.norm(V, axis=1).max())
    a = float(np.linalg.norm(np.diff(V, axis=0) / dt, axis=1).max()) if n > 2 else 0.0
    w = max(_quat_angle_deg(quat[i], quat[i + 1]) for i in range(n - 1)) / dt
    s = max(1.0, v / v_max, math.sqrt(a / a_max) if a > 0 else 1.0, w / w_max_deg)
    return {"s": float(s), "v": v, "a": a, "w_deg": w, "v_scaled": v / s, "a_scaled": a / s ** 2, "w_scaled_deg": w / s}


# Hold force bound from lid_v13: the outside-flange pinch with a 0.02 rad lead squirted out on a contact taper >= 17 deg.
# The upward (wedge) push is ~ N * tan(taper) with N ~ lead (stiff drive): keep the dome's wedge push at <= 50 % of
# v13's minimum, i.e. lead <= 0.5 * 0.02 * tan(17) / tan(taper). Dome (7 deg): <= 0.0249 rad -> 0.02 (2x lid_v15's 0.01).
def hold_lead_bound(taper_deg: float, v13_lead: float = 0.02, v13_taper_deg: float = 17.0, safety: float = 0.5) -> float:
    return float(safety * v13_lead * math.tan(math.radians(v13_taper_deg)) / math.tan(math.radians(taper_deg)))


LID_HOLD_LEAD = min(0.02, hold_lead_bound(TAPER_DEG["dome"]))


# ---- recorder task-state contract (docs/DATASETS.md, dataset/lerobot-export round 2) --------------------------------
LID_STATES = ("staged", "grasped", "aligned", "seated", "released", "verified_closed", "failed")
STAGE_OF_PHASE = {
    "lid_grasp_plan": "lid_pick", "lid_approach": "lid_pick", "lid_pregrasp_correct": "lid_pick", "lid_insert": "lid_pick",
    "lid_close_gripper": "lid_pick", "lid_lift": "lid_pick", "lid_carry": "lid_align", "lid_align_descend": "lid_align",
    "lid_seat": "lid_seat", "lid_release": "lid_release", "lid_retreat": "lid_release", "lid_verify": "lid_verify",
    "wait_brew": "fill", "press": "press", "grasp_plan": "pick", "approach": "pick", "insert": "pick", "close": "pick", "lift": "pick",
}


def stage_of(phase: Optional[str], chain_stage: Optional[str] = None) -> str:
    if phase in STAGE_OF_PHASE:
        return STAGE_OF_PHASE[phase]
    return chain_stage or (phase or "unknown")


def acting_arm_label(side: Optional[str]) -> str:
    return {"left": "left", "right": "right", "both": "both"}.get(side or "", "none")


def fill_record(fraction: Optional[float], volume_ml: Optional[float], source: str = "sim_payload_variant") -> Optional[Dict]:
    """source: sim_payload_variant (fixed per episode) or sim_payload_brew_ramp (rising during the brew)."""
    if fraction is None:
        return None
    return {"fraction": float(fraction), "volume_ml": float(volume_ml or 0.0), "source": source}


def lid_record(state: Optional[str], pose: Optional[Dict]) -> Optional[Dict]:
    if state is None:
        return None
    if state not in LID_STATES:
        raise ValueError(f"lid state {state!r} not in {LID_STATES}")
    return {"state": state, "pose": pose}


NON_VERIFYING = ("spawn_fit", "visibility", "teleport", "scripted_attachment", "rim_contact", "weld", "fixed_joint")


def serving_manifest(verified: bool, evidence: Dict) -> Dict:
    """manifest.serving: post-release lid verification measured from the simulator poses of two free rigid bodies."""
    return {"lid_verified_after_release": bool(verified),
            "verification": {"method": "post_release_relative_pose_two_free_bodies", **evidence}}
