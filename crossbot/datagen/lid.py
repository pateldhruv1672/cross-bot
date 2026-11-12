"""Lid handling for the D00864 serving task: grasp choice, proprioceptive pre-grasp correction, task-state records.

Pure functions (no Isaac, no cuRobo) so the decisions are unit-tested.

Grasp choice (by analysis, 2026-11-12, after lid_v1-v7 all failed to lift the lid):
  dome    the raised dome, 69-71 mm wide, 8-18 mm above the flange bottom. Pads close to ~70 mm (g ~0.45), so the fingertips
          travel far along the parallel-linkage arc and drop toward the 7.2 mm flange top; v3/v4 stalled at g 0.14-0.23,
          i.e. ~80-83 mm by linear interpolation between open (89 mm, g 0) and the measured 71 mm sleeve grasp (g 0.455):
          they were on the 81.2 mm flange, not the dome. The dome tapers inward going up (wedge), and the usable band
          between the flange top and the dome top is ~3.5 mm once the tip arc is included.
  flange  outside the flange (81.2 mm at the bottom lip, 78.6 mm at the top): pads close only ~8 mm (g ~0.2), so the tip
          arc is small; the flange is wider at the bottom, so squeezing pushes the lid down and the lip catches the pads on
          lift; contact band = the flange height (7.2 mm) from just above the table. Needs <= ~3.9 mm lateral error
          (89 mm opening) and tips 0.5-5 mm above the table: met only with the pre-grasp correction below.
  => flange (larger worst-case margins, no wedge). See choose_lid_grasp() for the numbers.
"""
from __future__ import annotations
from typing import Dict, List, Optional
import numpy as np

GRIPPER_OPEN_GAP_M = 0.089          # finger collision inner faces at drive 0 (xarm7.usd: y +-0.0445 in xarm_gripper_base_link)
TCP_BEYOND_TIP_M = 0.010            # finger collision ends at z 0.162 in the gripper base frame; TCP (link_tcp) at 0.172:
                                    # in a top-down grasp the fingertips are 10 mm ABOVE the TCP (open gripper; arc while closing not modelled)
G_AT_71MM = 0.455                   # measured: D00864 sleeve grasp (71.0 mm), lift_hold_full hold mean

LID = {"flange_outer_bottom_d": 0.0812, "flange_outer_top_d": 0.0786, "flange_top_z": 0.0071,
       "dome_d_bottom": 0.0712, "dome_d_top": 0.0672, "dome_top_z": 0.0181, "dome_bottom_z": 0.0077}


def g_at_width(width_m: float) -> float:
    """Linear estimate of the normalized gripper command at contact (open 89 mm = 0, 71 mm = 0.455). Used only to compare
    how far the fingers travel (and so how far the tips move along their arc) between the two grasps."""
    return float((GRIPPER_OPEN_GAP_M - width_m) / (GRIPPER_OPEN_GAP_M - 0.071) * G_AT_71MM)


def choose_lid_grasp(lid: Dict = LID, tip_arc_mm_per_g: float = 8.0) -> Dict:
    """Compare the two candidate lid grasps by worst-case margins. tip_arc_mm_per_g: assumed downward fingertip travel per
    unit g while closing (not measured; any value >= ~4 picks the same option)."""
    opts = {}
    # dome: tips must stay above the flange top and still overlap >= 3 mm of the dome
    g_d = g_at_width(lid["dome_d_bottom"]); arc_d = tip_arc_mm_per_g * g_d / 1000
    lo = lid["flange_top_z"] + 0.0005 + arc_d                 # tip height before closing (arc lowers it while closing)
    hi = lid["dome_top_z"] - 0.003
    opts["dome"] = {"width_m": lid["dome_d_bottom"], "g": round(g_d, 3), "tip_band_m": [lo, hi], "vertical_margin_m": max(0.0, hi - lo) / 2,
                    "lateral_margin_m": (GRIPPER_OPEN_GAP_M - lid["dome_d_bottom"]) / 2 - 0.004,   # outer finger must miss the flange edge below
                    "wedge": True}
    g_f = g_at_width(lid["flange_outer_bottom_d"]); arc_f = tip_arc_mm_per_g * g_f / 1000
    lo = 0.0005 + arc_f                                         # tips must not reach the table after the arc
    hi = lid["flange_top_z"] - 0.002                            # >= 2 mm of flange between the pads
    opts["flange"] = {"width_m": lid["flange_outer_bottom_d"], "g": round(g_f, 3), "tip_band_m": [lo, hi], "vertical_margin_m": max(0.0, hi - lo) / 2,
                      "lateral_margin_m": (GRIPPER_OPEN_GAP_M - lid["flange_outer_bottom_d"]) / 2, "wedge": False}
    for o in opts.values():
        o["worst_margin_m"] = min(o["vertical_margin_m"], o["lateral_margin_m"]) - (0.001 if o["wedge"] else 0.0)
    best = max(opts, key=lambda k: opts[k]["worst_margin_m"])
    return {"choice": best, "options": opts}


def flange_grasp_tcp_z(lid_base_z: float, tip_above_base: Optional[float] = None) -> float:
    """TCP height for the outside-flange grasp: fingertips `tip_above_base` above the lid base (centre of the tip band)."""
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
    """Go/no-go before closing on the lid, from the measured TCP only."""
    m = np.asarray(measured_tcp, float); t = np.asarray(target_tcp, float)
    lat = float(np.linalg.norm(m[:2] - t[:2])); tip = float(m[2] + TCP_BEYOND_TIP_M - lid_base_z)
    ok = lat <= lateral_tol and tip_band[0] <= tip <= tip_band[1]
    return {"ok": bool(ok), "lateral_err_m": lat, "tip_above_lid_base_m": tip, "tip_band_m": list(tip_band), "lateral_tol_m": lateral_tol}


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


def fill_record(fraction: Optional[float], volume_ml: Optional[float]) -> Optional[Dict]:
    if fraction is None:
        return None
    return {"fraction": float(fraction), "volume_ml": float(volume_ml or 0.0), "source": "sim_payload_variant"}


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
