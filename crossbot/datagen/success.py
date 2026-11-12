"""Success checkers that read simulator ground truth (never shown to the policy). Pure functions of recorded state."""
from __future__ import annotations
import math
from typing import Dict, List, Optional
import numpy as np


def tilt_deg(quat_wxyz) -> float:
    """Angle between the object's +z axis and world +z."""
    w, x, y, z = quat_wxyz
    zz = 1 - 2 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, zz))))


def placed(obj_track: List[dict], goal_xy, goal_z_base: float, pos_tol: float, upright_tol_deg: float, stable_s: float,
           gripper_contact: List[bool], hz: float) -> Dict:
    """Object at the goal (xy within pos_tol, base height within 2 cm), upright, not moving and not held for stable_s."""
    n = max(1, int(round(stable_s * hz)))
    if len(obj_track) < n:
        return {"ok": False, "reason": "episode too short"}
    tail = obj_track[-n:]
    p = np.array([o["pos"] for o in tail]); q = tail[-1]["quat"]
    dxy = float(np.linalg.norm(p[-1, :2] - np.asarray(goal_xy, float)))
    dz = float(p[-1, 2] - goal_z_base)
    motion = float(np.linalg.norm(p.max(0) - p.min(0)))
    held = any(gripper_contact[-n:]) if gripper_contact else False
    tilt = tilt_deg(q)
    ok = dxy <= pos_tol and abs(dz) <= 0.02 and tilt <= upright_tol_deg and motion <= 0.004 and not held
    reason = None if ok else ", ".join(r for r, bad in [(f"xy error {dxy*1000:.0f} mm", dxy > pos_tol), (f"height error {dz*1000:.0f} mm", abs(dz) > 0.02),
                                                       (f"tilt {tilt:.0f} deg", tilt > upright_tol_deg), (f"still moving {motion*1000:.1f} mm", motion > 0.004),
                                                       ("still held", held)] if bad)
    return {"ok": bool(ok), "xy_err_m": dxy, "z_err_m": dz, "tilt_deg": tilt, "tail_motion_m": motion, "held": held, "reason": reason}


def button_task(panel_presses: List[dict], max_travel: Dict[str, float], target: str, expect: Dict, final_state: Dict,
                travel_now: Dict[str, float], press_mm: float, wrong_mm: float) -> Dict:
    pressed = [e for e in panel_presses if e["event"] == "press"]
    target_pressed = any(e["button"] == target for e in pressed)
    released = travel_now.get(target, 0.0) * 1000 < 1.0
    wrong = {b: round(v * 1000, 2) for b, v in max_travel.items() if b != target and v * 1000 >= wrong_mm}
    state_ok = all(final_state.get(k) == v for k, v in expect.items())
    ok = target_pressed and released and not wrong and state_ok
    reason = None if ok else ", ".join(r for r, bad in [("target not pressed", not target_pressed), ("target not released", not released),
                                                       (f"other buttons moved {wrong}", bool(wrong)), (f"machine state {final_state} != {expect}", not state_ok)] if bad)
    return {"ok": bool(ok), "target_max_travel_mm": round(max_travel.get(target, 0.0) * 1000, 2), "wrong_buttons": wrong,
            "final_state": final_state, "reason": reason}
