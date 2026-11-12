"""Collision-aware release / hand-withdrawal planning for the G1 bottom-support tray grasp (evaluation tooling).

dev24 placed the tray within tolerance but no robot could take its hands out from under it: the retreat poses tried were
out of arm IK reach or left palm and finger points under the tray. This module checks a whole withdrawal motion, not
just its end pose:

* hand + forearm collision geometry: surface points sampled from the Revo2 / G1 collision meshes
  (data/hand_collision_points.npz, derived from the unitree_ros meshes, BSD-3-Clause) placed by URDF forward kinematics
  of the measured arm and hand joints;
* the tray (floor + walls) and the destination stand (top slab + pillar + floor) as boxes in the tray frame;
* arm IK at every step (warm-started, position/rotation error and per-step joint jump bounded) for arm motions, or a
  pelvis-height change within the GR00T command range with the arms held still (the torso, and the hands with it,
  moves straight down relative to the tray);
* minimum clearance of every hand/forearm point to the tray and stand at every interpolated step, and a final
  "clear" test (every point below the tray floor or outside its footprint) before any base motion is allowed.

Nothing here commands a robot. A plan is either FEASIBLE with its full joint trajectory and margins, or REFUSED with the
first violated check. Inputs are labelled by provenance (MEASURED body state vs PRIVILEGED sim/layout state), because
the decision is only deployable if every input has a measured source.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from .ik import ArmIK, rot_log
from .model import ARM_JOINTS, WAIST_JOINTS, default_model
from .tray import FLAT_TRAY, TraySpec

DATA = Path(__file__).with_name("data") / "hand_collision_points.npz"
GR00T_HEIGHT_RANGE = (0.50, 0.80)          # wbc.GR00T RANGES["height"]
STAND_SLAB = (0.18, 0.20, 0.04)           # tray_sim destination stand top slab (x, y, z) [m]
STAND_SLAB_X = 0.05                        # slab centre ahead of the destination tray centre [m]
STAND_PILLAR = (0.06, 0.20)                # pillar (x, y) under the slab's far part, centre x +0.11
STAND_PILLAR_X = 0.11

MEASURED = "measured"
PRIVILEGED = "privileged"


@dataclass(frozen=True)
class Box:
    name: str
    center: tuple
    half: tuple


def box_signed_distance(P: np.ndarray, b: Box) -> np.ndarray:
    """Signed distance of points P (N,3) to an axis-aligned box (negative inside)."""
    d = np.abs(P - np.asarray(b.center)) - np.asarray(b.half)
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    inside = np.minimum(d.max(axis=1), 0.0)
    return outside + inside


def tray_boxes(tray: TraySpec = FLAT_TRAY) -> list:
    """Tray in its own frame (origin: floor underside centre, x forward, z up): floor slab and four walls."""
    hx, hy, h = tray.depth_x / 2, tray.length_y / 2, tray.height
    w = tray.wall
    return [Box("tray_floor", (0.0, 0.0, tray.bottom / 2), (hx, hy, tray.bottom / 2)),
            Box("tray_wall_+y", (0.0, hy - w / 2, h / 2), (hx, w / 2, h / 2)),
            Box("tray_wall_-y", (0.0, -hy + w / 2, h / 2), (hx, w / 2, h / 2)),
            Box("tray_wall_+x", (hx - w / 2, 0.0, h / 2), (w / 2, hy, h / 2)),
            Box("tray_wall_-x", (-hx + w / 2, 0.0, h / 2), (w / 2, hy, h / 2))]


def stand_boxes(tray_vs_dest_xy=(0.0, 0.0), stand_top_in_tray_z: float = 0.0, stand_height: float = 0.784,
                slab=STAND_SLAB, slab_x: float = STAND_SLAB_X) -> list:
    """Destination stand in the TRAY frame for a tray resting on it, offset (dx, dy) from the destination centre
    (yaw difference neglected; it is small and listed as a limit). PRIVILEGED layout geometry in the harness."""
    dx, dy = tray_vs_dest_xy
    z0 = stand_top_in_tray_z
    sx, sy, sz = slab
    out = [Box("stand_slab", (slab_x - dx, -dy, z0 - sz / 2), (sx / 2, sy / 2, sz / 2))]
    ph = stand_height - sz
    out.append(Box("stand_pillar", (STAND_PILLAR_X - dx, -dy, z0 - sz - ph / 2), (STAND_PILLAR[0] / 2, STAND_PILLAR[1] / 2, ph / 2)))
    out.append(Box("ground", (0.0, 0.0, z0 - stand_height - 0.05), (5.0, 5.0, 0.05)))
    return out


@lru_cache(maxsize=1)
def hand_points() -> dict:
    with np.load(DATA) as z:
        return {k: np.asarray(z[k], float) for k in z.files}


def links_for(side: str) -> list:
    pts = hand_points()
    return [k for k in pts if k.startswith(side + "_")]


def collision_points(side: str, q_arm, hand_q: dict, T_tray_torso: np.ndarray, waist_q: Optional[dict] = None) -> np.ndarray:
    """Hand + forearm collision points of one arm in the TRAY frame, from URDF FK of the arm and hand joints."""
    m = default_model()
    q = {n: float(v) for n, v in zip(ARM_JOINTS[side], q_arm)}
    q.update({k: float(v) for k, v in (hand_q or {}).items()})
    poses = m.subtree_poses(f"{side}_shoulder_pitch_link", q, m.transform("torso_link", f"{side}_shoulder_pitch_link", q))
    out = []
    pts = hand_points()
    for l in links_for(side):
        if l not in poses:
            continue
        T = T_tray_torso @ poses[l]
        P = pts[l]
        out.append(P @ T[:3, :3].T + T[:3, 3])
    return np.vstack(out)


def min_clearance(P: np.ndarray, boxes: list) -> tuple:
    best, name = np.inf, None
    for b in boxes:
        d = float(box_signed_distance(P, b).min())
        if d < best:
            best, name = d, b.name
    return best, name


def hands_out(P: np.ndarray, tray: TraySpec = FLAT_TRAY, below_m: float = 0.03, margin_m: float = 0.02) -> bool:
    """Base motion is allowed only when every hand point is below the tray floor by below_m or outside its footprint
    by margin_m (the robot then steps straight back; points below the floor sweep under it)."""
    below = P[:, 2] <= -below_m
    outside = (np.abs(P[:, 1]) >= tray.length_y / 2 + margin_m) | (np.abs(P[:, 0]) >= tray.depth_x / 2 + margin_m)
    return bool(np.all(below | outside))


@dataclass
class ReleaseContext:
    """State at the start of the withdrawal (thumbs open, preload unloaded). Each field's provenance is recorded."""
    T_torso_tray: np.ndarray                 # tray pose in torso_link
    q_arm: dict                              # side -> 7 arm joints
    hand_q: dict                             # hand joint name -> angle
    pelvis_height: float                     # current GR00T base height [m]
    tray: TraySpec = FLAT_TRAY
    tray_vs_dest_xy: tuple = (0.0, 0.0)
    stand_height: float = 0.784
    stand_slab: tuple = STAND_SLAB
    provenance: dict = field(default_factory=dict)


@dataclass
class WithdrawalPlan:
    strategy: str
    feasible: bool
    reason: str
    params: dict
    q_path: list = field(default_factory=list)          # [(T_torso_tray, {side: q})] per step
    min_clearance_m: float = float("nan")
    min_clearance_obj: Optional[str] = None
    max_ik_pos_err_m: float = 0.0
    max_ik_rot_err_deg: float = 0.0
    max_joint_step_rad: float = 0.0
    end_hands_out: bool = False
    steps: int = 0

    def summary(self) -> dict:
        return {"strategy": self.strategy, "feasible": self.feasible, "reason": self.reason, "params": self.params,
                "min_clearance_mm": round(1000 * self.min_clearance_m, 1) if math.isfinite(self.min_clearance_m) else None,
                "min_clearance_obj": self.min_clearance_obj, "max_ik_pos_err_mm": round(1000 * self.max_ik_pos_err_m, 1),
                "max_ik_rot_err_deg": round(self.max_ik_rot_err_deg, 2), "max_joint_step_rad": round(self.max_joint_step_rad, 3),
                "end_hands_out": self.end_hands_out, "steps": self.steps}


def _check_ctx(ctx: ReleaseContext) -> Optional[str]:
    if ctx.T_torso_tray is None or not np.all(np.isfinite(np.asarray(ctx.T_torso_tray, float))):
        return "missing or non-finite tray pose"
    for s in ("left", "right"):
        q = ctx.q_arm.get(s) if ctx.q_arm else None
        if q is None or len(q) != 7 or not np.all(np.isfinite(np.asarray(q, float))):
            return f"missing or non-finite {s} arm joints"
    if not (ctx.pelvis_height and math.isfinite(ctx.pelvis_height)):
        return "missing pelvis height"
    return None


def plan_withdrawal(ctx: ReleaseContext, strategy: str, *, dh: float = 0.0, dists: tuple = (), step_m: float = 0.002,
                    squat_dx_per_m: float = 0.0, squat_pitch_deg_per_m: float = 0.0, retreat_m: float = 0.30,
                    clear_min_m: float = 0.003, ik_pos_tol_m: float = 0.002, ik_rot_tol_deg: float = 2.0,
                    max_joint_step_rad: float = 0.05, start_tol_m: float = 0.0) -> WithdrawalPlan:
    """Plan one withdrawal and check it end to end.

    strategy: '+'-joined tokens executed in order, e.g. 'squat', 'squat+back', 'down+outboard'.
      'squat' (first only)   lower the pelvis by -dh (dh < 0) with the arms held still (torso straight down unless
                             squat_dx_per_m / squat_pitch_deg_per_m model a drift);
      'down' | 'back' | 'outboard' | 'finger_axis'   arm IK moves of both wrists, one distance each from dists:
                             along tray -z / -x / outboard y / the wrist's finger axis reversed (tray-plane projection).
    The plan must end with hands_out (base motion then allowed).
    Every interpolated step (step_m of wrist or pelvis travel) must keep every hand/forearm point >= clear_min_m from the
    tray and the stand, except while separating from the initial contact (start no deeper than start_tol_m; each step
    must then increase clearance until clear_min_m is reached),
    and arm steps must solve IK within tolerance with joint jumps <= max_joint_step_rad. REFUSED on the first violation.
    """
    toks = strategy.split("+")
    squat = toks[0] == "squat"
    arm_toks = toks[1:] if squat else toks
    params = {"dh_m": dh, "dists_m": list(dists), "squat_dx_per_m": squat_dx_per_m, "squat_pitch_deg_per_m": squat_pitch_deg_per_m}
    if any(t not in ("down", "back", "outboard", "finger_axis") for t in arm_toks) or len(arm_toks) != len(dists):
        return WithdrawalPlan(strategy, False, "refused: unknown strategy token or missing distance", params)
    bad = _check_ctx(ctx)
    if bad:
        return WithdrawalPlan(strategy, False, f"refused: {bad}", params)
    h_new = ctx.pelvis_height + dh
    if squat and not (GR00T_HEIGHT_RANGE[0] <= h_new <= GR00T_HEIGHT_RANGE[1]):
        return WithdrawalPlan(strategy, False, f"refused: pelvis height {h_new:.3f} m outside GR00T range {GR00T_HEIGHT_RANGE}", params)
    if squat and dh >= 0:
        return WithdrawalPlan(strategy, False, "refused: squat needs dh < 0", params)
    obs = tray_boxes(ctx.tray) + stand_boxes(ctx.tray_vs_dest_xy, 0.0, ctx.stand_height, slab=ctx.stand_slab)
    iks = {s: ArmIK(s) for s in ("left", "right")}
    T0 = np.asarray(ctx.T_torso_tray, float)
    q = {s: np.asarray(ctx.q_arm[s], float).copy() for s in ("left", "right")}
    plan = WithdrawalPlan(strategy, False, "", params)
    worst = (np.inf, None)

    prev = [None]

    def check(T_tt, qs, first=False):
        """Clearance rule: start no deeper than start_tol_m into contact; while closer than clear_min_m every step must
        SEPARATE (clearance grows by >= a quarter of the step), so sliding along a surface in contact (dragging) is
        refused; once clear, stay >= clear_min_m."""
        nonlocal worst
        Ti = np.linalg.inv(T_tt)
        P = np.vstack([collision_points(s, qs[s], ctx.hand_q, Ti) for s in ("left", "right")])
        c, o = min_clearance(P, obs)
        if first:
            ok = c >= -start_tol_m
        elif c >= clear_min_m:
            ok = True
        else:
            ok = prev[0] is not None and prev[0] < clear_min_m and c >= prev[0] + 0.25 * step_m
        prev[0] = c
        if c < worst[0]:
            worst = (c, o)
        plan.q_path.append((T_tt.copy(), {s: qs[s].copy() for s in qs}))
        return ok, c, o, P

    ok, c, o, P = check(T0, q, first=True)
    if not ok:
        plan.reason = f"refused: start state penetrates {o} by {-c * 1000:.1f} mm (> start_tol)"
        plan.min_clearance_m, plan.min_clearance_obj = worst
        return plan
    T = T0.copy()
    # phase 1: squat (arms still; torso moves down => tray moves up in the torso frame)
    if squat:
        n = max(1, int(math.ceil(abs(dh) / step_m)))
        for k in range(1, n + 1):
            z = abs(dh) * k / n
            # torso moves down by z (plus an optional forward drift / pitch per metre of descent, for sensitivity)
            th = math.radians(squat_pitch_deg_per_m * z)
            D = np.eye(4); D[:3, :3] = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
            D[:3, 3] = (squat_dx_per_m * z, 0.0, -z)
            T = np.linalg.inv(D) @ T0
            ok, c, o, P = check(T, q)
            plan.steps += 1
            if not ok:
                plan.reason = f"refused: contact/drag during squat at {1000 * abs(dh) * k / n:.0f} mm ({c * 1000:.1f} mm to {o})"
                plan.min_clearance_m, plan.min_clearance_obj = worst
                return plan
    # phase 2..: arm moves in the tray frame, one per remaining token, each by its distance in dists
    for tok, dist in zip(arm_toks, dists):
        W0 = {s: np.linalg.inv(T) @ iks[s].fk(q[s]) for s in ("left", "right")}     # wrist in tray frame
        dirs = {}
        for s, sy in (("left", 1.0), ("right", -1.0)):
            if tok == "back":
                d = np.array([-1.0, 0.0, 0.0])
            elif tok == "down":
                d = np.array([0.0, 0.0, -1.0])
            elif tok == "outboard":
                d = np.array([0.0, sy, 0.0])
            else:                                   # finger_axis: reverse along the fingers, in the tray plane
                f = W0[s][:3, 0].copy(); f[2] = 0.0
                d = -f / (np.linalg.norm(f) or 1.0)
            dirs[s] = d
        n = max(1, int(math.ceil(dist / step_m)))
        for k in range(1, n + 1):
            qn = {}
            for s in ("left", "right"):
                Wt = W0[s].copy(); Wt[:3, 3] = W0[s][:3, 3] + dirs[s] * dist * k / n
                tgt = T @ Wt
                qs, info = iks[s].solve(tgt, q0=q[s], iters=200)
                Tf = iks[s].fk(qs)
                pe = float(np.linalg.norm(Tf[:3, 3] - tgt[:3, 3]))
                re = float(np.degrees(np.linalg.norm(rot_log(Tf[:3, :3].T @ tgt[:3, :3]))))
                js = float(np.max(np.abs(qs - q[s])))
                plan.max_ik_pos_err_m = max(plan.max_ik_pos_err_m, pe)
                plan.max_ik_rot_err_deg = max(plan.max_ik_rot_err_deg, re)
                plan.max_joint_step_rad = max(plan.max_joint_step_rad, js)
                if pe > ik_pos_tol_m or re > ik_rot_tol_deg:
                    plan.reason = (f"refused: {s} arm cannot follow {tok} at {1000 * dist * k / n:.0f} mm "
                                   f"(IK {pe * 1000:.1f} mm / {re:.1f} deg)")
                    plan.min_clearance_m, plan.min_clearance_obj = worst
                    return plan
                if js > max_joint_step_rad:
                    plan.reason = f"refused: {s} arm joint jump {js:.3f} rad in {tok} at {1000 * dist * k / n:.0f} mm"
                    plan.min_clearance_m, plan.min_clearance_obj = worst
                    return plan
                qn[s] = qs
            q = qn
            ok, c, o, P = check(T, q)
            plan.steps += 1
            if not ok:
                plan.reason = f"refused: contact/drag at {1000 * dist * k / n:.0f} mm of {tok} ({c * 1000:.1f} mm to {o})"
                plan.min_clearance_m, plan.min_clearance_obj = worst
                return plan
    plan.min_clearance_m, plan.min_clearance_obj = worst
    ok, why = release_clear(ctx, q, T, retreat_m=retreat_m, clear_min_m=clear_min_m, step_m=2 * step_m)
    plan.end_hands_out = ok or not why.startswith("hands")
    if not ok:
        plan.reason = f"refused: {why}"
        return plan
    plan.params["retreat_m"] = retreat_m
    plan.feasible = True
    plan.reason = "feasible"
    return plan


def release_clear(ctx: ReleaseContext, q_arm: dict, T_torso_tray: np.ndarray, retreat_m: float = 0.30,
                  clear_min_m: float = 0.003, step_m: float = 0.004) -> tuple:
    """May the robot back away now? (1) hands_out for every hand/forearm point, (2) the straight base retreat of
    retreat_m with the arms still keeps >= clear_min_m from the tray and the stand along the whole sweep.
    Used at the end of a plan and, in the harness, on the MEASURED state before the base moves. Returns (ok, reason)."""
    obs = tray_boxes(ctx.tray) + stand_boxes(ctx.tray_vs_dest_xy, 0.0, ctx.stand_height, slab=ctx.stand_slab)
    T = np.asarray(T_torso_tray, float)
    P = np.vstack([collision_points(s, q_arm[s], ctx.hand_q, np.linalg.inv(T)) for s in ("left", "right")])
    if not hands_out(P, ctx.tray):
        return False, "hands are still under/inside the tray footprint"
    n = max(1, int(math.ceil(retreat_m / step_m)))
    for k in range(1, n + 1):
        Tk = T.copy(); Tk[0, 3] = T[0, 3] + retreat_m * k / n          # tray moves +x in the torso frame
        Pk = np.vstack([collision_points(s, q_arm[s], ctx.hand_q, np.linalg.inv(Tk)) for s in ("left", "right")])
        c, o = min_clearance(Pk, obs)
        if c < clear_min_m:
            return False, f"base retreat sweep at {1000 * retreat_m * k / n:.0f} mm comes {c * 1000:.1f} mm from {o}"
    return True, "clear"


def tray_support_margin(com_tray_xy, tray_vs_dest_xy, slab=STAND_SLAB, slab_x: float = STAND_SLAB_X) -> float:
    """Horizontal margin (m) of the loaded tray's centre of mass inside the stand top slab (negative = outside, the tray
    would tip once the hands leave). com_tray_xy in the tray frame; PRIVILEGED payload CoM in the harness."""
    dx, dy = tray_vs_dest_xy
    cx, cy = slab_x - dx, -dy
    return float(min(slab[0] / 2 - abs(com_tray_xy[0] - cx), slab[1] / 2 - abs(com_tray_xy[1] - cy)))
