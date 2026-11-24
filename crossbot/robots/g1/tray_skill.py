"""G1 tray skill primitives for agents (code-as-policy fallback, LangGraph skills): perceive -> plan -> command -> verify.

Thin adapter over the existing controller (G1WholeBodyController, TrayCarry, CommandShaper). It NEVER actuates: every
method returns controller commands or checks; the caller dispatches them through its own actuation path (e.g.
crossbot.agent.actuation.ActuatorGate) and supplies fresh sensor data. Simulation-verified only (see
docs/ROBOT_G1_TRAY.md for what is and is not verified); no real-robot motion without per-run user approval.

Perceived inputs only: the tray pose comes from the G1 head D435i (SAM 3 'tray' mask + colour-aligned depth) through
the camera's static mount extrinsic (torso_link <- colour optical, from FK/calibration). No layout.yaml or USD poses.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from crossbot.perception.types import CameraIntrinsics

from . import tray as TR
from . import tray_perception as TP
from .model import ARM_JOINTS
from .wbc import BaseCommand, G1WholeBodyController, UpperBodyCommand


class TraySkillError(RuntimeError):
    """Precondition or feasibility failure (stale/absent perception, unreachable grasp). Never retried blindly."""


@dataclass
class HeadFrame:
    """One G1 head D435i frame. depth_m is colour-aligned metric depth (0/NaN invalid)."""
    rgb: np.ndarray
    depth_m: np.ndarray
    K: CameraIntrinsics
    T_torso_optical: np.ndarray          # 4x4, colour optical frame in torso_link (mount extrinsic via FK)
    R_world_torso: np.ndarray            # 3x3 torso orientation in a gravity-aligned frame (IMU + FK)
    stamp_s: float

    @classmethod
    def from_hal(cls, frame: dict, K_color, T_torso_optical, R_world_torso, stamp_s: float) -> "HeadFrame":
        """From a HAL / episode-contract v1 camera record ({'rgb', 'aligned_mm', ...}: the same dict that
        RealSenseRig.read and the sim D435iRig.read return and EpisodeWriter stores) plus the colour intrinsics and the
        mount extrinsic. aligned_mm (uint16, colour-aligned, 0 = invalid) -> metres."""
        rgb = np.asarray(frame["rgb"])
        al = np.asarray(frame["aligned_mm"])
        K = np.asarray(K_color, float)
        h, w = al.shape[:2]
        intr = CameraIntrinsics(float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), int(w), int(h))
        return cls(rgb[..., :3], al.astype(np.float64) / 1000.0, intr, np.asarray(T_torso_optical, float),
                   np.asarray(R_world_torso, float), float(stamp_s))


@dataclass
class TrayPerception:
    T_torso_tray: np.ndarray             # tray frame (floor-underside centre, x away from robot, y along long side)
    cov6: np.ndarray                     # 6x6 [x y z rx ry rz] covariance in the tray frame (HEURISTIC, see notes)
    stamp_s: float
    score: float                         # SAM 3 detection score
    estimate: TP.TrayEstimate
    cups: List[dict] = field(default_factory=list)
    tilt_deg: Optional[float] = None     # gravity-frame tray tilt
    mask_border: Dict[str, bool] = field(default_factory=dict)   # image borders the tray mask touches (cut view)
    prior_consistency: Optional[dict] = None   # estimate vs the prior it was seeded with (None: no prior)
    cup_scores: List[float] = field(default_factory=list)       # every cup/mug detection score, before thresholds
    notes: str = ("cov6 is a heuristic from plane fit residual, point count and partial-view flags; calibrate against "
                  "perceived-vs-privileged errors before using it as a probability")

    def age(self, now: Optional[float] = None) -> float:
        return float((time.time() if now is None else now) - self.stamp_s)


@dataclass
class GraspPlan:
    T_torso_tray: np.ndarray
    q: Dict[str, Dict[str, np.ndarray]]  # waypoint -> side -> 7 arm joints ('start','pre','grasp','lift')
    ik_err_m: Dict[str, tuple]           # side -> (pre, grasp, lift) position error
    durations: Dict[str, float]
    lift_m: float
    preload_m: float


class G1TraySkill:
    TRAY_CONCEPT = "tray"
    CUP_CONCEPT = "cup"
    CUP_CONCEPTS = ("cup", "mug")        # one detection per object: overlapping cup/mug masks (IoU > 0.5) are merged

    def __init__(self, ctrl: G1WholeBodyController, spec: TR.TraySpec = TR.TraySpec(), payload_kg: float = 0.0,
                 payload_com=(0.0, 0.0, 0.03), max_age_s: float = 1.0, min_score: float = 0.5,
                 max_ik_err_m: float = 0.005, pre_out: float = 0.02, pre_down: float = 0.035, lift_m: float = 0.025,
                 preload_m: float = 0.005, prior_gate_m: float = 0.02, prior_gate_deg: float = 2.0):
        self.ctrl, self.spec = ctrl, spec
        self.prior_gate_m, self.prior_gate_deg = float(prior_gate_m), float(prior_gate_deg)
        self.last_points = None
        self.payload_kg, self.payload_com = float(payload_kg), tuple(payload_com)
        self.max_age_s, self.min_score, self.max_ik_err_m = max_age_s, min_score, max_ik_err_m
        self.pre_out, self.pre_down, self.lift_m, self.preload_m = pre_out, pre_down, lift_m, preload_m
        self.durations = {"pre": 1.5, "in": 1.5, "close": 1.6, "lift": 1.0, "hold": 1.0}

    # ---------------- perception ----------------
    def perceive_tray(self, frame: HeadFrame, segmenter, prior: Optional[np.ndarray] = None,
                      with_cups: bool = True) -> TrayPerception:
        """`prior` (4x4 tray pose in torso_link, e.g. an earlier whole-tray view moved by base odometry) decides which
        visible edge to keep on an axis the camera only partly sees; the result reports how far it lands from the prior."""
        concepts = [self.TRAY_CONCEPT] + (list(self.CUP_CONCEPTS) if with_cups else [])
        dets = segmenter.segment(frame.rgb, concepts)
        trays = sorted([d for d in dets if d.concept == self.TRAY_CONCEPT], key=lambda d: -d.score)
        if not trays or trays[0].score < self.min_score:
            raise TraySkillError(f"no tray detection >= {self.min_score} (got {[round(d.score, 2) for d in trays]})")
        border = TP.mask_border(trays[0].mask)
        P = TP.mask_points(frame.depth_m, frame.K, trays[0].mask, frame.T_torso_optical)
        self.last_points = P
        up = frame.R_world_torso.T @ np.array([0.0, 0.0, 1.0])            # gravity up in torso_link
        est = TP.estimate_tray_pose(P, self.spec, up=up, forward=np.array([1.0, 0.0, 0.0]), prior=prior)
        if est is None:
            raise TraySkillError(f"tray pose not observable ({len(P)} valid points)")
        sp = max(0.003, est.plane_rms_m * 3.0 / math.sqrt(max(est.n_floor, 1) / 100.0))
        sx = 0.02 if est.partial.get("x") else sp
        sy = 0.02 if est.partial.get("y") else sp
        sr = math.radians(1.0); syaw = math.radians(3.0 if any(est.partial.values()) else 1.0)
        cov = np.diag([sx ** 2, sy ** 2, sp ** 2, sr ** 2, sr ** 2, syaw ** 2])
        T_wt = np.eye(4); T_wt[:3, :3] = frame.R_world_torso
        tilt = TP.tilt_deg(T_wt @ est.T)
        pc = None
        if prior is not None:
            d = np.linalg.inv(np.asarray(prior, float)) @ est.T
            dyaw = math.degrees(math.atan2(d[1, 0], d[0, 0]))
            dxy = float(np.linalg.norm(d[:2, 3]))
            pc = {"dpos_tray_m": np.round(d[:3, 3], 4).tolist(), "dyaw_deg": round(dyaw, 2),
                  "ok": bool(dxy <= self.prior_gate_m and abs(dyaw) <= self.prior_gate_deg),
                  "gate": [self.prior_gate_m, self.prior_gate_deg]}
        cups, cup_scores = [], []
        if with_cups:
            cdet = sorted([d for d in dets if d.concept in self.CUP_CONCEPTS], key=lambda d: -d.score)
            cup_scores = [round(float(d.score), 3) for d in cdet]
            kept = []
            for d in cdet:
                if d.score >= self.min_score and all(TP.mask_iou(d.mask, k.mask) <= 0.5 for k in kept):
                    kept.append(d)
            cup_pts = [TP.mask_points(frame.depth_m, frame.K, d.mask, frame.T_torso_optical) for d in kept]
            cups = TP.cups_on_tray(cup_pts, est.T, self.spec)
            for c, d in zip(cups, kept):
                c["concept"], c["score"] = d.concept, round(float(d.score), 3)
                c["mask_border"] = TP.mask_border(d.mask)
        return TrayPerception(est.T, cov, frame.stamp_s, float(trays[0].score), est, cups, tilt, border, pc, cup_scores)

    def check_fresh(self, tray: TrayPerception, now: float):
        if tray.age(now) > self.max_age_s:
            raise TraySkillError(f"tray perception is {tray.age(now):.2f} s old (> {self.max_age_s} s): re-perceive")

    def check_grasp_observable(self, tray: TrayPerception):
        """Refuse a tray pose whose centre was not observed on some axis (footprint cut by the image border or an
        occluder), UNLESS that axis was resolved by a prior (e.g. a whole-tray view carried over by odometry) AND the
        estimate agrees with the prior within the gate. The no-prior near-edge fallback biased x by 48-60 mm in dev20."""
        est = tray.estimate
        part = [a for a, v in ((est.partial if est is not None else {}) or {}).items() if v]
        if not part:
            return
        unresolved = [a for a in part if not (est.resolved_by_prior or {}).get(a)]
        if unresolved:
            raise TraySkillError(f"tray centre unobservable along {unresolved} (truncated footprint, no prior): "
                                 "re-perceive from a whole-tray view")
        pc = tray.prior_consistency
        if not pc or not pc.get("ok"):
            raise TraySkillError(f"truncated tray view disagrees with its prior ({pc}): re-perceive from a whole-tray view")

    # ---------------- planning ----------------
    def plan_grasp(self, tray: TrayPerception, now: float) -> GraspPlan:
        """Bottom-support + thumb-lock grasp waypoints for both arms (multi-seed DLS, chained seeds)."""
        self.check_fresh(tray, now)
        self.check_grasp_observable(tray)
        g = TR.TrayCarry.nominal_grasp(self.spec)
        T_tt = np.asarray(tray.T_torso_tray, float)
        press = np.array([0.0, 0.0, self.preload_m]); pre = np.array([0.0, self.pre_out, -self.pre_down])
        q = {"start": {}, "pre": {}, "grasp": {}, "lift": {}}; errs = {}
        for s, sy in (("left", 1.0), ("right", -1.0)):
            ik = self.ctrl.ik[s]
            q["start"][s] = self.ctrl.upper_goal[self.ctrl.arm_slices[s]].copy()

            def pose(off, lift):
                T = T_tt.copy(); T[:3, 3] += T_tt[:3, :3] @ np.array([0, 0, lift])
                Tw = (T @ g[s]).copy(); Tw[:3, 3] += T[:3, :3] @ (off * np.array([1.0, sy, 1.0]))
                return Tw
            seeds = [q["start"][s], np.array([-0.1, 0.35 * sy, 0.46 * sy, 0.74, -0.95 * sy, 1.0, -1.0 * sy]),
                     np.array([0.2, 0.52 * sy, 0.06 * sy, 0.53, -1.47 * sy, 0.79, -0.94 * sy])]
            best = None
            for q0 in seeds:
                qg, ig = ik.solve(pose(press, 0.0), q0=np.asarray(q0, float), iters=400)
                qp, ip = ik.solve(pose(pre, 0.0), q0=qg, iters=400)
                ql, il = ik.solve(pose(press, self.lift_m), q0=qg, iters=400)
                sc = ig["pos_err"] + ip["pos_err"] + il["pos_err"] + 0.05 * (ig.get("rot_err", 0) + il.get("rot_err", 0))
                if best is None or sc < best[0]:
                    best = (sc, qp, qg, ql, (ip["pos_err"], ig["pos_err"], il["pos_err"]))
            _, q["pre"][s], q["grasp"][s], q["lift"][s], errs[s] = best
            if max(errs[s][1:]) > self.max_ik_err_m:
                raise TraySkillError(f"{s} grasp/lift unreachable: IK error {[round(e * 1000, 1) for e in errs[s]]} mm")
        return GraspPlan(T_tt, q, errs, dict(self.durations), self.lift_m, self.preload_m)

    # ---------------- commands (caller dispatches) ----------------
    def grasp_command(self, plan: GraspPlan, t: float):
        """Command at time t (s) since the grasp sequence started -> (phase, UpperBodyCommand, hand6 or None).
        Phases: pre -> in -> close (thumb swing, then thumb lock) -> lift -> hold -> done. Payload feed-forward ramps
        in over the lift. The robot must be standing (zero base command) throughout."""
        d = plan.durations; q = plan.q
        edges = np.cumsum([d["pre"], d["in"], d["close"], d["lift"], d["hold"]])
        lerp = lambda a, b, x: {s: (1 - x) * q[a][s] + x * q[b][s] for s in ("left", "right")}
        hand = None; pay = 0.0
        if t < edges[0]:
            ph, qs = "pre", lerp("start", "pre", t / d["pre"])
        elif t < edges[1]:
            ph, qs = "in", lerp("pre", "grasp", (t - edges[0]) / d["in"])
        elif t < edges[2]:
            ph, qs = "close", q["grasp"]
            tc = t - edges[1]; h1 = np.array(TR.TrayCarry.THUMB_SWING); h2 = np.array(TR.TrayCarry.GRASP_CLOSURE)
            hand = h1 * min(1.0, tc / (0.5 * d["close"])) if tc < 0.5 * d["close"] else h1 + (h2 - h1) * min(1.0, (tc - 0.5 * d["close"]) / (0.5 * d["close"]))
        elif t < edges[3]:
            x = (t - edges[2]) / d["lift"]; ph, qs, pay = "lift", lerp("grasp", "lift", x), x
        elif t < edges[4]:
            ph, qs, pay = "hold", q["lift"], 1.0
        else:
            ph, qs, pay = "done", q["lift"], 1.0
        joints = {n: float(v) for s in ("left", "right") for n, v in zip(ARM_JOINTS[s], qs[s])}
        payload = None
        if pay > 0 and self.payload_kg > 0:
            tc_ = TR.TrayCarry(TR.CarryConfig(mode="level", payload_mass=self.payload_kg * pay, payload_com=self.payload_com))
            T = plan.T_torso_tray.copy(); T[:3, 3] += T[:3, :3] @ np.array([0, 0, plan.lift_m * min(1.0, pay)])
            payload = (tc_, T)
        return ph, UpperBodyCommand("joint", joints=joints, payload=payload), hand

    def start_carry(self, plan: GraspPlan, v_cap=(0.3, 0.15, 0.5)):
        """Switch the controller into carry mode (tray level in the world, payload feed-forward, shaped base command).
        Afterwards send UpperBodyCommand('carry') with any BaseCommand; the shaper limits accel/jerk/speed."""
        q_arms = {s: self.ctrl.upper_goal[self.ctrl.arm_slices[s]].copy() for s in ("left", "right")}
        T = plan.T_torso_tray.copy(); T[:3, 3] += T[:3, :3] @ np.array([0, 0, plan.lift_m])
        tc = TR.TrayCarry(TR.CarryConfig(mode="level", preload=0.0, payload_mass=self.payload_kg, payload_com=self.payload_com))
        tc.set_grasp(T, q_arms)
        self.ctrl.start_carry(tc, TR.CommandShaper(v_cap=tuple(v_cap)))
        return UpperBodyCommand("carry")

    # ---------------- verification ----------------
    def verify_lifted(self, before: TrayPerception, after: TrayPerception, min_rise_m: float = 0.01,
                      max_tilt_deg: float = 12.0) -> dict:
        """Fresh perception after the lift: tray rose with the hands, is not tilted beyond max_tilt_deg, cups present."""
        rise = float(after.T_torso_tray[2, 3] - before.T_torso_tray[2, 3])
        ok = rise >= min_rise_m and (after.tilt_deg is not None and after.tilt_deg <= max_tilt_deg)
        on = sum(1 for c in after.cups if c.get("on_tray"))
        return {"ok": bool(ok), "rise_m": rise, "tilt_deg": after.tilt_deg, "cups_seen_on_tray": on,
                "cups_seen_before": sum(1 for c in before.cups if c.get("on_tray"))}

    def monitor(self, tray: TrayPerception, expected_cups: int, max_tilt_deg: float = 10.0) -> dict:
        """Carry monitor from one fresh perception: tilt and visible cups. Missing cups may be occlusion, not loss."""
        on = sum(1 for c in tray.cups if c.get("on_tray"))
        return {"tilt_deg": tray.tilt_deg, "tilt_ok": tray.tilt_deg is not None and tray.tilt_deg <= max_tilt_deg,
                "cups_seen_on_tray": on, "cups_expected": expected_cups, "cups_all_seen": on >= expected_cups}


# ---------------- dispatch (fail closed) ----------------
def gate_step(phase: str, cmd, hand6, task_id: Optional[str] = None) -> dict:
    """One tray-skill command as an ActuatorGate step (side-effecting: never in the gate's idempotent set)."""
    return {"action": f"g1_tray_{phase}", "target": "tray",
            "args": {"upper_body": getattr(cmd, "__dict__", cmd), "hand6": [float(x) for x in hand6], "task_id": task_id}}


def dispatch(gate, step: dict, feature: str = "g1_tray_skill") -> dict:
    """Send one step through the robot's ActuatorGate ONLY when the runtime readiness contract accepts its body.

    Fails closed: if crossbot.runtime.readiness is not available on this checkout, or the backend has not declared its
    tested capabilities (single actuator owner, acknowledged safe stop, session fencing, full observation), nothing is
    sent and the body is never touched. This module never bypasses the gate and never talks to hardware itself."""
    refuse = lambda why: {"success": False, "failure_reason": why, "facts": [], "entities": [], "evidence": [],
                          "not_executed": True}
    try:
        from crossbot.runtime.readiness import BackendNotReady, require_backend
    except ImportError:
        return refuse(f"{feature} blocked: runtime readiness contract unavailable on this checkout (fail closed)")
    try:
        require_backend(gate.body, feature)
    except BackendNotReady as e:
        return refuse(str(e))
    return gate.execute(step)
