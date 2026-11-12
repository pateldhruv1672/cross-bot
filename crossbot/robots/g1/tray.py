"""Carrying a loaded serving tray with the G1 (Cross-Bot issue #5).

Pieces (all NumPy, no simulator imports, so the same code runs in Isaac and on the robot):

* TraySpec / CupSpec: the coffee-lab tray (SimReady D00951 dimensions, envs/coffee_lab/layout.yaml) and full cups as
  rigid proxies with liquid mass, plus the quasi-static spill metric used to judge slosh risk.
* CommandShaper: acceleration- and jerk-limited base velocity commands (smooth start, stop and turn).
* TrayCarry: the tray-stabilising upper body. Both hands follow ONE tray frame (closed chain: the relative hand pose
  captured at grasp time is held fixed, with a bounded inward preload). The tray target is level in the WORLD frame,
  at a fixed height and distance relative to a low-pass filtered pelvis frame, so the gait's roll/pitch/bob/sway are
  cancelled at the tray using the measured pelvis pose (plus a short lead from the measured angular velocity).
  Each arm is solved with a prioritised damped least-squares IK: 1) hand orientation (tray level), 2) hand position,
  3) posture in the remaining null space. Payload gravity compensation adds the tray + cups weight at the tray centre
  of mass to the arm feed-forward torques.
  mode='torso' is the baseline (tray held at its grasp-time pose in the torso frame, i.e. a fixed arm pose).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .ik import ArmIK, quat_xyzw_to_matrix, rot_log
from .model import ARM_JOINTS, BODY_INDEX, WAIST_JOINTS, G1Model, axis_angle, default_model

G = 9.81


@dataclass(frozen=True)
class TraySpec:
    """Wooden serving tray, outer dims of SimReady D00951 (coffee-lab asset): long side across the robot (y)."""
    length_y: float = 0.448
    depth_x: float = 0.329
    height: float = 0.064
    wall: float = 0.012
    bottom: float = 0.010
    mass: float = 0.9
    mu_top: float = 0.45        # glazed ceramic on varnished wood (static, typical handbook range 0.4-0.5)


# Flat serving tray the Revo2 can hold from below with the thumbs over the rim (user 2026-11-12: "flat tray holdable
# by Revo2 hands"; reference uploads/files/mjne0jef7). Same footprint as D00951 so the grasp/arm workspace is unchanged;
# low 35 mm rim and 14 mm lip: URDF FK gives a thumb-lock window with ~5 mm margin to both wall faces (the 64 mm
# D00951 rim leaves the thumb on its outer edge in physics). Procedural box geometry; mass of a light laminate tray.
FLAT_TRAY = TraySpec(height=0.035, wall=0.014, bottom=0.008, mass=0.6)


@dataclass(frozen=True)
class CupSpec:
    """Full cup as a rigid proxy: ceramic body + liquid, centre of mass of the filled cup, rim freeboard."""
    name: str
    radius: float               # outer radius at the rim [m]
    height: float
    mass_cup: float             # empty cup [kg]
    liquid_ml: float
    freeboard: float            # rim height above the liquid surface [m]
    com_height: float           # filled-cup centre of mass above its base [m]

    @property
    def mass(self) -> float:
        return self.mass_cup + self.liquid_ml * 1e-3

    @property
    def spill_angle(self) -> float:
        """Quasi-static spill threshold: the liquid surface (normal to g - a) reaches the rim when
        tan(theta) * inner radius >= freeboard."""
        return math.atan2(self.freeboard, max(self.radius - 0.004, 1e-3))


# Filled cups (masses: typical 80 ml espresso cup ~ 120 g, 350 ml mug ~ 330 g; liquid density 1 g/ml).
ESPRESSO = CupSpec("espresso_cup", radius=0.032, height=0.062, mass_cup=0.12, liquid_ml=60, freeboard=0.012, com_height=0.026)
MUG = CupSpec("mug", radius=0.041, height=0.095, mass_cup=0.33, liquid_ml=280, freeboard=0.012, com_height=0.042)


def surface_tilt(R_cup_world: np.ndarray, a_world) -> float:
    """Angle between the cup axis and the apparent-gravity direction (g - a): the quasi-static liquid surface tilt
    relative to the cup [rad]. Spill risk when it exceeds CupSpec.spill_angle. Ignores slosh dynamics (resonance)."""
    ge = np.array([0.0, 0.0, -G]) - np.asarray(a_world, float)
    up_eff = -ge / np.linalg.norm(ge)
    return math.acos(max(-1.0, min(1.0, float(np.asarray(R_cup_world)[:3, 2] @ up_eff))))


class CommandShaper:
    """Per-axis acceleration and jerk limits on (vx, vy, wz); speed caps for carrying."""

    def __init__(self, dt=0.02, a_max=(0.25, 0.2, 0.5), j_max=(0.8, 0.8, 2.0), v_cap=(0.3, 0.15, 0.5)):
        self.dt, self.a_max, self.j_max, self.v_cap = dt, np.array(a_max), np.array(j_max), np.array(v_cap)
        self.v = np.zeros(3)
        self.a = np.zeros(3)

    def reset(self, v=(0.0, 0.0, 0.0)):
        self.v = np.array(v, float); self.a = np.zeros(3)

    def step(self, target) -> np.ndarray:
        t = np.clip(np.asarray(target, float), -self.v_cap, self.v_cap)
        e = t - self.v
        # accel that stops exactly at the target under the jerk limit: |a| <= sqrt(2 j |e|)
        a_des = np.sign(e) * np.minimum(self.a_max, np.sqrt(2.0 * self.j_max * np.abs(e)))
        self.a = self.a + np.clip(a_des - self.a, -self.j_max * self.dt, self.j_max * self.dt)
        dv = self.a * self.dt
        over = np.abs(dv) > np.abs(e)          # do not overshoot within one tick
        dv[over] = e[over]
        self.a[over] = 0.0
        self.v = self.v + dv
        return self.v.copy()


def _yaw(R) -> float:
    return math.atan2(R[1, 0], R[0, 0])


def _rz(a) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _pinv_damped(J, lam):
    return J.T @ np.linalg.inv(J @ J.T + lam * np.eye(J.shape[0]))


@dataclass
class CarryConfig:
    mode: str = "level"               # 'level' (world-level tray, sway cancelled) | 'torso' (baseline: fixed arm pose)
    tray_offset: Optional[tuple] = None   # tray frame in the filtered pelvis heading frame; None = keep grasp-time offset
    lpf_hz: float = 0.8               # pelvis-frame filter for the tray position/heading target
    lead_s: float = 0.03              # orientation lead (measured pelvis angular velocity x lead) for drive lag
    max_correction: float = 0.05      # |filtered - instantaneous| tray position correction limit [m]
    preload: float = 0.004            # inward hand preload per side (bounded squeeze) [m]
    payload_mass: float = 0.0         # tray + cups + liquid [kg]; 0 disables payload feed-forward
    payload_com: tuple = (0.0, 0.0, 0.02)  # payload CoM in the tray frame [m] (see payload_from_items)
    # payload feed-forward model: 'support' = each hand pushes up at its palm support point (lever-rule share of the
    # weight) and the hands share only the residual moment the two supports cannot balance; 'rigid_half' = legacy
    # (dev1-dev22): each arm holds half the weight at the CoM as if rigidly attached, which asks every wrist for a large
    # internal moment that a bottom-support + thumb-lock grasp can only make through its one-sided thumb contact.
    payload_split: str = "support"
    ik_iters: int = 3
    posture_gain: float = 0.05


class TrayCarry:
    def __init__(self, cfg: CarryConfig = None, model: Optional[G1Model] = None):
        self.cfg = cfg or CarryConfig()
        self.model = model or default_model()
        self.ik = {s: ArmIK(s, self.model) for s in ("left", "right")}
        self.T_tray_wrist = None      # side -> 4x4 grasp (wrist_yaw_link in tray frame)
        self.T_torso_tray0 = None     # grasp-time tray pose in torso (baseline target)
        self.q_rest = None
        self.filt = None              # filtered pelvis heading frame: (p, yaw)
        self.last = {}
        self.offset = None

    # ---------- grasp ----------
    def set_grasp(self, T_torso_tray: np.ndarray, q_arms: dict, raise_m: float = 0.0, up=None) -> None:
        """Capture the closed chain: wrist poses relative to the tray at grasp time (from FK of the measured arms).
        raise_m lifts the carried tray (and hands) by that much along `up` (torso frame; default torso z) from the grasp
        pose, e.g. the lift_trim correction to a measured clearance; the hand-tray relation is unchanged."""
        T0 = np.asarray(T_torso_tray, float)
        inv = np.linalg.inv(T0)
        self.T_tray_wrist = {s: inv @ self.ik[s].fk(np.asarray(q_arms[s], float)) for s in ("left", "right")}
        u = np.array([0.0, 0.0, 1.0]) if up is None else np.asarray(up, float) / np.linalg.norm(up)
        self.T_torso_tray0 = T0.copy()
        self.T_torso_tray0[:3, 3] = T0[:3, 3] + u * float(raise_m)
        self.q_rest = {s: np.asarray(q_arms[s], float).copy() for s in ("left", "right")}
        self.filt = None

    @staticmethod
    def nominal_grasp(tray: TraySpec = TraySpec(), yaw_deg: float = 55.0, wrist_out: float = 0.268,
                      wrist_back: float = 0.15, palm_drop: float = 0.021) -> dict:
        """Designed grasp (user 2026-11-12, reference photo uploads/files/mjne0jef7): hold the tray FROM THE BOTTOM at its
        two short ends and LOCK it with the thumbs on top of the rim. Tray frame = floor underside centre, x forward,
        z up; left hand at the +y end, right hand mirrored.

        Revo2 wrist frame (from the meshes): x = finger direction, -y = palm normal (left; +y right), z = thumb
        direction at rest; palm surface 21 mm from the wrist axis; thumb tip 0.111 m along z.
        Palm up (-y_wrist = +z), fingers pointing inward-forward under the floor at yaw_deg from the inward axis, so the
        thumb lies along the outside of the end wall and the forearm leaves backward-outward clear of the tray.
        With the wrist 21 mm below the floor underside and 0.268 m out (dev13 measured the hands settling ~9 mm outboard of
        target, so 0.275 put the thumb 3 mm outside the rim), straight fingers lie 1-3 mm under the floor
        (tips at y 0.135-0.185), the palm centre sits under the floor edge (y 0.214), the thumb rotated up
        (thumb_rot 0.95, flex 0) clears the wall outside (tip y 0.239, z 0.075 vs rim 0.064), then thumb_flex 0.35-0.4
        brings the tip over the rim (y 0.212) and 3 mm into it: the lock. Pure FK on the URDF; not a contact model."""
        R = np.empty((3, 3))
        p = math.radians(yaw_deg)
        f = np.array([math.sin(p), -math.cos(p), 0.0])
        yv = np.array([0.0, 0.0, -1.0])
        R[:, 0], R[:, 1], R[:, 2] = f, yv, np.cross(f, yv)
        S = np.diag([1.0, -1.0, 1.0])
        out = {}
        for s, sy in (("left", 1.0), ("right", -1.0)):
            T = np.eye(4)
            T[:3, :3] = R if s == "left" else S @ R @ S
            T[:3, 3] = (-wrist_back, sy * wrist_out, -palm_drop)
            out[s] = T
        return out

    # Revo2 commands [thumb_flex, thumb_rot, index, middle, ring, pinky]: thumb first swings up outside the wall
    # (THUMB_SWING), then flexes over the rim (GRASP_CLOSURE). Fingers stay nearly straight: curling would push them
    # up into the floor; they support the tray from below.
    THUMB_SWING = (0.0, 0.95, 0.05, 0.05, 0.05, 0.05)
    GRASP_CLOSURE = (0.4, 0.95, 0.05, 0.05, 0.05, 0.05)

    @staticmethod
    def thumb_lock(tray: TraySpec = TraySpec(), side: str = "left", press_m: float = 0.002, clear_m: float = 0.003,
                   model=None, **grasp_kw) -> Optional[dict]:
        """Revo2 thumb commands for the bottom-support grasp on `tray`, chosen by FK on the URDF (no contact model).

        swing = (0, rot, fingers straight): the thumb tip must clear the rim (>= clear_m outside the outer wall face
        and >= 5 mm above the rim top). lock = (flex, rot, ...): the tip lies over the wall band (inner..outer face)
        and press_m into the rim top. Picks the candidate with the largest margin to the wall faces. Returns
        {"swing", "lock", "tip_swing", "tip_lock", "margin_m"} or None when the thumb cannot lock this tray.
        """
        from crossbot.robots.revo2 import Revo2Hand
        from .model import default_model
        m = model or default_model()
        hand = Revo2Hand(side, m)
        T = TrayCarry.nominal_grasp(tray, **grasp_kw)[side]
        sy = 1.0 if side == "left" else -1.0
        yo, yi, H = tray.length_y / 2, tray.length_y / 2 - tray.wall, tray.height
        tipn = f"{side}_thumb_tip_Link" if side == "left" else f"{side}_thumb_tip"
        if tipn not in {j.child for j in m.joints.values()}:
            tipn = f"{side}_thumb_tip_Link"

        def tip(cmd):
            return (T @ m.transform(f"{side}_wrist_yaw_link", tipn, hand.to_joint_targets(cmd)))[:3, 3]
        best = None
        for r in np.arange(0.40, 1.0001, 0.025):
            sw = tip((0.0, r, 0.05, 0.05, 0.05, 0.05))
            if not (sy * sw[1] > yo + clear_m and sw[2] > H + 0.005):
                continue
            for f in np.arange(0.0, 1.0001, 0.0125):
                p = tip((f, r, 0.05, 0.05, 0.05, 0.05))
                y = sy * p[1]
                if yi <= y <= yo and abs(p[2] - (H - press_m)) <= 0.0015:
                    margin = min(y - yi, yo - y)
                    if best is None or margin > best["margin_m"]:
                        best = {"swing": (0.0, round(float(r), 4), 0.05, 0.05, 0.05, 0.05),
                                "lock": (round(float(f), 4), round(float(r), 4), 0.05, 0.05, 0.05, 0.05),
                                "tip_swing": sw, "tip_lock": p, "margin_m": float(margin)}
        return best


    # ---------- targets ----------
    def tray_target(self, p_pelvis, R_pelvis, omega_b, waist_q: dict, dt: float = 0.02) -> np.ndarray:
        """Tray pose in torso_link for this tick, from the measured pelvis pose (IMU/base estimate) and waist joints."""
        T_pt = self.model.transform("pelvis", "torso_link", waist_q)
        p = np.asarray(p_pelvis, float)
        R_pelvis = np.asarray(R_pelvis, float)
        T_w_torso = np.eye(4)
        T_w_torso[:3, :3] = R_pelvis @ T_pt[:3, :3]
        T_w_torso[:3, 3] = p + R_pelvis @ T_pt[:3, 3]
        if self.cfg.mode == "torso":
            return self.T_torso_tray0.copy()
        yaw = _yaw(R_pelvis)
        if self.filt is None:                              # first tick after the grasp: start from the grasp pose
            T_w_tray0 = T_w_torso @ self.T_torso_tray0
            off = _rz(-yaw) @ (T_w_tray0[:3, 3] - p)
            self.offset = off if self.cfg.tray_offset is None else np.asarray(self.cfg.tray_offset, float)
            self.filt = (p.copy(), yaw)
        a = 1.0 - math.exp(-2 * math.pi * self.cfg.lpf_hz * dt)
        fp, fy = self.filt
        fp = fp + a * (p - fp)
        fy = fy + a * math.atan2(math.sin(yaw - fy), math.cos(yaw - fy))
        d = fp - p                                          # bound the lag (arm workspace)
        n = float(np.linalg.norm(d))
        if n > self.cfg.max_correction:
            fp = p + d * (self.cfg.max_correction / n)
        self.filt = (fp, fy)
        T_w_tray = np.eye(4)
        T_w_tray[:3, :3] = _rz(fy)                         # level in the world, heading of the filtered pelvis
        T_w_tray[:3, 3] = fp + _rz(fy) @ self.offset
        # lead: rotate the measured torso by the pelvis angular velocity over lead_s (compensates PD tracking lag)
        w = np.asarray(omega_b, float)
        if self.cfg.lead_s > 0 and np.linalg.norm(w) > 1e-9:
            T_w_torso = T_w_torso.copy()
            T_w_torso[:3, :3] = R_pelvis @ axis_angle(w, float(np.linalg.norm(w)) * self.cfg.lead_s) @ T_pt[:3, :3]
        return np.linalg.inv(T_w_torso) @ T_w_tray

    def settle_shift(self, p_pelvis, R_pelvis) -> np.ndarray:
        """World-frame displacement the level-mode tray target still has to make once the base stops: the pelvis
        low-pass filter lags the walking robot (about v / (2 pi lpf_hz)), and when walking ends the target catches up
        by that amount. Add it to the measured tray position to predict where the tray settles (place approach)."""
        if self.cfg.mode != "level" or self.filt is None or self.offset is None:
            return np.zeros(3)
        p = np.asarray(p_pelvis, float); yaw = _yaw(np.asarray(R_pelvis, float))
        fp, fy = self.filt
        return (p + _rz(yaw) @ self.offset) - (fp + _rz(fy) @ self.offset)

    # ---------- IK ----------
    def solve_arm(self, side: str, T_target: np.ndarray, q0) -> tuple:
        """Prioritised DLS: 1) orientation, 2) position, 3) posture (null space of 1+2)."""
        ik = self.ik[side]
        q = np.clip(np.asarray(q0, float), ik.lo, ik.hi)
        for _ in range(self.cfg.ik_iters):
            T, J = ik.fk(q, with_jacobian=True)
            Jp, Jo = J[:3], J[3:]
            eo = rot_log(T_target[:3, :3] @ T[:3, :3].T)
            ep = T_target[:3, 3] - T[:3, 3]
            Jo_p = _pinv_damped(Jo, 1e-4)
            dq1 = Jo_p @ eo
            N1 = np.eye(7) - Jo_p @ Jo
            JpN = Jp @ N1
            JpN_p = _pinv_damped(JpN, 1e-4)
            dq2 = JpN_p @ (ep - Jp @ dq1)
            N2 = N1 - JpN_p @ JpN
            dq3 = N2 @ (self.cfg.posture_gain * (self.q_rest[side] - q))
            dq = dq1 + N1 @ dq2 + dq3
            m = np.abs(dq).max()
            if m > 0.3:
                dq *= 0.3 / m
            q = np.clip(q + dq, ik.lo, ik.hi)
        T = ik.fk(q)
        return q, {"pos_err": float(np.linalg.norm(T_target[:3, 3] - T[:3, 3])),
                   "rot_err": float(np.linalg.norm(rot_log(T_target[:3, :3] @ T[:3, :3].T)))}

    def arm_targets(self, T_torso_tray: np.ndarray, q_prev: dict) -> tuple:
        out, info = {}, {}
        for s, sy in (("left", 1.0), ("right", -1.0)):
            T = T_torso_tray @ self.T_tray_wrist[s]
            if self.cfg.preload:
                T = T.copy()
                T[:3, 3] -= T_torso_tray[:3, :3] @ np.array([0.0, sy * self.cfg.preload, 0.0])   # inward along tray y
            out[s], info[s] = self.solve_arm(s, T, q_prev[s])
        return out, info

    def payload_torques(self, q_arms: dict, T_torso_tray: np.ndarray, g_torso) -> dict:
        """Arm feed-forward torques for the payload weight (cfg.payload_split selects the load model)."""
        if self.cfg.payload_mass <= 0:
            return {s: np.zeros(7) for s in ("left", "right")}
        c = T_torso_tray[:3, :3] @ np.asarray(self.cfg.payload_com, float) + T_torso_tray[:3, 3]
        W = self.cfg.payload_mass * np.asarray(g_torso, float)            # payload weight (external force on the hands)
        fk = {s: self.ik[s].fk(np.asarray(q_arms[s], float), with_jacobian=True) for s in ("left", "right")}
        if self.cfg.payload_split == "rigid_half":
            wr = {s: (c, 0.5 * W, np.zeros(3)) for s in ("left", "right")}
        elif self.cfg.payload_split == "support":
            wr = support_wrenches({s: fk[s][0] for s in fk}, c, W)
        else:
            raise ValueError(f"payload_split {self.cfg.payload_split!r}")
        out = {}
        for s in ("left", "right"):
            T, J = fk[s]
            p, F, Mo = wr[s]
            r = p - T[:3, 3]                                   # point Jacobian at p: v_p = v_tool + w x (p - p_tool)
            Jp = J[:3] + np.cross(J[3:].T, r).T
            out[s] = -(Jp.T @ F) - J[3:].T @ Mo
        return out


# ---------------- payload model helpers (pure NumPy; used by TrayCarry and the place step) ----------------
# Palm support point in each wrist_yaw_link frame: x = finger direction, palm surface 21 mm from the wrist axis along the
# palm normal (-y left, +y right); 60 mm along the fingers is the middle of the palm/finger contact under the tray floor.
SUPPORT_LOCAL = {"left": np.array([0.06, -0.021, 0.0]), "right": np.array([0.06, 0.021, 0.0])}


def support_wrenches(T_wrists: dict, com, weight) -> dict:
    """Split a payload weight (force vector `weight` acting at point `com`, all in one frame) over two palm supports.

    Each hand pushes at its support point (SUPPORT_LOCAL in its wrist frame) with a share of the weight given by the lever
    rule along the support line (clamped to [0, 1]). Two point forces cannot balance the moment of the weight about the
    support line itself (CoM ahead of or behind the hands); that residual is split equally as a pure moment on the two
    wrists (thumb-lock couple). Returns side -> (point, force, moment). Net force = weight; net moment = com x weight."""
    W = np.asarray(weight, float); c = np.asarray(com, float)
    p = {s: (np.asarray(T_wrists[s], float) @ np.r_[SUPPORT_LOCAL[s], 1.0])[:3] for s in ("left", "right")}
    d = p["left"] - p["right"]
    g = W / (np.linalg.norm(W) or 1.0)
    dh = d - (d @ g) * g                                   # support line, horizontal part
    lam = float(np.clip(((c - p["right"]) @ dh) / max(dh @ dh, 1e-9), 0.0, 1.0))
    F = {"left": lam * W, "right": (1.0 - lam) * W}
    M_net = np.cross(c, W)
    M_forces = np.cross(p["left"], F["left"]) + np.cross(p["right"], F["right"])
    Mres = M_net - M_forces
    return {s: (p[s], F[s], 0.5 * Mres) for s in ("left", "right")}


def payload_from_items(items) -> tuple:
    """(total mass, CoM) from [(mass_kg, (x, y, z)), ...] in one frame (e.g. tray floor-underside frame)."""
    m = np.array([float(a) for a, _ in items]); P = np.array([np.asarray(b, float) for _, b in items])
    if m.sum() <= 0:
        raise ValueError("payload has no mass")
    return float(m.sum()), tuple(float(v) for v in (m[:, None] * P).sum(0) / m.sum())


def place_pose(T_held, T_dest, drop_m: float, up, max_shift_m: float = 0.025) -> tuple:
    """Lowering target for a held tray: move it toward the destination in the horizontal plane by at most max_shift_m
    (arm workspace), then down by drop_m along `up`. All 4x4 / vectors in one frame (e.g. torso_link).
    Returns (T_place, applied_shift_xyz, remaining_offset_xyz)."""
    T_held = np.asarray(T_held, float); T_dest = np.asarray(T_dest, float); u = np.asarray(up, float)
    u = u / np.linalg.norm(u)
    d = T_dest[:3, 3] - T_held[:3, 3]
    dh = d - (d @ u) * u
    n = float(np.linalg.norm(dh))
    shift = dh if n <= max_shift_m else dh * (max_shift_m / n)
    T = T_held.copy(); T[:3, 3] = T_held[:3, 3] + shift - u * float(drop_m)
    return T, shift, dh - shift


def lift_trim(measured_clearance_m: float, target_clearance_m: float, max_raise_m: float = 0.03) -> float:
    """Extra raise (m, >= 0, <= max_raise_m) that brings a held tray from its measured clearance above the pick surface to
    the target. The bottom-support hands track their targets closely with the 'support' payload model (dev23: wrist
    within 1.5 mm), but the tray settles below the lift target on the finger compliance, so the clearance is measured
    after the lift (head camera tray z in deployment; privileged sim state in the harness) and trimmed once. Never lowers."""
    if not (math.isfinite(measured_clearance_m) and math.isfinite(target_clearance_m)):
        raise ValueError("non-finite clearance")
    return float(min(max(target_clearance_m - measured_clearance_m, 0.0), max_raise_m))


HAND_POINTS_LOCAL = {s: np.array([[0.0, 0.0, 0.0], [0.06, sy * 0.021, 0.0], [0.13, sy * 0.021, 0.0], [0.20, sy * 0.021, 0.0]])
                     for s, sy in (("left", -1.0), ("right", 1.0))}   # wrist, palm, mid-finger, fingertip (wrist frame)


def hands_clear(T_tray_wrist: dict, hand_force_N: dict, tray: "TraySpec", z_below_m: float = 0.03,
                y_out_m: float = 0.02, max_force_N: float = 0.5) -> tuple:
    """Release check before the robot steps away from a placed tray. A hand is clear when its measured contact force on
    the tray is at most max_force_N AND every hand point (wrist, palm, finger, fingertip; HAND_POINTS_LOCAL) is either
    z_below_m below the tray floor underside or y_out_m outboard of the tray end. Missing or non-finite data is NOT
    clear. T_tray_wrist: side -> 4x4 wrist pose in the tray frame. Returns (ok, {side: reason})."""
    why = {}
    for s in ("left", "right"):
        T = T_tray_wrist.get(s); f = hand_force_N.get(s)
        if T is None or f is None or not np.all(np.isfinite(np.asarray(T, float))) or not np.all(np.isfinite(np.asarray(f, float))):
            why[s] = "no measurement"; continue
        T = np.asarray(T, float)
        P = HAND_POINTS_LOCAL[s] @ T[:3, :3].T + T[:3, 3]
        fn = float(np.linalg.norm(np.asarray(f, float)))
        below = P[:, 2] <= -float(z_below_m); out = np.abs(P[:, 1]) >= tray.length_y / 2 + float(y_out_m)
        if fn > max_force_N:
            why[s] = f"contact {fn:.2f} N > {max_force_N} N"
        elif not np.all(below | out):
            k = int(np.argmin(np.where(below | out, np.inf, P[:, 2])))
            why[s] = f"hand point {k} at y {P[k, 1] * 1000:.0f} mm, z {P[k, 2] * 1000:.0f} mm is under/inside the tray"
    return (not why), why


# tray-frame hand offsets tried in order after release (y outboard per side, z down): the planned pre-grasp pose first,
# then straight down, then outboard-first variants for when the arm cannot reach low enough
RETREAT_CANDIDATES = ((0.02, -0.035), (0.0, -0.045), (0.0, -0.035), (0.04, -0.02), (0.07, -0.01), (0.10, 0.0))


SQUAT_LIMITS = {"drift_m": 0.010, "pitch_deg": 3.0, "tray_move_m": 0.002, "force_N": 0.5, "separate_after_m": 0.010}


def squat_guard(depth_m: float, drift_m: float, dpitch_deg: float, tray_move_m: float, hand_force_N) -> Optional[str]:
    """Abort reason for the squat release (None = continue). Any missing or non-finite measurement aborts, a hand still
    touching the tray once the pelvis has descended separate_after_m aborts, and so do pelvis drift, torso pitch change
    and tray motion beyond SQUAT_LIMITS. The caller then HOLDS the current height (never rises with hands under the tray)."""
    vals = (depth_m, drift_m, dpitch_deg, tray_move_m)
    if any(v is None or not math.isfinite(float(v)) for v in vals):
        return "missing body/tray measurement"
    if not hand_force_N or any(hand_force_N.get(s) is None for s in ("left", "right")):
        return "missing contact measurement"
    f = [np.asarray(hand_force_N[s], float) for s in ("left", "right")]
    if not all(np.all(np.isfinite(x)) for x in f):
        return "missing contact measurement"
    L = SQUAT_LIMITS
    if drift_m > L["drift_m"]:
        return f"pelvis drift {drift_m * 1000:.1f} mm > {L['drift_m'] * 1000:.0f} mm"
    if dpitch_deg > L["pitch_deg"]:
        return f"torso pitch change {dpitch_deg:.1f} deg > {L['pitch_deg']} deg"
    if tray_move_m > L["tray_move_m"]:
        return f"tray moved {tray_move_m * 1000:.1f} mm > {L['tray_move_m'] * 1000:.0f} mm"
    fmax = max(float(np.linalg.norm(x)) for x in f)
    if depth_m >= L["separate_after_m"] and fmax > L["force_N"]:
        return f"hand contact {fmax:.2f} N after {depth_m * 1000:.0f} mm descent"
    return None
