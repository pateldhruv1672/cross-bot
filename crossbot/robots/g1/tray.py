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


    @staticmethod
    def rim_pinch(tray: TraySpec = TraySpec(), model=None, theta_deg: float = 65.0, x_off: float = -0.02,
                  shape=(0.3, 0.8, 0.5, 0.5, 0.5, 0.5), press_m: float = 0.004, finger_squeeze: float = 0.03) -> dict:
        """End-wall pinch from above (2026-11-27, lowered café station): no part of the hand goes under the tray, so it works
        on a plain table top with the tray flush with (or fully on) the table, and releases on any table.

        Each hand comes over its short end wall with the fingers pointing inward along the long axis (along the table edge),
        tilted theta_deg below horizontal; the curled fingers (shape[2:]) hang inside the wall against its inner face, the
        rotated thumb (shape[1]) hangs outside against the outer face, and the thumb flex (pinch) squeezes the wall between
        them. Placement by FK on the URDF (no contact model): the outer of the index / middle tips sits 4 mm inside the inner
        face, 22 mm above the floor underside, finger span centred at x_off in the tray frame (toward the robot). Every sampled
        point of the hand stays >= 10 mm above the floor underside (the table top) and >= 8 mm above the rim where it crosses
        the wall. Arm IK (offline, tray 0.30 m ahead of torso_link): reachable with >= 0.22 rad joint margin at 65 deg.
        Returns {"grasp": {side: wrist T in the tray frame}, "pre": shape with the thumb open, "pinch": squeeze closure,
        "tips": FK tip positions (left, tray frame), "theta_deg", "x_off"}."""
        from crossbot.robots.revo2 import Revo2Hand
        from .model import default_model
        m = model or default_model()
        hand = Revo2Hand("left", m)
        yo = tray.length_y / 2; yi = yo - tray.wall

        def pts(cmd):
            q = hand.to_joint_targets(cmd)
            return {n: m.transform("left_wrist_yaw_link", f"left_{n}", q)[:3, 3]
                    for n in ("index_tip_Link", "middle_tip_Link", "ring_tip_Link", "pinky_tip_Link", "thumb_tip_Link")}
        th = math.radians(theta_deg); s_, c_ = math.sin(th), math.cos(th)
        R = np.column_stack([np.array([0.0, -c_, -s_]), np.array([0.0, -s_, c_]), np.cross([0.0, -c_, -s_], [0.0, -s_, c_])])
        P = {k: R @ v for k, v in pts(tuple(shape)).items()}
        p = np.array([x_off - float(np.mean([P[k][0] for k in ("index_tip_Link", "middle_tip_Link", "ring_tip_Link", "pinky_tip_Link")])),
                      (yi - 0.004) - max(P["index_tip_Link"][1], P["middle_tip_Link"][1]), 0.022 - P["index_tip_Link"][2]])
        pinch = None
        for f in np.arange(float(shape[0]), 1.0001, 0.0125):
            cmd = (round(float(f), 4), shape[1]) + tuple(min(1.0, v + finger_squeeze) for v in shape[2:])
            if (R @ pts(cmd)["thumb_tip_Link"] + p)[1] <= yo - press_m:
                pinch = cmd
                break
        if pinch is None:
            pinch = (1.0, shape[1]) + tuple(min(1.0, v + finger_squeeze) for v in shape[2:])
        S = np.diag([1.0, -1.0, 1.0])
        out = {}
        for side, sy in (("left", 1.0), ("right", -1.0)):
            T = np.eye(4); T[:3, :3] = R if side == "left" else S @ R @ S
            T[:3, 3] = p * np.array([1.0, sy, 1.0]); out[side] = T
        pre = (0.0, shape[1]) + tuple(shape[2:])
        tips = {"grasp": {k: (v + p).round(4).tolist() for k, v in P.items()},
                "pre_thumb": (R @ pts(pre)["thumb_tip_Link"] + p).round(4).tolist(),
                "pinch_thumb": (R @ pts(pinch)["thumb_tip_Link"] + p).round(4).tolist()}
        return {"grasp": out, "pre": pre, "pinch": tuple(float(v) for v in pinch), "tips": tips, "theta_deg": theta_deg, "x_off": x_off,
                "wrist_in_tray": p.round(4).tolist()}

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

    def arm_targets(self, T_torso_tray: np.ndarray, q_prev: dict, offsets: Optional[dict] = None) -> tuple:
        out, info = {}, {}
        for s, sy in (("left", 1.0), ("right", -1.0)):
            T = T_torso_tray @ self.T_tray_wrist[s]
            if offsets is not None:
                T = T.copy(); T[:3, 3] += T_torso_tray[:3, :3] @ np.asarray(offsets[s], float)   # tray-frame offset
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


SQUAT_LIMITS = {"drift_m": 0.010, "pitch_deg": 3.0, "tray_move_m": 0.002, "force_N": 0.5, "separate_after_m": 0.010,
                "lead_m": 0.010, "stall_s": 1.5, "stall_progress_m": 0.001, "max_age_s": 0.10, "rise_m": 0.003,
                "reach_tol_m": 0.002}


def _finite(*vals) -> bool:
    try:
        return all(v is not None and math.isfinite(float(v)) for v in vals)
    except (TypeError, ValueError):
        return False


def _fmax(hand_force_N) -> Optional[float]:
    if not hand_force_N or any(hand_force_N.get(s) is None for s in ("left", "right")):
        return None
    f = [np.asarray(hand_force_N[s], float) for s in ("left", "right")]
    if not all(x.shape == (3,) and np.all(np.isfinite(x)) for x in f):
        return None
    return max(float(np.linalg.norm(x)) for x in f)


class SquatMonitor:
    """Squat release supervisor driven by MEASURED pelvis height, never by the commanded ramp (dev25 lesson: the GR00T
    pelvis lagged a 0.05 m/s ramp and settled ~10 mm above the held command).

    * command(target_depth, z_meas): the height command may lead the measured descent by at most lead_m, so a lagging
      or biased response cannot run the command away from the body;
    * update(...): returns ('abort', reason, descent) | ('continue', None, descent) | ('reached', None, descent).
      Aborts on: missing / non-finite / stale (older than max_age_s) pelvis or contact measurement; pelvis drift, torso
      pitch change or tray motion beyond SQUAT_LIMITS; the pelvis RISING more than rise_m; hand contact above force_N
      (strict=True: at any time, because the squat starts only after a measured separation; strict=False: once the
      MEASURED descent reaches separate_after_m); no measured progress (stall_progress_m) for stall_s while the command
      leads the body (no actual motion although the command changed).
    The caller holds the current height on abort (never rises with hands beneath the tray)."""

    def __init__(self, z0: float, t0: float, target_depth: float, strict: bool = True, limits: dict = SQUAT_LIMITS):
        if not _finite(z0, t0, target_depth) or target_depth <= 0:
            raise ValueError("SquatMonitor needs a finite measured baseline height, start time and positive depth")
        self.z0, self.t_best, self.target, self.strict, self.L = float(z0), float(t0), float(target_depth), strict, dict(limits)
        self.best = 0.0

    def command(self, z_meas: Optional[float]) -> float:
        """Depth (m, >= 0) to command now: never more than lead_m beyond the measured descent, never beyond target."""
        if not _finite(z_meas):
            return max(0.0, self.best)               # no measurement: do not advance
        return float(min(self.target, max(0.0, self.z0 - float(z_meas)) + self.L["lead_m"]))

    def update(self, t, cmd_depth, z_meas, z_stamp, hand_force_N, f_stamp, drift_m, dpitch_deg, tray_move_m):
        L = self.L
        if not _finite(t, cmd_depth, z_meas, z_stamp, f_stamp, drift_m, dpitch_deg, tray_move_m):
            return "abort", "missing or non-finite body/tray measurement", None
        if t - z_stamp > L["max_age_s"]:
            return "abort", f"stale pelvis height ({t - z_stamp:.2f} s old)", None
        fmax = _fmax(hand_force_N)
        if fmax is None:
            return "abort", "missing contact measurement", None
        if t - f_stamp > L["max_age_s"]:
            return "abort", f"stale contact measurement ({t - f_stamp:.2f} s old)", None
        d = self.z0 - float(z_meas)
        if drift_m > L["drift_m"]:
            return "abort", f"pelvis drift {drift_m * 1000:.1f} mm > {L['drift_m'] * 1000:.0f} mm", d
        if dpitch_deg > L["pitch_deg"]:
            return "abort", f"torso pitch change {dpitch_deg:.1f} deg > {L['pitch_deg']} deg", d
        if tray_move_m > L["tray_move_m"]:
            return "abort", f"tray moved {tray_move_m * 1000:.1f} mm > {L['tray_move_m'] * 1000:.0f} mm", d
        if d < -L["rise_m"]:
            return "abort", f"pelvis rose {-d * 1000:.1f} mm", d
        if fmax > L["force_N"] and (self.strict or d >= L["separate_after_m"]):
            return "abort", (f"hand contact {fmax:.2f} N " + ("during squat (re-contact)" if self.strict
                                                             else f"after {d * 1000:.1f} mm measured descent")), d
        if d > self.best + L["stall_progress_m"]:
            self.best, self.t_best = d, float(t)
        elif cmd_depth > d + L["stall_progress_m"] and t - self.t_best > L["stall_s"]:
            return "abort", (f"no measured descent for {t - self.t_best:.1f} s while commanded {cmd_depth * 1000:.0f} mm "
                             f"(measured {d * 1000:.1f} mm)"), d
        if d >= self.target - L["reach_tol_m"]:
            return "reached", None, d
        return "continue", None, d


def squat_guard(depth_m: float, drift_m: float, dpitch_deg: float, tray_move_m: float, hand_force_N) -> Optional[str]:
    """DEPRECATED (dev25 harness): `depth_m` must be the MEASURED pelvis descent; kept for the recorded dev25 semantics
    in tests only. Use SquatMonitor."""
    if not _finite(depth_m, drift_m, dpitch_deg, tray_move_m):
        return "missing body/tray measurement"
    fmax = _fmax(hand_force_N)
    if fmax is None:
        return "missing contact measurement"
    L = SQUAT_LIMITS
    if drift_m > L["drift_m"]:
        return f"pelvis drift {drift_m * 1000:.1f} mm > {L['drift_m'] * 1000:.0f} mm"
    if dpitch_deg > L["pitch_deg"]:
        return f"torso pitch change {dpitch_deg:.1f} deg > {L['pitch_deg']} deg"
    if tray_move_m > L["tray_move_m"]:
        return f"tray moved {tray_move_m * 1000:.1f} mm > {L['tray_move_m'] * 1000:.0f} mm"
    if depth_m >= L["separate_after_m"] and fmax > L["force_N"]:
        return f"hand contact {fmax:.2f} N after {depth_m * 1000:.0f} mm descent"
    return None


UNLOAD_LIMITS = {"force_N": 0.5, "hold_s": 0.2, "rate_m_s": 0.010, "max_travel_m": 0.015, "margin_m": 0.003,
                 "force_rise_N": 1.0, "tray_move_m": 0.002, "max_age_s": 0.10}


class UnloadServo:
    """Contact-servoed unload (the support transfer from the hands to the stand), the step BEFORE any squat.

    dev25: the unload target was planned from the placement pose, 2-6 mm above where the hands actually were, so the arm
    PD kept pushing the tray up (1.7-2.5 N) and the release never separated. Here the hands are lowered along the tray
    -z at rate_m_s while the MEASURED hand contact is above force_N; support has transferred when both hands stay at or
    below force_N for hold_s, then the hands go margin_m lower and the servo reports 'separated'. Aborts (hold, do not
    squat, do not retreat) on missing / stale measurements, travel beyond max_travel_m (an arm that cannot separate is
    snagged or the tray is resting on the hands), contact RISING by force_rise_N over its start (pushing instead of
    leaving), or tray motion beyond tray_move_m. step() returns (state, lower_by_m, reason)."""

    def __init__(self, t0: float, limits: dict = UNLOAD_LIMITS):
        self.L = dict(limits); self.t_last = float(t0); self.travel = 0.0; self.f0 = None; self.t_low = None
        self.margin_done = 0.0

    def step(self, t, hand_force_N, f_stamp, tray_move_m):
        L = self.L
        if not _finite(t, f_stamp, tray_move_m):
            return "abort", 0.0, "missing or non-finite measurement"
        fmax = _fmax(hand_force_N)
        if fmax is None:
            return "abort", 0.0, "missing contact measurement"
        if t - f_stamp > L["max_age_s"]:
            return "abort", 0.0, f"stale contact measurement ({t - f_stamp:.2f} s old)"
        if tray_move_m > L["tray_move_m"]:
            return "abort", 0.0, f"tray moved {tray_move_m * 1000:.1f} mm"
        if self.f0 is None:
            self.f0 = fmax
        if fmax > self.f0 + L["force_rise_N"]:
            return "abort", 0.0, f"contact rising {fmax:.2f} N (start {self.f0:.2f} N): pushing, not leaving"
        dt = max(0.0, float(t) - self.t_last); self.t_last = float(t)
        if fmax <= L["force_N"]:
            self.t_low = self.t_low if self.t_low is not None else float(t)
            if float(t) - self.t_low >= L["hold_s"]:
                step = min(L["rate_m_s"] * dt, L["margin_m"] - self.margin_done)
                if step <= 1e-9:
                    return "separated", 0.0, None
                self.margin_done += step; self.travel += step
                return "lower", step, None
            return "settle", 0.0, None
        self.t_low = None
        step = L["rate_m_s"] * dt
        if self.travel + step > L["max_travel_m"]:
            return "abort", 0.0, f"no separation after {self.travel * 1000:.1f} mm of unload travel ({fmax:.2f} N)"
        self.travel += step
        return "lower", step, None


# ---- fingertip-first, orientation-locked unload (option 1; offline analysis docs/ROBOT_G1_TRAY.md "Option 1 offline") ----
TILT_PROFILE = {"rate1_deg_per_mm": 0.4, "rate2_deg_per_mm": 1.2, "knee_mm": 6.0}
TILT_IK_LIMITS = {"pos_m": 0.002, "rot_deg": 0.5, "jump_rad": 0.05, "limit_margin_rad": 0.02}


def tilt_angle_deg(d_mm: float, profile: dict = TILT_PROFILE) -> float:
    """Fingertip-down rotation (deg) after d_mm of unload travel: rate1 up to knee_mm, then rate2."""
    d = max(0.0, float(d_mm)); k = profile["knee_mm"]
    return profile["rate1_deg_per_mm"] * min(d, k) + profile["rate2_deg_per_mm"] * max(0.0, d - k)


def tilt_axis(finger_dir_xy) -> np.ndarray:
    """Horizontal axis z x f (tray frame) for the measured finger direction f; a positive rotation about it lowers the
    points that lie along +f from the pivot (the fingertips)."""
    f = np.array([float(finger_dir_xy[0]), float(finger_dir_xy[1]), 0.0])
    n = float(np.linalg.norm(f))
    if not np.isfinite(n) or n < 1e-6:
        raise ValueError("finger direction must be a finite, non-zero horizontal vector")
    a = np.cross([0.0, 0.0, 1.0], f / n)
    return a / np.linalg.norm(a)


def _axis_rot(axis, ang):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def tilt_unload_target(W0_tray: np.ndarray, d_m: float, axis, profile: dict = TILT_PROFILE) -> np.ndarray:
    """Wrist target in the TRAY frame after d_m of unload travel: the start pose W0_tray lowered by d_m along tray -z and
    rotated fingertip-down by tilt_angle_deg(d) about `axis` through the wrist origin. The caller re-expresses it in the
    torso frame every tick with the current tray pose, so torso pitch relative to the tray does not tilt the hand."""
    W = np.array(W0_tray, float).copy()
    R = _axis_rot(axis, np.radians(tilt_angle_deg(1000.0 * d_m, profile)))
    W[:3, :3] = R @ W[:3, :3]; W[:3, 3] = W[:3, 3] - np.array([0.0, 0.0, float(d_m)])
    return W


def tilt_ik_guard(info: dict, q_prev, q_new, lo, hi, limits: dict = TILT_IK_LIMITS) -> Optional[str]:
    """Abort reason for one full-pose IK step of the tilt unload (None = ok): position error, ORIENTATION error,
    per-tick joint jump and joint-limit margin. Missing or non-finite values abort."""
    try:
        pe, re_ = float(info["pos_err"]), float(info["rot_err"])
        qp, qn, lo_, hi_ = (np.asarray(x, float) for x in (q_prev, q_new, lo, hi))
    except (KeyError, TypeError, ValueError):
        return "missing IK result"
    if not (np.isfinite(pe) and np.isfinite(re_) and np.all(np.isfinite(qp)) and np.all(np.isfinite(qn))):
        return "non-finite IK result"
    L = limits
    if pe > L["pos_m"]:
        return f"IK position error {pe * 1000:.2f} mm > {L['pos_m'] * 1000:.0f} mm"
    if np.degrees(re_) > L["rot_deg"]:
        return f"IK orientation error {np.degrees(re_):.2f} deg > {L['rot_deg']} deg"
    jump = float(np.max(np.abs(qn - qp)))
    if jump > L["jump_rad"]:
        return f"joint jump {jump:.3f} rad > {L['jump_rad']} rad"
    margin = float(min(np.min(qn - lo_), np.min(hi_ - qn)))
    if margin < L["limit_margin_rad"]:
        return f"joint-limit margin {margin:.3f} rad < {L['limit_margin_rad']} rad"
    return None


# ---- servo_tilt IK step capping (dev28; singularity-aware, guard limits unchanged) ----
TILT_STEP_CAP_RAD = 0.02


def cap_joint_step(q_prev, q_ik, cap_rad: float = TILT_STEP_CAP_RAD):
    """Scale the IK joint step so no joint moves more than cap_rad this tick (keeps continuity near a singularity,
    where damped least squares can jump branches). Returns (q, capped). The caller must re-check the achieved pose
    error against the unchanged guard, so a capped step that cannot follow the target aborts instead of drifting."""
    qp, qi = np.asarray(q_prev, float), np.asarray(q_ik, float)
    if not (np.all(np.isfinite(qp)) and np.all(np.isfinite(qi))):
        raise ValueError("non-finite joint vector")
    dq = qi - qp; m = float(np.max(np.abs(dq))) if dq.size else 0.0
    if m <= cap_rad:
        return qi.copy(), False
    return qp + dq * (cap_rad / m), True


def pose_error(T_target: np.ndarray, T_actual: np.ndarray) -> dict:
    """{'pos_err' (m), 'rot_err' (rad)} between two 4x4 poses in the same frame."""
    dR = np.asarray(T_target)[:3, :3] @ np.asarray(T_actual)[:3, :3].T
    c = float(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))
    return {"pos_err": float(np.linalg.norm(np.asarray(T_target)[:3, 3] - np.asarray(T_actual)[:3, 3])), "rot_err": float(np.arccos(c))}


# ---- step-back until a MEASURED distance (dev28 R4) ----
RETREAT_LIMITS = {"target_m": 0.30, "timeout_s": 12.0, "force_N": 1.0, "tray_move_m": 0.005}


def retreat_progress(p0_xy, back_dir_xy, p_xy):
    """(along, lateral) displacement in metres of the base from p0 along the unit backward direction measured at the
    start of the step-back, and perpendicular to it."""
    b = np.asarray(back_dir_xy, float); b = b / np.linalg.norm(b)
    d = np.asarray(p_xy, float) - np.asarray(p0_xy, float)
    return float(d @ b), float(abs(b[0] * d[1] - b[1] * d[0]))


def retreat_decision(along_m, elapsed_s, hand_force_N, tray_move_m, limits: dict = RETREAT_LIMITS) -> str:
    """'continue' | 'done' | 'stop: <reason>' for the measured step-back. Contact (any hand above force_N), tray
    motion above tray_move_m, a missing or non-finite measurement, or the timeout stops it (hold, never continue on
    contact); 'done' only once the measured backward distance reaches target_m."""
    if not _finite(along_m, elapsed_s, tray_move_m):
        return "stop: missing or non-finite base/tray measurement"
    fmax = _fmax(hand_force_N)
    if fmax is None:
        return "stop: missing contact measurement"
    L = limits
    if fmax > L["force_N"]:
        return f"stop: hand contact {fmax:.2f} N"
    if tray_move_m > L["tray_move_m"]:
        return f"stop: tray moved {tray_move_m * 1000:.1f} mm"
    if along_m >= L["target_m"]:
        return "done"
    if elapsed_s > L["timeout_s"]:
        return f"stop: timeout {elapsed_s:.1f} s at {along_m * 1000:.0f} mm"
    return "continue"


# ---- dev29: unload margin as a pure torso-frame translation after the measured clear ----
def margin_translation_target(T_clear_torso: np.ndarray, tray_z_in_torso, d_m: float, d_clear_m: float) -> np.ndarray:
    """Wrist target (torso frame) for the unload after the measured contact clear: keep the orientation commanded at
    the clear FIXED in the torso frame (no tilt, no re-expression of torso-tray rotation, which drove a near-singular
    arm in dev27/dev28) and only translate down the CURRENT measured tray -z by the travel since the clear."""
    z = np.asarray(tray_z_in_torso, float); n = float(np.linalg.norm(z))
    if not (np.isfinite(n) and n > 1e-9 and math.isfinite(d_m) and math.isfinite(d_clear_m)):
        raise ValueError("non-finite margin input")
    T = np.array(T_clear_torso, float).copy()
    T[:3, 3] = T[:3, 3] - (z / n) * max(0.0, float(d_m) - float(d_clear_m))
    return T


# ---- dev29: plan the place only once the base has stopped swaying ----
STILL_LIMITS = {"v_max_m_s": 0.015, "hold_s": 0.5, "min_s": 1.5, "timeout_s": 6.0}


class StillnessGate:
    """After the walking stop the G1 pelvis sways (dev28: up to 48 mm, decaying over ~3 s); a place planned in the
    torso frame during the sway lands where the sway carries it (seed 2: +24 mm). Plan only when the measured
    horizontal base speed has stayed <= v_max for hold_s (and at least min_s after the stop). Missing/non-finite data
    resets the hold. After timeout_s it returns 'timeout': the caller must NOT lower (hold)."""

    def __init__(self, t0: float, limits: dict = STILL_LIMITS):
        self.t0, self.L, self.ok_since = float(t0), dict(limits), None

    def step(self, t: float, v_xy) -> str:
        L = self.L
        try:
            a = np.asarray(v_xy, float)
            v = float(np.linalg.norm(a[:2])) if a.ndim == 1 and a.size >= 2 else float("nan")
        except (TypeError, ValueError):
            v = float("nan")
        if not math.isfinite(v) or v > L["v_max_m_s"]:
            self.ok_since = None
        elif self.ok_since is None:
            self.ok_since = float(t)
        if self.ok_since is not None and t - self.ok_since >= L["hold_s"] and t - self.t0 >= L["min_s"]:
            return "ready"
        if t - self.t0 > L["timeout_s"]:
            return "timeout"
        return "wait"


# ---- dev30: exact per-robot foot motion from the per-tick foot trace ----
def foot_motion(samples) -> dict:
    """Max foot lift (z rise, m) and slip (horizontal displacement, m) of each foot relative to the FIRST sample over a
    window. samples: sequence of {'left': [x, y, z], 'right': [x, y, z]} (world). Raises on an empty window or a
    missing / non-finite sample (a gap is not 'no slip')."""
    if not samples:
        raise ValueError("empty foot window")
    out = {}
    for s in ("left", "right"):
        try:
            P = np.array([smp[s] for smp in samples], float)
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"missing {s} foot sample")
        if P.ndim != 2 or P.shape[1] != 3 or not np.all(np.isfinite(P)):
            raise ValueError(f"non-finite or malformed {s} foot sample")
        d = P - P[0]
        out[s] = {"lift_m": float(max(0.0, d[:, 2].max())), "slip_m": float(np.linalg.norm(d[:, :2], axis=1).max())}
    out["lift_m"] = max(out["left"]["lift_m"], out["right"]["lift_m"])
    out["slip_m"] = max(out["left"]["slip_m"], out["right"]["slip_m"])
    return out


# ---- dev31: pre-lift grasp check against the good-grasp envelope from TRAINING seeds ----
def grasp_check(wrist_in_tray: dict, contact_N: dict, envelope: dict) -> tuple:
    """(ok, reasons) for the measured grasp at the end of the close, BEFORE the lift. wrist_in_tray: side -> wrist
    position in the tray frame (m; privileged tray pose in the harness, evaluation-only); contact_N: side -> hand-tray
    contact force vector (N). envelope: {'side': {'lo': [x,y,z] m, 'hi': [x,y,z] m}, 'min_contact_N': f}. Any missing
    or non-finite value refuses. A refused grasp must not be lifted."""
    reasons = []
    for s in ("left", "right"):
        try:
            p = np.asarray(wrist_in_tray[s], float); lo = np.asarray(envelope[s]["lo"], float); hi = np.asarray(envelope[s]["hi"], float)
        except (KeyError, TypeError, ValueError):
            reasons.append(f"{s}: missing wrist/envelope"); continue
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            reasons.append(f"{s}: non-finite wrist"); continue
        for i, ax in enumerate("xyz"):
            if not lo[i] <= p[i] <= hi[i]:
                reasons.append(f"{s} wrist {ax} {p[i] * 1000:.1f} mm outside [{lo[i] * 1000:.1f}, {hi[i] * 1000:.1f}]")
        f = None
        try:
            f = float(np.linalg.norm(np.asarray(contact_N[s], float)))
        except (KeyError, TypeError, ValueError):
            pass
        if f is None or not math.isfinite(f):
            reasons.append(f"{s}: missing contact")
        elif f < envelope.get("min_contact_N", 1.0):
            reasons.append(f"{s} contact {f:.2f} N < {envelope.get('min_contact_N', 1.0)} N")
    return (not reasons), reasons


def staged_insertion_offsets(out_m: float, down_m: float, press_m: float, n: int = 10) -> list:
    """Tray-frame wrist offsets (per-side y sign applied by the caller) for the staged insertion: first move IN at the
    low height (fingertips stay below the floor underside, so they cannot touch it while outboard), then RISE straight
    up to the press. Returns 2n offsets ending at (0, 0, press)."""
    if not (n >= 1 and out_m >= 0 and down_m > 0):
        raise ValueError("bad staged insertion parameters")
    path = [np.array([0.0, out_m * (1 - i / n), -down_m]) for i in range(1, n + 1)]
    path += [np.array([0.0, 0.0, -down_m + (down_m + press_m) * i / n]) for i in range(1, n + 1)]
    return path


# ---- dev32-prep: spawn / settle validity (refuse before any task motion) ----
SPAWN_LIMITS = {"tray_xy_m": 0.002, "tray_dz_m": 0.002, "tray_tilt_deg": 1.0, "cup_xy_m": 0.003, "cup_dz_m": 0.003,
                "cup_tilt_deg": 5.0}


def spawn_validity(T_tray_spawn, T_tray, cups_spawn_in_tray, cups_T_world, limits: dict = None) -> tuple:
    """Scene-settling validity during the initial settle, BEFORE the robot starts any task motion. Compares the tray
    with its AUTHORED spawn pose (not the first simulated tick, which may already be ejected) and every cup with its
    authored position in the tray frame. Returns (ok, reasons). Missing / non-finite data is invalid. A failed check
    is a failure of that seed (never reset, retried or excluded)."""
    L = dict(SPAWN_LIMITS, **(limits or {}))
    why = []
    try:
        A = np.asarray(T_tray_spawn, float); B = np.asarray(T_tray, float)
        if A.shape != (4, 4) or B.shape != (4, 4) or not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
            return False, ["tray pose missing or non-finite"]
    except (TypeError, ValueError):
        return False, ["tray pose missing or non-finite"]
    d = B[:3, 3] - A[:3, 3]
    if float(np.linalg.norm(d[:2])) > L["tray_xy_m"]:
        why.append(f"tray moved {1000 * float(np.linalg.norm(d[:2])):.1f} mm horizontally")
    if abs(float(d[2])) > L["tray_dz_m"]:
        why.append(f"tray z {1000 * float(d[2]):+.1f} mm")
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(B[2, 2])))))
    if tilt > L["tray_tilt_deg"]:
        why.append(f"tray tilt {tilt:.2f} deg")
    Bi = np.linalg.inv(B)
    if cups_spawn_in_tray is None or cups_T_world is None or len(cups_spawn_in_tray) != len(cups_T_world):
        return False, why + ["cup poses missing"]
    for i, (p0, Tc) in enumerate(zip(cups_spawn_in_tray, cups_T_world)):
        try:
            p0 = np.asarray(p0, float); Tc = np.asarray(Tc, float)
        except (TypeError, ValueError):
            return False, why + [f"cup {i} pose missing"]
        if p0.shape != (3,) or Tc.shape != (4, 4) or not (np.all(np.isfinite(p0)) and np.all(np.isfinite(Tc))):
            return False, why + [f"cup {i} pose missing or non-finite"]
        r = (Bi @ Tc)[:3, 3] - p0
        if float(np.linalg.norm(r[:2])) > L["cup_xy_m"]:
            why.append(f"cup {i} moved {1000 * float(np.linalg.norm(r[:2])):.1f} mm on the tray")
        if abs(float(r[2])) > L["cup_dz_m"]:
            why.append(f"cup {i} z {1000 * float(r[2]):+.1f} mm")
        ct = math.degrees(math.acos(max(-1.0, min(1.0, float(Tc[2, 2])))))
        if ct > L["cup_tilt_deg"]:
            why.append(f"cup {i} tilt {ct:.1f} deg")
    return (not why), why


PLACE_BIAS_MAX_M = 0.015


def place_stop_target_x(dest_x_m: float, bias_x_m: float) -> float:
    """Walk-stop target along the heading for the place: the destination minus a constant calibration offset (training
    seeds only; dev32-prep median +14.0 mm landing beyond the destination = hand-FK estimate bias + lowering sway).
    Bounded to |bias| <= PLACE_BIAS_MAX_M; a constant offset of the EXISTING stop rule, not a new walking behaviour."""
    if not (math.isfinite(dest_x_m) and math.isfinite(bias_x_m)):
        raise ValueError("non-finite place stop input")
    if abs(bias_x_m) > PLACE_BIAS_MAX_M + 1e-12:
        raise ValueError(f"place bias {bias_x_m * 1000:.1f} mm exceeds the {PLACE_BIAS_MAX_M * 1000:.0f} mm bound")
    return float(dest_x_m - bias_x_m)


# ---- hand-level PID (default off; Dhruv 2026-11-25) ----
def imu_roll_pitch(R) -> tuple:
    R = np.asarray(R, float)
    return math.atan2(R[2, 1], R[2, 2]), math.asin(max(-1.0, min(1.0, -R[2, 0])))


class _PID:
    # per-axis PID: filtered derivative, conditional-integration anti-windup, output clamp and output rate limit
    def __init__(self, kp, ki, kd, i_max, out_max, rate_max, n, d_alpha=0.3):
        self.kp, self.ki, self.kd, self.i_max, self.out_max, self.rate_max, self.a = kp, ki, kd, i_max, out_max, rate_max, d_alpha
        self.i = np.zeros(n); self.e_prev = None; self.df = np.zeros(n); self.u = np.zeros(n)

    def step(self, e, ff, dt):
        e = np.asarray(e, float)
        if self.e_prev is not None:
            self.df = (1 - self.a) * self.df + self.a * (e - self.e_prev) / dt
        self.e_prev = e.copy()
        P, D = self.kp * e, self.kd * self.df
        u_try = P + self.ki * self.i + D + ff
        sat = (np.abs(u_try) >= self.out_max) & (np.sign(u_try) == np.sign(e))
        self.i = np.where(sat, self.i, np.clip(self.i + e * dt, -self.i_max, self.i_max))
        I = self.ki * self.i
        u = np.clip(P + I + D + ff, -self.out_max, self.out_max)
        u = self.u + np.clip(u - self.u, -self.rate_max * dt, self.rate_max * dt)
        self.u = u
        return u, P, I, D


class HandLevelPID:
    """Keeps both palms at their lift-off roll/pitch in the gravity frame and holds their relative pose, from the robot's
    own sensing only: pelvis IMU orientation (inside the 'level' carry target) composed with FK of the MEASURED arm joint
    angles. Errors: roll/pitch of the hand-implied tray frame vs the level target (rad, tray x/y), and the hand-to-hand
    vector vs its grasp value in the target tray frame (y spacing, z height difference, m). Outputs: a counter-rotation of
    the tray target (both wrists rotate, which also produces the differential hand height) and equal-and-opposite wrist
    offsets. Optional roll feed-forward kff * IMU yaw rate for turns. Cannot observe in-hand slip."""

    def __init__(self, kp: float, ki: float, kd: float, kff: float = 0.0, kp_rel: float = 0.5, ki_rel: float = 1.0,
                 ang_max: float = 0.10, ang_rate: float = 0.5, rel_max: float = 0.015, rel_rate: float = 0.05):
        if not all(math.isfinite(v) for v in (kp, ki, kd, kff, kp_rel, ki_rel)) or min(kp, ki, kd, kp_rel, ki_rel) < 0:
            raise ValueError("HandLevelPID gains must be finite and >= 0 (kff may be signed)")
        self.kff = kff
        self.ang = _PID(kp, ki, kd, 0.05, ang_max, ang_rate, 2)
        self.rel = _PID(kp_rel, ki_rel, 0.0, 0.02, rel_max, rel_rate, 2)
        self.last = None

    def step(self, T_target, T_meas_wrist: dict, T_tray_wrist: dict, wz_imu: float, R_pelvis, dt: float):
        Tt = np.asarray(T_target, float)
        Tm = [np.asarray(T_meas_wrist[k], float) @ np.linalg.inv(T_tray_wrist[k]) for k in ("left", "right")]
        e_ang = tilt_error_from_fk(Tt, Tm)
        d_meas = Tt[:3, :3].T @ (np.asarray(T_meas_wrist["left"])[:3, 3] - np.asarray(T_meas_wrist["right"])[:3, 3])
        d0 = np.asarray(T_tray_wrist["left"])[:3, 3] - np.asarray(T_tray_wrist["right"])[:3, 3]
        e_rel = (d_meas - d0)[1:3]
        if not (np.all(np.isfinite(e_ang)) and np.all(np.isfinite(e_rel)) and dt > 0):
            self.last = {"error": "non-finite"}
            return Tt, None
        ff = np.array([self.kff * float(wz_imu), 0.0])
        ua, Pa, Ia, Da = self.ang.step(e_ang, ff, dt)
        ur, _, _, _ = self.rel.step(e_rel, np.zeros(2), dt)
        oy, oz = -ur[0] / 2.0, -ur[1] / 2.0
        offsets = {"left": np.array([0.0, oy, oz]), "right": np.array([0.0, -oy, -oz])}
        rr, pp = imu_roll_pitch(R_pelvis)
        m = lambda v: np.round(1000 * np.asarray(v, float), 2).tolist()
        self.last = {"imu_rp_mrad": m([rr, pp]), "hand_rp_err_mrad": m(e_ang), "P": m(Pa), "I": m(Ia), "D": m(Da),
                     "ff": m(ff), "u_mrad": m(ua), "hh_off_mm": m(e_rel), "rel_u_mm": m(ur), "wz": round(float(wz_imu), 3)}
        return apply_tilt_correction(Tt, ua), offsets


def tilt_error_from_fk(T_target, T_meas_list) -> np.ndarray:
    """Roll/pitch (rad) of the measured tray estimates relative to the target, in the target tray frame."""
    from .ik import rot_log
    es = [rot_log(np.asarray(T_target, float)[:3, :3].T @ np.asarray(Tm, float)[:3, :3])[:2] for Tm in T_meas_list]
    return np.mean(es, axis=0)


def apply_tilt_correction(T_target, u_xy) -> np.ndarray:
    """Rotate the target about its own x/y axes by -u (counter-rotation), position unchanged."""
    ux, uy = -float(u_xy[0]), -float(u_xy[1])
    Rx = np.array([[1, 0, 0], [0, math.cos(ux), -math.sin(ux)], [0, math.sin(ux), math.cos(ux)]])
    Ry = np.array([[math.cos(uy), 0, math.sin(uy)], [0, 1, 0], [-math.sin(uy), 0, math.cos(uy)]])
    T = np.asarray(T_target, float).copy(); T[:3, :3] = T[:3, :3] @ Rx @ Ry
    return T
