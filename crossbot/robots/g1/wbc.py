"""G1 whole-body controller: a learned lower body (AGILE or GR00T WBC), a free upper body (joint / IK / hold) and
Revo2 hands, ticked at 50 Hz.

Contract (one `step()` per 20 ms policy tick):
  inputs : BaseCommand(vx, vy, wz, height[, torso_rpy]) + RobotState(root quat xyzw, root angular velocity in the
           pelvis frame, 29 joint positions/velocities in BODY_JOINTS order) + UpperBodyCommand
  outputs: WbcOutput(q_target[29], kp[29], kd[29] in BODY_JOINTS order, hand joint targets, info)

Lower body
  'agile' : NVIDIA WBC-AGILE Velocity-Height-G1-History-v0 (LEAPP export, 50 Hz). Legs only (12); waist and arms are free.
            Its 5-step history buffers are fed back internally and start from the exported initial values.
  'gr00t' : NVlabs GR00T-WholeBodyControl decoupled_wbc Balance / Walk (516 obs = 6 x 86, 15 actions = 12 legs + 3 waist).
            Observation, scaling, history and policy switching follow decoupled_wbc/control/policy/g1_gear_wbc_policy.py
            and sim2mujoco/resources/robots/g1/g1_gear_wbc.yaml. The waist belongs to the policy; the upper body is the arms.
Upper body: 'hold' keeps the last targets, 'joint' takes joint targets (e.g. from a VLA), 'ee' takes wrist poses in
torso_link and solves damped-least-squares IK on the URDF. All upper targets are rate-limited and clamped to URDF limits.
"""
from __future__ import annotations

import base64
import io
import json
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..revo2 import Revo2SimBackend
from ..runtime.onnx_np import NpGraph
from .ik import ArmIK
from .model import ARM_JOINTS, BODY_INDEX, BODY_JOINTS, LEG_JOINTS, UPPER_JOINTS, WAIST_JOINTS, default_model

REPO = Path(__file__).resolve().parents[3]
POLICY_DIR = Path(os.environ.get("CROSSBOT_G1_POLICY_DIR", Path.home() / "Dhruv" / "policies" / "g1"))
AGILE_DESCRIPTOR = REPO / "configs" / "policies" / "agile_g1_velocity_height.json"
AGILE_INITIAL_VALUES = REPO / "configs" / "policies" / "agile_g1_velocity_height_initial_values.b64"
DT = 0.02


@dataclass
class BaseCommand:
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    height: Optional[float] = None               # None -> the lower policy's default pelvis height
    torso_rpy: tuple = (0.0, 0.0, 0.0)           # GR00T only (its rpy command); ignored by AGILE


@dataclass
class RobotState:
    root_quat_xyzw: np.ndarray                   # pelvis orientation in world, (x, y, z, w)
    root_ang_vel_b: np.ndarray                   # pelvis angular velocity in the pelvis frame [rad/s]
    joint_pos: np.ndarray                        # 29, BODY_JOINTS order
    joint_vel: np.ndarray                        # 29, BODY_JOINTS order
    root_pos: Optional[np.ndarray] = None        # pelvis position in world/odom [m] (carry mode filters it)


@dataclass
class UpperBodyCommand:
    mode: str = "hold"                           # 'hold' | 'joint' | 'ee' | 'carry' (after start_carry)
    joints: dict = field(default_factory=dict)   # 'joint': name -> rad (waist/arm joints; unknown names rejected)
    left_pose: Optional[np.ndarray] = None       # 'ee': 4x4 left wrist_yaw_link pose in torso_link (None = hold arm)
    right_pose: Optional[np.ndarray] = None
    left_hand: Optional[object] = None           # Revo2 6-vector 0..1 or a GRASPS name (None = keep)
    right_hand: Optional[object] = None
    # 'ee' / 'joint': (TrayCarry, T_torso_tray) to add payload gravity feed-forward while lifting a held object
    payload: Optional[tuple] = None


@dataclass
class WbcOutput:
    q_target: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    hand_targets: dict
    info: dict
    tau_ff: np.ndarray = None                    # 29, feed-forward torques (arm gravity compensation), BODY_JOINTS order


def quat_xyzw_rotate_inverse(q, v) -> np.ndarray:
    """Rotate world vector v into the body frame of quaternion q (x, y, z, w)."""
    x, y, z, w = (float(a) for a in q)
    u = np.array([-x, -y, -z])
    v = np.asarray(v, float)
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def load_initial_values(path=AGILE_INITIAL_VALUES) -> dict:
    z = np.load(io.BytesIO(base64.b64decode(Path(path).read_text())))
    return {k: z[k].astype(np.float32) for k in z.files}


class AgileLowerBody:
    """WBC-AGILE Velocity-Height-G1-History-v0 (legs only)."""
    name = "agile"
    owns = LEG_JOINTS

    def __init__(self, policy_npz=None, descriptor=AGILE_DESCRIPTOR, initial_values=AGILE_INITIAL_VALUES,
                 history_init: str = "state"):
        if history_init not in ("state", "exported"):
            raise ValueError("history_init must be 'state' or 'exported'")
        self.history_init = history_init
        self.desc = json.loads(Path(descriptor).read_text())
        self.graph = NpGraph(str(policy_npz or POLICY_DIR / "agile" / "Velocity-Height-G1-History-v0.npz"))
        self.init_state = load_initial_values(initial_values)
        self.pol_idx = np.array([BODY_INDEX[n] for n in self.desc["joint_names"]])
        self.leg_idx = np.array([BODY_INDEX[n] for n in self.desc["leg_joint_names"]])
        r = self.desc["command_ranges_trained"]
        self.ranges = {"vx": r["lin_vel_x"], "vy": r["lin_vel_y"], "wz": r["ang_vel_z"], "height": r["base_height"]}
        self.default_height = float(self.desc["default_pelvis_height"])
        self.default_q = np.zeros(29)
        self.default_q[self.pol_idx] = self.desc["default_joint_pos"]
        self.kp_default = np.zeros(29)
        self.kd_default = np.zeros(29)
        self.kp_default[self.pol_idx] = self.desc["default_joint_stiffness"]
        self.kd_default[self.pol_idx] = self.desc["default_joint_damping"]
        self.reset()

    def reset(self):
        self.state = {k: v.copy() for k, v in self.init_state.items()}
        self.primed = self.history_init == "exported"

    def prime(self, cmd4, s: RobotState):
        """Fill every history slot with the first observation and zero the action history, as Isaac Lab's
        CircularBuffer does on the first push after an environment reset. The per-term processing (joint positions
        relative to default, velocity scaling, ...) is taken from the graph's own newest slot, so nothing is re-derived
        here. The exported LEAPP initial values are a mid-rollout snapshot (commands [0.20, 0.16, 0.23, 0.72],
        gravity tilted about 9 deg), so they are only used with history_init='exported'."""
        out = self.graph(self.feeds(cmd4, s))
        for k in self.state:
            if k in ("last_action_in", "h_policy_actions_in"):
                self.state[k] = np.zeros_like(self.init_state[k])
            else:
                newest = out[k[:-3] + "_out"][-1:]
                self.state[k] = np.repeat(newest, self.init_state[k].shape[0], axis=0).astype(np.float32)
        self.primed = True

    def feeds(self, cmd4, s: RobotState) -> dict:
        f = {"base_velocity": np.asarray(cmd4, np.float32).reshape(1, 4),
             "robot_root_ang_vel_b": np.asarray(s.root_ang_vel_b, np.float32).reshape(1, 3),
             "robot_root_quat_w": np.asarray(s.root_quat_xyzw, np.float32).reshape(1, 4),
             "robot_joint_pos": np.asarray(s.joint_pos, np.float32)[self.pol_idx].reshape(1, 29),
             "robot_joint_vel": np.asarray(s.joint_vel, np.float32)[self.pol_idx].reshape(1, 29)}
        f.update(self.state)
        return f

    def step(self, cmd4, s: RobotState):
        if not self.primed:
            self.prime(cmd4, s)
        out = self.graph(self.feeds(cmd4, s))
        for k in self.state:
            self.state[k] = out[k[:-3] + "_out"].astype(np.float32)
        return (self.leg_idx, out["joint_pos"][0].astype(float), out["joint_pos_kp_gains"][0].astype(float),
                out["joint_pos_kd_gains"][0].astype(float))


class Gr00tLowerBody:
    """GR00T-WholeBodyControl (decoupled_wbc) Balance/Walk: legs + waist (15)."""
    name = "gr00t"
    owns = LEG_JOINTS + WAIST_JOINTS
    # decoupled_wbc/sim2mujoco/resources/robots/g1/g1_gear_wbc.yaml (NVlabs/GR00T-WholeBodyControl main, fetched 2026-11-11)
    KPS = [150, 150, 150, 200, 40, 40, 150, 150, 150, 200, 40, 40, 250.0, 250.0, 250.0]
    KDS = [2.0, 2.0, 2.0, 4.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 2.0, 2.0, 5.0, 5.0, 5.0]
    DEFAULT_ANGLES = [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0, 0.0, 0.0, 0.0]
    ANG_VEL_SCALE, DOF_POS_SCALE, DOF_VEL_SCALE, ACTION_SCALE = 0.5, 1.0, 0.05, 0.25
    CMD_SCALE = np.array([2.0, 2.0, 0.5])
    HISTORY, SINGLE_OBS, NUM_ACTIONS = 6, 86, 15
    DEFAULT_HEIGHT = 0.74
    # Arm gains on the real robot in decoupled_wbc/control/main/teleop/configs/g1_29dof_gear_wbc.yaml (MOTOR_KP/KD)
    ARM_KP = [100, 100, 40, 40, 20, 20, 20]
    ARM_KD = [5, 5, 2, 2, 2, 2, 2]
    # Operating limits chosen by Cross-Bot (the repo does not publish GR00T's training command ranges).
    RANGES = {"vx": (-0.6, 0.8), "vy": (-0.4, 0.4), "wz": (-0.8, 0.8), "height": (0.50, 0.80)}

    def __init__(self, balance_npz=None, walk_npz=None):
        d = POLICY_DIR / "gr00t_wbc"
        self.balance = NpGraph(str(balance_npz or d / "GR00T-WholeBodyControl-Balance.npz"))
        self.walk = NpGraph(str(walk_npz or d / "GR00T-WholeBodyControl-Walk.npz"))
        self.idx = np.arange(15)                      # BODY_JOINTS[:15] = 12 legs + 3 waist, same order as the policy
        self.ranges = self.RANGES
        self.default_height = self.DEFAULT_HEIGHT
        self.default_q = np.zeros(29)
        self.default_q[:15] = self.DEFAULT_ANGLES
        self.kp_default = np.zeros(29)
        self.kd_default = np.zeros(29)
        self.kp_default[:15] = self.KPS
        self.kd_default[:15] = self.KDS
        for s, off in (("left", 15), ("right", 22)):
            self.kp_default[off:off + 7] = self.ARM_KP
            self.kd_default[off:off + 7] = self.ARM_KD
        self.reset()

    def reset(self):
        self.history = deque([np.zeros(self.SINGLE_OBS, np.float32)] * self.HISTORY, maxlen=self.HISTORY)
        self.action = np.zeros(self.NUM_ACTIONS, np.float32)
        self.last_policy = None

    def single_obs(self, cmd, height, rpy, s: RobotState) -> np.ndarray:
        o = np.zeros(self.SINGLE_OBS, np.float32)
        o[0:3] = np.asarray(cmd[:3], float) * self.CMD_SCALE
        o[3] = height
        o[4:7] = rpy
        o[7:10] = np.asarray(s.root_ang_vel_b, float) * self.ANG_VEL_SCALE
        o[10:13] = quat_xyzw_rotate_inverse(s.root_quat_xyzw, (0.0, 0.0, -1.0))
        o[13:42] = (np.asarray(s.joint_pos, float) - self.default_q * (np.arange(29) < 15)) * self.DOF_POS_SCALE
        o[42:71] = np.asarray(s.joint_vel, float) * self.DOF_VEL_SCALE
        o[71:86] = self.action
        return o

    def obs(self) -> np.ndarray:
        return np.concatenate(list(self.history)).reshape(1, -1).astype(np.float32)

    def step(self, cmd4, s: RobotState, rpy=(0.0, 0.0, 0.0)):
        self.history.append(self.single_obs(cmd4[:3], cmd4[3], rpy, s))
        walking = float(np.linalg.norm(np.asarray(cmd4[:3], float))) >= 0.05
        g = self.walk if walking else self.balance
        self.last_policy = "walk" if walking else "balance"
        self.action = np.asarray(g({g.inputs[0]: self.obs()})[g.outputs[0]], np.float32).reshape(-1)
        q = self.action * self.ACTION_SCALE + np.asarray(self.DEFAULT_ANGLES, np.float32)
        return self.idx, q.astype(float), np.asarray(self.KPS, float), np.asarray(self.KDS, float)


class G1WholeBodyController:
    def __init__(self, lower: str = "agile", dt: float = DT, arm_max_speed: float = 2.0, waist_max_speed: float = 1.0,
                 ik_iters: int = 30, lower_body=None, history_init: str = "state", gravity_comp: bool = True):
        self.model = default_model()
        if lower_body is not None:
            self.lower = lower_body
        elif lower == "agile":
            self.lower = AgileLowerBody(history_init=history_init)
        elif lower == "gr00t":
            self.lower = Gr00tLowerBody()
        else:
            raise ValueError(f"lower must be 'agile' or 'gr00t', not {lower!r}")
        self.dt, self.ik_iters, self.gravity_comp = dt, ik_iters, gravity_comp
        self.lo, self.hi = self.model.limits(BODY_JOINTS)
        self.upper_names = [n for n in UPPER_JOINTS if n not in self.lower.owns]
        self.upper_idx = np.array([BODY_INDEX[n] for n in self.upper_names])
        self.max_speed = np.array([waist_max_speed if n.startswith("waist") else arm_max_speed for n in self.upper_names])
        self.ik = {s: ArmIK(s, self.model) for s in ("left", "right")}
        self.arm_slices = {s: np.array([self.upper_names.index(n) for n in ARM_JOINTS[s]]) for s in ("left", "right")}
        self.hands = Revo2SimBackend(self.model)
        self.carry = None
        self.shaper = None
        self.reset()

    def start_carry(self, carry, shaper=None) -> None:
        """Carry mode (crossbot.robots.g1.tray): `carry` is a TrayCarry with its grasp set; `shaper` (CommandShaper)
        acceleration/jerk-limits and caps the base command while carrying."""
        self.carry, self.shaper = carry, shaper

    def set_upper(self, joints: dict) -> None:
        """Set upper-body targets immediately (no rate limit), e.g. to match an initial arm pose at spawn."""
        for n, v in joints.items():
            i = self.upper_names.index(n)
            self.upper_goal[i] = float(v)
            self.q_target[self.upper_idx[i]] = float(v)

    def stop_carry(self) -> None:
        self.hand_pid = None
        self.carry, self.shaper = None, None

    def reset(self, state: Optional[RobotState] = None):
        self.lower.reset()
        self.q_target = self.lower.default_q.copy()
        self.upper_goal = self.q_target[self.upper_idx].copy()
        self.ik_info = {}
        self.ticks = 0

    def clamp_command(self, cmd: BaseCommand) -> np.ndarray:
        r = self.lower.ranges
        h = self.lower.default_height if cmd.height is None else cmd.height
        return np.array([np.clip(cmd.vx, *r["vx"]), np.clip(cmd.vy, *r["vy"]), np.clip(cmd.wz, *r["wz"]),
                         np.clip(h, *r["height"])], np.float32)

    def _carry_tick(self, state: RobotState):
        from .ik import quat_xyzw_to_matrix
        q = dict(zip(BODY_JOINTS, np.asarray(state.joint_pos, float)))
        R = quat_xyzw_to_matrix(state.root_quat_xyzw)
        p = np.zeros(3) if state.root_pos is None else np.asarray(state.root_pos, float)
        T = self.carry.tray_target(p, R, np.asarray(state.root_ang_vel_b, float), {n: q[n] for n in WAIST_JOINTS}, self.dt)
        pid = getattr(self, "hand_pid", None)
        offs = None
        prev = {s: self.upper_goal[self.arm_slices[s]] for s in ("left", "right")}
        if pid is not None:
            qb = np.asarray(state.joint_pos, float)[self.upper_idx]
            Tw = {k: self.carry.ik[k].fk(qb[self.arm_slices[k]]) for k in ("left", "right")}
            T, offs = pid.step(T, Tw, self.carry.T_tray_wrist, float(np.asarray(state.root_ang_vel_b, float)[2]), R, self.dt)
        qa, info = self.carry.arm_targets(T, prev, offs)
        for s in ("left", "right"):
            self.upper_goal[self.arm_slices[s]] = qa[s]
        self.carry_T = T
        self.ik_info = {**self.ik_info, "carry": info}

    def _upper(self, up: UpperBodyCommand, state: Optional[RobotState] = None):
        if up.mode == "hold":
            pass
        elif up.mode == "joint":
            for n, v in up.joints.items():
                if n not in self.upper_names:
                    raise KeyError(f"{n} is not an upper-body joint under lower={self.lower.name!r}: {self.upper_names}")
                self.upper_goal[self.upper_names.index(n)] = float(v)
        elif up.mode == "carry":
            if self.carry is None:
                raise RuntimeError("upper mode 'carry' needs start_carry() first")
            self._carry_tick(state)
        elif up.mode == "ee":
            for s, pose in (("left", up.left_pose), ("right", up.right_pose)):
                if pose is None:
                    continue
                sl = self.arm_slices[s]
                q, info = self.ik[s].solve(np.asarray(pose, float), q0=self.upper_goal[sl], iters=self.ik_iters)
                self.upper_goal[sl] = q
                self.ik_info[s] = info
        else:
            raise ValueError(f"upper mode must be hold|joint|ee, not {up.mode!r}")
        for s, h in (("left", up.left_hand), ("right", up.right_hand)):
            if h is not None:
                self.hands.command(s, h)
        lo, hi = self.lo[self.upper_idx], self.hi[self.upper_idx]
        goal = np.clip(self.upper_goal, lo, hi)
        cur = self.q_target[self.upper_idx]
        step = np.clip(goal - cur, -self.max_speed * self.dt, self.max_speed * self.dt)
        self.q_target[self.upper_idx] = np.clip(cur + step, lo, hi)

    def step(self, cmd: BaseCommand, state: RobotState, upper: Optional[UpperBodyCommand] = None) -> WbcOutput:
        if self.shaper is not None:
            v = self.shaper.step((cmd.vx, cmd.vy, cmd.wz))
            cmd = BaseCommand(float(v[0]), float(v[1]), float(v[2]), cmd.height, cmd.torso_rpy)
        cmd4 = self.clamp_command(cmd)
        if isinstance(self.lower, Gr00tLowerBody):
            idx, q, kp_l, kd_l = self.lower.step(cmd4, state, rpy=cmd.torso_rpy)
        else:
            idx, q, kp_l, kd_l = self.lower.step(cmd4, state)
        self.q_target[idx] = q
        kp, kd = self.lower.kp_default.copy(), self.lower.kd_default.copy()
        kp[idx], kd[idx] = kp_l, kd_l
        self._upper(upper or UpperBodyCommand(), state)
        tau = self.arm_gravity_torques(state) if self.gravity_comp else np.zeros(29)
        pay = None
        if self.carry is not None and (upper is not None and upper.mode == "carry") and self.carry.cfg.payload_mass > 0:
            pay = (self.carry, self.carry_T)
        elif upper is not None and upper.mode in ("ee", "joint") and upper.payload is not None and upper.payload[0].cfg.payload_mass > 0:
            pay = upper.payload
        if pay is not None:
            from .ik import quat_xyzw_to_matrix
            qd = dict(zip(BODY_JOINTS, np.asarray(state.joint_pos, float)))
            R_wt = quat_xyzw_to_matrix(state.root_quat_xyzw) @ self.model.transform("pelvis", "torso_link", qd)[:3, :3]
            arms = {s: np.asarray(state.joint_pos, float)[[BODY_INDEX[n] for n in ARM_JOINTS[s]]] for s in ("left", "right")}
            pt = pay[0].payload_torques(arms, pay[1], R_wt.T @ np.array([0.0, 0.0, -9.81]))
            for s in ("left", "right"):
                tau[[BODY_INDEX[n] for n in ARM_JOINTS[s]]] += pt[s]
        self.ticks += 1
        info = {"cmd": cmd4.tolist(), "lower": self.lower.name, "ik": dict(self.ik_info)}
        if isinstance(self.lower, Gr00tLowerBody):
            info["gr00t_policy"] = self.lower.last_policy
        return WbcOutput(self.q_target.copy(), kp, kd, self.hands.joint_targets(), info, tau)

    def arm_gravity_torques(self, state: RobotState) -> np.ndarray:
        """Feed-forward torques holding both arms (with the Revo2 hands at their commanded pose) against gravity, from
        URDF masses, the measured arm/waist joints and the measured pelvis orientation. Without it the arm PD gains of
        both policies' configs leave the wrist ~3 cm below an IK target (measured in Isaac)."""
        from .ik import quat_xyzw_to_matrix
        qd = dict(zip(BODY_JOINTS, np.asarray(state.joint_pos, float)))
        qd.update(self.hands.joint_targets())
        R_wt = quat_xyzw_to_matrix(state.root_quat_xyzw) @ self.model.transform("pelvis", "torso_link", qd)[:3, :3]
        g_torso = R_wt.T @ np.array([0.0, 0.0, -9.81])
        tau = np.zeros(29)
        for s in ("left", "right"):
            names = ARM_JOINTS[s]
            tau[[BODY_INDEX[n] for n in names]] = self.model.gravity_torques("torso_link", names, qd, g_torso)
        return tau

    def wrist_pose(self, side: str, q_body) -> np.ndarray:
        """Forward kinematics of a wrist in torso_link for a 29-vector (e.g. measured joints)."""
        return self.ik[side].fk(np.asarray(q_body, float)[[BODY_INDEX[n] for n in ARM_JOINTS[side]]])
