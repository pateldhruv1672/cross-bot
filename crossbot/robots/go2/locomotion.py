"""SIMULATION SURROGATE locomotion for the Unitree Go2 (Isaac Sim / Isaac Lab only), run in NumPy.

This is NOT the controller of the physical Go2 and not an exact twin of it. The real robot walks with Unitree's
stock onboard Sport-mode controller, which Cross-Bot uses unchanged through ``Move(vx, vy, vyaw)``
(``crossbot/robots/go2/sport_interface.py``) and never retrains or replaces (user decision 2026-11-12 01:52).
In simulation that proprietary controller is unavailable, so this Isaac Lab RL policy walks the simulated Go2
behind the same ``VelocityCommand`` so the stack above locomotion (Nav2, agents, exploration) can run. Its gait,
limits and failure modes (for example its left in-place turn stall) describe the surrogate only and must not be
reported as properties of the physical dog.

Policy: Isaac Lab task ``Isaac-Velocity-Flat-Unitree-Go2-v0`` (rsl_rl PPO actor, MLP 48-128-128-128-12, ELU),
checkpoint iteration 999 published with the Isaac Sim 6.0 assets, exported to ``go2_flat_policy.npz``. Its weights
are used as published; no Go2 locomotion training is done in this project.

Everything robot-specific (policy joint order, defaults, gains, rates, command ranges) lives in
``go2_flat_velocity.json`` next to this file. The joint order there was read from the Isaac Lab articulation of
``go2.usd`` (see the descriptor's ``provenance``), not assumed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from crossbot.robots.go2.sport_interface import (  # noqa: F401  (re-exported for callers)
    SPORT_MOVE_API_ID, SPORT_STOP_MOVE_API_ID, VelocityCommand,
)

ROLE = "simulation_surrogate"  # not the physical Go2 controller; see module docstring
DESCRIPTOR_PATH = Path(__file__).with_name("go2_flat_velocity.json")
DEFAULT_WEIGHTS_PATH = Path.home() / "Dhruv" / "policies" / "go2" / "go2_flat_policy.npz"

# Motor index order of the real Go2 in unitree_go/msg/LowState.motor_state (unitree_sdk2 / unitree_ros2): legs FR,
# FL, RR, RL, each hip, thigh, calf. Used only to map joint states by name; Cross-Bot never sends LowCmd to the
# physical robot (its stock controller stays in charge).
GO2_SDK_MOTOR_ORDER: tuple[str, ...] = (
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
)

OBS_DIM = 48
ACT_DIM = 12


def load_descriptor(path: str | Path = DESCRIPTOR_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def reorder(values: Sequence[float] | np.ndarray, from_names: Sequence[str], to_names: Sequence[str]) -> np.ndarray:
    """Reorder per-joint ``values`` given in ``from_names`` order into ``to_names`` order, matching by name."""
    from_names = list(from_names)
    to_names = list(to_names)
    if len(set(from_names)) != len(from_names) or len(set(to_names)) != len(to_names):
        raise ValueError("joint name lists must not contain duplicates")
    values = np.asarray(values, dtype=np.float64)
    if values.shape[-1] != len(from_names):
        raise ValueError(f"got {values.shape[-1]} values for {len(from_names)} names")
    index = {n: i for i, n in enumerate(from_names)}
    missing = [n for n in to_names if n not in index]
    if missing:
        raise KeyError(f"joints missing from source order: {missing}")
    return values[..., [index[n] for n in to_names]]


def quat_rotate_inverse(quat_wxyz: Sequence[float], vec: Sequence[float]) -> np.ndarray:
    """Rotate a world-frame vector into the body frame of a unit quaternion (w, x, y, z)."""
    w, x, y, z = (float(c) for c in quat_wxyz)
    v = np.asarray(vec, dtype=np.float64)
    q = np.array([x, y, z])
    return v * (2.0 * w * w - 1.0) - np.cross(q, v) * (2.0 * w) + q * (2.0 * np.dot(q, v))


def projected_gravity(quat_wxyz: Sequence[float]) -> np.ndarray:
    """Unit gravity direction (0, 0, -1) expressed in the body frame, as Isaac Lab ``projected_gravity_b``."""
    return quat_rotate_inverse(quat_wxyz, (0.0, 0.0, -1.0))


class Go2FlatVelocityPolicy:
    """SIMULATION SURROGATE: stateful runner for the Isaac Lab Go2 flat velocity policy (keeps ``last_action``
    between 50 Hz steps). Simulation only; the physical Go2 uses its stock Sport-mode controller."""

    role = ROLE

    def __init__(self, weights_path: str | Path | None = None, descriptor: dict | None = None):
        self.descriptor = descriptor if descriptor is not None else load_descriptor()
        d = self.descriptor
        self.joint_names: tuple[str, ...] = tuple(d["policy_joint_names"])
        if len(self.joint_names) != ACT_DIM:
            raise ValueError("descriptor must list 12 policy joints")
        self.default_joint_pos = np.array([d["default_joint_pos"][n] for n in self.joint_names], dtype=np.float64)
        self.action_scale = float(d["action_scale"])
        self.kp = float(d["actuator"]["stiffness"])
        self.kd = float(d["actuator"]["damping"])
        self.effort_limit = float(d["actuator"]["effort_limit"])
        self.physics_dt = float(d["physics_dt"])
        self.decimation = int(d["decimation"])
        self.policy_dt = self.physics_dt * self.decimation
        self.command_ranges = {k: tuple(v) for k, v in d["command_ranges"].items()}
        path = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
        with np.load(path) as z:
            self.layers = [(np.asarray(z[f"W{i}"], np.float64), np.asarray(z[f"b{i}"], np.float64)) for i in range(4)]
        if self.layers[0][0].shape != (128, OBS_DIM) or self.layers[-1][0].shape != (ACT_DIM, 128):
            raise ValueError(f"unexpected policy shapes in {path}")
        self.last_action = np.zeros(ACT_DIM)

    def reset(self) -> None:
        self.last_action = np.zeros(ACT_DIM)

    def forward(self, obs: np.ndarray) -> np.ndarray:
        """Deterministic actor output (the Gaussian mean), shape (..., 12)."""
        x = np.asarray(obs, dtype=np.float64)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))  # ELU(alpha=1)
        return x

    def build_observation(
        self,
        base_lin_vel_b: Sequence[float],
        base_ang_vel_b: Sequence[float],
        projected_gravity_b: Sequence[float],
        command: VelocityCommand,
        joint_pos: Sequence[float],
        joint_vel: Sequence[float],
    ) -> np.ndarray:
        """Policy observation, joints in policy order. The command is clamped to the trained ranges."""
        cmd = command.clamped(self.command_ranges)
        q = np.asarray(joint_pos, dtype=np.float64)
        qd = np.asarray(joint_vel, dtype=np.float64)
        if q.shape != (ACT_DIM,) or qd.shape != (ACT_DIM,):
            raise ValueError("joint_pos and joint_vel must have 12 entries in policy order")
        obs = np.concatenate([
            np.asarray(base_lin_vel_b, np.float64), np.asarray(base_ang_vel_b, np.float64),
            np.asarray(projected_gravity_b, np.float64), cmd.as_array(),
            q - self.default_joint_pos, qd, self.last_action,
        ])
        assert obs.shape == (OBS_DIM,)
        return obs

    def step(self, base_lin_vel_b, base_ang_vel_b, projected_gravity_b, command: VelocityCommand,
             joint_pos, joint_vel) -> np.ndarray:
        """One 50 Hz step: returns absolute joint position targets in policy order (rad)."""
        obs = self.build_observation(base_lin_vel_b, base_ang_vel_b, projected_gravity_b, command, joint_pos, joint_vel)
        action = self.forward(obs)
        self.last_action = action
        return self.default_joint_pos + self.action_scale * action

    def step_by_name(self, joint_names: Sequence[str], joint_pos, joint_vel, base_lin_vel_b, base_ang_vel_b,
                     projected_gravity_b, command: VelocityCommand) -> np.ndarray:
        """Like :meth:`step` but joint state and returned targets use the caller's ``joint_names`` order
        (for example :data:`GO2_SDK_MOTOR_ORDER` or a simulator's articulation order)."""
        q = reorder(joint_pos, joint_names, self.joint_names)
        qd = reorder(joint_vel, joint_names, self.joint_names)
        targets = self.step(base_lin_vel_b, base_ang_vel_b, projected_gravity_b, command, q, qd)
        return reorder(targets, self.joint_names, joint_names)

    def pd_torque(self, target: np.ndarray, joint_pos: np.ndarray, joint_vel: np.ndarray) -> np.ndarray:
        """Torque of the training actuator (Isaac Lab DCMotorCfg: kp 25, kd 0.5, 23.5 N m, 30 rad/s,
        saturation 23.5 N m, linear torque-speed curve; same formula as DCMotor._clip_effort), for simulators
        that apply efforts directly."""
        d = self.descriptor["actuator"]
        qd = np.asarray(joint_vel, dtype=np.float64)
        tau = self.kp * (np.asarray(target, dtype=np.float64) - np.asarray(joint_pos, dtype=np.float64)) - self.kd * qd
        sat, vmax, lim = float(d["saturation_effort"]), float(d["velocity_limit"]), self.effort_limit
        v = np.clip(qd, -vmax * (1.0 + lim / sat), vmax * (1.0 + lim / sat))
        max_eff = np.minimum(sat * (1.0 - v / vmax), lim)
        min_eff = np.maximum(sat * (-1.0 - v / vmax), -lim)
        return np.clip(tau, min_eff, max_eff)


# Explicit alias for new code, so call sites read as what this is.
Go2SimSurrogatePolicy = Go2FlatVelocityPolicy
