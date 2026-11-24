"""Robot state used by memory and Memory Bridge (paper App. C.2).

Raw state s~(x) = [p^T q^T theta^T]^T: end-effector position (m), unit quaternion, joint angles (rad). For a bimanual
robot the per-arm blocks are concatenated: [p_L q_L p_R q_R theta_L theta_R] (DEVIATIONS.md D-STATE-1). The gripper state
z(n) is stored separately (it is not part of s; local segments keep the same gripper state).

Normalisation at bridge-construction time t uses the element-wise ranges of the incoming policy's bank:
    s_t(x) = (s~(x) - l_t) / max(u_t - l_t, eps)
States outside the bank range may fall outside [0, 1]; Euclidean distances are computed in this normalised space.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Sequence
import numpy as np


def canonical_quat(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) with w >= 0, so q and -q (same rotation) map to the same state."""
    q = np.asarray(q, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    return -q if q[0] < 0 else q


def raw_state(ee: Sequence[Dict], joints: Sequence[Sequence[float]]) -> np.ndarray:
    """ee: per arm {"pos": [3], "quat": [w, x, y, z]}; joints: per arm joint angles. Returns s~."""
    parts = []
    for e in ee:
        parts.append(np.asarray(e["pos"], float).reshape(3))
        parts.append(canonical_quat(np.asarray(e["quat"], float).reshape(4)))
    for th in joints:
        parts.append(np.asarray(th, float).reshape(-1))
    return np.concatenate(parts)


@dataclass
class MinMaxNormalizer:
    lo: np.ndarray
    hi: np.ndarray
    eps: float = 1e-6

    @classmethod
    def fit(cls, S_raw: np.ndarray, eps: float = 1e-6) -> "MinMaxNormalizer":
        S_raw = np.atleast_2d(np.asarray(S_raw, float))
        return cls(lo=S_raw.min(axis=0), hi=S_raw.max(axis=0), eps=eps)

    @property
    def scale(self) -> np.ndarray:
        return np.maximum(self.hi - self.lo, self.eps)

    def __call__(self, S_raw: np.ndarray) -> np.ndarray:
        return (np.asarray(S_raw, float) - self.lo) / self.scale

    def inverse(self, S: np.ndarray) -> np.ndarray:
        return np.asarray(S, float) * self.scale + self.lo


@dataclass
class StateLayout:
    """Where the blocks of s~ live, so bridge candidates can be generated in joint space and re-assembled."""
    n_arms: int
    dof_per_arm: Sequence[int]

    @property
    def ee_dim(self) -> int:
        return 7 * self.n_arms

    @property
    def dim(self) -> int:
        return self.ee_dim + int(sum(self.dof_per_arm))

    def joints(self, s_raw: np.ndarray):
        out, i = [], self.ee_dim
        for d in self.dof_per_arm:
            out.append(np.asarray(s_raw[i:i + d], float)); i += d
        return out

    def joint_slice(self) -> slice:
        return slice(self.ee_dim, self.dim)


def nearest_distance(S: np.ndarray, S_ref: np.ndarray) -> np.ndarray:
    """min_{s_ref} ||s - s_ref||_2 for each row of S (both already normalised)."""
    S, S_ref = np.atleast_2d(S), np.atleast_2d(S_ref)
    d2 = (S * S).sum(1)[:, None] + (S_ref * S_ref).sum(1)[None, :] - 2.0 * S @ S_ref.T
    return np.sqrt(np.maximum(d2.min(axis=1), 0.0))
