"""Environment adapter interface shared by coffee_lab (Isaac), BEHAVIOR (OmniGibson) and the recorded-replay smoke."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from ..state import StateLayout


@dataclass
class Observation:
    images: Dict[str, np.ndarray]          # camera -> HxWx3 uint8
    state_raw: np.ndarray                  # s~ = [p q theta] (bimanual: [p_L q_L p_R q_R theta_L theta_R])
    gripper: np.ndarray                    # z
    policy_state: np.ndarray               # the policies' native proprio vector (coffee: the 16-D dataset state)
    object_poses: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    native: Any = None                     # env-native observation (BEHAVIOR obs dict for openpi)
    info: Dict[str, Any] = field(default_factory=dict)
    cameras: Sequence[str] = ()


class EnvAdapter:
    name = "base"
    layout: StateLayout
    control_hz: float = 15.0

    def reset(self, episode: Dict[str, Any]) -> Observation: ...
    def observe(self) -> Observation: ...
    def instruction(self) -> str: ...
    def subtasks(self) -> List[Dict[str, Any]]:
        """Candidate subtask vocabulary for decomposition (names the policies were trained on / primitives); the
        agent decomposes and orders them, the adapter does not hand it a fixed plan unless config says so."""
        ...
    def step(self, action: np.ndarray) -> Observation: ...
    def subtask_done(self, subtask: str) -> bool: ...
    def subtask_cap(self, subtask: str) -> int: ...
    def after_subtask(self, subtask: str, ok: bool) -> Dict[str, Any]:
        return {}
    def execute_joint_trajectory(self, traj: List[List[np.ndarray]]) -> Dict[str, Any]: ...
    def planning_context(self) -> Dict[str, Any]:
        return {}
    def state_fn(self):
        """joints per arm -> full raw state s~ (FK); None if candidates must be retrieved states only."""
        return None
    def task_success(self) -> bool: ...
    def progress_score(self) -> float: ...
    def close(self) -> None: ...
