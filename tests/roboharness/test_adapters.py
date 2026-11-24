import importlib
import numpy as np
import pytest
from crossbot.roboharness.envs.base import EnvAdapter, Observation
from crossbot.roboharness.kinematics import BimanualXArmFK, ChainFK
from crossbot.roboharness.policies import make_policy
from crossbot.roboharness.cards import load_cards
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = ["reset", "observe", "instruction", "subtasks", "step", "subtask_done", "subtask_cap", "execute_joint_trajectory",
            "task_success", "progress_score"]


@pytest.mark.parametrize("mod,cls", [("crossbot.roboharness.envs.replay", "ReplayCoffeeEnv"),
                                     ("crossbot.roboharness.envs.coffee", "CoffeeEnv"),
                                     ("crossbot.roboharness.envs.behavior", "BehaviorEnv")])
def test_adapters_import_light_and_implement_interface(mod, cls):
    C = getattr(importlib.import_module(mod), cls)                 # no Isaac / OmniGibson import at module level
    assert issubclass(C, EnvAdapter)
    for m in REQUIRED:
        assert getattr(C, m) is not getattr(EnvAdapter, m), f"{cls}.{m} not implemented"


def test_fk_shapes_and_unit_quaternions():
    fk = BimanualXArmFK()
    s, z = fk.raw_state(np.r_[np.zeros(7), 0.2, np.full(7, 0.1), 0.9])
    assert s.shape == (28,) and z.tolist() == [0.2, 0.9]
    assert abs(np.linalg.norm(s[3:7]) - 1) < 1e-9 and abs(np.linalg.norm(s[10:14]) - 1) < 1e-9
    assert np.allclose(s[14:21], 0) and np.allclose(s[21:28], 0.1)


def test_chain_fk_zero_pose_matches_urdf_offsets():
    fk = ChainFK()
    T = fk(np.zeros(7))
    # xArm-7 zero pose: upper arm up, forearm folded down, tool pointing down (URDF origins):
    # z = 0.267 + 0.293 - 0.3425 - 0.097 - 0.172, x = 0.0525 + 0.0775 + 0.076
    assert abs(T[2, 3] - (0.267 + 0.293 - 0.3425 - 0.097 - 0.172)) < 1e-6
    assert abs(T[0, 3] - (0.0525 + 0.0775 + 0.076)) < 1e-6
    assert fk.joint_names == [f"joint{i}" for i in range(1, 8)]


def test_policies_construct_from_cards_without_connecting():
    cards = load_cards(sorted((ROOT / "configs/roboharness/cards").rglob("*.yaml")))
    for name, c in cards.items():
        p = make_policy(c)
        assert p.name == name
