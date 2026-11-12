"""Tests for the Go2 body: stock Sport-mode interface (hardware path, no transport) and the Isaac Lab simulation
surrogate (policy runner, joint-order mapping).

Tests that need the real checkpoint (not in git) or the torch reference interpreter skip when those are absent.
"""
import json
import math
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from crossbot.robots.go2 import locomotion as L
from crossbot.robots.go2.locomotion import (
    GO2_SDK_MOTOR_ORDER, Go2FlatVelocityPolicy, VelocityCommand, load_descriptor, projected_gravity, reorder,
)

FIXTURE = Path(L.__file__).with_name("fixtures") / "standing_state_isaaclab.json"
TORCH_PY = Path.home() / "miniforge3" / "envs" / "fvdb" / "bin" / "python"
CKPT = Path.home() / "Dhruv" / "policies" / "go2" / "flat_checkpoint.pt"
have_weights = L.DEFAULT_WEIGHTS_PATH.exists()


@pytest.fixture
def synthetic_policy(tmp_path):
    rng = np.random.default_rng(0)
    shapes = [(128, 48), (128, 128), (128, 128), (12, 128)]
    arrays = {}
    for i, s in enumerate(shapes):
        arrays[f"W{i}"] = rng.normal(0, 0.1, s)
        arrays[f"b{i}"] = rng.normal(0, 0.1, s[0])
    path = tmp_path / "w.npz"
    np.savez(path, **arrays)
    return Go2FlatVelocityPolicy(path)


def test_descriptor_order_and_defaults_follow_isaaclab_go2_cfg():
    d = load_descriptor()
    names = d["policy_joint_names"]
    # order read from the Isaac Lab articulation (see descriptor provenance): hips, thighs, calves; FL, FR, RL, RR
    assert names == [f"{leg}_{part}_joint" for part in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]
    assert sorted(names) == sorted(GO2_SDK_MOTOR_ORDER)
    # UNITREE_GO2_CFG.init_state.joint_pos regex rules
    rules = {r".*L_hip_joint": 0.1, r".*R_hip_joint": -0.1, r"F[L,R]_thigh_joint": 0.8, r"R[L,R]_thigh_joint": 1.0,
             r".*_calf_joint": -1.5}
    for n in names:
        hits = [v for pat, v in rules.items() if re.fullmatch(pat, n)]
        assert len(hits) == 1 and d["default_joint_pos"][n] == hits[0], n
    assert d["action_scale"] == 0.25 and d["physics_dt"] == 0.005 and d["decimation"] == 4
    assert d["actuator"]["stiffness"] == 25.0 and d["actuator"]["damping"] == 0.5


def test_reorder_by_name_roundtrip_and_errors():
    d = load_descriptor()
    policy_names = d["policy_joint_names"]
    sdk_vals = np.arange(12.0)  # value i belongs to GO2_SDK_MOTOR_ORDER[i]
    pol = reorder(sdk_vals, GO2_SDK_MOTOR_ORDER, policy_names)
    for i, n in enumerate(policy_names):
        assert pol[i] == GO2_SDK_MOTOR_ORDER.index(n)
    np.testing.assert_array_equal(reorder(pol, policy_names, GO2_SDK_MOTOR_ORDER), sdk_vals)
    with pytest.raises(KeyError):
        reorder(np.zeros(12), [n.replace("RL_calf", "XX_calf") for n in GO2_SDK_MOTOR_ORDER], policy_names)
    with pytest.raises(ValueError):
        reorder(np.zeros(11), GO2_SDK_MOTOR_ORDER[:11], policy_names[:11] + [policy_names[0]])


def test_projected_gravity():
    np.testing.assert_allclose(projected_gravity((1, 0, 0, 0)), [0, 0, -1], atol=1e-12)
    # +90 deg roll about x: world -z expressed in the body frame is body -y
    c = math.cos(math.pi / 4)
    g = projected_gravity((c, c, 0, 0))
    np.testing.assert_allclose(g, [0, -1, 0], atol=1e-12)
    # yaw does not change projected gravity
    np.testing.assert_allclose(projected_gravity((math.cos(0.6), 0, 0, math.sin(0.6))), [0, 0, -1], atol=1e-12)


def test_observation_layout_and_last_action(synthetic_policy):
    p = synthetic_policy
    q = p.default_joint_pos + np.linspace(-0.1, 0.1, 12)
    qd = np.linspace(-1, 1, 12)
    cmd = VelocityCommand(0.4, -0.2, 0.3)
    obs = p.build_observation([1, 2, 3], [4, 5, 6], [0, 0, -1], cmd, q, qd)
    assert obs.shape == (48,)
    np.testing.assert_allclose(obs[0:3], [1, 2, 3]); np.testing.assert_allclose(obs[3:6], [4, 5, 6])
    np.testing.assert_allclose(obs[6:9], [0, 0, -1]); np.testing.assert_allclose(obs[9:12], [0.4, -0.2, 0.3])
    np.testing.assert_allclose(obs[12:24], q - p.default_joint_pos); np.testing.assert_allclose(obs[24:36], qd)
    np.testing.assert_allclose(obs[36:48], 0.0)
    target = p.step([1, 2, 3], [4, 5, 6], [0, 0, -1], cmd, q, qd)
    np.testing.assert_allclose(target, p.default_joint_pos + 0.25 * p.last_action)
    np.testing.assert_allclose(p.build_observation([0] * 3, [0] * 3, [0, 0, -1], cmd, q, qd)[36:48], p.last_action)
    p.reset()
    assert not p.last_action.any()


def test_step_by_name_uses_caller_order(synthetic_policy):
    p = synthetic_policy
    q = p.default_joint_pos + 0.05
    qd = np.linspace(-1, 1, 12)
    args = ([0.1, 0, 0], [0, 0, 0.1], [0, 0, -1], VelocityCommand(0.5, 0, 0))
    t_policy = p.step(*args, q, qd)
    p.reset()
    t_sdk = p.step_by_name(GO2_SDK_MOTOR_ORDER, reorder(q, p.joint_names, GO2_SDK_MOTOR_ORDER),
                           reorder(qd, p.joint_names, GO2_SDK_MOTOR_ORDER), *args)
    np.testing.assert_allclose(reorder(t_sdk, GO2_SDK_MOTOR_ORDER, p.joint_names), t_policy, atol=1e-15)


def test_velocity_command_clamp_twist_and_sport_request(synthetic_policy):
    c = VelocityCommand.from_twist(2.0, -0.3, float("nan")).clamped(synthetic_policy.command_ranges)
    assert (c.vx, c.vy, c.wz) == (1.0, -0.3, 0.0)
    req = VelocityCommand(0.5, 0.0, -0.25).to_sport_request()
    assert req["api_id"] == 1008 and json.loads(req["parameter"]) == {"x": 0.5, "y": 0.0, "z": -0.25}
    # the clamp is applied inside the observation too
    obs = synthetic_policy.build_observation([0] * 3, [0] * 3, [0, 0, -1], VelocityCommand(3.0, 0, -3.0),
                                             synthetic_policy.default_joint_pos, np.zeros(12))
    np.testing.assert_allclose(obs[9:12], [1.0, 0.0, -1.0])


def test_pd_torque_matches_isaaclab_dcmotor(synthetic_policy):
    p = synthetic_policy
    q = np.zeros(12)
    # stall region: 25 * 2 = 50 N m saturates to 23.5
    np.testing.assert_allclose(p.pd_torque(np.full(12, 2.0), q, np.zeros(12)), 23.5)
    # small error, no velocity: plain PD
    np.testing.assert_allclose(p.pd_torque(np.full(12, 0.1), q, np.zeros(12)), 2.5)
    # moving at 15 rad/s with positive demand: limit 23.5 * (1 - 15/30) = 11.75
    np.testing.assert_allclose(p.pd_torque(np.full(12, 2.0), q, np.full(12, 15.0)), 11.75)
    # braking while moving fast is limited at -23.5 (bottom curve clipped at -effort_limit)
    np.testing.assert_allclose(p.pd_torque(np.full(12, -2.0), q, np.full(12, 15.0)), -23.5)


@pytest.mark.skipif(not have_weights, reason="Go2 policy weights not on this machine")
def test_real_policy_shapes_and_isaaclab_standing_state():
    p = Go2FlatVelocityPolicy()
    e = json.loads(FIXTURE.read_text())
    p.last_action = np.asarray(e["last_action_policy_order"])
    t = p.step_by_name(e["joint_names"], e["joint_pos"], e["joint_vel"], e["base_lin_vel_b"], e["base_ang_vel_b"],
                       e["projected_gravity_b"], VelocityCommand())
    # zero command on the Isaac-recorded standing state: the policy holds its stance (targets steady)
    assert np.abs(t - np.asarray(e["last_target"])).max() < 2e-3
    # the learned stance is not the default pose: front thighs sit ~0.55 rad straighter (measured in Isaac Lab)
    dev = t - p.default_joint_pos
    assert np.abs(dev).max() < 0.7
    assert np.abs(dev[[0, 1, 2, 3]]).max() < 0.3  # hips stay near default


@pytest.mark.skipif(not (have_weights and TORCH_PY.exists() and CKPT.exists()), reason="torch reference env or checkpoint missing")
def test_numpy_forward_matches_torch_checkpoint(tmp_path):
    p = Go2FlatVelocityPolicy()
    rng = np.random.default_rng(1)
    obs = rng.normal(0, 1, (64, 48))
    obs[0] = 0.0
    obs[0, 8] = -1.0
    np.save(tmp_path / "obs.npy", obs)
    script = (
        "import sys, numpy as np, torch\n"
        "c = torch.load(sys.argv[1], map_location='cpu', weights_only=False)['actor_state_dict']\n"
        "net = torch.nn.Sequential(torch.nn.Linear(48,128), torch.nn.ELU(), torch.nn.Linear(128,128), torch.nn.ELU(),"
        " torch.nn.Linear(128,128), torch.nn.ELU(), torch.nn.Linear(128,12)).double()\n"
        "net.load_state_dict({k.replace('mlp.', ''): v.double() for k, v in c.items() if k.startswith('mlp.')})\n"
        "x = torch.from_numpy(np.load(sys.argv[2]))\n"
        "np.save(sys.argv[3], net(x).detach().numpy())\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    subprocess.run([str(TORCH_PY), "-c", script, str(CKPT), str(tmp_path / "obs.npy"), str(tmp_path / "out.npy")],
                   check=True, env=env, timeout=300)
    ref = np.load(tmp_path / "out.npy")
    np.testing.assert_allclose(p.forward(obs), ref, atol=1e-5, rtol=0)


# ---- stock controller interface (hardware path) and labelling ----------------------------------------------------
from crossbot.robots.go2 import sport_interface as S  # noqa: E402


def test_stock_move_limits_and_request():
    assert S.STOCK_MOVE_LIMITS == {"vx": (-2.5, 3.8), "vy": (-1.0, 1.0), "wz": (-4.0, 4.0)}
    assert S.stock_move_issues(VelocityCommand(3.8, -1.0, 4.0)) == []
    assert len(S.stock_move_issues(VelocityCommand(4.0, 0.0, float("inf")))) == 2
    req = VelocityCommand(0.2, 0.0, 0.3).to_sport_request()
    assert req["api_id"] == 1008 and json.loads(req["parameter"]) == {"x": 0.2, "y": 0.0, "z": 0.3}
    assert S.SPORT_API["StopMove"] == 1003 and S.SPORT_API["Damp"] == 1001
    assert S.CONTROLLER_PROVENANCE["modified_by_crossbot"] is False
    assert L.VelocityCommand is S.VelocityCommand  # one command type for sim and hardware


@pytest.mark.parametrize("params,twist,expected", [
    ("robot_launch", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),        # zero stays zero
    ("robot_launch", (0.0, 0.0, 0.01), (0.0, 0.0, 0.18)),      # dead-band boost to min_angular_z
    ("robot_launch", (0.05, 0.0, 0.0), (0.08, 0.0, 0.0)),      # boost to min_linear_x
    ("robot_launch", (1.2, -0.9, -2.0), (0.75, -0.75, -0.9)),  # caps; y capped by max_linear_x, no y minimum
    ("node_defaults", (0.1, 0.0, 0.5), (0.4, 0.0, 0.4)),       # gain 4.0 then cap 0.40; 0.5*0.8 = 0.40
    ("node_defaults", (0.02, 0.0, -0.1), (0.22, 0.0, -0.12)),
])
def test_go2_robot_sdk_shaping_replica(params, twist, expected):
    out = S.go2_robot_sdk_move(VelocityCommand(*twist), S.DRIVER_PARAMS[params])
    assert (out.vx, out.vy, out.wz) == pytest.approx(expected)


def test_go2_robot_sdk_swap_xy_mode():
    p = S.DriverParams(1.0, 1.0, 0.08, 0.18, 0.75, 0.90, axis_mode="swap_xy")
    out = S.go2_robot_sdk_move(VelocityCommand(0.0, 0.05, 0.0), p)
    assert (out.vx, out.vy) == (0.08, 0.0)
    out = S.go2_robot_sdk_move(VelocityCommand(0.03, 0.0, 0.0), p)
    assert (out.vx, out.vy) == (0.0, 0.08)  # swapped y keeps the x minimum, as in the driver


def test_command_shaper_clamps_and_rate_limits():
    sh = S.CommandShaper()
    out = sh.step(VelocityCommand(2.0, 0.0, -3.0), dt=0.1)
    assert out.vx == pytest.approx(0.1) and out.wz == pytest.approx(-0.2)
    for _ in range(20):
        out = sh.step(VelocityCommand(2.0, 0.0, -3.0), dt=0.1)
    assert out.vx == pytest.approx(0.6) and out.wz == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        S.CommandShaper(caps={"vx": (-3.0, 1.0), "vy": (-0.3, 0.3), "wz": (-1.0, 1.0)})


def test_isaaclab_policy_is_labelled_as_simulation_surrogate():
    d = load_descriptor()
    assert d["role"] == "simulation_surrogate" and "not the stock" in d["role_note"].lower()
    assert L.Go2SimSurrogatePolicy is Go2FlatVelocityPolicy and Go2FlatVelocityPolicy.role == "simulation_surrogate"
    import yaml
    root = Path(L.__file__).resolve().parents[3]
    reg = yaml.safe_load((root / "configs/skills/registries/common.yaml").read_text())["policies"]
    hw, sim = reg["go2/locomotion"], reg["go2/locomotion_sim_surrogate"]
    assert hw["backend"] == "sport_mode" and hw["status"] != "verified_hw"
    assert sim["backend"] == "isaaclab_rl_numpy" and "SIMULATION SURROGATE" in sim["notes"]
    resume = yaml.safe_load((root / "configs/robots/resumes/go2.yaml").read_text())
    assert resume["locomotion"]["controller"] == "go2/locomotion"
    assert "stall" not in resume["safety"]["notes"]  # surrogate limitations are not hardware facts
