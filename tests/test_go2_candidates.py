"""Released Go2 policies used as SIMULATION SURROGATES: provenance pins, rl_sar contract, bridge frame contract.

Weights, torch and the compiled rl_sar bridge are optional: tests that need them skip when absent.
"""
import hashlib
import io
import os
import shutil
import struct

import numpy as np
import pytest

from crossbot.robots.go2 import candidates as C
from crossbot.robots.go2.locomotion import GO2_SDK_MOTOR_ORDER
from crossbot.robots.go2.sport_interface import VelocityCommand


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def test_every_candidate_is_pinned_and_licensed():
    for name, c in C.CANDIDATES.items():
        assert len(c["sha256"]) == 64 and c["source"].startswith("https://"), name
        assert c["license"] and c["revision"] and c["trained_in"] and c["sim2real"], name
    assert C.RL_SAR_COMMIT in C.CANDIDATES["rl_sar_himloco"]["revision"]


def test_vendored_rl_sar_configs_are_the_pinned_upstream_bytes():
    d = C.RL_SAR_CONFIG_DIR
    assert _sha(d / "base.yaml") == C.RL_SAR_BASE_SHA256
    assert _sha(d / "robot_lab.yaml") == C.CANDIDATES["rl_sar_robot_lab"]["config_sha256"]
    assert _sha(d / "himloco.yaml") == C.CANDIDATES["rl_sar_himloco"]["config_sha256"]


def test_rl_sar_joint_orders_follow_joint_mapping():
    _, rl = C.rl_sar_contract("robot_lab")
    _, him = C.rl_sar_contract("himloco")
    assert rl == GO2_SDK_MOTOR_ORDER  # identity mapping: FR, FL, RR, RL
    assert him == C.LEGGED_GYM_ORDER  # [3,4,5,0,1,2,9,10,11,6,7,8]: FL, FR, RL, RR


def _bare(key):
    cfg, order = C.rl_sar_contract(key)
    a = object.__new__(C.RlSar)
    a.cfg, a.joint_order = cfg, order
    a.default = np.asarray(cfg["default_dof_pos"], float)
    a.actions = np.zeros(12)
    return a


@pytest.mark.parametrize("key", ["robot_lab", "himloco"])
def test_rl_sar_observation_uses_only_lowstate_shaped_inputs(key):
    """Same-system contract: the rl_sar policies see IMU gyro + gravity (from the IMU quaternion), the command,
    joint q/dq and their last action. No base linear velocity, pose or other simulator ground truth."""
    a = _bare(key)
    rng = np.random.default_rng(1)
    q, qd, w = a.default + rng.normal(0, 0.1, 12), rng.normal(0, 1, 12), rng.normal(0, 0.3, 3)
    g, cmd = np.array([0.05, -0.02, -0.998]), VelocityCommand(0.3, -0.1, 0.4)
    o = a.obs(q, qd, w, g, cmd)
    assert o.shape == (45,)
    assert "lin_vel" not in a.cfg["observations"]
    c = a.cfg
    parts = {"ang_vel": w * c["ang_vel_scale"], "gravity_vec": g, "commands": cmd.as_array() * np.asarray(c["commands_scale"]),
             "dof_pos": (q - a.default) * c["dof_pos_scale"], "dof_vel": qd * c["dof_vel_scale"], "actions": np.zeros(12)}
    np.testing.assert_allclose(o, np.concatenate([parts[t] for t in c["observations"]]))


def test_himloco_history_is_six_frames_newest_first():
    cfg, _ = C.rl_sar_contract("himloco")
    assert cfg["observations_history"] == [0, 1, 2, 3, 4, 5] and cfg["observations_history_priority"] == "time"
    assert cfg["observations"][0] == "commands" and cfg["commands_scale"] == [2.0, 2.0, 0.25]


class _FakeProc:
    def __init__(self, reply):
        self.stdin, self.stdout = io.BytesIO(), io.BytesIO(reply)


def test_bridge_frame_is_lowstate_shaped_and_targets_return_in_sdk_order():
    b = object.__new__(C.RlSarBridge)
    reply = np.arange(60, dtype=np.float32)
    b.proc = _FakeProc(reply.tobytes())
    b.stdin_flush = None
    b.proc.stdin.flush = lambda: None
    names = list(reversed(GO2_SDK_MOTOR_ORDER))
    q, dq = np.linspace(-1, 1, 12), np.linspace(2, 3, 12)
    out = b.act(names, q, dq, np.full(3, 9.0), np.array([0.1, 0.2, 0.3]), np.zeros(3), VelocityCommand(0.5, 0, -0.2),
                quat_wxyz=np.array([1.0, 0, 0, 0]))
    sent = np.frombuffer(b.proc.stdin.getvalue(), np.float32)
    assert sent.shape == (34,)  # cmd 3, quat 4, gyro 3, q 12, dq 12: no base linear velocity is sent
    np.testing.assert_allclose(sent[:10], [0.5, 0, -0.2, 1, 0, 0, 0, 0.1, 0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(sent[10:22], q[::-1], atol=1e-6)  # reordered into SDK motor order
    np.testing.assert_allclose(out, reply[12:24][::-1])
    with pytest.raises(ValueError):
        b.act(names, q, dq, np.zeros(3), np.zeros(3), np.zeros(3), VelocityCommand())


@pytest.mark.skipif(not (C.BRIDGE_BIN.exists() and C.CANDIDATES["rl_sar_himloco"]["file"].exists()
                         and shutil.which("python3")), reason="rl_sar bridge binary or weights not built here")
def test_rl_sar_cpp_matches_python_reimplementation():
    torch = pytest.importorskip("torch")  # noqa: F841
    rng = np.random.default_rng(0)
    for name in ["rl_sar_robot_lab", "rl_sar_himloco"]:
        py, br = C.load(name, runtime="python"), C.load(name)
        py.reset(); br.reset()
        names = list(GO2_SDK_MOTOR_ORDER)
        try:
            for _ in range(50):
                q, dq = br.default + rng.normal(0, 0.2, 12), rng.normal(0, 2, 12)
                gyro, cmd = rng.normal(0, 0.5, 3), VelocityCommand(*rng.uniform(-1, 1, 3))
                np.testing.assert_allclose(py.act(names, q, dq, 0, gyro, [0, 0, -1.0], cmd),
                                           br.act(names, q, dq, 0, gyro, [0, 0, -1.0], cmd, quat_wxyz=np.array([1.0, 0, 0, 0])),
                                           atol=1e-4)
        finally:
            br.close()
