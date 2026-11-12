"""Released, already-trained Go2 locomotion policies evaluated as SIMULATION SURROGATES (no training here).

Each adapter reproduces the contract its authors deploy with (observation terms, scales, history, joint order,
default pose, action scale, PD gains, torque limit, 50 Hz policy / 200 Hz physics) and returns absolute joint
position targets by joint name. The physical Go2 keeps its stock Unitree controller; nothing here is sent to a robot.

Candidates (weights pinned by SHA-256, see CANDIDATES):
  isaaclab_flat_6.0   Isaac Lab published checkpoint, Isaac 6.0 assets (the current surrogate)
  isaaclab_flat_5.x   Isaac Lab published checkpoint, Isaac 5.0/5.1 assets (same contract, different training run)
  rl_sar_robot_lab    fan-ziqi/rl_sar policy/go2/robot_lab (robot_lab / Isaac Lab trained, Apache-2.0, deployed on a real Go2)
  rl_sar_himloco      fan-ziqi/rl_sar policy/go2/himloco (HIMLoco / Isaac Gym trained, Apache-2.0, rl_sar's default Go2 FSM policy)
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import threading
from collections import deque
from pathlib import Path

import numpy as np

from crossbot.robots.go2.locomotion import GO2_SDK_MOTOR_ORDER, Go2FlatVelocityPolicy, load_descriptor, reorder
from crossbot.robots.go2.sport_interface import VelocityCommand

POLICY_ROOT = Path.home() / "Dhruv" / "policies" / "go2"
RL_SAR_COMMIT = "376d42c9b128f963ab08579762d5a216a976ce39"
RL_SAR_DIR = POLICY_ROOT / f"rl_sar_{RL_SAR_COMMIT[:10]}"
# rl_sar's Go2 YAMLs (Apache-2.0, unmodified bytes of rl_sar@RL_SAR_COMMIT policy/go2/...), vendored so the
# contract is reviewable and testable without the weights; hashes pinned in CANDIDATES / RL_SAR_BASE_SHA256.
RL_SAR_CONFIG_DIR = Path(__file__).with_name("rl_sar_configs")
RL_SAR_BASE_SHA256 = "78e9b9c2be72544ab334362535ab876630808f87170ec3e38c56f9817cd53d02"
_ISAAC = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac"
_RAW = f"https://raw.githubusercontent.com/fan-ziqi/rl_sar/{RL_SAR_COMMIT}"

LEGGED_GYM_ORDER = ("FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
                    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint", "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint")

CANDIDATES = {
    "isaaclab_flat_6.0": {
        "source": f"{_ISAAC}/6.0/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-Unitree-Go2-v0/checkpoint.pt",
        "revision": "S3 Last-Modified 2026-06-02 23:58:19 GMT, ETag a241b874557d6aadc34dd76ecaa385af",
        "sha256": "32039715f0892650691aa8d5c50233e7c4b858469d87114ef92794e2c65b59c0",
        "file": POLICY_ROOT / "flat_checkpoint.pt", "license": "BSD-3-Clause (Isaac Lab)",
        "trained_in": "Isaac Lab, task Isaac-Velocity-Flat-Unitree-Go2-v0, rsl_rl iter 999", "sim2real": "none documented",
    },
    "isaaclab_flat_5.x": {
        "source": f"{_ISAAC}/5.1/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-Unitree-Go2-v0/checkpoint.pt",
        "revision": "S3 Last-Modified 2025-10-14 (identical bytes under 5.0, 2025-08-06), ETag 50f9fe1f7ae965ab3e7dc975156f3adb",
        "sha256": "47ccb2046ec3064257997f879c62d64217b937713c30d827883b2c2f40c50439",
        "file": POLICY_ROOT / "isaaclab_5x" / "flat_checkpoint.pt", "license": "BSD-3-Clause (Isaac Lab)",
        "trained_in": "Isaac Lab 2.x, task Isaac-Velocity-Flat-Unitree-Go2-v0", "sim2real": "none documented",
    },
    "rl_sar_robot_lab": {
        "source": f"{_RAW}/policy/go2/robot_lab/policy.pt", "revision": f"fan-ziqi/rl_sar@{RL_SAR_COMMIT}",
        "sha256": "9f14cb95e74ac9e5e30954da0fc0c33eaa41e337852ebed19fcee869279ade0b",
        "config_sha256": "b8fbd540597b9f326fd4acb83d97d72306fb9bbc8ef84e1d8e350871b4de4e37",
        "file": RL_SAR_DIR / "policy/go2/robot_lab/policy.pt", "license": "Apache-2.0",
        "trained_in": "fan-ziqi/robot_lab (Isaac Lab)", "sim2real": "rl_sar README lists Go2 robot_lab as deployed on the real robot (LowCmd joint PD)",
    },
    "rl_sar_himloco": {
        "source": f"{_RAW}/policy/go2/himloco/himloco.pt", "revision": f"fan-ziqi/rl_sar@{RL_SAR_COMMIT}",
        "sha256": "d9945f85a39944aaf241a67f7d2b25a15326a0222d0e503aeb05a7f188430509",
        "config_sha256": "67179d241385bc142ffe02d0b1c04899f46f2ae9f9eef6e57935a6f57c5430c5",
        "file": RL_SAR_DIR / "policy/go2/himloco/himloco.pt", "license": "Apache-2.0",
        "trained_in": "HIMLoco (Isaac Gym)", "sim2real": "rl_sar's Go2 FSM loads it on the real robot (LowCmd joint PD)",
    },
}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(name: str) -> None:
    c = CANDIDATES[name]
    got = sha256_file(c["file"])
    if got != c["sha256"]:
        raise ValueError(f"{name}: {c['file']} sha256 {got} != pinned {c['sha256']}")


class _Adapter:
    name = ""
    joint_order: tuple = ()
    kp = kd = effort_limit = 0.0
    default = None  # np.ndarray in joint_order
    actuator = "ideal_pd"

    def reset(self):
        raise NotImplementedError

    def act(self, names, q, qd, lin_vel_b, ang_vel_b, gravity_b, cmd: VelocityCommand) -> np.ndarray:
        """Absolute joint targets in the caller's ``names`` order."""
        raise NotImplementedError


class IsaacLabFlat(_Adapter):
    actuator = "task_dcmotor"

    def __init__(self, name: str, weights_npz: Path):
        self.name = name
        self.pol = Go2FlatVelocityPolicy(weights_npz)
        self.joint_order = self.pol.joint_names
        self.default = self.pol.default_joint_pos
        self.kp, self.kd, self.effort_limit = self.pol.kp, self.pol.kd, self.pol.effort_limit

    def reset(self):
        self.pol.reset()

    def act(self, names, q, qd, lin_vel_b, ang_vel_b, gravity_b, cmd):
        return self.pol.step_by_name(names, q, qd, lin_vel_b, ang_vel_b, gravity_b, cmd)


class RlSar(_Adapter):
    """rl_sar RL::ComputeObservation / ComputeOutput semantics for one Go2 config (torch.jit model)."""

    def __init__(self, name: str, cfg: dict, joint_order, model_path: Path):
        import torch

        self.torch = torch
        self.name = name
        self.cfg = cfg
        self.joint_order = tuple(joint_order)
        self.model = torch.jit.load(str(model_path), map_location="cpu").eval()
        self.default = np.asarray(cfg["default_dof_pos"], np.float64)
        self.action_scale = np.asarray(cfg["action_scale"], np.float64)
        self.kp, self.kd = float(cfg["rl_kp"][0]), float(cfg["rl_kd"][0])
        self.effort_limit = float(cfg["torque_limits"][0])
        self.hist_ids = list(cfg.get("observations_history") or [])
        self.reset()

    def reset(self):
        self.actions = np.zeros(12)
        n = (max(self.hist_ids) + 1) if self.hist_ids else 0
        self.hist = deque([np.zeros(45)] * n, maxlen=n) if n else None  # rl_sar starts from a zero buffer

    def obs(self, q, qd, ang_vel_b, gravity_b, cmd):
        c = self.cfg
        terms = {"ang_vel": np.asarray(ang_vel_b) * c["ang_vel_scale"], "gravity_vec": np.asarray(gravity_b),
                 "commands": cmd.as_array() * np.asarray(c["commands_scale"]),
                 "dof_pos": (q - self.default) * c["dof_pos_scale"], "dof_vel": qd * c["dof_vel_scale"],
                 "actions": self.actions}
        o = np.concatenate([terms[t] for t in c["observations"]])
        return np.clip(o, -c["clip_obs"], c["clip_obs"])

    def act(self, names, q, qd, lin_vel_b, ang_vel_b, gravity_b, cmd):
        q = reorder(q, names, self.joint_order)
        qd = reorder(qd, names, self.joint_order)
        o = self.obs(q, qd, ang_vel_b, gravity_b, cmd)
        if self.hist is not None:
            self.hist.appendleft(o)  # index 0 = newest, "time" priority
            x = np.concatenate([self.hist[i] for i in self.hist_ids])
        else:
            x = o
        with self.torch.no_grad():
            a = self.model(self.torch.tensor(x, dtype=self.torch.float32).unsqueeze(0))[0].numpy().astype(np.float64)
        a = np.clip(a, self.cfg["clip_actions_lower"], self.cfg["clip_actions_upper"])
        self.actions = a
        target = a * self.action_scale + self.default
        return reorder(target, self.joint_order, names)


BRIDGE_BIN = Path(os.environ.get("RL_SAR_BRIDGE", str(Path.home() / "Dhruv" / "build" / "rl_sar_bridge" / "rl_sar_bridge")))


class RlSarBridge(_Adapter):
    """Runs rl_sar's own C++ (RL::InitRL / ComputeObservation / ObservationBuffer / model / ComputeOutput /
    joint_mapping) in a child process (rl_sar_bridge/server.cpp) and returns its LowCmd-equivalent targets."""

    actuator = "ideal_pd"

    def __init__(self, name: str, config: str, py_ref: "RlSar"):
        self.name, self.config = name, config
        self.joint_order = GO2_SDK_MOTOR_ORDER
        self.kp, self.kd, self.effort_limit = py_ref.kp, py_ref.kd, py_ref.effort_limit
        self.default = reorder(py_ref.default, py_ref.joint_order, GO2_SDK_MOTOR_ORDER)
        self.proc = None
        self.last = None

    def reset(self):
        self.close()
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "LD_PRELOAD")}
        self.proc = subprocess.Popen([str(BRIDGE_BIN), self.config], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, env=env)
        while True:  # wait for rl_sar's InitRL to finish (model load)
            line = self.proc.stderr.readline().decode(errors="replace")
            if not line:
                raise RuntimeError(f"rl_sar_bridge exited during init ({self.config})")
            if line.startswith("RL_SAR_BRIDGE_READY"):
                break
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self):
        for _ in iter(self.proc.stderr.readline, b""):
            pass

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
            self.proc = None

    def step_raw(self, cmd: VelocityCommand, quat_wxyz, gyro, q_sdk, dq_sdk) -> np.ndarray:
        frame = np.concatenate([cmd.as_array(), quat_wxyz, gyro, q_sdk, dq_sdk]).astype(np.float32)
        self.proc.stdin.write(frame.tobytes())
        self.proc.stdin.flush()
        raw = self.proc.stdout.read(60 * 4)
        if len(raw) != 240:
            raise RuntimeError("rl_sar_bridge closed the stream")
        out = np.frombuffer(raw, np.float32).astype(np.float64)
        self.last = {"actions": out[:12], "q": out[12:24], "kp": out[24:36], "kd": out[36:48], "tau": out[48:60]}
        return self.last["q"]

    def act(self, names, q, qd, lin_vel_b, ang_vel_b, gravity_b, cmd, quat_wxyz=None):
        if quat_wxyz is None:
            raise ValueError("rl_sar bridge needs the IMU quaternion (w, x, y, z)")
        tq = self.step_raw(cmd, quat_wxyz, ang_vel_b, reorder(q, names, GO2_SDK_MOTOR_ORDER),
                           reorder(qd, names, GO2_SDK_MOTOR_ORDER))
        return reorder(tq, GO2_SDK_MOTOR_ORDER, names)


def load(name: str, runtime: str = "rl_sar_cpp") -> _Adapter:
    """runtime: 'rl_sar_cpp' (rl_sar's own C++ via the bridge, default) or 'python' (re-implementation, for parity)."""
    verify(name)
    if name.startswith("isaaclab_flat"):
        npz = CANDIDATES[name]["file"].with_name("go2_flat_policy.npz")
        return IsaacLabFlat(name, npz)
    key = {"rl_sar_robot_lab": "robot_lab", "rl_sar_himloco": "himloco"}[name]
    cfg, order = rl_sar_contract(key)
    ref = RlSar(name, cfg, order, CANDIDATES[name]["file"])
    if runtime == "python":
        return ref
    return RlSarBridge(name, f"go2/{key}", ref)


def rl_sar_contract(key: str):
    """(config dict, policy joint order) for rl_sar go2/<key>, from the vendored rl_sar YAMLs."""
    import yaml

    cfg = yaml.safe_load((RL_SAR_CONFIG_DIR / f"{key}.yaml").read_text())[f"go2/{key}"]
    base = yaml.safe_load((RL_SAR_CONFIG_DIR / "base.yaml").read_text())["go2"]
    sdk_names = base["joint_names"]
    assert tuple(sdk_names) == GO2_SDK_MOTOR_ORDER
    order = [sdk_names[i] for i in cfg["joint_mapping"]]  # policy index i reads SDK motor joint_mapping[i]
    return cfg, tuple(order)
