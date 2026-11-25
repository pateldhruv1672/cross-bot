"""Standalone G1 locomotion test using Holosoma's fastsac_g1_29dof.onnx
(ml6team/G1-robot-inspire-hands + amazon-far/holosoma reference source,
vendor/holosoma -- cloned read-only, nothing installed/executed from it).

STATUS: PARTIAL, NOT YET CORRECT. Height has stabilized after fixing the
rotation direction, the action-scale array (default_per_joint_action_scale
is actually a whole-body-tracking-only field; locomotion uses the flat
policy_action_scale below), and phase-update ordering -- all three bugs
found and fixed by reading vendor/holosoma's actual BasePolicy source
directly (vendor/holosoma/src/holosoma_inference/holosoma_cpp/tests/
python_reference/base.py), not by guessing. It still does not track the
commanded direction cleanly. Suspected remaining issue: this script snaps
straight to the standing default pose and immediately commands motion,
whereas Holosoma's real deployment ramps to that pose first (get_ready
state) before engaging the policy.

Run with Isaac Sim's own python, e.g.:
    /c/Users/Dhruv/.conda/envs/env_isaaclab_beta/python.exe tools/locomotion_g1_walk.py
"""
import argparse
import math
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--vx", type=float, default=0.5, help="Forward command velocity (m/s)")
parser.add_argument("--steps", type=int, default=1500, help="Number of physics steps (200Hz)")
parser.add_argument(
    "--onnx-path",
    default=None,
    help="Path to fastsac_g1_29dof.onnx; defaults to vendor/holosoma's copy relative to this repo",
)
args = parser.parse_args()

simulation_app = SimulationApp({"headless": True})

import numpy as np
import onnxruntime as ort
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.storage.native import get_assets_root_path

# --- exact spec from vendor/holosoma's g1-29dof-loco.yaml, read directly, not guessed ---
DOF_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
DEFAULT_ANGLES = np.array(
    [-0.312, 0.0, 0.0, 0.669, -0.363, 0.0, -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
     0.0, 0.0, 0.0, 0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0],
    dtype=np.float32,
)
# default_per_joint_action_scale is only consumed by the whole-body-tracking
# (wbt.py) task, not the locomotion BasePolicy (base.py), which uses this
# flat scalar for every joint. Confirmed by grepping vendor/holosoma's own
# source, not inferred from the yaml alone.
ACTION_SCALE = 0.25
OBS_SCALES = {
    "base_ang_vel": 0.25, "projected_gravity": 1.0, "command_lin_vel": 1.0,
    "command_ang_vel": 1.0, "dof_pos": 1.0, "dof_vel": 0.05, "actions": 1.0,
}
RL_RATE = 50.0
GAIT_PERIOD = 1.0
PHASE_DT = 2.0 * math.pi / (GAIT_PERIOD * RL_RATE)

ROOT = Path(__file__).resolve().parent.parent
onnx_path = args.onnx_path or str(
    ROOT / "vendor" / "holosoma" / "src" / "holosoma_inference" / "holosoma_inference"
    / "models" / "loco" / "g1_29dof" / "fastsac_g1_29dof.onnx"
)

session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
in_name = session.get_inputs()[0].name
out_name = session.get_outputs()[0].name
print("ONNX input:", in_name, session.get_inputs()[0].shape)
print("ONNX output:", out_name, session.get_outputs()[0].shape)

world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 200.0, rendering_dt=1.0 / 50.0)
world.scene.add_default_ground_plane()
asset_root = get_assets_root_path()
add_reference_to_stage(usd_path=asset_root + "/Isaac/Robots/Unitree/G1/g1.usd", prim_path="/World/g1")
world.reset()

g1 = SingleArticulation(prim_path="/World/g1", name="g1")
world.scene.add(g1)
world.reset()

joint_names = list(g1.dof_names)
dof_indices = [joint_names.index(n) for n in DOF_NAMES]
print("G1 total dof:", len(joint_names), "controlled:", len(dof_indices))

# Hold the 29 body joints at their default standing pose; leave any extras
# (e.g. stock hands) alone.
init_full = np.array(g1.get_joint_positions(), dtype=np.float32)
init_full[dof_indices] = DEFAULT_ANGLES
g1.set_joint_positions(init_full)
world.step(render=False)

prev_action = np.zeros(29, dtype=np.float32)
phase = np.array([0.0, math.pi], dtype=np.float32)  # [left, right]
command = np.array([args.vx, 0.0, 0.0], dtype=np.float32)


def quat_rotate_inverse(q_wxyz, v):
    """Rotate world vector v into body frame, given body orientation quaternion
    (w,x,y,z). Verified numerically identical to vendor/holosoma's own
    quat_rotate_inverse (holosoma_inference/utils/math/quat.py)."""
    w, x, y, z = q_wxyz
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
        [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
        [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
    ])
    return r @ v


for i in range(args.steps):
    if i % 4 == 0:  # policy at 50Hz, physics at 200Hz -> decimation 4
        # Advance phase BEFORE building the observation, matching Holosoma's
        # own run() loop ordering exactly.
        phase = (phase + PHASE_DT + math.pi) % (2 * math.pi) - math.pi

        pos, quat = g1.get_world_pose()
        lin_vel, ang_vel = g1.get_linear_velocity(), g1.get_angular_velocity()
        ang_vel_b = quat_rotate_inverse(quat, np.asarray(ang_vel, dtype=np.float32))
        gravity_b = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))

        full_pos = np.array(g1.get_joint_positions(), dtype=np.float32)
        full_vel = np.array(g1.get_joint_velocities(), dtype=np.float32)
        dof_pos_err = full_pos[dof_indices] - DEFAULT_ANGLES
        dof_vel = full_vel[dof_indices]

        obs = np.concatenate([
            ang_vel_b * OBS_SCALES["base_ang_vel"],
            gravity_b * OBS_SCALES["projected_gravity"],
            command[:2] * OBS_SCALES["command_lin_vel"],
            command[2:3] * OBS_SCALES["command_ang_vel"],
            dof_pos_err * OBS_SCALES["dof_pos"],
            dof_vel * OBS_SCALES["dof_vel"],
            prev_action * OBS_SCALES["actions"],
            np.sin(phase), np.cos(phase),
        ]).astype(np.float32).reshape(1, -1)

        raw = session.run([out_name], {in_name: obs})[0].reshape(-1)
        prev_action = raw.copy()
        target = DEFAULT_ANGLES + raw * ACTION_SCALE

        full_target = full_pos.copy()
        full_target[dof_indices] = target
        g1.apply_action(ArticulationAction(joint_positions=full_target))

    world.step(render=False)
    if i % 200 == 0:
        pos, _ = g1.get_world_pose()
        print(f"step={i} pos={np.asarray(pos).tolist()}")

simulation_app.close()
