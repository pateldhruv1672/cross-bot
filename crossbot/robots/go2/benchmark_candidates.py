"""Simulation benchmark of released Go2 locomotion policies (SIMULATION SURROGATES; no training, no hardware).

One candidate per run (see candidates.py), inside Isaac Lab's own Go2 flat environment
(Isaac-Velocity-Flat-Unitree-Go2-Play-v0, Isaac Lab 3.0.0-beta2.patch1 on Isaac Sim 6.0.1, PhysX, 200 Hz physics,
50 Hz policy). The candidate's own deploy contract is used: its observation, joint order, default pose, action scale,
and its PD gains / torque limit as the actuator (Isaac Lab candidates keep the task's DCMotor). Joint targets are fed
through the env's action term (a = (target - env_default) / 0.25) so the env applies them unchanged.

Schedule: stand 4 s, forward vx 0.5 for 5 s, stop 3 s, left in-place wz +0.5 for 4 s, right in-place wz -0.5 for 4 s.
Conditions: nominal (task masses), sensors (+0.25 kg on the base, COM +11 mm forward: front D435i + mount estimate
at x 0.30 m), stress (+1.5 kg on the base).

Pass checks are declared in PASS_CHECKS before any run and evaluated per run.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Go2 pretrained-policy benchmark (sim only)")
parser.add_argument("--candidate", required=True)
parser.add_argument("--condition", choices=["nominal", "sensors", "stress"], default="nominal")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--out", default=os.path.expanduser("~/Dhruv/xarm_bimanual/runs/go2_bench"))
parser.add_argument("--shots", default="", help="directory for end-of-phase screenshots (visible runs)")
parser.add_argument("--task", default="Isaac-Velocity-Flat-Unitree-Go2-Play-v0")
parser.add_argument("--runtime", choices=["rl_sar_cpp", "python"], default="rl_sar_cpp",
                    help="rl_sar candidates: rl_sar's own C++ via rl_sar_bridge (default) or the Python re-implementation")
parser.add_argument("--asset", choices=["isaac_usd", "unitree_urdf"], default="isaac_usd",
                    help="DIAGNOSTIC: unitree_urdf spawns unitreerobotics/unitree_ros go2_description (robot_lab's training asset)")
parser.add_argument("--kp-override", type=float, default=None, help="DIAGNOSTIC ONLY: replace the candidate's PD stiffness")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab.actuators import IdealPDActuatorCfg  # noqa: E402
from isaaclab.managers import EventTermCfg, SceneEntityCfg  # noqa: E402
import isaaclab.envs.mdp as mdp  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from crossbot.robots.go2 import candidates as C  # noqa: E402
from crossbot.robots.go2.sport_interface import VelocityCommand  # noqa: E402

SCHEDULE = [("stand", 4.0, VelocityCommand()), ("forward", 5.0, VelocityCommand(0.5, 0.0, 0.0)),
            ("stop", 3.0, VelocityCommand()), ("left", 4.0, VelocityCommand(0.0, 0.0, 0.5)),
            ("right", 4.0, VelocityCommand(0.0, 0.0, -0.5))]
PASS_CHECKS = {
    "no_fall": "base height >= 0.15 m and tilt <= 60 deg for the whole run",
    "stand": "xy drift < 0.20 m and |heading change| < 15 deg",
    "forward": "steady vx (second half) within 0.10 m/s of 0.5",
    "stop": "|v_xy| < 0.10 m/s and |wz| < 0.15 rad/s within 1.5 s and held to the end",
    "left": "steady wz within 0.15 rad/s of +0.5 and heading change >= +69 deg (60 % of 115 deg)",
    "right": "steady wz within 0.15 rad/s of -0.5 and heading change <= -69 deg",
}

pol = C.load(args.candidate, runtime=args.runtime) if args.candidate.startswith("rl_sar") else C.load(args.candidate)
if args.kp_override is not None:
    pol.kp = args.kp_override
cfg = parse_env_cfg(args.task, device="cpu", num_envs=1)
cfg.seed = args.seed
cfg.commands.base_velocity.heading_command = False
cfg.commands.base_velocity.rel_standing_envs = 0.0
cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
cfg.commands.base_velocity.debug_vis = False
cfg.observations.policy.enable_corruption = False
cfg.episode_length_s = 1.0e6
cfg.terminations.time_out = None
cfg.terminations.base_contact = None
cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
cfg.events.add_base_mass = None
cfg.events.base_com = None
base = SceneEntityCfg("robot", body_names="base")
if args.condition == "sensors":
    cfg.events.add_base_mass = EventTermCfg(func=mdp.randomize_rigid_body_mass, mode="startup", params={
        "asset_cfg": base, "mass_distribution_params": (0.25, 0.25), "operation": "add", "distribution": "uniform"})
    cfg.events.base_com = EventTermCfg(func=mdp.randomize_rigid_body_com, mode="startup", params={
        "asset_cfg": base, "com_range": {"x": (0.011, 0.011), "y": (0.0, 0.0), "z": (0.0, 0.0)}})
elif args.condition == "stress":
    cfg.events.add_base_mass = EventTermCfg(func=mdp.randomize_rigid_body_mass, mode="startup", params={
        "asset_cfg": base, "mass_distribution_params": (1.5, 1.5), "operation": "add", "distribution": "uniform"})
if args.asset == "unitree_urdf":
    import isaaclab.sim as sim_utils

    urdf = os.path.expanduser("~/Dhruv/unitree_ros/robots/go2_description/urdf/go2_description.urdf")
    cfg.scene.robot.spawn = sim_utils.UrdfFileCfg(
        asset_path=urdf, fix_base=False, merge_fixed_joints=False, activate_contact_sensors=True,
        rigid_props=cfg.scene.robot.spawn.rigid_props, articulation_props=cfg.scene.robot.spawn.articulation_props,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)))
if pol.actuator == "ideal_pd":
    cfg.scene.robot.actuators = {"legs": IdealPDActuatorCfg(
        joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"], stiffness=pol.kp, damping=pol.kd,
        effort_limit=pol.effort_limit, effort_limit_sim=pol.effort_limit, velocity_limit_sim=30.1)}

env = gym.make(args.task, cfg=cfg, render_mode=None)
uenv = env.unwrapped
env.reset()
robot = uenv.scene["robot"]
names = list(robot.joint_names)
env_default = robot.data.default_joint_pos.torch[0].cpu().numpy().astype(np.float64)
act_scale = 0.25
cmd_term = uenv.command_manager.get_term("base_velocity")
pol.reset()


def t2n(x):
    return x.torch[0].detach().cpu().numpy().astype(np.float64)


def _qri(q, v):  # rl_sar QuatRotateInverse, q = (w, x, y, z)
    w, u = q[0], np.asarray(q[1:]); v = np.asarray(v)
    return v * (2 * w * w - 1) - np.cross(u, v) * w * 2 + u * np.dot(u, v) * 2


def imu_quat_wxyz(d):
    """Root orientation as Unitree IMU quaternion (w, x, y, z); convention checked against projected gravity."""
    q = t2n(d.root_quat_w)
    g = t2n(d.projected_gravity_b)
    best = min((q, np.roll(q, 1)), key=lambda c: np.abs(_qri(c, [0.0, 0.0, -1.0]) - g).max())  # 2.x wxyz, 3.x xyzw
    if np.abs(_qri(best, [0.0, 0.0, -1.0]) - g).max() > 0.05:  # buffers can lag one sim step after reset
        raise RuntimeError(f"cannot match root quaternion {q} to projected gravity {g}")
    return best


def shot(tag):
    if args.headless or not args.shots:
        return None
    os.makedirs(args.shots, exist_ok=True)
    path = os.path.join(args.shots, f"{args.candidate}_{args.condition}_{tag}.png")
    try:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

        capture_viewport_to_file(get_active_viewport(), path)
        for _ in range(6):
            app.update()
        return path
    except Exception as exc:  # fall back to grabbing the X display
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "x11grab", "-i", os.environ.get("DISPLAY", ":1"),
                        "-frames:v", "1", path], check=False, timeout=30)
        print("viewport capture fallback:", exc, flush=True)
        return path


trace, phases, shots = [], [], {}
fell_at, t, max_tau = None, 0.0, 0.0
def _mass():
    try:
        import warp as wp

        m = robot.root_physx_view.get_masses()
        m = wp.to_torch(m) if not isinstance(m, torch.Tensor) else m
        return round(float(m[0].sum()), 3)
    except Exception as exc:
        print("mass readout failed:", exc, flush=True)
        return None


mass = _mass()
wall0 = time.time()
with torch.inference_mode():
    for name, seconds, cmd in SCHEDULE:
        steps = int(round(seconds / 0.02))
        p0 = t2n(robot.data.root_pos_w)[:2].copy()
        yaw_prev = float(robot.data.heading_w.torch[0])
        dyaw, vx_s, wz_s, speeds = 0.0, [], [], []
        cmd_term.vel_command_b[:] = torch.tensor([cmd.vx, cmd.vy, cmd.wz])
        for k in range(steps):
            d = robot.data
            kw = {"quat_wxyz": imu_quat_wxyz(d)} if isinstance(pol, C.RlSarBridge) else {}
            tgt = pol.act(names, t2n(d.joint_pos), t2n(d.joint_vel), t2n(d.root_lin_vel_b), t2n(d.root_ang_vel_b),
                          t2n(d.projected_gravity_b), cmd, **kw)
            env.step(torch.tensor((tgt - env_default) / act_scale, dtype=torch.float32).unsqueeze(0))
            t += 0.02
            d = robot.data
            pos = t2n(d.root_pos_w)
            yaw = float(d.heading_w.torch[0])
            dyaw += (yaw - yaw_prev + math.pi) % (2 * math.pi) - math.pi
            yaw_prev = yaw
            g = t2n(d.projected_gravity_b)
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(g[2])))))
            v, w = t2n(d.root_lin_vel_b), t2n(d.root_ang_vel_b)
            tau = float(d.applied_torque.torch[0].abs().max())
            max_tau = max(max_tau, tau)
            if k >= steps // 2:
                vx_s.append(float(v[0])); wz_s.append(float(w[2]))
            speeds.append((round(k * 0.02, 2), float(np.hypot(v[0], v[1])), float(w[2])))
            if fell_at is None and (pos[2] < 0.15 or tilt > 60.0):
                fell_at = round(t, 2)
            if not args.headless:
                uenv.sim.set_camera_view([pos[0] + 1.6, pos[1] - 1.6, 0.9], [pos[0], pos[1], 0.25])
            if k % 5 == 0:
                trace.append({"t": round(t, 2), "phase": name, "pos": [round(float(x), 4) for x in pos],
                              "yaw": round(yaw, 4), "tilt": round(tilt, 2), "v_b": [round(float(x), 3) for x in v],
                              "wz": round(float(w[2]), 3), "tau_max": round(tau, 2)})
            if k == steps - 1:
                shots[name] = shot(name)
        settle = None
        if name == "stop":
            for i in range(len(speeds)):
                if all(s < 0.10 and abs(z) < 0.15 for _, s, z in speeds[i:]):
                    settle = speeds[i][0]
                    break
        disp = t2n(robot.data.root_pos_w)[:2] - p0
        phases.append({"phase": name, "cmd": [cmd.vx, cmd.vy, cmd.wz], "xy_m": round(float(np.linalg.norm(disp)), 3),
                       "heading_deg": round(math.degrees(dyaw), 1), "steady_vx": round(float(np.mean(vx_s)), 3),
                       "steady_wz": round(float(np.mean(wz_s)), 3), "settle_s": settle,
                       "height_m": trace[-1]["pos"][2]})
        print(json.dumps(phases[-1]), flush=True)

P = {p["phase"]: p for p in phases}
checks = {
    "no_fall": fell_at is None,
    "stand": P["stand"]["xy_m"] < 0.20 and abs(P["stand"]["heading_deg"]) < 15,
    "forward": abs(P["forward"]["steady_vx"] - 0.5) <= 0.10,
    "stop": P["stop"]["settle_s"] is not None and P["stop"]["settle_s"] <= 1.5,
    "left": abs(P["left"]["steady_wz"] - 0.5) <= 0.15 and P["left"]["heading_deg"] >= 69,
    "right": abs(P["right"]["steady_wz"] + 0.5) <= 0.15 and P["right"]["heading_deg"] <= -69,
}
if fell_at is not None:  # a fallen robot passes nothing after the fall
    checks = {k: (v if k == "no_fall" else False) for k, v in checks.items()}
result = {"candidate": args.candidate, "provenance": {k: str(v) for k, v in C.CANDIDATES[args.candidate].items()},
          "condition": args.condition, "seed": args.seed, "robot_mass_kg": mass,
          "runtime": (args.runtime if args.candidate.startswith("rl_sar") else "crossbot numpy runner"),
          "kp_override_diagnostic": args.kp_override, "asset": args.asset,
          "actuator": {"type": pol.actuator, "kp": pol.kp, "kd": pol.kd, "effort_limit": pol.effort_limit},
          "joint_order": list(pol.joint_order), "articulation_order": names, "fell_at_s": fell_at,
          "max_torque_nm": round(max_tau, 2), "checks": checks, "passed": all(checks.values()),
          "pass_checks": PASS_CHECKS, "phases": phases, "screenshots": shots, "headless": bool(args.headless),
          "wall_s": round(time.time() - wall0, 1)}
tag = "" if args.kp_override is None else f"_kp{args.kp_override:g}"
tag += "" if args.asset == "isaac_usd" else f"_{args.asset}"
tag += "_py" if (args.candidate.startswith("rl_sar") and args.runtime == "python") else ""
out = os.path.join(args.out, f"{args.candidate}_{args.condition}_s{args.seed}{tag}")
os.makedirs(out, exist_ok=True)
json.dump(result, open(os.path.join(out, "summary.json"), "w"), indent=2)
json.dump(trace, open(os.path.join(out, "trace.json"), "w"))
print("GO2_BENCH_JSON " + json.dumps({k: result[k] for k in ("candidate", "condition", "seed", "fell_at_s", "checks", "passed")}), flush=True)
if hasattr(pol, "close"):
    pol.close()
env.close()
app.close()
