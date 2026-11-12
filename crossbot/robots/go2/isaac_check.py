"""Physics check of the Go2 SIMULATION SURROGATE (Isaac Lab flat velocity policy) inside the real Isaac Lab task.

Results describe the surrogate in simulation only, not the stock controller of the physical Go2.

Builds Isaac Lab's own ``Isaac-Velocity-Flat-Unitree-Go2-Play-v0`` environment (Isaac Lab 3.0.0-beta2.patch1,
PhysX, UNITREE_GO2_CFG with the DCMotor actuator, physics 200 Hz, decimation 4 -> policy 50 Hz, flat plane and
materials exactly as in training). The velocity command is fixed per phase (no resampling, no heading control,
terminations off so a fall is measured instead of reset). Actions come from the NumPy runner in
``crossbot.robots.go2.locomotion`` using an observation assembled by that runner from raw articulation state,
and every step that observation is compared with the one Isaac Lab's observation manager produced, and the
runner's joint targets with the action term's processed targets. This checks obs layout, joint order and
action scaling against the training code, not against our own assumptions.

Default schedule: stand 5 s, vx 0.5 m/s for 5 s, yaw rate 0.5 rad/s for 4 s.
Visible Isaac Sim window by default via run_isaac_check.sh (adds --viz kit); --headless for numeric-only runs;
--hold keeps the robot standing in the window afterwards. See docs/ROBOT_GO2.md.
"""
import argparse
import json
import math
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Go2 flat velocity policy check in Isaac Lab")
parser.add_argument("--out", default=os.path.expanduser("~/Dhruv/xarm_bimanual/runs/go2_check"))
parser.add_argument("--weights", default=None, help="go2_flat_policy.npz (default ~/Dhruv/policies/go2)")
parser.add_argument("--task", default="Isaac-Velocity-Flat-Unitree-Go2-Play-v0")
parser.add_argument("--actuator", choices=["task", "usd"], default="task",
                    help="task: actuator exactly as the Isaac Lab task config (23.5 N m all joints); "
                         "usd: hip/thigh 23.7 N m 30.1 rad/s, calf 45.43 N m 15.70 rad/s (go2.usd limits, Isaac Lab 3.0.0 final)")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--hold", action="store_true", help="after the schedule keep standing (zero command) until the window is closed")
parser.add_argument("--sim-device", default="cpu", help="PhysX device: cpu or cuda:0 (training used GPU PhysX)")
parser.add_argument("--no-mass-randomization", action="store_true", help="disable the task's startup base-mass event")
parser.add_argument("--schedule", default="stand:5:0:0:0,walk:5:0.5:0:0,turn:4:0:0:0.5",
                    help="comma list of name:seconds:vx:vy:wz")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401  (registers the tasks)
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from crossbot.robots.go2.locomotion import Go2FlatVelocityPolicy, VelocityCommand  # noqa: E402

policy = Go2FlatVelocityPolicy(args.weights)

cfg = parse_env_cfg(args.task, device=args.sim_device, num_envs=1)
cfg.seed = args.seed
cfg.commands.base_velocity.heading_command = False
cfg.commands.base_velocity.rel_standing_envs = 0.0
cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
cfg.commands.base_velocity.debug_vis = not args.headless
cfg.observations.policy.enable_corruption = False
cfg.episode_length_s = 1.0e6
cfg.terminations.time_out = None
cfg.terminations.base_contact = None
cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
assert abs(cfg.sim.dt - policy.physics_dt) < 1e-12 and cfg.decimation == policy.decimation, "rate mismatch"

from pxr import Usd, UsdPhysics  # noqa: E402

usd_limits = {}
try:
    stage = Usd.Stage.Open(cfg.scene.robot.spawn.usd_path)
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint):
            drive = UsdPhysics.DriveAPI.Get(prim, "angular")
            mf = drive.GetMaxForceAttr().Get() if drive else None
            mv = prim.GetAttribute("physxJoint:maxJointVelocity").Get()
            usd_limits[prim.GetName()] = {"drive_max_force": mf, "max_joint_velocity_deg_s": mv}
except Exception as exc:  # the asset is remote; report instead of failing the physics check
    usd_limits = {"error": repr(exc)}
print("go2.usd joint limits:", json.dumps(usd_limits), flush=True)

if args.actuator == "usd":
    from isaaclab.actuators import DCMotorCfg

    base = cfg.scene.robot.actuators["base_legs"]
    cfg.scene.robot.actuators = {
        "hip_thigh": DCMotorCfg(joint_names_expr=[".*_hip_joint", ".*_thigh_joint"], effort_limit=23.7,
                                saturation_effort=23.7, velocity_limit=30.1, stiffness=base.stiffness,
                                damping=base.damping, friction=0.0),
        "calf": DCMotorCfg(joint_names_expr=[".*_calf_joint"], effort_limit=45.43, saturation_effort=45.43,
                           velocity_limit=15.70, stiffness=base.stiffness, damping=base.damping, friction=0.0),
    }
if args.no_mass_randomization:
    cfg.events.add_base_mass = None

env = gym.make(args.task, cfg=cfg, render_mode=None)
uenv = env.unwrapped
obs, _ = env.reset()
robot = uenv.scene["robot"]
cmd_term = uenv.command_manager.get_term("base_velocity")
act_term = uenv.action_manager.get_term("joint_pos")
names = list(robot.joint_names)
order_matches = names == list(policy.joint_names)
print("articulation joint order:", names)
print("descriptor policy order matches articulation:", order_matches)
print("action term joints:", list(act_term._joint_names) if hasattr(act_term, "_joint_names") else "n/a")
policy.reset()

phases = []
for item in args.schedule.split(","):
    n, s, vx, vy, wz = item.split(":")
    phases.append((n, float(s), VelocityCommand(float(vx), float(vy), float(wz))))


def t2n(x):
    return x.torch[0].detach().cpu().numpy().astype(np.float64)


TERMS = {"base_lin_vel": slice(0, 3), "base_ang_vel": slice(3, 6), "projected_gravity": slice(6, 9),
         "velocity_commands": slice(9, 12), "joint_pos_rel": slice(12, 24), "joint_vel_rel": slice(24, 36),
         "last_action": slice(36, 48)}
term_err = {k: 0.0 for k in TERMS}
trace, summary = [], []
obs_err_max, tgt_err_max = 0.0, 0.0
fell_at = None
t = 0.0
wall0 = time.time()
with torch.inference_mode():
    for name, seconds, cmd in phases:
        steps = int(round(seconds / policy.policy_dt))
        p0 = t2n(robot.data.root_pos_w).copy()
        yaw_prev = float(robot.data.heading_w.torch[0])
        dyaw = 0.0
        heights, vxs, vys, wzs, tilts = [], [], [], [], []
        cmd_term.vel_command_b[:] = torch.tensor([cmd.vx, cmd.vy, cmd.wz], dtype=torch.float32, device=uenv.device)
        for k in range(steps):
            d = robot.data
            q, qd = t2n(d.joint_pos), t2n(d.joint_vel)
            my_obs = policy.build_observation(t2n(d.root_lin_vel_b), t2n(d.root_ang_vel_b), t2n(d.projected_gravity_b),
                                              cmd, q, qd)
            if k > 0:  # the env observation was built before this phase's command was set
                diff = np.abs(my_obs - obs["policy"][0].cpu().numpy())
                obs_err_max = max(obs_err_max, float(diff.max()))
                for term, sl in TERMS.items():
                    term_err[term] = max(term_err[term], float(diff[sl].max()))
            targets = policy.step_by_name(names, q, qd, t2n(d.root_lin_vel_b), t2n(d.root_ang_vel_b),
                                          t2n(d.projected_gravity_b), cmd)
            action = torch.tensor(policy.last_action, dtype=torch.float32, device=uenv.device).unsqueeze(0)
            obs, _, _, _, _ = env.step(action)
            tgt_err_max = max(tgt_err_max, float(np.abs(act_term.processed_actions[0].cpu().numpy() - targets).max()))
            t += policy.policy_dt
            d = robot.data
            pos = t2n(d.root_pos_w)
            yaw = float(d.heading_w.torch[0])
            dyaw += (yaw - yaw_prev + math.pi) % (2 * math.pi) - math.pi
            yaw_prev = yaw
            g = t2n(d.projected_gravity_b)
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(g[2])))))
            v, w = t2n(d.root_lin_vel_b), t2n(d.root_ang_vel_b)
            if k >= steps // 2:
                vxs.append(float(v[0])); vys.append(float(v[1])); wzs.append(float(w[2]))
            heights.append(float(pos[2])); tilts.append(tilt)
            if fell_at is None and (pos[2] < 0.15 or tilt > 60.0):
                fell_at = round(t, 3)
            trace.append({"t": round(t, 3), "phase": name, "cmd": [cmd.vx, cmd.vy, cmd.wz],
                          "pos": [round(float(x), 4) for x in pos], "yaw": round(yaw, 4), "tilt_deg": round(tilt, 2),
                          "v_b": [round(float(x), 4) for x in v], "wz": round(float(w[2]), 4),
                          "max_abs_torque": round(float(robot.data.applied_torque.torch[0].abs().max()), 3)})
        p1 = t2n(robot.data.root_pos_w)
        disp = p1[:2] - p0[:2]
        d = robot.data
        end_state = {"joint_names": names, "joint_pos": t2n(d.joint_pos).tolist(), "joint_vel": t2n(d.joint_vel).tolist(),
                     "base_lin_vel_b": t2n(d.root_lin_vel_b).tolist(), "base_ang_vel_b": t2n(d.root_ang_vel_b).tolist(),
                     "projected_gravity_b": t2n(d.projected_gravity_b).tolist(), "command": [cmd.vx, cmd.vy, cmd.wz],
                     "last_action_policy_order": policy.last_action.tolist(),
                     "last_target": targets.tolist()}
        summary.append({
            "phase": name, "seconds": seconds, "cmd": [cmd.vx, cmd.vy, cmd.wz],
            "xy_displacement_m": round(float(np.linalg.norm(disp)), 4), "displacement_xy_w": [round(float(x), 4) for x in disp],
            "heading_change_deg": round(math.degrees(dyaw), 2),
            "base_height_mean_m": round(float(np.mean(heights)), 4), "base_height_min_m": round(float(np.min(heights)), 4),
            "tilt_max_deg": round(float(np.max(tilts)), 2),
            "steady_vx_mean": round(float(np.mean(vxs)), 4), "steady_vy_mean": round(float(np.mean(vys)), 4),
            "steady_wz_mean": round(float(np.mean(wzs)), 4),
            "end_state": end_state,
        })
        print(json.dumps({k: v for k, v in summary[-1].items() if k != "end_state"}), flush=True)

result = {"task": args.task, "seed": args.seed, "sim_device": args.sim_device, "actuator": args.actuator, "mass_randomization": not args.no_mass_randomization,
          "base_mass_kg": float(robot.data.default_mass.torch[0].sum()) if hasattr(robot.data, "default_mass") else None,
          "usd_joint_limits": usd_limits, "articulation_joint_names": names, "descriptor_order_matches": order_matches,
          "physics_dt": float(cfg.sim.dt), "decimation": int(cfg.decimation), "headless": bool(args.headless),
          "obs_max_abs_diff_vs_isaaclab": obs_err_max, "obs_max_abs_diff_by_term": term_err, "target_max_abs_diff_vs_action_term": tgt_err_max,
          "fell_at_s": fell_at, "falls": int(fell_at is not None), "sim_seconds": round(t, 3),
          "wall_seconds": round(time.time() - wall0, 2), "phases": summary}
os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, "summary.json"), "w") as f:
    json.dump(result, f, indent=2)
with open(os.path.join(args.out, "trace.json"), "w") as f:
    json.dump(trace, f)
print("GO2_CHECK_JSON " + json.dumps({**result, "phases": [{k: v for k, v in p.items() if k != "end_state"} for p in summary]}), flush=True)
if args.hold and not args.headless:
    print("holding: zero command until the Isaac Sim window is closed", flush=True)
    stop = VelocityCommand()
    cmd_term.vel_command_b[:] = 0.0
    with torch.inference_mode():
        while app.is_running():
            d = robot.data
            policy.step_by_name(names, t2n(d.joint_pos), t2n(d.joint_vel), t2n(d.root_lin_vel_b), t2n(d.root_ang_vel_b),
                                t2n(d.projected_gravity_b), stop)
            env.step(torch.tensor(policy.last_action, dtype=torch.float32, device=uenv.device).unsqueeze(0))
env.close()
app.close()
