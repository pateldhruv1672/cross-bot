"""Motion planners that generate the Memory Bridge trajectory b_t (paper: "an off-the-shelf motion controller").

Interface: estimate_steps(j_from, j_to) -> control steps (cheap, for ranking);
           plan(j_from, j_to, ctx) -> {"ok", "trajectory": [per-step list of per-arm joint arrays], "steps"}.
C_motion = number of control steps of the returned trajectory (paper: "control steps required to reach a candidate").
"""
from __future__ import annotations
import math
from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np


class LinearJointPlanner:
    """Joint-space straight line at a max per-step joint change; optional collision callback per waypoint.
    Used for tests, the replay smoke and as an explicit fallback (never silently: the result says planner=linear)."""
    def __init__(self, max_step_rad: float = 0.02, collision_fn: Optional[Callable[[List[np.ndarray]], bool]] = None):
        self.max_step, self.collision_fn = max_step_rad, collision_fn

    def estimate_steps(self, j_from, j_to) -> float:
        d = np.abs(np.concatenate(j_to) - np.concatenate(j_from))
        return float(math.ceil(d.max() / self.max_step)) if d.size else 0.0

    def plan(self, j_from, j_to, ctx=None) -> Dict[str, Any]:
        n = int(self.estimate_steps(j_from, j_to))
        traj = []
        for k in range(1, n + 1):
            f = k / n
            wp = [a + (b - a) * f for a, b in zip(j_from, j_to)]
            if self.collision_fn is not None and self.collision_fn(wp):
                return {"ok": False, "reason": "collision", "planner": "linear"}
            traj.append(wp)
        return {"ok": True, "trajectory": traj, "steps": n, "planner": "linear"}


class CuroboServicePlanner:
    """Bimanual xArm-7 station: crossbot.datagen.curobo_service through its stdlib client (protocol calls only).
    The service plans to a POSE, so the joint target is converted with its `fk` op and each moving arm is planned in
    turn with the other arm as an obstacle (same as the experts). The executed end configuration is the planner's,
    which may differ from the sampled joints (DEVIATIONS.md D-MP-1); the bridge reports the realised state."""
    SIDES = ("left", "right")

    def __init__(self, host: str = "127.0.0.1", port: int = 18735, control_hz: float = 15.0, joint_vel_rad_s: float = 0.6,
                 move_tol_rad: float = 1e-3, client=None):
        self.host, self.port, self.hz, self.vel, self.tol = host, port, control_hz, joint_vel_rad_s, move_tol_rad
        self._c = client

    @property
    def client(self):
        if self._c is None:
            from crossbot.datagen.planner_client import Planner
            self._c = Planner(port=self.port, host=self.host)
        return self._c

    def estimate_steps(self, j_from, j_to) -> float:
        d = max(float(np.abs(np.asarray(b) - np.asarray(a)).max()) for a, b in zip(j_from, j_to))
        return math.ceil(d / self.vel * self.hz)

    def plan(self, j_from, j_to, ctx=None) -> Dict[str, Any]:
        ctx = ctx or {}; obstacles = ctx.get("obstacles", [])
        cur = [np.asarray(j, float) for j in j_from]; segs = []
        for ai, side in enumerate(self.SIDES):
            if float(np.abs(np.asarray(j_to[ai]) - cur[ai]).max()) < self.tol:
                continue
            other = 1 - ai
            goal = self.client.fk(side=side, q=list(map(float, j_to[ai])))
            other_sph = self.client.spheres(side=self.SIDES[other], q=list(map(float, cur[other])))
            r = self.client.plan_pose(side=side, q_start=list(map(float, cur[ai])), goal=goal, obstacles=obstacles,
                                      other_spheres=other_sph.get("spheres") if isinstance(other_sph, dict) else other_sph,
                                      attach=ctx.get("attach", {}).get(side))
            if not r.get("success"):
                return {"ok": False, "reason": f"{side}: {r.get('status') or r.get('error')}", "planner": "curobo_service"}
            q = np.asarray(r["traj"]["q"], float); dt = float(r["traj"].get("dt", 1 / 60))
            stride = max(1, int(round(1.0 / (dt * self.hz))))
            for row in list(q[::stride]) + [q[-1]]:
                wp = [c.copy() for c in cur]; wp[ai] = row; segs.append(wp)
            cur[ai] = q[-1]
        return {"ok": True, "trajectory": segs, "steps": len(segs), "planner": "curobo_service", "final": cur}


class OGCuroboPlanner:
    """BEHAVIOR / OmniGibson: the simulator's own cuRobo motion generator (omnigibson.action_primitives.curobo).
    Targets are end-effector poses taken from the candidate state s~ (bank states carry EE poses from proprioception).
    Created lazily inside the `behavior` env; not importable elsewhere."""
    def __init__(self, robot, env=None, control_hz: float = 30.0, joint_vel_rad_s: float = 0.6, batch_size: int = 1):
        self.robot, self.env, self.hz, self.vel = robot, env, control_hz, joint_vel_rad_s
        from omnigibson.action_primitives.curobo import CuRoboMotionGenerator
        self.mg = CuRoboMotionGenerator(robot=robot, batch_size=batch_size)

    def estimate_steps(self, j_from, j_to) -> float:
        d = max(float(np.abs(np.asarray(b) - np.asarray(a)).max()) for a, b in zip(j_from, j_to))
        return math.ceil(d / self.vel * self.hz)

    def plan(self, j_from, j_to, ctx=None) -> Dict[str, Any]:
        """ctx["target_raw"] = candidate s~ ([p_L q_L(wxyz) p_R q_R ...], robot-base frame as in BEHAVIOR proprio)."""
        import torch as th
        ctx = ctx or {}; s = np.asarray(ctx["target_raw"], float)
        tp, tq = {}, {}
        for i, arm in enumerate(self.robot.arm_names):
            link = self.robot.eef_link_names[arm]; blk = s[7 * i:7 * i + 7]
            tp[link] = th.as_tensor(blk[:3], dtype=th.float32)
            tq[link] = th.as_tensor([blk[4], blk[5], blk[6], blk[3]], dtype=th.float32)      # wxyz -> xyzw
        succ, paths = self.mg.compute_trajectories(target_pos=tp, target_quat=tq, is_local=True,
                                                   max_attempts=int(ctx.get("max_attempts", 5)), timeout=float(ctx.get("timeout", 2.0)),
                                                   return_full_result=False)
        if not bool(succ[0]):
            return {"ok": False, "reason": "curobo_failed", "planner": "og_curobo"}
        q = self.mg.path_to_joint_trajectory(paths[0]).cpu().numpy()
        return {"ok": True, "trajectory": [[row] for row in q], "steps": len(q), "planner": "og_curobo", "joint_space": "full"}


def make_planner(cfg: Dict[str, Any], **kw):
    kind = cfg.get("kind", "linear")
    if kind == "linear":
        return LinearJointPlanner(cfg.get("max_step_rad", 0.02))
    if kind == "curobo_service":
        return CuroboServicePlanner(cfg.get("host", "127.0.0.1"), int(cfg.get("port", 18735)), float(cfg.get("control_hz", 15)),
                                    float(cfg.get("joint_vel_rad_s", 0.6)))
    if kind == "og_curobo":
        return OGCuroboPlanner(kw["robot"], kw.get("env"), float(cfg.get("control_hz", 30)), float(cfg.get("joint_vel_rad_s", 0.6)))
    raise ValueError(f"unknown planner kind {kind}")
