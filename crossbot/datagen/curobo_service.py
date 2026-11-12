"""cuRobo motion-planning service for the bimanual xArm-7 station (runs in the isolated cuRobo env, ~/Dhruv/envs/curobo).

One cuRobo MotionPlanner (configs/curobo/xarm7_gripper_planning.yml: one xArm-7 + gripper, 119 fitted spheres) serves
both arms: every request names the arm, and the world (station-frame obstacles + the OTHER arm's collision spheres at its
current joints) is transformed into that arm's base frame (bases from setup.json) before planning. Planning one arm at a
time with the other arm as an obstacle matches how the experts run (handovers are sequential).

Protocol: multiprocessing.connection over TCP 127.0.0.1:<port> with an authkey; requests are dicts {"op": ..., ...}
containing only lists / floats / str, replies the same. Ops: ping, fk, spheres, ik, plan_pose, plan_grasp, plan_waypoints.

    ~/Dhruv/envs/curobo/bin/python -m crossbot.datagen.curobo_service --port 18733      (inside a memory cap)
"""
from __future__ import annotations
import argparse, json, math, os, time, traceback
from multiprocessing.connection import Listener
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs/curobo/xarm7_gripper_planning.yml"
AUTH = b"crossbot-datagen"
PAD = 0.005          # world-obstacle inflation per side (m): covers the <= 3 mm sphere-fit gaps plus margin


ATTACHED_LINK = "attached_object"
ATTACH_SLOTS_DEFAULT = 16      # configs/curobo/xarm7_gripper_planning.yml extra_links.attached_object sphere slots


def attach_sphere_budgets(slots: int) -> List[int]:
    """Sphere counts to request, largest first. cuRobo's automatic fit (num_spheres=None) sized a 6x6x15 cm held box at
    17-56 spheres and the D00864 cup/lid boxes similarly, more than the attached_object link's slots, and update() then
    raises (fallback round-6 GPU check; reviewer rerun). Requesting at most `slots` keeps attachment possible; smaller
    budgets are retried only if a fit still overflows."""
    slots = max(1, int(slots))
    out = []
    for n in (slots, (3 * slots) // 4, slots // 2, 4):
        if 1 <= n <= slots and n not in out:
            out.append(n)
    return out


def attach_capped(manager, joint_state, name: str, link_name: str = ATTACHED_LINK, frame_pose=None) -> Dict:
    """attach_from_scene with num_spheres bounded by the link's slots. A failed fit leaves the manager unchanged
    (cuRobo checks the slot count before disabling the obstacle), so the next budget can be tried; if none fits the
    request fails closed with the last error.

    frame_pose: cuRobo Pose of the frame the fitted spheres are expressed in (the planning frame: fit_spheres builds the
    mesh at the obstacle's scene pose). cuRobo 0.9 writes the fitted centres UNCHANGED as link-local coordinates when
    world_objects_pose_offset is None; that put the held object's spheres ~0.5 m away from the gripper (lid_v14 probe:
    under the table, so every carry with the lid attached was unplannable; earlier carries checked misplaced spheres)."""
    try:
        slots = int(manager.kinematics_params.get_sphere_index_from_link_name(link_name).shape[0])
    except Exception:
        slots = ATTACH_SLOTS_DEFAULT
    errors = []
    for n in attach_sphere_budgets(slots):
        try:
            if frame_pose is None:
                manager.attach_from_scene(joint_state, [name], link_name=link_name, num_spheres=n)
            else:
                manager.attach_from_scene(joint_state, [name], link_name=link_name, num_spheres=n, world_objects_pose_offset=frame_pose)
        except Exception as ex:          # noqa: BLE001 (cuRobo raises a plain ValueError/RuntimeError via log_and_raise)
            errors.append(f"{n}: {ex}")
            continue
        fit = getattr(manager, "_last_fit_result", None)
        return {"slots": slots, "requested": n, "fitted": int(getattr(fit, "num_spheres", n) or n), "retries": len(errors)}
    raise RuntimeError(f"attached object {name!r}: no sphere fit within {slots} slots: " + " | ".join(errors[-2:]))


def box_sdf(p, box, pad=0.0) -> float:
    """Signed distance from point p to an (optionally padded) oriented box {pos, dims, quat wxyz} (world frame)."""
    T = T_from(box["pos"], box.get("quat", [1, 0, 0, 0])); q = np.linalg.inv(T) @ np.r_[np.asarray(p, float), 1.0]
    h = np.asarray(box["dims"], float) / 2 + pad; d = np.abs(q[:3]) - h
    return float(np.linalg.norm(np.maximum(d, 0)) + min(max(d[0], d[1], d[2]), 0.0))


def held_clearance(spheres0, tool_poses, obstacles, pad=PAD):
    """Min over the path of (padded box distance - radius) for the held-object spheres carried rigidly with the tool.
    spheres0: world spheres at tool_poses[0]; tool_poses: 4x4 world tool transforms along the path."""
    S0 = np.asarray(spheres0, float); T0i = np.linalg.inv(tool_poses[0]); best = (float("inf"), None, -1)
    for k, T in enumerate(tool_poses):
        M = T @ T0i; P = (M[:3, :3] @ S0[:, :3].T).T + M[:3, 3]
        for b in obstacles:
            if b.get("name") in ("carried", "grasp_target"):
                continue
            d = min(box_sdf(p, b, pad * float(b.get("pad_scale", 1.0))) - r for p, r in zip(P, S0[:, 3]))
            if d < best[0]:
                best = (d, b.get("name"), k)
    return {"min_m": best[0], "obstacle": best[1], "index": best[2]}


def attach_explicit(manager, joint_state, name: str, spheres_planning, link_name: str = ATTACHED_LINK, frame_pose=None) -> Dict:
    """Attach caller-supplied spheres (planning frame, [x, y, z, r]) instead of fitting the scene obstacle: e.g. the held
    D00864 cup modelled from its measured profile (crossbot.datagen.held_spheres). Same contract as attach(): the named
    obstacle is disabled in the world while attached; more spheres than slots fails closed."""
    import torch
    try:
        slots = int(manager.kinematics_params.get_sphere_index_from_link_name(link_name).shape[0])
    except Exception:
        slots = ATTACH_SLOTS_DEFAULT
    S = [list(map(float, s)) for s in spheres_planning]
    if not S or len(S) > slots:
        raise RuntimeError(f"explicit attach: {len(S)} spheres for {slots} slots")
    dev = joint_state.position.device if hasattr(joint_state, "position") else "cuda"
    t = torch.tensor(S, dtype=torch.float32, device=dev)
    manager.update(t, joint_state, link_name, frame_pose)
    sc = getattr(manager, "_scene_collision", None)
    if sc is not None:
        sc.enable_obstacle(name, enable=False, env_idx=0)
        manager._disabled_obstacle_names = [name]; manager._disabled_num_envs = 1
    return {"slots": slots, "requested": len(S), "fitted": len(S), "retries": 0, "model": "explicit"}


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def R_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2; return np.array([s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = [0.0] * 4; q[0] = (R[k, j] - R[j, k]) / s; q[1 + i] = s / 4; q[1 + j] = (R[j, i] + R[i, j]) / s; q[1 + k] = (R[k, i] + R[i, k]) / s
    return np.array(q)


def T_from(pos, quat):
    T = np.eye(4); T[:3, :3] = quat_to_R(quat); T[:3, 3] = pos; return T


def arm_bases(setup: Dict) -> Dict[str, np.ndarray]:
    """Base frames from setup.json; CROSSBOT_ARM_BASE_X="xl,xr" overrides x for spacing proposals (same as randomize)."""
    top = float(setup["table"]["top_height"]); out = {}
    bx = os.environ.get("CROSSBOT_ARM_BASE_X"); ov = dict(zip(("left", "right"), (float(v) for v in bx.split(",")))) if bx else {}
    for s, a in setup["arms"].items():
        yaw = math.radians(float(a["yaw_deg"])); x = ov.get(s, a["base_xy"][0])
        out[s] = T_from([x, a["base_xy"][1], top + float(a.get("pedestal_height", 0.0))], [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    return out


class PlannerService:
    def __init__(self, interpolation_dt: float = 1.0 / 60.0, self_collision_check: bool = True):
        import torch
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import JointState
        self.torch, self.JointState = torch, JointState
        from crossbot.datagen.randomize import load_setup
        setup = load_setup(ROOT)                       # setup.json or CROSSBOT_SETUP (base-spacing variants)
        self.base = arm_bases(setup); self.base_inv = {s: np.linalg.inv(T) for s, T in self.base.items()}
        empty = {"cuboid": {"_dummy": {"dims": [0.01, 0.01, 0.01], "pose": [5.0, 5.0, -5.0, 1, 0, 0, 0]}}}
        cfg = MotionPlannerCfg.create(robot=str(CFG), scene_model=empty, collision_cache={"cuboid": 160, "mesh": 4}, self_collision_check=self_collision_check,
                                      max_goalset=16, interpolation_dt=interpolation_dt, graph_planner_algorithm="rrt",
                                      position_tolerance=0.004, orientation_tolerance=0.03)
        self.mp = MotionPlanner(cfg)
        t = time.time(); self.mp.warmup(enable_graph=True, num_warmup_iterations=3); self.warmup_s = time.time() - t
        # link_base is bolted to the table top: its fitted spheres (+ the 6 mm buffer) always touch the table slab, which
        # would make every start state "in collision". It never moves, so drop it from world collision (self-collision
        # with the rest of the arm is unaffected).
        self.mp.disable_link_collision(["link_base"])
        self._attached = False
        self.joint_names = list(self.mp.joint_names)
        self.dof = len(self.joint_names)

    # ---------------------------------------------------------------- helpers
    def _js(self, q7):
        q = self.torch.zeros(1, self.dof, device="cuda"); q[0, :7] = self.torch.tensor(q7[:7], dtype=self.torch.float32)
        return self.JointState.from_position(q, joint_names=self.joint_names)

    def _fk(self, q7):
        st = self.mp.compute_kinematics(self._js(q7))
        p = st.tool_poses.get_link_pose("link_tcp")
        sph = st.robot_spheres.reshape(-1, 4).cpu().numpy() if getattr(st, "robot_spheres", None) is not None else np.zeros((0, 4))
        return p.position.reshape(3).cpu().numpy(), p.quaternion.reshape(4).cpu().numpy(), sph

    def fk(self, side, q):
        p, qu, _ = self._fk(q); T = self.base[side] @ T_from(p, qu)
        return {"pos": T[:3, 3].tolist(), "quat": R_to_quat(T[:3, :3]).tolist()}

    def spheres(self, side, q):
        """Robot spheres of `side` at q, for use as the OTHER arm's obstacles. Both arms share one kinematic model, so a
        live attachment (held cup/lid of the planning arm) would otherwise appear as phantom spheres at this arm's TCP."""
        _, _, sph = self._fk(q)
        try:
            idx = self.mp.attachment_manager.kinematics_params.get_sphere_index_from_link_name(ATTACHED_LINK).cpu().numpy()
            keep = np.ones(len(sph), bool); keep[idx] = False; sph = sph[keep]
        except Exception:
            pass
        sph = sph[sph[:, 3] > 0]
        w = (self.base[side][:3, :3] @ sph[:, :3].T).T + self.base[side][:3, 3]
        return np.c_[w, sph[:, 3]].tolist()

    def _scene(self, side, obstacles: List[Dict], other_spheres: Optional[List] = None):
        """World-frame cuboids + other-arm spheres -> SceneCfg in `side`'s base frame."""
        from curobo._src.geom.types import Cuboid, SceneCfg
        Tb = self.base_inv[side]; cub = []
        for o in obstacles:
            T = Tb @ T_from(o["pos"], o.get("quat", [1, 0, 0, 0]))
            cub.append(Cuboid(name=o["name"], dims=[float(v) + 2 * PAD * float(o.get("pad_scale", 1.0)) for v in o["dims"]], pose=T[:3, 3].tolist() + R_to_quat(T[:3, :3]).tolist()))
        for i, (x, y, z, r) in enumerate(other_spheres or []):
            p = (Tb @ np.array([x, y, z, 1.0]))[:3]
            s = 1.6 * r                                   # cube between inscribed (2r/sqrt3) and circumscribed (2r): covers the sphere core
            cub.append(Cuboid(name=f"other_arm_{i}", dims=[s, s, s], pose=p.tolist() + [1, 0, 0, 0]))
        if not cub:
            cub.append(Cuboid(name="_dummy", dims=[0.01] * 3, pose=[5, 5, -5, 1, 0, 0, 0]))
        return SceneCfg(cuboid=cub)

    def _goal(self, side, poses):
        from curobo.types import GoalToolPose
        P = []; Q = []
        for pz in poses:
            T = self.base_inv[side] @ T_from(pz["pos"], pz["quat"]); P.append(T[:3, 3]); Q.append(R_to_quat(T[:3, :3]))
        n = len(P)
        pos = self.torch.tensor(np.array(P), dtype=self.torch.float32, device="cuda").reshape(1, 1, 1, n, 3)
        quat = self.torch.tensor(np.array(Q), dtype=self.torch.float32, device="cuda").reshape(1, 1, 1, n, 4)
        return GoalToolPose(tool_frames=self.mp.tool_frames, position=pos, quaternion=quat)

    def _traj(self, traj, last=None):
        if traj is None:
            return None
        pos = traj.position
        while pos.ndim > 2:
            pos = pos[0]
        n = int(last.reshape(-1)[0].item()) if last is not None else pos.shape[0]
        n = n if n > 0 else pos.shape[0]
        dt = float(traj.dt.reshape(-1)[0].item()) if getattr(traj, "dt", None) is not None else 1 / 60
        return {"dt": dt, "q": pos[:n, :7].cpu().numpy().round(6).tolist()}

    def _planning_frame_pose(self):
        """Identity Pose = the arm's planning (base) frame, in which the scene and so the fitted spheres are expressed."""
        try:
            from curobo.types import Pose
        except ImportError:                       # cuRobo 0.9 layout
            from curobo._src.types.pose import Pose
        t = self.torch
        return Pose(position=t.zeros(1, 3, device="cuda"), quaternion=t.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda"))

    def _prep(self, side, obstacles, other_spheres, attach: Optional[Dict], q_start):
        if self._attached:                       # detach BEFORE swapping the world: detach re-enables the named obstacle
            try:
                self.mp.attachment_manager.detach()
            except Exception:
                pass
            self._attached = False
        self.mp.update_world(self._scene(side, obstacles + ([attach["box"]] if attach else []), other_spheres))
        if attach:     # carried object: obstacle by name -> spheres on attached_object at the current joints
            if attach.get("spheres"):            # caller's model (world frame) -> planning frame of this arm
                Tb = self.base_inv[side]; S = [(Tb @ np.r_[s[:3], 1.0])[:3].tolist() + [float(s[3])] for s in attach["spheres"]]
                self.last_attach = attach_explicit(self.mp.attachment_manager, self._js(q_start), attach["box"]["name"], S, frame_pose=self._planning_frame_pose())
            else:
                self.last_attach = attach_capped(self.mp.attachment_manager, self._js(q_start), attach["box"]["name"], frame_pose=self._planning_frame_pose())
            self._attached = True
        self._held_S0 = self._attached_world(side, q_start) if attach else np.zeros((0, 4))     # for _held_gate

    # ---------------------------------------------------------------- ops
    def plan_pose(self, side, q_start, goal, obstacles, other_spheres=None, attach=None, max_attempts=8, upright=None):
        self._prep(side, obstacles, other_spheres, attach, q_start)
        r = self.mp.plan_pose(self._goal(side, [goal]), self._js(q_start), max_attempts=max_attempts)
        ok = r is not None and bool(r.success.any())
        out = {"success": ok, "status": str(getattr(r, "status", None)) if r is not None else "none"}
        if attach:
            out["attach_info"] = getattr(self, "last_attach", None)
        if ok:
            out["traj"] = self._traj(r.get_interpolated_plan(), getattr(r, "path_buffer_last_tstep", None))
            self._held_gate(side, out, attach, obstacles, q_start)
            self._upright(side, out, upright)
        return out

    def _held_gate(self, side, out, attach, obstacles, q_start):
        """cuRobo's waypoint planner returned success for targets 20 mm inside the machine body / 30 mm inside the drip
        tray with the cup attached (offline probe, docs section 8): check the held object's spheres along the plan against
        the padded world boxes ourselves and refuse penetration."""
        if not attach or not out.get("success") or not out.get("traj"):
            return
        S0 = getattr(self, "_held_S0", np.zeros((0, 4)))
        if not len(S0):
            out["held_clearance_mm"] = None; out["held_clearance_note"] = "no attached spheres at plan start"; return
        q = out["traj"]["q"]; idx = list(range(0, len(q), 2)) + [len(q) - 1]
        Ts = [T_from(*(lambda f: (f["pos"], f["quat"]))(self.fk(side, q[i]))) for i in [0] + idx]
        Ts[0] = T_from(*(lambda f: (f["pos"], f["quat"]))(self.fk(side, q_start)))
        c = held_clearance(S0, Ts, obstacles)
        out["held_clearance_mm"] = round(c["min_m"] * 1000, 2); out["held_clearance_obstacle"] = c["obstacle"]
        if c["min_m"] < 0.0:
            out["success"] = False; out["status"] = f"held_clearance_violation {c['min_m']*1000:.1f} mm ({c['obstacle']})"; out["rejected_traj"] = out.pop("traj")

    def _attached_world(self, side, q):
        idx = self.mp.attachment_manager.kinematics_params.get_sphere_index_from_link_name(ATTACHED_LINK).cpu().numpy()
        _, _, sph = self._fk(q); s = sph[idx]; s = s[s[:, 3] > 0]
        Tb = self.base[side]; return np.c_[(Tb[:3, :3] @ s[:, :3].T).T + Tb[:3, 3], s[:, 3]] if len(s) else np.zeros((0, 4))

    def _upright(self, side, out, upright):
        """Held-object tilt along the planned path (FK at every 2nd sample): the object's up axis is constant in the tool
        frame while held. cuRobo 0.9 has no path orientation cost, so the plan is checked and refused here."""
        if not upright or not out.get("success") or not out.get("traj"):
            return
        from crossbot.datagen.held_spheres import tilt_deg_from_tool
        q = out["traj"]["q"]; tilts = [tilt_deg_from_tool(self.fk(side, q[i])["quat"], upright["axis_tool"]) for i in range(0, len(q), 2)]
        tilts.append(tilt_deg_from_tool(self.fk(side, q[-1])["quat"], upright["axis_tool"]))
        out["max_tilt_deg"] = float(max(tilts))
        if out["max_tilt_deg"] > float(upright.get("max_tilt_deg", 15.0)):
            out["success"] = False; out["status"] = f"upright_violation max_tilt {out['max_tilt_deg']:.1f} deg"; out["rejected_traj"] = out.pop("traj")

    def plan_waypoints(self, side, q_start, waypoints, obstacles, other_spheres=None, attach=None, disable_contact=True,
                       path_tol=(0.01, math.radians(8)), final_tol=(0.004, math.radians(3)), upright=None):
        """Straight Cartesian segment(s) (approach / press / retreat), optionally with finger links allowed to touch."""
        self._prep(side, obstacles, other_spheres, attach, q_start)
        contact = list(self.mp.kinematics.config.kinematics_config.grasp_contact_link_names or [])
        if attach:
            # attached_object is listed as a grasp-contact link in the robot config, so disabling the finger contacts also
            # switched off the held object's collision: every slide/align/seat with an attached object was planned
            # without checking it (offline probe: targets 20 mm inside the machine body "succeeded"). Keep it on.
            contact = [c for c in contact if c != ATTACHED_LINK]
        if disable_contact: self.mp.disable_link_collision(contact)
        try:
            r = self.mp.plan_pose_waypoints(self._goal_waypoints(side, waypoints), self._js(q_start), path_tolerance=tuple(path_tol), final_tolerance=tuple(final_tol))
        finally:
            if disable_contact: self.mp.enable_link_collision(contact); self.mp.disable_link_collision(["link_base"])
        ok = r is not None and bool(r.success.any())
        out = {"success": ok, "status": str(getattr(r, "status", None)) if r is not None else "none"}
        if attach:
            out["attach_info"] = getattr(self, "last_attach", None)
        if ok:
            out["traj"] = self._traj(r.get_interpolated_plan(), getattr(r, "path_buffer_last_tstep", None))
            self._held_gate(side, out, attach, obstacles, q_start)
            self._upright(side, out, upright)
        return out

    def _goal_waypoints(self, side, waypoints):
        from curobo.types import GoalToolPose
        P = []; Q = []
        for pz in waypoints:
            T = self.base_inv[side] @ T_from(pz["pos"], pz["quat"]); P.append(T[:3, 3]); Q.append(R_to_quat(T[:3, :3]))
        n = len(P)
        pos = self.torch.tensor(np.array(P), dtype=self.torch.float32, device="cuda").reshape(1, n, 1, 1, 3)
        quat = self.torch.tensor(np.array(Q), dtype=self.torch.float32, device="cuda").reshape(1, n, 1, 1, 4)
        return GoalToolPose(tool_frames=self.mp.tool_frames, position=pos, quaternion=quat)

    def plan_grasp(self, side, q_start, grasps, obstacles, other_spheres=None, approach=0.10, lift=0.10, lift_axis="z", lift_sign=-1.0):
        """Goalset of top-down grasp poses -> approach (collision-free), straight insertion, straight lift."""
        self._prep(side, obstacles, other_spheres, None, q_start)
        r = self.mp.plan_grasp(self._goal(side, grasps), self._js(q_start), grasp_approach_offset=-abs(approach), grasp_lift_offset=float(lift_sign) * abs(lift),
                               grasp_approach_in_tool_frame=True, grasp_lift_in_tool_frame=True, grasp_lift_axis=lift_axis)   # tool z points down: -offset = up
        ok = r.success is not None and bool(r.success.any())
        out = {"success": ok, "status": str(getattr(r, "status", None))}
        if ok:
            out["approach"] = self._traj(r.approach_interpolated_trajectory, r.approach_interpolated_last_tstep)
            out["grasp"] = self._traj(r.grasp_interpolated_trajectory, r.grasp_interpolated_last_tstep)
            out["lift"] = self._traj(r.lift_interpolated_trajectory, r.lift_interpolated_last_tstep)
            gi = getattr(r, "goalset_index", None)
            out["goal_index"] = int(gi.reshape(-1)[0].item()) if gi is not None else None
        return out

    def handle(self, m):
        op = m.pop("op")
        if op == "ping":
            return {"ok": True, "warmup_s": self.warmup_s, "joints": self.joint_names}
        return getattr(self, op)(**m)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=18733)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1, or the Spark's Tailscale address so laptop Isaac can plan (authkey-protected)")
    a = ap.parse_args()
    svc = PlannerService()
    print(f"CUROBO_SERVICE_READY port={a.port} warmup={svc.warmup_s:.1f}s", flush=True)
    with Listener((a.host, a.port), authkey=AUTH) as lis:
        while True:
            conn = lis.accept()
            try:
                while True:
                    try:
                        m = conn.recv()
                    except (EOFError, OSError):          # client exited (Windows Isaac resets the socket)
                        break
                    t = time.time()
                    try:
                        out = svc.handle(m)
                    except Exception as e:
                        out = {"success": False, "error": repr(e), "trace": traceback.format_exc()[-2000:]}
                    if not isinstance(out, dict):
                        out = {"result": out}
                    out["_s"] = round(time.time() - t, 3)
                    try:
                        conn.send(out)
                    except OSError:
                        break
            finally:
                conn.close()


if __name__ == "__main__":
    main()
