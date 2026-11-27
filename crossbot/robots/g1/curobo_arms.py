"""cuRobo motion planning for the G1 arms (both arms, 14 DOF, base torso_link) with the Revo2 hands as collision spheres.

Why: the G1 arms move by damped-least-squares IK on the URDF (ik.py, wbc.py 'ee'/'joint' modes) with no obstacle model, so a
raise that is reachable can still sweep the hands through the station top or the tray walls (attempt 13, walk-in r1: the right
hand over / into the station's front edge). This module plans the same moves collision-free against a world built from the
G1's own sensors at plan time and answers 'blocked' instead of returning a colliding path.

Pieces
  config     configs/curobo/g1_arms.yml + g1_arms.urdf (tools/curobo/build_g1_arms.py): the torso_link subtree of the official
             URDF, finger joints folded open, cuRobo RobotBuilder spheres fitted to the official unitree_ros STL meshes of the
             arms, Revo2 hands, torso and head; self-collision between the arms, hands, torso and head (pruned by sampling).
  world      world_from_sensors(): tray floor + 4 walls (cuboids) at the tag-3 tray pose; the station top as a slab from a plane fit
             of head-depth points at the tray's base height (near edge and sides from the inlier extent); every other head-depth
             point above the top as 3 cm voxels, with points on the robot's own spheres and on the modelled boxes masked out.
             Everything is expressed in torso_link at plan time (the caller passes the torso pose it used for the points).
  service    G1ArmsService (cuRobo env, ~/Dhruv/envs/curobo): plan(phase, q_start, goal, world) -> joint trajectory sampled at
             50 Hz, retimed so no joint exceeds v_max (default 0.5 rad/s, under the 'joint' mode's 2 rad/s rate limit), plus a
             clearance certificate (dense resample, robot spheres vs the UNPADDED world, >= clear_m); status 'blocked' with the
             reason (start / goal in collision, no plan, certificate failed) instead of a colliding path.
  client     G1ArmsClient (any python, e.g. Isaac's): multiprocessing.connection to the service.

Phases: pre_grasp and place_approach plan in free space with every obstacle; grasp (descend to the rim pinch) and lift / place
drop the tray from the world for the hands' final contact; cuRobo's waypoint planner took 11 s and found no path for a 10 cm
straight move here, so these use the pose planner too and report the largest deviation from the straight line (straight_dev_mm).
The held tray is NOT attached in lift / place yet (only the arms and hands are checked there).
Start inside the margin (the hands already near the station, e.g. right after a walk-in): an escape segment backs both hands
out first (planned without the world, accepted only if the clearance never gets worse than at the start and ends >= clear_m).

    ~/Dhruv/envs/curobo/bin/python crossbot/robots/g1/curobo_arms.py --port 18745          (service; run as a file: the package
    __init__ needs pydantic, which the cuRobo env does not have)
"""
from __future__ import annotations

import argparse, json, math, os, time, traceback
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CFG = ROOT / "configs/curobo/g1_arms.yml"
URDF = ROOT / "configs/curobo/g1_arms.urdf"
MESH_ROOT = Path(os.environ.get("CROSSBOT_G1_MESHES", str(Path.home() / "Dhruv/third_party/unitree_ros/robots/g1_with_brainco_hand")))
AUTH = b"crossbot-g1-arms"
PORT = 18745
DT = 0.02                      # 50 Hz, the G1 control period (wbc.py DT)
ARM_RATE_LIMIT = 2.0           # rad/s, wbc.py arm_max_speed ('joint' mode rate limit)
V_MAX = 0.5                    # rad/s default planned joint speed (well under the rate limit: the executor never saturates)
CLEAR_M = 0.03                 # required clearance robot <-> station top / tray walls / voxels
FIT_MARGIN_M = 0.015           # sphere fit: mesh surface outside the fitted spheres, measured max 13.0 mm (finger proximal links,
                               # tools/curobo/g1_arms_replay.py coverage), added to the obstacle padding
VOXEL_M = 0.03
JOINTS = [f"{s}_{j}_joint" for s in ("left", "right") for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                                                  "wrist_roll", "wrist_pitch", "wrist_yaw")]
TOOL_FRAMES = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
PHASES = {   # world handling per phase
    "pre_grasp":      {"drop": [], "straight": False},
    "place_approach": {"drop": [], "straight": False},
    "grasp":          {"drop": ["tray_"], "straight": True},
    "lift":           {"drop": ["tray_"], "straight": True},
    "place":          {"drop": ["tray_"], "straight": True},
    "retract":        {"drop": [], "straight": False},
}


# ------------------------------------------------------------------ small geometry (numpy only)
def quat_wxyz_R(q):
    w, x, y, z = (float(v) for v in q); n = math.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_quat_wxyz(R):
    R = np.asarray(R, float); t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2; q = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2; q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s; q[1 + i] = s / 4; q[1 + j] = (R[j, i] + R[i, j]) / s; q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q); return (q if q[0] >= 0 else -q).tolist()


def box(name, T, dims):
    """Cuboid record in the planning (torso_link) frame: T = 4x4 pose of the box centre, dims = full sizes [m]."""
    T = np.asarray(T, float)
    return {"name": name, "pos": T[:3, 3].tolist(), "quat_wxyz": R_quat_wxyz(T[:3, :3]), "dims": [float(v) for v in dims]}


def box_sdf(P, b):
    """Signed distance of points P (N,3) to box b (negative inside)."""
    R = quat_wxyz_R(b["quat_wxyz"]); c = np.asarray(b["pos"], float); h = np.asarray(b["dims"], float) / 2
    L = (np.asarray(P, float) - c) @ R
    d = np.abs(L) - h
    out = np.linalg.norm(np.maximum(d, 0.0), axis=-1); inn = np.minimum(d.max(-1), 0.0)
    return out + inn


def tray_boxes(T_tray, spec=None):
    """Floor + 4 walls of the flat tray (crossbot.robots.g1.tray.FLAT_TRAY) at T_tray (tray frame: origin at the floor's
    bottom centre, x across the short side toward the far wall, y along the long side, z up)."""
    if spec is None:
        spec = {"depth_x": 0.329, "length_y": 0.448, "height": 0.035, "wall": 0.014, "bottom": 0.008}
    X, Y, H, w, f = spec["depth_x"], spec["length_y"], spec["height"], spec["wall"], spec["bottom"]
    T_tray = np.asarray(T_tray, float); out = []
    def at(p):
        T = np.eye(4); T[:3, 3] = p; return T_tray @ T
    out.append(box("tray_floor", at([0, 0, f / 2]), [X, Y, f]))
    out.append(box("tray_wall_near", at([-X / 2 + w / 2, 0, H / 2]), [w, Y, H]))
    out.append(box("tray_wall_far", at([X / 2 - w / 2, 0, H / 2]), [w, Y, H]))
    out.append(box("tray_wall_left", at([0, Y / 2 - w / 2, H / 2]), [X, w, H]))
    out.append(box("tray_wall_right", at([0, -Y / 2 + w / 2, H / 2]), [X, w, H]))
    return out


def fit_top(points, T_tray, band=0.05, far_extend=0.6, thick=0.04, ransac=200, tol=0.006, seed=0):
    """Station top from head-depth points (torso frame): RANSAC plane among points within `band` of the tray's base height,
    excluding the tray footprint; slab aligned with the tray axes (the tray rests on the top, its edges parallel to the station
    edges as perceived from tag 3). Near edge and sides from the inlier extent; the far side (not seen) extended by far_extend."""
    P = np.asarray(points, float); T_tray = np.asarray(T_tray, float)
    Lp = (P - T_tray[:3, 3]) @ T_tray[:3, :3]                  # tray frame
    sel = (np.abs(Lp[:, 2]) < band) & ~((np.abs(Lp[:, 0]) < 0.329 / 2 + 0.02) & (np.abs(Lp[:, 1]) < 0.448 / 2 + 0.02))
    Q = Lp[sel]
    if len(Q) < 50:
        return None, {"why": "too few depth points near the tray base height (%d)" % len(Q)}
    rng = np.random.default_rng(seed); best = None
    for _ in range(ransac):
        a = Q[rng.choice(len(Q), 3, replace=False)]
        n = np.cross(a[1] - a[0], a[2] - a[0]); nn = np.linalg.norm(n)
        if nn < 1e-9 or abs(n[2] / nn) < 0.97:
            continue
        n = n / nn; d = -n @ a[0]; inl = np.abs(Q @ n + d) < tol
        if best is None or inl.sum() > best[0]:
            best = (int(inl.sum()), n, d, inl)
    if best is None or best[0] < 50:
        return None, {"why": "no horizontal plane among the depth points"}
    In = Q[best[3]]; z = float(np.median(In[:, 2]))
    x0, x1 = float(np.percentile(In[:, 0], 1)), float(np.percentile(In[:, 0], 99))
    y0, y1 = float(np.percentile(In[:, 1], 1)), float(np.percentile(In[:, 1], 99))
    x0 = min(x0, -0.329 / 2); x1 = max(x1, 0.329 / 2) + far_extend            # the tray stands on it; far side unseen
    y0 = min(y0, -0.448 / 2); y1 = max(y1, 0.448 / 2)
    T = np.eye(4); T[:3, 3] = [(x0 + x1) / 2, (y0 + y1) / 2, z - thick / 2]
    return box("station_top", T_tray @ T, [x1 - x0, y1 - y0, thick]), {"inliers": best[0], "top_z_tray": round(z, 4),
            "near_edge_tray_x": round(x0, 4), "sides_tray_y": [round(y0, 4), round(y1, 4)], "seen_far_x": round(float(np.percentile(In[:, 0], 99)), 4)}


def voxels(points, boxes, robot_spheres=(), above_z=None, size=VOXEL_M, mask_m=0.02, max_n=400):
    """Head-depth points not explained by the modelled boxes or the robot's own spheres -> voxel cuboids (torso frame)."""
    P = np.asarray(points, float)
    if len(P) == 0:
        return [], {"n_points": 0}
    keep = np.ones(len(P), bool)
    for b in boxes:
        keep &= box_sdf(P, b) > mask_m
    S = np.asarray(robot_spheres, float).reshape(-1, 4)
    if len(S):
        d = np.linalg.norm(P[:, None, :] - S[None, :, :3], axis=-1) - S[None, :, 3]
        keep &= d.min(1) > mask_m
    if above_z is not None:
        keep &= P[:, 2] > above_z
    Q = P[keep]
    if len(Q) == 0:
        return [], {"n_points": int(len(P)), "n_kept": 0}
    keys, cnt = np.unique(np.floor(Q / size).astype(np.int64), axis=0, return_counts=True)
    keys = keys[cnt >= 3]                                       # >= 3 points per voxel: depth speckle is not an obstacle
    if len(keys) > max_n:
        return None, {"why": "too many unexplained voxels (%d > %d)" % (len(keys), max_n)}
    out = []
    for i, k in enumerate(keys):
        T = np.eye(4); T[:3, 3] = (k + 0.5) * size; out.append(box("voxel_%d" % i, T, [size] * 3))
    return out, {"n_points": int(len(P)), "n_kept": int(len(Q)), "n_voxels": len(out)}


def world_from_sensors(T_torso_tray, depth_points_torso=None, robot_spheres=(), station_top=None):
    """World for the planner, torso_link frame. T_torso_tray: tray pose from tag 3 (+ the head-depth plane fit the tray
    perception already does). depth_points_torso: head D435 points at plan time (N,3). station_top: an explicitly given slab
    (box record) when no depth frame is available; recorded as such in the result."""
    tb = tray_boxes(T_torso_tray); info = {"tray": "tag 3 pose"}
    if depth_points_torso is not None and len(depth_points_torso):
        top, ti = fit_top(depth_points_torso, T_torso_tray); info["top_fit"] = ti
        if top is None:
            return None, dict(info, why="station top not found in head depth: " + ti.get("why", ""))
        vx, vi = voxels(depth_points_torso, tb + [top], robot_spheres, above_z=float(top["pos"][2]) + top["dims"][2] / 2 + 0.01)
        info["voxels"] = vi
        if vx is None:
            return None, dict(info, why=vi["why"])
        return tb + [top] + vx, info
    if station_top is None:
        return None, dict(info, why="no head-depth points and no station top given")
    info["top"] = "given slab (no depth frame)"
    return tb + [station_top], info


# ------------------------------------------------------------------ retiming
def retime(Q, v_max=V_MAX, dt=DT, min_s=1.0):
    """Path Q (K, 14) -> trajectory at dt with a cosine time law: peak joint speed = v_max on the joint that moves most."""
    Q = np.asarray(Q, float)
    seg = np.abs(np.diff(Q, axis=0)).max(1); u = np.r_[0.0, np.cumsum(seg)]; L = float(u[-1])
    if L < 1e-9:
        return Q[:1].copy(), 0.0
    T = max(min_s, math.pi * L / (2 * v_max))
    n = int(math.ceil(T / dt)) + 1; t = np.linspace(0.0, T, n); s = L * (0.5 - 0.5 * np.cos(math.pi * t / T))
    out = np.stack([np.interp(s, u, Q[:, j]) for j in range(Q.shape[1])], 1)
    return out, T


# ------------------------------------------------------------------ service (cuRobo env)
class G1ArmsService:
    def __init__(self, cuboid_cache=512, interpolation_dt=DT):
        import tempfile, yaml, torch
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import JointState
        self.torch, self.JointState = torch, JointState
        y = yaml.safe_load(CFG.read_text())
        y["kinematics"]["urdf_path"] = str(URDF); y["kinematics"]["asset_root_path"] = str(MESH_ROOT)
        tmp = Path(tempfile.gettempdir()) / "g1_arms_resolved.yml"; tmp.write_text(yaml.safe_dump(y))
        empty = {"cuboid": {"_dummy": {"dims": [0.01, 0.01, 0.01], "pose": [5.0, 5.0, -5.0, 1, 0, 0, 0]}}}
        cfg = MotionPlannerCfg.create(robot=str(tmp), scene_model=empty, collision_cache={"cuboid": cuboid_cache}, self_collision_check=True,
                                      max_goalset=4, interpolation_dt=interpolation_dt, graph_planner_algorithm="rrt",
                                      position_tolerance=0.004, orientation_tolerance=0.03)
        self.mp = MotionPlanner(cfg)
        t = time.time(); self.mp.warmup(enable_graph=True, num_warmup_iterations=3); self.warmup_s = time.time() - t
        self.names = list(self.mp.joint_names); self.idx = [self.names.index(n) for n in JOINTS]

    def _js(self, Q):
        Q = np.atleast_2d(np.asarray(Q, float)); t = self.torch.zeros(len(Q), len(self.names), device="cuda")
        t[:, self.idx] = self.torch.tensor(Q, dtype=self.torch.float32, device="cuda")
        return self.JointState.from_position(t, joint_names=self.names)

    def kin(self, Q):
        """Wrist poses (torso frame) and robot spheres for joint rows Q (N, 14)."""
        st = self.mp.compute_kinematics(self._js(Q)); out = []
        sph = st.robot_spheres.reshape(len(np.atleast_2d(Q)), -1, 4).cpu().numpy()
        poses = {f: st.tool_poses.get_link_pose(f) for f in TOOL_FRAMES}
        P = {f: (p.position.reshape(-1, 3).cpu().numpy(), p.quaternion.reshape(-1, 4).cpu().numpy()) for f, p in poses.items()}
        for i in range(sph.shape[0]):
            s = sph[i]; out.append({"spheres": s[s[:, 3] > 0], "tools": {f: (P[f][0][i], P[f][1][i]) for f in TOOL_FRAMES}})
        return out

    def _scene(self, boxes, pad):
        from curobo._src.geom.types import Cuboid, SceneCfg
        cub = [Cuboid(name=b["name"], dims=[float(v) + 2 * pad for v in b["dims"]], pose=list(b["pos"]) + list(b["quat_wxyz"])) for b in boxes]
        if not cub:
            cub = [Cuboid(name="_dummy", dims=[0.01] * 3, pose=[5, 5, -5, 1, 0, 0, 0])]
        return SceneCfg(cuboid=cub)

    def clearance_profile(self, Q, boxes):
        """Per-row min (robot sphere surface -> unpadded box) distance."""
        out = []
        for i in range(0, len(Q), 64):
            for r in self.kin(Q[i:i + 64]):
                S = r["spheres"]; out.append(min(float((box_sdf(S[:, :3], b) - S[:, 3]).min()) for b in boxes) if boxes else 1e9)
        return np.asarray(out)

    def _straight(self, q0, dpos, boxes=None, pad=0.0):
        """Straight Cartesian move of both wrists by dpos (torso frame, same orientation); world = boxes padded by pad, or none."""
        from curobo.types import GoalToolPose
        k = self.kin(np.asarray(q0)[None])[0]["tools"]
        P = np.array([np.asarray(k[f][0]) + np.asarray(dpos) for f in TOOL_FRAMES], float).reshape(1, 1, 2, 1, 3)
        Qt = np.array([k[f][1] for f in TOOL_FRAMES], float).reshape(1, 1, 2, 1, 4)
        self.mp.update_world(self._scene(boxes or [], pad))
        g = GoalToolPose(tool_frames=TOOL_FRAMES, position=self.torch.tensor(P, dtype=self.torch.float32, device="cuda"),
                         quaternion=self.torch.tensor(Qt, dtype=self.torch.float32, device="cuda"))
        r = self.mp.plan_pose(g, self._js(q0), max_attempts=4)     # waypoint planner: 11 s and no solution here; the path is certified below
        return self._path(r)

    def _path(self, r):
        if r is None or not bool(r.success.any()):
            return None
        tr = r.get_interpolated_plan(); pos = tr.position
        while pos.ndim > 2:
            pos = pos[0]
        n = getattr(r, "path_buffer_last_tstep", None); n = int(n.reshape(-1)[0].item()) if n is not None else pos.shape[0]
        return pos[:max(1, n)].cpu().numpy()[:, self.idx]

    def escape(self, q0, boxes, c0, clear_m):
        """Start within the margin (e.g. fingertips at the station's front edge after a walk-in): move both hands back
        horizontally and/or down (world directions from the station top's normal: the torso may pitch 30 deg) until clear.
        Accepted only if the clearance along the move never gets worse than at the start (-5 mm) and ends >= clear_m. Planned
        without the world (the start is inside the padded world), certified on it."""
        top = next((b for b in boxes if b["name"] == "station_top"), None)
        up = quat_wxyz_R(top["quat_wxyz"])[:, 2] if top is not None else np.array([0.0, 0.0, 1.0])
        up = up if up[2] > 0 else -up
        back = -(np.array([1.0, 0.0, 0.0]) - up[0] * up); back /= np.linalg.norm(back)
        tried = []
        for d, dz in ((0.06, 0.0), (0.10, 0.0), (0.06, 0.03), (0.10, 0.03), (0.14, 0.03), (0.0, 0.05), (0.10, 0.06), (0.16, 0.0)):
            Q = self._straight(q0, d * back - dz * up)
            if Q is None:
                tried.append({"back_m": d, "down_m": dz, "ok": False, "why": "no path"}); continue
            prof = self.clearance_profile(Q, boxes)
            ok = prof.min() >= min(c0, clear_m) - 0.005 and prof[-1] >= clear_m
            tried.append({"back_m": d, "down_m": dz, "ok": bool(ok), "min_m": round(float(prof.min()), 4), "end_m": round(float(prof[-1]), 4)})
            if ok:
                return Q, tried
        return None, tried

    def clearance(self, Q, boxes):
        """Min over the path of (robot sphere surface -> unpadded box) distance, with the worst link/box."""
        best = (1e9, None, None)
        for i in range(0, len(Q), 64):
            for r in self.kin(Q[i:i + 64]):
                S = r["spheres"]
                for b in boxes:
                    d = box_sdf(S[:, :3], b) - S[:, 3]; k = int(np.argmin(d))
                    if d[k] < best[0]:
                        best = (float(d[k]), b["name"], S[k].round(4).tolist())
        return {"min_m": round(best[0], 4), "box": best[1], "sphere": best[2]}

    def plan(self, phase, q_start, goal, world, clear_m=CLEAR_M, v_max=V_MAX, max_attempts=8, allow_escape=True):
        t0 = time.time(); segs = []
        ph = PHASES.get(phase)
        if ph is None:
            return {"status": "error", "why": "unknown phase %r" % phase}
        boxes = [b for b in world if not any(b["name"].startswith(p) for p in ph["drop"])]
        pad = clear_m + FIT_MARGIN_M
        q0 = np.asarray(q_start, float)
        vox = [b for b in boxes if b["name"].startswith("voxel_")]; n_self = 0
        if vox:                    # depth voxels on the robot's own arms/hands at the start joints are the robot, not obstacles
            S0 = self.kin(q0[None])[0]["spheres"]
            keep = [b for b in vox if float((box_sdf(S0[:, :3], b) - S0[:, 3]).min()) > 0.02]
            n_self = len(vox) - len(keep); boxes = [b for b in boxes if not b["name"].startswith("voxel_")] + keep
        c0 = self.clearance(q0[None], boxes); esc_info = None
        if c0["min_m"] < clear_m:
            Qe, esc_info = self.escape(q0, boxes, c0["min_m"], clear_m) if allow_escape else (None, [])
            if Qe is None:
                return {"status": "blocked", "why": "start within %.0f mm of %s (%.1f mm) and no clear way out" % (clear_m * 1e3, c0["box"], c0["min_m"] * 1e3),
                        "start_clearance": c0, "escape_tried": esc_info, "latency_s": round(time.time() - t0, 3)}
            segs.append(("escape", Qe)); q0 = Qe[-1]
        self.mp.update_world(self._scene(boxes, pad))
        js = self._js(q0)
        if "q" in goal:                                   # joint-space goal -> its wrist poses (pose planner; cspace planning not wired)
            kq = self.kin(np.asarray(goal["q"], float)[None])[0]["tools"]
            goal = {f: {"pos": kq[f][0].tolist(), "quat_wxyz": kq[f][1].tolist()} for f in TOOL_FRAMES}
        if True:
            from curobo.types import GoalToolPose
            P = np.array([goal[f]["pos"] for f in TOOL_FRAMES], float).reshape(1, 1, 2, 1, 3)
            Qt = np.array([goal[f]["quat_wxyz"] for f in TOOL_FRAMES], float).reshape(1, 1, 2, 1, 4)
            g = GoalToolPose(tool_frames=TOOL_FRAMES, position=self.torch.tensor(P, dtype=self.torch.float32, device="cuda"),
                             quaternion=self.torch.tensor(Qt, dtype=self.torch.float32, device="cuda"))
            r = self.mp.plan_pose(g, js, max_attempts=max_attempts)   # straight phases: deviation from the line is reported
        plan_s = time.time() - t0
        if r is None or not bool(r.success.any()):
            return {"status": "blocked", "why": "no collision-free plan: %s" % (getattr(r, "status", None),), "plan_s": round(plan_s, 3),
                    "latency_s": round(time.time() - t0, 3)}
        segs.append((phase, self._path(r)))
        parts, T = [], 0.0
        for nm, Qs in segs:                  # each segment from rest to rest (no velocity jump at the junction)
            Qr, Ts = retime(Qs, v_max=v_max); parts.append(Qr if not parts else Qr[1:]); T += Ts
        Qt = np.vstack(parts)
        cert = self.clearance(np.vstack(parts[1:]) if esc_info else Qt, boxes)       # escape: certified separately (never worse than at start)
        vmax_seen = float(np.abs(np.diff(Qt, axis=0)).max() / DT) if len(Qt) > 1 else 0.0
        out = {"status": "ok" if cert["min_m"] >= clear_m else "blocked", "phase": phase, "dt": DT, "duration_s": round(T, 3), "q": Qt.round(5).tolist(),
               "clearance": cert, "max_joint_speed": round(vmax_seen, 3), "rate_limit": ARM_RATE_LIMIT, "plan_s": round(plan_s, 3),
               "latency_s": round(time.time() - t0, 3), "world": [b["name"] for b in boxes], "pad_m": pad,
               "segments": [{"name": nm, "n_path": len(Qs)} for nm, Qs in segs], "start_clearance": c0,
               "voxels": {"given": len(vox), "masked_as_self": n_self}}
        if ph["straight"] and "q" not in goal:
            Wk = self.kin(Qt[::max(1, len(Qt) // 50)]); dev = 0.0
            for f in TOOL_FRAMES:
                a = np.asarray(Wk[0]["tools"][f][0]); b = np.asarray(Wk[-1]["tools"][f][0]); u = (b - a) / max(1e-9, np.linalg.norm(b - a))
                for w in Wk:
                    p = np.asarray(w["tools"][f][0]) - a; dev = max(dev, float(np.linalg.norm(p - (p @ u) * u)))
            out["straight_dev_mm"] = round(dev * 1e3, 1)
        if esc_info:
            prof = self.clearance_profile(parts[0], boxes)
            out["escape"] = {"tried": esc_info, "start_m": c0["min_m"], "min_m": round(float(prof.min()), 4), "end_m": round(float(prof[-1]), 4),
                             "rows": len(parts[0])}
        if out["status"] == "blocked":
            out["why"] = "certificate failed: %.1f mm to %s (< %.0f mm)" % (cert["min_m"] * 1e3, cert["box"], clear_m * 1e3); out["rejected_q"] = out.pop("q")
        return out

    def handle(self, m):
        op = m.get("op")
        if op == "ping":
            return {"ok": True, "warmup_s": self.warmup_s, "joints": JOINTS}
        if op == "fk":
            r = self.kin(m["q"])[0]
            return {"tools": {f: {"pos": v[0].tolist(), "quat_wxyz": v[1].tolist()} for f, v in r["tools"].items()}, "spheres": r["spheres"].tolist()}
        if op == "clearance":
            return self.clearance(np.asarray(m["q"], float), m["world"])
        if op == "plan":
            return self.plan(m["phase"], m["q_start"], m["goal"], m["world"], m.get("clear_m", CLEAR_M), m.get("v_max", V_MAX))
        return {"status": "error", "why": "unknown op %r" % op}


def serve(port=PORT, host="127.0.0.1"):
    svc = G1ArmsService()
    print("G1_ARMS_SERVICE_READY port=%d warmup=%.1fs" % (port, svc.warmup_s), flush=True)
    with Listener((host, port), authkey=AUTH) as lis:
        while True:
            conn = lis.accept()
            try:
                while True:
                    try:
                        m = conn.recv()
                    except EOFError:
                        break
                    try:
                        conn.send(svc.handle(m))
                    except Exception as e:
                        conn.send({"status": "error", "why": repr(e), "trace": traceback.format_exc()[-1500:]})
            finally:
                conn.close()


# ------------------------------------------------------------------ client (any python)
class G1ArmsClient:
    """plan(phase, q_start{14 or dict}, goal, world) -> {'status': 'ok'|'blocked', 'q': [[14] at 50 Hz], ...}. Joint order JOINTS."""
    def __init__(self, port=PORT, host="127.0.0.1"):
        self.conn = Client((host, port), authkey=AUTH)

    def _call(self, **m):
        self.conn.send(m); return self.conn.recv()

    @staticmethod
    def vec(q):
        return [float(q[n]) for n in JOINTS] if isinstance(q, dict) else [float(v) for v in q]

    def ping(self):
        return self._call(op="ping")

    def fk(self, q):
        return self._call(op="fk", q=[self.vec(q)])

    def plan(self, phase, q_start, goal, world, clear_m=CLEAR_M, v_max=V_MAX):
        return self._call(op="plan", phase=phase, q_start=self.vec(q_start), goal=goal, world=world, clear_m=clear_m, v_max=v_max)

    def joint_targets(self, out, k):
        """Row k of a plan as the 'joint' upper-body mode's dict (wbc.UpperBodyCommand(mode='joint', joints=...))."""
        return dict(zip(JOINTS, out["q"][min(k, len(out["q"]) - 1)]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=PORT); ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(); serve(a.port, a.host)
