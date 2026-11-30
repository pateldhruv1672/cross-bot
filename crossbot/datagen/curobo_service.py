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
# fixBuild3w (coordinator root fix, rootFix_jointWindows): the planner uses its own URDF with operating windows as joint limits
# (configs/curobo/joint_windows.json -> xarm7_gripper_planning.urdf: J1/J3/J5/J7 one 340 deg window, J2/J4/J6 hardware minus
# 10 deg). With the xarm7_gripper.urdf limits of +-2pi every tool pose had copies a full turn apart and IK/TrajOpt took them
# (READY J1 wrap 584 deg, 409 deg slide-out, look_into_cup J5 -4.94 rad). CROSSBOT_JOINT_WINDOWS=0 restores the old limits for a
# labelled comparison only.
PLANNING_URDF = ROOT / "configs/curobo/xarm7_gripper_planning.urdf"
WINDOWS_ON = os.environ.get("CROSSBOT_JOINT_WINDOWS", "1") != "0"
POSE_RANKED_TRIES = 4      # fixBuild3w: plan_pose = ranked IK (least travel) -> plan_cspace to the best solutions, up to this many


def planning_cfg_path():
    """The robot config the planner loads: CFG with urdf_path pointing at this checkout's windowed planning URDF (a resolved copy
    under /tmp keyed by content), or CFG unchanged when CROSSBOT_JOINT_WINDOWS=0."""
    if not WINDOWS_ON:
        return CFG
    import hashlib, yaml
    if not PLANNING_URDF.exists():
        raise FileNotFoundError("%s missing: run tools/curobo/make_planning_urdf.py" % PLANNING_URDF)
    y = yaml.safe_load(CFG.read_text())
    y["robot_cfg"]["kinematics"]["urdf_path"] = str(PLANNING_URDF)
    txt = yaml.safe_dump(y, sort_keys=False)
    p = Path("/tmp") / ("crossbot_planning_%s.yml" % hashlib.sha256((txt + PLANNING_URDF.read_text()).encode()).hexdigest()[:12])
    if not p.exists():
        p.write_text(txt)
    return p
AUTH = b"crossbot-datagen"
PAD = 0.005          # world-obstacle inflation per side (m): covers the <= 3 mm sphere-fit gaps plus margin


ATTACHED_LINK = "attached_object"
def config_attach_slots(path=None) -> int:
    """attached_object sphere slots as written by tools/datagen/make_planning_config.py (fail closed: 0 if absent)."""
    import re as _re
    p = Path(path) if path else Path(__file__).resolve().parents[2] / "configs/curobo/xarm7_gripper_planning.yml"
    m = _re.search(r"extra_collision_spheres:\s*\n\s*attached_object:\s*(\d+)", p.read_text())
    return int(m.group(1)) if m else 0


ATTACH_SLOTS_DEFAULT = config_attach_slots()     # fallback when the live slot lookup fails; read from the generated config
GRIPPER_LINKS = ("left_finger", "right_finger", "left_inner_knuckle", "right_inner_knuckle", "left_outer_knuckle", "right_outer_knuckle",
                 "xarm_gripper_base_link")
GATE_STEP_M = 0.001        # densify planned paths until no checked sphere moves more than this between samples
CUBOID_CACHE = 256         # 160 overflowed once the other arm's held object is added as obstacles (32 slots)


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


def densify_path(Q, evaluate, step=None, rounds=4):
    """Subdivide a joint path linearly until no checked point moves more than `step` (GATE_STEP_M) between consecutive
    samples (up to `rounds` refinements; the gate then certifies with the actual larger step). evaluate(Q) -> (points
    (N, P, 3), payload). Returns (Q, payload)."""
    step = GATE_STEP_M if step is None else step; Q = np.asarray(Q, float)
    for _ in range(rounds + 1):
        pts, payload = evaluate(Q)
        disp = np.linalg.norm(np.diff(np.asarray(pts), axis=0), axis=-1).max(axis=1) if len(Q) > 1 else np.zeros(0)
        if not len(disp) or disp.max() <= step:
            break
        newQ = [Q[0]]
        for k in range(1, len(Q)):
            n = int(math.ceil(disp[k - 1] / step))
            newQ += [Q[k - 1] + (Q[k] - Q[k - 1]) * (j / n) for j in range(1, n + 1)]
        Q = np.asarray(newQ)
    return Q, payload


def path_clearance(seq, boxes, spheres=(), pad=PAD) -> Dict:
    """Min over samples and spheres of the clearance to padded boxes (pad x pad_scale) and to obstacle spheres.
    seq: (N, S, 4) world spheres along a path. 'certified' subtracts half the largest sphere displacement between
    consecutive samples (the distance field is 1-Lipschitz, so between samples the clearance cannot drop further)."""
    seq = np.asarray(seq, float); best = (float("inf"), None, -1)
    if seq.size == 0:
        return {"min_m": float("inf"), "obstacle": None, "index": -1, "step_max_m": 0.0, "certified_m": float("inf")}
    for b in boxes:
        T = T_from(b["pos"], b.get("quat", [1, 0, 0, 0])); Ti = np.linalg.inv(T); h = np.asarray(b["dims"], float) / 2 + pad * float(b.get("pad_scale", 1.0))
        P = seq[..., :3] @ Ti[:3, :3].T + Ti[:3, 3]; d = np.abs(P) - h
        sd = np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0.0) - seq[..., 3]
        k = np.unravel_index(np.argmin(sd), sd.shape)
        if sd[k] < best[0]:
            best = (float(sd[k]), b.get("name"), int(k[0]))
    O = np.asarray(list(spheres), float).reshape(-1, 4)
    if len(O):
        dd = np.linalg.norm(seq[:, :, None, :3] - O[None, None, :, :3], axis=-1) - seq[:, :, None, 3] - O[None, None, :, 3]
        k = np.unravel_index(np.argmin(dd), dd.shape)
        if dd[k] < best[0]:
            best = (float(dd[k]), "other_arm_or_held", int(k[0]))
    step = float(np.linalg.norm(np.diff(seq[..., :3], axis=0), axis=-1).max()) if len(seq) > 1 else 0.0
    return {"min_m": best[0], "obstacle": best[1], "index": best[2], "step_max_m": step, "certified_m": best[0] - step / 2}


# Intended-contact supports (round 7, review 8b3ec64 F1). Only these semantic identities may be declared as the support
# of a held segment, each for one contact kind; anything else (e.g. the steam wand) is refused.
SUPPORT_KINDS = {"table": "place", "tray": "place", "machine_drip_tray": "place", "machine_base_plinth": "place", "cup": "lid_seat"}
# The support stays in cuRobo's world for every link, with only its top lowered by this much (the contact band), so arm
# links keep colliding with its bulk while the held object may enter the band. The held object and the gripper are
# checked against the FULL support box by the gate (contact-band rule / unpadded).
SUPPORT_TRIM_M = {"place": 0.015, "lid_seat": 0.018}
LID_SKIRT_MAX_M = 0.012    # a seated lid base may sit at most this far below the cup box top (D00864: 9.4 mm)
PLACE_PEN_TOL_M = 0.001    # a place reference may sit at most 1 mm below the support top (resting contact: the lid on the
                           # table rests 0.76 mm below the table top in lid_v16; never a planned penetration)


class SupportError(ValueError):
    pass


def _top(b):
    return float(b["pos"][2]) + float(b["dims"][2]) / 2


def _yaw_only(b):
    q = b.get("quat", [1, 0, 0, 0]); return abs(q[1]) < 1e-6 and abs(q[2]) < 1e-6


def _in_footprint(xy, b, margin):
    q = b.get("quat", [1, 0, 0, 0]); yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    d = np.asarray(xy[:2], float) - np.asarray(b["pos"][:2], float); c, s = math.cos(-yaw), math.sin(-yaw)
    lx, ly = c * d[0] - s * d[1], s * d[0] + c * d[1]
    return abs(lx) <= b["dims"][0] / 2 - margin and abs(ly) <= b["dims"][1] / 2 - margin


def validate_contact(attach: Dict, obstacles: List[Dict]) -> Optional[Dict]:
    """None if the held segment declares no support; else the validated contact spec. Raises SupportError when the
    support is not a whitelisted identity for the declared kind, is missing or tilted, has no explicit contact band, or
    lies above the held object's reference point (place) / beyond the lid's skirt depth (lid_seat)."""
    names = list((attach or {}).get("support") or [])
    if not names:
        return None
    c = attach.get("contact")
    if not c:
        raise SupportError("invalid_support: support declared without a contact spec (band/lateral)")
    kind = c.get("kind"); by = {b.get("name"): b for b in obstacles}
    for n in names:
        if SUPPORT_KINDS.get(n) != kind:
            raise SupportError(f"invalid_support: {n!r} is not a whitelisted {kind!r} support")
        if n not in by:
            raise SupportError(f"invalid_support: {n!r} is not in the obstacle set")
        if not _yaw_only(by[n]):
            raise SupportError(f"invalid_support: {n!r} is not level")
    ref = np.asarray(c["ref"], float); zmin = float(c["ref_min_z"]); band = float(c["band_top_z"])
    if not band > zmin:
        raise SupportError("invalid_support: band_top_z must be above ref_min_z")
    top = max(_top(by[n]) for n in names)
    if kind == "place":
        if zmin < top - PLACE_PEN_TOL_M:
            raise SupportError(f"invalid_support: ref_min_z {zmin:.4f} below the support top {top:.4f} (would allow penetration)")
        if ref[2] < top - PLACE_PEN_TOL_M:
            raise SupportError("invalid_support: the support lies above the held object's reference point")
        if "footprint_margin" not in (c.get("lateral") or {}):
            raise SupportError("invalid_support: place contact needs lateral footprint containment")
    else:
        lat = c.get("lateral") or {}
        if "center" not in lat or not (0.0 < float(lat.get("tol", 1.0)) <= 0.003):
            raise SupportError("invalid_support: lid_seat needs lateral containment (center, tol <= 3 mm)")
        if zmin < top - LID_SKIRT_MAX_M:
            raise SupportError("invalid_support: lid seat depth beyond the skirt bound")
        if ref[2] < zmin:
            raise SupportError("invalid_support: lid already below its seat")
    return {"kind": kind, "names": names, "ref": ref, "ref_min_z": zmin, "band_top_z": band, "lateral": dict(c.get("lateral") or {}),
            "boxes": [by[n] for n in names]}


def trimmed_support(b: Dict, trim: float) -> Dict:
    """Support box with its top lowered by `trim` (kept >= 2 mm thick): it stays in the world for all links."""
    h = float(b["dims"][2]); nh = max(0.002, h - trim); bot = float(b["pos"][2]) - h / 2
    out = dict(b); out["dims"] = [b["dims"][0], b["dims"][1], nh]; out["pos"] = [b["pos"][0], b["pos"][1], bot + nh / 2]
    return out


def contact_check(H_seq, ref_seq, spec, pad=PAD) -> Dict:
    """Held object vs its declared support boxes along the path. Overlap of the held spheres with a (padded) support is
    allowed only inside the contact band (ref z <= band_top_z), never with the reference point below ref_min_z, and
    only with lateral containment (place: ref xy inside the support footprint shrunk by the margin; lid_seat: ref xy
    within tol of the cup axis). ref_min_z holds on every sample."""
    H = np.asarray(H_seq, float); R = np.asarray(ref_seq, float); viol = []; overlap = 0; lat_max = 0.0
    for k in range(len(R)):
        z = R[k, 2]; ov = any(path_clearance(H[k:k + 1], [b], (), pad=pad)["min_m"] < 0 for b in spec["boxes"])
        if spec["kind"] == "lid_seat":
            lat = float(np.linalg.norm(R[k, :2] - np.asarray(spec["lateral"]["center"][:2], float))); lat_ok = lat <= float(spec["lateral"]["tol"])
        else:
            lat = 0.0; lat_ok = any(_in_footprint(R[k, :2], b, float(spec["lateral"]["footprint_margin"])) for b in spec["boxes"])
        if z <= spec["band_top_z"]:
            lat_max = max(lat_max, lat)
        if z < spec["ref_min_z"]:
            viol.append((k, f"reference {1000 * (spec['ref_min_z'] - z):.1f} mm below the allowed contact depth"))
        elif ov:
            overlap += 1
            if z > spec["band_top_z"]:
                viol.append((k, "held object overlaps the support above the contact band"))
            elif not lat_ok:
                viol.append((k, f"held object in the contact band without lateral containment ({1000 * lat:.1f} mm)"))
    return {"kind": spec["kind"], "support": spec["names"], "overlap_samples": overlap, "violations": len(viol), "first_violation": viol[0] if viol else None,
            "ref_min_margin_mm": round(1000 * float((R[:, 2] - spec["ref_min_z"]).min()), 2), "lateral_max_in_band_mm": round(1000 * lat_max, 2)}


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


# orig15 F-SWING (60021): cuRobo's final IK seed ranking weighs the joint distance from the start state at its default 5.0
# against pose errors normalised by the tolerance, so a wrap-around branch of the +-360 deg joints (1/3/5/7) could rank first
# and the arm executed a ~1000 deg reconfiguration. Raise the start-distance weight (cuRobo's own ik_cspace_rank_weight);
# pose accuracy is still enforced by the success tolerance. CROSSBOT_IK_CSPACE_RANK_WEIGHT overrides it.
IK_CSPACE_RANK_WEIGHT = float(os.environ.get("CROSSBOT_IK_CSPACE_RANK_WEIGHT", "30"))

GRASP_PATH_TOL = (0.005, 0.0523599)      # insertion / lift straight-line tracking tolerance (m, rad): 5 mm, 3 deg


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
        cfg = MotionPlannerCfg.create(robot=str(planning_cfg_path()), scene_model=empty, collision_cache={"cuboid": CUBOID_CACHE, "mesh": 4}, self_collision_check=self_collision_check,
                                      max_goalset=16, interpolation_dt=interpolation_dt, graph_planner_algorithm="rrt",
                                      position_tolerance=0.004, orientation_tolerance=0.03,
                                      ik_cspace_rank_weight=IK_CSPACE_RANK_WEIGHT)
        self.mp = MotionPlanner(cfg)
        t = time.time(); self.mp.warmup(enable_graph=True, num_warmup_iterations=3); self.warmup_s = time.time() - t
        # link_base is bolted to the table top: its fitted spheres (+ the 6 mm buffer) always touch the table slab, which
        # would make every start state "in collision". It never moves, so drop it from world collision (self-collision
        # with the rest of the arm is unaffected).
        self.mp.disable_link_collision(["link_base"])
        self._attached = False
        self.joint_names = list(self.mp.joint_names)
        self.dof = len(self.joint_names)
        try:                 # fixBuild3w: the limits the planner actually enforces (reported by ping)
            lim = self.mp.kinematics.config.kinematics_config.joint_limits.position.cpu().numpy()
            self.joint_limits_deg = {n: [round(math.degrees(float(lim[0][i])), 2), round(math.degrees(float(lim[1][i])), 2)] for i, n in enumerate(self.joint_names)}
        except Exception as ex:      # noqa: BLE001
            self.joint_limits_deg = {"error": "%s: %s" % (type(ex).__name__, str(ex)[:120])}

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

    def _prep(self, side, obstacles, other_spheres, attach: Optional[Dict], q_start, other_held=None):
        if self._attached:                       # detach BEFORE swapping the world: detach re-enables the named obstacle
            try:
                self.mp.attachment_manager.detach()
            except Exception:
                pass
            self._attached = False
        # attach["support"] + attach["contact"]: the INTENDED contact at the end of this held segment (table / tray / drip
        # tray + plinth under a descent, the cup under a lid seat), validated against SUPPORT_KINDS (validate_contact).
        # The support stays in cuRobo's world for every link with its top trimmed by the contact band; the gate checks
        # the held object against the full support with the contact-band rule and the gripper unpadded.
        spec = validate_contact(attach, obstacles)
        support = set(spec["names"]) if spec else set()
        world = [trimmed_support(o, SUPPORT_TRIM_M[spec["kind"]]) if o.get("name") in support else o for o in obstacles]
        self._gate_ctx = {"obstacles": list(obstacles), "support": support, "contact": spec,
                          "other": [list(map(float, s)) for s in (other_spheres or [])] + [list(map(float, s)) for s in (other_held or [])]}
        self.mp.update_world(self._scene(side, world + ([attach["box"]] if attach else []), list(other_spheres or []) + list(other_held or [])))
        if attach:     # carried object: obstacle by name -> spheres on attached_object at the current joints
            if attach.get("spheres"):            # caller's model (world frame) -> planning frame of this arm
                Tb = self.base_inv[side]; S = [(Tb @ np.r_[s[:3], 1.0])[:3].tolist() + [float(s[3])] for s in attach["spheres"]]
                self.last_attach = attach_explicit(self.mp.attachment_manager, self._js(q_start), attach["box"]["name"], S, frame_pose=self._planning_frame_pose())
            else:
                self.last_attach = attach_capped(self.mp.attachment_manager, self._js(q_start), attach["box"]["name"], frame_pose=self._planning_frame_pose())
            self._attached = True
        self._held_S0 = self._attached_world(side, q_start) if attach else np.zeros((0, 4))     # for _held_gate

    # ---------------------------------------------------------------- ops
    def plan_pose(self, side, q_start, goal, obstacles, other_spheres=None, attach=None, max_attempts=8, upright=None, other_held=None, check_gripper=False):
        try:
            self._prep(side, obstacles, other_spheres, attach, q_start, other_held)
        except SupportError as e:
            return {"success": False, "status": str(e)}
        # fixBuild3w (coordinator): no plain plan_pose for arm moves. Goal-set IK (collision-checked, seeded from q_start, inside the
        # joint windows) ranked by joint travel (J1-6, joint 7 breaks ties), then plan_cspace to the best solutions in turn. cuRobo's
        # own plan_pose (first feasible IK, now also inside the windows) remains only as a disclosed fallback (how = "plan_pose
        # (unranked fallback)"; the station lists it as XARM-POSE-UNRANKED).
        r = None; how = None; rk = {"tried": []}
        try:
            res = self.mp.ik_solver.solve_goalset(self._goal(side, [goal]), return_seeds=16, current_state=self._js(q_start))
            sol = res.solution.reshape(-1, res.solution.shape[-1]).cpu().numpy(); okk = res.success.reshape(-1).cpu().numpy().astype(bool)
            q0 = np.asarray(q_start, float)[:7]; cands = []
            for i in range(len(sol)):
                if okk[i]:
                    cands.append((float(np.degrees(np.abs(sol[i, :6] - q0[:6])).sum()), float(np.degrees(abs(sol[i, 6] - q0[6]))), sol[i, :7].tolist()))
            cands.sort(key=lambda c: (c[0], c[1])); uniq = []
            for c in cands:
                if all(np.abs(np.asarray(c[2]) - np.asarray(u[2])).max() > 1e-3 for u in uniq):
                    uniq.append(c)
            rk["n_solutions"] = len(cands)
            for tv, j7, qg in uniq[:POSE_RANKED_TRIES]:
                r_ = self.mp.plan_cspace(self._js(qg), self._js(q_start), max_attempts=max_attempts)
                ok_ = r_ is not None and bool(r_.success.any())
                rk["tried"].append({"travel_deg": round(tv, 1), "j7_deg": round(j7, 1), "ok": ok_, "status": None if ok_ else str(getattr(r_, "status", None))})
                if ok_:
                    r = r_; how = "ik_rank + plan_cspace"; break
        except Exception as ex:      # noqa: BLE001
            rk["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:160])
        if r is None:
            r = self.mp.plan_pose(self._goal(side, [goal]), self._js(q_start), max_attempts=max_attempts); how = "plan_pose (unranked fallback)"
        ok = r is not None and bool(r.success.any())
        out = {"success": ok, "status": str(getattr(r, "status", None)) if r is not None else "none", "how": how, "ranked": rk}
        if attach:
            out["attach_info"] = getattr(self, "last_attach", None)
        if ok:
            out["traj"] = self._traj(r.get_interpolated_plan(), getattr(r, "path_buffer_last_tstep", None))
            self._held_gate(side, out, attach, obstacles, q_start, check_gripper)
            self._upright(side, out, upright)
        return out

    def plan_cspace(self, side, q_start, q_goal, obstacles, other_spheres=None, attach=None, max_attempts=8, other_held=None, check_gripper=False,
                    disable_contact=False, upright=None):
        """Collision-free trajectory to a JOINT configuration (cuRobo MotionPlanner.plan_cspace), checked against the current
        world. Used for the placement-memory re-pick: the goal is the stored release configuration, so the IK branch is the
        one that already held this cup there; the path is planned fresh, never replayed. disable_contact=True lets only the
        robot config's grasp-contact links (fingers, knuckles) touch, exactly as cuRobo's plan_grasp does for its grasp phase:
        the final regrasp segment ends with the fingers around the cup, which stays in the world for every other link."""
        try:
            self._prep(side, obstacles, other_spheres, attach, q_start, other_held)
        except SupportError as e:
            return {"success": False, "status": str(e)}
        contact = list(self.mp.kinematics.config.kinematics_config.grasp_contact_link_names or []) if (disable_contact and not attach) else []
        if contact: self.mp.disable_link_collision(contact)
        try:
            r = self.mp.plan_cspace(self._js(q_goal), self._js(q_start), max_attempts=max_attempts)
        finally:
            if contact: self.mp.enable_link_collision(contact); self.mp.disable_link_collision(["link_base"])
        ok = r is not None and bool(r.success.any())
        out = {"success": ok, "status": str(getattr(r, "status", None)) if r is not None else "none"}
        if attach:
            out["attach_info"] = getattr(self, "last_attach", None)
        if ok:
            out["traj"] = self._traj(r.get_interpolated_plan(), getattr(r, "path_buffer_last_tstep", None))
            self._held_gate(side, out, attach, obstacles, q_start, check_gripper)
            self._upright(side, out, upright)
        return out

    def _path_samples(self, side, q_list, q_start):
        """Batched FK along [q_start] + q_list, densified (joint-linear, densify_path) until no gripper/held sphere
        moves more than GATE_STEP_M between samples. Returns (tool 4x4 list, gripper spheres (N,G,4), held (N,H,4))."""
        t = self.torch; Q = np.asarray([q_start] + [list(q) for q in q_list], float)[:, :7]
        kp = self.mp.attachment_manager.kinematics_params
        gidx = np.concatenate([kp.get_sphere_index_from_link_name(l).cpu().numpy() for l in GRIPPER_LINKS])
        S0 = getattr(self, "_held_S0", np.zeros((0, 4)))

        def evaluate(Qd):
            X = t.zeros(len(Qd), self.dof, device="cuda"); X[:, :7] = t.tensor(Qd, dtype=t.float32, device="cuda")
            st = self.mp.compute_kinematics(self.JointState.from_position(X, joint_names=self.joint_names))
            P = st.tool_poses.get_link_pose("link_tcp"); pos = P.position.reshape(-1, 3).cpu().numpy(); quat = P.quaternion.reshape(-1, 4).cpu().numpy()
            sph = st.robot_spheres.reshape(len(Qd), -1, 4).cpu().numpy()[:, gidx]
            Tb = self.base[side]; G = np.concatenate([sph[..., :3] @ Tb[:3, :3].T + Tb[:3, 3], sph[..., 3:]], axis=-1)
            Ts = [Tb @ T_from(p, q) for p, q in zip(pos, quat)]; H = self._held_seq(Ts, S0)
            pts = np.concatenate([G[..., :3], H[..., :3]], axis=1) if H.size else G[..., :3]
            return pts, (Ts, G, H)
        _, (Ts, G, H) = densify_path(Q, evaluate)
        return Ts, G, H

    def _held_seq(self, Ts, S0):
        if not len(S0):
            return np.zeros((len(Ts), 0, 4))
        T0i = np.linalg.inv(Ts[0]); out = []
        for T in Ts:
            M = T @ T0i; out.append(np.c_[S0[:, :3] @ M[:3, :3].T + M[:3, 3], S0[:, 3]])
        return np.asarray(out)

    def _held_gate(self, side, out, attach, obstacles, q_start, check_gripper=False):
        """Independent clearance gate along the whole planned path (densified to <= 1 mm sphere motion):
        held-object spheres (rigid with the tool) vs padded boxes except the intended support, the other arm's spheres
        and its held object; gripper link spheres (finger/knuckle/base, drive at the planning lock = widest) vs all
        padded boxes and the other arm. cuRobo's own result is not trusted alone: its waypoint planner accepted
        targets inside the machine with the held object unchecked (docs section 8), and finger links were disabled in
        held slides (review 4fa8561: left finger 1.9-3.6 mm inside the steam wand). Pass needs certified >= 0."""
        if not (attach or check_gripper) or not out.get("success") or not out.get("traj"):
            return
        ctx = getattr(self, "_gate_ctx", {"obstacles": obstacles, "support": set(), "other": []})
        if not attach:
            self._held_S0 = np.zeros((0, 4))
        Ts, G, H = self._path_samples(side, out["traj"]["q"], q_start)
        skip = {"carried", "grasp_target"}
        boxes_all = [b for b in ctx["obstacles"] if b.get("name") not in skip]
        boxes_held = [b for b in boxes_all if b.get("name") not in ctx["support"]]
        gate = {"samples": int(G.shape[0])}
        res = {}
        if attach:
            if not H.size:
                out["success"] = False; out["status"] = "held_gate: no attached spheres"; out["rejected_traj"] = out.pop("traj"); return
            res["held"] = (path_clearance(H, boxes_held, ctx["other"]), path_clearance(H, boxes_held, ctx["other"], pad=0.0))
            spec = ctx.get("contact")
            if ctx["support"] and not spec:
                out["success"] = False; out["status"] = "held_gate: support without contact spec"; out["rejected_traj"] = out.pop("traj"); return
            if spec:
                T0i = np.linalg.inv(Ts[0]); ref_seq = np.asarray([(T @ T0i @ np.r_[spec["ref"], 1.0])[:3] for T in Ts])
                gate["contact"] = contact_check(H, ref_seq, spec)
        # gripper vs the intended-contact support (the cup under a lid seat, the tray under a lowered cup) is checked
        # UNPADDED: the fingers legitimately come within the 5 mm planning margin of the surface they place onto, but
        # they must not enter it. Every other box is checked padded.
        boxes_sup = [b for b in boxes_all if b.get("name") in ctx["support"]]
        # fixBuild3h: a box may carry a separate gripper padding (gripper_pad_scale) when the held object's margin to it was reduced
        # for one phase (slide out vs machine_base_plinth); the gripper keeps its full margin to that box
        boxes_grip = [dict(b, pad_scale=b["gripper_pad_scale"]) if "gripper_pad_scale" in b else b for b in boxes_held]
        pg = path_clearance(G, boxes_grip, ctx["other"])
        if boxes_sup:
            ps = path_clearance(G, boxes_sup, (), pad=0.0)
            if ps["certified_m"] < pg["certified_m"]:
                pg = dict(ps, obstacle=f"{ps['obstacle']} (support, unpadded)")
        res["gripper"] = (pg, path_clearance(G, boxes_all, ctx["other"], pad=0.0))
        for k, (padded, unpadded) in res.items():
            gate[k] = {"min_mm": round(padded["min_m"] * 1000, 2), "certified_mm": round(padded["certified_m"] * 1000, 2), "obstacle": padded["obstacle"],
                       "step_max_mm": round(padded["step_max_m"] * 1000, 2), "unpadded_min_mm": round(unpadded["min_m"] * 1000, 2), "unpadded_obstacle": unpadded["obstacle"]}
        out["gate"] = gate
        if "held" in gate:
            out["held_clearance_mm"] = gate["held"]["min_mm"]; out["held_clearance_obstacle"] = gate["held"]["obstacle"]
        bad = [k for k in gate if k in ("held", "gripper") and gate[k]["certified_mm"] < 0.0]
        if gate.get("contact", {}).get("violations"):
            cc = gate["contact"]
            out["success"] = False; out["status"] = f"contact_violation {cc['support']}: {cc['first_violation'][1]}"; out["rejected_traj"] = out.pop("traj"); return
        if bad:
            k = bad[0]
            out["success"] = False; out["status"] = f"{k}_clearance_violation {gate[k]['certified_mm']:.1f} mm ({gate[k]['obstacle']})"; out["rejected_traj"] = out.pop("traj")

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
        q = out["traj"]["q"]; tilts = [tilt_deg_from_tool(self.fk(side, q[i])["quat"], upright["axis_tool"]) for i in range(len(q))]
        out["max_tilt_deg"] = float(max(tilts))
        if out["max_tilt_deg"] > float(upright.get("max_tilt_deg", 15.0)):
            out["success"] = False; out["status"] = f"upright_violation max_tilt {out['max_tilt_deg']:.1f} deg"; out["rejected_traj"] = out.pop("traj")

    def plan_waypoints(self, side, q_start, waypoints, obstacles, other_spheres=None, attach=None, disable_contact=True,
                       path_tol=(0.01, math.radians(8)), final_tol=(0.004, math.radians(3)), upright=None, other_held=None, check_gripper=False):
        """Straight Cartesian segment(s) (approach / press / retreat), optionally with finger links allowed to touch.
        With an object held (attach) nothing is disabled: the fingers only need relief against the held object, which
        the robot config's self_collision_ignore already gives (attached_object vs fingers/knuckles/gripper base). Round 5
        kept attached_object enabled but still disabled the fingers; review 4fa8561 found the left finger inside the
        steam wand at the end of every slide."""
        try:
            self._prep(side, obstacles, other_spheres, attach, q_start, other_held)
        except SupportError as e:
            return {"success": False, "status": str(e)}
        contact = list(self.mp.kinematics.config.kinematics_config.grasp_contact_link_names or [])
        if attach:
            disable_contact = False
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
            self._held_gate(side, out, attach, obstacles, q_start, check_gripper)
            self._upright(side, out, upright)
        return out

    def check_path(self, side, q_path, obstacles, other_spheres=None, attach=None, other_held=None, check_gripper=True, max_step_rad=0.01):
        """Collision check of a GIVEN joint path against the current world (fixBuild3 follow-up: teach-and-repeat replays).
        The path is densified to <= max_step_rad per joint step, then (1) cuRobo's own exact feasibility check (the graph
        planner's sample feasibility: world cuboids padded by PAD, other-arm spheres, the attached held object, self
        collision, joint limits) on every sample, and (2) the independent clearance gate used for planned held segments
        (_held_gate: held object and gripper links, certified clearance >= 0 against padded boxes; support unpadded with the
        contact band). Fails closed if any sample is infeasible or the certified clearance is below the margin."""
        Q = np.asarray(q_path, float)[:, :7]
        if Q.ndim != 2 or len(Q) < 1:
            return {"success": False, "status": "empty path"}
        try:
            self._prep(side, obstacles, other_spheres, attach, Q[0].tolist(), other_held)
        except SupportError as e:
            return {"success": False, "status": str(e)}
        D = [Q[0]]
        for a, b in zip(Q[:-1], Q[1:]):
            n = max(1, int(np.ceil(np.abs(b - a).max() / max(max_step_rad, 1e-4))))
            D.extend(a + (b - a) * (i / n) for i in range(1, n + 1))
        D = np.asarray(D)
        out = {"samples": int(len(D)), "margin_mm": PAD * 1e3}
        gp = getattr(self.mp, "graph_planner", None); res = getattr(gp, "resources", None)
        if res is None or not hasattr(res, "check_samples_feasibility"):
            out.update(success=False, status="cuRobo feasibility check unavailable"); return out
        X = self.torch.zeros(len(D), self.dof, device="cuda"); X[:, :7] = self.torch.tensor(D, dtype=self.torch.float32, device="cuda")
        feas = []
        for i in range(0, len(D), 64):
            f = res.check_samples_feasibility(X[i:i + 64]).reshape(-1)
            feas.extend(bool(v) for v in f.cpu().numpy().tolist())
        bad = [i for i, v in enumerate(feas) if not v]
        out["curobo_infeasible"] = len(bad); out["curobo_first_infeasible"] = bad[0] if bad else None
        g = {"success": True, "traj": {"q": D.round(6).tolist(), "dt": 1 / 60}}
        self._held_gate(side, g, attach, obstacles, Q[0].tolist(), check_gripper)
        out["gate"] = g.get("gate")
        if bad:
            out.update(success=False, status="cuRobo: %d of %d samples in collision or infeasible (first at %d)" % (len(bad), len(D), bad[0])); return out
        if not g.get("success"):
            out.update(success=False, status=str(g.get("status"))); return out
        out.update(success=True, status="ok"); return out


    def attach_slots(self):
        """Live attached_object slot count (the collector picks the held-cup layout from it)."""
        try:
            return int(self.mp.attachment_manager.kinematics_params.get_sphere_index_from_link_name(ATTACHED_LINK).shape[0])
        except Exception:
            return ATTACH_SLOTS_DEFAULT

    def _goal_waypoints(self, side, waypoints):
        from curobo.types import GoalToolPose
        P = []; Q = []
        for pz in waypoints:
            T = self.base_inv[side] @ T_from(pz["pos"], pz["quat"]); P.append(T[:3, 3]); Q.append(R_to_quat(T[:3, :3]))
        n = len(P)
        pos = self.torch.tensor(np.array(P), dtype=self.torch.float32, device="cuda").reshape(1, n, 1, 1, 3)
        quat = self.torch.tensor(np.array(Q), dtype=self.torch.float32, device="cuda").reshape(1, n, 1, 1, 4)
        return GoalToolPose(tool_frames=self.mp.tool_frames, position=pos, quaternion=quat)

    def plan_grasp(self, side, q_start, grasps, obstacles, other_spheres=None, approach=0.10, lift=0.10, lift_axis="z", lift_sign=-1.0,
                   path_tol=GRASP_PATH_TOL, lift_path_tol=GRASP_PATH_TOL, double_pass=True):
        """Goalset of grasp poses -> approach (collision-free), linear insertion, linear lift (cuRobo 0.9 plan_grasp).
        cuRobo selects one goal from the set with its IK solver, whose ranking includes the joint distance from q_start
        (ik_cspace_rank_weight). The insertion and lift are TrajOpt phases that track a straight Cartesian reference from
        the reached approach pose; their tracking tolerance defaults to 2 cm / 10 deg in cuRobo, which let inserts bow 14 mm
        (r5 slot pick) and 84 mm (confirm-after run 1). We pass path_tol (default GRASP_PATH_TOL, 5 mm / 3 deg) and one
        time-optimal refinement pass (double_pass)."""
        self._prep(side, obstacles, other_spheres, None, q_start)
        r = self.mp.plan_grasp(self._goal(side, grasps), self._js(q_start), grasp_approach_offset=-abs(approach), grasp_lift_offset=float(lift_sign) * abs(lift),
                               grasp_approach_in_tool_frame=True, grasp_lift_in_tool_frame=True, grasp_lift_axis=lift_axis,   # tool z points down: -offset = up
                               use_double_pass_trajopt_for_constrained_phases=bool(double_pass),
                               grasp_path_tolerance=(float(path_tol[0]), float(path_tol[1])), lift_path_tolerance=(float(lift_path_tol[0]), float(lift_path_tol[1])))
        ok = r.success is not None and bool(r.success.any())
        out = {"success": ok, "status": str(getattr(r, "status", None)), "path_tol": [float(path_tol[0]), float(path_tol[1])], "n_goals": len(grasps)}
        for ph in ("approach_success", "grasp_success", "lift_success"):
            v = getattr(r, ph, None)
            out[ph] = bool(v.any()) if v is not None else None
        if ok:
            out["approach"] = self._traj(r.approach_interpolated_trajectory, r.approach_interpolated_last_tstep)
            out["grasp"] = self._traj(r.grasp_interpolated_trajectory, r.grasp_interpolated_last_tstep)
            out["lift"] = self._traj(r.lift_interpolated_trajectory, r.lift_interpolated_last_tstep)
            gi = getattr(r, "goalset_index", None)
            out["goal_index"] = int(gi.reshape(-1)[0].item()) if gi is not None else None
        return out

    def ik_rank(self, side, q_now, poses, obstacles, other_spheres=None, return_seeds=16, attach=None, other_held=None):
        """orig15 F-SWING: collision-checked IK (cuRobo IKSolver.solve_goalset) for ALL poses at once, seeded from and ranked
        against the current joints. Returns, per pose, the successful solution with the least joint travel from q_now
        (sum over joints 1-6 of |q - q_now|, deg; joint 7 = flange roll, reported as j7_deg, only breaks ties), so the caller can
        choose a candidate and refuse a large reconfiguration before
        any motion. At most 16 poses (the planner's max_goalset)."""
        poses = list(poses)[:16]
        try:
            self._prep(side, obstacles, other_spheres, attach, q_now, other_held)       # attach: carried cup moves with the hand in the IK collision check
        except SupportError as e:
            return {"success": False, "status": str(e), "per_pose": []}
        res = self.mp.ik_solver.solve_goalset(self._goal(side, poses), return_seeds=int(return_seeds), current_state=self._js(q_now))
        if res is None or res.solution is None:
            return {"success": False, "status": "ik returned None", "per_pose": []}
        sol = res.solution.reshape(-1, res.solution.shape[-1]).cpu().numpy()
        ok = res.success.reshape(-1).cpu().numpy().astype(bool)
        gi = res.goalset_index.reshape(-1).cpu().numpy().astype(int) if getattr(res, "goalset_index", None) is not None else np.zeros(len(sol), int)
        q0 = np.asarray(q_now, float)[:7]
        best = {}
        for i in range(len(sol)):
            if not ok[i] or i >= len(gi):
                continue
            g = int(gi[i])
            if g >= len(poses):
                continue
            tv = float(np.degrees(np.abs(sol[i, :6] - q0[:6])).sum()); j7 = float(np.degrees(abs(sol[i, 6] - q0[6])))
            if g not in best or (tv, j7) < (best[g]["travel_deg"], best[g]["j7_deg"]):
                best[g] = {"index": g, "q": sol[i, :7].round(6).tolist(), "travel_deg": round(tv, 1), "j7_deg": round(j7, 1)}
        per = sorted(best.values(), key=lambda d: (d["travel_deg"], d["j7_deg"]))
        return {"success": bool(per), "per_pose": per, "n_poses": len(poses), "n_solutions": int(ok.sum()), "rank_weight": IK_CSPACE_RANK_WEIGHT}

    def handle(self, m):
        op = m.pop("op")
        if op == "ping":
            return {"ok": True, "warmup_s": self.warmup_s, "joints": self.joint_names, "joint_windows": WINDOWS_ON, "joint_limits_deg": self.joint_limits_deg}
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
