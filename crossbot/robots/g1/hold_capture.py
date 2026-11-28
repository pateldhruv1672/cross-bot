"""Stationary held-tray sensor capture (coordinator request 2026-11-28, item B): pose helpers, no Isaac imports.

The G1 is posed kinematically (no physics: every rigid body disabled, joints disabled, no physics scene) at a fixed stance,
standing legs (GR00T default angles), arms by IK on the rim-pinch grasp of the café tray, fingers at the pinch command.
Link transforms come from the asset's own USD joints (localPos/Rot0/1, axis), so the render matches the robot's kinematics.
This is a SENSOR capture to check the clearance occlusion model on real renders; it is not a balanced hold, a carry or a
placement, and nothing moves while sensors record.
"""
import math
from typing import Dict, Optional

import numpy as np

LEG_WAIST_Q = dict(zip(
    ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
     "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
     "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
    [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0, 0.0, 0.0, 0.0]))   # wbc GR00T lower DEFAULT_ANGLES
PELVIS_STAND = 0.745                                                                     # tray_sim, GR00T lower
TRAY_X_TORSO = 0.30                                                                      # rim_pinch: tray 0.30 m ahead of torso_link


def _rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def hold_pose(tray_top_m: float, spec, stance=(5.15, 1.95, 90.0), tray_x_torso: float = TRAY_X_TORSO, model=None) -> Dict:
    """Joint values and world poses for the G1 standing at `stance` (x, y, yaw deg; pelvis at PELVIS_STAND) holding the tray
    with its rim top at tray_top_m (world). Tray frame: floor underside centre (crossbot.robots.g1.tray), long side along y."""
    from crossbot.robots.g1.model import default_model
    from crossbot.robots.g1.ik import ArmIK
    from crossbot.robots.g1.tray import TrayCarry
    from crossbot.robots.revo2 import Revo2Hand
    m = model or default_model()
    T_wp = np.eye(4); T_wp[:3, :3] = _rz(math.radians(stance[2])); T_wp[:3, 3] = [stance[0], stance[1], PELVIS_STAND]
    q = dict(LEG_WAIST_Q)
    T_pt = m.transform("pelvis", "torso_link", {k: q[k] for k in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")})
    T_w_torso = T_wp @ T_pt
    z_frame = tray_top_m - float(spec.height)                        # floor underside height
    T_w_tray = np.eye(4); T_w_tray[:3, :3] = T_w_torso[:3, :3] @ np.eye(3)
    T_w_tray[:3, :3] = _rz(math.radians(stance[2]))
    T_w_tray[:3, 3] = (T_w_torso @ np.array([tray_x_torso, 0.0, 0.0, 1.0]))[:3]; T_w_tray[2, 3] = z_frame
    rim = TrayCarry.rim_pinch(spec, model=m)
    T_torso_tray = np.linalg.inv(T_w_torso) @ T_w_tray
    ik_info = {}
    for side in ("left", "right"):
        ik = ArmIK(side, m)
        target = T_torso_tray @ rim["grasp"][side]
        best = None
        for q0 in (np.zeros(7), np.array([0.0, 0.3 if side == "left" else -0.3, 0.0, 1.0, 0.0, 0.0, 0.0])):
            qs, info = ik.solve(target, q0=q0, iters=600)
            if best is None or info["pos_err"] + 0.1 * info["rot_err"] < best[1]["pos_err"] + 0.1 * best[1]["rot_err"]:
                best = (qs, info)
        qs, info = best
        q.update(dict(zip(ik.joint_names, [float(v) for v in qs])))
        ik_info[side] = {"pos_err_mm": round(1000 * float(info["pos_err"]), 2), "rot_err_deg": round(math.degrees(float(info["rot_err"])), 2),
                         "q": [round(float(v), 4) for v in qs], "margin_rad": round(float(min(np.min(qs - ik.lo), np.min(ik.hi - qs))), 3)}
        hand = Revo2Hand(side, m)
        q.update({k: float(v) for k, v in hand.to_joint_targets(tuple(rim["pinch"])).items()})
    return {"q": q, "T_world_pelvis": T_wp, "T_world_tray": T_w_tray, "ik": ik_info, "pinch": list(rim["pinch"]),
            "tray_top_m": tray_top_m, "tray_frame_z_m": z_frame, "stance": list(stance)}


# ---------------------------------------------------------------- USD (pxr only)
def _np(m4):
    return np.array(m4, float).T                                       # Gf row-vector -> column-vector


def _gf(T):
    from pxr import Gf
    return Gf.Matrix4d(*np.asarray(T, float).T.flatten().tolist())


def _quat_m(q):
    w, x, y, z = q.GetReal(), *q.GetImaginary()
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _frame(pos, rot):
    T = np.eye(4); T[:3, :3] = _quat_m(rot); T[:3, 3] = [float(v) for v in pos]; return T


def _axis_rot(axis, a):
    v = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[str(axis)]
    from crossbot.robots.g1.ik import axis_angle
    T = np.eye(4); T[:3, :3] = axis_angle(np.array(v, float), float(a)); return T


def joint_tree(stage, robot_path: str) -> Dict:
    """{child link path: (parent link path, joint name, T0, T1, axis or None)} from the asset's USD joints under robot_path."""
    from pxr import Usd, UsdPhysics
    out = {}
    for p in Usd.PrimRange(stage.GetPrimAtPath(robot_path)):
        if not p.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(p); b0 = j.GetBody0Rel().GetTargets(); b1 = j.GetBody1Rel().GetTargets()
        if not b0 or not b1:
            continue
        ax = p.GetAttribute("physics:axis").Get() if p.IsA(UsdPhysics.RevoluteJoint) else None
        out[str(b1[0])] = (str(b0[0]), p.GetName(), _frame(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()),
                           _frame(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get()), ax)
    return out


def pose_links(stage, robot_path: str, q: Dict[str, float], T_world_pelvis: np.ndarray, pelvis_name: str = "pelvis") -> Dict:
    """Write every link's local transform so the pelvis sits at T_world_pelvis and each child follows its USD joint at q
    (radians; missing joints 0). Returns {link path: T_world} and the joints used/missing."""
    from pxr import Usd, UsdGeom
    tree = joint_tree(stage, robot_path)
    pelvis = next((c for c, v in tree.items() if c.rsplit("/", 1)[-1] == pelvis_name), None)
    if pelvis is None:
        raise RuntimeError("no pelvis link in the USD joints under " + robot_path)
    kids = {}
    for c, (par, *_r) in tree.items():
        kids.setdefault(par, []).append(c)
    W = {pelvis: np.asarray(T_world_pelvis, float)}
    order, stack = [], [pelvis]
    while stack:
        n = stack.pop(0); order.append(n); stack += sorted(kids.get(n, []))
    used, missing = [], []
    for c in order[1:]:
        par, jn, T0, T1, ax = tree[c]
        a = 0.0
        if ax is not None:
            if jn in q:
                a = float(q[jn]); used.append(jn)
            else:
                missing.append(jn)
        W[c] = W[par] @ T0 @ (_axis_rot(ax, a) if ax is not None else np.eye(4)) @ np.linalg.inv(T1)
    cache = UsdGeom.XformCache()
    for c in order:                                                   # parents first: local = inv(parent world) @ world
        prim = stage.GetPrimAtPath(c); parent = prim.GetParent()
        Tpar = W[str(parent.GetPath())] if str(parent.GetPath()) in W else _np(cache.GetLocalToWorldTransform(parent))
        xf = UsdGeom.Xformable(prim); xf.ClearXformOpOrder()
        xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(_gf(np.linalg.inv(Tpar) @ W[c]))
    return {"world": W, "joints_used": sorted(set(used)), "joints_missing_q0": sorted(set(missing)), "pelvis": pelvis}


def world_T(stage, path: str) -> np.ndarray:
    from pxr import UsdGeom
    return _np(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path)))


def freeze_physics(stage) -> Dict:
    """No simulation at all: remove physics scenes, disable every rigid body and joint, drop articulation roots."""
    from pxr import Usd, UsdPhysics
    n = {"scenes": 0, "bodies": 0, "joints": 0, "articulations": 0}
    for p in list(stage.Traverse()):
        if p.IsA(UsdPhysics.Scene):
            p.SetActive(False); n["scenes"] += 1                      # deactivate (works for prims coming from references)
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False); n["bodies"] += 1
        if p.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(p).CreateJointEnabledAttr(False); n["joints"] += 1
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            p.RemoveAPI(UsdPhysics.ArticulationRootAPI); n["articulations"] += 1
    return n


def pose_tray(stage, tray_path: str, T_world_trayframe: np.ndarray, lo, hi, yaw_off_deg: float) -> np.ndarray:
    """Place the tray prim so its local floor-underside centre (bounds lo/hi, long side rotated by yaw_off_deg into y) sits
    at the tray frame. Returns the prim's world transform."""
    from pxr import UsdGeom
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    T_off = np.eye(4); T_off[:3, 3] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
    R_off = np.eye(4); R_off[:3, :3] = _rz(math.radians(yaw_off_deg))
    prim = stage.GetPrimAtPath(tray_path); parent = prim.GetParent()
    sc = np.linalg.norm(_np(UsdGeom.XformCache().GetLocalToWorldTransform(prim))[:3, :3], axis=0)   # keep the authored scale
    S = np.diag(list(np.where(sc > 0, sc, 1.0)) + [1.0])
    T_prim = np.asarray(T_world_trayframe, float) @ np.linalg.inv(R_off) @ S @ np.linalg.inv(T_off)
    Tpar = _np(UsdGeom.XformCache().GetLocalToWorldTransform(parent))
    xf = UsdGeom.Xformable(prim); xf.ClearXformOpOrder()
    xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(_gf(np.linalg.inv(Tpar) @ T_prim))
    return T_prim
