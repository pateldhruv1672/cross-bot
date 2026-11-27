"""G1 lower-body A-to-B benchmark segment (Dhruv 12:52): stand, walk A->B 2 m at 0.15 m/s, stop command, hold >= 5 s.
Derived from isaac_check.py (same robot USD, ground, 200 Hz physics, 50 Hz policy, each controller's own gains). Identical
command schedule, open-loop stop trigger (walk command for dist/vx seconds), fixed side camera and floor marks A/B for both
lower bodies. Logs pelvis and both ankles (simulator truth, benchmark scoring only) at 50 Hz.

Original isaac_check description:
Isaac Sim physics check of the G1 whole-body controller (Cross-Bot).

Loads the G1 29-DoF + BrainCo Revo2 USD (converted from unitree_ros g1_29dof_mode_15_brainco_hand.urdf; Spark copy
~/Dhruv/assets/g1_revo2/g1_revo2_pelvis_root), releases its world pin, and runs G1WholeBodyController at 50 Hz with
PhysX at 200 Hz on a flat ground. Schedule: stand, walk forward, and while walking move the right wrist to an IK
target in torso_link. Every policy tick logs pelvis height, tilt, position, and the PHYSICAL wrist error (link poses
from PhysX, wrist relative to torso, vs the target), not just the IK solution.

Run (Spark): ~/Dhruv/IsaacSim/_build/linux-aarch64/release/python.sh crossbot/robots/g1/isaac_check.py \
    --lower agile --headless --out runs/g1_wbc/agile
Without --headless the window opens on the Spark desktop (DISPLAY=:1).
"""
import argparse
import json
import math
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--lower", default="agile", choices=["agile", "gr00t"])
parser.add_argument("--history-init", default="state", choices=["state", "exported"])
parser.add_argument("--usd", default=os.path.expanduser("~/Dhruv/assets/g1_revo2/g1_revo2_pelvis_root/g1_revo2_pelvis_root.usda"))
parser.add_argument("--out", default=None)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--stand", type=float, default=5.0, help="standing before the walk command (both controllers)")
parser.add_argument("--dist", type=float, default=2.0, help="A to B distance [m]")
parser.add_argument("--vx", type=float, default=0.15)
parser.add_argument("--walk", type=float, default=None, help="walk command duration; default dist / vx (open-loop, identical for both)")
parser.add_argument("--cam-hz", type=float, default=25.0)
parser.add_argument("--reach-at", type=float, default=1.0, help="seconds into the walk when the arm target is set")
parser.add_argument("--settle", type=float, default=8.0, help="zero command after the stop command (>= 5 s, Dhruv 12:52)")
parser.add_argument("--physics-hz", type=int, default=200)
parser.add_argument("--hand-kp", type=float, default=2.0)
parser.add_argument("--hand-kd", type=float, default=0.05)
parser.add_argument("--hand-armature", type=float, default=1e-3,
                    help="reflected rotor inertia on finger joints [kg m^2]; the Revo2 links weigh 1-9 g, and without "
                         "armature the finger drives blow up within 0.04 s")
parser.add_argument("--no-gravity-comp", action="store_true")
parser.add_argument("--debug", type=int, default=0, help="print the first N policy ticks")
args = parser.parse_args()
if args.walk is None:
    args.walk = args.dist / args.vx
args.reach_at = 1e9                      # no arm reach in the A-to-B segment: arms hold the policy default (= cafe walking posture, tray_sim "hold")

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless, "width": 1600, "height": 900})

import numpy as np  # noqa: E402
import omni.physx  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
from crossbot.robots.g1 import model as M  # noqa: E402
from crossbot.robots.g1 import wbc as W  # noqa: E402
from crossbot.robots.g1.ik import quat_xyzw_to_matrix, rot_log  # noqa: E402

ROBOT = "/World/G1"
ctx = omni.usd.get_context()
ctx.new_stage()
for _ in range(5):
    app.update()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr(9.81)
PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateTimeStepsPerSecondAttr(args.physics_hz)
ground = UsdGeom.Cube.Define(stage, "/World/Ground")
ground.CreateSizeAttr(1.0)
ground.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
ground.AddScaleOp().Set(Gf.Vec3f(200, 200, 0.1))
UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
mat = UsdPhysics.MaterialAPI.Apply(stage.DefinePrim("/World/GroundMaterial", "Material"))
mat.CreateStaticFrictionAttr(1.0); mat.CreateDynamicFrictionAttr(1.0); mat.CreateRestitutionAttr(0.0)
from pxr import UsdShade  # noqa: E402
UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath("/World/GroundMaterial")),
                                                         UsdShade.Tokens.strongerThanDescendants, "physics")
UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(3000)
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(600)
for nm_, x_, col_ in (("A", 0.0, (0.85, 0.1, 0.1)), ("B", args.dist, (0.1, 0.65, 0.2))):   # visual floor marks, no collision
    mk = UsdGeom.Cube.Define(stage, f"/World/Mark{nm_}"); mk.CreateSizeAttr(1.0)
    mk.AddTranslateOp().Set(Gf.Vec3d(x_, 0, 0.001)); mk.AddScaleOp().Set(Gf.Vec3f(0.03, 0.8, 0.002))
    mk.CreateDisplayColorAttr([Gf.Vec3f(*col_)])
import omni.replicator.core as rep  # noqa: E402
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
CAM = "/World/BenchCam"; cam_ = UsdGeom.Camera.Define(stage, CAM)
cam_.GetFocalLengthAttr().Set(18.0); cam_.GetHorizontalApertureAttr().Set(20.955); cam_.GetVerticalApertureAttr().Set(11.79)
cam_.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))
set_camera_view(eye=[args.dist / 2, -3.6, 1.25], target=[args.dist / 2, 0.0, 0.55], camera_prim_path=CAM)
rp_ = rep.create.render_product(CAM, (1280, 720)); ann_ = rep.AnnotatorRegistry.get_annotator("rgb"); ann_.attach([rp_])

# initial pelvis height from URDF FK at the policy's default pose (+ sole clearance)
ctrl = W.G1WholeBodyController(args.lower, history_init=args.history_init, gravity_comp=not args.no_gravity_comp)
q0 = ctrl.lower.default_q.copy()
model = M.default_model()
ank = model.transform("pelvis", "left_ankle_roll_link", dict(zip(M.BODY_JOINTS, q0)))
z0 = float(-ank[2, 3] + 0.06)
robot = stage.DefinePrim(ROBOT, "Xform")
robot.GetReferences().AddReference(args.usd)
UsdGeom.Xformable(robot).AddTranslateOp().Set(Gf.Vec3d(0, 0, z0))
for _ in range(10):
    app.update()

# release the world pin (fixed joint from the robot root Xform to the pelvis), as Simwright teleop does
pins = []
for p in stage.Traverse():
    if str(p.GetPath()).startswith(ROBOT) and p.IsA(UsdPhysics.FixedJoint):
        fj = UsdPhysics.FixedJoint(p)
        b0 = [str(x) for x in fj.GetBody0Rel().GetTargets()]
        b1 = [str(x) for x in fj.GetBody1Rel().GetTargets()]
        rigid0 = b0 and stage.GetPrimAtPath(b0[0]).HasAPI(UsdPhysics.RigidBodyAPI)
        if b1 and b1[0].endswith("/pelvis") and not rigid0:
            p.GetAttribute("physics:jointEnabled").Set(False) if p.GetAttribute("physics:jointEnabled") else \
                p.CreateAttribute("physics:jointEnabled", Sdf.ValueTypeNames.Bool).Set(False)
            pins.append(str(p.GetPath()))
# Asset fix (stage only, the USD file is untouched): the URDF gives the left fingertip joints lower = upper = 1 rad
# while they sit at 0, and the right ones 0..0. PhysX then fights a 1 rad limit violation and the hand explodes within
# 0.12 s even with all drives off. Lock every zero-range revolute joint at 0.
locked = []
for p in stage.Traverse():
    if str(p.GetPath()).startswith(ROBOT) and p.IsA(UsdPhysics.RevoluteJoint):
        j = UsdPhysics.RevoluteJoint(p)
        lo_, hi_ = j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()
        if lo_ is not None and hi_ is not None and abs(hi_ - lo_) < 1e-6:
            j.GetLowerLimitAttr().Set(0.0); j.GetUpperLimitAttr().Set(0.0)
            locked.append((p.GetName(), round(float(lo_), 3)))
art_root = next(str(p.GetPath()) for p in stage.Traverse()
                if str(p.GetPath()).startswith(ROBOT) and p.HasAPI(UsdPhysics.ArticulationRootAPI))
print("articulation root", art_root, "released pins", pins, "locked zero-range joints", locked, "z0", round(z0, 3), flush=True)

tl = omni.timeline.get_timeline_interface()
tl.play()
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402

view = None
for _ in range(200):
    app.update()
    view = SimulationManager.get_physics_sim_view()
    if view is not None:
        break
backend = SimulationManager.get_backend() or "numpy"
art = view.create_articulation_view(art_root)
assert art is not None and art.count == 1, "articulation not found"
if backend == "torch":
    import torch


def npy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy().astype(np.float64).copy()
    return np.array(x, dtype=np.float64, copy=True)


raw_q = art.get_dof_positions()
raw_g = art.get_dof_stiffnesses()
dev, gdev = getattr(raw_q, "device", None), getattr(raw_g, "device", None)


def ten(a, gain=False):
    a = np.ascontiguousarray(a, dtype=np.float32)
    return torch.as_tensor(a, device=gdev if gain else dev) if backend == "torch" else a


idx0 = torch.tensor([0], dtype=torch.int32, device=dev) if backend == "torch" else np.array([0], dtype=np.int32)
dof_names = list(art.shared_metatype.dof_names)
link_names = list(art.shared_metatype.link_names)
dof = {n: i for i, n in enumerate(dof_names)}
body = np.array([dof[n] for n in M.BODY_JOINTS])
hand_names = [n for n in ctrl.hands.joint_targets() if n in dof]
hand = np.array([dof[n] for n in hand_names])
L_TORSO, L_WRIST = link_names.index("torso_link"), link_names.index("right_wrist_yaw_link")
L_PELVIS = link_names.index("pelvis")
L_LF, L_RF = link_names.index("left_ankle_roll_link"), link_names.index("right_ankle_roll_link")

# initial joint state = default pose, gains from the controller
q = npy(raw_q); q[0, body] = q0
art.set_dof_positions(ten(q), idx0)
art.set_dof_velocities(ten(np.zeros_like(q)), idx0)
targets = q.copy()
art.set_dof_position_targets(ten(targets), idx0)
kp_all, kd_all = npy(raw_g), npy(art.get_dof_dampings())
kp_all[0, hand] = args.hand_kp; kd_all[0, hand] = args.hand_kd
if args.hand_armature > 0:
    arm_ = npy(art.get_dof_armatures()); arm_[0, hand] = args.hand_armature
    art.set_dof_armatures(ten(arm_), idx0)


ff = np.zeros_like(q)


def read_state():
    qq, qd = npy(art.get_dof_positions())[0], npy(art.get_dof_velocities())[0]
    tr, vel = npy(art.get_root_transforms())[0], npy(art.get_root_velocities())[0]
    R = quat_xyzw_to_matrix(tr[3:7])
    return W.RobotState(tr[3:7], R.T @ vel[3:6], qq[body], qd[body]), tr, R


def link_pose(lt, i):
    T = np.eye(4); T[:3, :3] = quat_xyzw_to_matrix(lt[i, 3:7]); T[:3, 3] = lt[i, :3]
    return T


dec = round(args.physics_hz / 50)
t_reach = args.stand + args.reach_at
t_walk_end = args.stand + args.walk
t_end = t_walk_end + args.settle
# right wrist target in torso_link: reachable config, forward and below the shoulder
target = ctrl.ik["right"].fk(np.array([-0.6, -0.3, 0.2, 0.9, 0.0, 0.3, 0.0]))
S = {"steps": 0, "ticks": 0, "fell_at": None, "log": [], "policy_ms": [], "err": None}


def on_step(dt):
    try:
        S["steps"] += 1
        if S["steps"] % dec:
            return
        t = S["ticks"] * 0.02
        st, tr, R = read_state()
        walking = args.stand <= t < t_walk_end
        cmd = W.BaseCommand(vx=args.vx if walking else 0.0)
        up = W.UpperBodyCommand("ee", right_pose=target, right_hand="pinch") if t >= t_reach else W.UpperBodyCommand("hold")
        t0 = time.perf_counter()
        out = ctrl.step(cmd, st, up)
        S["policy_ms"].append((time.perf_counter() - t0) * 1000)
        targets[0, body] = out.q_target
        for n, v in out.hand_targets.items():
            if n in dof:
                targets[0, dof[n]] = v
        if S["ticks"] % 50 == 0 or S["ticks"] == 0:
            kp_all[0, body] = out.kp; kd_all[0, body] = out.kd
            art.set_dof_stiffnesses(ten(kp_all, gain=True), idx0); art.set_dof_dampings(ten(kd_all, gain=True), idx0)
        art.set_dof_position_targets(ten(targets), idx0)
        ff[0, body] = out.tau_ff
        art.set_dof_actuation_forces(ten(ff, gain=True), idx0)
        lt = npy(art.get_link_transforms())[0]
        if not np.all(np.isfinite(lt)):
            S["fell_at"] = S["fell_at"] if S["fell_at"] is not None else round(t, 2)
            S["err"] = f"non-finite physics state at t={t:.2f}s"
            return
        Tw = np.linalg.inv(link_pose(lt, L_TORSO)) @ link_pose(lt, L_WRIST)
        up_z = float(R[2, 2])
        rec = {"t": round(t, 2), "phase": "walk" if walking else ("stand" if t < args.stand else "settle"), "vx_cmd": cmd.vx, "policy": args.lower,
               "lf": [round(float(x), 4) for x in lt[L_LF, :3]], "rf": [round(float(x), 4) for x in lt[L_RF, :3]],
               "pelvis": [round(float(x), 4) for x in tr[:3]], "tilt_deg": round(math.degrees(math.acos(max(-1, min(1, up_z)))), 2),
               "yaw_deg": round(math.degrees(math.atan2(R[1, 0], R[0, 0])), 2)}
        if t >= t_reach:
            rec["wrist_err_mm"] = round(float(np.linalg.norm(Tw[:3, 3] - target[:3, 3])) * 1000, 2)
            rec["wrist_rot_err_deg"] = round(math.degrees(float(np.linalg.norm(rot_log(target[:3, :3] @ Tw[:3, :3].T)))), 2)
            rec["ik_err_mm"] = round(out.info["ik"]["right"]["pos_err"] * 1000, 3)
        if args.debug and S["ticks"] < args.debug:
            qd_all = npy(art.get_dof_velocities())[0]
            i = int(np.abs(qd_all).argmax())
            print("DBG", S["ticks"], S["steps"], np.round(tr[:3], 3).tolist(), "maxqd", round(float(qd_all[i]), 2), dof_names[i],
                  "legs_tgt", np.round(out.q_target[:12], 2).tolist(), flush=True)
        S["log"].append(rec)
        if S["fell_at"] is None and (tr[2] < 0.35 or up_z < 0.5):
            S["fell_at"] = round(t, 2)
        S["ticks"] += 1
    except Exception as e:  # keep the error visible instead of silently stepping
        import traceback
        S["err"] = traceback.format_exc()


sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)
wall0 = time.time()
import cv2  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("cafe_record", os.path.join(REPO, "crossbot", "agents", "team", "core", "cafe_record.py"))
_cr = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_cr)          # file only: the agents package imports langgraph
JpegRec, build_videos = _cr.JpegRec, _cr.build_videos
OUT_DIR = args.out or os.path.join(REPO, "runs", "g1_wbc", args.lower)
recd = JpegRec(os.path.join(OUT_DIR, "rec")); next_f = 0.0
LABEL = {"agile": "AGILE (WBC-AGILE Velocity-Height)", "gr00t": "GR00T (Balance/Walk)"}[args.lower]
while S["ticks"] * 0.02 < t_end and S["err"] is None and (S["fell_at"] is None or S["ticks"] * 0.02 < S["fell_at"] + 1.0) and time.time() - wall0 < 1500:
    app.update()
    t_now = S["ticks"] * 0.02
    if t_now >= next_f:
        d_ = ann_.get_data()
        if d_ is not None and getattr(d_, "size", 0):
            img_ = np.ascontiguousarray(np.asarray(d_)[..., :3], dtype=np.uint8).copy()
            ph_ = "standing" if t_now < args.stand else ("walking A->B, cmd 0.15 m/s" if t_now < t_walk_end else f"STOP command (+{t_now - t_walk_end:.1f} s)")
            cv2.putText(img_, LABEL, (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 3, cv2.LINE_AA)
            cv2.putText(img_, f"t = {t_now:5.2f} s   {ph_}   1x   physics {args.physics_hz} Hz", (24, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
            recd.frame("side", t_now, img_)
        next_f += 1.0 / args.cam_hz
sub = None
tl.stop()

log = S["log"]


def phase(name, lo=None, hi=None):
    r = [x for x in log if x["phase"] == name and (lo is None or x["t"] >= lo) and (hi is None or x["t"] < hi)]
    return r


def summ(rows):
    if not rows:
        return {}
    z = [r["pelvis"][2] for r in rows]; tilt = [r["tilt_deg"] for r in rows]
    return {"seconds": round(rows[-1]["t"] - rows[0]["t"] + 0.02, 2), "pelvis_z_mean": round(float(np.mean(z)), 4),
            "pelvis_z_min": round(float(np.min(z)), 4), "tilt_mean_deg": round(float(np.mean(tilt)), 2),
            "tilt_max_deg": round(float(np.max(tilt)), 2),
            "xy_start": rows[0]["pelvis"][:2], "xy_end": rows[-1]["pelvis"][:2],
            "distance_m": round(float(np.linalg.norm(np.subtract(rows[-1]["pelvis"][:2], rows[0]["pelvis"][:2]))), 3),
            "yaw_change_deg": round(rows[-1]["yaw_deg"] - rows[0]["yaw_deg"], 2)}


walk = phase("walk")
reach = [r for r in log if "wrist_err_mm" in r]
reach_settled = [r for r in reach if r["t"] >= t_reach + 1.0]
res = {"lower": args.lower, "history_init": args.history_init, "gravity_comp": not args.no_gravity_comp, "physics_hz": args.physics_hz, "policy_hz": 50,
       "backend": backend, "usd": args.usd, "released_pins": pins, "locked_zero_range_joints": locked, "z0": round(z0, 3), "fell_at_s": S["fell_at"],
       "error": S["err"], "sim_seconds": round(S["ticks"] * 0.02, 2), "wall_seconds": round(time.time() - wall0, 1),
       "policy_ms_median": round(float(np.median(S["policy_ms"])), 3) if S["policy_ms"] else None,
       "stand": summ(phase("stand")), "stand_last5s": summ(phase("stand", args.stand - 5.0)),
       "walk": summ(walk), "walk_vx_cmd": args.vx,
       "walk_speed_mps": round(summ(walk).get("distance_m", 0.0) / max(args.walk, 1e-6), 3) if walk else None,
       "settle": summ(phase("settle")),
       "reach": {"target_xyz_torso": [round(float(x), 4) for x in target[:3, 3]], "starts_at_s": t_reach,
                 "ik_err_mm_final": reach[-1]["ik_err_mm"] if reach else None,
                 "wrist_err_mm_settled_median": round(float(np.median([r["wrist_err_mm"] for r in reach_settled])), 2) if reach_settled else None,
                 "wrist_err_mm_settled_max": round(float(np.max([r["wrist_err_mm"] for r in reach_settled])), 2) if reach_settled else None,
                 "wrist_err_mm_walking_median": round(float(np.median([r["wrist_err_mm"] for r in reach_settled if r["phase"] == "walk"])), 2) if [r for r in reach_settled if r["phase"] == "walk"] else None,
                 "wrist_rot_err_deg_settled_median": round(float(np.median([r["wrist_rot_err_deg"] for r in reach_settled])), 2) if reach_settled else None}}
def _steps(rows, thr=0.012):
    n, st = 0, {}
    for r in rows:
        for s_, k_ in (("l", "lf"), ("r", "rf")):
            z_ = r[k_][2]; base = st.setdefault(s_, {"min": z_, "up": False})
            base["min"] = min(base["min"], z_)
            if not base["up"] and z_ - base["min"] > thr:
                base["up"] = True; n += 1
            elif base["up"] and z_ - base["min"] < 0.004:
                base["up"] = False
    return n
post = [r for r in log if r["t"] >= t_walk_end]
pre_stop = [r for r in log if r["t"] < t_walk_end]
ab = {"A_x": 0.0, "B_x": args.dist, "stop_cmd_t": round(t_walk_end, 2)}
if pre_stop and post:
    p0 = np.array(pre_stop[-1]["pelvis"][:2]); pe = np.array(post[-1]["pelvis"][:2])
    mv = [np.linalg.norm(np.array(r["pelvis"][:2]) - pe) for r in post]
    settle_t = next((post[i]["t"] - t_walk_end for i in range(len(post)) if max(mv[i:]) < 0.01), None)
    yaw0 = pre_stop[-1]["yaw_deg"]
    last5 = [r for r in post if r["t"] >= post[-1]["t"] - 5.0]
    mid = np.array([[(r["lf"][0] + r["rf"][0]) / 2, (r["lf"][1] + r["rf"][1]) / 2] for r in last5]); pel = np.array([r["pelvis"][:2] for r in last5])
    sw = pel - mid; sw = sw - sw.mean(0); swr = np.linalg.norm(sw, axis=1)
    ab.update(pelvis_x_at_stop_cmd=round(float(p0[0]), 3), pelvis_x_final=round(float(pe[0]), 3), reached_B=bool(pe[0] >= args.dist - 0.05),
              final_minus_B_m=round(float(pe[0] - args.dist), 3), lateral_final_m=round(float(pe[1]), 3),
              stop_transient={"fwd_m": round(float(pe[0] - p0[0]), 3), "left_m": round(float(pe[1] - p0[1]), 3), "dist_m": round(float(np.linalg.norm(pe - p0)), 3),
                              "yaw_deg": round(post[-1]["yaw_deg"] - yaw0, 2), "settle_s": None if settle_t is None else round(settle_t, 2),
                              "steps_after_stop": _steps(post)},
              walk_mean_speed_mps=round(float(p0[0] - pre_stop[[r["phase"] for r in pre_stop].index("walk")]["pelvis"][0]) / args.walk, 3) if "walk" in [r["phase"] for r in pre_stop] else None,
              sway_last5s={"rms_m": round(float(np.sqrt(np.mean(swr ** 2))), 4), "range_m": round(float(np.ptp(sw, axis=0).max()), 4)},
              tilt_max_deg_after_stop=max(r["tilt_deg"] for r in post))
res["a_to_b"] = ab
recd.close()
res["video"] = build_videos(os.path.join(OUT_DIR, "rec"), args.cam_hz, tile=(1280, 720), order=("side",))
out = OUT_DIR
os.makedirs(out, exist_ok=True)
json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=2)
json.dump(log, open(os.path.join(out, "trace.json"), "w"))
print("G1_AB_JSON " + json.dumps(res), flush=True)
app.close()
