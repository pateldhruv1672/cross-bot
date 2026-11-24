"""G1 standing HEIGHT-RESPONSE diagnostic (Cross-Bot, evaluation only). Derived from isaac_check.py.

No tray, no cups, no manipulation, no walking. The G1 (29-DoF + Revo2) stands on flat ground under the GR00T lower
policy with the arms HELD at the recorded dev25 seed-0 release posture (joint targets from the episode, so the arm mass
distribution matches the release), and the GR00T base-height command follows a short schedule of small steps and a
0.05 m/s ramp inside the supported range (wbc.GR00T RANGES height 0.50-0.80). Every policy tick (50 Hz) records the
command against the MEASURED pelvis and torso height, torso pitch, pelvis drift and foot support (ankle-roll link height
and slip). The run stops on instability (tilt > 15 deg, pelvis < 0.5 m, foot lift > 20 mm, pelvis drift > 0.10 m,
non-finite state). Measurements here come from the sim root/link state (stand-in for the robot's state estimate).

Original isaac_check header follows.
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
parser.add_argument("--lower", default="gr00t", choices=["agile", "gr00t"])
parser.add_argument("--history-init", default="state", choices=["state", "exported"])
parser.add_argument("--usd", default=os.path.expanduser("~/Dhruv/assets/g1_revo2/g1_revo2_pelvis_root/g1_revo2_pelvis_root.usda"))
parser.add_argument("--out", default=None)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--stand", type=float, default=10.0)
parser.add_argument("--walk", type=float, default=5.0)
parser.add_argument("--vx", type=float, default=0.4)
parser.add_argument("--reach-at", type=float, default=1.0, help="seconds into the walk when the arm target is set")
parser.add_argument("--settle", type=float, default=2.0, help="standing after the walk")
parser.add_argument("--physics-hz", type=int, default=200)
parser.add_argument("--hand-kp", type=float, default=2.0)
parser.add_argument("--hand-kd", type=float, default=0.05)
parser.add_argument("--hand-armature", type=float, default=1e-3,
                    help="reflected rotor inertia on finger joints [kg m^2]; the Revo2 links weigh 1-9 g, and without "
                         "armature the finger drives blow up within 0.04 s")
parser.add_argument("--no-gravity-comp", action="store_true")
parser.add_argument("--debug", type=int, default=0, help="print the first N policy ticks")
parser.add_argument("--video", action="store_true")
parser.add_argument("--arm-q", default=json.dumps({"left": [-0.017454976215958595, 0.5175102353096008, 0.07269390672445297, 0.6424578428268433, -1.4520840644836426, 0.7599561214447021, -0.8796338438987732], "right": [-0.05290466174483299, -0.4749727249145508, -0.07361996173858643, 0.6943250894546509, 1.4049463272094727, 0.7632269859313965, 0.9328688383102417]}),
                    help="held arm joint targets (default: recorded dev25 seed-0 unload posture, step 229)")
args = parser.parse_args()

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



ARMQ = json.loads(args.arm_q)
ARM_JOINTS_T = {n: float(v) for s_ in ("left", "right") for n, v in zip(M.ARM_JOINTS[s_], ARMQ[s_])}
# height schedule: (kind, value, duration). None = the policy default height (GR00T 0.74)
SCHED = [("hold", None, 6.0), ("hold", 0.73, 4.0), ("hold", 0.71, 4.0), ("hold", 0.74, 4.0),
         ("ramp", 0.665, None), ("hold", 0.665, 5.0), ("ramp", 0.74, None), ("hold", 0.74, 4.0)]
RAMP = 0.05
segs, t_acc, h_prev = [], 0.0, ctrl.lower.default_height
for kind, val, dur in SCHED:
    if kind == "ramp":
        dur = abs(val - h_prev) / RAMP
    segs.append({"kind": kind, "from": h_prev, "to": val if val is not None else ctrl.lower.default_height, "t0": t_acc, "t1": t_acc + dur,
                 "label": f"{kind} {'default' if val is None else round(val, 3)}"})
    t_acc += dur; h_prev = segs[-1]["to"]
t_end = t_acc
L_ANK = {s_: link_names.index(f"{s_}_ankle_roll_link") for s_ in ("left", "right")}


def h_cmd_at(t):
    for sg in segs:
        if sg["t0"] <= t < sg["t1"]:
            if sg["kind"] == "ramp":
                a = (t - sg["t0"]) / max(sg["t1"] - sg["t0"], 1e-9)
                return sg["from"] + a * (sg["to"] - sg["from"]), sg["label"]
            return sg["to"], sg["label"]
    return segs[-1]["to"], segs[-1]["label"]


dec = round(args.physics_hz / 50)
S = {"steps": 0, "ticks": 0, "fell_at": None, "stop": None, "log": [], "policy_ms": [], "err": None, "ref": None}
VIDEO = None
if args.video:
    try:
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402
        vc = RtxCamera("/World/VideoCam", tick_rate=10, translations=np.array([0.0, 0.0, 0.0]), orientations=np.array([1.0, 0, 0, 0]))
        vcu = UsdGeom.Camera(stage.GetPrimAtPath("/World/VideoCam"))
        vcu.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0)); vcu.GetFocalLengthAttr().Set(18.0)
        VIDEO = {"sensor": CameraSensor(vc, resolution=(540, 960), annotators=["rgb"]), "frames": 0}
    except Exception as ex:  # noqa: BLE001
        print("VIDEO_UNAVAILABLE", ex, flush=True)


def on_step(dt):
    try:
        S["steps"] += 1
        if S["steps"] % dec:
            return
        t = S["ticks"] * 0.02
        st, tr, R = read_state()
        h, label = h_cmd_at(t)
        cmd = W.BaseCommand(height=None if label == "hold default" else float(h))
        if "arm0" not in S:   # ramp the arms from the start pose to the held release posture over the first 2 s
            S["arm0"] = {n: float(ctrl.upper_goal[ctrl.upper_names.index(n)]) for n in ARM_JOINTS_T}
        a_ = min(1.0, t / 2.0)
        up = W.UpperBodyCommand("joint", joints={n: (1 - a_) * S["arm0"][n] + a_ * v for n, v in ARM_JOINTS_T.items()})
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
            S["stop"] = S["err"] = f"non-finite physics state at t={t:.2f}s"
            return
        Tt = link_pose(lt, L_TORSO)
        ank = {s_: link_pose(lt, L_ANK[s_])[:3, 3] for s_ in ("left", "right")}
        up_z = float(R[2, 2])
        if S["ref"] is None and t >= 5.0:          # reference after the initial settle, before the first height change
            S["ref"] = {"pelvis_xy": tr[:2].tolist(), "ank": {s_: ank[s_].tolist() for s_ in ank}}
        rec = {"t": round(t, 2), "seg": label, "h_cmd": round(float(h), 4), "h_cmd_sent": None if cmd.height is None else round(float(cmd.height), 4),
               "pelvis": [round(float(x), 5) for x in tr[:3]], "torso_z": round(float(Tt[2, 3]), 5),
               "torso_pitch_deg": round(math.degrees(math.asin(max(-1.0, min(1.0, -Tt[2, 0])))), 3),
               "tilt_deg": round(math.degrees(math.acos(max(-1, min(1, up_z)))), 3),
               "ankle": {s_: [round(float(x), 5) for x in ank[s_]] for s_ in ank},
               "q_legs_waist": [round(float(x), 4) for x in npy(art.get_dof_positions())[0][body][:15]],
               "q_arms": [round(float(x), 4) for x in npy(art.get_dof_positions())[0][body][15:29]]}
        if S["ref"] is not None:
            rec["drift_mm"] = round(1000 * float(np.linalg.norm(tr[:2] - np.array(S["ref"]["pelvis_xy"]))), 2)
            rec["foot_lift_mm"] = round(1000 * max(float(ank[s_][2] - S["ref"]["ank"][s_][2]) for s_ in ank), 2)
            rec["foot_slip_mm"] = round(1000 * max(float(np.linalg.norm(ank[s_][:2] - np.array(S["ref"]["ank"][s_][:2]))) for s_ in ank), 2)
            why = None
            if rec["tilt_deg"] > 15: why = f"tilt {rec['tilt_deg']} deg"
            elif tr[2] < 0.5: why = f"pelvis {tr[2]:.3f} m"
            elif rec["foot_lift_mm"] > 20: why = f"foot lift {rec['foot_lift_mm']} mm"
            elif rec["drift_mm"] > 100: why = f"pelvis drift {rec['drift_mm']} mm"
            if why and S["stop"] is None:
                S["stop"] = why; S["fell_at"] = round(t, 2) if rec["tilt_deg"] > 15 or tr[2] < 0.5 else S["fell_at"]
        S["log"].append(rec)
        S["ticks"] += 1
    except Exception:  # keep the error visible instead of silently stepping
        import traceback
        S["err"] = traceback.format_exc()


sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)
out = args.out or os.path.join(REPO, "runs", "g1_wbc", "height_response")
os.makedirs(out, exist_ok=True)
vid_dir = os.path.join(out, "video_frames")
wall0 = time.time(); fi = 0
while S["ticks"] * 0.02 < t_end and S["err"] is None and S["stop"] is None and time.time() - wall0 < 900:
    app.update(); fi += 1
    if VIDEO is not None and fi % 4 == 0:
        try:
            tr_ = npy(art.get_root_transforms())[0][:3]
            from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
            eye = tr_ + np.array([0.6, -2.2, 0.15]); tgt = tr_ + np.array([0.0, 0.0, -0.25])
            set_camera_view(eye=eye.tolist(), target=tgt.tolist(), camera_prim_path="/World/VideoCam")
            if not args.headless:
                set_camera_view(eye=eye.tolist(), target=tgt.tolist())
            rg, _ = VIDEO["sensor"].get_data("rgb")
            if rg is not None:
                from PIL import Image  # noqa: E402
                os.makedirs(vid_dir, exist_ok=True)
                Image.fromarray(np.array(rg.numpy()[..., :3], dtype=np.uint8)).save(os.path.join(vid_dir, f"{VIDEO['frames']:05d}.jpg"), quality=88)
                VIDEO["frames"] += 1
        except Exception as ex:  # noqa: BLE001
            print("VIDEO_ERROR", ex, flush=True); VIDEO = None
sub = None
tl.stop()
log = S["log"]


def seg_stats(sg):
    rows = [r for r in log if sg["t0"] <= r["t"] < sg["t1"]]
    if not rows:
        return None
    tgt = sg["to"]; z = np.array([r["pelvis"][2] for r in rows]); tz = np.array([r["torso_z"] for r in rows])
    last = [r for r in rows if r["t"] >= sg["t1"] - 1.0]
    zl = float(np.mean([r["pelvis"][2] for r in last])) if last else float("nan")
    out_ = {"label": sg["label"], "t0": round(sg["t0"], 2), "t1": round(sg["t1"], 2), "cmd_end": round(tgt, 4),
            "pelvis_start": round(float(z[0]), 4), "pelvis_end_mean_last1s": round(zl, 4),
            "steady_state_error_mm": round(1000 * (zl - tgt), 1),
            "torso_z_change_mm": round(1000 * float(np.mean([r["torso_z"] for r in last]) - tz[0]), 1) if last else None,
            "pelvis_change_mm": round(1000 * (zl - float(z[0])), 1),
            "pitch_range_deg": round(float(max(r["torso_pitch_deg"] for r in rows) - min(r["torso_pitch_deg"] for r in rows)), 3),
            "max_drift_mm": max((r.get("drift_mm", 0.0) for r in rows), default=None),
            "max_foot_lift_mm": max((r.get("foot_lift_mm", 0.0) for r in rows), default=None),
            "max_foot_slip_mm": max((r.get("foot_slip_mm", 0.0) for r in rows), default=None),
            "max_tilt_deg": round(float(max(r["tilt_deg"] for r in rows)), 3)}
    # settling time: first time after which |pelvis - final| stays within 2 mm
    fin = zl; ts = None
    for k in range(len(rows)):
        if all(abs(r["pelvis"][2] - fin) <= 0.002 for r in rows[k:]):
            ts = round(rows[k]["t"] - sg["t0"], 2); break
    out_["settle_time_s_2mm"] = ts
    if sg["kind"] == "ramp" or abs(sg["to"] - sg["from"]) > 1e-6:
        # lag: delay at which the commanded change is half achieved
        half = sg["from"] + 0.5 * (tgt - sg["from"])
        crossing = next((r["t"] for r in rows if (r["pelvis"][2] - half) * np.sign(tgt - sg["from"]) >= 0), None)
        cmd_half_t = sg["t0"] + (0.5 * (sg["t1"] - sg["t0"]) if sg["kind"] == "ramp" else 0.0)
        out_["half_change_delay_s"] = None if crossing is None else round(crossing - cmd_half_t, 2)
    return out_


res = {"tool": "crossbot/robots/g1/height_response_sim.py", "lower": args.lower, "default_height": ctrl.lower.default_height,
       "height_range": list(getattr(ctrl.lower, "RANGES", {}).get("height", (None, None))),
       "arm_q": ARMQ, "arm_q_source": "dev25 seed-0 episode step 229 (p_unload end), recorded arm joint positions",
       "physics_hz": args.physics_hz, "policy_hz": 50, "usd": args.usd, "z0": round(z0, 3),
       "stop": S["stop"], "error": S["err"], "fell_at_s": S["fell_at"], "sim_seconds": round(S["ticks"] * 0.02, 2),
       "wall_seconds": round(time.time() - wall0, 1), "schedule": segs, "segments": [seg_stats(sg) for sg in segs],
       "video_frames": VIDEO["frames"] if VIDEO else 0,
       "measurement_source": "sim root/link state (stand-in for the robot state estimator); evaluation only"}
json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
json.dump(log, open(os.path.join(out, "trace.json"), "w"))
print("G1_HEIGHT_JSON " + json.dumps({k: res[k] for k in ("stop", "error", "fell_at_s", "sim_seconds", "wall_seconds", "video_frames")}), flush=True)
for sg in res["segments"]:
    print("SEG", json.dumps(sg), flush=True)
app.close()
