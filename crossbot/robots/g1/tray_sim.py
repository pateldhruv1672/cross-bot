"""Isaac Sim trials for issue #5: the G1 picks up a loaded serving tray with both Revo2 hands and carries it.

One visible Isaac window, several independent robots side by side (seeds x variants), one shared physics clock.
Per robot: G1 29-DoF + Revo2 USD, a wooden tray (coffee-lab tray dimensions, procedural colliders), 2 full mugs +
2 full espresso cups as rigid proxies (cup + liquid mass at the filled-cup centre of mass), a support stand.
Trial: stand and settle -> hands to the measured tray (pre-grasp) -> close in with a bounded preload -> close fingers ->
lift 3 cm -> support stand removed (collision off) -> scenario. The tray is held only by contact and friction.

Variants: 'before' = existing controller holding the grasp-time arm pose in the torso frame, raw step velocity
commands; 'after' = TrayCarry (world-level tray, sway/bob filtering, orientation lead, payload feed-forward) +
CommandShaper (accel/jerk limits, speed cap).

Run on the Spark desktop (visible):  ./crossbot/robots/g1/run_tray_sim.sh --scenario walk --speed 0.3 --seeds 3
"""
import argparse
import json
import math
import os
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--scenario", default="stand", choices=["stand", "walk", "startstop", "turn", "route", "push", "place"])
p.add_argument("--speed", type=float, default=0.3)
p.add_argument("--distance", type=float, default=5.0)
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--seed0", type=int, default=0)
p.add_argument("--seed-list", default="", help="comma-separated seeds (overrides --seed0/--seeds)")
p.add_argument("--variants", default="before,after")
p.add_argument("--lower", default="gr00t", choices=["gr00t", "agile"])
p.add_argument("--bind-state", default="write", choices=["write", "keep"],
               help="at bind: 'write' = set joint positions/velocities to the start pose (legacy); 'keep' = leave the simulated joint state "
                    "alone and only set position targets (= the start pose) and gains (needed when binding inside a physics-step callback)")
p.add_argument("--init-arms", default="pregrasp", choices=["pregrasp", "spawn"],
               help="arm joint state and targets at bind: 'pregrasp' = teleport to the tray pre-grasp pose Q_INIT (legacy); 'spawn' = keep "
                    "the authored spawn pose (setup action; in the cafe stage arms 0 rad = the GR00T bench hold), so nothing jumps at bind")
p.add_argument("--headless", action="store_true")
p.add_argument("--out", default=None)
p.add_argument("--usd", default=os.path.expanduser("~/Dhruv/assets/g1_revo2/g1_revo2_pelvis_root/g1_revo2_pelvis_root.usda"))
p.add_argument("--preload", type=float, default=0.010)
p.add_argument("--grip", choices=("bottom", "rim"), default="bottom",
               help="bottom = validated grasp from below at both short ends + thumb lock (needs free space under the tray ends); "
                    "rim = end-wall pinch from above (tray.TrayCarry.rim_pinch): fingers inside the short-end walls, thumbs outside, "
                    "nothing under the tray, so it works on a plain table top (café station lowered 2026-11-27)")
p.add_argument("--rim-up", type=float, default=0.06, help="rim grip: pre-grasp height above the pinch pose (vertical descent) [m]")
p.add_argument("--hand-kp", type=float, default=3.0)
p.add_argument("--hand-kd", type=float, default=0.05)
p.add_argument("--hand-armature", type=float, default=1e-3)
p.add_argument("--tray", default="flat", choices=["flat", "d00951"], help="flat = TR.FLAT_TRAY (35 mm rim, Revo2 thumb lock); d00951 = SimReady D00951 dims (64 mm rim, dev2-dev19)")
p.add_argument("--grasp", default=None, help="Revo2 closure thumb_flex,thumb_rot,index,middle,ring,pinky (default: FK thumb lock for the tray; d00951 keeps TrayCarry.GRASP_CLOSURE)")
p.add_argument("--mat", action="store_true", help="non-slip rubber mat on the tray (mu 0.9)")
p.add_argument("--push-n", type=float, default=60.0)
p.add_argument("--video", action="store_true")
p.add_argument("--closeup", action="store_true", help="video camera on the first robot's tray")
p.add_argument("--handcam", action="store_true", help="video camera on the first robot's right hand at the tray end (grasp detail)")
p.add_argument("--episode", action="store_true", help="record the first 'after' robot in the episode v1 format with its head D435i")
p.add_argument("--max-sim", type=float, default=90.0)
p.add_argument("--stop-after-grasp", action="store_true")
p.add_argument("--perceive", default="off", choices=["off", "shadow", "closed"],
               help="head D435i + SAM 3 tray pose. shadow: log perceived vs privileged, control unchanged. closed: the grasp "
                    "plan uses the perceived pose (approach and carry still privileged; one robot only)")
p.add_argument("--sam3-port", type=int, default=18741)
p.add_argument("--view-x", type=float, default=0.0,
               help="first stop where the WHOLE tray is in the head camera (tray centre x in torso_link, e.g. 0.50; see "
                    "tools/g1_tray_fov.py), perceive it there, then continue to the grasp standoff and re-perceive the "
                    "truncated near view seeded by the full view moved by base odometry. 0 = off (dev20 behaviour)")
p.add_argument("--cups-visual", default="proxy", choices=["proxy", "mesh"],
               help="mesh = SimReady mug visuals (CC-BY-4.0, fetched by tools/envs/fetch_assets.py) over the unchanged "
                    "cylinder physics proxies, so the head camera sees real cups")
p.add_argument("--grasp-offsets", default="",
               help="tolerance sweep: ';'-separated 'dx,dy,dz,dyaw_deg' (m, m, m, deg; tray frame) added to the PRIVILEGED "
                    "grasp target, one robot per entry, all with the same seed; overrides --seeds/--variants")
p.add_argument("--payload-split", default="support", choices=["support", "rigid_half"],
               help="payload feed-forward model (tray.CarryConfig.payload_split); rigid_half = dev1-dev22 behaviour")
p.add_argument("--payload-com", default="layout", choices=["layout", "centre"],
               help="layout = CoM of tray + cups from the authored cup layout and cup specs (PRIVILEGED sim knowledge); "
                    "centre = dev1-dev22 (0, 0, 0.03)")
p.add_argument("--carry-clearance", type=float, default=0.0,
               help="after the hold, raise the carried tray once so its bottom is this far above the pick surface (m; "
                    "tray.lift_trim, max +30 mm). Measured clearance = PRIVILEGED sim tray height in this harness "
                    "(head-camera tray z in deployment). 0 = off (dev20-dev23)")
p.add_argument("--release-check", action="store_true",
               help="place: unload the preload, then try reachable retreat poses until tray.hands_clear passes (contact "
                    "force <= 0.5 N per hand and every hand point below/outboard of the tray); step back only then, and "
                    "stop if a hand touches (> 1 N) or the tray moves (> 5 mm) while stepping back")
p.add_argument("--release-squat", type=float, default=0.0,
               help="with --release-check: after unloading, lower the GR00T pelvis height by this much (m, e.g. 0.065) at "
                    "<= 0.05 m/s with the arms held, so the hands drop away from the tray floor (release_plan.py analysis "
                    "of dev24); abort to hold on contact after 10 mm, pelvis drift > 10 mm, torso pitch change > 3 deg or "
                    "tray motion > 2 mm; step back at the lowered height only if release_plan.release_clear AND "
                    "tray.hands_clear pass on the measured state; rise after the retreat. 0 = off")
p.add_argument("--squat-lead-m", type=float, default=0.010,
               help="SquatMonitor command lead-ahead over the measured pelvis descent (m); dev25/dev26 default is 0.010; "
                    "lowering it makes the squat command track measured descent more closely (candidate fix for s16-style drift aborts)")
p.add_argument("--carry-height-servo", action="store_true",
               help="carry: servo the lower-body height command so the MEASURED pelvis height stays at its value when the carry "
                    "clearance trim was measured (standing). dev33: the GR00T Walk policy holds the pelvis ~10 mm lower than "
                    "Balance for the same 0.74 command, which is the carry-clearance loss (26 vs 35 mm). Bounded +-25 mm.")
p.add_argument("--turn-rate", type=float, default=0.4,
               help="scenario turn: max in-place yaw rate (rad/s) of the turn legs; 0.4 = previous fixed value")
p.add_argument("--thumb-press-m", type=float, default=0.002,
               help="flat-tray thumb lock: how far the FK thumb-tip target presses into the rim top (m); 0.002 = previous default. "
                    "Deeper = firmer clamp (position target, force via the hand PD).")
p.add_argument("--hand-level-pid", default="",
               help="carry: kp,ki,kd[,kff] hand-level PID (pelvis IMU + FK of measured arm joints; holds palm roll/pitch and the "
                    "hand-to-hand pose; kff = roll feed-forward rad per rad/s of IMU yaw rate). Empty = off. See tray.HandLevelPID")
p.add_argument("--tray-tilt-source", choices=("fk", "camera", "fused"), default="fk",
               help="tilt input of the hand-level PID. Only fk is wired; camera/fused (crossbot/perception/tray_tilt.py) "
                    "are written and unit-tested but not connected to the sim loop")
p.add_argument("--tray-grip", choices=("default", "firm"), default="default",
               help="firm: thumb lock pressed 6 mm into the rim, fingers curled 0.12 up into the tray floor (clamp against "
                    "the thumb), hand PD kp 10 / kd 0.15 with joint max efforts set to the URDF effort limits. Contact only")
p.add_argument("--executor-dir", default="",
               help="live executor mode (e2e protocol): cmd/res/ready.json/STOP in this dir; pick/carry/place on command; "
                    "steps and records until STOP. Needs --scenario place and one robot")
p.add_argument("--executor-table", default="table_a", help="coffee-lab delivery table this executor scene stands in for")
p.add_argument("--exe-cams", default="wide,hands,side", help="executor 1x recording cameras")
p.add_argument("--cafe-controller", action="store_true",
               help="drive this robot with crossbot.robots.g1.cafe_controller (non-blocking controller + TraySimBody) over the --executor-dir file protocol instead of the standalone Executor; needs --executor-layout lab")
p.add_argument("--route-fallback", choices=("off", "baseline"), default="off",
               help="F10: off (team mode) = lab-layout carry requires params.route from the G1 Navigation agent; baseline = old behaviour, the executor plans its own route (A* on the authored map), reported as fallback F10 in every result")
p.add_argument("--executor-layout", choices=("local", "lab"), default="local",
               help="local: pick and destination counters 0.5 m apart (scene placed in the lab frame by one transform). lab: scene frame = coffee_lab frame, robot + pick counter at the lab tray pickup pose, a destination counter at EVERY table's tray_place; carry follows a route (params.route from the caller, else A* on the authored lab map, labelled) then the final approach")
p.add_argument("--release-unload", choices=["planned", "servo", "servo_tilt"], default="planned",
               help="planned = dev24/dev25 unload to the planned pose 5 mm under the floor; servo = tray.UnloadServo: "
                    "lower the hands along the measured tray -z until measured contact <= 0.5 N for 0.2 s, then 3 mm more "
                    "(max 15 mm travel; abort/hold on rising contact, tray motion, missing or stale data). With servo the "
                    "squat starts only after a measured separation and any re-contact aborts it (strict). servo_tilt = the same servo, but each tick the wrist target is the fingertip-first "
                    "tray-frame pose tray.tilt_unload_target (descent + 0.4 deg/mm to 6 mm then 1.2 deg/mm about z x "
                    "finger dir), re-expressed in the torso frame with the current tray pose, full-pose IK guarded by "
                    "tray.tilt_ik_guard")
p.add_argument("--tilt-step-cap", type=float, default=0.0,
               help="servo_tilt: cap the IK joint step per tick (rad, e.g. 0.02) via tray.cap_joint_step; the achieved pose "
                    "error is re-checked against the unchanged tilt_ik_guard. 0 = off (dev27)")
p.add_argument("--tilt-margin", choices=["tray", "torso"], default="tray",
               help="servo_tilt after the first measured contact clear (<= 0.5 N): tray = keep following the tilt path "
                    "re-expressed in the tray frame (dev27/dev28); torso = tray.margin_translation_target: hold the "
                    "orientation commanded at the clear in the torso frame and translate down the measured tray -z")
p.add_argument("--settle-still", action="store_true",
               help="place: plan the lowering only when tray.StillnessGate passes (measured horizontal base speed from "
                    "the sim root state, stand-in for odometry, <= 0.015 m/s for 0.5 s, >= 1.5 s after the stop); "
                    "timeout 6 s = hold, never lower. Off = legacy fixed 1.5 s settle")
p.add_argument("--insertion", choices=["joint", "staged"], default="joint",
               help="grasp insertion: joint = joint-space interpolation pre -> grasp (dev20-dev30; in ~half the seeds the left "
                    "fingertips reach the floor underside 35-40 mm outboard and friction-lock there); staged = tray.staged_"
                    "insertion_offsets: pre at --staged-down below, move IN at that height, then rise straight up (dense IK chain)")
p.add_argument("--staged-down", type=float, default=0.018, help="staged insertion: wrist height below the grasp while moving in (m)")
p.add_argument("--grasp-envelope", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "configs", "g1", "grasp_envelope.json"),
               help="pre-lift grasp check envelope (training seeds only); the check is ALWAYS on unless --no-grasp-check")
p.add_argument("--legacy-mug-collider", action="store_true",
               help="reproduce dev20-dev31 physics: the red mug's instanced SDF mesh collider (handle included) survives the "
                    "visual strip and collides as part of the cup body. Default: stripped (cylinder proxy only, as documented)")
p.add_argument("--place-bias-x", type=float, default=0.0,
               help="constant place walk-stop offset along the heading (m, |x| <= 0.015; training-seed calibration, 0 = off)")
p.add_argument("--place-arm-shift-max", type=float, default=0.025,
               help="max horizontal arm correction at lowering, closing the gap between the measured held-tray FK and the "
                    "destination (m, arm workspace; dev32-prep residual-x follow-up, default preserves existing 25 mm)")
p.add_argument("--no-grasp-check", action="store_true", help="diagnosis only: lift without the pre-lift grasp check")
p.add_argument("--retreat-dist", type=float, default=0.0,
               help="release check: step back until the MEASURED backward base displacement (sim root state, stand-in for "
                    "base odometry) reaches this distance (m), via tray.retreat_decision (contact > 1 N, tray > 5 mm, missing "
                    "data or 12 s timeout stop and hold). 0 = legacy fixed 3 s")
p.add_argument("--payload-ab", action="store_true",
               help="A/B: every seed twice, once with rigid_half + centre (dev22 model) and once with --payload-split/--payload-com")
p.add_argument("--place-d", type=float, default=0.5, help="place: destination stand this far beyond the pick stand (m)")
p.add_argument("--eval-gate", default="",
               help="closed perception only: 'x,y,z,yaw_deg' tolerance (m, deg). Refuse the perceived grasp when the "
                    "perceived-vs-privileged error exceeds it (EVALUATION gate using privileged state; not deployable)")
p.add_argument("--perc-period", type=float, default=0.5, help="sim seconds between shadow perception calls in hold/carry")
# HOSTED: a dict when crossbot.robots.g1.cafe_body loads this file's construction + control code into the shared café host
# (host owns the app, stage and physics loop); None for every standalone run, where nothing below changes.
HOSTED = globals().get("HOSTED")
args = p.parse_args(HOSTED["argv"] if HOSTED else None)

from isaacsim import SimulationApp  # noqa: E402

app = HOSTED["app"] if HOSTED else SimulationApp({"headless": args.headless, "width": 1600, "height": 900})

import numpy as np  # noqa: E402
import omni.physx  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
from crossbot.robots.g1 import model as M  # noqa: E402
from crossbot.robots.g1 import wbc as W  # noqa: E402
from crossbot.robots.g1 import scene_assets as SA  # noqa: E402
from crossbot.robots.g1 import tray as TR  # noqa: E402
from crossbot.robots.g1 import release_plan as RP  # noqa: E402
from crossbot.robots.g1.ik import quat_xyzw_to_matrix, rot_log  # noqa: E402

TRAY = HOSTED["tray_spec"] if HOSTED else (TR.FLAT_TRAY if args.tray == "flat" else TR.TraySpec())
CUPS = [] if HOSTED else [(TR.MUG, (0.08, 0.10)), (TR.MUG, (-0.08, 0.10)), (TR.ESPRESSO, (0.08, -0.10)), (TR.ESPRESSO, (-0.08, -0.10))]   # hosted: cups are the café's, payload set at pick time
PAYLOAD = TRAY.mass + sum(c.mass for c, _ in CUPS)
_pm, LAYOUT_COM = TR.payload_from_items([(TRAY.mass, (0.0, 0.0, TRAY.bottom / 2))] +
                                         [(c.mass, (cx, cy, TRAY.bottom + c.com_height)) for c, (cx, cy) in CUPS])
COM_BY_SOURCE = {"layout": LAYOUT_COM, "centre": (0.0, 0.0, 0.03)}
PAYLOAD_COM = COM_BY_SOURCE[args.payload_com]
# SimReady visuals (metres, Z up; bounds read with pxr 2026-11-12). Visual body axis on the proxy axis, base on the proxy
# base (proxy origin = its centre), scaled to the proxy radius/height. Physics stays the cylinder proxy.
_SR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), "envs", "coffee_lab", "assets", "simready")
CUP_VISUALS = {
    # nvidia/simready-assets dishware_mug_coffee_a01 (red ceramic mug, CC-BY-4.0): body r 40.5 mm on the z axis, h 97.2 mm
    "mug": {"usd": os.path.join(_SR, "mug_red", "dishware_mug_coffee_a01", "simready_usd", "sm_dishware_mug_coffee_a01_01.usd"),
            "scale": (TR.MUG.radius / 0.0405, TR.MUG.radius / 0.0405, TR.MUG.height / 0.0972),
            "translate": (0.0, 0.0, -TR.MUG.height / 2)},
    # PalatialSim D00160 (plain white mug, CC-BY-4.0): body y -0.0341..0.0336 (r 33.9 mm), x from -0.0397 (body axis
    # at x -0.0058), z 0.0005..0.0802; squashed to the espresso-cup proxy (r 32 mm, h 62 mm)
    "espresso_cup": {"usd": os.path.join(_SR, "mug_white", "D00160", "simready_usd", "D00160.usd"),
                     "scale": (TR.ESPRESSO.radius / 0.0339, TR.ESPRESSO.radius / 0.0339, TR.ESPRESSO.height / 0.0797),
                     "translate": (0.0058 * TR.ESPRESSO.radius / 0.0339, 0.00025, -TR.ESPRESSO.height / 2 - 0.0005 * TR.ESPRESSO.height / 0.0797)},
}
if args.cups_visual == "mesh":
    for _v in CUP_VISUALS.values():
        if not os.path.exists(_v["usd"]):
            raise SystemExit(f"missing {_v['usd']}: run tools/envs/fetch_assets.py --only mug_red,mug_white")
    # refuse visuals whose extracted bytes do not match the revision-pinned content lock
    sys.path.insert(0, os.path.join(os.path.dirname(_SR), "..", "..", "..", "tools", "envs"))
    import verify_asset_content as _VAC  # noqa: E402
    _lk = json.load(open(os.path.join(os.path.dirname(os.path.dirname(_SR)), "assets.content-lock.json")))
    for _aid in ("mug_red", "mug_white"):
        _r = _VAC.verify(_aid, _lk["assets"][_aid], _SR)
        if not _r["ok"]:
            raise SystemExit(f"{_aid} does not match envs/coffee_lab/assets.content-lock.json: {_r}")
    CUP_ASSET_DIGESTS = {_aid: _lk["assets"][_aid]["content_manifest_sha256"] for _aid in ("mug_red", "mug_white")}
DT = 0.02
EXE = None
CAFE = None             # --cafe-controller: DirBridge(G1CafeController(TraySimBody))
LAB_PICK = LAB_DELIV = None
if args.executor_layout == "lab":
    import yaml
    _lay = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "envs", "coffee_lab", "layout.yaml")))
    LAB_PICK = None
    if LAB_PICK is None:
        def _find(d, k):
            if isinstance(d, dict):
                if k in d:
                    return d[k]
                for v in d.values():
                    r = _find(v, k)
                    if r is not None:
                        return r
            if isinstance(d, list):
                for v in d:
                    r = _find(v, k)
                    if r is not None:
                        return r
            return None
        LAB_PICK = [float(x) for x in _find(_lay, "tray_pickup_robot_pose")]
    LAB_DELIV = {d["table"]: d for d in _lay["deliveries"]}
variants = [v for v in args.variants.split(",") if v]
envs = [(v, s) for v in variants for s in ([int(x) for x in args.seed_list.split(",")] if args.seed_list else range(args.seed0, args.seed0 + args.seeds))]
OFFSETS = [None] * len(envs)
if args.grasp_offsets:
    OFFSETS = [tuple(float(x) for x in o.split(",")) for o in args.grasp_offsets.split(";") if o.strip()]
    variants = ["after"]
    envs = [("after", args.seed0) for _ in OFFSETS]
EVAL_GATE = tuple(float(x) for x in args.eval_gate.split(",")) if args.eval_gate else None
PAYLOAD_MODELS = [(args.payload_split, args.payload_com)] * len(envs)
if args.payload_ab:
    if args.grasp_offsets or args.perceive == "closed":
        raise SystemExit("--payload-ab needs privileged grasps without offsets")
    envs = envs + list(envs)
    PAYLOAD_MODELS = [("rigid_half", "centre")] * (len(envs) // 2) + [(args.payload_split, args.payload_com)] * (len(envs) // 2)
    OFFSETS = [None] * len(envs)

# ---------------- scenario command scripts (in each robot's start frame) ----------------
route_local = None
if args.scenario == "route":
    import yaml
    from crossbot.robots.g1.carry_route import PurePursuit, plan
    lay = yaml.safe_load(open(os.path.join(REPO, "envs/coffee_lab/layout.yaml")))

    def _find(d, k):
        if isinstance(d, dict):
            if k in d:
                return d[k]
            for v in d.values():
                r = _find(v, k)
                if r is not None:
                    return r
        return None
    start = _find(lay, "tray_pickup_robot_pose")
    dest = [d for d in _find(lay, "deliveries") if d["table"] == "table_b"][0]["robot_pose"]
    route_map = plan(start[:2], dest[:2])
    yaw0 = math.radians(start[2])
    Rinv = np.array([[math.cos(-yaw0), -math.sin(-yaw0)], [math.sin(-yaw0), math.cos(-yaw0)]])
    route_local = (route_map - np.asarray(start[:2])) @ Rinv.T        # path in the robot's start frame
spread = 3.2
if route_local is not None:
    spread = float(np.ptp(route_local[:, 1])) + 2.5
elif args.scenario == "turn":
    spread = 4.0

# ---------------- stage ----------------
from isaacsim.core.api import SimulationContext  # noqa: E402

if HOSTED:
    sim, stage = None, HOSTED["stage"]          # the café host owns the simulation, stage and physics scene
else:
    sim = SimulationContext(physics_dt=1.0 / 200, rendering_dt=1.0 / 20, stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    scene_prim = [p_ for p_ in stage.Traverse() if p_.IsA(UsdPhysics.Scene)]
    ps = scene_prim[0] if scene_prim else UsdPhysics.Scene.Define(stage, "/physicsScene").GetPrim()
    pxs = PhysxSchema.PhysxSceneAPI.Apply(ps)
    pxs.CreateTimeStepsPerSecondAttr(200)


def material(path, mu_s, mu_d, combine="average"):
    m = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    api.CreateStaticFrictionAttr(mu_s); api.CreateDynamicFrictionAttr(mu_d); api.CreateRestitutionAttr(0.0)
    px = PhysxSchema.PhysxMaterialAPI.Apply(m.GetPrim())
    px.CreateFrictionCombineModeAttr(combine)
    return m


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")


MAT_ROOT = "/World/G1Materials" if HOSTED else "/World/Materials"
M_GROUND = material(f"{MAT_ROOT}/ground", 1.0, 0.9)
M_WOOD = material(f"{MAT_ROOT}/wood", 0.45, 0.40)
M_MAT = material(f"{MAT_ROOT}/rubber_mat", 0.90, 0.85)
M_CERAMIC = material(f"{MAT_ROOT}/ceramic", 0.45, 0.40)
M_HAND = material(f"{MAT_ROOT}/hand_rubber", 0.9, 0.8, "max")
if not HOSTED:                                  # the café stage has its own floor and lights
    ground = UsdGeom.Cube.Define(stage, "/World/Ground")
    ground.CreateSizeAttr(1.0); ground.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05)); ground.AddScaleOp().Set(Gf.Vec3f(400, 400, 0.1))
    ground.CreateDisplayColorAttr([(0.42, 0.42, 0.44)])
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim()); bind(ground.GetPrim(), M_GROUND)
    UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(2500)
    UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(600)

ctrl0 = W.G1WholeBodyController(args.lower)
model = M.default_model()
q_def = ctrl0.lower.default_q.copy()
ank = model.transform("pelvis", "left_ankle_roll_link", dict(zip(M.BODY_JOINTS, q_def)))
Z0 = float(-ank[2, 3] + 0.06)
PELVIS_STAND = 0.745 if args.lower == "gr00t" else 0.70
T_pt0 = model.transform("pelvis", "torso_link", {})
# tray frame (bottom underside centre) at torso (0.30, 0, 0.0) minus the lift height
LIFT = 0.025
TRAY_X, TRAY_TORSO_Z = 0.30, 0.02   # grasp-time tray centre in torso_link (offline IK map: reachable for x 0.18..0.30)
# The tray (0.329 m deep) would overlap the torso if spawned at grasp distance, so it is spawned farther away and the
# G1 walks up to it (approach phase) and stops when the MEASURED tray centre is at TRAY_X in its torso frame.
TRAY_SPAWN_X = 0.60
BRANCH_MAX_SHOULDER_YAW = 0.8
# staged pre-grasp (outboard, below) options tried in order per arm until the pre, grasp and dense path stay on the
# low-yaw branch within 2 mm (training seeds 0,1,18,23: the left could not reach 20 mm out / 18 mm down there)
STAGED_OPTIONS = [(0.020, args.staged_down), (0.015, 0.015), (0.010, 0.015), (0.010, 0.012)]
GRASP_ENV = None if args.no_grasp_check else json.load(open(os.path.abspath(args.grasp_envelope)))
PRE_OUT, PRE_DOWN = 0.02, 0.035   # pre-grasp: hands outboard and below the tray floor, thumbs open
APPROACH_V, APPROACH_A, T_APPROACH_MAX, T_STOP = 0.3, 0.3, 12.0, 2.0


def box(path, size, pos, color, rigid=False, yaw=0.0):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if yaw:
        c.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(yaw_quat(yaw))
    c.AddScaleOp().Set(Gf.Vec3f(*size))
    c.CreateDisplayColorAttr([color])
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c.GetPrim()


def _tray_spawn_T(p, Rz):
    T = np.eye(4); T[:3, :3] = Rz; T[:3, 3] = p
    return T


def yaw_quat(y):
    return Gf.Quatd(math.cos(y / 2), 0, 0, math.sin(y / 2))


ENV = []
for k, (variant, seed) in enumerate([] if HOSTED else envs):
    rng = np.random.default_rng(1000 + seed)
    root = f"/World/envs/env_{k}"
    origin = np.array([0.0, k * spread, 0.0])
    yaw0 = float(rng.uniform(-math.radians(3), math.radians(3)))
    if args.executor_layout == "lab":
        origin = np.array([LAB_PICK[0], LAB_PICK[1], 0.0]); yaw0 = math.radians(LAB_PICK[2])
    UsdGeom.Xform.Define(stage, root)
    rob = stage.DefinePrim(f"{root}/G1", "Xform")
    rob.GetReferences().AddReference(args.usd)
    xf = UsdGeom.Xformable(rob)
    xf.AddTranslateOp().Set(Gf.Vec3d(origin[0], origin[1], Z0)); xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(yaw_quat(yaw0))
    # tray world pose at the nominal standing posture
    Rz = np.array([[math.cos(yaw0), -math.sin(yaw0), 0], [math.sin(yaw0), math.cos(yaw0), 0], [0, 0, 1]])
    torso_w = origin + np.array([0, 0, PELVIS_STAND]) + Rz @ T_pt0[:3, 3]
    tray_w = torso_w + Rz @ np.array([TRAY_SPAWN_X, 0.0, TRAY_TORSO_Z - LIFT])
    tray = UsdGeom.Xform.Define(stage, f"{root}/Tray")
    tray.AddTranslateOp().Set(Gf.Vec3d(*tray_w)); tray.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(yaw_quat(yaw0))
    tp = tray.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(tp)
    UsdPhysics.MassAPI.Apply(tp).CreateMassAttr(TRAY.mass)
    PhysxSchema.PhysxRigidBodyAPI.Apply(tp).CreateEnableCCDAttr(True)
    wood = (0.55, 0.36, 0.20)
    Lx, Ly, H, t, b = TRAY.depth_x, TRAY.length_y, TRAY.height, TRAY.wall, TRAY.bottom
    parts = [("bottom", (Lx, Ly, b), (0, 0, b / 2)),
             ("wall_front", (t, Ly, H), (Lx / 2 - t / 2, 0, H / 2)), ("wall_back", (t, Ly, H), (-Lx / 2 + t / 2, 0, H / 2)),
             ("wall_left", (Lx, t, H), (0, Ly / 2 - t / 2, H / 2)), ("wall_right", (Lx, t, H), (0, -Ly / 2 + t / 2, H / 2))]
    for n, sz, pos in parts:
        pr = box(f"{root}/Tray/{n}", sz, pos, wood)
        bind(pr, M_MAT if (args.mat and n == "bottom") else M_WOOD)
    cups = []
    for i, (spec, (cx, cy)) in enumerate(CUPS):
        jx, jy = rng.uniform(-0.01, 0.01, 2)
        cw = tray_w + Rz @ np.array([cx + jx, cy + jy, b + spec.height / 2 + 0.001])
        cup_yaw = yaw0 + float(rng.uniform(-math.pi, math.pi)) if args.cups_visual == "mesh" else yaw0   # handle direction
        if args.cups_visual == "proxy":
            cyl = UsdGeom.Cylinder.Define(stage, f"{root}/Cup_{i}")
            cyl.CreateRadiusAttr(spec.radius); cyl.CreateHeightAttr(spec.height); cyl.CreateAxisAttr("Z")
            cyl.AddTranslateOp().Set(Gf.Vec3d(*cw)); cyl.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(yaw_quat(yaw0))
            cyl.CreateDisplayColorAttr([(0.93, 0.93, 0.90) if spec.name == "mug" else (0.75, 0.20, 0.15)])
            cp = cyl.GetPrim(); col = cp
        else:
            # rigid body = Xform; physics = the same cylinder proxy (hidden); visual = SimReady mug, physics schemas removed
            cx_ = UsdGeom.Xform.Define(stage, f"{root}/Cup_{i}")
            cx_.AddTranslateOp().Set(Gf.Vec3d(*cw)); cx_.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(yaw_quat(cup_yaw))
            cp = cx_.GetPrim()
            cyl = UsdGeom.Cylinder.Define(stage, f"{root}/Cup_{i}/collider")
            cyl.CreateRadiusAttr(spec.radius); cyl.CreateHeightAttr(spec.height); cyl.CreateAxisAttr("Z")
            UsdGeom.Imageable(cyl.GetPrim()).MakeInvisible()
            col = cyl.GetPrim()
            vis_spec = CUP_VISUALS[spec.name]
            vx_ = UsdGeom.Xform.Define(stage, f"{root}/Cup_{i}/visual")
            vx_.AddTranslateOp().Set(Gf.Vec3d(*vis_spec["translate"])); vx_.AddScaleOp().Set(Gf.Vec3f(*vis_spec["scale"]))
            vp = vx_.GetPrim(); vp.GetReferences().AddReference(vis_spec["usd"]); vp.SetInstanceable(False)
            if args.legacy_mug_collider:
                # dev20-dev31 strip: misses prims inside instances (the red mug's SDF mesh collider survives)
                for q_ in Usd.PrimRange(vp):
                    for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.CollisionAPI, UsdPhysics.MeshCollisionAPI, UsdPhysics.MassAPI):
                        if q_.HasAPI(api):
                            q_.RemoveAPI(api)
                    if q_.IsA(UsdPhysics.Joint):
                        q_.SetActive(False)
            else:
                SA.strip_visual_physics(vp)          # de-instance, strip, fail closed if any collider/body/mass remains
        UsdPhysics.CollisionAPI.Apply(col); UsdPhysics.RigidBodyAPI.Apply(cp)
        ma = UsdPhysics.MassAPI.Apply(cp); ma.CreateMassAttr(spec.mass)
        ma.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, spec.com_height - spec.height / 2))
        bind(col, M_CERAMIC)
        cups.append({"path": f"{root}/Cup_{i}", "spec": spec, "spawn_in_tray": [float(cx + jx), float(cy + jy), float(b + spec.height / 2 + 0.001)]})
    stand_top = tray_w[2]
    # Counter with a toe kick: a 4 cm top slab under the tray (tray x -0.04..+0.14) carried by a pillar under its far
    # part only (x +0.08..+0.14), so the G1's feet and knees fit underneath while it walks up and grasps.
    _c = lambda dx: tray_w[:2] + (Rz @ np.array([dx, 0.0, 0.0]))[:2]
    _s = _c(0.05); _p = _c(0.11)
    _syaw = yaw0 if args.executor_layout == "lab" else 0.0       # existing runs keep their axis-aligned counters
    stand = box(f"{root}/Stand", (0.18, 0.20, 0.04), (_s[0], _s[1], stand_top - 0.02), (0.25, 0.25, 0.28), yaw=_syaw)
    _pil = box(f"{root}/StandPillar", (0.06, 0.20, stand_top - 0.04), (_p[0], _p[1], (stand_top - 0.04) / 2), (0.25, 0.25, 0.28), yaw=_syaw)
    for _pr in (stand, _pil):
        pass
    bind(stand, M_WOOD)
    dest = None
    if args.scenario == "place":
        # destination: the same counter shape args.place_d farther along the robot's heading. Its pose is an authored
        # EVALUATION fixture (privileged; the place target is not perceived in this pilot).
        _d = lambda dx: tray_w[:2] + (Rz @ np.array([args.place_d + dx, 0.0, 0.0]))[:2]
        _ds, _dp = _d(0.05), _d(0.11)
        dst = box(f"{root}/DestStand", (0.18, 0.20, 0.04), (_ds[0], _ds[1], stand_top - 0.02), (0.22, 0.30, 0.26))
        box(f"{root}/DestPillar", (0.06, 0.20, stand_top - 0.04), (_dp[0], _dp[1], (stand_top - 0.04) / 2), (0.22, 0.30, 0.26))
        bind(dst, M_WOOD)
        T_dest = np.eye(4); T_dest[:3, :3] = Rz; T_dest[:3, 3] = tray_w + Rz @ np.array([args.place_d, 0.0, 0.0])
        dest = {"T_world_tray": T_dest, "stand_top": float(stand_top)}
    dests = None
    if args.executor_layout == "lab":
        # one counter of the same shape at every lab delivery point (tray_place, facing the robot_pose yaw); the tray centre
        # sits at tray_place. Authored fixtures (privileged), like the destination above; no room geometry in physics.
        dests = {}
        for _tb, _dv in LAB_DELIV.items():
            _yw = math.radians(_dv["robot_pose"][2]); _Rd = np.array([[math.cos(_yw), -math.sin(_yw), 0], [math.sin(_yw), math.cos(_yw), 0], [0, 0, 1]])
            _tc = np.array([_dv["tray_place"][0], _dv["tray_place"][1], stand_top])
            _a, _b2 = _tc + _Rd @ np.array([0.05, 0, 0]), _tc + _Rd @ np.array([0.11, 0, 0])
            _dsr = box(f"{root}/DestStand_{_tb}", (0.18, 0.20, 0.04), (_a[0], _a[1], stand_top - 0.02), (0.22, 0.30, 0.26), yaw=_yw)
            box(f"{root}/DestPillar_{_tb}", (0.06, 0.20, stand_top - 0.04), (_b2[0], _b2[1], (stand_top - 0.04) / 2), (0.22, 0.30, 0.26), yaw=_yw)
            bind(_dsr, M_WOOD)
            _Td = np.eye(4); _Td[:3, :3] = _Rd; _Td[:3, 3] = _tc
            dests[_tb] = {"T_world_tray": _Td, "stand_top": float(stand_top), "robot_pose": _dv["robot_pose"]}
        dest = dests.get(args.executor_table, dest)
    ENV.append({"k": k, "variant": variant, "seed": seed, "root": root, "origin": origin, "yaw0": yaw0, "rng": rng,
                "cups": cups, "stand": stand, "tray_path": f"{root}/Tray", "offset": OFFSETS[k], "dest": dest, "dests": dests,
                "payload": PAYLOAD_MODELS[k], "pick_top": float(stand_top),
                "tray_spawn_T": _tray_spawn_T(tray_w, Rz)})

if HOSTED:                      # one env built from the café prims (robot already in the stage, shared tray/cups/desks)
    ENV.append(HOSTED["build_env"](globals()))
for _ in range(0 if HOSTED else 5):
    app.update()

HAND_LINKS = set(model.descendants("left_wrist_yaw_link")) | set(model.descendants("right_wrist_yaw_link"))
# world pins off, zero-range finger-tip joints locked, hand friction (see docs/ROBOT_G1.md)
for e in ENV:
    for prim in stage.Traverse():
        ps_ = str(prim.GetPath())
        if not ps_.startswith(e.get("robot_prim", e["root"] + "/G1")):
            continue
        if prim.IsA(UsdPhysics.FixedJoint):
            fj = UsdPhysics.FixedJoint(prim)
            b1 = [str(x) for x in fj.GetBody1Rel().GetTargets()]
            b0 = [str(x) for x in fj.GetBody0Rel().GetTargets()]
            if b1 and b1[0].endswith("/pelvis") and not (b0 and stage.GetPrimAtPath(b0[0]).HasAPI(UsdPhysics.RigidBodyAPI)):
                prim.CreateAttribute("physics:jointEnabled", Sdf.ValueTypeNames.Bool).Set(False)
        elif prim.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(prim)
            lo_, hi_ = j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()
            if lo_ is not None and hi_ is not None and abs(hi_ - lo_) < 1e-6:
                j.GetLowerLimitAttr().Set(0.0); j.GetUpperLimitAttr().Set(0.0)
        elif prim.GetName() in HAND_LINKS and not prim.IsInstanceProxy():
            bind(prim, M_HAND)              # binds the instanced finger colliders below (strongerThanDescendants)
            e["hand_mat"] = e.get("hand_mat", 0) + 1
    e["art_root"] = next(str(q.GetPath()) for q in stage.Traverse()
                         if str(q.GetPath()).startswith(e.get("robot_prim", e["root"] + "/G1")) and q.HasAPI(UsdPhysics.ArticulationRootAPI))

# video + head camera
REC = None
if args.episode and any(e["variant"] == "after" for e in ENV):
    sys.path.insert(0, REPO)
    from d435i_rig import D435iRig, K as DK, W as DW, H as DH, PROFILE as DP  # noqa: E402
    REC = next(e for e in ENV if e["variant"] == "after" and (not args.payload_ab or tuple(e["payload"]) != ("rigid_half", "centre")))
    mnt = model.joints["d435_joint"]
    # rig local frame: USD camera (-Z look, +Y up). d435_link: x forward, z up -> R_link_rig columns
    R_lr = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
    lr = Gf.Matrix3d(*R_lr.T.flatten().tolist()).ExtractRotation().GetQuat()
    torso_path = next(str(q.GetPath()) for q in stage.Traverse() if str(q.GetPath()).startswith(REC["root"] + "/G1") and q.GetName() == "d435_link")
    REC["rig"] = D435iRig(stage, torso_path + "/d435i_head", (0, 0, 0), (lr.GetReal(), *lr.GetImaginary()), fps=10, seed=7)
    REC["rig_color"] = torso_path + "/d435i_head/color"
# head D435i + SAM 3 tray perception (deploy-path code from tray_skill; sim supplies only the camera and FK frames)
PERC = None
if args.perceive != "off":
    sys.path.insert(0, REPO)
    from d435i_rig import D435iRig, K as DK  # noqa: E402
    from crossbot.robots.g1.tray_skill import G1TraySkill, HeadFrame, TraySkillError  # noqa: E402
    from crossbot.robots.g1 import tray_perception as TPm  # noqa: E402
    from crossbot.perception.sam3_client import Sam3Client  # noqa: E402
    if args.perceive == "closed" and len(ENV) != 1:
        raise SystemExit("--perceive closed needs exactly one robot (--seeds 1 --variants after)")
    PE = REC if REC is not None else ENV[0]
    if REC is None:
        R_lr = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
        lr = Gf.Matrix3d(*R_lr.T.flatten().tolist()).ExtractRotation().GetQuat()
        _tp = next(str(q.GetPath()) for q in stage.Traverse() if str(q.GetPath()).startswith(PE["root"] + "/G1") and q.GetName() == "d435_link")
        PE["rig"] = D435iRig(stage, _tp + "/d435i_head", (0, 0, 0), (lr.GetReal(), *lr.GetImaginary()), fps=10, seed=7)
        PE["rig_color"] = _tp + "/d435i_head/color"
    _kc = DK["color"]
    PERC = {"env": PE, "K": np.array([[_kc["fx"], 0, _kc["cx"]], [0, _kc["fy"], _kc["cy"]], [0, 0, 1.0]]),
            "skill": G1TraySkill(ctrl=None, spec=TRAY), "seg": Sam3Client(args.sam3_port, timeout_s=30), "log": [], "last_t": -1e9}
    print("PERCEIVE", args.perceive, "env", PE["k"], "sam3 port", args.sam3_port, flush=True)
VIDEO = None
if args.video:
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402
    vc = RtxCamera("/World/VideoCam", tick_rate=10, translations=np.array([0.0, 0.0, 0.0]), orientations=np.array([1.0, 0, 0, 0]))
    vcu = UsdGeom.Camera(stage.GetPrimAtPath("/World/VideoCam"))
    vcu.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0)); vcu.GetFocalLengthAttr().Set(18.0); vcu.GetHorizontalApertureAttr().Set(20.955); vcu.GetVerticalApertureAttr().Set(11.79)
    VIDEO = {"sensor": CameraSensor(vc, resolution=(540, 960), annotators=["rgb"]), "frames": 0}

# contact evidence: report contacts on each tray so the hands' support forces can be read (if the tensor API offers it)
for e in ENV:
    try:
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(e["tray_path"])).CreateThresholdAttr(0.0)
        if args.executor_dir or HOSTED:   # a sleeping body reports no contacts: keep the tray awake so its support can be measured
            PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(e["tray_path"])).CreateSleepThresholdAttr(0.0)
    except Exception as ex:  # noqa: BLE001
        e["contact_err"] = f"contact report api: {ex}"
print("SETUP", [(e["root"], e.get("hand_mat"), e.get("hand_mat_fail")) for e in ENV], flush=True)
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402

view = None
if not HOSTED:                  # hosted: the café host plays the timeline; views are bound on the first physics step
    sim.initialize_physics()
    sim.play()
    for _ in range(200):
        app.update()
        view = SimulationManager.get_physics_sim_view()
        if view is not None:
            break


def npy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy().astype(np.float64).copy()
    if hasattr(x, "numpy"):
        return np.array(x.numpy(), dtype=np.float64)
    return np.array(x, dtype=np.float64, copy=True)


def f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


IDX0 = np.array([0], dtype=np.int32)
from crossbot.robots.g1.ik import ArmIK  # noqa: E402
_T_nom = np.eye(4); _T_nom[:3, 3] = (TRAY_X, 0.0, TRAY_TORSO_Z - LIFT)
_g_nom = TR.TrayCarry.nominal_grasp(TRAY)
RIM = TR.TrayCarry.rim_pinch(TRAY) if args.grip == "rim" else None
Q_INIT = {}
for _s, _sy in (("left", 1.0), ("right", -1.0)):
    _ik = ArmIK(_s); _T = _T_nom @ _g_nom[_s]; _T = _T.copy(); _T[1, 3] += _sy * PRE_OUT; _T[2, 3] -= PRE_DOWN
    _best = None
    for _q0 in ([-0.1, 0.35 * _sy, 0.46 * _sy, 0.74, -0.95 * _sy, 1.0, -1.0 * _sy], [0.2, 0.52 * _sy, 0.06 * _sy, 0.53, -1.47 * _sy, 0.79, -0.94 * _sy], [0, 0.3 * _sy, 0, 1.2, 0, 0, 0]):
        _q, _inf = _ik.solve(_T, q0=np.array(_q0, float), iters=300)
        if _best is None or _inf["pos_err"] < _best[1]["pos_err"]:
            _best = (_q, _inf)
    Q_INIT[_s] = _best[0]
    print("QINIT", _s, round(_best[1]["pos_err"] * 1000, 2), np.round(_best[0], 2).tolist(), flush=True)
_press = max(args.thumb_press_m, 0.006) if args.tray_grip == "firm" else args.thumb_press_m
THUMB = TR.TrayCarry.thumb_lock(TRAY, "left", press_m=_press) if args.tray == "flat" else None
if args.tray == "flat" and THUMB is None:
    raise SystemExit("no FK thumb lock for this tray")
swing_cmd = np.array(THUMB["swing"]) if THUMB else np.array(TR.TrayCarry.THUMB_SWING)
grasp_cmd = (np.array([float(x) for x in args.grasp.split(",")]) if args.grasp
             else np.array(THUMB["lock"]) if THUMB else np.array(TR.TrayCarry.GRASP_CLOSURE))
if args.tray_grip == "firm" and not args.grasp:
    grasp_cmd = grasp_cmd.copy(); grasp_cmd[2:] = np.maximum(grasp_cmd[2:], 0.12)
if RIM is not None:
    swing_cmd = np.array(RIM["pre"], float); grasp_cmd = np.array(RIM["pinch"], float)
    print("RIM_PINCH", {k: RIM[k] for k in ("pre", "pinch", "tips", "theta_deg", "x_off", "wrist_in_tray")}, flush=True)
print("THUMB", args.tray, "swing", swing_cmd.tolist(), "lock", grasp_cmd.tolist(),
      "fk_margin_mm", None if THUMB is None else round(THUMB["margin_m"] * 1000, 1), flush=True)
def _init_env_views(e, view):
    art = view.create_articulation_view(e["art_root"])
    assert art is not None and art.count == 1, e["art_root"]
    e["art"] = art
    e["tray_v"] = view.create_rigid_body_view(e["tray_path"])
    e["cup_v"] = [view.create_rigid_body_view(c["path"]) for c in e["cups"]]
    names = list(art.shared_metatype.dof_names)
    links = list(art.shared_metatype.link_names)
    e["dof"] = {n: i for i, n in enumerate(names)}
    # tray contact forces split by left / right hand rigid bodies (filter = every hand link body under this robot)
    e["cv"] = None
    try:
        _hb = {"left": [], "right": []}
        for q_ in stage.Traverse():
            ps_ = str(q_.GetPath())
            if ps_.startswith(e.get("robot_prim", e["root"] + "/G1")) and q_.GetName() in HAND_LINKS and q_.HasAPI(UsdPhysics.RigidBodyAPI):
                _hb["left" if q_.GetName().startswith("left") else "right"].append(ps_)
        _flt = _hb["left"] + _hb["right"]
        if _flt:
            e["cv"] = view.create_rigid_contact_view(e["tray_path"], filter_patterns=_flt)
            e["cv_split"] = len(_hb["left"])
            e["cv_n"] = (len(_hb["left"]), len(_hb["right"]))
            e["cv_names"] = [p_.rsplit("/", 1)[-1] for p_ in _flt]
    except Exception as ex:  # noqa: BLE001
        e["contact_err"] = f"contact view: {ex}"
    e["body"] = np.array([e["dof"][n] for n in M.BODY_JOINTS])
    e["L"] = {n: i for i, n in enumerate(links)}
    ctrl = W.G1WholeBodyController(args.lower)
    e["ctrl"] = ctrl
    hand_names = [n for n in ctrl.hands.joint_targets() if n in e["dof"]]
    e["hand"] = np.array([e["dof"][n] for n in hand_names])
    q_body = q_def.copy()
    if args.init_arms == "spawn":
        _q_now = npy(art.get_dof_positions())[0]
        for _s in ("left", "right"):
            q_body[[M.BODY_INDEX[n] for n in M.ARM_JOINTS[_s]]] = [_q_now[e["dof"][n]] for n in M.ARM_JOINTS[_s]]
    else:
        for _s in ("left", "right"):
            q_body[[M.BODY_INDEX[n] for n in M.ARM_JOINTS[_s]]] = Q_INIT[_s]
    ctrl.set_upper({n: q_body[M.BODY_INDEX[n]] for n in M.ARM_JOINTS["left"] + M.ARM_JOINTS["right"]})
    q = npy(art.get_dof_positions()); q[0, e["body"]] = q_body
    if args.bind_state == "write":
        art.set_dof_positions(f32(q), IDX0); art.set_dof_velocities(f32(np.zeros_like(q)), IDX0)
    e["targets"] = q.copy(); art.set_dof_position_targets(f32(q), IDX0)
    kp, kd = npy(art.get_dof_stiffnesses()), npy(art.get_dof_dampings())
    if args.tray_grip == "firm":
        kp[0, e["hand"]] = 10.0; kd[0, e["hand"]] = 0.15
        _inv = {i: n for n, i in e["dof"].items()}
        _me = npy(art.get_dof_max_forces())
        for i in e["hand"]:
            _j = model.joints.get(_inv[i])
            if _j is not None and _j.effort > 0:
                _me[0, i] = _j.effort
        art.set_dof_max_forces(f32(_me), IDX0)
        e["hand_max_effort"] = {_inv[i]: round(float(_me[0, i]), 3) for i in e["hand"]}
    else:
        kp[0, e["hand"]] = args.hand_kp; kd[0, e["hand"]] = args.hand_kd
    e["kp"], e["kd"] = kp, kd
    arm_ = npy(art.get_dof_armatures()); arm_[0, e["hand"]] = args.hand_armature; art.set_dof_armatures(f32(arm_), IDX0)
    e["ff"] = np.zeros_like(q)
    e["log"] = []
    e["phase"] = "settle"
    e["fell_at"] = None
    e["arrived"] = None
    e["push"] = None


if not HOSTED:
    for e in ENV:
        _init_env_views(e, view)
HAS_FORCE = False if HOSTED else hasattr(ENV[0]["art"], "apply_forces_and_torques_at_position")


def pose(v):
    tr = npy(v.get_transforms())[0]
    T = np.eye(4); T[:3, :3] = quat_xyzw_to_matrix(tr[3:7]); T[:3, 3] = tr[:3]
    return T


def lin_vel(v):
    return npy(v.get_velocities())[0][:3]


def link_T(lt, i):
    T = np.eye(4); T[:3, :3] = quat_xyzw_to_matrix(lt[i, 3:7]); T[:3, 3] = lt[i, :3]
    return T


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


# phase timeline (s)
T_SETTLE, T_PRE, T_IN, T_CLOSE, T_LIFT, T_REMOVE, T_HOLD = 2.0, 1.5, 1.5, 1.6, 1.0, 0.1, 1.0
t_carry0 = T_SETTLE + T_APPROACH_MAX + T_STOP + T_PRE + T_IN + T_CLOSE + T_LIFT + T_REMOVE + T_HOLD


def scenario_cmd(e, tc, st_xy, st_yaw):
    """Desired (vx, vy, wz) at carry time tc (s) in the robot frame; heading hold toward the start heading."""
    sc = args.scenario
    hdg_ref = e["yaw_ref"]
    dist = float(np.linalg.norm(st_xy - e["xy_start"]))
    def hold(ref):
        err = math.atan2(math.sin(ref - st_yaw), math.cos(ref - st_yaw))
        return float(np.clip(1.0 * err, -0.3, 0.3))
    if sc == "stand":
        return (0.0, 0.0, 0.0), tc > 10.0
    if sc in ("walk", "push"):
        if dist >= args.distance:
            e["arrived"] = e["arrived"] or round(tc, 2)
            return (0.0, 0.0, hold(hdg_ref)), tc > e["arrived"] + 3.0
        return (args.speed, 0.0, hold(hdg_ref)), tc > 60
    if sc == "startstop":
        cyc = tc % 4.0
        n = int(tc // 4.0)
        if n >= 3:
            return (0.0, 0.0, 0.0), tc > 14.0
        return ((args.speed if cyc < 2.0 else 0.0), 0.0, hold(hdg_ref)), False
    if sc == "turn":
        seq = e.setdefault("seq", {"i": 0, "t0": 0.0, "xy0": st_xy.copy(), "yaw0": hdg_ref})
        legs = [("go", 1.5), ("turn", math.pi / 2), ("go", 1.5), ("turn", -math.pi / 2), ("go", 1.0), ("end", 0)]
        kind, amt = legs[seq["i"]]
        if kind == "go":
            if np.linalg.norm(st_xy - seq["xy0"]) >= amt:
                seq.update(i=seq["i"] + 1, xy0=st_xy.copy(), t0=tc)
            return (args.speed, 0.0, hold(seq["yaw0"])), tc > 80
        if kind == "turn":
            target = seq["yaw0"] + amt
            err = math.atan2(math.sin(target - st_yaw), math.cos(target - st_yaw))
            if abs(err) < math.radians(4):
                seq.update(i=seq["i"] + 1, xy0=st_xy.copy(), yaw0=target, t0=tc)
            return (0.0, 0.0, float(np.clip(1.2 * err, -args.turn_rate, args.turn_rate))), tc > 80
        e["arrived"] = e["arrived"] or round(tc, 2)
        return (0.0, 0.0, 0.0), tc > e["arrived"] + 3.0
    if sc == "route":
        pp = e.setdefault("pp", None)
        if pp is None:
            c, s_ = math.cos(e["yaw_ref"]), math.sin(e["yaw_ref"])
            path = e["xy_start"] + route_local @ np.array([[c, s_], [-s_, c]])
            e["pp"] = PurePursuit(path, v_max=args.speed)
            e["route_world"] = path
        vx, wz = e["pp"].step(st_xy, st_yaw)
        if e["pp"].done:
            e["arrived"] = e["arrived"] or round(tc, 2)
            return (0.0, 0.0, 0.0), tc > e["arrived"] + 3.0
        return (vx, 0.0, wz), tc > 150
    raise ValueError(sc)


S = {"steps": 0, "ticks": 0, "err": None, "done": False}


def on_step(dt):
    try:
        S["steps"] += 1
        if S["steps"] % 4:
            return
        t = S["ticks"] * DT
        all_done = True
        for e in ENV:
            all_done &= control(e, t)
        S["ticks"] += 1
        S["done"] = all_done
    except Exception:
        import traceback
        S["err"] = traceback.format_exc()


def plan_grasp(e, T_tt, ctrl, staged=False):
    """Solve the pre / grasp / lift wrist poses once (multi-seed DLS, chained seeds) for both arms."""
    g = TR.TrayCarry.nominal_grasp(TRAY) if RIM is None else RIM["grasp"]
    press = np.array([0.0, 0.0, args.preload]); pre = np.array([0.0, PRE_OUT, -PRE_DOWN])
    if RIM is not None:                 # rim pinch: no preload, pre-grasp straight above, dense vertical descent
        press = np.zeros(3); pre = np.array([0.0, 0.0, args.rim_up]); staged = False
    if staged:
        pre = np.array([0.0, PRE_OUT, -args.staged_down])
    out = {"start": {}, "pre": {}, "grasp": {}, "lift": {}, "in_path": {}, "in_path_err_mm": {}}
    errs = {}
    for s_, sy in (("left", 1.0), ("right", -1.0)):
        ik = ctrl.ik[s_]
        out["start"][s_] = ctrl.upper_goal[ctrl.arm_slices[s_]].copy()
        def pose(off, lift):
            T = T_tt.copy(); T[:3, 3] += T_tt[:3, :3] @ np.array([0, 0, lift])
            Tw = T @ g[s_]; Tw = Tw.copy(); Tw[:3, 3] += T[:3, :3] @ (off * np.array([1.0, sy, 1.0]))
            return Tw
        seeds = [out["start"][s_], np.array([-0.1, 0.35 * sy, 0.46 * sy, 0.74, -0.95 * sy, 1.0, -1.0 * sy]),
                 np.array([0.2, 0.52 * sy, 0.06 * sy, 0.53, -1.47 * sy, 0.79, -0.94 * sy])]
        if staged:
            # good-branch seed (training seeds, staged insertion: shoulder yaw ~0.1, wrist roll ~-1.5 rad on the left)
            seeds.append(np.array([-0.28, 0.57 * sy, 0.0 * sy, 1.24, -1.13 * sy, 0.73, -1.31 * sy]))
        cands = []
        for q0, pre in ([(q0_, pre) for q0_ in seeds] if not staged else
                        [(q0_, np.array([0.0, o_, -d_])) for (o_, d_) in STAGED_OPTIONS for q0_ in seeds]):
            qg, ig = ik.solve(pose(press, 0.0), q0=np.asarray(q0, float), iters=400)
            qp, ip = ik.solve(pose(pre, 0.0), q0=qg, iters=400)
            ql, il = ik.solve(pose(press, LIFT), q0=qg, iters=400)
            sc = ig["pos_err"] + ip["pos_err"] + il["pos_err"] + 0.05 * (ig.get("rot_err", 0) + il.get("rot_err", 0))
            cands.append((sc, qp, qg, ql, (ip["pos_err"], ig["pos_err"], il["pos_err"]), pre.copy()))
        if not staged:
            cands.sort(key=lambda c_: c_[0])      # staged: keep STAGED_OPTIONS order (nominal first), then score
        best, path_best = cands[0], None
        if staged:
            # staged insertion: keep the low-shoulder-yaw branch on the pre, the grasp AND every point of the dense IK
            # chain (training seeds: the |yaw| > 1.1 rad branch leaves the left hand 15 mm high at the pre-grasp under a
            # 2.3 deg waist roll and ends 10 mm outboard); the path must be reachable within 2 mm
            best = None
            n_s = len(seeds)
            ordered = [c_ for i_ in range(0, len(cands), n_s) for c_ in sorted(cands[i_:i_ + n_s], key=lambda c_: c_[0])]
            for c_ in ordered:
                if max(abs(float(c_[1][2])), abs(float(c_[2][2]))) > BRANCH_MAX_SHOULDER_YAW or c_[4][0] > 0.002:
                    continue
                qc = c_[1].copy(); path = []; perr = []
                for off_ in TR.staged_insertion_offsets(c_[5][1], -c_[5][2], args.preload, n=10):
                    qc, ic = ik.solve(pose(off_, 0.0), q0=qc, iters=200)
                    path.append(qc.copy()); perr.append(ic["pos_err"])
                if max(perr) <= 0.002 and max(abs(float(q_[2])) for q_ in path) <= BRANCH_MAX_SHOULDER_YAW:
                    best, path_best = c_, (path, perr)
                    break
            if best is None:
                # no candidate satisfies the branch / reach rules: plan the best one anyway and let the always-on
                # pre-lift grasp check decide (it refuses a bad grasp); recorded as a planning fallback
                e["plan_branch_fallback"] = e.get("plan_branch_fallback", []) + [s_]
                best = min(cands, key=lambda c_: c_[0]); qc = best[1].copy(); path = []; perr = []
                for off_ in TR.staged_insertion_offsets(best[5][1], -best[5][2], args.preload, n=10):
                    qc, ic = ik.solve(pose(off_, 0.0), q0=qc, iters=200)
                    path.append(qc.copy()); perr.append(ic["pos_err"])
                path_best = (path, perr)
        _, out["pre"][s_], out["grasp"][s_], out["lift"][s_], errs[s_], pre_used = best
        out.setdefault("pre_offset_mm", {})[s_] = [round(1000 * float(v_), 1) for v_ in pre_used]
        if staged:
            out["in_path"][s_] = path_best[0]; out["in_path_err_mm"][s_] = round(1000 * max(path_best[1]), 2)
            out["grasp"][s_] = path_best[0][-1]
    if RIM is not None:
        for s_, sy in (("left", 1.0), ("right", -1.0)):
            ik = ctrl.ik[s_]; qc = out["pre"][s_].copy(); path = []; perr = []
            for u_ in np.linspace(0.0, 1.0, 13)[1:]:
                T = T_tt @ g[s_]; T = T.copy(); T[:3, 3] += T_tt[:3, :3] @ np.array([0.0, 0.0, args.rim_up * (1.0 - u_)])
                qc, ic = ik.solve(T, q0=qc, iters=200); path.append(qc.copy()); perr.append(ic["pos_err"])
            out["in_path"][s_] = path; out["in_path_err_mm"][s_] = round(1000 * max(perr), 2); out["grasp"][s_] = path[-1]
    print("PLAN", e["k"], {k: [round(x * 1000, 1) for x in v] for k, v in errs.items()}, "in_path_err_mm", out["in_path_err_mm"],
          "pre_offset_mm", out.get("pre_offset_mm"), flush=True)
    out["endpoint_errors_m"] = errs
    return out


def control(e, t):
    art, ctrl = e["art"], e["ctrl"]
    q = npy(art.get_dof_positions())[0]; qd = npy(art.get_dof_velocities())[0]
    est = e.get("state_est")
    if est is not None:
        # own sensors (café body odometry="leg"): pelvis pose from leg-inertial odometry (joint encoders + pelvis IMU), angular
        # rate from the gyro; no simulator root or link state (replaces fallback G1-S3). Torso pose = estimate x leg/waist FK.
        tr, w_b = est()
        tr = np.asarray(tr, float)
        R = quat_xyzw_to_matrix(tr[3:7])
        st = W.RobotState(tr[3:7], np.asarray(w_b, float), q[e["body"]], qd[e["body"]], root_pos=tr[:3])
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(tr)):
            e["fell_at"] = e["fell_at"] or round(t, 2); e["phase"] = "dead"
            return True
        T_wp = np.eye(4); T_wp[:3, :3] = R; T_wp[:3, 3] = tr[:3]
        T_w_torso = T_wp @ model.transform("pelvis", "torso_link", {n: float(q[e["dof"][n]]) for n in M.WAIST_JOINTS})
        # simulator link poses remain ONLY in the evaluation trace (log: foot trace) and in the tray pick/place phases
        # (wrist-in-tray checks, fallback G1-S4); walking, arrival, the policy observation and the fall check never read them
        lt = npy(art.get_link_transforms())[0]
    else:
        tr = npy(art.get_root_transforms())[0]; vel = npy(art.get_root_velocities())[0]
        R = quat_xyzw_to_matrix(tr[3:7])
        st = W.RobotState(tr[3:7], R.T @ vel[3:6], q[e["body"]], qd[e["body"]], root_pos=tr[:3])
        lt = npy(art.get_link_transforms())[0]
        if not np.all(np.isfinite(lt)):
            e["fell_at"] = e["fell_at"] or round(t, 2); e["phase"] = "dead"
            return True
        T_w_torso = link_T(lt, e["L"]["torso_link"])
    T_tray = pose(e["tray_v"])
    T_torso_tray_meas = np.linalg.inv(T_w_torso) @ T_tray
    # own perception (station driver: head D435 + SAM 3 + depth, tray_skill.perceive_tray): tray pose in the odometry world
    # frame, carried to the current torso by the ESTIMATED pose. When set, approach and grasp use it and the simulator tray
    # pose (T_torso_tray_meas) is kept for logs and scoring only.
    PERC_CTL = e.get("tray_world_perc") is not None
    T_torso_tray_ctl = (np.linalg.inv(T_w_torso) @ e["tray_world_perc"]) if PERC_CTL else T_torso_tray_meas
    cmd = W.BaseCommand()
    up = W.UpperBodyCommand("hold")
    ph = e["phase"]
    if ph == "settle":
        # scene-settling validity (always on): tray and cups vs their AUTHORED spawn poses during the initial settle,
        # before any task motion. Invalid = this seed fails (no reset / retry / exclusion); the robot never approaches.
        if PERC_CTL:                    # spawn validity compares simulator poses: not a decision input with own perception
            ok_s, why_s = True, []
        else:
            ok_s, why_s = TR.spawn_validity(e["tray_spawn_T"], T_tray, [c_["spawn_in_tray"] for c_ in e["cups"]],
                                            [pose(v_) for v_ in e["cup_v"]])
        if not ok_s and not e.get("scene_invalid"):
            e["scene_invalid"] = {"t": round(t, 2), "reasons": why_s}
            print("SCENE_INVALID", e["k"], e["scene_invalid"], flush=True)
        if t >= T_SETTLE and ((EXE is None and (not e.get("ext") or e.get("ext_pick")))
                             or (e.get("scene_invalid") and (not e.get("ext") or e.get("ext_pick")))
                             or (EXE is not None and EXE.allow("pick"))):
            if e.get("scene_invalid"):
                e["phase"], e["t_ph"] = "scene_invalid", t
            else:
                if EXE is not None:
                    exe_skill_fallbacks(e, "pick")
                e["spawn_check"] = {"t": round(t, 2), "ok": True}
                e["phase"], e["t_ph"], e["v_app"] = "approach", t, 0.0
            ph = e["phase"]
    if ph == "scene_invalid":
        # refuse: stand in place, arms held at the initial posture, no approach; finished after 1 s
        cmd = W.BaseCommand(); up = W.UpperBodyCommand("hold")
        if t - e["t_ph"] >= 1.0:
            e["invalid_done"] = True
    view_pending = args.view_x > 0 and PERC is not None and PERC["env"] is e and not e.get("viewed")
    if ph == "view_stop":
        cmd = W.BaseCommand()
        if e.get("viewed"):
            if e.get("view_fail") and args.perceive == "closed":
                e["fail"] = "no_full_tray_view: " + e["view_fail"]; e["phase"] = "dead"
                print("PERC_FAIL", e["k"], e["fail"], flush=True)
                return True
            e["phase"], e["t_ph"] = "approach", t
            ph = "approach"
        elif t - e["t_ph"] >= T_STOP + 10.0:
            e["fail"] = "no_full_tray_view: timeout"; e["phase"] = "dead"
            return True
    if ph == "approach":
        # walk straight up to the stand, rate-limited speed, stop when the tray centre reaches TRAY_X in torso_link
        # (first at the --view-x standoff when the whole-tray view is still pending)
        dx = float(T_torso_tray_ctl[0, 3]) - (args.view_x if view_pending else TRAY_X)
        v_des = 0.0 if dx <= 0.0 else float(np.clip(max(0.08, 1.5 * dx), 0.0, 0.12 if PERC_CTL else APPROACH_V))  # final slow approach  # GR00T barely steps below ~0.08 m/s
        dv = float(np.clip(v_des - e["v_app"], -APPROACH_A * DT, APPROACH_A * DT))
        e["v_app"] += dv
        yerr = float(T_torso_tray_ctl[1, 3]); yaw_err = float(math.atan2(T_torso_tray_ctl[1, 0], T_torso_tray_ctl[0, 0]))
        cmd = W.BaseCommand(e["v_app"], float(np.clip(np.sign(yerr) * max(abs(1.5 * yerr), 0.06 if abs(yerr) > 0.01 else 0.0), -0.12, 0.12)), float(np.clip(1.5 * yaw_err, -0.3, 0.3)))
        if view_pending and ((dx <= 0.01 and abs(yerr) <= 0.015) or t - e["t_ph"] > T_APPROACH_MAX):
            e["phase"], e["t_ph"], e["v_app"] = "view_stop", t, 0.0
            ph = "view_stop"; cmd = W.BaseCommand()
        elif (dx <= 0.01 and abs(yerr) <= 0.015) or t - e["t_ph"] > T_APPROACH_MAX:
            e["phase"], e["t_ph"] = "stop", t
            ph = "stop"
    if ph == "stop":
        cmd = W.BaseCommand()
        closed = PERC is not None and args.perceive == "closed" and PERC["env"] is e
        if closed:
            e["need_perc"] = e["t_ph"] + 1.0          # perceive after standing still >= 1 s; plan only on a frame newer than that
        if t - e["t_ph"] >= T_STOP and not (PERC_CTL and e.get("ext_perc_wait")):   # driver re-perceives at the stance
            if not closed:
                ph = "plan"
            elif e.get("perc_fail"):
                e["fail"] = e["perc_fail"]; e["phase"] = "dead"
                print("PERC_FAIL", e["k"], e["fail"], flush=True)
                return True
            elif e.get("perc") is not None and e["perc"]["t"] >= e["need_perc"]:
                ph = "plan"
            elif t - e["t_ph"] >= T_STOP + 10.0:
                e["fail"] = "no_perceived_tray_pose"; e["phase"] = "dead"
                print("PERC_FAIL", e["k"], "no fresh perceived tray pose within 10 s", flush=True)
                return True
    if ph == "plan":
        # grasp planned on the MEASURED tray pose (ground truth here; perception on the robot)
        if PERC is not None and args.perceive == "closed" and PERC["env"] is e:
            T_g, src = e["perc"]["T"].copy(), "perceived"
            e["need_perc"] = None
        elif PERC_CTL:
            T_g, src = T_torso_tray_ctl.copy(), "perceived_odometry"
        else:
            T_g, src = T_torso_tray_meas.copy(), "privileged"
        if e.get("offset") is not None:
            # tolerance sweep: privileged pose + injected tray-frame offset (dx, dy, dz, dyaw)
            ox, oy, oz, oyaw = e["offset"]
            D = np.eye(4); c_, s_ = math.cos(math.radians(oyaw)), math.sin(math.radians(oyaw))
            D[:3, :3] = [[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]]; D[:3, 3] = (ox, oy, oz)
            T_g = T_g @ D
            src = f"privileged+offset{tuple(e['offset'])}"
        e["tray_at_plan"] = pose(e["tray_v"])
        e["grasp_source"] = src
        e["grasp_err"] = TPm.pose_error(T_g, T_torso_tray_meas) if PERC is not None else None
        if EVAL_GATE is not None and src == "perceived":
            ge = e["grasp_err"]; ex_, ey_, ez_ = (abs(v) for v in ge["pos_tray_m"])
            if ex_ > EVAL_GATE[0] or ey_ > EVAL_GATE[1] or ez_ > EVAL_GATE[2] or abs(ge["yaw_deg"]) > EVAL_GATE[3]:
                e["fail"] = f"eval_gate: perceived-vs-privileged {[round(v * 1000, 1) for v in ge['pos_tray_m']]} mm, yaw {ge['yaw_deg']:.2f} deg exceeds {EVAL_GATE}"
                e["phase"] = "dead"
                print("EVAL_GATE_REFUSED", e["k"], e["fail"], flush=True)
                return True
            print("EVAL_GATE_PASSED", e["k"], [round(v * 1000, 1) for v in ge["pos_tray_m"]], round(ge["yaw_deg"], 2), flush=True)
        print("GRASP_AT", e["k"], src, np.round(T_g[:3, 3], 3).tolist(), "priv", np.round(T_torso_tray_meas[:3, 3], 3).tolist(), flush=True)
        e["wp"] = plan_grasp(e, T_g, ctrl, staged=args.insertion == "staged")
        if RIM is not None:
            errors = [v for err in e["wp"]["endpoint_errors_m"].values() for v in err]
            errors += [v / 1000 for v in e["wp"]["in_path_err_mm"].values()]
            if not errors or not np.isfinite(errors).all() or max(errors) > 0.003:
                e["grasp_check"] = {"ok": False, "reasons": ["rim grasp IK out of tolerance"]}
                e["refused_done"] = True
                e["phase"] = "dead"
                return True
        e["hand0"] = np.array(ctrl.hands.cmd["left"], float).copy()
        e["T_torso_tray_g"] = T_g
        e["grasp"] = TR.TrayCarry.nominal_grasp(TRAY)
        e["t_ph"] = t; e["phase"] = ph = "pre"
    if ph in ("pre", "in", "close", "lift", "remove", "hold", "grasp_refused"):
        tg = e["T_torso_tray_g"].copy()
        tp = t - e["t_ph"]
        off, lift = np.zeros(3), 0.0      # hand offset in the tray frame (y applied outboard per side)
        up_pre = np.array([0.0, PRE_OUT, -PRE_DOWN]); press = np.array([0.0, 0.0, args.preload])
        if RIM is not None:
            up_pre = np.array([0.0, 0.0, args.rim_up]); press = np.zeros(3)
            if ph == "pre":                  # fingers curl into the pre-shape (thumb open) while the arms go over the walls
                h_ = e["hand0"] + (swing_cmd - e["hand0"]) * min(1.0, tp / T_PRE)
                ctrl.hands.command("left", h_); ctrl.hands.command("right", h_)
        if ph == "pre":
            off = up_pre
            if tp >= T_PRE:
                e["phase"], e["t_ph"] = "in", t
        elif ph == "in":
            # rise under the floor and move in; palms end pressing up by the preload
            a_ = min(1.0, tp / T_IN)
            off = (1 - a_) * up_pre + a_ * press
            if tp >= T_IN:
                e["phase"], e["t_ph"] = "close", t
        elif ph == "close":
            # thumbs swing up outside the end walls, then flex over the rims and press down (the lock)
            off = press
            h1 = swing_cmd; h2 = grasp_cmd
            up_h = h1 * min(1.0, tp / (0.5 * T_CLOSE)) if tp < 0.5 * T_CLOSE else h1 + (h2 - h1) * min(1.0, (tp - 0.5 * T_CLOSE) / (0.5 * T_CLOSE))
            if RIM is not None:                  # pinch: thumbs flex against the outer faces, fingers squeeze the inner faces
                up_h = h1 + (h2 - h1) * min(1.0, tp / T_CLOSE)
            ctrl.hands.command("left", up_h); ctrl.hands.command("right", up_h)
            if tp >= T_CLOSE:
                e["wrist_z_close"] = wrist_fk_z(e)
                e["phase"], e["t_ph"] = "lift", t
                # pre-lift grasp check (always on): measured wrist-in-tray (sim link poses; tray pose privileged,
                # evaluation-only) and hand contact vs the training-seed envelope. A refused grasp is never lifted.
                if RIM is not None:
                    # Simulated hand tactile load: sum magnitudes, not the net force (opposing digits can cancel).
                    forces = {}
                    if e.get("cv") is not None:
                        try:
                            matrix = npy(e["cv"].get_contact_force_matrix(1.0 / 200))[0]
                            split = int(e["cv_split"])
                            if matrix.ndim == 2 and matrix.shape[1] == 3 and 0 < split < len(matrix) and np.isfinite(matrix).all():
                                forces = {side: float(np.linalg.norm(rows, axis=1).sum())
                                          for side, rows in (("left", matrix[:split]), ("right", matrix[split:]))}
                        except Exception as ex:
                            e["contact_err"] = str(ex)
                    ok = len(forces) == 2 and min(forces.values()) >= 1.0
                    e["grasp_check"] = {"t": round(t, 2), "ok": ok, "contact_N": forces,
                                        "reasons": [] if ok else ["missing or insufficient bilateral hand tactile load"]}
                    if not ok:
                        e["phase"], e["t_ph"] = "grasp_refused", t
                        ctrl.hands.command("left", e["hand0"]); ctrl.hands.command("right", e["hand0"])
                if not args.no_grasp_check and RIM is None:
                    Ti_g = np.linalg.inv(T_tray)
                    wit_ = {s_: (Ti_g @ link_T(lt, e["L"][f"{s_}_wrist_yaw_link"]))[:3, 3] for s_ in ("left", "right")}
                    lc_g = e.get("last_contact") if e.get("cv") is not None and t - e.get("last_contact_t", -1e9) <= 0.1 else None
                    ok_g, why_g = TR.grasp_check(wit_, lc_g or {}, GRASP_ENV)
                    e["grasp_check"] = {"t": round(t, 2), "ok": ok_g, "reasons": why_g, "wrist_in_tray_mm": {s_: np.round(1000 * v_, 1).tolist() for s_, v_ in wit_.items()},
                                        "contact_N": None if not lc_g else {s_: round(float(np.linalg.norm(lc_g[s_])), 2) for s_ in lc_g}}
                    print("GRASP_CHECK", e["k"], "PASS" if ok_g else "REFUSED", why_g, flush=True)
                    if not ok_g:
                        e["phase"], e["t_ph"] = "grasp_refused", t
                        ctrl.hands.command("left", e["hand0"]); ctrl.hands.command("right", e["hand0"])
                # tray disturbance by the hands before the lift (stand still supports it): pushing = bad approach/contact
                _d = np.linalg.inv(e["tray_at_plan"]) @ T_tray
                e["pre_lift_disp"] = {"xy_mm": round(1000 * float(np.linalg.norm(_d[:2, 3])), 1), "z_mm": round(1000 * float(_d[2, 3]), 1),
                                      "yaw_deg": round(math.degrees(math.atan2(_d[1, 0], _d[0, 0])), 2)}
        elif ph == "lift":
            off = press; lift = LIFT * min(1.0, tp / T_LIFT)
            if tp >= T_LIFT:
                e["phase"], e["t_ph"] = "remove", t
                for _pr in (() if e["stand"] is None else (e["stand"], stage.GetPrimAtPath(e["root"] + "/StandPillar"))):
                    UsdPhysics.CollisionAPI(_pr).CreateCollisionEnabledAttr(False)
                    UsdGeom.Imageable(_pr).MakeInvisible()
        elif ph == "grasp_refused":
            # safe hold: thumbs open (lock released), arms keep the grasp pose, no lift; the stand carries the tray
            off = press
            ctrl.hands.command("left", e["hand0"]); ctrl.hands.command("right", e["hand0"])
            if tp >= 3.0:
                e["refused_done"] = True
        elif ph in ("remove", "hold"):
            off = press; lift = LIFT
            if ph == "remove" and tp >= T_REMOVE:
                e["phase"], e["t_ph"] = "hold", t
            if ph == "hold" and tp >= T_HOLD:
                if EXE is None:
                    start_carry(e, t, st, R, tr)
                    if e.get("ext"):            # café controller: stand holding until it commands a walk or a place
                        e["phase"], e["t_ph"], e["ext_pick"] = "ext_hold", t, False
                else:
                    exe_pick_done(e, t)
                    if EXE.allow("carry"):
                        start_carry(e, t, st, R, tr)
                        if args.executor_layout == "lab":
                            exe_route_start(e, t, tr, R)
        tl = tg.copy(); tl[:3, 3] += tg[:3, :3] @ np.array([0, 0, lift])
        # joint-space execution of the pre-planned waypoints (robot standing still; IK solved once, multi-seed)
        wp = e["wp"]
        if ph == "pre":
            a_ = min(1.0, tp / T_PRE); qs = {s_: (1 - a_) * wp["start"][s_] + a_ * wp["pre"][s_] for s_ in wp["pre"]}
        elif ph == "in" and wp.get("in_path"):
            a_ = min(1.0, tp / T_IN); qs = {}
            for s_ in wp["pre"]:
                pts_ = [wp["pre"][s_]] + list(wp["in_path"][s_]); u_ = a_ * (len(pts_) - 1); i_ = min(int(u_), len(pts_) - 2)
                qs[s_] = pts_[i_] + (u_ - i_) * (pts_[i_ + 1] - pts_[i_])
        elif ph == "in":
            a_ = min(1.0, tp / T_IN); qs = {s_: (1 - a_) * wp["pre"][s_] + a_ * wp["grasp"][s_] for s_ in wp["pre"]}
        elif ph == "grasp_refused":
            qs = wp["grasp"]
        elif ph == "close":
            qs = wp["grasp"]
        elif ph == "lift":
            a_ = min(1.0, tp / T_LIFT); qs = {s_: (1 - a_) * wp["grasp"][s_] + a_ * wp["lift"][s_] for s_ in wp["pre"]}
        else:
            qs = wp["lift"]
        joints = {}
        for s_ in ("left", "right"):
            for n, v in zip(M.ARM_JOINTS[s_], qs[s_]):
                joints[n] = float(v)
        pay = None
        if e["variant"] != "before" and ph in ("lift", "remove", "hold"):
            # payload gravity feed-forward ramps in over the lift (the tray is supported by the hands from then on)
            if "pay_tc" not in e:
                e["pay_tc"] = TR.TrayCarry(TR.CarryConfig(mode="level", payload_mass=PAYLOAD, payload_com=COM_BY_SOURCE[e["payload"][1]], payload_split=e["payload"][0]))
            frac = min(1.0, tp / T_LIFT) if ph == "lift" else 1.0
            e["pay_tc"].cfg.payload_mass = PAYLOAD * frac
            pay = (e["pay_tc"], tl)
        up = W.UpperBodyCommand("joint", joints=joints, payload=pay)
    if EXE is not None and e["phase"] == "settle" and t >= T_SETTLE and EXE.allow("navigate_to") and e.get("exe_nav") is None:
        exe_nav_start(e, t, tr, R)
    if e.get("ext"):
        # café controller hooks (TraySimBody): base velocity comes from the controller, arms/hands from this scene's code
        xc = e.get("ext_cmd")
        if e["phase"] == "settle" and xc is not None and not e.get("ext_pick"):
            e["phase"] = "ext_walk"
        if e["phase"] == "ext_walk":
            v_ = xc or (0.0, 0.0, 0.0)
            cmd = W.BaseCommand(v_[0], v_[1], v_[2]); up = W.UpperBodyCommand("hold")
            if e.get("ext_pick"):
                e["phase"], e["ext_cmd"] = "settle", None          # hand back to the standalone approach + grasp
                cmd = W.BaseCommand()
        if e["phase"] == "ext_hold":
            v_ = xc or (0.0, 0.0, 0.0)
            cmd = W.BaseCommand(v_[0], v_[1], v_[2]); up = W.UpperBodyCommand("carry")
            if e.get("ext_place"):
                e["dest"] = e["dests"][e["ext_place"]]
                e["phase"], e["t_carry"], e["ext_place"], e["ext_cmd"] = "carry", t, None, None
                cmd = W.BaseCommand()
    RP_PHASES = ("rp_lower", "rp_open", "rp_up", "rp_retract", "rp_refused")
    if e.get("ext") and RIM is not None and (e["phase"] in RP_PHASES or (e["phase"] == "ext_hold" and e.get("ext_rim_place") is not None)):
        # rim-grip place (café controller): lower the held tray straight down at 2 cm/s until the hands' tactile load shows the
        # surface took the weight, open the pinch, lift the hands straight up, return the arms to the walking posture.
        # Inputs are joint encoders, the hands' contact forces and the requested drop bound; no simulator tray pose.
        cmd = W.BaseCommand()
        q_arm = {s_: np.array([float(q[e["dof"][n]]) for n in M.ARM_JOINTS[s_]]) for s_ in ("left", "right")}
        zt = T_w_torso[:3, :3].T @ np.array([0.0, 0.0, 1.0])
        if e["phase"] == "ext_hold":
            req = e.pop("ext_rim_place")
            tc_ = ctrl.carry
            Ts = [tc_.ik[s_].fk(q_arm[s_]) @ np.linalg.inv(tc_.T_tray_wrist[s_]) for s_ in ("left", "right")]
            T_held = Ts[0].copy(); T_held[:3, 3] = 0.5 * (Ts[0][:3, 3] + Ts[1][:3, 3])
            drop = float(req["drop_max_m"]); n_ = max(12, int(drop / 0.004))
            path = {"left": [], "right": []}; perr = 0.0
            for s_ in ("left", "right"):
                qc = q_arm[s_].copy()
                for u_ in np.linspace(0.0, 1.0, n_ + 1)[1:]:
                    T_ = T_held.copy(); T_[:3, 3] -= zt * drop * u_
                    qc, ic = ctrl.ik[s_].solve(T_ @ RIM["grasp"][s_], q0=qc, iters=200); path[s_].append(qc.copy()); perr = max(perr, ic["pos_err"])
            ctrl.stop_carry()
            for s_ in ("left", "right"):
                ctrl.upper_goal[ctrl.arm_slices[s_]] = q_arm[s_]
            e["rp"] = {"T_held": T_held, "drop_max_m": drop, "path": path, "q0": q_arm, "ik_err_mm": round(1000 * perr, 2),
                       "q_walk": {k_: np.asarray(v_, float) for k_, v_ in req["q_walk"].items()}, "L0": None, "load": [], "below": 0}
            e["phase"], e["t_ph"] = ("rp_lower", t) if perr < 0.004 else ("rp_refused", t)
            if perr >= 0.004:
                e["rp"]["why"] = f"place descent IK error {perr * 1000:.1f} mm"
            print("RIM_PLACE_PLAN", e["k"], {"drop_mm": round(drop * 1000, 1), "ik_err_mm": e["rp"]["ik_err_mm"]}, flush=True)
        rp = e["rp"]; ph = e["phase"]; tp = t - e["t_ph"]
        lc_ = e.get("last_contact") if e.get("cv") is not None and t - e.get("last_contact_t", -1e9) <= 0.1 else None
        load = None if lc_ is None else float(np.asarray(lc_["left"])[2] + np.asarray(lc_["right"])[2])   # hands lifting the tray (N, up +)
        pay = None
        if ph == "rp_lower":
            T_down = rp["drop_max_m"] / 0.02
            a_ = min(1.0, tp / T_down); n_ = len(rp["path"]["left"]); u_ = a_ * n_; i_ = int(min(u_, n_ - 1e-9))
            pts = {s_: [rp["q0"][s_]] + rp["path"][s_] for s_ in ("left", "right")}
            qs = {s_: pts[s_][i_] + (u_ - i_) * (pts[s_][min(i_ + 1, n_)] - pts[s_][i_]) for s_ in pts}
            rp["q_cmd"] = qs
            if e.get("pay_tc") is not None:
                pay = (e["pay_tc"], rp["T_held"])
            if load is not None:
                rp["load"].append([round(t, 3), round(load, 2), round(a_, 3)])
                if tp <= 0.3:
                    rp["L0s"] = rp.get("L0s", []) + [load]
                elif rp["L0"] is None:
                    rp["L0"] = float(np.median(rp["L0s"])) if rp.get("L0s") else None
                if rp["L0"] is not None and rp["L0"] > 1.0:
                    rp["below"] = rp["below"] + 1 if load < 0.35 * rp["L0"] else 0
            if rp["L0"] is not None and rp["L0"] <= 1.0 and tp > 0.3:
                e["phase"], e["t_ph"] = "rp_refused", t; rp["why"] = f"no tray load on the hands before lowering ({rp['L0']:.2f} N)"
            elif rp["below"] >= 20:                          # 0.1 s below 35 % of the carried load: the surface holds the tray
                rp["touch"] = {"t": round(t, 2), "fraction": round(a_, 3), "descent_mm": round(1000 * a_ * rp["drop_max_m"], 1),
                               "L0_N": round(rp["L0"], 2), "load_N": round(load, 2)}
                rp["q_touch"] = qs; e["phase"], e["t_ph"] = "rp_open", t
                print("RIM_PLACE_TOUCH", e["k"], rp["touch"], flush=True)
            elif a_ >= 1.0:
                e["phase"], e["t_ph"] = "rp_refused", t; rp["why"] = "no touchdown within the drop bound (tray still carried)"
        elif ph == "rp_open":
            qs = rp["q_touch"]
            h_ = grasp_cmd + (swing_cmd - grasp_cmd) * min(1.0, tp / T_CLOSE)
            ctrl.hands.command("left", h_); ctrl.hands.command("right", h_)
            if tp >= T_CLOSE + 0.3:
                path = {}
                for s_ in ("left", "right"):
                    T0 = ctrl.ik[s_].fk(rp["q_touch"][s_]); qc = rp["q_touch"][s_].copy(); path[s_] = []
                    for u_ in np.linspace(0.0, 1.0, 13)[1:]:
                        T_ = T0.copy(); T_[:3, 3] += zt * args.rim_up * u_
                        qc, _ = ctrl.ik[s_].solve(T_, q0=qc, iters=200); path[s_].append(qc.copy())
                rp["up_path"] = path; e["phase"], e["t_ph"] = "rp_up", t
        elif ph == "rp_up":
            a_ = min(1.0, tp / 2.0); n_ = len(rp["up_path"]["left"]); u_ = a_ * n_; i_ = int(min(u_, n_ - 1e-9))
            pts = {s_: [rp["q_touch"][s_]] + rp["up_path"][s_] for s_ in ("left", "right")}
            qs = {s_: pts[s_][i_] + (u_ - i_) * (pts[s_][min(i_ + 1, n_)] - pts[s_][i_]) for s_ in pts}
            rp["q_up"] = qs
            if a_ >= 1.0:
                e["phase"], e["t_ph"] = "rp_retract", t
        elif ph == "rp_retract":
            a_ = min(1.0, tp / 4.0)
            qs = {s_: (1 - a_) * rp["q_up"][s_] + a_ * rp["q_walk"][s_] for s_ in ("left", "right")}
            h_ = swing_cmd + (e["hand0"] - swing_cmd) * a_
            ctrl.hands.command("left", h_); ctrl.hands.command("right", h_)
            if a_ >= 1.0:
                # tray released and arms back in the walking posture: unloaded walking again (TraySimBody.drive "hold")
                for s_ in ("left", "right"):
                    ctrl.upper_goal[ctrl.arm_slices[s_]] = rp["q_walk"][s_]
                rp["done_t"] = round(t, 2)
                e["phase"], e["t_ph"], e["ext_cmd"] = "settle", t, None
                print("RIM_PLACE_DONE", e["k"], {"t": rp["done_t"], "touch": rp.get("touch")}, flush=True)
        else:                                               # rp_refused: hold where the arms are (tray not released)
            qs = rp.get("q_hold") or rp.get("q_cmd") or rp["q0"]
            rp["q_hold"] = qs
        joints = {n: float(v) for s_ in ("left", "right") for n, v in zip(M.ARM_JOINTS[s_], qs[s_])}
        up = W.UpperBodyCommand("joint", joints=joints, payload=pay)
    if e["phase"] == "exe_nav":
        cmd, up = exe_nav_step(e, t, tr, R)
    if e["phase"] == "exe_route":
        up = W.UpperBodyCommand("carry")
        rt = e["exe_rt"]; yaw = yaw_of(R)
        if not rt["pp"].done:
            vx_, wz_ = rt["pp"].step(tr[:2], yaw)
            cmd = W.BaseCommand(vx_, 0.0, float(np.clip(wz_, -args.turn_rate, args.turn_rate)))
            if exe_stalled(rt, t, tr):
                exe_abort(e, t, tr, f"carry route stalled: moved < {EXE_STALL_M} m in {EXE_STALL_S:.0f} s, {math.hypot(rt['route'][-1][0] - tr[0], rt['route'][-1][1] - tr[1]):.2f} m before the route end")
                cmd = W.BaseCommand()
        else:
            err_ = math.atan2(math.sin(rt["yaw_goal"] - yaw), math.cos(rt["yaw_goal"] - yaw))
            cmd = W.BaseCommand(0.0, 0.0, float(np.clip(1.2 * err_, -args.turn_rate, args.turn_rate)))
            if abs(err_) < math.radians(3.0):
                rt["t_route_done"] = round(t - rt["t0"], 2)
                e["phase"], e["t_carry"] = "carry", t          # hand over to the final approach to the destination counter
        if e["phase"] == "exe_route" and t - rt["t0"] > rt["timeout_s"]:
            exe_abort(e, t, tr, f"carry route timeout after {rt['timeout_s']:.0f} s"); cmd = W.BaseCommand()
    if e["phase"] == "exe_abort_hold":
        cmd = W.BaseCommand(); up = W.UpperBodyCommand("carry")
    if e["phase"] == "carry" and args.scenario == "place":
        # short carry to the destination counter: stop when the held tray is over it (destination pose = privileged
        # evaluation fixture, tray-in-torso = privileged sim state standing in for hand FK of the held tray)
        T_td = np.linalg.inv(T_w_torso) @ e["dest"]["T_world_tray"]
        # where the tray will settle once walking stops: the level-mode target lags the walking pelvis (LPF) and catches
        # up after the stop (dev22: +28 mm after arrival). Compare the destination with that, not the lagging tray.
        sh = ctrl.carry.settle_shift(tr[:3], R) if ctrl.carry is not None else np.zeros(3)
        p_settled = T_torso_tray_meas[:3, 3] + T_w_torso[:3, :3].T @ sh
        e["settle_shift_mm"] = round(1000 * float(np.linalg.norm(sh)), 1)
        dx = float(TR.place_stop_target_x(float(T_td[0, 3]), args.place_bias_x) - p_settled[0]); dy = float(T_td[1, 3] - p_settled[1])
        yaw_err = float(math.atan2(T_td[1, 0], T_td[0, 0]))
        tc = t - e["t_carry"]
        vx = 0.0 if dx <= 0.01 else float(np.clip(max(0.08, 1.2 * dx), 0.0, args.speed))
        vy = float(np.clip(np.sign(dy) * max(abs(1.5 * dy), 0.06 if abs(dy) > 0.01 else 0.0), -0.10, 0.10))
        cmd = W.BaseCommand(vx, vy, float(np.clip(1.2 * yaw_err, -0.3, 0.3)))
        up = W.UpperBodyCommand("carry")
        if (dx <= 0.01 and abs(dy) <= 0.015) or tc > 30.0:
            e["arrived"] = round(tc, 2) if tc <= 30.0 else None
            e["place_arrive_err"] = {"dx_mm": round(dx * 1000, 1), "dy_mm": round(dy * 1000, 1), "yaw_deg": round(math.degrees(yaw_err), 2),
                                     "settle_shift_mm": e.get("settle_shift_mm"), "basis": "predicted settled tray (measured + carry filter lag)"}
            e["phase"], e["t_ph"] = "p_settle", t
            cmd = W.BaseCommand()
            if EXE is not None:
                exe_carry_done(e, t, tr, R)
                if not EXE.allow("place"):
                    e["phase"] = "exe_wait_place"
    elif e["phase"] in ("p_settle", "p_lower", "p_release", "p_unload", "p_squat", "p_out", "p_retreat", "p_stand"):
        ph = e["phase"]; tp = t - e["t_ph"]
        cmd = W.BaseCommand(); up = W.UpperBodyCommand("carry") if ph == "p_settle" else up
        settle_ok = tp >= 1.5
        if ph == "p_settle" and args.settle_still:
            if "still_gate" not in e:
                e["still_gate"] = TR.StillnessGate(e["t_ph"]); e["settle_log"] = []
            g_s = e["still_gate"].step(t, vel[:2]) if not e.get("place_blocked") else "timeout"
            e["settle_log"].append([round(t, 2), round(1000 * float(np.linalg.norm(vel[:2])), 1), g_s])
            settle_ok = g_s == "ready"
            if g_s == "timeout" and not e.get("place_blocked"):
                e["place_blocked"] = {"t": round(t, 2), "reason": "base still swaying after timeout; not lowering"}
                print("PLACE_BLOCKED", e["k"], e["place_blocked"], flush=True)
            if settle_ok:
                e["settle_ready"] = {"t": round(t, 2), "after_stop_s": round(tp, 2)}
                print("SETTLE_READY", e["k"], e["settle_ready"], flush=True)
        if ph == "p_settle" and settle_ok:
            # tray pose in torso from FK of the commanded arms and the grasp-time closed chain (proprioceptive, assumes
            # no slip); lower by the measured height above the destination top (privileged fixture height) + 3 mm
            tc_ = ctrl.carry
            qa = {s_: ctrl.upper_goal[ctrl.arm_slices[s_]].copy() for s_ in ("left", "right")}
            Ts = [tc_.ik[s_].fk(qa[s_]) @ np.linalg.inv(tc_.T_tray_wrist[s_]) for s_ in ("left", "right")]
            T_held = Ts[0].copy(); T_held[:3, 3] = 0.5 * (Ts[0][:3, 3] + Ts[1][:3, 3])
            drop = float(T_tray[2, 3] - e["dest"]["stand_top"]) + 0.003
            zt = T_w_torso[:3, :3].T @ np.array([0.0, 0.0, 1.0])
            # lower onto the destination: the arms close up to 25 mm of the remaining horizontal offset between the held
            # tray (hand FK) and the destination (privileged fixture pose, in the torso frame now), then drop
            T_td_now = np.linalg.inv(T_w_torso) @ e["dest"]["T_world_tray"]
            T_place, _shift, _rem = TR.place_pose(T_held, T_td_now, drop, zt, max_shift_m=args.place_arm_shift_max)
            e["place_shift_mm"] = [round(1000 * float(v), 1) for v in _shift]
            e["place_remaining_mm"] = [round(1000 * float(v), 1) for v in _rem]
            e["held_fk_vs_priv_mm"] = round(1000 * float(np.linalg.norm(T_held[:3, 3] - T_torso_tray_meas[:3, 3])), 1)
            ctrl.stop_carry()
            for s_ in ("left", "right"):
                ctrl.upper_goal[ctrl.arm_slices[s_]] = qa[s_]
            e["wp_place"] = plan_grasp(e, T_place, ctrl)
            e["T_place"] = T_place; e["drop_m"] = round(drop, 4)
            e["phase"], e["t_ph"] = "p_lower", t; ph = "p_lower"; tp = 0.0
            print("PLACE_PLAN", e["k"], "drop_mm", round(drop * 1000, 1), "fk_vs_priv_mm", e["held_fk_vs_priv_mm"], flush=True)
        if ph != "p_settle":
            wp = e["wp_place"]; pay = None
            Ti_ = np.linalg.inv(T_tray)
            T_tw = {s_: Ti_ @ link_T(lt, e["L"][f"{s_}_wrist_yaw_link"]) for s_ in ("left", "right")}
            if ph == "p_lower":
                a_ = min(1.0, tp / (1.5 * T_LIFT)); qs = {s_: (1 - a_) * wp["start"][s_] + a_ * wp["grasp"][s_] for s_ in wp["grasp"]}
                if e.get("pay_tc") is not None:
                    e["pay_tc"].cfg.payload_mass = PAYLOAD * (1.0 - a_); pay = (e["pay_tc"], e["T_place"])
                if tp >= 1.5 * T_LIFT:
                    e["phase"], e["t_ph"] = "p_release", t
            elif ph == "p_release":
                qs = wp["grasp"]
                h1, h0 = swing_cmd, e["hand0"]
                if tp < 0.5 * T_CLOSE:
                    hh = grasp_cmd + (h1 - grasp_cmd) * min(1.0, tp / (0.5 * T_CLOSE))
                else:
                    hh = h1 + (h0 - h1) * min(1.0, (tp - 0.5 * T_CLOSE) / (0.5 * T_CLOSE))
                ctrl.hands.command("left", hh); ctrl.hands.command("right", hh)
                if tp >= T_CLOSE:
                    if args.release_check:
                        # retreat candidates (tray frame, outboard/down) from the placed pose, IK from the grasp waypoint;
                        # keep only the reachable ones (dev23: the planned pre pose was 21-30 mm out of reach for the left)
                        e["cands"] = []
                        for (o_, d_) in TR.RETREAT_CANDIDATES:
                            qc, ok_ = {}, True
                            for s_, sy in (("left", 1.0), ("right", -1.0)):
                                Tw = e["T_place"] @ TR.TrayCarry.nominal_grasp(TRAY)[s_]
                                Tw = Tw.copy(); Tw[:3, 3] += e["T_place"][:3, :3] @ np.array([0.0, sy * o_, d_])
                                q_, inf_ = ctrl.ik[s_].solve(Tw, q0=np.asarray(wp["grasp"][s_], float), iters=400)
                                ok_ &= inf_["pos_err"] < 0.005
                                qc[s_] = q_
                            if ok_:
                                e["cands"].append(((o_, d_), qc))
                        e["cand_i"] = 0; e["release_log"] = []
                        print("RETREAT_CANDIDATES", e["k"], [c[0] for c in e["cands"]], flush=True)
                        e["phase"], e["t_ph"] = "p_unload", t
                    else:
                        e["phase"], e["t_ph"] = "p_out", t
            elif ph == "p_unload" and args.release_unload in ("servo", "servo_tilt") and "unload_servo" not in e:
                # contact-servoed unload: lower both wrists along the MEASURED tray -z until the measured contact clears
                # step 1 (1 s): remove the COMMANDED grasp preload (the press offset is our own command, not a measurement):
                # ramp from the place grasp (pressing up by --preload) to the nominal place grasp. Tray motion is checked.
                if "q_nom" not in e:
                    e["q_nom"] = {}
                    for s_ in ("left", "right"):
                        Tw = e["T_place"] @ TR.TrayCarry.nominal_grasp(TRAY)[s_]
                        e["q_nom"][s_], _ = ctrl.ik[s_].solve(Tw, q0=np.asarray(wp["grasp"][s_], float), iters=400)
                    e["tray0_unload"] = T_tray[:3, 3].copy(); e["unload_log"] = []
                a_ = min(1.0, tp / 1.0)
                qs = {s_: (1 - a_) * np.asarray(wp["grasp"][s_], float) + a_ * e["q_nom"][s_] for s_ in wp["grasp"]}
                tm_ = float(np.linalg.norm(T_tray[:3, 3] - e["tray0_unload"]))
                if tm_ > TR.UNLOAD_LIMITS["tray_move_m"]:
                    e["retreat_blocked"] = f"unload aborted: tray moved {tm_ * 1000:.1f} mm while removing the preload"
                    e["phase"] = "retreat_blocked"; print("UNLOAD_ABORT", e["k"], e["retreat_blocked"], flush=True)
                elif tp >= 1.0:
                    # step 2 (next ticks): contact servo from the nominal grasp
                    e["unload_servo"] = TR.UnloadServo(t); e["unload_dz"] = 0.0
                    e["q_unload"] = {s_: e["q_nom"][s_].copy() for s_ in e["q_nom"]}
                    e["W_unload0"] = {s_: ctrl.ik[s_].fk(e["q_unload"][s_]) for s_ in e["q_unload"]}
                    _lc = e.get("last_contact") or {}
                    print("UNLOAD_SERVO_START", e["k"], {s_: round(float(np.linalg.norm(_lc[s_])), 2) for s_ in _lc}, flush=True)
                    if args.release_unload == "servo_tilt":
                        # start pose and finger direction in the TRAY frame (tray pose privileged; finger links from the
                        # sim link poses = FK of the measured joints)
                        Ti_t = np.linalg.inv(T_torso_tray_meas); e["W0_tray"] = {}; e["tilt_axis"] = {}; e["tilt_log"] = []
                        Tti = np.linalg.inv(T_tray)
                        for s_ in ("left", "right"):
                            e["W0_tray"][s_] = Ti_t @ ctrl.ik[s_].fk(e["q_nom"][s_])
                            tips = [n for n in e["L"] if n.lower().startswith(s_ + "_") and ("index_distal" in n.lower() or "middle_distal" in n.lower())]
                            pw = (Tti @ link_T(lt, e["L"][f"{s_}_wrist_yaw_link"]))[:3, 3]
                            pt = np.mean([(Tti @ link_T(lt, e["L"][n]))[:3, 3] for n in tips], axis=0)
                            e["tilt_axis"][s_] = TR.tilt_axis(pt[:2] - pw[:2])
                            e["tilt_finger_dir"] = {**e.get("tilt_finger_dir", {}), s_: np.round((pt[:2] - pw[:2]) / np.linalg.norm(pt[:2] - pw[:2]), 3).tolist()}
                        print("TILT_SETUP", e["k"], e["tilt_finger_dir"], {s_: np.round(e["tilt_axis"][s_], 3).tolist() for s_ in e["tilt_axis"]}, flush=True)
            elif ph == "p_unload" and args.release_unload in ("servo", "servo_tilt"):
                lc_ = e.get("last_contact") if e.get("cv") is not None else None
                st_u, dz, why_u = e["unload_servo"].step(t, lc_, e.get("last_contact_t", float("nan")),
                                                         float(np.linalg.norm(T_tray[:3, 3] - e["tray0_unload"])))
                fm_ = TR._fmax(lc_) if lc_ else None
                e["unload_log"].append([round(t, 2), st_u, round(1000 * e["unload_dz"], 2), None if fm_ is None else round(fm_, 2)])
                if args.release_unload == "servo_tilt":
                    e["unload_dz"] += dz
                    tl_ = [round(t, 2), round(1000 * e["unload_dz"], 2), round(TR.tilt_angle_deg(1000 * e["unload_dz"]), 2)]
                    if args.tilt_margin == "torso" and "tilt_clear" not in e and fm_ is not None and fm_ <= TR.UNLOAD_LIMITS["force_N"]:
                        e["tilt_clear"] = {"t": round(t, 2), "d_mm": round(1000 * e["unload_dz"], 2),
                                           "T": {s_: ctrl.ik[s_].fk(e["q_unload"][s_]) for s_ in ("left", "right")}, "d": e["unload_dz"]}
                        print("TILT_CLEAR", e["k"], e["tilt_clear"]["d_mm"], "mm: margin as torso-frame translation", flush=True)
                    for s_ in ("left", "right"):
                        if "tilt_clear" in e:
                            Wt_ = TR.margin_translation_target(e["tilt_clear"]["T"][s_], T_torso_tray_meas[:3, 2], e["unload_dz"], e["tilt_clear"]["d"])
                        else:
                            Wt_ = T_torso_tray_meas @ TR.tilt_unload_target(e["W0_tray"][s_], e["unload_dz"], e["tilt_axis"][s_])
                        q_, inf_ = ctrl.ik[s_].solve(Wt_, q0=e["q_unload"][s_], iters=200, rot_weight=2.0)
                        if args.tilt_step_cap > 0:
                            q_, capped_ = TR.cap_joint_step(e["q_unload"][s_], q_, args.tilt_step_cap)
                            if capped_:
                                inf_ = TR.pose_error(Wt_, ctrl.ik[s_].fk(q_))
                                e["tilt_capped"] = e.get("tilt_capped", 0) + 1
                        g_ = TR.tilt_ik_guard(inf_, e["q_unload"][s_], q_, ctrl.ik[s_].lo, ctrl.ik[s_].hi)
                        tl_ += [round(1000 * inf_["pos_err"], 3), round(float(np.degrees(inf_["rot_err"])), 3),
                                round(float(np.max(np.abs(q_ - e["q_unload"][s_]))), 4)]
                        if g_ is not None:
                            st_u, why_u = "abort", f"{s_} {g_} at unload {e['unload_dz'] * 1000:.1f} mm"
                            break
                        e["q_unload"][s_] = q_
                    e["tilt_log"].append(tl_)
                elif dz > 0:
                    e["unload_dz"] += dz
                    zt_ = T_torso_tray_meas[:3, 2]
                    for s_ in ("left", "right"):
                        Wt_ = e["W_unload0"][s_].copy(); Wt_[:3, 3] -= zt_ * e["unload_dz"]
                        q_, inf_ = ctrl.ik[s_].solve(Wt_, q0=e["q_unload"][s_], iters=100)
                        if inf_["pos_err"] > 0.002:
                            st_u, why_u = "abort", f"{s_} arm IK {inf_['pos_err'] * 1000:.1f} mm at unload {e['unload_dz'] * 1000:.1f} mm"
                            break
                        e["q_unload"][s_] = q_
                qs = e["q_unload"]
                if st_u == "abort":
                    e["retreat_blocked"] = "unload aborted: " + why_u; e["phase"] = "retreat_blocked"
                    print("UNLOAD_ABORT", e["k"], why_u, flush=True)
                elif st_u == "separated":
                    print("UNLOAD_SEPARATED", e["k"], round(1000 * e["unload_dz"], 1), "mm", flush=True)
                    e["q_from"] = e["q_unload"]
                    if args.release_squat > 0:
                        e["squat0"] = {"pelvis_xy": tr[:2].copy(), "torso_pitch": float(np.arcsin(-T_w_torso[2, 0])), "tray": T_tray[:3, 3].copy()}
                        e["phase"], e["t_ph"] = "p_squat", t
                    else:
                        e["phase"], e["t_ph"] = "p_out", t
            elif ph == "p_unload":
                # relieve the grasp preload: hands to the placed pose without the press, 5 mm under the floor
                if "q_unload" not in e:
                    e["q_unload"] = {}
                    for s_ in ("left", "right"):
                        Tw = e["T_place"] @ TR.TrayCarry.nominal_grasp(TRAY)[s_]
                        Tw = Tw.copy(); Tw[:3, 3] += e["T_place"][:3, :3] @ np.array([0.0, 0.0, -0.005])
                        e["q_unload"][s_], _ = ctrl.ik[s_].solve(Tw, q0=np.asarray(wp["grasp"][s_], float), iters=400)
                a_ = min(1.0, tp / 1.0); qs = {s_: (1 - a_) * wp["grasp"][s_] + a_ * e["q_unload"][s_] for s_ in wp["grasp"]}
                if tp >= 1.0:
                    e["q_from"] = e["q_unload"]
                    if args.release_squat > 0:
                        Tw_ = T_w_torso
                        e["squat0"] = {"pelvis_xy": tr[:2].copy(), "torso_pitch": float(np.arcsin(-Tw_[2, 0])), "tray": T_tray[:3, 3].copy()}
                        e["phase"], e["t_ph"] = "p_squat", t
                    else:
                        e["phase"], e["t_ph"] = "p_out", t
            elif ph == "p_squat":
                # arms held; GR00T pelvis height command limited by the MEASURED descent (tray.SquatMonitor)
                qs = e["q_unload"]
                H0 = 0.74; s0 = e["squat0"]
                if "squat_mon" not in e:
                    e["squat_mon"] = TR.SquatMonitor(float(tr[2]), t, args.release_squat, strict=args.release_unload in ("servo", "servo_tilt"), limits=dict(TR.SQUAT_LIMITS, lead_m=args.squat_lead_m))
                    e["squat_cmd"] = 0.0; e["squat_t"] = t
                mon = e["squat_mon"]
                e["squat_cmd"] = min(e["squat_cmd"] + 0.05 * max(0.0, t - e["squat_t"]), mon.command(float(tr[2]))); e["squat_t"] = t
                depth = e["squat_cmd"]; e["h_cmd"] = H0 - depth
                cmd = W.BaseCommand(height=e["h_cmd"])
                drift = float(np.linalg.norm(tr[:2] - s0["pelvis_xy"]))
                dpitch = float(np.degrees(abs(np.arcsin(-T_w_torso[2, 0]) - s0["torso_pitch"])))
                tmove = float(np.linalg.norm(T_tray[:3, 3] - s0["tray"]))
                lc = e.get("last_contact") if e.get("cv") is not None else None
                st_s, why_, d_meas = mon.update(t, depth, float(tr[2]), t, lc, e.get("last_contact_t", float("nan")), drift, dpitch, tmove)
                fmax = TR._fmax(lc) if lc else float("nan")
                e.setdefault("squat_log", []).append([round(t, 2), round(depth * 1000, 1), round(e["h_cmd"], 4), round(float(tr[2]), 4),
                                                      None if d_meas is None else round(d_meas * 1000, 1), round(drift * 1000, 1),
                                                      round(dpitch, 2), round(tmove * 1000, 1), None if fmax != fmax else round(fmax, 2)])
                if st_s == "reached" and e.get("t_reached") is None:
                    e["t_reached"] = t
                if st_s == "abort":
                    e["retreat_blocked"] = "squat aborted: " + why_; e["h_hold"] = e["h_cmd"]; e["phase"] = "retreat_blocked"
                    print("SQUAT_ABORT", e["k"], why_, flush=True)
                elif e.get("t_reached") is not None and t - e["t_reached"] >= 1.0:
                    # measured-state release decision: planner clearance + base sweep, and the unchanged contact check
                    hn_ = [n for n in e["dof"] if any(f_ in n for f_ in ("thumb", "index", "middle", "ring", "pinky"))]
                    qm = npy(e["art"].get_dof_positions())[0]
                    ctx_ = RP.ReleaseContext(T_torso_tray=T_torso_tray_meas,
                                             q_arm={s_: [float(qm[e["dof"][n]]) for n in M.ARM_JOINTS[s_]] for s_ in ("left", "right")},
                                             hand_q={n: float(qm[e["dof"][n]]) for n in hn_}, pelvis_height=float(tr[2]), tray=TRAY,
                                             tray_vs_dest_xy=tuple((np.linalg.inv(e["dest"]["T_world_tray"]) @ T_tray)[:2, 3]),
                                             provenance={"T_torso_tray": "privileged sim", "q_arm": "measured", "hand_q": "measured",
                                                         "stand": "privileged layout"})
                    ok1, why1 = RP.release_clear(ctx_, ctx_.q_arm, T_torso_tray_meas)
                    ok2, why2 = TR.hands_clear(T_tw, lc or {}, TRAY)
                    e["release_log"].append({"squat_mm": round(depth * 1000, 1), "release_clear": [ok1, why1], "hands_clear": [ok2, why2], "t": round(t, 2)})
                    print("SQUAT_RELEASE_CHECK", e["k"], ok1, why1, ok2, why2, flush=True)
                    if ok1 and ok2:
                        e["q_retreat"] = e["q_unload"]; e["h_low"] = e["h_cmd"]; e["tray_at_retreat"] = T_tray.copy()
                        e["phase"], e["t_ph"] = "p_retreat", t
                    else:
                        e["retreat_blocked"] = f"after squat: {why1 if not ok1 else why2}"; e["h_hold"] = e["h_cmd"]; e["phase"] = "retreat_blocked"
            elif ph == "p_out":
                if args.release_check:
                    if e["cand_i"] >= len(e["cands"]):
                        e["retreat_blocked"] = "no reachable retreat pose clears the hands"; e["phase"] = "retreat_blocked"
                        print("RETREAT_BLOCKED", e["k"], e["retreat_blocked"], e.get("release_log"), flush=True)
                        qs = e["q_from"]
                    else:
                        tgt = e["cands"][e["cand_i"]][1]
                        a_ = min(1.0, tp / T_IN); qs = {s_: (1 - a_) * e["q_from"][s_] + a_ * tgt[s_] for s_ in tgt}
                        if tp >= T_IN + 0.5:          # settle, then verify contact and geometry
                            okc, why = TR.hands_clear(T_tw, e.get("last_contact") or {}, TRAY)
                            e["release_log"].append({"cand": e["cands"][e["cand_i"]][0], "ok": okc, "why": why, "t": round(t, 2)})
                            print("RELEASE_CHECK", e["k"], e["cands"][e["cand_i"]][0], okc, why, flush=True)
                            if okc:
                                e["q_retreat"] = tgt; e["phase"], e["t_ph"] = "p_retreat", t
                                e["tray_at_retreat"] = T_tray.copy()
                            else:
                                e["q_from"] = tgt; e["cand_i"] += 1; e["t_ph"] = t
                else:
                    a_ = min(1.0, tp / T_IN); qs = {s_: (1 - a_) * wp["grasp"][s_] + a_ * wp["pre"][s_] for s_ in wp["grasp"]}
                    if tp >= T_IN:
                        e["phase"], e["t_ph"] = "p_retreat", t
            elif ph == "p_retreat":
                qs = e.get("q_retreat", wp["pre"]); cmd = W.BaseCommand(-0.12, 0.0, 0.0, height=e.get("h_low"))
                if args.release_check:
                    # never keep stepping back while touching the tray or dragging it
                    lc = e.get("last_contact") or {}
                    fmax = max([float(np.linalg.norm(lc[s_])) for s_ in lc] or [float("inf")])
                    moved = float(np.linalg.norm(T_tray[:2, 3] - e["tray_at_retreat"][:2, 3]))
                    if fmax > 1.0 or moved > 0.005:
                        cmd = W.BaseCommand(height=e.get("h_low")); e["h_hold"] = e.get("h_low")
                        e["retreat_stopped"] = {"t": round(t, 2), "force_N": round(fmax, 2), "tray_moved_mm": round(1000 * moved, 1)}
                        e["phase"] = "retreat_stopped"
                        print("RETREAT_STOPPED", e["k"], e["retreat_stopped"], flush=True)
                if args.retreat_dist > 0 and e["phase"] == "p_retreat":
                    # measured step-back: base displacement from the sim root state (labelled odometry stand-in)
                    if "ret0" not in e:
                        e["ret0"] = {"p": tr[:2].copy(), "back": -R[:2, 0] / np.linalg.norm(R[:2, 0]), "t": t}; e["retreat_log"] = []
                    along_, lat_ = TR.retreat_progress(e["ret0"]["p"], e["ret0"]["back"], tr[:2])
                    lc_r = e.get("last_contact") if e.get("cv") is not None else None
                    mv_ = float(np.linalg.norm(T_tray[:2, 3] - e["tray_at_retreat"][:2, 3]))
                    dec_ = TR.retreat_decision(along_, t - e["ret0"]["t"], lc_r, mv_, dict(TR.RETREAT_LIMITS, target_m=args.retreat_dist))
                    e["retreat_log"].append([round(t, 2), round(1000 * along_, 1), round(1000 * lat_, 1), round(1000 * mv_, 2),
                                             None if not lc_r else round(TR._fmax(lc_r) or 0.0, 2), dec_])
                    if dec_ == "done":
                        e["retreat_done"] = {"t": round(t, 2), "along_mm": round(1000 * along_, 1), "lateral_mm": round(1000 * lat_, 1)}
                        print("RETREAT_DONE", e["k"], e["retreat_done"], flush=True)
                        e["phase"], e["t_ph"] = "p_stand", t
                    elif dec_.startswith("stop"):
                        cmd = W.BaseCommand(height=e.get("h_low")); e["h_hold"] = e.get("h_low")
                        e["retreat_stopped"] = {"t": round(t, 2), "reason": dec_, "along_mm": round(1000 * along_, 1)}
                        e["phase"] = "retreat_stopped"
                        print("RETREAT_STOPPED", e["k"], e["retreat_stopped"], flush=True)
                elif e["phase"] == "p_retreat" and tp >= 3.0:
                    e["phase"], e["t_ph"] = "p_stand", t
            else:
                qs = e.get("q_retreat", wp["pre"])
                if e.get("h_low") is not None:          # rise back to the default height after the retreat
                    cmd = W.BaseCommand(height=e["h_low"] + (0.74 - e["h_low"]) * min(1.0, tp / 2.0))
                if tp >= 3.0:
                    e["phase"] = "placed_done"
            joints = {n: float(v) for s_ in ("left", "right") for n, v in zip(M.ARM_JOINTS[s_], qs[s_])}
            up = W.UpperBodyCommand("joint", joints=joints, payload=pay)
    if (EXE is not None or e.get("ext")) and ctrl.carry is not None and getattr(ctrl.carry, "T_tray_wrist", None) is not None \
            and e["phase"] in ("carry", "exe_wait_place", "p_settle", "p_lower"):
        e["exe_fk_tray_w"] = T_w_torso @ fk_tray_in_torso(e, q)
    if e["phase"] == "exe_wait_place":
        cmd = W.BaseCommand(); up = W.UpperBodyCommand("carry")
        if EXE.allow("place"):
            exe_skill_fallbacks(e, "place")
            e["phase"], e["t_ph"] = "p_settle", t
    if e["phase"] in ("retreat_blocked", "retreat_stopped"):
        # terminal: stand still, arms where they are, height held (never stand up with the hands under the tray)
        cmd = W.BaseCommand(height=e.get("h_hold"))
        if e.get("t_term") is None:
            e["t_term"] = t
        if t - e["t_term"] >= 2.0:
            e["phase_final"] = e["phase"]; e["phase"] = "placed_done"
    if e["phase"] == "placed_done" and EXE is not None:
        exe_place_done(e, t, tr, R)
    if e["phase"] == "placed_done":
        # keep balancing until the batch ends (the lower policy keeps running): after a blocked/stopped release hold the
        # lowered height and the arm targets; after a completed place stand at the default height
        cmd = W.BaseCommand(height=e.get("h_hold") if e.get("phase_final") else None)
    if e["phase"] == "carry" and args.scenario != "place":
        tc = t - e["t_carry"]
        des, finished = scenario_cmd(e, tc, tr[:2], yaw_of(R))
        cmd = W.BaseCommand(*des)
        if e["push"] and e["push"][0] <= tc < e["push"][0] + 0.2:
            apply_push(e)
        up = W.UpperBodyCommand("carry")
        if finished:
            e["phase"] = "end"
    if e["phase"] == "end":
        cmd = W.BaseCommand()
        up = W.UpperBodyCommand("carry") if ctrl.carry is not None else W.UpperBodyCommand("hold")
    if e["phase"] == "dead":
        return True
    if args.carry_height_servo and e["phase"] == "carry" and cmd.height is None:
        # integral servo on the measured pelvis height (sim root state = stand-in for the leg/IMU state estimate)
        if e.get("h_ref_carry") is None:
            e["h_ref_carry"] = float(tr[2])
        e["h_int"] = float(np.clip(e.get("h_int", 0.0) + 2.0 * (e["h_ref_carry"] - float(tr[2])) * DT, -0.025, 0.025))
        cmd = W.BaseCommand(cmd.vx, cmd.vy, cmd.wz, 0.74 + e["h_int"], cmd.torso_rpy)
        e.setdefault("h_servo_log", []).append([round(t, 2), round(float(tr[2]), 4), round(e["h_int"] * 1000, 1)]) if S["ticks"] % 10 == 0 else None
    gate_ = e.get("ext_motion_gate") if e.get("ext") else None
    freeze_ = False
    if gate_ is not None:      # cafe body hold hook: may zero the base command and freeze the upper body (legs stay on the policy)
        cmd, freeze_ = gate_(e, t, cmd)
    if freeze_ and "ext_frozen_targets" not in e:   # captured BEFORE this step writes targets: the first held step cannot open the hands
        e["ext_frozen_targets"] = {i_: float(e["targets"][0, i_]) for nm_, i_ in e["dof"].items() if not any(s_ in nm_ for s_ in ("hip", "knee", "ankle"))}
    out = ctrl.step(cmd, st, up)
    tg = e["targets"]
    tg[0, e["body"]] = out.q_target
    for n, v in out.hand_targets.items():
        if n in e["dof"]:
            tg[0, e["dof"][n]] = v
    if freeze_:                # arm, waist and hand targets stay at their values from before the first held step
        for i_, v_ in e["ext_frozen_targets"].items():
            tg[0, i_] = v_
    if S["ticks"] % 50 == 0:
        e["kp"][0, e["body"]] = out.kp; e["kd"][0, e["body"]] = out.kd
        art.set_dof_stiffnesses(f32(e["kp"]), IDX0); art.set_dof_dampings(f32(e["kd"]), IDX0)
    art.set_dof_position_targets(f32(tg), IDX0)
    e["ff"][0, e["body"]] = out.tau_ff
    art.set_dof_actuation_forces(f32(e["ff"]), IDX0)
    log(e, t, tr, R, lt, T_tray, cmd, out)
    if e["phase"] != e.get("_last_ph"):
        hl = np.linalg.inv(T_tray) @ link_T(lt, e["L"]["left_wrist_yaw_link"])
        hr = np.linalg.inv(T_tray) @ link_T(lt, e["L"]["right_wrist_yaw_link"])
        print("PH", e["k"], round(t, 2), e["phase"], "tray_z", round(T_tray[2, 3], 3), "L_in_tray", np.round(hl[:3, 3], 3).tolist(),
              "R_in_tray", np.round(hr[:3, 3], 3).tolist(), "ik", {s: round(v.get("pos_err", 0) * 1000, 1) for s, v in out.info.get("ik", {}).items() if isinstance(v, dict) and "pos_err" in v}, flush=True)
        _hq = {n.replace("left_", "").replace("_joint", ""): round(float(q[i]), 2) for n, i in e["dof"].items()
               if n.startswith("left_") and any(f in n for f in ("thumb", "index", "middle", "ring", "pinky")) and "proximal" in n or n in ("left_thumb_metacarpal_joint",)}
        print("HANDQ", e["k"], e["phase"], _hq, flush=True)
        _ft = {}
        if e["phase"] == "settle":
            print("LINKS", [n for n in e["L"] if "left" in n and ("ring" in n or "thumb" in n or "base" in n)], flush=True)
        for _n in ("left_ring_tip_Link", "left_pinky_tip_Link", "left_middle_tip_Link", "left_thumb_tip_Link", "left_ring_distal_Link"):
            if _n in e["L"]:
                _ft[_n.replace("left_", "").replace("_Link", "")] = np.round((np.linalg.inv(T_tray) @ link_T(lt, e["L"][_n]))[:3, 3], 3).tolist()
        print("TIPS", e["k"], e["phase"], _ft, flush=True)
        e["_last_ph"] = e["phase"]
    if e["fell_at"] is None and (tr[2] < 0.4 or R[2, 2] < 0.5):      # est mode: tr = odometry (leg-kinematic height, IMU tilt)
        e["fell_at"] = round(t, 2)
    return e["phase"] in ("end", "dead", "placed_done") or bool(e.get("refused_done")) or bool(e.get("invalid_done"))


def wrist_fk_z(e):
    """Mean wrist height in torso_link from joint encoders (forward kinematics; no simulator link poses)."""
    q_ = npy(e["art"].get_dof_positions())[0]
    qd_ = {n: float(q_[i]) for n, i in e["dof"].items()}
    return float(np.mean([model.transform("torso_link", f"{s_}_wrist_yaw_link", qd_)[2, 3] for s_ in ("left", "right")]))


def start_carry(e, t, st, R, tr):
    if EXE is not None:
        exe_skill_fallbacks(e, "carry")
    ctrl = e["ctrl"]
    q_arms = {s: ctrl.upper_goal[ctrl.arm_slices[s]].copy() for s in ("left", "right")}
    T_cmd = e["T_torso_tray_g"].copy(); T_cmd[:3, 3] += T_cmd[:3, :3] @ np.array([0, 0, LIFT])
    if e["variant"] == "before":
        cfg = TR.CarryConfig(mode="torso", preload=0.0, payload_mass=0.0, lead_s=0.0)
        tc = TR.TrayCarry(cfg); tc.set_grasp(T_cmd, q_arms)
        ctrl.start_carry(tc, None)
    else:
        cfg = TR.CarryConfig(mode="level", preload=0.0, payload_mass=PAYLOAD, payload_com=COM_BY_SOURCE[e["payload"][1]], payload_split=e["payload"][0])
        tc = TR.TrayCarry(cfg)
        raise_m = 0.0
        if args.carry_clearance > 0:
            if e.get("tray_world_perc") is not None and e.get("wrist_z_close") is not None:
                meas = wrist_fk_z(e) - e["wrist_z_close"]                     # own sensors: wrist rise since the pinch closed
                src_ = "joint encoders: wrist FK rise since the pinch closed (no-slip assumption; head-camera co-motion check verifies)"
            else:
                meas = float(pose(e["tray_v"])[2, 3] - e["pick_top"])          # PRIVILEGED clearance (sim tray state)
                src_ = "privileged sim tray height"
            raise_m = TR.lift_trim(meas, args.carry_clearance, 0.03)
            e["lift_trim"] = {"measured_clearance_mm": round(1000 * meas, 1), "target_mm": round(1000 * args.carry_clearance, 1),
                              "raise_mm": round(1000 * raise_m, 1), "source": src_}
            print("LIFT_TRIM", e["k"], e["lift_trim"], flush=True)
        T_wt_ = link_T(npy(e["art"].get_link_transforms())[0], e["L"]["torso_link"])
        tc.set_grasp(T_cmd, q_arms, raise_m=raise_m, up=T_wt_[:3, :3].T @ np.array([0.0, 0.0, 1.0]))
        shp = TR.CommandShaper(v_cap=(max(args.speed, 0.05), 0.15, 0.5))
        ctrl.start_carry(tc, shp)
        if args.tray_tilt_source != "fk":
            raise SystemExit("--tray-tilt-source camera/fused is not wired into the sim loop yet")
        if args.hand_level_pid:
            ctrl.hand_pid = TR.HandLevelPID(*[float(x) for x in args.hand_level_pid.split(",")])
    e["t_carry"] = t
    e["h_ref_carry"] = float(npy(e["art"].get_root_transforms())[0][2]) if hasattr(e["art"], "get_root_transforms") else None
    e["phase"] = "carry"
    e["xy_start"] = tr[:2].copy()
    e["yaw_ref"] = yaw_of(R)
    if args.scenario == "push":
        sgn = 1.0 if e["rng"].uniform() < 0.5 else -1.0
        e["push"] = (3.0 + float(e["rng"].uniform(0, 1.0)), sgn)
    # carry-start references for slide / slip metrics
    T_tray = pose(e["tray_v"])
    e["cup0"] = [np.linalg.inv(T_tray) @ pose(v) for v in e["cup_v"]]
    lt = npy(e["art"].get_link_transforms())[0]
    e["slip0"] = np.linalg.inv(link_T(lt, e["L"]["left_wrist_yaw_link"])) @ T_tray


def apply_push(e):
    """Lateral push on the pelvis: force if the tensor API offers it, else the equivalent velocity impulse."""
    art = e["art"]
    tr = npy(art.get_root_transforms())[0]; R = quat_xyzw_to_matrix(tr[3:7])
    F = R @ np.array([0.0, e["push"][1] * args.push_n, 0.0])
    if HAS_FORCE:
        lt = npy(art.get_link_transforms())[0]
        f = np.zeros((1, art.max_links, 3), np.float32); f[0, e["L"]["pelvis"]] = F
        pos = np.zeros_like(f); pos[0, e["L"]["pelvis"]] = lt[e["L"]["pelvis"], :3]
        art.apply_forces_and_torques_at_position(f, np.zeros_like(f), pos, IDX0, True)
    else:
        vel = npy(art.get_root_velocities()); vel[0, :3] += F * DT / 35.0
        art.set_root_velocities(f32(vel), IDX0)


GRASP_LOG_PHASES = ("pre", "in", "close", "lift", "grasp_refused")


def log(e, t, tr, R, lt, T_tray, cmd, out):
    rec = {"t": round(t, 3), "phase": e["phase"], "pelvis": tr[:3].tolist(), "pelvis_up": float(R[2, 2]),
           "cmd": [cmd.vx, cmd.vy, cmd.wz], "tray": T_tray[:3, 3].tolist(), "tray_up": T_tray[:3, 2].tolist(),
           "tray_v": lin_vel(e["tray_v"]).tolist()}
    # per-robot foot trace (every robot, every tick): ankle_roll_link world positions from the sim link poses, so foot
    # lift/slip is measured exactly on every seed, not only on the robot that records an episode (tray.foot_motion)
    try:
        rec["feet"] = {s_: np.round(link_T(lt, e["L"][f"{s_}_ankle_roll_link"])[:3, 3], 5).tolist() for s_ in ("left", "right")}
    except (KeyError, IndexError):
        rec["feet"] = None
    if e["phase"] not in ("settle", "approach", "view_stop", "stop"):
        # kinematic contact proxy: wrists in the tray frame (grasp z = -0.021 m); wrist roll/yaw tracking error
        Ti = np.linalg.inv(T_tray)
        rec["wrist_in_tray"] = {s_: np.round((Ti @ link_T(lt, e["L"][f"{s_}_wrist_yaw_link"]))[:3, 3], 4).tolist() for s_ in ("left", "right")}
        _Wt = {s_: Ti @ link_T(lt, e["L"][f"{s_}_wrist_yaw_link"]) for s_ in ("left", "right")}
        rec["wrist_in_tray_yaw_deg"] = {s_: round(math.degrees(math.atan2(_Wt[s_][1, 0], _Wt[s_][0, 0])), 2) for s_ in _Wt}
        if getattr(e["ctrl"], "hand_pid", None) is not None and e["phase"] == "carry" and e["ctrl"].hand_pid.last:
            rec["hand_pid"] = e["ctrl"].hand_pid.last
        if e["phase"] == "carry":
            _qh = npy(e["art"].get_dof_positions())[0]
            rec["q_hand"] = [round(float(_qh[i]), 4) for i in e["hand"]]
            rec["q_hand_tgt"] = [round(float(e["targets"][0, i]), 4) for i in e["hand"]]
        try:
            _q = npy(e["art"].get_dof_positions())[0]
            rec["wrist_err_mrad"] = {s_: [round(1000 * float(_q[e["dof"][n]] - e["targets"][0, e["dof"][n]]), 1)
                                          for n in (f"{s_}_wrist_roll_joint", f"{s_}_wrist_pitch_joint", f"{s_}_wrist_yaw_joint")] for s_ in ("left", "right")}
        except Exception:  # noqa: BLE001
            pass
        if e["phase"].startswith("p_") or e["phase"] in ("retreat_blocked", "retreat_stopped", "placed_done") or e["phase"] in GRASP_LOG_PHASES:
            _qa = npy(e["art"].get_dof_positions())[0]
            rec["q_body"] = [round(float(_qa[i]), 4) for i in e["body"]]
            rec["q_hand"] = [round(float(_qa[i]), 4) for i in e["hand"]]
            rec["h_cmd"] = e.get("h_cmd")
        if e.get("cv") is not None:
            try:
                M_ = npy(e["cv"].get_contact_force_matrix(1.0 / 200))[0]       # (filters, 3) N on the tray
                k_ = e["cv_split"]
                rec["tray_contact_N"] = {"left": np.round(M_[:k_].sum(0), 2).tolist(), "right": np.round(M_[k_:].sum(0), 2).tolist()}
                if e["phase"] in GRASP_LOG_PHASES and e.get("cv_names"):
                    # per-link contact (which finger / palm link touches the tray), grasp phases only
                    rec["contact_links"] = {n_: np.round(M_[i_], 2).tolist() for i_, n_ in enumerate(e["cv_names"]) if float(np.linalg.norm(M_[i_])) > 0.2}
                e["last_contact"] = {"left": M_[:k_].sum(0), "right": M_[k_:].sum(0)}; e["last_contact_t"] = t
            except Exception as ex:  # noqa: BLE001
                e["contact_err"] = f"contact read: {ex}"; e["cv"] = None
    if e["phase"] in ("carry", "end", "p_settle", "p_lower", "p_release", "p_unload", "p_squat", "p_out", "p_retreat", "p_stand", "placed_done",
                      "retreat_blocked", "retreat_stopped"):
        cups = []
        for v, c0 in zip(e["cup_v"], e["cup0"]):
            Tc = pose(v)
            rel = np.linalg.inv(T_tray) @ Tc
            cups.append({"p": Tc[:3, 3].tolist(), "up": Tc[:3, 2].tolist(), "v": lin_vel(v).tolist(),
                         "slide": float(np.linalg.norm(rel[:2, 3] - c0[:2, 3])), "rel": rel[:3, 3].tolist()})
        rec["cups"] = cups
        Tl = link_T(lt, e["L"]["left_wrist_yaw_link"])
        rec["slip"] = float(np.linalg.norm((np.linalg.inv(Tl) @ T_tray)[:3, 3] - e["slip0"][:3, 3]))
        Tr_ = link_T(lt, e["L"]["right_wrist_yaw_link"])
        rec["hand_sep"] = float(np.linalg.norm(Tl[:3, 3] - Tr_[:3, 3]))
    e["log"].append(rec)


def perceive_now(tag, with_cups):
    """One head-D435i frame -> tray pose via the deploy-path skill; logged against the privileged tray pose.

    tag 'view': whole-tray view from the --view-x standoff (must not be truncated). tag 'grasp': at the grasp standoff;
    with a successful view, the view estimate is carried to the current torso frame by base odometry and used as the
    prior that tells the estimator which tray edge is the observed one (the near edge is cut by the image bottom)."""
    e = PERC["env"]
    d = e["rig"].read()
    if d is None:
        return False
    t = S["ticks"] * DT
    lt = npy(e["art"].get_link_transforms())[0]
    T_w_torso = link_T(lt, e["L"]["torso_link"])
    cache.Clear()
    m4 = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(e["rig_color"]))
    rq = m4.ExtractRotationQuat() * QX
    Tc = np.eye(4); Tc[:3, :3] = quat_xyzw_to_matrix([*rq.GetImaginary(), rq.GetReal()]); Tc[:3, 3] = list(m4.ExtractTranslation())
    # torso orientation from sim link state stands in for the IMU + waist FK estimate (labelled privileged in the summary)
    hf = HeadFrame.from_hal(d, PERC["K"], np.linalg.inv(T_w_torso) @ Tc, T_w_torso[:3, :3], stamp_s=t)
    T_priv = np.linalg.inv(T_w_torso) @ pose(e["tray_v"])
    rec = {"t": round(t, 2), "tag": tag, "phase": e["phase"]}
    prior = None
    if tag == "grasp" and e.get("view") is not None:
        # odometry transport of the full-view estimate (sim torso pose = privileged stand-in for leg/IMU odometry)
        prior = np.linalg.inv(T_w_torso) @ e["view"]["T_w_torso"] @ e["view"]["T"]
        pe = TPm.pose_error(prior, T_priv)
        rec["odom_prior_err_tray_mm"] = [round(v * 1000, 1) for v in pe["pos_tray_m"]]
        rec["odom_prior_yaw_err_deg"] = round(pe["yaw_deg"], 2)
        rec["base_moved_mm"] = round(1000 * float(np.linalg.norm(T_w_torso[:2, 3] - e["view"]["T_w_torso"][:2, 3])), 1)
    t0 = time.time()
    sk = PERC["skill"]
    try:
        tp = sk.perceive_tray(hf, PERC["seg"], prior=prior, with_cups=with_cups)
        err = TPm.pose_error(tp.T_torso_tray, T_priv)
        rec.update(ok=True, score=round(tp.score, 3), n_pts=int(tp.estimate.n_points),
                   partial=dict(tp.estimate.partial), resolved_by_prior=dict(tp.estimate.resolved_by_prior),
                   mask_border=tp.mask_border, prior_consistency=tp.prior_consistency,
                   pos_err_mm=round(err["pos_m"] * 1000, 1),
                   pos_err_tray_mm=[round(v * 1000, 1) for v in err["pos_tray_m"]], yaw_err_deg=round(err["yaw_deg"], 2),
                   normal_err_deg=round(err["normal_deg"], 2), tilt_perc_deg=round(tp.tilt_deg, 2),
                   cups_seen=len(tp.cups) if with_cups else None,
                   cups_on_tray=sum(1 for c in tp.cups if c.get("on_tray")) if with_cups else None,
                   cup_scores=tp.cup_scores if with_cups else None,
                   footprint_mm=[round(v * 1000, 1) for v in tp.estimate.footprint_m],
                   rim_check_mm=None if tp.estimate.rim_check_m is None else round(tp.estimate.rim_check_m * 1000, 1))
        if prior is not None and sk.last_points is not None:
            # same mask/points without the prior (dev20 behaviour), for comparison only
            up_ = hf.R_world_torso.T @ np.array([0.0, 0.0, 1.0])
            e0 = TPm.estimate_tray_pose(sk.last_points, sk.spec, up=up_, forward=np.array([1.0, 0.0, 0.0]), prior=None)
            if e0 is not None:
                er0 = TPm.pose_error(e0.T, T_priv)
                rec["no_prior_err_tray_mm"] = [round(v * 1000, 1) for v in er0["pos_tray_m"]]
        try:
            sk.check_grasp_observable(tp)
            rec["grasp_observable"] = True
        except TraySkillError as ex:
            rec["grasp_observable"] = False; rec["grasp_refusal"] = str(ex)
        if tag == "view":
            full = not any(tp.estimate.partial.values()) and not any(tp.mask_border.values())
            rec["full_view"] = full
            if full:
                e["view"] = {"T": tp.T_torso_tray, "T_w_torso": T_w_torso.copy(), "t": t}
            else:
                e["view_fail"] = f"view truncated: partial {tp.estimate.partial}, mask on border {tp.mask_border}"
            e["viewed"] = True
        if tag == "grasp":
            if rec["grasp_observable"]:
                e["perc"] = {"t": t, "T": tp.T_torso_tray}
            elif args.perceive == "closed":
                e["perc_fail"] = "grasp_unobservable: " + rec["grasp_refusal"]
            e["shadow_grasp"] = True
    except TraySkillError as ex:
        rec.update(ok=False, reason=str(ex))
        if tag == "view":
            e["view_fail"] = str(ex); e["viewed"] = True
        if tag == "grasp":
            e["shadow_grasp"] = True
            if args.perceive == "closed":
                e["perc_fail"] = "perception_failed: " + str(ex)
    rec["latency_s"] = round(time.time() - t0, 3)
    PERC["last_t"] = t
    PERC["log"].append(rec)
    print("PERC " + json.dumps(rec), flush=True)
    return True


sub = None if HOSTED else omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)   # hosted: host.on_physics drives on_step

# ---------------- live executor (e2e protocol) ----------------
def _ffmpeg():
    # ffmpeg on PATH (Spark), else the binary bundled with imageio-ffmpeg if installed (Windows laptop); None = frames only
    import shutil
    exe = shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg  # noqa: E402
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:  # noqa: BLE001
            exe = None
    return exe


def fk_tray_in_torso(e, q):
    # held-tray pose in torso_link from the MEASURED arm joints (encoders) and the grasp-time wrist-in-tray transforms
    ctrl = e["ctrl"]; qb = np.asarray(q, float)[e["body"]][ctrl.upper_idx]
    Ts = [ctrl.carry.ik[s_].fk(qb[ctrl.arm_slices[s_]]) @ np.linalg.inv(ctrl.carry.T_tray_wrist[s_]) for s_ in ("left", "right")]
    T = Ts[0].copy(); T[:3, 3] = 0.5 * (Ts[0][:3, 3] + Ts[1][:3, 3])
    return T


def exe_contacts(e):
    hands = {k_: np.asarray(v_, float) for k_, v_ in (e.get("last_contact") or {}).items()}
    net = np.zeros(3)
    try:
        net = npy(e["cv"].get_net_contact_forces(1.0 / 200))[0]
    except Exception as ex:  # noqa: BLE001
        e["exe_net_err"] = str(ex)
    return hands, net


def exe_dest_contact(e):
    # PhysX contact report (the tray has PhysxContactReportAPI): force between the tray and the destination counter
    # (DestStand / DestPillar) in the last physics step = impulse / physics dt. Physics measurement, no pose truth.
    from omni.physx import get_physx_simulation_interface  # noqa: E402
    from pxr import PhysicsSchemaTools  # noqa: E402
    hdrs, data = get_physx_simulation_interface().get_contact_report()
    tray = e["tray_path"]; imp = np.zeros(3); n = 0
    for h in hdrs:
        ps_ = [str(PhysicsSchemaTools.intToSdfPath(x_)) for x_ in (h.actor0, h.actor1, h.collider0, h.collider1)]
        hit_t = any(q_.startswith(tray) for q_ in ps_)
        hit_d = any(q_.startswith(e["root"]) and ("/DestStand" in q_ or "/DestPillar" in q_) for q_ in ps_) or \
            any(q_.startswith(c_) for q_ in ps_ for c_ in (e["dest"].get("contact_prims") or ()))
        if hit_t and hit_d:
            for i_ in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                imp += np.asarray(data[i_].impulse, float); n += 1
    return {"tray_dest_contact_points": n, "tray_dest_force_N": round(float(np.linalg.norm(imp)) / (DT / 4), 2)}


def exe_truth(e):
    T_tray = pose(e["tray_v"])
    up = T_tray[:3, 2]
    cups = [np.linalg.inv(T_tray) @ pose(v_) for v_ in e["cup_v"]]
    on = [bool(abs(c_[0, 3]) < TRAY.depth_x / 2 + 0.01 and abs(c_[1, 3]) < TRAY.length_y / 2 + 0.01 and -0.01 < c_[2, 3] < 0.12) for c_ in cups]
    upright = [float(np.degrees(np.arccos(np.clip(c_[2, 2], -1, 1)))) for c_ in cups]
    return {"truth_tray_lab": EXE.lab.xyz(T_tray[:3, 3]), "truth_tray_tilt_deg": round(float(np.degrees(np.arccos(np.clip(up[2], -1, 1)))), 2),
            "truth_tray_speed_mps": round(float(np.linalg.norm(lin_vel(e["tray_v"]))), 4),
            "truth_cups_on_tray": int(sum(on)), "truth_cups_upright": int(sum(u_ < 20 for u_ in upright)), "truth_cups_total": len(cups)}


def exe_skill_fallbacks(e, skill):
    # simulator reads still inside the G1 skills (reported every time; not yet replaced by perception/odometry)
    if skill == "pick":
        EXE.note_fallback("G1-S4", "pick: approach + grasp targets", "tray pose from simulator state (no tray perception in the executor)")
    if skill == "carry":
        EXE.note_fallback("G1-S2", "carry start: lift trim", "tray clearance above the pick counter from simulator state")
        EXE.note_fallback("G1-S1", "carry: final approach", "destination counter pose from the authored scene, tray-in-torso from simulator state")
        EXE.note_fallback("G1-S3", "carry: robot position fact", "pelvis pose from simulator link state as odometry stand-in")
        if args.executor_layout == "local":
            EXE.note_fallback("F10", "carry (local layout)", "fixed straight place_d walk in the executor scene; params.route is not used")
    if skill == "place":
        EXE.note_fallback("G1-S1", "place: release pose", "destination counter top from the authored scene")
        EXE.note_fallback("G1-S3", "place: tray position fact", "hand-FK estimate composed with the torso pose from simulator link state")


def exe_pick_done(e, t):
    if not EXE.allow("pick"):
        return
    exe_skill_fallbacks(e, "pick")
    hands, net = exe_contacts(e)
    hl = float(np.linalg.norm(hands.get("left", np.zeros(3)))); hr = float(np.linalg.norm(hands.get("right", np.zeros(3))))
    gc = e.get("grasp_check") or {}
    ok = hl > 1.0 and hr > 1.0 and gc.get("ok", True)
    meas = {"hand_contact_N": {"left": round(hl, 2), "right": round(hr, 2)}, "grasp_check": gc, "lift_mm": round(1000 * LIFT, 1), **exe_truth(e)}
    facts = [{"s": "tray", "p": "held_by", "o": "g1", "source": "physics"}] if ok else []
    EXE.state = "holding" if ok else "failed"
    EXE.finish(ok, None if ok else f"tray not held by both hands (contact N left {hl:.1f}, right {hr:.1f}; grasp check {gc.get('reasons')})",
               facts, meas, [str(EXE.d / "video")])


def exe_carry_done(e, t, tr, R):
    if not EXE.allow("carry"):
        return
    exe_skill_fallbacks(e, "carry")
    hands, net = exe_contacts(e)
    hl = float(np.linalg.norm(hands.get("left", np.zeros(3)))); hr = float(np.linalg.norm(hands.get("right", np.zeros(3))))
    held = hl > 1.0 and hr > 1.0
    ok = held and e.get("arrived") is not None
    rp = EXE.lab.xyz(tr[:3])
    yd = EXE.lab.yaw_deg(R); gate = EXE.active.get("_arrival")
    extra = {}
    if gate:
        pos_err = math.hypot(rp[0] - gate["xy"][0], rp[1] - gate["xy"][1])
        yaw_err = abs((yd - gate["yaw_deg"] + 180) % 360 - 180)
        extra = {"arrive_err_m": round(pos_err, 3), "arrive_err_yaw_deg": round(yaw_err, 2), "approach_pose": gate}
        ok = ok and pos_err <= gate["pos_tol_m"] and yaw_err <= gate["yaw_tol_deg"]
    meas = {"robot_pose_lab": rp + [yd], "robot_pose_source": TE.POSE_SOURCE, **extra,
            "hand_contact_N": {"left": round(hl, 2), "right": round(hr, 2)}, "arrive_err": e.get("place_arrive_err"),
            "carry_distance_m": round(float(np.linalg.norm(tr[:2] - e["xy_start"])), 3), "carry_s": e.get("arrived"),
            "carry_route": ({k_: v_ for k_, v_ in e["exe_rt"].items() if k_ != "pp"} if e.get("exe_rt") else "straight walk of place_d in the executor scene (not the lab route)"),
            "carry_tilt_max_deg_truth": e.get("exe_tilt_max"), **exe_truth(e)}
    facts = [{"s": "g1", "p": "near", "o": EXE.dest_table or EXE.table, "source": "physics", "position": rp}] if ok else []
    if held:
        facts.append({"s": "tray", "p": "held_by", "o": "g1", "source": "physics"})
    why = None if ok else ("tray not held at arrival" if not held else "did not arrive within 30 s" if e.get("arrived") is None else "measured loaded arrival is outside params.arrival tolerance")
    EXE.state = "at_table" if ok else "failed"
    EXE.finish(ok, why, facts, meas, [str(EXE.d / "video")])


def exe_place_done(e, t, tr, R):
    if not EXE.allow("place"):
        return
    if e.get("exe_place_t") is None:
        e["exe_place_t"] = t
    if t - e["exe_place_t"] < 1.0:        # one more second at rest before measuring
        return
    exe_skill_fallbacks(e, "place")
    hands, net = exe_contacts(e)
    sc = TE.support_check(hands, net, TRAY.mass)
    dc = exe_dest_contact(e)
    if dc["tray_dest_contact_points"] == 0 and t - e["exe_place_t"] < 1.5:      # no report this step: try the next ticks
        return
    w_all = PAYLOAD * 9.81
    sc.update(dc, expected_N=round(w_all, 2), net_err=e.get("exe_net_err"),
              supported=bool(dc["tray_dest_contact_points"] > 0 and abs(dc["tray_dest_force_N"] - w_all) <= 0.35 * w_all))
    T_est = e.get("exe_fk_tray_w")
    est = None if T_est is None else EXE.lab.xyz(T_est[:3, 3])
    blocked = e.get("phase_final")
    ok = sc["hands_off"] and sc["supported"] and not blocked
    meas = {"fk_estimate_lab": est, "support": sc, "release": {"blocked": e.get("retreat_blocked"), "stopped": e.get("retreat_stopped"), "phase_final": blocked},
            "tray_position_source": "hand-FK of measured arm joints at the last carry tick before release, composed with the torso pose (sim link state, odometry stand-in)",
            "place_arrive_err": e.get("place_arrive_err"), **exe_truth(e)}
    facts = [{"s": "tray", "p": "on", "o": EXE.dest_table or EXE.table, "source": "physics", "position": est}] if ok else []
    why = None
    if not ok:
        why = ("release did not complete: " + str(e.get("retreat_blocked") or e.get("retreat_stopped"))) if blocked else \
              (f"tray not resting on the support with the hands off ({sc})")
    EXE.state = "delivered" if ok else "failed"
    EXE.finish(ok, why, facts, meas, [str(EXE.d / "video")])


def exe_route_start(e, t, tr, R):
    # carry along a route in the lab frame: caller's params.route (G1 team Navigation agent) or, if absent, A* on the authored
    # lab map (fallback, labelled). Goal = 0.45 m before the arrival pose for the destination counter, then turn to its heading.
    from crossbot.robots.g1.carry_route import PurePursuit, plan  # noqa: E402
    pr_ = (EXE.active or {}).get("params") or {}
    tb = pr_.get("dest")
    e["dest"] = e["dests"][tb]
    Td = e["dest"]["T_world_tray"]; fwd = Td[:3, 0]
    T_tray = pose(e["tray_v"])
    d_hold = float((R.T @ (T_tray[:3, 3] - tr[:3]))[0])          # tray ahead of the pelvis while held
    arrive = Td[:2, 3] - fwd[:2] * d_hold
    goal = arrive - fwd[:2] * 0.45
    src, route = "caller", pr_.get("route")
    if route:
        P = np.array([[float(a), float(b)] for a, b in route])
        P = np.vstack([tr[:2], P])
        e["exe_route_end_err_m"] = round(float(np.linalg.norm(P[-1] - EXE.active["_arrival"]["xy"])), 3)
    else:
        src = "executor fallback: A* on the authored lab map envs/coffee_lab/maps (privileged, no room geometry in physics)"
        EXE.note_fallback("F10", "carry: route", "params.route absent; executor planned its own route (--route-fallback baseline)")
        try:
            P = plan(tr[:2], goal)
        except Exception as ex:  # noqa: BLE001
            rp_ = e["dest"].get("robot_pose")
            try:
                P = plan(tr[:2], np.asarray(rp_[:2], float)); src += f"; goal not free ({ex}), planned to the layout robot_pose"
                EXE.note_fallback("F10", "carry: alternate baseline goal", "baseline A* approach failed; planned to the layout robot_pose")
            except Exception as ex2:  # noqa: BLE001
                P = np.array([tr[:2], goal]); src += f"; A* failed ({ex2}), straight line"
                EXE.note_fallback("F10", "carry: straight-line baseline", "baseline A* failed at both goal poses")
    if src != "caller" and np.linalg.norm(P[-1] - goal) > 0.05:      # baseline planner only: caller routes are never extended
        P = np.vstack([P, goal])
    L_ = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
    e["exe_rt"] = {"pp": PurePursuit(P, v_max=args.speed, wz_max=args.turn_rate, v_min=EXE_V_MIN), "t0": t, "prog": (t, [float(tr[0]), float(tr[1])]), "route": np.round(P, 3).tolist(), "source": src,
                   "length_m": round(L_, 2), "yaw_goal": math.atan2(fwd[1], fwd[0]), "timeout_s": 60.0 + 3.0 * L_ / max(args.speed, 0.05),
                   "d_hold_m": round(d_hold, 3)}
    e["phase"] = "exe_route"
    print("EXE_ROUTE", json.dumps({k_: v_ for k_, v_ in e["exe_rt"].items() if k_ != "pp"}), flush=True)


def exe_pose_lab():
    rt_ = npy(ENV[0]["art"].get_root_transforms())[0]
    if not np.all(np.isfinite(rt_[:7])):
        return None
    return EXE.lab.xyz(rt_[:3]) + [EXE.lab.yaw_deg(quat_xyzw_to_matrix(rt_[3:7]))]


def exe_approach(target, loaded=False):
    """Agreed navigate_to / carry approach pose in the coffee_lab frame (lab layout: scene frame = lab frame)."""
    e = ENV[0]
    if target in TE.PICK_TARGETS:
        return [round(LAB_PICK[0], 3), round(LAB_PICK[1], 3)], round(LAB_PICK[2], 2)
    x, y, yaw = LAB_DELIV[target]["robot_pose"]
    return [float(x), float(y)], float(yaw)


def exe_nav_start(e, t, tr, R):
    # unloaded walk along the caller route (G1 Navigation), then a local align (<= ROUTE_END_TOL_M) to the agreed approach pose
    from crossbot.robots.g1.carry_route import PurePursuit  # noqa: E402
    pr_ = EXE.active.get("params") or {}
    tgt = pr_.get("target") or pr_.get("dest")
    EXE.note_fallback("G1-S3", "navigate_to: route tracking and arrival", "Isaac pelvis root pose used as odometry stand-in")
    gate = EXE.active["_arrival"]
    xy, yd = gate["xy"], gate["yaw_deg"]
    pts = [np.asarray(tr[:2], float)]
    for a, b in pr_["route"]:
        p_ = np.array([float(a), float(b)])
        if np.linalg.norm(p_ - pts[-1]) > 0.02:
            pts.append(p_)
    P = np.array(pts)
    L_ = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))) if len(P) > 1 else 0.0
    e["exe_nav"] = {"pp": PurePursuit(P, v_max=args.speed, wz_max=args.turn_rate, v_min=EXE_V_MIN) if len(P) > 1 else None, "t0": t, "t_stage": t,
                    "prog": (t, [float(tr[0]), float(tr[1])]),
                    "stage": "route" if len(P) > 1 else "align", "target": tgt, "goal_xy": xy, "goal_yaw_deg": yd, "arrival": gate,
                    "route": np.round(P, 3).tolist(), "source": "caller (G1 Navigation)", "length_m": round(L_, 2),
                    "timeout_s": 60.0 + 3.0 * L_ / max(args.speed, 0.05)}
    e["phase"] = "exe_nav"
    print("EXE_NAV", json.dumps({k_: v_ for k_, v_ in e["exe_nav"].items() if k_ != "pp"}), flush=True)


def exe_nav_step(e, t, tr, R):
    nv = e["exe_nav"]; yaw = yaw_of(R); up_ = W.UpperBodyCommand("hold"); cmd_ = W.BaseCommand()
    gx, gy = nv["goal_xy"]; gyaw = math.radians(nv["goal_yaw_deg"])
    if nv["stage"] == "route":
        if not nv["pp"].done:
            vx_, wz_ = nv["pp"].step(tr[:2], yaw)
            cmd_ = W.BaseCommand(vx_, 0.0, float(np.clip(wz_, -args.turn_rate, args.turn_rate)))
            if exe_stalled(nv, t, tr):
                exe_nav_done(e, t, tr, R, f"navigate_to route stalled: moved < {EXE_STALL_M} m in {EXE_STALL_S:.0f} s")
                return W.BaseCommand(), up_
        else:
            nv["t_route_done"] = round(t - nv["t0"], 2); nv["route_end_err_m"] = round(math.hypot(gx - tr[0], gy - tr[1]), 3)
            nv["stage"], nv["t_stage"] = "align", t
    if nv["stage"] == "align":
        ex, ey = gx - float(tr[0]), gy - float(tr[1]); c_, s_ = math.cos(yaw), math.sin(yaw)
        exr, eyr = c_ * ex + s_ * ey, -s_ * ex + c_ * ey
        yerr = math.atan2(math.sin(gyaw - yaw), math.cos(gyaw - yaw)); dist = math.hypot(ex, ey)
        if dist > TE.ROUTE_END_TOL_M + 0.12:
            exe_nav_done(e, t, tr, R, "route tracking ended too far from the approach for local alignment")
            return W.BaseCommand(), up_
        vx = 0.0 if abs(exr) <= 0.02 else math.copysign(float(np.clip(max(0.08, 1.0 * abs(exr)), 0.0, 0.15)), exr)
        vy = 0.0 if abs(eyr) <= 0.02 else math.copysign(float(np.clip(max(0.06, 1.2 * abs(eyr)), 0.0, 0.10)), eyr)
        cmd_ = W.BaseCommand(vx, vy, float(np.clip(1.2 * yerr, -args.turn_rate, args.turn_rate)))
        if dist <= 0.05 and abs(yerr) <= math.radians(3.0):
            nv["stage"], nv["t_stage"] = "still", t; cmd_ = W.BaseCommand()
        elif t - nv["t_stage"] > 25.0:
            nv["align_timeout"] = True; nv["stage"], nv["t_stage"] = "still", t; cmd_ = W.BaseCommand()
    if nv["stage"] == "still":
        cmd_ = W.BaseCommand()
        if t - nv["t_stage"] >= 1.0:
            exe_nav_done(e, t, tr, R, None)
            return cmd_, up_
    if t - nv["t0"] > nv["timeout_s"]:
        exe_nav_done(e, t, tr, R, f"navigate_to timeout after {nv['timeout_s']:.0f} s in stage {nv['stage']}")
        return W.BaseCommand(), up_
    return cmd_, up_


def exe_nav_done(e, t, tr, R, why):
    nv = e["exe_nav"]; gx, gy = nv["goal_xy"]
    rp = EXE.lab.xyz(tr[:3]); yd = EXE.lab.yaw_deg(R)
    perr = math.hypot(rp[0] - gx, rp[1] - gy); yerr = abs((yd - nv["goal_yaw_deg"] + 180.0) % 360.0 - 180.0)
    tol_m, tol_y = nv["arrival"]["pos_tol_m"], nv["arrival"]["yaw_tol_deg"]
    if nv["target"] in TE.PICK_TARGETS:
        tol_m, tol_y = min(tol_m, TE.PICK_POSE_TOL_M), min(tol_y, TE.PICK_POSE_TOL_YAW_DEG)
    ok = why is None and perr <= tol_m and yerr <= tol_y
    if why is None and not ok:
        why = f"arrival out of tolerance: {perr:.3f} m / {yerr:.1f} deg from the {nv['target']} approach pose (tol {tol_m} m, {tol_y} deg)"
    meas = {"robot_pose_lab": rp + [yd], "robot_pose_source": TE.POSE_SOURCE,
            "approach_pose": {"target": nv["target"], "xy": nv["goal_xy"], "yaw_deg": nv["goal_yaw_deg"]},
            "arrive_err": {"pos_m": round(perr, 3), "yaw_deg": round(yerr, 2)},
            "arrive_err_m": round(perr, 3), "arrive_err_yaw_deg": round(yerr, 2),
            "tolerance": {"pos_m": tol_m, "yaw_deg": tol_y},
            "nav": {k_: v_ for k_, v_ in nv.items() if k_ not in ("pp", "t0", "t_stage")}, "duration_s": round(t - nv["t0"], 2)}
    facts = [{"s": "g1", "p": "near", "o": nv["target"], "source": "physics", "position": rp[:2]}] if ok else []
    EXE.finish(ok, why, facts, meas, [str(EXE.d / "video")])
    e["exe_nav"] = None; e["phase"] = "settle"


EXE_V_MIN, EXE_STALL_S, EXE_STALL_M = 0.08, 20.0, 0.05   # GR00T barely steps below ~0.08 m/s; f10_lab_1125 stood 205 s at vx 0.044


def exe_stalled(st_, t, tr):
    """Progress watchdog for route following: True when the pelvis moved < EXE_STALL_M in the last EXE_STALL_S."""
    t0_, xy0_ = st_["prog"]
    if math.hypot(float(tr[0]) - xy0_[0], float(tr[1]) - xy0_[1]) >= EXE_STALL_M:
        st_["prog"] = (t, [float(tr[0]), float(tr[1])]); return False
    return t - t0_ > EXE_STALL_S


def exe_abort(e, t, tr, why):
    """Stop the route, keep standing and holding (no collapse), report the failure with the pose and cause."""
    rp = EXE.lab.xyz(tr[:3])
    e["exe_abort"] = {"t": round(t, 2), "why": why, "pose_lab": rp}
    e["phase"] = "exe_abort_hold"
    print("EXE_ABORT", json.dumps(e["exe_abort"]), flush=True)
    EXE.fail_state(f"{why} at {rp[:2]} (robot standing, tray in hands)")


def exe_watch(e):
    if e["phase"] in ("exe_route", "carry") and EXE.allow("carry"):
        _up = pose(e["tray_v"])[2, 2]
        e["exe_tilt_max"] = round(max(e.get("exe_tilt_max") or 0.0, float(np.degrees(np.arccos(np.clip(_up, -1, 1))))), 2)
        lc = e.get("last_contact") or {}
        lo = all(float(np.linalg.norm(lc.get(s_, np.zeros(3)))) < 0.5 for s_ in ("left", "right")) if lc else False
        tt = S["ticks"] * DT
        if lo:
            e.setdefault("exe_low_since", tt)
            if tt - e["exe_low_since"] > 1.0:
                e["fail"] = f"tray lost during carry: both hand contact forces < 0.5 N since t={e['exe_low_since']:.2f}"
                EXE.fail_state(e["fail"]); return
        else:
            e.pop("exe_low_since", None)
    ph = e["phase"]
    if ph == "dead":
        EXE.fail_state(("robot fell at t=%s: %s" % (e["fell_at"], e.get("fail"))) if e.get("fell_at") else ("simulation stopped this robot: %s" % e.get("fail")))
    elif ph == "scene_invalid":
        EXE.fail_state("scene invalid at start: " + str(e.get("scene_invalid")))
    elif e.get("refused_done") or ph == "grasp_refused":
        if EXE.allow("pick") or EXE.state != "failed":
            EXE.fail_state("grasp check refused the lift: " + str((e.get("grasp_check") or {}).get("reasons")))


# ---------------- run ----------------
out_dir = args.out or (os.path.join(os.path.expanduser(args.executor_dir), "sim") if args.executor_dir else
                       os.path.join(REPO, "runs", "g1_tray", f"{args.scenario}_{args.speed:.2f}_{time.strftime('%Y%m%d_%H%M%S')}"))
os.makedirs(out_dir, exist_ok=True)
vid_dir = os.path.join(out_dir, "video_frames")
writer = None
if REC is not None:
    from crossbot.hal.episode import EpisodeWriter  # noqa: E402
    Kc = DK["color"]; Kd = DK["depth"]
    meta = {"source": "isaac_sim_6.0.1", "robot": "g1_29dof_revo2", "arms": ["left", "right"], "record_hz": 10,
            "calibration_id": "sim-urdf-ideal", "task": f"carry_tray/{args.scenario}", "variant": REC["variant"], "seed": REC["seed"],
            "cameras": {"head_d435": {"model": "Intel RealSense D435i (D435iRig observation model)", "width": DW, "height": DH,
                                      "K_color": [[Kc["fx"], 0, Kc["cx"]], [0, Kc["fy"], Kc["cy"]], [0, 0, 1]],
                                      "K_depth": [[Kd["fx"], 0, Kd["cx"]], [0, Kd["fy"], Kd["cy"]], [0, 0, 1]],
                                      "mount": "torso_link -> d435_link (unitree_ros URDF)"}},
            "hand_joint_names": [{i: n for n, i in REC["dof"].items()}[i] for i in REC["hand"]],
            "body_joint_names": list(M.BODY_JOINTS),
            "recording_starts": "settle (whole episode: approach, view, grasp, lift, carry, place)",
            "notes": "arms.q = G1 arm joints (7 each, G1 limits, not xArm); gripper = mean Revo2 closure 0..1; extra fields: body_q (29), "
                     "pelvis, tray and cup poses, base command, controller targets"}
    writer = EpisodeWriter(os.path.join(out_dir, "episodes"), f"g1_tray_{args.scenario}_{REC['variant']}_s{REC['seed']}", meta)
if args.cafe_controller and not (args.executor_dir and args.executor_layout == "lab"):
    raise SystemExit("--cafe-controller needs --executor-dir and --executor-layout lab")
if args.executor_dir:
    from crossbot.robots.g1 import tray_executor as TE  # noqa: E402
    from pathlib import Path as _P  # noqa: E402
    if args.scenario != "place" or len(ENV) != 1:
        raise SystemExit("--executor-dir needs --scenario place and exactly one robot (one seed, --variants after)")
    _exe_dir = _P(args.executor_dir)
    if args.cafe_controller:
        from crossbot.robots.g1 import cafe_controller as CC, tray_body as TB  # noqa: E402
        CAFE = CC.DirBridge(args.executor_dir, CC.from_layout_file(TB.TraySimBody(globals(), ENV[0]), route_fallback=args.route_fallback))
    else:
        EXE = TE.Executor(args.executor_dir, args.executor_table,
                          scene_note=f"G1 tray scene: flat tray + {len(ENV[0]['cup_v'])} cups on a pick counter; carry = straight {args.place_d} m walk; "
                                     f"destination = counter of the same shape (top {ENV[0]['dest']['stand_top']:.3f} m) placed at {args.executor_table} tray_place in the lab frame")
        EXE.lab = TE.LabFrame(ENV[0]["dest"]["T_world_tray"], args.executor_table, identity=args.executor_layout == "lab")
        EXE.layout, EXE.route_fallback = args.executor_layout, args.route_fallback
        EXE.pose_fn = exe_pose_lab
        if args.executor_layout == "lab":
            EXE.approach_fn = exe_approach
        if args.executor_layout == "lab":
            EXE.tables = sorted(ENV[0]["dests"])
        EXE.ready()
    from isaacsim.sensors.experimental.rtx import CameraSensor as _CS, RtxCamera as _RC  # noqa: E402
    from isaacsim.core.utils.viewports import set_camera_view as _scv  # noqa: E402
    EXECAMS = {}
    for _n in [c_ for c_ in args.exe_cams.split(",") if c_]:
        _pp = f"/World/ExeCam_{_n}"
        _c = _RC(_pp, tick_rate=10, translations=np.array([0.0, 0.0, 0.0]), orientations=np.array([1.0, 0, 0, 0]))
        _u = UsdGeom.Camera(stage.GetPrimAtPath(_pp))
        _u.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0)); _u.GetFocalLengthAttr().Set(18.0 if _n != "hands" else 14.0)
        _u.GetHorizontalApertureAttr().Set(20.955); _u.GetVerticalApertureAttr().Set(11.79)
        _dir = _exe_dir / "video" / _n; _dir.mkdir(parents=True, exist_ok=True)
        EXECAMS[_n] = {"path": _pp, "sensor": _CS(_c, resolution=(540, 960), annotators=["rgb"]), "dir": _dir, "n": 0, "ts": []}
    _e0 = ENV[0]
    _Rh = _e0["dest"]["T_world_tray"][:3, :3]
    _mid = 0.5 * (_e0["tray_spawn_T"][:3, 3] + _e0["dest"]["T_world_tray"][:3, 3])


def exe_cam_views():
    e = ENV[0]
    rt = npy(e["art"].get_root_transforms())[0]
    Tt = pose(e["tray_v"])
    v = {}
    cen = np.array([rt[0], rt[1], 0.85])
    v["wide"] = (cen + _Rh @ np.array([-1.6, -2.4, 0.9]), cen)
    if args.executor_layout == "lab":
        v["wide"] = (cen + np.array([-2.2, -2.2, 1.5]), cen)
        v["side"] = (np.array([3.6, -2.5, 8.0]), np.array([3.6, 6.5, 0.0]))      # lab overview
    v["hands"] = ((Tt @ np.array([0.40, -0.60, 0.22, 1.0]))[:3], (Tt @ np.array([-0.06, -0.224, 0.03, 1.0]))[:3])
    v["side"] = (_mid + _Rh @ np.array([0.0, -3.0, 0.6]) + np.array([0, 0, 0.7]), _mid + np.array([0, 0, 0.0]))
    return v


def exe_capture():
    from PIL import Image  # noqa: E402
    vs = exe_cam_views()
    for n_, c_ in EXECAMS.items():
        if n_ in vs:
            _scv(eye=vs[n_][0].tolist(), target=vs[n_][1].tolist(), camera_prim_path=c_["path"])
        rg, _ = c_["sensor"].get_data("rgb")
        if rg is not None:
            Image.fromarray(np.array(rg.numpy()[..., :3], dtype=np.uint8)).save(str(c_["dir"] / f"{c_['n']:05d}.jpg"), quality=85)
            c_["ts"].append(round(S["ticks"] * DT, 3)); c_["n"] += 1


wall0 = time.time()
frame_i = 0
QX = Gf.Quatd(0.0, Gf.Vec3d(1, 0, 0))
cache = UsdGeom.XformCache()
while S["err"] is None and ((EXE is not None and not EXE.stopped()) or (CAFE is not None and not CAFE.stopped()) or
                            (EXE is None and CAFE is None and not S["done"] and S["ticks"] * DT < t_carry0 + args.max_sim and time.time() - wall0 < 3600)):
    sim.step(render=not args.headless or VIDEO is not None or REC is not None or PERC is not None or EXE is not None or CAFE is not None)
    frame_i += 1
    if EXE is not None:
        EXE.poll(S["ticks"] * DT)
        exe_watch(ENV[0])
        if frame_i % 2 == 0:
            exe_capture()
    if CAFE is not None:
        CAFE.tick(S["ticks"] * DT, DT)
        if frame_i % 2 == 0:
            exe_capture()
    if PERC is not None:
        _e, _t = PERC["env"], S["ticks"] * DT
        _want = None
        if _e.get("need_perc") is not None and _t >= _e["need_perc"] and (_e.get("perc") is None or _e["perc"]["t"] < _e["need_perc"]):
            _want = ("grasp", True)
        elif _e["phase"] == "view_stop" and _t - _e["t_ph"] >= 1.5 and not _e.get("viewed"):
            _want = ("view", True)
        elif args.perceive == "shadow" and _e["phase"] == "stop" and _t - _e["t_ph"] >= 1.0 and not _e.get("shadow_grasp"):
            _want = ("grasp", True)
        elif _e["phase"] in ("hold", "carry", "end", "p_settle", "p_stand") and _t - PERC["last_t"] >= args.perc_period:
            _want = ("monitor", True)
        if _want is not None:
            perceive_now(*_want)
    if VIDEO is not None and frame_i % 2 == 0:
        cen = np.mean([npy(e["art"].get_root_transforms())[0][:3] for e in ENV], axis=0)
        span = max(4.0, spread * len(ENV) * 0.6)
        eye = cen + np.array([-0.35 * span - 2.0, -0.55 * span - 2.0, 1.2 + 0.25 * span])
        if args.closeup:
            cen = pose(ENV[0]["tray_v"])[:3, 3] + np.array([0, 0, 0.2])
            eye = cen + np.array([0.9, -0.75, 0.45])
        if args.handcam:
            Tt = pose(ENV[0]["tray_v"])
            # target is offset +0.2 m in z because set_camera_view below aims at cen - 0.2 z
            cen = (Tt @ np.array([-0.06, -0.224, 0.03, 1.0]))[:3] + np.array([0, 0, 0.2])
            eye = (Tt @ np.array([0.40, -0.60, 0.22, 1.0]))[:3]
        from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
        set_camera_view(eye=eye.tolist(), target=(cen + np.array([0, 0, -0.2])).tolist(), camera_prim_path="/World/VideoCam")
        if not args.headless:
            set_camera_view(eye=eye.tolist(), target=(cen + np.array([0, 0, -0.2])).tolist())
        rg, _ = VIDEO["sensor"].get_data("rgb")
        if rg is not None:
            from PIL import Image  # noqa: E402
            os.makedirs(vid_dir, exist_ok=True)
            Image.fromarray(np.array(rg.numpy()[..., :3], dtype=np.uint8)).save(os.path.join(vid_dir, f"{VIDEO['frames']:05d}.jpg"), quality=88)
            VIDEO["frames"] += 1
    if writer is not None and frame_i % 2 == 0 and REC["phase"] not in ("dead",):
        d = REC["rig"].read()
        if d is not None:
            cache.Clear()
            m4 = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(REC["rig_color"]))
            rq = m4.ExtractRotationQuat() * QX
            Tc = np.eye(4); Tc[:3, :3] = quat_xyzw_to_matrix([*rq.GetImaginary(), rq.GetReal()]); Tc[:3, 3] = list(m4.ExtractTranslation())
            q = npy(REC["art"].get_dof_positions())[0][REC["body"]]
            last = REC["log"][-1] if REC["log"] else {}
            arms = {s: {"q": q[[M.BODY_INDEX[n] for n in M.ARM_JOINTS[s]]],
                        "gripper": float(np.mean(REC["ctrl"].hands.cmd[s]))} for s in ("left", "right")}
            _art = REC["art"]
            _rt = npy(_art.get_root_transforms())[0]; _rv = npy(_art.get_root_velocities())[0]
            _Rr = quat_xyzw_to_matrix(_rt[3:7])
            _qall = npy(_art.get_dof_positions())[0]; _qdall = npy(_art.get_dof_velocities())[0]
            try:
                _tau = npy(_art.get_dof_projected_joint_forces())[0][REC["body"]].tolist()
            except Exception:
                _tau = None
            writer.write_step(time.time(), arms, {"head_d435": d}, {"head_d435": Tc},
                              action={"q_target": REC["targets"][0][REC["body"]], "base_cmd": last.get("cmd"),
                                      "tau_ff": REC["ff"][0][REC["body"]].tolist(),
                                      "hand_cmd": {s_: np.asarray(REC["ctrl"].hands.cmd[s_]).tolist() for s_ in ("left", "right")}},
                              t_sensor={"sim_s": S["ticks"] * DT}, phase=REC["phase"], body_q=q,
                              body_qd=_qdall[REC["body"]].tolist(), hand_q=_qall[REC["hand"]].tolist(),
                              joint_tau_measured=_tau,
                              imu_sim={"quat_xyzw": _rt[3:7].tolist(), "ang_vel_b": (_Rr.T @ _rv[3:6]).tolist(),
                                       "lin_vel_w": _rv[:3].tolist(), "source": "sim pelvis root state (IMU stand-in, privileged)"},
                              pelvis=last.get("pelvis"), tray=last.get("tray"),
                              cups=[c["p"] for c in last.get("cups", [])], privileged_fields=["pelvis", "tray", "cups", "imu_sim"])
sub = None
sim.pause()
if EXE is not None or CAFE is not None:
    if S["err"] is not None and EXE is not None:
        EXE.fail_state("executor crashed: " + S["err"][-400:])
    _vi = {}
    for n_, c_ in EXECAMS.items():
        ts_ = c_["ts"]
        if len(ts_) > 5 and ts_[-1] > ts_[0]:
            fps_ = (len(ts_) - 1) / (ts_[-1] - ts_[0])
            outp = _exe_dir / "video" / f"{n_}_1x.mp4"
            if _ffmpeg():
                os.system(f'"{_ffmpeg()}" -loglevel error -y -framerate {fps_:.4f} -i "{c_["dir"]}/%05d.jpg" -c:v libx264 -pix_fmt yuv420p -crf 23 "{outp}"')
            _vi[n_] = {"file": str(outp), "frames": len(ts_), "fps": round(fps_, 3), "sim_t0": ts_[0], "sim_t1": ts_[-1], "speed": "1x simulation time"}
        json.dump(ts_, open(_exe_dir / "video" / f"{n_}_timestamps.json", "w"))
    json.dump(_vi, open(_exe_dir / "video" / "index.json", "w"), indent=1)
    EXE.close() if EXE is not None else CAFE.close()

# ---------------- metrics ----------------
def metrics(e):
    lg = [r for r in e["log"] if r["phase"] in ("carry", "end")]
    res = {"variant": e["variant"], "seed": e["seed"], "fell_at_s": e["fell_at"], "arrived_s": e["arrived"],
           "phase_reached": e["phase"], "grasp_source": e.get("grasp_source"), "offset": e.get("offset"),
           "pre_lift_disp": e.get("pre_lift_disp"), "abort": e.get("fail"),
           "payload_model": {"split": e["payload"][0], "com_source": e["payload"][1]},
           "lift_trim": e.get("lift_trim"),
           "contact_view": {"ok": e.get("cv") is not None, "hand_bodies": e.get("cv_n"), "error": e.get("contact_err")},
           "trace_key": f"{e['variant']}_s{e['seed']}_k{e['k']}"}
    if args.scenario == "place":
        res["place"] = place_metrics(e)
    if not lg:
        res["success"] = False; res["failure"] = f"never reached carry (phase {e['phase']})"
        return res
    tilt = [math.degrees(math.acos(max(-1, min(1, r["tray_up"][2])))) for r in lg]
    tv = np.array([r["tray_v"] for r in lg])
    # 0.1 s moving-average horizontal acceleration (liquid responds to the low-frequency part)
    acc = np.diff(tv, axis=0) / DT
    k = 5
    acc_f = np.array([acc[max(0, i - k + 1):i + 1].mean(0) for i in range(len(acc))]) if len(acc) else np.zeros((1, 3))
    ah = np.linalg.norm(acc_f[:, :2], axis=1)
    cups_n = len(lg[-1]["cups"])
    final = lg[-1]
    upright, on_tray, slide_max, spill = [], [], [], []
    for i in range(cups_n):
        up = np.array(final["cups"][i]["up"])
        upright.append(bool(up[2] > math.cos(math.radians(25))))
        rel = np.array(final["cups"][i]["rel"])
        on_tray.append(bool(abs(rel[0]) < TRAY.depth_x / 2 and abs(rel[1]) < TRAY.length_y / 2 and -0.01 < rel[2] < 0.15))
        slide_max.append(max(r["cups"][i]["slide"] for r in lg))
        spec = e["cups"][i]["spec"]
        cv = np.array([r["cups"][i]["v"] for r in lg])
        ca = np.diff(cv, axis=0) / DT
        ca_f = np.array([ca[max(0, j - k + 1):j + 1].mean(0) for j in range(len(ca))]) if len(ca) else np.zeros((1, 3))
        ratios = []
        for j in range(len(ca_f)):
            upj = np.array(lg[j + 1]["cups"][i]["up"])
            Rc = np.eye(3); Rc[:, 2] = upj
            ratios.append(TR.surface_tilt(Rc, ca_f[j]) / spec.spill_angle)
        spill.append(float(np.max(ratios)) if ratios else 0.0)
    pz = [r["pelvis"][2] for r in lg]
    slip = [r.get("slip", 0.0) for r in lg]
    dist = float(np.linalg.norm(np.array(final["pelvis"][:2]) - np.array(lg[0]["pelvis"][:2])))
    res.update({
        "carry_s": round(lg[-1]["t"] - lg[0]["t"], 2), "distance_m": round(dist, 2),
        "tray_tilt_max_deg": round(max(tilt), 2), "tray_tilt_p95_deg": round(float(np.percentile(tilt, 95)), 2),
        "tray_tilt_median_deg": round(float(np.median(tilt)), 2),
        "tray_acc_h_max": round(float(ah.max()), 3), "tray_acc_h_p95": round(float(np.percentile(ah, 95)), 3),
        "cup_slide_max_mm": round(1000 * max(slide_max), 1), "hand_slip_max_mm": round(1000 * max(slip), 1),
        "spill_ratio_max": round(max(spill), 3), "cups_upright": int(sum(upright)), "cups_on_tray": int(sum(on_tray)),
        "pelvis_z_min": round(min(pz), 3), "pelvis_z_mean": round(float(np.mean(pz)), 3),
        "tray_z_end": round(final["tray"][2], 3)})
    held = res["hand_slip_max_mm"] < 30 and final["tray"][2] > 0.5
    goal_ok = args.scenario in ("stand", "startstop") or e["arrived"] is not None
    res["tray_held"] = bool(held)
    res["success"] = bool(e["fell_at"] is None and held and all(upright) and all(on_tray) and res["spill_ratio_max"] < 1.0 and goal_ok)
    fails = []
    if e["fell_at"] is not None: fails.append("fall")
    if not held: fails.append("tray_lost")
    if not all(upright): fails.append("cup_tipped")
    if not all(on_tray): fails.append("cup_off_tray")
    if res["spill_ratio_max"] >= 1.0: fails.append("spill_risk")
    if not goal_ok: fails.append("goal_not_reached")
    if args.scenario == "place":
        if not res["place"].get("success"):
            fails.append("place_failed")
        res["success"] = bool(res["success"] and res["place"].get("success"))
    res["failure"] = ",".join(fails) or None
    return res


def place_metrics(e):
    """Final state after release + retreat, against the destination fixture (privileged evaluation)."""
    fin_ph = e.get("phase_final") or e["phase"]
    rel_info = {"release_log": e.get("release_log"), "retreat_blocked": e.get("retreat_blocked"), "squat_log": e.get("squat_log"), "unload_log": e.get("unload_log"), "tilt_log": e.get("tilt_log"),
                "tilt_finger_dir": e.get("tilt_finger_dir"), "tilt_capped_ticks": e.get("tilt_capped", 0),
                "retreat_log": e.get("retreat_log"), "retreat_done": e.get("retreat_done"),
                "tilt_clear": None if "tilt_clear" not in e else {k_: v_ for k_, v_ in e["tilt_clear"].items() if k_ in ("t", "d_mm")},
                "settle_ready": e.get("settle_ready"), "place_blocked": e.get("place_blocked"), "settle_log": e.get("settle_log"),
                "scene_invalid": e.get("scene_invalid"), "place_bias_x_mm": round(1000 * args.place_bias_x, 1), "place_arm_shift_max_mm": round(1000 * args.place_arm_shift_max, 1),
                "grasp_check": e.get("grasp_check"), "grasp_refused": bool(e.get("refused_done") or e.get("phase") == "grasp_refused"),
                "in_path_err_mm": (e.get("wp") or {}).get("in_path_err_mm"), "plan_branch_fallback": e.get("plan_branch_fallback"),
                "grasp_branch": None if not e.get("wp") else {s_: round(float(e["wp"]["grasp"][s_][2]), 3) for s_ in ("left", "right")},
                "retreat_stopped": e.get("retreat_stopped"), "lift_trim": e.get("lift_trim"), "final_phase": fin_ph, "carry_height_servo": {"ref": e.get("h_ref_carry"), "int_mm_end": round(1000 * e.get("h_int", 0.0), 1)} if args.carry_height_servo else None}
    if e["phase"] not in ("placed_done", "p_stand", "p_retreat"):
        return {"done": False, "phase": e["phase"], **rel_info}
    T_tray = pose(e["tray_v"]); Td = e["dest"]["T_world_tray"]
    rel = np.linalg.inv(Td) @ T_tray
    lt = npy(e["art"].get_link_transforms())[0]
    wr = {s_: (np.linalg.inv(T_tray) @ link_T(lt, e["L"][f"{s_}_wrist_yaw_link"]))[:3, 3] for s_ in ("left", "right")}
    cups = []
    for v, c in zip(e["cup_v"], e["cups"]):
        Tc = pose(v); rc = np.linalg.inv(T_tray) @ Tc
        cups.append({"upright": bool(Tc[2, 2] > math.cos(math.radians(25))),
                     "on_tray": bool(abs(rc[0, 3]) < TRAY.depth_x / 2 and abs(rc[1, 3]) < TRAY.length_y / 2 and -0.01 < rc[2, 3] < 0.15)})
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, T_tray[2, 2]))))
    v = float(np.linalg.norm(lin_vel(e["tray_v"])))
    out = {"done": fin_ph == "placed_done", **rel_info, "arrive_err": e.get("place_arrive_err"),
           "place_shift_mm": e.get("place_shift_mm"), "place_remaining_mm": e.get("place_remaining_mm"), "drop_mm": None if e.get("drop_m") is None else round(1000 * e["drop_m"], 1),
           "held_fk_vs_priv_mm": e.get("held_fk_vs_priv_mm"),
           "tray_vs_dest_mm": [round(1000 * float(x), 1) for x in rel[:3, 3]],
           "tray_vs_dest_yaw_deg": round(math.degrees(math.atan2(rel[1, 0], rel[0, 0])), 2),
           "tray_bottom_above_stand_mm": round(1000 * float(T_tray[2, 3] - e["dest"]["stand_top"]), 1),
           "tray_tilt_deg": round(tilt, 2), "tray_speed_mps": round(v, 4),
           "wrist_in_tray_m": {s_: np.round(p_, 3).tolist() for s_, p_ in wr.items()},
           "cups_upright": sum(c["upright"] for c in cups), "cups_on_tray": sum(c["on_tray"] for c in cups),
           "robot_fell": e["fell_at"] is not None}
    out["success"] = bool(out["done"] and not out["robot_fell"] and abs(out["tray_bottom_above_stand_mm"]) < 6 and tilt < 3.0
                          and v < 0.02 and out["cups_upright"] == len(cups) and out["cups_on_tray"] == len(cups)
                          and max(abs(out["tray_vs_dest_mm"][0]), abs(out["tray_vs_dest_mm"][1])) < 40.0
                          and all(p_[2] < -0.015 or abs(p_[1]) > TRAY.length_y / 2 + 0.02 for p_ in wr.values()))
    out["criteria"] = ("done, no fall, tray bottom within 6 mm of the stand top, tilt < 3 deg, speed < 2 cm/s, all cups upright and "
                       "on the tray, tray within 40 mm of the destination centre in x/y, both wrists below the floor or outboard")
    return out


results = [metrics(e) for e in ENV]
summary = {"scenario": args.scenario, "speed": args.speed, "lower": args.lower, "preload_m": args.preload,
           "payload_kg": round(PAYLOAD, 3), "cups": [{"name": c.name, "mass": round(c.mass, 3), "spill_angle_deg": round(math.degrees(c.spill_angle), 1)} for c, _ in CUPS],
           "mat": args.mat, "push_n": args.push_n if args.scenario == "push" else None, "push_method": "force" if HAS_FORCE else "velocity_impulse",
           "tray": args.tray, "tray_spec": TRAY.__dict__ if hasattr(TRAY, "__dict__") else str(TRAY), "thumb_swing": swing_cmd.tolist(), "thumb_lock": grasp_cmd.tolist(), "target_source": {"approach": "privileged_sim_state", "grasp": ENV[0].get("grasp_source", "privileged"), "carry": "privileged_sim_state", "torso_orientation": "sim_link_state (IMU stand-in)",
                             "view_to_grasp_odometry": "sim torso pose (privileged stand-in for leg/IMU odometry)" if args.view_x > 0 else None,
                             "place_destination": "authored evaluation fixture (privileged)" if args.scenario == "place" else None,
                             "place_lowering": "hand FK of the held tray + privileged destination height" if args.scenario == "place" else None,
                             "eval_gate": "perceived-vs-privileged (evaluation only, not deployable)" if EVAL_GATE else None},
           "view_x": args.view_x, "cups_visual": args.cups_visual,
           "cup_asset_content_sha256": CUP_ASSET_DIGESTS if args.cups_visual == "mesh" else None,
           "payload": {"split": args.payload_split, "com_source": args.payload_com, "com_m": [round(v, 4) for v in PAYLOAD_COM],
                       "note": "layout CoM uses the authored cup layout/specs (privileged)" if args.payload_com == "layout" else "legacy centre"}, "place_d": args.place_d if args.scenario == "place" else None,
           "eval_gate": EVAL_GATE, "grasp_offsets": OFFSETS if args.grasp_offsets else None, "perceive": args.perceive, "error": S["err"], "sim_s": round(S["ticks"] * DT, 2), "wall_s": round(time.time() - wall0, 1), "headless": args.headless,
           "results": results}
for v in variants:
    rs = [r for r in results if r["variant"] == v]
    summary[f"success_{v}"] = f"{sum(r['success'] for r in rs)}/{len(rs)}"
if args.payload_ab:
    for pm in sorted({tuple(e["payload"]) for e in ENV}):
        rs = [r for r in results if (r["payload_model"]["split"], r["payload_model"]["com_source"]) == pm]
        summary[f"success_{pm[0]}_{pm[1]}"] = f"{sum(r['success'] for r in rs)}/{len(rs)}"
if PERC is not None:
    json.dump(PERC["log"], open(os.path.join(out_dir, "perception.json"), "w"), indent=1)
    _ok = [r for r in PERC["log"] if r.get("ok")]
    _st = lambda k: (None if not _ok else {"median": float(np.median([abs(r[k]) for r in _ok])), "max": float(np.max([abs(r[k]) for r in _ok]))})
    summary["perception"] = {"mode": args.perceive, "calls": len(PERC["log"]), "ok": len(_ok),
                             "control_target_vs_privileged_error": PERC["env"].get("grasp_err"),
                             "perceived_grasp_samples": [r for r in PERC["log"] if r.get("tag") == "grasp"],
                             "pos_err_mm": _st("pos_err_mm"), "yaw_err_deg": _st("yaw_err_deg"), "normal_err_deg": _st("normal_err_deg"),
                             "latency_s_median": None if not PERC["log"] else float(np.median([r["latency_s"] for r in PERC["log"]])),
                             "note": "error vs privileged sim tray pose; torso orientation from sim link state; sim D435i observation model, not a real sensor"}
json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
json.dump({f"{e['variant']}_s{e['seed']}_k{e['k']}": e["log"] for e in ENV}, open(os.path.join(out_dir, "trace.json"), "w"))
if writer is not None:
    man = writer.close("completed", success=next(r["success"] for r in results if r["variant"] == REC["variant"] and r["seed"] == REC["seed"]))
    summary["episode"] = {"dir": str(writer.dir), "frames": man["frames"]}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
if VIDEO is not None and VIDEO["frames"] > 5:
    if _ffmpeg():
        os.system(f'"{_ffmpeg()}" -loglevel error -y -framerate 10 -i "{vid_dir}/%05d.jpg" -c:v libx264 -pix_fmt yuv420p -crf 23 "{out_dir}/video.mp4"')
print("G1_TRAY_JSON " + json.dumps(summary), flush=True)
app.close()
