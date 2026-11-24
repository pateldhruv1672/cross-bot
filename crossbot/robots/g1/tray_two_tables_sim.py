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
p.add_argument("--headless", action="store_true")
p.add_argument("--out", default=None)
p.add_argument("--usd", default=os.path.expanduser("~/Dhruv/assets/g1_revo2/g1_revo2_pelvis_root/g1_revo2_pelvis_root.usda"))
p.add_argument("--preload", type=float, default=0.010)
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
import two_tables as TT  # noqa: E402  (same directory; numpy / pxr are imported lazily inside)
TT.add_args(p)
args = p.parse_args()
if args.seeds != 1 or args.variants != "after" or args.payload_ab or args.grasp_offsets or args.perceive != "off":
    p.error("two-table transfer: exactly one recorded 'after' robot per process")
args.scenario = "place"; args.episode = True

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless, "width": 1600, "height": 900})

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

TRAY = TR.FLAT_TRAY if args.tray == "flat" else TR.TraySpec()
SCN = TT.sample_scene(args)                                    # seeded scene parameters, JSON-serialisable
SLIDE = float(SCN.get("slide_m") or 0.0)                       # > 0: tray starts fully on the serving table, the robot slides it out
CUPS, PAYLOAD_INFO = TT.random_payload(TR, args.seed0, SCN)    # 1-4 cups, random type / fill / slot, capped mass and CoM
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


M_GROUND = material("/World/Materials/ground", 1.0, 0.9)
M_WOOD = material("/World/Materials/wood", 0.45, 0.40)
M_MAT = material("/World/Materials/rubber_mat", 0.90, 0.85)
M_CERAMIC = material("/World/Materials/ceramic", 0.45, 0.40)
M_HAND = material("/World/Materials/hand_rubber", 0.9, 0.8, "max")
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
# two-table transfer: pick-height adaptation by the GR00T pelvis height command, loaded stand-up, sideways transfer
H_DEFAULT = 0.74                    # GR00T default pelvis height command
PICK_EXTRA = 0.007                  # grasp with the tray this much higher (in the torso frame) than on the proven stand: margin to the low arm singularity
STOP_LEAD_LOW = 0.02                # lowered walk: stop this much closer; the robot settles back ~18 mm when it stops (pilot p01)
PICK_SQUAT_MAX, PICK_SQUAT_RATE, RISE_RATE = 0.085, 0.05, 0.03
APPROACH_V_LOW = 0.15               # walking speed cap while the pelvis is lowered
TRANSFER_TIMEOUT = 45.0
PICK_LOW_PHASES = ("approach", "view_stop", "stop", "plan", "pre", "in", "close", "lift", "remove", "hold", "grasp_refused")
TT_VIEW = None
# unload: declare separation only after the contact stayed clear for 0.5 s (was 0.2) and go 6 mm lower (was 3) before the
# squat. Stricter separation, same 0.5 N threshold and 15 mm travel bound; the squat's strict re-contact abort is unchanged.
UNLOAD_LIMITS_TT = dict(TR.UNLOAD_LIMITS, hold_s=0.5, margin_m=0.006)
TRIM_MAX = 0.05                     # max extra raise after the lift so the carried tray clears the HIGHER table
PLACE_CLEAR, PRESQUAT_MAX, PRESQUAT_RATE = 0.038, 0.020, 0.02      # tray clearance above the dining table before lowering; pelvis lowering bound / rate
PLACE_LOW_PHASES = ("p_presquat", "p_settle", "p_lower", "p_release", "p_unload", "p_squat", "p_out", "p_retreat", "retreat_blocked", "retreat_stopped")
X_LO, X_HI, X_CENTRE, X_COAST, X_STOP = -0.025, 0.025, 0.0, 0.025, 0.017   # fore-aft: accepted error window (dest - tray), aim point, coast after a stop, stop distance of the final approach
Y_SETTLE_POS, Y_SETTLE_NEG, XFER_PAUSE = 0.018, 0.009, 1.2      # sideways re-step: stop this far past the target (rock-back); pause after the sideways transfer (s)
RESTEP_TOL, RESTEP_TOL_Y, RESTEP_MAX = 0.015, 0.015, 4
LOW_TABLE_EXTRA_DROP = 0.0            # extra arm lowering after separation when the release squat is shortened (lower dining table)
LAT_STOP_LEAD = 0.040                # sideways stop: aim this far past the table; the robot rocks back ~35 mm when it stops (pilots p06, p07)   # measured tray-vs-destination error after the stop that triggers another small step; max re-steps
# release squat: pelvis drift abort 10 -> 15 mm for THIS fixture (the table corner leaves 37 mm beside each hand and > 100 mm
# fore-aft; the stand analysis behind 10 mm does not apply). Strict hand-tray contact abort, pitch, tray-motion limits and the
# measured-state release_clear / hands_clear checks are unchanged.
SQUAT_LIMITS_TT = dict(TR.SQUAT_LIMITS, drift_m=0.015)


def box(path, size, pos, color, rigid=False):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*pos)); c.AddScaleOp().Set(Gf.Vec3f(*size))
    c.CreateDisplayColorAttr([color])
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c.GetPrim()


def _tray_spawn_T(p, Rz):
    T = np.eye(4); T[:3, :3] = Rz; T[:3, 3] = p
    return T


def yaw_quat(y):
    return Gf.Quatd(math.cos(y / 2), 0, 0, math.sin(y / 2))


ENV = []
for k, (variant, seed) in enumerate(envs):
    rng = np.random.default_rng(1000 + seed)
    root = f"/World/envs/env_{k}"
    origin = np.array([0.0, k * spread, 0.0])
    yaw0 = float(rng.uniform(-math.radians(3), math.radians(3)))
    UsdGeom.Xform.Define(stage, root)
    rob = stage.DefinePrim(f"{root}/G1", "Xform")
    rob.GetReferences().AddReference(args.usd)
    xf = UsdGeom.Xformable(rob)
    xf.AddTranslateOp().Set(Gf.Vec3d(origin[0], origin[1], Z0)); xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(yaw_quat(yaw0))
    # tray world pose at the nominal standing posture
    Rz = np.array([[math.cos(yaw0), -math.sin(yaw0), 0], [math.sin(yaw0), math.cos(yaw0), 0], [0, 0, 1]])      # table frame = robot start heading
    torso_w = origin + np.array([0, 0, PELVIS_STAND]) + Rz @ T_pt0[:3, 3]
    # nominal tray centre on the serving table; its rest height differs from the nominal standing grasp height by pick_dz
    nominal_w = torso_w + Rz @ np.array([TRAY_SPAWN_X, 0.0, TRAY_TORSO_Z - LIFT + SCN["pick_dz_m"]])
    tray_yaw = yaw0 + math.radians(SCN["tray_yaw_deg"])                      # tray yaw is independent of the robot and table
    Rt = np.array([[math.cos(tray_yaw), -math.sin(tray_yaw), 0], [math.sin(tray_yaw), math.cos(tray_yaw), 0], [0, 0, 1]])
    pick_w = nominal_w + Rz @ np.array([SCN["tray_xy_jitter_m"][0], SCN["tray_xy_jitter_m"][1], 0.0])   # tray pose across the corner (grasp pose)
    tray_w = pick_w + Rz @ np.array([SLIDE, 0.0, 0.0])                # spawn: slid back onto the table, fully supported
    tray = UsdGeom.Xform.Define(stage, f"{root}/Tray")
    tray.AddTranslateOp().Set(Gf.Vec3d(*tray_w)); tray.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(yaw_quat(tray_yaw))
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
        cw = tray_w + Rt @ np.array([cx + jx, cy + jy, b + spec.height / 2 + 0.001])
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
        TT.coffee_surface(stage, f"{root}/Cup_{i}", spec)
        cups.append({"path": f"{root}/Cup_{i}", "spec": spec, "spawn_in_tray": [float(cx + jx), float(cy + jy), float(b + spec.height / 2 + 0.001)]})
    stand_top = float(tray_w[2])                 # serving table top = tray-underside rest height (world)
    _side = SCN["side"]
    tabA = TT.build_table(stage, f"{root}/ServingTable", nominal_w[:2], Rz, yaw0, stand_top, SCN, (0.36, 0.25, 0.16), SCN["table"]["serving_edges_m"], _side)
    dest_nom = nominal_w + Rz @ np.array([0.0, _side * SCN["lat_dist_m"], 0.0])
    h_place = float(torso_w[2] + TRAY_TORSO_Z - LIFT + SCN["place_dz_m"])     # dining table top (world)
    tabB = TT.build_table(stage, f"{root}/DiningTable", dest_nom[:2], Rz, yaw0, h_place, SCN, (0.74, 0.62, 0.46), SCN["table"]["dining_edges_m"], -_side)
    for _t in (tabA, tabB):
        bind(_t["top"], M_WOOD)
    stand = tabA["top"]
    T_dest = np.eye(4); T_dest[:3, :3] = Rz
    T_dest[:3, 3] = dest_nom + Rz @ np.array([SCN["dest_x_jitter_m"], 0.0, 0.0]); T_dest[2, 3] = h_place
    dest = {"T_world_tray": T_dest, "stand_top": h_place, "table_top_z": h_place}
    if SLIDE > 0:
        T_cen = np.eye(4); T_cen[:3, :3] = Rz; T_cen[:3, 3] = dest_nom + Rz @ np.array([SCN["centre_x_m"], 0.0, 0.0]); T_cen[2, 3] = h_place
        dest["T_world_centre"] = T_cen
    T_pick = np.eye(4); T_pick[:3, :3] = Rz; T_pick[:3, 3] = pick_w
    SCN["world"] = {"serving_table_top_z_m": round(stand_top, 4), "dining_table_top_z_m": round(h_place, 4),
                    "table_height_difference_m": round(h_place - stand_top, 4), "robot_yaw0_deg": round(math.degrees(yaw0), 3)}
    _mid = 0.5 * (nominal_w + dest_nom)
    TT_VIEW = (np.array([_mid[0] + 0.02, _mid[1], 0.84]), np.array([_mid[0], _mid[1], 0.0]) + Rz @ np.array([1.62, -1.72 * _side, 1.62]))
    if SLIDE > 0:
        TT_VIEW = (np.array([_mid[0], _mid[1], 0.0]) + Rz @ np.array([0.10, 0.0, 0.80]), np.array([_mid[0], _mid[1], 0.0]) + Rz @ np.array([1.95, -2.05 * _side, 1.80]))
    ENV.append({"k": k, "variant": variant, "seed": seed, "root": root, "origin": origin, "yaw0": yaw0, "rng": rng,
                "cups": cups, "stand": stand, "tray_path": f"{root}/Tray", "offset": OFFSETS[k], "dest": dest,
                "payload": PAYLOAD_MODELS[k], "pick_top": float(stand_top),
                "tray_spawn_T": _tray_spawn_T(tray_w, Rt), "pick_T": T_pick, "tabA": tabA, "tabB": tabB})


def _tt_release_boxes(tray_vs_dest_xy=(0.0, 0.0), stand_top_in_tray_z=0.0, stand_height=0.784, slab=None, slab_x=None):
    """Obstacles for release_plan.release_clear in the TRAY frame: the corner of the dining table under the tray, as a
    conservative staircase of boxes (each as wide as the corner is at the box's far side), plus the ground
    (privileged layout; yaw difference neglected as in the original stand model)."""
    dx, dy = tray_vs_dest_xy; tb = SCN["table"]; d_ = ENV[0]["dest"]; th = tb["top_thick_m"]
    tip = tb["corner_tip_x_m"] - SCN["dest_x_jitter_m"] - dx; st = 0.015
    out = [RP.Box(f"dining_table_corner_{i}", (tip + st * (i + 0.5), -dy, -th / 2), (st / 2, st * (i + 1), th / 2)) for i in range(10)]
    out.append(RP.Box("ground", (0.0, 0.0, -d_["stand_top"] - 0.05), (5.0, 5.0, 0.05)))
    return out


RP.stand_boxes = _tt_release_boxes

for _ in range(5):
    app.update()

HAND_LINKS = set(model.descendants("left_wrist_yaw_link")) | set(model.descendants("right_wrist_yaw_link"))
# world pins off, zero-range finger-tip joints locked, hand friction (see docs/ROBOT_G1.md)
for e in ENV:
    for prim in stage.Traverse():
        ps_ = str(prim.GetPath())
        if not ps_.startswith(e["root"] + "/G1"):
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
                         if str(q.GetPath()).startswith(e["root"] + "/G1") and q.HasAPI(UsdPhysics.ArticulationRootAPI))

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
    except Exception as ex:  # noqa: BLE001
        e["contact_err"] = f"contact report api: {ex}"
print("SETUP", [(e["root"], e.get("hand_mat"), e.get("hand_mat_fail")) for e in ENV], flush=True)
sim.initialize_physics()
sim.play()
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402

view = None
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

# ---------------------------------------------------------------------------------------------------------------------
# Slide-out pick (user 2026-11-13): the tray starts FULLY on the serving table. The robot stands at the table corner, hooks the
# tray's near wall from above with curled fingers (palm down), walks back to drag it toward the corner, pulls the last
# centimetres with its arms, then releases and runs the proven bottom-support pick on the tray that now lies across the corner.
SLIDE_PHASES = ("s_ready", "s_approach", "s_stop", "s_above", "s_align", "s_down", "s_pull", "s_wait", "s_lift", "s_fine", "s_up", "s_home")
S_HOOK_X = 0.56                 # tray centre in torso_link at the hook stance. Offline IK: both arms reach the hook pose up to 0.60; the torso moves
                                # back ~17 mm when the arms stretch forward (pilot sl01), so stop a little closer
HOOK_CURL = 0.5                 # finger closure of the hook: distal phalanx about perpendicular to the palm (URDF FK)
S_HOOK_Y, S_TIP_IN, S_TIP_UP, S_ABOVE = 0.168, 0.014, -0.002, 0.085  # fingertip target: |y|, behind the inner wall face, above the floor; pre-hook height
S_TIP_UP_FINE, S_RESEAT = 0.006, 0.045   # fingertip height for the final arm strokes (tray overhangs: never press on it); lift height when re-seating the hooks
S_SLIP_X = 0.008               # a wrist this far behind its hooked position (tray frame) means the fingertips have climbed onto the rim (dev seed 9102)
S_PULL_V, S_WALK_END = 0.08, 0.11   # walking-pull speed (m/s); walk until the tray is this far from its corner pose, the arms pull the rest
T_S_READY, T_S_ABOVE, T_S_DOWN, T_S_FINE, T_S_UP = 2.2, 2.0, 1.2, 1.4, 1.0
STROKE_GAIN = 1.0 / 0.72            # an arm stroke moves the tray ~72 % of the commanded distance (the torso shifts the other way; pilot sl02)
from crossbot.robots.revo2 import Revo2Hand as _R2H  # noqa: E402


def _tips_w(side, curl):
    """Fingertip-link origins (index..pinky) in the wrist_yaw_link frame for a finger closure (URDF FK)."""
    P = model.subtree_poses(f"{side}_wrist_yaw_link", _R2H(side, model).to_joint_targets([0, 0, curl, curl, curl, curl]), np.eye(4))
    out = []
    for f_ in ("index", "middle", "ring", "pinky"):
        ks = [k_ for k_ in P if k_.lower().startswith(f"{side}_{f_}") and "tip" in k_.lower()]
        out.append(P[ks[0]][:3, 3])
    return np.array(out)


def palm_down_T(side, point, ref_w):
    """wrist_yaw_link pose in a level frame (x forward, z up): hand level, palm DOWN, fingers pointing +x, index side inboard,
    with the hand point ref_w (wrist frame) at `point`."""
    sy = 1.0 if side == "left" else -1.0
    t0, t5 = _tips_w(side, 0.0), _tips_w(side, 0.5)
    cy = -1.0 if t5.mean(0)[1] < 0 else 1.0            # wrist-frame y sign of the palm (finger-curl) direction
    sz = 1.0 if (t0[0] - t0[3])[2] > 0 else -1.0       # wrist-frame z sign toward the index finger
    Rw = np.c_[np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -cy]), np.array([0.0, -sy * sz, 0.0])]
    assert abs(np.linalg.det(Rw) - 1.0) < 1e-6, "palm_down_T: not a rotation"
    T = np.eye(4); T[:3, :3] = Rw; T[:3, 3] = np.asarray(point, float) - Rw @ np.asarray(ref_w, float)
    return T


def _ik_best(ik_, T, seeds, iters=400):
    best = None
    for q0_ in seeds:
        q_, inf_ = ik_.solve(T, q0=np.asarray(q0_, float), iters=iters)
        sc_ = inf_["pos_err"] + 0.05 * inf_.get("rot_err", 0.0)
        if best is None or sc_ < best[0]:
            best = (sc_, q_, inf_)
    return best[1], best[2]


def _track_arms(e, ctrl, poses, t):
    """Closed-loop wrist tracking with a guarded IK: one damped step from the last accepted joints per tick.
    * a step that jumps (> 0.25 rad in a joint) is not followed (dev seed 9103: the right arm left for another IK branch during a
      re-seat); a multi-seed solution close to the current joints is used instead, else the arm holds for that tick;
    * a small step is always followed, also toward a target slightly out of reach (the arm then just stretches; refusing it locked the
      arm in dev seed 9101);
    * a wrist that stays > 30 mm from its target for 0.5 s is re-solved from the known-good seeds."""
    if t - e.get("_ee_t", -1.0) > 1.5 * DT:
        e["qee"] = {}; e["ik_far"] = {}                # tracking (re)starts from the commanded joints
    e["_ee_t"] = t
    qe = e["qee"]; joints = {}; e.setdefault("ik_err", {})
    for s_ in ("left", "right"):
        q0 = np.asarray(qe[s_] if s_ in qe else ctrl.upper_goal[ctrl.arm_slices[s_]], float)
        q1, inf = ctrl.ik[s_].solve(poses[s_], q0=q0, iters=40)
        far = e["ik_far"].get(s_, 0) + 1 if inf["pos_err"] > 0.03 else 0
        if float(np.abs(q1 - q0).max()) > 0.25 or far >= 25:
            cands = []
            for sd_ in (q0, HOOK_SEED[s_], Q_READY[s_]):
                q2, i2 = ctrl.ik[s_].solve(poses[s_], q0=np.asarray(sd_, float), iters=200)
                if i2["pos_err"] < 0.006:
                    cands.append((float(np.abs(q2 - q0).max()), q2, i2))
            if cands and (min(cands, key=lambda c_: c_[0])[0] < 0.5 or far >= 25):
                _, q1, inf = min(cands, key=lambda c_: c_[0]); e["ik_recover"] = e.get("ik_recover", 0) + 1; far = 0
            elif float(np.abs(q1 - q0).max()) > 0.25:
                q1 = q0; e["ik_hold"] = e.get("ik_hold", 0) + 1
        e["ik_far"][s_] = far; e["ik_err"][s_] = float(inf["pos_err"])
        qe[s_] = q1
        for n_, v_ in zip(M.ARM_JOINTS[s_], q1):
            joints[n_] = float(v_)
    return joints


HOOK_SEED = {"left": np.array([-0.783, 0.607, -0.123, 0.479, 0.978, -0.313, 0.06])}
HOOK_SEED["right"] = HOOK_SEED["left"] * np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
_HREF = {s_: _tips_w(s_, HOOK_CURL).mean(0) for s_ in ("left", "right")}


def hook_T(side, dz=0.0, dx=0.0, tip_up=None):
    """Hook pose of a wrist in the TRAY frame: curled fingertips just behind the inner face of the near wall, clear of the floor."""
    sy = 1.0 if side == "left" else -1.0
    return palm_down_T(side, (-TRAY.depth_x / 2 + TRAY.wall + S_TIP_IN + dx, sy * S_HOOK_Y, TRAY.bottom + (S_TIP_UP if tip_up is None else tip_up) + dz), _HREF[side])


WRIST_X_HOOKED = -TRAY.depth_x / 2 + TRAY.wall - float(_HREF["left"][0])     # wrist x in the tray frame when the fingertip touches the inner wall face


# Centre place (user 2026-11-13): after the proven set-down across the dining-table corner and the retreat, the robot pushes the tray
# to the CENTRE of the dining table with both fists (palm down, fingers closed) against the outer face of the tray's near wall.
PUSH_PHASES = ("c_ready", "c_approach", "c_stop", "c_above", "c_align", "c_down", "c_push", "c_wait", "c_fine", "c_up", "c_back")
FIST_CURL = 1.0
C_GAP, C_BOTTOM, C_ABOVE = 0.012, 0.020, 0.075   # fist front behind the wall's outer face; fist underside above the table top; pre-push height (m)
C_STAND_X = 0.60                 # tray centre in torso_link when the push starts (robot centred on the tray first)
C_PUSH_V, C_WALK_END, C_TIP_MIN = 0.22, 0.020, 0.165
C_REACH_X = 0.318               # furthest forward the pushing wrists are commanded in torso_link (arm almost straight)  # walking-push speed; walk until this far short of the centre; closest table corner to the torso


def _fist_ref(side):
    """Front-bottom point of the closed fist in the wrist_yaw_link frame (URDF FK + hand collision points)."""
    P = model.subtree_poses(f"{side}_wrist_yaw_link", _R2H(side, model).to_joint_targets([0, 0, FIST_CURL, FIST_CURL, FIST_CURL, FIST_CURL]), np.eye(4))
    pts_ = RP.hand_points(); A = []
    for l_, T_ in P.items():
        if l_ in pts_ and any(f_ in l_ for f_ in ("index", "middle", "ring", "pinky")):
            A.append(pts_[l_] @ T_[:3, :3].T + T_[:3, 3])
    A = np.vstack(A)
    cy = -1.0 if _tips_w(side, 0.5).mean(0)[1] < 0 else 1.0
    return np.array([float(A[:, 0].max()), float(A[:, 1].min() if cy < 0 else A[:, 1].max()), 0.0])


_FREF = {s_: _fist_ref(s_) for s_ in ("left", "right")} if SLIDE > 0 else {}


def push_T(side, dz=0.0, dx=0.0):
    """Push pose of a wrist in the TRAY frame: closed fist just behind the outer face of the near wall, clear of the table top."""
    sy = 1.0 if side == "left" else -1.0
    return palm_down_T(side, (-TRAY.depth_x / 2 - C_GAP + dx, sy * S_HOOK_Y, C_BOTTOM + dz), _FREF[side])


Q_READY = {}
if SLIDE > 0:
    print("FIST_REF", {s_: np.round(v_, 3).tolist() for s_, v_ in _FREF.items()}, flush=True)
    for _s, _sy in (("left", 1.0), ("right", -1.0)):
        _q, _inf = _ik_best(ArmIK(_s), palm_down_T(_s, (0.20, 0.19 * _sy, 0.22), np.zeros(3)), [HOOK_SEED[_s], Q_INIT[_s]])
        Q_READY[_s] = _q
        print("QREADY", _s, round(_inf["pos_err"] * 1000, 2), round(math.degrees(_inf.get("rot_err", 0.0)), 2), np.round(_q, 2).tolist(), flush=True)
THUMB = TR.TrayCarry.thumb_lock(TRAY, "left") if args.tray == "flat" else None
if args.tray == "flat" and THUMB is None:
    raise SystemExit("no FK thumb lock for this tray")
swing_cmd = np.array(THUMB["swing"]) if THUMB else np.array(TR.TrayCarry.THUMB_SWING)
grasp_cmd = (np.array([float(x) for x in args.grasp.split(",")]) if args.grasp
             else np.array(THUMB["lock"]) if THUMB else np.array(TR.TrayCarry.GRASP_CLOSURE))
print("THUMB", args.tray, "swing", swing_cmd.tolist(), "lock", grasp_cmd.tolist(),
      "fk_margin_mm", None if THUMB is None else round(THUMB["margin_m"] * 1000, 1), flush=True)
for e in ENV:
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
            if ps_.startswith(e["root"] + "/G1") and q_.GetName() in HAND_LINKS and q_.HasAPI(UsdPhysics.RigidBodyAPI):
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
    for _s in ("left", "right"):
        q_body[[M.BODY_INDEX[n] for n in M.ARM_JOINTS[_s]]] = Q_INIT[_s]
    ctrl.set_upper({n: q_body[M.BODY_INDEX[n]] for n in M.ARM_JOINTS["left"] + M.ARM_JOINTS["right"]})
    q = npy(art.get_dof_positions()); q[0, e["body"]] = q_body
    art.set_dof_positions(f32(q), IDX0); art.set_dof_velocities(f32(np.zeros_like(q)), IDX0)
    e["targets"] = q.copy(); art.set_dof_position_targets(f32(q), IDX0)
    kp, kd = npy(art.get_dof_stiffnesses()), npy(art.get_dof_dampings())
    kp[0, e["hand"]] = args.hand_kp; kd[0, e["hand"]] = args.hand_kd
    e["kp"], e["kd"] = kp, kd
    arm_ = npy(art.get_dof_armatures()); arm_[0, e["hand"]] = args.hand_armature; art.set_dof_armatures(f32(arm_), IDX0)
    e["ff"] = np.zeros_like(q)
    e["log"] = []
    e["phase"] = "settle"
    e["fell_at"] = None
    e["arrived"] = None
    e["push"] = None

HAS_FORCE = hasattr(ENV[0]["art"], "apply_forces_and_torques_at_position")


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
            return (0.0, 0.0, float(np.clip(1.2 * err, -0.4, 0.4))), tc > 80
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
    g = TR.TrayCarry.nominal_grasp(TRAY)
    press = np.array([0.0, 0.0, args.preload]); pre = np.array([0.0, PRE_OUT, -PRE_DOWN])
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
    print("PLAN", e["k"], {k: [round(x * 1000, 1) for x in v] for k, v in errs.items()}, "in_path_err_mm", out["in_path_err_mm"],
          "pre_offset_mm", out.get("pre_offset_mm"), flush=True)
    return out


def control(e, t):
    art, ctrl = e["art"], e["ctrl"]
    q = npy(art.get_dof_positions())[0]; qd = npy(art.get_dof_velocities())[0]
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
    cmd = W.BaseCommand()
    up = W.UpperBodyCommand("hold")
    ph = e["phase"]
    if ph == "settle":
        # scene-settling validity (always on): tray and cups vs their AUTHORED spawn poses during the initial settle,
        # before any task motion. Invalid = this seed fails (no reset / retry / exclusion); the robot never approaches.
        ok_s, why_s = TR.spawn_validity(e["tray_spawn_T"], T_tray, [c_["spawn_in_tray"] for c_ in e["cups"]],
                                        [pose(v_) for v_ in e["cup_v"]])
        if not ok_s and not e.get("scene_invalid"):
            e["scene_invalid"] = {"t": round(t, 2), "reasons": why_s}
            print("SCENE_INVALID", e["k"], e["scene_invalid"], flush=True)
        if t >= T_SETTLE:
            if e.get("scene_invalid"):
                e["phase"], e["t_ph"] = "scene_invalid", t
            else:
                e["spawn_check"] = {"t": round(t, 2), "ok": True}
                # squat so the tray rests PICK_EXTRA higher (relative to the torso) than on the proven 0.784 m stand. Uses the
                # world-vertical tray height: the torso-frame z of a tray 0.6 m away moves 30 mm with 2.5 deg of torso pitch.
                _h_ref = PELVIS_STAND + float(T_pt0[2, 3]) + TRAY_TORSO_Z - LIFT
                _need = float(np.clip(_h_ref - float(T_tray[2, 3]) + PICK_EXTRA, 0.0, PICK_SQUAT_MAX))
                e["pick_height_plan"] = {"tray_rest_z_world_m": round(float(T_tray[2, 3]), 4), "proven_rest_z_m": round(_h_ref, 4), "squat_m": round(_need, 4),
                                         "source": "privileged sim tray height (head-camera tray height + IMU gravity in deployment)"}
                print("PICK_HEIGHT", e["k"], e["pick_height_plan"], flush=True)
                if _need >= 0.02:
                    e["squat_pick"] = _need; e["h_pick"] = H_DEFAULT - _need
                    e["phase"], e["t_ph"], e["v_app"] = "pre_squat", t, 0.0
                else:
                    e["phase"], e["t_ph"], e["v_app"] = ("s_ready" if SLIDE > 0 else "approach"), t, 0.0
                if SLIDE > 0:
                    e["start_on_table_mm"] = round(1000 * TT.on_table_margin(T_tray, e["tabA"], TRAY.depth_x, TRAY.length_y), 1)
                    e["s_hand0"] = np.array(ctrl.hands.cmd["left"], float).copy()
                    print("SLIDE_START", e["k"], {"slide_m": round(SLIDE, 4), "tray_corners_inside_table_mm": e["start_on_table_mm"]}, flush=True)
            ph = e["phase"]
    if ph == "pre_squat":
        # lower the pelvis (GR00T height command) until the tray underside is near the nominal grasp height in the torso
        # frame; the arms keep the pre-grasp pose (35 mm below the tray floor at that height). The robot then walks the
        # last 0.3 m at this height, so the hands pass under the tray ends exactly as on the original stand.
        _tp = t - e["t_ph"]
        cmd = W.BaseCommand(height=H_DEFAULT - min(e["squat_pick"], PICK_SQUAT_RATE * _tp))
        if _tp >= e["squat_pick"] / PICK_SQUAT_RATE + 1.5:
            e["pick_squat"] = {"commanded_m": round(e["squat_pick"], 4), "pelvis_z_m": round(float(tr[2]), 4),
                               "tray_z_in_torso_m": round(float(T_torso_tray_meas[2, 3]), 4)}
            print("PICK_SQUAT", e["k"], e["pick_squat"], flush=True)
            e["phase"], e["t_ph"], e["v_app"] = "approach", t, 0.0
            ph = "approach"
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
    if SLIDE > 0 and ph in SLIDE_PHASES:
        # ---- slide the tray out to the table corner (hook the near wall from above, walk back, finish with the arms) ----
        tp = t - e["t_ph"]
        Tp = e["pick_T"]; rel_p = np.linalg.inv(Tp) @ T_tray
        ex_p, ey_p = float(rel_p[0, 3]), float(rel_p[1, 3])        # tray vs its corner pose (table frame): +x = still deeper on the table
        epsi_p = float(math.atan2(rel_p[1, 0], rel_p[0, 0]))
        qs_s, hc, ee_t = None, None, None                          # joint targets | finger closure | wrist targets in torso_link (closed loop)
        # Level tray frame at the TABLE top (tray x / y / yaw as measured). The hands are placed against this, never against the tray's
        # own tilt or height: in pilot sl05 the hooks followed a slight tilt of the overhanging tray downward and tipped it off the corner.
        _yw = yaw_of(T_tray[:3, :3]); _Tv = np.eye(4)
        _Tv[:3, :3] = [[math.cos(_yw), -math.sin(_yw), 0.0], [math.sin(_yw), math.cos(_yw), 0.0], [0.0, 0.0, 1.0]]
        _Tv[:2, 3] = T_tray[:2, 3]; _Tv[2, 3] = e["pick_top"]
        T_lvl = np.linalg.inv(T_w_torso) @ _Tv
        _tu = e.get("s_tip_up", S_TIP_UP); _dza = e.get("s_dz", S_ABOVE)
        T_hk = {s_: T_lvl @ hook_T(s_, tip_up=_tu) for s_ in ("left", "right")}      # hook pose for the tray where it is NOW (pilot sl01: the torso
        # moves back ~17 mm when the arms stretch out, so an open-loop plan put the fingers on the rim instead of behind it)
        _tilt_s = math.degrees(math.acos(max(-1.0, min(1.0, float(T_tray[2, 2])))))
        if ph not in ("s_ready", "s_approach") and (_tilt_s > 6.0 or float(T_tray[2, 3]) < e["pick_top"] - 0.03):
            e["fail"] = f"slide: tray tipped ({_tilt_s:.1f} deg) or left the table"; e["phase"] = "dead"
            print("S_TRAY_LOST", e["k"], round(t, 2), round(_tilt_s, 1), round(float(T_tray[2, 3]), 3), flush=True)
            return True

        def _lerp(a_, b_, u_):
            return {s_: (1 - u_) * np.asarray(a_[s_], float) + u_ * np.asarray(b_[s_], float) for s_ in ("left", "right")}

        def _wrist_err(tg_):
            return {s_: tg_[s_][:3, 3] - ctrl.wrist_pose(s_, q[e["body"]])[:3, 3] for s_ in ("left", "right")}

        def _hold_now(tab_y=False):
            # x frozen in the torso frame (the hands lead, the hooked tray follows); height and level come from the table. While walking
            # the hands are held sideways in the TABLE frame: the arms take up the robot's sway and the fingers at the tray's end walls
            # keep the tray on its line (dev seed 9103: the tray drifted 50 mm sideways when the hands only followed it)
            out_ = {}
            for s_ in ("left", "right"):
                T_ = T_hk[s_].copy()
                if tab_y:
                    p_c = np.linalg.inv(Tp) @ T_w_torso @ np.array([e["s_hold"][s_][0], e["s_hold"][s_][1], float(T_[2, 3]), 1.0])
                    p_c[1] = e["s_ytab"][s_]
                    e["s_hold"][s_][1] = float((np.linalg.inv(T_w_torso) @ Tp @ p_c)[1])
                T_[0, 3], T_[1, 3] = e["s_hold"][s_][0], e["s_hold"][s_][1]; out_[s_] = T_
            return out_
        _yaw_tab = yaw_of(Tp[:3, :3]); _yaw_rob = yaw_of(R)
        _herr_tab = math.atan2(math.sin(_yaw_tab - _yaw_rob), math.cos(_yaw_tab - _yaw_rob))     # heading error to the table diagonal
        _yt = float(T_torso_tray_meas[1, 3])                                                     # tray sideways offset in front of the robot
        # hook watch (wrist FK from measured joints vs the tray pose): a wrist well behind its hooked position = fingertips on top of the rim
        _wx = {s_: float((np.linalg.inv(T_lvl) @ ctrl.wrist_pose(s_, q[e["body"]]))[0, 3]) for s_ in ("left", "right")}
        _slipped = [s_ for s_ in ("left", "right") if _wx[s_] < WRIST_X_HOOKED - S_SLIP_X]

        def _reseat(why, nxt, tip_up):
            e["s_rehooks"] = e.get("s_rehooks", 0) + 1
            e.setdefault("s_rehook_log", []).append([round(t, 2), why, nxt, {s_: round(1000 * _wx[s_], 1) for s_ in _wx}, round(_tilt_s, 2)])
            print("S_REHOOK", e["k"], e["s_rehook_log"][-1], flush=True)
            e["s_next"], e["s_tip_up"], e["s_dz"] = nxt, tip_up, S_RESEAT
            e["s_lift0"] = _hold_now() if "s_hold" in e else {s_: T_hk[s_].copy() for s_ in ("left", "right")}
            e["phase"], e["t_ph"], e["v_app"] = "s_lift", t, 0.0
        if ph == "s_ready":
            # far from the table: turn the hands palm-down and raise them in front of the chest
            qs_s = _lerp(Q_INIT, Q_READY, min(1.0, tp / T_S_READY))
            if tp >= T_S_READY + 0.3:
                e["phase"], e["t_ph"], e["v_app"] = "s_approach", t, 0.0
        elif ph == "s_approach":
            qs_s = Q_READY
            dx = float(T_torso_tray_meas[0, 3]) - S_HOOK_X
            v_des = (-0.06 if dx < -0.03 else 0.0) if dx <= 0.0 else float(np.clip(max(0.08, 1.5 * dx), 0.0, APPROACH_V))
            e["v_app"] += float(np.clip(v_des - e["v_app"], -APPROACH_A * DT, APPROACH_A * DT))
            yerr = _yt; yaw_err = float(math.atan2(T_torso_tray_meas[1, 0], T_torso_tray_meas[0, 0]))      # square to the tray, centred on it
            cmd = W.BaseCommand(e["v_app"], float(np.clip(np.sign(yerr) * max(abs(1.5 * yerr), 0.06 if abs(yerr) > 0.01 else 0.0), -0.12, 0.12)), float(np.clip(1.5 * yaw_err, -0.3, 0.3)))
            if (dx <= 0.01 and abs(yerr) <= 0.015) or tp > T_APPROACH_MAX:
                e["phase"], e["t_ph"] = "s_stop", t
        elif ph == "s_stop":
            qs_s = Q_READY
            if tp >= T_STOP:
                _ex = float(T_torso_tray_meas[0, 3]) - S_HOOK_X; _ey = float(T_torso_tray_meas[1, 3])
                if (abs(_ey) > 0.02 or _ex > 0.015) and e.get("s_recentre", 0) < 3:
                    e["s_recentre"] = e.get("s_recentre", 0) + 1
                    print("S_RECENTRE", e["k"], [round(t, 2), round(1000 * _ex, 1), round(1000 * _ey, 1)], flush=True)
                    e["phase"], e["t_ph"], e["v_app"] = "s_approach", t, 0.0
                else:
                    T_g = T_torso_tray_meas.copy(); wp_s = {"ready": Q_READY, "above": {}}; errs_s = {}
                    for s_ in ("left", "right"):
                        qa_, ia_ = _ik_best(ctrl.ik[s_], T_g @ hook_T(s_, dz=S_ABOVE), [Q_READY[s_], HOOK_SEED[s_]])
                        _, ih_ = _ik_best(ctrl.ik[s_], T_g @ hook_T(s_), [qa_])
                        wp_s["above"][s_] = qa_
                        errs_s[s_] = [round(1000 * ia_["pos_err"], 1), round(1000 * ih_["pos_err"], 1), round(math.degrees(ih_.get("rot_err", 0.0)), 1)]
                    _tipA = np.linalg.inv(T_w_torso) @ np.array([e["tabA"]["tip_w"][0], e["tabA"]["tip_w"][1], float(T_tray[2, 3]), 1.0])
                    e["s_wp"] = wp_s
                    e["s_plan"] = {"t": round(t, 2), "tray_in_torso_m": np.round(T_g[:3, 3], 3).tolist(), "table_corner_in_torso_m": np.round(_tipA[:3], 3).tolist(),
                                   "ik_err_above_hook_mm_rotdeg": errs_s, "tray_vs_corner_pose_mm": [round(1000 * ex_p, 1), round(1000 * ey_p, 1)],
                                   "tray_yaw_vs_table_deg": round(math.degrees(epsi_p), 2)}
                    print("S_PLAN", e["k"], e["s_plan"], flush=True)
                    if max(max(v_[:2]) for v_ in errs_s.values()) > 6.0:
                        e["fail"] = f"slide: hook pose out of reach {errs_s}"; e["phase"] = "dead"
                        return True
                    e["phase"], e["t_ph"] = "s_above", t
        elif ph == "s_above":
            # hands above the near wall (planned joint motion), fingers curl into hooks while still above the rim
            qs_s = _lerp(e["s_wp"]["ready"], e["s_wp"]["above"], min(1.0, tp / T_S_ABOVE))
            hc = HOOK_CURL * min(1.0, max(0.0, (tp - 0.5 * T_S_ABOVE) / (0.5 * T_S_ABOVE)))
            if tp >= T_S_ABOVE + 0.2:
                e["s_I"] = {"left": np.zeros(3), "right": np.zeros(3)}
                e["phase"], e["t_ph"] = "s_align", t
        elif ph == "s_align":
            # closed loop: hold the hooks exactly above their targets for the tray pose measured NOW (the torso has moved)
            hc = HOOK_CURL; ee_t = {s_: T_lvl @ hook_T(s_, dz=_dza, tip_up=_tu) for s_ in ("left", "right")}
            _we = _wrist_err(ee_t); _wm = max(float(np.linalg.norm(v_)) for v_ in _we.values())
            if (tp >= 1.0 and _wm <= 0.004) or tp >= 3.5:
                e["s_align"] = {"t": round(t, 2), "wrist_err_mm": {s_: np.round(1000 * v_, 1).tolist() for s_, v_ in _we.items()}, "tray_in_torso_m": np.round(T_torso_tray_meas[:3, 3], 3).tolist()}
                print("S_ALIGN", e["k"], e["s_align"], flush=True)
                e["phase"], e["t_ph"] = "s_down", t
        elif ph == "s_down":
            hc = HOOK_CURL; u_ = min(1.0, tp / T_S_DOWN)
            ee_t = {s_: T_lvl @ hook_T(s_, dz=_dza * (1.0 - u_), tip_up=_tu) for s_ in ("left", "right")}
            _we = _wrist_err(ee_t); _wm = max(float(np.linalg.norm(v_)) for v_ in _we.values())
            if (tp >= T_S_DOWN + 0.6 and _wm <= 0.004) or tp >= T_S_DOWN + 3.0:
                _Ti = np.linalg.inv(T_tray); _tips = {}
                for _n, _i in e["L"].items():
                    if "tip" in _n.lower() and any(f_ in _n for f_ in ("index", "pinky")):
                        _tips[_n.replace("_Link", "").replace("_link", "")] = np.round(1000 * (_Ti @ link_T(lt, _i))[:3, 3], 1).tolist()
                _d0 = np.linalg.inv(e["tray_spawn_T"]) @ T_tray
                e["s_hook"] = {"t": round(t, 2), "fingertips_in_tray_mm": _tips, "wrist_err_mm": {s_: np.round(1000 * v_, 1).tolist() for s_, v_ in _we.items()},
                               "tray_moved_mm": [round(1000 * float(_d0[0, 3]), 1), round(1000 * float(_d0[1, 3]), 1)],
                               "inner_wall_x_mm": round(1000 * (-TRAY.depth_x / 2 + TRAY.wall), 1), "rim_top_z_mm": round(1000 * TRAY.height, 1),
                               "tray_in_torso_m": np.round(T_torso_tray_meas[:3, 3], 3).tolist()}
                print("S_HOOK", e["k"], e["s_hook"], flush=True)
                e["s_hold"] = {s_: T_hk[s_][:2, 3].copy() for s_ in ("left", "right")}; e["s_yaw"] = yaw_of(R); e["s_ex0"] = ex_p
                e["s_slip_t"] = None
                e["s_ytab"] = {s_: float((np.linalg.inv(Tp) @ T_w_torso @ np.append(T_hk[s_][:3, 3], 1.0))[1]) for s_ in ("left", "right")}
                e["phase"], e["t_ph"], e["v_app"] = e.get("s_next", "s_pull"), t, 0.0
                if e["phase"] == "s_fine":
                    e.setdefault("s_fine_n", 0); e["s_fine_plan"] = None
        elif ph == "s_pull":
            # walk backward along the line from the tray to its corner pose; the hooked tray follows the hands
            hc = HOOK_CURL
            for s_, sy_h in (("left", 1.0), ("right", -1.0)):      # the hooks drift toward their places on the line (12 mm/s)
                e["s_ytab"][s_] += float(np.clip(sy_h * S_HOOK_Y - e["s_ytab"][s_], -0.012 * DT, 0.012 * DT))
            ee_t = _hold_now(tab_y=True)
            rem = ex_p - S_WALK_END
            e["v_app"] = min(S_PULL_V, e["v_app"] + 0.08 * DT)
            # straight back along the table diagonal, robot kept centred on the tray (pilots sl02/sl03: 5-31 mm sideways drift, yaw up to 7 deg)
            _vys = float(np.clip(np.sign(_yt) * max(1.5 * abs(_yt), 0.06), -0.10, 0.10)) if abs(_yt) > 0.03 else 0.0
            _herr_s = math.atan2(math.sin(e["s_yaw"] - _yaw_rob), math.cos(e["s_yaw"] - _yaw_rob))        # keep the heading of the hook stance
            cmd = W.BaseCommand(-e["v_app"], _vys, float(np.clip(1.5 * _herr_s, -0.3, 0.3)))
            if _slipped and tp > 0.6:
                e["s_slip_t"] = e.get("s_slip_t") or t
            else:
                e["s_slip_t"] = None
            if e.get("s_slip_t") and t - e["s_slip_t"] >= 0.3 and rem > 0.02:
                if e.get("s_rehooks", 0) >= 4:
                    e["fail"] = "slide: the hooks kept slipping off the tray wall"; e["phase"] = "dead"
                    return True
                _reseat("hook slipped while walking: " + ",".join(_slipped), "s_pull", S_TIP_UP)
            elif tp > 3.0 and e["s_ex0"] - ex_p < 0.015:
                e["fail"] = "slide: the tray did not follow the hooks"; e["phase"] = "dead"
                print("S_PULL_MISS", e["k"], round(t, 2), flush=True)
                return True
            if rem <= 0.0 or tp > 14.0:
                e["s_pull_log"] = {"t0": round(e["t_ph"], 2), "t1": round(t, 2), "tray_vs_corner_pose_mm": [round(1000 * ex_p, 1), round(1000 * ey_p, 1)],
                                   "yaw_deg": round(math.degrees(epsi_p), 2), "timeout": bool(rem > 0.0)}
                print("S_PULL", e["k"], e["s_pull_log"], flush=True)
                e["phase"], e["t_ph"] = "s_wait", t
        elif ph == "s_wait":
            hc = HOOK_CURL; ee_t = _hold_now()
            if tp >= 1.5:
                e["s_fine_n"] = 0; e["s_fine_plan"] = None
                _reseat("before the arm strokes", "s_fine", S_TIP_UP_FINE)
        elif ph == "s_lift":
            # raise the hooks out of the tray where they are (standing still); s_align / s_down then seat them again
            hc = HOOK_CURL; u_ = min(1.0, tp / 0.8); ee_t = {}
            for s_ in ("left", "right"):
                T_ = e["s_lift0"][s_].copy(); T_[2, 3] += u_ * S_RESEAT; ee_t[s_] = T_
            if tp >= 1.0:
                e["phase"], e["t_ph"] = "s_align", t
        elif ph == "s_fine":
            # standing still: pull the remaining distance with the arms in measured strokes (pull only: the hooks cannot push back)
            hc = HOOK_CURL
            if (_slipped or _tilt_s > 1.2) and e.get("s_rehooks", 0) < 6 and tp > 0.3:
                # a hook is on the rim or the overhanging tray starts to tilt: let go upward at once and seat the hooks again
                e["s_fine_plan"] = None
                _reseat(("hook slipped: " + ",".join(_slipped)) if _slipped else f"tray tilt {_tilt_s:.1f} deg", "s_fine", S_TIP_UP_FINE)
            elif e.get("s_fine_plan") is None:
                e.setdefault("s_fine_log", []).append([round(t, 2), round(1000 * ex_p, 1), round(1000 * ey_p, 1), round(math.degrees(epsi_p), 2)])
                print("S_FINE", e["k"], e["s_fine_log"][-1], flush=True)
                _idle = e["s_fine_n"] >= 2 and len(e["s_fine_log"]) >= 2 and max(abs(e["s_fine_log"][-1][i_] - e["s_fine_log"][-2][i_]) for i_ in (1, 2, 3)) < 0.6
                if (ex_p <= 0.006 and abs(ey_p) <= 0.006 and abs(epsi_p) <= math.radians(2.0)) or e["s_fine_n"] >= 9 or (_idle and ex_p <= 0.012):
                    e["slide_done"] = {"t": round(t, 2), "tray_vs_corner_pose_mm": [round(1000 * ex_p, 1), round(1000 * ey_p, 1)], "yaw_deg": round(math.degrees(epsi_p), 2),
                                       "arm_strokes": e["s_fine_n"], "tray_in_torso_m": np.round(T_torso_tray_meas[:3, 3], 3).tolist()}
                    print("SLIDE_DONE", e["k"], e["slide_done"], flush=True)
                    e["s_up0"] = _hold_now()
                    e["phase"], e["t_ph"] = "s_up", t
                else:
                    # far away: allow for the torso shifting forward (the tray moves 72-95 % of the stroke); close: short strokes that stop short
                    sx_ = float(np.clip(STROKE_GAIN * (ex_p - 0.030) if ex_p > 0.07 else (0.6 * ex_p if ex_p > 0.006 else 0.0), 0.0, 0.065))
                    sy_ = float(np.clip(STROKE_GAIN * ey_p, -0.03, 0.03)) if abs(ey_p) > 0.004 else 0.0
                    # tray angle: pull the side that lags (hooks can only pull). A counter-clockwise error is removed by pulling the right hook
                    # more. A sideways stroke pushes on a near corner and turns the tray (dev seed 9103: -30 mm stroke, -1.9 deg), so it is
                    # paired with a matching pull on that side
                    _rot = float(np.clip(STROKE_GAIN * epsi_p * S_HOOK_Y + 0.25 * sy_, -0.025, 0.025)); d_s = {}
                    for s_, sg_ in (("left", -1.0), ("right", 1.0)):
                        d_s[s_] = (T_w_torso[:3, :3].T @ (Tp[:3, :3] @ np.array([-float(np.clip(sx_ + sg_ * _rot, 0.0, 0.075)), -sy_, 0.0])))[:2]
                    e["s_fine_plan"] = {"p0": {s_: e["s_hold"][s_].copy() for s_ in ("left", "right")}, "d": d_s, "t0": t, "stroke_mm": [round(1000 * sx_, 1), round(1000 * sy_, 1), round(1000 * _rot, 1)]}
                    print("S_STROKE", e["k"], e["s_fine_plan"]["stroke_mm"], flush=True)
            if e["phase"] == "s_fine" and e.get("s_fine_plan") is not None:
                pl_ = e["s_fine_plan"]; u_ = min(1.0, (t - pl_["t0"]) / T_S_FINE)
                for s_ in ("left", "right"):
                    e["s_hold"][s_] = pl_["p0"][s_] + u_ * pl_["d"][s_]
                ee_t = _hold_now()
                if t - pl_["t0"] >= T_S_FINE + 0.8:
                    e["s_fine_plan"] = None; e["s_fine_n"] += 1
        elif ph == "s_up":
            # lift the hooks straight up out of the tray
            hc = HOOK_CURL; u_ = min(1.0, tp / T_S_UP); ee_t = {}
            for s_ in ("left", "right"):
                T_ = e["s_up0"][s_].copy(); T_[2, 3] += u_ * S_ABOVE; ee_t[s_] = T_
            if tp >= T_S_UP + 0.3:
                e["s_q_up"] = {s_: np.asarray(e["qee"][s_], float).copy() for s_ in ("left", "right")}
                e["phase"], e["t_ph"] = "s_home", t
        elif ph == "s_home":
            # back to the chest, open the fingers, then turn the hands palm-up into the proven pre-grasp posture
            if tp < 1.5:
                qs_s = _lerp(e["s_q_up"], Q_READY, min(1.0, tp / 1.5)); hc = HOOK_CURL * max(0.0, 1.0 - tp / 1.0)
            else:
                qs_s = _lerp(Q_READY, Q_INIT, min(1.0, (tp - 1.5) / T_S_READY)); hc = 0.0
            if tp >= 1.5 + T_S_READY + 0.3:
                ctrl.hands.command("left", e["s_hand0"]); ctrl.hands.command("right", e["s_hand0"]); hc = None
                e["phase"], e["t_ph"], e["v_app"] = "approach", t, 0.0
        if hc is not None:
            ctrl.hands.command("left", [0.0, 0.0, hc, hc, hc, hc]); ctrl.hands.command("right", [0.0, 0.0, hc, hc, hc, hc])
        if ee_t is not None:
            # integral correction of the measured wrist error (joint tracking / sag), only near the target. Height is corrected only while
            # the hands move freely: with the hooks in contact a small height error wound the correction up to 30 mm and pressed the
            # overhanging tray down until it tipped (dev seeds 9101 / 9102 / 9105)
            _we = _wrist_err(ee_t); _I = e["s_I"]; _pose = {}
            _mk = np.array([1.0, 1.0, 1.0 if ph in ("s_align", "s_down", "s_lift") else 0.0])
            for s_ in ("left", "right"):
                if float(np.linalg.norm(_we[s_])) < 0.02 and e.get("ik_err", {}).get(s_, 0.0) < 0.003:
                    _I[s_] = np.clip(_I[s_] + 0.08 * _we[s_] * _mk, -0.012, 0.012)
                elif e.get("ik_err", {}).get(s_, 0.0) >= 0.003:
                    _I[s_] = 0.98 * _I[s_]            # target at the edge of reach: bleed the correction off (it pushed targets out of reach)
                T_ = ee_t[s_].copy(); T_[:3, 3] += _I[s_]; _pose[s_] = T_
            up = W.UpperBodyCommand("joint", joints=_track_arms(e, ctrl, _pose, t))
        elif qs_s is not None:
            up = W.UpperBodyCommand("joint", joints={n: float(v) for s_ in ("left", "right") for n, v in zip(M.ARM_JOINTS[s_], qs_s[s_])})
        ph = e["phase"]
    if ph == "approach":
        # walk straight up to the stand, rate-limited speed, stop when the tray centre reaches TRAY_X in torso_link
        # (first at the --view-x standoff when the whole-tray view is still pending)
        dx = float(T_torso_tray_meas[0, 3]) - (args.view_x if view_pending else TRAY_X) + (STOP_LEAD_LOW if e.get("h_pick") is not None else 0.0)
        v_des = (-0.06 if dx < -0.03 else 0.0) if dx <= 0.0 else float(np.clip(max(0.08 if e.get("h_pick") is None else 0.12, 1.5 * dx), 0.0, APPROACH_V if e.get("h_pick") is None else APPROACH_V_LOW))  # GR00T barely steps below ~0.08 m/s
        dv = float(np.clip(v_des - e["v_app"], -APPROACH_A * DT, APPROACH_A * DT))
        e["v_app"] += dv
        yerr = float(T_torso_tray_meas[1, 3]); yaw_err = float(math.atan2(T_torso_tray_meas[1, 0], T_torso_tray_meas[0, 0]))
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
        if t - e["t_ph"] >= T_STOP:
            if not closed:
                _ex = float(T_torso_tray_meas[0, 3]) - TRAY_X; _ey = float(T_torso_tray_meas[1, 3])
                if (abs(_ey) > 0.025 or _ex > (0.012 if SLIDE > 0 else 0.04)) and e.get("recentre_n", 0) < 3:
                    # the robot settled off target after it stopped: step again (bounded), never plan a grasp out of reach
                    e["recentre_n"] = e.get("recentre_n", 0) + 1
                    e.setdefault("recentre_log", []).append([round(t, 2), round(_ex * 1000, 1), round(_ey * 1000, 1)])
                    print("RECENTRE", e["k"], e["recentre_log"][-1], flush=True)
                    e["phase"], e["t_ph"], e["v_app"] = "approach", t, 0.0
                    ph = "approach_next_tick"
                else:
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
        e["hand0"] = np.array(ctrl.hands.cmd["left"], float).copy()
        e["T_torso_tray_g"] = T_g
        e["grasp"] = TR.TrayCarry.nominal_grasp(TRAY)
        e["t_ph"] = t; e["phase"] = ph = "pre"
    if ph in ("pre", "in", "close", "lift", "remove", "hold", "rise", "grasp_refused"):
        tg = e["T_torso_tray_g"].copy()
        tp = t - e["t_ph"]
        off, lift = np.zeros(3), 0.0      # hand offset in the tray frame (y applied outboard per side)
        up_pre = np.array([0.0, PRE_OUT, -PRE_DOWN]); press = np.array([0.0, 0.0, args.preload])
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
            ctrl.hands.command("left", up_h); ctrl.hands.command("right", up_h)
            if tp >= T_CLOSE:
                e["phase"], e["t_ph"] = "lift", t
                # pre-lift grasp check (always on): measured wrist-in-tray (sim link poses; tray pose privileged,
                # evaluation-only) and hand contact vs the training-seed envelope. A refused grasp is never lifted.
                if not args.no_grasp_check:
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
                e["support_retained"] = True          # both tables stay in the scene with their collisions
        elif ph == "grasp_refused":
            # safe hold: thumbs open (lock released), arms keep the grasp pose, no lift; the stand carries the tray
            off = press
            ctrl.hands.command("left", e["hand0"]); ctrl.hands.command("right", e["hand0"])
            if tp >= 3.0:
                e["refused_done"] = True
        elif ph in ("remove", "hold", "rise"):
            off = press; lift = LIFT
            if ph == "remove" and tp >= T_REMOVE:
                e["phase"], e["t_ph"] = "hold", t
            if ph == "hold" and tp >= T_HOLD:
                if e.get("h_pick") is not None:
                    e["phase"], e["t_ph"] = "rise", t
                else:
                    start_carry(e, t, st, R, tr)
            if ph == "rise":
                # stand up with the tray: arms hold the lift pose (payload feed-forward on), pelvis height back to default
                _d = H_DEFAULT - e["h_pick"]; _Tr = _d / RISE_RATE
                cmd = W.BaseCommand(height=e["h_pick"] + _d * min(1.0, tp / _Tr))
                if tp >= _Tr + 1.5:
                    e["rise_done"] = {"t": round(t, 2), "pelvis_z_m": round(float(tr[2]), 4), "tray_z_m": round(float(T_tray[2, 3]), 4)}
                    print("RISE_DONE", e["k"], e["rise_done"], flush=True)
                    e["h_pick"] = None
                    start_carry(e, t, st, R, tr)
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
        if e["variant"] != "before" and ph in ("lift", "remove", "hold", "rise"):
            # payload gravity feed-forward ramps in over the lift (the tray is supported by the hands from then on)
            if "pay_tc" not in e:
                e["pay_tc"] = TR.TrayCarry(TR.CarryConfig(mode="level", payload_mass=PAYLOAD, payload_com=COM_BY_SOURCE[e["payload"][1]], payload_split=e["payload"][0]))
            frac = min(1.0, tp / T_LIFT) if ph == "lift" else 1.0
            e["pay_tc"].cfg.payload_mass = PAYLOAD * frac
            pay = (e["pay_tc"], tl)
        up = W.UpperBodyCommand("joint", joints=joints, payload=pay)
    if e["phase"] == "carry" and args.scenario == "place":
        # short carry to the destination counter: stop when the held tray is over it (destination pose = privileged
        # evaluation fixture, tray-in-torso = privileged sim state standing in for hand FK of the held tray)
        T_td = np.linalg.inv(T_w_torso) @ e["dest"]["T_world_tray"]
        # where the tray will settle once walking stops: the level-mode target lags the walking pelvis (LPF) and catches
        # up after the stop (dev22: +28 mm after arrival). Compare the destination with that, not the lagging tray.
        sh = ctrl.carry.settle_shift(tr[:3], R) if (ctrl.carry is not None and not e.get("fine")) else np.zeros(3)
        p_settled = T_torso_tray_meas[:3, 3] + T_w_torso[:3, :3].T @ sh
        e["settle_shift_mm"] = round(1000 * float(np.linalg.norm(sh)), 1)
        dx = float(TR.place_stop_target_x(float(T_td[0, 3]), args.place_bias_x) - p_settled[0]); dy = float(T_td[1, 3] - p_settled[1])
        yaw_err = float(math.atan2(T_td[1, 0], T_td[0, 0]))
        tc = t - e["t_carry"]
        if e.get("fine"):
            # re-step after the measured arrival check, on the MEASURED tray position (no lag prediction). One pulse per axis with a
            # fixed direction and a stop lead for what the robot does after it stops. batch_v2 seed 2001: an accumulating fore-aft
            # bias made the correction oscillate +-50 mm and the tray was placed 42 mm off. Measured on recorded traces: after a
            # sideways stop the tray rocks back 17-22 mm; after a fore-aft stop it coasts 20-30 mm further.
            fs = e["fine_step"]; tpulse = t - fs["t0"]
            if not fs.get("ydone"):
                fs["ydone"] = bool(fs["sy"] == 0 or (tpulse >= 0.3 and fs["sy"] * (dy + (Y_SETTLE_POS if fs["sy"] > 0 else Y_SETTLE_NEG)) <= 0.0))
            if not fs.get("xdone"):
                fs["xdone"] = bool(fs["sx"] == 0 or (tpulse >= 0.5 and fs["sx"] * (dx + X_CENTRE) <= X_COAST))
            vx = 0.0 if fs["xdone"] else float(fs["sx"] * 0.08)
            vy = 0.0 if fs["ydone"] else float(fs["sy"] * 0.06)
            arrived_now = bool(fs["xdone"] and fs["ydone"]) or tpulse > 6.0
        else:
            # waypointed transfer: no hand point may pass over a table top. The hand is 41 mm thick under the tray and the carry
            # clearance is 35 mm; in batch_v1 (seed 9104) the trailing hand dragged over the table and the tray was lost.
            # (1) step straight back until both hands are on the robot's side of the table corners, (2) sidestep, (3) step forward
            B_ = SCN["transfer_back_m"]; st_ = e.setdefault("xfer", "back")
            dyl = dy + LAT_STOP_LEAD * SCN["side"]
            dxm = float(T_td[0, 3] - T_torso_tray_meas[0, 3])          # measured (no lag prediction): how far the tray is behind the destination
            # the same in the TABLE frame: independent of the robot's yaw (which follows the tray's yaw at the pick)
            sback = -float((np.linalg.inv(e["dest"]["T_world_tray"]) @ np.append(T_tray[:3, 3], 1.0))[0])
            vx = vy = 0.0; arrived_now = False
            if st_ == "back":
                if sback >= B_ - 0.01:
                    st_ = e["xfer"] = "lateral"
                else:
                    vx = -0.08
            if st_ == "lateral":
                ex_ = sback - B_
                vx = 0.0 if abs(ex_) <= 0.02 else float(np.clip(1.0 * ex_, -0.05, 0.05))
                vy = float(np.clip(np.sign(dyl) * max(abs(1.5 * dyl), 0.06 if abs(dyl) > 0.01 else 0.0), -args.vy_cap, args.vy_cap))
                if abs(dyl) <= 0.015:
                    st_ = e["xfer"] = "pause"; e["xfer_t"] = t; vx = vy = 0.0
            if st_ == "pause":
                # let the sideways rock-back finish before the hands move in beside the table corner
                vx = vy = 0.0
                if t - e["xfer_t"] >= XFER_PAUSE:
                    dym = float(T_td[1, 3] - T_torso_tray_meas[1, 3])
                    if SCN["side"] * dym > 0.04 and e.get("xfer_relat", 0) < 2:
                        st_ = e["xfer"] = "lateral"; e["xfer_relat"] = e.get("xfer_relat", 0) + 1      # still well short: sidestep again
                    else:
                        st_ = e["xfer"] = "forward"
            if st_ == "forward":
                vy = 0.0
                vx = 0.0 if dxm <= X_STOP else 0.08           # the tray coasts about 20 mm further after this stop
                arrived_now = dxm <= X_STOP
            if e.get("xfer_prev") != st_:
                e.setdefault("xfer_log", []).append([st_, round(t, 2), round(1000 * sback, 1), round(1000 * dy, 1)]); e["xfer_prev"] = st_
                print("TRANSFER_STAGE", e["k"], e["xfer_log"][-1], flush=True)
        cmd = W.BaseCommand(vx, vy, float(np.clip(1.2 * yaw_err, -0.3, 0.3)))
        up = W.UpperBodyCommand("carry")
        if tc > TRANSFER_TIMEOUT:
            e["fail"] = f"transfer timeout: dx {dx * 1000:.0f} mm, dy {dy * 1000:.0f} mm after {tc:.0f} s"
            print("TRANSFER_TIMEOUT", e["k"], e["fail"], flush=True)
            e["phase"] = "end"; cmd = W.BaseCommand()
        elif arrived_now:
            e["arrived"] = round(tc, 2)
            e["place_arrive_err"] = {"dx_mm": round(dx * 1000, 1), "dy_mm": round(dy * 1000, 1), "yaw_deg": round(math.degrees(yaw_err), 2),
                                     "settle_shift_mm": e.get("settle_shift_mm"), "basis": "predicted settled tray (measured + carry filter lag)"}
            e["phase"], e["t_ph"] = "p_arrived", t
            cmd = W.BaseCommand()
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
            # the tray can slip in the hands during the transfer: aim the hand-FK tray so that the MEASURED tray (privileged sim
            # pose in this harness; head camera in deployment) ends on the destination
            _slip = T_torso_tray_meas[:3, 3] - T_held[:3, 3]
            T_td_aim = T_td_now.copy(); T_td_aim[:3, 3] -= _slip - (_slip @ zt) * zt
            e["held_slip_mm"] = [round(1000 * float(v), 1) for v in _slip]
            T_place, _shift, _rem = TR.place_pose(T_held, T_td_aim, drop, zt, max_shift_m=0.020)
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
                    e["unload_servo"] = TR.UnloadServo(t, limits=(UNLOAD_LIMITS_TT if e.get("h_place") is None else dict(UNLOAD_LIMITS_TT, margin_m=UNLOAD_LIMITS_TT["margin_m"] + LOW_TABLE_EXTRA_DROP))); e["unload_dz"] = 0.0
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
                H0 = e.get("h_place") or H_DEFAULT; s0 = e["squat0"]
                if "squat_mon" not in e:
                    e["squat_mon"] = TR.SquatMonitor(float(tr[2]), t, (args.release_squat if e.get("h_place") is None else max(0.04, args.release_squat - (H_DEFAULT - e["h_place"]))), strict=args.release_unload in ("servo", "servo_tilt"), limits=SQUAT_LIMITS_TT)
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
                    if not ok1:
                        try:
                            _P = np.vstack([RP.collision_points(s_, ctx_.q_arm[s_], ctx_.hand_q, np.linalg.inv(T_torso_tray_meas)) for s_ in ("left", "right")])
                            _in = (np.abs(_P[:, 1]) < TRAY.length_y / 2 + 0.02) & (np.abs(_P[:, 0]) < TRAY.depth_x / 2 + 0.02) & (_P[:, 2] > -0.03)
                            _w = _P[_in]; _k = int(np.argmax(_w[:, 2])) if len(_w) else -1
                            e["release_diag"] = {"points_not_clear": int(_in.sum()), "worst_xyz_mm": None if _k < 0 else np.round(1000 * _w[_k], 1).tolist(),
                                                 "x_range_mm": None if _k < 0 else [round(1000 * float(_w[:, 0].min()), 1), round(1000 * float(_w[:, 0].max()), 1)]}
                            print("RELEASE_DIAG", e["k"], e["release_diag"], flush=True)
                        except Exception as ex_:  # noqa: BLE001
                            print("RELEASE_DIAG_ERR", repr(ex_), flush=True)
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
                _Tr = 2.0 if e.get("h_low") is None else max(2.0, (H_DEFAULT - e["h_low"]) / 0.04)
                if e.get("h_low") is not None:          # rise back to the default height after the retreat
                    cmd = W.BaseCommand(height=e["h_low"] + (H_DEFAULT - e["h_low"]) * min(1.0, tp / _Tr))
                if tp >= _Tr + 1.0:
                    if SLIDE > 0:
                        e["phase"], e["t_ph"] = "c_ready", t
                    else:
                        e["phase"] = "placed_done"
            joints = {n: float(v) for s_ in ("left", "right") for n, v in zip(M.ARM_JOINTS[s_], qs[s_])}
            up = W.UpperBodyCommand("joint", joints=joints, payload=pay)
    if e["phase"] == "p_arrived":
        # after the stop the robot rocks back (pilot p06: 16 mm sideways) while the carry filter catches up: wait, MEASURE the tray
        # against the destination (privileged sim poses; head camera + table detection in deployment) and step again if it is off
        up = W.UpperBodyCommand("carry"); cmd = W.BaseCommand()
        if t - e["t_ph"] >= 2.0:
            _Ttd = np.linalg.inv(T_w_torso) @ e["dest"]["T_world_tray"]
            _ex = float(_Ttd[0, 3] - T_torso_tray_meas[0, 3]); _ey = float(_Ttd[1, 3] - T_torso_tray_meas[1, 3])
            e.setdefault("restep_log", []).append([round(t, 2), round(1000 * _ex, 1), round(1000 * _ey, 1)])
            print("ARRIVE_CHECK", e["k"], e["restep_log"][-1], flush=True)
            _xbad = not (X_LO <= _ex <= X_HI); _ybad = abs(_ey) > RESTEP_TOL_Y
            if (_xbad or _ybad) and len(e["restep_log"]) <= RESTEP_MAX:
                e["fine_step"] = {"sx": float(np.sign(_ex + X_CENTRE)) if _xbad else 0.0, "sy": float(np.sign(_ey)) if _ybad else 0.0, "t0": t}
                e["fine"] = True; e["phase"] = "carry"
            else:
                _clr = float(T_tray[2, 3] - e["dest"]["stand_top"])
                e["phase"], e["t_ph"] = ("p_presquat" if _clr > PLACE_CLEAR + 0.012 else "p_settle"), t
    if e["phase"] == "p_presquat":
        # lower dining table: lower the pelvis (GR00T height command, arms keep the tray level in carry mode) until the MEASURED
        # tray clearance above the table reaches PLACE_CLEAR; the proven lower / release / squat / retreat then run from this height
        up = W.UpperBodyCommand("carry")
        _clr = float(T_tray[2, 3] - e["dest"]["stand_top"])
        if e.get("h_place") is None:
            e["h_place"] = H_DEFAULT; e["presquat0"] = {"t": round(t, 2), "clearance_mm": round(1000 * _clr, 1), "pelvis_z_m": round(float(tr[2]), 4)}
        if e.get("presquat_hold_t") is None and _clr > PLACE_CLEAR + 0.006 and e["h_place"] > H_DEFAULT - PRESQUAT_MAX:
            e["h_place"] = max(H_DEFAULT - PRESQUAT_MAX, e["h_place"] - PRESQUAT_RATE * DT)
        else:
            if e.get("presquat_hold_t") is None:
                e["presquat_hold_t"] = t
            if t - e["presquat_hold_t"] >= 1.0:
                e["place_squat"] = dict(e["presquat0"], commanded_m=round(H_DEFAULT - e["h_place"], 4), pelvis_z_end_m=round(float(tr[2]), 4),
                                        clearance_end_mm=round(1000 * _clr, 1), t_end=round(t, 2))
                print("PLACE_SQUAT", e["k"], e["place_squat"], flush=True)
                e["phase"], e["t_ph"] = "p_settle", t
        cmd = W.BaseCommand(height=e["h_place"])
    if SLIDE > 0 and e["phase"] in PUSH_PHASES:
        # ---- push the tray from the dining-table corner to the table centre (fists on the near wall, walk forward, finish with the arms) ----
        ph_c = e["phase"]; tp = t - e["t_ph"]
        Tc = e["dest"]["T_world_centre"]; rel_c = np.linalg.inv(Tc) @ T_tray
        ex_c, ey_c = float(rel_c[0, 3]), float(rel_c[1, 3]); epsi_c = float(math.atan2(rel_c[1, 0], rel_c[0, 0]))    # ex_c < 0: still short of the centre
        qs_c, hc, ee_t = None, None, None
        _yw = yaw_of(T_tray[:3, :3]); _Tv = np.eye(4)
        _Tv[:3, :3] = [[math.cos(_yw), -math.sin(_yw), 0.0], [math.sin(_yw), math.cos(_yw), 0.0], [0.0, 0.0, 1.0]]
        _Tv[:2, 3] = T_tray[:2, 3]; _Tv[2, 3] = e["dest"]["stand_top"]
        T_lvl = np.linalg.inv(T_w_torso) @ _Tv                 # level tray frame at the dining-table top (hands never follow a tray tilt)
        T_pk = {s_: T_lvl @ push_T(s_) for s_ in ("left", "right")}
        _tilt_c = math.degrees(math.acos(max(-1.0, min(1.0, float(T_tray[2, 2])))))
        if _tilt_c > 6.0 or float(T_tray[2, 3]) < e["dest"]["stand_top"] - 0.03:
            e["fail"] = f"centre push: tray tipped ({_tilt_c:.1f} deg) or left the table"; e["phase"] = "dead"
            print("C_TRAY_LOST", e["k"], round(t, 2), round(_tilt_c, 1), flush=True)
            return True
        d_tip = float((np.linalg.inv(T_w_torso) @ np.array([e["tabB"]["tip_w"][0], e["tabB"]["tip_w"][1], float(T_tray[2, 3]), 1.0]))[0])

        def _lerp(a_, b_, u_):
            return {s_: (1 - u_) * np.asarray(a_[s_], float) + u_ * np.asarray(b_[s_], float) for s_ in ("left", "right")}

        def _wrist_err(tg_):
            return {s_: tg_[s_][:3, 3] - ctrl.wrist_pose(s_, q[e["body"]])[:3, 3] for s_ in ("left", "right")}

        def _hold_now(tab_y=False):
            out_ = {}
            for s_ in ("left", "right"):
                T_ = T_pk[s_].copy()
                if tab_y:
                    # while walking the hands are held sideways in the TABLE frame: the arms take up the robot's own sideways sway
                    # (pilot sl07: the pelvis wandered +-100 mm and the fists slid along the wall, pushing with one fist at a time)
                    p_c = np.linalg.inv(Tc) @ T_w_torso @ np.array([e["c_hold"][s_][0], e["c_hold"][s_][1], float(T_[2, 3]), 1.0])
                    p_c[1] = e["c_ytab"][s_]
                    e["c_hold"][s_][1] = float((np.linalg.inv(T_w_torso) @ Tc @ p_c)[1])
                T_[0, 3], T_[1, 3] = e["c_hold"][s_][0], e["c_hold"][s_][1]; out_[s_] = T_
            return out_
        _yaw_tab = yaw_of(Tc[:3, :3]); _yaw_rob = yaw_of(R)
        _herr_tab = math.atan2(math.sin(_yaw_tab - _yaw_rob), math.cos(_yaw_tab - _yaw_rob))     # heading error to the table diagonal (push direction)
        _yt = float(T_torso_tray_meas[1, 3])
        if ph_c == "c_ready":
            if "c_q0" not in e:
                e["c_q0"] = {s_: ctrl.upper_goal[ctrl.arm_slices[s_]].copy() for s_ in ("left", "right")}
                _rd = np.linalg.inv(e["dest"]["T_world_tray"]) @ T_tray
                e["corner_place"] = {"t": round(t, 2), "tray_vs_corner_dest_mm": [round(1000 * float(_rd[0, 3]), 1), round(1000 * float(_rd[1, 3]), 1)],
                                     "yaw_deg": round(math.degrees(math.atan2(_rd[1, 0], _rd[0, 0])), 2), "tray_vs_centre_mm": [round(1000 * ex_c, 1), round(1000 * ey_c, 1)]}
                print("CORNER_PLACED", e["k"], e["corner_place"], flush=True)
            qs_c = _lerp(e["c_q0"], Q_READY, min(1.0, tp / T_S_READY)); hc = FIST_CURL * float(np.clip((tp - 0.5 * T_S_READY) / (0.5 * T_S_READY), 0.0, 1.0))
            if tp >= T_S_READY + 0.3:
                e["phase"], e["t_ph"], e["v_app"] = "c_approach", t, 0.0
        elif ph_c == "c_approach":
            # stand centred behind the tray, facing along the table diagonal (pilot sl04: the robot stood 86 mm to one side)
            qs_c = Q_READY; hc = FIST_CURL
            dx = float(T_torso_tray_meas[0, 3]) - C_STAND_X
            v_des = (-0.08 if dx < -0.03 else 0.0) if dx <= 0.0 else float(np.clip(max(0.08, 1.5 * dx), 0.0, APPROACH_V))
            e["v_app"] += float(np.clip(v_des - e["v_app"], -APPROACH_A * DT, APPROACH_A * DT))
            cmd = W.BaseCommand(e["v_app"], float(np.clip(np.sign(_yt) * max(abs(1.5 * _yt), 0.06 if abs(_yt) > 0.01 else 0.0), -0.12, 0.12)), float(np.clip(1.5 * _herr_tab, -0.3, 0.3)))
            if (abs(dx) <= 0.03 and abs(_yt) <= 0.015 and abs(_herr_tab) <= math.radians(2.0)) or tp > T_APPROACH_MAX:
                e["phase"], e["t_ph"] = "c_stop", t
        elif ph_c == "c_stop":
            qs_c = Q_READY; hc = FIST_CURL
            if tp >= T_STOP:
                if (abs(_yt) > 0.04 or abs(float(T_torso_tray_meas[0, 3]) - C_STAND_X) > 0.06) and e.get("c_recentre", 0) < 3:
                    e["c_recentre"] = e.get("c_recentre", 0) + 1
                    print("C_RECENTRE", e["k"], [round(t, 2), round(1000 * (float(T_torso_tray_meas[0, 3]) - C_STAND_X), 1), round(1000 * _yt, 1)], flush=True)
                    e["phase"], e["t_ph"], e["v_app"] = "c_approach", t, 0.0
                else:
                    T_g = T_torso_tray_meas.copy(); wp_c = {"above": {}}; errs_c = {}
                    for s_ in ("left", "right"):
                        qa_, ia_ = _ik_best(ctrl.ik[s_], T_g @ push_T(s_, dz=C_ABOVE, dx=-0.02), [Q_READY[s_], HOOK_SEED[s_]])
                        _, ip_ = _ik_best(ctrl.ik[s_], T_g @ push_T(s_), [qa_])
                        wp_c["above"][s_] = qa_; errs_c[s_] = [round(1000 * ia_["pos_err"], 1), round(1000 * ip_["pos_err"], 1)]
                    e["c_wp"] = wp_c
                    e["c_plan"] = {"t": round(t, 2), "tray_in_torso_m": np.round(T_g[:3, 3], 3).tolist(), "table_corner_x_in_torso_m": round(d_tip, 3), "ik_err_above_push_mm": errs_c,
                                   "tray_vs_centre_mm": [round(1000 * ex_c, 1), round(1000 * ey_c, 1)], "tray_yaw_deg": round(math.degrees(epsi_c), 2), "heading_err_deg": round(math.degrees(_herr_tab), 2)}
                    print("C_PLAN", e["k"], e["c_plan"], flush=True)
                    if max(max(v_) for v_ in errs_c.values()) > 6.0:
                        e["fail"] = f"centre push: push pose out of reach {errs_c}"; e["phase"] = "dead"
                        return True
                    e["phase"], e["t_ph"] = "c_above", t
        elif ph_c == "c_above":
            qs_c = _lerp(Q_READY, e["c_wp"]["above"], min(1.0, tp / T_S_ABOVE)); hc = FIST_CURL
            if tp >= T_S_ABOVE + 0.2:
                e["s_I"] = {"left": np.zeros(3), "right": np.zeros(3)}
                e["phase"], e["t_ph"] = "c_align", t
        elif ph_c == "c_align":
            hc = FIST_CURL; ee_t = {s_: T_lvl @ push_T(s_, dz=C_ABOVE, dx=-0.02) for s_ in ("left", "right")}
            _wm = max(float(np.linalg.norm(v_)) for v_ in _wrist_err(ee_t).values())
            if (tp >= 1.0 and _wm <= 0.004) or tp >= 3.5:
                e["phase"], e["t_ph"] = "c_down", t
        elif ph_c == "c_down":
            hc = FIST_CURL; u_ = min(1.0, tp / T_S_DOWN)
            ee_t = {s_: T_lvl @ push_T(s_, dz=C_ABOVE * (1.0 - u_), dx=-0.02 * (1.0 - u_)) for s_ in ("left", "right")}
            _we = _wrist_err(ee_t); _wm = max(float(np.linalg.norm(v_)) for v_ in _we.values())
            if (tp >= T_S_DOWN + 0.6 and _wm <= 0.004) or tp >= T_S_DOWN + 3.0:
                e["c_set"] = {"t": round(t, 2), "wrist_err_mm": {s_: np.round(1000 * v_, 1).tolist() for s_, v_ in _we.items()}, "tray_in_torso_m": np.round(T_torso_tray_meas[:3, 3], 3).tolist(),
                              "tray_vs_centre_mm": [round(1000 * ex_c, 1), round(1000 * ey_c, 1)]}
                print("C_SET", e["k"], e["c_set"], flush=True)
                e["c_hold"] = {s_: T_pk[s_][:2, 3].copy() for s_ in ("left", "right")}; e["c_yaw"] = yaw_of(R); e["c_ex0"] = ex_c
                e["c_ytab"] = {s_: float((np.linalg.inv(Tc) @ T_w_torso @ np.append(T_pk[s_][:3, 3], 1.0))[1]) for s_ in ("left", "right")}
                e["phase"], e["t_ph"], e["v_app"] = "c_push", t, 0.0
        elif ph_c == "c_push":
            # walk forward along the line from the tray to the table centre; the fists push the near wall
            hc = FIST_CURL
            # the fists drift toward their places on the table's centre line (12 mm/s) and carry the sliding tray with them by friction
            for s_, sy_h in (("left", 1.0), ("right", -1.0)):
                e["c_ytab"][s_] += float(np.clip(sy_h * S_HOOK_Y - e["c_ytab"][s_], -0.012 * DT, 0.012 * DT))
            ee_t = _hold_now(tab_y=True)
            # the tray travels along its own short axis (contact with the fists comes and goes with every step, so they do not hold it
            # sideways; dev seed 9102: 51 mm sideways over 0.35 m at -5 deg). Turn it toward the table centre by leading with one fist
            d_c = Tc[:2, 3] - T_tray[:2, 3]
            _th = math.atan2(float(d_c[1]), float(d_c[0])) if float(np.linalg.norm(d_c)) > 0.06 else _yaw_tab
            _terr = math.atan2(math.sin(_th - _yw), math.cos(_th - _yw))                 # > 0: the tray must turn counter-clockwise
            _lead = float(np.clip(1.5 * S_HOOK_Y * _terr, -0.03, 0.03))
            ee_t["left"][0, 3] -= _lead; ee_t["right"][0, 3] += _lead
            rem = -ex_c - C_WALK_END
            e["v_app"] = min(C_PUSH_V, e["v_app"] + 0.2 * DT)
            # straight ahead along the table diagonal. A 0.07-0.12 m/s command gave only 5-30 mm/s against the tray's friction (pilots
            # sl04-sl07), so command more. The robot only steps sideways when it has drifted more than 35 mm off the tray
            _vyc = float(np.clip(np.sign(_yt) * max(1.5 * abs(_yt), 0.06), -0.10, 0.10)) if abs(_yt) > 0.035 else 0.0
            cmd = W.BaseCommand(e["v_app"], _vyc, float(np.clip(1.0 * _herr_tab, -0.3, 0.3)))
            if tp > 3.5 and ex_c - e["c_ex0"] < 0.015:
                e["fail"] = "centre push: the tray did not move"; e["phase"] = "dead"
                print("C_PUSH_MISS", e["k"], round(t, 2), flush=True)
                return True
            if rem <= 0.0 or d_tip <= C_TIP_MIN or tp > 16.0:
                e["c_push_log"] = {"t0": round(e["t_ph"], 2), "t1": round(t, 2), "tray_vs_centre_mm": [round(1000 * ex_c, 1), round(1000 * ey_c, 1)], "yaw_deg": round(math.degrees(epsi_c), 2),
                                   "table_corner_x_in_torso_m": round(d_tip, 3), "stopped_by": "distance" if rem <= 0.0 else ("table corner" if d_tip <= C_TIP_MIN else "timeout")}
                print("C_PUSH", e["k"], e["c_push_log"], flush=True)
                e["phase"], e["t_ph"] = "c_wait", t
        elif ph_c == "c_wait":
            hc = FIST_CURL; ee_t = _hold_now()
            if tp >= 1.5:
                e["c_fine_n"] = 0; e["c_fine_plan"] = None
                e["phase"], e["t_ph"] = "c_fine", t
        elif ph_c == "c_fine":
            # standing still: push the remaining distance with the arms (push only: the fists cannot pull back)
            hc = FIST_CURL
            if e.get("c_fine_plan") is None:
                e.setdefault("c_fine_log", []).append([round(t, 2), round(1000 * ex_c, 1), round(1000 * ey_c, 1), round(math.degrees(epsi_c), 2)])
                print("C_FINE", e["k"], e["c_fine_log"][-1], flush=True)
                _xmax = max(float(e["c_hold"][s_][0]) for s_ in ("left", "right"))
                _stuck = e["c_fine_n"] >= 2 and abs(e["c_fine_log"][-1][1] - e["c_fine_log"][-2][1]) < 1.5 and _xmax >= C_REACH_X - 0.002
                if (ex_c >= -0.008 and abs(epsi_c) <= math.radians(3.0)) or ex_c >= 0.006 or e["c_fine_n"] >= 7 or _stuck:
                    e["centre_done"] = {"t": round(t, 2), "tray_vs_centre_mm": [round(1000 * ex_c, 1), round(1000 * ey_c, 1)], "yaw_deg": round(math.degrees(epsi_c), 2),
                                        "arm_strokes": e["c_fine_n"], "wrist_x_in_torso_m": round(_xmax, 3), "table_corner_x_in_torso_m": round(d_tip, 3)}
                    print("CENTRE_DONE", e["k"], e["centre_done"], flush=True)
                    e["c_up0"] = _hold_now()
                    e["phase"], e["t_ph"] = "c_up", t
                else:
                    _lim = max(0.0, min(0.04, C_REACH_X - _xmax))
                    sx_ = float(np.clip(STROKE_GAIN * (-ex_c - (0.006 if -ex_c > 0.03 else 0.0)), 0.0, _lim)); sy_ = float(np.clip(STROKE_GAIN * ey_c, -0.03, 0.03))
                    # tray angle: push the side that lags (fists can only push). A counter-clockwise error is removed by pushing the left fist more
                    _rot = float(np.clip(STROKE_GAIN * epsi_c * S_HOOK_Y, -0.015, 0.015)); d_s = {}
                    for s_, sg_ in (("left", 1.0), ("right", -1.0)):
                        d_s[s_] = (T_w_torso[:3, :3].T @ (Tc[:3, :3] @ np.array([float(np.clip(sx_ + sg_ * _rot, 0.0, _lim + 0.01)), -sy_, 0.0])))[:2]
                    e["c_fine_plan"] = {"p0": {s_: e["c_hold"][s_].copy() for s_ in ("left", "right")}, "d": d_s, "t0": t, "stroke_mm": [round(1000 * sx_, 1), round(1000 * sy_, 1), round(1000 * _rot, 1)]}
                    print("C_STROKE", e["k"], e["c_fine_plan"]["stroke_mm"], flush=True)
            if e["phase"] == "c_fine":
                pl_ = e["c_fine_plan"]; u_ = min(1.0, (t - pl_["t0"]) / T_S_FINE)
                for s_ in ("left", "right"):
                    e["c_hold"][s_] = pl_["p0"][s_] + u_ * pl_["d"][s_]
                ee_t = _hold_now()
                if t - pl_["t0"] >= T_S_FINE + 0.8:
                    e["c_fine_plan"] = None; e["c_fine_n"] += 1
        elif ph_c == "c_up":
            hc = FIST_CURL; u_ = min(1.0, tp / T_S_UP); ee_t = {}
            for s_ in ("left", "right"):
                T_ = e["c_up0"][s_].copy(); T_[2, 3] += u_ * C_ABOVE; T_[0, 3] -= u_ * 0.03; ee_t[s_] = T_
            if tp >= T_S_UP + 0.3:
                e["c_q_up"] = {s_: np.asarray(e["qee"][s_], float).copy() for s_ in ("left", "right")}; e["c_back0"] = tr[:2].copy()
                e["phase"], e["t_ph"] = "c_back", t
        elif ph_c == "c_back":
            # hands back to the chest and open, step back from the table, stand
            qs_c = _lerp(e["c_q_up"], Q_READY, min(1.0, tp / 1.5)); hc = FIST_CURL * max(0.0, 1.0 - tp / 1.5)
            _back = float(np.linalg.norm(tr[:2] - e["c_back0"]))
            if e.get("c_back_done") is None:
                if tp >= 1.0:
                    cmd = W.BaseCommand(-0.10, 0.0, 0.0)
                if _back >= 0.22 or tp > 7.0:
                    e["c_back_done"] = t
            elif t - e["c_back_done"] >= 2.0:
                ctrl.hands.command("left", e["s_hand0"]); ctrl.hands.command("right", e["s_hand0"]); hc = None
                e["retreat2"] = {"t": round(t, 2), "back_mm": round(1000 * _back, 1)}
                e["phase"] = "placed_done"
        if hc is not None:
            ctrl.hands.command("left", [0.0, 0.0, hc, hc, hc, hc]); ctrl.hands.command("right", [0.0, 0.0, hc, hc, hc, hc])
        if ee_t is not None:
            _we = _wrist_err(ee_t); _I = e["s_I"]; _pose = {}
            _mk = np.array([1.0, 1.0, 1.0 if ph_c in ("c_align", "c_down") else 0.0])      # height corrected only while the fists move freely
            for s_ in ("left", "right"):
                if float(np.linalg.norm(_we[s_])) < 0.02 and e.get("ik_err", {}).get(s_, 0.0) < 0.003:
                    _I[s_] = np.clip(_I[s_] + 0.08 * _we[s_] * _mk, -0.012, 0.012)
                elif e.get("ik_err", {}).get(s_, 0.0) >= 0.003:
                    _I[s_] = 0.98 * _I[s_]            # target at the edge of reach: bleed the correction off (it pushed targets out of reach)
                T_ = ee_t[s_].copy(); T_[:3, 3] += _I[s_]; _pose[s_] = T_
            up = W.UpperBodyCommand("joint", joints=_track_arms(e, ctrl, _pose, t))
        elif qs_c is not None:
            up = W.UpperBodyCommand("joint", joints={n: float(v) for s_ in ("left", "right") for n, v in zip(M.ARM_JOINTS[s_], qs_c[s_])})
    if e["phase"] in ("retreat_blocked", "retreat_stopped"):
        # terminal: stand still, arms where they are, height held (never stand up with the hands under the tray)
        cmd = W.BaseCommand(height=e.get("h_hold"))
        if e.get("t_term") is None:
            e["t_term"] = t
        if t - e["t_term"] >= 2.0:
            e["phase_final"] = e["phase"]; e["phase"] = "placed_done"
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
    if e.get("h_pick") is not None and cmd.height is None and e["phase"] in PICK_LOW_PHASES:
        cmd = W.BaseCommand(cmd.vx, cmd.vy, cmd.wz, height=e["h_pick"])      # stay at the pick height until the tray is lifted
    if e.get("h_place") is not None and cmd.height is None and (e["phase"] in PLACE_LOW_PHASES or (e["phase"] == "placed_done" and e.get("phase_final"))):
        _h = e.get("h_low") if e["phase"] == "p_retreat" else (e.get("h_cmd") if e["phase"] == "p_squat" else None)
        cmd = W.BaseCommand(cmd.vx, cmd.vy, cmd.wz, height=_h if _h is not None else e["h_place"])     # stay low while the hands are at / under the tray
    out = ctrl.step(cmd, st, up)
    tg = e["targets"]
    tg[0, e["body"]] = out.q_target
    for n, v in out.hand_targets.items():
        if n in e["dof"]:
            tg[0, e["dof"][n]] = v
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
    if e["fell_at"] is None and (tr[2] < 0.4 or R[2, 2] < 0.5):
        e["fell_at"] = round(t, 2)
    return e["phase"] in ("end", "dead", "placed_done") or bool(e.get("refused_done")) or bool(e.get("invalid_done"))


def start_carry(e, t, st, R, tr):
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
            meas = float(pose(e["tray_v"])[2, 3] - max(e["pick_top"], e["dest"]["stand_top"]))   # PRIVILEGED clearance above the higher table
            raise_m = TR.lift_trim(meas, args.carry_clearance, TRIM_MAX)
            e["lift_trim"] = {"measured_clearance_mm": round(1000 * meas, 1), "target_mm": round(1000 * args.carry_clearance, 1),
                              "raise_mm": round(1000 * raise_m, 1), "source": "privileged sim tray height"}
            print("LIFT_TRIM", e["k"], e["lift_trim"], flush=True)
        T_wt_ = link_T(npy(e["art"].get_link_transforms())[0], e["L"]["torso_link"])
        tc.set_grasp(T_cmd, q_arms, raise_m=raise_m, up=T_wt_[:3, :3].T @ np.array([0.0, 0.0, 1.0]))
        shp = TR.CommandShaper(v_cap=(max(args.speed, 0.05), 0.15, 0.5))
        ctrl.start_carry(tc, shp)
    e["t_carry"] = t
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
           "cmd": [cmd.vx, cmd.vy, cmd.wz], "h_base_cmd": cmd.height, "tray": T_tray[:3, 3].tolist(), "tray_up": T_tray[:3, 2].tolist(),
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
    if e["phase"] in ("carry", "end", "p_arrived", "p_presquat", "p_settle", "p_lower", "p_release", "p_unload", "p_squat", "p_out", "p_retreat", "p_stand", "placed_done",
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


sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)

# ---------------- run ----------------
out_dir = args.out or os.path.join(REPO, "runs", "g1_tray", f"{args.scenario}_{args.speed:.2f}_{time.strftime('%Y%m%d_%H%M%S')}")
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
    meta.update(task="g1_tray_transfer/serving_table_to_dining_table",
                instruction="pick up the tray from the serving table and place it on the dining table",
                skills=["tray_pick", "tray_transfer", "tray_place"], segment_kind="full_attempt",
                scene=SCN, payload=PAYLOAD_INFO, payload_total_kg=round(PAYLOAD, 3),
                tray={"type": "flat serving tray (no legs, no handles)", "tray_mass_kg": TRAY.mass,
                      "support": "rests across one corner of a plain rectangular table; its two short ends overhang the two table edges"},
                liquid_model="quasi-static rigid payload (mass / CoM / freeboard per fill); cylinder-proxy collision; no fluid "
                             "simulation, spill is a tilt + acceleration proxy",
                privileged_expert="approach, grasp, transfer and place targets use simulator tray / table poses (expert generation "
                                  "only; never a policy observation)",
                action_fields="q_target (29 body joints), hand_cmd (Revo2 closures), base_cmd [vx, vy, wz], base_height_cmd (m)",
                source_script="crossbot/robots/g1/tray_two_tables_sim.py",
                controller_limits={"unload": UNLOAD_LIMITS_TT, "release_squat": SQUAT_LIMITS_TT,
                                   "changed_vs_tray_sim": "unload hold 0.2->0.5 s and margin 3->6 mm (stricter); squat drift abort 10->15 mm (table-corner fixture); with a lower dining table the release squat is 0.075 m minus the pre-place pelvis lowering (>= 0.04) and the hands are lowered a further 16 mm by the arms"},
                source_script_sha256=__import__("hashlib").sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
                expert="scripted expert tray_two_tables_sim.py (IK arms and hands, pretrained GR00T lower body, privileged tray / table poses)",
                target_source="privileged", split="train",
                excluded_from_training=True, release_note="pilot: needs human review and a licence audit before training or public release")
    meta["recording_starts"] = "settle (whole attempt: pick-height squat, approach, grasp, lift, stand up, sideways transfer, place, release, retreat)"
    if SLIDE > 0:
        meta.update(task="g1_tray_transfer/slide_pick_carry_centre_place",
                    instruction="pick up the tray from the serving table and place it in the centre of the dining table",
                    skills=["tray_slide_to_corner", "tray_pick", "tray_transfer", "tray_place", "tray_push_to_centre"],
                    tray={"type": "flat serving tray (no legs, no handles)", "tray_mass_kg": TRAY.mass,
                          "support": "starts fully on the serving table (all four corners inside the edges); the robot slides it to the table corner, lifts it "
                                     "there from below, sets it down across the dining-table corner and pushes it to the centre of the dining table"})
        meta["recording_starts"] = ("settle (whole attempt: hook the tray's near wall and slide it to the table corner, let go, approach, grasp from below, lift, "
                                    "sideways transfer, set down across the dining-table corner, release, retreat, push to the table centre, retreat)")
    writer = EpisodeWriter(os.path.join(out_dir, "episodes"), f"g1_tray_{args.scenario}_{REC['variant']}_s{REC['seed']}", meta)
wall0 = time.time()
frame_i = 0
QX = Gf.Quatd(0.0, Gf.Vec3d(1, 0, 0))
cache = UsdGeom.XformCache()
while not S["done"] and S["err"] is None and S["ticks"] * DT < t_carry0 + args.max_sim and time.time() - wall0 < 3600:
    sim.step(render=not args.headless or VIDEO is not None or REC is not None or PERC is not None)
    frame_i += 1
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
        if TT_VIEW is not None:
            cen, eye = TT_VIEW[0] + np.array([0, 0, 0.2]), TT_VIEW[1]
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
                                      "base_height_cmd": (last.get("h_base_cmd") if last.get("h_base_cmd") is not None else H_DEFAULT),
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
                "scene_invalid": e.get("scene_invalid"), "place_bias_x_mm": round(1000 * args.place_bias_x, 1),
                "grasp_check": e.get("grasp_check"), "grasp_refused": bool(e.get("refused_done") or e.get("phase") == "grasp_refused"),
                "in_path_err_mm": (e.get("wp") or {}).get("in_path_err_mm"), "plan_branch_fallback": e.get("plan_branch_fallback"),
                "grasp_branch": None if not e.get("wp") else {s_: round(float(e["wp"]["grasp"][s_][2]), 3) for s_ in ("left", "right")},
                "retreat_stopped": e.get("retreat_stopped"), "lift_trim": e.get("lift_trim"), "final_phase": fin_ph}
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
    if SLIDE > 0:
        # slide-out pick + centre place: the FINAL destination is the centre of the dining table
        relc = np.linalg.inv(e["dest"]["T_world_centre"]) @ T_tray
        out["corner_setdown"] = e.get("corner_place")
        out["tray_vs_corner_dest_mm"] = out["tray_vs_dest_mm"]
        out["tray_vs_dest_mm"] = [round(1000 * float(x), 1) for x in relc[:3, 3]]          # the keys the batch tools read = final destination
        out["tray_vs_dest_yaw_deg"] = round(math.degrees(math.atan2(relc[1, 0], relc[0, 0])), 2)
        out["tray_inside_dining_table_mm"] = round(1000 * TT.on_table_margin(T_tray, e["tabB"], TRAY.depth_x, TRAY.length_y), 1)
        out["tray_started_inside_serving_table_mm"] = e.get("start_on_table_mm")
        out["slide_done"] = e.get("slide_done"); out["centre_done"] = e.get("centre_done"); out["retreat2"] = e.get("retreat2")
        out["success"] = bool(out["done"] and not out["robot_fell"] and abs(out["tray_bottom_above_stand_mm"]) < 6 and tilt < 3.0
                              and v < 0.02 and out["cups_upright"] == len(cups) and out["cups_on_tray"] == len(cups)
                              and max(abs(out["tray_vs_dest_mm"][0]), abs(out["tray_vs_dest_mm"][1])) < 40.0 and abs(out["tray_vs_dest_yaw_deg"]) < 10.0
                              and out["tray_inside_dining_table_mm"] >= 0.0 and (e.get("start_on_table_mm") or -1.0) >= 0.0
                              and e.get("slide_done") is not None and e.get("centre_done") is not None
                              and all(p_[0] < -TRAY.depth_x / 2 - 0.10 for p_ in wr.values()))
        out["criteria"] = ("tray starts with all four corners inside the serving table; slide, lift, carry, set-down and push all completed; no fall; final "
                           "tray within 40 mm and 10 deg of the dining-table centre, all four corners inside the table top, bottom within 6 mm of the "
                           "table top, tilt < 3 deg, speed < 2 cm/s; all cups upright and on the tray; both wrists at least 0.10 m behind the tray")
    return out


results = [metrics(e) for e in ENV]
summary = {"two_tables": SCN, "payload_randomization": PAYLOAD_INFO,
           "pick_height_plan": ENV[0].get("pick_height_plan"), "pick_squat": ENV[0].get("pick_squat"), "rise_done": ENV[0].get("rise_done"), "place_squat": ENV[0].get("place_squat"), "held_slip_mm": ENV[0].get("held_slip_mm"), "restep_log": ENV[0].get("restep_log"), "slide": {k_: ENV[0].get(k_) for k_ in ("start_on_table_mm", "s_plan", "s_align", "s_hook", "s_pull_log", "s_rehook_log", "s_fine_log", "slide_done", "ik_recover", "ik_hold", "corner_place", "c_plan", "c_set", "c_push_log", "c_fine_log", "centre_done", "retreat2")} if SLIDE > 0 else None,  "xfer_log": ENV[0].get("xfer_log"), "release_diag": ENV[0].get("release_diag"),
           "scenario": args.scenario, "speed": args.speed, "lower": args.lower, "preload_m": args.preload,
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
    os.system(f"ffmpeg -loglevel error -y -framerate 10 -i {vid_dir}/%05d.jpg -c:v libx264 -pix_fmt yuv420p -crf 23 {out_dir}/video.mp4")
print("G1_TRAY_JSON " + json.dumps(summary), flush=True)
app.close()
