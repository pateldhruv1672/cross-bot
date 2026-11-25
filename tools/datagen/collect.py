"""Collect expert episodes for the coffee station (pick-and-place family) in Isaac Sim, recorded in episode contract v1.

Expert = cuRobo (planner service, crossbot/datagen/curobo_service.py) + physical gripper: plan_grasp (approach, straight
insertion, close, straight lift), carry with the object attached in the planner, straight descent, release, retreat, home.
No attachment or teleport in physics: the object moves only through contact. Every attempt is written (success or not);
QA (crossbot/datagen/qa.py) decides what is training data.

    C:/isaac-sim/python.bat tools/datagen/collect.py --task cup_place --variant table_to_spout --indices 0-4 \
        --out runs/datagen/pilot --planner-host 100.104.2.79
"""
import argparse, json, math, os, sys, time, traceback
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True); ap.add_argument("--variant", required=True); ap.add_argument("--indices", default="0-4")
ap.add_argument("--out", default="runs/datagen/pilot"); ap.add_argument("--planner-host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=18733)
ap.add_argument("--headless", action="store_true"); ap.add_argument("--max-attempts", type=int, default=3); ap.add_argument("--no-record", action="store_true")
ap.add_argument("--perception-validation", action="store_true", help="privileged eval-only noncontact wrist approach capture, excluded from training")
a, _ = ap.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless, "width": 1280, "height": 720})
import numpy as np, omni.usd, omni.timeline
from pxr import UsdGeom
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "envs"))
import scene, controller as C
from d435i_rig import D435iRig, K as RIG_K
from envs.tasks.coffee_station_task import CoffeeStationTask
from crossbot.datagen import config, randomize, world as W, success
from crossbot.datagen.planner_client import Planner
from crossbot.hal.episode import EpisodeWriter
from crossbot.hal.contract import gripper_norm_from_sim
import coffee_station as cs
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.experimental.prims import Articulation, XformPrim

PHYS_HZ = 120; REC_HZ = 15; SUB = PHYS_HZ // REC_HZ
HOME = np.array([0.0, -0.6, 0.0, 1.0, 0.0, 1.6, 0.0])
QX = None

cfg = config.load(); S = randomize.SceneSampler(cfg); geo = S.geo; geo["stand"] = cs.stand_pose(scene.SETUP)
stage = omni.usd.get_context().get_stage()
T = CoffeeStationTask(stage); arms = T.build(geo)
rigs = {n: D435iRig(stage, f"{pp}/d435i_{n}", pos, q, fps=REC_HZ, seed=100 + i) for i, (n, (pp, pos, q)) in enumerate(scene.camera_poses().items())}
rig_nominal = {n: (pos, q) for n, (pp, pos, q) in scene.camera_poses().items()}
tl = omni.timeline.get_timeline_interface()
pl = Planner(a.port, a.planner_host)
lo, hi = (int(x) for x in a.indices.split("-"))
jobs = [j for j in config.jobs(cfg) if j.task == a.task and j.variant == a.variant and lo <= j.index <= hi]
OUT = (ROOT / a.out).resolve(); OUT.mkdir(parents=True, exist_ok=True)


def T_of(path, optical):
    from pxr import Gf
    M = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))
    t = np.array(M.ExtractTranslation()); q = M.ExtractRotationQuat()
    if optical:
        q = q * Gf.Quatd(0, Gf.Vec3d(1, 0, 0))
    q = q.GetNormalized(); R = np.array(Gf.Matrix3d(q).GetTranspose())
    M4 = np.eye(4); M4[:3, :3] = R; M4[:3, 3] = t; return M4


class Episode:
    """Physics stepping + 15 Hz recording + bookkeeping for one attempt."""
    def __init__(self, job, sc, writer):
        self.job, self.sc, self.w = job, sc, writer
        self.ctl = {s: C.ArmController(Articulation(p), XformPrim(f"{p}/gripper/xarm_gripper_base_link")) for s, p in arms.items()}
        self.tgt = {s: (HOME.copy(), C.GRIPPER_OPEN) for s in self.ctl}
        self.k = 0; self.t0 = time.time(); self.track = []; self.grip_closed = []; self.events = []; self.phase = "start"
        self.obj_path = f"/World/Task/{sc['objects'][0]['id']}" if sc["objects"] else None
        from crossbot.datagen import machine as MCH
        ms = (cfg["tasks"][job.task]["variants"][job.variant].get("machine_state") or {})
        self.panel = MCH.ButtonPanel(MCH.MachineState(**ms))

    def step(self, n=1):
        for _ in range(n):
            for s, (q, g) in self.tgt.items():
                self.ctl[s].apply(q, g)
            SimulationManager.step(steps=1); self.k += 1
            if self.k % SUB == 0:
                self.record()

    def q(self, s):
        return self.ctl[s].q()[self.ctl[s].arm_idx].copy()

    def record(self):
        pose = T.body_pose(self.obj_path) if self.obj_path else None; self.track.append(pose)
        travel = T.button_travel(); self.panel.update(self.k / PHYS_HZ, travel)
        self.grip_closed.append(any(g > 0.2 for (_, g) in self.tgt.values()))
        if self.w is None:
            return
        RenderingManager.render()
        frames = {}; Tc = {}
        for n, rg in rigs.items():
            raw = rg.fetch()
            if raw is None:
                continue
            f = rg.process(raw); frames[n] = {"rgb": f["rgb"], "depth_mm": f["depth_mm"], "aligned_mm": f["aligned_mm"]}
            Tc[n] = T_of(f"{rg.path}/color", True)
        armst = {}; act = {}
        for s, c in self.ctl.items():
            qq = c.q(); tcp, quat, _ = c.tcp_pose()
            armst[s] = {"q": qq[c.arm_idx].tolist(), "gripper": float(gripper_norm_from_sim(float(qq[c.grip_idx[0]]))),
                        "tcp_pos": [float(v) for v in tcp], "tcp_quat": [float(v) for v in quat]}
            qt, gt = self.tgt[s]
            act[s] = {"q": [float(v) for v in qt], "gripper": float(gripper_norm_from_sim(float(gt)))}
        t_sim = self.k / PHYS_HZ
        self.w.write_step(time.time(), armst, frames, Tc, act, {n: t_sim for n in frames}, t_sim=t_sim, phase=self.phase,
                          perception_validation=getattr(self, "perception_label", None), object_pose=pose, buttons={b: round(v, 5) for b, v in travel.items()}, machine=self.panel.state.snapshot())

    def follow(self, side, traj, grip):
        q = np.array(traj["q"]); n = max(1, int(round(traj["dt"] * PHYS_HZ)))
        for k in range(len(q)):
            nxt = q[min(k + 1, len(q) - 1)]
            for i in range(n):
                self.tgt[side] = (q[k] + (nxt - q[k]) * (i + 1) / n, grip); self.step()

    def grip(self, side, to, secs, squeeze=0.06, rate=0.9):
        """Ramp the gripper drive. Closing is force-limited like the real gripper: the target never runs more than
        `squeeze` rad ahead of the measured drive angle, so fingers stop at contact instead of driving 0.85 rad into a
        solid collider (which ejected a mug in pilot_v0 handover_to_tray #0)."""
        q0 = self.tgt[side][0]; g = float(self.tgt[side][1]); n = int(secs * PHYS_HZ); c = self.ctl[side]
        for i in range(n):
            if to > g:
                meas = float(c.q()[c.grip_idx[0]])
                g = min(to, g + rate / PHYS_HZ, meas + squeeze)
            else:
                g = max(to, g - 2 * rate / PHYS_HZ)
            self.tgt[side] = (q0, g); self.step()


def obstacles(sc, exclude=()):
    return W.static_obstacles(geo) + W.fixture_obstacles(sc) + [W.object_box(o) for o in sc["objects"] if o["id"] not in exclude]


def run_pick_place(ep):
    sc, goal = ep.sc, ep.sc["goal"]; o = sc["objects"][0]
    def reach(s):          # auto arm: the one whose worse of (object, goal) horizontal distance is smaller
        b = np.asarray(geo["arm_bases"][s]); return max(float(np.linalg.norm(b - np.asarray(o["pos"][:2]))), float(np.linalg.norm(b - np.asarray(goal["xy"]))))
    side = goal.get("arm") or min(geo["arm_bases"], key=reach)
    other = "right" if side == "left" else "left"
    osph = pl.spheres(side=other, q=ep.q(other).tolist())
    ep.phase = "grasp_plan"
    r = pl.plan_grasp(side=side, q_start=ep.q(side).tolist(), grasps=W.grasp_candidates(o), obstacles=obstacles(sc, (o["id"],)), other_spheres=osph)
    if not r.get("success"):
        return {"ok": False, "failure": "plan_grasp: " + str(r.get("status") or r.get("error")), "arm": side}
    ep.phase = "approach"; ep.follow(side, r["approach"], C.GRIPPER_OPEN)
    ep.phase = "insert"; ep.follow(side, r["grasp"], C.GRIPPER_OPEN)
    ep.phase = "close"; ep.grip(side, C.GRIPPER_CLOSED, 1.0)
    ep.phase = "lift"; ep.follow(side, r["lift"], C.GRIPPER_CLOSED); ep.step(30)
    z_lift = T.body_pose(ep.obj_path)["pos"][2] - o["pos"][2]
    if z_lift < 0.04:
        return {"ok": False, "failure": f"grasp slipped (object rose {z_lift*1000:.0f} mm)", "arm": side}
    # carry: goal TCP = place xy, object bottom 3 mm above the surface, same tool yaw as the grasp
    gi = r.get("goal_index") or 0; gq = W.grasp_candidates(o)[gi]["quat"]
    tcp_now, _, _ = ep.ctl[side].tcp_pose(); obj_now = T.body_pose(ep.obj_path)["pos"]
    tcp_minus_obj_z = float(tcp_now[2] - obj_now[2])
    gx, gy = goal["xy"]; zb = goal["z_base"] + 0.003
    place = {"pos": [gx, gy, zb + tcp_minus_obj_z], "quat": gq}; pre = {"pos": [gx, gy, zb + tcp_minus_obj_z + 0.08], "quat": gq}
    box = W.object_box(o, name="carried"); box["pos"] = [float(obj_now[0]), float(obj_now[1]), float(obj_now[2]) + box["dims"][2] / 2]
    attach = {"box": box}
    ep.phase = "carry"
    r2 = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal=pre, obstacles=obstacles(sc, (o["id"],)), other_spheres=osph, attach=attach)
    if not r2.get("success"):
        return {"ok": False, "failure": "plan carry: " + str(r2.get("status") or r2.get("error")), "arm": side}
    ep.follow(side, r2["traj"], C.GRIPPER_CLOSED)
    ep.phase = "descend"
    r3 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[place], obstacles=W.static_obstacles(geo), other_spheres=osph)
    if not r3.get("success"):
        return {"ok": False, "failure": "plan descend: " + str(r3.get("status") or r3.get("error")), "arm": side}
    ep.follow(side, r3["traj"], C.GRIPPER_CLOSED)
    ep.phase = "release"; ep.grip(side, C.GRIPPER_OPEN, 0.6)
    ep.phase = "retreat"
    tcp_now, _, _ = ep.ctl[side].tcp_pose()
    r4 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": [float(tcp_now[0]), float(tcp_now[1]), float(tcp_now[2]) + 0.08], "quat": gq}],
                           obstacles=W.static_obstacles(geo), other_spheres=osph)
    if r4.get("success"):
        ep.follow(side, r4["traj"], C.GRIPPER_OPEN)
    ep.phase = "settle"; ep.step(int(0.8 * PHYS_HZ))
    s = cfg["tasks"][ep.job.task]["success"]
    chk = success.placed(ep.track[-12:], goal["xy"], goal["z_base"], s["pos_tol_m"], s["upright_tol_deg"], s["stable_s"], ep.grip_closed[-12:], REC_HZ)
    return {"ok": bool(chk["ok"]), "failure": None if chk["ok"] else chk.get("reason"), "check": chk, "arm": side, "retreat_planned": bool(r4.get("success"))}


# ------------------------------------------------------------------------------------------------ machine experts
def _machine_dir():
    fy = math.radians(geo["machine"]["facing"]); return np.array([math.cos(fy), math.sin(fy), 0.0])


def _tcp(ep, side):
    t, q, _ = ep.ctl[side].tcp_pose(); return np.asarray(t, float), [float(v) for v in q]


def _press_line_hits(p, n, offsets=((0, 0), (0, 0.005), (0, -0.005), (0.005, 0), (-0.005, 0))):
    """Diagnostic: first collider hit by rays fired along -normal from 6 cm in front of the button (cap centre and
    +-5 mm), so a press that stalls can be traced to what the fingers actually touch."""
    from omni.physx import get_physx_scene_query_interface
    q = get_physx_scene_query_interface(); n = np.asarray(n, float); p = np.asarray(p, float)
    side = np.cross(n, [0.0, 0.0, 1.0]); side = side / (np.linalg.norm(side) + 1e-9); up = np.array([0.0, 0.0, 1.0])
    out = []
    for a, b_ in offsets:
        o = p + n * 0.06 + side * a + up * b_
        h = q.raycast_closest(carb_float3(o), carb_float3(-n), 0.12)
        out.append({"off_mm": [a * 1000, b_ * 1000], "hit": h.get("hit"), "collider": h.get("collision", "")[-60:],
                    "behind_cap_surface_mm": round((h.get("distance", 0.0) - 0.06) * 1000, 2) if h.get("hit") else None})
    return out


def carb_float3(v):
    import carb
    return carb.Float3(float(v[0]), float(v[1]), float(v[2]))


def _press_physics_diag(ep, side, b, q7):
    """Diagnostic for stalled presses (CROSSBOT_PRESS_DIAG=1): Isaac TCP vs cuRobo FK at the same joints, where the finger
    bodies actually are relative to the TCP and to the button face, the button joint drive/limits and the arm drives."""
    from pxr import UsdGeom, UsdPhysics, Usd
    st = T.stage; out = {}
    tcp, quat, _ = ep.ctl[side].tcp_pose(); tcp = np.asarray(tcp, float)
    w, x, y, z = [float(v) for v in quat]
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    try:
        fk = pl.fk(side=side, q=list(map(float, q7)))
        fp = np.asarray(fk.get("pos") or fk.get("position"), float)
        out["curobo_fk_minus_isaac_tcp_mm"] = [round(v * 1000, 2) for v in (fp - tcp)]
    except Exception as ex:
        out["curobo_fk_error"] = str(ex)[:200]
    p, n = W.button_frame(geo["machine"]["features"], b)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "proxy"], useExtentsHint=False)
    fingers = {}
    for path in T.finger_prims:
        if ("/" + side) not in path.lower() and side not in path.lower():
            continue
        rng = cache.ComputeWorldBound(st.GetPrimAtPath(path)).ComputeAlignedRange()
        if rng.IsEmpty():
            continue
        lo, hi = np.array(rng.GetMin()), np.array(rng.GetMax())
        cs_ = np.array([[a, b_, c_] for a in (lo[0], hi[0]) for b_ in (lo[1], hi[1]) for c_ in (lo[2], hi[2])])
        loc = (cs_ - tcp) @ R                      # corners in the TCP frame (x up, z along the tool)
        fingers[path.split("/")[-1]] = {"tool_z_max_mm": round(float(loc[:, 2].max()) * 1000, 1),
                                        "tool_x_mm": [round(float(loc[:, 0].min()) * 1000, 1), round(float(loc[:, 0].max()) * 1000, 1)],
                                        "tool_y_mm": [round(float(loc[:, 1].min()) * 1000, 1), round(float(loc[:, 1].max()) * 1000, 1)],
                                        "ahead_of_cap_surface_mm": round(float(((cs_ - p) @ n).min()) * 1000, 1),
                                        "ahead_of_face_mm": round(float(((cs_ - np.asarray(geo["machine"]["features"]["button_face_point"])) @ n).min()) * 1000, 1)}
    out["fingers_world_aabb_note"] = "world AABB of each finger body (visual+collision), so extents are conservative"
    out["fingers"] = fingers
    jp = None
    for prim in st.Traverse():
        if prim.GetName() == f"btn_{b}_joint":
            jp = prim; break
    if jp is not None:
        pj = UsdPhysics.PrismaticJoint(jp); drv = UsdPhysics.DriveAPI(jp, "linear")
        out["button_joint"] = {"path": str(jp.GetPath()), "lower": pj.GetLowerLimitAttr().Get(), "upper": pj.GetUpperLimitAttr().Get(),
                               "axis": pj.GetAxisAttr().Get(), "stiffness": drv.GetStiffnessAttr().Get(), "damping": drv.GetDampingAttr().Get(),
                               "target": drv.GetTargetPositionAttr().Get(), "max_force": drv.GetMaxForceAttr().Get()}
    arm = []
    for prim in st.Traverse():
        ps = str(prim.GetPath())
        if prim.IsA(UsdPhysics.RevoluteJoint) and ("joint" in prim.GetName()) and side in ps.lower() and prim.GetName()[-1].isdigit():
            d = UsdPhysics.DriveAPI(prim, "angular")
            if d:
                arm.append({"joint": prim.GetName(), "stiffness": d.GetStiffnessAttr().Get(), "damping": d.GetDampingAttr().Get(), "max_force": d.GetMaxForceAttr().Get()})
    out["arm_drives"] = arm[:8]
    try:
        eff = ep.ctl[side].a.get_measured_joint_efforts()
        out["measured_efforts"] = [round(float(v), 2) for v in np.asarray(eff).reshape(-1)[:7]]
    except Exception as ex:
        out["measured_efforts_error"] = str(ex)[:120]
    return out


PRESS_OVERSHOOT_M = 0.006       # 4.5 mm gave 3.47 mm travel (TCP ~3.5 mm axially short in sim): 6 mm puts the TCP at the face plane


def run_press(ep):
    """Close the fingers, stand off 6 cm along the button normal, push 4.5 mm along -normal, hold, back off."""
    sc, goal = ep.sc, ep.sc["goal"]; side = goal.get("arm") or "left"; other = "right" if side == "left" else "left"
    b = goal["button"]
    try:
        line_hits = _press_line_hits(*W.button_frame(geo["machine"]["features"], b))
    except Exception as ex:
        line_hits = [{"error": str(ex)[:200]}]
    obs = W.static_obstacles(geo) + W.fixture_obstacles(sc) + [W.object_box(o) for o in sc["objects"]]
    osph = pl.spheres(side=other, q=ep.q(other).tolist())
    ep.phase = "close_fingers"; ep.grip(side, C.GRIPPER_CLOSED, 1.2, rate=1.2)
    drive = float(ep.ctl[side].q()[ep.ctl[side].grip_idx[0]])
    if drive < 0.75:
        return {"ok": False, "failure": f"fingers did not close (drive {drive:.2f} rad)", "arm": side}
    # Push PRESS_OVERSHOOT_M past the cap's outer surface (4 mm travel, 3 mm trigger). The earlier stall (0.1-1.3 mm travel)
    # was the stand-in housing hull jamming the caps (fixed by coffee_env d7bac6d), not tool-frame or depth error:
    # cuRobo FK matched Isaac's TCP to 0.0 mm at the same joints.
    quats, pre, push = W.press_poses(geo["machine"]["features"], geo["machine"]["facing"], b, depth=PRESS_OVERSHOOT_M)
    r1 = None
    for qd in quats:
        r1 = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": pre.tolist(), "quat": qd}, obstacles=obs, other_spheres=osph)
        if r1.get("success"):
            break
    if not r1.get("success"):
        return {"ok": False, "failure": "plan pre-press: " + str(r1.get("status") or r1.get("error")), "arm": side}
    ep.phase = "approach"; ep.follow(side, r1["traj"], ep.tgt[side][1])
    ep.phase = "press"
    r2 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": push.tolist(), "quat": qd}], obstacles=obs, other_spheres=osph)
    if not r2.get("success"):
        return {"ok": False, "failure": "plan press: " + str(r2.get("status") or r2.get("error")), "arm": side}
    ep.follow(side, r2["traj"], ep.tgt[side][1]); ep.step(int(0.3 * PHYS_HZ))
    tcp_end, _ = _tcp(ep, side)
    _, nrm = W.button_frame(geo["machine"]["features"], b)
    diag = {"tcp_minus_push_mm": [round(float(v) * 1000, 1) for v in (np.asarray(tcp_end) - push)],
            "axial_short_mm": round(float(np.dot(np.asarray(tcp_end) - push, nrm)) * 1000, 1),
            "travel_at_hold_mm": round(float(T.button_travel().get(b, 0.0)) * 1000, 2), "line_hits": line_hits}
    if os.environ.get("CROSSBOT_PRESS_DIAG"):
        try:
            diag["physics"] = _press_physics_diag(ep, side, b, ep.q(side))
        except Exception as ex:
            diag["physics_error"] = repr(ex)[:300]
    ep.phase = "release"
    r3 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": pre.tolist(), "quat": qd}], obstacles=obs, other_spheres=osph)
    if r3.get("success"):
        ep.follow(side, r3["traj"], ep.tgt[side][1])
    ep.phase = "settle"; ep.step(int(0.5 * PHYS_HZ))
    s = cfg["tasks"]["press_button"]["success"]
    chk = success.button_task(ep.panel.presses, ep.panel.max_travel, b, goal.get("expect", {}), ep.panel.state.snapshot(), T.button_travel(),
                              s["button_travel_mm"], s["wrong_button_travel_mm"])
    return {"ok": bool(chk["ok"]), "failure": chk.get("reason"), "check": chk, "arm": side, "press_axis": "horizontal" if abs(W.button_frame(geo["machine"]["features"], b)[1][2]) < 0.5 else "vertical", "press_diag": diag}


SPOUT_GRASP_FRAC = 0.75    # TCP at 75 % of cup height ...
SIDE_TCP_MIN_M = 0.066     # ... but >= 66 mm above the support: below that the gripper housing (+-40 mm about the tool axis,
                           # 10 cm behind the TCP) hits the table (cuRobo IK sweep, runs/probe_side.py); fingers (+-17 mm)
                           # still clear the brew head under the spout
SPOUT_DROP_M = 0.012       # cup bottom this far above the drip tray while sliding in (the planner inflates obstacles 5 mm)


def _side_pick(ep, side, o, theta, lift, osph, approach=0.10):
    h = o["dims"].get("h", 0.09)
    g = W.side_grasp_candidates(o, theta, spread_deg=(0, -10, 10, -20, 20), z_frac=max(SPOUT_GRASP_FRAC, SIDE_TCP_MIN_M / h))   # insertion is straight along the grasp axis: keep it near the machine axis
    obs = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + [W.object_box(x) for x in ep.sc["objects"] if x["id"] != o["id"]]
    # cuRobo's goalset picks the grasp first and then fails if THAT grasp's approach pose is unreachable, so try the
    # candidates one at a time (closest to the machine axis first)
    r = None
    for k, gk in enumerate(g):
        r = pl.plan_grasp(side=side, q_start=ep.q(side).tolist(), grasps=[gk], obstacles=obs, other_spheres=osph, approach=approach, lift=lift, lift_axis="x", lift_sign=1.0)   # tool +x is up
        if r.get("success"):
            r["goal_index"] = k; break
    if not r.get("success"):
        return None, "plan side grasp: " + str(r.get("status") or r.get("error"))
    ep.phase = "approach"; ep.follow(side, r["approach"], C.GRIPPER_OPEN)
    ep.phase = "insert"; ep.follow(side, r["grasp"], C.GRIPPER_OPEN)
    ep.phase = "close"; ep.grip(side, C.GRIPPER_CLOSED, 1.0)
    ep.phase = "lift"; ep.follow(side, r["lift"], C.GRIPPER_CLOSED); ep.step(30)
    rise = T.body_pose(ep.obj_path)["pos"][2] - o["pos"][2]
    if rise < 0.6 * lift:
        return None, f"grasp slipped (object rose {rise*1000:.0f} mm of {lift*1000:.0f})"
    return g[r.get("goal_index") or 0]["quat"], None


def _carry_box(ep, o):
    obj = T.body_pose(ep.obj_path)["pos"]; box = W.object_box(o, name="carried")
    box["pos"] = [float(obj[0]), float(obj[1]), float(obj[2]) + box["dims"][2] / 2]; return {"box": box}


def run_to_spout(ep):
    """Side-grasp the cup on the table with the tool pointing into the machine, carry it to 13 cm in front of the
    recess, slide straight in under the spout, set it on the drip tray, release and back straight out."""
    sc, goal = ep.sc, ep.sc["goal"]; o = sc["objects"][0]; side = goal.get("arm") or "left"; other = "right" if side == "left" else "left"
    osph = pl.spheres(side=other, q=ep.q(other).tolist()); f = _machine_dir(); theta = math.atan2(-f[1], -f[0])
    gq, err = _side_pick(ep, side, o, theta, 0.05, osph, approach=0.07)
    if err:
        return {"ok": False, "failure": err, "arm": side, "cup_xy": [round(v, 3) for v in o["pos"][:2]]}
    tcp, _ = _tcp(ep, side); off = tcp - np.asarray(T.body_pose(ep.obj_path)["pos"])
    spot = np.array([goal["xy"][0], goal["xy"][1], goal["z_base"] + SPOUT_DROP_M])
    ins = spot + off; pre = ins + 0.13 * f
    obs = W.static_obstacles(geo) + W.fixture_obstacles(sc)
    ep.phase = "carry"
    r2 = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": pre.tolist(), "quat": gq}, obstacles=obs, other_spheres=osph, attach=_carry_box(ep, o))
    if not r2.get("success"):
        return {"ok": False, "failure": "plan carry: " + str(r2.get("status") or r2.get("error")), "arm": side}
    ep.follow(side, r2["traj"], C.GRIPPER_CLOSED)
    ep.phase = "slide_in"
    r3 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": ins.tolist(), "quat": gq}], obstacles=obs, other_spheres=osph, attach=_carry_box(ep, o))
    if not r3.get("success"):
        return {"ok": False, "failure": "plan slide in: " + str(r3.get("status") or r3.get("error")), "arm": side}
    ep.follow(side, r3["traj"], C.GRIPPER_CLOSED)
    ep.phase = "release"; ep.grip(side, C.GRIPPER_OPEN, 0.6)
    ep.phase = "slide_out"
    tcp, _ = _tcp(ep, side)
    r4 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (tcp + 0.13 * f).tolist(), "quat": gq}], obstacles=obs, other_spheres=osph)
    if r4.get("success"):
        ep.follow(side, r4["traj"], C.GRIPPER_OPEN)
    ep.phase = "settle"; ep.step(int(0.8 * PHYS_HZ))
    s = cfg["tasks"][ep.job.task]["success"]
    chk = success.placed(ep.track[-12:], goal["xy"], goal["z_base"], s["pos_tol_m"], s["upright_tol_deg"], s["stable_s"], ep.grip_closed[-12:], REC_HZ)
    return {"ok": bool(chk["ok"]), "failure": chk.get("reason"), "check": chk, "arm": side, "slide_out_planned": bool(r4.get("success"))}


def run_from_spout(ep):
    """Reach into the recess with a side grasp, lift 8 mm off the drip tray, slide straight out, carry to the
    handover spot, set the cup down, release and back away along the tool axis."""
    sc, goal = ep.sc, ep.sc["goal"]; o = sc["objects"][0]; side = goal.get("arm") or "left"; other = "right" if side == "left" else "left"
    osph = pl.spheres(side=other, q=ep.q(other).tolist()); f = _machine_dir(); theta = math.atan2(-f[1], -f[0])
    gq, err = _side_pick(ep, side, o, theta, 0.008, osph, approach=0.13)
    if err:
        return {"ok": False, "failure": err, "arm": side}
    obs = W.static_obstacles(geo) + W.fixture_obstacles(sc)
    tcp, _ = _tcp(ep, side)
    ep.phase = "slide_out"
    r2 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (tcp + 0.14 * f).tolist(), "quat": gq}], obstacles=obs, other_spheres=osph, attach=_carry_box(ep, o))
    if not r2.get("success"):
        return {"ok": False, "failure": "plan slide out: " + str(r2.get("status") or r2.get("error")), "arm": side}
    ep.follow(side, r2["traj"], C.GRIPPER_CLOSED)
    tcp, _ = _tcp(ep, side); off = tcp - np.asarray(T.body_pose(ep.obj_path)["pos"])
    spot = np.array([goal["xy"][0], goal["xy"][1], goal["z_base"] + 0.003]); place = spot + off; pre = place + np.array([0, 0, 0.06])
    ep.phase = "carry"
    r3 = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": pre.tolist(), "quat": gq}, obstacles=obs, other_spheres=osph, attach=_carry_box(ep, o))
    if not r3.get("success"):
        return {"ok": False, "failure": "plan carry: " + str(r3.get("status") or r3.get("error")), "arm": side}
    ep.follow(side, r3["traj"], C.GRIPPER_CLOSED)
    ep.phase = "descend"
    r4 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": place.tolist(), "quat": gq}], obstacles=W.static_obstacles(geo), other_spheres=osph)
    if not r4.get("success"):
        return {"ok": False, "failure": "plan descend: " + str(r4.get("status") or r4.get("error")), "arm": side}
    ep.follow(side, r4["traj"], C.GRIPPER_CLOSED)
    ep.phase = "release"; ep.grip(side, C.GRIPPER_OPEN, 0.6)
    tcp, _ = _tcp(ep, side)
    back = tcp - 0.10 * np.array([math.cos(theta), math.sin(theta), 0.0])
    ep.phase = "retreat"
    r5 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": back.tolist(), "quat": gq}], obstacles=W.static_obstacles(geo), other_spheres=osph)
    if r5.get("success"):
        ep.follow(side, r5["traj"], C.GRIPPER_OPEN)
    ep.phase = "settle"; ep.step(int(0.8 * PHYS_HZ))
    s = cfg["tasks"][ep.job.task]["success"]
    chk = success.placed(ep.track[-12:], goal["xy"], goal["z_base"], s["pos_tol_m"], s["upright_tol_deg"], s["stable_s"], ep.grip_closed[-12:], REC_HZ)
    return {"ok": bool(chk["ok"]), "failure": chk.get("reason"), "check": chk, "arm": side, "retreat_planned": bool(r5.get("success"))}


def run_perception_validation(ep):
    """Collision-planned camera viewpoints only; no grasp, press, teleport or task-success claim.
    Record stationary bursts at each reached distance with all 3 D435i; transitions are intentionally not recorded.
    Targets and projections are isolated PRIVILEGED evaluation labels, never detections."""
    from crossbot.datagen.perception_survey import target_list, optical_look_at
    from crossbot.datagen.curobo_service import T_from, R_to_quat
    mount = {}
    for s in ('left','right'):
        tcp, q = _tcp(ep,s); cam = rigs[s + '_wrist']
        mount[s] = np.linalg.inv(T_from(tcp, q)) @ T_of(f'{cam.path}/color',True)
    labels = target_list(ep.sc, geo); outcomes = []
    for label in labels:
        side = label['arm']; other = 'right' if side == 'left' else 'left'; camera = side + '_wrist'
        for distance in (.50, .35, .22):
            wanted = optical_look_at(label['point'],label['ray'],distance)
            r = None
            for roll in (0., np.pi, np.pi/2, -np.pi/2):
                rr = np.eye(4); rr[:2,:2] = [[np.cos(roll),-np.sin(roll)],[np.sin(roll),np.cos(roll)]]
                goal = wanted @ rr @ np.linalg.inv(mount[side])
                r = pl.plan_pose(side=side,q_start=ep.q(side).tolist(),goal={'pos':goal[:3,3].tolist(),'quat':R_to_quat(goal[:3,:3]).tolist()},
                    obstacles=obstacles(ep.sc),other_spheres=pl.spheres(side=other,q=ep.q(other).tolist()))
                if r.get('success'): break
            record = {'concept':label['concept'],'arm':side,'camera':camera,'requested_distance_m':distance,'planned':bool(r.get('success')),
                      'point_world_privileged_eval_only':label['point']}
            if not r.get('success'):
                outcomes.append(record); continue
            writer, ep.w = ep.w, None
            ep.phase = 'validation_reposition_not_recorded'; ep.follow(side,r['traj'],C.GRIPPER_OPEN); ep.step(48)
            ep.w = writer
            camT = T_of(f'{rigs[camera].path}/color',True)
            pc = np.linalg.inv(camT) @ np.r_[label['point'],1.]
            K = RIG_K['color']; u = K['fx']*pc[0]/pc[2]+K['cx']; v = K['fy']*pc[1]/pc[2]+K['cy']
            record.update({'actual_distance_m':float(np.linalg.norm(pc[:3])), 'pixel_privileged_eval_only':[float(u),float(v)],
                'in_frustum_proxy_only':bool(pc[2]>0 and 0<=u<848 and 0<=v<480)})
            # Frustum projection alone is NOT visibility. Actual RGB/depth/mask inspection is required.
            ep.perception_label = record; ep.phase = 'validation_' + label['concept']
            for _ in range(3): RenderingManager.render(); [rg.fetch() for rg in rigs.values()]
            ep.step(6*SUB); outcomes.append(record)
    ep.perception_label = None
    return {'ok':False,'failure':'evaluation-only, not a manipulation success','evaluation_only':True,
            'viewpoints':outcomes,'reached':sum(bool(o.get('planned')) for o in outcomes)}


def run_expert(ep):
    if a.perception_validation:
        return run_perception_validation(ep)
    v = ep.job.variant; task = ep.job.task
    if task == "press_button":
        return run_press(ep)
    if task == "cup_place" and v == "table_to_spout":
        return run_to_spout(ep)
    if task == "cup_place" and v == "spout_to_handover":
        return run_from_spout(ep)
    return run_pick_place(ep)


summary = []
for job in jobs:
    for att in range(a.max_attempts):
        j = config.Job(job.task, job.variant, job.index, job.split, attempt=att)
        sc = S.sample(j)
        if "error" in sc:
            summary.append({"episode": j.name, "ok": False, "failure": "sampler: " + sc["error"], "recorded": False}); continue
        if a.perception_validation and "handover_spot" not in sc["fixtures"]:
            # The ordinary sampler can omit an occupied marker. This eval-only scene explicitly requests it at the
            # canonical station location, with provenance recorded; no runtime detection consumes this coordinate.
            hs = geo.get("handover_spot")
            if hs is None:
                raise ValueError("validation requires a canonical handover marker")
            sc["fixtures"]["handover_spot"] = {"pos":[float(hs[0]),float(hs[1]),float(geo["top"])], "radius":.055}
            sc["validation_fixture_override"] = "handover marker explicitly added at canonical pose for evaluation"
        tl.stop(); app.update()
        T.reset(sc, {n: rg.path for n, rg in rigs.items()}, rig_nominal)
        tl.play(); app.update(); app.update()
        meta = {"source": "sim/isaac-6/curobo-expert", "robot": "xarm7_bimanual", "record_hz": REC_HZ, "calibration_id": "sim-nominal",
                "arms": {s: {"base": geo["arm_bases"][s], "gripper": "xarm_gripper"} for s in arms},
                "cameras": {n: {"K_color": RIG_K["color"], "K_depth": RIG_K["depth"], "size": [848, 480]} for n in rigs},
                "task": j.task, "variant": j.variant, "index": j.index, "attempt": att, "split": j.split, "seed": j.seed,
                "instruction": sc["instruction"], "scene": sc, "expert": "curobo-0.9.0 plan_grasp/plan_pose/plan_waypoints",
                "physics_hz": PHYS_HZ, "machine_pose": geo["machine"], "machine_override": geo.get("machine_override", False), "station": randomize.setup_fingerprint(), "render_lag_frames": "unmeasured (explicit render after each physics step at record time)"}
        meta.update({"target_source":"privileged", "collision_world_source":"authored_mesh_boxes", "expert_type":"curobo_scripted"})
        if a.perception_validation:
            meta.update({"purpose":"perception_validation_only", "excluded_from_training":True,
                         "success_oracle_source":"privileged_eval_only", "capture_policy":"stationary six-frame bursts; reposition gaps are intentional",
                         "station_source_commit":"coffee/station-option-a@d7bac6d", "ground_truth_access":"evaluation labels only; never input to perception"})
        w = None if a.no_record else EpisodeWriter(str(OUT), j.name, meta)
        ep = Episode(j, sc, w)
        for s in ep.ctl:      # start at home without a 4 s settle: write joint state + targets, then settle 0.25 s
            c = ep.ctl[s]; full = c.q().copy(); full[c.arm_idx] = HOME; full[c.grip_idx] = 0.0
            c.a.set_dof_positions(full.reshape(1, -1)); c.a.set_dof_position_targets(full.reshape(1, -1))
        # warm-up: the first frames after a reset are stale (previous episode) or uninitialised noise (pilot_v1 step 0);
        # settle and flush the render products before the recorder starts
        wr, ep.w = ep.w, None
        ep.phase = "settle_start"; ep.step(30)
        for _ in range(4):
            RenderingManager.render(); [rg.fetch() for rg in rigs.values()]
        ep.w = wr
        t0 = time.time()
        try:
            res = run_expert(ep)
        except Exception as e:
            res = {"ok": False, "failure": "exception: " + repr(e), "trace": traceback.format_exc()[-1500:]}
        if a.perception_validation:
            (OUT / (j.name + "_viewpoints.json")).write_text(json.dumps(res, indent=1, default=str))
        res.update({"episode": j.name, "attempt": att, "sim_s": round(ep.k / PHYS_HZ, 2), "wall_s": round(time.time() - t0, 1), "frames": len(ep.track), "recorded": w is not None})
        if w is not None:
            man = w.close("success" if res["ok"] else "failure", success=res["ok"], failure_mode=res.get("failure"), notes=json.dumps({k: v for k, v in res.items() if k != "trace"}, default=str)[:2000])
            res["bytes"] = man["total_bytes"]
        print("EPISODE", json.dumps(res, default=str)[:1500], flush=True); summary.append(res)
        if res["ok"]:
            break
(OUT / f"summary_{a.task}_{a.variant}_{a.indices}.json").write_text(json.dumps(summary, indent=1, default=str))
print("COLLECT_DONE", json.dumps({"attempts": len(summary), "ok": sum(1 for s in summary if s.get("ok"))}), flush=True)
tl.stop(); app.close() if False else os._exit(0)
