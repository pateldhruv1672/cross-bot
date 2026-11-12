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
ap.add_argument("--then-tray", action="store_true", help="make_coffee: append arm B handover spot -> tray (serving workflow) in the same episode")
ap.add_argument("--headless", action="store_true"); ap.add_argument("--max-attempts", type=int, default=3); ap.add_argument("--no-record", action="store_true")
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
SETTLE_MAX_S = 1.0; SETTLE_TOL_DEG = 0.15      # bounded convergence hold at the end of every planned trajectory
TRACK_FAIL_DEG = 3.0                            # still further than this from the final target after the hold: attempt fails


class TrackingError(RuntimeError):
    pass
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
VARIANTS = [v.strip() for v in a.variant.split(",") if v.strip()]     # comma list: several variants in one Isaac session
jobs = [j for j in config.jobs(cfg) if j.task == a.task and j.variant in VARIANTS and lo <= j.index <= hi]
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
                          object_pose=pose, buttons={b: round(v, 5) for b, v in travel.items()}, machine=self.panel.state.snapshot())

    def follow(self, side, traj, grip, settle_s=SETTLE_MAX_S):
        q = np.array(traj["q"]); n = max(1, int(round(traj["dt"] * PHYS_HZ)))
        for k in range(len(q)):
            nxt = q[min(k + 1, len(q) - 1)]
            for i in range(n):
                self.tgt[side] = (q[k] + (nxt - q[k]) * (i + 1) / n, grip); self.step()
        self.settle(side, settle_s)

    def settle(self, side, max_s):
        """Hold the final target until the joints stop converging (bounded). Without it the next segment was planned from
        a state still lagging the previous trajectory by up to 6 deg on joint 2 (flow_v1: the slide into the cup slot then
        started 30 mm low and drove the cup into the drip-tray edge). Steady gravity sag (~0.6 deg) remains."""
        c = self.ctl[side]; prev = None; k = 0
        while k < int(max_s * PHYS_HZ):
            err = float(np.max(np.abs(np.degrees(self.tgt[side][0] - self.q(side)))))
            if err < SETTLE_TOL_DEG or (prev is not None and prev - err < 0.002):
                break
            prev = err; self.step(SUB); k += SUB
        self.last_settle = {"side": side, "steps": k, "max_joint_err_deg": round(err, 3)}
        if err > TRACK_FAIL_DEG:
            # flow_v5: an RRT approach swept joint 3 by ~200 deg; the simulated arm stalled at 2.6 rad (blocked) while the
            # expert kept executing the next segments from the wrong place. Stop the attempt instead.
            raise TrackingError(f"{side} arm did not reach the end of the planned trajectory: max joint error {err:.1f} deg (phase {self.phase})")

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


def run_pick_place(ep, o=None, goal=None, side=None):
    sc = ep.sc; goal = goal or sc["goal"]; o = o or sc["objects"][0]
    def reach(s):          # auto arm: the one whose worse of (object, goal) horizontal distance is smaller
        b = np.asarray(geo["arm_bases"][s]); return max(float(np.linalg.norm(b - np.asarray(o["pos"][:2]))), float(np.linalg.norm(b - np.asarray(goal["xy"]))))
    side = side or goal.get("arm") or min(geo["arm_bases"], key=reach)
    other = "right" if side == "left" else "left"
    osph = pl.spheres(side=other, q=ep.q(other).tolist())
    ep.phase = "grasp_plan"     # target included: only the finger links may touch it (insertion/lift), see _side_pick
    r = pl.plan_grasp(side=side, q_start=ep.q(side).tolist(), grasps=W.grasp_candidates(o), obstacles=obstacles(sc, (o["id"],)) + [W.object_box(o, name="grasp_target")], other_spheres=osph)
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
    return {"ok": bool(chk["ok"]), "failure": None if chk["ok"] else chk.get("reason"), "check": chk, "arm": side, "retreat_planned": bool(r4.get("success")),
            "grasp_rise_mm": round(z_lift * 1000, 1)}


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


def run_press(ep, button=None, expect=None, side=None):
    """Close the fingers, stand off 6 cm along the button normal, push 6 mm past the cap along -normal, hold, back off."""
    sc, goal = ep.sc, ep.sc["goal"]; side = side or goal.get("arm") or "left"; other = "right" if side == "left" else "left"
    b = button or goal["button"]; expect = goal.get("expect", {}) if expect is None else expect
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
    # Fallback: the same poses rolled 180 deg about the tool axis (closing axis still along the button row). Every
    # candidate is accepted only if the straight press stroke is ALSO plannable from the end of its pre-press motion:
    # flow_v4 reached pre-press from a pose next to the cup slot in a wrist configuration (J6 2.70 rad) from which the
    # stroke itself was unplannable.
    quats = list(quats) + [W.qmul(q_, [0.0, 0.0, 0.0, 1.0]) for q_ in quats]
    r1 = None; why = []
    for qd in quats:
        r1 = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": pre.tolist(), "quat": qd}, obstacles=obs, other_spheres=osph)
        if not r1.get("success"):
            why.append("pre: " + str(r1.get("status") or r1.get("error"))); continue
        chk2 = pl.plan_waypoints(side=side, q_start=list(r1["traj"]["q"][-1]), waypoints=[{"pos": push.tolist(), "quat": qd}], obstacles=obs, other_spheres=osph)
        if chk2.get("success"):
            break
        why.append("stroke precheck: " + str(chk2.get("status") or chk2.get("error"))); r1 = {"success": False}
    if not r1.get("success"):
        return {"ok": False, "failure": "plan pre-press/stroke: " + "; ".join(why), "arm": side}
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
    neighbours = {k: round(float(v) * 1000, 3) for k, v in ep.panel.max_travel.items() if k != b}
    chk = success.button_task(ep.panel.presses, ep.panel.max_travel, b, expect, ep.panel.state.snapshot(), T.button_travel(),
                              s["button_travel_mm"], s["wrong_button_travel_mm"])
    return {"ok": bool(chk["ok"]), "failure": chk.get("reason"), "check": chk, "arm": side, "press_axis": "horizontal" if abs(W.button_frame(geo["machine"]["features"], b)[1][2]) < 0.5 else "vertical", "press_diag": diag,
            "neighbour_max_travel_mm": neighbours, "target_travel_after_release_mm": round(float(T.button_travel().get(b, 0.0)) * 1000, 3)}


SPOUT_GRASP_FRAC = 0.75    # TCP at 75 % of cup height ...
SIDE_TCP_MIN_M = 0.066     # ... but >= 66 mm above the support: below that the gripper housing (+-40 mm about the tool axis,
                           # 10 cm behind the TCP) hits the table (cuRobo IK sweep, runs/probe_side.py); fingers (+-17 mm)
                           # still clear the brew head under the spout
SPOUT_DROP_M = 0.022       # cup bottom this far above the drip tray while sliding in. 12 mm (before flow_v3) left no margin:
                           # the planner inflates obstacles 5 mm + 5 mm box pad, the loaded arm sags ~6 mm static and dips
                           # ~8 mm more while moving, and the cup's bottom edge caught the drip-tray front edge (tilted 38 deg)
SPOUT_RELEASE_M = 0.004    # then lowered straight down to 4 mm above the tray before opening
SPOUT_LIFT_M = 0.020       # spout -> handover: lift this far off the tray before sliding out (8 mm dragged over the edge)


def _side_pick(ep, side, o, theta, lift, osph, approach=0.10, spread=(0, -10, 10, -20, 20), accept=None):
    """Side grasp with the tool axis along world yaw theta (+spread). `accept(r, g)` may veto a planned grasp before any
    motion (used to pre-check that the carry/slide after this grasp is plannable). Returns (candidate, None) or (None, err)."""
    h = o["dims"].get("h", 0.09)
    g = W.side_grasp_candidates(o, theta, spread_deg=spread, z_frac=max(SPOUT_GRASP_FRAC, SIDE_TCP_MIN_M / h))
    obs = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + [W.object_box(x) for x in ep.sc["objects"] if x["id"] != o["id"]]
    # The target itself is an obstacle too: cuRobo's plan_grasp checks the free-space move to the approach pose against
    # the whole world and only lets the grasp-contact links (fingers) touch during insertion/lift. Leaving the cup out
    # let the free-space approach sweep through it (flow_v2: the paper cup was knocked over before the grasp).
    obs_grasp = obs + [W.object_box(o, name="grasp_target")]
    # cuRobo's goalset picks the grasp first and then fails if THAT grasp's approach pose is unreachable, so try the
    # candidates one at a time (closest to the requested axis first)
    r = None; why = "no candidate"
    for k, gk in enumerate(g):
        r = pl.plan_grasp(side=side, q_start=ep.q(side).tolist(), grasps=[gk], obstacles=obs_grasp, other_spheres=osph, approach=approach, lift=lift, lift_axis="x", lift_sign=1.0)   # tool +x is up
        if not r.get("success"):
            why = "plan side grasp: " + str(r.get("status") or r.get("error")); continue
        if accept is not None:
            ok, why = accept(r, gk)
            if not ok:
                r = {"success": False}; continue
        r["goal_index"] = k; break
    if not r or not r.get("success"):
        return None, why
    ep.phase = "approach"; ep.follow(side, r["approach"], C.GRIPPER_OPEN)
    ep.phase = "insert"; ep.follow(side, r["grasp"], C.GRIPPER_OPEN)
    ep.phase = "close"; ep.grip(side, C.GRIPPER_CLOSED, 1.0)
    ep.phase = "lift"; ep.follow(side, r["lift"], C.GRIPPER_CLOSED); ep.step(30)
    rise = T.body_pose(ep.obj_path)["pos"][2] - o["pos"][2]
    if rise < 0.6 * lift:
        return None, f"grasp slipped (object rose {rise*1000:.0f} mm of {lift*1000:.0f})"
    return g[r["goal_index"]], None


def _carry_box(ep, o):
    obj = T.body_pose(ep.obj_path)["pos"]; box = W.object_box(o, name="carried")
    box["pos"] = [float(obj[0]), float(obj[1]), float(obj[2]) + box["dims"][2] / 2]; return {"box": box}


def _yaw_of(quat_wxyz):
    w, x, y, z = quat_wxyz; return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _obj_now(ep, o):
    """The scene object dict with its CURRENT simulated pose (later stages start where physics left the cup)."""
    p = T.body_pose(ep.obj_path); o2 = json.loads(json.dumps(o, default=list))
    o2["pos"] = [float(v) for v in p["pos"]]; o2["yaw_deg"] = float(_yaw_of(p["quat"])); return o2


# Approach direction into the brew recess = a * (into the machine) + b * (lateral, from the arm's side). Straight in
# (b = 0) is blocked by the portafilter handle (#60 check_station_reach: 18.8 mm short); #60 reached the cup pose with
# (0.8, 0.6) to 6.0 mm. The planner picks the first mix whose grasp, carry and slide are all plannable.
SPOUT_MIXES = W.SPOUT_MIXES
SPOUT_SLIDE_M = 0.13


def _spout_dir(side, goal_xy, mix):
    return W.spout_approach_dir(geo["machine"], geo["arm_bases"][side], goal_xy, mix)


def _tool_axis(cand):
    return np.array([math.cos(cand["yaw"]), math.sin(cand["yaw"]), 0.0])


def run_to_spout(ep, o=None, goal=None, side=None):
    """Side-grasp the cup on the table with the tool axis along a DIAGONAL approach into the brew recess, carry it to
    13 cm before the slot along that axis, slide in under the spout, set it on the drip tray, release and back out
    along the same axis (the fingers withdraw around the cup)."""
    sc = ep.sc; goal = goal or sc["goal"]; o = o or sc["objects"][0]; side = side or goal.get("arm") or "left"; other = "right" if side == "left" else "left"
    osph = pl.spheres(side=other, q=ep.q(other).tolist())
    obs = W.static_obstacles(geo) + W.fixture_obstacles(sc) + [W.object_box(x) for x in sc["objects"] if x["id"] != o["id"]]
    spot = np.array([goal["xy"][0], goal["xy"][1], goal["z_base"] + SPOUT_DROP_M]); lift = 0.05; tried = []
    for mix in SPOUT_MIXES:
        d = _spout_dir(side, goal["xy"], mix); theta = math.atan2(d[1], d[0])

        def accept(r, cand, mix=mix):
            """Before moving: is carry -> pre-slot -> slide-in plannable from the end of this grasp's lift?"""
            dt = _tool_axis(cand); off = np.asarray(cand["pos"], float) - np.asarray(o["pos"], float)
            ins = spot + off; pre = ins - SPOUT_SLIDE_M * dt
            box = W.object_box(o, name="carried"); box["pos"][2] += lift
            q0 = r["lift"]["q"][-1]
            r2 = pl.plan_pose(side=side, q_start=list(q0), goal={"pos": pre.tolist(), "quat": cand["quat"]}, obstacles=obs, other_spheres=osph, attach={"box": box})
            if not r2.get("success"):
                return False, f"precheck carry {mix}: " + str(r2.get("status") or r2.get("error"))
            r3 = pl.plan_waypoints(side=side, q_start=list(r2["traj"]["q"][-1]), waypoints=[{"pos": ins.tolist(), "quat": cand["quat"]}], obstacles=obs, other_spheres=osph, attach={"box": box})
            if not r3.get("success"):
                return False, f"precheck slide {mix}: " + str(r3.get("status") or r3.get("error"))
            return True, None
        ep.phase = "grasp_plan"
        cand, err = _side_pick(ep, side, o, theta, lift, osph, approach=0.07, spread=(0, -10, 10), accept=accept)
        tried.append({"mix": mix, "error": err})
        if cand is not None:
            break
        if err and err.startswith("grasp slipped"):
            return {"ok": False, "failure": err, "arm": side, "mix_tried": tried}
    if cand is None:
        return {"ok": False, "failure": "no plannable diagonal approach: " + "; ".join(str(t["error"]) for t in tried), "arm": side, "mix_tried": tried}
    gq = cand["quat"]; dt = _tool_axis(cand)
    tcp, _ = _tcp(ep, side); off = tcp - np.asarray(T.body_pose(ep.obj_path)["pos"])
    ins = spot + off; pre = ins - SPOUT_SLIDE_M * dt
    ep.phase = "carry"
    r2 = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": pre.tolist(), "quat": gq}, obstacles=obs, other_spheres=osph, attach=_carry_box(ep, o))
    if not r2.get("success"):
        return {"ok": False, "failure": "plan carry: " + str(r2.get("status") or r2.get("error")), "arm": side, "mix": mix}
    ep.follow(side, r2["traj"], C.GRIPPER_CLOSED)
    ep.phase = "slide_in"
    r3 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": ins.tolist(), "quat": gq}], obstacles=obs, other_spheres=osph, attach=_carry_box(ep, o))
    if not r3.get("success"):
        return {"ok": False, "failure": "plan slide in: " + str(r3.get("status") or r3.get("error")), "arm": side, "mix": mix}
    ep.follow(side, r3["traj"], C.GRIPPER_CLOSED)
    tcp_in, _ = _tcp(ep, side)
    ep.phase = "lower"
    low = ins - np.array([0.0, 0.0, SPOUT_DROP_M - SPOUT_RELEASE_M])
    r3b = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": low.tolist(), "quat": gq}], obstacles=W.static_obstacles(geo), other_spheres=osph)
    if r3b.get("success"):
        ep.follow(side, r3b["traj"], C.GRIPPER_CLOSED)
    tcp_low, _ = _tcp(ep, side)
    ep.phase = "release"; ep.grip(side, C.GRIPPER_OPEN, 0.6)
    ep.phase = "slide_out"
    tcp, _ = _tcp(ep, side)
    r4 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (tcp - SPOUT_SLIDE_M * dt).tolist(), "quat": gq}], obstacles=obs, other_spheres=osph)
    if r4.get("success"):
        ep.follow(side, r4["traj"], C.GRIPPER_OPEN)
    ep.phase = "settle"; ep.step(int(0.8 * PHYS_HZ))
    s = cfg["tasks"]["cup_place"]["success"]
    chk = success.placed(ep.track[-12:], goal["xy"], goal["z_base"], s["pos_tol_m"], s["upright_tol_deg"], s["stable_s"], ep.grip_closed[-12:], REC_HZ)
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(dt, -np.r_[_machine_dir()[:2], 0.0]))))))
    return {"ok": bool(chk["ok"]), "failure": chk.get("reason"), "check": chk, "arm": side, "slide_out_planned": bool(r4.get("success")),
            "approach": {"mix": list(mix), "tool_axis_xy": [round(float(v), 3) for v in dt[:2]], "angle_from_straight_in_deg": round(ang, 1),
                         "tcp_minus_commanded_insert_mm": [round(float(v) * 1000, 1) for v in (np.asarray(tcp_in) - ins)],
                         "lower_planned": bool(r3b.get("success")), "tcp_minus_commanded_lower_mm": [round(float(v) * 1000, 1) for v in (np.asarray(tcp_low) - low)]}, "mix_tried": tried}


def run_from_spout(ep, o=None, goal=None, side=None):
    """Reach into the recess along the diagonal axis, side-grasp, lift 20 mm off the drip tray, slide out along the
    tool axis, carry to the goal (handover spot), set the cup down, release and back away along the tool axis."""
    sc = ep.sc; goal = goal or sc["goal"]; o = o or sc["objects"][0]; side = side or goal.get("arm") or "left"; other = "right" if side == "left" else "left"
    osph = pl.spheres(side=other, q=ep.q(other).tolist())
    obs = W.static_obstacles(geo) + W.fixture_obstacles(sc) + [W.object_box(x) for x in sc["objects"] if x["id"] != o["id"]]; tried = []; lift = SPOUT_LIFT_M
    for mix in SPOUT_MIXES:
        d = _spout_dir(side, o["pos"][:2], mix); theta = math.atan2(d[1], d[0])

        def accept(r, cand, mix=mix):
            dt = _tool_axis(cand); q0 = r["lift"]["q"][-1]
            tcp0 = np.asarray(cand["pos"], float) + np.array([0, 0, lift])
            box = W.object_box(o, name="carried"); box["pos"][2] += lift
            r2 = pl.plan_waypoints(side=side, q_start=list(q0), waypoints=[{"pos": (tcp0 - 0.14 * dt).tolist(), "quat": cand["quat"]}], obstacles=obs, other_spheres=osph, attach={"box": box})
            return (True, None) if r2.get("success") else (False, f"precheck slide out {mix}: " + str(r2.get("status") or r2.get("error")))
        ep.phase = "grasp_plan"
        cand, err = _side_pick(ep, side, o, theta, lift, osph, approach=SPOUT_SLIDE_M, spread=(0, -10, 10), accept=accept)
        tried.append({"mix": mix, "error": err})
        if cand is not None:
            break
        if err and err.startswith("grasp slipped"):
            return {"ok": False, "failure": err, "arm": side, "mix_tried": tried}
    if cand is None:
        return {"ok": False, "failure": "no plannable diagonal reach-in: " + "; ".join(str(t["error"]) for t in tried), "arm": side, "mix_tried": tried}
    gq = cand["quat"]; dt = _tool_axis(cand)
    tcp, _ = _tcp(ep, side)
    ep.phase = "slide_out"
    r2 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (tcp - 0.14 * dt).tolist(), "quat": gq}], obstacles=obs, other_spheres=osph, attach=_carry_box(ep, o))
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
    ep.phase = "retreat"
    r5 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (tcp - 0.10 * dt).tolist(), "quat": gq}], obstacles=W.static_obstacles(geo), other_spheres=osph)
    if r5.get("success"):
        ep.follow(side, r5["traj"], C.GRIPPER_OPEN)
    ep.phase = "settle"; ep.step(int(0.8 * PHYS_HZ))
    s = cfg["tasks"]["cup_place"]["success"]
    chk = success.placed(ep.track[-12:], goal["xy"], goal["z_base"], s["pos_tol_m"], s["upright_tol_deg"], s["stable_s"], ep.grip_closed[-12:], REC_HZ)
    return {"ok": bool(chk["ok"]), "failure": chk.get("reason"), "check": chk, "arm": side, "retreat_planned": bool(r5.get("success")), "mix": list(mix), "mix_tried": tried}


def run_make_coffee(ep):
    """Serving chain in ONE recorded episode (privileged scripted expert):
    arm A table -> under the spout (diagonal) -> press one_cup -> wait for the brew -> spout -> handover spot,
    then (--then-tray) arm B handover spot -> tray. Each stage has its own success check; the episode succeeds only if
    every stage does. A failed stage stops the chain."""
    sc, goal = ep.sc, ep.sc["goal"]; a_arm = goal.get("arm") or "left"; b_arm = "right" if a_arm == "left" else "left"
    o0 = sc["objects"][0]; spout = {"type": "place", "xy": goal["spout"]["xy"], "z_base": goal["spout"]["z_base"], "arm": a_arm}
    stages = []

    def done(ok, failure=None):
        return {"ok": ok, "failure": failure, "arm": a_arm, "stages": stages, "chain": goal.get("chain"), "then_tray": bool(a.then_tray)}
    r = run_to_spout(ep, o=o0, goal=spout, side=a_arm); r["stage"] = "to_spout"; stages.append(r)
    if not r["ok"]:
        return done(False, "to_spout: " + str(r.get("failure")))
    if "press_one_cup" in (goal.get("chain") or []):
        r = run_press(ep, button="one_cup", expect={"brewing": "one_cup"}, side=a_arm); r["stage"] = "press_one_cup"; stages.append(r)
        if not r["ok"]:
            return done(False, "press_one_cup: " + str(r.get("failure")))
        if "wait_brew" in goal["chain"]:
            ep.phase = "wait_brew"; t_end = ep.panel.state.t_busy_until; n = 0
            while ep.panel.state.brewing and n < int(40 * PHYS_HZ):
                ep.step(SUB); n += SUB
            stages.append({"stage": "wait_brew", "ok": not ep.panel.state.brewing, "waited_sim_s": round(n / PHYS_HZ, 2), "t_busy_until": t_end,
                           "note": "machine state model only; no liquid is simulated"})
    r = run_from_spout(ep, o=_obj_now(ep, o0), goal={"type": "place", "xy": goal["xy"], "z_base": goal["z_base"]}, side=a_arm)
    r["stage"] = "to_handover"; stages.append(r)
    if not r["ok"]:
        return done(False, "to_handover: " + str(r.get("failure")))
    if a.then_tray:
        t = sc["fixtures"]["tray"]
        tray_goal = {"type": "place", "xy": [float(t["pos"][0]), float(t["pos"][1])], "z_base": float(t["pos"][2]) + randomize.TRAY_BASE_M, "arm": b_arm}
        r = run_pick_place(ep, o=_obj_now(ep, o0), goal=tray_goal, side=b_arm); r["stage"] = "handover_to_tray"; stages.append(r)
        if not r["ok"]:
            return done(False, "handover_to_tray: " + str(r.get("failure")))
    return done(True)


def run_expert(ep):
    v = ep.job.variant; task = ep.job.task
    if task == "press_button":
        return run_press(ep)
    if task == "cup_place" and v == "table_to_spout":
        return run_to_spout(ep)
    if task == "cup_place" and v == "spout_to_handover":
        return run_from_spout(ep)
    if task == "cup_place" and v == "make_coffee":
        return run_make_coffee(ep)
    return run_pick_place(ep)


summary = []
for job in jobs:
    for att in range(a.max_attempts):
        j = config.Job(job.task, job.variant, job.index, job.split, attempt=att)
        sc = S.sample(j)
        if "error" in sc:
            summary.append({"episode": j.name, "ok": False, "failure": "sampler: " + sc["error"], "recorded": False}); continue
        tl.stop(); app.update()
        T.reset(sc, {n: rg.path for n, rg in rigs.items()}, rig_nominal)
        tl.play(); app.update(); app.update()
        meta = {"source": "sim/isaac-6/curobo-expert", "robot": "xarm7_bimanual", "record_hz": REC_HZ, "calibration_id": "sim-nominal",
                "arms": {s: {"base": geo["arm_bases"][s], "gripper": "xarm_gripper"} for s in arms},
                "cameras": {n: {"K_color": RIG_K["color"], "K_depth": RIG_K["depth"], "size": [848, 480]} for n in rigs},
                "task": j.task, "variant": j.variant, "index": j.index, "attempt": att, "split": j.split, "seed": j.seed,
                "instruction": sc["instruction"], "scene": sc, "expert": "curobo-0.9.0 plan_grasp/plan_pose/plan_waypoints",
                "physics_hz": PHYS_HZ, "machine_pose": geo["machine"], "machine_override": geo.get("machine_override", False), "station": randomize.setup_fingerprint(), "render_lag_frames": "unmeasured (explicit render after each physics step at record time)",
                "target_source": "privileged", "collision_world_source": "authored_mesh_boxes", "expert_type": "curobo_scripted",
                "excluded_from_training": True, "purpose": "pilot (privileged scripted expert; not a deployment input)"}
        if j.variant == "make_coffee" and a.then_tray:
            meta["chain_extension"] = "arm B handover_spot -> tray appended in the same episode (serving workflow); instruction unchanged"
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
        res.update({"episode": j.name, "attempt": att, "sim_s": round(ep.k / PHYS_HZ, 2), "wall_s": round(time.time() - t0, 1), "frames": len(ep.track), "recorded": w is not None})
        if w is not None:
            man = w.close("success" if res["ok"] else "failure", success=res["ok"], failure_mode=res.get("failure"), notes=json.dumps({k: v for k, v in res.items() if k != "trace"}, default=str)[:2000])
            res["bytes"] = man["total_bytes"]
        print("EPISODE", json.dumps(res, default=str)[:1500], flush=True); summary.append(res)
        if res["ok"]:
            break
(OUT / f"summary_{a.task}_{a.variant.replace(',', '+')}_{a.indices}.json").write_text(json.dumps(summary, indent=1, default=str))
print("COLLECT_DONE", json.dumps({"attempts": len(summary), "ok": sum(1 for s in summary if s.get("ok"))}), flush=True)
tl.stop(); app.close() if False else os._exit(0)
