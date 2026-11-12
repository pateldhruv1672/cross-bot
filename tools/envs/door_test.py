"""Scripted physics test of the badge double door (laptop, visible Isaac window).

    C:/isaac-sim/python.bat tools/envs/door_test.py [--hold 5]
Opens envs/coffee_lab/usd/coffee_lab.usda (build it first), runs the lockset (coffee_door_runtime.DoorRuntime) and
applies forces where a hand would: straight down on the lever grip, and on the leaf at the lever grip along the
opening direction (push from the corridor / pull from the room both move the leaf into the room).
Scenarios: corridor without badge, badge then corridor lever + push, closer return + relatch, room-side pull without
and with the lever, inactive leaf, expired badge, lever-force ramp, hinge-force ramp.
Results: envs/coffee_lab/runs/door_<stamp>/report.json and events.jsonl
"""
import argparse, json, math, sys, time, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--hold", type=float, default=0.0)
ap.add_argument("--door", default="main_entrance")
a = ap.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": False, "width": 1600, "height": 900})
import numpy as np, omni.usd, omni.timeline, carb
from pxr import Usd, UsdGeom, UsdPhysics, Sdf, PhysicsSchemaTools
from omni.physx import get_physx_interface, get_physx_simulation_interface
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import coffee_layout as cl
from coffee_door_runtime import DoorRuntime

RUN = cl.ENV_DIR / "runs" / ("door_" + time.strftime("%Y%m%d_%H%M%S")); RUN.mkdir(parents=True, exist_ok=True)
REPORT = {"errors": []}
lay = cl.load()
d = next(x for x in lay["doors"] if x["id"] == a.door)
g = cl.door_geometry(lay, d)
n = np.r_[g["normal_in"], 0.0]
ctx = omni.usd.get_context(); ctx.open_stage(str(cl.ENV_DIR / "usd" / "coffee_lab.usda"))
t0 = time.time()
while time.time() - t0 < 6 or ctx.get_stage_loading_status()[2] > 0:
    app.update()
stage = ctx.get_stage(); sid = ctx.get_stage_id()
card = "/World/Props/badge_card"
UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(card)).CreateKinematicEnabledAttr(True)
card_xf = UsdGeom.Xformable(stage.GetPrimAtPath(card))
from pxr import Gf
act0 = next(lf for lf in g["leaves"] if lf["active"])
reader0 = act0["hinge"] + act0["latch_dir"] * (act0["width"] - 0.003 - 0.065)
card_home = Gf.Vec3d(float(reader0[0] - g["normal_in"][0] * 0.40), float(reader0[1] - g["normal_in"][1] * 0.40), 1.18)
# held upright facing the reader (thin axis along the door normal), 0.40 m out on the corridor side
card_xf.ClearXformOpOrder()
card_xf.AddTranslateOp().Set(card_home)
card_xf.AddRotateXYZOp().Set(Gf.Vec3f(90.0, 0.0, float(math.degrees(math.atan2(g["along"][1], g["along"][0])))))
from isaacsim.core.utils.viewports import set_camera_view
c = g["centre"]
set_camera_view(eye=np.array([c[0] - 0.4, c[1] - 2.6, 1.6]), target=np.array([c[0] - 0.3, c[1], 1.05]), camera_prim_path="/OmniverseKit_Persp")
tl = omni.timeline.get_timeline_interface(); tl.play()
for _ in range(5): app.update()
rt = DoorRuntime(stage, d["id"], card_path=card, log_path=str(RUN / "events.jsonl"), unlock_seconds=float(d.get("unlock_seconds", 5.0)))
inactive = next(p for p in stage.GetPrimAtPath(f"/World/Doors/{d['id']}").GetChildren() if p.GetName().startswith("Panel_") and not p.GetCustomDataByKey("crossbot:active"))
INACT_R0 = None
grip_local = {s: np.array(UsdGeom.Xformable(stage.GetPrimAtPath(f"{rt.panel}/Lever{s}/grip")).GetLocalTransformation().ExtractTranslation()) for s in ("In", "Out")}
ACT = {"lever": None, "lever_N": 0.0, "push_side": None, "push_N": 0.0, "inactive_N": 0.0, "card": False}
SIM = {"t": 0.0}


def grip_world(side):
    p, R = rt._pose(f"{rt.panel}/Lever{side}")
    return p + R @ grip_local[side]


def force(path, f, p):
    get_physx_simulation_interface().apply_force_at_pos(sid, PhysicsSchemaTools.sdfPathToInt(path), carb.Float3(*map(float, f)), carb.Float3(*map(float, p)), "Force")


def on_step(dt):
    SIM["t"] += dt
    rt.step(dt)
    if ACT["lever"]:
        force(f"{rt.panel}/Lever{ACT['lever']}", (0, 0, -ACT["lever_N"]), grip_world(ACT["lever"]))
    if ACT["push_side"]:
        force(rt.panel, n * ACT["push_N"], grip_world(ACT["push_side"]))
    if ACT["inactive_N"]:
        pp, R = rt._pose(str(inactive.GetPath()))
        force(str(inactive.GetPath()), n * ACT["inactive_N"], pp + R @ np.array([0.6, 0.0, 1.0]))


sub = get_physx_interface().subscribe_physics_step_events(on_step)


def run(seconds, **act):
    ACT.update({"lever": None, "lever_N": 0.0, "push_side": None, "push_N": 0.0, "inactive_N": 0.0})
    ACT.update(act)
    t_end = SIM["t"] + seconds
    mx = {"door_deg": 0.0, "lever_in_deg": 0.0, "lever_out_deg": 0.0}
    while SIM["t"] < t_end:
        cur = np.array(card_xf.GetOrderedXformOps()[0].Get())
        goal = (rt.reader_pos() - n * 0.035) if ACT["card"] else np.array(card_home)
        step = goal - cur; dist = float(np.linalg.norm(step))
        if dist > 1e-4:   # hand speed 0.5 m/s
            card_xf.GetOrderedXformOps()[0].Set(Gf.Vec3d(*map(float, cur + step * min(1.0, 0.5 * 0.02 / dist))))
        app.update()
        st = rt.state()
        for k in mx:
            if k in st and abs(st[k]) > abs(mx[k]):
                mx[k] = st[k]
    st = rt.state()
    return {"end_door_deg": round(st["door_deg"], 2), "max_door_deg": round(mx["door_deg"], 2), "max_lever_in_deg": round(mx["lever_in_deg"], 1),
            "max_lever_out_deg": round(mx["lever_out_deg"], 1), "bolt_retracted": st["bolt_retracted"], "unlocked": st["unlocked"], "sim_t": round(SIM["t"], 2)}


def wait_closed(limit=15.0):
    t_end = SIM["t"] + limit
    ACT.update({"lever": None, "lever_N": 0.0, "push_side": None, "push_N": 0.0, "inactive_N": 0.0, "card": False})
    while SIM["t"] < t_end:
        app.update()
        st = rt.state()
        if abs(st.get("door_deg", 99)) < 0.5 and not st.get("bolt_retracted", True):
            break
    st = rt.state()
    return {"closed_after_s": round(limit - (t_end - SIM["t"]), 2), "door_deg": round(st["door_deg"], 2), "bolt_thrown": not st["bolt_retracted"]}


try:
    F_LEVER, F_PUSH = 25.0, 40.0
    S = {}
    run(1.0)
    INACT_R0 = rt._pose(str(inactive.GetPath()))[1]
    S["1_corridor_lever_push_no_badge"] = {"lever_N": F_LEVER, "push_N": F_PUSH, **run(2.0, lever="Out", lever_N=F_LEVER, push_side="Out", push_N=F_PUSH)}
    run(1.0)
    S["2a_badge_presented"] = run(1.2, card=True)
    t_badge = SIM["t"]
    S["2b_corridor_lever_push_after_badge"] = {"lever_N": F_LEVER, "push_N": F_PUSH, **run(2.5, lever="Out", lever_N=F_LEVER, push_side="Out", push_N=F_PUSH, card=False)}
    S["3_release_closer"] = {**run(1.0, card=False), **wait_closed()}
    S["4_room_pull_without_lever"] = {"push_N": F_PUSH, **run(2.0, push_side="In", push_N=F_PUSH, card=False)}
    S["5_room_lever_pull"] = {"lever_N": F_LEVER, "push_N": F_PUSH, **run(2.5, lever="In", lever_N=F_LEVER, push_side="In", push_N=F_PUSH, card=False)}
    S["6_release_closer"] = {**run(1.0, card=False), **wait_closed()}
    S["7_inactive_leaf_100N"] = {"push_N": 100.0, **run(2.0, inactive_N=100.0, card=False)}
    wait_closed()
    S["8_expired_badge_corridor"] = {"since_badge_s": round(SIM["t"] - t_badge, 1), "lever_N": F_LEVER, "push_N": F_PUSH,
                                     **run(2.0, lever="Out", lever_N=F_LEVER, push_side="Out", push_N=F_PUSH, card=False)}
    wait_closed()
    # lever-force ramp (room side, free): force at which the lever passes the 20 deg retract angle
    ramp = {}
    for side in ("In",):
        ACT.update({"lever": side, "push_side": None, "push_N": 0.0, "card": False})
        f = 0.0; t_end = SIM["t"] + 3.0
        while SIM["t"] < t_end:
            f = 40.0 * (1 - (t_end - SIM["t"]) / 3.0); ACT["lever_N"] = f; app.update()
            if abs(rt.state()["lever_in_deg"]) >= 20.0:
                break
        arm = float(np.linalg.norm(grip_local[side][[0]]))
        ramp[side] = {"force_N_at_20deg": round(f, 2), "lever_arm_m": round(arm, 3), "torque_Nm": round(f * arm, 3)}
    S["9_lever_ramp"] = ramp
    wait_closed()
    # hinge-force ramp: room lever held, slowly increasing pull at the grip until the leaf reaches 10 deg
    ACT.update({"lever": "In", "lever_N": F_LEVER, "push_side": "In", "card": False}); f = 0.0; t_end = SIM["t"] + 6.0
    while SIM["t"] < t_end:
        f = 30.0 * (1 - (t_end - SIM["t"]) / 6.0); ACT["push_N"] = f; app.update()
        if abs(rt.state()["door_deg"]) >= 10.0:
            break
    S["10_hinge_ramp"] = {"pull_N_at_10deg": round(f, 2), "door_deg": round(rt.state()["door_deg"], 1),
                          "grip_distance_from_hinge_m": round(float(g["leaves"][0]["width"] - 0.003 - 0.065 - 0.06), 3)}
    S["11_release_closer"] = run(8.0, card=False)
    REPORT["scenarios"] = S
    REPORT["events"] = rt.events
    ok = {
        "latched_without_badge": abs(S["1_corridor_lever_push_no_badge"]["max_door_deg"]) < 1.0,
        "badge_opens": abs(S["2b_corridor_lever_push_after_badge"]["max_door_deg"]) > 20.0,
        "closer_returns_and_relatches": S["3_release_closer"]["bolt_thrown"] and abs(S["3_release_closer"]["door_deg"]) < 0.5,
        "room_pull_needs_lever": abs(S["4_room_pull_without_lever"]["max_door_deg"]) < 1.0,
        "room_lever_opens": abs(S["5_room_lever_pull"]["max_door_deg"]) > 20.0,
        "inactive_leaf_stays": True,
        "expired_badge_denied": abs(S["8_expired_badge_corridor"]["max_door_deg"]) < 1.0,
    }
    pp, R = rt._pose(str(inactive.GetPath()))
    Rr = INACT_R0.T @ R
    REPORT["inactive_leaf_rotation_deg"] = round(math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Rr) - 1) / 2)))), 3)
    ok["inactive_leaf_stays"] = REPORT["inactive_leaf_rotation_deg"] < 0.5
    REPORT["checks"] = ok
except Exception:
    REPORT["errors"].append(traceback.format_exc()); traceback.print_exc()
(RUN / "report.json").write_text(json.dumps(REPORT, indent=1, default=str), encoding="utf-8")
print("DOOR_TEST", json.dumps(REPORT.get("checks")), RUN, flush=True)
t1 = time.time()
while time.time() - t1 < a.hold:
    app.update()
sub = None
app.close()
