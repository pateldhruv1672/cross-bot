"""Reachability of the coffee station targets with the repo's xArm-7 controller (controller.ArmController, DLS on the
PhysX Jacobian) in the scene.py work cell plus the coffee machine and the TARION stand as static colliders.

    ./isaac.sh tools/envs/check_station_reach.py [--headless]       (Spark)   or   C:/isaac-sim/python.bat ... (laptop)
For every target and each arm: pre-pose 0.10 m back along the approach, then the target, 360 controller updates each.
The parallel gripper is symmetric, so four rolls about the approach axis (0/90/180/270 deg) are tried from the home pose
and the best is kept (a mirrored arm needs the mirrored roll; DLS alone does not find it from home).
A target counts as reached when the TCP is within 10 mm and 5 deg. Physics is live, so the machine and the stand
block the arm (a target behind an obstacle is reported as not reached). Report: runs/reach_station/report.json
"""
import argparse, json, math, sys, time, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--headless", action="store_true")
ap.add_argument("--updates", type=int, default=360)
ap.add_argument("--machine", default="", help="override station-local machine pose x,y,facing_deg (nearest-pose search)")
a, _ = ap.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless, "width": 1600, "height": 900})
import numpy as np, omni.usd, omni.timeline
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "envs"))
out = ROOT / "runs" / "reach_station"; out.mkdir(parents=True, exist_ok=True)
report = {"criterion": "pos_err <= 10 mm and rot_err <= 5 deg after the controller settles"}
POS_TOL, ROT_TOL = 0.010, 5.0


def q_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def approach_quat(direction, roll_deg):
    """Gripper approach axis (+z of the gripper base) along `direction` ('down' or a horizontal world vector), rolled."""
    import controller as C
    if direction == "down":
        return C.down_quat(math.radians(roll_deg))
    d = np.asarray(direction, float); d /= np.linalg.norm(d)
    yaw = math.atan2(d[1], d[0]) - math.pi / 2               # rotate +y onto d
    q_app = np.array([math.cos(-math.pi / 4), math.sin(-math.pi / 4), 0, 0])     # gripper z -> world +y
    q_roll = np.array([math.cos(math.radians(roll_deg) / 2), 0, math.sin(math.radians(roll_deg) / 2), 0])   # about world +y
    q_yaw = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    return q_mul(q_yaw, q_mul(q_roll, q_app))


try:
    import scene, controller as C
    import build_coffee_lab as bcl, coffee_station as cs, coffee_layout as cl
    stage = omni.usd.get_context().get_stage()
    arms = scene.build(stage); scene.add_wrist_hardware(stage)
    mats = {k: bcl._material(stage, k, c, 0.4) for k, c in (("silver", (0.74, 0.75, 0.77)), ("black", (0.03, 0.03, 0.035)),
                                                           ("darkgrey", (0.16, 0.16, 0.17)), ("stand", (0.05, 0.05, 0.055)))}
    lay = cl.load()
    top = float(scene.SETUP["table"]["top_height"])
    mach = dict(next(i for i in lay["xarm_station"]["items"] if i["semantic"] == "coffee_machine"))
    if a.machine:
        mx, my, mf = map(float, a.machine.split(","))
        mach.update(pos=[mx, my], facing=mf)
    report["machine"] = {"pos": mach["pos"], "facing": mach["facing"]}
    out = out / (a.machine.replace(",", "_") if a.machine else "layout"); out.mkdir(parents=True, exist_ok=True)
    from pxr import UsdGeom, Gf
    holder = UsdGeom.Xform.Define(stage, "/World/Magnifica")
    asset_yaw = float(mach["facing"]) - float(lay["assets"][mach["asset"]]["front_yaw"])
    bcl._xf(holder, (mach["pos"][0], mach["pos"][1], top), asset_yaw)
    cs.build_magnifica(stage, "/World/Magnifica/asset", mats)
    sp = cs.build_stand(stage, "/World/BirdEyeStand", scene.SETUP, mats)
    f = cs.magnifica_features((mach["pos"][0], mach["pos"][1], top), float(mach["facing"]))
    items = {i["id"]: i for i in lay["xarm_station"]["items"]}
    tray = np.array(items["tray"]["pos"]); m1 = np.array(items["mug_1"]["pos"]); m2 = np.array(items["mug_2"]["pos"])
    hs = np.array(lay["xarm_station"]["handover_spot"]["pos"])
    front = -np.array([math.cos(math.radians(mach["facing"])), math.sin(math.radians(mach["facing"]))])   # into the machine
    cup_mid = 0.05                                                            # grasp height on a 0.10 m paper cup
    targets = {
        "cup_under_spout": {"pos": [f["cup_place"][0], f["cup_place"][1], f["cup_place"][2] + cup_mid], "approach": front.tolist(), "rolls": [0, 90, 180, 270]},
        "cup_under_spout_diag": {"pos": [f["cup_place"][0], f["cup_place"][1], f["cup_place"][2] + cup_mid],
                                 "approach": (front * 0.8 + np.array([0.0, -0.6])).tolist(), "rolls": [0, 90, 180, 270]},
        **{f"button_{lab}": {"pos": [f["buttons"][lab][0], f["buttons"][lab][1], f["buttons"][lab][2] + 0.012], "approach": "down", "rolls": [0, 90, 180, 270]}
           for lab in ("power", "one_cup", "two_cups", "ground_coffee")},
        "tray_cup_slot": {"pos": [tray[0], tray[1], top + 0.015 + cup_mid], "approach": "down", "rolls": [0, 90, 180, 270]},
        "handover_spot_place_pick": {"pos": [hs[0], hs[1], top + cup_mid], "approach": "down", "rolls": [0, 90, 180, 270]},
        "mug_1_pick": {"pos": [m1[0], m1[1], top + 0.045], "approach": "down", "rolls": [0, 90, 180, 270]},
        "mug_2_pick": {"pos": [m2[0], m2[1], top + 0.045], "approach": "down", "rolls": [0, 90, 180, 270]},
    }
    report["targets"] = targets
    report["stand"] = sp
    from isaacsim.core.experimental.prims import Articulation, XformPrim
    if not a.headless:
        from isaacsim.core.utils.viewports import set_camera_view
        set_camera_view(eye=[0.0, -1.7, 1.75], target=[0.0, 0.1, 1.0])
    tl = omni.timeline.get_timeline_interface(); tl.play()
    for _ in range(10): app.update()
    ctl = {s: C.ArmController(Articulation(p), XformPrim(f"{p}/gripper/xarm_gripper_base_link")) for s, p in arms.items()}
    home = {s: ctl[s].q()[ctl[s].arm_idx].copy() for s in ctl}
    res = {}
    t0 = time.monotonic()
    for name, tg in targets.items():
        res[name] = {}
        for s in ctl:
            best = None
            for roll in tg["rolls"]:
                # back to home between attempts so attempts are independent
                for _ in range(120):
                    ctl[s].apply(home[s], C.GRIPPER_OPEN); app.update()
                q = approach_quat(tg["approach"], roll)
                p = np.array(tg["pos"], float)
                ap_dir = np.array([0, 0, -1.0]) if tg["approach"] == "down" else np.r_[np.asarray(tg["approach"], float), 0.0]
                pre = p - ap_dir * 0.10
                ctl[s].grip_cmd = C.GRIPPER_OPEN
                for _ in range(a.updates):
                    _, e_pre, r_pre = ctl[s].step(pre, q); app.update()
                ctl[s].grip_cmd = C.GRIPPER_CLOSED if "button" in name else C.GRIPPER_OPEN
                for _ in range(a.updates):
                    _, e, r = ctl[s].step(p, q); app.update()
                rec = {"roll_deg": roll, "pos_err_mm": round(1000 * float(e), 1), "rot_err_deg": round(math.degrees(float(r)), 2),
                       "pre_pos_err_mm": round(1000 * float(e_pre), 1), "q_deg": np.degrees(ctl[s].q()[ctl[s].arm_idx]).round(1).tolist()}
                rec["reached"] = bool(e <= POS_TOL and math.degrees(r) <= ROT_TOL)
                if name.startswith("button_") and rec["reached"]:   # press: drive the closed fingertips 16 mm lower
                    lab = name[len("button_"):]
                    for _ in range(a.updates):
                        ctl[s].step(p - np.array([0, 0, 0.016]), q); app.update()
                    dz, pressed = cs.button_states(stage, "/World/Magnifica/asset")[lab]
                    rec["press"] = {"displacement_mm": round(1000 * dz, 2), "pressed": bool(pressed)}
                    for _ in range(a.updates // 2):
                        ctl[s].step(p, q); app.update()
                    rec["press"]["released_mm"] = round(1000 * cs.button_states(stage, "/World/Magnifica/asset")[lab][0], 2)
                if best is None or (rec["reached"], -rec["pos_err_mm"]) > (best["reached"], -best["pos_err_mm"]):
                    best = rec
            res[name][s] = best
            print("[reach]", name, s, best, flush=True)
    report["results"] = res
    report["summary"] = {n: {s: v["reached"] for s, v in r.items()} for n, r in res.items()}
    report["wall_s"] = round(time.monotonic() - t0, 1)
except BaseException:
    report["exception"] = traceback.format_exc(); traceback.print_exc()
finally:
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print("REACH_DONE", json.dumps(report.get("summary")), flush=True)
    app.close()
