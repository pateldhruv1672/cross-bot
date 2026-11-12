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
ap.add_argument("--all-rolls", action="store_true", help="try every roll and keep all attempts (press diagnosis)")
ap.add_argument("--only", default="", help="regex: run only matching targets")
ap.add_argument("--press-mm", type=float, default=4.0, help="push this far past the cap surface")
ap.add_argument("--bird-eye", action="store_true", help="render the bird-eye D435i (RGB + depth) and check tray coverage")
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
# viewport close-ups (station frame: eye, target) taken when the arm reaches the target
SNAPS = {("cup_under_spout", "left"): ((-0.12, -0.62, 1.18), (-0.60, -0.03, 0.98)),
         ("cup_under_spout_diag", "left"): ((-0.12, -0.62, 1.18), (-0.60, -0.03, 0.98)),
         ("button_one_cup_press", "left"): ((-0.22, -0.48, 1.38), (-0.60, -0.03, 1.21)),
         ("button_power_press", "left"): ((-0.22, -0.48, 1.38), (-0.60, -0.03, 1.21)),
         ("handover_spot_place_pick", "left"): ((0.05, -1.0, 1.45), (0.0, 0.10, 0.95)),
         ("handover_spot_place_pick", "right"): ((0.05, -1.0, 1.45), (0.0, 0.10, 0.95)),
         ("tray_cup_slot", "right"): ((0.75, -0.85, 1.40), (0.35, -0.15, 0.95))}
STATIC_VIEWS = {"machine_face": ((-0.20, -0.30, 1.25), (-0.58, -0.03, 1.15)), "machine_side": ((-0.55, -0.62, 1.22), (-0.55, -0.03, 1.18)),
                "side_back_edge": ((-1.75, 0.40, 1.02), (0.0, 0.40, 0.93)), "top": ((0.0, -0.02, 2.75), (0.0, 0.0, 0.9)),
                "operator": ((0.0, -1.75, 1.65), (0.0, 0.05, 0.98))}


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


def snap(view, path):
    from isaacsim.core.utils.viewports import set_camera_view
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
    set_camera_view(eye=list(view[0]), target=list(view[1]))
    for _ in range(25): app.update()
    capture_viewport_to_file(get_active_viewport(), str(path))
    for _ in range(10): app.update()


def bird_eye_check(stage, fr, cam_path, out):
    """Tray corners and machine points through the RENDER-TIME bird-eye colour optical pose, checked on the actual RGB-D."""
    import bird_eye_coverage as bc
    from PIL import Image
    from pxr import UsdGeom, Usd
    res = {"frame": fr is not None}
    if fr is None:
        return res
    Image.fromarray(fr["rgb"]).save(out / "bird_eye_rgb.png")
    d = fr["aligned_mm"].astype(np.float32); vis = np.clip((d - 150) / 1200, 0, 1)
    Image.fromarray((np.stack([vis, 1 - abs(vis - .5) * 2, 1 - vis], -1) * 255 * (d > 0)[..., None]).astype(np.uint8)).save(out / "bird_eye_depth.png")
    np.save(out / "bird_eye_aligned_mm.npy", fr["aligned_mm"])
    col = [p for p in Usd.PrimRange(stage.GetPrimAtPath(cam_path)) if p.IsA(UsdGeom.Camera) and "color" in p.GetName().lower()]
    M = np.array(UsdGeom.Xformable(col[0]).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T   # column-vector form
    cam = M[:3, 3]; R_usd = M[:3, :3]   # USD camera: -z forward, +y up -> optical: x, -y, -z
    R_opt = np.stack([R_usd[:, 0], -R_usd[:, 1], -R_usd[:, 2]], 1)
    pts = bc.station_points(scene.SETUP, cl.load())
    res["camera_prim"] = str(col[0].GetPath()); res["render_time_camera_pos"] = [round(float(v), 4) for v in cam]
    for name, P in pts.items():
        P = np.asarray(P, float); Pc = (P - cam) @ R_opt
        u = bc.KC["fx"] * Pc[:, 0] / Pc[:, 2] + bc.KC["cx"]; v = bc.KC["fy"] * Pc[:, 1] / Pc[:, 2] + bc.KC["cy"]
        m = np.minimum.reduce([u, bc.WIDTH - u, v, bc.HEIGHT - v]); m = np.where(Pc[:, 2] > 0, m, -1e9)
        entry = {"min_margin_px": round(float(m.min()), 1)}
        if name == "tray_corners":   # depth on the tray floor 4 cm in from each corner (clear of the 15 mm rims) must be valid and right
            c0 = P[:, :2].mean(0); tops = P[P[:, 2] > P[:, 2].min() + 1e-6]
            ins = np.c_[tops[:, :2] + 0.04 * (c0 - tops[:, :2]) / np.linalg.norm(c0 - tops[:, :2], axis=1, keepdims=True), tops[:, 2]]
            ins[:, 2] = scene.SETUP["table"]["top_height"] + 0.015   # tray floor (proxy base top)
            Pi = (ins - cam) @ R_opt
            ui = np.round(bc.KC["fx"] * Pi[:, 0] / Pi[:, 2] + bc.KC["cx"]).astype(int); vi = np.round(bc.KC["fy"] * Pi[:, 1] / Pi[:, 2] + bc.KC["cy"]).astype(int)
            meas = [float(fr["aligned_mm"][vv, uu]) / 1000 if 0 <= uu < bc.WIDTH and 0 <= vv < bc.HEIGHT else None for uu, vv in zip(ui, vi)]
            entry["corner_depth_expected_m"] = [round(float(z), 3) for z in Pi[:, 2]]
            entry["corner_depth_measured_m"] = [None if z is None else round(z, 3) for z in meas]
            entry["corner_depth_ok"] = bool(all(z is not None and z > 0 and abs(z - e) < 0.03 for z, e in zip(meas, Pi[:, 2])))
        res[name] = entry
    res["valid_depth_fraction"] = round(float((fr["depth_mm"] > 0).mean()), 4)
    return res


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
    from pxr import UsdGeom, Gf, Usd, UsdPhysics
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
        "cup_under_spout": {"pos": [f["cup_place"][0], f["cup_place"][1], f["cup_place"][2] + cup_mid], "approach": front.tolist(), "rolls": [0, 90, 180, 270], "arms": ["left"]},
        "cup_under_spout_diag": {"pos": [f["cup_place"][0], f["cup_place"][1], f["cup_place"][2] + cup_mid],
                                 "approach": (front * 0.8 + np.array([0.0, -0.6])).tolist(), "rolls": [0, 90, 180, 270], "arms": ["left"]},
        # face-mounted buttons: the closed gripper stands 12 mm off the cap along the outward normal and pushes horizontally
        **{f"button_{lab}": {"pos": (np.array(f["buttons"][lab]) + 0.012 * np.array(f["button_normal"])).tolist(), "approach": front.tolist(),
                             "rolls": [0, 90, 180, 270], "arms": ["left"]} for lab in cs.MAGNIFICA["buttons"]["labels"]},
        "tray_cup_slot": {"pos": [tray[0], tray[1], top + 0.015 + cup_mid], "approach": "down", "rolls": [0, 90, 180, 270], "arms": ["right"]},
        "handover_spot_place_pick": {"pos": [hs[0], hs[1], top + cup_mid], "approach": "down", "rolls": [0, 90, 180, 270]},
        "mug_1_pick": {"pos": [m1[0], m1[1], top + 0.045], "approach": "down", "rolls": [0, 90, 180, 270], "arms": ["left"]},
        "mug_2_pick": {"pos": [m2[0], m2[1], top + 0.045], "approach": "down", "rolls": [0, 90, 180, 270], "arms": ["left"]},
    }
    report["targets"] = targets
    report["arm_roles"] = {"left": "A: cup -> spout, buttons, cup -> handover spot", "right": "B: handover spot -> tray"}
    # Tray and mugs as exact-footprint proxies (the full lab uses the SimReady assets): static colliders so the bird-eye
    # RGB-D sees the tray and the arms cannot pass through it.
    tr = items["tray"]; td = lay["assets"][tr["asset"]]["dims"]
    tyaw = float(tr.get("facing", 0)) - float(lay["assets"][tr["asset"]].get("front_yaw", 0))
    tb = UsdGeom.Xform.Define(stage, "/World/TrayProxy"); bcl._xf(tb, (tray[0], tray[1], top), tyaw)
    scene._box(stage, "/World/TrayProxy/base", (td[0], td[1], 0.015), (0, 0, 0.0075), (0.55, 0.36, 0.20))
    for k, (sx, sy, lx, ly) in enumerate([(1, 0, 0.015, td[1]), (-1, 0, 0.015, td[1]), (0, 1, td[0], 0.015), (0, -1, td[0], 0.015)]):
        scene._box(stage, f"/World/TrayProxy/rim{k}", (lx, ly, td[2]), (sx * (td[0] - 0.015) / 2, sy * (td[1] - 0.015) / 2, td[2] / 2), (0.50, 0.33, 0.18))
    for mid in [k for k in items if k.startswith("mug_")]:
        mp = items[mid]["pos"]
        cyl = UsdGeom.Cylinder.Define(stage, f"/World/{mid}_proxy"); cyl.CreateRadiusAttr(0.041); cyl.CreateHeightAttr(0.095)
        UsdGeom.XformCommonAPI(cyl).SetTranslate(Gf.Vec3d(mp[0], mp[1], top + 0.0475))
        cyl.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.15, 0.12) if mid == "mug_2" else Gf.Vec3f(0.93, 0.93, 0.92)])
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    hsd = UsdGeom.Cylinder.Define(stage, "/World/handover_spot"); hsd.CreateRadiusAttr(float(lay["xarm_station"]["handover_spot"]["radius"]))
    hsd.CreateHeightAttr(0.002); UsdGeom.XformCommonAPI(hsd).SetTranslate(Gf.Vec3d(hs[0], hs[1], top + 0.001))
    hsd.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.45, 0.10)])
    # Measured base placement: arm link_base footprint vs the table back edge (setup.json table, station frame).
    bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    back = float(scene.SETUP["table"]["size"][1]) / 2
    report["base_offsets"] = {}
    for s_, ap in arms.items():
        lb = stage.GetPrimAtPath(f"{ap}/link_base") or stage.GetPrimAtPath(ap)
        own = [c for c in lb.GetChildren() if not c.GetName().startswith("link") and not c.GetName().startswith("joint")]
        rng = [bbc.ComputeWorldBound(c).ComputeAlignedRange() for c in own]
        rng = [r0 for r0 in rng if not r0.IsEmpty()]
        mn = np.min([list(r0.GetMin()) for r0 in rng], 0); mx = np.max([list(r0.GetMax()) for r0 in rng], 0)
        T = np.array(UsdGeom.Xformable(stage.GetPrimAtPath(ap)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))[3, :3]
        report["base_offsets"][s_] = {"usd_base_origin_m": [round(float(v), 4) for v in T], "link_base_children": [c.GetName() for c in own],
                                      "link_base_y_range_m": [round(mn[1], 4), round(mx[1], 4)], "link_base_x_range_m": [round(mn[0], 4), round(mx[0], 4)],
                                      "base_xy": scene.SETUP["arms"][s_]["base_xy"],
                                      "mount_plate_back_edge_y_m": round(scene.SETUP["arms"][s_]["base_xy"][1] + 0.068, 4),
                                      "table_back_edge_y_m": back,
                                      "link_base_rear_overhang_m": round(mx[1] - back, 4)}
    o = [np.array(report["base_offsets"][k]["usd_base_origin_m"][:2]) for k in ("left", "right") if k in report["base_offsets"]]
    if len(o) == 2:
        report["base_separation_usd_m"] = round(float(np.linalg.norm(o[0] - o[1])), 4)
    print("[bases]", report["base_offsets"], report.get("base_separation_usd_m"), flush=True)
    rig = None
    if a.bird_eye:
        from d435i_rig import D435iRig
        bp, bpos, bq = scene.camera_poses()["bird_eye"]
        rig = D435iRig(stage, f"{bp}/d435i_bird_eye", bpos, bq, fps=15, seed=7)
    report["stand"] = sp
    from isaacsim.core.experimental.prims import Articulation, XformPrim
    if not a.headless:
        from isaacsim.core.utils.viewports import set_camera_view
        set_camera_view(eye=[0.0, -1.7, 1.75], target=[0.0, 0.1, 1.0])
    tl = omni.timeline.get_timeline_interface(); tl.play()
    for _ in range(10): app.update()
    ctl = {s: C.ArmController(Articulation(p), XformPrim(f"{p}/gripper/xarm_gripper_base_link")) for s, p in arms.items()}
    home = {s: ctl[s].q()[ctl[s].arm_idx].copy() for s in ctl}
    home_full = {s: ctl[s].q().copy() for s in ctl}
    if rig is not None:   # bird-eye RGB + depth with arms at home; tray corners projected with the render-time camera pose
        fr = None
        for _ in range(240):
            app.update(); fr = rig.read()
            if fr is not None and fr["rgb"].mean() > 5: break
        report["bird_eye"] = bird_eye_check(stage, fr, f"{bp}/d435i_bird_eye", out)
        print("[bird_eye]", report["bird_eye"], flush=True)
    if not a.headless:
        for vn, vw in STATIC_VIEWS.items():
            snap(vw, out / f"view_{vn}.png")
    res = {}
    t0 = time.monotonic()
    import re as _re
    for name, tg in targets.items():
        if a.only and not _re.search(a.only, name):
            continue
        res[name] = {}
        for s in tg.get("arms", list(ctl)):
            best = None
            for roll in tg["rolls"]:
                if not a.all_rolls and best is not None and best["reached"] and ("press" not in best or best["press"]["pressed"]):
                    break                      # first successful roll is enough
                # teleport back to home between attempts so attempts are independent (a jammed arm cannot drag on)
                ctl[s].a.set_dof_positions(home_full[s].reshape(1, -1)); ctl[s].a.set_dof_velocities(np.zeros((1, home_full[s].size)))
                for _ in range(30):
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
                qa = ctl[s].q()[ctl[s].arm_idx]
                rec["joint_margin_deg"] = round(float(np.degrees(np.minimum(qa - ctl[s].lo, ctl[s].hi - qa)).min()), 1)
                rec["dist_base_m"] = round(float(np.linalg.norm(p[:2] - np.asarray(scene.SETUP["arms"][s]["base_xy"], float))), 3)
                if rec["reached"] and (name, s) in SNAPS and not a.headless:
                    snap(SNAPS[(name, s)], out / f"{name}_{s}.png"); rec["snapshot"] = str(out / f"{name}_{s}.png")
                if name.startswith("button_") and rec["reached"]:   # press: drive the closed fingertips 16 mm lower
                    lab = name[len("button_"):]
                    for _ in range(a.updates):
                        ctl[s].step(p + ap_dir * (0.012 + a.press_mm / 1000), q); app.update()   # press_mm past the cap surface along -normal
                    allb = cs.button_states(stage, "/World/Magnifica/asset")
                    dz, pressed = allb[lab]
                    tcp = ctl[s].tcp_pose()[0]
                    nrm = np.array(f["button_normal"]); facep = np.array(f["button_face_point"])
                    rec["press"] = {"displacement_mm": round(1000 * dz, 2), "pressed": bool(pressed),
                                    "neighbours_max_mm": round(1000 * max(abs(v[0]) for k_, v in allb.items() if k_ != lab), 2),
                                    "tcp_to_face_mm": round(1000 * float(np.dot(tcp - facep, nrm)), 1),
                                    "tcp_lateral_err_mm": round(1000 * float(np.linalg.norm((tcp - np.array(f["buttons"][lab])) - np.dot(tcp - np.array(f["buttons"][lab]), nrm) * nrm)), 1)}
                    if not a.headless and (name + "_press", s) in SNAPS:
                        snap(SNAPS[(name + "_press", s)], out / f"{name}_{s}_press_try.png"); rec["press"]["snapshot"] = str(out / f"{name}_{s}_press_try.png")

                    for _ in range(a.updates // 2):
                        ctl[s].step(p, q); app.update()
                    rec["press"]["released_mm"] = round(1000 * cs.button_states(stage, "/World/Magnifica/asset")[lab][0], 2)
                report.setdefault("attempts", []).append({"target": name, "arm": s, **rec})
                key = lambda r_: (r_["reached"], bool(r_.get("press", {}).get("pressed")), -r_["pos_err_mm"])
                if best is None or key(rec) > key(best):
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
