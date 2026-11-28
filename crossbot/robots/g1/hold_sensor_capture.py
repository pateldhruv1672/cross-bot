"""Stationary held-tray sensor capture in the café (Kit script; coordinator item B, 2026-11-28).

The G1 stands at the table_b south stance and holds the café tray at fixed heights; nothing moves while sensors record. Per
configuration it saves the MID-360 scans (sensor frame + exact world pose of the lidar prim), the head D435 depth and RGB
(+ intrinsics and exact camera pose) and one outside RGB view, to compare real renders with the clearance occlusion model
(crossbot/robots/g1/cafe_clearance). Kinematic pose, physics frozen (crossbot/robots/g1/hold_capture.py): no walking, no
placing, no release, no balance controller. The scene is the unchanged café USD; only the G1 and the tray are posed.

    python.sh crossbot/robots/g1/hold_sensor_capture.py --usd <coffee_lab.usda> --run-dir <dir> [--configs tray:0.98,tray:0.88,arms:0.98]
"""
import argparse, json, math, sys, time, traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True); ap.add_argument("--run-dir", required=True)
ap.add_argument("--stance", default="5.15,1.95,90", help="x,y,yaw_deg (table_b south approach, layout)")
ap.add_argument("--configs", default="tray:0.98,tray:0.88,arms:0.98",
                help="tray:<rim top m> (tray held) | arms:<m> (same arm pose, tray hidden) | bench:0 (unloaded: arms 0 rad, hands open, tray hidden)")
ap.add_argument("--top-cam", action="store_true", help="also record the ADDED g1_top_cam (crossbot/robots/g1/top_camera.py mount)")
ap.add_argument("--scans", type=int, default=10); ap.add_argument("--warmup", type=int, default=90)
ap.add_argument("--max-frames", type=int, default=600); ap.add_argument("--headless", action="store_true")
a = ap.parse_args()
run = Path(a.run_dir); run.mkdir(parents=True, exist_ok=True)
RES = {"args": vars(a), "started": time.time(), "configs": [], "status": "started",
       "kind": "stationary sensor capture (kinematic pose, physics frozen); not a carry, placement or release"}


def save():
    (run / "result.json").write_text(json.dumps(RES, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


from isaacsim import SimulationApp  # noqa: E402
app = SimulationApp({"headless": a.headless, "enable_motion_bvh": True})
try:
    import numpy as np
    import omni.usd, omni.timeline
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom
    from crossbot.robots.g1 import hold_capture as HC
    from crossbot.robots.g1 import tray as TR
    from crossbot.robots.g1.cafe_body import _find_tagged, _local_bounds, check_tray_geometry
    from crossbot.sensors.isaac_rig import attach_lidar
    from crossbot.sensors.specs import load_suite
    ctx = omni.usd.get_context(); ctx.open_stage(str(a.usd))
    for _ in range(40):
        app.update()
    stage = ctx.get_stage()
    robots = _find_tagged(stage, "g1", "robot"); trays = _find_tagged(stage, "tray")
    if len(robots) != 1 or len(trays) != 1:
        raise RuntimeError(f"expected one G1 holder and one tray, found {len(robots)} / {len(trays)}")
    robot = str(robots[0].GetPath()) + "/robot"; tray = str(trays[0].GetPath())
    lo, hi = _local_bounds(trays[0]); spec, yaw_off, why = check_tray_geometry(lo, hi, TR.FLAT_TRAY, TR.TraySpec())
    if why:
        raise RuntimeError("tray geometry: " + "; ".join(why))
    RES["scene"] = {"robot": robot, "tray": tray, "tray_spec": spec.__dict__, "tray_yaw_off_deg": yaw_off, "physics_frozen": HC.freeze_physics(stage)}
    # head camera exactly as CafeG1Body._add_head_camera
    link = next((p for p in stage.Traverse() if str(p.GetPath()).startswith(robot) and p.GetName() == "d435_link"), None)
    if link is None:
        raise RuntimeError("no d435_link under the robot")
    cam_path = str(link.GetPath()) + "/g1_head_cam"; cam = UsdGeom.Camera.Define(stage, cam_path)
    R_lr = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
    qq = Gf.Matrix3d(*R_lr.T.flatten().tolist()).ExtractRotation().GetQuat()
    xf = UsdGeom.Xformable(cam.GetPrim()); xf.ClearXformOpOrder(); xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(qq.GetReal(), *qq.GetImaginary()))
    cam.GetFocalLengthAttr().Set(1.93); cam.GetHorizontalApertureAttr().Set(3.896); cam.GetVerticalApertureAttr().Set(2.453)
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 30.0))
    topcam = None
    if a.top_cam:                                                         # ADDED sensor, identical mount to CafeG1BodyR6
        from crossbot.robots.g1 import top_camera as TC
        tl = next((p for p in stage.Traverse() if str(p.GetPath()).startswith(robot) and p.GetName() == TC.TOP_CAM["parent_link"]), None)
        top_path = str(tl.GetPath()) + "/" + TC.TOP_CAM["name"]; tcam = UsdGeom.Camera.Define(stage, top_path)
        txf = UsdGeom.Xformable(tcam.GetPrim()); txf.ClearXformOpOrder()
        txf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d(*TC.T_parent_usdcam().T.flatten().tolist()))
        tap = 20.955; tcam.GetHorizontalApertureAttr().Set(tap); tcam.GetVerticalApertureAttr().Set(tap * TC.TOP_CAM["height"] / TC.TOP_CAM["width"])
        tcam.GetFocalLengthAttr().Set(tap / (2.0 * math.tan(math.radians(TC.TOP_CAM["hfov_deg"]) / 2.0)))
        tcam.GetClippingRangeAttr().Set(Gf.Vec2f(*[float(v) for v in TC.TOP_CAM["clip_m"]]))
        trp = rep.create.render_product(top_path, (TC.TOP_CAM["width"], TC.TOP_CAM["height"]))
        topcam = {"path": top_path, "depth": rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"), "rgb": rep.AnnotatorRegistry.get_annotator("rgb"), "K": TC.intrinsics()}
        topcam["depth"].attach([trp]); topcam["rgb"].attach([trp])
        RES["top_cam"] = {"path": top_path, "label": TC.TOP_CAM["label"], "mount": {"parent": TC.TOP_CAM["parent_link"], "xyz": list(TC.TOP_CAM["xyz_parent_m"]), "pitch_down_deg": TC.TOP_CAM["pitch_down_deg"]}}
    lidar = attach_lidar(stage, robot, load_suite("g1").sensors["mid360"])
    RES["lidar"] = {"path": lidar.path, "mount_check": lidar.mount_check, "frame": lidar.frame_id}
    WH = (640, 360)
    rp = rep.create.render_product(cam_path, WH)
    a_depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"); a_depth.attach([rp])
    a_rgb = rep.AnnotatorRegistry.get_annotator("rgb"); a_rgb.attach([rp])
    sx, sy, syaw = [float(v) for v in a.stance.split(",")]
    ext_path = "/World/HoldCaptureView"; ext = UsdGeom.Camera.Define(stage, ext_path)
    ext.GetFocalLengthAttr().Set(12.0); ext.GetHorizontalApertureAttr().Set(20.955); ext.GetVerticalApertureAttr().Set(11.79)
    from isaacsim.core.utils.viewports import set_camera_view
    c_, s_ = math.cos(math.radians(syaw)), math.sin(math.radians(syaw))
    set_camera_view(eye=[sx - 1.6 * c_ + 1.2 * s_, sy - 1.6 * s_ - 1.2 * c_, 1.9], target=[sx + 0.6 * c_, sy + 0.6 * s_, 0.8], camera_prim_path=ext_path)
    rp_ext = rep.create.render_product(ext_path, (960, 540)); a_ext = rep.AnnotatorRegistry.get_annotator("rgb"); a_ext.attach([rp_ext])
    from PIL import Image
    tray_img = UsdGeom.Imageable(stage.GetPrimAtPath(tray))
    omni.timeline.get_timeline_interface().play()
    frames = 0
    for spec_s in a.configs.split(","):
        kind, top = spec_s.split(":"); top = float(top); tag = f"{kind}_{int(round(top * 100))}"
        hp = HC.hold_pose(top if kind != "bench" else 0.98, spec, stance=(sx, sy, syaw))
        if kind == "bench":                                               # unloaded: arms 0 rad (GR00T bench hold), hands open
            hp["q"] = {k: v for k, v in hp["q"].items() if k in HC.LEG_WAIST_Q}
            hp["ik"] = {"left": {"pos_err_mm": None, "note": "bench arms, no grasp"}, "right": {"pos_err_mm": None, "note": "bench arms, no grasp"}}
        pl = HC.pose_links(stage, robot, hp["q"], hp["T_world_pelvis"])
        T_tray_prim = HC.pose_tray(stage, tray, hp["T_world_tray"], lo, hi, yaw_off)
        (tray_img.MakeVisible() if kind == "tray" else tray_img.MakeInvisible())   # arms / bench: tray hidden
        for _ in range(a.warmup):
            app.update(); frames += 1
        lidar.fetch()                                                     # drop scans rendered during re-posing
        scans, depth, rgb, tdepth, trgb = [], None, None, None, None
        while len(scans) < a.scans and frames < a.max_frames:
            app.update(); frames += 1
            for sc in lidar.fetch():
                scans.append(np.asarray(sc.xyz, np.float32))
            d_ = a_depth.get_data()
            if d_ is not None and getattr(d_, "size", 0):
                depth = np.squeeze(np.asarray(d_, np.float32))
            r_ = a_rgb.get_data()
            if r_ is not None and getattr(r_, "size", 0):
                rgb = np.asarray(r_)[..., :3]
            if topcam is not None:
                td_, tr_ = topcam["depth"].get_data(), topcam["rgb"].get_data()
                if td_ is not None and getattr(td_, "size", 0):
                    tdepth = np.squeeze(np.asarray(td_, np.float32))
                if tr_ is not None and getattr(tr_, "size", 0):
                    trgb = np.asarray(tr_)[..., :3]
        T_wl = HC.world_T(stage, lidar.path); T_wc = HC.world_T(stage, cam_path)
        fx = 1.93 / 3.896 * WH[0]; fy = 1.93 / 2.453 * WH[1]
        e_ = a_ext.get_data()
        np.savez_compressed(run / f"{tag}.npz", lidar_xyz=np.concatenate(scans) if scans else np.zeros((0, 3), np.float32),
                            lidar_scan_sizes=np.array([len(s) for s in scans]), T_world_lidar=T_wl,
                            depth=depth if depth is not None else np.zeros((0, 0), np.float32), K=np.array([[fx, 0, WH[0] / 2], [0, fy, WH[1] / 2], [0, 0, 1.0]]),
                            T_world_cam_usd=T_wc, T_world_pelvis=hp["T_world_pelvis"], T_world_tray=hp["T_world_tray"], T_world_tray_prim=T_tray_prim,
                            top_depth=tdepth if tdepth is not None else np.zeros((0, 0), np.float32),
                            top_K=topcam["K"] if topcam is not None else np.zeros((0, 0)),
                            T_world_top_usd=HC.world_T(stage, topcam["path"]) if topcam is not None else np.zeros((0, 0)))
        if trgb is not None:
            Image.fromarray(trgb.astype(np.uint8)).save(run / f"{tag}_top_rgb.png")
        if rgb is not None:
            Image.fromarray(rgb.astype(np.uint8)).save(run / f"{tag}_head_rgb.png")
        if e_ is not None and getattr(e_, "size", 0):
            Image.fromarray(np.asarray(e_)[..., :3].astype(np.uint8)).save(run / f"{tag}_outside.png")
        rec = {"tag": tag, "kind": kind, "tray_top_m": top, "tray_visible": kind == "tray", "ik": hp["ik"], "pinch": hp["pinch"],
               "scans": len(scans), "lidar_points": int(sum(len(s) for s in scans)), "depth_shape": None if depth is None else list(depth.shape),
               "depth_valid_frac": None if depth is None else float(np.mean(np.isfinite(depth) & (depth > 0))),
               "joints_missing_q0": pl["joints_missing_q0"], "frames": frames,
               "top_depth_shape": None if tdepth is None else list(tdepth.shape),
               "top_depth_valid_frac": None if tdepth is None else float(np.mean(np.isfinite(tdepth) & (tdepth > 0)))}
        RES["configs"].append(rec); save()
        print("CAPTURE", json.dumps(rec)[:400], flush=True)
        if not scans or depth is None or (topcam is not None and tdepth is None):
            raise RuntimeError(f"{tag}: no lidar scans, head depth or top-camera depth after {frames} frames")
    RES["status"] = "done"
except Exception as ex:  # noqa: BLE001
    RES["status"] = "failed"; RES["error"] = repr(ex); RES["trace"] = traceback.format_exc()
    print("CAPTURE_FAILED", repr(ex), flush=True)
finally:
    RES["ended"] = time.time(); save()
    (run / ("DONE" if RES["status"] == "done" else "FAILED")).write_text(RES["status"])
    try:
        omni.timeline.get_timeline_interface().stop()
    except Exception:  # noqa: BLE001
        pass
    app.close()
