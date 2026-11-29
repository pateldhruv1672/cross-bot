"""ONE-process shared cafe host (Kit shell). Owns SimulationApp, envs/coffee_lab stage, PhysX and the cameras; every robot is an
in-process LIVE_CAFE controller stepped in the same physics loop; the robots' agents reach their controllers ONLY through the
existing file protocol and CoreLiveWorldServer (team launcher unchanged: --backend live --live-route ...).

    <isaac python> -m crossbot.agents.team.core.cafe_host --run-dir <run> --usd <coffee_lab.usda> \
        --bind xarm7_bimanual=station=<module:factory> --bind g1=g1=crossbot.agents.team.core.cafe_bindings:g1?{"body": "<module:Class>"} \
        --bind go2=go2_customer=<module:factory> --scenario <module:factory> --run-spec <run>/run_spec.json

The host runs the preflight first and refuses to start when any binding, the customer scenario, ffmpeg or the goal-only launcher
policy is missing (preflight.json lists each item and its owner). It never issues commands and never writes shared memory.
Visible by default (Dhruv: Isaac runs visibly on the laptop); one Isaac process at a time is the caller's claim protocol.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, traceback
from pathlib import Path

from .cafe_host_core import BindingError, HostCore, jdump, parse_bind, preflight, load_factory

# fixed cafe cameras, coffee_lab frame (eye, target, hfov); the first three match the Go2 executor's views
FIXED_CAMS = {
    "entrance": ((3.05, 2.75, 2.20), (1.10, 0.00, 0.95), 78.0),
    "seating": ((5.75, 8.30, 2.35), (3.00, 4.40, 0.45), 82.0),
    "overview": ((6.45, 0.22, 2.55), (2.60, 6.40, 0.00), 100.0),
    "topdown_entrance": ((2.70, 2.45, 2.60), (2.70, 2.50, 0.00), 110.0),   # top-down: entrance, visitor, Go2 dock and safe_area_2
}


def look_at_quat_wxyz(eye, target):
    import numpy as np
    f = np.asarray(target, float) - np.asarray(eye, float); f /= np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0])
    r = np.cross(f, up); r = r / (np.linalg.norm(r) or 1.0); u = np.cross(r, f)
    R = np.stack([r, u, -f], 1)                              # USD camera looks down -Z with +Y up
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w < 1e-6:
        return (0.0, 1.0, 0.0, 0.0)
    return (w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w))


class HostCtx:
    """What a controller factory receives: the app, the stage, the lab frame, the physics rate and a physics-step hook."""

    def __init__(self, app, stage, run_dir, physics_hz, args):
        self.app, self.stage, self.run_dir, self.physics_hz, self.args = app, stage, Path(run_dir), physics_hz, args
        self.lab_frame = {"name": "coffee_lab", "origin": [0.0, 0.0, 0.0], "yaw_deg": 0.0, "units": "m",
                          "doc": "docs/COFFEE_LAB.md: origin SW interior corner, +x east, +y north"}
        self._phys = []
        self.sim_t = 0.0

    def on_physics(self, cb):
        """cb(dt) at the PhysX rate (torque-level control such as the Go2 policy); controllers' step() runs at the app rate."""
        self._phys.append(cb)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True); ap.add_argument("--usd", required=True)
    ap.add_argument("--bind", action="append", default=[], help="robot=executor=module:factory[?json-kwargs]")
    ap.add_argument("--scenario", default=None, help="module:factory host-side customer arrival (scoring truth only)")
    ap.add_argument("--run-spec", default=None, help="JSON with the team launcher arguments used with this host (goal-only checks)")
    ap.add_argument("--physics-hz", type=int, default=200); ap.add_argument("--cam-hz", type=float, default=15.0)
    ap.add_argument("--cam-res", default="848x480"); ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--check-services", action="store_true")
    ap.add_argument("--preflight-json", default=None, help="use a preflight.json written moments ago by --preflight-only in a separate "
                    "process (pxr from omni.usd.libs must not be imported before Kit registers its schemas)")
    ap.add_argument("--follow-cam", default="", help="comma-separated robot ids: a camera that follows their midpoint (recorded)")
    a = ap.parse_args(argv)
    run = Path(os.path.expanduser(a.run_dir)); run.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(a.run_spec).read_text(encoding="utf-8-sig")) if a.run_spec else {}
    if spec.get("trial_profile"):                 # controllers that load the env pack see the same profile as the teams
        os.environ["CROSSBOT_TRIAL_PROFILE"] = spec["trial_profile"]
    # controllers that write shared memory (xArm station) use the SAME database and namespace as the team launcher (--ns)
    for k_spec, k_env in (("memory_env", "CROSSBOT_MEMORY_ENV"), ("namespace", "CROSSBOT_MEMORY_NS")):
        if spec.get(k_spec):
            os.environ[k_env] = str(spec[k_spec])
    required = tuple(spec.get("robots") or ())
    if a.preflight_json:
        pf = json.loads(Path(a.preflight_json).read_text(encoding="utf-8"))
        if time.time() - float(pf.get("t", 0)) > 900 or pf.get("binds") != a.bind or pf.get("usd") != a.usd:
            print("FAIL preflight_json: stale or for other bindings/stage; rerun --preflight-only", flush=True)
            return 2
    else:
        pf = preflight(a.usd, a.bind, a.scenario, spec, check_services=a.check_services, required=required or None)
        pf.update({"binds": a.bind, "usd": a.usd})
    jdump(run / "preflight.json", pf)
    for it in pf["items"]:
        print(("PASS " if it["ok"] else "FAIL ") + f"{it['id']}: {it['detail']}  [{it['owner']}]", flush=True)
    if a.preflight_only or not pf["ok"]:
        return 0 if pf["ok"] else 2

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": False, "width": 1600, "height": 900})
    import numpy as np
    import omni.physx, omni.timeline, omni.usd
    import omni.replicator.core as rep
    from pxr import Gf, Usd, UsdGeom
    from .cafe_record import JpegRec

    ctx_usd = omni.usd.get_context(); ctx_usd.open_stage(os.path.expanduser(a.usd))
    t0 = time.time()
    for _ in range(5):
        app.update()
    while True:
        _, _, total = ctx_usd.get_stage_loading_status()
        if total == 0 and time.time() - t0 > 5:
            break
        if time.time() - t0 > 900:
            raise SystemExit("stage load timeout")
        app.update()
    stage = ctx_usd.get_stage()
    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))     # all host/controller edits on the session layer
    from .cafe_host_core import fix_stage_physics, stage_asset_report
    asset_fixes = fix_stage_physics(stage)                            # nested articulation roots / asset physics scenes
    asset_report = stage_asset_report(a.usd)
    host = HostCtx(app, stage, run, a.physics_hz, a)
    core = HostCore(run, [parse_bind(b) for b in a.bind],
                    scenario=load_factory(a.scenario)(host) if a.scenario else None, **({"required": required} if required else {}))
    core.journal("asset_fixes", **asset_fixes)
    core.journal("stage_assets", missing=asset_report["missing"], machine_specific=asset_report["machine_specific"], remote=asset_report["remote"])
    if asset_report["missing"]:                                       # a missing asset loads silently (e.g. no G1): refuse
        raise SystemExit(f"stage references missing on this machine: {asset_report['missing'][:4]}")
    status = {"reason": None}
    rec = None
    try:
        core.build(host)
        core.setup(stage, host, host.lab_frame)
        W, H = (int(v) for v in a.cam_res.split("x"))
        cam_paths = {}
        for name, (eye, tgt, hfov) in FIXED_CAMS.items():
            p = f"/World/CafeHostCameras/{name}"
            cam = UsdGeom.Camera.Define(stage, p)
            xf = UsdGeom.Xformable(cam.GetPrim()); xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(*eye)); xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*look_at_quat_wxyz(eye, tgt)))
            ha = 2 * 10.0 * math.tan(math.radians(hfov / 2))
            cam.GetFocalLengthAttr().Set(10.0); cam.GetHorizontalApertureAttr().Set(ha); cam.GetVerticalApertureAttr().Set(ha * H / W)
            cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))
            cam_paths[name] = p
        follow = [r.strip() for r in a.follow_cam.split(",") if r.strip()]
        if follow:
            cam = UsdGeom.Camera.Define(stage, "/World/CafeHostCameras/follow")
            ha = 2 * 10.0 * math.tan(math.radians(80.0 / 2))
            cam.GetFocalLengthAttr().Set(10.0); cam.GetHorizontalApertureAttr().Set(ha); cam.GetVerticalApertureAttr().Set(ha * H / W)
            cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))
            cam_paths["follow"] = "/World/CafeHostCameras/follow"
        robot_prims = {}
        from pxr import UsdPhysics as _UP
        for r_ in [s.robot for s in core.slots]:           # the moving base link (pelvis / base), not the static robot Xform
            root_ = core.identity.get(r_, {}).get(r_)
            rp = stage.GetPrimAtPath(root_) if root_ else None
            base_ = next((str(q.GetPath()) for q in (Usd.PrimRange(rp) if rp else []) if q.GetName() in ("pelvis", "base") and q.HasAPI(_UP.RigidBodyAPI)), None)
            robot_prims[r_] = base_ or root_
        scoring = run / "scoring"; scoring.mkdir(parents=True, exist_ok=True)
        truth_f = open(scoring / "robots_truth.jsonl", "a", encoding="utf-8")   # SCORING ONLY: never read by robots or agents

        def _world_xy(path):
            p = stage.GetPrimAtPath(path) if path else None
            if not p:
                return None
            t_ = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
            return [float(t_[0]), float(t_[1]), float(t_[2])]

        def _follow_update():
            pts = [_world_xy(robot_prims.get(r)) for r in follow]
            pts = [q for q in pts if q is not None]
            if not pts:
                return
            c = np.mean(np.array(pts), axis=0)
            eye = (c[0] - 2.6, c[1] - 2.6, 2.4); tgt = (c[0], c[1], 0.4)
            xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/CafeHostCameras/follow")); xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(*eye)); xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*look_at_quat_wxyz(eye, tgt)))
        for s in core.slots:
            for i, p in enumerate(s.ctl.cameras() or []):
                cam_paths[f"{s.robot}_{i}_{p.rstrip('/').split('/')[-1]}"] = p
        anns = {}
        for name, p in cam_paths.items():
            try:
                rp = rep.create.render_product(p, (W, H))
                ann = rep.AnnotatorRegistry.get_annotator("rgb"); ann.attach([rp]); anns[name] = ann
            except Exception as e:
                core.journal("camera_error", camera=name, prim=p, error=f"{type(e).__name__}: {e}")
        core.journal("cameras", cameras=cam_paths, recording=sorted(anns))
        rec = JpegRec(str(run / "rec"))

        S = {"steps": 0, "err": None}

        def on_step(dt):
            try:
                S["steps"] += 1
                host.sim_t = S["steps"] / a.physics_hz
                for cb in host._phys:
                    cb(dt)
            except Exception:
                S["err"] = traceback.format_exc()
        sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)   # noqa: F841 (keep alive)
        omni.timeline.get_timeline_interface().play()
        # capture on a fixed sim-time grid (k / cam_hz): comparing with the last capture time drifted to 0.07-0.08 s spacing
        # because app ticks advance 3 or 4 physics steps, dropping ~11% of frames (host_1, HB-4)
        last_t, period = 0.0, 1.0 / a.cam_hz
        next_cap = period
        last_truth = -1e9
        while app.is_running():
            app.update()
            t = host.sim_t
            if S["err"]:
                core.journal("physics_callback_error", error=S["err"][-1500:]); S["err"] = None
            if not core.tick(t, max(0.0, t - last_t)):
                status["reason"] = f"STOP file {core.stopped}"; break
            last_t = t
            if follow:
                _follow_update()
            if t - last_truth >= 0.5:
                truth_f.write(json.dumps({"sim_t": round(t, 3), "robots": {r: _world_xy(p_) for r, p_ in robot_prims.items()}}) + "\n")
                truth_f.flush(); last_truth = t
            if t >= next_cap - 1e-9 and t > 0:
                for name, ann in anns.items():
                    try:
                        d = ann.get_data()
                        if d is not None and getattr(d, "size", 0):
                            rec.frame(name, t, np.ascontiguousarray(np.asarray(d)[..., :3], dtype=np.uint8))
                    except Exception as e:
                        core.journal("capture_error", camera=name, error=f"{type(e).__name__}: {e}")
                next_cap += period * (math.floor((t - next_cap) / period + 1e-9) + 1)
        status["reason"] = status["reason"] or "window closed"
    except BindingError as e:
        status["reason"] = f"binding error: {e}"; core.journal("binding_error", error=str(e))
    except Exception:
        status["reason"] = "host exception"; core.journal("host_exception", error=traceback.format_exc()[-3000:])
    finally:
        finish_run(run, core, rec, app, status["reason"], a.cam_hz)
    return 0


class ShutdownLog:
    """<run>/shutdown.jsonl: one line per shutdown phase, flushed and synced at once, so a stop that never completes shows the last
    phase reached (e2ediag_8 F8-7: the report had no video section and nothing said where the shutdown was)."""

    def __init__(self, run: Path):
        self.f = open(Path(run) / "shutdown.jsonl", "a", encoding="utf-8")

    def __call__(self, phase: str, **kw):
        try:
            self.f.write(json.dumps({"phase": phase, "t_wall": round(time.time(), 3), **kw}, default=str) + "\n"); self.f.flush()
            os.fsync(self.f.fileno())
        except Exception:
            pass


def finish_run(run: Path, core, rec, app, reason, cam_hz: float, order=tuple(FIXED_CAMS)) -> dict:
    """Stop the controllers and write the report, flush the recorder, start the video encode in a separate process
    (CROSSBOT_CAFE_VIDEO_INLINE=1: encode here, the old behaviour), rewrite the report with the video receipt, close the app.
    Every phase is receipted in shutdown.jsonl and a failure in one never skips the later ones (app.close always runs)."""
    from .cafe_record import build_videos, start_encode_outside
    sh = ShutdownLog(run)
    sh("stop_begin", reason=reason, sim_t=getattr(core, "sim_t", None))
    rep_ = {}
    try:
        rep_ = core.stop(reason) or {}
        sh("controllers_stopped_report_written", sim_t=rep_.get("sim_t"))
    except Exception as e:
        rep_ = {"reason": reason, "stop_error": f"{type(e).__name__}: {e}"}
        sh("controllers_stop_error", error=traceback.format_exc()[-1500:])
    if rec is not None:
        try:
            sh("recorder_flush_begin", queued=rec.q.qsize(), frames_per_cam=dict(rec.counts))
            rec.close()
            alive = rec.th.is_alive()
            sh("recorder_flushed" if not alive else "recorder_flush_timeout", writer_alive=alive, queued=rec.q.qsize())
        except Exception as e:
            sh("recorder_flush_error", error=f"{type(e).__name__}: {e}")
        rec_dir = str(Path(run) / "rec")
        try:
            if os.environ.get("CROSSBOT_CAFE_VIDEO_INLINE") == "1":
                sh("encode_inline_begin")
                rep_["video"] = build_videos(rec_dir, cam_hz, order=tuple(order))
                sh("encode_inline_done", frames=rep_["video"].get("frames"), sim_t1=rep_["video"].get("sim_t1"))
            else:
                rep_["video"] = start_encode_outside(rec_dir, cam_hz, order=tuple(order))
                sh("encode_spawned", pid=rep_["video"]["pid"], python=rep_["video"]["python"], manifest=rep_["video"]["manifest"])
        except Exception as e:
            rep_["video"] = {"status": "error", "error": f"{type(e).__name__}: {e}"}
            sh("encode_error", error=traceback.format_exc()[-1500:])
        try:
            jdump(Path(run) / "host_report.json", rep_)
            sh("report_rewritten_with_video")
        except Exception as e:
            sh("report_write_error", error=f"{type(e).__name__}: {e}")
    sh("app_close_begin")
    try:
        app.close()
        sh("app_close_returned")
    except BaseException as e:                     # receipt, then let SystemExit / KeyboardInterrupt continue
        sh("app_close_error", error=f"{type(e).__name__}: {e}")
        if not isinstance(e, Exception):
            raise
    return rep_


if __name__ == "__main__":
    sys.exit(main())
