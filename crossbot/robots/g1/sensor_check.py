"""G1 sensor-only walking check in the café (Step B of the sensor-only handover). Kit script, one robot, no teams.

The G1's pose comes only from its own sensors: joint encoders + pelvis IMU leg-inertial odometry (CafeG1Body odometry="leg",
crossbot/robots/g1/odometry.py), started at the mapped g1_dock pose. Route following, arrival, the lower-body policy
observation and the fall check use that estimate. Simulator truth is sampled at 2 Hz into result.json["score"] ONLY and is
scored after the run (tools: score() below). Nothing here reads the simulator pose for a decision.

Route: dock -> safe areas from the pack's occupancy map (crossbot.agents.team.core.clearance.safe_area_targets, layout prior
L1), A* on the map inflated by the 0.5 m clearance disk (crossbot.robots.g1.carry_route), so stopping and turning keep the
0.5 m disk from furniture; seats (layout prior, where people sit) must stay >= 0.3 m + own sigma + 0.25 m person radius from
the route (checked before each leg with the sigma at that time; refused otherwise). Own sigma above the pack sigma limit
stops the walk.

Re-anchoring (own exteroception, no scene change): scan-to-map against static structure of the layout map
(crossbot.sensors.static_map_match, the Go2's matcher: walls/counters/fixed tables, seats removed). Source (--anchor-source):
  lidar (default): the MID-360 on torso_link/mid360_link (crossbot.sensors.isaac_rig.attach_lidar, suite g1 'mid360', range offset
    past the head mesh, docs/SENSORS.md), scan points through the ESTIMATED lidar pose (odometry pelvis x waist FK); matched
    continuously while walking every --match-every s (skipped while turning faster than --match-max-wz, scan/pose lag), at every
    stop and whenever sigma exceeds --anchor-sigma; accepted matches correct the pose, sigma restarts at max(match sigma, 0.10) +
    0.05 m while walking (scan duration and lag);
  depth: the head D435 (g1_sb2: it looks down at the floor and never anchored).
Accepted matches correct the pose and restart sigma; an under-constrained view at a stop gets up to two 90-degree turns.

    python.sh crossbot/robots/g1/sensor_check.py --usd <coffee_lab.usda> --run-dir <dir> [--legs sa1,sa3,sa1] [--headless]
"""
import argparse, json, math, sys, time, traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True); ap.add_argument("--run-dir", required=True)
ap.add_argument("--legs", default="safe_area_1,safe_area_3,safe_area_1")
ap.add_argument("--v-max", type=float, default=0.25)
ap.add_argument("--track-margin", type=float, default=0.10, help="route planned on the map inflated by disk + own sigma + this [m]"); ap.add_argument("--leg-timeout", type=float, default=240.0)
ap.add_argument("--max-sim", type=float, default=600.0); ap.add_argument("--cam-hz", type=float, default=10.0)
ap.add_argument("--headless", action="store_true"); ap.add_argument("--drift-frac", type=float, default=None)
ap.add_argument("--anchor-sigma", type=float, default=0.30, help="stop and re-anchor on static structure when own sigma exceeds this")
ap.add_argument("--no-anchor", action="store_true")
ap.add_argument("--anchor-source", default="lidar", choices=["lidar", "depth"], help="MID-360 (360 deg, torso) or head D435 depth")
ap.add_argument("--match-every", type=float, default=0.5, help="continuous matching period while walking [s] (lidar only; 0 = off)")
ap.add_argument("--match-max-wz", type=float, default=0.25, help="skip walking matches while the low-passed yaw rate exceeds this [rad/s]")
a = ap.parse_args()
run = Path(a.run_dir); run.mkdir(parents=True, exist_ok=True)
RES = {"what": "G1 sensor-only walking check (Step B), café, one robot, no teams", "argv": sys.argv, "events": [], "legs": [],
       "pose_source": None, "fallbacks": [], "simulator_reads": ["scoring only: pelvis root pose at 2 Hz into score"]}


def ev(kind, **kw):
    kw.update(kind=kind, wall=round(time.time(), 2)); RES["events"].append(kw); print("EV", json.dumps(kw, default=str), flush=True)


def dump():
    (run / "result.json").write_text(json.dumps(RES, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")


from isaacsim import SimulationApp  # noqa: E402
app = SimulationApp({"headless": bool(a.headless), "width": 1280, "height": 720})
body = None
try:
    import numpy as np
    import omni.physx, omni.timeline, omni.usd
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.core.simulation_manager import SimulationManager
    import importlib.util

    def _load(name, rel):                        # module files only: the team package __init__ needs langgraph, not in Isaac python
        spec = importlib.util.spec_from_file_location(name, str(REPO / rel)); mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod); return mod
    CLR = _load("cb_clearance", "crossbot/agents/team/core/clearance.py")
    _rec = _load("cb_cafe_record", "crossbot/agents/team/core/cafe_record.py")
    JpegRec, build_videos = _rec.JpegRec, _rec.build_videos

    class HostCtx:                               # same contract as crossbot.agents.team.core.cafe_host.HostCtx
        def __init__(self, app, stage, run_dir, physics_hz, args):
            self.app, self.stage, self.run_dir, self.physics_hz, self.args = app, stage, Path(run_dir), physics_hz, args
            self.lab_frame = {"name": "coffee_lab", "origin": [0.0, 0.0, 0.0], "yaw_deg": 0.0, "units": "m"}
            self._phys = []; self.sim_t = 0.0

        def on_physics(self, cb):
            self._phys.append(cb)
    from crossbot.robots.g1 import carry_route as CR
    from crossbot.robots.g1.cafe_body import CafeG1Body

    ctx = omni.usd.get_context(); ctx.open_stage(a.usd)
    t0 = time.time()
    for _ in range(5):
        app.update()
    while True:
        _, _, total = ctx.get_stage_loading_status()
        if total == 0 and time.time() - t0 > 5:
            break
        if time.time() - t0 > 900:
            raise SystemExit("stage load timeout")
        app.update()
    stage = ctx.get_stage()
    ev("stage_loaded", s=round(time.time() - t0, 1))

    host = HostCtx(app, stage, run, 200, a)
    body = CafeG1Body(host, odometry="leg")
    body.setup(stage, host, host.lab_frame)
    if a.drift_frac is not None:
        body.odom.drift_frac = float(a.drift_frac)
    RES["pose_source"] = body.pose_source; RES["fallbacks"].append(body.pose_fallback)
    RES["fallbacks"].append({"id": "L1", "where": "g1 sensor check planning", "why": "pack occupancy map, safe areas and seat positions (layout prior) for routes and clearance"})
    RES["odometry"] = {"start": body.refs.get("odometry_start"), "drift_frac": body.odom.drift_frac, "yaw_rate_sigma": body.odom.yaw_rate_sigma,
                       "imu": {"path": body.imu.path, "lever_arm_m": np.asarray(body.imu.lever_arm_m).tolist(), "com_source": body.imu.com_source}}
    ev("body_setup", start=body.refs.get("odometry_start"))

    env = CLR.envelope(type("P", (), {"path": staticmethod(lambda n: REPO / "envs" / "coffee_lab" / n)})())
    disk = CLR.radius(env, "g1"); sig_lim = float(env.get("sigma_limit_m", 0.6))
    SA = CLR.safe_area_targets()
    sem = json.loads((REPO / "envs" / "coffee_lab" / "maps" / "coffee_lab_semantic.json").read_text())
    seats = [s["pos"][:2] for s in sem["seats"]]
    MAP = CR.load_map(disk)
    RES["clearance"] = {"disk_m": disk, "passing_m": 0.3, "person_radius_m": 0.25, "sigma_limit_m": sig_lim, "map_inflation_m": disk,
                        "safe_areas": {k: v["approach"] for k, v in SA.items()}}

    # cameras: fixed views (no robot tracking) + the G1 head camera
    W_, H_ = 960, 540
    fixed = {"top": ((3.35, 7.6, 2.55), (3.35, 7.3, 0.0)), "wide_n": ((5.9, 12.0, 2.6), (2.6, 6.5, 0.6)), "wide_s": ((5.9, 0.9, 2.6), (2.8, 7.0, 0.6))}
    anns = {}
    for n, (eye, tgt) in fixed.items():
        pth = f"/World/G1SensorCheckCams/{n}"; cam = UsdGeom.Camera.Define(stage, pth)
        cam.GetFocalLengthAttr().Set(7.0 if n == "top" else 16.0); cam.GetHorizontalApertureAttr().Set(20.955); cam.GetVerticalApertureAttr().Set(11.79)
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))
        set_camera_view(eye=list(eye), target=list(tgt), camera_prim_path=pth)
        rp = rep.create.render_product(pth, (W_, H_)); an = rep.AnnotatorRegistry.get_annotator("rgb"); an.attach([rp]); anns[n] = an
    head_depth = None
    for pth in body.cameras()[:1]:
        rp = rep.create.render_product(pth, (640, 360)); an = rep.AnnotatorRegistry.get_annotator("rgb"); an.attach([rp]); anns["g1_head"] = an
        head_depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"); head_depth.attach([rp])
        hc = UsdGeom.Camera(stage.GetPrimAtPath(pth))
        FX = float(hc.GetFocalLengthAttr().Get()) / float(hc.GetHorizontalApertureAttr().Get()) * 640.0
    rec = JpegRec(str(run / "rec"))
    from crossbot.sensors.static_map_match import StaticMapMatcher
    # lidar: map surfaces are 5 cm cells, so long-range wall returns sit 3-5 cm from edge-cell centres (g1_sb3: median 0.050 m
    # on matches that halved the true error); clutter below 0.3 m (chair and table legs) is dropped
    MATCH = StaticMapMatcher(REPO / "envs" / "coffee_lab" / "maps" / "coffee_lab.yaml",
                             z_band=(0.3, 2.4) if a.anchor_source == "lidar" else (0.15, 1.3),
                             max_resid_m=0.055 if a.anchor_source == "lidar" else 0.035)
    (run / "anchors").mkdir(exist_ok=True)
    LIDAR = None
    if a.anchor_source == "lidar":
        from crossbot.sensors.isaac_rig import attach_lidar
        from crossbot.sensors.specs import load_suite
        LIDAR = attach_lidar(stage, body.refs["robot"], load_suite("g1").sensors["mid360"])
        RES["lidar"] = {"path": LIDAR.path, "mount_check": LIDAR.mount_check, "frame": LIDAR.frame_id}
    lid = {"scan": None, "n": 0, "last_match_t": -1e9}
    R_LC = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)        # head camera axes in d435_link (cafe_body._add_head_camera)
    RES["anchors"] = []

    def head_points(step=4):
        """World points from the head depth through the ESTIMATED head pose (odometry pelvis x waist FK x camera mount)."""
        dd = head_depth.get_data() if head_depth is not None else None
        if dd is None or not getattr(dd, "size", 0):
            return None
        dd = np.asarray(dd, float)[::step, ::step]
        H_, W2 = dd.shape
        v_, u_ = np.mgrid[0:H_, 0:W2]; u_ = u_ * step; v_ = v_ * step
        ok = np.isfinite(dd) & (dd > 0.4) & (dd < 8.0)
        z = dd[ok]; x = (u_[ok] - 320.0) / FX * z; y = -(v_[ok] - 180.0) / FX * z
        pc = np.stack([x, y, -z], 1)
        e_ = body.e; qn = body.ns["npy"](e_["art"].get_dof_positions())[0]
        T_wp = np.eye(4); rx = body.odom.root_xyzw(); T_wp[:3, :3] = body.ns["quat_xyzw_to_matrix"](rx[3:7]); T_wp[:3, 3] = rx[:3]
        T_pl = body.ns["model"].transform("pelvis", "d435_link", {n: float(qn[e_["dof"][n]]) for n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")})
        T_wl = T_wp @ T_pl
        return (T_wl[:3, :3] @ (R_LC @ pc.T)).T + T_wl[:3, 3]

    def lidar_points():
        """World points from the latest MID-360 scan through the ESTIMATED lidar pose (odometry pelvis x waist FK)."""
        sc_ = lid["scan"]
        if sc_ is None:
            return None
        p_ = np.asarray(sc_.xyz, float)
        p_ = p_[np.isfinite(p_).all(1) & (np.linalg.norm(p_, axis=1) > 0.6)]        # own arms/hands inside 0.6 m
        e_ = body.e; qn = body.ns["npy"](e_["art"].get_dof_positions())[0]
        T_wp = np.eye(4); rx = body.odom.root_xyzw(); T_wp[:3, :3] = body.ns["quat_xyzw_to_matrix"](rx[3:7]); T_wp[:3, 3] = rx[:3]
        T_pl = body.ns["model"].transform("pelvis", "mid360_link", {n: float(qn[e_["dof"][n]]) for n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")})
        T_wl = T_wp @ T_pl
        return (T_wl[:3, :3] @ p_.T).T + T_wl[:3, 3]

    def try_anchor(t, why, walking=False):
        pts = lidar_points() if LIDAR is not None else head_points()
        sg_ = body.pose_sigma(); p_ = body.pose_lab()
        if pts is None:
            r_ = {"ok": False, "reason": "no depth frame"}
        else:
            r_ = MATCH.match(pts, p_[:2], sg_["xy_m"])
        rec_ = {"t": round(t, 2), "why": why, "est_before": p_, "sigma_before": sg_, **r_}
        s_lag = 0.05 if walking else 0.0
        if r_.get("ok"):
            s_new = max(float(r_["sigma_xy_m"]), 0.10) + s_lag
            body.odom.correct(r_["dx"], r_["dy"], math.radians(r_["dyaw_deg"]), s_new, blend=walking)
            rec_["sigma_set"] = round(s_new, 3); rec_["applied"] = "xy" + ("_blended" if walking else "")
        elif str(r_.get("reason", "")).startswith("under-constrained") and r_.get("inliers", 0) >= MATCH.min_inliers \
                and r_.get("inlier_frac", 0) >= MATCH.min_frac and r_.get("resid_m", 1) <= MATCH.max_resid \
                and max(abs(r_.get("dx", 0)), abs(r_.get("dy", 0))) < r_.get("window_m", 0) - 1e-6 \
                and max(r_.get("rise_x", 0), r_.get("rise_y", 0)) >= MATCH.min_curv:
            # one axis constrained (e.g. only walls running along y in range): correct that axis only; the scalar sigma keeps the
            # unconstrained axis's share: sigma^2 = match^2 + sigma_before^2 / 2
            ax = "x" if r_["rise_x"] >= MATCH.min_curv else "y"
            m_ = max(0.10, 1.5 * float(r_.get("resid_m", 0.0)) + 0.05) + s_lag
            s_new = math.sqrt(m_ ** 2 + sg_["xy_m"] ** 2 / 2.0)
            if s_new < sg_["xy_m"]:
                body.odom.correct(r_["dx"] if ax == "x" else 0.0, r_["dy"] if ax == "y" else 0.0, 0.0, s_new, blend=walking)
                rec_["sigma_set"] = round(s_new, 3); rec_["applied"] = ax
                r_ = dict(r_, ok=True)
        if r_.get("ok"):
            rec_["est_after"] = body.pose_lab(); rec_["sigma_after"] = body.pose_sigma()
        if pts is not None:                    # offline check data; the truth pose is added for scoring only (never used here)
            try:
                rt_ = body.ns["npy"](body.e["art"].get_root_transforms())[0]
                np.savez_compressed(run / "anchors" / f"a_{len(RES['anchors']):03d}.npz", pts=np.asarray(pts, np.float32)[::4],
                                    est=np.asarray(p_, float), truth_scoring_only=np.asarray(rt_[:7], float))
            except Exception:
                pass
        rec_["source"] = a.anchor_source
        RES["anchors"].append(rec_)
        if not walking or r_.get("ok"):
            ev("anchor", **{k: rec_.get(k) for k in ("t", "why", "ok", "reason", "dx", "dy", "dyaw_deg", "inliers", "resid_m", "sigma_xy_m")})
        return bool(r_.get("ok"))

    S = {"steps": 0, "err": None, "bound": False}

    def on_step(dt):
        try:
            S["steps"] += 1
            host.sim_t = S["steps"] / 200.0
            if S["bound"]:
                for cb in host._phys:
                    cb(dt)
        except Exception:
            S["err"] = traceback.format_exc()
    sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)  # noqa: F841
    omni.timeline.get_timeline_interface().play()

    legs = [x for x in a.legs.split(",") if x]
    phase, t_ph, last_cap, leg_i, pp, leg = "bind", 0.0, -1e9, 0, None, None
    anc = {"next": None, "tries": 0, "yaw0": None, "last_fail_sigma": 0.0}

    def resume(pp_):
        """Continue the same route from the (corrected) estimate: remaining waypoints after the current segment."""
        rem = np.asarray(pp_.path)[min(pp_.seg + 1, len(pp_.path) - 1):]
        return CR.PurePursuit(np.vstack([np.array(body.pose_lab()[:2]), rem]), v_max=a.v_max, v_min=0.08)

    def corner_cap(pp_, p_):
        """Speed cap: slow before a waypoint where the route turns (> 20 deg) and when off the planned segment (> 5 cm),
        so the robot stays inside the corridor the route was planned in."""
        P_ = np.asarray(pp_.path); i_ = pp_.seg
        a_, b_ = P_[i_], P_[min(i_ + 1, len(P_) - 1)]
        ab = b_ - a_; L_ = float(np.linalg.norm(ab))
        cap = a.v_max
        if L_ > 1e-6:
            xt = abs(float(np.cross(ab / L_, np.asarray(p_[:2]) - a_)))
            if xt > 0.05:
                cap = min(cap, 0.10)
        if i_ + 2 < len(P_):
            c_ = P_[i_ + 2]; bc = c_ - b_
            if np.linalg.norm(bc) > 1e-6 and L_ > 1e-6:
                ang = math.degrees(math.acos(np.clip(ab @ bc / (L_ * np.linalg.norm(bc)), -1, 1)))
                if ang > 20 and float(np.linalg.norm(b_ - np.asarray(p_[:2]))) < 0.6:
                    cap = min(cap, 0.10)
        return cap

    def seat_check(route, sigma):
        need = 0.3 + sigma + 0.25
        d = min(min(math.dist(p, s) for s in seats) for p in route)
        return d, need

    while app.is_running():
        app.update()
        t = host.sim_t
        if S["err"]:
            ev("physics_error", trace=S["err"][-2500:]); RES["error"] = S["err"][-2500:]; break
        if not S["bound"]:
            v = SimulationManager.get_physics_sim_view()
            if v is not None:
                body.ns["_init_env_views"](body.e, v); body.ns["view"] = v; body._view = v; body._bound = True
                S["bound"] = True; ev("bound", sim_t=t)
            continue
        if t - last_cap >= 1.0 / a.cam_hz - 1e-9:
            for n, an in anns.items():
                d = an.get_data()
                if d is not None and getattr(d, "size", 0):
                    rec.frame(n, t, np.ascontiguousarray(np.asarray(d)[..., :3], dtype=np.uint8))
            last_cap = t
        if LIDAR is not None:
            for s_ in LIDAR.fetch():
                lid["scan"] = s_; lid["n"] += 1
        p = body.pose_lab(); sg = body.pose_sigma()
        if body.fallen():
            ev("fell_own_sensors", sim_t=t, pose=p); RES["fell"] = t; break
        if phase == "bind":
            if t >= 3.0:
                phase = "plan"
        elif phase == "plan":
            if leg_i >= len(legs):
                ev("all_legs_done", sim_t=t, pose=p, sigma=sg); phase = "end_wait"; t_ph = t; continue
            tgt = legs[leg_i]; goal = SA[tgt]["approach"][:2]
            if sg["xy_m"] > sig_lim:
                ev("sigma_limit", sim_t=t, sigma=sg); RES["stopped"] = f"own sigma {sg['xy_m']} > {sig_lim} before leg {leg_i}"; break
            infl = disk + sg["xy_m"] + a.track_margin            # full margin (Dhruv 02:35): 0.5 m disk + own sigma + tracking
            try:
                route = np.asarray(CR.plan(np.array(p[:2]), np.array(goal), CR.load_map(infl)), float)
            except Exception as ex:
                ev("no_path", sim_t=t, target=tgt, why=str(ex), inflation_m=round(infl, 3)); RES["stopped"] = f"no path to {tgt} at {infl:.2f} m inflation: {ex}"; break
            dseat, need = seat_check(route, sg["xy_m"])
            leg = {"i": leg_i, "target": tgt, "goal": list(goal), "t0": round(t, 2), "start_est": p, "start_sigma": sg,
                   "route": np.round(route, 3).tolist(), "length_m": round(float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1))), 2),
                   "min_seat_dist_m": round(dseat, 3), "seat_need_m": round(need, 3), "inflation_m": round(infl, 3)}
            if dseat < need:
                ev("seat_clearance_refused", **leg); RES["stopped"] = f"route passes a seat at {dseat:.2f} m < {need:.2f} m"; break
            pp = CR.PurePursuit(route, v_max=a.v_max, v_min=0.08)
            ev("leg_start", **{k: leg[k] for k in ("i", "target", "length_m", "min_seat_dist_m", "seat_need_m")}, est=p, sigma=sg)
            phase, t_ph = "walk", t; leg["t_walk0"] = t
        elif phase == "walk":
            if (LIDAR is not None and a.match_every > 0 and t - lid["last_match_t"] >= a.match_every
                    and abs(body.odom.wz_lp) <= a.match_max_wz and not a.no_anchor):
                lid["last_match_t"] = t
                if try_anchor(t, "walking", walking=True):
                    p = body.pose_lab(); sg = body.pose_sigma()      # blended: no jump, the follower keeps its route
            vx, wz = pp.step(np.array(p[:2]), math.radians(p[3]))
            vx = min(vx, corner_cap(pp, p))
            body.drive(vx, 0.0, wz, "hold")
            if pp.done:
                body.drive(0.0, 0.0, 0.0, "hold"); phase, t_ph = "stop", t
            elif t - leg["t_walk0"] > a.leg_timeout:
                body.drive(0.0, 0.0, 0.0, "hold")
                ev("leg_timeout", sim_t=t, est=p); leg.update(ok=False, reason="timeout"); RES["legs"].append(leg); RES["stopped"] = "leg timeout"; break
            elif sg["xy_m"] > sig_lim:
                body.drive(0.0, 0.0, 0.0, "hold")
                ev("sigma_limit", sim_t=t, sigma=sg); leg.update(ok=False, reason="sigma limit"); RES["legs"].append(leg); RES["stopped"] = "sigma limit"; break
            elif not a.no_anchor and sg["xy_m"] > a.anchor_sigma and sg["xy_m"] > anc["last_fail_sigma"] + 0.08:
                body.drive(0.0, 0.0, 0.0, "hold"); phase, t_ph = "anchor_settle", t
                anc.update(next="walk", tries=0, yaw0=p[3]); leg.setdefault("anchors", 0); leg["anchors"] += 1
        elif phase == "anchor_settle":
            body.drive(0.0, 0.0, 0.0, "hold")
            if t - t_ph >= 1.2:
                if try_anchor(t, "sigma" if anc["next"] == "walk" else "arrival"):
                    anc["last_fail_sigma"] = 0.0
                    phase, t_ph = anc["next"], t
                    if anc["next"] == "walk":
                        pp = resume(pp)
                elif anc["tries"] < (0 if LIDAR is not None else 2):     # the 360-deg lidar gains nothing from turning
                    anc["tries"] += 1; anc["yaw0"] = p[3]; phase, t_ph = "look", t
                else:
                    anc["last_fail_sigma"] = sg["xy_m"]
                    phase, t_ph = anc["next"], t
                    if anc["next"] == "walk":
                        pp = resume(pp)
        elif phase == "look":                    # look around: turn in place ~90 deg (inside the 0.5 m disk kept by the route)
            dyaw_ = (p[3] - anc["yaw0"] + 180) % 360 - 180
            if abs(dyaw_) < 80 and t - t_ph < 12:
                body.drive(0.0, 0.0, 0.45, "hold")
            else:
                body.drive(0.0, 0.0, 0.0, "hold"); phase, t_ph = "anchor_settle", t
        elif phase == "stop":
            body.drive(0.0, 0.0, 0.0, "hold")
            if t - t_ph >= 1.5:
                leg.update(ok=True, t1=round(t, 2), end_est=p, end_sigma=sg); RES["legs"].append(leg)
                ev("leg_done", i=leg["i"], target=leg["target"], sim_t=t, est=p, sigma=sg)
                leg_i += 1
                if a.no_anchor:
                    phase = "plan"
                else:                            # re-anchor at every safe area before planning the next leg
                    anc.update(next="plan", tries=0, yaw0=p[3]); phase, t_ph = "anchor_settle", t - 1.2
        elif phase == "end_wait":
            body.drive(0.0, 0.0, 0.0, "hold")
            if t - t_ph >= 2.0:
                break
        if t > a.max_sim:
            ev("max_sim", sim_t=t); RES["stopped"] = "max sim time"; break
    omni.timeline.get_timeline_interface().pause()
    RES["score"] = body.score_log
    rec.close()
    RES["video"] = build_videos(str(run / "rec"), a.cam_hz, tile=(960, 540), order=("top", "wide_n", "wide_s", "g1_head"))
    ev("done")
except Exception:
    RES["error"] = traceback.format_exc()[-4000:]; print(RES["error"], flush=True)
finally:
    if body is not None and "score" not in RES:
        RES["score"] = getattr(body, "score_log", None)
    dump()
    app.close()
