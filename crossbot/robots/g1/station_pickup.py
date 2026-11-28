"""G1 pick-carry-place at the lowered café station (2026-11-27), on the G1's own sensors. Kit script, one robot, no teams
(skill-level check before the agentic integration).

Setup (result.json["setup"]): café stage with the station lowered to 0.784 m (setup_station_lowered.json); before play the tray
is put at --tray-pose (station frame, default the flush south-edge spot 0.25, -0.2905) and mug_1 (D00864) on it.

Own sensors only for decisions:
  pose      joint encoders + pelvis IMU leg odometry, re-anchored on static structure from the MID-360
  walk      dock -> s0 (map inflated 0.5 m + sigma + 0.10), turn to face the station, heading-held shift to s1
  perceive  standing at s1 with the arms low: head D435 RGB + depth -> SAM 3 tray / cup masks -> tray_skill.perceive_tray
            (pose kept in the odometry world frame); after raising the arms the pick re-perceives at its stop with that prior
  pick      tray_sim hosted, --grip rim (end-wall pinch from above): approach and grasp on the perceived pose carried by
            odometry; lift refused without tactile load on both hands; lift trim from the wrist FK rise
  verify    pickup counts only with tactile load AND the head camera seeing the tray rise with the hands
  carry     straight withdrawal, then the legs in station_carry_plan.json (in-place turns only at turn spots); every MID-360
            scan gates the footprint-edge clearance >= 0.10 m (robot + tray + hands; station / table_c exempt only in the
            withdrawal / final approach), turns gated on the swept circle; <= 0.12 m/s
  place     tray_sim rim place: lower at 2 cm/s until the hands' load drops below 35 %, open, lift hands, arms back; the
            head camera then checks the tray on table_c; back off 0.30 m

Priors listed in result.json: L1 (pack occupancy map, safe areas, table_c top height and box), cup mass from the pack.
Simulator state: scoring only (pelvis, tray, cups at 2 Hz; truth error of each perception record); the tray contact-force
matrix on the hand links is the simulated tactile sensor.

    python.sh crossbot/robots/g1/station_pickup.py --usd <coffee_lab.usda> --run-dir <dir> [--headless]
"""
import argparse, json, math, sys, time, traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True); ap.add_argument("--run-dir", required=True)
ap.add_argument("--raise-tray-x", type=float, default=None, help="option (c): tray x in torso_link for the stance pre-grasp raise "
                "(default: the grasp-time TRAY_X 0.30). Offline: 0.26 cuts the arms' forward moment 0.50 -> 0.33 kg m, 0.22 -> 0.16, "
                "0.18 -> 0.0; both-arm IK error 0.0 mm for 0.18-0.30")
ap.add_argument("--component-grasp", action="store_true", help="component test (coordinator 10:2x): the setup spawns the G1 so its "
                "start-up lunge ends at s1, then settle, stance fix, perception, raise, grasp, lift, 0.17 m back-off; no walk-in, no carry. "
                "Labelled 'component test: spawned at stance', not system evidence")
ap.add_argument("--walkin-pick", action="store_true", help="walk-in pick test (coordinator 11:4x): no setup placement; the G1 walks "
                "dock -> s0 -> s1 on its own sensors, picks the tray and stops after the 0.17 m back-off (no carry)")
ap.add_argument("--band-edge", default="0.50,0.65", help="stance band: pelvis-to-station-edge distance range [m] (offline hand geometry, "
                "crossbot/robots/g1/stance_band.py; coordinator 12:2x option D)")
ap.add_argument("--band-lat", type=float, default=0.30, help="stance band: max lateral offset of the pelvis from the tray centre [m]")
ap.add_argument("--band-yaw", type=float, default=8.0, help="stance band: max heading error [deg]")
ap.add_argument("--aim-edge", type=float, default=0.53, help="re-approach and stop aim: pelvis-to-edge distance [m]")
ap.add_argument("--aim-right", type=float, default=0.0, help="stop aim: lateral offset to the robot's right of the tray centre [m] "
                "(0: the band covers the measured 20-29 cm left settle and shifting right brings the stop closer to the work desk)")
ap.add_argument("--reapproach-max", type=int, default=2)
ap.add_argument("--arm-planner", default="curobo", choices=["curobo", "dls-baseline"], help="arm moves: 'curobo' = crossbot/robots/g1/"
                "curobo_arms.py service (both arms against a world from the G1's own tag-3 tray pose and head depth; a blocked plan stops the "
                "run with its reason, never a DLS fallback); 'dls-baseline' = the earlier damped-least-squares IK raise (labelled baseline)")
ap.add_argument("--curobo-port", type=int, default=18745)
ap.add_argument("--deliver", default="", help="full pipeline (Dhruv 20:15 mandate): after the verified pickup, carry to the stance computed from "
                "the PERCEIVED table TABLE:SEAT (e.g. table_b:chair_b_e1), place with tactile touchdown, verify with tag 3, back off 0.30 m")
ap.add_argument("--hand-level-pid", default="", help="kp,ki,kd[,kff] for tray_sim's IMU + encoder-FK hand-levelling PID during the carry (logged)")
ap.add_argument("--walk-hold-test", action="store_true", help="component test (Dhruv 14:02): empty-handed walk and stops only. Stand at "
                "the dock for --dock-hold s, walk the cafe route to s0, turn in place to face the station, settle at s0 and end. "
                "No raise, no perception at a stance, no manipulation. Not pickup or end-to-end evidence.")
ap.add_argument("--dock-hold", type=float, default=3.0, help="seconds of zero command at the dock before the walk")
ap.add_argument("--dock-pulses", type=int, default=0, help="DIAGNOSTIC (walk-hold test): after the dock hold, N short stops at the dock "
                "instead of the route: --pulse-v m/s straight ahead for --pulse-s s, then zero for --pulse-rest s; each checked against the "
                "inflated map first (refused -> stop)")
ap.add_argument("--pulse-v", type=float, default=0.15); ap.add_argument("--pulse-s", type=float, default=3.0); ap.add_argument("--pulse-rest", type=float, default=8.0)
ap.add_argument("--policy-attitude", default="odom", choices=["odom", "ahrs"], help="attitude fed to the lower-body policy: 'odom' = the "
                "leg odometry's attitude (raw gyro + 0.25 s accelerometer pull), 'ahrs' = attitude_filter.MahonyAHRS (pelvis IMU only, "
                "bias-corrected gyro, weak accelerometer pull, online bias) with the odometry's yaw. Navigation and gates are unchanged.")
ap.add_argument("--start-level", action="store_true", help="create the policy attitude filter before the first physics tick; at the "
                "policy's first step re-level roll/pitch from the accelerometer mean of the static IMU samples seen so far (|gyro| < 0.1 rad/s, "
                "|a| within 0.5 m/s^2 of g, at least 3); fewer -> the filter's own high-gain start, listed as F-LEVEL")
ap.add_argument("--still-bias", action="store_true", help="strict own stillness detector (1 s window): both feet in stance throughout, "
                ">= 2 s since the last foot lift (a foot leaving stance) and the last nonzero command, mean |a| within 0.2 m/s^2 of g; per axis "
                "|mean(gyro) - bias - kin| < 0.05 rad/s and std < 0.03 rad/s, where kin is the pelvis rate relative to the planted feet from the "
                "encoders (rotation of the foot-to-foot line in the pelvis frame: yaw and roll). Passing axes set (first window) or blend (0.3) the "
                "gyro offset in the odometry and the filter")
ap.add_argument("--bind-first-step", action="store_true", help="DO NOT USE (cafe_start_r4/r5: binding inside a physics step makes PhysX report spurious body rates; the run dies at 0.04 s). Was: bind the controller (views, joint targets, policy) inside the first "
                "physics-step callback in which Isaac provides the simulation view, instead of after the first app.update (which ran 5 physics "
                "ticks on the USD-authored drives first). Order only; no gain is changed. The bind then writes no joint positions/velocities (r4: "
                "state writes inside the step produced spurious body rates), only targets (= spawn pose) and gains. If binding there fails, the loop binds as before (logged)")
ap.add_argument("--dock-fix-report-only", action="store_true", help="with --dock-fix: run the 2D map matcher and the height-layered "
                "prior-map matcher on the dock-end scan and record both, but do not apply either to the estimate (layered map not yet verified)")
ap.add_argument("--delivery-test", default="", help="delivery-stance test (HB-1), empty-handed: comma list of table:seat (e.g. "
                "table_c:chair_c_s1,table_a:chair_a_w1). After the dock hold: stance computed from the robot's own scan "
                "(crossbot.robots.g1.delivery_stance), route to the pre-stance, face, re-perceive, straight slow approach, settle, live clearance "
                "checks, back off, next table. The seat is the ordered guest's seat (from the order / shared memory)")
ap.add_argument("--occupied-seats", default="", help="comma list of seats known occupied (shared memory); points near them count as people")
ap.add_argument("--dock-pose", default="", help="setup action: x,y,yaw_deg start/safe area for the G1 (moves the robot holder before play "
                "and starts the odometry there); empty = the mapped g1_dock")
ap.add_argument("--dl-max-leg", type=float, default=1.2, help="delivery test: longest straight leg between stops (each stop free at the "
                "stop-disk inflation; a stillness-gated lidar fix at every stop)")
ap.add_argument("--dl-max-leg-hard", type=float, default=2.5, help="delivery test: a straight leg may exceed --dl-max-leg only where no stop "
                "point is free at the stop-disk inflation (heavily penalised), and only if the predicted sigma at its end stays under the limit")
ap.add_argument("--dl-sigma-growth", type=float, default=0.20, help="delivery test: predicted sigma growth per metre of leg (dl_r2: 0.6 m after "
                "2.65 m from 0.15), used only to decide whether a fix is needed before the next leg")
ap.add_argument("--dl-carry-virtual", action="store_true", help="delivery test: legs and turns under the carryingTray rules computed with the "
                "VIRTUAL tray footprint (robot empty-handed; label 'virtual tray footprint, not a carry'): footprint-edge clearance >= 0.10 m + live noise "
                "on legs (live gate waits/stops), turns only where the swept circle clears 0.10 m + noise (live), target exempt on the final approach")
ap.add_argument("--dl-settle", type=float, default=8.0, help="seconds of zero command at each delivery stance")
ap.add_argument("--spawn-arms", action="store_true", help="setup action: bind the arms at the authored spawn pose (cafe stage: 0 rad = "
                "bench hold) instead of teleporting them to the tray pre-grasp pose")
ap.add_argument("--dock-after-still", action="store_true", help="the dock-hold timer starts when the stillness detector first fires "
                "(else at 20 s, listed as F-STILL)")
ap.add_argument("--dock-fix", action="store_true", help="after the dock hold: lidar fix, then the route clearance check to s0 from the "
                "robot's own estimate (recorded; the walk-hold test then continues to the stops)")
ap.add_argument("--imu-log", action="store_true", help="write the raw pelvis IMU at the physics rate to imu_full.txt (offline replay)")
ap.add_argument("--diag-policy-truth-attitude", action="store_true", help="DIAGNOSTIC ONLY, not deployable: the lower-body policy gets the "
                "simulator's true pelvis attitude and body rates instead of the IMU filter (position, navigation and every gate keep the "
                "robot's own estimate)")
ap.add_argument("--s0-settle", type=float, default=12.0, help="walk-hold test: seconds of zero command at s0 after the turn")
ap.add_argument("--walk-arms", default="cafe", choices=["cafe", "bench"], help="empty-handed arm posture: 'cafe' = tray_sim Q_INIT "
                "(tucked), 'bench' = the GR00T default upper-body hold of bench_ab/bench_circle (all 14 arm joints 0 rad, both Revo2 "
                "hands open, command 0). Applied only while empty-handed; refused together with a pick.")
ap.add_argument("--sway-rms-max", type=float, default=0.03, help="standing gate: RMS of the robot-sensed pelvis-vs-feet offset over the 5 s "
                "window must stay under this [m] (coordinator 11:4x, stationLowered/stanceDriftRule/swayGate)")
ap.add_argument("--raise-up-extra", type=float, default=0.0, help="raise the stance pre-grasp this much higher [m] (hands carried over the "
                "35 mm tray rim during the walk-in; offline sweep: 0.05 -> 3.3 cm clearance, 0.0 -> -1.7 cm)")
ap.add_argument("--no-station-keep", action="store_true", help="hold zero command during the raise (g1pick7_r2: Walk-policy "
                "station-keeping stepped and raised the drift from 3.3 to 5.7 cm)")
ap.add_argument("--tray-pose", default="0.25,-0.2905", help="tray centre in the station frame (x, y) [m]; yaw unchanged (long side along x)")
ap.add_argument("--cup-on-tray", default="0.0,0.0", help="mug_1 position on the tray floor, tray frame (x toward the far wall, y along the long side) [m]")
ap.add_argument("--s0", default="4.40,9.85", help="open spot where the G1 turns to face the station (full 0.5 m disk) [m]")
ap.add_argument("--s1-y", type=float, default=10.45, help="y where the straight final approach to the tray starts [m]")
ap.add_argument("--grip", default="rim", choices=["rim", "bottom"])
ap.add_argument("--v-max", type=float, default=0.25)
ap.add_argument("--track-margin", type=float, default=0.10, help="route planned on the map inflated by disk + own sigma + this [m]"); ap.add_argument("--leg-timeout", type=float, default=240.0)
ap.add_argument("--max-sim", type=float, default=600.0); ap.add_argument("--cam-hz", type=float, default=10.0)
ap.add_argument("--sam3-port", type=int, default=18741, help="SAM 3 segmentation service on this machine")
ap.add_argument("--headless", action="store_true"); ap.add_argument("--drift-frac", type=float, default=None)
ap.add_argument("--anchor-sigma", type=float, default=0.30, help="stop and re-anchor on static structure when own sigma exceeds this")
ap.add_argument("--no-anchor", action="store_true")
ap.add_argument("--anchor-source", default="lidar", choices=["lidar", "depth"], help="MID-360 (360 deg, torso) or head D435 depth")
ap.add_argument("--match-every", type=float, default=0.5, help="continuous matching period while walking [s] (lidar only; 0 = off)")
ap.add_argument("--match-max-wz", type=float, default=0.25, help="skip walking matches while the low-passed yaw rate exceeds this [rad/s]")
a = ap.parse_args()
run = Path(a.run_dir); run.mkdir(parents=True, exist_ok=True)
RES = {"what": "G1 pickup at the lowered café station on its own sensors (skill-level check, one robot, no teams)", "argv": sys.argv, "events": [],
       "legs": [], "pose_source": None, "fallbacks": [], "truth": [],
       "perception": [],
       "simulator_reads": ["scoring only: pelvis, feet, tray and cup poses at 2 Hz; truth error of each perception record",
                           "tray contact force matrix on the hand links (simulated tactile sensing, pre-lift grasp check)"]}


def _rp_xyzw(q):
    x, y, z, w = (float(v) for v in q)
    return math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))


def ev(kind_, /, **kw):
    kw.update(kind=kind_, wall=round(time.time(), 2)); RES["events"].append(kw); print("EV", json.dumps(kw, default=str), flush=True)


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

    if a.walk_arms == "bench" and not a.walk_hold_test:
        raise SystemExit("--walk-arms bench is for the empty-handed walk-hold test only (no tray, no manipulation)")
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

    # setup placement (before play): tray at the flush south-edge spot, the setup's cup on it
    def _find(ident):
        for p_ in stage.Traverse():
            d_ = p_.GetCustomDataByKey("crossbot:id")
            if d_ == ident:
                return p_
        return None
    lay = json.loads((REPO / "envs" / "coffee_lab" / "maps" / "coffee_lab_semantic.json").read_text())
    st_xy = lay["xarm_station"]["pos"]; top = float(lay["xarm_station"]["table_top_height"])
    tx_, ty_ = (float(v) for v in a.tray_pose.split(",")); cx_, cy_ = (float(v) for v in a.cup_on_tray.split(","))
    tray_p, cup_p = _find("tray"), _find("mug_1")
    if tray_p is None or cup_p is None:
        raise SystemExit("tray or mug_1 not tagged in the stage")
    tray_w = (st_xy[0] + tx_, st_xy[1] + ty_, top)
    tray_p.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*tray_w))
    # tray frame x = world +y (rotateZ 90), tray y = world -x; floor top = top + 8 mm
    cup_w = (tray_w[0] - cy_, tray_w[1] + cx_, top + 0.008)
    cup_p.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*cup_w))
    RES["setup"] = {"station_setup": "envs/coffee_lab/setup_station_lowered.json (top 0.784 m, open toe space)", "tray_station_xy": [tx_, ty_],
                    "tray_world": tray_w, "cup": "mug_1 (D00864 open cup) placed by the setup on the tray, not by the xArm", "cup_tray_xy": [cx_, cy_],
                    "cup_world": cup_w, "station_south_edge_y": st_xy[1] - 0.455}
    ev("setup", **RES["setup"])
    for _ in range(10):
        app.update()

    SPAWN = None
    if a.dock_pose:
        from crossbot.robots.g1.start_sequence import move_g1_start
        _dp = [float(v) for v in a.dock_pose.split(",")]
        RES["dock_move"] = move_g1_start(stage, _dp)
        SPAWN = list(_dp)
        RES.setdefault("setup_actions", []).append(f"G1 start/safe area moved from {RES['dock_move']['old']} to {_dp} (robot start pose, not furniture)")
        ev("dock_moved", **RES["dock_move"])
    if a.walkin_pick and a.component_grasp:
        raise SystemExit("--walkin-pick and --component-grasp are exclusive")
    if a.walkin_pick:
        RES["walkin_test"] = {"label": "walk-in pick test: walks dock -> s0 -> s1 itself, stops after the 0.17 m back-off (skill level, no carry)",
                              "not_system_evidence": True}
        ev("walkin_test", **RES["walkin_test"])
    if a.component_grasp:
        # The setup cannot spawn the G1 at s1: the lower-body policy lunges 1.02 m forward and 0.33 m left in its first 3 s (16 of 16
        # earlier station runs, truth), and the spot that far behind s1 is inside the work desk. So the G1 starts at the dock as usual,
        # the lunge ends in open floor, and at 4 s the setup places the standing robot at s1 facing the station (root pose rotated
        # about z and moved, joint state and tilt kept). Setup action only; every decision afterwards uses own sensors.
        RES["component_test"] = {"label": "component test: spawned at stance", "not_system_evidence": True,
                                 "how": "dock start; once its own zero-velocity detector reports the feet still after the start-up lunge (latest 20 s) the setup places the standing G1 at s1 facing +y "
                                        "(root moved and rotated about z and set at rest, joints and tilt unchanged); odometry restarts at that setup pose; then "
                                        "only encoders, IMU, lidar, head camera and touch", "scope": "settle, stance fix, perception, raise, grasp, lift, 0.17 m back-off"}
        ev("component_test", **RES["component_test"])

    host = HostCtx(app, stage, run, 200, a)
    body = CafeG1Body(host, odometry="leg", start_pose=SPAWN, argv_extra=["--grip", a.grip, "--rim-up", "0.04", "--carry-clearance", "0.03"]
                      + (["--init-arms", "spawn"] if a.spawn_arms else []) + (["--hand-level-pid", a.hand_level_pid] if a.hand_level_pid else []) + (["--bind-state", "keep"] if a.bind_first_step else []))
    if a.spawn_arms:
        RES.setdefault("setup_actions", []).append("arms bound at the authored spawn pose (0 rad, bench hold): no teleport to the pre-grasp pose at bind")
    body.setup(stage, host, host.lab_frame)
    ARMS = None
    RES["arm_planner"] = {"mode": a.arm_planner, "plans": []}
    if a.arm_planner == "curobo":                  # no DLS fallback: without the planner the run stops here
        from crossbot.robots.g1.curobo_arms import G1ArmsClient, world_from_sensors as CU_world, JOINTS as CU_JOINTS
        try:
            ARMS = G1ArmsClient(port=a.curobo_port); RES["arm_planner"]["ping"] = ARMS.ping()
        except Exception as ex_:
            RES["stopped"] = f"arm planner unavailable (cuRobo service on port {a.curobo_port}): {ex_}"; print("CUROBO_UNAVAILABLE", ex_, flush=True)
            (run / "result.json").write_text(json.dumps(RES, default=str)); raise SystemExit(RES["stopped"])
    else:
        RES["arm_planner"]["label"] = "BASELINE: damped-least-squares IK raise without an obstacle model"
    if a.drift_frac is not None:
        body.odom.drift_frac = float(a.drift_frac)
    RES["pose_source"] = body.pose_source
    RES["fallbacks"].append(body.pose_fallback)
    if a.imu_log:
        body.odom.imu_log = open(run / "imu_full.txt", "w", buffering=1 << 16)
    if a.policy_attitude == "ahrs" and a.start_level:
        # created before the first physics tick, so the policy never reads the odometry attitude (setup, before the sim runs)
        from crossbot.robots.g1.attitude_filter import MahonyAHRS
        _od0 = body.odom
        _od0.policy_ahrs = MahonyAHRS(bias0=getattr(_od0, "gyro_bias", np.zeros(3)).copy())
        _orig_att0 = body.e["state_est"]
        START = {"first_call": None}
        def _ahrs_state0(_orig=_orig_att0, _od=_od0):
            tr_e, w_e = _orig(); ah = _od.policy_ahrs
            if START["first_call"] is None:              # the policy's first step: level from the static samples seen so far
                info = ah.level_from_static(_od.yaw) if ah.first else {"n_samples": 0, "n_static": 0, "levelled": False}
                info["imu_started"] = ah.q is not None or bool(ah.first)
                try:                                     # SCORING ONLY
                    rt_ = body.ns["npy"](body.e["art"].get_root_transforms())[0]
                    rr_t, pp_t = (math.degrees(v) for v in _rp_xyzw(rt_[3:7]))
                    info["truth_roll_pitch_deg"] = [round(rr_t, 3), round(pp_t, 3)]
                    if ah.q is not None:
                        rr_, pp_ = (math.degrees(v) for v in ah.roll_pitch())
                        info["filter_minus_truth_deg"] = [round(rr_ - rr_t, 3), round(pp_ - pp_t, 3)]
                except Exception:
                    pass
                START["first_call"] = info
            if ah.q is None:
                return tr_e, w_e
            return np.concatenate([np.asarray(tr_e, float)[:3], ah.xyzw_with_yaw(_od.yaw)]), ah.gyro_c.copy()
        body.e["state_est"] = _ahrs_state0
    if a.component_grasp:
        RES["fallbacks"].append({"id": "L-SPAWN", "where": "component test setup", "why": "the setup places the standing G1 at s1 at 4 s and odometry restarts at that pose (setup prior)"})
    RES["fallbacks"].append({"id": "L1", "where": "station pickup planning", "why": "pack occupancy map and seat positions (layout prior) for routes and clearance"})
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
    tx_w, ty_w = tray_w[0], tray_w[1]
    fixed = {"wide": ((2.3, 8.6, 2.5), (4.4, 10.6, 0.6)), "station": ((tx_w - 1.6, ty_w - 1.9, 1.7), (tx_w - 0.1, ty_w - 0.2, 0.85)),
             "hands": ((tx_w + 0.75, ty_w - 0.75, 1.15), (tx_w, ty_w - 0.05, 0.84)), "hands_w": ((tx_w - 0.75, ty_w - 0.70, 1.10), (tx_w, ty_w - 0.05, 0.84))}
    if a.walk_hold_test:                       # hands-visible close views of the two stops (fixed, no robot tracking)
        fixed["dock_close"] = ((1.85 + 1.25, 11.25 - 1.55, 1.40), (1.85, 11.25, 0.78))
        fixed["dock_feet"] = ((1.85 + 1.30, 11.25 - 0.70, 0.40), (1.85, 10.85, 0.05))
        s0_ = [float(v) for v in a.s0.split(",")]
        fixed["s0_close"] = ((s0_[0] - 1.40, s0_[1] - 0.95, 1.45), (s0_[0], s0_[1], 0.75))
    anns = {}
    for n, (eye, tgt) in fixed.items():
        pth = f"/World/G1PickupCams/{n}"; cam = UsdGeom.Camera.Define(stage, pth)
        cam.GetFocalLengthAttr().Set(14.0 if n in ("wide", "station", "dock_close", "s0_close", "dock_feet") else 18.0); cam.GetHorizontalApertureAttr().Set(20.955); cam.GetVerticalApertureAttr().Set(11.79)
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))
        set_camera_view(eye=list(eye), target=list(tgt), camera_prim_path=pth)
        rp = rep.create.render_product(pth, (W_, H_)); an = rep.AnnotatorRegistry.get_annotator("rgb"); an.attach([rp]); anns[n] = an
    head_depth = None; head_hi = None
    for pth in body.cameras()[:1]:
        rp = rep.create.render_product(pth, (640, 360)); an = rep.AnnotatorRegistry.get_annotator("rgb"); an.attach([rp]); anns["g1_head"] = an
        head_depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"); head_depth.attach([rp])
        # the same head camera at 1280x720 (a D435 colour mode), used only for the tray's ArUco tag (16 px at 640x360 was
        # detected in 2 of 7 recorded stance frames); not recorded, not given to SAM 3
        rp_hi = rep.create.render_product(pth, (1280, 720)); head_hi = rep.AnnotatorRegistry.get_annotator("rgb"); head_hi.attach([rp_hi])
        hc = UsdGeom.Camera(stage.GetPrimAtPath(pth))
        FX = float(hc.GetFocalLengthAttr().Get()) / float(hc.GetHorizontalApertureAttr().Get()) * 640.0
    rec = JpegRec(str(run / "rec"))
    # ---- own tray perception: head camera RGB + depth -> SAM 3 tray/cup masks -> plane/rectangle fit (tray_skill deploy path)
    from crossbot.robots.g1 import model as M_
    from crossbot.robots.g1 import tray_skill as TSk                 # package modules (relative imports); same as tray_sim
    from crossbot.robots.g1 import tray_perception as TPmod
    from crossbot.perception.sam3_client import Sam3Client
    _kf = Path.home() / ".config" / "crossbot" / "sam3_server.key"           # same convention as the Go2 and station perception
    _key = __import__("os").environ.get("SAM3_SERVER_KEY") or (_kf.read_text().strip() if _kf.exists() else "")
    SEG = Sam3Client(a.sam3_port, key=_key or None, timeout_s=30); del _key
    SKILL = TSk.G1TraySkill(ctrl=None, spec=body.ns["TRAY"])
    K_HEAD = np.array([[FX, 0.0, 320.0], [0.0, FX, 180.0], [0.0, 0.0, 1.0]])
    R_LO = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float) @ np.diag([1.0, -1.0, -1.0])    # d435_link <- optical (x right, y down, z fwd)

    def est_torso():
        """World <- torso_link from the ESTIMATED pelvis pose (leg-inertial odometry) and waist encoders."""
        e_ = body.e; qn = body.ns["npy"](e_["art"].get_dof_positions())[0]
        T_wp = np.eye(4); rx = body.odom.root_xyzw(); T_wp[:3, :3] = body.ns["quat_xyzw_to_matrix"](rx[3:7]); T_wp[:3, 3] = rx[:3]
        return T_wp @ body.ns["model"].transform("pelvis", "torso_link", {n: float(qn[e_["dof"][n]]) for n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")})

    def perceive(tag, t, prior=None):
        """One head frame -> (TrayPerception, world<-tray in the odometry frame) or (None, reason). Never reads simulator state
        for the estimate; the truth error is appended to the record for scoring only."""
        rgb_ = anns["g1_head"].get_data(); dd_ = head_depth.get_data() if head_depth is not None else None
        r_ = {"tag": tag, "t": round(t, 2)}
        if rgb_ is None or dd_ is None or not getattr(rgb_, "size", 0) or not getattr(dd_, "size", 0):
            r_.update(ok=False, reason="no head frame"); RES["perception"].append(r_); return None, r_["reason"]
        T_w_t = est_torso()
        T_t_o = body.ns["model"].transform("torso_link", "d435_link", {}); T_t_o[:3, :3] = T_t_o[:3, :3] @ R_LO
        dm = np.asarray(dd_, float)
        mm = np.where(np.isfinite(dm) & (dm > 0.1) & (dm < 10.0), dm * 1000.0, 0.0).astype(np.uint16)
        hf = TSk.HeadFrame.from_hal({"rgb": np.asarray(rgb_)[..., :3], "aligned_mm": mm}, K_HEAD, T_t_o, T_w_t[:3, :3], stamp_s=t)
        t0_ = time.time()
        try:
            tp_ = SKILL.perceive_tray(hf, SEG, prior=prior, with_cups=True)
            SKILL.check_grasp_observable(tp_)
        except TSk.TraySkillError as ex:
            r_.update(ok=False, reason=str(ex), latency_s=round(time.time() - t0_, 2)); RES["perception"].append(r_)
            ev("perceive_failed", **r_); return None, str(ex)
        W_ = T_w_t @ tp_.T_torso_tray
        r_.update(ok=True, latency_s=round(time.time() - t0_, 2), score=round(tp_.score, 3), tray_world_est=np.round(W_[:3, 3], 4).tolist(),
                  yaw_deg=round(math.degrees(math.atan2(W_[1, 0], W_[0, 0])), 2), tilt_deg=None if tp_.tilt_deg is None else round(tp_.tilt_deg, 2),
                  partial=dict(tp_.estimate.partial), mask_border=tp_.mask_border, prior_consistency=tp_.prior_consistency,
                  cups=tp_.cups, cups_on_tray=sum(1 for c in tp_.cups if c.get("on_tray")))
        try:                                    # scoring only: odometry + perception error against the simulator tray pose
            Tt_ = body.ns["pose"](body.e["tray_v"]); r_["truth_err_scoring_only"] = TPmod.pose_error(W_, Tt_)
        except Exception as ex:
            r_["truth_err_scoring_only"] = f"unavailable: {ex}"
        RES["perception"].append(r_); ev("perceived", **{k: r_[k] for k in ("tag", "t", "score", "tray_world_est", "yaw_deg", "cups_on_tray", "truth_err_scoring_only")})
        return tp_, W_
    from crossbot.perception import fiducials as FID
    # tray model (layout prior L1): the tag sticker in the tray frame (tray root = centre of the base bottom, x = away from the
    # near wall), read from the tray asset: rotation tag->tray and offset (0.0953, -0.1553, 0.0086) m
    T_TRAY_TAG = np.array([[0.0, 1.0, 0.0, 0.0953], [-1.0, 0.0, 0.0, -0.1553], [0.0, 0.0, 1.0, 0.0086], [0.0, 0.0, 0.0, 1.0]])
    TRAY_HALF_LEN = 0.1645                       # tray x half-length (near wall flush with the station edge)
    TOP_Z = 0.784                                # station top (setup_station_lowered.json, layout prior L1)

    def tag_measure(why, t):
        """Tray pose from its ArUco tag 3 in the 1280x720 head stream (Dhruv 12:36: primary stance and grasp reference). Plane
        solve on the tray floor plane (top + 8.6 mm), upright; world <- tray in the ESTIMATED frame. None + reason if not seen."""
        rec_ = {"why": why, "t": round(t, 2)}
        img = head_hi.get_data() if head_hi is not None else None
        if img is None or not getattr(img, "size", 0):
            rec_.update(ok=False, reason="no hi-res head frame"); RES.setdefault("tag", []).append(rec_); return None, rec_
        T_t_o = body.ns["model"].transform("torso_link", "d435_link", {}); T_t_o[:3, :3] = T_t_o[:3, :3] @ R_LO
        T_wc = est_torso() @ T_t_o
        K_hi = np.array([[2.0 * FX, 0.0, 640.0], [0.0, 2.0 * FX, 360.0], [0.0, 0.0, 1.0]])
        dets = [x for x in FID.detect(np.asarray(img)[..., :3], K_hi, T_wc) if x["id"] == 3]
        if not dets:
            rec_.update(ok=False, reason="tag 3 not detected"); RES.setdefault("tag", []).append(rec_); ev("tag_missing", **rec_); return None, rec_
        dt_ = dets[0]; M = FID.plane_pose(dt_, K_hi, T_wc, TOP_Z + 0.0086)
        if M is None:
            rec_.update(ok=False, reason="plane solve failed"); RES.setdefault("tag", []).append(rec_); return None, rec_
        W_ = M @ np.linalg.inv(T_TRAY_TAG); W_[2, 3] = TOP_Z
        rec_.update(ok=True, side_px=round(dt_["side_px"], 1), reproj_px=round(dt_["reproj_px"], 3), range_m=round(dt_["range_m"], 3),
                    tray_world_est=np.round(W_[:3, 3], 4).tolist(), yaw_deg=round(math.degrees(math.atan2(W_[1, 0], W_[0, 0])), 2))
        try:                                    # scoring only
            rec_["truth_err_scoring_only"] = TPmod.pose_error(W_, body.ns["pose"](body.e["tray_v"]))
        except Exception as ex:
            rec_["truth_err_scoring_only"] = f"unavailable: {ex}"
        RES.setdefault("tag", []).append(rec_); ev("tag_measured", **rec_)
        try:
            import cv2 as _cv2
            _cv2.imwrite(str(run / f"tag_{why}_{int(t * 100)}.png"), _cv2.cvtColor(np.ascontiguousarray(np.asarray(img)[..., :3]), _cv2.COLOR_RGB2BGR))
        except Exception:
            pass
        return W_, rec_

    def head_edge(t, n_):
        """Pelvis-to-station-edge distance from the head depth: points 0.70-0.80 m high in a central strip |lateral| < 0.10 m
        (between the hands), forward 0.20-1.2 m, and more than 0.25 m from either wrist (encoder FK; g1walkin2_r1 read its own
        hands at 0.23 m as the edge). Saves the depth frame and an image with the selected points marked."""
        dd = head_depth.get_data() if head_depth is not None else None
        if dd is None or not getattr(dd, "size", 0):
            return {"edge_m": None, "reason": "no depth frame"}
        dd = np.asarray(dd, float); H_, W2 = dd.shape; v_, u_ = np.mgrid[0:H_, 0:W2]
        ok = np.isfinite(dd) & (dd > 0.2) & (dd < 8.0)
        z = dd[ok]; x = (u_[ok] - 320.0) / FX * z; y = -(v_[ok] - 180.0) / FX * z
        e_ = body.e; qn = body.ns["npy"](e_["art"].get_dof_positions())[0]
        qd = {nm: float(qn[i]) for nm, i in e_["dof"].items() if nm.endswith("_joint")}
        T_wp = np.eye(4); rx = body.odom.root_xyzw(); T_wp[:3, :3] = body.ns["quat_xyzw_to_matrix"](rx[3:7]); T_wp[:3, 3] = rx[:3]
        T_wl = T_wp @ body.ns["model"].transform("pelvis", "d435_link", qd)
        P = (T_wl[:3, :3] @ (R_LC @ np.stack([x, y, -z], 1).T)).T + T_wl[:3, 3]
        wr = [(T_wp @ body.ns["model"].transform("pelvis", f"{s_}_wrist_yaw_link", qd))[:3, 3] for s_ in ("left", "right")]
        p_ = body.pose_lab(); h_ = math.radians(p_[3]); fw = np.array([math.cos(h_), math.sin(h_)]); lt = np.array([-math.sin(h_), math.cos(h_)])
        rel_ = P[:, :2] - np.array(p_[:2]); f_ = rel_ @ fw; l_ = rel_ @ lt
        far_hands = np.ones(len(P), bool)
        for w_ in wr:
            far_hands &= np.linalg.norm(P - w_, axis=1) > 0.25
        m_ = (P[:, 2] > 0.70) & (P[:, 2] < 0.80) & (np.abs(l_) < 0.10) & (f_ > 0.20) & (f_ < 1.2) & far_hands
        out = {"edge_points": int(m_.sum()), "hand_points_excluded": int(((P[:, 2] > 0.70) & (P[:, 2] < 0.80) & (f_ > 0.20) & ~far_hands).sum()),
               "edge_m": None, "wrists_fwd_m": [round(float((w_[:2] - np.array(p_[:2])) @ fw), 3) for w_ in wr]}
        if m_.sum() >= 30:
            e5 = float(np.percentile(f_[m_], 5)); near = f_[m_][f_[m_] < e5 + 0.02]
            out.update(edge_m=round(e5, 4), edge_noise_m=round(float(np.std(near)), 4))
        try:
            np.save(run / f"accept_{n_}_depth.npy", dd.astype(np.float16))
            import cv2 as _cv2
            vis = np.clip((dd - 0.3) / 2.0, 0, 1); vis = (255 * (1 - vis)).astype(np.uint8); vis = _cv2.cvtColor(vis, _cv2.COLOR_GRAY2BGR)
            uu, vv = u_[ok], v_[ok]
            vis[vv[m_], uu[m_]] = (0, 0, 255)                         # red: points used for the edge
            if out["edge_m"] is not None:
                sel = m_ & (f_ < out["edge_m"] + 0.01); vis[vv[sel], uu[sel]] = (0, 255, 255)   # yellow: the detected edge
            _cv2.imwrite(str(run / f"accept_{n_}_edge.png"), vis); out["image"] = f"accept_{n_}_edge.png"
        except Exception as ex:
            out["image_error"] = str(ex)
        return out

    from crossbot.sensors.static_map_match import StaticMapMatcher
    # lidar: map surfaces are 5 cm cells, so long-range wall returns sit 3-5 cm from edge-cell centres (g1_sb3: median 0.050 m
    # on matches that halved the true error); clutter below 0.3 m (chair and table legs) is dropped
    MATCH = StaticMapMatcher(REPO / "envs" / "coffee_lab" / "maps" / "coffee_lab.yaml",
                             z_band=(0.3, 2.4) if a.anchor_source == "lidar" else (0.15, 1.3),
                             max_resid_m=0.055 if a.anchor_source == "lidar" else 0.035)
    (run / "anchors").mkdir(exist_ok=True)
    from crossbot.sensors.scan_to_scan import ScanRegistrar2D
    REG = ScanRegistrar2D()
    from crossbot.robots.g1.stance_rule import StanceDriftRule
    SRULE = StanceDriftRule()
    RAISE_S = 15.0                                # attempt 7 (a): slow arm raise to the rim pre-grasp
    SK_ON_M, SK_OFF_M, SK_VMIN, SK_VMAX = 0.03, 0.015, 0.055, 0.10   # attempt 7 (b): station-keeping hysteresis and speeds                     # stationary MID-360 scan-to-scan fixes at the stance (coordinator 08:2x)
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

    def feet_now():
        """Pelvis-frame soles from the joint encoders, and their heights in the gravity frame (estimated attitude)."""
        from crossbot.robots.g1.odometry import foot_positions as _fp
        e_ = body.e; qn = body.ns["npy"](e_["art"].get_dof_positions())[0]
        qd = {n: float(qn[i]) for n, i in e_["dof"].items() if n.endswith("_joint")}
        fb = _fp(body.ns["model"], qd); Rw = body.odom.R_wb()
        # tilt-corrected: rotate the soles by the estimated roll/pitch (yaw is applied by the rule), so a pelvis that rocks over
        # planted feet is not read as foot motion (g1pick9_r2: +-4 deg pitch rocking read as both feet moving 5.4 cm)
        yw = math.atan2(Rw[1, 0], Rw[0, 0]); c_, s_ = math.cos(yw), math.sin(yw)
        Rt = np.array([[c_, s_, 0.0], [-s_, c_, 0.0], [0.0, 0.0, 1.0]]) @ Rw
        return {k: Rt @ np.asarray(v, float) for k, v in fb.items()}, {k: float((Rw @ np.asarray(v, float))[2]) for k, v in fb.items()}

    HR = {"last": -1e9, "f": None}

    def hr_log(t):
        """50 Hz record around the stance, raise and grasp: what the walking policy sees (state_est attitude + gyro), the
        odometry's raw/calibrated rates, both soles from the encoders (raw pelvis frame and tilt-corrected), the stance-rule
        terms, the command. The simulator columns are for scoring after the run only and feed nothing."""
        if HR["f"] is None:
            HR["f"] = open(run / "hirate.jsonl", "w", buffering=1)
        e_ = body.e; od_ = body.odom
        st_ = e_.get("state_est"); tr_, wb_ = st_() if st_ is not None else (od_.root_xyzw(), od_.gyro)
        qn = body.ns["npy"](e_["art"].get_dof_positions())[0]
        from crossbot.robots.g1.odometry import foot_positions as _fp
        fb_raw = _fp(body.ns["model"], {n: float(qn[i]) for n, i in e_["dof"].items() if n.endswith("_joint")})
        fb_t, fh_ = feet_now()
        row = {"t": round(t, 3), "phase": phase, "phase_tray": e_.get("phase"),
               "policy_att_xyzw": [round(float(v), 5) for v in np.asarray(tr_, float)[3:7]], "policy_pos": [round(float(v), 4) for v in np.asarray(tr_, float)[:3]],
               "policy_gyro": [round(float(v), 5) for v in np.asarray(wb_, float)],
               "accel": [round(float(v), 4) for v in np.asarray(getattr(od_, "accel", np.zeros(3)), float)],
               "q_upper": {n: round(float(qn[i]), 4) for n, i in e_["dof"].items() if ("shoulder" in n or "elbow" in n or "wrist" in n or "waist" in n) and n.endswith("_joint")}, "gyro_bias": [round(float(v), 5) for v in getattr(od_, "gyro_bias", np.zeros(3))],
               "zupt": bool(getattr(od_, "zupt_active", False)), "still_s": round(float(getattr(od_, "still_s", 0.0)), 3), "stance": list(od_.stance),
               "soles_raw": {k: [round(float(x), 4) for x in v] for k, v in fb_raw.items()},
               "soles_tilt": {k: [round(float(x), 4) for x in v] for k, v in fb_t.items()}, "sole_h": {k: round(v, 4) for k, v in fh_.items()},
               "rule": SRULE.check(p[:2], math.radians(p[3]), fb_t, fh_) if SRULE.ref is not None else None,
               "cmd": list(e_.get("ext_cmd") or (0.0, 0.0, 0.0)), "lower_policy": getattr(getattr(e_.get("ctrl"), "lower", None), "last_policy", None)}
        try:                                         # SCORING ONLY
            rt_ = body.ns["npy"](e_["art"].get_root_transforms())[0]; lt_ = body.ns["npy"](e_["art"].get_link_transforms())[0]
            vt_ = body.ns["npy"](e_["art"].get_root_velocities())[0]
            Rt_ = body.ns["quat_xyzw_to_matrix"](rt_[3:7])
            row["truth_scoring_only"] = {"root": [round(float(v), 5) for v in rt_[:7]], "gyro_b": [round(float(v), 5) for v in Rt_.T @ vt_[3:6]],
                                         "angvel_world": [round(float(v), 5) for v in vt_[3:6]],
                                         "feet": {s_: [round(float(v), 4) for v in lt_[e_["L"][f"{s_}_ankle_roll_link"], :3]] for s_ in ("left", "right")}}
        except Exception:
            pass
        HR["f"].write(json.dumps(row) + "\n")

    def set_rule_ref(t, why):
        fb, fh_r = feet_now(); p_ = body.pose_lab()
        SRULE.set_reference(p_[:2], math.radians(p_[3]), fb, fh_r)
        ev("stance_rule_ref", sim_t=t, why=why, est=p_, feet_b={k: [round(float(x), 4) for x in v[:2]] for k, v in fb.items()})

    def rule_check(t):
        fb, fh = feet_now(); p_ = body.pose_lab()
        c_ = SRULE.check(p_[:2], math.radians(p_[3]), fb, fh)
        RES["stance_rule_max"] = {k: max(float(RES.get("stance_rule_max", {}).get(k, 0.0)), float(v)) for k, v in
                                  (("foot_m", max(c_["foot_m"].values())), ("base_m", c_["base_m"]), ("pelvis_rel_feet_m", c_["pelvis_rel_feet_m"]), ("lift_m", c_["lift_m"]))}
        job["rule_last"] = c_
        return c_

    def s2s_fix(t, why, apply):
        """Register the latest MID-360 scan to the stance reference; apply=True shifts the estimate onto the reference frame
        (the frame the tray was perceived in). Logged every call; sigma unchanged (absolute accuracy stays the map fix's)."""
        pw_ = lidar_points(); p_ = body.pose_lab(); sg_ = body.pose_sigma()
        r_ = REG.register(pw_, p_[:2], p_[:2]) if pw_ is not None else {"ok": False, "reason": "no lidar scan"}
        rec_ = {"t": round(t, 2), "why": why, "est_before": p_, **r_}
        if r_.get("ok") and apply and why in ("pre_pick", "pick") and math.hypot(r_["dx"], r_["dy"]) > 0.02:
            # coordinator 11:4x (stanceDriftRule/lidarFixDuringRaise): the torso lidar pitches with the body; fixes > 2 cm during
            # the raise and the hosted pick are rejected (g1pick15_r1: a 5.1 cm wrong-way fix); odometry carries on
            rec_["rejected"] = f"fix {math.hypot(r_['dx'], r_['dy']) * 100:.1f} cm > 2 cm during {why}"; apply = False
        if r_.get("ok") and apply:
            body.odom.correct(r_["dx"], r_["dy"], math.radians(r_["dyaw_deg"]), float(sg_["xy_m"]))
            rec_["applied"] = True; rec_["est_after"] = body.pose_lab()
        RES.setdefault("s2s", []).append(rec_)
        return r_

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

    # ---- carrying: planned legs (map prior, offline) + live footprint-edge clearance from the MID-360 and head depth
    from crossbot.robots.g1 import carry_clearance as CCm
    CPLAN = json.loads((REPO / "crossbot" / "robots" / "g1" / "station_carry_plan.json").read_text())
    FOOT = np.asarray(CPLAN["footprint_pelvis_m"], float); R_SW = CCm.swept_radius(FOOT)
    ST_BOX = (st_xy[0] - 0.915 - 0.06, st_xy[0] + 0.915 + 0.06, st_xy[1] - 0.455 - 0.06, st_xy[1] + 0.455 + 0.06)   # pick surface
    TC_BOX = [v + dv for v, dv in zip(CPLAN["target"]["box_world"], (-0.06, 0.06, -0.06, 0.06))]                      # target surface
    TGT = {"box": TC_BOX, "source": "station_carry_plan.json (table_c, authored)"}   # replaced by the PERCEIVED table once a delivery computes it

    def rect_inside_m(xy, rect):
        """Signed distance inside a table rectangle {centre, size, yaw_deg} (positive inside) for (N,2) or (2,) points."""
        xy_ = np.atleast_2d(np.asarray(xy, float)); c_ = np.asarray(rect["centre"], float); yw_ = math.radians(float(rect["yaw_deg"]))
        dd_ = xy_ - c_; u_ = dd_ @ np.array([math.cos(yw_), math.sin(yw_)]); v_ = dd_ @ np.array([-math.sin(yw_), math.cos(yw_)])
        out_ = np.minimum(float(rect["size"][0]) / 2 - np.abs(u_), float(rect["size"][1]) / 2 - np.abs(v_))
        return out_ if np.ndim(xy) > 1 else float(out_[0])
    RES["carry"] = {"plan": {k: CPLAN[k] for k in ("source", "need_m", "need_note", "withdraw", "legs", "target", "people")},
                    "footprint_pelvis_m": FOOT.tolist(), "swept_radius_m": round(R_SW, 3), "rule": "furniture >= 0.10 m + the scan noise term (2-sigma, logged per scan) from the footprint edge, <= 0.15 m/s; turns only where the swept circle clears 0.10 m; target surface exempt in the final approach and placement",
                    "sensed": [], "min_sensed": None}
    gate_state = {"last_scan": -1}

    def sensor_points_world():
        """MID-360 (all ranges; own body removed later by the footprint) and head depth, in the world through the ESTIMATED pose.
        Returns (N x 3 world points, N x 2 [source 0 lidar / 1 head depth, range from that sensor])."""
        out, meta = [], []
        sc_ = lid["scan"]
        if sc_ is not None:
            p_ = np.asarray(sc_.xyz, float); p_ = p_[np.isfinite(p_).all(1) & (np.linalg.norm(p_, axis=1) > 0.05)]
            e_ = body.e; qn = body.ns["npy"](e_["art"].get_dof_positions())[0]
            T_wp = np.eye(4); rx = body.odom.root_xyzw(); T_wp[:3, :3] = body.ns["quat_xyzw_to_matrix"](rx[3:7]); T_wp[:3, 3] = rx[:3]
            T_wl = T_wp @ body.ns["model"].transform("pelvis", "mid360_link", {n: float(qn[e_["dof"][n]]) for n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")})
            out.append((T_wl[:3, :3] @ p_.T).T + T_wl[:3, 3]); meta.append(np.stack([np.zeros(len(p_)), np.linalg.norm(p_, axis=1)], 1))
        hp = head_points(step=6)
        if hp is not None:
            T_hc = est_torso() @ body.ns["model"].transform("torso_link", "d435_link", {})
            out.append(hp); meta.append(np.stack([np.ones(len(hp)), np.linalg.norm(hp - T_hc[:3, 3], axis=1)], 1))
        return (np.vstack(out), np.vstack(meta)) if out else (None, None)

    def in_box(W, bx):
        return (W[:, 0] >= bx[0]) & (W[:, 0] <= bx[1]) & (W[:, 1] >= bx[2]) & (W[:, 1] <= bx[3])

    def body_frame_points(phase_):
        Wp, Mp = sensor_points_world()
        if Wp is None:
            return None, None
        k_ = (Wp[:, 2] > 0.05) & (Wp[:, 2] < 1.9)                               # floor and ceiling out
        if phase_ == "c_withdraw":
            k_ &= ~in_box(Wp, ST_BOX)
        elif phase_ in ("c_final", "c_place_wait"):
            k_ &= ~in_box(Wp, TGT["box"])
        Wp, Mp = Wp[k_], Mp[k_]
        pe = body.pose_lab(); yw = math.radians(pe[3]); c_, s_ = math.cos(yw), math.sin(yw)
        D = Wp[:, :2] - np.array(pe[:2])
        return np.stack([c_ * D[:, 0] + s_ * D[:, 1], -s_ * D[:, 0] + c_ * D[:, 1]], 1), Mp

    def stance_stop_disk(t, W_tray):
        """Robot-sensed stop disk at the settled stance: MID-360 + head depth in the estimated frame; the target surface
        (station in front of the tray's near edge, located from the tag when seen) and the robot itself (carry footprint,
        0.25 m around each wrist) are excluded; 0.5 m + the nearest point's 2-sigma sensor noise."""
        Wp, Mp = sensor_points_world()
        if Wp is None:
            return {"ok": False, "why": "no sensor points"}
        k_ = (Wp[:, 2] > 0.05) & (Wp[:, 2] < 1.9); Wp, Mp = Wp[k_], Mp[k_]
        if W_tray is not None:
            c_ = W_tray[:2, 3]; ux = W_tray[:2, 0] / np.linalg.norm(W_tray[:2, 0]); rt = np.array([ux[1], -ux[0]])
            al = (Wp[:, :2] - c_) @ ux; la = (Wp[:, :2] - c_) @ rt
            lo, hi = ST_BOX[0] - S1[0], ST_BOX[1] - S1[0]        # station extent along the edge (incl. 6 cm margin), tray-relative (layout L1)
            tgt = (al >= -TRAY_HALF_LEN - 0.05) & (la >= lo) & (la <= hi)
        else:
            tgt = in_box(Wp, (ST_BOX[0] - 0.05, ST_BOX[1] + 0.05, ST_BOX[2] - 0.05, ST_BOX[3] + 0.05))
        e_ = body.e; qn = body.ns["npy"](e_["art"].get_dof_positions())[0]
        qd = {nm: float(qn[i]) for nm, i in e_["dof"].items() if nm.endswith("_joint")}
        T_wp = np.eye(4); rx = body.odom.root_xyzw(); T_wp[:3, :3] = body.ns["quat_xyzw_to_matrix"](rx[3:7]); T_wp[:3, 3] = rx[:3]
        hands = np.zeros(len(Wp), bool)
        for s_ in ("left", "right"):
            hands |= np.linalg.norm(Wp - (T_wp @ body.ns["model"].transform("pelvis", f"{s_}_wrist_yaw_link", qd))[:3, 3], axis=1) < 0.25
        pe = body.pose_lab(); yw = math.radians(pe[3]); c2, s2 = math.cos(yw), math.sin(yw)
        D = Wp[:, :2] - np.array(pe[:2]); B = np.stack([c2 * D[:, 0] + s2 * D[:, 1], -s2 * D[:, 0] + c2 * D[:, 1]], 1)
        own = CCm.inside(B, FOOT * 1.04)
        keep = ~tgt & ~own & ~hands
        r_ = SB.stop_disk(B, keep, lambda j: CCm.point_noise_2sigma(int(Mp[j, 0]), float(Mp[j, 1])))
        if r_.get("away_body_xy"):
            ab = np.array(r_["away_body_xy"]); r_["away_world_xy"] = [round(float(c2 * ab[0] - s2 * ab[1]), 3), round(float(s2 * ab[0] + c2 * ab[1]), 3)]
        r_["excluded"] = {"target": int(tgt.sum()), "own": int(own.sum()), "hands": int(hands.sum())}
        RES.setdefault("stance_stop_disk", []).append({"t": round(t, 2), **r_}); ev("stance_stop_disk", **{**(r_), "sim_t": (t)})
        return r_

    def live_stop_disk(t, why, sigma_xy, radius=None):
        """Delivery test stops (coordinator 17:3x): Dhruv's stop/turn rule checked LIVE at the robot's own estimated pose: nearest
        sensed point (MID-360 + head depth; the robot's own footprint and hands excluded) >= 0.5 m + sigma + that point's 2-sigma
        sensor noise. MID-360 points inside 0.6 m of the sensor are not used by lidar_points, but sensor_points_world keeps them."""
        Wp, Mp = sensor_points_world()
        if Wp is None:
            return {"ok": False, "why": "no sensor points"}
        k_ = (Wp[:, 2] > 0.05) & (Wp[:, 2] < 1.9); Wp, Mp = Wp[k_], Mp[k_]
        e_ = body.e; qn = body.ns["npy"](e_["art"].get_dof_positions())[0]
        qd = {nm: float(qn[i]) for nm, i in e_["dof"].items() if nm.endswith("_joint")}
        T_wp = np.eye(4); rx = body.odom.root_xyzw(); T_wp[:3, :3] = body.ns["quat_xyzw_to_matrix"](rx[3:7]); T_wp[:3, 3] = rx[:3]
        hands = np.zeros(len(Wp), bool)
        for s_ in ("left", "right"):
            hands |= np.linalg.norm(Wp - (T_wp @ body.ns["model"].transform("pelvis", f"{s_}_wrist_yaw_link", qd))[:3, 3], axis=1) < 0.25
        pe = body.pose_lab(); yw = math.radians(pe[3]); c2, s2 = math.cos(yw), math.sin(yw)
        D = Wp[:, :2] - np.array(pe[:2]); B = np.stack([c2 * D[:, 0] + s2 * D[:, 1], -s2 * D[:, 0] + c2 * D[:, 1]], 1)
        own = CCm.inside(B, FOOT * 1.04)
        r_ = SB.stop_disk(B, ~own & ~hands, lambda j: CCm.point_noise_2sigma(int(Mp[j, 0]), float(Mp[j, 1])), radius=(0.5 + float(sigma_xy)) if radius is None else float(radius))
        if r_.get("nearest_body_xy"):
            nb = np.array(r_["nearest_body_xy"]); r_["nearest_world_xy"] = [round(float(pe[0] + c2 * nb[0] - s2 * nb[1]), 3), round(float(pe[1] + s2 * nb[0] + c2 * nb[1]), 3)]
        r_["sigma_m"] = round(float(sigma_xy), 3); r_["why"] = why
        RES.setdefault("live_stop_disk", []).append({"t": round(t, 2), **r_}); ev("live_stop_disk", **{**(r_), "sim_t": (t)})
        return r_

    def dl_agree_fix(t, tag):
        """Delivery test lidar fix (coordinator 17:1x): 2D and layered matchers on the same scan, applied only if they agree within
        5 cm and 1 deg (the mean correction, sigma = the larger matcher sigma, >= 0.10); otherwise the odometry estimate stays."""
        sg0_, p0_ = body.pose_sigma(), body.pose_lab()
        pts_ = lidar_points() if LIDAR is not None else head_points()
        fx_ = {"sim_t": round(t, 2), "tag": tag, "est_before": [round(v, 4) for v in p0_], "sigma_before": sg0_}
        if pts_ is None or job.get("LMATCH") is None:
            fx_.update({"accepted": False, "why": "no scan" if pts_ is None else "no layered matcher"})
        else:
            m2_ = MATCH.match(pts_, np.array(p0_[:2]), sg0_["xy_m"]); ml_ = job["LMATCH"].match(pts_, np.array(p0_[:2]), sg0_["xy_m"])
            kk_ = ("ok", "reason", "dx", "dy", "dyaw_deg", "sigma_xy_m", "rise_x", "rise_y", "inlier_frac")
            fx_["matcher_2d"] = {k_: m2_.get(k_) for k_ in kk_}; fx_["matcher_layered"] = {k_: ml_.get(k_) for k_ in kk_}
            if m2_.get("ok") and ml_.get("ok"):
                dxy_ = math.hypot(m2_["dx"] - ml_["dx"], m2_["dy"] - ml_["dy"]); dyw_ = abs(m2_["dyaw_deg"] - ml_["dyaw_deg"])
                fx_["disagreement"] = {"xy_m": round(dxy_, 4), "yaw_deg": round(dyw_, 3)}
                if dxy_ <= 0.05 and dyw_ <= 1.0:
                    cx_, cy_, cyaw_ = (m2_["dx"] + ml_["dx"]) / 2, (m2_["dy"] + ml_["dy"]) / 2, (m2_["dyaw_deg"] + ml_["dyaw_deg"]) / 2
                    s_new_ = max(float(m2_["sigma_xy_m"]), float(ml_["sigma_xy_m"]), 0.10)
                    body.odom.correct(cx_, cy_, math.radians(cyaw_), s_new_, blend=False)
                    fx_.update({"accepted": True, "applied": [round(cx_, 4), round(cy_, 4), round(cyaw_, 3)], "sigma_set": round(s_new_, 3)})
                else:
                    fx_.update({"accepted": False, "why": f"matchers disagree ({dxy_ * 100:.1f} cm, {dyw_:.2f} deg)"})
            else:
                fx_.update({"accepted": False, "why": "2D " + ("ok" if m2_.get("ok") else str(m2_.get("reason"))) + "; layered " + ("ok" if ml_.get("ok") else str(ml_.get("reason")))})
        fx_["est_after"] = [round(v, 4) for v in body.pose_lab()]; fx_["sigma_after"] = body.pose_sigma()
        return fx_

    def carry_gate(t, phase_):
        """Live footprint-edge clearance on each new MID-360 scan. None when there is no new scan."""
        if lid["n"] == gate_state["last_scan"]:
            return None
        gate_state["last_scan"] = lid["n"]
        B, Mb = body_frame_points(phase_)
        if B is None:
            return {"ok": False, "why": "no sensor points"}
        r_ = CCm.sensed_clearance(B, FOOT, meta=Mb)
        c_ = r_["clearance_m"]; need_ = CCm.FURNITURE_M + float(r_.get("noise_m", 0.0))
        row = {"t": round(t, 2), "phase": phase_, "clearance_m": None if not math.isfinite(c_) else round(c_, 3), "n": r_["n"],
               "gate_m": round(need_, 4), "noise_m": r_.get("noise_m"), "noise_spec_2sigma_m": r_.get("noise_spec_2sigma_m"),
               "noise_measured_2sigma_m": r_.get("noise_measured_2sigma_m"), "nearest_source": r_.get("nearest_source"),
               "nearest_range_m": r_.get("nearest_range_m"), "nearest_body": r_.get("nearest_body"), "est": body.pose_lab()}
        RES["carry"]["sensed"].append(row)
        if math.isfinite(c_) and (RES["carry"]["min_sensed"] is None or c_ < RES["carry"]["min_sensed"]["clearance_m"]):
            RES["carry"]["min_sensed"] = row
        ok = not math.isfinite(c_) or c_ >= need_
        return {"ok": ok, "why": None if ok else f"footprint edge {c_:.3f} m from an obstacle (< {CCm.FURNITURE_M} + noise {r_.get('noise_m')} m)",
                "clearance_m": row["clearance_m"], "gate_m": row["gate_m"], "nearest_body": r_.get("nearest_body")}

    def next_leg(t):
        job["leg"] = job.get("leg", -1) + 1
        L = CPLAN["legs"][job["leg"]]
        if L["kind"] == "turn":
            B, Mb = body_frame_points("c_turn")
            own = CCm.inside(B, FOOT * 1.04) if B is not None and len(B) else None
            rmin, nz = float("inf"), 0.0
            if own is not None and (~own).any():
                rr_ = np.linalg.norm(B[~own], axis=1); j_ = int(np.argmin(rr_)); rmin = float(rr_[j_])
                nz = CCm.point_noise_2sigma(int(Mb[~own][j_, 0]), float(Mb[~own][j_, 1]))
            tc_ = rmin - R_SW; need_ = CCm.FURNITURE_M + nz
            ev("turn_gate", sim_t=t, leg=job["leg"], swept_circle_clearance_m=round(tc_, 3) if math.isfinite(tc_) else None, need_m=round(need_, 4), noise_m=round(nz, 4))
            RES["carry"].setdefault("turns", []).append({"leg": job["leg"], "at": L["at"], "sensed_swept_clearance_m": round(tc_, 3) if math.isfinite(tc_) else None,
                                                          "gate_m": round(need_, 4), "noise_m": round(nz, 4)})
            if B is None or tc_ < need_:
                RES["stopped"] = f"turn refused at leg {job['leg']}: swept circle clears {tc_:.3f} m"; return "end_wait", t
            return "c_turn", t
        return ("c_final" if L.get("final_approach") else "c_move"), t

    POSE_BUF = []
    LIFT_BUF = []                                  # (t, |left - right| sole height): no lift > 1.2 cm for 1 s = feet planted
    SWAY_BUF = []                     # (t, pelvis-vs-feet x, y) robot-sensed, heading frame, current stance window
    from crossbot.robots.g1 import stance_band as SB
    BAND_EDGE = tuple(float(v) for v in a.band_edge.split(","))

    def stance_accept(t):
        """Stance acceptance (coordinator 12:2x option D; Dhruv 12:36: tray tag 3 is the primary reference), own sensors only.
        Tag: tray pose -> pelvis-to-near-edge distance (the tray's near wall is flush with the station edge), lateral offset
        from the tray centre (+ = robot right) and heading error. Cross-checks, logged: absolute lidar fix, head-depth edge
        and the SAM 3 tray pose. No tag -> the head-depth edge + lidar fix decide and fallback F-TAG is listed."""
        n_ = len(RES.get("stance_acceptance", [])) + 1
        fixed_ = try_anchor(t, "accept") if not a.no_anchor else False
        p_ = body.pose_lab()
        W_tag, trec = tag_measure(f"accept{n_}", t)
        he = head_edge(t, n_)
        tp_x, W_sam = perceive(f"accept{n_}_xcheck", t)
        out = {"n": n_, "anchor_applied": bool(fixed_), "est": [round(v, 4) for v in p_], "tag": trec, "head_depth": he, "band_edge_m": list(BAND_EDGE),
               "band_lat_m": a.band_lat, "band_yaw_deg": a.band_yaw}
        def rel_from(W):
            c_ = W[:2, 3]; ux = W[:2, 0] / np.linalg.norm(W[:2, 0])                    # tray x axis (away from the near wall)
            edge = float((c_ - np.array(p_[:2])) @ ux) - TRAY_HALF_LEN
            right = np.array([ux[1], -ux[0]])                                          # robot right when facing along ux
            lat = float((np.array(p_[:2]) - c_) @ right)
            dyaw = wrap(p_[3] - math.degrees(math.atan2(ux[1], ux[0])))
            return round(edge, 4), round(lat, 4), round(dyaw, 2), c_
        if W_tag is not None:
            edge, lat, dyaw, c_ref = rel_from(W_tag); out["reference"] = "tag3"
        else:
            edge = he.get("edge_m"); lat = round(p_[0] - S1[0], 4); dyaw = round(wrap(p_[3] - 90.0), 2); c_ref = np.array([S1[0], S1[1]])
            out["reference"] = "head-depth edge + lidar fix (tag 3 not seen)"
            fb_ = {"id": "F-TAG", "where": f"stance acceptance {n_}", "why": "tray tag 3 not detected; head-depth edge and the lidar-fixed pose used"}
            if fb_ not in RES["fallbacks"]:
                RES["fallbacks"].append(fb_)
        out.update(edge_m=edge, lateral_m=lat, dyaw_deg=dyaw)
        xc = {"depth_edge_minus_tag_m": None if (W_tag is None or he.get("edge_m") is None) else round(he["edge_m"] - edge, 4)}
        if W_sam is not None and W_tag is not None:
            xc["sam3_minus_tag_xy_m"] = round(float(np.linalg.norm(W_sam[:2, 3] - W_tag[:2, 3])), 4)
            xc["sam3_minus_tag_yaw_deg"] = round(wrap(math.degrees(math.atan2(W_sam[1, 0], W_sam[0, 0]) - math.atan2(W_tag[1, 0], W_tag[0, 0]))), 2)
        if W_tag is not None:
            xc["lidar_lateral_minus_tag_m"] = round((p_[0] - S1[0]) - lat, 4)
        out["cross_checks"] = xc
        ok_, why_ = SB.decide(edge, lat, dyaw, edge_band=BAND_EDGE, lat_max=a.band_lat, yaw_max=a.band_yaw)
        disk_ = stance_stop_disk(t, W_tag); out["stop_disk"] = disk_
        if not disk_.get("ok"):
            ok_ = False
            why_ = why_ + [f"stop disk: nearest non-target point {disk_.get('distance_m')} m < 0.5 m + noise {disk_.get('noise_m')} m" if disk_.get("distance_m") is not None else "stop disk: " + str(disk_.get("why"))]
        out["ok"], out["why"] = ok_, why_
        if ok_ and W_tag is not None:
            job["tag_W"] = W_tag                    # grasp reference, measured with the feet planted and before the arms rise
        e_goal = a.aim_edge
        y_t = p_[1] + ((edge - e_goal) if edge is not None else 0.0)
        tgt_xy = np.array([float(c_ref[0]) + a.aim_right, y_t])
        if not disk_.get("ok") and disk_.get("away_world_xy"):
            tgt_xy = tgt_xy + np.array(disk_["away_world_xy"]) * (float(disk_.get("deficit_m") or 0.0) + 0.03)   # away from the nearest non-target point
        out["target"] = [round(float(tgt_xy[0]), 4), round(float(tgt_xy[1]), 4)]
        RES.setdefault("stance_acceptance", []).append({"t": round(t, 2), **out})
        return out

    def sway_stats(win_s=5.0):
        if not SWAY_BUF:
            return {}
        t_end = SWAY_BUF[-1][0]
        w_ = np.array([(x_, y_) for (tt, x_, y_) in SWAY_BUF if tt >= t_end - win_s]); tt_ = np.array([tt for (tt, _, _) in SWAY_BUF if tt >= t_end - win_s])
        dv = w_ - w_.mean(0); rms = float(np.sqrt((dv ** 2).sum(1).mean()))
        rng = float(max(np.ptp(w_[:, 0]), np.ptp(w_[:, 1])))
        zc = np.where(np.diff(np.sign(dv[:, 0])) != 0)[0]
        per = float(2.0 * np.mean(np.diff(tt_[zc]))) if len(zc) > 2 else None
        return {"rms_m": round(rms, 4), "range_m": round(rng, 4), "period_s": None if per is None else round(per, 2), "n": int(len(w_)), "window_s": round(float(tt_[-1] - tt_[0]), 2)}

    def stance_mean(t_end, win=1.0):
        """Mean estimated pelvis xy over (t_end - win, t_end]; None until the window is covered."""
        pts = [(x, y) for (tt, x, y) in POSE_BUF if t_end - win < tt <= t_end + 1e-9]
        if not POSE_BUF or POSE_BUF[0][0] > t_end - win + 0.05 or len(pts) < 3:
            return None
        return [float(np.mean([q[0] for q in pts])), float(np.mean([q[1] for q in pts]))]

    S = {"steps": 0, "err": None, "bound": False}

    def on_step(dt):
        try:
            S["steps"] += 1
            host.sim_t = S["steps"] / 200.0
            if a.bind_first_step and not S["bound"] and not S.get("bind_err"):
                try:
                    v_ = SimulationManager.get_physics_sim_view()
                    if v_ is not None:
                        body.ns["_init_env_views"](body.e, v_); body.ns["view"] = v_; body._view = v_; body._bound = True
                        S["bound"] = True; S["bind_step"] = S["steps"]
                    else:
                        S["no_view_steps"] = S.get("no_view_steps", 0) + 1
                except Exception:
                    S["bind_err"] = traceback.format_exc()[-1500:]
            if S["bound"]:
                for cb in host._phys:
                    cb(dt)
        except Exception:
            S["err"] = traceback.format_exc()
    sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)  # noqa: F841
    omni.timeline.get_timeline_interface().play()

    S0 = [float(v) for v in a.s0.split(",")]
    S1 = [tx_w, a.s1_y]
    phase, t_ph, last_cap, last_truth, pp, leg = "bind", 0.0, -1e9, -1e9, None, None
    job = {}

    def wrap(d):
        return (d + 180.0) % 360.0 - 180.0

    def walk_cmd(vx_, vy_, wz_, floor=0.055):
        """wbc.py runs GR00T Balance for |(vx, vy, wz)| < 0.05 and Walk above; Balance is not trained to track a velocity, so a
        small nonzero command is raised to the Walk floor along its direction instead (g1pick8_r1: the final approach fed
        Balance 0.02-0.04 commands between Walk steps, and at s1 the robot kept stepping at zero command and wandered 0.6 m)."""
        n_ = math.sqrt(vx_ * vx_ + vy_ * vy_ + wz_ * wz_)
        if 1e-9 < n_ < 0.05:
            k_ = floor / n_; return vx_ * k_, vy_ * k_, wz_ * k_
        return vx_, vy_, wz_

    def body_vel_to(p_, goal, vmax, kp=0.8):
        """Holonomic step toward goal with the heading held: world error -> body-frame (vx, vy)."""
        dx_, dy_ = goal[0] - p_[0], goal[1] - p_[1]; yaw_ = math.radians(p_[3])
        bx = math.cos(yaw_) * dx_ + math.sin(yaw_) * dy_; by = -math.sin(yaw_) * dx_ + math.cos(yaw_) * dy_
        n_ = math.hypot(bx, by); sp = min(vmax, kp * n_)
        return (sp * bx / n_, sp * by / n_) if n_ > 1e-6 else (0.0, 0.0), n_

    def truth_sample(t):
        ns_ = body.ns; e_ = body.e
        try:
            row = {"t": round(t, 2), "phase": e_.get("phase"), "driver_phase": phase}
            rt_ = ns_["npy"](e_["art"].get_root_transforms())[0]; Rr_ = ns_["quat_xyzw_to_matrix"](rt_[3:7])
            row["pelvis"] = [round(float(rt_[0]), 4), round(float(rt_[1]), 4), round(float(rt_[2]), 4), round(math.degrees(math.atan2(Rr_[1, 0], Rr_[0, 0])), 2)]
            row["tray"] = np.round(ns_["pose"](e_["tray_v"]), 4).tolist() if e_.get("tray_v") is not None else None
            if e_.get("cup_v"):
                row["cups"] = [np.round(ns_["pose"](v_), 4).tolist() for v_ in e_["cup_v"]]
            RES["truth"].append(row)
        except Exception as ex:
            RES.setdefault("truth_err", str(ex))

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
        if not S["bound"] or not job.get("bound_logged"):
            v = SimulationManager.get_physics_sim_view() if not S["bound"] else None
            if not S["bound"] and v is not None:
                body.ns["_init_env_views"](body.e, v); body.ns["view"] = v; body._view = v; body._bound = True
                S["bound"] = True; S["bind_step"] = S["steps"]
            if S["bound"] and not job.get("bound_logged"):
                job["bound_logged"] = True
                RES["bind"] = {"physics_step": S.get("bind_step"), "where": "physics-step callback" if (a.bind_first_step and not S.get("bind_err")) else "loop after app.update",
                               "steps_without_view": S.get("no_view_steps", 0), "bind_error": S.get("bind_err")}
                if S.get("bind_err"):
                    RES["fallbacks"].append({"id": "F-BIND", "where": "start", "why": "bind in the first physics-step callback failed; bound in the loop"})
                ev("bound", **{**(RES["bind"]), "sim_t": (t)})
                try:                                     # physics settings record (laptop vs Spark comparison; logging only)
                    ps_ = {}
                    for k_, f_ in (("physics_dt", "get_physics_dt"), ("device", "get_physics_sim_device"), ("solver", "get_solver_type"),
                                   ("broadphase", "get_broadphase_type"), ("gpu_dynamics", "is_gpu_dynamics_enabled"), ("fabric", "is_fabric_enabled")):
                        try:
                            ps_[k_] = str(getattr(SimulationManager, f_)())
                        except Exception as ex2_:
                            ps_[k_] = "n/a: " + type(ex2_).__name__
                    try:
                        art2_ = body.e["art"]
                        ps_["g1_solver_iters_pos_vel"] = [int(v) for v in body.ns["npy"](art2_.get_solver_position_iteration_counts()).ravel()[:1]] + \
                                                         [int(v) for v in body.ns["npy"](art2_.get_solver_velocity_iteration_counts()).ravel()[:1]]
                    except Exception as ex2_:
                        ps_["g1_solver_iters_pos_vel"] = "n/a: " + type(ex2_).__name__
                    import carb as _carb
                    st2_ = _carb.settings.get_settings()
                    for k_ in ("/app/runLoops/main/rateLimitFrequency", "/app/runLoops/main/rateLimitEnabled", "/persistent/simulation/minFrameRate",
                               "/physics/timeStepsPerSecond", "/app/player/useFixedTimeStepping", "/physics/numThreads", "/physics/cudaDevice"):
                        ps_[k_.replace("/", "|")] = str(st2_.get(k_))
                    RES["physics_settings"] = ps_; ev("physics_settings", **ps_)
                except Exception as ex_:
                    ev("physics_settings", error=str(ex_))
            continue
        if t - last_cap >= 1.0 / a.cam_hz - 1e-9:
            for n, an in anns.items():
                d = an.get_data()
                if d is not None and getattr(d, "size", 0):
                    rec.frame(n, t, np.ascontiguousarray(np.asarray(d)[..., :3], dtype=np.uint8))
            last_cap = t
        if t - last_truth >= 0.5:
            truth_sample(t); last_truth = t
        if LIDAR is not None:
            for s_ in LIDAR.fetch():
                lid["scan"] = s_; lid["n"] += 1
                if job.get("s2s_collect_until") is not None and REG.ref is None and t <= job["s2s_collect_until"]:
                    pw_ = lidar_points()
                    if pw_ is not None:
                        job.setdefault("s2s_clouds", []).append(pw_)
        p = body.pose_lab(); sg = body.pose_sigma()
        if t - HR["last"] >= 0.02 - 1e-9:                     # whole run (coordinator 10:2x)
            HR["last"] = t
            try:
                hr_log(t)
            except Exception as ex_:
                HR["err"] = HR.get("err") or repr(ex_); RES["hirate_error"] = HR["err"]
        if p is not None:
            POSE_BUF.append((t, p[0], p[1]))
            while POSE_BUF and POSE_BUF[0][0] < t - 7.0:
                POSE_BUF.pop(0)
        if body.fallen():
            ev("fell_own_sensors", sim_t=t, pose=p, phase=phase); RES["fell"] = t; break
        if not sg or not math.isfinite(sg["xy_m"]) or sg["xy_m"] > sig_lim:
            ev("sigma_limit", sim_t=t, phase=phase, sigma=sg)
            RES["stopped"] = "pose uncertainty unavailable or over limit"
            break                       # timeline pauses below, including during hosted pick
        walking_now = phase in ("walk", "shift", "c_withdraw", "c_move", "c_final", "c_backoff")
        if (walking_now and LIDAR is not None and a.match_every > 0 and t - lid["last_match_t"] >= a.match_every
                and abs(body.odom.wz_lp) <= a.match_max_wz and not a.no_anchor):
            lid["last_match_t"] = t
            if try_anchor(t, "walking", walking=True):
                p = body.pose_lab(); sg = body.pose_sigma()
        if phase in ("pre_pick", "pick") and REG.ref is not None and t - job.get("t_s2s", -1e9) >= 0.5:
            job["t_s2s"] = t
            if s2s_fix(t, phase, apply=True).get("ok"):
                job["s2s_fail"] = 0
            else:
                job["s2s_fail"] = job.get("s2s_fail", 0) + 1
                if job["s2s_fail"] >= 4:
                    body.drive(0.0, 0.0, 0.0, "hold")
                    RES["stopped"] = f"stationary lidar fix rejected 4 times in a row during {phase}: " + str(RES["s2s"][-1].get("reason")); break
        if phase in ("pre_pick", "pick") and SRULE.ref is not None and job.get("rule_active", True):
            # stance rule (coordinator 09:2x, stationLowered/stanceDriftRule): feet from the lidar-corrected estimate x leg
            # kinematics; stop on a foot moving > 2 cm, a step, the base moving > 5 cm, or the pelvis shifting > 12 cm vs the feet
            pass_ = True
            if phase == "pick":
                ph_t = body.e.get("phase")
                if ph_t == "stop" and job.get("grasp_ref_t") is None and job.get("t_stop") is not None and t - job["t_stop"] >= 1.0:
                    set_rule_ref(t, "grasp_stop")
                    job["grasp_ref_t"] = t
                if ph_t in ("lift", "remove", "hold", "ext_hold") or job.get("grasp_ref_t") is None:
                    pass_ = False                     # walk-in (steps expected) and the lift itself are outside the rule
                    if ph_t in ("lift", "remove", "hold", "ext_hold"):
                        job["rule_active"] = False; ev("stance_rule_end", sim_t=t, phase_tray=ph_t)
            if pass_:
                c_ = rule_check(t)
                job["rule_bad_since"] = (job.get("rule_bad_since") or t) if not c_["ok"] else None
                if not c_["ok"] and t - job["rule_bad_since"] >= 0.2:
                    body.drive(0.0, 0.0, 0.0, "hold")
                    ev("stance_rule_stop", **{**(c_), "sim_t": (t), "phase": (phase), "phase_tray": (body.e.get("phase"))})
                    RES["stopped"] = "stance rule: " + "; ".join(c_["why"])
                    break
        if (a.policy_attitude == "ahrs" or a.imu_log) and body.e.get("state_est") is not None and not job.get("att_wrapped"):
            job["att_wrapped"] = t; od_ = body.odom
            if a.imu_log and getattr(od_, "imu_log", None) is None:
                od_.imu_log = open(run / "imu_full.txt", "w", buffering=1 << 16)
            if a.policy_attitude == "ahrs" and a.start_level:
                RES["policy_attitude"] = {"source": "attitude_filter.MahonyAHRS v2 (pelvis IMU only), created before the first tick",
                                          "kp": od_.policy_ahrs.kp, "ki": od_.policy_ahrs.ki, "kp_start": od_.policy_ahrs.kp_start,
                                          "w_gate": od_.policy_ahrs.w_gate, "yaw": "leg odometry", "start_level": START.get("first_call")}
                if not (START.get("first_call") or {}).get("levelled"):
                    RES["fallbacks"].append({"id": "F-LEVEL", "where": "policy attitude at start", "why": "fewer than 3 static IMU samples "
                                             "before the policy's first step; the filter's high-gain start levels it instead"})
                ev("policy_attitude_ahrs", **{**(RES["policy_attitude"]), "sim_t": (t)})
            elif a.policy_attitude == "ahrs":
                from crossbot.robots.g1.attitude_filter import MahonyAHRS
                od_.policy_ahrs = MahonyAHRS(bias0=getattr(od_, "gyro_bias", np.zeros(3)).copy())
                _orig_att = body.e["state_est"]
                def _ahrs_state(_orig=_orig_att, _od=od_):
                    tr_e, w_e = _orig()
                    if _od.policy_ahrs.q is None:
                        return tr_e, w_e
                    return np.concatenate([np.asarray(tr_e, float)[:3], _od.policy_ahrs.xyzw_with_yaw(_od.yaw)]), _od.policy_ahrs.gyro_c.copy()
                body.e["state_est"] = _ahrs_state
                RES["policy_attitude"] = {"source": "attitude_filter.MahonyAHRS v2 (pelvis IMU only)", "kp": od_.policy_ahrs.kp, "ki": od_.policy_ahrs.ki,
                                          "acc_tol": od_.policy_ahrs.acc_tol, "kp_start": od_.policy_ahrs.kp_start, "w_gate": od_.policy_ahrs.w_gate,
                                          "bias0": [round(float(v), 4) for v in od_.policy_ahrs.bias], "yaw": "leg odometry"}
                ev("policy_attitude_ahrs", **{**(RES["policy_attitude"]), "sim_t": (t)})
            try:                                         # where the gyro comes from (diagnostic record, nothing reads it)
                im_ = body.imu; sp_ = im_.sensor
                RES["imu_source"] = {"imu_prim": str(im_.path), "rigid_body": str(im_.lever_body), "frame_id": str(im_.frame_id),
                                     "mount_parent_link": sp_.parent_link, "mount_xyz": list(sp_.xyz), "mount_rpy": list(sp_.rpy),
                                     "lever_arm_m": [round(float(v), 4) for v in im_.lever_arm_m], "com_source": str(im_.com_source),
                                     "gyro": "isaacsim.sensors.experimental.physics IMUSensor angular_velocity, sensor frame, rad/s, + suite noise model",
                                     "noise": dict(sp_.noise or {}), "turn_on_gyro_bias_drawn": [round(float(v), 5) for v in getattr(im_.noise, "gyro_bias", np.zeros(3))] if im_.noise else None,
                                     "root_angvel": "Articulation.get_root_velocities()[3:6], world frame, rad/s (hirate truth angvel_world; gyro_b = R^T of it)",
                                     "articulation_root": str(body.refs.get("robot", ""))}
                ev("imu_source", **{**(RES["imu_source"]), "sim_t": (t)})
            except Exception as ex_:
                ev("imu_source", sim_t=t, error=str(ex_))
        if a.diag_policy_truth_attitude and body.e.get("state_est") is not None and not job.get("diag_wrapped"):
            job["diag_wrapped"] = t; _orig_est = body.e["state_est"]
            def _truth_att_state(_orig=_orig_est):
                tr_e, _w = _orig()                       # keep the estimate's position; attitude + rates from the simulator (DIAGNOSTIC)
                rt_ = body.ns["npy"](body.e["art"].get_root_transforms())[0]; vt_ = body.ns["npy"](body.e["art"].get_root_velocities())[0]
                Rt_ = body.ns["quat_xyzw_to_matrix"](rt_[3:7])
                return np.concatenate([np.asarray(tr_e, float)[:3], rt_[3:7]]), Rt_.T @ vt_[3:6]
            body.e["state_est"] = _truth_att_state
            RES["diagnostic"] = {"label": "DIAGNOSTIC, not deployable, not system evidence", "policy_input": "true pelvis attitude + body rates (simulator)",
                                 "unchanged": "navigation, odometry, clearance and every gate use the robot's own estimate"}
            ev("diag_policy_truth_attitude", **{**(RES["diagnostic"]), "sim_t": (t)})
        if body.e.get("ctrl") is not None and (a.walk_arms == "bench" or a.walk_hold_test):
            ctl_ = body.e["ctrl"]
            if a.walk_arms == "bench" and not job.get("bench_arms_set"):
                # GR00T default upper-body hold of bench_ab/bench_circle: G1WholeBodyController('gr00t').reset() -> arms 0 rad, Revo2
                # command 0 (open) on both hands; set as the rate-limited goal (2 rad/s), not a teleport
                job["bench_arms_set"] = t
                for s_ in ("left", "right"):
                    ctl_.upper_goal[ctl_.arm_slices[s_]] = 0.0; ctl_.hands.command(s_, np.zeros(6))
                ev("walk_arms_set", sim_t=t, posture="bench GR00T default hold (arms 0 rad, hands open)", label="setup action at the dock")
            if t - job.get("t_armlog", -1e9) >= 1.0:
                job["t_armlog"] = t
                qn_ = body.ns["npy"](body.e["art"].get_dof_positions())[0]
                qd_ = {nm: float(qn_[i]) for nm, i in body.e["dof"].items() if nm.endswith("_joint")}
                cmd_ = {s_: [round(float(v), 4) for v in ctl_.upper_goal[ctl_.arm_slices[s_]]] for s_ in ("left", "right")}
                meas_ = {s_: [round(qd_[n_], 4) for n_ in M_.ARM_JOINTS[s_]] for s_ in ("left", "right")}
                ref_q = dict(qd_)
                for s_ in ("left", "right"):
                    for n_ in M_.ARM_JOINTS[s_]:
                        ref_q[n_] = 0.0
                wr_, wr_ref = {}, {}
                for s_ in ("left", "right"):
                    wr_[s_] = [round(float(v), 4) for v in body.ns["model"].transform("torso_link", f"{s_}_wrist_yaw_link", qd_)[:3, 3]]
                    wr_ref[s_] = [round(float(v), 4) for v in body.ns["model"].transform("torso_link", f"{s_}_wrist_yaw_link", ref_q)[:3, 3]]
                err_ = {s_: round(float(np.linalg.norm(np.subtract(wr_[s_], wr_ref[s_]))), 4) for s_ in ("left", "right")}
                row_ = {"t": round(t, 2), "phase": phase, "cmd_arm_q": cmd_, "meas_arm_q": meas_, "hand_cmd": {s_: [round(float(v), 3) for v in ctl_.hands.cmd[s_]] for s_ in ("left", "right")},
                        "wrist_torso_m": wr_, "wrist_torso_bench_ref_m": wr_ref, "wrist_err_vs_bench_m": err_}
                RES.setdefault("arm_pose", []).append(row_)
                if int(t) % 5 == 0:
                    ev("arm_pose", **row_)
        if a.still_bias or a.dock_after_still:
            od_ = body.odom
            if getattr(od_, "accel", None) is not None and getattr(od_, "_feet", None) is not None and "left" in od_._feet and "right" in od_._feet:
                cmd_now = body.e.get("ext_cmd") or (0.0, 0.0, 0.0)
                if len(od_.stance) < 2:
                    job["last_lift_t"] = t
                if float(np.linalg.norm(cmd_now)) > 1e-6:
                    job["last_cmd_t"] = t
                fv_ = np.asarray(od_._feet["left"], float) - np.asarray(od_._feet["right"], float)
                W_ = job.setdefault("STILL", [])
                W_.append((t, float(np.linalg.norm(od_.accel)), math.atan2(fv_[1], fv_[0]), math.atan2(fv_[2], math.hypot(fv_[0], fv_[1])), len(od_.stance) == 2)
                          + tuple(float(v) for v in od_.gyro))
                job["STILL"] = W_ = [s_ for s_ in W_ if s_[0] >= t - 1.0]
                quiet_ = min(t - job.get("last_lift_t", -1e9), t - job.get("last_cmd_t", -1e9), t)
                if len(W_) >= 25 and W_[-1][0] - W_[0][0] >= 0.9 and quiet_ >= 2.0 and t - job.get("still_last", -1e9) >= 1.0:
                    A_ = np.array(W_); dt_ = A_[-1, 0] - A_[0, 0]
                    if np.all(A_[:, 4] > 0.5) and abs(float(A_[:, 1].mean()) - 9.81) < 0.2:
                        kin_ = np.zeros(3)
                        kin_[2] = -(np.unwrap(A_[:, 2])[-1] - np.unwrap(A_[:, 2])[0]) / dt_     # pelvis yaw vs the planted feet (encoders)
                        kin_[0] = -(A_[-1, 3] - A_[0, 3]) / dt_                                  # pelvis roll vs the feet line
                        G_ = A_[:, 5:8]; b_old = np.asarray(od_.gyro_bias, float).copy()
                        mb_ = G_.mean(axis=0) - kin_
                        elig_ = (np.abs(G_.mean(axis=0) - b_old - kin_) < 0.05) & (G_.std(axis=0) < 0.03)
                        elig_[:2] = False                # yaw only; roll/pitch stay with the stored calibration + the odometry's zero-velocity update
                        if elig_.any():
                            job["still_last"] = t; first_ = job.get("still_t0") is None
                            if first_:
                                job["still_t0"] = t
                            if a.still_bias:
                                b_new = b_old.copy()
                                b_new[elig_] = mb_[elig_] if not job.get("bias_set") else 0.7 * b_old[elig_] + 0.3 * mb_[elig_]
                                job["bias_set"] = True
                                od_.gyro_bias[:] = b_new
                                if getattr(od_, "policy_ahrs", None) is not None:
                                    od_.policy_ahrs.bias = np.asarray(b_new, float).copy()
                                rec_ = {"t": round(t, 3), "first": first_, "axes": [int(v) for v in elig_], "window_mean_minus_kin": [round(float(v), 5) for v in mb_],
                                        "kin": [round(float(v), 5) for v in kin_], "bias": [round(float(v), 5) for v in b_new], "quiet_s": round(float(quiet_), 2)}
                                RES.setdefault("still_bias", []).append(rec_)
                                if first_ or len(RES["still_bias"]) % 10 == 0:
                                    ev("still_bias", **rec_)
                            elif first_:
                                ev("still_detected", sim_t=t)
        CARRYING_ = bool(a.dl_carry_virtual or job.get("carry_real"))      # carryingTray rules: real carry (after a verified pickup) or virtual footprint
        DM_ = "carry" if job.get("carry_real") else "hold"
        if phase == "bind":
            if a.component_grasp and t >= 3.0 and not job.get("placed") and (getattr(body.odom, "still_s", 0.0) >= 1.0 or t >= 20.0):
                # placed once its own zero-velocity detector says the feet are still after the start-up lunge (g1pick12_r1: placed
                # at 4.0 s while still moving, it stepped 0.37 m and froze in a staggered stance with one foot unloaded)
                job["placed"] = True; job["placed_t"] = t
                art_ = body.e["art"]; f32_, idx_ = body.ns["f32"], body.ns["IDX0"]; npy_ = body.ns["npy"]
                tr_ = npy_(art_.get_root_transforms())[0]; vel_ = npy_(art_.get_root_velocities())
                yaw_now = math.atan2(2 * (tr_[6] * tr_[5] + tr_[3] * tr_[4]), 1 - 2 * (tr_[4] ** 2 + tr_[5] ** 2))
                dz_ = math.pi / 2 - yaw_now; qz_ = np.array([0.0, 0.0, math.sin(dz_ / 2), math.cos(dz_ / 2)])      # xyzw
                def _qmul(q1, q2):                           # xyzw
                    x1, y1, z1, w1 = q1; x2, y2, z2, w2 = q2
                    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])
                Rz_ = np.array([[math.cos(dz_), -math.sin(dz_), 0.0], [math.sin(dz_), math.cos(dz_), 0.0], [0.0, 0.0, 1.0]])
                new_ = tr_.copy(); new_[0], new_[1] = S1[0], S1[1]; new_[3:7] = _qmul(qz_, tr_[3:7])
                vel_[0, :6] = 0.0                            # placed at rest (g1pick14_r1: carried root motion, then the G1 stepped)
                art_.set_root_transforms(f32_(new_[None]), idx_); art_.set_root_velocities(f32_(vel_), idx_)
                od_ = body.odom; de_ = math.pi / 2 - od_.yaw
                qa_ = od_.q_att; qe_ = np.array([math.cos(de_ / 2), 0.0, 0.0, math.sin(de_ / 2)])                  # wxyz
                qn_ = np.array([qe_[0] * qa_[0] - qe_[3] * qa_[3], qe_[0] * qa_[1] - qe_[3] * qa_[2], qe_[0] * qa_[2] + qe_[3] * qa_[1],
                                qe_[0] * qa_[3] + qe_[3] * qa_[0]])
                od_.reset(S1[0], S1[1], math.pi / 2, sigma_xy=0.05, sigma_yaw=math.radians(1.0), q_att_wxyz=qn_ / np.linalg.norm(qn_))
                POSE_BUF.clear(); LIFT_BUF.clear()
                RES["component_test"]["placed"] = {"sim_t": round(t, 3), "s1": [round(S1[0], 3), round(S1[1], 3), 90.0],
                                                   "truth_before_scoring_only": [round(float(v), 4) for v in tr_[:3]] + [round(math.degrees(yaw_now), 2)]}
                ev("component_placed", **RES["component_test"]["placed"])
            if a.component_grasp and job.get("placed") and t >= job["placed_t"] + 2.0:
                phase, t_ph = "stance_settle", t; job["stance_ref"] = None
                ev("at_s1", sim_t=t, est=body.pose_lab(), sigma=sg, dist=0.0, how="component test placement")
            elif not a.component_grasp and (t >= max(3.0, a.dock_hold) if not a.dock_after_still else
                                            ((job.get("still_t0") is not None and t >= job["still_t0"] + a.dock_hold) or
                                             (job.get("still_t0") is None and t >= 20.0 + a.dock_hold))):
                if a.dock_after_still:
                    RES["dock_timer"] = {"started_at": job.get("still_t0") if job.get("still_t0") is not None else 20.0,
                                         "how": "stillness detector" if job.get("still_t0") is not None else "F-STILL: no still window by 20 s"}
                    if job.get("still_t0") is None:
                        RES["fallbacks"].append({"id": "F-STILL", "where": "dock hold", "why": "stillness detector did not fire by 20 s"})
                if a.walk_hold_test:
                    RES.setdefault("walk_hold", {})["dock"] = {"t_end": round(t, 2), "est": [round(v, 4) for v in p], "sigma": sg}
                    ev("dock_hold_done", sim_t=t, est=p, sigma=sg)
                phase = "dock_fix" if a.dock_fix else ("pulse_check" if (a.walk_hold_test and a.dock_pulses > 0) else "plan")
        elif phase == "dock_fix":                       # lidar fix at the end of the dock hold, then the route clearance check to s0
            body.drive(0.0, 0.0, 0.0, "hold")
            def _truth_err(p__):                        # SCORING ONLY
                try:
                    rt_ = body.ns["npy"](body.e["art"].get_root_transforms())[0]
                    yt_ = math.degrees(math.atan2(2 * (rt_[6] * rt_[5] + rt_[3] * rt_[4]), 1 - 2 * (rt_[4] ** 2 + rt_[5] ** 2)))
                    return {"pos_err_m": round(math.hypot(p__[0] - float(rt_[0]), p__[1] - float(rt_[1])), 4),
                            "yaw_err_deg": round(((p__[3] - yt_ + 180) % 360) - 180, 3), "truth": [round(float(rt_[0]), 4), round(float(rt_[1]), 4), round(yt_, 2)]}
                except Exception as ex__:
                    return {"error": str(ex__)}
            df_ = {"est_before": [round(v, 4) for v in p], "sigma_before": sg, "truth_err_before_scoring_only": _truth_err(p)}
            if a.dock_fix_report_only:
                rep_ = {"applied": False}
                try:
                    pts_ = lidar_points() if LIDAR is not None else head_points()
                    np.savez_compressed(run / "anchors" / "dock_end_report.npz", pts=pts_, est=np.array(p, float))
                    rep_["matcher_2d"] = MATCH.match(pts_, np.array(p[:2]), sg["xy_m"])
                    if job.get("LMATCH") is None:
                        from crossbot.sensors.static_map_match import LayeredMapMatcher
                        md_ = REPO / "envs" / "coffee_lab" / "maps"
                        job["LMATCH"] = LayeredMapMatcher([(md_ / "coffee_lab_layer_low.yaml", (0.30, 1.10)), (md_ / "coffee_lab_layer_high.yaml", (1.10, 2.40))],
                                                          md_ / "coffee_lab.yaml", max_resid_m=0.055, yaw_window_deg=10.0)
                    rep_["matcher_layered"] = job["LMATCH"].match(pts_, np.array(p[:2]), sg["xy_m"])
                except Exception as ex_:
                    rep_["error"] = str(ex_)[:300]
                df_["lidar_report_only"] = rep_; df_["lidar_fix_ok"] = False
            else:
                df_["lidar_fix_ok"] = bool(try_anchor(t, "dock_end"))
            p = body.pose_lab(); sg = body.pose_sigma()
            df_.update({"est_after": [round(v, 4) for v in p], "sigma_after": sg, "truth_err_after_scoring_only": _truth_err(p)})
            infl = disk + sg["xy_m"] + a.track_margin
            try:
                CR.plan(np.array(p[:2]), np.array(S0), CR.load_map(infl)); df_["route_check"] = {"ok": True, "inflation_m": round(infl, 3)}
            except Exception as ex:
                df_["route_check"] = {"ok": False, "inflation_m": round(infl, 3), "why": str(ex)}
            RES["dock_fix"] = df_; ev("dock_fix", **{**(df_), "sim_t": (t)})
            phase = "dl_next" if a.delivery_test else ("pulse_check" if (a.walk_hold_test and a.dock_pulses > 0) else "plan")
        elif phase == "pulse_check":                    # DIAGNOSTIC short stop: straight segment must be free in the inflated map
            body.drive(0.0, 0.0, 0.0, "hold")
            k_ = job.get("pulse_n", 0)
            if k_ >= a.dock_pulses:
                RES["walk_hold_done"] = True; RES["stopped"] = None; ev("walk_hold_done", sim_t=t, est=p, sigma=sg, pulses=k_); break
            infl = disk + sg["xy_m"] + a.track_margin; h_ = math.radians(p[3]); L_ = a.pulse_v * a.pulse_s
            goal_ = np.array([p[0] + L_ * math.cos(h_), p[1] + L_ * math.sin(h_)])
            try:
                CR.plan(np.array(p[:2]), goal_, CR.load_map(infl))
            except Exception as ex:
                ev("no_path", sim_t=t, target=f"pulse {k_ + 1}", why=str(ex), inflation_m=round(infl, 3))
                RES["stopped"] = f"pulse {k_ + 1} refused at {infl:.2f} m inflation: {ex}"; break
            job["pulse_n"] = k_ + 1; phase, t_ph = "pulse_go", t
            ev("pulse_start", sim_t=t, n=k_ + 1, est=p, sigma=sg, goal=[round(float(v), 3) for v in goal_], inflation_m=round(infl, 3))
        elif phase == "pulse_go":
            body.drive(a.pulse_v, 0.0, 0.0, "hold")
            if t - t_ph >= a.pulse_s:
                body.drive(0.0, 0.0, 0.0, "hold"); phase, t_ph = "pulse_rest", t; ev("pulse_stop_cmd", sim_t=t, n=job["pulse_n"], est=p, sigma=sg)
        elif phase == "pulse_rest":
            body.drive(0.0, 0.0, 0.0, "hold")
            if t - t_ph >= a.pulse_rest:
                ev("pulse_rest_done", sim_t=t, n=job["pulse_n"], est=p, sigma=sg); phase = "pulse_check"
        elif phase == "dl_next":                        # delivery-stance test (HB-1): next table
            body.drive(0.0, 0.0, 0.0, DM_)
            if job.get("DL") is None:
                from crossbot.robots.g1 import delivery_stance as DLS
                _sem = json.loads((REPO / "envs" / "coffee_lab" / "maps" / "coffee_lab_semantic.json").read_text())
                job["DL"] = {"mod": DLS, "tables": {t_["id"]: t_ for t_ in _sem["delivery_tables"]}, "seats": {s_["id"]: s_["pos"] for s_ in _sem["seats"]},
                             "todo": [tuple(x_.split(":")) for x_ in a.delivery_test.split(",") if x_.strip()], "occ": [s_ for s_ in a.occupied_seats.split(",") if s_]}
                RES["delivery"] = []
            DL_ = job["DL"]
            if job.get("carry_real"):                   # real carry: dl_next is only reached when the delivery did not complete
                RES["stopped"] = "delivery not completed: " + str((job.get("dl") or {}).get("result")); ev("delivery_failed", sim_t=t, result=(job.get("dl") or {}).get("result")); break
            if not DL_["todo"]:
                RES["stopped"] = None; RES["delivery_done"] = True; ev("delivery_test_done", sim_t=t); break
            tid_, seat_ = DL_["todo"].pop(0)
            job["dl"] = {"table": tid_, "seat": seat_, "t0": t, "replans": 0}
            phase, t_ph = "dl_compute", t
        elif phase in ("dl_compute", "dl_perceive") and t - t_ph < 1.5:
            body.drive(0.0, 0.0, 0.0, DM_)            # stand still before the scan
        elif phase in ("dl_compute", "dl_perceive"):    # scan -> stance (robot sensors; map prior only where the scan does not see)
            body.drive(0.0, 0.0, 0.0, DM_)
            DL_ = job["DL"]; dl_ = job["dl"]; DLS = DL_["mod"]; tb_ = DL_["tables"][dl_["table"]]
            dlpts_ = lidar_points() if LIDAR is not None else head_points()
            occ_ = sorted(set(DL_["occ"] + [dl_["seat"]]))
            S_ = np.array([DL_["seats"][s_] for s_ in occ_ if s_ in DL_["seats"]]) if occ_ else np.zeros((0, 2))
            def _unm(xy, _S=S_):
                xy = np.asarray(xy)
                if len(_S) == 0 or len(xy) == 0:
                    return np.zeros(len(xy), bool)
                return np.min(np.linalg.norm(xy[:, None, :] - _S[None], axis=2), axis=1) < 0.35
            infl_ = disk + sg["xy_m"]; DLMAP_ = CR.load_map(infl_)   # Dhruv: 0.5 m + sigma; our 0.10 m margin dropped from planning (17:3x)
            def _free(q, _M=DLMAP_):
                r_, c_ = CR._cell(_M, q)
                return 0 <= r_ < _M["free"].shape[0] and 0 <= c_ < _M["free"].shape[1] and bool(_M["free"][r_, c_])
            if CARRYING_:                      # carrying: the pre-stance is a turn point (swept circle clears 0.10 m + noise)
                _M0c, _dtc = DLS._dt_map()
                def _free(q, _M0=_M0c, _dt=_dtc):
                    return DLS._clr(_M0, _dt, q) >= R_SW + 0.14 + 0.05      # + one map cell so the live swept-circle check can pass
            res_ = DLS.compute_stance(dlpts_ if dlpts_ is not None else np.zeros((0, 3)), {"centre": tb_["centre"], "size": tb_["size"], "yaw_deg": tb_["yaw_deg"]},
                                     float(tb_["top_height"]), DL_["seats"].get(dl_["seat"]), _unm, _free,
                                     prior_xy=DLS.prior_points(tb_["centre"]), centre_only=bool(job.get("carry_real")),
                                     near_stance=dl_.get("target") if phase == "dl_perceive" else None, people_xy=S_)
            dlrec_ = {"sim_t": round(t, 2), "phase": phase, "table": dl_["table"], "seat": dl_["seat"], "occupied_seats": occ_, "est": [round(v, 4) for v in p], "sigma": sg,
                    "inflation_m": round(infl_, 3), "ok": res_["ok"], "table_perceived": res_["table"], "n_points": res_.get("n_points")}
            if res_["ok"]:
                dlrec_.update({"stance": res_["stance"], "pre": res_["pre"], "checks": {k_: res_["chosen"].get(k_) for k_ in ("edge", "edge_to_seat_m", "place_to_seat_m", "furniture_footprint_m",
                             "furniture_pelvis_m", "unmapped_footprint_m", "approach_furniture_m", "approach_unmapped_m")}, "n_tried": res_["n_tried"],
                             "rejected_sample": [{k_: r_.get(k_) for k_ in ("edge", "stance", "fails")} for r_ in (res_.get("rejected") or [])[-4:]]})
            else:
                dlrec_.update({"reason": res_["reason"], "closest": [{k_: r_.get(k_) for k_ in ("edge", "stance", "fails")} for r_ in res_.get("closest", [])]})
            ev("delivery_stance", **dlrec_)
            dl_.setdefault("computed", []).append(dlrec_)
            if res_.get("table") and res_["table"].get("centre") is not None:   # target-surface exemption follows the PERCEIVED table
                _cr = DLS._rect_corners(res_["table"]["centre"], res_["table"]["size"], math.radians(res_["table"]["yaw_deg"]))
                TGT["box"] = [float(_cr[:, 0].min()) - 0.06, float(_cr[:, 0].max()) + 0.06, float(_cr[:, 1].min()) - 0.06, float(_cr[:, 1].max()) + 0.06]
                TGT["source"] = f"perceived {dl_['table']} ({res_['table'].get('source')}, {phase})"
            if res_["table"].get("source", "").startswith("prior"):
                RES["fallbacks"].append({"id": "L-TABLE-PRIOR", "where": f"delivery stance {dl_['table']} ({phase})", "why": res_["table"]["source"]})
            if not res_["ok"]:
                dl_["result"] = "no safe stance"; RES["delivery"].append(dl_); phase, t_ph = "dl_next", t; continue
            if phase == "dl_compute" and CARRYING_:
                dl_["target"] = res_["stance"]; dl_["pre"] = res_["pre"]; dl_["mode"] = "carrying the tray" if job.get("carry_real") else "virtual tray footprint, not a carry"
                crr_ = DLS.carry_route(np.array(p[:2]), p[3], np.array(res_["pre"]), sg["xy_m"], FOOT, R_SW, exclude_start_box=ST_BOX, need=0.18)
                if not crr_["ok"]:                      # only if no route keeps 4 cm over the live gate: the tight route (live gate still governs)
                    crr_ = DLS.carry_route(np.array(p[:2]), p[3], np.array(res_["pre"]), sg["xy_m"], FOOT, R_SW, exclude_start_box=ST_BOX)
                    crr_["tight"] = True
                if not crr_["ok"]:
                    ev("no_route_under_carry_rule", **{**({k_: crr_.get(k_) for k_ in ("why", "need_m", "turn_need_m", "sigma_m")}), "sim_t": (t), "table": (dl_["table"])})
                    dl_["result"] = "no route under the carry rule"; dl_["no_route"] = crr_; RES["delivery"].append(dl_); phase, t_ph = "dl_next", t; continue
                legs_ = DLS.split_legs_gap(crr_["legs"], FOOT, a.dl_max_leg)
                dl_.setdefault("routes", []).append({"sim_t": round(t, 2), **{k_: crr_.get(k_) for k_ in ("route", "legs", "min_leg_clearance_m", "need_m", "turn_need_m")}, "split": legs_})
                job["legs"] = [L_["to"] for L_ in legs_]; job["leg_meta"] = legs_; job["leg_i"] = 0
                ev("walk_start", target=f"{dl_['table']} pre-stance (" + ("carrying the tray" if job.get("carry_real") else "virtual tray footprint, not a carry") + ")", route=crr_["route"], legs=len(legs_),
                   min_leg_clearance_map_m=crr_["min_leg_clearance_m"], need_m=crr_["need_m"], turn_need_m=crr_["turn_need_m"], est=p, sigma=sg)
                phase, t_ph = "dl_leg_turn", t; job["face_seg_yaw0"] = None; job["face_hold_until"] = None; job["turn_chk"] = None
            elif phase == "dl_compute":
                dl_["target"] = res_["stance"]; dl_["pre"] = res_["pre"]
                rr_ = DLS.rule_route(np.array(p[:2]), np.array(res_["pre"]), sg["xy_m"], margin=0.0, max_leg=a.dl_max_leg_hard, max_leg_soft=a.dl_max_leg)
                if not rr_["ok"]:
                    ev("no_route_under_rule", **{**({k_: rr_.get(k_) for k_ in ("why", "tightest", "inflation_pass_m", "inflation_stop_m", "sigma_m")}), "sim_t": (t), "table": (dl_["table"])})
                    dl_["result"] = "no route under the rule"; dl_["no_route"] = rr_; RES["delivery"].append(dl_); phase, t_ph = "dl_next", t; continue
                dl_.setdefault("routes", []).append({"sim_t": round(t, 2), "from": [round(v, 3) for v in p[:2]], **rr_})
                job["legs"] = rr_["route"][1:]; job["leg_i"] = 0
                lv0_ = live_stop_disk(t, f"{dl_['table']} start", sg["xy_m"])
                if not lv0_.get("ok"):
                    ev("no_safe_stop", sim_t=t, table=dl_["table"], where="start", live=lv0_)
                    dl_["result"] = "no safe stop (live stop disk at the start)"; RES["delivery"].append(dl_); RES["stopped"] = "no safe stop at the start"; break
                ev("walk_start", target=f"{dl_['table']} pre-stance", route=rr_["route"], legs=rr_["legs"], turn_points=rr_["turn_points"],
                   inflation_pass_m=rr_["inflation_pass_m"], inflation_stop_m=rr_["inflation_stop_m"], tightest=rr_["tightest"], est=p, sigma=sg)
                phase, t_ph = "dl_leg_turn", t; job["face_seg_yaw0"] = None; job["face_hold_until"] = None
            else:                                       # re-perceived at the pre-stance: final target from this scan
                moved_ = math.dist(res_["stance"][:2], dl_["target"][:2])
                ev("reperception", sim_t=t, table=dl_["table"], n_top_points=res_["table"].get("n_top_points"), table_source=res_["table"].get("source"),
                   stance_initial=dl_["target"], stance_new=res_["stance"], stance_correction_m=round(moved_, 3),
                   heading_correction_deg=round(wrap(res_["stance"][2] - dl_["target"][2]), 2))
                dl_["target_initial"] = dl_["target"]; dl_["target"] = res_["stance"]; dl_["target_shift_m"] = round(moved_, 3)
                if math.dist(res_["pre"], p[:2]) > 0.20 and dl_["replans"] < 1:
                    dl_["replans"] += 1; dl_["pre"] = res_["pre"]; phase, t_ph = "dl_compute", t; continue
                phase, t_ph = "dl_approach", t
                ev("approach_start", sim_t=t, table=dl_["table"], target=dl_["target"], est=p, sigma=sg)
        elif phase == "dl_leg_turn":                    # in-place turn at a stop-disk-free point to face the next straight leg
            if job.get("leg_turn_for") != (job.get("dl", {}).get("table"), job["leg_i"], len(job["legs"])):
                job["leg_turn_for"] = (job.get("dl", {}).get("table"), job["leg_i"], len(job["legs"])); job["leg_turn_yaw0"] = p[3]
            nx_ = job["legs"][job["leg_i"]]; hd_ = math.degrees(math.atan2(nx_[1] - p[1], nx_[0] - p[0])); err = wrap(hd_ - p[3])
            if CARRYING_:
                hd_ = float(job["leg_meta"][job["leg_i"]]["heading"]); err = wrap(hd_ - p[3])
                tc_ = job.get("turn_chk")
                if abs(err) > 3.0 and (tc_ is None or not tc_.get("ok")):   # live swept-circle check before turning (carryingTray)
                    body.drive(0.0, 0.0, 0.0, DM_)
                    if tc_ is None or t >= tc_["next"]:
                        lvt_ = live_stop_disk(t, f"{job['dl']['table']} turn {job['leg_i'] + 1} (swept circle)", 0.0, radius=R_SW + 0.10)
                        n_ = (tc_ or {}).get("n", 0) + 1
                        job["turn_chk"] = {"ok": bool(lvt_.get("ok")), "n": n_, "next": t + 2.0, "live": {k_: lvt_.get(k_) for k_ in ("distance_m", "need_m", "noise_m", "nearest_world_xy")}}
                        if not lvt_.get("ok") and n_ >= 3:
                            ev("no_turn_space", sim_t=t, table=job["dl"]["table"], leg=job["leg_i"] + 1, live=job["turn_chk"]["live"], est=p, sigma=sg)
                            job["dl"]["result"] = "no turn space (live swept circle)"; RES["delivery"].append(job["dl"]); RES["stopped"] = "no turn space while carrying" + ("" if job.get("carry_real") else " (virtual tray)"); break
                    continue
            if job.get("face_hold_until") is not None:
                body.drive(0.0, 0.0, 0.0, DM_)
                if t >= job["face_hold_until"]:
                    job["face_hold_until"] = None; job["face_seg_yaw0"] = body.pose_lab()[3]
            elif abs(err) > 3.0 and t - t_ph < 40:
                if job.get("face_seg_yaw0") is None:
                    job["face_seg_yaw0"] = p[3]
                body.drive(*walk_cmd(0.0, 0.0, float(np.clip(math.radians(1.5 * err), -0.4, 0.4))), DM_)
                if abs(wrap(p[3] - job["face_seg_yaw0"])) >= 45.0 and abs(err) > 10.0:
                    job["face_hold_until"] = t + 1.2
            else:
                body.drive(0.0, 0.0, 0.0, DM_); job["leg_heading"] = hd_; job["turn_chk"] = None; job["blocked_since"] = None; job["vy_c"] = 0.0
                turned_ = abs(wrap(p[3] - job.get("leg_turn_yaw0", p[3])))
                gp_ = CARRYING_ and bool(job["leg_meta"][job["leg_i"]].get("gap_pass"))
                phase, t_ph = ("dl_postturn" if turned_ > 30.0 else ("dl_gap_lineup" if gp_ else "dl_leg_go")), t; job["pt_state"] = None; job["gl_state"] = None
                ev("leg_start", sim_t=t, table=job["dl"]["table"], leg=job["leg_i"] + 1, to=nx_, heading=round(hd_, 1), est=p, sigma=sg)
        elif phase == "dl_postturn":                    # turning adds sigma (0.12 m/rad): stand still, fix, then check the leg's sigma budget
            body.drive(0.0, 0.0, 0.0, DM_)
            if job.get("pt_state") is None:
                job["pt_state"] = {"t0": t, "tries": 0, "next": None}
            ps_ = job["pt_state"]
            if ps_["next"] is None:
                if not (getattr(body.odom, "still_s", 0.0) >= 1.0 or t - ps_["t0"] >= 10.0) or t - ps_["t0"] < 1.2:
                    continue
                ps_["next"] = t
            if t < ps_["next"]:
                continue
            fx_ = dl_agree_fix(t, f"{job['dl']['table']}_postturn{job['leg_i'] + 1}"); ps_["tries"] += 1
            p = body.pose_lab(); sg = body.pose_sigma()
            nx_ = job["legs"][job["leg_i"]]; L_ = math.dist(p[:2], nx_); pred_ = sg["xy_m"] + a.dl_sigma_growth * L_
            fx_.update({"predicted_sigma_next_leg": round(pred_, 3), "next_leg_m": round(L_, 3)})
            ev("stop_fix", **{**(fx_), "table": (job["dl"]["table"]), "node": (f"post-turn {job['leg_i'] + 1}")})
            job["dl"].setdefault("nodes", []).append({"node": f"post-turn {job['leg_i'] + 1}", "fixes": [fx_]})
            if pred_ > sig_lim * 0.95 and not fx_["accepted"]:
                if ps_["tries"] < 2:
                    ps_["next"] = t + 2.0; continue
                ev("no_localization", sim_t=t, table=job["dl"]["table"], why="sigma would exceed the limit on the next leg (after a turn)", sigma=sg,
                   predicted_sigma_next=round(pred_, 3), next_leg_m=round(L_, 3), sigma_limit=sig_lim)
                job["dl"]["result"] = "no localization"; RES["delivery"].append(job["dl"]); RES["stopped"] = f"no localization after a turn ({job['dl']['table']})"; break
            gp_ = CARRYING_ and bool(job["leg_meta"][job["leg_i"]].get("gap_pass"))
            phase, t_ph = ("dl_gap_lineup" if gp_ else "dl_leg_go"), t; job["gl_state"] = None
        elif phase == "dl_gap_lineup":                  # carryingTray (coordinator 18:0x): select the gap with global sigma, line up on its
            lm_ = job["leg_meta"][job["leg_i"]]; gi_ = lm_.get("gap") or {}   # axis from live edges, then pass straight through without stopping
            if job.get("gl_state") is None:
                job["gl_state"] = {"t0": t, "tries": 0, "next": t + 1.0, "side": None, "recs": []}
            gs_ = job["gl_state"]
            if gs_["side"] is not None:                 # sidestep onto the gap axis, heading held
                (vx, vy), dist = body_vel_to(p, gs_["side"], 0.05)
                body.drive(*walk_cmd(vx, vy, float(np.clip(math.radians(1.5 * wrap(job["leg_heading"] - p[3])), -0.2, 0.2))), DM_)
                if dist < 0.01 or t - gs_["side_t0"] > 15.0:
                    body.drive(0.0, 0.0, 0.0, DM_); gs_["side"] = None; gs_["next"] = t + 1.2
                continue
            body.drive(0.0, 0.0, 0.0, DM_)
            if t < gs_["next"]:
                continue
            Bg_, _ = body_frame_points("c_leg")
            lft_, rgt_, off_ = DLS.gap_edges_live(Bg_, FOOT)
            alt_ = gi_.get("alt_gap_distance_m"); sig_ok_ = alt_ is None or sg["xy_m"] < alt_ / 2.0
            rec_ = {"sim_t": round(t, 2), "sigma": round(sg["xy_m"], 3), "alt_gap_distance_m": alt_, "sigma_ok": bool(sig_ok_),
                    "edge_left_m": None if lft_ is None else round(lft_, 3), "edge_right_m": None if rgt_ is None else round(rgt_, 3), "offset_m": None if off_ is None else round(off_, 3)}
            gs_["recs"].append(rec_); gs_["tries"] += 1
            if not sig_ok_ or off_ is None:
                if gs_["tries"] < 4:
                    gs_["next"] = t + 2.0; continue
                ev("gap_not_resolved", sim_t=t, table=job["dl"]["table"], leg=job["leg_i"] + 1, recs=gs_["recs"], est=p, sigma=sg)
                job["dl"]["result"] = "gap not resolved (sigma vs alternative gap, or edges not seen live)"; RES["delivery"].append(job["dl"]); RES["stopped"] = "gap not resolved"; break
            if abs(off_) > 0.02 and gs_["tries"] < 4:
                hd_r = math.radians(job["leg_heading"]); nrm_ = np.array([-math.sin(hd_r), math.cos(hd_r)])
                gs_["side"] = (np.array(p[:2]) + nrm_ * off_).tolist(); gs_["side_t0"] = t
                continue
            ev("gap_lineup", sim_t=t, table=job["dl"]["table"], leg=job["leg_i"] + 1, gap=gi_, recs=gs_["recs"], est=p, sigma=sg)
            job["dl"].setdefault("gaps", []).append({"leg": job["leg_i"] + 1, "gap": gi_, "lineup": gs_["recs"], "t_enter": round(t, 2)})
            phase, t_ph = "dl_leg_go", t; job["blocked_since"] = None; job["vy_c"] = 0.0
        elif phase == "dl_leg_go":                      # straight leg, heading held, <= 0.2 m/s (0.08 m/s for the last 0.3 m)
            nx_ = job["legs"][job["leg_i"]]; dist0 = math.hypot(nx_[0] - p[0], nx_[1] - p[1])
            (vx, vy), dist = body_vel_to(p, nx_, 0.08 if dist0 < 0.30 else min(a.v_max, 0.15 if CARRYING_ else 0.20))
            wz = float(np.clip(math.radians(1.5 * wrap(job["leg_heading"] - p[3])), -0.2, 0.2))
            if CARRYING_:
                lm_ = job["leg_meta"][job["leg_i"]]; phn_ = "c_withdraw" if str(lm_.get("mode", "")).startswith("withdraw") else "c_leg"
                g_ = carry_gate(t, phn_)
                if g_ is not None:
                    if not lm_["mode"].startswith("withdraw"):
                        Bc_, _ = body_frame_points(phn_)
                        job["vy_c"], lc_, rc_ = DLS.lateral_correction(Bc_, FOOT)
                    if not g_.get("ok"):
                        job["blocked_since"] = job.get("blocked_since") or t
                        ev("carry_gate_wait", sim_t=t, table=job["dl"]["table"], leg=job["leg_i"] + 1, gate=g_, est=p)
                    else:
                        job["blocked_since"] = None
                if job.get("blocked_since") is not None:
                    vx, vy, wz = 0.0, 0.0, 0.0
                    if t - job["blocked_since"] > 10.0:
                        body.drive(0.0, 0.0, 0.0, DM_)
                        ev("carry_gate_blocked", sim_t=t, table=job["dl"]["table"], leg=job["leg_i"] + 1, est=p, sigma=sg)
                        job["dl"]["result"] = "carry gate blocked (waited 10 s)"; RES["delivery"].append(job["dl"]); RES["stopped"] = "carry gate blocked (" + ("carrying the tray" if job.get("carry_real") else "virtual tray footprint") + ")"; break
                else:
                    vy = vy + job.get("vy_c", 0.0)
            body.drive(*walk_cmd(vx, vy, wz), DM_)
            if dist < 0.05:
                body.drive(0.0, 0.0, 0.0, DM_); phase, t_ph = "dl_node", t; job["node_state"] = None
                ev("leg_end", sim_t=t, table=job["dl"]["table"], leg=job["leg_i"] + 1, est=p, sigma=sg)
            elif t - t_ph > 90:
                ev("walk_timeout", sim_t=t, est=p); job["dl"]["result"] = "leg timeout"; RES["delivery"].append(job["dl"]); RES["stopped"] = "leg timeout"; break
        elif phase == "dl_node":                        # stopped at a stop point: stillness, agreement fix, sigma check, re-plan under the rule
            body.drive(0.0, 0.0, 0.0, DM_)
            dl_ = job["dl"]; DLS = job["DL"]["mod"]
            if job.get("node_state") is None:
                job["node_state"] = {"t0": t, "tries": 0, "next_try": None, "recs": []}
            nd_ = job["node_state"]
            still_ = getattr(body.odom, "still_s", 0.0) >= 1.0
            if nd_["next_try"] is None:
                if not (still_ or t - nd_["t0"] >= 10.0) or t - nd_["t0"] < 1.2:
                    continue
                nd_["next_try"] = t
            if t < nd_["next_try"]:
                continue
            fx_ = dl_agree_fix(t, f"{dl_['table']}_node{job['leg_i'] + 1}")
            fx_.update({"try": nd_["tries"] + 1, "still": bool(still_), "still_wait_s": round(nd_["next_try"] - nd_["t0"], 2)})
            p = body.pose_lab(); sg = body.pose_sigma()
            nd_["tries"] += 1; nd_["recs"].append(fx_)
            # does the next leg fit under the sigma limit?
            at_pre_ = job["leg_i"] + 1 >= len(job["legs"])
            nxt_len_ = 0.0 if at_pre_ else math.dist(job["legs"][job["leg_i"]], job["legs"][job["leg_i"] + 1])
            pred_ = sg["xy_m"] + a.dl_sigma_growth * nxt_len_
            fx_["predicted_sigma_next_leg"] = round(pred_, 3); fx_["next_leg_m"] = round(nxt_len_, 3)
            ev("stop_fix", **{**(fx_), "table": (dl_["table"]), "node": (job["leg_i"] + 1)})
            rr_pre_ = None
            if not at_pre_ and not CARRYING_:                             # re-plan now: a route that fails only because of the current sigma also calls for another fix
                rr_pre_ = DLS.rule_route(np.array(p[:2]), np.array(dl_["pre"]), sg["xy_m"], margin=0.0, max_leg=a.dl_max_leg_hard, max_leg_soft=a.dl_max_leg)
                fx_["replan_ok"] = bool(rr_pre_["ok"])
            need_fix_ = pred_ > sig_lim * 0.95 or (rr_pre_ is not None and not rr_pre_["ok"])
            if need_fix_ and not fx_["accepted"]:
                if nd_["tries"] < 2:
                    nd_["next_try"] = t + 2.0; continue
                why_ = "sigma would exceed the limit on the next leg" if pred_ > sig_lim * 0.95 else "no route under the rule at the current sigma"
                ev("no_localization", sim_t=t, table=dl_["table"], why=why_, sigma=sg, predicted_sigma_next=round(pred_, 3), next_leg_m=round(nxt_len_, 3),
                   sigma_limit=sig_lim, tightest=(rr_pre_ or {}).get("tightest"), fixes=nd_["recs"])
                dl_.setdefault("nodes", []).append({"node": job["leg_i"] + 1, "fixes": nd_["recs"], "predicted_sigma_next": round(pred_, 3)})
                dl_["result"] = "no localization"; dl_["no_localization"] = why_; RES["delivery"].append(dl_); job["node_state"] = None
                RES["stopped"] = f"no localization at a stop ({dl_['table']})"; break
            if CARRYING_:                     # carrying: no stop disk; the plan's legs continue (turn checks happen live before turning)
                dl_.setdefault("nodes", []).append({"node": job["leg_i"] + 1, "fixes": nd_["recs"], "predicted_sigma_next": round(pred_, 3)})
                job["node_state"] = None; job["leg_i"] += 1
                if job["leg_i"] >= len(job["legs"]):
                    phase, t_ph = "dl_face", t; job["face_seg_yaw0"] = None; job["face_hold_until"] = None; job["turn_chk"] = None
                    ev("at_pre_stance", sim_t=t, table=dl_["table"], est=p, sigma=sg)
                else:
                    phase, t_ph = "dl_leg_turn", t; job["face_seg_yaw0"] = None; job["face_hold_until"] = None; job["turn_chk"] = None
                continue
            lv_ = live_stop_disk(t, f"{dl_['table']}_node{job['leg_i'] + 1}", sg["xy_m"])
            fx_["live_stop_disk"] = {k_: lv_.get(k_) for k_ in ("ok", "distance_m", "need_m", "noise_m", "deficit_m", "nearest_world_xy")}
            if not lv_.get("ok"):                       # never turn here: straight (no turn) to a point that passes, else wait and report
                adj_ = DLS.straight_to_stop_free(p[:2], p[3], sg["xy_m"], float(lv_.get("deficit_m") or 0.0) + float(lv_.get("noise_m") or 0.0))
                if adj_ is not None and job.get("adjusts", 0) < 2:
                    job["adjusts"] = job.get("adjusts", 0) + 1; job["node_state"] = None
                    job["legs"] = [adj_["xy"]] + job["legs"][job["leg_i"]:]; job["leg_i"] = 0; job["leg_heading"] = p[3]
                    ev("straight_adjust", sim_t=t, table=dl_["table"], why="live stop disk failed", to=adj_["xy"], d_m=adj_["d_m"], est=p, sigma=sg, live=fx_["live_stop_disk"])
                    phase, t_ph = "dl_leg_go", t; continue
                ev("no_safe_stop", sim_t=t, table=dl_["table"], where=f"node {job['leg_i'] + 1}", live=fx_["live_stop_disk"], est=p, sigma=sg)
                dl_.setdefault("nodes", []).append({"node": job["leg_i"] + 1, "fixes": nd_["recs"]})
                dl_["result"] = "no safe stop (live stop disk)"; RES["delivery"].append(dl_); job["node_state"] = None
                RES["stopped"] = f"no safe stop ({dl_['table']}): waiting and reporting, no turn"; break
            dl_.setdefault("nodes", []).append({"node": job["leg_i"] + 1, "fixes": nd_["recs"], "predicted_sigma_next": round(pred_, 3)})
            job["node_state"] = None
            job["leg_i"] += 1
            if job["leg_i"] >= len(job["legs"]):        # at the pre-stance
                phase, t_ph = "dl_face", t; job["face_seg_yaw0"] = None; job["face_hold_until"] = None
                ev("at_pre_stance", sim_t=t, table=dl_["table"], est=p, sigma=sg)
            elif rr_pre_ is not None and not rr_pre_["ok"] and str(rr_pre_.get("why", "")).startswith("start not free") \
                    and job.get("adjusts", 0) < 2 and DLS.straight_to_stop_free(p[:2], p[3], sg["xy_m"], 0.0) is not None:
                # the fix moved the estimate off the stop-free point: straight (no turn) to the nearest stop-free point, then stop again
                adj_ = DLS.straight_to_stop_free(p[:2], p[3], sg["xy_m"], 0.0)
                job["adjusts"] = job.get("adjusts", 0) + 1
                job["legs"] = [adj_["xy"]] + job["legs"][job["leg_i"]:]; job["leg_i"] = 0; job["leg_heading"] = p[3]
                ev("straight_adjust", sim_t=t, table=dl_["table"], to=adj_["xy"], d_m=adj_["d_m"], est=p, sigma=sg)
                phase, t_ph = "dl_leg_go", t
            else:
                job["adjusts"] = 0
                rr_ = rr_pre_
                if not rr_["ok"]:
                    ev("no_route_under_rule", **{**({k_: rr_.get(k_) for k_ in ("why", "tightest", "inflation_pass_m", "inflation_stop_m", "sigma_m")}), "sim_t": (t), "table": (dl_["table"])})
                    dl_["result"] = "no route under the rule"; dl_["no_route"] = rr_; RES["delivery"].append(dl_); phase, t_ph = "dl_next", t
                else:
                    dl_["routes"].append({"sim_t": round(t, 2), "from": [round(v, 3) for v in p[:2]], **rr_})
                    job["legs"] = rr_["route"][1:]; job["leg_i"] = 0
                    phase, t_ph = "dl_leg_turn", t; job["face_seg_yaw0"] = None; job["face_hold_until"] = None
        elif phase == "dl_face":                        # turn in place at the pre-stance (0.5 m + sigma free) to face the table
            hd_ = job["dl"]["target"][2]; err = wrap(hd_ - p[3])
            tc_ = job.get("turn_chk")
            if CARRYING_ and abs(err) > 3.0 and (tc_ is None or not tc_.get("ok")):
                body.drive(0.0, 0.0, 0.0, DM_)
                if tc_ is None or t >= tc_["next"]:
                    lvt_ = live_stop_disk(t, f"{job['dl']['table']} face (swept circle)", 0.0, radius=R_SW + 0.10)
                    n_ = (tc_ or {}).get("n", 0) + 1
                    job["turn_chk"] = {"ok": bool(lvt_.get("ok")), "n": n_, "next": t + 2.0, "live": {k_: lvt_.get(k_) for k_ in ("distance_m", "need_m", "noise_m", "nearest_world_xy")}}
                    if not lvt_.get("ok") and n_ >= 3:
                        ev("no_turn_space", sim_t=t, table=job["dl"]["table"], leg="face", live=job["turn_chk"]["live"], est=p, sigma=sg)
                        job["dl"]["result"] = "no turn space at the pre-stance (live swept circle)"; RES["delivery"].append(job["dl"]); RES["stopped"] = "no turn space at the pre-stance"; break
                continue
            if job.get("face_hold_until") is not None:
                body.drive(0.0, 0.0, 0.0, DM_)
                if t >= job["face_hold_until"]:
                    job["face_hold_until"] = None; job["face_seg_yaw0"] = body.pose_lab()[3]
            elif abs(err) > 3.0 and t - t_ph < 40:
                if job.get("face_seg_yaw0") is None:
                    job["face_seg_yaw0"] = p[3]
                body.drive(*walk_cmd(0.0, 0.0, float(np.clip(math.radians(1.5 * err), -0.4, 0.4))), DM_)
                if abs(wrap(p[3] - job["face_seg_yaw0"])) >= 45.0 and abs(err) > 10.0:
                    job["face_hold_until"] = t + 1.2
            else:
                body.drive(0.0, 0.0, 0.0, DM_); phase, t_ph = "dl_perceive", t
        elif phase == "dl_approach":                    # straight, heading held, slow: the target table is exempt only here
            tg_ = job["dl"]["target"]; dist0 = math.hypot(tg_[0] - p[0], tg_[1] - p[1])
            (vx, vy), dist = body_vel_to(p, tg_, 0.06 if dist0 < 0.30 else 0.10)
            wz = float(np.clip(math.radians(1.5 * wrap(tg_[2] - p[3])), -0.2, 0.2))
            if CARRYING_:                     # final slow approach: target table exempt (TC_BOX), all other furniture gated
                g_ = carry_gate(t, "c_final")
                if g_ is not None and not g_.get("ok"):
                    job["blocked_since"] = job.get("blocked_since") or t; ev("carry_gate_wait", sim_t=t, table=job["dl"]["table"], leg="final", gate=g_, est=p)
                elif g_ is not None:
                    job["blocked_since"] = None
                if job.get("blocked_since") is not None:
                    vx, vy, wz = 0.0, 0.0, 0.0
                    if t - job["blocked_since"] > 10.0:
                        job["dl"]["result"] = "carry gate blocked on the final approach"; RES["delivery"].append(job["dl"]); RES["stopped"] = "carry gate blocked (final approach)"; break
            body.drive(*walk_cmd(vx, vy, wz), DM_)
            if dist < 0.04 or t - t_ph > 40:
                body.drive(0.0, 0.0, 0.0, DM_); phase, t_ph = "dl_settle", t
                job["dl"]["arrive"] = {"sim_t": round(t, 2), "est": [round(v, 4) for v in p], "dist_m": round(dist, 3), "timeout": dist >= 0.04}
                ev("at_delivery_stance", sim_t=t, table=job["dl"]["table"], est=p, sigma=sg, dist=round(dist, 3))
        elif phase == "dl_settle":
            body.drive(0.0, 0.0, 0.0, DM_)
            if t - t_ph >= a.dl_settle:
                DL_ = job["DL"]; dl_ = job["dl"]; DLS = DL_["mod"]; tb_ = DL_["tables"][dl_["table"]]
                dlpts_ = lidar_points() if LIDAR is not None else head_points()
                if dlpts_ is None:
                    dlpts_ = np.zeros((0, 3))
                tab_ = DLS.perceive_table(dlpts_, {"centre": tb_["centre"], "size": tb_["size"], "yaw_deg": tb_["yaw_deg"]}, float(tb_["top_height"]))
                tpoly_ = DLS._rect_corners(tab_["centre"], tab_["size"], math.radians(tab_["yaw_deg"]))
                bd_ = dlpts_[(dlpts_[:, 2] > 0.10) & (dlpts_[:, 2] < 1.80)]
                occ_ = sorted(set(DL_["occ"] + [dl_["seat"]])); S_ = np.array([DL_["seats"][s_] for s_ in occ_ if s_ in DL_["seats"]])
                um_ = np.min(np.linalg.norm(bd_[:, None, :2] - S_[None], axis=2), axis=1) < 0.35 if len(S_) else np.zeros(len(bd_), bool)
                live_ = DLS.check({"stance": [p[0], p[1], p[3]], "normal": [0, 0]}, tpoly_, bd_[~um_, :2], bd_[um_, :2])
                dl_["settled"] = {"sim_t": round(t, 2), "est": [round(v, 4) for v in p], "sigma": sg, "est_err_to_target_m": round(math.dist(p[:2], dl_["target"][:2]), 4),
                                  "est_heading_err_deg": round(wrap(p[3] - dl_["target"][2]), 2), "live_clearance_robot_sensed": live_}
                ev("delivery_settled", **{**(dl_["settled"]), "table": (dl_["table"])})
                if a.dock_fix_report_only:
                    try:
                        dl_["lidar_report"] = {"matcher_2d": MATCH.match(dlpts_, np.array(p[:2]), sg["xy_m"])}
                        if job.get("LMATCH") is not None:
                            dl_["lidar_report"]["matcher_layered"] = job["LMATCH"].match(dlpts_, np.array(p[:2]), sg["xy_m"])
                    except Exception as ex_:
                        dl_["lidar_report"] = {"error": str(ex_)[:200]}
                if CARRYING_:
                    sn_ = [r_ for r_ in RES["carry"]["sensed"] if r_.get("clearance_m") is not None and r_["t"] >= dl_["t0"]]
                    dl_["carry_min_sensed"] = min(sn_, key=lambda r_: r_["clearance_m"]) if sn_ else None
                if job.get("carry_real"):                   # place on the table perceived NOW (lidar + head depth at the stance)
                    hp_ = head_points(); allp_ = dlpts_ if hp_ is None else np.vstack([dlpts_, hp_])
                    tab2_ = DLS.perceive_table(allp_, {"centre": tb_["centre"], "size": tb_["size"], "yaw_deg": tb_["yaw_deg"]}, float(tb_["top_height"]))
                    cr_ = DLS._rect_corners(tab2_["centre"], tab2_["size"], math.radians(tab2_["yaw_deg"]))
                    ins_ = (rect_inside_m(allp_[:, :2], tab2_) > 0.03) & (np.abs(allp_[:, 2] - float(tb_["top_height"])) < 0.04) if len(allp_) else np.zeros(0, bool)
                    zt_ = allp_[ins_, 2] if len(allp_) else np.zeros(0)
                    if len(zt_) >= 20:
                        top_ = {"top_height_m": round(float(np.median(zt_)), 4), "n": int(len(zt_)), "source": "measured: median height of lidar + head-depth points on the perceived top"}
                    else:
                        top_ = {"top_height_m": float(tb_["top_height"]), "n": int(len(zt_)), "source": "map prior (too few top points)"}
                        RES["fallbacks"].append({"id": "L-TABLE-TOP-PRIOR", "where": f"place {dl_['table']}", "why": f"{len(zt_)} top points"})
                    if str(tab2_.get("source", "")).startswith("prior"):
                        RES["fallbacks"].append({"id": "L-TABLE-PRIOR", "where": f"place {dl_['table']} (at the stance)", "why": tab2_["source"]})
                    job["place_table"] = {"rect": tab2_, "top": top_}; dl_["place_table"] = job["place_table"]
                    TGT["box"] = [float(cr_[:, 0].min()) - 0.06, float(cr_[:, 0].max()) + 0.06, float(cr_[:, 1].min()) - 0.06, float(cr_[:, 1].max()) + 0.06]
                    TGT["source"] = f"perceived {dl_['table']} at the stance ({tab2_.get('source')})"
                    ev("place_table_perceived", sim_t=t, table=dl_["table"], rect={k_: tab2_.get(k_) for k_ in ("centre", "size", "yaw_deg", "n_top_points", "source")}, top=top_)
                    dl_["result"] = "stance reached carrying the tray"; RES["delivery"].append(dl_); phase, t_ph = "dl_place_approach", t
                    job["pa0"] = list(p)
                elif CARRYING_:
                    dl_["result"] = "stance reached (virtual tray footprint, not a carry)"; RES["delivery"].append(dl_); phase, t_ph = "dl_next", t
                else:
                    phase, t_ph = "dl_backoff", t
        elif phase == "dl_place_approach":              # final slow approach (target table exempt): advance, heading held, until the held tray
            T_tw_ = est_torso() @ job["T_hold"]           # (torso estimate x grasp transform) is over the perceived top by 0.25 m (tray inside by 8.5 cm)
            in_ = rect_inside_m(T_tw_[:2, 3], job["place_table"]["rect"]) - 0.1645; adv_ = math.dist(p[:2], job["pa0"][:2])
            g_ = carry_gate(t, "c_final"); hd_ = job["dl"]["target"][2]
            if g_ is not None and not g_.get("ok"):
                job["blocked_since"] = job.get("blocked_since") or t; ev("carry_gate_wait", sim_t=t, table=job["dl"]["table"], leg="place approach", gate=g_, est=p)
            elif g_ is not None:
                job["blocked_since"] = None
            if job.get("blocked_since") is not None and t - job["blocked_since"] > 10.0:
                body.drive(0.0, 0.0, 0.0, "carry"); RES["stopped"] = "carry gate blocked (place approach)"; phase, t_ph = "end_wait", t; continue
            if in_ >= 0.085 or adv_ > 0.55 or t - t_ph > 30:
                body.drive(0.0, 0.0, 0.0, "carry")
                RES["place_approach"] = {"advanced_m": round(adv_, 3), "tray_inside_m": round(float(in_), 3), "sim_t": round(t, 2), "est": [round(v, 4) for v in p]}
                ev("place_approach_done", **RES["place_approach"])
                if in_ < 0.03:
                    RES["stopped"] = "place approach: tray not over the perceived table"; phase, t_ph = "end_wait", t
                else:
                    phase, t_ph = "c_place", t
            elif job.get("blocked_since") is not None:
                body.drive(0.0, 0.0, 0.0, "carry")
            else:
                body.drive(*walk_cmd(0.05, 0.0, float(np.clip(math.radians(1.5 * wrap(hd_ - p[3])), -0.15, 0.15))), "carry")
        elif phase == "dl_backoff":                     # straight back to the pre-stance, heading held
            pre_ = job["dl"]["pre"]; hd_ = job["dl"]["target"][2]
            (vx, vy), dist = body_vel_to(p, pre_, 0.10)
            body.drive(*walk_cmd(vx, vy, float(np.clip(math.radians(1.5 * wrap(hd_ - p[3])), -0.2, 0.2))), DM_)
            if dist < 0.05 or t - t_ph > 30:
                body.drive(0.0, 0.0, 0.0, DM_); RES["delivery"].append(job["dl"]); job["dl"]["result"] = job["dl"].get("result", "stance reached")
                phase, t_ph = "dl_next", t
        elif phase == "plan":
            if sg["xy_m"] > sig_lim:
                ev("sigma_limit", sim_t=t, sigma=sg); RES["stopped"] = "sigma limit before the walk"; break
            infl = disk + sg["xy_m"] + a.track_margin
            try:
                route = np.asarray(CR.plan(np.array(p[:2]), np.array(S0), CR.load_map(infl)), float)
            except Exception as ex:
                ev("no_path", sim_t=t, target="s0", why=str(ex), inflation_m=round(infl, 3)); RES["stopped"] = f"no path to s0 at {infl:.2f} m: {ex}"; break
            dseat, need = seat_check(route, sg["xy_m"])
            leg = {"target": "s0", "route": np.round(route, 3).tolist(), "inflation_m": round(infl, 3), "min_seat_dist_m": round(dseat, 3), "seat_need_m": round(need, 3)}
            if dseat < need:
                ev("seat_clearance_refused", **leg); RES["stopped"] = "seat clearance"; break
            pp = CR.PurePursuit(route, v_max=a.v_max, v_min=0.08)
            ev("walk_start", **{**(leg), "est": (p), "sigma": (sg)}); phase, t_ph = "walk", t
        elif phase == "walk":
            vx, wz = pp.step(np.array(p[:2]), math.radians(p[3])); vx = min(vx, corner_cap(pp, p))
            body.drive(vx, 0.0, wz, "hold")
            if pp.done:
                body.drive(0.0, 0.0, 0.0, "hold"); phase, t_ph = "face", t
                ev("at_s0", sim_t=t, est=p, sigma=sg)
            elif t - t_ph > a.leg_timeout:
                ev("walk_timeout", sim_t=t, est=p); RES["stopped"] = "walk timeout"; break
        elif phase == "face":                   # turn in place at s0 (full disk) to face the station (+y)
            # in 45 deg segments with a 1.2 s stop and a direct lidar fix after each: during an uninterrupted in-place turn the
            # walking matches are gated off and the leg odometry misses the drift of the turning steps (g1pick7_r1: a 166 deg
            # turn moved the pelvis 0.4 m unseen and sigma reached the 0.6 m limit; a5r2/a6r2 turned less and passed)
            err = wrap(90.0 - p[3])
            if job.get("face_hold_until") is not None:
                body.drive(0.0, 0.0, 0.0, "hold")
                if t >= job["face_hold_until"]:
                    job["face_hold_until"] = None
                    if not a.no_anchor:
                        try_anchor(t, f"face_{job.get('face_seg', 0)}")
                    job["face_seg_yaw0"] = body.pose_lab()[3]; job["face_seg"] = job.get("face_seg", 0) + 1
            elif abs(err) > 3.0 and t - t_ph < 40:
                job.setdefault("face_seg_yaw0", p[3])
                body.drive(*walk_cmd(0.0, 0.0, float(np.clip(math.radians(1.5 * err), -0.4, 0.4))), "hold")
                if abs(wrap(p[3] - job["face_seg_yaw0"])) >= 45.0 and abs(err) > 10.0:
                    job["face_hold_until"] = t + 1.2
            else:
                body.drive(0.0, 0.0, 0.0, "hold"); phase, t_ph = "anchor0", t
        elif phase == "anchor0":
            body.drive(0.0, 0.0, 0.0, "hold")
            if t - t_ph >= 1.2:
                try_anchor(t, "s0")
                if a.walk_hold_test:
                    phase, t_ph = "wh_settle", t; ev("s0_settle_start", sim_t=t, est=body.pose_lab(), sigma=body.pose_sigma())
                else:
                    phase, t_ph = "shift", t
                    ev("shift_start", sim_t=t, est=body.pose_lab(), sigma=body.pose_sigma(), target=S1,
                       corridor_clearance_map_m=None)
        elif phase == "wh_settle":              # walk-hold test: zero command at s0, then end (no approach to the station)
            body.drive(0.0, 0.0, 0.0, "hold")
            if t - t_ph >= a.s0_settle:
                RES.setdefault("walk_hold", {})["s0"] = {"t_start": round(t_ph, 2), "t_end": round(t, 2), "est_end": [round(v, 4) for v in body.pose_lab()],
                                                         "sigma": body.pose_sigma()}
                RES["stopped"] = None; RES["walk_hold_done"] = True
                ev("walk_hold_done", sim_t=t, est=body.pose_lab(), sigma=body.pose_sigma()); break
        elif phase == "shift":                  # heading held, walk to s1 (straight, no turning near furniture)
            tgt_s1 = job.get("s1_target") or [S1[0] + a.aim_right, S1[1]]
            dist0 = math.hypot(tgt_s1[0] - p[0], tgt_s1[1] - p[1])
            # last 0.3 m at <= 0.08 m/s (coordinator 12:0x: g1walkin_r1 arrived at 0.19 m/s and the policy stepped for 4 s)
            (vx, vy), dist = body_vel_to(p, tgt_s1, 0.08 if (dist0 < 0.30 or job.get("reapproach")) else 0.12)
            wz = float(np.clip(math.radians(1.5 * wrap(90.0 - p[3])), -0.2, 0.2))
            body.drive(*walk_cmd(vx, vy, wz), "hold")
            if t - t_ph > 40 and dist >= 0.04:
                body.drive(0.0, 0.0, 0.0, "hold")
                ev("stance_not_reached", sim_t=t, est=p, distance_m=dist)
                RES["stopped"] = "stance not reached"
                break
            if dist < 0.04:
                body.drive(0.0, 0.0, 0.0, "hold"); phase, t_ph = "stance_settle", t
                job["stance_ref"] = None            # taken once the robot has stood still for 2 s (g1pick2_r3 stopped while it stepped to rest)
                ev("at_s1", sim_t=t, est=p, sigma=sg, dist=round(dist, 3), target=[round(v, 3) for v in tgt_s1], reapproach=job.get("reapproach", 0))
        elif phase == "stance_settle":
            body.drive(0.0, 0.0, 0.0, "hold")
            if not job.get("s1_anchor") and t - t_ph >= 1.5:     # standing still: one direct (unblended) lidar fix, then measure drift
                job["s1_anchor"] = True
                if not a.no_anchor:
                    try_anchor(t, "s1")
                POSE_BUF.clear()
            m_now, m_prev = stance_mean(t), stance_mean(t - 1.0)
            steady = m_now is not None and m_prev is not None and math.dist(m_now, m_prev) < 0.02
            fb_, fh_ = feet_now(); LIFT_BUF.append((t, abs(fh_["left"] - fh_["right"])))
            rel_now = -(np.asarray(fb_["left"], float)[:2] + np.asarray(fb_["right"], float)[:2]) / 2.0
            if job.get("still_since") is not None:
                SWAY_BUF.append((t, float(rel_now[0]), float(rel_now[1])))
                while SWAY_BUF and SWAY_BUF[0][0] < t - 5.5:
                    SWAY_BUF.pop(0)
            while LIFT_BUF and LIFT_BUF[0][0] < t - 1.5:
                LIFT_BUF.pop(0)
            planted = bool(LIFT_BUF) and LIFT_BUF[0][0] <= t - 1.0 and max(v_ for (tt, v_) in LIFT_BUF if tt >= t - 1.0) < 0.012
            def restart_window(why_):
                # stance window restarts (coordinator 11:3x): the reference needs 5 s of planted feet AND the lidar check
                job["restarts"] = job.get("restarts", 0) + 1
                ev("stance_window_restart", sim_t=t, why=why_, n=job["restarts"])
                job["still_since"] = None; job["still_h"] = None; POSE_BUF.clear(); LIFT_BUF.clear(); SWAY_BUF.clear()
                REG.ref = None; job["s2s_ref_tried"] = False; job["s2s_collect_until"] = None; job["s2s_clouds"] = []
            if job.get("s1_anchor") and job.get("still_since") is None and (getattr(body.odom, "still_s", 0.0) >= 1.0 or planted):
                job["still_how"] = "zero-velocity" if getattr(body.odom, "still_s", 0.0) >= 1.0 else "no foot lift for 1 s"
                job["still_since"] = t; job["still_h"] = dict(fh_); POSE_BUF.clear(); SWAY_BUF.clear(); ev("feet_still", sim_t=t, est=p, how=job["still_how"])
                if job.get("first_still") is None:
                    job["first_still"] = t
                job["s2s_collect_until"] = t + 1.0; job["s2s_clouds"] = []
            elif job.get("still_since") is not None and job.get("stance_ref") is None and job.get("still_h"):
                d_h = {k_: float(fh_[k_]) - float(job["still_h"][k_]) for k_ in ("left", "right")}
                rise_ = max(v_ - min(d_h.values()) for v_ in d_h.values())
                if rise_ > 0.012:                         # a foot rose > 1.2 cm above its height at the window start: stepping again
                    restart_window(f"foot rose {rise_ * 100:.1f} cm")
            if job.get("s2s_collect_until") is not None and REG.ref is None and not job.get("s2s_ref_tried") and t > job["s2s_collect_until"]:
                job["s2s_ref_tried"] = True
                n_ref = REG.set_reference(job.get("s2s_clouds") or [], p[:2]) if job.get("s2s_clouds") else 0
                job["s2s_ref_est"] = p[:2]
                ev("s2s_reference", sim_t=t, scans=len(job.get("s2s_clouds") or []), line_points=n_ref, ok=REG.ref is not None)
                if REG.ref is None:
                    RES["stopped"] = f"lidar scan-to-scan reference rejected at the stance ({n_ref} line points)"; break
            t_cap0 = job["first_still"] if job.get("first_still") is not None else (
                job["placed_t"] if (a.component_grasp and job.get("placed_t") is not None) else t_ph)
            if job.get("s1_anchor") and job.get("stance_ref") is None and t - t_cap0 >= 30.0:
                sw_ = sway_stats()
                RES["sway_at_timeout"] = sw_
                RES["stopped"] = ((f"standing gate did not pass within 30 s of planted feet (sway RMS {sw_.get('rms_m')} m, range {sw_.get('range_m')} m, "
                                   f"period {sw_.get('period_s')} s)") if job.get("first_still") is not None else
                                  ("component test: the G1 was still stepping 30 s after the placement" if a.component_grasp else
                                   "the G1 did not stand still at the stance within 30 s")) + f" ({job.get('restarts', 0)} window restarts)"
                ev("stance_timeout", sim_t=t, restarts=job.get("restarts", 0), sway=sw_); break
            if job.get("stance_ref") is None and job.get("still_since") is not None and POSE_BUF and t - POSE_BUF[0][0] >= 5.0:
                # standing-drift gate (coordinator 08:1x): estimate slope over 5 s of standing must stay under 1 cm/s
                win = [(tt, x, y) for (tt, x, y) in POSE_BUF if tt >= t - 5.0]
                T_ = np.array([w_[0] for w_ in win]); X_ = np.array([w_[1] for w_ in win]); Y_ = np.array([w_[2] for w_ in win])
                vx_, vy_ = float(np.polyfit(T_ - T_[0], X_, 1)[0]), float(np.polyfit(T_ - T_[0], Y_, 1)[0])
                rate = math.hypot(vx_, vy_)
                RES["standing_drift"] = {"t": round(t, 2), "window_s": 5.0, "rate_m_s": round(rate, 4), "vx": round(vx_, 4), "vy": round(vy_, 4),
                                         "zupt_active": bool(getattr(body.odom, "zupt_active", False)),
                                         "gyro_bias": [round(float(v), 4) for v in getattr(body.odom, "gyro_bias", np.zeros(3))]}
                rr_ = s2s_fix(t, "gate", apply=False) if REG.ref is not None else {"ok": False, "reason": "no reference"}
                if rr_.get("ok"):
                    lid_now = [p[0] + rr_["dx"], p[1] + rr_["dy"]]
                    RES["standing_drift"]["lidar"] = {"odometry_bias_m": round(math.hypot(rr_["dx"], rr_["dy"]), 4),
                                                      "lidar_displacement_since_ref_m": round(math.dist(lid_now, job["s2s_ref_est"]), 4),
                                                      "rms_m": rr_["rms_m"], "pairs": rr_["pairs"]}
                lid_disp = (RES["standing_drift"].get("lidar") or {}).get("lidar_displacement_since_ref_m")
                sw_ = sway_stats(); RES["standing_drift"]["sway"] = sw_
                RES["standing_drift"]["gate"] = {"odometry_slope_ok": rate < 0.01, "lidar_displacement_ok": lid_disp is not None and lid_disp < 0.02,
                                                 "lidar_limit_m": 0.02, "sway_rms_ok": sw_.get("rms_m") is not None and sw_["rms_m"] < a.sway_rms_max,
                                                 "sway_rms_limit_m": a.sway_rms_max}
                ev("standing_drift_check", **{**(RES["standing_drift"]), "sim_t": (t)})
                RES.setdefault("standing_gates", []).append(dict(RES["standing_drift"]))
                if not rr_.get("ok"):
                    RES["stopped"] = "stationary lidar fix rejected at the stance: " + str(rr_.get("reason")); break
                if rate >= 0.01 or lid_disp is None or lid_disp >= 0.02 or sw_.get("rms_m") is None or sw_["rms_m"] >= a.sway_rms_max:
                    # standing gate (coordinator 11:3x, stanceDriftRule/standingGateLidar): odometry slope < 1 cm/s AND robot-sensed
                    # lidar displacement since the stance reference < 2 cm over the 5 s window; otherwise the window restarts
                    restart_window(f"standing gate: slope {rate:.4f} m/s, lidar displacement {lid_disp} m, sway RMS {sw_.get('rms_m')} m")
                    continue
                acc_ = stance_accept(t)
                if not acc_["ok"]:
                    job["reapproach"] = job.get("reapproach", 0) + 1
                    if acc_.get("edge_m") is None or job["reapproach"] > a.reapproach_max:
                        RES["stopped"] = ("stance not accepted: " + "; ".join(acc_["why"]) +
                                          (f" (after {a.reapproach_max} re-approaches)" if acc_.get("edge_m") is not None else ""))
                        ev("stance_rejected", **{**(acc_), "sim_t": (t)}); break
                    job["s1_target"] = acc_["target"]
                    ev("stance_reapproach", **{**(acc_), "sim_t": (t), "n": (job["reapproach"])})
                    for k_ in ("still_since", "still_h", "first_still", "s2s_collect_until"):
                        job[k_] = None
                    job["s1_anchor"] = False; job["s2s_ref_tried"] = False; job["s2s_clouds"] = []; job["stance_ref"] = None
                    POSE_BUF.clear(); LIFT_BUF.clear(); SWAY_BUF.clear(); REG.ref = None
                    phase, t_ph = "shift", t
                    continue
                s2s_fix(t, "stance", apply=True); POSE_BUF.clear()
                p = body.pose_lab(); job["stance_ref"] = p[:2]; set_rule_ref(t, "stance")
                ev("stance_ref", sim_t=t, est=p, lidar_fix=[rr_["dx"], rr_["dy"], rr_["dyaw_deg"]], sigma=sg)
            if job.get("stance_ref") is not None and t - job.get("t_perc_try", -1e9) >= 1.0:
                job["t_perc_try"] = t; job["perc_tries"] = job.get("perc_tries", 0) + 1
                tp0, W0 = perceive("stance_arms_low", t)
                if tp0 is not None:
                    W_ref = W0
                    if job.get("tag_W") is not None:     # Dhruv 12:36: tag 3 is the grasp reference; SAM 3 gives the cups and a cross-check
                        W_ref = job["tag_W"]
                        RES["grasp_reference"] = {"source": "tag3 (feet planted, arms low)", "sam3_minus_tag_xy_m": round(float(np.linalg.norm(W0[:2, 3] - W_ref[:2, 3])), 4)}
                    else:
                        RES["grasp_reference"] = {"source": "SAM 3 (tag 3 not seen at the stance)"}
                        fb_ = {"id": "F-TAG", "where": "grasp reference", "why": "tray tag 3 not seen at the stance; SAM 3 tray pose used"}
                        if fb_ not in RES["fallbacks"]:
                            RES["fallbacks"].append(fb_)
                    ev("grasp_reference", **{**(RES["grasp_reference"]), "sim_t": (t)})
                    body.e["tray_world_perc"] = W_ref; body.e["perc_cups"] = tp0.cups; job["perc0"] = tp0
                    phase, t_ph = "pre_pick", t
                elif job["perc_tries"] >= 3:
                    RES["stopped"] = "tray not perceived at the stance (3 tries): " + str(W0); break
        elif phase == "pre_pick":
            # rim grip: the validated walking posture keeps the hands low; standing at s1 (hands still short of the table edge)
            # the arms move in joint space to 3 cm above the pinch pre-grasp, then the pick walks in with the hands above the table
            # station-keeping: the raise pushes the pelvis back (g1pick5_r2 truth: 4.6 cm south in 1.6 s at zero command), so hold
            # the lidar-referenced stance with small heading-held steps; the 5 cm drift check still stops the run
            # station-keeping (attempt 7, coordinator 09:0x): engage only when the 1 s-mean drift estimate exceeds 3 cm, release
            # below 1 cm; while engaged never command under GR00T's Walk threshold (wbc.py: |cmd| < 0.05 m/s runs Balance, which
            # does not track velocity), so small errors stay in Balance. The 5 cm drift check is unchanged.
            # the instantaneous lidar-corrected estimate drives it (offline: engaging/controlling on the 1 s mean lags and overshoots
            # to 6 cm with the 0.055 m/s floor; on the instantaneous estimate 2.4-3.9 cm at the slow raise, 4.8-5.5 if the push stays)
            m_sk = stance_mean(t)
            err_sk = math.dist(p[:2], job["stance_ref"])
            err_1s = math.dist(m_sk, job["stance_ref"]) if m_sk is not None else None
            if not job.get("sk_on") and err_sk > SK_ON_M and not a.no_station_keep:
                job["sk_on"] = True; ev("station_keep_on", sim_t=t, err_m=round(err_sk, 4))
            elif job.get("sk_on") and err_sk < SK_OFF_M:
                job["sk_on"] = False; ev("station_keep_off", sim_t=t, err_m=round(err_sk, 4))
            if job.get("sk_on"):
                (vx_sk, vy_sk), _ = body_vel_to(p, job["stance_ref"], 1.0, kp=1.0)
                n_sk = math.hypot(vx_sk, vy_sk) or 1e-9
                sp_sk = min(SK_VMAX, max(SK_VMIN, 3.0 * err_sk))
                vx_sk, vy_sk = sp_sk * vx_sk / n_sk, sp_sk * vy_sk / n_sk
                wz_sk = float(np.clip(math.radians(1.5 * wrap(90.0 - p[3])), -0.2, 0.2))
                body.drive(vx_sk, vy_sk, wz_sk, "hold")
                if t - job.get("t_sk_log", -1e9) >= 0.5:
                    job["t_sk_log"] = t; ev("station_keep", sim_t=t, err_m=round(err_sk, 4), cmd=[round(vx_sk, 3), round(vy_sk, 3), round(wz_sk, 3)])
            else:
                body.drive(0.0, 0.0, 0.0, "hold")
            RES["station_keep_max_err_m"] = max(RES.get("station_keep_max_err_m", 0.0), round(err_sk, 4))
            ns_ = body.ns; ctrl_ = body.e["ctrl"]; Mm = ns_["M"]
            if "q_from" not in job:
                job["q_from"] = {s_: ctrl_.upper_goal[ctrl_.arm_slices[s_]].copy() for s_ in ("left", "right")}
                job["q_to"] = dict(job["q_from"])
                if ns_.get("RIM") is not None:
                    Tn = np.eye(4); Tn[:3, 3] = (a.raise_tray_x if a.raise_tray_x is not None else ns_["TRAY_X"], 0.0, ns_["TRAY_TORSO_Z"] - ns_["LIFT"])
                    errs_ = {}
                    for s_, sy in (("left", 1.0), ("right", -1.0)):
                        Tw = Tn @ ns_["RIM"]["grasp"][s_]; Tw = Tw.copy(); Tw[2, 3] += ns_["args"].rim_up + 0.01 + float(a.raise_up_extra)
                        best_ = None
                        for q0 in (job["q_from"][s_], np.array([-1.05, 1.16 * sy, -1.12 * sy, 0.3, 0.5 * sy, -1.24, -0.67 * sy]),
                                   np.array([-1.1, 1.0 * sy, -1.1 * sy, 0.5, 0.6 * sy, -1.3, -0.6 * sy])):
                            q_, i_ = ctrl_.ik[s_].solve(Tw, q0=np.asarray(q0, float), iters=400)
                            if i_["pos_err"] < 0.003:
                                d_ = float(np.linalg.norm(q_ - job["q_from"][s_]))
                                if best_ is None or d_ < best_[0]:
                                    best_ = (d_, q_, i_["pos_err"])
                        if best_ is None:
                            raise RuntimeError(f"rim pre-grasp raise: no IK for {s_}")
                        job["q_to"][s_] = best_[1]; errs_[s_] = round(1000 * best_[2], 1)
                    ev("raise_start", sim_t=t, ik_err_mm=errs_, q_to={k: np.round(v, 2).tolist() for k, v in job["q_to"].items()}, planner=a.arm_planner)
                    if ARMS is not None:              # cuRobo: same wrist goals, collision-free against the G1's own sensed world
                        T_wt_ = est_torso(); T_tt_ = np.linalg.inv(T_wt_) @ body.e["tray_world_perc"]
                        hw_ = head_points(step=2)
                        hp_t_ = None if hw_ is None else (np.linalg.inv(T_wt_) @ np.c_[hw_, np.ones(len(hw_))].T).T[:, :3]
                        if hp_t_ is not None:
                            hp_t_ = hp_t_[np.linalg.norm(hp_t_, axis=1) < 1.6]
                        world_, winfo_ = CU_world(T_tt_, depth_points_torso=hp_t_)
                        goal_ = {}
                        for s_ in ("left", "right"):
                            Tw_ = ctrl_.ik[s_].fk(job["q_to"][s_])
                            goal_[f"{s_}_wrist_yaw_link"] = {"pos": Tw_[:3, 3].tolist(), "quat_wxyz": __import__("crossbot.robots.g1.curobo_arms", fromlist=["R_quat_wxyz"]).R_quat_wxyz(Tw_[:3, :3])}
                        qs_ = {n_: float(v_) for s_ in ("left", "right") for n_, v_ in zip(Mm.ARM_JOINTS[s_], job["q_from"][s_])}
                        if world_ is None:
                            pl_ = {"status": "blocked", "why": "no sensed world: " + str(winfo_.get("why"))}
                        else:
                            try:
                                pl_ = ARMS.plan("pre_grasp", qs_, goal_, world_)
                            except Exception as ex_:
                                pl_ = {"status": "blocked", "why": f"planner error: {ex_}"}
                        rec_ = {"sim_t": round(t, 2), "phase": "pre_grasp", "status": pl_.get("status"), "why": pl_.get("why"), "world_info": winfo_,
                                "n_head_points": 0 if hp_t_ is None else int(len(hp_t_)), **{k_: pl_.get(k_) for k_ in ("duration_s", "clearance", "plan_s", "latency_s", "segments", "start_clearance", "voxels", "escape")}}
                        RES["arm_planner"]["plans"].append(rec_); ev("arm_plan", **{k_: v_ for k_, v_ in rec_.items() if k_ != "world_info"})
                        if pl_.get("status") != "ok":
                            RES["stopped"] = "arm plan blocked (pre-grasp raise): " + str(pl_.get("why")); phase, t_ph = "end_wait", t; continue
                        job["cu_traj"] = np.asarray(pl_["q"], float); job["cu_names"] = list(CU_JOINTS)
                job["t_raise"] = t
            raise_s_ = RAISE_S if job.get("cu_traj") is None else max(0.02, 0.02 * (len(job["cu_traj"]) - 1))
            a_ = min(1.0, (t - job["t_raise"]) / raise_s_)
            if t - job.get("t_rp_log", -1e9) >= 0.5:         # pelvis displacement against raise fraction (rate-driven vs quasi-static)
                job["t_rp_log"] = t
                RES.setdefault("raise_profile", []).append({"t": round(t, 2), "frac": round(a_, 3), "disp_est_m": round(math.dist(p[:2], job["stance_ref"]), 4),
                    "disp_1s_m": None if err_1s is None else round(err_1s, 4), "dy_body_m": round(-math.sin(math.radians(p[3])) * (p[0] - job["stance_ref"][0]) + math.cos(math.radians(p[3])) * (p[1] - job["stance_ref"][1]), 4),
                    "sk_on": bool(job.get("sk_on")), "zupt": bool(getattr(body.odom, "zupt_active", False)),
                    "rule": job.get("rule_last")})
                ev("raise_progress", **RES["raise_profile"][-1])
            if job.get("cu_traj") is not None:          # cuRobo trajectory rows at 50 Hz ('joint' upper-body targets)
                k_ = min(int((t - job["t_raise"]) / 0.02), len(job["cu_traj"]) - 1)
                ctrl_.set_upper({n_: float(v_) for n_, v_ in zip(job["cu_names"], job["cu_traj"][k_])})
            else:
                ctrl_.set_upper({n: float(v) for s_ in ("left", "right")
                                 for n, v in zip(Mm.ARM_JOINTS[s_], (1 - a_) * job["q_from"][s_] + a_ * job["q_to"][s_])})
            if t - job["t_raise"] >= raise_s_ + 1.0:
                body.e["ext_perc_wait"] = True          # tray_sim waits at its stop for the re-perception below
                body.begin_pick("tray"); phase, t_ph = "pick", t
                ev("pick_start", sim_t=t, est=p, sigma=sg)
        elif phase == "pick":
            if body.e.get("phase") == "stop" and body.e.get("ext_perc_wait"):
                job.setdefault("t_stop", t)
                if t - job["t_stop"] >= 1.0 and t - job.get("t_refresh_try", -1e9) >= 1.0:
                    job["t_refresh_try"] = t; job["refresh_tries"] = job.get("refresh_tries", 0) + 1
                    W_t2, _ = tag_measure("arms_raised", t)
                    if W_t2 is not None:                 # tag re-measured with the arms raised: re-plan the reach from it
                        RES["grasp_reference_raised"] = {"source": "tag3 (arms raised)", "shift_vs_stance_m": round(float(np.linalg.norm(W_t2[:2, 3] - body.e["tray_world_perc"][:2, 3])), 4)}
                        body.e["tray_world_perc"] = W_t2; job["perc_stance"] = None; body.e["ext_perc_wait"] = False
                        continue
                    prior_ = np.linalg.inv(est_torso()) @ body.e["tray_world_perc"]
                    tpr, Wr = perceive("stance_arms_raised", t, prior=prior_)
                    pc_ = (tpr.prior_consistency or {}) if tpr is not None else {}
                    if tpr is not None and pc_.get("ok"):
                        body.e["tray_world_perc"] = Wr; body.e["perc_cups"] = tpr.cups; job["perc_stance"] = tpr
                        body.e["ext_perc_wait"] = False
                    elif job["refresh_tries"] >= 3:
                        # keep the arms-low perception carried by odometry (own sensors); recorded, not a simulator fallback
                        ev("refresh_kept_odometry_transport", sim_t=t, reason=str(Wr) if tpr is None else pc_)
                        job["perc_stance"] = None; body.e["ext_perc_wait"] = False
            out = body.pick_step(t)
            if out is not None:
                job["pick"] = out
                ev("pick_result", sim_t=t, ok=out.get("ok"), reason=out.get("reason"), fallbacks=[f["id"] for f in out.get("fallbacks", [])],
                   grasp_check=(out.get("measured") or {}).get("grasp_check"))
                for f in out.get("fallbacks", []):
                    RES["fallbacks"].append(f)
                if not out.get("ok"):
                    RES["stopped"] = "pick failed: " + str(out.get("reason")); phase, t_ph = "end_wait", t
                else:
                    job["pick_pose"] = body.pose_lab(); phase, t_ph = "settle_hold", t
            elif t - t_ph > 90:
                ev("pick_timeout", sim_t=t, phase_tray_sim=body.e.get("phase")); RES["stopped"] = "pick timeout"; break
        elif phase == "settle_hold":
            body.drive(0.0, 0.0, 0.0, "carry")
            if t - t_ph >= 1.5 and t - job.get("t_lift_try", -1e9) >= 1.0:
                job["t_lift_try"] = t; job["lift_tries"] = job.get("lift_tries", 0) + 1
                e_ = body.e; lt_ = e_.get("lift_trim") or {}
                lift_cmd = float(body.ns["LIFT"]) + float(lt_.get("raise_mm", 0.0)) / 1000.0
                T_exp = e_["T_torso_tray_g"].copy(); T_exp[:3, 3] += T_exp[:3, :3] @ np.array([0.0, 0.0, lift_cmd])
                tpl, Wl = perceive("lifted", t, prior=T_exp)
                gc = ((job.get("pick") or {}).get("measured") or {}).get("grasp_check") or {}
                fk_rise = body.ns["wrist_fk_z"](e_) - e_["wrist_z_close"] if e_.get("wrist_z_close") is not None else float("nan")
                chk = {"tactile_ok": gc.get("ok") is True, "tactile_N": gc.get("contact_N"), "lift_cmd_m": round(lift_cmd, 4),
                       "fk_rise_m": round(fk_rise, 4)}
                if tpl is not None:
                    W0_ = body.e["tray_world_perc"]
                    rise = float(Wl[2, 3] - W0_[2, 3])
                    dxy = float(np.linalg.norm((np.linalg.inv(T_exp) @ tpl.T_torso_tray)[:2, 3]))
                    chk.update(camera_rise_m=round(rise, 4), xy_vs_hands_m=round(dxy, 4), tilt_deg=tpl.tilt_deg,
                               cups_before=sum(1 for c in (body.e.get("perc_cups") or []) if c.get("on_tray")),
                               cups_after=sum(1 for c in tpl.cups if c.get("on_tray")))
                    chk["co_motion_ok"] = bool(rise >= 0.6 * lift_cmd and rise <= lift_cmd + 0.02 and abs(rise - fk_rise) <= 0.015
                                               and dxy <= 0.03 and tpl.tilt_deg is not None and tpl.tilt_deg <= 12.0)
                else:
                    chk.update(co_motion_ok=False, camera="tray not perceived after the lift: " + str(Wl))
                chk["pickup_ok"] = bool(chk["tactile_ok"] and chk["co_motion_ok"])
                if chk["pickup_ok"] or job["lift_tries"] >= 3:
                    RES["pickup"] = chk; ev("pickup_check", **{**(chk), "sim_t": (t)})
                    if not chk["pickup_ok"]:
                        RES["stopped"] = "pickup not verified (tactile and head-camera co-motion required)"; phase, t_ph = "end_wait", t
                    elif a.deliver and not (a.component_grasp or a.walkin_pick):
                        # Dhruv 20:15: the carry goes to the stance computed from the PERCEIVED table (no authored destination pose):
                        # the delivery phases plan the carry route (heading-held withdraw first) under the carryingTray rules
                        from crossbot.robots.g1 import delivery_stance as DLS
                        _sem = json.loads((REPO / "envs" / "coffee_lab" / "maps" / "coffee_lab_semantic.json").read_text())
                        tid_, seat_ = a.deliver.split(":")
                        job["DL"] = {"mod": DLS, "tables": {t_["id"]: t_ for t_ in _sem["delivery_tables"]}, "seats": {s_["id"]: s_["pos"] for s_ in _sem["seats"]},
                                     "todo": [], "occ": [s_ for s_ in a.occupied_seats.split(",") if s_]}
                        RES["delivery"] = []; job["T_hold"] = T_exp; job["carry_real"] = True
                        job["dl"] = {"table": tid_, "seat": seat_, "t0": t, "replans": 0, "mode": "carrying the tray"}
                        phase, t_ph = "dl_compute", t
                        ev("carry_start", sim_t=t, est=body.pose_lab(), sigma=sg, to=f"{tid_} (perceived) for {seat_}")
                    else:
                        job["T_hold"] = T_exp; job["wd_to"] = [body.pose_lab()[0], CPLAN["withdraw"]["to"][1]]; phase, t_ph = "c_withdraw", t
                        if a.component_grasp or a.walkin_pick:   # component / walk-in test: straight back 0.17 m, heading held, then stop
                            pb_ = body.pose_lab(); job["wd_to"] = [pb_[0], pb_[1] - 0.17]; job["bo0"] = pb_
                        ev("carry_start", sim_t=t, est=body.pose_lab(), sigma=sg)
        elif phase in ("c_withdraw", "c_move", "c_turn", "c_final"):
            gate = carry_gate(t, phase)
            if gate is not None and not gate["ok"]:
                body.drive(0.0, 0.0, 0.0, "carry"); RES["stopped"] = "carry blocked: " + gate["why"]
                ev("carry_blocked", **{**(gate), "sim_t": (t), "phase": (phase)}); phase, t_ph = "end_wait", t
            elif phase == "c_turn":
                L = CPLAN["legs"][job["leg"]]
                err = wrap(L["yaw_deg"] - p[3])
                if abs(err) > 3.0 and t - t_ph < 30:
                    body.drive(0.0, 0.0, float(np.clip(math.radians(1.5 * err), -0.25, 0.25)), "carry")
                else:
                    body.drive(0.0, 0.0, 0.0, "carry"); phase, t_ph = next_leg(t)
            else:
                tgt = job["wd_to"] if phase == "c_withdraw" else CPLAN["legs"][job["leg"]]["to"]
                yaw_ref = 90.0 if phase == "c_withdraw" else CPLAN["legs"][job["leg"]]["yaw_deg"]
                vmax = 0.06 if phase in ("c_withdraw", "c_final") else 0.12            # <= 0.15 m/s carrying
                (vx, vy), dist = body_vel_to(p, tgt, vmax)
                body.drive(vx, vy, float(np.clip(math.radians(1.5 * wrap(yaw_ref - p[3])), -0.15, 0.15)), "carry")
                if dist < 0.04:
                    body.drive(0.0, 0.0, 0.0, "carry"); ev("leg_done", sim_t=t, phase=phase, leg=job.get("leg"), est=p, sigma=sg)
                    if phase == "c_withdraw" and (a.component_grasp or a.walkin_pick):
                        RES["component_backoff"] = {"moved_m": round(math.dist(p[:2], job["bo0"][:2]), 3), "sim_t": round(t, 2)}
                        ev("component_backoff_done", **{**(RES["component_backoff"]), "est": (p)}); phase, t_ph = "end_wait", t
                    elif phase == "c_final":
                        phase, t_ph = "c_place", t
                    else:
                        phase, t_ph = "c_pause", t
                elif t - t_ph > 90:
                    body.drive(0.0, 0.0, 0.0, "carry"); RES["stopped"] = f"carry leg timeout ({phase}, leg {job.get('leg')})"
                    ev("leg_timeout", sim_t=t, phase=phase, est=p, dist=round(dist, 3)); phase, t_ph = "end_wait", t
        elif phase == "c_pause":                # stand still 1 s, re-anchor on static structure, then the next leg
            body.drive(0.0, 0.0, 0.0, "carry")
            if t - t_ph >= 1.0:
                if not a.no_anchor:
                    try_anchor(t, f"carry_leg_{job.get('leg')}")
                phase, t_ph = next_leg(t)
        elif phase == "c_place":
            body.drive(0.0, 0.0, 0.0, "carry")
            if t - t_ph >= 1.5:
                T_w_t = est_torso(); T_tw = T_w_t @ job["T_hold"]; cxy = T_tw[:2, 3]
                if job.get("place_table") is not None:      # perceived table (lidar + head depth at the stance), measured top height
                    pt_ = job["place_table"]; inside_m = rect_inside_m(cxy, pt_["rect"]) - 0.1645; top_h_ = float(pt_["top"]["top_height_m"])
                    tsrc_ = {"table": pt_["rect"].get("source"), "top": pt_["top"]["source"]}
                else:                                         # baseline path: authored table_c plan
                    bx = CPLAN["target"]["box_world"]
                    inside_m = min(cxy[0] - bx[0], bx[1] - cxy[0], cxy[1] - bx[2], bx[3] - cxy[1]) - 0.1645; top_h_ = float(CPLAN["target"]["top_height_prior_m"])
                    tsrc_ = {"table": "station_carry_plan.json (authored, baseline)", "top": "authored"}
                drop = float(T_tw[2, 3] - top_h_) + 0.02
                RES["place_request"] = {"tray_centre_est": np.round(cxy, 3).tolist(), "tray_inside_table_m": round(float(inside_m), 3),
                                        "drop_max_m": round(drop, 3), "table_top_m": round(top_h_, 4), "sources": tsrc_}
                ev("place_request", **{**(RES["place_request"]), "sim_t": (t)})
                if inside_m < 0.03 or not (0.0 < drop < 0.15):
                    RES["stopped"] = "place refused: tray not over the table or implausible drop"; phase, t_ph = "end_wait", t
                else:
                    body.e["ext_rim_place"] = {"drop_max_m": drop, "q_walk": job["q_from"]}; phase, t_ph = "c_place_wait", t
        elif phase == "c_place_wait":           # tray_sim runs the tactile-servoed place; no base command (it holds still)
            gate = carry_gate(t, "c_final")
            rp_ = body.e.get("rp") or {}
            if body.e.get("phase") == "rp_refused":
                RES["place"] = {"ok": False, "why": rp_.get("why"), "touch": rp_.get("touch")}; RES["stopped"] = "place refused: " + str(rp_.get("why"))
                ev("place_refused", **{**(RES["place"]), "sim_t": (t)}); phase, t_ph = "end_wait", t
            elif rp_.get("done_t") is not None:
                RES["place"] = {"released": True, "touch": rp_.get("touch"), "ik_err_mm": rp_.get("ik_err_mm"), "load_trace_n": len(rp_.get("load", []))}
                phase, t_ph = "c_verify", t
            elif t - t_ph > 60:
                RES["stopped"] = "place timeout"; phase, t_ph = "end_wait", t
        elif phase == "c_verify":               # arms back in the walking posture: the head camera checks the placed tray
            body.drive(0.0, 0.0, 0.0, "hold")
            if t - t_ph >= 1.5 and t - job.get("t_ver_try", -1e9) >= 1.0:
                job["t_ver_try"] = t; job["ver_tries"] = job.get("ver_tries", 0) + 1
                T_w_t = est_torso(); W_exp = T_w_t @ job["T_hold"]; W_exp[2, 3] -= RES["place"]["touch"]["descent_mm"] / 1000.0
                prior_ = np.linalg.inv(T_w_t) @ W_exp
                tpv, Wv = perceive("placed", t, prior=prior_)
                if tpv is not None:
                    cxy = Wv[:2, 3]
                    if job.get("place_table") is not None:
                        inside_m = rect_inside_m(cxy, job["place_table"]["rect"]) - 0.1645; top_v_ = float(job["place_table"]["top"]["top_height_m"])
                    else:
                        bx = CPLAN["target"]["box_world"]; top_v_ = float(CPLAN["target"]["top_height_prior_m"])
                        inside_m = min(cxy[0] - bx[0], bx[1] - cxy[0], cxy[1] - bx[2], bx[3] - cxy[1]) - 0.1645
                    chk = {"tray_world_est": np.round(Wv[:3, 3], 3).tolist(), "height_above_top_prior_m": round(float(Wv[2, 3] - top_v_), 4),
                           "inside_table_m": round(float(inside_m), 3), "tilt_deg": tpv.tilt_deg,
                           "cups_on_tray": sum(1 for c in tpv.cups if c.get("on_tray"))}
                    chk["ok"] = bool(abs(chk["height_above_top_prior_m"]) <= 0.02 and inside_m >= 0.0 and tpv.tilt_deg is not None and tpv.tilt_deg <= 5.0)
                    RES["place"].update(verify=chk, ok=chk["ok"]); ev("place_verify", **{**(chk), "sim_t": (t)})
                    phase, t_ph = "c_backoff", t; job["bo0"] = body.pose_lab()
                elif job["ver_tries"] >= 3:
                    RES["place"].update(ok=False, verify="placed tray not perceived: " + str(Wv)); phase, t_ph = "c_backoff", t; job["bo0"] = body.pose_lab()
        elif phase == "c_backoff":              # not carrying: straight back 0.30 m, heading held, slow (table edge is the target)
            d_ = math.dist(p[:2], job["bo0"][:2])
            if d_ < 0.30 and t - t_ph < 30:
                yb_ = float(job["dl"]["target"][2]) if job.get("dl") and job["dl"].get("target") is not None else 180.0   # heading held (stance heading)
                body.drive(-0.08, 0.0, float(np.clip(math.radians(1.5 * wrap(yb_ - p[3])), -0.15, 0.15)), "hold")
            else:
                body.drive(0.0, 0.0, 0.0, "hold"); ev("backoff_done", sim_t=t, est=p, moved_m=round(d_, 3)); phase, t_ph = "end_wait", t
                RES["backoff"] = {"moved_m": round(d_, 3), "sim_t": round(t, 2)}
                if job.get("carry_real"):
                    RES["pipeline"] = {"pickup_ok": bool((RES.get("pickup") or {}).get("pickup_ok")), "place_ok": bool((RES.get("place") or {}).get("ok")),
                                       "backoff_m": round(d_, 3), "table": job["dl"]["table"], "arm_planner": a.arm_planner,
                                       "ok": bool((RES.get("pickup") or {}).get("pickup_ok")) and bool((RES.get("place") or {}).get("ok")) and d_ >= 0.28}
                    ev("pipeline_done", **{**(RES["pipeline"]), "sim_t": (t)})
        elif phase == "end_wait":
            try:
                body.drive(0.0, 0.0, 0.0, "carry" if body.e.get("phase") == "ext_hold" else "hold")
            except RuntimeError:
                pass
            if t - t_ph >= 3.0:
                truth_sample(t); break
        if t > a.max_sim:
            ev("max_sim", sim_t=t); RES["stopped"] = "max sim time"; break
    omni.timeline.get_timeline_interface().pause()
    RES["score"] = body.score_log
    RES["job"] = {k: v for k, v in job.items() if k not in ("pick", "q_from", "q_to")}; RES["pick"] = job.get("pick")
    try:
        RES["tray_sim_metrics"] = body.ns["metrics"](body.e)
    except Exception as ex:
        RES["tray_sim_metrics_err"] = str(ex)
    RES["grasp_plan"] = {"rim": body.ns.get("RIM") and {k: body.ns["RIM"][k] for k in ("pre", "pinch", "tips", "theta_deg", "x_off", "wrist_in_tray")},
                         "pre_lift_disp": body.e.get("pre_lift_disp"), "lift_trim": body.e.get("lift_trim")}
    rec.close()
    RES["video"] = build_videos(str(run / "rec"), a.cam_hz, tile=(960, 540), order=("wide", "dock_close", "dock_feet", "s0_close", "station", "hands", "hands_w", "g1_head"))
    ev("done")
except Exception:
    RES["error"] = traceback.format_exc()[-4000:]; print(RES["error"], flush=True)
finally:
    if body is not None and "score" not in RES:
        RES["score"] = getattr(body, "score_log", None)
    dump()
    app.close()
