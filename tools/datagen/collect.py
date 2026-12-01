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
MULTI = os.environ.get("CROSSBOT_MULTITABLE") == "1"     # imported by tools/datagen/multitable.py (several tables, one stage)
FIDUCIALS = os.environ.get("CROSSBOT_FIDUCIALS") == "1"   # ArUco stickers on the fixed fixtures (crossbot/perception/fiducials.py)
TAG_PREVIEW = os.environ.get("CROSSBOT_TAG_PREVIEW", "")   # dir: save camera frames + overview shots after reset, skip the expert
ap.add_argument("--task", required=not MULTI); ap.add_argument("--variant", required=not MULTI); ap.add_argument("--indices", default="0-4")
ap.add_argument("--out", default="runs/datagen/pilot"); ap.add_argument("--planner-host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=18733)
ap.add_argument("--fill", default="", help="asset cup fill variant override: empty|half|full (default: the task variant's fill)")
ap.add_argument("--diagnostic", default="", help="lift_hold: side-grasp the cup, lift 50 mm, hold 3 s, put it back (no task success claim)")
ap.add_argument("--lid-only", action="store_true", help="handover_to_tray with a staged lid: stop after the verified lid closure")
ap.add_argument("--then-tray", action="store_true", help="make_coffee: append arm B handover spot -> tray (serving workflow) in the same episode")
ap.add_argument("--open-cup", action="store_true", help="lid PARKED: remove the staged lid from every scene (composed make_coffee --then-tray runs the open-cup tray step)")
ap.add_argument("--headless", action="store_true"); ap.add_argument("--max-attempts", type=int, default=3); ap.add_argument("--no-record", action="store_true")
a, _ = ap.parse_known_args()
if not MULTI:            # multitable.py owns the SimulationApp, the stage and the tables
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": a.headless, "width": 1280, "height": 720})
else:
    app = None
import numpy as np, omni.usd, omni.timeline
from pxr import UsdGeom
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "envs"))
import scene, controller as C
from d435i_rig import D435iRig, K as RIG_K
from envs.tasks.coffee_station_task import CoffeeStationTask
from crossbot.datagen import config, randomize
from crossbot.datagen import lid as LIDM
from crossbot.datagen import fill as FILL
from crossbot.datagen import held_spheres as HS, world as W, success
from crossbot.datagen.planner_client import Planner
from crossbot.hal.episode import EpisodeWriter
from crossbot.hal.contract import gripper_norm_from_sim
import coffee_station as cs
from crossbot.robots.xarm import serve_policy as SP
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.experimental.prims import Articulation, XformPrim

PHYS_HZ = 120; REC_HZ = 15; SUB = PHYS_HZ // REC_HZ
SETTLE_MAX_S = 1.0; SETTLE_TOL_DEG = 0.15      # bounded convergence hold at the end of every planned trajectory
TRACK_FAIL_DEG = 3.0                            # still further than this from the final target after the hold: attempt fails


class TrackingError(RuntimeError):
    pass


class TravelCapError(RuntimeError):
    pass


# orig15 F-SWING (60021): an executed staging move took the left arm through ~1000 deg of joint travel (wrap-around IK branch)
# and every later attempt failed from there. Every executed segment (pick approach, staging, re-approach, place, look, home) is
# checked BEFORE any motion: the sum over joints 1-6 of the largest excursion from the current joints must stay under
# FIX travel_cap_deg (default 450 deg); otherwise TravelCapError, and nothing moves. Joint 7 (flange roll) is left out: it turns
# the gripper about its own axis and sweeps almost nothing, and the valid reach into the machine slot needs ~170 deg of it.
# Recorded segments (4 runs, 115 segments): every completed one <= 318 deg on joints 1-6; the bad staging moves 818 deg (60004)
# and ~760 deg (60021).
TRAVEL_CAP_DEG = 450.0


def joint_travel_deg(q_now, q_traj):
    """Sum over arm joints 1-6 of the largest |q - q_now| along the trajectory (deg); joint 7 (flange roll) excluded."""
    Q = np.asarray(q_traj, float)
    if Q.ndim != 2 or len(Q) == 0:
        return 0.0
    Q = np.vstack([np.asarray(q_now, float)[:6][None], Q[:, :6]])
    return float(np.degrees(np.abs(Q - Q[0]).max(0)).sum())


def _swing_policy():
    return str(_fx("swing_policy", "slow"))


def _refuse_cap():
    """Joint-travel limit (J1-6) at which a plan is REFUSED: the cap under swing_policy 'refuse', none under 'slow' (Dhruv 19:28:
    'let there be large swings but keep movements slower'); least travel is still preferred wherever candidates are ranked."""
    return float(_fx("travel_cap_deg", TRAVEL_CAP_DEG)) if _swing_policy() == "refuse" else float("inf")


def _refuse_cap7():
    return float(_fx("j7_travel_cap_deg", J7_TRAVEL_CAP_DEG)) if _swing_policy() == "refuse" else float("inf")


SWING_SPEED_DEG_S = 30.0       # slow-swing policy: peak joint speed limit for a segment over the travel threshold
SWING_SETTLE_S = 4.0           # ... and a longer settle window before the next phase (60004: return_home 9 deg short after 1 s)
CLEAR_SWING_PHASES = ("clear", "return_home", "return_ready")   # fixBuild3aa (60002 0008): free-space clear/return moves also
# returnHomeFix (Dhruv 2026-11-30 13:03: after placing the cup on the tray the right arm must go back to its initial pose; coordinator
# 13:3x: only there by default): after a successful cup release (and back-off) on the serving tray, the arm that placed returns to its
# joint pose recorded at station start. Within RETURN_HOME_TOL_DEG it is already home; the return counts as reached within
# RETURN_HOME_OK_DEG (max joint error after a settle). No other primitive, and no failed skill, moves an arm home.
RETURN_HOME_TOL_DEG = 1.0
RETURN_HOME_OK_DEG = 2.0
CLEAR_SWING_JOINT_DEG = 60.0   # ... take the slow swing when ONE joint travels more than this (J2 128 deg at 61 deg/s wedged the arm)
CLEAR_SWING_SPEED_DEG_S = 20.0 # ... at this peak joint speed (30 deg/s clear moves still lagged 12.8 deg on 60036)
CLEAR_SWING_LARGE_SPEED_DEG_S = 10.0   # fixBuild3ai: large clear/return moves (60021b 0008: 169 deg, peak err 22.7; 60029c 0008: 331 deg total,
CLEAR_SWING_LARGE_TRAVEL_DEG = 300.0   # ... 111 deg single joint at 20 deg/s, peak tracking err 36.8 deg) at this peak joint speed when the total
CLEAR_SWING_LARGE_JOINT_DEG = 100.0    # ... travel exceeds this or any single joint exceeds this (coordinator 06:3x; no gain change)
# fixBuild3j (3h 60006: held cup tilted 11.7 deg > the 11 deg tilt guard 2 s into the carry): while a cup is carried (tilt guard
# active) every move is time-scaled so the peak joint speed stays at or below HELD_SPEED_DEG_S. Basis, from the tilt guard: at the
# 30 deg/s swing limit the worst unblocked peak tracking error seen was 6.0 deg (3e 60004); half the speed keeps that lag ~3 deg, so
# the planned upright bound plus the lag stays inside the 11 deg guard. Labelled event 'held_carry_slow', not a fallback.
HELD_SPEED_DEG_S = 15.0
INSERT_SPEED_DEG_S = 4.0      # fixBuild3x: peak joint speed of a grasp insert (3w 60001: joint 1 erred 0.98 deg while joints 4/6 ran at 13.5/11.1 deg/s)
# fixBuild3aa (84046e0 60000; coordinator insertDriftDecision (a), revised after review): during a FRESH grasp insert the measured
# joints trail the command (joint 1 lag grew 0.23 -> 1.02 deg at about 1 deg/s; joint 2 sat 0.5-0.8 deg low under gravity) and the TCP
# left the 10 mm line guard even at 4 deg/s. Servo-like outer loop on the MEASURED joints, joints 1-2 only, inside a correction
# envelope the planner certified before the insert (every +-m offset of the planned insert on those joints checked collision-free
# with the gripper and inside the planner's joint limits, m = 1.5 deg, else 0.75 deg, else refused), and each corrected segment is
# checked again before it is commanded. Never applied to replayed (teach-and-repeat) paths. FIX insert_error_correction=0 = old insert.
INSERT_CORR_GAIN = 2.0                 # 1/s: correction rate per degree of measured error
INSERT_CORR_RATE_DEG_S = 2.0           # largest change of the correction
INSERT_CORR_STEPS_DEG = (1.5, 0.75)    # envelope half-widths tried, largest first
INSERT_CORR_JOINTS = (0, 1)            # joints 1 and 2 (indices); the other joints are never corrected
INSERT_CORR_TRANSITION_MAX_DEG = 2.0   # largest measured-to-command gap a corrected segment may start from (else the insert stops)
BACKOUT_REFUSED = "BACKOUT-REFUSED"   # distinct outcome: the checked back-out was refused, the arm stays at its stop state
_PL_LIMITS = {}


def _planner_limits_rad(side):
    """Joint limits the planner enforces (ping: joint_limits_deg, the windowed planning URDF), cached. None if not reported."""
    if side not in _PL_LIMITS:
        try:
            jl = (pl.call("ping") or {}).get("joint_limits_deg") or {}
            _PL_LIMITS[side] = None if len(jl) < 7 else (np.radians([jl["joint%d" % (j + 1)][0] for j in range(7)]),
                                                         np.radians([jl["joint%d" % (j + 1)][1] for j in range(7)]))
        except Exception:
            _PL_LIMITS[side] = None
    return _PL_LIMITS[side]


CORR_EXEMPT = ("grasp_target", "cup_gap")   # fixBuild3ac (60007: every fresh insert refused): the target cup is exempt in the 3aa checks,
                                             # as in the insert planner and the re-centre; machine, table, other arm and gripper stay checked


def _corr_obs(world):
    """fixBuild3ac: obstacle set for the 3aa checks (screen, per-segment, checked back-out) = the planning world minus the target cup."""
    return [b for b in (world or {}).get("obstacles") or [] if b.get("name") not in CORR_EXEMPT]


def _corr_envelope(side, Q, world):
    """fixBuild3aa: SCREEN the correction range before a fresh insert (a sample, not a continuous certificate: the certificate
    is the per-segment check of the path actually commanded, measured state first, in _follow_line). The planned insert Q (planner joints) must itself pass
    check_path in the planning world (obstacles + other arm, gripper checked); then every offset of Q by s1*m on joint 1 and s2*m on
    joint 2 (s in -1, 0, 1; corners and edge midpoints) must pass check_path and stay inside the planner's joint limits. Returns
    {m_deg (0 = refused), joints, checks, why, tried}."""
    lim = _planner_limits_rad(side); Q = np.asarray(Q, float); n_chk = 0
    if lim is None:
        return {"m_deg": 0.0, "why": "planner joint limits not reported", "checks": 0}
    nom = pl.check_path(side=side, q_path=Q[:, :7].tolist(), obstacles=_corr_obs(world), other_spheres=world["osph"], check_gripper=True); n_chk += 1
    if not nom.get("success"):
        return {"m_deg": 0.0, "why": "planned insert not certified in the planning world (target cup exempt): %s" % nom.get("status"), "checks": n_chk}
    tried = []
    for m_deg in INSERT_CORR_STEPS_DEG:
        m = math.radians(m_deg); bad = None
        for s1 in (-1, 0, 1):
            for s2 in (-1, 0, 1):
                if bad is not None or (s1 == 0 and s2 == 0):
                    continue
                d = np.zeros(7); d[INSERT_CORR_JOINTS[0]] = s1 * m; d[INSERT_CORR_JOINTS[1]] = s2 * m
                Qd = Q[:, :7] + d
                if (Qd < lim[0]).any() or (Qd > lim[1]).any():
                    bad = "joint limit at offset (%+.2f, %+.2f) deg" % (s1 * m_deg, s2 * m_deg); continue
                r_ = pl.check_path(side=side, q_path=Qd.tolist(), obstacles=_corr_obs(world), other_spheres=world["osph"], check_gripper=True); n_chk += 1
                if not r_.get("success"):
                    bad = "offset (%+.2f, %+.2f) deg: %s" % (s1 * m_deg, s2 * m_deg, str(r_.get("status"))[:80])
        if bad is None:
            return {"m_deg": m_deg, "joints": [j + 1 for j in INSERT_CORR_JOINTS], "checks": n_chk, "tried": tried}
        tried.append({"m_deg": m_deg, "why": bad})
    return {"m_deg": 0.0, "why": "no certified correction envelope", "checks": n_chk, "tried": tried}


def _back_out_checked(ep, side, q_cmd_done, dt, world):
    """fixBuild3aa: back out after a corrected insert along the joints actually COMMANDED (corrected), reversed, starting from the
    MEASURED stop state. The whole path (measured state first) is checked in the planning world before anything moves; if it does
    not pass, the arm stays where it stopped (no unchecked fallback) and the caller reports it."""
    qm = [float(v) for v in ep.q(side)[:7]]; path = [qm] + [list(map(float, x[:7])) for x in list(q_cmd_done)[::-1]]
    gap = float(np.degrees(np.abs(np.asarray(path[1]) - np.asarray(qm))).max()) if len(path) > 1 else 0.0
    if len(path) < 2:
        return {"ok": True, "moved": False, "why": "nothing executed"}
    r_ = pl.check_path(side=side, q_path=path, obstacles=_corr_obs(world), other_spheres=world["osph"], check_gripper=True)
    if not r_.get("success"):
        ep._backout_refused = {"side": side, "q": qm, "why": str(r_.get("status"))[:100]}   # _back_out refuses unchecked motion until cleared
        return {"ok": False, "moved": False, "outcome": BACKOUT_REFUSED, "start_gap_deg": round(gap, 2), "why": "%s: back-out not certified: %s" % (BACKOUT_REFUSED, str(r_.get("status"))[:100])}
    ep.phase = "back_out"; ep.follow(side, {"q": path, "dt": dt}, C.GRIPPER_OPEN)
    return {"ok": True, "moved": True, "start_gap_deg": round(gap, 2), "points": len(path), "source": "commanded insert reversed, from the measured stop state"}


def _insert_back(ep, side, ins, mon_, world):
    """Back out of an insert: the corrected path through _back_out_checked when a correction was applied, else as before."""
    if mon_ is not None and (mon_.get("error_correction") or {}).get("applied"):
        return _back_out_checked(ep, side, mon_.get("cmd_q") or [], ins["traj"]["dt"], world)
    if mon_ is not None and mon_.get("force_checked_back_out"):      # fixBuild3ab: after RECENTRE-REFUSED, checked from the measured state
        return _back_out_checked(ep, side, mon_.get("cmd_q") or mon_.get("done_q") or ins["traj"]["q"], ins["traj"]["dt"], world)
    _back_out(ep, side, ins["traj"]["q"], ins["traj"]["dt"]); return None


def _insert_speed_cap(traj):
    """fixBuild3x: uniform time scale so the planned insert's peak joint speed stays at or below FIX insert_speed_deg_s
    (default INSERT_SPEED_DEG_S). Returns the labelled event (scale 1.0 = unchanged)."""
    dt = float(traj["dt"]); Q = np.asarray(traj["q"], float)[:, :7]
    v = float(np.degrees(np.abs(np.diff(Q, axis=0))).max() / max(dt, 1e-6)) if len(Q) > 1 else 0.0
    lim = float(_fx("insert_speed_deg_s", INSERT_SPEED_DEG_S)); sc = max(1.0, v / lim)
    return {"event": "insert_slow", "peak_joint_speed_deg_s": round(v, 1), "time_scale": round(sc, 3), "peak_joint_speed_after_deg_s": round(v / sc, 1),
            "speed_limit_deg_s": lim, "duration_s": round(dt * sc * len(Q), 1)}


def check_travel(ep, side, traj, where=None):
    """Travel check before any motion; returns the trajectory to execute. A segment over FIX travel_cap_deg on joints 1-6
    (or joint 7 over j7_travel_cap_deg) is, under swing_policy 'slow' (default), uniformly time-scaled so the peak joint speed
    stays at or below SWING_SPEED_DEG_S, recorded as a labelled slow-swing event (travel, scale, peak speeds; the follower adds
    the peak tracking error and settles for SWING_SETTLE_S). Under 'refuse' it raises TravelCapError as before."""
    cap = float(_fx("travel_cap_deg", TRAVEL_CAP_DEG)); cap7 = float(_fx("j7_travel_cap_deg", J7_TRAVEL_CAP_DEG))
    tv = joint_travel_deg(ep.q(side), traj["q"]); ep._last_swing = None
    Q7 = np.asarray(traj["q"], float); j7 = 0.0
    if Q7.ndim == 2 and Q7.shape[1] >= 7:
        j7 = float(np.degrees(np.abs(Q7[:, 6] - float(np.asarray(ep.q(side), float)[6])).max()))
    ph = where or getattr(ep, "phase", None); mj = 0.0
    if Q7.ndim == 2 and Q7.shape[1] >= 7:
        mj = float(np.degrees(np.abs(Q7[:, :7] - np.asarray(ep.q(side), float)[:7][None]).max()))
    clear_trig = bool(ph in CLEAR_SWING_PHASES and mj > float(_fx("clear_swing_joint_deg", CLEAR_SWING_JOINT_DEG)) and _fx("clear_swing", 1))
    if tv <= cap and j7 <= cap7 and not clear_trig:
        return traj
    if _swing_policy() == "refuse" and not (tv <= cap and j7 <= cap7):
        rec = {"phase": ph, "side": side, "travel_deg": round(tv, 0), "j7_deg": round(j7, 0), "cap_deg": cap}
        ep.travel_refused = list(getattr(ep, "travel_refused", None) or []) + [rec]
        raise TravelCapError("%s arm: planned %s segment would move %.0f deg of joint travel, joint 7 %.0f deg (limits %.0f / %.0f deg); refused before any motion"
                             % (side, ph, tv, j7, cap, cap7))
    dt = float(traj["dt"]); Qa = np.vstack([np.asarray(ep.q(side), float)[:7][None], Q7[:, :7]])
    v = float(np.degrees(np.abs(np.diff(Qa, axis=0))).max() / max(dt, 1e-6)) if len(Qa) > 1 else 0.0
    lim_ = float(_fx("swing_speed_deg_s", SWING_SPEED_DEG_S))
    if clear_trig:
        lim_ = min(lim_, float(_fx("clear_swing_speed_deg_s", CLEAR_SWING_SPEED_DEG_S)))
    large_ = None
    if ph in CLEAR_SWING_PHASES and _fx("clear_swing", 1) and (tv > float(_fx("clear_swing_large_travel_deg", CLEAR_SWING_LARGE_TRAVEL_DEG))
                                                            or mj > float(_fx("clear_swing_large_joint_deg", CLEAR_SWING_LARGE_JOINT_DEG))):
        lim_l_ = float(_fx("clear_swing_large_speed_deg_s", CLEAR_SWING_LARGE_SPEED_DEG_S))
        large_ = {"applied": lim_l_ < lim_, "speed_limit_deg_s": lim_l_, "total_travel_deg": round(tv, 0), "max_single_joint_deg": round(mj, 0),
                  "thresholds_deg": [float(_fx("clear_swing_large_travel_deg", CLEAR_SWING_LARGE_TRAVEL_DEG)), float(_fx("clear_swing_large_joint_deg", CLEAR_SWING_LARGE_JOINT_DEG))]}
        lim_ = min(lim_, lim_l_)
    sc = max(1.0, v / lim_)
    ep._last_swing = {"event": "slow_swing", "phase": ph, "side": side, "travel_deg": round(tv, 0), "j7_deg": round(j7, 0), "threshold_deg": cap,
                      "trigger": "clear/return single-joint travel %.0f deg > %.0f" % (mj, float(_fx("clear_swing_joint_deg", CLEAR_SWING_JOINT_DEG))) if clear_trig and tv <= cap and j7 <= cap7 else "travel cap",
                      "max_single_joint_deg": round(mj, 0),
                      "peak_joint_speed_deg_s": round(v, 1), "time_scale": round(sc, 2), "peak_joint_speed_after_deg_s": round(v / sc, 1),
                      "speed_limit_deg_s": lim_, "duration_s": round(dt * sc * len(Q7), 1), "large_clear_cap": large_}
    return dict(traj, dt=dt * sc)


PLACE_UPRIGHT_TOL_M = 0.012    # fixBuild3e: seen cup height (rim - base) within this of the model height = upright
PLACE_BASE_TOL_M = 0.010       # ... and its base within this of the target support height
J7_TRAVEL_CAP_DEG = 360.0      # fixBuild3 (coordinator): joint 7 (flange roll) gets its own bound so a wrist wrap cannot slip through
_EVAL_BP = [None]              # evaluation-only truth reader, set by the station runner; used only for evaluation_only receipts
_SLOT_GEOM = [None]            # slot-pick limits for the current _side_pick (from _slot_limits), read by _grasp_tol/_straight_insert
SLOT_MARGIN_M = 0.0025         # clearance margin below the measured gap (Dhruv 18:24: 2-3 mm)
SLOT_EXEC_CAP_M = 0.015        # execution drift stop never above 15 mm
HAND_RADIUS_M = 0.16           # robot spheres within this of the TCP count as the hand (fingers, knuckles, gripper body)


def _box_sdf(p, b):
    """Signed distance (m) from point p to a world box {pos, quat (wxyz), dims}; negative inside."""
    R = _qmat(b.get("quat", [1, 0, 0, 0])); d = R.T @ (np.asarray(p, float) - np.asarray(b["pos"], float)); h = np.asarray(b["dims"], float) / 2.0
    q = np.abs(d) - h
    return float(np.linalg.norm(np.maximum(q, 0.0)) + min(float(q.max()), 0.0))


def _slot_limits(side, q_path, obs, cup_box, n_pts=8):
    """fixBuild3 (Dhruv 18:24): straightness limits for a pick from the machine slot derived from the measured slot geometry.
    Along the insert path (n_pts samples) the hand (cuRobo collision spheres within HAND_RADIUS_M of the TCP, with their
    radii) is checked against every world/machine box (gap to the wall) and against the cup box (finger-to-cup gap). The
    planned off-line limit and the execution drift stop are the smaller gap minus SLOT_MARGIN_M, the stop capped at
    SLOT_EXEC_CAP_M. Relaxation only: where the geometry gives less than today's limits (5 mm planned, 10 mm stop) those stay.
    Box model of the cup (inscribing its cylinder at the sides, conservative at the corners)."""
    Q = np.asarray(q_path, float)
    if Q.ndim != 2 or len(Q) < 2:
        return None
    idx = sorted(set(np.linspace(0, len(Q) - 1, min(n_pts, len(Q))).round().astype(int).tolist()))
    wall = (float("inf"), None, None); cup = (float("inf"), None)
    for i in idx:
        tcp = np.asarray(pl.fk(side=side, q=Q[i][:7].tolist())["pos"], float)
        S_ = [s_ for s_ in pl.spheres(side=side, q=Q[i][:7].tolist()) if np.linalg.norm(np.asarray(s_[:3], float) - tcp) < HAND_RADIUS_M]
        for b in obs:
            for s_ in S_:
                d_ = _box_sdf(s_[:3], b) - float(s_[3])
                if d_ < wall[0]:
                    wall = (d_, b.get("name"), int(i))
        if cup_box is not None:
            for s_ in S_:
                d_ = _box_sdf(s_[:3], cup_box) - float(s_[3])
                if d_ < cup[0]:
                    cup = (d_, int(i))
    # fixBuild3b (coordinator, 60001): the fingers surround the target cup by design (hand-to-cup -3.0 mm there), so the lateral
    # clearance that bounds the drift is hand-to-machine/world only; the cup gap is reported, and cup contact is judged by the
    # joint-effort change and the camera before/after.
    gap = wall[0]
    der = gap - SLOT_MARGIN_M
    exec_m = min(SLOT_EXEC_CAP_M, der) if der > float(_fx("insert_track_tol_m", 0.010)) else float(_fx("insert_track_tol_m", 0.010))
    plan_m = min(exec_m, der) if der > float(_fx("insert_path_tol_m", 0.005)) else float(_fx("insert_path_tol_m", 0.005))
    return {"wall_gap_mm": round(wall[0] * 1e3, 1), "wall_obstacle": wall[1], "wall_at_sample": wall[2], "cup_gap_mm": round(cup[0] * 1e3, 1),
            "cup_at_sample": cup[1], "margin_mm": SLOT_MARGIN_M * 1e3, "derived_mm": round(der * 1e3, 1),
            "planned_limit_mm": round(plan_m * 1e3, 1), "exec_stop_mm": round(exec_m * 1e3, 1), "planned_m": plan_m, "exec_m": exec_m,
            "relaxed": bool(exec_m > float(_fx("insert_track_tol_m", 0.010)) + 1e-9),
            "how": "min over %d path samples of (hand sphere surface to box) for machine/world boxes only (target cup excluded, its gap reported), minus %.1f mm; stop capped at %.0f mm; never below 5/10 mm" % (
                len(idx), SLOT_MARGIN_M * 1e3, SLOT_EXEC_CAP_M * 1e3)}


def _ranked_goal_plan(side, q_start, goals, obs, osph, attach=None, upright=None, other_held=None, check_gripper=False):
    """fixBuild3 (coordinator): carry/staging goals the way the approach does it: cuRobo goal-set IK over the goal poses,
    seeded from and ranked by joint travel from q_start (joints 1-6, joint 7 bounded separately), then plan_cspace to the
    least-travel configuration under the travel caps. Returns the plan dict (success, traj, ik_rank) or None if no ranked
    configuration plans."""
    cap = _refuse_cap(); cap7 = _refuse_cap7()
    rk = pl.call("ik_rank", side=side, q_now=list(q_start)[:7], poses=list(goals), obstacles=obs, other_spheres=osph, attach=attach, other_held=other_held)
    tried = []
    for d in rk.get("per_pose") or []:
        if float(d["travel_deg"]) > cap or float(d.get("j7_deg", 0.0)) > cap7:
            tried.append({"goal": d["index"], "travel_deg": d["travel_deg"], "j7_deg": d.get("j7_deg"), "why": "over cap"}); continue
        r = pl.plan_cspace(side=side, q_start=list(q_start), q_goal=list(d["q"]), obstacles=obs, other_spheres=osph, attach=attach, other_held=other_held,
                           check_gripper=check_gripper, upright=upright)
        if not r.get("success"):
            tried.append({"goal": d["index"], "travel_deg": d["travel_deg"], "why": str(r.get("status"))[:60]}); continue
        tv = joint_travel_deg(q_start, r["traj"]["q"])
        if tv > cap:
            tried.append({"goal": d["index"], "travel_deg": round(tv, 0), "why": "path over cap"}); continue
        r["ik_rank"] = {"goal_index": d["index"], "ik_travel_deg": d["travel_deg"], "path_travel_deg": round(tv, 0), "tried": tried}
        r["goal_index"] = d["index"]
        return r
    return {"success": False, "status": "no ranked goal configuration plannable", "ik_rank": {"tried": tried, "n_solutions": rk.get("n_solutions"), "status": rk.get("status") or rk.get("error")}}


HOME = np.array([0.0, -0.6, 0.0, 1.0, 0.0, 1.6, 0.0])
QX = None

# Per-table context. Single station: built here. MULTI: tools/datagen/multitable.py builds one context per table (geo with
# that table's machine pose, CoffeeStationTask under /World/envs/env_<i>, its rigs) and installs it into these module
# globals before it resumes that table's expert (cooperative scheduling: exactly one expert runs at a time).
ENV_OFFSET = np.zeros(3)          # world translation of the current table's station frame (single station: 0)
_MT_YIELD = None                  # MULTI: hands control back to the scheduler, which steps physics once for all tables


def _make_ctl(path):
    return C.ArmController(Articulation(path), XformPrim(f"{path}/gripper/xarm_gripper_base_link"))


cfg = config.load()
stage = omni.usd.get_context().get_stage()
if not MULTI:
    if os.environ.get("CROSSBOT_MACHINE_POSE"):
        # cup-reliability validation: a single station at a multitable layout pose; same geometry path as
        # tools/datagen/multitable.py (right-side layouts mirror the tray and the lid staging, arm roles swap)
        from crossbot.datagen import multitable as _MT
        _mp = [float(v) for v in os.environ["CROSSBOT_MACHINE_POSE"].split(",")]
        geo = _MT.table_geometry(*_mp); geo["stand"] = cs.stand_pose(scene.SETUP); S = randomize.SceneSampler(cfg, geo)
    else:
        S = randomize.SceneSampler(cfg); geo = S.geo; geo["stand"] = cs.stand_pose(scene.SETUP)
    T = CoffeeStationTask(stage); arms = T.build(geo)
    # cup-reliability: the same D00154 fix as tools/datagen/multitable.py (single station had it missing: the referenced
    # machine adds a second /World/physicsScene -> "Physics scenes stepping is not the same" and a nested articulation root)
    from pxr import Usd as _Usd, UsdPhysics as _UsdPhysics
    _stray = [p for p in _Usd.PrimRange(stage.GetPrimAtPath(T.machine_path)) if p.IsA(_UsdPhysics.Scene)]
    _nested = [p for p in _Usd.PrimRange(stage.GetPrimAtPath(T.machine_path)) if p.HasAPI(_UsdPhysics.ArticulationRootAPI)
               and p.GetPath() != stage.GetPrimAtPath(T.machine_path + "/asset").GetPath()]
    for _p in _stray:
        _p.SetActive(False)
    for _p in _nested:
        _p.RemoveAPI(_UsdPhysics.ArticulationRootAPI)
    SINGLE_ASSET_FIXES = {"deactivated_stray_physics_scenes": [str(p.GetPath()) for p in _stray], "removed_nested_articulation_roots": [str(p.GetPath()) for p in _nested],
                          "active_physics_scenes": [str(p.GetPath()) for p in stage.Traverse() if p.IsA(_UsdPhysics.Scene) and p.IsActive()]}
    print("ASSET_FIXES", json.dumps(SINGLE_ASSET_FIXES), flush=True)
    rigs = {n: D435iRig(stage, f"{pp}/d435i_{n}", pos, q, fps=REC_HZ, seed=100 + i) for i, (n, (pp, pos, q)) in enumerate(scene.camera_poses().items())}
    rig_nominal = {n: (pos, q) for n, (pp, pos, q) in scene.camera_poses().items()}
else:
    S = geo = T = arms = rigs = rig_nominal = None
tl = omni.timeline.get_timeline_interface()
class _LazyPlanner:
    """CROSSBOT_LAZY_PLANNER=1 (planner host unreachable; learned-only stages): connect on the first real planner call;
    attach_slots() answers the configured slot count (CROSSBOT_PLANNER_SLOTS, default 32 = curobo_service config since round 6)."""
    def __init__(self, *ar): self._ar = ar; self._p = None
    def call(self, *ar, **kw): return self.__getattr__('call')(*ar, **kw)   # bound early by wrappers; connect on use
    def attach_slots(self): return int(os.environ.get('CROSSBOT_PLANNER_SLOTS', '32'))
    def __getattr__(self, n):
        if self._p is None: self._p = Planner(*self._ar)
        return getattr(self._p, n)
pl = _LazyPlanner(a.port, a.planner_host) if os.environ.get('CROSSBOT_LAZY_PLANNER') else Planner(a.port, a.planner_host)
from crossbot.datagen.objects import asset_config as _asset_config
ACFG = _asset_config("D00864")
HELD_SLOTS = int(pl.attach_slots())                      # live planner capacity (configs: 32 since round 6)
HELD_LAYOUT = HS.layout_for_slots(HELD_SLOTS)            # 30-sphere profile model with 32 slots; fails closed below 16
lo, hi = (int(x) for x in a.indices.split("-"))
VARIANTS = [v.strip() for v in (a.variant or "").split(",") if v.strip()]     # comma list: several variants in one Isaac session
jobs = [j for j in config.jobs(cfg) if j.task == a.task and j.variant in VARIANTS and lo <= j.index <= hi]
OUT = (ROOT / a.out).resolve(); OUT.mkdir(parents=True, exist_ok=True)


def T_of(path, optical):
    from pxr import Gf
    M = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))
    t = np.array(M.ExtractTranslation()); q = M.ExtractRotationQuat()
    if optical:
        q = q * Gf.Quatd(0, Gf.Vec3d(1, 0, 0))
    q = q.GetNormalized(); R = np.array(Gf.Matrix3d(q).GetTranspose())
    M4 = np.eye(4); M4[:3, :3] = R; M4[:3, 3] = t - ENV_OFFSET; return M4      # station frame (tables are only translated)


class Episode:
    """Physics stepping + 15 Hz recording + bookkeeping for one attempt."""
    def __init__(self, job, sc, writer):
        self.job, self.sc, self.w = job, sc, writer
        self.ctl = {s: _make_ctl(p) for s, p in arms.items()}
        self.tgt = {s: (HOME.copy(), C.GRIPPER_OPEN) for s in self.ctl}
        self.k = 0; self.t0 = time.time(); self.track = []; self.grip_closed = []; self.events = []; self.phase = "start"
        self.obj_path = f"{T.task_path}/{sc['objects'][0]['id']}" if sc["objects"] else None
        lid = next((o for o in sc["objects"] if o.get("role") == "lid"), None)
        self.lid = lid; self.lid_path = f"{T.task_path}/{lid['id']}" if lid else None
        self.lid_state = "staged" if lid else None; self.acting = None; self.serving = None; self.chain_stage = None
        a0 = (sc["objects"][0].get("asset") or {}) if sc["objects"] else {}
        self.fill_fraction = a0.get("fillFraction"); self.fill_ml = a0.get("liquid_volume_ml")
        self.fill_source = "sim_payload_variant"; self.fill_dynamic = a0.get("fill") == "dynamic"; self.fill_level_shown = None
        self.brew_log = []
        self.tilt_guard = HS.TiltGuard()          # active while a cup is carried (carry .. release)
        self.holding = {"left": None, "right": None}; self.time_scaling = []
        self.accel = HS.AccelMonitor(FILL.CARRY_ACCEL_MAX)        # validity of the spill proxy's acceleration budget
        from crossbot.datagen import machine as MCH
        ms = (cfg["tasks"][job.task]["variants"][job.variant].get("machine_state") or {})
        self.panel = MCH.ButtonPanel(MCH.MachineState(**ms))

    def step(self, n=1):
        for _ in range(n):
            for s, (q, g) in self.tgt.items():
                self.ctl[s].apply(q, g)
            if MULTI:
                _MT_YIELD()       # the scheduler steps physics once for every table (and renders on record ticks)
            else:
                SimulationManager.step(steps=1)
            self.k += 1
            if self.tilt_guard.active and self.obj_path and self.k % 2 == 0:      # measured cup acceleration at 60 Hz
                self.accel.update(self.k / PHYS_HZ, _tilt_pose(self)["pos"], self.phase)
            if self.k % SUB == 0:
                self.record()

    def q(self, s):
        return self.ctl[s].q()[self.ctl[s].arm_idx].copy()

    def record(self):
        pose = T.body_pose(self.obj_path) if self.obj_path else None; self.track.append(pose)
        if pose is not None:
            # abort limit follows the current fill (quasi-static brim proxy minus the 0.5 m/s^2 carry-acceleration tilt
            # minus 1 deg): full cup 11.4 deg, empty 20 deg (crossbot.datagen.fill.spill_limits). PROXY, not spill-safe.
            # strict primitives never read the simulated liquid: the guard assumes a full cup (tightest limit)
            self.tilt_guard.limit = FILL.spill_limits(ACFG, (self.fill_fraction or 0.0) if _CUPEST is None else 1.0)["abort_deg"]
            self.tilt_guard.check(_tilt_pose(self)["quat"] if self.tilt_guard.active else pose["quat"], self.phase)      # raises HS.TiltAbort -> the attempt fails
        travel = T.button_travel(); self.panel.update(self.k / PHYS_HZ, travel)
        if self.fill_dynamic:
            self.update_brew_fill(pose)
        self.grip_closed.append(any(g > 0.2 for (_, g) in self.tgt.values()))
        if self.w is None:
            return
        if not MULTI:             # MULTI: the scheduler rendered once for all tables after this physics step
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
        # task-state contract (docs/DATASETS.md, dataset/lerobot-export round 2): stage, acting_arm, fill, lid
        extra = {"stage": LIDM.stage_of(self.phase, self.chain_stage), "acting_arm": LIDM.acting_arm_label(self.acting)}
        fr = LIDM.fill_record(self.fill_fraction, self.fill_ml, self.fill_source)
        if fr is not None:
            extra["fill"] = fr
        if self.lid_path:
            extra["lid"] = LIDM.lid_record(self.lid_state, T.body_pose(self.lid_path))
        self.w.write_step(time.time(), armst, frames, Tc, act, {n: t_sim for n in frames}, t_sim=t_sim, phase=self.phase, **extra,
                          object_pose=pose, buttons={b: round(v, 5) for b, v in travel.items()}, machine=self.panel.state.snapshot())

    def set_fill(self, frac):
        """Quasi-static brew fill: rewrite the cup payload (shell + liquid at `frac`, crossbot.datagen.fill) on the cup's
        MassAPI and show the baked liquid level mesh for `frac` (D00864 'dynamic' variant). No fluid is simulated."""
        from pxr import Gf, UsdGeom, UsdPhysics
        p = FILL.payload(ACFG, frac); prim = stage.GetPrimAtPath(self.obj_path); api = UsdPhysics.MassAPI(prim)
        R = np.asarray(p["principal_axes"], float)
        if np.linalg.det(R) < 0:
            R[:, 0] *= -1
        q = Gf.Matrix4d(Gf.Matrix3d(*R.flatten().tolist()).GetTranspose(), Gf.Vec3d(0)).ExtractRotationQuat()
        api.GetMassAttr().Set(float(p["mass_kg"])); api.GetCenterOfMassAttr().Set(Gf.Vec3f(*map(float, p["com_m"])))
        api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*map(float, p["principal_inertia"])))
        api.GetPrincipalAxesAttr().Set(Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*map(float, q.GetImaginary()))))
        idx = FILL.visual_level_index(frac)
        if idx != self.fill_level_shown:
            if self.fill_level_shown is not None:
                UsdGeom.Imageable(stage.GetPrimAtPath(f"{self.obj_path}/liquid_levels/level_{self.fill_level_shown:02d}")).MakeInvisible()
            if idx is not None:
                UsdGeom.Imageable(stage.GetPrimAtPath(f"{self.obj_path}/liquid_levels/level_{idx:02d}")).MakeVisible()
            self.fill_level_shown = idx
        self.fill_fraction = float(p["fraction"]); self.fill_ml = float(p["volume_ml"]); self.fill_source = "sim_payload_brew_ramp"
        return p

    def update_brew_fill(self, pose):
        """While the machine brews and the cup stands upright under the outlet, the fill rises linearly with brew progress
        to the target (one_cup -> usable full, configs/assets/d00864.json brew); otherwise the brew is lost (logged)."""
        from crossbot.datagen import machine as MCH
        st = self.panel.state; g = (getattr(self, "sc_truth", None) or self.sc).get("goal", {}).get("spout")      # perceived mode: brew physics uses the TRUE outlet
        if not st.brewing or not g or pose is None:
            return
        dur = MCH.BREW_S[st.brewing]; t = self.k / PHYS_HZ - (st.t_busy_until - dur)
        # outlet within 22 mm of the cup axis: the D00864 target is 14 mm out from the body (SPOUT_PROFILE) and the outlet
        # stays >= 14 mm inside the 36.1 mm inner rim
        under = FILL.cup_under_spout(pose["pos"], success.tilt_deg(pose["quat"]), g["xy"], g["z_base"], xy_tol=0.022)
        if not under:
            if not self.brew_log or self.brew_log[-1].get("event") != "cup_not_under_spout":
                self.brew_log.append({"t": round(self.k / PHYS_HZ, 3), "event": "cup_not_under_spout", "cup": [round(v, 4) for v in pose["pos"]]})
            return
        f = FILL.brew_fraction(t, dur, BREW_TARGET_FRACTION)
        if f - (self.fill_fraction or 0.0) >= 0.01 or (f >= BREW_TARGET_FRACTION and (self.fill_fraction or 0.0) < BREW_TARGET_FRACTION):
            p = self.set_fill(f)
            if not self.brew_log or f >= BREW_TARGET_FRACTION or len(self.brew_log) % 5 == 0:
                self.brew_log.append({"t": round(self.k / PHYS_HZ, 3), "fraction": round(f, 3), "volume_ml": round(p["volume_ml"], 1), "mass_kg": round(p["mass_kg"], 5)})

    def follow(self, side, traj, grip, settle_s=SETTLE_MAX_S):
        traj = check_travel(self, side, traj); sw_ = getattr(self, "_last_swing", None)
        if sw_ is not None:
            settle_s = max(settle_s, SWING_SETTLE_S)
        tg_ = getattr(self, "tilt_guard", None)
        if tg_ is not None and tg_.active:
            traj = self._held_slow(side, traj, tg_)
        self.acting = side
        if grip > 0.2 and (getattr(self, "grip_hold", None) or {}).get(side) is not None:      # cup-rootcause grip1: no jump to full close while holding
            grip = self.grip_hold[side]
        q = np.array(traj["q"]); n = max(1, int(round(traj["dt"] * PHYS_HZ)))
        for k in range(len(q)):
            nxt = q[min(k + 1, len(q) - 1)]
            for i in range(n):
                self.tgt[side] = (q[k] + (nxt - q[k]) * (i + 1) / n, grip); self.step()
            if sw_ is not None:
                sw_["peak_tracking_err_deg"] = round(max(sw_.get("peak_tracking_err_deg", 0.0), float(np.max(np.abs(np.degrees(self.tgt[side][0] - self.q(side)))))), 2)
        try:
            self.settle(side, settle_s)
        finally:
            if sw_ is not None:
                sw_["end_err_after_settle_deg"] = (getattr(self, "last_settle", None) or {}).get("max_joint_err_deg"); sw_["settle_s"] = settle_s
                self.slow_swings = list(getattr(self, "slow_swings", None) or []) + [sw_]; self._last_swing = None

    def _held_slow(self, side, traj, tg_):
        dt = float(traj["dt"]); Qa = np.vstack([np.asarray(self.q(side), float)[:7][None], np.asarray(traj["q"], float)[:, :7]])
        v = float(np.degrees(np.abs(np.diff(Qa, axis=0))).max() / max(dt, 1e-6)) if len(Qa) > 1 else 0.0
        lim = float(_fx("held_speed_deg_s", HELD_SPEED_DEG_S)); sc = max(1.0, v / lim)
        ev = {"event": "held_carry_slow", "phase": self.phase, "side": side, "peak_joint_speed_deg_s": round(v, 1), "time_scale": round(sc, 2),
              "peak_joint_speed_after_deg_s": round(v / sc, 1), "speed_limit_deg_s": lim, "tilt_guard_deg": round(float(tg_.limit), 1),
              "basis": "worst unblocked peak tracking at 30 deg/s was 6.0 deg (3e 60004); half the speed keeps the lag ~3 deg inside the tilt guard",
              "duration_s": round(dt * sc * len(Qa), 1)}
        self.slow_swings = list(getattr(self, "slow_swings", None) or []) + [ev]
        return dict(traj, dt=dt * sc) if sc > 1.0 else traj

    def _track_diag(self, side, msg):
        """fixBuild3j: on a TrackingError in ANY move, record measured vs commanded joints and cuRobo's check of the measured
        configuration against the modelled world (in collision there = a modelled obstacle; free = an unmodelled block or a drive limit)."""
        try:
            other = "right" if side == "left" else "left"
            obs = W.static_obstacles(geo) + W.fixture_obstacles(self.sc) + [W.object_box(o) for o in self.sc["objects"]]
            osph = pl.spheres(side=other, q=self.q(other).tolist())
            d = _ready_stall(self, side, self.tgt[side][0], obs, osph, msg)
        except Exception as ex_:
            d = {"error": str(msg)[:300], "diag_error": "%s: %s" % (type(ex_).__name__, str(ex_)[:160])}
        d.update(phase=self.phase, side=side, note="objects at their scene boxes; a held cup is not attached in this check")
        self.track_diags = list(getattr(self, "track_diags", None) or []) + [d]

    def settle(self, side, max_s, _retry=True):
        """Hold the final target until the joints stop converging (bounded). Without it the next segment was planned from
        a state still lagging the previous trajectory by up to 6 deg on joint 2 (flow_v1: the slide into the cup slot then
        started 30 mm low and drove the cup into the drip-tray edge). Steady gravity sag (~0.6 deg) remains."""
        c = self.ctl[side]; prev = None; k = 0; j2tr = []
        while k < int(max_s * PHYS_HZ):
            ev_ = np.degrees(self.tgt[side][0] - self.q(side)); err = float(np.max(np.abs(ev_)))
            if len(j2tr) < 60 and k % (4 * SUB) == 0:
                j2tr.append(round(float(ev_[1]), 2))         # fixBuild3i: joint 2 error across the settle window
            if err < SETTLE_TOL_DEG or (prev is not None and prev - err < 0.002):
                break
            prev = err; self.step(SUB); k += SUB
        e_deg = np.degrees(self.tgt[side][0] - self.q(side)); j = int(np.argmax(np.abs(e_deg)))
        self.last_settle = {"side": side, "steps": k, "max_joint_err_deg": round(err, 3), "worst_joint": j + 1,
                            "joint_err_deg": [round(float(v), 2) for v in e_deg],
                            "target_deg": [round(float(v), 1) for v in np.degrees(self.tgt[side][0])], "phase": self.phase,
                            "j2_err_trace_deg": j2tr, "j2_trace_dt_s": round(4 * SUB / PHYS_HZ, 4)}
        if err > TRACK_FAIL_DEG and _retry:
            # fixBuild3i (coordinator): one more settle window, holding the same target for SETTLE_RETRY_S without the convergence
            # break (no gain change), then judge again; listed as XARM-SETTLE-RETRY
            first = dict(self.last_settle); kk = 0
            while kk < int(SETTLE_RETRY_S * PHYS_HZ):
                self.step(SUB); kk += SUB
            e2 = np.degrees(self.tgt[side][0] - self.q(side)); err2 = float(np.max(np.abs(e2)))
            ev = {"side": side, "phase": self.phase, "first": first, "retry_s": SETTLE_RETRY_S, "err_after_retry_deg": round(err2, 3),
                  "joint_err_after_retry_deg": [round(float(v), 2) for v in e2], "recovered": err2 <= TRACK_FAIL_DEG}
            self.settle_retries = list(getattr(self, "settle_retries", None) or []) + [ev]
            _fallback("XARM-SETTLE-RETRY", self.phase or "settle", "%s joint %d %.1f deg off after settle; %.1f deg after a %.1f s retry (%s)" % (
                side, j + 1, err, err2, SETTLE_RETRY_S, "recovered" if err2 <= TRACK_FAIL_DEG else "still off"))
            if err2 > TRACK_FAIL_DEG:
                self._raise_track(side, e2, err2)
            self.last_settle = dict(first, max_joint_err_deg=round(err2, 3), joint_err_deg=[round(float(v), 2) for v in e2], after_retry=True)
            return
        if err > TRACK_FAIL_DEG:
            self._track_diag(side, "max joint error %.1f deg, joint %d" % (err, j + 1))
            # flow_v5: an RRT approach swept joint 3 by ~200 deg; the simulated arm stalled at 2.6 rad (blocked) while the
            # expert kept executing the next segments from the wrong place. Stop the attempt instead.
            # The worst joint, its signed error (target - actual) and the target posture tell gravity sag from a blocked arm.
            raise TrackingError(f"{side} arm did not reach the end of the planned trajectory: max joint error {err:.1f} deg (phase {self.phase}; "
                                f"joint {j + 1} error {e_deg[j]:+.1f} deg at target {np.degrees(self.tgt[side][0][j]):.1f} deg; "
                                f"all errors {[round(float(v), 1) for v in e_deg]})")

    def _raise_track(self, side, e_deg, err):
        j = int(np.argmax(np.abs(e_deg))); self._track_diag(side, "max joint error %.1f deg, joint %d, after the settle retry" % (err, j + 1))
        self.last_settle = dict(getattr(self, "last_settle", None) or {}, max_joint_err_deg=round(err, 3), worst_joint=j + 1,
                                joint_err_deg=[round(float(v), 2) for v in e_deg], after_retry=True)
        raise TrackingError(f"{side} arm did not reach the end of the planned trajectory after a settle retry: max joint error {err:.1f} deg (phase {self.phase}; "
                            f"joint {j + 1} error {e_deg[j]:+.1f} deg at target {np.degrees(self.tgt[side][0][j]):.1f} deg; "
                            f"all errors {[round(float(v), 1) for v in e_deg]})")

    def grip(self, side, to, secs, squeeze=0.06, rate=0.9):
        """Ramp the gripper drive. Closing is force-limited like the real gripper: the target never runs more than
        `squeeze` rad ahead of the measured drive angle, so fingers stop at contact instead of driving 0.85 rad into a
        solid collider (which ejected a mug in pilot_v0 handover_to_tray #0)."""
        if to < 0.2 and getattr(self, "grip_hold", None):
            self.grip_hold[side] = None
        self.acting = side
        q0 = self.tgt[side][0]; g = float(self.tgt[side][1]); n = int(secs * PHYS_HZ); c = self.ctl[side]
        for i in range(n):
            if to > g:
                meas = float(c.q()[c.grip_idx[0]])
                g = min(to, g + rate / PHYS_HZ, meas + squeeze)
            else:
                g = max(to, g - 2 * rate / PHYS_HZ)
            self.tgt[side] = (q0, g); self.step()

    def grip_settle(self, side, to, squeeze=0.06, hold_margin=0.10, max_s=3.0, tol=0.002, win_s=0.15):
        """cup-rootcause grip1 (diagnostic knob FIX['grip_until_settled']): keep closing force-limited until the MEASURED
        finger angle stops changing (the pads are on the object and at rest), then hold the drive target at measured +
        hold_margin. follow() keeps that target while the object is held instead of jumping to the full-close target."""
        c = self.ctl[side]; q0 = self.tgt[side][0]; g = float(self.tgt[side][1]); n = max(1, int(win_s * PHYS_HZ)); k = 0
        last = float(c.q()[c.grip_idx[0]]); meas = last; settled = False
        while k < int(max_s * PHYS_HZ):
            for _ in range(n):
                meas = float(c.q()[c.grip_idx[0]]); g = min(to, g + 0.9 / PHYS_HZ, meas + squeeze); self.tgt[side] = (q0, g); self.step()
            k += n; meas = float(c.q()[c.grip_idx[0]])
            if abs(meas - last) < tol:
                settled = True; break
            last = meas
        hold = min(to, meas + hold_margin)
        if getattr(self, "grip_hold", None) is None:
            self.grip_hold = {}
        self.grip_hold[side] = hold; self.tgt[side] = (q0, hold)
        return {"settled": settled, "settle_s": round(k / PHYS_HZ, 2), "finger_rad": round(meas, 4), "hold_target_rad": round(hold, 4)}


def obstacles(sc, exclude=()):
    # the lid is never taken from the (initial) scene dict: once moved it is tracked from physics by the lid stage
    return W.static_obstacles(geo) + W.fixture_obstacles(sc) + [W.object_box(o) for o in sc["objects"] if o["id"] not in exclude and o.get("role") != "lid"]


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
    ep.holding[side] = _holding(o)
    obs_c = obstacles(sc, (o["id"],))
    ep.phase = "carry"; ep.tilt_guard.active = True
    r2 = carry_plan(side, ep.q(side).tolist(), pre, obs_c, osph, held(ep, o), _upright(ep, side), _other_held(ep, side))
    if not r2.get("success"):
        return {"ok": False, "failure": "plan carry: " + str(r2.get("status") or r2.get("error")), "arm": side}
    held_follow(ep, side, r2["traj"], C.GRIPPER_CLOSED, ep.time_scaling)
    ep.phase = "descend"
    r3 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[place], obstacles=obs_c, other_spheres=osph,
                           attach=held_on(ep, o, obs_c, goal["xy"], goal["z_base"]), other_held=_other_held(ep, side))
    if not r3.get("success"):
        return {"ok": False, "failure": "plan descend: " + str(r3.get("status") or r3.get("error")), "arm": side}
    held_follow(ep, side, r3["traj"], C.GRIPPER_CLOSED, ep.time_scaling)
    ep.phase = "release"; ep.tilt_guard.active = False; ep.holding[side] = None; ep.grip(side, C.GRIPPER_OPEN, 0.6)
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
        o = p + n * 0.06 + side * a + up * b_ + ENV_OFFSET       # raycasts are in the world frame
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
PRESS_CORR_TOL_M = 0.0015       # fixBuild3i: pre-press TCP (FK of the measured joints) within this of the planned pre-press pose
PRESS_CORR_MAX_M = 0.030        # ... correction offset never larger than this
# fixBuild3l: thresholds set from the labelled presses so far (robot-side value; evaluation-only button travel as the label):
#   real presses (sim travel 4.0 mm, brewed): 3h 60004 cos 0.84; 3j 60036 cos 0.65/0.66, TCP 6.3/4.8 mm off axis;
#   3j 60006 cos 0.67/0.69, 6.3/6.1 mm;  false press (3e 60006, travel 0.0): cos 0.12, TCP ~23 mm below the push point.
# The 0.7 / 4 mm first guess rejected every real press of 3j; 0.5 / 10 mm keeps a wide margin to the false press.
PRESS_MOTION_COS_MIN = 0.5      # press motion evidence: push force at least this aligned with the press axis
PRESS_LATERAL_MAX_M = 0.010     # ... and the TCP at the hold within this of the button axis (sideways)


def _press_correct(ep, side, pre, qd, obs, osph):
    """fixBuild3i (coordinator, 60006: TCP 23 mm below the push point at the hold, J2 2.1 deg off under load): before the push,
    re-measure the TCP from FK of the measured joints at the pre-press pose and correct onto it with short collision-checked moves
    (closed loop on the robot's own joints; no gain change). The accumulated offset is also applied to the push target."""
    comp = np.zeros(3); steps = []
    for i in range(3):
        tcp, _ = _tcp(ep, side); e = np.asarray(pre, float) - np.asarray(tcp, float)
        steps.append({"err_mm": [round(float(v) * 1e3, 2) for v in e], "norm_mm": round(float(np.linalg.norm(e)) * 1e3, 2)})
        if np.linalg.norm(e) < PRESS_CORR_TOL_M or i == 2:
            break
        c2 = comp + e
        if np.linalg.norm(c2) > PRESS_CORR_MAX_M:
            steps[-1]["stopped"] = "correction would exceed %.0f mm" % (PRESS_CORR_MAX_M * 1e3); break
        r_ = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (np.asarray(pre, float) + c2).tolist(), "quat": qd}], obstacles=obs, other_spheres=osph)
        if not r_.get("success"):
            steps[-1]["stopped"] = "correction move not plannable: %s" % str(r_.get("status") or r_.get("error"))[:80]; break
        comp = c2; ep.phase = "press_correct"; ep.follow(side, r_["traj"], ep.tgt[side][1]); ep.step(int(0.1 * PHYS_HZ))
    return {"comp": comp, "comp_mm": [round(float(v) * 1e3, 2) for v in comp], "steps": steps,
            "ok": steps[-1]["norm_mm"] <= PRESS_CORR_TOL_M * 1e3, "source": "TCP from FK of the measured joints"}


def run_press(ep, button=None, expect=None, side=None):
    """Close the fingers, stand off 6 cm along the button normal, push 6 mm past the cap along -normal, hold, back off."""
    sc, goal = ep.sc, ep.sc["goal"]; side = side or goal.get("arm") or "left"; other = "right" if side == "left" else "left"
    b = button or goal["button"]; expect = goal.get("expect", {}) if expect is None else expect
    try:
        line_hits = _press_line_hits(*W.button_frame(geo["machine"]["features"], b))
    except Exception as ex:
        line_hits = [{"error": str(ex)[:200]}]
    def _now(o):      # chain1: in a chain (make_coffee) an earlier stage has MOVED the tracked object; sc["objects"] still holds its spawn pose
        try:
            return _obj_now(ep, o) if (getattr(ep, "chain_stage", None) == "press" and ep.obj_path and o is sc["objects"][0]) else o
        except Exception:
            return o
    obs = W.static_obstacles(geo) + W.fixture_obstacles(sc) + [W.object_box(_now(o)) for o in sc["objects"]]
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
    ep.step(int(0.2 * PHYS_HZ))
    corr = _press_correct(ep, side, pre, qd, obs, osph)
    _hook("press_pre", ep, side)       # primitive mode: effort baseline at the (corrected) pre-press pose
    ep.phase = "press"
    push_cmd = np.asarray(push, float) + corr["comp"]
    r2 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": push_cmd.tolist(), "quat": qd}], obstacles=obs, other_spheres=osph)
    if not r2.get("success"):
        return {"ok": False, "failure": "plan press: " + str(r2.get("status") or r2.get("error")), "arm": side}
    ep.follow(side, r2["traj"], ep.tgt[side][1]); ep.step(int(0.3 * PHYS_HZ))
    _hook("press_hold", ep, side, b, push, W.button_frame(geo["machine"]["features"], b)[1])     # primitive mode: sensed travel + push force
    tcp_end, _ = _tcp(ep, side)
    _, nrm = W.button_frame(geo["machine"]["features"], b)
    diag = {"tcp_minus_push_mm": [round(float(v) * 1000, 1) for v in (np.asarray(tcp_end) - push)],
            "axial_short_mm": round(float(np.dot(np.asarray(tcp_end) - push, nrm)) * 1000, 1),
            "travel_at_hold_mm": round(float(T.button_travel().get(b, 0.0)) * 1000, 2), "line_hits": line_hits,
            "press_correction": {k_: v_ for k_, v_ in corr.items() if k_ != "comp"},
            "lateral_off_axis_mm": round(float(np.linalg.norm((np.asarray(tcp_end) - push) - np.dot(np.asarray(tcp_end) - push, nrm) * np.asarray(nrm))) * 1000, 2)}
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
SIDE_PAD_HALF_M = 0.016    # finger pads reach about 16 mm above and below the TCP (pads 59-91 mm up the cup at TCP 75 mm)
WALL_HOUSING_BELOW_TCP_M = 0.040   # gripper housing extends about 40 mm below the tool axis (see SIDE_TCP_MIN_M)
WALL_PAD_M = 0.005         # planner obstacle inflation per side (crossbot/datagen/curobo_service.PAD)
WALL_MARGIN_M = 0.020      # wanted margin between the padded wall top and the housing at the release (capped by the pads below the rim)
SIDE_TCP_MIN_M = 0.066     # ... but >= 66 mm above the support: below that the gripper housing (+-40 mm about the tool axis,
                           # 10 cm behind the TCP) hits the table (cuRobo IK sweep, runs/probe_side.py); fingers (+-17 mm)
                           # still clear the brew head under the spout
SPOUT_DROP_M = 0.022       # cup bottom this far above the drip tray while sliding in. 12 mm (before flow_v3) left no margin:
                           # the planner inflates obstacles 5 mm + 5 mm box pad, the loaded arm sags ~6 mm static and dips
                           # ~8 mm more while moving, and the cup's bottom edge caught the drip-tray front edge (tilted 38 deg)
SPOUT_RELEASE_M = 0.004    # then lowered straight down to 4 mm above the tray before opening
SPOUT_LIFT_M = 0.020       # spout -> handover: lift this far off the tray before sliding out (8 mm dragged over the edge)


def _finger(ep, side):
    c_ = ep.ctl[side]; return round(float(c_.q()[c_.grip_idx[0]]), 4)


def _cup_tilt(ep):
    from crossbot.datagen import spawn_height as _SH
    return round(float(_SH.tilt_deg(_cup_pose(ep)["quat"])), 2)


def _cup_in_tool(ep, side):
    """Cup frame origin in the TOOL frame (mm): how the cup sits in the gripper (diagnostic)."""
    from crossbot.datagen import spawn_height as _SH
    t, q = _tcp(ep, side); R = np.asarray(_SH.quat_wxyz_matrix(q), float)
    return [round(float(v) * 1000, 2) for v in R.T @ (np.asarray(_cup_pose(ep)["pos"], float) - t)]


REPICK_TOL_M = 0.005        # placement-memory re-pick: cup seen within this of its stored post-release pose (xy and rim height)


def _rev_seg(seg):
    """A recorded executed segment's commanded joint path, reversed (teach-and-repeat). None if absent."""
    cp = (seg or {}).get("commanded_path") or {}; q = cp.get("q") or []
    if len(q) < 2 or not cp.get("dt"):
        return None
    return {"dt": float(cp["dt"]), "q": [list(map(float, x)) for x in q[::-1]]}


def _quat_wxyz(R):
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    R = np.asarray(R, float); t = np.trace(R)
    if t > 0:
        s_ = math.sqrt(t + 1.0) * 2; return [0.25 * s_, (R[2, 1] - R[1, 2]) / s_, (R[0, 2] - R[2, 0]) / s_, (R[1, 0] - R[0, 1]) / s_]
    i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
    s_ = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2; q = [0.0, 0.0, 0.0, 0.0]
    q[0] = (R[k, j] - R[j, k]) / s_; q[i + 1] = 0.25 * s_; q[j + 1] = (R[j, i] + R[i, j]) / s_; q[k + 1] = (R[k, i] + R[i, k]) / s_
    return q


SLIDE_RAISE_M = (0.0, 0.005, 0.010, 0.015)
PLANNER_PAD_M = 0.005              # curobo_service.PAD: world-box inflation per side
SLIDE_PLINTH_PAD_M = 0.004         # fixBuild3h (Dhruv 20:0x 'loosen it'): held cup vs machine_base_plinth, slide out only
SLIDE_BODY_PAD_M = 0.004           # fixBuild3m (coordinator; 3j 60007 and 3e 60021: held cup -0.2/-0.3 mm vs machine_machine_body in the
                                   # slide-out precheck, raise search did not clear it): same 4 mm margin for the machine body, slide out only
_SLIDE_PAD_LOG = []                # fixBuild3m: every slide-out planning call that used the reduced margins (disclosed per receipt)


def _slide_pad(obs):
    """fixBuild3h planning margin (applies to the real robot too, not a sim-only setting): during the slide out of the brew head
    the held cup may pass the machine_base_plinth with FIX['slide_plinth_pad_m'] (default 4 mm) of padding instead of 5 mm. Only that
    box changes: cuRobo's world box and the gate's held-cup check use 4 mm; the gate checks the gripper against it at the full 5 mm
    (gripper_pad_scale). Every other box, phase and clearance is unchanged; actual collisions (unpadded overlap) are still refused."""
    kk = {"machine_base_plinth": float(_fx("slide_plinth_pad_m", SLIDE_PLINTH_PAD_M)) / PLANNER_PAD_M,
          "machine_machine_body": float(_fx("slide_body_pad_m", SLIDE_BODY_PAD_M)) / PLANNER_PAD_M}      # fixBuild3m: machine body too
    out = []; used = []
    for b in obs:
        k = kk.get(b.get("name"))
        if k is not None:
            ps = float(b.get("pad_scale", 1.0)); b = dict(b, pad_scale=ps * k, gripper_pad_scale=ps); used.append(b.get("name"))
        out.append(b)
    if used:
        _SLIDE_PAD_LOG.append(tuple(sorted(used)))
    return out


def _slide_out_raise(side, q0, tcp0, quat, dt, obs, osph, attach_at, **kw):
    """fixBuild3f (3e 60001): the held cup's slide out of the brew head passed 5.4 mm above the base plinth, inside cuRobo's 5 mm
    padding (replayed out: 2 of 70 samples infeasible; planned slide out: status none). Try the slide out as planned first; if it is
    not plannable, raise the held cup straight up by 5, 10 then 15 mm (cuRobo plan_waypoints, cup attached, same obstacles: the
    brew group above bounds the raise) and slide out from there. Returns (list of trajectories or None, info)."""
    tried = []; obs_raw = obs; obs = _slide_pad(obs)
    def _world_():   # fixBuild3u: same content as the fixBuild3t failure dump, for a successful plan with a large swing
        try:
            jd_ = lambda v: v.tolist() if hasattr(v, "tolist") else str(v)
            return json.loads(json.dumps({"side": side, "q0": list(q0)[:7], "tcp0": list(tcp0), "quat": list(quat), "dt": list(dt), "obstacles": obs_raw,
                                          "slide_padded": [b.get("name") for b in obs if b.get("gripper_pad_scale") is not None],
                                          "other_spheres": osph, "attach_at_0": attach_at(0.0), "kw": dict(kw)}, default=jd_))
        except Exception as ex_:
            return {"error": "%s: %s" % (type(ex_).__name__, str(ex_)[:160])}
    for dz in tuple(_fx("slide_out_raise_m", SLIDE_RAISE_M)):
        dz = float(dz); qs = list(q0); p0 = np.asarray(tcp0, float).copy(); segs = []
        if dz > 0:
            ru = pl.plan_waypoints(side=side, q_start=qs, waypoints=[{"pos": (p0 + np.array([0.0, 0.0, dz])).tolist(), "quat": list(quat)}],
                                   obstacles=obs, other_spheres=osph, attach=attach_at(0.0), **kw)
            if not ru.get("success"):
                tried.append({"raise_mm": round(dz * 1e3, 1), "step": "raise", "status": str(ru.get("status") or ru.get("error"))[:80]}); continue
            segs.append(ru["traj"]); qs = list(ru["traj"]["q"][-1]); p0 = p0 + np.array([0.0, 0.0, dz])
        r2 = pl.plan_waypoints(side=side, q_start=qs, waypoints=[{"pos": (p0 - 0.14 * np.asarray(dt, float)).tolist(), "quat": list(quat)}],
                               obstacles=obs, other_spheres=osph, attach=attach_at(dz), **kw)
        if r2.get("success"):
            segs.append(r2["traj"])
            ok_info = {"raise_mm": round(dz * 1e3, 1), "tried": tried}
            # fixBuild3u (3r 60036): the 153 mm straight slide out was planned with 409 deg of summed joint travel (the same move
            # without obstacles plans at 84 deg; 60001 executed 80 deg) and left J2 at 96 deg, from which no carry to the handover
            # spot was plannable. Record the planned travel always; above 150 deg also save the planning world for an offline replay.
            try:
                tv_ = 0.0
                for sg_ in segs:
                    qq_ = np.asarray(sg_["q"], float)[:, :7]
                    tv_ += float(np.degrees(np.abs(np.diff(qq_, axis=0)).sum()))
                ok_info["joint_travel_deg"] = round(tv_, 1)
                if tv_ > 150.0:
                    ok_info["world"] = _world_()
            except Exception as ex_:
                ok_info["joint_travel_deg"] = "error %s" % type(ex_).__name__
            return segs, ok_info
        tried.append({"raise_mm": round(dz * 1e3, 1), "step": "slide_out", "status": str(r2.get("status") or r2.get("error"))[:80]})
    info = {"raise_mm": None, "tried": tried}
    # fixBuild3s diagnostic (3q/3j 60001: no plan at raise 0/5/10/15 mm; a raise "none" is a failed terminal IK, the slide out a
    # failed TrajOpt): is the START already inside the planning world? Check the start joints alone (planner check_path, cup
    # attached as planned) against the slide-out world (slide pads) and the default-padded world. Read-only: nothing moves.
    try:
        st_ = {}
        for nm_, ob_ in (("slide_padded", obs), ("default_padded", obs_raw)):
            r_ = pl.call("check_path", side=side, q_path=[list(q0)[:7], list(q0)[:7]], obstacles=ob_, other_spheres=osph, attach=attach_at(0.0),
                         other_held=kw.get("other_held"), check_gripper=True)
            st_[nm_] = {"success": bool(r_.get("success")), "status": str(r_.get("status"))[:160], "curobo_infeasible": r_.get("curobo_infeasible"),
                        "gate": r_.get("gate")}
        info["start_check"] = st_
    except Exception as ex_:
        info["start_check"] = {"error": "%s: %s" % (type(ex_).__name__, str(ex_)[:160])}
    # fixBuild3t (coordinator): save the planning world so the failed slide out can be replayed offline with the same planner
    # calls (plan_waypoints / check_path: default-padded obstacles, slide-pad names, the opposite arm, the held cup as attached).
    try:
        jd_ = lambda v: v.tolist() if hasattr(v, "tolist") else str(v)
        info["world"] = json.loads(json.dumps({"side": side, "q0": list(q0)[:7], "tcp0": list(tcp0), "quat": list(quat), "dt": list(dt),
                                               "obstacles": obs_raw, "slide_padded": [b.get("name") for b in obs if b.get("gripper_pad_scale") is not None],
                                               "other_spheres": osph, "attach_at_0": attach_at(0.0), "kw": dict(kw)}, default=jd_))
    except Exception as ex_:
        info["world"] = {"error": "%s: %s" % (type(ex_).__name__, str(ex_)[:160])}
    return None, info


def _replay_checks(ep, side, o, ins, lift, out_, obs, osph):
    """fixBuild3 follow-up (coordinator review of 015fa58): collision-check every replayed teach-and-repeat segment against the
    CURRENT world before anything moves, with cuRobo's exact feasibility check plus the clearance gate (planner check_path):
    insert (empty hand; machine, other objects, the opposite arm's current spheres and held object; the cup itself is the grasp
    target and is excluded, its finger gap is reported by _slot_limits), lift (cup attached at the grasp, the support it rests on
    declared with the contact band) and out of the slot (cup attached where the lift leaves it). Fails closed on any sample."""
    oh = _other_held(ep, side); rep_ = {"ok": True, "failed": None, "status": "ok", "segments": {}}
    p = _cup_pose(ep); hm = _held_model(o, p["pos"], p["quat"])
    names_ = support_under(obs, p["pos"][:2], float(p["pos"][2]))
    by_ = {b["name"]: b for b in obs}; top_ = max((by_[n]["pos"][2] + by_[n]["dims"][2] / 2 for n in names_), default=None)
    # fixBuild3d: at the start of the lift the cup BASE rests on the drip tray, so the held-object reference is the base on the
    # support top (the release estimate may sit a few mm below it: 3c 60001 'invalid_support ... above the reference point')
    ref_ = [float(p["pos"][0]), float(p["pos"][1]), max(float(p["pos"][2]), float(top_))] if top_ is not None else list(p["pos"])
    sup, con = place_contact(obs, [float(p["pos"][0]), float(p["pos"][1])], float(ref_[2]), ref_)
    hm_lift = dict(hm, support=sup, contact=con) if sup else dict(hm)
    rep_["lift_support_ref"] = {"estimate_base_z": round(float(p["pos"][2]), 4), "support_top_z": None if top_ is None else round(float(top_), 4), "ref_z": round(float(ref_[2]), 4)}
    hm_out = None
    if out_ is not None:
        f0 = pl.fk(side=side, q=list(lift["q"][0])); f1 = pl.fk(side=side, q=list(out_["q"][0]))
        T0 = np.eye(4); T0[:3, :3] = _qmat(f0["quat"]); T0[:3, 3] = f0["pos"]
        T1 = np.eye(4); T1[:3, :3] = _qmat(f1["quat"]); T1[:3, 3] = f1["pos"]
        Tc = np.eye(4); Tc[:3, :3] = _qmat(p["quat"]); Tc[:3, 3] = p["pos"]
        Tn = T1 @ np.linalg.inv(T0) @ Tc
        hm_out = _held_model(o, Tn[:3, 3].tolist(), _quat_wxyz(Tn[:3, :3]))
    for nm_, tr_, att_ in (("insert", ins, None), ("lift", lift, hm_lift), ("out", out_, hm_out)):
        if tr_ is None:
            continue
        try:
            r_ = pl.call("check_path", side=side, q_path=tr_["q"], obstacles=(_slide_pad(obs) if nm_ == "out" else obs), other_spheres=osph, attach=att_, other_held=oh, check_gripper=True)
        except Exception as ex_:
            r_ = {"success": False, "status": "check_path error %s: %s" % (type(ex_).__name__, str(ex_)[:120])}
        g_ = r_.get("gate") or {}
        rep_["segments"][nm_] = {"ok": bool(r_.get("success")), "status": str(r_.get("status"))[:160], "samples": r_.get("samples"),
                                 "curobo_infeasible": r_.get("curobo_infeasible"), "curobo_first_infeasible": r_.get("curobo_first_infeasible"),
                                 "margin_mm": r_.get("margin_mm"), "gripper": g_.get("gripper"), "held": g_.get("held"),
                                 "support": None if att_ is None else att_.get("support")}
        if not r_.get("success"):
            if nm_ == "out":
                # fixBuild3f: the recorded slide_in reversed is refused, but insert and lift were checked clean: keep them and plan the
                # slide out freshly (with the raise search) after the lift; listed as a fallback by the caller
                rep_["out_refused"] = str(r_.get("status"))[:200]; continue
            rep_.update(ok=False, failed=nm_, status=str(r_.get("status"))[:200]); break
    if rep_["ok"] and _fx("replay_negative_control", True):
        # fixBuild3e (coordinator): one-off negative control, no motion. The same lift check with the nearest machine box
        # (not the declared support) moved toward the hand by its measured gap + 20 mm must FAIL; if it passes, the check is blind.
        try:
            g_ = rep_["segments"].get("lift") or {}; sup_ = set((hm_lift or {}).get("support") or [])
            mid = lift["q"][len(lift["q"]) // 2]; tcp = np.asarray(pl.fk(side=side, q=list(mid))["pos"], float)
            bx = [b for b in obs if str(b.get("name", "")).startswith("machine") and b.get("name") not in sup_]
            nb = (g_.get("gripper") or {}).get("obstacle")
            b0 = next((b for b in bx if b.get("name") == nb), None) or min(bx, key=lambda b: float(np.linalg.norm(np.asarray(b["pos"], float) - tcp)))
            d_ = tcp - np.asarray(b0["pos"], float); d_[2] = 0.0; d_ = d_ / max(float(np.linalg.norm(d_)), 1e-9)
            gap = float((g_.get("gripper") or {}).get("unpadded_min_mm") or 30.0) / 1e3; sh = d_ * (gap + 0.02)
            obs_n = [dict(b, pos=(np.asarray(b["pos"], float) + sh).tolist()) if b is b0 else b for b in obs]
            rn = pl.call("check_path", side=side, q_path=lift["q"], obstacles=obs_n, other_spheres=osph, attach=hm_lift, other_held=oh, check_gripper=True)
            rep_["negative_control"] = {"segment": "lift", "obstacle": b0.get("name"), "shift_mm": round(float(np.linalg.norm(sh)) * 1e3, 1), "expected": "fail",
                                        "check_ok": bool(rn.get("success")), "status": str(rn.get("status"))[:160], "curobo_infeasible": rn.get("curobo_infeasible"),
                                        "passed_control": not bool(rn.get("success"))}
            if rn.get("success"):
                rep_.update(ok=False, failed="negative_control", status="replay lift check did not detect a machine box moved into the hand path (blind check): refused")
        except Exception as ex_:
            rep_["negative_control"] = {"error": "%s: %s" % (type(ex_).__name__, str(ex_)[:160])}
    return rep_


REPICK_CMD_GAP_MAX_DEG = 2.0      # fixBuild3z: largest commanded-vs-measured gap at the release that the re-pick corrects


def _repick_plans(ep, side, o, rp, obs_grasp, obs, osph):
    """Placement-memory re-pick as teach-and-repeat (Dhruv 2026-11-29, fixBuild3): the place recorded the commanded joint paths
    it executed; the re-pick runs them in reverse instead of planning new ones. (1) cuRobo plan_cspace from the current joints
    to the start of the reversed retreat (the end of the slide-out executed right after release), cup modelled as an obstacle,
    travel cap; the camera check against the stored post-release pose runs at that pose before anything enters (_side_pick);
    (2) insert = the recorded slide_out reversed (slowed by FIX insert_slowdown, executed under the 10 mm line guard);
    (3) close; (4) lift = the recorded lower reversed; (5) out of the slot = the recorded slide_in reversed (run_from_spout,
    time-scaled for the held cup). Those paths were executed collision-free with the cup in this place a minute earlier;
    nothing is re-planned. fixBuild2 60001: a fresh joint-space line retreat-end -> release bowed 8.9 mm (limit 5).
    Returns {"success", "r", "cand", "line", "why"}."""
    segs_b = rp.get("approach_path") or []; segs_a = rp.get("retreat_path") or []
    ins = _rev_seg(segs_a[0]) if segs_a else None
    lo_ = segs_b[-1] if segs_b and segs_b[-1].get("phase") in ("lower", "descend") else None
    lift = _rev_seg(lo_)
    si_ = segs_b[-2] if len(segs_b) >= 2 and segs_b[-2].get("phase") == "slide_in" else None
    out_ = _rev_seg(si_)
    if ins is None or lift is None:
        return {"success": False, "why": "placement memory has no recorded retreat/lower commanded path"}
    # fixBuild3z (60004 on 84046e0: re-pick cup 7.3 mm across / 7 mm along off the pads, 4 tries, while the camera saw it unmoved):
    # the slide-out was planned from the MEASURED joints at release, which sit about 0.8 deg in J2 below the commanded ones
    # (steady drive error under gravity), so its reversed path ended on the measured release pose as a COMMAND and the arm sagged a
    # second time. Teach-and-repeat in command space: ramp the reversed slide-out so it ends on the lower's last commanded joints,
    # the command that produced the release pose (the reversed lower starts there). Applied only when the gap is small.
    q_cmd_rel = np.asarray(((lo_ or {}).get("commanded_path") or {}).get("q", [[]])[-1] or [], float)
    if q_cmd_rel.size == 7 and _fx("repick_command_space", True):
        gap_ = q_cmd_rel - np.asarray(ins["q"][-1], float)
        if float(np.degrees(np.abs(gap_)).max()) <= REPICK_CMD_GAP_MAX_DEG:
            n_ = len(ins["q"])
            ins = dict(ins, q=[(np.asarray(q_, float) + gap_ * (i_ / max(n_ - 1, 1))).tolist() for i_, q_ in enumerate(ins["q"])],
                       command_space_gap_deg=np.degrees(gap_).round(2).tolist())
    cap = _refuse_cap()
    for nm_, tr_ in (("reversed %s" % segs_a[0].get("phase"), ins), ("reversed %s" % lo_.get("phase"), lift), ("reversed slide_in", out_)):
        if tr_ is not None and joint_travel_deg(tr_["q"][0], tr_["q"]) > cap:
            return {"success": False, "why": "%s travels over the cap" % nm_}
    a_ = pl.plan_cspace(side=side, q_start=ep.q(side).tolist(), q_goal=list(ins["q"][0]), obstacles=obs_grasp, other_spheres=osph)
    if not a_.get("success"):
        return {"success": False, "why": "start of the recorded retreat not plannable now: %s" % a_.get("status")}
    trav = joint_travel_deg(ep.q(side), a_["traj"]["q"])
    if trav > cap:
        return {"success": False, "why": "move to the start of the recorded retreat would travel %.0f deg (limit %.0f)" % (trav, cap)}
    pe = pl.fk(side=side, q=list(ins["q"][0])); pr = pl.fk(side=side, q=list(ins["q"][-1]))
    ax = np.asarray(pr["pos"], float) - np.asarray(pe["pos"], float); tool = _qmat(pr["quat"])[:, 2]
    cand = {"pos": list(pr["pos"]), "quat": list(pr["quat"]), "yaw": float(math.atan2(tool[1], tool[0])), "source": "placement memory (recorded release configuration FK)"}
    chk = _replay_checks(ep, side, o, ins, lift, out_, obs, osph)       # fixBuild3 follow-up: every replayed segment, current world
    if not chk["ok"]:
        return {"success": False, "why": "replayed %s fails the collision check against the current world: %s" % (chk["failed"], chk["status"]),
                "diag": {"replay_check": chk}}
    if chk.get("out_refused"):
        out_ = None
        _fallback("XARM-REPICK-OUT-PLANNED", "pick", "recorded slide_in reversed refused by the replay check (%s); insert and lift replayed, slide out planned" % chk["out_refused"][:80])
    cal = _cal(side)
    if cal:
        X = _xcal()
        cand.update(pos_station=X.apply(cal, cand["pos"]).tolist(), quat_station=X.quat_yaw(cand["quat"], cal["yaw_deg"]), yaw_station=cand["yaw"] + math.radians(cal["yaw_deg"]))
    return {"success": True, "cand": cand, "line": [list(pe["pos"]), list(pr["pos"])],
            "r": {"success": True, "approach": a_["traj"], "grasp": ins, "lift": lift, "taught_out": out_},
            "diag": {"approach_travel_deg": round(trav, 0), "insert_chord_mm": round(float(np.linalg.norm(ax)) * 1e3, 1),
                     "insert_points": len(ins["q"]), "lift_points": len(lift["q"]), "out_points": None if out_ is None else len(out_["q"]), "replay_check": chk,
                     "source": "teach-and-repeat: recorded %s / %s / %s reversed; cuRobo plan_cspace only to its start" % (
                         segs_a[0].get("phase"), lo_.get("phase"), None if si_ is None else "slide_in")}}


def _concat_traj(a, b):
    """Two joint trajectories as one (resampled to the smaller time step)."""
    dt = min(float(a["dt"]), float(b["dt"]))

    def rs_(t):
        Q = np.asarray(t["q"], float)
        if len(Q) < 2 or abs(float(t["dt"]) - dt) < 1e-9:
            return Q
        T = np.arange(len(Q)) * float(t["dt"]); Tn = np.arange(0.0, T[-1] + 1e-9, dt)
        return np.stack([np.interp(Tn, T, Q[:, j]) for j in range(Q.shape[1])], 1)
    A, B = rs_(a), rs_(b); n = min(A.shape[1], B.shape[1])
    return {"dt": dt, "q": np.vstack([A[:, :n], B[1:, :n] if len(B) > 1 else B[:, :n]]).round(6).tolist()}


def _ik_ranked_grasp(ep, side, g, approach, lift, obs_grasp, osph, accept):
    """F-SWING fix (cuRobo features): goalset IK over all candidates' approach poses ranked by joint travel from the current
    joints (planner op ik_rank), refusal over the travel cap, plan_cspace to the chosen approach configuration, then
    plan_grasp from that configuration (its goalset IK is seeded there, so it keeps the same branch). Returns a dict with
    success, r (approach = cspace move + plan_grasp approach, grasp, lift, goal_index), tries, fails, ranked."""
    cap = _refuse_cap(); q0 = ep.q(side).tolist()[:7]
    aps = [{"pos": (np.asarray(gk["pos"], float) - approach * _tool_axis(gk)).tolist(), "quat": list(gk["quat"])} for gk in g]
    rk = pl.call("ik_rank", side=side, q_now=q0, poses=aps, obstacles=obs_grasp, other_spheres=osph)
    per = rk.get("per_pose") or []
    out = {"success": False, "ranked": [{k_: v_ for k_, v_ in d.items() if k_ != "q"} for d in per], "cap_deg": cap, "tries": [], "fails": {},
           "n_candidates": len(g), "rank_weight": rk.get("rank_weight"), "status": rk.get("status") or rk.get("error")}

    def fail_(w_):
        out["fails"][w_[:80]] = out["fails"].get(w_[:80], 0) + 1
    if not per:
        out["why"] = "no collision-free IK for any approach pose (%s)" % str(rk.get("status") or rk.get("error"))[:80]; return out
    for d in per:
        k = int(d["index"]); gk = g[k]
        if float(d["travel_deg"]) > cap or float(d.get("j7_deg", 0.0)) > _refuse_cap7():
            fail_("approach IK over the travel cap"); continue
        ca = pl.plan_cspace(side=side, q_start=q0, q_goal=list(d["q"]), obstacles=obs_grasp, other_spheres=osph)
        if not ca.get("success"):
            fail_("approach cspace: %s" % ca.get("status")); continue
        tv = joint_travel_deg(q0, ca["traj"]["q"])
        if tv > cap:
            fail_("approach path over the travel cap"); continue
        rg = pl.plan_grasp(side=side, q_start=list(d["q"]), grasps=[gk], obstacles=obs_grasp, other_spheres=osph, approach=approach, lift=lift,
                           lift_axis="x", lift_sign=1.0, **_grasp_tol())
        if not rg.get("success"):
            fail_("plan_grasp from the ranked approach: %s" % (rg.get("status") or rg.get("error"))); continue
        r = {"success": True, "approach": _concat_traj(ca["traj"], rg["approach"]), "grasp": rg["grasp"], "lift": rg["lift"], "goal_index": k,
             "path_tol": rg.get("path_tol")}
        tv_all = joint_travel_deg(q0, r["approach"]["q"])
        if tv_all > cap:
            fail_("approach + plan_grasp approach over the travel cap"); continue
        if accept is not None:
            ok_, why_ = accept(r, gk)
            if not ok_:
                fail_(str(why_)); continue
        out["tries"].append({"cand": k, "sum_deg": round(tv_all, 0), "ik_travel_deg": d["travel_deg"], "source": "ik_rank + plan_cspace + plan_grasp"})
        out.update(success=True, r=r, chosen=k); return out
    out["why"] = "; ".join("%s x%d" % (k_, v_) for k_, v_ in out["fails"].items())[:240]
    return out


def _side_pick(ep, side, o, theta, lift, osph, approach=0.10, spread=(0, -10, 10, -20, 20), accept=None, z_frac=None, slot=False):
    """Side grasp with the tool axis along world yaw theta (+spread). `accept(r, g)` may veto a planned grasp before any
    motion (used to pre-check that the carry/slide after this grasp is plannable). Returns (candidate, None) or (None, err)."""
    if _SPLIT["mode"] == "place":           # F8: the grasp was made by pick; resume from it without moving
        st_ = _SPLIT["state"] or {}; caller = sys._getframe(1).f_code.co_name
        if st_.get("side") == side and (caller == "run_from_spout" or (abs(float(st_.get("theta", 99.0)) - float(theta)) < 0.05 and tuple(st_.get("spread") or ()) == tuple(spread))):
            return st_["cand"], None
        return None, "held grasp was made for another approach"
    h = o["dims"].get("h", 0.09)
    g = W.side_grasp_candidates(o, theta, spread_deg=spread, z_frac=z_frac if z_frac is not None else max(SPOUT_GRASP_FRAC, SIDE_TCP_MIN_M / h))
    if _CUPEST is not None:            # F8-8: station-frame targets -> this arm's FK frame (measured camera-arm calibration)
        g = [_cal_cand(side, c_) for c_ in g]
    obs = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + [W.object_box(x) for x in ep.sc["objects"] if x["id"] != o["id"]]
    # The target itself is an obstacle too: cuRobo's plan_grasp checks the free-space move to the approach pose against
    # the whole world and only lets the grasp-contact links (fingers) touch during insertion/lift. Leaving the cup out
    # let the free-space approach sweep through it (flow_v2: the paper cup was knocked over before the grasp).
    obs_grasp = obs + [W.object_box(o, name="grasp_target")]
    _SLOT_GEOM[0] = None; ep._slot_eval = None; cupb_ = W.object_box(o, name="cup_gap", pad=0.0) if slot else None

    def slot_geom_(qp, src_):
        try:
            g_ = _slot_limits(side, qp, obs, cupb_)
            return dict(g_, source=src_) if g_ else None
        except Exception as ex_:
            ep._slot_geom_error = "%s: %s" % (type(ex_).__name__, str(ex_)[:120])
            return None
    # cuRobo's goalset picks the grasp first and then fails if THAT grasp's approach pose is unreachable, so try the
    # candidates one at a time (closest to the requested axis first)
    r = None; why = "no candidate"
    # chain1 (opt-in knob FIX["approach_plans"], default 1 = previous behaviour): cuRobo sometimes returns an approach on a far
    # IK branch (base/elbow swing of 150-300 deg) that sweeps the arm through the cup or cannot be tracked. Plan the same
    # grasp several times and keep the plan with the least joint travel; collision checks and gates are the planner's own.
    n_try = max(1, int(_fx("approach_plans", 1))); ok_sum = float(_fx("approach_ok_sum_deg", 450.0)); tries = []; fails = {}
    staged = False; gd_stage = {}
    rp_ = getattr(ep, "_repick", None); rk_ = None; ep._taught_out = None
    if rp_ and getattr(ep, "_repick_rejected", None):
        return None, "placement-memory camera verification rejected; no stored insert attempted"
    if rp_ is not None and rp_.get("arm") == side and _CUPEST is not None:       # placement memory: stored configurations first
        rk_ = _repick_plans(ep, side, o, rp_, obs_grasp, obs, osph)
        if rk_.get("success") and accept is not None and rk_["r"].get("taught_out") is None:
            ok_a, why_a = accept(rk_["r"], rk_["cand"])
            if not ok_a:
                rk_ = dict(rk_, success=False, why="placement-memory grasp fails the follow-on check: %s" % why_a)
        ep._repick_result = dict(rk_, r=None)
        if rk_.get("success"):
            g = [rk_["cand"]]; r = dict(rk_["r"], goal_index=0); ep._taught_out = rk_["r"].get("taught_out")
        else:
            rk_ = None
    if slot and rp_ is not None and (rp_.get("retreat_path") or []):      # fixBuild3: limits from this slot's recorded slide-out
        rs_ = _rev_seg(rp_["retreat_path"][0])
        if rs_ is not None:
            _SLOT_GEOM[0] = slot_geom_(rs_["q"], "recorded slide-out of this slot (placement memory)")
    ikr_ = None
    if not rk_ and _fx("ik_rank_approach", True):
        # F-SWING: rank every candidate's approach pose by collision-checked IK joint travel from the current joints (one
        # cuRobo goalset IK), refuse those over the travel cap, then plan_cspace to the chosen configuration and cuRobo's
        # plan_grasp (straight insert + lift) from there. All before any motion.
        ikr_ = _ik_ranked_grasp(ep, side, g, approach, lift, obs_grasp, osph, accept)
        if ikr_.get("success"):
            r = ikr_["r"]; tries.extend(ikr_["tries"])
        else:
            for w_, c_ in (ikr_.get("fails") or {}).items():
                fails[("ik_rank: " + str(w_))[:80]] = c_
            _fallback("XARM-APPROACH-UNRANKED", "pick", "ranked-IK approach found no candidate (%s); per-candidate cuRobo plan_grasp, travel cap still enforced"
                      % str(ikr_.get("why"))[:160])
    for k, gk in enumerate([] if (rk_ or (ikr_ and ikr_.get("success"))) else g):
        best = None
        for t_ in range(n_try):
            r = pl.plan_grasp(side=side, q_start=ep.q(side).tolist(), grasps=[gk], obstacles=obs_grasp, other_spheres=osph, approach=approach, lift=lift, lift_axis="x", lift_sign=1.0, **_grasp_tol())   # tool +x is up
            if not r.get("success"):
                why = "plan side grasp: " + str(r.get("status") or r.get("error")); fails[why[:80]] = fails.get(why[:80], 0) + 1; continue
            if accept is not None:
                ok, why = accept(r, gk)
                if not ok:
                    fails[str(why)[:80]] = fails.get(str(why)[:80], 0) + 1
                    continue
            qa = np.asarray(r["approach"]["q"], float)[:, :7]; exc = np.degrees(np.abs(qa - qa[0]).max(0)); s_ = float(exc.sum())
            tries.append({"cand": k, "sum_deg": round(s_, 0), "max_deg": round(float(exc.max()), 0)})
            if best is None or s_ < best[0]:
                best = (s_, r)
            if n_try == 1 or s_ <= ok_sum:
                break
        if best is not None and n_try > 1 and best[0] > ok_sum and not staged:
            # e2ediag_8 repro (xarm_grasp_repro_2): every approach plan from the start pose swung 558-988 deg of joint travel (one
            # joint up to 356 deg); kept as least-bad, it either could not be tracked (joint 3 lagged 56.7 deg) or swept the empty
            # cup over before the insert. Reconfigure first through a collision-checked staging pose ABOVE the approach pose (same
            # tool orientation, away from the cup), slowed down, then plan the grasp again from there.
            stg = _stage_above(ep, side, gk, approach, obs_grasp, osph)
            staged = True; gd_stage.update(stg)
            if stg.get("ok"):
                best = None
                for t_ in range(n_try):
                    r = pl.plan_grasp(side=side, q_start=ep.q(side).tolist(), grasps=[gk], obstacles=obs_grasp, other_spheres=osph, approach=approach, lift=lift, lift_axis="x", lift_sign=1.0, **_grasp_tol())
                    if not r.get("success"):
                        why = "plan side grasp after staging: " + str(r.get("status") or r.get("error")); fails[why[:80]] = fails.get(why[:80], 0) + 1; continue
                    if accept is not None:
                        ok, why = accept(r, gk)
                        if not ok:
                            fails[str(why)[:80]] = fails.get(str(why)[:80], 0) + 1
                            continue
                    qa = np.asarray(r["approach"]["q"], float)[:, :7]; exc = np.degrees(np.abs(qa - qa[0]).max(0)); s_ = float(exc.sum())
                    tries.append({"cand": k, "sum_deg": round(s_, 0), "max_deg": round(float(exc.max()), 0), "after_staging": True})
                    if best is None or s_ < best[0]:
                        best = (s_, r)
                    if s_ <= ok_sum:
                        break
        if best is not None and n_try > 1 and best[0] > ok_sum:
            # never execute an approach that swings more than the limit near the cup (stricter than the earlier least-bad choice)
            why = "approach would swing %.0f deg of joint travel near the cup (limit %.0f deg)%s" % (
                best[0], ok_sum, (" even after staging" if gd_stage.get("ok") else " (staging pose not plannable)") if staged else "")
            fails[why[:80]] = fails.get(why[:80], 0) + 1; best = None
        if best is not None:
            r = best[1]; r["goal_index"] = k; break
        r = {"success": False}
    ep.approach_tries = tries
    if rk_:
        tries.append({"cand": 0, "sum_deg": rk_["diag"]["approach_travel_deg"], "source": "placement memory"})
    gd = {"fix": dict(FIX), "approach_plans": list(tries), "repick": None if getattr(ep, "_repick_result", None) is None else {k__: v__ for k__, v__ in ep._repick_result.items() if k__ not in ("r",)}, "plan_failures": dict(fails), "theta_deg": round(math.degrees(theta), 2),
          "spread_deg": list(spread), "approach_m": approach, "lift_m": lift, "n_candidates": len(g),
          "cup_in_tool_source": "robot estimate (perceived cup before the grasp; in-hand estimate after)",
          "staging": gd_stage or None, "approach_limit_deg": ok_sum, "calibration": _cal_summary(side),
          "ik_rank": None if ikr_ is None else {k__: v__ for k__, v__ in ikr_.items() if k__ not in ("r",)},
          "travel_cap_deg": float(_fx("travel_cap_deg", TRAVEL_CAP_DEG)), "swing_policy": _swing_policy()}
    ep.grasp_diag = gd
    if not r or not r.get("success"):
        gd["failure"] = str(why)[:200]
        return None, why
    k_ = int(r.get("goal_index", 0)); gc = g[k_]
    gd["candidate"] = {"index": k_, "yaw_deg": round(math.degrees(gc["yaw"]), 2), "yaw_from_theta_deg": round(math.degrees(gc["yaw"] - theta), 2),
                       "tcp": [round(float(v), 4) for v in gc["pos"]], "tcp_above_cup_base_mm": round((float(gc["pos"][2]) - float(o["pos"][2])) * 1e3, 1),
                       "tcp_station": None if "pos_station" not in gc else [round(float(v), 4) for v in gc["pos_station"]]}
    gd["finger_before_approach_rad"] = _finger(ep, side)
    pre = None; tries_c = []; n_re = int(_fx("grasp_recentre_tries", 2)); mon = None
    for att_ in range(n_re + 1):
        ep.phase = "approach"; ep.follow(side, r["approach"], C.GRIPPER_OPEN)
        gd["finger_after_approach_rad"] = _finger(ep, side); gd["cup_in_tool_after_approach_mm"] = _cup_in_tool(ep, side)
        pre = _hook("before_insert", ep, side, o)          # primitive mode: re-perceive the cup before the fingers go round it
        if pre is not None:
            gd["before_insert_check"] = pre
            if not rk_ and not pre.get("ok", True):
                return None, pre.get("why") or "cup not where it was perceived before the insert"
        if rk_ and att_ == 0:          # placement-memory re-pick: camera check at the pre-grasp pose against the stored pose
            vchk = _repick_verify(pre, rp_)
            gd["repick_camera_check"] = vchk
            if not vchk["verified"]:
                if vchk.get("moved"):
                    vchk["seen_xy"] = pre["seen_xy"]; vchk["rim_z"] = pre["rim_z"]
                ep._repick_rejected = vchk
                return None, "placement-memory camera verification rejected (%s)" % vchk.get("why")
        if slot and _SLOT_GEOM[0] is None:
            _SLOT_GEOM[0] = slot_geom_(r["grasp"]["q"], "planned insert")
        if slot:
            gd["slot_limits"] = None if _SLOT_GEOM[0] is None else {k__: v__ for k__, v__ in _SLOT_GEOM[0].items() if k__ not in ("planned_m", "exec_m")}
        if rk_ and att_ == 0:
            ins = {"ok": True, "traj": r["grasp"], "line": rk_["line"], "ref_q": r["grasp"]["q"], "source": "placement memory: recorded retreat reversed (teach-and-repeat)"}
        else:
            ins = _straight_insert(ep, side, r, gc, obs_grasp, osph) if _CUPEST is not None else {"ok": True, "traj": r["grasp"], "source": "planner grasp segment (lab mode)"}
        gd["insert"] = {k__: v__ for k__, v__ in ins.items() if k__ not in ("traj", "lift", "ref_q")}
        if not ins.get("ok"):
            return None, ins["why"]
        # fixBuild1 60001: the planned insert was straight within 5 mm but drifted 10.2 mm when executed: joints 1/3/6 ran at 45-61
        # deg/s for a 10 cm/s reach-in and joint 1 lagged 1.3 deg (~27 ms). Slow only the insert (time dilation of the planned
        # segment, FIX insert_slowdown); the 10 mm guard is unchanged.
        isl_ = float(_fx("insert_slowdown", 1.0) or 1.0)
        if isl_ != 1.0:
            ins = dict(ins, traj=dict(ins["traj"], dt=float(ins["traj"]["dt"]) * isl_)); gd["insert"]["slowdown"] = isl_
        # fixBuild3x (3w 60001, right-arm tray pick: the insert was planned straight within 0.8 mm but left its line by 10.5 mm
        # (limit 10) at 17/32 and the pick stopped; 3r 60001 passed the same insert at 8.9 mm). Joint 1 started settled (-0.01 deg) and
        # itself moved at <= 3.3 deg/s, yet its error grew to 0.98 deg (~9 mm at this reach) while joints 4 and 6 ran at 13.5 and
        # 11.1 deg/s: the reaction of the faster wrist joints on joint 1. Time-scale the insert so no joint exceeds
        # INSERT_SPEED_DEG_S (here x3.4: speeds /3.4, accelerations /11). Labelled event insert_slow; the 10 mm guard is unchanged.
        sp_ = _insert_speed_cap(ins["traj"])
        if sp_["time_scale"] > 1.0:
            ins = dict(ins, traj=dict(ins["traj"], dt=float(ins["traj"]["dt"]) * sp_["time_scale"]))
        gd["insert"]["speed_cap"] = sp_
        ep.phase = "insert"; mon = None
        if _CUPEST is not None:
            tol_x = float(_SLOT_GEOM[0]["exec_m"]) if (slot and _SLOT_GEOM[0]) else float(_fx("insert_track_tol_m", 0.010))
            mon = _follow_line(ep, side, ins["traj"], C.GRIPPER_OPEN, ins["line"], tol_x, probe=slot, ref_q=ins.get("ref_q"),
                               world={"obstacles": obs_grasp, "osph": osph})
            gd["insert"]["executed"] = {k__: v__ for k__, v__ in mon.items() if k__ not in ("done_q", "probe_eval", "cmd_q", "final_correction_rad")}
            if slot:
                ep._slot_eval = {"insert": mon.get("probe_eval"), "insert_max_off_line_mm": mon.get("max_off_line_mm")}
                gd["slot_cost"] = {"execution_off_line_mm": mon.get("max_off_line_mm"), "exec_stop_mm": round(tol_x * 1e3, 1), "contact_during_insert": mon.get("probe"),
                                   "camera_before": "before_insert_check (seen_xy, rim_z)", "camera_at_close": "centring (along/across mm)",
                                   "camera_after": "cup_estimate_events reobserve_after_slide_out (estimate_minus_seen_mm)"}
            if not mon["ok"]:
                if (mon.get("error_correction") or {}).get("applied"):          # fixBuild3aa: commanded path reversed, checked from the measured stop
                    bo_ = _back_out_checked(ep, side, mon["done_q"], ins["traj"]["dt"], {"obstacles": obs_grasp, "osph": osph}); gd["insert"]["back_out"] = bo_
                    if not bo_.get("ok"):
                        return None, "%s (insert stopped: %s; the arm stays at the stop pose)" % (bo_.get("why"), mon["why"])
                    return None, mon["why"]
                _back_out(ep, side, mon["done_q"], ins["traj"]["dt"])
                return None, mon["why"]
        else:
            ep.follow(side, ins["traj"], C.GRIPPER_OPEN)
        if ins.get("lift") is not None:
            r = dict(r, lift=ins["lift"])
        gd["finger_after_insert_rad"] = _finger(ep, side); gd["cup_in_tool_before_close_mm"] = _cup_in_tool(ep, side)
        if not (_CUPEST is not None or pre is not None):
            break
        ctr = _centre_check(ep, side, gc, pre, o, obs_grasp, osph, command_space=bool(rk_))      # fixBuild3ab: replayed re-pick in command space
        tries_c.append(ctr); gd["centring"] = ctr; gd["centring_attempts"] = list(tries_c)
        if ctr.get("ok"):
            break
        if rk_:
            if ctr.get("outcome") == RECENTRE_REFUSED:        # fixBuild3ab: no unchecked motion after a refused re-centre
                mon = dict(mon or {}, force_checked_back_out=True)
            bo_ = _insert_back(ep, side, ins, mon, {"obstacles": obs_grasp, "osph": osph})
            if bo_ is not None and not bo_.get("ok"):
                gd["insert"]["back_out"] = bo_
                return None, "%s (stored grasp failed centring: %s; the arm stays at the insert end)" % (bo_.get("why"), ctr.get("why"))
            return None, "stored grasp failed centring: %s" % ctr.get("why")
        # off-centre (e2ediag_8 no-baseline diagnostic: 7.7 mm along, re-centre move not plannable): back out along the insert to
        # the approach pose (fingers clear of the cup), shift the grasp target by the measured offset and approach again
        bo_ = _insert_back(ep, side, ins, mon, {"obstacles": obs_grasp, "osph": osph})        # fixBuild3aa: corrected path, checked
        if bo_ is not None and not bo_.get("ok"):
            gd["insert"]["back_out"] = bo_
            return None, "%s (%s; the arm stays at the insert end)" % (bo_.get("why"), ctr["why"])
        if att_ >= n_re or ctr.get("along_axis_mm") is None:
            return None, ctr["why"] + " (after %d re-approach%s)" % (att_, "" if att_ == 1 else "es")
        ax_ = _tool_axis(gc)[:2]; la_ = np.array([-ax_[1], ax_[0]])
        sh_ = (float(ctr["along_axis_mm"]) * ax_ + float(ctr["across_axis_mm"]) * la_) / 1e3          # station frame
        shf_ = _xcal().rotate_vec(_cal(side), np.r_[sh_, 0.0], inv=True)                                  # -> FK frame
        gc = dict(gc, pos=[float(gc["pos"][0]) + shf_[0], float(gc["pos"][1]) + shf_[1], float(gc["pos"][2])])
        if "pos_station" in gc:
            gc["pos_station"] = [float(gc["pos_station"][0]) + sh_[0], float(gc["pos_station"][1]) + sh_[1], float(gc["pos_station"][2])]
        r2 = pl.plan_grasp(side=side, q_start=ep.q(side).tolist(), grasps=[gc], obstacles=obs_grasp, other_spheres=osph, approach=approach, lift=lift, lift_axis="x", lift_sign=1.0, **_grasp_tol())
        if not r2.get("success"):
            return None, ctr["why"] + "; re-approach to the corrected target not plannable: %s" % str(r2.get("status") or r2.get("error"))[:80]
        qa2 = np.asarray(r2["approach"]["q"], float)[:, :7]; s2 = float(np.degrees(np.abs(qa2 - qa2[0]).max(0)).sum())
        tries_c[-1] = dict(ctr, reapproach={"shift_mm": [round(float(v) * 1e3, 1) for v in sh_], "approach_travel_deg": round(s2, 0)})
        if s2 > ok_sum:
            return None, ctr["why"] + "; re-approach would swing %.0f deg (limit %.0f)" % (s2, ok_sum)
        r = dict(r2, goal_index=r.get("goal_index", 0)); g[int(r["goal_index"])] = gc
    # gentler close (FIX grip_close_rate, rad/s; default 0.9 = ep.grip default): the empty 16 g cup was squeezed out of an
    # off-centre close (788-spot control); a slower ramp lets the force-limited close (squeeze) stop at the first contact
    ep.phase = "close"; ep.grip(side, C.GRIPPER_CLOSED, _fx("close_s", 1.0) * 0.9 / float(_fx("grip_close_rate", 0.9)), squeeze=_fx("grip_squeeze", 0.06), rate=float(_fx("grip_close_rate", 0.9)))
    gd["finger_after_ramp_rad"] = _finger(ep, side)
    if _fx("grip_until_settled"):
        gd["settle"] = ep.grip_settle(side, C.GRIPPER_CLOSED, squeeze=_fx("grip_squeeze", 0.06), hold_margin=_fx("grip_hold_margin", 0.10))
    gd["finger_before_lift_rad"] = _finger(ep, side); gd["cup_in_tool_after_close_mm"] = _cup_in_tool(ep, side); gd["cup_tilt_after_close_deg"] = _cup_tilt(ep)
    _tz_close = float(_tcp(ep, side)[0][2])          # fixBuild3r: grasp height as closed, for the upright-in-hand checks
    gd["grasp_height"] = {"tcp_above_cup_base_mm": round((_tz_close - float(o["pos"][2])) * 1e3, 1),
                          "planned_mm": (gd.get("candidate") or {}).get("tcp_above_cup_base_mm"),
                          "source": "TCP at close (joint FK) minus perceived cup base"}
    # chain1 (opt-in FIX["lift_slowdown"]): with a full cup the shoulder joint lagged the lift by 5-6 deg (chain7, right arm,
    # 50 mm in 0.5 s) and the hand swung back 18 mm, dragging the cup off-centre; stretch the lift's time step instead
    lift_traj = r["lift"] if not _fx("lift_slowdown") else dict(r["lift"], dt=r["lift"]["dt"] * float(_fx("lift_slowdown")))
    # fixBuild3ae (60021 and 60029 on e306098, slot re-pick): the 3aa correction held the measured arm on the planned insert (command
    # 0.74-0.80 deg above it on J2, ~7 mm), but the lift was commanded as planned, from the UNcorrected insert end: its first command
    # dropped 6.3 mm, the arm pushed the held cup onto the drip tray, and the 20 mm lift raised it only 13.6 mm (camera 9.3 / 11.4 mm,
    # needs 12): 'grasp not verified'. Carry the insert's final correction (constant, J1-2 only, inside the 3aa screen) through the
    # lift, when no re-centre moved the arm after the insert. The shifted lift is checked from the measured joints (arm and gripper,
    # target cup exempt as in the insert); the held cup is not in that check: the measured arm follows the planned lift, which was
    # planned with the cup attached. Not certified -> the lift as planned (old behaviour). FIX lift_carry_correction=0 = old lift.
    lc_ = {"event": "lift_carry_correction", "applied": False}
    cc_ = mon.get("final_correction_rad") if (isinstance(mon, dict) and mon.get("ok")) else None
    if cc_ is not None and _fx("lift_carry_correction", 1):
        rc_ = (gd.get("centring") or {}).get("recentre")
        if isinstance(rc_, dict) and rc_.get("ok"):
            lc_["why"] = "a re-centre moved the arm after the insert: lift as planned"
        elif float(np.abs(np.asarray(cc_, float)).max()) > 0.0:
            # fixBuild3af (agentic run 10 0008 on c801970): the fully shifted lift was refused (cuRobo: 3 of 20 samples, first at 17,
            # i.e. the top of the lift; the planned lift already passes 12 mm (padded) from the portafilter handle with the gripper),
            # so the lift ran as planned and the cup rose too little again. Taper: the first lift command keeps the full insert
            # correction (no drop), the correction then shrinks linearly to end_fraction of it at the lift end. Largest certified
            # end_fraction of (1, 0.75, 0.5, 0.25, 0) wins, each checked from the measured joints as before (arm and gripper, target cup
            # exempt). Expected measured rise = lift - (1 - end_fraction) x the TCP shift of the correction at the lift end (the arm is
            # assumed to keep the same sag as at the insert end). None certified -> the lift as planned.
            qm_ = np.asarray(ep.q(side), float)[:7]; c7_ = np.asarray(cc_, float)[:7]; q0L_ = np.asarray(lift_traj["q"], float)
            qe_ = q0L_[-1, :7]
            sag_mm_ = float(np.linalg.norm(np.asarray(pl.fk(side=side, q=list(map(float, qe_ + c7_)))["pos"], float)
                                           - np.asarray(pl.fk(side=side, q=list(map(float, qe_)))["pos"], float)) * 1e3)
            lift_mm_ = float(np.linalg.norm(np.asarray(pl.fk(side=side, q=list(map(float, qe_)))["pos"], float)
                                            - np.asarray(pl.fk(side=side, q=list(map(float, q0L_[0, :7])))["pos"], float)) * 1e3)
            lc_.update(correction_deg=np.degrees(c7_).round(2).tolist(), correction_tcp_mm=round(sag_mm_, 2), planned_lift_mm=round(lift_mm_, 2), tried=[])
            for al_ in (1.0, 0.75, 0.5, 0.25, 0.0):
                w_ = np.linspace(1.0, al_, len(q0L_))[:, None]
                qL_ = q0L_.copy(); qL_[:, :7] = qL_[:, :7] + w_ * c7_
                ck_ = pl.check_path(side=side, q_path=[qm_.tolist()] + [list(map(float, x[:7])) for x in qL_], obstacles=_corr_obs({"obstacles": obs_grasp}),
                                    other_spheres=osph, check_gripper=True)
                gg_ = ((ck_.get("gate") or {}).get("gripper") or {}) if isinstance(ck_.get("gate"), dict) else {}
                lc_["tried"].append({"end_fraction": al_, "ok": bool(ck_.get("success")), "status": str(ck_.get("status"))[:100],
                                     "curobo_first_infeasible": ck_.get("curobo_first_infeasible"), "samples": ck_.get("samples"),
                                     "gripper_obstacle": gg_.get("obstacle"), "gripper_min_mm": gg_.get("min_mm"),
                                     "gripper_unpadded_obstacle": gg_.get("unpadded_obstacle"), "gripper_unpadded_min_mm": gg_.get("unpadded_min_mm"),
                                     "expected_measured_rise_mm": round(lift_mm_ - (1.0 - al_) * sag_mm_, 1)})
                if ck_.get("success"):
                    lift_traj = dict(lift_traj, q=qL_.tolist())
                    lc_.update(applied=True, end_fraction=al_, expected_measured_rise_mm=round(lift_mm_ - (1.0 - al_) * sag_mm_, 1))
                    lc_["check_from_measured"] = {"ok": True, "status": str(ck_.get("status"))[:120]}
                    break
            if not lc_["applied"]:
                lc_["check_from_measured"] = {"ok": False, "status": lc_["tried"][0]["status"]}
                lc_["expected_measured_rise_mm"] = round(lift_mm_ - sag_mm_, 1)
                lc_["why"] = "no tapered lift certified from the measured joints (end fractions 1 to 0): lift as planned"
        else:
            lc_["why"] = "no correction at the insert end"
    elif cc_ is None:
        lc_["why"] = "no insert correction to carry"
    gd["lift_carry_correction"] = lc_
    ep.phase = "lift"; ep.follow(side, lift_traj, C.GRIPPER_CLOSED); ep.step(30)
    if slot and _EVAL_BP[0] is not None and getattr(ep, "obj_path", None):        # evaluation only: cup tilt after the lift
        try:
            from crossbot.datagen import spawn_height as _SH
            ep._slot_eval = dict(ep._slot_eval or {}, cup_tilt_after_lift_deg=round(float(_SH.tilt_deg(_EVAL_BP[0](ep.obj_path)["quat"])), 2))
        except Exception:
            pass
    gd["finger_after_lift_rad"] = _finger(ep, side); gd["cup_in_tool_after_lift_mm"] = _cup_in_tool(ep, side); gd["cup_tilt_after_lift_deg"] = _cup_tilt(ep)
    if _CUPEST is not None:      # primitive mode: held check from the fingers (encoder stop or grip effort over the free-close baseline), not the simulated cup
        contact_, cd_ = _grip_contact(ep, side)
        gd["held_check"] = dict(cd_, source="finger encoder + grip effort after lift", finger_after_lift_rad=gd["finger_after_lift_rad"])
        if not contact_:
            return None, "grasp slipped (fingers closed to %.3f rad after the lift, grip effort %s, free-close baseline %s: no contact)" % (
                gd["finger_after_lift_rad"], cd_.get("effort"), cd_.get("baseline_effort"))
    else:
        rise = T.body_pose(ep.obj_path)["pos"][2] - o["pos"][2]
        if rise < 0.6 * lift:
            return None, f"grasp slipped (object rose {rise*1000:.0f} mm of {lift*1000:.0f})"
    if _SPLIT["mode"] == "pick":
        _SPLIT["state"] = {"side": side, "theta": float(theta), "spread": tuple(spread), "cand": _cal_station(g[r["goal_index"]]), "grasp_diag": gd}
    return _cal_station(g[r["goal_index"]]), None


def _repick_verify(pre, rp):
    """Positive RGB-D verification; a hidden cup is not considered unchanged. Upright-cylinder fit supplies rim height,
    not yaw or a calibrated normal, so the 5 mm rim/xy rule is not an angular measurement."""
    st = (rp or {}).get("cup_after_release") or {}
    sx = st.get("xyz"); rim_s = st.get("rim_z")
    if not pre or not pre.get("seen_xy") or sx is None or rim_s is None or pre.get("rim_z") is None:
        return {"verified": False, "moved": False, "fallback": "XARM-REPICK-UNVERIFIED",
                "why": "missing fresh RGB-D cup geometry or camera-measured post-release reference"}
    d_xy = float(np.linalg.norm(np.subtract(pre["seen_xy"], sx[:2])))
    d_rim = float(pre["rim_z"]) - float(rim_s)
    moved = math.hypot(d_xy, d_rim) > REPICK_TOL_M
    return {"verified": not moved, "moved": moved, "d_xy_mm": round(d_xy * 1e3, 1), "rim_delta_mm": round(d_rim * 1e3, 1),
            "tol_mm": REPICK_TOL_M * 1e3, "orientation": "not directly observed; upright fit and rim-height proxy",
            "why": "cup xy shift %.1f mm; rim-height change %.1f mm" % (d_xy * 1e3, d_rim * 1e3)}


PRE_INSERT_SHIFT_M = 0.012       # cup seen this far from where it was perceived before the insert: moved
PRE_INSERT_RIM_DROP_M = 0.015    # top this much lower than an upright cup of the measured height: tipped
UPRIGHT_RIM_TOL_M = 0.015        # held cup: seen rim height above the tool axis vs expected from the grasp height


def _grasp_above_base_mm(gd):
    """fixBuild3r (3q 60036): grasp height above the cup base for the upright-in-hand checks. Uses the height MEASURED at the close
    (TCP from joint FK minus the perceived cup base) when recorded; the planned candidate height only as a fallback. The re-pick
    from placement memory (recorded retreat reversed) closed about 13 mm below the planned slot grasp (62.4 mm planned, 49.2 mm at
    the close), so the held cup was refused as not upright (rim 53.2 mm above the tool, 38.0 expected) while its tilt was 1.1 deg.
    Returns (mm or None, source)."""
    gd = gd or {}; gh = gd.get("grasp_height") or {}
    if gh.get("tcp_above_cup_base_mm") is not None:
        return float(gh["tcp_above_cup_base_mm"]), "measured at close (TCP joint FK minus perceived cup base)"
    gc = gd.get("candidate") or {}
    if gc.get("tcp_above_cup_base_mm") is not None:
        return float(gc["tcp_above_cup_base_mm"]), "planned grasp candidate"
    return None, None
# ------------------------------------------------------------------ F8-8 camera-arm calibration (bird-eye + wrist cameras)
CALIB = {}          # side -> crossbot.robots.xarm.calibration.solve_arm result (+ "applied", "refuse")
CALIB_INFO = {}     # station-level summary (bird-eye tags, when, views, errors)
WRIST_MOUNT = {}    # side -> (camera optical origin in the gripper base, camera rotation in the gripper base): declared mount, read once at rest
CALIB_TAGS = (0, 1, 2, 3)    # 3 = tray corner tag: usable because the bird-eye and wrist views are seconds apart at station start (nothing moves it)
CALIB_LOOK_H_M = 0.30        # wrist colour camera this far above the tag for a calibration view
CALIB_REACH_M = 0.62         # tags farther than this (horizontal) from the arm base are not viewed by that arm
CALIB_VIEWS = 3              # views per arm


def _xcal():
    from crossbot.robots.xarm import calibration as XCAL
    return XCAL


def _cal(side):
    c_ = CALIB.get(side)
    return c_ if (c_ and c_.get("ok") and c_.get("applied")) else None


def _cal_point(side, p_):
    return _xcal().apply(_cal(side), p_)


def _cal_inv(side, p_):
    return _xcal().inverse(_cal(side), p_)


def _cal_T(side, T_):
    return _xcal().apply_T(_cal(side), T_)


def _cal_cand(side, c_):
    """Grasp candidate (station frame) -> the FK-frame goal the planner needs; the station values are kept."""
    cal = _cal(side)
    if not cal:
        return c_
    X = _xcal()
    return dict(c_, pos=X.inverse(cal, c_["pos"]).tolist(), quat=X.quat_yaw(c_["quat"], -cal["yaw_deg"]), yaw=float(c_["yaw"]) - math.radians(cal["yaw_deg"]),
                pos_station=list(c_["pos"]), quat_station=list(c_["quat"]), yaw_station=float(c_["yaw"]))


def _cal_station(c_):
    """Back to the station-frame candidate (what callers use for the carry/place geometry)."""
    if not c_ or "pos_station" not in c_:
        return c_
    return dict(c_, pos=list(c_["pos_station"]), quat=list(c_["quat_station"]), yaw=float(c_["yaw_station"]))


def _cal_summary(side):
    c_ = CALIB.get(side)
    if not c_:
        return {"source": "declared interface fact (no camera calibration measured)", "applied": False}
    keys = ("ok", "applied", "refuse", "yaw_deg", "t_m", "residual_rms_m", "residual_max_m", "n_points", "n_views", "raw_offset_mean_mm", "why")
    return dict({k: c_.get(k) for k in keys if k in c_}, source="measured at station start: bird-eye tags vs wrist camera (joint FK x declared mount)")


def _cal_refuse(side):
    c_ = CALIB.get(side)
    if c_ and c_.get("refuse"):
        return "camera-arm calibration residual %.1f mm for the %s arm exceeds calib_max_residual_m %.1f mm: not picking" % (
            float(c_["residual_rms_m"]) * 1e3, side, float(_fx("calib_max_residual_m", 0.006)) * 1e3)
    return None


def _wrist_T(ep, side, calibrated=True):
    """Wrist colour-camera pose from the gripper link (joint state) x the declared mount; calibrated -> in the bird-eye frame."""
    off_, Rm_ = WRIST_MOUNT[side]; _, q2, gb2 = ep.ctl[side].tcp_pose(); R2 = _qmat(q2)
    T_ = np.eye(4); T_[:3, :3] = R2 @ Rm_; T_[:3, 3] = np.asarray(gb2, float) + R2 @ off_
    return _cal_T(side, T_) if calibrated else T_


def _capture_wrist_mounts(ep):
    for s_ in sorted(ep.ctl):
        if s_ in WRIST_MOUNT or f"{s_}_wrist" not in rigs:
            continue
        _, q_, gbp_ = ep.ctl[s_].tcp_pose(); Rg_ = _qmat(q_); Tc0_ = T_of(f"{rigs[f'{s_}_wrist'].path}/color", True)
        WRIST_MOUNT[s_] = (Rg_.T @ (Tc0_[:3, 3] - np.asarray(gbp_, float)), Rg_.T @ Tc0_[:3, :3])


def calibrate_station(ep, obstacles, save_dir=None, objects=()):
    """F8-8: the bird-eye camera solves the fixed tags (2 beside the coaster, 0/1 on the machine top); each arm moves its wrist
    camera to up to CALIB_VIEWS collision-checked poses above the tags it can reach and solves them through its joint FK; a 2D
    rigid fit about the arm base gives that arm's correction and residual (crossbot.robots.xarm.calibration.solve_arm).
    Existing tags only. The simulator's camera pose is recorded for scoring only (evaluation_only)."""
    from crossbot.perception import fiducials as FID
    X = _xcal(); _capture_wrist_mounts(ep)
    info = {"at_k": int(ep.k), "tags": list(CALIB_TAGS), "source": "bird-eye tags (declared bird-eye mount) vs each wrist camera (joint FK x declared camera mount)"}
    fr_be = rig_frame("bird_eye", ep=ep)
    be = {d_["id"]: d_ for d_ in FID.plane_detect(fr_be["rgb"], fr_be["K"], fr_be["T_world_cam"], geo, ep.sc) if d_["id"] in CALIB_TAGS}
    info["bird_eye"] = {str(i_): {"xyz": [round(float(v), 4) for v in d_["T_world_tag"][:3, 3]], "yaw_deg": round(math.degrees(math.atan2(d_["T_world_tag"][1, 0], d_["T_world_tag"][0, 0])), 2),
                                  "reproj_px": round(d_["reproj_px"], 3), "side_px": round(d_["side_px"], 1)} for i_, d_ in be.items()}
    sizes = {t_["id"]: t_["size"] for t_ in FID.TAGS}; evalo = {}
    if not be:
        info["why"] = "bird-eye camera saw none of tags %s" % (list(CALIB_TAGS),); CALIB_INFO.update(info, done=True); return info
    for side in sorted(ep.ctl):
        base = np.asarray(geo["arm_bases"][side], float)[:2]; other = "right" if side == "left" else "left"
        osph = pl.spheres(side=other, q=ep.q(other).tolist()); off_, _ = WRIST_MOUNT[side]
        tg_ = sorted([(i_, d_) for i_, d_ in be.items() if float(np.linalg.norm(d_["T_world_tag"][:2, 3] - base)) <= CALIB_REACH_M],
                     key=lambda it: float(np.linalg.norm(it[1]["T_world_tag"][:2, 3] - base)))
        views, tried = [], []
        for i_, d_ in tg_:
            tgt = np.asarray(d_["T_world_tag"][:3, 3], float); rad = math.atan2(tgt[1] - base[1], tgt[0] - base[0]); n_here = 0
            for dy in (0, 40, -40, 80, -80):
                if len(views) >= CALIB_VIEWS or n_here >= 2:
                    break
                yaw = rad + math.radians(dy); qd = W.down_quat(yaw); R_ = _qmat(qd); cam = R_ @ off_
                h_ = LOOK_H_M if i_ in (0, 1) else CALIB_LOOK_H_M          # machine-top tags: the validated look_machine height
                gb = np.array([tgt[0] - cam[0], tgt[1] - cam[1], tgt[2] + h_ - cam[2]]); tcp_g = gb + R_ @ np.asarray(scene.TCP_IN_GRIPPER_BASE, float)
                r_ = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": tcp_g.tolist(), "quat": [float(v) for v in qd]}, obstacles=obstacles, other_spheres=osph)
                if not r_.get("success"):
                    tried.append({"tag": i_, "dyaw": dy, "ok": False}); continue
                qa_ = np.asarray(r_["traj"]["q"], float)[:, :7]; tv_ = float(np.degrees(np.abs(qa_ - qa_[0]).max(0)).sum())
                if tv_ > float(_fx("approach_ok_sum_deg", 450.0)):
                    tried.append({"tag": i_, "dyaw": dy, "ok": False, "travel_deg": round(tv_, 0)}); continue
                ep.phase = "calibrate"; ep.follow(side, r_["traj"], C.GRIPPER_OPEN); ep.step(int(0.3 * PHYS_HZ))
                fr_ = rig_frame(f"{side}_wrist", ep=ep); T_fk = _wrist_T(ep, side, calibrated=False)
                dets = [x_ for x_ in FID.plane_detect(fr_["rgb"], fr_["K"], T_fk, geo, ep.sc) if x_["id"] in CALIB_TAGS]
                nm = "%s_tag%d_dyaw%d" % (side, i_, dy); views.append({"name": nm, "T_fk_cam": T_fk, "dets": dets}); n_here += 1
                tried.append({"tag": i_, "dyaw": dy, "ok": True, "travel_deg": round(tv_, 0), "seen": [x_["id"] for x_ in dets]})
                Tu_ = fr_.get("T_world_cam_usd", fr_["T_world_cam"]); evalo[nm] = {"sim_camera_vs_fk_mm": round(float(np.linalg.norm(np.asarray(Tu_)[:3, 3] - T_fk[:3, 3])) * 1e3, 2)}
                if save_dir:
                    try:
                        os.makedirs(save_dir, exist_ok=True)
                        np.savez_compressed(os.path.join(save_dir, nm + ".npz"), rgb=np.asarray(fr_["rgb"])[..., :3], K=np.asarray(fr_["K"]), T_fk_cam=T_fk, T_world_cam_sim=np.asarray(Tu_))
                    except Exception as ex_:
                        evalo[nm]["save_error"] = str(ex_)[:100]
        if views:
            try:
                return_home(ep, side, list(objects))
            except Exception as ex_:
                tried.append({"return_home_error": str(ex_)[:100]})
        res = X.solve_arm({i_: d_["T_world_tag"] for i_, d_ in be.items()}, views, sizes, base) if views else {"ok": False, "why": "no plannable calibration view"}
        if res.get("ok"):
            lim = float(_fx("calib_max_residual_m", 0.006))
            res.update(applied=True, refuse=bool(res["residual_rms_m"] > lim), limit_m=lim)
        res["tried"] = tried; CALIB[side] = res
    if save_dir:
        try:
            os.makedirs(save_dir, exist_ok=True)
            np.savez_compressed(os.path.join(save_dir, "bird_eye.npz"), rgb=np.asarray(fr_be["rgb"])[..., :3], K=np.asarray(fr_be["K"]), T_world_cam=np.asarray(fr_be["T_world_cam"]))
        except Exception:
            pass
    info["arms"] = {s_: _cal_summary(s_) for s_ in CALIB}; info["evaluation_only"] = evalo
    CALIB_INFO.update(info, done=True)
    return info


def _straight_insert(ep, side, r, gc, obs, osph):
    """The insert as a straight Cartesian move along the approach axis with the tool orientation held (primitive mode).
    confirm-after run 1 (auto-arm pick after staging): the executed insert left the straight line by 84 mm (143 mm sideways,
    10 mm up) and the right finger hit the cup; a trailing (lagging) arm cuts inside a straight command, it cannot swing out
    of it, so the COMMANDED insert was curved, and the planner had the finger links' collisions off for the insert, so the
    cup did not stop it. Uses the planner's grasp segment only when its FK path is measured straight (FIX insert_path_tol_m /
    insert_path_tol_deg), else plans a straight waypoint segment from the arm's actual pose; neither straight -> refused."""
    tol_m = float(_SLOT_GEOM[0]["planned_m"]) if _SLOT_GEOM[0] else float(_fx("insert_path_tol_m", 0.005)); tol_deg = float(_fx("insert_path_tol_deg", 3.0))
    t0_, _ = _tcp(ep, side); a_ = np.asarray(t0_, float); b_ = np.asarray(gc["pos"], float)
    out = {"tol_mm": round(tol_m * 1e3, 1), "tol_deg": tol_deg, "line": [a_.round(4).tolist(), b_.round(4).tolist()]}

    def straight(sh_):
        return bool(sh_) and "error" not in sh_ and sh_["max_off_line_mm"] <= tol_m * 1e3 and sh_["max_tool_axis_yaw_change_deg"] <= tol_deg
    sh0 = _segment_shape(side, r.get("grasp")); out["planner_segment"] = sh0
    # fixBuild3q (3p 60001, 3j 60021: planned slot inserts bowed 10.4 mm, accepted under the 15 mm slot limit, and the arm's tracking
    # added ~5 mm, so execution stopped at 15.2-15.6 mm): a planned segment may use only the 5 mm straight tolerance; a more bowed
    # one is first replaced by cuRobo's straight waypoint segment at 5 mm, and kept (within the slot limit) only when that fails.
    tol_t = min(tol_m, float(_fx("insert_path_tol_m", 0.005)))
    if straight(sh0) and sh0["max_off_line_mm"] <= tol_t * 1e3 + 1e-6:
        out.update(ok=True, traj=r["grasp"], source="planner grasp segment (FK path measured straight)"); return out
    rw = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": b_.tolist(), "quat": list(gc["quat"])}], obstacles=obs,
                           other_spheres=osph, disable_contact=True, path_tol=(tol_t, math.radians(tol_deg)), final_tol=(0.003, math.radians(2.0)))
    sh_t = _segment_shape(side, rw["traj"]) if rw.get("success") else None
    if straight(sh0) and not (sh_t is not None and straight(sh_t) and sh_t["max_off_line_mm"] < sh0["max_off_line_mm"]):
        out["straight_unavailable"] = {"status": str(rw.get("status") or rw.get("error"))[:80], "segment": sh_t, "tol_mm": round(tol_t * 1e3, 1)}
        out.update(ok=True, traj=r["grasp"], source="planner grasp segment (within the slot limit; no straighter %.0f mm segment)" % (tol_t * 1e3)); return out
    if not rw.get("success"):
        out.update(ok=False, why="insert not straight (planner segment %s mm off the line) and no straight insert plannable: %s" % (
            (sh0 or {}).get("max_off_line_mm"), str(rw.get("status") or rw.get("error"))[:80])); return out
    sh1 = _segment_shape(side, rw["traj"]); out["straight_segment"] = sh1
    if not straight(sh1):
        out.update(ok=False, why="straight insert plan measured %s mm / %s deg off the line (limit %.0f mm / %.0f deg)" % (
            (sh1 or {}).get("max_off_line_mm"), (sh1 or {}).get("max_tool_axis_yaw_change_deg"), tol_m * 1e3, tol_deg)); return out
    out.update(ok=True, traj=rw["traj"], source="straight waypoint segment from the actual pose (fingers may touch, rest collision-checked)")
    qe_new = np.asarray(rw["traj"]["q"], float)[-1][:7]; qe_old = np.asarray(r["grasp"]["q"], float)[-1][:7]
    if float(np.degrees(np.abs(qe_new - qe_old)).max()) > 2.0:      # the planner's lift starts at ITS grasp end: replan it from ours
        lz = _lift_dz(r, side)
        up = [float(b_[0]), float(b_[1]), float(b_[2]) + lz]
        rl = pl.plan_waypoints(side=side, q_start=qe_new.tolist() + list(np.asarray(rw["traj"]["q"], float)[-1][7:]), waypoints=[{"pos": up, "quat": list(gc["quat"])}],
                               obstacles=obs, other_spheres=osph, disable_contact=True)
        if not rl.get("success"):
            if straight(sh0):      # fixBuild3q: the 5 mm segment was optional; keep the slot-limit plan
                out["straight_unavailable"] = {"status": "lift from the straight insert not plannable: %s" % str(rl.get("status") or rl.get("error"))[:80], "tol_mm": round(tol_t * 1e3, 1)}
                out.pop("traj", None); out.update(ok=True, traj=r["grasp"], source="planner grasp segment (within the slot limit; straight insert's lift not plannable)"); return out
            out.update(ok=False, why="straight insert ends in another arm configuration and its lift is not plannable: %s" % str(rl.get("status") or rl.get("error"))[:80]); return out
        out["lift"] = rl["traj"]; out["lift_source"] = "replanned straight lift %.0f mm from the straight insert's end" % (lz * 1e3)
    return out


def _lift_dz(r, side):
    """Height of the planner's lift segment (planner FK of its first and last state)."""
    try:
        qs = r["lift"]["q"]; a_ = pl.call("fk", side=side, q=list(qs[0])); b_ = pl.call("fk", side=side, q=list(qs[-1]))
        return max(0.02, float(b_["pos"][2]) - float(a_["pos"][2]))
    except Exception:
        return 0.10


def _grasp_tol():
    """orig15 F-INS: cuRobo plan_grasp tracks its insertion and lift as straight Cartesian lines within this tolerance (cuRobo's
    own constrained grasp/lift phases; its default 2 cm / 10 deg let a 130 mm slot reach-in bow 10.5 mm in 60001). FIX
    insert_path_tol_m / insert_path_tol_deg (default 5 mm, 3 deg), plus one double-pass refinement. Needs the planner
    service with path_tol support (crossbot/datagen/curobo_service.py on this commit)."""
    g_ = _SLOT_GEOM[0]          # fixBuild3: slot picks use the limit derived from the measured slot clearance
    m_ = float(g_["planned_m"]) if g_ else float(_fx("insert_path_tol_m", 0.005)); r_ = math.radians(float(_fx("insert_path_tol_deg", 3.0)))
    return {"path_tol": [m_, r_], "lift_path_tol": [m_, r_], "double_pass": True}


def _follow_line(ep, side, traj, grip, line, tol, probe=False, ref_q=None, world=None):
    """ep.follow for the insert, stopping as soon as the TCP (joint FK) leaves the straight insert line by more than `tol`
    (before any contact: the fingers are open). Returns {ok, max_off_line_mm, done_q (states executed), why}.
    probe=True (slot picks, fixBuild3): every 3rd waypoint also samples the arm's joint efforts (contact evidence from the
    robot's own sensing: largest change from the first sample) and, evaluation only, the simulated cup's displacement and tilt."""
    traj = check_travel(ep, side, traj)
    if getattr(ep, "_last_swing", None) is not None:
        ep.slow_swings = list(getattr(ep, "slow_swings", None) or []) + [ep._last_swing]; ep._last_swing = None
    ep.acting = side
    a_, b_ = np.asarray(line[0], float), np.asarray(line[1], float); L = float(np.linalg.norm(b_ - a_)); u_ = (b_ - a_) / max(L, 1e-9)
    q = np.array(traj["q"]); n = max(1, int(round(traj["dt"] * PHYS_HZ))); worst = 0.0
    # fixBuild3b: a REPLAYED path is guarded against the recorded path itself (distance from the executed TCP to the polyline
    # through the FK of the commanded points), not the chord between its ends; the commanded path's own off-chord bow is reported.
    RP = None; ref_info = None; lag_ = 0.0
    if ref_q is not None and len(ref_q) >= 2:
        RP = np.asarray([pl.fk(side=side, q=list(map(float, x[:7])))["pos"] for x in ref_q], float)
        dc_ = RP - a_; bow_ = float(np.linalg.norm(dc_ - np.outer(dc_ @ u_, u_), axis=1).max())
        ref_info = {"reference": "recorded path (FK of the commanded points)", "commanded_off_chord_mm": round(bow_ * 1e3, 1), "points": int(len(RP))}

    def poly_off_(t_):
        A_ = RP[:-1]; B_ = RP[1:]; AB = B_ - A_; L2 = np.maximum((AB * AB).sum(1), 1e-12)
        w_ = np.clip(((t_ - A_) * AB).sum(1) / L2, 0.0, 1.0); C_ = A_ + AB * w_[:, None]
        return float(np.linalg.norm(C_ - t_, axis=1).min())
    worst_chord = 0.0
    pr = {"tau0": None, "dtau": None, "n": 0, "api": None}; pe = {"pos0": None, "tilt0": None, "disp_mm": 0.0, "dtilt_deg": 0.0}

    def sample_(k):
        if not probe or k % 3:
            return
        try:
            e_ = _efforts(ep, side); t_ = e_.get("tau"); pr["api"] = e_.get("api")
            if t_ is not None:
                t_ = np.asarray(t_, float)
                if pr["tau0"] is None:
                    pr["tau0"] = t_
                else:
                    d_ = np.abs(t_ - pr["tau0"]); pr["dtau"] = d_ if pr["dtau"] is None else np.maximum(pr["dtau"], d_)
                pr["n"] += 1
        except Exception:
            pass
        try:
            if _EVAL_BP[0] is not None and getattr(ep, "obj_path", None):
                from crossbot.datagen import spawn_height as _SH
                bp_ = _EVAL_BP[0](ep.obj_path); p_ = np.asarray(bp_["pos"], float); ti_ = float(_SH.tilt_deg(bp_["quat"]))
                if pe["pos0"] is None:
                    pe["pos0"] = p_; pe["tilt0"] = ti_
                else:
                    pe["disp_mm"] = max(pe["disp_mm"], float(np.linalg.norm(p_ - pe["pos0"])) * 1e3); pe["dtilt_deg"] = max(pe["dtilt_deg"], abs(ti_ - pe["tilt0"]))
        except Exception:
            pass

    knob_ = bool(int(_fx("insert_error_correction", 1) or 0))
    CS = {"on": False, "why": None, "env": None, "c": np.zeros(7), "peak": np.zeros(7), "err_peak": np.zeros(7), "held": 0, "cmd": [np.asarray(q[0], float)],
          "gain": float(_fx("insert_corr_gain", INSERT_CORR_GAIN)), "rate": math.radians(float(_fx("insert_corr_rate_deg_s", INSERT_CORR_RATE_DEG_S))), "m": 0.0}
    if RP is not None:
        CS["why"] = "replayed (teach-and-repeat) path: never corrected"
    elif not knob_:
        CS["why"] = "FIX insert_error_correction=0"
    elif world is None:
        CS["why"] = "no planning world given"
    else:
        CS["env"] = _corr_envelope(side, q, world); CS["m"] = math.radians(CS["env"]["m_deg"]); CS["on"] = CS["m"] > 0
        CS["why"] = None if CS["on"] else "refused: %s" % CS["env"].get("why")

    def corr_():
        base_ = {"event": "insert_error_correction", "applied": bool(CS["on"]), "why": CS["why"], "screen": CS["env"], "input": "measured joints only",
                 "certificate": "each executed segment, measured joints first, checked by check_path before it is commanded; the screen is a sample"}
        if not CS["on"]:
            return base_
        qm_ = np.asarray(ep.q(side), float)[:7]
        return dict(base_, peak_correction_deg=np.degrees(CS["peak"]).round(2).tolist(), peak_correction_max_deg=round(float(np.degrees(CS["peak"]).max()), 2),
                    final_correction_deg=np.degrees(CS["c"]).round(2).tolist(), peak_joint_error_deg=np.degrees(CS["err_peak"]).round(2).tolist(),
                    residual_off_line_mm=round(worst * 1e3, 1), segments_held=CS["held"], peak_measured_to_command_gap_deg=round(CS.get("gap_peak", 0.0), 2), gain_per_s=CS["gain"], rate_deg_s=round(math.degrees(CS["rate"]), 2),
                    last_command_minus_measured_deg=round(float(np.degrees(np.abs(np.asarray(CS["cmd"][-1], float)[:7] - qm_)).max()), 2),
                    note="the next motion is planned from the measured joints: its first command differs from the last insert command by last_command_minus_measured_deg")

    def extra_():
        ex_ = {} if ref_info is None else {"reference": dict(ref_info, executed_off_chord_mm=round(worst_chord * 1e3, 1), executed_off_recorded_path_mm=round(worst * 1e3, 1),
                                                             same_index_tracking_error_mm=round(lag_ * 1e3, 1))}
        ex_["error_correction"] = corr_()
        if CS["on"]:
            ex_["cmd_q"] = [np.asarray(x, float).tolist() for x in CS["cmd"]]
            ex_["final_correction_rad"] = [float(v) for v in CS["c"]]          # fixBuild3ae: carried into the lift
        if not probe:
            return ex_
        dt_ = None if pr["dtau"] is None else [round(float(v), 2) for v in pr["dtau"]]
        return {"probe": {"effort_api": pr["api"], "samples": pr["n"], "max_effort_change": dt_,
                          "max_effort_change_arm_Nm": None if dt_ is None else round(max(dt_[:7]), 2)},
                "probe_eval": {"cup_max_displacement_mm": round(pe["disp_mm"], 1), "cup_max_tilt_change_deg": round(pe["dtilt_deg"], 2),
                               "source": "simulator truth, evaluation only"}, **ex_}
    for k in range(len(q)):
        nxt = q[min(k + 1, len(q) - 1)]
        c0_ = CS["c"].copy(); c1_ = c0_
        if CS["on"]:          # fixBuild3aa: per-segment correction from the measured joints, inside the certified envelope, segment re-checked
            e_ = np.asarray(q[k], float)[:7] - np.asarray(ep.q(side), float)[:7]; CS["err_peak"] = np.maximum(CS["err_peak"], np.abs(e_))
            tseg_ = n / PHYS_HZ; c1_ = c0_.copy()
            for j_ in INSERT_CORR_JOINTS:
                c1_[j_] = float(np.clip(c0_[j_] + np.clip(CS["gain"] * e_[j_] * tseg_, -CS["rate"] * tseg_, CS["rate"] * tseg_), -CS["m"], CS["m"]))
            # the arm is at the MEASURED joints, not at the last command: the checked path starts there (measured -> current command
            # -> next corrected command), and a measured-to-command gap above INSERT_CORR_TRANSITION_MAX_DEG stops the insert
            qm0_ = np.asarray(ep.q(side), float)[:7]; cmd0_ = np.asarray(q[k], float)[:7] + c0_
            gap_ = float(np.degrees(np.abs(cmd0_ - qm0_)).max()); CS["gap_peak"] = max(CS.get("gap_peak", 0.0), gap_)
            if gap_ > float(_fx("insert_corr_transition_max_deg", INSERT_CORR_TRANSITION_MAX_DEG)):
                return dict({"ok": False, "max_off_line_mm": round(worst * 1e3, 1), "stopped_at": k, "n": len(q), "tol_mm": round(tol * 1e3, 1),
                             "done_q": [np.asarray(x, float).tolist() for x in CS["cmd"]],
                             "why": "measured-to-command gap %.2f deg over %.2f deg at %d/%d: corrected insert stopped before contact" % (gap_, float(_fx("insert_corr_transition_max_deg", INSERT_CORR_TRANSITION_MAX_DEG)), k, len(q))}, **extra_())
            seg_ = [qm0_.tolist(), cmd0_.tolist(), (np.asarray(nxt, float)[:7] + c1_).tolist()]
            if not pl.check_path(side=side, q_path=seg_, obstacles=_corr_obs(world), other_spheres=world["osph"], check_gripper=True).get("success"):
                c1_ = c0_; CS["held"] += 1
                seg_ = [seg_[0], seg_[1], (np.asarray(nxt, float)[:7] + c1_).tolist()]
                if not pl.check_path(side=side, q_path=seg_, obstacles=_corr_obs(world), other_spheres=world["osph"], check_gripper=True).get("success"):
                    return dict({"ok": False, "max_off_line_mm": round(worst * 1e3, 1), "stopped_at": k, "n": len(q), "tol_mm": round(tol * 1e3, 1),
                                 "done_q": [np.asarray(x, float).tolist() for x in CS["cmd"]],
                                 "why": "corrected insert segment %d/%d not certified (held correction too): stopped before contact, backed out" % (k, len(q))}, **extra_())
            CS["c"] = c1_; CS["peak"] = np.maximum(CS["peak"], np.abs(c1_))
        for i in range(n):
            qp_ = q[k] + (nxt - q[k]) * (i + 1) / n
            if CS["on"]:
                qc_ = np.array(qp_, float); qc_[:7] = qc_[:7] + c0_ + (c1_ - c0_) * (i + 1) / n
                ep.tgt[side] = (qc_, grip)
            else:
                ep.tgt[side] = (qp_, grip)
            ep.step()
        if CS["on"]:
            cn_ = np.array(nxt, float); cn_[:7] = cn_[:7] + c1_; CS["cmd"].append(cn_)
        t_, _ = _tcp(ep, side); d_ = np.asarray(t_, float) - a_; off_c = float(np.linalg.norm(d_ - (d_ @ u_) * u_)); worst_chord = max(worst_chord, off_c)
        if RP is not None:
            tt_ = np.asarray(t_, float); off = poly_off_(tt_); lag_ = max(lag_, float(np.linalg.norm(tt_ - RP[min(k, len(RP) - 1)])))
        else:
            off = off_c
        worst = max(worst, off)
        sample_(k)
        if off > tol:
            return dict({"ok": False, "max_off_line_mm": round(worst * 1e3, 1), "stopped_at": k, "n": len(q), "done_q": [np.asarray(x, float).tolist() for x in CS["cmd"]] if CS["on"] else q[:k + 1].tolist(), "tol_mm": round(tol * 1e3, 1),
                         "why": "insert left its %s by %.1f mm (limit %.1f mm) at %d/%d: stopped before contact, backed out" % ("recorded path" if RP is not None else "straight line", off * 1e3, tol * 1e3, k, len(q))}, **extra_())
    ep.settle(side, SETTLE_MAX_S)
    return dict({"ok": True, "max_off_line_mm": round(worst * 1e3, 1), "done_q": q.tolist(), "tol_mm": round(tol * 1e3, 1)}, **extra_())


def _back_out(ep, side, q_done, dt):
    """Reverse the executed part of a segment with the gripper open (the path just driven, so it is collision-free)."""
    if getattr(ep, "_backout_refused", None):        # fixBuild3aa: never an unchecked motion after a refused checked back-out
        return
    qd = list(q_done)
    if len(qd) >= 2:
        ep.phase = "back_out"; ep.follow(side, {"q": qd[::-1], "dt": dt}, C.GRIPPER_OPEN)


def _segment_shape(side, traj, n_pts=15):
    """Planned TCP path of a trajectory segment (planner FK on up to n_pts joint states): length, largest distance from the
    straight start-end line, height change and tool-yaw change. The insert should be a straight move along the tool axis;
    confirm-after run 1 executed one that swung 143 mm sideways. Diagnostic only."""
    try:
        qs = np.asarray((traj or {}).get("q") or [], float)
        if len(qs) < 2:
            return None
        idx = sorted(set(np.linspace(0, len(qs) - 1, min(n_pts, len(qs))).round().astype(int).tolist()))
        P, Y = [], []
        for i in idx:
            f_ = pl.call("fk", side=side, q=qs[i].tolist())
            P.append(np.asarray(f_["pos"], float)); R_ = _qmat(f_["quat"]); Y.append(math.atan2(R_[1, 2], R_[0, 2]))
        P = np.asarray(P); a_, b_ = P[0], P[-1]; L = float(np.linalg.norm(b_ - a_)); u_ = (b_ - a_) / max(L, 1e-9)
        dev = [float(np.linalg.norm((p_ - a_) - ((p_ - a_) @ u_) * u_)) for p_ in P]
        dy = [math.degrees((y_ - Y[0] + math.pi) % (2 * math.pi) - math.pi) for y_ in Y]
        qa_ = qs[:, :7]
        return {"n_fk": len(idx), "chord_mm": round(L * 1e3, 1), "max_off_line_mm": round(max(dev) * 1e3, 1),
                "dz_mm": round(float(P[-1][2] - P[0][2]) * 1e3, 1), "max_tool_axis_yaw_change_deg": round(max(abs(v) for v in dy), 1),
                "joint_travel_sum_deg": round(float(np.degrees(np.abs(qa_ - qa_[0]).max(0)).sum()), 0), "n_points": int(len(qs))}
    except Exception as ex_:
        return {"error": "%s: %s" % (type(ex_).__name__, str(ex_)[:120])}


RECENTRE_REFUSED = "RECENTRE-REFUSED"   # fixBuild3ab: the command-space re-centre path failed its check from the measured joints


def _centre_check(ep, side, gc, pre, o, obs, osph, command_space=False):
    """Before the close (primitive mode): is the cup centred between the pads? Cup centre from the pre-insert sighting (wrist +
    bird-eye; else the perceived cup the grasp was planned on, stated), pad centre = the TCP from joint FK. Offset split along
    the approach axis and across it (the pads close across it). e2ediag_8 788-spot control: pads closed on the empty 16 g cup
    off-centre and squeezed it out. Beyond FIX['grasp_centre_tol_m'] (default 4 mm) along the axis: one short collision-checked
    tool move along the axis (at most FIX['grasp_centre_max_move_m'], default 15 mm), then re-check once; still off, or off
    across the axis (an axis move cannot fix that): refused with the measured offset. Robot-side estimates only."""
    tol = float(_fx("grasp_centre_tol_m", 0.004)); max_mv = float(_fx("grasp_centre_max_move_m", 0.015))
    if pre and pre.get("seen_xy"):
        cxy = np.asarray(pre["seen_xy"][:2], float); src = "pre-insert sighting (%s)" % "+".join(pre.get("views") or ["wrist", "bird_eye"])
    else:
        cxy = np.asarray(o["pos"][:2], float); src = "perceived cup the grasp was planned on (no pre-insert sighting)"
    gcs = _cal_station(gc); ax = _tool_axis(gcs)[:2]; lat = np.array([-ax[1], ax[0]])

    def meas():
        t_, _ = _tcp(ep, side); t_ = _cal_point(side, t_); d_ = cxy - np.asarray(t_[:2], float)     # F8-8: TCP in the bird-eye frame
        return float(d_ @ ax), float(d_ @ lat), t_
    a0, l0, t0 = meas()
    out = {"cup_source": src, "tol_mm": round(tol * 1e3, 1), "along_axis_mm": round(a0 * 1e3, 1), "across_axis_mm": round(l0 * 1e3, 1),
           "pad_centre": "TCP from joint FK" + (" + measured camera-arm calibration" if _cal(side) else " (no calibration applied)"), "note": "positive along = cup further in than the pad centre"}
    if abs(l0) > tol:
        out.update(ok=False, why="cup %.1f mm off the pad centre across the approach axis (limit %.1f mm): not grasped" % (l0 * 1e3, tol * 1e3)); return out
    if abs(a0) <= tol:
        out["ok"] = True; return out
    if abs(a0) > max_mv:
        out.update(ok=False, why="cup %.1f mm off the pad centre along the approach axis, more than the %.0f mm re-centre move: not grasped" % (a0 * 1e3, max_mv * 1e3)); return out
    goal = np.asarray(t0, float).copy(); goal[:2] = goal[:2] + a0 * ax; goal = _cal_inv(side, goal)     # station -> FK frame
    # fixBuild3e (3d 60001: 'not plannable, status none'): the fingers already surround the cup, so a free-space plan_pose with the
    # grasp target as an obstacle starts in collision. Re-centre as a straight tool-axis move (cuRobo plan_waypoints, grasp-contact
    # links exempt as in the insert) with the target cup left out of the obstacle set; everything else stays checked.
    obs_rc = [b for b in obs if b.get("name") not in ("grasp_target", "cup_gap")]
    # fixBuild3ab (60003 on 01188a2): in the placement-memory re-pick the replayed insert ends exactly on the release command, but the
    # re-centre was planned from the MEASURED joints (sagged under gravity, 0.8 deg J2) with the measured TCP height as its goal, so it
    # commanded the sagged pose and the arm sagged again: the command dropped 7 mm, the cup was gripped 52.5 mm above its base instead of
    # ~61 and slipped. In command space: start from the last commanded joints and move the commanded TCP by the same along-axis offset,
    # when the measured-to-command gap is at most REPICK_CMD_GAP_MAX_DEG; the path is checked from the measured joints before it is sent.
    q_meas_ = np.asarray(ep.q(side), float)[:7]; q_start_ = q_meas_; cs_ = {"event": "recentre_command_space", "applied": False}
    tg_ = (getattr(ep, "tgt", None) or {}).get(side) if command_space else None
    if tg_ is not None and _fx("recentre_command_space", 1):
        q_cmd_ = np.asarray(tg_[0], float)[:7]; gapv_ = np.degrees(q_cmd_ - q_meas_); cs_["gap_deg"] = gapv_.round(2).tolist()
        lim_ = float(_fx("recentre_cmd_gap_max_deg", REPICK_CMD_GAP_MAX_DEG))
        if float(np.abs(gapv_).max()) <= lim_:
            dtc_ = np.asarray(pl.fk(side=side, q=q_cmd_.tolist())["pos"], float) - np.asarray(pl.fk(side=side, q=q_meas_.tolist())["pos"], float)
            goal = goal + dtc_; q_start_ = q_cmd_
            cs_.update(applied=True, cmd_minus_meas_tcp_mm=(dtc_ * 1e3).round(1).tolist())
        else:
            cs_["why"] = "measured-to-command gap %.2f deg over %.1f deg: re-centre planned from the measured joints as before" % (float(np.abs(gapv_).max()), lim_)
    out["command_space"] = cs_
    rs = pl.plan_waypoints(side=side, q_start=q_start_.tolist(), waypoints=[{"pos": goal.tolist(), "quat": list(gc["quat"])}], obstacles=obs_rc, other_spheres=osph)
    if rs.get("success") and cs_["applied"]:
        qp_ = [q_meas_.tolist()] + [list(np.asarray(x, float)[:7]) for x in rs["traj"]["q"]]
        ck_ = pl.check_path(side=side, q_path=qp_, obstacles=obs_rc, other_spheres=osph, check_gripper=True)
        cs_["check_from_measured"] = {"ok": bool(ck_.get("success")), "status": str(ck_.get("status"))[:120]}
        if not ck_.get("success"):
            out.update(ok=False, outcome=RECENTRE_REFUSED, recentre={"ok": False, "moved": False, "status": str(ck_.get("status"))[:120]},
                       why="%s: command-space re-centre path not clear from the measured joints (%s); not moved, not grasped" % (RECENTRE_REFUSED, str(ck_.get("status"))[:80]))
            return out
    out["recentre_planner"] = "plan_waypoints (straight, target cup exempt)"
    if not rs.get("success"):
        out.update(ok=False, recentre={"ok": False, "status": str(rs.get("status") or rs.get("error"))[:120]},
                   why="cup %.1f mm off the pad centre along the approach axis; re-centre move not plannable: not grasped" % (a0 * 1e3)); return out
    ep.phase = "recentre"; ep.follow(side, rs["traj"], C.GRIPPER_OPEN)
    a1, l1, _ = meas()
    out["recentre"] = {"ok": True, "move_mm": round(a0 * 1e3, 1), "along_axis_after_mm": round(a1 * 1e3, 1), "across_axis_after_mm": round(l1 * 1e3, 1)}
    if abs(a1) > tol or abs(l1) > tol:
        out.update(ok=False, why="cup still %.1f mm along / %.1f mm across off the pad centre after one re-centre move (limit %.1f mm): not grasped" % (a1 * 1e3, l1 * 1e3, tol * 1e3)); return out
    out["ok"] = True; return out


STAGE_DZ_M = 0.12          # staging pose this far above the approach pose (tool housing clears the cup rim by > 5 cm)


def _stage_above(ep, side, gk, approach, obs, osph):
    """Collision-checked move to a staging pose above the grasp's approach pose (same tool orientation), slowed down by
    FIX['stage_slowdown'] (default 2) so a large reconfiguration is tracked away from the cup. Returns a diagnostic dict.
    fixBuild3: the staging poses are solved together as a cuRobo goal set seeded from the current joints and ranked by
    joint travel (_ranked_goal_plan); the per-pose plan_pose loop remains as a listed fallback under the travel cap."""
    # confirm-after run 1: the single staging pose 0.12 m above the approach pose was not plannable from the left arm's start
    # configuration (planner status none after plan_retry), so the pick was refused. Try a small set of staging poses (higher,
    # lower, backed off along the approach axis), all collision-checked from the current configuration; keep the least travel.
    ax = _tool_axis(gk); ap = np.asarray(gk["pos"], float) - approach * ax
    cands = [(STAGE_DZ_M, 0.0), (0.08, 0.0), (0.16, 0.0), (STAGE_DZ_M, 0.06), (0.08, 0.06), (0.20, 0.0)]
    sl = float(_fx("stage_slowdown", 2.0))
    if _fx("ik_rank_approach", True):
        goals_ = [{"pos": (ap - b_ * ax + np.array([0.0, 0.0, z_])).tolist(), "quat": list(gk["quat"])} for z_, b_ in cands]
        rr_ = _ranked_goal_plan(side, ep.q(side).tolist(), goals_, obs, osph)
        if rr_.get("success"):
            k_ = int(rr_["goal_index"]); dz_, back_ = cands[k_]
            out = {"tried": [], "ik_rank": rr_.get("ik_rank"), "pose": [round(float(v), 4) for v in goals_[k_]["pos"]], "dz_m": dz_, "back_m": back_,
                   "travel_deg": rr_["ik_rank"]["path_travel_deg"], "source": "ranked goal-set IK + plan_cspace"}
            tr_ = dict(rr_["traj"], dt=rr_["traj"]["dt"] * sl) if sl and sl != 1.0 else rr_["traj"]
            ep.phase = "stage"; ep.follow(side, tr_, C.GRIPPER_OPEN); out.update(ok=True, slowdown=sl); return out
        _fallback("XARM-STAGE-UNRANKED", "pick", "ranked staging found no configuration (%s); per-pose plan_pose under the travel cap" % str(rr_.get("ik_rank"))[:160])
    best_ = None; tried_ = []
    for dz_, back_ in cands:
        st_ = ap - back_ * ax + np.array([0.0, 0.0, dz_])
        rs_ = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": st_.tolist(), "quat": list(gk["quat"])}, obstacles=obs, other_spheres=osph)
        if not rs_.get("success"):
            tried_.append({"dz_m": dz_, "back_m": back_, "ok": False, "status": str(rs_.get("status") or rs_.get("error"))[:60]}); continue
        tv_ = joint_travel_deg(ep.q(side), rs_["traj"]["q"])
        if tv_ > _refuse_cap():          # F-SWING: refused before motion
            tried_.append({"dz_m": dz_, "back_m": back_, "ok": False, "travel_deg": round(tv_, 0), "status": "joint travel over the cap"}); continue
        tried_.append({"dz_m": dz_, "back_m": back_, "ok": True, "travel_deg": round(tv_, 0)})
        if best_ is None or tv_ < best_[0]:
            best_ = (tv_, st_, rs_, dz_, back_)
    out = {"tried": tried_}
    if best_ is None:
        out.update(ok=False, why="no staging pose plannable (%d tried)" % len(cands)); return out
    _, st, rs, dz_, back_ = best_
    out.update(pose=[round(float(v), 4) for v in st], dz_m=dz_, back_m=back_, travel_deg=round(best_[0], 0))
    tr_ = dict(rs["traj"], dt=rs["traj"]["dt"] * sl) if sl and sl != 1.0 else rs["traj"]
    ep.phase = "stage"; ep.follow(side, tr_, C.GRIPPER_OPEN); out.update(ok=True, slowdown=sl); return out


GRIP_BASELINE = {}         # side -> {"drive", "effort"}: measured free close (fingers closed on nothing) at station start


def _grip_contact(ep, side):
    """Fingers on something? Encoder: the drive stopped short of closed. Effort: the drive's joint effort is above the measured
    free-close effort (GRIP_BASELINE, recorded at station start) by FIX['grip_contact_margin_nm'] (default 0.5). A thin cup wall
    pinched between the pads lets the drive reach ~0.85 rad (e2ediag_8), so the encoder alone is not enough. Without a measured
    baseline only the encoder counts (stated in the result)."""
    c_ = ep.ctl[side]; drive = float(c_.q()[c_.grip_idx[0]]); eff = _efforts(ep, side); tau = eff.get("tau"); effort = None
    if tau is not None:
        g_ = np.asarray(tau, float).reshape(-1)
        effort = round(float(abs(g_[c_.grip_idx[0]])), 3) if g_.size > c_.grip_idx[0] else None
    enc = drive < float(C.GRIPPER_CLOSED) - 0.05
    b = GRIP_BASELINE.get(side) or {}; margin = float(_fx("grip_contact_margin_nm", 0.5))
    by_eff = None if (effort is None or b.get("effort") is None) else bool(effort > float(b["effort"]) + margin)
    return bool(enc or by_eff), {"drive_rad": round(drive, 4), "closed_target_rad": float(C.GRIPPER_CLOSED), "encoder_contact": enc,
                                 "effort": effort, "effort_api": eff.get("api"), "baseline_effort": b.get("effort"), "baseline_drive": b.get("drive"),
                                 "effort_margin_nm": margin, "effort_contact": by_eff,
                                 "rule": "encoder stop (drive < closed - 0.05 rad) OR drive effort > free-close baseline + margin" if b.get("effort") is not None
                                 else "encoder stop only (no measured free-close effort baseline)"}


def _held_model(o, pos, quat):
    """Attach payload for a held object. The open D00864 cup gets its measured-profile spheres (crossbot.datagen.
    held_spheres: 16 spheres, surface within 2.4 mm, top overshoot 6 mm); everything else the padded box fit."""
    box = W.object_box(o, name="carried"); box["pos"] = [float(pos[0]), float(pos[1]), float(pos[2]) + box["dims"][2] / 2]
    out = {"box": box}
    if (o.get("asset") or {}).get("part") == "cup":
        out["spheres"] = HS.spheres_world(HS.cup_spheres(ACFG, HELD_LAYOUT), pos, quat)
    return out


def support_under(obstacles, xy, z_base, tol=0.006, margin=0.0):
    """Names of the boxes whose top face is within `tol` of z_base under xy: the INTENDED contact of a held descent
    (table, drip tray + plinth, tray). Boxes are yaw-only (station frame)."""
    out = []
    for b in obstacles:
        q = b.get("quat", [1, 0, 0, 0]); yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        d = np.asarray(xy[:2], float) - np.asarray(b["pos"][:2], float); c, s = math.cos(-yaw), math.sin(-yaw)
        lx, ly = c * d[0] - s * d[1], s * d[0] + c * d[1]; hx, hy, hz = [v / 2 for v in b["dims"]]
        if abs(lx) <= hx + margin and abs(ly) <= hy + margin and abs(b["pos"][2] + hz - z_base) <= tol:
            out.append(b["name"])
    return out


def held(ep, o):
    """Attach payload for the held object at its current pose (no intended contact)."""
    return _carry_box(ep, o)


CONTACT_BAND_M = 0.015      # held object may overlap a (padded) place support only while its base is within this band
CONTACT_FOOTPRINT_M = 0.010  # ... and with its base centre inside the support footprint shrunk by this margin
CONTACT_PEN_TOL_M = 0.001    # base may touch, never sink: reference >= support top - 1 mm (resting contact 0.76 mm, lid_v16)


def place_contact(obs, xy, z_base, ref):
    """(support names, contact spec) for a held descent onto the surface under xy at z_base (validated again by the
    planner service against its SUPPORT_KINDS whitelist)."""
    names = support_under(obs, xy, z_base)
    if not names:
        return [], None
    by = {b["name"]: b for b in obs}; top = max(by[n]["pos"][2] + by[n]["dims"][2] / 2 for n in names)
    return names, {"kind": "place", "ref": [float(v) for v in ref], "ref_min_z": top - CONTACT_PEN_TOL_M, "band_top_z": top + CONTACT_BAND_M,
                   "lateral": {"footprint_margin": CONTACT_FOOTPRINT_M}}


def held_on(ep, o, obs, xy, z_base):
    """Held cup descending onto its support: held model + whitelisted support + explicit contact band/containment.
    Reference point = the cup frame origin (its base centre)."""
    m = _carry_box(ep, o); names, c = place_contact(obs, xy, z_base, _cup_pose(ep)["pos"])
    if names:
        m["support"] = names; m["contact"] = c
    return m


HELD_KINDS = ("cup", "lid")


def _other_held(ep, side):
    """World spheres of the object the OTHER arm holds (an obstacle for this arm), or None if it holds nothing.
    Supported types are explicit: the D00864 cup (profile model at its live pose) and the lid (32-sphere model at its
    live pose). Anything else raises: an unmodelled held object must not be silently ignored."""
    oth = "right" if side == "left" else "left"; h_ = (getattr(ep, "holding", {}) or {}).get(oth)
    if not h_:
        return None
    if h_.get("kind") == "cup":
        p = T.body_pose(ep.obj_path); return np.asarray(HS.spheres_world(HS.cup_spheres(ACFG, HELD_LAYOUT), p["pos"], p["quat"])).tolist()
    if h_.get("kind") == "lid":
        p = T.body_pose(ep.lid_path); return np.asarray(HS.spheres_world(HS.lid_spheres(LID_FRAME_BASE, LID_SPHERE_LAYOUT), p["pos"], p["quat"])).tolist()
    raise ValueError(f"other arm holds an unmodelled object type {h_.get('kind')!r}: refusing to plan")


def _holding(o):
    """ep.holding entry for a held scene object (cup asset -> 'cup'; other kinds are recorded as such and make the
    other arm's planning fail closed via _other_held)."""
    return {"kind": "cup" if o.get("kind") == "cup_asset" else str(o.get("kind")), "id": o.get("id")}


def _carry_box(ep, o):
    p = _cup_pose(ep); return _held_model(o, p["pos"], p["quat"])


def _upright(ep, side):
    """Held-object up axis in the tool frame from the measured poses (constant while rigidly held)."""
    lim = FILL.spill_limits(ACFG, ep.fill_fraction or 0.0)
    _, tq = _tcp(ep, side); return {"axis_tool": HS.up_axis_in_tool(tq, _cup_pose(ep)["quat"]), "max_tilt_deg": lim["plan_max_deg"]}


def _carry_diag(side, q_start, goal, obs, osph, attach, other_held=None):
    """fixBuild3h (laptop 3e 60004: 'plan carry: None' with nothing else recorded): when a carry is not plannable, check (1) the
    carry START configuration with the cup attached (cuRobo feasibility + the clearance gate) and its measured cup tilt, and
    (2) every goal-set IK configuration of the carry goal with the cup carried rigidly to it (same checks + the cup tilt there).
    Diagnostic only; nothing moves."""
    d = {}
    def chk(q):
        try:
            r_ = pl.call("check_path", side=side, q_path=[list(q)[:7], list(q)[:7]], obstacles=obs, other_spheres=osph, attach=att_q(q), other_held=other_held, check_gripper=True)
        except Exception as ex_:
            return {"error": "%s: %s" % (type(ex_).__name__, str(ex_)[:120])}
        g_ = r_.get("gate") or {}
        return {"ok": bool(r_.get("success")), "status": str(r_.get("status"))[:140], "curobo_infeasible": r_.get("curobo_infeasible"),
                "held": g_.get("held"), "gripper": g_.get("gripper")}
    T0 = None
    if attach and attach.get("box"):
        f0 = pl.fk(side=side, q=list(q_start)); T0 = np.eye(4); T0[:3, :3] = _qmat(f0["quat"]); T0[:3, 3] = f0["pos"]
    def att_q(q):
        if T0 is None or not attach.get("spheres"):
            return attach
        f1 = pl.fk(side=side, q=list(q)); T1 = np.eye(4); T1[:3, :3] = _qmat(f1["quat"]); T1[:3, 3] = f1["pos"]
        M = T1 @ np.linalg.inv(T0)
        sp_ = [(M @ np.r_[np.asarray(s_[:3], float), 1.0])[:3].tolist() + [float(s_[3])] for s_ in attach["spheres"]]
        bx = dict(attach["box"]); bx["pos"] = (M @ np.r_[np.asarray(bx["pos"], float), 1.0])[:3].tolist()
        return dict(attach, spheres=sp_, box=bx)
    def tilt_q(q):
        if T0 is None:
            return None
        f1 = pl.fk(side=side, q=list(q)); R = _qmat(f1["quat"]) @ _qmat(pl.fk(side=side, q=list(q_start))["quat"]).T
        up = R @ np.array([0.0, 0.0, 1.0]); return round(float(np.degrees(np.arccos(np.clip(up[2], -1, 1)))), 1)
    d["start"] = chk(q_start)
    try:
        rk = pl.call("ik_rank", side=side, q_now=list(q_start)[:7], poses=[goal], obstacles=obs, other_spheres=osph, attach=attach, other_held=other_held)
        d["goal_ik"] = {"n_solutions": rk.get("n_solutions"), "status": str(rk.get("status") or rk.get("error"))[:120], "per_goal_q": []}
        for e_ in (rk.get("per_pose") or [])[:6]:
            d["goal_ik"]["per_goal_q"].append({"travel_deg": e_.get("travel_deg"), "j7_deg": e_.get("j7_deg"),
                                                 "cup_tilt_change_deg": tilt_q(e_["q"]), "check": chk(e_["q"])})
    except Exception as ex_:
        d["goal_ik"] = {"error": "%s: %s" % (type(ex_).__name__, str(ex_)[:120])}
    return d


def carry_plan(side, q_start, goal, obs, osph, attach, upright, other_held=None):
    """Collision-free carry that keeps the held cup within upright['max_tilt_deg'] of vertical. cuRobo 0.9 has no path
    orientation cost: the free-space plan is checked along its path by the service; if it tilts too far (serve_v1: the
    empty cup went to 179 deg), fall back to straight Cartesian segments at the goal orientation (up to a clear height,
    across, down to the goal), whose path orientation tolerance is 8 deg."""
    if _fx("ik_rank_approach", True):        # fixBuild3: goal-set IK ranked by travel from the current joints, then plan_cspace
        rr_ = _ranked_goal_plan(side, q_start, [goal], obs, osph, attach=attach, upright=upright, other_held=other_held)
        if rr_.get("success"):
            return rr_
        _fallback("XARM-GOAL-UNRANKED", "carry", "ranked carry goal not plannable (%s); cuRobo plan_pose under the travel cap" % str(rr_.get("ik_rank"))[:160])
    r = pl.plan_pose(side=side, q_start=list(q_start), goal=goal, obstacles=obs, other_spheres=osph, attach=attach, upright=upright, other_held=other_held)
    if r.get("success") or "upright_violation" not in str(r.get("status")):
        return r
    tried = []
    for wps in cartesian_chains(np.asarray(pl.fk(side=side, q=list(q_start))["pos"]), goal):
        r2 = pl.plan_waypoints(side=side, q_start=list(q_start), waypoints=wps, obstacles=obs, other_spheres=osph, attach=attach, upright=upright, other_held=other_held)
        tried.append(str(r2.get("status")))
        if r2.get("success"):
            break
    r2["upright_fallback"] = True; r2["free_space_status"] = r.get("status"); r2["fallback_tried"] = tried
    return r2


def cartesian_chains(p0, goal):
    """Straight-segment carries at the goal orientation, tried in order: direct; up-across-down with 2 / 5 cm clearance."""
    g = np.asarray(goal["pos"], float); q = goal["quat"]; out = [[{"pos": g.tolist(), "quat": q}]]
    for dz in (0.02, 0.05):
        zs = max(p0[2], g[2]) + dz
        out.append([{"pos": [float(p0[0]), float(p0[1]), zs], "quat": q}, {"pos": [float(g[0]), float(g[1]), zs], "quat": q}, {"pos": g.tolist(), "quat": q}])
    return out


def _yaw_of(quat_wxyz):
    w, x, y, z = quat_wxyz; return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


# ---------------------------------------------------------------------------------------------------------------------
# Primitive mode without simulator reads (fallbacks F9 / F11; CROSSBOT_SIM_READS_BASELINE=1 restores the old reads).
# _CUPEST tracks the cup from the robot's own data: the perceived pose until a grasp, then joint-encoder forward
# kinematics (planner FK of the measured joint angles) times the in-hand offset fixed at the grasp, then the pose at release.
# Every remaining simulator read made while a primitive runs is recorded in _LEDGER and reported in that call's result.
_CUPEST = None
_LEDGER = None
_HOOKS = {}
_SPLIT = {"mode": None, "state": None}      # F8: "pick" runs a skill up to the verified grasp; "place" resumes it from the held grasp


def _efforts(ep, side):
    """Joint efforts of the arm articulation (robot's own sensing). Tries the API names of the installed Isaac version."""
    a_ = ep.ctl[side].a
    for nm in ("get_dof_projected_joint_forces", "get_measured_joint_efforts", "get_dof_efforts", "get_applied_joint_efforts"):
        f = getattr(a_, nm, None)
        if f is None:
            continue
        try:
            v = f(); v = v.numpy() if hasattr(v, "numpy") else v
            return {"api": nm, "tau": np.asarray(v, float).reshape(-1).tolist()}
        except Exception as ex:
            last = "%s: %s" % (nm, str(ex)[:80])
    return {"api": "none (%s)" % (locals().get("last") or "no effort API"), "tau": None}


def _tilt_pose(ep):
    """Cup pose for the tilt guard: robot state (gripper link pose from the joint state, i.e. forward kinematics, times the
    in-hand offset) while held in primitive mode; otherwise the simulated cup (baseline), reported as F11."""
    if _CUPEST is not None and _CUPEST.held is not None and getattr(_CUPEST, "off_tcp", None) is not None:
        return _CUPEST.fast_pose(ep)
    if _CUPEST is not None and _CUPEST.pos is not None:       # not held: the robot's own last estimate (perceived / proprioceptive)
        return _CUPEST.pose(ep)
    if _CUPEST is not None:
        raise SimReadRefused("tilt guard needs the held cup pose but there is no in-hand estimate")
    if _LEDGER is not None and getattr(ep.tilt_guard, "active", False):
        _fallback("F11", "tilt guard", "tilt guard reads the simulated cup (no in-hand estimate available)")
    return T.body_pose(ep.obj_path)


def _qwxyz_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def _qwxyz_inv(q):
    return [q[0], -q[1], -q[2], -q[3]]


def _qwxyz_rot(q, v):
    p = _qwxyz_mul(_qwxyz_mul(q, [0.0, float(v[0]), float(v[1]), float(v[2])]), _qwxyz_inv(q)); return np.asarray(p[1:], float)


def _fallback(fid, where, why):
    if _LEDGER is None:
        return
    k = (fid, where)
    if k in _LEDGER:
        _LEDGER[k]["count"] += 1
    else:
        _LEDGER[k] = {"id": fid, "where": where, "why": why, "count": 1}


GRASP_TRACE = os.environ.get("CROSSBOT_GRASP_TRACE") == "1"   # diagnostic runs only: scoring-only grasp trace (GraspTrace)


class GraspTrace:
    """Scoring-only trace of one pick (CROSSBOT_GRASP_TRACE=1; diagnostic runs). Every physics step of the insert and close
    (every SUB steps in the approach and lift) it records the SIMULATED cup pose (truth: evaluation only, never read by a
    decision), the TCP, every gripper joint (drive, finger, knuckle) and its joint effort (the articulation's pad-force
    proxy), and the finger link positions at each phase start, every 10th dense sample and the first step at which the cup
    moved (> 1.5 mm horizontally or > 2 deg tilt), in the tool frame and against the cup radius at that height. Installed by the
    cafe controller (Episode.trace_cb, called from its physics step); every error is recorded, never raised."""
    PHASES = ("stage", "approach", "insert", "recentre", "back_out", "close", "lift")

    def __init__(self, truth_fn, cup_radius_at, cup_h=None):
        self.truth_fn = truth_fn; self.cup_radius_at = cup_radius_at; self.cup_h = cup_h; self.finger_prims = {}; self.reset(None)

    def reset(self, label):
        self.label = label; self.samples = []; self.base = None; self.first_move = None; self.errors = []; self.active = label is not None

    def _fingers(self, ep, side):
        if side not in self.finger_prims:
            from pxr import Usd
            names = [n for n in ep.ctl[side].a.link_names if "finger" in n or "knuckle" in n]
            root = stage.GetPrimAtPath(arms[side]); found = {}
            for p_ in Usd.PrimRange(root):
                if p_.GetName() in names and p_.GetName() not in found:
                    found[p_.GetName()] = XformPrim(str(p_.GetPath()))
            self.finger_prims[side] = found
        out = {}
        for nm, xp in self.finger_prims[side].items():
            p_, _ = xp.get_world_poses(); out[nm] = np.asarray(p_.numpy() if hasattr(p_, "numpy") else p_, float).ravel()[:3] - np.asarray(ENV_OFFSET, float)
        return out

    def _link_prims(self, ep, side):
        key = "links:" + side
        if key not in self.finger_prims:
            from pxr import Usd
            names = set(ep.ctl[side].a.link_names); root = stage.GetPrimAtPath(arms[side]); found = {}
            for p_ in Usd.PrimRange(root):
                if p_.GetName() in names and p_.GetName() not in found:
                    found[p_.GetName()] = XformPrim(str(p_.GetPath()))
            self.finger_prims[key] = found
        return self.finger_prims[key]

    def _cup_dist(self, pts, cp, cq):
        """Surface distance (m) of points to the cup modelled as its declared profile (cone + sleeve) along the cup's
        own axis from the base (truth pose; scoring only). Negative = inside the profile."""
        R = np.asarray(_qmat(cq), float); ax = R[:, 2]; h_c = self.cup_h or 0.10
        out = []
        for p_ in pts:
            v = np.asarray(p_, float) - cp; s = float(np.clip(v @ ax, 0.0, h_c)); radial = float(np.linalg.norm(v - (v @ ax) * ax))
            r_ = self.cup_radius_at(s) or 0.0; along = float(v @ ax) - s
            out.append(float(np.hypot(max(radial - r_, 0.0), along)) if (radial > r_ or along != 0.0) else radial - r_)
        return out

    def nearest(self, ep, side, cp, cq):
        """Nearest robot parts to the cup: every arm/gripper link origin (named) and the planner's collision spheres (surface)."""
        out = {}
        try:
            links = {nm: np.asarray((lambda p_: p_.numpy() if hasattr(p_, "numpy") else p_)(xp.get_world_poses()[0]), float).ravel()[:3] - np.asarray(ENV_OFFSET, float)
                     for nm, xp in self._link_prims(ep, side).items()}
            d_ = dict(zip(links, self._cup_dist(list(links.values()), cp, cq)))
            out["links_nearest_mm"] = [{"link": nm, "origin_to_cup_surface_mm": round(v * 1e3, 1)} for nm, v in sorted(d_.items(), key=lambda kv: kv[1])[:4]]
        except Exception as ex_:
            out["links_error"] = "%s: %s" % (type(ex_).__name__, str(ex_)[:120])
        try:
            sph = np.asarray(pl.spheres(side=side, q=ep.q(side).tolist()), float)
            if sph.size:
                ds = np.asarray(self._cup_dist(sph[:, :3], cp, cq)) - sph[:, 3]; i_ = int(np.argmin(ds))
                near_link = None
                if out.get("links_nearest_mm") is not None:
                    links_ = {nm: v for nm, v in links.items()}
                    near_link = min(links_, key=lambda nm: float(np.linalg.norm(links_[nm] - sph[i_, :3])))
                out["sphere_nearest"] = {"surface_gap_mm": round(float(ds[i_]) * 1e3, 1), "centre": [round(float(v), 4) for v in sph[i_, :3]],
                                         "radius_mm": round(float(sph[i_, 3]) * 1e3, 1), "closest_link_origin": near_link, "n_spheres": int(len(sph))}
        except Exception as ex_:
            out["spheres_error"] = "%s: %s" % (type(ex_).__name__, str(ex_)[:120])
        return out

    def __call__(self, ep):
        if not self.active or ep.phase not in self.PHASES or len(self.errors) > 5:
            return
        dense = ep.phase in ("insert", "close")
        if not dense and ep.k % SUB:
            return
        side = getattr(ep, "acting", None)
        try:
            tp_ = self.truth_fn(); cp = np.asarray(tp_["pos"], float); tilt = float(success.tilt_deg(tp_["quat"]))
            t_, q_ = _tcp(ep, side); R = np.asarray(_qmat(q_), float)
            if self.base is None:
                self.base = {"k": int(ep.k), "phase": ep.phase, "cup": cp.round(4).tolist(), "tilt_deg": round(tilt, 2)}
            b_ = np.asarray(self.base["cup"], float); moved = float(np.linalg.norm(cp[:2] - b_[:2])) * 1e3
            c_ = ep.ctl[side]; names_ = list(c_.a.dof_names); qa_ = c_.q()
            gj = [i for i, n in enumerate(names_) if any(s_ in n for s_ in ("drive", "finger", "knuckle"))]
            eff = _efforts(ep, side); tau = eff.get("tau")
            rec = {"k": int(ep.k), "phase": ep.phase, "finger_rad": _finger(ep, side), "tcp": [round(float(v), 4) for v in t_],
                   "gripper_joints_rad": {names_[i]: round(float(qa_[i]), 4) for i in gj},
                   "gripper_efforts": None if tau is None else {names_[i]: round(float(tau[i]), 4) for i in gj if i < len(tau)},
                   "effort_api": eff.get("api"),
                   "cup_truth": [round(float(v), 4) for v in cp], "cup_tilt_deg": round(tilt, 2), "cup_moved_mm": round(moved, 2),
                   "cup_in_tool_truth_mm": [round(float(v) * 1e3, 1) for v in R.T @ (cp - t_)]}
            try:     # commanded vs measured arm joints: separates a curved plan from tracking error (confirm-after run 1 insert)
                rec["arm_q_deg"] = [round(float(v), 2) for v in np.degrees(np.asarray(ep.q(side), float)[:7])]
                tg_ = getattr(ep, "tgt", {}).get(side)
                rec["arm_cmd_deg"] = None if tg_ is None else [round(float(v), 2) for v in np.degrees(np.asarray(tg_[0], float).reshape(-1)[:7])]
            except Exception:
                pass
            new_phase = not self.samples or self.samples[-1]["phase"] != ep.phase
            first = self.first_move is None and (moved > 1.5 or abs(tilt - self.base["tilt_deg"]) > 2.0)
            if first or new_phase or (dense and len(self.samples) % 10 == 0):
                fz = {}
                for nm, pf in self._fingers(ep, side).items():
                    h_ = float(pf[2] - cp[2]); r_ = self.cup_radius_at(h_)
                    fz[nm] = {"in_tool_mm": [round(float(v) * 1e3, 1) for v in R.T @ (pf - t_)], "height_above_cup_base_mm": round(h_ * 1e3, 1),
                              "axis_dist_mm": round(float(np.linalg.norm(pf[:2] - cp[:2])) * 1e3, 1),
                              "cup_radius_there_mm": None if r_ is None else round(r_ * 1e3, 1)}
                rec["finger_links"] = fz
                if first or new_phase:
                    rec["robot_nearest"] = self.nearest(ep, side, cp, tp_["quat"])
                if first:
                    self.first_move = rec
            self.samples.append(rec)
        except Exception as ex_:
            self.errors.append("%s: %s" % (type(ex_).__name__, str(ex_)[:160]))

    def summary(self):
        last = self.samples[-1] if self.samples else None
        by_phase = {}
        for s_ in self.samples:
            by_phase.setdefault(s_["phase"], s_)
        return {"label": self.label, "n_samples": len(self.samples), "base": self.base, "first_move": self.first_move,
                "phase_start": by_phase, "last": last, "errors": self.errors,
                "note": "simulated cup pose = scoring-only truth; finger/TCP from the robot state"}


class CupEstimate:
    """Cup pose from the robot's own data. FK frame is checked against the controller's TCP once per grasp; if the two
    disagree (> 5 mm / > 2 deg) the controller TCP (simulated gripper link pose) is used and reported as F11."""
    def __init__(self):
        self.pos = None; self.quat = [1.0, 0.0, 0.0, 0.0]; self.std = 0.003; self.source = None
        self.held = None; self.off = None; self.q0 = None; self.expect = False; self.events = []; self.release = None; self.fk_ok = {}

    def set_seen(self, xyz, std, source):
        if self.held is None:
            self.pos = np.asarray(xyz, float); self.quat = [1.0, 0.0, 0.0, 0.0]; self.std = float(std); self.source = source

    def _fk(self, ep, side):
        f = pl.fk(side=side, q=ep.q(side).tolist()); p = np.asarray(f["pos"], float); q = [float(v) for v in f["quat"]]
        if side not in self.fk_ok:
            tp, tq = _tcp(ep, side); d = float(np.linalg.norm(p - tp)); dot = abs(float(np.dot(q, tq)))
            if dot < 0.999 and abs(float(np.dot([q[3], q[0], q[1], q[2]], tq))) >= 0.999:
                self.fk_quat_xyzw = True
            self.fk_ok[side] = {"pos_diff_mm": round(d * 1e3, 2), "quat_dot": round(dot, 5)}
        if getattr(self, "fk_quat_xyzw", False):
            q = [q[3], q[0], q[1], q[2]]
        if self.fk_ok[side]["pos_diff_mm"] > 5.0 and os.environ.get("CROSSBOT_SIM_READS_BASELINE") != "1":
            raise SimReadRefused("planner FK disagrees with the arm by %.1f mm (planner setup differs from the stage?)" % self.fk_ok[side]["pos_diff_mm"])
        if self.fk_ok[side]["pos_diff_mm"] > 5.0:
            _fallback("F11", "CupEstimate._fk", "planner FK disagrees with the controller TCP by %.1f mm: controller TCP (simulated gripper link pose) used" % self.fk_ok[side]["pos_diff_mm"])
            tp, tq = _tcp(ep, side); return np.asarray(tp, float), list(tq)
        return p, q

    def on_close(self, ep, side, finger_rad=None, closed_target=None):
        """Fingers closed: held from here (unchanged). The finger drive reading is recorded but NOT used to clear the held
        state: in e2ediag_8 the drive read 0.850 rad (fully closed) while the bird-eye showed the cup between the fingers,
        lifted (coordinator correction 13:05); the contact signal itself is under investigation (GraspTrace)."""
        if not self.expect or self.pos is None:
            return
        p, q = self._fk(ep, side)
        contact = None if finger_rad is None or closed_target is None else bool(finger_rad < closed_target - 0.05)
        ev = {"event": "grasp", "arm": side, "tcp_fk": [round(float(v), 4) for v in p], "cup_seen_at_grasp": [round(float(v), 4) for v in self.pos],
              "cup_source_at_grasp": self.source, "finger_rad": None if finger_rad is None else round(float(finger_rad), 4),
              "fingers_stopped_by_contact": contact}
        self.held = side; self.q0 = q
        self.off = _qwxyz_rot(_qwxyz_inv(q), self.pos - p)        # cup centre in the tool frame, from the PERCEIVED cup at grasp
        tp_, tq_ = _tcp(ep, side); self.q0_tcp = list(tq_); self.off_tcp = _qwxyz_rot(_qwxyz_inv(list(tq_)), self.pos - np.asarray(tp_, float))
        self.events.append(ev)
        self.source = "proprioception (joint FK x in-hand offset at grasp)"; self.std = max(self.std, 0.004)

    def clear(self, side, why):
        """Not holding (slip, failed or unverified grasp): drop the held state and the in-hand estimate. The cup's pose is
        unknown until it is perceived again (the last estimate stays only as a wide prior)."""
        was = self.held
        if was is not None and was != side:
            return
        self.held = None; self.off = None; self.off_tcp = None; self.std = max(self.std, 0.05)
        self.source = "unknown after a failed grasp (last estimate, not perceived since)"
        self.events.append({"event": "grasp_cleared", "arm": side, "was_held": was, "why": str(why)[:200]})

    def pose(self, ep):
        if self.held is not None:
            p, q = self._fk(ep, self.held)
            self.pos = p + _qwxyz_rot(q, self.off); self.quat = _qwxyz_mul(q, _qwxyz_mul(_qwxyz_inv(self.q0), [1.0, 0.0, 0.0, 0.0]))
        return {"pos": [float(v) for v in self.pos], "quat": [float(v) for v in self.quat]}

    def fast_pose(self, ep):
        """Per-step pose for the tilt guard: gripper link pose (forward kinematics of the joint state) x in-hand offset."""
        tp, tq = _tcp(ep, self.held); tq = list(tq)
        return {"pos": [float(v) for v in np.asarray(tp, float) + _qwxyz_rot(tq, self.off_tcp)],
                "quat": [float(v) for v in _qwxyz_mul(tq, _qwxyz_inv(self.q0_tcp))]}

    def on_open(self, ep, side):
        if self.held != side:
            return
        pz = self.pose(ep); self.held = None; self.std = 0.006
        self.release = {"xyz": pz["pos"], "std_m": self.std, "provenance": "proprioception",
                        "covariance_m2": [[self.std ** 2, 0, 0], [0, self.std ** 2, 0], [0, 0, (self.std / 2) ** 2]],
                        "how": "joint-encoder FK at release x in-hand offset fixed from the perceived cup at grasp"}
        self.events.append({"event": "release", "arm": side, "cup_estimate": [round(v, 4) for v in pz["pos"]]})

    def reanchor(self, ep, xyz, source):
        """A camera saw the held cup: re-fix the in-hand offset from that observation."""
        if self.held is None:
            return
        p, q = self._fk(ep, self.held); self.pos = np.asarray(xyz, float)
        self.off = _qwxyz_rot(_qwxyz_inv(q), self.pos - p); self.q0 = q; self.quat = [1.0, 0.0, 0.0, 0.0]; self.source = source
        tp_, tq_ = _tcp(ep, self.held); self.q0_tcp = list(tq_); self.off_tcp = _qwxyz_rot(_qwxyz_inv(list(tq_)), self.pos - np.asarray(tp_, float))
        self.events.append({"event": "reanchor", "arm": self.held, "cup_seen": [round(float(v), 4) for v in xyz], "source": source})



def _box_sdf_pts(P, b, pad=0.0):
    """Signed distance of points P (N,3) to a planner box {dims, pos (centre), quat wxyz} inflated by pad."""
    q = b.get("quat", [1, 0, 0, 0]); R = _qmat(q); c = np.asarray(b["pos"], float); h = np.asarray(b["dims"], float) / 2 + pad
    d = np.abs((np.asarray(P, float) - c) @ R) - h
    return np.linalg.norm(np.maximum(d, 0.0), axis=-1) + np.minimum(d.max(-1), 0.0)


def depth_obstacles(fr_be, keep_out, robot_spheres, top, table_size, cell=0.03, min_h=0.020, min_pts=6, mask_m=0.02, max_cells=160,
                    tool_points=(), tool_r=0.16):
    """Obstacles on the station table from the bird-eye depth camera (station frame), replacing the scene's distractor
    boxes (Dhruv 2026-11-27 20:18: no simulator object poses in execution). Points above the table (min_h) inside the
    table footprint are kept unless explained by a modelled body: the planner's static boxes except the table (machine,
    stand), the perceived tray boxes and the perceived cup (keep_out, +mask_m), or the arms' own collision spheres
    (+mask_m). The rest is gridded in `cell` columns; a column with >= min_pts points becomes a box from the table top to
    its 95th-percentile height. Returns (objects for the scene, info)."""
    d = np.asarray(fr_be["depth_mm"], float) / 1000.0; K = np.asarray(fr_be["K"], float); T = np.asarray(fr_be["T_world_cam"], float)
    z = d[::2, ::2]; v, u = np.mgrid[0:d.shape[0]:2, 0:d.shape[1]:2]; ok = (z > 0.1) & (z < 3.0)
    Pc = np.c_[(u[ok] - K[0, 2]) / K[0, 0] * z[ok], (v[ok] - K[1, 2]) / K[1, 1] * z[ok], z[ok]]
    P = Pc @ T[:3, :3].T + T[:3, 3]                 # T_world_cam from rig_frames is already station-local (T_of)
    tw, td = table_size
    P = P[(np.abs(P[:, 0]) < tw / 2 - 0.01) & (np.abs(P[:, 1]) < td / 2 - 0.01) & (P[:, 2] > top + min_h) & (P[:, 2] < top + 0.6)]
    n_above = len(P)
    for b in keep_out:
        if len(P):
            P = P[_box_sdf_pts(P, b) > mask_m]
    S = np.asarray(robot_spheres, float).reshape(-1, 4)
    if len(P) and len(S):
        dd = np.linalg.norm(P[:, None, :] - S[None, :, :3], axis=-1) - S[None, :, 3]
        P = P[dd.min(1) > mask_m]
    for tp_ in tool_points:          # gripper + wrist camera are not in the arm's collision spheres: drop points near each TCP / wrist camera
        if len(P):
            P = P[np.linalg.norm(P - np.asarray(tp_, float), axis=1) > tool_r]
    info = {"points_above_table": int(n_above), "unexplained": int(len(P)), "cell_m": cell, "min_h_m": min_h, "source": "bird-eye depth (aligned, colour frame)"}
    if not len(P):
        return [], dict(info, n=0)
    for c_ in (cell, 1.5 * cell, 2 * cell):
        keys = np.floor(P[:, :2] / c_).astype(np.int64); uk, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        if int((cnt >= min_pts).sum()) <= max_cells:
            break
    out = []
    for i, k in enumerate(uk):
        if cnt[i] < min_pts:
            continue
        zz = P[inv.reshape(-1) == i, 2]; h = float(np.percentile(zz, 95)) - top
        if h < min_h:
            continue
        out.append({"id": "obstacle_%d" % len(out), "role": "distractor", "kind": "box", "dims": {"x": c_, "y": c_, "z": round(h, 4)},
                    "pos": [float((k[0] + 0.5) * c_), float((k[1] + 0.5) * c_), float(top)], "yaw_deg": 0.0, "source": "bird-eye depth"})
    return out, dict(info, n=len(out), cell_used_m=c_)

class SimReadRefused(RuntimeError):
    """Strict primitives (default; CROSSBOT_SIM_READS_BASELINE unset): a simulator object/machine read was about to drive execution."""


def _cup_pose(ep):
    if _CUPEST is not None and _CUPEST.pos is not None:
        return _CUPEST.pose(ep)
    if _CUPEST is not None:          # strict: no estimate from the robot's own data -> refuse, never read the simulated cup
        raise SimReadRefused("cup pose needed by %s but the cup has not been perceived (look first)" % __import__("sys")._getframe(1).f_code.co_name)
    if _LEDGER is not None:
        _fallback("F11", __import__("sys")._getframe(1).f_code.co_name, "simulated cup pose read (no estimate from the robot's own data)")
    return T.body_pose(ep.obj_path)


def _hook(name, *args):
    f = _HOOKS.get(name)
    return f(*args) if f else None


def _obj_now(ep, o):
    """The scene object dict with its CURRENT simulated pose (later stages start where physics left the cup)."""
    p = _cup_pose(ep); o2 = json.loads(json.dumps(o, default=list))
    o2["pos"] = [float(v) for v in p["pos"]]; o2["yaw_deg"] = float(_yaw_of(p["quat"])); return o2


# Approach direction into the brew recess = a * (into the machine) + b * (lateral, from the arm's side). Straight in
# (b = 0) is blocked by the portafilter handle (#60 check_station_reach: 18.8 mm short); #60 reached the cup pose with
# (0.8, 0.6) to 6.0 mm. The planner picks the first mix whose grasp, carry and slide are all plannable.
SPOUT_MIXES = W.SPOUT_MIXES
SPOUT_SLIDE_M = 0.13
SPOUT_PICK_SPREAD = (0, -10, 10)      # table -> spout: tool-yaw offsets (deg) around each approach mix, tried in order
RETRIEVE_SPREAD = (0, -10, 10)        # spout -> handover: same, for the reach-in grasp
# table -> spout grasp yaw offsets (deg) from the slot yaw, tried after the slot yaw itself failed for every mix: the tool
# turns about the vertical during the carry (axisymmetric cup), so the slot insertion is unchanged
SIDE_PICK_SPREAD = (0, -15, 15, -30, 30)             # side pick (lidded cup at the handover spot): unchanged
PLACE_YAW_OFFSETS = (0, -30, 30, -60, 60, -90, 90, -120, 120, 180)   # tool re-yaw (deg) between pick and place, tried in order
SPOUT_REGRASP_YAWS = (0, -20, 20, -40, 40, -60, 60, -90, 90, -120, 120, 150, -150, 180)
# D00864 with the measured-profile spheres (docs section 8, offline replay of serve_v1): the outlet sits 36.8 mm in front
# of the machine-body block and the cup rim radius is 37.6 mm, so the cup cannot be centred under the outlet; and the
# held model needs 100.2 + 6.0 (top) + 12.1 (bottom) mm of the 134 mm between drip tray and portafilter handle plus the
# 5 mm padding on both. Slide 20 mm above the tray, 14 mm out from the body along the machine's facing direction:
# straight slide clears the padded boxes by >= 1.6 mm (sphere model); the outlet stays 14 mm off the cup axis, 22 mm
# inside the inner rim (36.1 mm).
# round 6 (offline solve with fingers checked, docs section 9): + 4 mm sideways AWAY from the steam wand (sign from the wand
# obstacle position). Mix (0.8, 0.6), wrist spread 0 (the collector's first candidate): gripper gate certified >= 3.08 mm
# (padded), gripper spheres >= 10.5 mm and gripper collision meshes >= 17.4 mm from the unpadded wand; outlet 14.6 mm off
# the cup axis (fill gate 22 mm).
SPOUT_PROFILE = {"drop_m": 0.020, "away_m": 0.014, "lateral_away_from_wand_m": 0.004}
# cup-rootcause-mt6 (diagnostic experiment, NOT reviewed behaviour): per-table fix knobs that tools/datagen/multitable.py
# installs into this module before resuming each table (--table-plan "fix"). Empty = the reviewed baseline. The single
# station collector never sets it. Padding, sphere models, collision/contact checks, tilt guard and verifier are unchanged.
FIX = {}


def _fx(k, d=None):
    return FIX.get(k, d) if FIX else d


def _spout_dir(side, goal_xy, mix):
    return W.spout_approach_dir(geo["machine"], geo["arm_bases"][side], goal_xy, mix)


def spout_targets(spout_xy, z_base, off, dt, machine_dir, profile=False, wand_xy=None):
    """In-slot target for the cup: (spot = cup-frame origin target, ins = TCP insert pose, pre = TCP 13 cm before it,
    drop = slide height above the tray). profile=True: D00864 profile-sphere model (SPOUT_PROFILE)."""
    prof = dict(SPOUT_PROFILE, **(_fx("spout_profile") or {}))
    drop = prof["drop_m"] if profile else SPOUT_DROP_M
    md = np.r_[np.asarray(machine_dir, float)[:2], 0.0]; md = md / max(np.linalg.norm(md), 1e-9)
    lat = np.array([-md[1], md[0], 0.0])
    side_sign = float(np.sign(np.dot(np.asarray(wand_xy[:2], float) - np.asarray(spout_xy[:2], float), lat[:2]))) if wand_xy is not None else 0.0
    shift = prof["away_m"] * md - side_sign * prof.get("lateral_away_from_wand_m", 0.0) * lat
    spot = np.array([spout_xy[0], spout_xy[1], z_base + drop]) + (shift if profile else 0.0)
    ins = spot + np.asarray(off, float); pre = ins - SPOUT_SLIDE_M * np.asarray(dt, float)
    return spot, ins, pre, drop


def _wand_xy():
    """Steam-wand obstacle centre (the in-slot target shifts away from it)."""
    w = next((b for b in W.static_obstacles(geo) if b["name"] == "machine_steam_wand"), None)
    return None if w is None else w["pos"][:2]


def _rot_z(v, ang):
    """Rotate a 3-vector about the world vertical by ang (rad)."""
    c, s = math.cos(ang), math.sin(ang); v = np.asarray(v, float); return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def _tool_axis(cand):
    return np.array([math.cos(cand["yaw"]), math.sin(cand["yaw"]), 0.0])


READY = {}          # fixBuild3c: per-episode READY configuration per arm (ep._ready holds it; this dict is unused across episodes)


def _rank1(side, q_now, pose, obs, osph):
    """Best goal-set IK solution for one pose seeded from q_now: (q, travel_deg J1-6, j7_deg) or None."""
    try:
        rk = pl.call("ik_rank", side=side, q_now=list(map(float, q_now))[:7], poses=[pose], obstacles=obs, other_spheres=osph)
    except Exception:
        return None
    pp = rk.get("per_pose") or []
    return (list(pp[0]["q"]), float(pp[0]["travel_deg"]), float(pp[0].get("j7_deg", 0.0))) if pp else None


def _ready_stall(ep, side, q_cmd, obs, osph, err):
    """fixBuild3g (3f 60001: HOME->READY slow swing, joint 3 stalled 95.7 deg short of -329 deg while the command kept moving; static
    gravity torque there is ~8 Nm of the 30 Nm drive limit, so not torque-limited). Record what the robot itself can measure: the
    measured and commanded joints and cuRobo's check of the measured configuration against the modelled world (in collision there =
    a modelled obstacle; free there = something the planner world does not contain)."""
    qm = [float(v) for v in ep.q(side).tolist()[:7]]
    d = {"error": str(err)[:300], "q_measured_deg": [round(math.degrees(v), 1) for v in qm],
         "q_commanded_deg": None if q_cmd is None else [round(math.degrees(float(v)), 1) for v in list(q_cmd)[:7]]}
    try:
        r_ = pl.call("check_path", side=side, q_path=[qm, qm], obstacles=obs, other_spheres=osph, attach=None, check_gripper=True)
        g_ = r_.get("gate") or {}
        d["check_measured"] = {"ok": bool(r_.get("success")), "status": str(r_.get("status"))[:160], "curobo_infeasible": r_.get("curobo_infeasible"),
                               "gripper": g_.get("gripper")}
    except Exception as ex_:
        d["check_measured"] = {"error": "%s: %s" % (type(ex_).__name__, str(ex_)[:120])}
    return d


def _recover_to(ep, side, q_goal, obs, osph):
    """fixBuild3g: after a stalled move, return to a known configuration (cuRobo plan_cspace from the measured joints, collision-
    checked, slow-swing policy applies) so the next skill does not start from the stalled pose."""
    r_ = pl.plan_cspace(side=side, q_start=ep.q(side).tolist(), q_goal=list(q_goal), obstacles=obs, other_spheres=osph)
    if not r_.get("success"):
        return {"ok": False, "status": str(r_.get("status") or r_.get("error"))[:120]}
    try:
        ep.phase = "recover"; ep.follow(side, r_["traj"], C.GRIPPER_OPEN)
    except TrackingError as ex_:
        return {"ok": False, "status": "recovery move stalled: %s" % str(ex_)[:160]}
    return {"ok": True, "travel_deg": round(joint_travel_deg(ep.q(side), r_["traj"]["q"]), 0)}


READY_LIMIT_MARGIN_DEG = 10.0
SETTLE_RETRY_S = 1.0               # fixBuild3i: one extra settle window before a TrackingError (XARM-SETTLE-RETRY)
XARM7_LIMITS_DEG = ((-360, 360), (-118, 120), (-360, 360), (-11, 225), (-360, 360), (-97, 180), (-360, 360))     # xarm7 URDF


def _near_limit(q, margin_deg=None):
    m = READY_LIMIT_MARGIN_DEG if margin_deg is None else margin_deg
    for v, (lo, hi) in zip(list(q)[:7], XARM7_LIMITS_DEG):
        d = math.degrees(float(v))
        if d - lo < m or hi - d < m:
            return True
    return False


def _ensure_ready(ep, side, o, goal, obs, osph, zf):
    """fixBuild3c (coordinator, 60001 root cause): from HOME the side-grasp IK of the table and slot grasps sits on a far branch
    (ranked travel 455-909 deg, joint 7 about 180 deg), so a per-skill reconfiguration over the 450 deg cap was needed. Define a
    READY configuration on the grasp branch once per episode: goal-set IK (seeded from HOME, then re-seeded from those solutions)
    for the pre-grasp poses of the table grasp of the perceived cup and of the slot grasp at the measured cup place, both at
    the first slot approach yaw; keep the candidate from which both grasps are nearest (sum of ranked IK travel, each within the
    caps), move HOME -> READY once (cuRobo plan_cspace, collision-checked, within the cap per segment; split at the joint-space
    midpoint into two checked segments if one segment would exceed it), report the travel, and return to READY between skills.
    The 450 deg cap is unchanged. Returns the diagnostic dict (also ep._ready_diag)."""
    st = getattr(ep, "_ready", None) or {}
    if side in st:
        return ep._ready_diag
    if _SPLIT["mode"] == "place" or (getattr(ep, "holding", None) or {}).get(side):
        return getattr(ep, "_ready_diag", None)
    cap = _refuse_cap()
    # fixBuild3i (3g 60001: with the slow-swing policy the refusal cap is infinite, so a READY was chosen at J2 -117.7 deg, at the
    # -118 deg limit, from which the grasps needed 568/612 deg, more than from HOME): READY candidates are scored with the FIXED grasp
    # travel caps whatever the swing policy, rejected within READY_LIMIT_MARGIN_DEG of a joint limit, and kept only if their grasp
    # travel beats HOME's
    scap = float(_fx("travel_cap_deg", 450.0)); scap7 = float(_fx("j7_travel_cap_deg", 360.0))
    diag = {"side": side, "cap_deg": cap, "score_cap_deg": scap, "score_cap_j7_deg": scap7, "limit_margin_deg": READY_LIMIT_MARGIN_DEG}
    try:
        d = _spout_dir(side, goal["xy"], SPOUT_MIXES[0]); th = math.atan2(d[1], d[0])
        gt = W.side_grasp_candidates(o, th, spread_deg=(0,), z_frac=zf)[0]
        os_ = dict(o, pos=[float(goal["xy"][0]), float(goal["xy"][1]), float(goal["z_base"])])
        gs = W.side_grasp_candidates(os_, th, spread_deg=(0,), z_frac=zf)[0]

        def pre_(g):
            return {"pos": (np.asarray(g["pos"], float) - 0.10 * _tool_axis(g) + np.array([0.0, 0.0, 0.05])).tolist(), "quat": list(g["quat"])}
        G = {"table": {"pos": list(gt["pos"]), "quat": list(gt["quat"])}, "slot": {"pos": list(gs["pos"]), "quat": list(gs["quat"])}}
        PR = {"table": pre_(gt), "slot": pre_(gs)}
        q0 = ep.q(side).tolist(); cands = []
        for k in ("table", "slot"):
            r_ = _rank1(side, q0, PR[k], obs, osph)
            if r_ is not None:
                cands.append(("%s pre-grasp from HOME" % k, r_[0]))
                for k2 in ("table", "slot"):
                    r2 = _rank1(side, r_[0], PR[k2], obs, osph)
                    if r2 is not None:
                        cands.append(("%s pre-grasp re-seeded from the %s one" % (k2, k), r2[0]))
        h_t = _rank1(side, q0, G["table"], obs, osph); h_s = _rank1(side, q0, G["slot"], obs, osph)
        home_sum = (h_t[1] if h_t else float("inf")) + (h_s[1] if h_s else float("inf"))
        scored = []; rej = {"over_cap": 0, "near_limit": 0, "not_better_than_home": 0}
        for nm, qc in cands:
            if _near_limit(qc):
                rej["near_limit"] += 1; continue
            rt = _rank1(side, qc, G["table"], obs, osph); rs = _rank1(side, qc, G["slot"], obs, osph)
            if rt is None or rt[1] > scap or rt[2] > scap7:
                rej["over_cap"] += 1; continue
            ok_s = rs is not None and rs[1] <= scap and rs[2] <= scap7
            if not ok_s or rt[1] + rs[1] >= home_sum:
                rej["not_better_than_home"] += 1; continue
            scored.append((0, rt[1] + rs[1], nm, qc, rt[1], rs[1]))
        scored.sort(key=lambda x: (x[0], x[1])); diag["rejected"] = rej; diag["home_grasp_travel_sum_deg"] = None if home_sum == float("inf") else round(home_sum, 0)
        diag["candidates"] = [{"source": s_[2], "table_grasp_travel_deg": round(s_[4], 0), "slot_grasp_travel_deg": None if s_[5] is None else round(s_[5], 0),
                               "slot_reachable": s_[0] == 0} for s_ in scored[:6]]
        diag["from_home_ranked"] = {"table": None, "slot": None}
        for k in ("table", "slot"):
            r_ = _rank1(side, q0, G[k], obs, osph); diag["from_home_ranked"][k] = None if r_ is None else round(r_[1], 0)
        # fixBuild3p (3m 60001: the HOME->READY swing passed 45 mm into the cup it was about to pick and knocked it over, then the
        # table grasp closed on nothing): the skills exclude the target cup from their obstacles for the grasp itself, but the READY
        # move is free-space travel, so the perceived cup is an obstacle there (and in the stall recovery).
        obs_mv = obs + [W.object_box(o)]
        for s_ in scored[:4]:
            qc = s_[3]; segs = []
            a_ = pl.plan_cspace(side=side, q_start=q0, q_goal=qc, obstacles=obs_mv, other_spheres=osph)
            if a_.get("success") and joint_travel_deg(q0, a_["traj"]["q"]) <= cap:
                segs = [a_["traj"]]
            else:
                qm = ((np.asarray(q0[:7]) + np.asarray(qc[:7])) / 2.0).tolist()
                m1 = pl.plan_cspace(side=side, q_start=q0, q_goal=qm, obstacles=obs_mv, other_spheres=osph)
                m2 = pl.plan_cspace(side=side, q_start=qm, q_goal=qc, obstacles=obs_mv, other_spheres=osph) if m1.get("success") else {}
                if m1.get("success") and m2.get("success") and joint_travel_deg(q0, m1["traj"]["q"]) <= cap and joint_travel_deg(qm, m2["traj"]["q"]) <= cap:
                    segs = [m1["traj"], m2["traj"]]
            if not segs:
                continue
            sl = float(_fx("stage_slowdown", 2.0)); tv = []; qs_ = q0
            try:
                for tr in segs:
                    tv.append(round(joint_travel_deg(qs_, tr["q"]), 0)); qs_ = tr["q"][-1]
                    ep.phase = "to_ready"; ep.follow(side, dict(tr, dt=tr["dt"] * sl), C.GRIPPER_OPEN)
            except TrackingError as te_:
                # fixBuild3g: never leave the arm at a stalled pose (3f 60001: every approach plan from there failed); return to the
                # start configuration, record the stall, and fall back to no READY (skills start from the start configuration)
                stl = _ready_stall(ep, side, qs_, obs_mv, osph, te_); stl["recovery"] = _recover_to(ep, side, q0, obs_mv, osph)
                diag["stall"] = stl; _fallback("XARM-READY-STALL-RECOVERED" if stl["recovery"].get("ok") else "XARM-READY-STALL",
                                              "pick", "HOME->READY move stalled (%s); recovery %s" % (str(te_)[:80], stl["recovery"]))
                diag.update(ok=False, why="READY move stalled: %s" % str(te_)[:160]); ep._ready_diag = diag
                _fallback("XARM-READY-UNAVAILABLE", "pick", diag["why"][:200] + "; skills start from the start configuration")
                return diag
            st[side] = list(qc); ep._ready = st
            diag.update(ok=True, source=s_[2], q=[round(float(v), 4) for v in qc], segments=len(segs), travel_deg=tv,
                        table_grasp_travel_from_ready_deg=round(s_[4], 0), slot_grasp_travel_from_ready_deg=None if s_[5] is None else round(s_[5], 0))
            ep._ready_diag = diag; return diag
        diag.update(ok=False, why="no READY candidate plannable within the cap (%d scored of %d)" % (len(scored), len(cands)))
    except TravelCapError as ex_:
        diag.update(ok=False, why=str(ex_)[:200])
    except Exception as ex_:
        diag.update(ok=False, why="%s: %s" % (type(ex_).__name__, str(ex_)[:160]))
    _fallback("XARM-READY-UNAVAILABLE", "pick", diag.get("why", "")[:200] + "; skills start from the current configuration")
    ep._ready_diag = diag; return diag


def _to_ready(ep, side, objects):
    """Return to this episode's READY configuration (collision-checked plan_cspace within the cap). False if none/unplannable."""
    qr = (getattr(ep, "_ready", None) or {}).get(side)
    if qr is None or (getattr(ep, "holding", None) or {}).get(side):
        return False
    other = "right" if side == "left" else "left"; osph = pl.spheres(side=other, q=ep.q(other).tolist())
    obs = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + [W.object_box(o) for o in objects]
    r_ = pl.plan_cspace(side=side, q_start=ep.q(side).tolist(), q_goal=list(qr), obstacles=obs, other_spheres=osph)
    if not r_.get("success") or joint_travel_deg(ep.q(side), r_["traj"]["q"]) > _refuse_cap():
        return False
    ep.phase = "return_ready"; ep.follow(side, r_["traj"], C.GRIPPER_OPEN); return True


def run_to_spout(ep, o=None, goal=None, side=None):
    """Side-grasp the cup on the table with the tool axis along a DIAGONAL approach into the brew recess, carry it to
    13 cm before the slot along that axis, slide in under the spout, set it on the drip tray, release and back out
    along the same axis (the fingers withdraw around the cup)."""
    sc = ep.sc; goal = goal or sc["goal"]; o = o or sc["objects"][0]; side = side or goal.get("arm") or "left"; other = "right" if side == "left" else "left"
    osph = pl.spheres(side=other, q=ep.q(other).tolist())
    obs = W.static_obstacles(geo) + W.fixture_obstacles(sc) + [W.object_box(x) for x in sc["objects"] if x["id"] != o["id"]]
    profile = (o.get("asset") or {}).get("part") == "cup"; lift = 0.05; tried = []
    h = o["dims"].get("h", 0.09); zf = max(SPOUT_GRASP_FRAC, SIDE_TCP_MIN_M / h)
    if _fx("ready_config", True):          # fixBuild3c: start the pick from READY on the grasp branch (once per episode)
        _ensure_ready(ep, side, o, goal, obs, osph, zf)
    # cup-reliability round 1: the slot needs the tool along the slot axis at insertion, but the cup is axisymmetric, so
    # the GRASP yaw may differ: grasp at a reachable yaw and turn the tool about the vertical during the carry. Pass 1 is
    # exactly the previous behaviour (grasp yaw == slot yaw); pass 2 adds re-yawed grasps (SPOUT_REGRASP_YAWS). In the
    # multitable runs 6/15 table cups had no slot-yaw side grasp reachable at all (kinematic replay).
    cand = slot = None; PRE = {}
    for regrasp in ((0,), tuple(d for d in SPOUT_REGRASP_YAWS if d != 0)):
        for mix in SPOUT_MIXES:
            d = _spout_dir(side, goal["xy"], mix); theta = math.atan2(d[1], d[0])
            for sdd in SPOUT_PICK_SPREAD:
                slot_c = W.side_grasp_candidates(o, theta + math.radians(sdd), spread_deg=(0,), z_frac=zf)[0]

                def accept(r, cand_, mix=mix, slot_c=slot_c):
                    """Before moving: is carry -> pre-slot -> slide-in plannable from the end of this grasp's lift?"""
                    dt_ = _tool_axis(slot_c); dy = slot_c["yaw"] - cand_["yaw"]
                    off_ = _rot_z(np.asarray(cand_["pos"], float) - np.asarray(o["pos"], float), dy)
                    _, ins_, pre_, _ = spout_targets(goal["xy"], goal["z_base"], off_, dt_, _machine_dir(), profile, _wand_xy())
                    hm = _held_model(o, [o["pos"][0], o["pos"][1], o["pos"][2] + lift], W.yaw_quat(o["yaw_deg"]))
                    q0 = r["lift"]["q"][-1]
                    up = {"axis_tool": HS.up_axis_in_tool(cand_["quat"], W.yaw_quat(o["yaw_deg"])), "max_tilt_deg": FILL.spill_limits(ACFG, ep.fill_fraction or 0.0)["plan_max_deg"]}
                    r2 = carry_plan(side, q0, {"pos": pre_.tolist(), "quat": slot_c["quat"]}, obs, osph, hm, up)
                    if not r2.get("success"):
                        return False, f"precheck carry {mix}: " + str(r2.get("status") or r2.get("error"))
                    hm2 = _held_model(o, (np.asarray(pre_) - off_).tolist(), W.qmul(W.yaw_quat(math.degrees(dy)), W.yaw_quat(o["yaw_deg"])))
                    r3 = pl.plan_waypoints(side=side, q_start=list(r2["traj"]["q"][-1]), waypoints=[{"pos": ins_.tolist(), "quat": slot_c["quat"]}], obstacles=obs, other_spheres=osph, attach=hm2)
                    if not r3.get("success"):
                        return False, f"precheck slide {mix}: " + str(r3.get("status") or r3.get("error"))
                    PRE[id(cand_)] = {"off": np.asarray(off_, float), "ins": np.asarray(ins_, float), "pre": np.asarray(pre_, float),
                                      "slide_clearance_mm": r3.get("held_clearance_mm")}
                    return True, None
                ep.phase = "grasp_plan"
                cand, err = _side_pick(ep, side, o, theta + math.radians(sdd), lift, osph, approach=0.07, spread=regrasp, accept=accept)
                tried.append({"mix": mix, "slot_dd": sdd, "regrasp": "slot yaw" if regrasp == (0,) else "re-yawed", "error": err})
                if cand is not None:
                    slot = slot_c; break
                if err and (err.startswith("grasp slipped") or err.startswith(BACKOUT_REFUSED)):        # fixBuild3aa: no further motion
                    return {"ok": False, "failure": err, "arm": side, "mix_tried": tried}
            if cand is not None:
                break
        if cand is not None:
            break
    if cand is None:
        return {"ok": False, "failure": "no plannable diagonal approach: " + "; ".join(str(t["error"]) for t in tried[:8]), "arm": side, "mix_tried": tried}
    if _SPLIT["mode"] == "pick":            # F8: pick ends with the verified grasp and lift; place resumes from here
        return {"ok": True, "picked": True, "failure": None, "arm": side, "skill": "run_to_spout"}
    gq = slot["quat"]; dt = _tool_axis(slot); dyaw = slot["yaw"] - cand["yaw"]
    tcp, _ = _tcp(ep, side); off = _rot_z(tcp - np.asarray(_cup_pose(ep)["pos"]), dyaw)
    spot, ins, pre, drop = spout_targets(goal["xy"], goal["z_base"], off, dt, _machine_dir(), profile, _wand_xy())
    from crossbot.datagen import spawn_height as _SH
    pc = PRE.get(id(cand)) or {}
    diag = {"fix": dict(FIX), "precheck_slide_clearance_mm": pc.get("slide_clearance_mm"),
            "inhand_offset_minus_precheck_mm": [round(float(v) * 1000, 2) for v in (off - pc["off"])] if pc else None,
            "insert_minus_precheck_insert_mm": [round(float(v) * 1000, 2) for v in (ins - pc["ins"])] if pc else None,
            "cup_tilt_after_lift_deg": round(float(_SH.tilt_deg(_cup_pose(ep)["quat"])), 2)}
    if _fx("use_precheck_insert") and pc:          # fix: execute the TCP insert that the precheck validated (cup lands off by the in-hand shift)
        ins, pre = pc["ins"].copy(), pc["pre"].copy(); diag["used_precheck_insert"] = True
    ep.holding[side] = _holding(o)
    ep.phase = "carry"; ep.tilt_guard.active = True
    r2 = carry_plan(side, ep.q(side).tolist(), {"pos": pre.tolist(), "quat": gq}, obs, osph, held(ep, o), _upright(ep, side), _other_held(ep, side))
    if not r2.get("success"):
        diag["carry_diag"] = _carry_diag(side, ep.q(side).tolist(), {"pos": pre.tolist(), "quat": gq}, obs, osph, held(ep, o), _other_held(ep, side))
        diag["carry_reply"] = {k_: v_ for k_, v_ in r2.items() if k_ not in ("traj", "rejected_traj") and len(json.dumps(v_, default=str)) < 800}
        return {"ok": False, "failure": "plan carry: " + str(r2.get("status") or r2.get("error")), "arm": side, "mix": mix, "diag": diag}
    ctraj = r2["traj"] if not _fx("carry_slowdown") else dict(r2["traj"], dt=r2["traj"]["dt"] * float(_fx("carry_slowdown")))
    held_follow(ep, side, ctraj, C.GRIPPER_CLOSED, ep.time_scaling)
    if _fx("settle_before_slide_s"):               # fix: hold still before planning the slide (arm lag / cup still moving in hand)
        ep.step(int(float(_fx("settle_before_slide_s")) * PHYS_HZ))
    tcp_s, _ = _tcp(ep, side); bp_s = _cup_pose(ep)
    diag.update({"cup_tilt_at_slide_start_deg": round(float(_SH.tilt_deg(bp_s["quat"])), 2),
                 "joint_err_at_slide_start_deg": round(float(np.max(np.abs(np.degrees(ep.tgt[side][0] - ep.q(side))))), 3),
                 "tcp_minus_pre_mm": [round(float(v) * 1000, 1) for v in (np.asarray(tcp_s) - pre)],
                 "inhand_offset_at_slide_minus_precheck_mm": [round(float(v) * 1000, 2) for v in (_rot_z(np.asarray(tcp_s) - np.asarray(bp_s["pos"]), dyaw) - pc["off"])] if pc else None})
    ep.phase = "slide_in"
    r3 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": ins.tolist(), "quat": gq}], obstacles=obs, other_spheres=osph, attach=held(ep, o),
                           other_held=_other_held(ep, side))
    diag["slide_reply"] = {k: (v if not isinstance(v, (list, dict)) or len(json.dumps(v, default=str)) < 600 else "<large>") for k, v in r3.items() if k != "traj"}
    if not r3.get("success") and _fx("slide_retry"):   # fix: closed-loop retry of the slide target in small steps (same checks)
        lat_ = np.array([-dt[1], dt[0], 0.0]); diag["slide_retry"] = []
        for a_, l_, z_ in ((0, -2, 0), (0, 2, 0), (0, -4, 0), (0, 4, 0), (2, 0, 0), (-2, 0, 0), (0, 0, 2), (0, -6, 0), (0, 6, 0), (-4, 0, 0)):
            ins2 = ins + (a_ * dt + l_ * lat_ + np.array([0.0, 0.0, z_])) / 1000.0
            r3 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": ins2.tolist(), "quat": gq}], obstacles=obs, other_spheres=osph,
                                   attach=held(ep, o), other_held=_other_held(ep, side))
            diag["slide_retry"].append({"delta_mm": [a_, l_, z_], "ok": bool(r3.get("success")), "status": str(r3.get("status") or r3.get("error"))})
            if r3.get("success"):
                ins = ins2; break
    if not r3.get("success"):
        return {"ok": False, "failure": "plan slide in: " + str(r3.get("status") or r3.get("error")), "arm": side, "mix": mix, "diag": diag}
    held_follow(ep, side, r3["traj"], C.GRIPPER_CLOSED, ep.time_scaling)
    tcp_in, _ = _tcp(ep, side)
    ep.phase = "lower"
    low = ins - np.array([0.0, 0.0, drop - SPOUT_RELEASE_M])
    r3b = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": low.tolist(), "quat": gq}], obstacles=obs, other_spheres=osph,
                            attach=held_on(ep, o, obs, spot[:2], goal["z_base"]), other_held=_other_held(ep, side))
    if r3b.get("success"):
        held_follow(ep, side, r3b["traj"], C.GRIPPER_CLOSED, ep.time_scaling)
    tcp_low, _ = _tcp(ep, side)
    ep.phase = "release"; ep.tilt_guard.active = False; ep.holding[side] = None; ep.grip(side, C.GRIPPER_OPEN, 0.6)
    ep.phase = "slide_out"
    tcp, _ = _tcp(ep, side)
    # released: no held object, but the fingers withdraw past the steam wand -> fingers enabled + gripper gate
    r4 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (tcp - SPOUT_SLIDE_M * dt).tolist(), "quat": gq}], obstacles=obs, other_spheres=osph,
                           disable_contact=False, check_gripper=True)
    if r4.get("success"):
        ep.follow(side, r4["traj"], C.GRIPPER_OPEN)
    ep.phase = "settle"; ep.step(int(0.8 * PHYS_HZ))
    s = cfg["tasks"]["cup_place"]["success"]
    chk = success.placed(ep.track[-12:], spot[:2].tolist(), goal["z_base"], s["pos_tol_m"], s["upright_tol_deg"], s["stable_s"], ep.grip_closed[-12:], REC_HZ)
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(dt, -np.r_[_machine_dir()[:2], 0.0]))))))
    return {"ok": bool(chk["ok"]), "failure": chk.get("reason"), "check": chk, "arm": side, "slide_out_planned": bool(r4.get("success")), "diag": diag,
            "target": {"model": "profile_spheres" if profile else "box_fit", "drop_m": drop, "cup_axis_to_outlet_mm": round(float(np.linalg.norm(spot[:2] - np.asarray(goal["xy"]))) * 1000, 1),
                       "carry_upright_fallback": bool(r2.get("upright_fallback")), "carry_max_tilt_deg": r2.get("max_tilt_deg"), "slide_held_clearance_mm": r3.get("held_clearance_mm")},
            "approach": {"mix": list(mix), "regrasp_yaw_deg": round(math.degrees(dyaw), 1), "tool_axis_xy": [round(float(v), 3) for v in dt[:2]], "angle_from_straight_in_deg": round(ang, 1),
                         "tcp_minus_commanded_insert_mm": [round(float(v) * 1000, 1) for v in (np.asarray(tcp_in) - ins)],
                         "lower_planned": bool(r3b.get("success")), "tcp_minus_commanded_lower_mm": [round(float(v) * 1000, 1) for v in (np.asarray(tcp_low) - low)]}, "mix_tried": tried}


ESCAPE_DZ_M = (0.008, 0.012, 0.02)       # fixBuild3y: straight lifts tried to leave a start inside the planner's margin
ESCAPE_MAX_JOINT_DEG = 6.0
PICK_START_NEAR_M = 0.05


def _tool_dir_from_quat(quat):
    """Tool approach axis (gripper z) from a planner wxyz quaternion."""
    w, x, y, z = [float(v) for v in quat]
    return np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])


def _attach_moved(side, attach, q_ref, q_new):
    """fixBuild3ad: a held payload given in the world frame at joints q_ref, re-expressed after the tool moved to q_new (rigid
    transform of the tool pose by planner FK; box pose and explicit spheres). Unchanged when q_new equals q_ref."""
    if attach is None or np.allclose(np.asarray(q_ref, float)[:7], np.asarray(q_new, float)[:7], atol=1e-7):
        return attach
    fa = pl.fk(side=side, q=[float(v) for v in list(q_ref)[:7]]); fb = pl.fk(side=side, q=[float(v) for v in list(q_new)[:7]])
    Ra, Rb = _qmat(fa["quat"]), _qmat(fb["quat"]); pa, pb = np.asarray(fa["pos"], float), np.asarray(fb["pos"], float); Rd = Rb @ Ra.T
    mv = lambda p_: (Rd @ (np.asarray(p_, float) - pa) + pb).tolist()
    qa_ = list(fa["quat"]); qd_ = W.qmul(list(fb["quat"]), [qa_[0], -qa_[1], -qa_[2], -qa_[3]])
    out = dict(attach)
    if attach.get("box") is not None:
        b_ = dict(attach["box"]); b_["pos"] = mv(b_["pos"]); b_["quat"] = W.qmul(qd_, list(b_.get("quat") or [1.0, 0.0, 0.0, 0.0])); out["box"] = b_
    if attach.get("spheres") is not None:
        out["spheres"] = [mv(s_[:3]) + [float(s_[3])] for s_ in attach["spheres"]]
    return out


def _escape_start(ep, side, osph, obs=None, label="retreat", attach=None, other_held=None, grip=None):
    """fixBuild3y (agentic run 6, 0009/0010/0012): after a table place with a low grasp the open gripper rested 5.07 mm above
    the table, inside cuRobo's 5 mm margin, so the START state was infeasible and every retreat plan (9 tries) and every later
    approach plan (29) failed; the open gripper stayed around the cup. If the current joints are in collision for the planner,
    lift the tool straight up a few mm (IK, joint-interpolated path, max 6 deg per joint) before planning. Accepted only if the
    path never comes closer than 1 mm to an obstacle unpadded, the margin violations are a prefix (moving away), the end state
    is free and the path is free of self-collision and joint-window limits. Labelled XARM-START-ESCAPE. None when already free.
    fixBuild3ad (agentic run 8 0009 on 77323be; 60012 on 77323be): the 8 mm lift was planned from the MEASURED joints, which sit
    below the command under gravity (J2 ~0.7 deg), so the command first dropped to the sagged pose and the arm rose only 0.6 mm
    (tool 6.93 -> 6.8 mm above the table, still inside the margin); all 9 retreat plans then failed and the open gripper stayed
    around the cup. Now (as fixBuild3ab) the lift starts from the last COMMANDED joints when the measured-to-command gap is at most
    REPICK_CMD_GAP_MAX_DEG, its target is the commanded tool pose raised by dz, and the path is certified from the measured joints
    (measured start + commanded path). After the move the MEASURED joints are checked; if they are still inside the margin the next
    larger lift is tried. With attach (held cup) the same lift frees a held-cup start (slide out of the brew head)."""
    obs = W.static_obstacles(geo) if obs is None else obs
    held_ = attach is not None; grip = C.GRIPPER_OPEN if grip is None else grip
    q_att = np.asarray(ep.q(side), float)[:7]          # the held-cup payload is given in the world at the measured start

    def _chk(qp, ob_, os_, gr_=True, kk_=None):
        # the held payload moves with the tool: re-express it at the first sample of this check (rigid tool transform from q_att)
        if kk_ is None:
            kk_ = {"other_held": other_held} if other_held is not None else {}
            if held_:
                kk_["attach"] = _attach_moved(side, attach, q_att, qp[0])
        return pl.check_path(side=side, q_path=[list(map(float, x)) for x in qp], obstacles=ob_, other_spheres=os_, check_gripper=gr_, **kk_)

    def _unp(c_):
        g_ = c_.get("gate") or {}; vs_ = [((g_.get(k_) or {}).get("unpadded_min_mm")) for k_ in (("gripper", "held") if held_ else ("gripper",))]
        vs_ = [float(v_) for v_ in vs_ if v_ is not None]
        return min(vs_) if vs_ else 0.0

    def _ob(c_):
        g_ = c_.get("gate") or {}; k_ = "held" if (held_ and (g_.get("held") or {}).get("unpadded_min_mm") is not None) else "gripper"
        return (g_.get(k_) or {}).get("unpadded_obstacle")

    qm0 = np.asarray(ep.q(side), float)[:7]
    c0 = _chk([qm0, qm0], obs, osph)
    if c0.get("success"):
        return None
    start_gap = round(_unp(c0), 2); start_obj = _ob(c0)
    cs_ = {"applied": False}
    tg_ = (getattr(ep, "tgt", None) or {}).get(side)
    if tg_ is not None and _fx("escape_command_space", 1):
        qc_ = np.asarray(tg_[0], float)[:7]; gp_ = float(np.degrees(np.abs(qc_ - qm0)).max()); cs_["gap_deg"] = round(gp_, 2)
        lim_ = float(_fx("escape_cmd_gap_max_deg", REPICK_CMD_GAP_MAX_DEG))
        if gp_ <= lim_:
            cs_["applied"] = True
        else:
            cs_["why"] = "measured-to-command gap %.2f deg over %.1f deg: lift planned from the measured joints" % (gp_, lim_)
    qbase = np.asarray(tg_[0], float)[:7] if cs_["applied"] else qm0
    f0 = pl.fk(side=side, q=qbase.tolist()); tcp0 = np.asarray(f0["pos"], float); tried = []; moved = None
    for dz in ESCAPE_DZ_M:
        qm = np.asarray(ep.q(side), float)[:7]
        qa = np.asarray(ep.tgt[side][0], float)[:7] if cs_["applied"] else qm
        ik = pl.ik_rank(side=side, q_now=qa.tolist(), poses=[{"pos": (tcp0 + np.array([0.0, 0.0, dz])).tolist(), "quat": list(f0["quat"])}], obstacles=obs, other_spheres=osph)
        if not ik.get("success"):
            tried.append({"dz_mm": dz * 1e3, "why": "ik: %s" % ik.get("status")}); continue
        q1 = np.asarray(ik["per_pose"][0]["q"], float); dmax = float(np.degrees(np.abs(q1 - qa)).max())
        if dmax > ESCAPE_MAX_JOINT_DEG:
            tried.append({"dz_mm": dz * 1e3, "why": "ik needs %.1f deg on one joint" % dmax}); continue
        n = max(2, int(math.ceil(dmax / 0.25)) + 1)
        path = [(qa + (q1 - qa) * t).tolist() for t in np.linspace(0.0, 1.0, n)]
        pathm = [qm.tolist()] + path if cs_["applied"] else path          # certified from the measured joints
        cf = _chk(path, [], None, False, {})
        ct = _chk(pathm, obs, osph); bad = int(ct.get("curobo_infeasible") or 0); nm = len(pathm)
        tail = _chk(pathm[bad:] if bad < nm - 1 else [pathm[-1], pathm[-1]], obs, osph) if bad < nm else {"success": False}
        zs = [pl.fk(side=side, q=p_)["pos"][2] for p_ in pathm]
        rise = all(b_ >= a_ - 1e-4 for a_, b_ in zip(zs, zs[1:]))
        unp = _unp(ct)
        why = None if (cf.get("success") and tail.get("success") and ct.get("curobo_first_infeasible") in (0, None) and rise and unp >= 1.0) else \
            "not accepted: self/limits %s, free tail %s, rises %s, unpadded min %.2f mm" % (cf.get("success"), tail.get("success"), rise, unp)
        if why:
            tried.append({"dz_mm": dz * 1e3, "why": why}); continue
        tr_ = {"q": path, "dt": max(0.05, (dz / 0.01) / (n - 1))}
        held_follow(ep, side, tr_, grip) if held_ else ep.follow(side, tr_, grip)
        qe = np.asarray(ep.q(side), float)[:7]; ce = _chk([qe, qe], obs, osph)
        moved = {"dz_mm": round(dz * 1e3, 1), "joint_max_deg": round(dmax, 2), "samples": n, "in_margin_prefix": bad,
                 "measured_end_free": bool(ce.get("success")), "measured_end_gap_mm": round(_unp(ce), 2),
                 "measured_rise_mm": round((pl.fk(side=side, q=qe.tolist())["pos"][2] - pl.fk(side=side, q=qm0.tolist())["pos"][2]) * 1e3, 1)}
        if ce.get("success"):
            out = dict(moved, ok=True, command_space=cs_, start_gripper_gap_mm=start_gap, start_obstacle=start_obj, tried=tried, held=held_)
            _fallback("XARM-START-ESCAPE", label, "start state inside the planner margin (%s, %s mm unpadded): straight %.0f mm lift%s before planning; measured end %.1f mm"
                      % (start_obj, start_gap, dz * 1e3, " in command space" if cs_["applied"] else "", moved["measured_end_gap_mm"]))
            return out
        tried.append(dict(moved, why="moved; measured end still inside the margin"))
    if moved is not None:
        _fallback("XARM-START-ESCAPE", label, "start state inside the planner margin (%s, %s mm unpadded): lifted up to %.0f mm%s but the measured end is still inside the margin (%.1f mm)"
                  % (start_obj, start_gap, moved["dz_mm"], " in command space" if cs_["applied"] else "", moved["measured_end_gap_mm"]))
    return {"ok": False, "moved": moved is not None, "command_space": cs_, "start_gripper_gap_mm": start_gap, "start_obstacle": start_obj, "tried": tried,
            "status": c0.get("status"), "held": held_}


OTHER_ARM_NEAR_M = 0.10           # fixBuild3ad: the other arm's measured spheres closer than this to the cup column -> clear it before a pick
OTHER_ARM_CLEAR_FAILED = "OTHER-ARM-CLEAR-FAILED"   # fixBuild3ad: distinct pick outcome: the other arm could not be cleared, nothing moved for the pick


def _arm_near_object(ep, side, xyz, h=0.10, r=0.045):
    """fixBuild3ad: smallest gap (m) between the arm's collision spheres at its MEASURED joints (planner FK) and the cup column at
    the remembered position (radius r, height h). Shared memory + own joint encoders only; no simulator state."""
    best = None
    try:
        c0 = np.asarray(xyz, float)
        for s_ in pl.spheres(side=side, q=ep.q(side).tolist()):
            cx_, cy_, cz_, rr_ = [float(v) for v in s_[:4]]
            dxy = max(0.0, math.hypot(cx_ - c0[0], cy_ - c0[1]) - r)
            dzz = 0.0 if c0[2] <= cz_ <= c0[2] + h else min(abs(cz_ - c0[2]), abs(cz_ - c0[2] - h))
            d_ = math.hypot(dxy, dzz) - rr_; best = d_ if best is None else min(best, d_)
    except Exception as ex_:
        return {"near": None, "error": "%s: %s" % (type(ex_).__name__, str(ex_)[:120])}
    lim_ = float(_fx("other_arm_near_m", OTHER_ARM_NEAR_M))
    return {"near": best is not None and best < lim_, "min_gap_m": None if best is None else round(best, 3), "limit_m": lim_}


def _pick_start_free(ep, side, src_xyz, cup_h=0.10, reset_backout=True):
    """fixBuild3y (agentic run 6 0010/0012): a pick that starts with the open gripper still at the cup (an earlier release
    without retreat) cannot plan any approach: the start is inside the cup and support. Before planning: escape a start inside
    the planner margin (_escape_start), and when the tool is at the remembered cup (xy within 5 cm, at grasp height) back off
    along the tool axis (_retreat). Remembered cup position only (shared memory), no simulator state. None when not needed."""
    other = "right" if side == "left" else "left"; osph = pl.spheres(side=other, q=ep.q(other).tolist())
    esc = _escape_start(ep, side, osph, label="pick.start")
    if reset_backout and (esc is None or esc.get("ok")):          # fixBuild3aa: the start is validated free (or escaped by a certified lift): planned motion may resume
        ep._backout_refused = None
    f = pl.fk(side=side, q=[float(v) for v in ep.q(side)[:7]]); tcp = np.asarray(f["pos"], float)
    d_xy = float(np.linalg.norm(tcp[:2] - np.asarray(src_xyz[:2], float))); z0 = float(src_xyz[2])
    near = bool(d_xy < PICK_START_NEAR_M and z0 <= float(tcp[2]) <= z0 + cup_h + 0.03)
    if esc is None and not near:
        return None
    out = {"escape": esc, "tcp_to_cup_xy_mm": round(d_xy * 1e3, 1), "at_cup": near, "back_off": None}
    if near and (esc is None or esc.get("ok")):
        r_ = _retreat(ep, side, tcp, _tool_dir_from_quat(f["quat"]), list(f["quat"]), osph)
        out["back_off"] = {k_: r_.get(k_) for k_ in ("success", "tries", "mode", "dist_m")}
        _fallback("XARM-PICK-START-BACKOFF", "pick.start", "open gripper at the remembered cup (%.0f mm in xy) before the pick: backed off "
                  "along the tool axis (%s)" % (d_xy * 1e3, "ok" if r_.get("success") else "failed"))
    return out


def _retreat(ep, side, tcp, dt, gq, osph):
    """Back the open gripper away along the tool axis after a release (same plan as before: straight segment, static
    obstacles). chain1, opt-in FIX["retreat_retry"]: the single 10 cm plan failed intermittently (planner-only replay of
    chain5 from the recorded state: the same call succeeds on one try and fails on another), which left the arm around
    the cup for the next stage. With the knob the plan is retried, also at 8 and 12 cm."""
    # fixBuild3k: retries on by default (3h 60004: the tray retreat was not planned and the open gripper stayed around the cup)
    dists = (0.10, 0.10, 0.08, 0.12, 0.10, 0.08) if _fx("retreat_retry", True) else (0.10,)
    esc = _escape_start(ep, side, osph)          # fixBuild3y: a release inside the planner margin made every retreat plan fail
    if esc is not None and (esc.get("ok") or esc.get("moved")):         # fixBuild3ad: also after a lift that did not fully free it
        tcp = _tcp(ep, side)[0]
    for n_, d_ in enumerate(dists):
        r_ = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (tcp - d_ * dt).tolist(), "quat": gq}], obstacles=W.static_obstacles(geo), other_spheres=osph)
        if r_.get("success"):
            ep.follow(side, r_["traj"], C.GRIPPER_OPEN); return {"success": True, "tries": n_ + 1, "dist_m": d_, "escape": esc}
    # no back-off plan (intermittent; station_lowered f1: six tries failed after the handover release, the open fingers stayed
    # around the cup, the arm could not be cleared and the other arm's lift ran into it): rise straight up with the open
    # gripper until the fingers are above the rim, then the caller's clear/home motion starts from a free state
    for dz in (0.08, 0.10, 0.06):
        r_ = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (np.asarray(tcp, float) + np.array([0.0, 0.0, dz])).tolist(), "quat": gq}],
                               obstacles=W.static_obstacles(geo), other_spheres=osph)
        if r_.get("success"):
            ep.follow(side, r_["traj"], C.GRIPPER_OPEN); return {"success": True, "tries": len(dists), "mode": "vertical_lift", "dist_m": dz, "escape": esc}
    return {"success": False, "tries": len(dists) + 3, "escape": esc}


def _clear_arm(ep, side, o):
    """chain1 (opt-in FIX["clear_arm_a"]): after its last stage, move the arm back to the home TCP pose so it is out of
    the other arm's way (collision-checked free-space plan; the cup at its CURRENT pose is an obstacle). Not fatal."""
    other = "right" if side == "left" else "left"; osph = pl.spheres(side=other, q=ep.q(other).tolist())
    # every other object on the table is an obstacle too (station_lowered p3: the clear motion home swept the left arm
    # through a distractor cube, 25 deg tracking error); same object set as the side place (run_side_place)
    obs = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + [W.object_box(_obj_now(ep, o))] + \
        [W.object_box(x) for x in ep.sc["objects"] if x.get("role") == "distractor" and x is not o]
    hf = pl.fk(side=side, q=HOME.tolist()); best = None; n_ok = 0; cands_ = []
    for _ in range(5):          # fixBuild3aa (60002): the home TCP pose has several IK branches; keep the certified plan whose
        r_ = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": list(hf["pos"]), "quat": list(hf["quat"])}, obstacles=obs, other_spheres=osph)
        if not r_.get("success"):  # largest single-joint travel is smallest (then the smallest sum), not the first under 450 deg
            continue
        n_ok += 1; qa = np.asarray(r_["traj"]["q"], float)[:, :7]; tr_ = np.degrees(np.abs(qa - qa[0]).max(0)); s_ = float(tr_.sum())
        cands_.append([round(float(tr_.max()), 0), round(s_, 0)])
        if best is None or (float(tr_.max()), s_) < (best[2], best[0]):
            best = (s_, r_, float(tr_.max()))
        if float(tr_.max()) <= CLEAR_SWING_JOINT_DEG:
            break
    lifted = False
    if best is None:
        # live run1 (e2e): after the handover release the start state had no plan home; lift straight up first, then retry
        cur = pl.fk(side=side, q=ep.q(side).tolist())
        for dz in (0.06, 0.10):
            r_ = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": [cur["pos"][0], cur["pos"][1], cur["pos"][2] + dz], "quat": list(cur["quat"])},
                              obstacles=obs, other_spheres=osph)
            if r_.get("success"):
                ep.phase = "clear"; ep.follow(side, r_["traj"], C.GRIPPER_OPEN); lifted = dz; break
        if lifted:
            for _ in range(5):
                r_ = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": list(hf["pos"]), "quat": list(hf["quat"])}, obstacles=obs, other_spheres=osph)
                if r_.get("success"):
                    qa = np.asarray(r_["traj"]["q"], float)[:, :7]; tr_ = np.degrees(np.abs(qa - qa[0]).max(0)); s_ = float(tr_.sum())
                    cands_.append([round(float(tr_.max()), 0), round(s_, 0)])
                    if best is None or (float(tr_.max()), s_) < (best[2], best[0]):
                        best = (s_, r_, float(tr_.max()))
                    n_ok += 1
                    if float(tr_.max()) <= CLEAR_SWING_JOINT_DEG:
                        break
    if best is None:
        return {"ok": False, "failure": "no plan to the home pose" + (f" (also after lifting {lifted} m)" if lifted else " (lift failed too)"), "arm": side}
    ep.phase = "clear"; ep.follow(side, best[1]["traj"], C.GRIPPER_OPEN)
    return {"ok": True, "failure": None, "arm": side, "joint_travel_sum_deg": round(best[0], 0), "max_single_joint_deg": round(best[2], 0),
            "candidates_max_sum_deg": cands_, "plans_ok": n_ok, "lifted_first_m": lifted or None}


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
            qo_ = W.yaw_quat(o["yaw_deg"])
            segs_, inf_ = _slide_out_raise(side, q0, tcp0, cand["quat"], dt, obs, osph,
                                           lambda dz: _held_model(o, [o["pos"][0], o["pos"][1], o["pos"][2] + lift + dz], qo_))
            return (True, None) if segs_ else (False, f"precheck slide out {mix} (raise search {inf_['tried']}): not plannable")
        ep.phase = "grasp_plan"
        cand, err = _side_pick(ep, side, o, theta, lift, osph, approach=SPOUT_SLIDE_M, spread=RETRIEVE_SPREAD, accept=accept, slot=True)
        tried.append({"mix": mix, "error": err})
        if cand is not None:
            break
        if err and (err.startswith("grasp slipped") or err.startswith(BACKOUT_REFUSED)):        # fixBuild3aa: no further motion
            return {"ok": False, "failure": err, "arm": side, "mix_tried": tried}
    if cand is None:
        return {"ok": False, "failure": "no plannable diagonal reach-in: " + "; ".join(str(t["error"]) for t in tried), "arm": side, "mix_tried": tried}
    gq = cand["quat"]; dt = _tool_axis(cand)
    tcp, _ = _tcp(ep, side)
    ep.holding[side] = _holding(o); ep.tilt_guard.active = True
    tout_ = getattr(ep, "_taught_out", None); ep._taught_out = None
    if _SPLIT["mode"] != "place" and tout_ is not None:      # fixBuild3 teach-and-repeat: recorded slide_in reversed, held-cup time scaling
        ep.phase = "slide_out"
        held_follow(ep, side, tout_, C.GRIPPER_CLOSED, ep.time_scaling)
        _hook("after_slide_out", ep, side)
    elif _SPLIT["mode"] != "place":          # F8: in place mode the slide out already happened in pick
        ep.phase = "slide_out"
        pc_ = _cup_pose(ep)
        if _fx("slide_out_start_escape", 1):
            # fixBuild3ad (60012 on 77323be): after the replayed lift the held cup sat 1.98 mm above the base plinth (inside the margin;
            # measured arm below the command), so the start was infeasible and every slide-out and raise plan returned status none.
            # Free the start with the certified command-space lift (cup attached) before planning; the slide-out pads are unchanged.
            esc_ = _escape_start(ep, side, osph, obs=_slide_pad(obs), label="slide_out.start", attach=_held_model(o, pc_["pos"], pc_["quat"]),
                                 other_held=_other_held(ep, side), grip=C.GRIPPER_CLOSED)
            if isinstance(getattr(ep, "grasp_diag", None), dict):
                ep.grasp_diag["slide_out_escape"] = esc_
            if esc_ is not None and (esc_.get("ok") or esc_.get("moved")):
                pc_ = _cup_pose(ep); tcp, _ = _tcp(ep, side)
        segs_, inf_ = _slide_out_raise(side, ep.q(side).tolist(), tcp, gq, dt, obs, osph,
                                       lambda dz: _held_model(o, [pc_["pos"][0], pc_["pos"][1], pc_["pos"][2] + dz], pc_["quat"]),
                                       upright=_upright(ep, side), other_held=_other_held(ep, side))
        ep.slide_out_raise = inf_
        if isinstance(getattr(ep, "grasp_diag", None), dict):       # fixBuild3s: into the receipt (measured.grasp_diag)
            ep.grasp_diag["slide_out_raise"] = inf_
        if not segs_:
            return {"ok": False, "failure": "plan slide out (raise search up to 15 mm): " + json.dumps(inf_["tried"])[:300], "arm": side, "slide_out_raise": inf_}
        for tr_ in segs_:
            held_follow(ep, side, tr_, C.GRIPPER_CLOSED, ep.time_scaling)
        _hook("after_slide_out", ep, side)          # primitive mode: wrist re-observation of the cup as soon as it is out of the brew head (F9)
    if _SPLIT["mode"] == "pick":            # F8: pick from the machine slot = grasp, lift, slide out of the brew head
        return {"ok": True, "picked": True, "failure": None, "arm": side, "skill": "run_from_spout", "slide_out_raise": getattr(ep, "slide_out_raise", None)}
    if _fx("carry_start_escape", 1):
        # fixBuild3ah (60029b on c801970, handover place 0007): after the slide-out the MEASURED left arm sat 6.4 mm from stand_1
        # (elbow sphere; command 7.9 mm, measured J2 0.72 deg below the command), inside cuRobo's margin, so the carry start was
        # infeasible: ik_rank returned 0 solutions and plan_pose status none for every placing yaw. Same certified command-space
        # start escape (cup attached) as before the slide-out; None (no motion) when the measured start is already free.
        pc0_ = _cup_pose(ep)
        esc_c_ = _escape_start(ep, side, osph, obs=obs, label="carry.start", attach=_held_model(o, pc0_["pos"], pc0_["quat"]),
                               other_held=_other_held(ep, side), grip=C.GRIPPER_CLOSED)
        if isinstance(getattr(ep, "grasp_diag", None), dict):
            ep.grasp_diag["carry_start_escape"] = esc_c_
        ep.carry_start_escape = esc_c_
    tcp, _ = _tcp(ep, side); off0 = tcp - np.asarray(_cup_pose(ep)["pos"]); p0 = _cup_pose(ep)
    spot = np.array([goal["xy"][0], goal["xy"][1], goal["z_base"] + 0.003])
    # cup-reliability round 1: the placing tool yaw may differ from the reach-in yaw (axisymmetric cup): plan the carry
    # AND the descend for each placing yaw before moving, first yaw = the previous behaviour (no re-yaw)
    ep.phase = "carry"; why = []; r3 = r4 = None
    for dd in PLACE_YAW_OFFSETS:
        dy = math.radians(dd); gq_d = W.qmul(W.yaw_quat(dd), gq); off = _rot_z(off0, dy); place = spot + off; pre = place + np.array([0, 0, 0.06])
        r3 = carry_plan(side, ep.q(side).tolist(), {"pos": pre.tolist(), "quat": gq_d}, obs, osph, held(ep, o), _upright(ep, side), _other_held(ep, side))
        if not r3.get("success"):
            why.append(f"carry {dd:+d}: " + str(r3.get("status") or r3.get("error"))); continue
        cup_pre = pre - off; hm = _held_model(o, cup_pre.tolist(), W.qmul(W.yaw_quat(dd), p0["quat"]))
        sup, con = place_contact(obs, goal["xy"], goal["z_base"], cup_pre)
        r4 = pl.plan_waypoints(side=side, q_start=list(r3["traj"]["q"][-1]), waypoints=[{"pos": place.tolist(), "quat": gq_d}], obstacles=obs, other_spheres=osph,
                               attach=dict(hm, support=sup, contact=con) if sup else hm, upright=_upright(ep, side), other_held=_other_held(ep, side))
        if not r4.get("success"):
            why.append(f"descend {dd:+d}: " + str(r4.get("status") or r4.get("error"))); continue
        gq = gq_d; dt = _tool_axis({"yaw": math.atan2(dt[1], dt[0]) + dy}); break
    else:
        return {"ok": False, "failure": "plan carry/descend to the goal: " + "; ".join(why[:6]), "arm": side,
                "carry_start_escape": getattr(ep, "carry_start_escape", None)}
    held_follow(ep, side, r3["traj"], C.GRIPPER_CLOSED, ep.time_scaling)
    ep.phase = "descend"
    # re-plan the descend from the measured state (the carry was executed with tracking error); same attach rules
    r4 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": place.tolist(), "quat": gq}], obstacles=obs, other_spheres=osph,
                           attach=held_on(ep, o, obs, goal["xy"], goal["z_base"]), upright=_upright(ep, side), other_held=_other_held(ep, side))
    if not r4.get("success"):
        return {"ok": False, "failure": "plan descend: " + str(r4.get("status") or r4.get("error")), "arm": side}
    held_follow(ep, side, r4["traj"], C.GRIPPER_CLOSED, ep.time_scaling)
    ep.phase = "release"; ep.tilt_guard.active = False; ep.holding[side] = None; ep.grip(side, C.GRIPPER_OPEN, 0.6)
    tcp, _ = _tcp(ep, side)
    ep.phase = "retreat"
    r5 = _retreat(ep, side, tcp, dt, gq, osph)
    ep.phase = "settle"; ep.step(int(0.8 * PHYS_HZ))
    s = cfg["tasks"]["cup_place"]["success"]
    chk = success.placed(ep.track[-12:], goal["xy"], goal["z_base"], s["pos_tol_m"], s["upright_tol_deg"], s["stable_s"], ep.grip_closed[-12:], REC_HZ)
    return {"ok": bool(chk["ok"]), "failure": chk.get("reason"), "check": chk, "arm": side, "retreat_planned": bool(r5.get("success")), "mix": list(mix), "mix_tried": tried,
            "carry_start_escape": getattr(ep, "carry_start_escape", None)}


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
    ep.chain_stage = "to_spout"
    r = run_to_spout(ep, o=o0, goal=spout, side=a_arm); r["stage"] = "to_spout"; stages.append(r)
    if not r["ok"]:
        return done(False, "to_spout: " + str(r.get("failure")))
    if "press_one_cup" in (goal.get("chain") or []):
        ep.chain_stage = "press"
        r = run_press(ep, button="one_cup", expect={"brewing": "one_cup"}, side=a_arm); r["stage"] = "press_one_cup"; stages.append(r)
        if not r["ok"]:
            return done(False, "press_one_cup: " + str(r.get("failure")))
        if "wait_brew" in goal["chain"]:
            ep.phase = "wait_brew"; ep.chain_stage = "fill"; t_end = ep.panel.state.t_busy_until; n = 0
            while ep.panel.state.brewing and n < int(40 * PHYS_HZ):
                ep.step(SUB); n += SUB
            # chain1: update_brew_fill only runs while the machine is brewing and steps the level in >= 1 % increments, so the
            # last increment (to the target at t = brew duration) is skipped when the brew timer ends first (seen: 0.9867).
            # If the cup stood under the outlet for the whole brew, complete the linear ramp to its end value.
            if ep.fill_dynamic and not ep.panel.state.brewing and 0.0 < BREW_TARGET_FRACTION - (ep.fill_fraction or 0.0) <= 0.02 \
                    and not any(b_.get("event") == "cup_not_under_spout" for b_ in ep.brew_log):
                p_ = ep.set_fill(BREW_TARGET_FRACTION)
                ep.brew_log.append({"t": round(ep.k / PHYS_HZ, 3), "fraction": BREW_TARGET_FRACTION, "volume_ml": round(p_["volume_ml"], 1), "mass_kg": round(p_["mass_kg"], 5), "event": "brew_end_final_step"})
                ep.step(SUB)
            filled = (not ep.fill_dynamic) or (ep.fill_fraction or 0.0) >= BREW_TARGET_FRACTION - 1e-6
            stages.append({"stage": "wait_brew", "ok": (not ep.panel.state.brewing) and filled, "waited_sim_s": round(n / PHYS_HZ, 2), "t_busy_until": t_end,
                           "fill_fraction": ep.fill_fraction, "fill_ml": ep.fill_ml, "brew_log": ep.brew_log[-12:],
                           "note": "quasi-static fill: payload mass/COM/inertia + baked level mesh rise with brew progress; no fluid simulated"})
            if not stages[-1]["ok"]:
                return done(False, "wait_brew: " + ("still brewing" if ep.panel.state.brewing else f"cup not filled (fraction {ep.fill_fraction}); see brew_log"))
    ep.chain_stage = "to_handover"
    r = run_from_spout(ep, o=_obj_now(ep, o0), goal={"type": "place", "xy": goal["xy"], "z_base": goal["z_base"]}, side=a_arm)
    r["stage"] = "to_handover"; stages.append(r)
    if not r["ok"]:
        return done(False, "to_handover: " + str(r.get("failure")))
    if ep.lid_path:          # serving: the OTHER arm closes the lid on the filled cup at the handover spot
        ep.chain_stage = "lid"
        r = run_lid_close(ep, o0, b_arm); r["stage"] = "lid_close"; stages.append(r)
        if not r["ok"]:
            return done(False, "lid_close: " + str(r.get("failure")))
    if a.then_tray and _fx("clear_arm_a"):
        r = _clear_arm(ep, a_arm, o0); r["stage"] = "arm_a_clear"; stages.append(r)
    if a.then_tray:
        t = sc["fixtures"]["tray"]
        tray_goal = {"type": "place", "xy": [float(t["pos"][0]), float(t["pos"][1])], "z_base": float(t["pos"][2]) + randomize.TRAY_BASE_M, "arm": b_arm}
        ep.chain_stage = "to_tray"
        if ep.lid_path:
            r = run_side_place(ep, _obj_now(ep, o0), tray_goal, b_arm, lidded=True)
            rel = lid_relation(ep, ep.obj_path); r["lid_relation_at_tray"] = rel; r["lid_still_seated"] = _seated(rel); r["ok"] = bool(r["ok"]) and _seated(rel)
        else:            # open cup (lid parked): the same open-cup tray skill as cup_place_open/handover_to_tray_open
            r = run_side_place(ep, _obj_now(ep, o0), tray_goal, b_arm, lidded=False)
        r["stage"] = "handover_to_tray"; stages.append(r)
        if not r["ok"]:
            return done(False, "handover_to_tray: " + str(r.get("failure")))
    return done(True)


BREW_TARGET_FRACTION = 1.0    # one_cup brews to the cup's usable full volume (no brew volume in the station model; assumption)
LID_FRAME_BASE = 0.0933       # derived lid file: flange bottom above the (cup) frame origin
# size variants (cup-size-variants): multitable.py installs the scaled values per table/episode; defaults = 1.00x
LID_GRIP = None                # crossbot.datagen.lid grip dims (None = lid.LID, 1.00x)
LID_SPHERE_LAYOUT = None       # held-lid sphere layout (None = held_spheres.LID_LAYOUT, 1.00x)
LID_SEAT_PLANE_Z = None        # seat-plane height for the reported seat_plane_offset (None = lid.SEAT_PLANE_Z, 1.00x)
LID_ALIGN_ABOVE_M = 0.022  # align the lid this far above the seat (was 15 mm in lid_v16): at 15 mm the skirt is only 0.6 mm
                           # above the padded cup box, so no held-lid model can be checked there (round 6, docs section 9)
LID_SEAT_DEPTH_TOL_M = 0.001   # seat contact: lid base may reach at most 1 mm below its scanned seated height
LID_SEAT_BAND_M = 0.021        # lid spheres may overlap the (padded) cup only while the lid base is within this band
LID_SEAT_LATERAL_TOL_M = 0.0015  # ... and with the lid axis within 1.5 mm of the cup axis (align check: 1.2 mm)
LID_CLOSE_RATE = 0.30         # rad/s drive ramp when closing on the lid (~12 mm/s pad speed); default grip() uses 0.9
LID_SQUEEZE_RAD = 0.01        # force-limited close lead on the lid (default 0.06; 0.02 in round 2)
LID_PRECLOSE_SETTLE_S = 1.0   # hold before the measured pre-close check (lid_v10: TCP sank 5.6 mm after follow() returned)
LID_SEAT_TOL = {"z_m": 0.001, "xy_m": 0.0015, "tilt_deg": 3.0}   # rel. to the seated (scanned) pose; flange-to-bead clearance 0.8-1.2 mm


def _lid_now(ep):
    p = T.body_pose(ep.lid_path); o = json.loads(json.dumps(ep.lid, default=list))
    o["pos"] = [p["pos"][0], p["pos"][1], p["pos"][2] + LID_FRAME_BASE]; o["yaw_deg"] = float(_yaw_of(p["quat"])); return o, p


def lid_relation(ep, cup_path):
    """Lid frame relative to the cup frame (both rigid bodies): seated pose = identity (scan)."""
    c = T.body_pose(cup_path); l_ = T.body_pose(ep.lid_path)
    rel = np.asarray(l_["pos"]) - np.asarray(c["pos"])
    def zaxis(q):
        w, x, y, z = q; return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(zaxis(l_["quat"]), zaxis(c["quat"])))))))
    return {"rel_mm": [round(float(v) * 1000, 2) for v in rel], "xy_mm": round(float(np.linalg.norm(rel[:2])) * 1000, 2),
            "z_mm": round(float(rel[2]) * 1000, 2), "tilt_rel_cup_deg": round(ang, 2)}


def _seated(r):
    return abs(r["z_mm"]) <= LID_SEAT_TOL["z_m"] * 1000 and r["xy_mm"] <= LID_SEAT_TOL["xy_m"] * 1000 and r["tilt_rel_cup_deg"] <= LID_SEAT_TOL["tilt_deg"]


def held_follow(ep, side, traj, grip, log=None):
    """Follow `traj` with the lid held, uniformly time-scaled so the TCP stays within LIDM.CARRY_LIMITS (speed,
    acceleration, rotation rate; derived from the lid_v15 trace). TCP poses from the planner's FK at every 2nd sample."""
    q = traj["q"]; step = 2 if len(q) > 6 else 1; idx = list(range(0, len(q), step))
    if idx[-1] != len(q) - 1:
        idx.append(len(q) - 1)
    fk = [pl.fk(side=side, q=q[i]) for i in idx]
    ts = LIDM.time_scale_factor([f["pos"] for f in fk], [f["quat"] for f in fk], traj["dt"] * step)
    if log is not None:
        log.append({k: round(v, 4) for k, v in ts.items()})
    try:
        ep.follow(side, dict(traj, dt=traj["dt"] * ts["s"]), grip)
    except HS.TiltAbort as ex_t:
        rr_ = _tilt_retrace(ep, side, traj, grip, ts["s"])
        ep.tilt_retrace = rr_
        raise HS.TiltAbort("%s; %s" % (ex_t, rr_.get("summary")))
    return ts


def _tilt_retrace(ep, side, traj, grip, scale):
    """fixBuild3ak (agentic run 14 0008): after a TiltAbort during a held motion, move back along the part of the path already
    executed (collision-free: the arm and the held cup just traversed it) to the motion start, with the guard suspended, so the cup
    is held as it was before the motion and the station reports a failed skill instead of ending. Same time scale as the motion."""
    def tilt_now():
        try:
            return float(success.tilt_deg(_tilt_pose(ep)["quat"]))
        except Exception:
            return None
    t0 = tilt_now(); rec = {"tilt_at_abort_deg": None if t0 is None else round(t0, 2), "phase": getattr(ep, "phase", None)}
    if not _fx("tilt_retrace", 1):
        rec["summary"] = "no retrace (tilt_retrace=0)"; return rec
    Q = np.asarray(traj["q"], float)
    if Q.ndim != 2 or len(Q) == 0:
        rec["summary"] = "no executed path to retrace"; return rec
    qm = np.asarray(ep.q(side), float)[:Q.shape[1]]
    i = int(np.argmin(np.abs(Q - qm[None]).max(axis=1)))
    back = [qm.tolist()] + Q[i::-1].tolist()
    g = getattr(ep, "tilt_guard", None); was = bool(g is not None and g.active); ph = ep.phase
    if g is not None:
        g.active = False
    ep.phase = "tilt_retrace"
    try:
        ep.follow(side, {"q": back, "dt": float(traj["dt"]) * float(scale)}, grip)
    except Exception as ex_r:
        rec["retrace_error"] = "%s: %s" % (type(ex_r).__name__, str(ex_r)[:200])
    finally:
        ep.phase = ph
        if g is not None:
            g.active = was
    t1 = tilt_now()
    rec.update({"path_index": i, "path_len": int(len(Q)), "retraced_points": len(back), "tilt_after_deg": None if t1 is None else round(t1, 2),
                "source": "robot estimate (joint FK times the in-hand offset)"})
    rec["summary"] = "retraced %d of %d path points to the motion start, held cup tilt %s -> %s deg (robot estimate)%s" % (
        i + 1, len(Q), rec["tilt_at_abort_deg"], rec["tilt_after_deg"], "; retrace error: " + rec["retrace_error"] if "retrace_error" in rec else "")
    return rec


def lid_grasp_order(cands, lid_xy, cup_xy):
    """Top-down lid grasps ordered by |cos| between the finger-closing axis (world yaw = cand yaw) and the lid->cup
    direction: closing axis perpendicular to the cup first, so neither knuckle swings toward the cup."""
    u = np.asarray(cup_xy[:2], float) - np.asarray(lid_xy[:2], float); n = float(np.linalg.norm(u))
    if n < 1e-6:
        return list(cands)
    u = u / n
    return sorted(cands, key=lambda c: abs(math.cos(c["yaw"]) * u[0] + math.sin(c["yaw"]) * u[1]))


def run_lid_close(ep, cup_o, side):
    """Arm `side` (B) closes the lid on the cup. Outside-the-flange top-down grasp (crossbot.datagen.lid.choose_lid_grasp)
    with proprioceptive correction: the tracking offset measured at the contact-free pre-grasp is added to the insert
    target, and the measured TCP must be inside the lateral/tip-height tolerance before the gripper closes (else the
    attempt stops without closing). The lid is carried over the cup, its xy aligned to the cup from the simulator poses
    (privileged) at 15 mm above the seat, lowered straight to 1 mm above the seat, released, and verified: seated (z
    within 1 mm, xy within 1.5 mm, tilt within 3 deg of the scanned seated pose) right after release AND after 1.5 s
    with both grippers away. Retention is the asset's gravity slip fit; no attachment, weld, fixed joint or teleport."""
    other = "right" if side == "left" else "left"; cup_path = ep.obj_path
    osph = pl.spheres(side=other, q=ep.q(other).tolist())
    lid_o, _ = _lid_now(ep); cup_now = _obj_now(ep, cup_o); base_z = lid_o["pos"][2]
    cup_box = W.object_box(cup_now, name="cup")
    others = [W.object_box(x) for x in ep.sc["objects"] if x.get("role") == "distractor"]
    gc_ = LIDM.choose_lid_grasp(LID_GRIP)
    out = {"ok": False, "arm": side, "grasp": gc_["choice"], "grasp_choice": gc_}
    band = gc_["options"][gc_["choice"]]["tip_band_m"]; lat_tol = 0.0025

    def fail(msg, **kw):
        ep.lid_state = "failed"; out.update(kw); out["failure"] = msg; return out
    ep.phase = "lid_grasp_plan"; ep.lid_state = "staged"
    # cup-reliability round 1: the lid lift is planned with the fingers enabled (round 6), so a grasp whose closing axis
    # points at the cup starts the lift with a knuckle inside the padded cup box (multitable: 7/14 lid stages "plan lid
    # lift: None"). Try the grasp yaws one at a time, closing axis most perpendicular to the lid->cup direction first,
    # and accept a grasp only if the held-lid lift off the table (fingers enabled, table contact band) plans from it.
    cands = lid_grasp_order(W.grasp_candidates(lid_o), lid_o["pos"], cup_now["pos"])
    obs_g = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + others + [cup_box, W.object_box(lid_o, name="grasp_target")]
    obs_l0 = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + others + [cup_box]
    r = {}; why = []; gi = None
    for k, gc in enumerate(cands):
        r = pl.plan_grasp(side=side, q_start=ep.q(side).tolist(), grasps=[gc], obstacles=obs_g, other_spheres=osph, approach=0.06, lift=0.06)
        if not r.get("success"):
            why.append(f"yaw {math.degrees(gc['yaw']):.0f}: " + str(r.get("status") or r.get("error"))); continue
        lb0 = W.object_box(lid_o, name="carried"); lb0["pos"] = [lid_o["pos"][0], lid_o["pos"][1], lid_o["pos"][2] + lb0["dims"][2] / 2]
        lp0 = T.body_pose(ep.lid_path); base0 = HS.lid_base_point(lp0["pos"], lp0["quat"], LID_FRAME_BASE)
        pre_att = {"box": lb0, "spheres": HS.spheres_world(HS.lid_spheres(LID_FRAME_BASE), lp0["pos"], lp0["quat"])}
        names0, con0 = place_contact(obs_l0, base0[:2], base0[2], base0)
        if names0:
            pre_att["support"] = names0; pre_att["contact"] = con0
        qg = r["grasp"]["q"][-1]; fg = pl.fk(side=side, q=qg)
        rl0 = pl.plan_waypoints(side=side, q_start=list(qg), waypoints=[{"pos": (np.asarray(fg["pos"]) + np.array([0, 0, 0.06])).tolist(), "quat": gc["quat"]}],
                                obstacles=obs_l0, other_spheres=osph, attach=pre_att)
        if not rl0.get("success"):
            why.append(f"yaw {math.degrees(gc['yaw']):.0f}: precheck lift " + str(rl0.get("status"))); r = {}; continue
        gi = k; break
    if gi is None:
        return fail("plan lid grasp: " + "; ".join(why[:6]))
    out["grasp_yaw_tried"] = len(why) + 1
    want = np.asarray(cands[gi]["pos"], float); gq = cands[gi]["quat"]
    ep.phase = "lid_approach"; ep.follow(side, r["approach"], C.GRIPPER_OPEN)
    # tracking offset at the contact-free pre-grasp (end of the approach), measured from the TCP (proprioception) in the
    # steady state (lid_v11: the arm keeps sinking ~6 mm and drifting ~3.5 mm for ~1 s after follow() returns)
    ep.step(int(LID_PRECLOSE_SETTLE_S * PHYS_HZ))
    cmd_pre = np.asarray(pl.fk(side=side, q=r["approach"]["q"][-1])["pos"], float); meas_pre, _ = _tcp(ep, side)
    try:
        off = LIDM.pregrasp_offset(cmd_pre, meas_pre)
    except ValueError as ex:
        return fail(str(ex))
    out["pregrasp_offset_mm"] = [round(float(v) * 1000, 2) for v in off]
    ep.phase = "lid_insert"; checks = []; cmd = want + off
    for k in range(3):
        if k > 0:          # accumulate: next command = last command + remaining measured error (lid_v11 re-commanded `want`)
            tcp, _ = _tcp(ep, side); cmd = cmd + (want - tcp)
        tgt = cmd
        ri = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": tgt.tolist(), "quat": gq}], obstacles=W.static_obstacles(geo), other_spheres=osph)
        if not ri.get("success"):
            return fail("plan lid insert: " + str(ri.get("status") or ri.get("error")), insert_checks=checks)
        ep.follow(side, ri["traj"], C.GRIPPER_OPEN)
        # lid_v10: after follow() returned, the TCP kept sinking 5.6 mm during a 2 s close and the descending tips reached
        # the table. Hold the target and let the arm settle before measuring, so the check sees the steady state.
        ep.step(int(LID_PRECLOSE_SETTLE_S * PHYS_HZ))
        tcp, _ = _tcp(ep, side); chk = LIDM.grasp_ready(tcp, want, base_z, lat_tol, band); checks.append({kk: (round(v * 1000, 2) if isinstance(v, float) else v) for kk, v in chk.items() if kk != "tip_band_m"})
        if chk["ok"]:
            break
        ep.phase = "lid_pregrasp_correct"
    out["insert_checks_mm"] = checks
    if not checks[-1]["ok"]:
        tcp, _ = _tcp(ep, side)
        rr = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (tcp + np.array([0, 0, 0.05])).tolist(), "quat": gq}], obstacles=W.static_obstacles(geo), other_spheres=osph)
        if rr.get("success"):
            ep.follow(side, rr["traj"], C.GRIPPER_OPEN)
        return fail("lid pre-grasp tolerance not met after 3 corrections (gripper not closed)")
    # lid_v9: the default close (0.9 rad/s, 0.06 rad squeeze lead) drove the pads ~38 mm/s into the 1.2-1.9 mm thick
    # flange slabs of a 3.9 g body and PhysX depenetration threw the lid 68 mm in one 67 ms frame. Close slowly with a
    # small force lead (contact force is bounded by the drive stiffness x lead). Documented, not a friction change.
    tcp_pre_close, _ = _tcp(ep, side)
    ep.phase = "lid_close_gripper"; ep.grip(side, C.GRIPPER_CLOSED, 1.5, squeeze=LID_SQUEEZE_RAD, rate=LID_CLOSE_RATE)
    out["tcp_drop_during_close_mm"] = round(float(tcp_pre_close[2] - _tcp(ep, side)[0][2]) * 1000, 2)
    # lid_v12: the grasp was clean (lid moved <= 0.3 mm, drive stalled at the flange) but every following ep.follow(...,
    # C.GRIPPER_CLOSED) jumped the drive target from the force-limited value to fully closed: the pads squeezed the
    # upward-narrowing flange and the 3.9 g lid shot up out of the grip and PhysX blew it away. Hold the force-limited
    # target (measured contact angle + LID_SQUEEZE_RAD) for every motion while the lid is held.
    # round 4: hold at the measured contact angle + LIDM.LID_HOLD_LEAD (0.02 rad, bounded from lid_v13; the close itself
    # still uses the 0.01 rad lead), never above the full-close target
    meas = float(ep.ctl[side].q()[ep.ctl[side].grip_idx[0]])
    g_hold = min(float(C.GRIPPER_CLOSED), meas + LIDM.LID_HOLD_LEAD); out["g_hold"] = round(g_hold / max(C.GRIPPER_CLOSED, 1e-9), 3)
    out["hold_lead_rad"] = LIDM.LID_HOLD_LEAD; out["time_scaling"] = []
    obs_l = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + others + [cup_box]
    ep.holding[side] = {"kind": "lid", "id": "lid"}     # the other arm sees the held lid (32-sphere model) as an obstacle

    def lid_held(contact=None):
        """Held lid: explicit 32-sphere model on the lid body pose (crossbot.datagen.held_spheres.lid_spheres);
        contact = 'table' (lift off the table) or 'seat' (onto the cup) adds the whitelisted support + contact band."""
        lo, lp_ = _lid_now(ep); lb = W.object_box(lo, name="carried"); lb["pos"] = [lo["pos"][0], lo["pos"][1], lo["pos"][2] + lb["dims"][2] / 2]
        m = {"box": lb, "spheres": HS.spheres_world(HS.lid_spheres(LID_FRAME_BASE, LID_SPHERE_LAYOUT), lp_["pos"], lp_["quat"])}
        base = HS.lid_base_point(lp_["pos"], lp_["quat"], LID_FRAME_BASE)
        if contact == "table":
            names, c = place_contact(obs_l, base[:2], base[2], base)
            if names:
                m["support"] = names; m["contact"] = c
        elif contact == "seat":
            cpz = T.body_pose(cup_path); rim = HS.lid_base_point(cpz["pos"], cpz["quat"], LID_FRAME_BASE)    # seated lid base = cup rim centre (tilt-aware)
            seat = float(rim[2])
            m["support"] = [cup_box["name"]]
            m["contact"] = {"kind": "lid_seat", "ref": base.tolist(), "ref_min_z": seat - LID_SEAT_DEPTH_TOL_M, "band_top_z": seat - LID_SEAT_DEPTH_TOL_M + LID_SEAT_BAND_M,
                            "lateral": {"center": [float(rim[0]), float(rim[1])], "tol": LID_SEAT_LATERAL_TOL_M}}
        return m
    ep.phase = "lid_lift"; tcp, _ = _tcp(ep, side)
    rl = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (tcp + np.array([0, 0, 0.06])).tolist(), "quat": gq}], obstacles=obs_l, other_spheres=osph,
                           attach=lid_held("table"), other_held=_other_held(ep, side))
    if not rl.get("success"):
        return fail("plan lid lift: " + str(rl.get("status") or rl.get("error")))
    held_follow(ep, side, rl["traj"], g_hold, out["time_scaling"]); ep.step(30)
    lid_o2, lp = _lid_now(ep); rise = lid_o2["pos"][2] - lid_o["pos"][2]
    tcp_l, _ = _tcp(ep, side); sep = float(np.linalg.norm(np.asarray(lid_o2["pos"]) - tcp_l))
    if sep > 0.03:
        return fail(f"lid not in the gripper after lift (lid base {sep*1000:.0f} mm from the TCP; ejected/dropped)")
    if rise < 0.04:
        return fail(f"lid grasp slipped (rose {rise*1000:.0f} mm)")
    out["lid_rise_mm"] = round(rise * 1000, 1); ep.lid_state = "grasped"
    # carry to 15 mm above the seat (flange bottom then 15 mm above the bead top): yaw alternatives (lid symmetric)
    tcp, _ = _tcp(ep, side); cp = np.asarray(T.body_pose(cup_path)["pos"]); off0 = tcp - np.asarray(lp["pos"])
    lbox = W.object_box(lid_o2, name="carried"); lbox["pos"] = [lid_o2["pos"][0], lid_o2["pos"][1], lid_o2["pos"][2] + lbox["dims"][2] / 2]
    ep.phase = "lid_carry"; why = []; r2 = {}
    for dyaw in (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0):
        Rz = np.array([[math.cos(math.radians(dyaw)), -math.sin(math.radians(dyaw)), 0], [math.sin(math.radians(dyaw)), math.cos(math.radians(dyaw)), 0], [0, 0, 1]])
        q_try = W.qmul(W.yaw_quat(dyaw), gq); pre = cp + Rz @ off0 + np.array([0, 0, LID_ALIGN_ABOVE_M + 0.04])
        r2 = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": pre.tolist(), "quat": q_try},
                          obstacles=obs_l, other_spheres=osph, attach=lid_held(), other_held=_other_held(ep, side))
        if r2.get("success"):
            gq = q_try; break
        why.append(f"yaw {dyaw:+.0f}: " + str(r2.get("status") or r2.get("error")))
    if not r2.get("success"):
        return fail("plan lid carry: " + "; ".join(why[:4]))
    out["carry_attach"] = r2.get("attach_info")
    held_follow(ep, side, r2["traj"], g_hold, out["time_scaling"])
    # straight down to 15 mm above the seat, then align xy from the simulator poses of lid and cup (privileged)
    ep.phase = "lid_align_descend"; aligns = []
    for k in range(4):
        rel = lid_relation(ep, cup_path); tcp, _ = _tcp(ep, side)
        d = -np.array(rel["rel_mm"]) / 1000.0; d[2] = (LID_ALIGN_ABOVE_M - rel["rel_mm"][2] / 1000.0)
        aligns.append({"rel_mm": rel["rel_mm"], "tilt_rel_cup_deg": rel["tilt_rel_cup_deg"]})
        if k > 0 and rel["xy_mm"] <= 0.8 and abs(rel["z_mm"] - LID_ALIGN_ABOVE_M * 1000) <= 3.0:
            break
        ra = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (tcp + d).tolist(), "quat": gq}], obstacles=obs_l, other_spheres=osph, attach=lid_held(), other_held=_other_held(ep, side))
        if not ra.get("success"):
            return fail("plan lid align: " + str(ra.get("status") or ra.get("error")), align_steps=aligns)
        held_follow(ep, side, ra["traj"], g_hold, out["time_scaling"])
    out["align_steps"] = aligns; rel = lid_relation(ep, cup_path)
    if rel["xy_mm"] > 1.2 or rel["tilt_rel_cup_deg"] > 3.0:
        return fail(f"lid not aligned over the cup before seating: {rel}", align_steps=aligns)
    ep.lid_state = "aligned"
    ep.phase = "lid_seat"; tcp, _ = _tcp(ep, side)
    rs = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (tcp - np.array([0, 0, rel["rel_mm"][2] / 1000.0 - 0.001])).tolist(), "quat": gq}],
                           obstacles=obs_l, other_spheres=osph, attach=lid_held("seat"), other_held=_other_held(ep, side))      # seat: the cup is the intended, bounded contact
    if not rs.get("success"):
        return fail("plan lid seat: " + str(rs.get("status") or rs.get("error")))
    held_follow(ep, side, rs["traj"], g_hold, out["time_scaling"])
    before = lid_relation(ep, cup_path); cup_before_release = np.asarray(T.body_pose(cup_path)["pos"])
    if abs(before["z_mm"]) <= 2.0 and before["xy_mm"] <= 1.5:
        ep.lid_state = "seated"
    ep.phase = "lid_release"; ep.holding[side] = None; ep.grip(side, C.GRIPPER_OPEN, 0.6); ep.lid_state = "released"
    tcp, _ = _tcp(ep, side)
    ep.phase = "lid_retreat"
    r4 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (tcp + np.array([0, 0, 0.06])).tolist(), "quat": gq}],
                           obstacles=W.static_obstacles(geo), other_spheres=osph)
    if r4.get("success"):
        ep.follow(side, r4["traj"], C.GRIPPER_OPEN)
    ep.phase = "lid_verify"; ep.step(int(0.5 * PHYS_HZ)); after = lid_relation(ep, cup_path)
    ep.step(int(1.5 * PHYS_HZ)); later = lid_relation(ep, cup_path)
    drift = float(np.linalg.norm(np.asarray(later["rel_mm"]) - np.asarray(after["rel_mm"])))
    cup_c = T.body_pose(cup_path); cup_moved = float(np.linalg.norm(np.asarray(cup_c["pos"])[:2] - np.asarray(cup_now["pos"][:2]))) * 1000
    gap = {s_: float(np.linalg.norm(_tcp(ep, s_)[0] - np.asarray(T.body_pose(ep.lid_path)["pos"]) - np.array([0, 0, LID_FRAME_BASE]))) for s_ in ("left", "right")}
    ok = _seated(after) and _seated(later) and drift <= 0.5 and success.tilt_deg(cup_c["quat"]) < 5.0 and min(gap.values()) > 0.03
    ep.lid_state = "verified_closed" if ok else "failed"
    cp_, lp_ = T.body_pose(ep.obj_path), T.body_pose(ep.lid_path)
    sp_ = LIDM.seat_plane_offset(cp_["pos"], cp_["quat"], lp_["pos"], lp_["quat"], z_plane=LID_SEAT_PLANE_Z)      # reported only; pass/fail unchanged
    evidence = {"relation_after_release": after, "relation_after_1p5s": later, "drift_mm": round(drift, 2), "tolerance": LID_SEAT_TOL,
                "seat_plane_after_1p5s_mm": {"xy": round(sp_["xy_m"] * 1000, 2), "dz": round(sp_["dz_m"] * 1000, 2), "origin_xy": round(sp_["origin_xy_m"] * 1000, 2),
                                             "tilt_deg": round(sp_["tilt_deg"], 2), "note": "xy at the flange/bead plane (96.5 mm); the verifier's xy is at the frame origin"},
                "both_grippers_away_min_mm": round(min(gap.values()) * 1000, 1), "retention_model": "gravity slip fit (scanned flange over bead, no snap)",
                "cup_tilt_deg": round(success.tilt_deg(cup_c["quat"]), 2), "privileged_poses": True}
    ep.serving = LIDM.serving_manifest(ok, evidence)
    out.update({"ok": bool(ok), "failure": None if ok else f"lid not verified seated: after {after}, later {later}, drift {drift:.2f} mm",
                "relation_before_release": before, "cup_moved_by_lid_phase_mm": round(cup_moved, 1),
                "cup_moved_during_release_mm": round(float(np.linalg.norm(np.asarray(cup_c["pos"]) - cup_before_release)) * 1000, 2),
                "retreat_planned": bool(r4.get("success")), **{k: v for k, v in evidence.items() if k not in ("tolerance",)}})
    return out


LIDDED_H = 0.1114             # D00864 cup + seated lid height (planner box while carrying a lidded cup)


def run_side_place(ep, o, goal, side, lidded=False):
    """Side grasp (tool horizontal, pads 59-91 mm up the cup: below the lid flange at 93 mm), lift, carry, set down on
    the goal, release, retreat along the tool axis. Used for the lidded cup, where a top-down grasp would close on
    the lid flange (widest point within the 67 mm finger span)."""
    other = "right" if side == "left" else "left"; osph = pl.spheres(side=other, q=ep.q(other).tolist())
    v = np.asarray(o["pos"][:2]) - np.asarray(geo["arm_bases"][side], float); theta = math.atan2(v[1], v[0])
    obs = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + [W.object_box(x) for x in ep.sc["objects"] if x.get("role") == "distractor"]
    lift = 0.05
    # chain1 (opt-in FIX["place_extra_dz"]): release height above the goal surface = 3 mm + this. Planner-only replay of
    # chain8/9: the straight descend to 3 mm above the 8 mm tray floor never plans (0/4; the held cup comes within 1.9 mm
    # of the padded TABLE under the tray, which is not a declared support), to 6 mm it plans 4/4 (4.9 mm clearance).
    PLACE_DZ = float(_fx("place_extra_dz", 0.0))
    # Walled support (the tray, 35 mm walls): the gripper housing (about 40 mm below the tool axis, up to ~0.3 m behind the
    # TCP) and the wrist pass over a wall at the release. From the PERCEIVED support pose and its declared dims: grasp the cup
    # higher (up to the pad limit below the rim) and try the placing yaws in order of gripper-body clearance to the walls.
    from crossbot.datagen import walled_place as WPL
    wall_t = None if lidded else WPL.walled_support(ep.sc, goal["xy"])
    h_ = float(o["dims"].get("h", 0.1)); zf_default = max(SPOUT_GRASP_FRAC, SIDE_TCP_MIN_M / h_); zf_wall = None; wall_info = {}
    yaw_order = list(PLACE_YAW_OFFSETS)
    if wall_t is not None:
        wall_top_above_floor = float(wall_t["size"][2]) - float(wall_t.get("floor", 0.008))
        need = wall_top_above_floor + WALL_HOUSING_BELOW_TCP_M + WALL_PAD_M + WALL_MARGIN_M - (0.003 + PLACE_DZ)
        cap = h_ - SIDE_PAD_HALF_M - 0.002
        zf_wall = max(zf_default, min(need, cap) / h_)
        wall_info = {"support": "tray", "wall_top_above_floor_mm": round(wall_top_above_floor * 1000, 1), "grasp_tcp_above_base_mm": round(zf_wall * h_ * 1000, 1),
                     "grasp_tcp_default_mm": round(zf_default * h_ * 1000, 1), "needed_mm": round(need * 1000, 1), "cap_mm": round(cap * 1000, 1),
                     "source": "perceived tray pose + declared dims (scene fixture)"}

    def wall_order(base_yaw):
        if wall_t is None:
            return list(PLACE_YAW_OFFSETS)
        z_tcp = goal["z_base"] + 0.003 + PLACE_DZ + zf_wall * h_
        try:      # whole arm (wrist included) against the walls; the arm base pose and home joints from the station setup
            stp = randomize.load_setup(); a_ = stp["arms"][side]
            rows = WPL.rank_place_yaws_arm(wall_t, [goal["xy"][0], goal["xy"][1], z_tcp], base_yaw, PLACE_YAW_OFFSETS, geo["arm_bases"][side],
                                           float(a_["yaw_deg"]), float(geo["top"]) + float(a_.get("pedestal_height", 0.0)), np.radians(stp["home_joints_deg"]))
            wall_info["yaw_rank_model"] = "whole arm (URDF IK + collision spheres)"
        except Exception as e_:         # model unavailable: gripper body only (stated in the result)
            rows = WPL.rank_place_yaws(wall_t, [goal["xy"][0], goal["xy"][1], z_tcp], base_yaw, PLACE_YAW_OFFSETS)
            wall_info["yaw_rank_model"] = "gripper body only (whole-arm model failed: %s)" % str(e_)[:120]
        wall_info["yaw_rank"] = [{k: r_.get(k) for k in ("dd", "theta_deg", "clear_m", "link", "wall")} for r_ in rows[:4]]
        return [r_["dd"] for r_ in rows]

    def model_at(pos, quat):
        m = _held_model(o, pos, quat)
        if lidded:      # the profile spheres do not include the lid: box fit for the lidded cup
            m.pop("spheres", None)
            m["box"]["dims"][2] = LIDDED_H + 0.005; m["box"]["pos"][2] = float(pos[2]) + m["box"]["dims"][2] / 2
        return m
    chosen = {}

    def accept(r, cand_):
        """cup-reliability round 1: before moving, is a carry + descend onto the goal plannable from this grasp's lift,
        for some placing tool yaw (the cup is axisymmetric; the tool may turn about the vertical in the carry)? The old
        code kept the pick yaw and planned the tray carry/descend only after the pick (multitable: 5/14 lidded-cup
        stages ended in an unplannable tray descend)."""
        q0 = r["lift"]["q"][-1]; off0 = np.asarray(cand_["pos"], float) - np.asarray(o["pos"], float)
        cq = W.yaw_quat(o["yaw_deg"]); why_ = "no place yaw"
        for dd in wall_order(cand_["yaw"]):
            dy = math.radians(dd); pq = W.side_grasp_candidates(o, cand_["yaw"] + dy, spread_deg=(0,), z_frac=0.5)[0]["quat"]
            off_ = _rot_z(off0, dy); place_ = np.array([goal["xy"][0], goal["xy"][1], goal["z_base"] + 0.003 + PLACE_DZ]) + off_; pre_ = place_ + np.array([0, 0, 0.06])
            hm = model_at([o["pos"][0], o["pos"][1], o["pos"][2] + lift], cq)
            up = {"axis_tool": HS.up_axis_in_tool(cand_["quat"], cq), "max_tilt_deg": FILL.spill_limits(ACFG, ep.fill_fraction or 0.0)["plan_max_deg"]}
            r2 = carry_plan(side, q0, {"pos": pre_.tolist(), "quat": pq}, obs, osph, hm, up)
            if not r2.get("success"):
                why_ = f"precheck carry {dd:+d}: " + str(r2.get("status")); continue
            cup_pre = pre_ - off_; hm2 = model_at(cup_pre.tolist(), W.qmul(W.yaw_quat(dd), cq))
            sup_, con_ = place_contact(obs, goal["xy"], goal["z_base"], cup_pre)
            att = dict(hm2, support=sup_, contact=con_) if sup_ else hm2
            r3 = pl.plan_waypoints(side=side, q_start=list(r2["traj"]["q"][-1]), waypoints=[{"pos": place_.tolist(), "quat": pq}], obstacles=obs, other_spheres=osph, attach=att)
            if not r3.get("success"):
                why_ = f"precheck descend {dd:+d}: " + str(r3.get("status")); continue
            chosen["dd"] = dd; chosen["quat"] = pq; return True, None
        return False, why_
    ep.phase = "grasp_plan"
    cand, err = _side_pick(ep, side, o, theta, lift, osph, approach=0.08, spread=SIDE_PICK_SPREAD, accept=accept, z_frac=zf_wall)
    if cand is None:
        return {"ok": False, "failure": str(err), "arm": side, "walled_support": wall_info or None}
    if wall_t is not None and _SPLIT["mode"] != "place":     # in place mode `chosen` must stay empty until the pick state is restored below
        chosen["wall_info"] = dict(wall_info, chosen_dd=chosen.get("dd"))
    if _SPLIT["mode"] == "pick":            # F8: pick ends with the verified grasp and lift
        _SPLIT["state"]["chosen"] = dict(chosen)
        return {"ok": True, "picked": True, "failure": None, "arm": side, "skill": "run_side_place", "walled_support": chosen.get("wall_info")}
    if _SPLIT["mode"] == "place" and not chosen:
        chosen.update((_SPLIT["state"] or {}).get("chosen") or {})
    dyaw = math.radians(chosen.get("dd", 0)); gq = chosen.get("quat", cand["quat"]); dt = _tool_axis({"yaw": cand["yaw"] + dyaw})
    tcp, _ = _tcp(ep, side); off = _rot_z(tcp - np.asarray(_cup_pose(ep)["pos"]), dyaw)
    place = np.array([goal["xy"][0], goal["xy"][1], goal["z_base"] + 0.003 + PLACE_DZ]) + off; pre = place + np.array([0, 0, 0.06])
    p_now = _cup_pose(ep); box = model_at(p_now["pos"], p_now["quat"])
    ep.holding[side] = _holding(o)
    ep.phase = "carry"; ep.tilt_guard.active = True
    r2 = carry_plan(side, ep.q(side).tolist(), {"pos": pre.tolist(), "quat": gq}, obs, osph, box, _upright(ep, side), _other_held(ep, side))
    if not r2.get("success") and _fx("place_yaw_retry"):
        # chain1 (opt-in): the placing yaw was chosen by the pre-move check with the ideal held model; from the measured
        # state the carry at that yaw can be unplannable while other yaws plan (planner-only replay of chain10: -30/-60 deg
        # fail, +30/+60/+90 deg plan with the same obstacles, held model and upright limit). Try the remaining yaws.
        off0_ = tcp - np.asarray(_cup_pose(ep)["pos"]); first_dd = chosen.get("dd", 0)
        for dd_ in wall_order(cand["yaw"]):
            if dd_ == first_dd:
                continue
            dy_ = math.radians(dd_); gq_ = W.side_grasp_candidates(o, cand["yaw"] + dy_, spread_deg=(0,), z_frac=0.5)[0]["quat"]
            off_ = _rot_z(off0_, dy_); place_ = np.array([goal["xy"][0], goal["xy"][1], goal["z_base"] + 0.003 + PLACE_DZ]) + off_; pre_ = place_ + np.array([0, 0, 0.06])
            r2 = carry_plan(side, ep.q(side).tolist(), {"pos": pre_.tolist(), "quat": gq_}, obs, osph, box, _upright(ep, side), _other_held(ep, side))
            if r2.get("success"):
                dyaw, gq, dt, off, place, pre = dy_, gq_, _tool_axis({"yaw": cand["yaw"] + dy_}), off_, place_, pre_
                chosen["dd"] = dd_; chosen["yaw_retry_from"] = first_dd; break
    if not r2.get("success"):
        return {"ok": False, "failure": "plan carry: " + str(r2.get("status") or r2.get("error")), "arm": side}
    held_follow(ep, side, r2["traj"], C.GRIPPER_CLOSED, ep.time_scaling)
    ep.phase = "descend"
    # the held model must be at the CURRENT cup pose: the old code reused the pre-carry box (at the handover spot) for the
    # descend at the tray, so the attached box was offset by the whole carry (a cause of "plan descend: none")
    p_now = _cup_pose(ep); box_now = model_at(p_now["pos"], p_now["quat"])
    sup, con = place_contact(obs, goal["xy"], goal["z_base"], p_now["pos"])
    box_d = dict(box_now, support=sup, contact=con) if sup else dict(box_now)
    r3 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": place.tolist(), "quat": gq}], obstacles=obs, other_spheres=osph, attach=box_d,
                           upright=_upright(ep, side), other_held=_other_held(ep, side))
    descend_fallback = False
    if not r3.get("success") and _fx("descend_fallback"):
        # chain1 (opt-in): the straight 54 mm descend onto the tray found no trajectory from the measured state (chain7/8,
        # also on retry) while a collision-checked free-space plan to the SAME place pose with the SAME held model, support
        # and obstacles succeeds (planner-only replay). Use that plan (same gates, same upright limit) instead.
        r3 = carry_plan(side, ep.q(side).tolist(), {"pos": place.tolist(), "quat": gq}, obs, osph, box_d, _upright(ep, side), _other_held(ep, side))
        descend_fallback = True
        _fallback("XARM-DESCEND-ALT", "place.descend", "straight descend unplannable; used a collision-checked free-space plan to the same "
                  "place pose (same held model, support, obstacles and upright limit), FIX descend_fallback")
    ep.descend_fallback = descend_fallback
    shift = None
    if not r3.get("success") and wall_t is not None:
        # walled support: move the release along the approach direction (away from the arm) until the gripper body clears
        # the walls, cup kept inside the inner walls; same held model, support and obstacles
        theta_p = cand["yaw"] + dyaw; cup_r = float(max(o["dims"].get("top_d", 0.0), o["dims"].get("d", 0.0))) / 2
        shift = WPL.release_shift(wall_t, place.tolist(), theta_p, cup_r)
        if shift is not None:
            place_s = place + np.array([shift["xy"][0] - place[0], shift["xy"][1] - place[1], 0.0])
            r3 = carry_plan(side, ep.q(side).tolist(), {"pos": place_s.tolist(), "quat": gq}, obs, osph, box_d, _upright(ep, side), _other_held(ep, side))
            if r3.get("success"):
                place = place_s; goal = dict(goal, xy=[float(shift["xy"][0]) - float(off[0]), float(shift["xy"][1]) - float(off[1])])
        wall_info["release_shift"] = shift
    if not r3.get("success"):
        return {"ok": False, "failure": "plan descend: " + str(r3.get("status") or r3.get("error")), "arm": side, "descend_fallback_tried": descend_fallback,
                "walled_support": (chosen.get("wall_info") or wall_info) or None}
    held_follow(ep, side, r3["traj"], C.GRIPPER_CLOSED, ep.time_scaling)
    ep.phase = "release"; ep.tilt_guard.active = False; ep.holding[side] = None; ep.grip(side, C.GRIPPER_OPEN, 0.6)
    tcp, _ = _tcp(ep, side)
    ep.phase = "retreat"
    r4 = _retreat(ep, side, tcp, dt, gq, osph)
    ep.phase = "settle"; ep.step(int(0.8 * PHYS_HZ))
    s = cfg["tasks"]["cup_place"]["success"]
    chk = success.placed(ep.track[-12:], goal["xy"], goal["z_base"], s["pos_tol_m"], s["upright_tol_deg"], s["stable_s"], ep.grip_closed[-12:], REC_HZ)
    return {"ok": bool(chk["ok"]), "failure": chk.get("reason"), "check": chk, "arm": side, "retreat_planned": bool(r4.get("success")), "retreat_mode": r4.get("mode", "back_off" if r4.get("success") else None), "retreat_tries": r4.get("tries"), "retreat_escape": r4.get("escape"), "descend_fallback": bool(getattr(ep, "descend_fallback", False)), "place_yaw_deg": chosen.get("dd", 0), "place_yaw_retry_from": chosen.get("yaw_retry_from"),
            "grasp_z_above_base_mm": round((cand["pos"][2] - o["pos"][2]) * 1000, 1), "walled_support": (chosen.get("wall_info") or wall_info) or None}


def run_open_to_tray(ep):
    """Open-cup workflow step 3 (lid parked): arm B side-grasps the OPEN cup at the handover spot and places it on the
    tray (profile-sphere held model, spill-proxy tilt limits for its fill)."""
    sc, goal = ep.sc, ep.sc["goal"]; cup = sc["objects"][0]; side = goal.get("arm") or "right"
    ep.chain_stage = "to_tray_open"
    r = run_side_place(ep, _obj_now(ep, cup), {"type": "place", "xy": goal["xy"], "z_base": goal["z_base"]}, side, lidded=False)
    r["stage"] = "to_tray_open"
    return dict(r, stages=[dict(r)], arm=side)


def run_handover_lid_tray(ep):
    """Serving after brewing: arm B closes the lid on the (full) cup at the handover spot, then carries the lidded cup to
    the tray. Success requires the lid verified seated before the carry AND still seated (relative pose) at the tray."""
    sc, goal = ep.sc, ep.sc["goal"]; cup = sc["objects"][0]; side = goal.get("arm") or "right"
    stages = []
    ep.chain_stage = "lid"
    r = run_lid_close(ep, cup, side); r["stage"] = "lid_close"; stages.append(r)
    if not r["ok"]:
        return {"ok": False, "failure": "lid_close: " + str(r.get("failure")), "stages": stages, "arm": side}
    if a.lid_only:
        return {"ok": True, "failure": None, "stages": stages, "arm": side, "note": "--lid-only: tray stage skipped"}
    cup_now = _obj_now(ep, cup)
    r = run_side_place(ep, cup_now, {"type": "place", "xy": goal["xy"], "z_base": goal["z_base"]}, side, lidded=True)
    rel = lid_relation(ep, ep.obj_path); r["lid_relation_at_tray"] = rel; r["lid_still_seated"] = _seated(rel); r["stage"] = "to_tray"; stages.append(r)
    ep.lid_state = "seated" if _seated(rel) else "failed"
    ok = bool(r["ok"]) and _seated(rel)
    return {"ok": ok, "failure": None if ok else "to_tray: " + str(r.get("failure") or f"lid unseated in carry {rel}"), "stages": stages, "arm": side}


def run_lift_hold(ep, hold_s=3.0, lift=0.05):
    """Diagnostic: side-grasp the cup with the serving approach axis, lift `lift`, hold `hold_s`, lower it back to the
    table, release, retreat. Reports rise, slip in the grasp during the hold, tilt, and the re-placed pose."""
    sc = ep.sc; o = sc["objects"][0]; side = sc["goal"].get("arm") or "left"; other = "right" if side == "left" else "left"
    osph = pl.spheres(side=other, q=ep.q(other).tolist())
    d = _spout_dir(side, sc["goal"].get("xy", o["pos"][:2]), SPOUT_MIXES[0]); theta = math.atan2(d[1], d[0])
    ep.phase = "grasp_plan"
    cand, err = _side_pick(ep, side, o, theta, lift, osph, approach=0.07, spread=(0, -10, 10, -20, 20))
    p_lift = T.body_pose(ep.obj_path); tcp0, _ = _tcp(ep, side)
    out = {"arm": side, "fill": (o.get("asset") or {}).get("fill"), "payload_kg": o.get("mass")}
    if cand is None:
        out.update({"ok": False, "failure": "lift: " + str(err), "rise_mm": round((p_lift["pos"][2] - o["pos"][2]) * 1000, 1)}); return out
    rel0 = np.asarray(p_lift["pos"]) - tcp0; tilt0 = success.tilt_deg(p_lift["quat"])
    ep.phase = "hold"; n = int(hold_s * PHYS_HZ); worst = 0.0
    for i in range(0, n, SUB):
        ep.step(SUB); p = T.body_pose(ep.obj_path); tc, _ = _tcp(ep, side)
        worst = max(worst, float(np.linalg.norm((np.asarray(p["pos"]) - tc) - rel0)))
    p_end = T.body_pose(ep.obj_path); tcp_e, _ = _tcp(ep, side)
    slip = (np.asarray(p_end["pos"]) - tcp_e) - rel0; tilt_hold = success.tilt_deg(p_end["quat"])
    gq = cand["quat"]; place = tcp_e - np.array([0.0, 0.0, lift - 0.003])
    ep.phase = "lower"; obs_t = W.static_obstacles(geo) + W.fixture_obstacles(sc) + [W.object_box(x) for x in sc["objects"] if x["id"] != o["id"] and x.get("role") != "lid"]
    r = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": place.tolist(), "quat": gq}], obstacles=obs_t, other_spheres=osph,
                          attach=held_on(ep, o, obs_t, o["pos"][:2], o["pos"][2]), other_held=_other_held(ep, side))
    if r.get("success"):
        held_follow(ep, side, r["traj"], C.GRIPPER_CLOSED, ep.time_scaling)
    ep.phase = "release"; ep.tilt_guard.active = False; ep.holding[side] = None; ep.grip(side, C.GRIPPER_OPEN, 0.6)
    tcp, _ = _tcp(ep, side); dt = _tool_axis(cand)
    ep.phase = "retreat"
    r2 = pl.plan_waypoints(side=side, q_start=ep.q(side).tolist(), waypoints=[{"pos": (tcp - 0.10 * dt).tolist(), "quat": gq}], obstacles=W.static_obstacles(geo), other_spheres=osph)
    if r2.get("success"):
        ep.follow(side, r2["traj"], C.GRIPPER_OPEN)
    ep.phase = "settle"; ep.step(int(0.8 * PHYS_HZ))
    s = cfg["tasks"]["cup_place"]["success"]
    chk = success.placed(ep.track[-12:], o["pos"][:2], o["pos"][2], 0.025, s["upright_tol_deg"], s["stable_s"], ep.grip_closed[-12:], REC_HZ)
    rise = p_lift["pos"][2] - o["pos"][2]
    ok = rise >= 0.9 * lift and worst <= 0.003 and tilt_hold <= 5.0 and bool(chk["ok"])
    out.update({"ok": bool(ok), "failure": None if ok else ", ".join(x for x, bad in [(f"rise {rise*1000:.0f} mm", rise < 0.9 * lift), (f"slip {worst*1000:.1f} mm", worst > 0.003),
                                                                                     (f"tilt {tilt_hold:.1f} deg", tilt_hold > 5.0), ("re-place: " + str(chk.get("reason")), not chk["ok"])] if bad),
                "rise_mm": round(rise * 1000, 1), "hold_s": hold_s, "max_slip_in_grasp_mm": round(worst * 1000, 2), "slip_end_mm": [round(float(v) * 1000, 2) for v in slip],
                "tilt_at_lift_deg": round(tilt0, 2), "tilt_end_hold_deg": round(tilt_hold, 2), "grasp_z_above_base_mm": round((cand["pos"][2] - o["pos"][2]) * 1000, 1),
                "grasp_yaw_deg": round(math.degrees(cand["yaw"]), 1), "replace_check": chk, "lower_planned": bool(r.get("success")), "retreat_planned": bool(r2.get("success"))})
    return out


def run_expert(ep):
    v = ep.job.variant; task = ep.job.task
    if os.environ.get("CROSSBOT_EXPERT") == "look_machine":
        return run_look_machine(ep)
    if a.diagnostic == "lift_hold":
        return run_lift_hold(ep)
    if task == "cup_place_open" and v == "handover_to_tray_open":
        return run_open_to_tray(ep)
    if task == "cup_place" and v == "handover_to_tray" and ep.lid_path:      # PARKED (Dhruv 14:39 PT): lid closing kept, not evaluated
        return run_handover_lid_tray(ep)
    if task == "press_button":
        return run_press(ep)
    if task == "cup_place" and v == "table_to_spout":
        return run_to_spout(ep)
    if task == "cup_place" and v == "spout_to_handover":
        return run_from_spout(ep)
    if task == "cup_place" and v == "make_coffee":
        if PRIMITIVES and os.environ.get("CROSSBOT_LIVE_DIR"):          # generic primitives; the stage chain below is the baseline
            return run_station_primitives(ep)
        return run_make_coffee_perceived(ep) if PERCEIVED else run_make_coffee(ep)
    return run_pick_place(ep)



def _physics_backend():
    """Physics device actually used (laptop single station: GPU PhysX by default; multitable on the Spark: CPU)."""
    try:
        from isaacsim.core.simulation_manager import SimulationManager as _SM
        return {"device": str(_SM.get_physics_sim_device()), "source": "SimulationManager.get_physics_sim_device"}
    except Exception as e:
        return {"device": "unknown", "error": repr(e)[:120]}


def episode_meta(j, att, sc):
    """Episode meta (crossbot-episode/v1) for job j / attempt att on the CURRENT table context (shared by multitable.py)."""
    meta = {"source": "sim/isaac-6/curobo-expert", "robot": "xarm7_bimanual", "record_hz": REC_HZ, "calibration_id": "sim-nominal",
            "arms": {s: {"base": geo["arm_bases"][s], "gripper": "xarm_gripper"} for s in arms},
            "cameras": {n: {"K_color": RIG_K["color"], "K_depth": RIG_K["depth"], "size": [848, 480]} for n in rigs},
            "task": j.task, "variant": j.variant, "index": j.index, "attempt": att, "split": j.split, "seed": j.seed,
            "instruction": sc["instruction"], "scene": sc, "expert": "curobo-0.9.0 plan_grasp/plan_pose/plan_waypoints",
            "physics_hz": PHYS_HZ, "machine_pose": geo["machine"], "machine_override": geo.get("machine_override", False), "station": randomize.setup_fingerprint(), "render_lag_frames": "unmeasured (explicit render after each physics step at record time)",
            "physics_backend": _physics_backend(), "machine_asset_fixes_single": globals().get("SINGLE_ASSET_FIXES"), "cup_reliability": {"under_spout_spawn": randomize.UNDER_SPOUT_SPAWN_VERSION, "tray_collision_model": "floor+rims v2",
                                                                       "grasp_yaw_search": "v1 (slot-yaw first, re-yawed second)"},
            "target_source": "privileged", "collision_world_source": "authored_mesh_boxes", "expert_type": "curobo_scripted",
            "excluded_from_training": True, "purpose": "pilot (privileged scripted expert; not a deployment input)"}
    tgt = sc["objects"][0] if sc["objects"] else {}
    if tgt.get("asset"):
        lid_o = next((o for o in sc["objects"] if o.get("role") == "lid"), None)
        meta["cup_asset"] = dict(tgt["asset"], object_id=tgt["id"], lid_initial_state=("staged_on_table" if lid_o else "no_lid_in_scene"))
        if tgt["asset"].get("fill") == "dynamic":
            meta["cup_asset"]["brew_fill_model"] = {"target_fraction": BREW_TARGET_FRACTION, "profile": "linear in brew progress",
                                                    "requires": "cup upright within 15 mm / 10 mm of the outlet target", "source": "sim_payload_brew_ramp",
                                                    "model": ACFG["liquid_model"]}
        if lid_o:
            meta["lid_asset"] = dict(lid_o["asset"], object_id=lid_o["id"], retention_model="gravity slip fit from the scanned flange (no snap)",
                                     seated_tolerance=LID_SEAT_TOL)
            meta["requires_lid"] = True
        meta["object_generation"] = "pinned_scanned_asset_v1 (D00864 open cup)"
    else:
        meta["object_generation"] = "procedural_v0 (" + str(tgt.get("family")) + ")"
    if a.diagnostic:
        meta.update({"diagnostic": a.diagnostic, "purpose": "diagnostic (no task success claim)", "excluded_from_training": True})
    if j.variant == "make_coffee" and a.then_tray:
        meta["chain_extension"] = "arm B handover_spot -> tray appended in the same episode (serving workflow); instruction unchanged"
    return meta


# ------------------------------------------------------------------------------------------------ perceived inputs
LOOK_H_M = float(os.environ.get("CROSSBOT_LOOK_H_M", "0.30"))      # wrist colour camera height above the machine top tags


def _qmat(q):
    w, x, y, z = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rig_frames(names, ep=None, cycles=8):
    """Fresh colour frames of the rigs `names`: rgb, aligned depth (mm, colour frame), K (3x3 colour), T_world_cam (colour
    optical). The RTX sensors tick at 15 Hz of SIM time and the annotators return frames a few renders late, and with
    --no-record nothing renders while the arm moves: advance sim time (arm held) and render `cycles` times before reading,
    never take the first frame after a motion. Bounded: no open-ended render loop."""
    for _ in range(cycles):
        if ep is not None:
            ep.step(SUB)
        RenderingManager.render()
    out = {}; Kc = RIG_K["color"]
    for n in names:
        r = rigs[n].read(); k = 0
        while r is None and k < 4:
            RenderingManager.render(); r = rigs[n].read(); k += 1
        if r is None:
            raise RuntimeError(f"rig {n}: no frame")
        out[n] = {"rgb": r["rgb"], "depth_mm": r.get("aligned_mm"), "K": np.array([[Kc["fx"], 0, Kc["cx"]], [0, Kc["fy"], Kc["cy"]], [0, 0, 1.0]]),
                  "T_world_cam": T_of(f"{rigs[n].path}/color", True)}
        if ep is not None and n.endswith("_wrist") and _fx("wrist_pose_from_fk") and n[:-len("_wrist")] in WRIST_MOUNT:
            # F8-8: the wrist camera pose is robot state (joint FK x declared mount, plus the measured calibration), not the
            # simulator's camera prim; the prim pose is kept for scoring only
            out[n]["T_world_cam_usd"] = out[n]["T_world_cam"]; out[n]["T_world_cam"] = _wrist_T(ep, n[:-len("_wrist")], calibrated=True)
    return out


def rig_frame(name, ep=None, cycles=8):
    return rig_frames([name], ep, cycles)[name]


def look_poses(side, prior, cam_off):
    """TCP goals that put `side`'s wrist colour camera LOOK_H_M above the midpoint of the machine-top tags of a machine at
    `prior` (x, y, facing_deg), tool (and camera axis) pointing down; several tool yaws, nearest the arm's radial first."""
    from crossbot.perception import fiducials as FID
    w, d, h = geo["machine"]["dims"]; fy = math.radians(prior[2])
    mid = np.array([d / 2 - 0.075 - FID.texture_side(0.060) / 2, 0.0])
    tgt = np.array([prior[0], prior[1]]) + np.array([[math.cos(fy), -math.sin(fy)], [math.sin(fy), math.cos(fy)]]) @ mid
    tz = float(geo["top"]) + h
    base = np.asarray(geo["arm_bases"][side], float); rad = math.atan2(tgt[1] - base[1], tgt[0] - base[0])
    out = []
    for dy in (0, 30, -30, 60, -60, 90, -90, 135, -135, 180):
        yaw = rad + math.radians(dy); qd = W.down_quat(yaw); R = _qmat(qd)
        cam = R @ cam_off; gb = np.array([tgt[0] - cam[0], tgt[1] - cam[1], tz + LOOK_H_M - cam[2]])
        tcp = gb + R @ np.asarray(scene.TCP_IN_GRIPPER_BASE, float)
        out.append({"pos": tcp.tolist(), "quat": [float(v) for v in qd], "tool_yaw_deg": round(math.degrees(yaw), 1)})
    return out, np.r_[tgt, tz]


def look_machine(ep, side, prior, save_dir=None, objects=None):
    """Perceived-input mode: move `side`'s wrist camera above the machine-top ArUco tags (aim from a PRIOR machine pose:
    the station map / layout, never the simulator), read one colour frame and solve the tags on the machine-top plane.
    Returns the measured machine pose (x, y, facing_deg) or None, plus diagnostics."""
    from crossbot.perception import fiducials as FID
    rg = rigs[f"{side}_wrist"]; tcp, q, gbp = ep.ctl[side].tcp_pose(); Rg = _qmat(q)
    Tc0 = T_of(f"{rg.path}/color", True)
    cam_off = Rg.T @ (Tc0[:3, 3] - np.asarray(gbp, float))      # colour camera (optical) in the gripper base, at rest
    cam_R = Rg.T @ Tc0[:3, :3]
    other = "right" if side == "left" else "left"; osph = pl.spheres(side=other, q=ep.q(other).tolist())
    gp = dict(geo); gp["machine"] = dict(geo["machine"], pos=[prior[0], prior[1]], facing=float(prior[2]))
    objs = ep.sc["objects"] if objects is None else objects          # perceived mode passes its perceived cup
    obs = W.static_obstacles(gp) + W.fixture_obstacles(ep.sc) + [W.object_box(o) for o in objs if o.get("role") != "lid"]
    goals, tgt = look_poses(side, prior, cam_off); r = None; used = None; tried = []
    ep.phase = "look_machine"
    for g in goals:
        r = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": g["pos"], "quat": g["quat"]}, obstacles=obs, other_spheres=osph)
        tried.append({"tool_yaw_deg": g["tool_yaw_deg"], "ok": bool(r.get("success")), "status": r.get("status")})
        if r.get("success"):
            used = g; break
    diag = {"prior": list(prior), "aim_point": tgt.round(4).tolist(), "cam_in_gripper_base": cam_off.round(4).tolist(), "tried": tried}
    if used is None:
        return None, dict(diag, failure="no plannable look pose")
    ep.follow(side, r["traj"], C.GRIPPER_OPEN); ep.step(int(0.3 * PHYS_HZ))
    fr = rig_frame(f"{side}_wrist", ep=ep if os.environ.get("CROSSBOT_FRAME_STEP", "1") == "1" else None)
    _, q2, gb2 = ep.ctl[side].tcp_pose(); R2 = _qmat(q2)
    T_fk = np.eye(4); T_fk[:3, :3] = R2 @ cam_R; T_fk[:3, 3] = np.asarray(gb2, float) + R2 @ cam_off; T_fk = _cal_T(side, T_fk)      # gripper link pose (physics) x mount
    d_fk = T_fk[:3, 3] - fr["T_world_cam"][:3, 3]
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(T_fk[:3, :3].T @ fr["T_world_cam"][:3, :3]) - 1) / 2))))
    diag_cam = {"usd_vs_link_pos_mm": round(float(np.linalg.norm(d_fk)) * 1e3, 2), "usd_vs_link_rot_deg": round(ang, 3)}
    if os.environ.get("CROSSBOT_WRIST_POSE", "link") == "link":       # camera pose from the gripper link (physics) + mount
        fr["T_world_cam_usd"] = fr["T_world_cam"]; fr["T_world_cam"] = T_fk
    dets = FID.plane_detect(fr["rgb"], fr["K"], fr["T_world_cam"], geo, ep.sc)
    mach = [d for d in dets if d["id"] in (0, 1)]
    fp = FID.fixture_poses(mach, geo, ep.sc)
    diag.update({"camera_pose_check": diag_cam, "wrist_pose_source": os.environ.get("CROSSBOT_WRIST_POSE", "link"), "look_pose": used, "tags": [{"id": d["id"], "side_px": round(d["side_px"], 1), "reproj_px": round(d["reproj_px"], 3),
                                                "range_m": round(d["range_m"], 3)} for d in dets]})
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(save_dir) / f"{side}_wrist_look.npz", **fr)
    if "machine" not in fp:
        return None, dict(diag, failure="machine tags not detected")
    m = fp["machine"]; return (m["xyz"][0], m["xyz"][1], m["yaw_deg"]), dict(diag, machine=m)



LOOK_TABLE_H_M = float(os.environ.get("CROSSBOT_LOOK_TABLE_H_M", "0.40"))   # wrist colour camera height above the table for a fixture look
LOOK_TABLE_REACH_M = 0.55                                                     # look aim at most this far from the arm base


def birdeye_blind_spots(fr_be, step=0.05, margin_px=40):
    """Table points (station frame) the bird-eye colour camera does not see with margin: outside the image (minus
    margin_px) or behind it. The table rectangle comes from the station geometry; the arm side (y > 0.25) is excluded."""
    K = np.asarray(fr_be["K"], float); T = np.asarray(fr_be["T_world_cam"], float); h, w = fr_be["rgb"].shape[:2]
    Ti = np.linalg.inv(T); tw, td = geo["table_size"]; off = np.asarray(ENV_OFFSET, float)
    out = []
    for x in np.arange(-tw / 2 + 0.06, tw / 2 - 0.06 + 1e-9, step):
        for y in np.arange(-td / 2 + 0.06, min(td / 2 - 0.06, 0.25) + 1e-9, step):
            pc = Ti @ np.r_[np.array([x, y, top_of_table()]) + off, 1.0]
            if pc[2] <= 0.05:
                out.append((float(x), float(y))); continue
            u = K[0, 0] * pc[0] / pc[2] + K[0, 2]; v = K[1, 1] * pc[1] / pc[2] + K[1, 2]
            if not (margin_px <= u <= w - margin_px and margin_px <= v <= h - margin_px):
                out.append((float(x), float(y)))
    return out


def top_of_table():
    return float(geo["top"])


def look_table(ep, side, aim_xy, objects, ids=(2, 3)):
    """Move `side`'s wrist colour camera LOOK_TABLE_H_M above a table point (camera axis down, several tool yaws) and solve
    the fixture tags `ids` there (handover coaster 2, tray 3). Returns (fixture poses dict, diagnostics)."""
    from crossbot.perception import fiducials as FID
    rg = rigs[f"{side}_wrist"]; tcp, q, gbp = ep.ctl[side].tcp_pose(); Rg = _qmat(q)
    Tc0 = T_of(f"{rg.path}/color", True); cam_off = Rg.T @ (Tc0[:3, 3] - np.asarray(gbp, float)); cam_R = Rg.T @ Tc0[:3, :3]
    other = "right" if side == "left" else "left"; osph = pl.spheres(side=other, q=ep.q(other).tolist())
    obs = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + [W.object_box(o) for o in objects]
    base = np.asarray(geo["arm_bases"][side], float)
    # camera at most LOOK_TABLE_REACH_M from the arm base (station_lowered g5: a look 0.66 m out ended in a folded pose whose
    # free-space plan home stalled the arm, 15 deg tracking error); from 0.40 m up the view still spans ~+-0.27 m around the aim
    v_ = np.asarray(aim_xy, float) - base; dist_ = float(np.linalg.norm(v_))
    if dist_ > LOOK_TABLE_REACH_M:
        aim_xy = base + v_ * (LOOK_TABLE_REACH_M / dist_)
    rad = math.atan2(aim_xy[1] - base[1], aim_xy[0] - base[0])
    tried = []; best = None
    for dy in (0, 30, -30, 60, -60, 90, -90, 180):
        yaw = rad + math.radians(dy); qd = W.down_quat(yaw); R = _qmat(qd); cam = R @ cam_off
        gb = np.array([aim_xy[0] - cam[0], aim_xy[1] - cam[1], top_of_table() + LOOK_TABLE_H_M - cam[2]])
        g = {"pos": (gb + R @ np.asarray(scene.TCP_IN_GRIPPER_BASE, float)).tolist(), "quat": [float(v) for v in qd], "tool_yaw_deg": round(math.degrees(yaw), 1)}
        r = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": g["pos"], "quat": g["quat"]}, obstacles=obs, other_spheres=osph)
        travel = None
        if r.get("success"):        # least joint travel: a wide RRT sweep can stall the simulated arm (flow_v5)
            qa = np.asarray(r["traj"]["q"], float)[:, :7]; travel = float(np.degrees(np.abs(qa - qa[0]).max(0)).sum())
            if best is None or travel < best[0]:
                best = (travel, g, r)
        tried.append({"tool_yaw_deg": g["tool_yaw_deg"], "ok": bool(r.get("success")), "joint_travel_sum_deg": None if travel is None else round(travel, 0)})
    diag = {"arm": side, "aim_xy": [round(float(v), 3) for v in aim_xy], "tried": tried}
    if best is None:
        return {}, dict(diag, failure="no plannable look pose")
    _, used, r = best
    ep.phase = "look_table"; ep.follow(side, r["traj"], C.GRIPPER_OPEN); ep.step(int(0.3 * PHYS_HZ))
    ep.look_back_traj = {"q": np.asarray(r["traj"]["q"], float)[::-1].tolist(), "dt": r["traj"]["dt"]}     # the way back: same path, reversed
    fr = rig_frame(f"{side}_wrist", ep=ep)
    _, q2, gb2 = ep.ctl[side].tcp_pose(); R2 = _qmat(q2)
    T_fk = np.eye(4); T_fk[:3, :3] = R2 @ cam_R; T_fk[:3, 3] = np.asarray(gb2, float) + R2 @ cam_off; T_fk = _cal_T(side, T_fk)
    if os.environ.get("CROSSBOT_WRIST_POSE", "link") == "link":       # camera pose from the gripper link (physics) + mount, as look_machine
        fr["T_world_cam"] = T_fk
    dets = [d for d in FID.plane_detect(fr["rgb"], fr["K"], fr["T_world_cam"], geo, ep.sc) if d["id"] in ids]
    fp = FID.fixture_poses(dets, geo, ep.sc)
    diag.update(look_pose=used, tags=[{"id": d["id"], "side_px": round(d["side_px"], 1), "reproj_px": round(d["reproj_px"], 3)} for d in dets])
    return {k: dict(v, sensor=f"{side}_wrist") for k, v in fp.items()}, diag

def _mat_wxyz(R):
    R = np.asarray(R, float); tr = np.trace(R)
    if tr > 0:
        s_ = math.sqrt(tr + 1.0) * 2; return [0.25 * s_, (R[2, 1] - R[1, 2]) / s_, (R[0, 2] - R[2, 0]) / s_, (R[1, 0] - R[0, 1]) / s_]
    i_ = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]])); j_, k_ = (i_ + 1) % 3, (i_ + 2) % 3
    s_ = math.sqrt(1.0 + R[i_, i_] - R[j_, j_] - R[k_, k_]) * 2; q_ = [0.0, 0.0, 0.0, 0.0]
    q_[0] = (R[k_, j_] - R[j_, k_]) / s_; q_[1 + i_] = 0.25 * s_; q_[1 + j_] = (R[j_, i_] + R[i_, j_]) / s_; q_[1 + k_] = (R[k_, i_] + R[i_, k_]) / s_
    return [float(v) for v in q_]


def look_into_cup(ep, side, cup_xy, rim_z, front_xy, objects):
    """Move `side`'s wrist colour camera in front of and above a cup (e.g. standing under the brew head) and look down
    into it at an angle, through the gap between the rim and the machine. Candidate views go from steep to shallow; the
    first plannable one is used. Returns (frame with the camera pose from the gripper link, diagnostics) or (None, diag)."""
    rg = rigs[f"{side}_wrist"]; tcp, q, gbp = ep.ctl[side].tcp_pose(); Rg0 = _qmat(q)
    Tc0 = T_of(f"{rg.path}/color", True)
    cam_off = Rg0.T @ (Tc0[:3, 3] - np.asarray(gbp, float)); cam_R = Rg0.T @ Tc0[:3, :3]
    other = "right" if side == "left" else "left"; osph = pl.spheres(side=other, q=ep.q(other).tolist())
    obs = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + [W.object_box(o) for o in objects]
    fv = np.asarray(front_xy, float); fv = fv / max(1e-6, np.linalg.norm(fv))
    tgt = np.array([cup_xy[0], cup_xy[1], rim_z - 0.03]); tried = []; r = None; used = None
    ep.phase = "look_into_cup"
    for dist, elev in ((0.14, 55), (0.18, 45), (0.22, 40), (0.26, 35), (0.18, 35), (0.30, 30)):
        for lat in (0.0, 0.05, -0.05):
            lv = np.array([-fv[1], fv[0]])
            exy = np.asarray(cup_xy, float) + dist * fv + lat * lv
            eye = np.array([exy[0], exy[1], tgt[2] + float(np.hypot(dist, lat)) * math.tan(math.radians(elev))])
            zc = tgt - eye; zc /= np.linalg.norm(zc); xc = np.cross(zc, [0.0, 0.0, 1.0]); xc /= np.linalg.norm(xc); yc = np.cross(zc, xc)
            for roll in (1.0, -1.0):
                Rc = np.stack([roll * xc, roll * yc, zc], axis=1)          # optical camera axes in the world (x right, y down, z forward)
                Rg = Rc @ cam_R.T; gb = eye - Rg @ cam_off; tcp_g = gb + Rg @ np.asarray(scene.TCP_IN_GRIPPER_BASE, float)
                g = {"pos": tcp_g.tolist(), "quat": _mat_wxyz(Rg)}
                r = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal=g, obstacles=obs, other_spheres=osph)
                tried.append({"dist": dist, "elev_deg": elev, "lat": lat, "roll": roll, "ok": bool(r.get("success")), "status": r.get("status")})
                if r.get("success"):
                    used = {"eye": eye.round(4).tolist(), "dist": dist, "elev_deg": elev, "lat": lat, "roll": roll}; break
            if used:
                break
        if used:
            break
    diag = {"aim": tgt.round(4).tolist(), "tried": len(tried), "first_failures": tried[:4]}
    if used is None:
        return None, dict(diag, failure="no plannable view into the cup")
    ep.follow(side, r["traj"], C.GRIPPER_OPEN); ep.step(int(0.3 * PHYS_HZ))
    fr = rig_frame(f"{side}_wrist", ep=ep)
    _, q2, gb2 = ep.ctl[side].tcp_pose(); R2 = _qmat(q2)
    T_fk = np.eye(4); T_fk[:3, :3] = R2 @ cam_R; T_fk[:3, 3] = np.asarray(gb2, float) + R2 @ cam_off; T_fk = _cal_T(side, T_fk)
    fr["T_world_cam_usd"] = fr["T_world_cam"]; fr["T_world_cam"] = T_fk                # camera pose from the gripper link (robot state)
    return fr, dict(diag, view=used, camera_from="gripper link pose (joint state) x camera mount")


def return_home(ep, side, objects):
    """Perceived mode: after the wrist look, bring the arm back to the home TCP pose (where every scripted skill starts in
    the oracle chain) with the PERCEIVED objects as obstacles. perc_v5: going straight from the look pose into the
    to_spout approach swept the gripper through the cup."""
    other = "right" if side == "left" else "left"; osph = pl.spheres(side=other, q=ep.q(other).tolist())
    obs = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + [W.object_box(o) for o in objects]
    if _fx("ready_config", True) and _to_ready(ep, side, objects):      # fixBuild3c: between skills the arm waits at READY
        return True
    hf = pl.fk(side=side, q=HOME.tolist()); best = None
    for _ in range(5):
        r_ = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": list(hf["pos"]), "quat": list(hf["quat"])}, obstacles=obs, other_spheres=osph)
        if not r_.get("success"):
            continue
        qa = np.asarray(r_["traj"]["q"], float)[:, :7]; s_ = float(np.degrees(np.abs(qa - qa[0]).max(0)).sum())
        if best is None or s_ < best[0]:
            best = (s_, r_)
        if s_ <= 450.0:
            break
    if best is None:
        return False
    ep.phase = "return_home"; ep.follow(side, best[1]["traj"], C.GRIPPER_OPEN); return True


def run_look_machine(ep):
    """Diagnostic expert (CROSSBOT_EXPERT=look_machine): arm A's wrist look at the machine tags only; scores the measured
    machine pose and the implied cup_place against the scene definition (scoring only)."""
    from crossbot.perception import fiducials as FID
    side = ep.sc["goal"].get("arm") or "left"; m = geo["machine"]
    pert = [float(v) for v in os.environ.get("CROSSBOT_LOOK_PRIOR_PERTURB", "0.03,-0.02,4").split(",")]
    prior = (m["pos"][0] + pert[0], m["pos"][1] + pert[1], float(m["facing"]) + pert[2])
    out = Path(os.environ.get("CROSSBOT_LOOK_OUT", str(OUT))) / ep.job.name
    meas, diag = look_machine(ep, side, prior, out)
    res = {"ok": meas is not None, "failure": diag.get("failure"), "look": diag, "prior_perturbation": pert}
    if meas is not None:
        T0 = FID._T((m["pos"][0], m["pos"][1], geo["top"]), math.radians(m["facing"])); T1 = FID._T((meas[0], meas[1], geo["top"]), math.radians(meas[2]))
        cp = np.r_[np.asarray(m["features"]["cup_place"], float), 1.0]; c1 = T1 @ np.linalg.inv(T0) @ cp
        res["score"] = {"machine_xy_mm": round(float(np.hypot(meas[0] - m["pos"][0], meas[1] - m["pos"][1])) * 1e3, 2),
                        "machine_yaw_deg": round((meas[2] - m["facing"] + 180) % 360 - 180, 3),
                        "cup_place_xy_mm": round(float(np.linalg.norm(c1[:2] - cp[:2])) * 1e3, 2), "note": "truth used for scoring only"}
    out.mkdir(parents=True, exist_ok=True); (out / "look_result.json").write_text(json.dumps(res, indent=1, default=str))
    print("LOOK_MACHINE", json.dumps(res.get("score") or res.get("failure")), flush=True)
    return res


def _plog(msg, ep=None, **kw):
    try:
        nfd = len(os.listdir("/proc/self/fd"))
    except Exception:
        nfd = -1
    print("PERC", json.dumps(dict(msg=msg, k=(ep.k if ep is not None else None), fds=nfd, **kw), default=str), flush=True)


PERCEIVED = os.environ.get("CROSSBOT_PERCEIVED") == "1"     # make_coffee goals from the robot's own cameras (truth: scoring only)
_SEG = None


def sam3_provenance():
    """Which segmenter produced the cup masks, for result measurements (Sam3Client.provenance(): service, host, port, key
    source; never the key). Kept out of fact sources so observed_at stays source 'perception' for deployment memory filters."""
    try:
        return dict(_seg().provenance(), segmenter="SAM 3")
    except Exception as ex_:
        return {"segmenter": "SAM 3", "provenance_error": "%s: %s" % (type(ex_).__name__, str(ex_)[:120])}


def _seg():
    global _SEG
    if _SEG is None:
        from crossbot.perception import station_obs as SO
        _SEG = SO.sam3_client(int(os.environ.get("CROSSBOT_SAM3_PORT", "18741")))
    return _SEG


def _xy_mm(a, b):
    return round(float(np.hypot(a[0] - b[0], a[1] - b[1])) * 1e3, 2)


def perceive_fixtures(ep, frames):
    """Handover coaster and tray from the bird-eye tags (plane solve). Returns {handover: xyz, tray: {xyz, yaw_deg}}."""
    from crossbot.perception import fiducials as FID
    out = {}
    for n, fr in frames.items():
        dets = [d for d in FID.plane_detect(fr["rgb"], fr["K"], fr["T_world_cam"], geo, ep.sc) if d["id"] in (2, 3)]
        for p, v in FID.fixture_poses(dets, geo, ep.sc).items():
            if p not in out:
                out[p] = dict(v, sensor=n)
    return out


COSMOS = os.environ.get("CROSSBOT_COSMOS", "1") != "0"          # perceived mode: Cosmos-Reason2 picks the cup mask
COSMOS_CUP_Q = "Point to the disposable paper coffee cup (not a mug with a handle)."


def _cup_query():
    """Cosmos question for the ORDER's cup, from its declared catalogue appearance (configs/assets cup profile). The D00864
    to-go cup has a cardboard sleeve (cup.sleeve_z_m); the plain question picked a plain white or red paper cup standing next
    to it in 60004/60036 (orig15 F-ID, offline check: fixBuild1/cosmosSleeveCheck). Declared interface fact, not scene state."""
    try:
        cu = ACFG.get("cup") or {}
        if cu.get("sleeve_z_m"):
            return "Point to the paper coffee cup that has a cardboard sleeve around it."
    except Exception:
        pass
    return COSMOS_CUP_Q


def perceive_cup(ep, frames, model, near=None, near_tol=0.06):
    """Cup axis xy + base height from SAM 3 masks + depth over the given frames. model = the cup's catalogue entry
    (top_d, h). Candidates must match the catalogue radius (+-6 mm) and, if `near` is given, lie within near_tol of it.
    Multi-view: candidates within 15 mm are fused (inverse-variance)."""
    from crossbot.perception import station_obs as SO
    r_model = None if model.get("top_d") is None else float(model["top_d"]) / 2; cands = []; cosmos = {}
    for n, fr in frames.items():
        f = SO.rgbd_frame(fr, "xarm_cell", n, ep.k / PHYS_HZ)
        # Cosmos-Reason2 says WHICH object is the customer cup (a point); SAM 3 + depth give its geometry. A SAM 3 mask
        # agrees when its box holds the point (20 px margin); see below for views where it does not.
        pt = None; view = []
        if COSMOS:
            pt, raw = SO.cosmos_point(fr["rgb"], _cup_query())
            cosmos[n] = {"point_px": None if pt is None else [round(pt[0], 1), round(pt[1], 1)], "raw": raw if pt is None else None}
        # scene 700: SAM 3 returns no mask for "paper coffee cup" on the plain white cup, but finds it as "cup"; the
        # catalogue-radius and no-handle checks below still reject mugs
        # Radius gate: +-6 mm of the cup model, or +-10 mm when the caller says where the cup must be (`near`): the
        # bird-eye cylinder fit of a cup seen almost from above reads its radius 4-8 mm small (station_lowered p2/p5
        # replay: 29-32 mm for the 37.6 mm D00864 rim), which rejected a cup standing 2-8 mm from its release spot.
        # The no-handle check rejects mugs; with `near` a view whose handle flag flickers is kept only if Cosmos points at it.
        r_tol = 0.010 if near is not None else 0.006
        for c in SO.cup_candidates(_seg(), f, concepts=("paper coffee cup", "cup")):
            if "xy" not in c or (r_model is not None and abs(c["radius"] - r_model) > r_tol):
                continue
            no_handle = "handle_not_visible" in c["quality"]
            if not no_handle and near is None:
                continue
            if near is not None and np.hypot(c["xy"][0] - near[0], c["xy"][1] - near[1]) > near_tol:
                continue
            if pt is not None:
                x0, y0, x1, y1 = c["box"]
                c["cosmos_point"] = bool(x0 - 20 <= pt[0] <= x1 + 20 and y0 - 20 <= pt[1] <= y1 + 20)
            if not no_handle and not c.get("cosmos_point"):
                continue
            view.append(c)
        # Cosmos disambiguates only when it agrees with a SAM 3 mask; a point on nothing (it sometimes points at an
        # image edge when no cup is visible) leaves SAM 3 filtering alone for that view
        agree = [c for c in view if c.get("cosmos_point")]
        if len(agree) > 1:
            # Dedupe repeated SAM prompts by the candidate's fitted position; a point landing on different cups is not a vote.
            if any(np.linalg.norm(np.subtract(c["xy"], agree[0]["xy"])) >= 0.015 for c in agree[1:]):
                for c in agree:
                    c["cosmos_point"] = False
                agree = []
        cands.extend(view)
        if n in cosmos:
            cosmos[n]["agrees_with_sam3"] = bool(agree)
    if not cands:
        return None, {"n_candidates": 0, "cosmos": cosmos}
    # orig15 F-ID: identity of the ORDER's cup. Candidates from all views are clustered by position (15 mm); each cluster gets
    # one Cosmos vote per view whose point (asked with the declared appearance, _cup_query) falls on one of its masks. One
    # cluster: that cup. Several: the cluster with the most votes, never the top SAM 3 score alone; no votes or a tie =
    # ambiguous (the caller looks once more, then refuses; a refusal is a failure, not a pass).
    clusters = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        for cl in clusters:
            if np.hypot(c["xy"][0] - cl["xy"][0], c["xy"][1] - cl["xy"][1]) < 0.015:
                cl["m"].append(c); break
        else:
            clusters.append({"xy": list(c["xy"]), "m": [c]})
    for cl in clusters:
        cl["votes"] = len({c["sensor"] for c in cl["m"] if c.get("cosmos_point")}); cl["score"] = max(c["score"] for c in cl["m"])
    clusters.sort(key=lambda cl: (-cl["votes"], -cl["score"]))
    ident = {"clusters": [{"xy": [round(v, 4) for v in cl["xy"]], "views": sorted({c["sensor"] for c in cl["m"]}), "cosmos_votes": cl["votes"],
                           "sam3_score": round(cl["score"], 3), "radius_mm": round(1e3 * float(np.median([c["radius"] for c in cl["m"]])), 1)} for cl in clusters],
             "query": _cup_query()}
    if len(clusters) > 1 and (clusters[0]["votes"] == 0 or clusters[0]["votes"] == clusters[1]["votes"]):
        ident["ambiguous"] = True
        return None, {"n_candidates": len(cands), "cosmos": cosmos, "ambiguous": True, "identity": ident}
    ident["chosen"] = 0; ident["rule"] = "single cup" if len(clusters) == 1 else "most Cosmos votes (declared appearance)"
    grp = clusters[0]["m"]
    w = np.array([1.0 / max(c["sigma_xy_m"], 5e-4) ** 2 for c in grp]); xy = (np.array([c["xy"] for c in grp]) * w[:, None]).sum(0) / w.sum()
    rim = float(np.average([c["rim_z"] for c in grp], weights=w))
    return {"xy": xy.tolist(), "rim_z": rim, "z_base": None if model.get("h") is None else rim - float(model["h"]), "views": [c["sensor"] for c in grp],
            "rims": [round(float(c["rim_z"]), 4) for c in grp],     # fixBuild3o: per-member visible rim (same order as views)
            "scores": [round(c["score"], 3) for c in grp], "radius": [round(c["radius"], 4) for c in grp],
            "cosmos_selected": [bool(c.get("cosmos_point")) for c in grp], "cosmos": cosmos, "identity": ident}, {"n_candidates": len(cands), "cosmos": cosmos, "identity": ident}


def _cup_dict(o, cup):
    o2 = json.loads(json.dumps(o, default=list)); o2["pos"] = [float(cup["xy"][0]), float(cup["xy"][1]), float(cup["z_base"])]
    o2["yaw_deg"] = 0.0; o2["pose_source"] = "perceived"; return o2      # axisymmetric cup: yaw is not observable


class LiveGate:
    """Live executor for the decentralized robot agents (CROSSBOT_LIVE_DIR): the station waits, stepping physics and
    recording, until the xArm agent's world bridge sends the command for the next stage, runs that stage, and writes the
    result. Protocol (file-based): cmd/<seq>.json in, res/<seq>.json out, ready.json while idle; STOP in the run dir ends
    it. pick commands are acknowledged as such: the grasp is executed inside the following place stage (combined cuRobo
    pick-and-place skill). A command that does not match the next stage is refused with the reason."""
    def __init__(self, d):
        self.d = Path(d); (self.d / "cmd").mkdir(parents=True, exist_ok=True); (self.d / "res").mkdir(exist_ok=True)
        self.done = set(); self.log = []

    def _write(self, name, obj):
        tmp = self.d / (name + ".tmp"); tmp.write_text(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        tmp.replace(self.d / name)

    def result(self, cmd, ok, why=None, **kw):
        res = dict(seq=cmd["seq"], robot=cmd.get("robot"), skill=cmd.get("skill"), params=cmd.get("params"), success=bool(ok),
                   failure_reason=why, t_wall=time.time(), **kw)
        self._write("res/%s.json" % cmd["seq"], res); self.log.append(res)

    def wait(self, ep, name, match, timeout_sim_s=3600.0):
        self._write("ready.json", {"executor": "xarm7_bimanual_station", "next_stage": name, "t_wall": time.time(), "sim_t": ep.k / PHYS_HZ})
        n = 0
        while True:
            if (self.d.parent / "STOP").exists():
                return None
            cmds = sorted(c for c in (self.d / "cmd").glob("*.json") if c.stem not in self.done)
            if not cmds:
                ep.step(SUB); n += SUB
                if n > timeout_sim_s * PHYS_HZ:
                    return None
                continue
            c = cmds[0]; self.done.add(c.stem)
            try:
                cmd = json.loads(c.read_text()); cmd.setdefault("seq", c.stem)
            except Exception:
                self.done.discard(c.stem); continue                 # partially written: read again next poll
            prm = cmd.get("params") or {}
            if cmd.get("skill") == "pick":
                self.result(cmd, True, None, note="grasp executes inside the next place stage (combined cuRobo pick-and-place skill)",
                            sim_t=ep.k / PHYS_HZ); continue
            if match(cmd.get("skill"), prm):
                cmd["_t0"] = time.time(); cmd["_k0"] = ep.k; return cmd
            self.result(cmd, False, "station executor: next stage is %s, refused %s %s" % (name, cmd.get("skill"), json.dumps(prm)))

    def finish(self, ep, cmd, r, **kw):
        if cmd is None:
            return
        self.result(cmd, bool(r.get("ok")), None if r.get("ok") else str(r.get("failure") or (r.get("truth_check") or {}).get("reason")),
                    stage=r.get("stage"), sim_t0=cmd["_k0"] / PHYS_HZ, sim_t1=ep.k / PHYS_HZ, wall_s=round(time.time() - cmd["_t0"], 1),
                    measured={k: r.get(k) for k in ("truth_under_outlet", "truth_cup_to_cup_place_mm", "own_check_ok", "fill_fraction", "waited_sim_s") if k in r}, **kw)


def run_make_coffee_perceived(ep):
    """make_coffee --then-tray with PERCEIVED goals (CROSSBOT_PERCEIVED=1). The cuRobo skills are the unchanged scripted
    experts; what changes is where their goals come from: machine pose (-> spout slot, buttons, machine collision boxes)
    from arm A's wrist look at the machine-top tags, handover coaster and tray from the bird-eye tags, cup from SAM 3 +
    depth before every stage it is moved in. Simulator truth only scores (truth_* fields) and gates the machine's brew
    physics (the coffee lands in the cup only if the TRUE cup is under the TRUE outlet)."""
    from crossbot.datagen import multitable as _MT
    sc_t, goal_t = ep.sc, ep.sc["goal"]; a_arm = goal_t.get("arm") or "left"; b_arm = "right" if a_arm == "left" else "left"
    o0 = sc_t["objects"][0]; model = o0["dims"]; top = float(geo["top"]); stages = []; t_stage = {}
    geo_t = json.loads(json.dumps(geo, default=list)); perc = {"remaining_privileged": [
        "distractor object boxes and the mat box (planner obstacles)", "catalogue models: cup dims, machine model, tray model",
        "station calibration: arm bases, table height, camera mounts", "machine prior pose (aim of the wrist look only)",
        "IN-SKILL physics reads not yet replaced: held-cup pose after grasp (carry offsets, held sphere model, tilt guard), placed-cup box during press/arm clear, grasp-rise and place-contact checks",
        "obstacle boxes during the look stage (taken before the perceived scene exists)"]}
    s_cfg = cfg["tasks"][ep.job.task]["success"]

    def done(ok, failure=None):
        geo.clear(); geo.update(geo_t); ep.sc = sc_t
        return {"ok": ok, "failure": failure, "arm": a_arm, "stages": stages, "perceived": perc, "chain": goal_t.get("chain"), "then_tray": bool(a.then_tray),
                "stage_wall_s": t_stage, "mode": "perceived"}

    def tick(name, t0):
        t_stage[name] = round(time.time() - t0, 1)

    # shared graph memory (disposable Neo4j): every perception is written as an observation and the goals are read back
    # from a fresh graph loaded from the database (CROSSBOT_MEMORY=0 disables; CROSSBOT_MEMORY_WRITER names the writer)
    MEM = None
    if os.environ.get("CROSSBOT_MEMORY", "1") != "0":
        from crossbot.perception.station_memory import StationMemory
        try:
            MEM = StationMemory("aruco_%s_%d" % (str(sc_t.get("id", "scene")).replace("/", "_"), int(time.time())),
                                robot=os.environ.get("CROSSBOT_MEMORY_WRITER", "xarm_cell"))
            perc["memory"] = {"namespace": MEM.ns, "uri": MEM.uri, "writer": MEM.robot, "log": MEM.log}
        except Exception as ex:
            perc["memory"] = {"error": str(ex)[:200]}
            return done(False, "memory: " + str(ex)[:120])

    def remember(eid, label, xyz, yaw=None, sensor="", etype="object", ev=()):
        MEM.observe(eid, label, xyz, yaw, sensor=sensor, entity_type=etype, evidence=list(ev))
        r_ = MEM.recall(eid)
        if r_ is None:
            raise RuntimeError("memory read-back missing " + eid)
        return r_

    t0 = time.time(); ep.phase = "perceive"
    _plog('frames0', ep); frames = rig_frames(list(rigs), ep=ep); _plog('frames0 done', ep)
    fx = perceive_fixtures(ep, {"bird_eye": frames["bird_eye"]})
    cup, cdiag = perceive_cup(ep, frames, model); _plog('cup0', ep, cup=cup)
    truth_cup = T.body_pose(ep.obj_path)["pos"]
    perc["fixtures"] = {k: {kk: vv for kk, vv in v.items() if kk != "sensor"} | {"sensor": v.get("sensor")} for k, v in fx.items()}
    perc["cup_initial"] = dict(cup or {}, **cdiag, truth_xy_err_mm=_xy_mm(cup["xy"], truth_cup) if cup else None,
                               truth_z_base_err_mm=round((cup["z_base"] - truth_cup[2]) * 1e3, 2) if cup else None)
    if "handover" in fx:
        perc["fixtures"]["handover"]["truth_xy_err_mm"] = _xy_mm(fx["handover"]["xyz"], goal_t["xy"])
    if "tray" in fx:
        perc["fixtures"]["tray"]["truth_xy_err_mm"] = _xy_mm(fx["tray"]["xyz"], sc_t["fixtures"]["tray"]["pos"])
    m = geo["machine"]; pert = [float(v) for v in os.environ.get("CROSSBOT_LOOK_PRIOR_PERTURB", "0.03,-0.02,4").split(",")]
    o_seen = [_cup_dict(o0, cup)] if cup else []
    meas, ldiag = look_machine(ep, a_arm, (m["pos"][0] + pert[0], m["pos"][1] + pert[1], float(m["facing"]) + pert[2]), objects=o_seen)
    ldiag["returned_home"] = return_home(ep, a_arm, o_seen)
    perc["machine"] = {"look": ldiag, "prior_perturbation": pert}; _plog('look done', ep, meas=meas)
    tick("perceive", t0)
    if meas is None:
        return done(False, "perceive: machine " + str(ldiag.get("failure")))
    if not ldiag["returned_home"]:
        return done(False, "perceive: no plan back to home after the look")
    if cup is None:
        return done(False, "perceive: cup not found")
    if "handover" not in fx:
        return done(False, "perceive: handover tag not found")
    if MEM is not None:          # write what was perceived, then plan only with what memory returns
        rm = remember("espresso_machine", "espresso machine", [meas[0], meas[1], top], meas[2], sensor=a_arm + "_wrist", ev=["aruco machine-top tags"])
        meas = (rm["xyz"][0], rm["xyz"][1], rm["yaw_deg"])
        rh = remember("handover_coaster", "handover coaster", fx["handover"]["xyz"], fx["handover"].get("yaw_deg"), sensor=str(fx["handover"].get("sensor")), ev=["aruco coaster tag"])
        fx["handover"] = dict(fx["handover"], xyz=rh["xyz"])
        if "tray" in fx:
            rt = remember("serving_tray", "serving tray", fx["tray"]["xyz"], fx["tray"].get("yaw_deg"), sensor=str(fx["tray"].get("sensor")), ev=["aruco tray tag"])
            fx["tray"] = dict(fx["tray"], xyz=rt["xyz"], yaw_deg=rt["yaw_deg"])
        rc = remember("customer_cup", "paper coffee cup", [cup["xy"][0], cup["xy"][1], cup["z_base"]], sensor="+".join(cup.get("views", [])), etype="cup", ev=["cosmos+sam3+depth"])
        cup = dict(cup, xy=rc["xyz"][:2], z_base=rc["xyz"][2])
    geo_p = _MT.table_geometry(meas[0], meas[1], meas[2])
    for k, v in geo_t.items():
        geo_p.setdefault(k, v)
    cp_t, cp_p = geo_t["machine"]["features"]["cup_place"], geo_p["machine"]["features"]["cup_place"]
    perc["machine"].update({"pose": [round(v, 5) for v in meas], "truth_xy_err_mm": _xy_mm(meas, geo_t["machine"]["pos"]),
                            "truth_yaw_err_deg": round((meas[2] - geo_t["machine"]["facing"] + 180) % 360 - 180, 3),
                            "cup_place_truth_err_mm": _xy_mm(cp_p, cp_t), "cup_place_z_err_mm": round((cp_p[2] - cp_t[2]) * 1e3, 2)})
    # perceived scene: what the skills plan with (fixtures from tags, cup perceived; distractors/mat still from the scene)
    sc_p = json.loads(json.dumps(sc_t, default=list)); sc_p["machine"] = geo_p["machine"]
    sc_p["fixtures"]["handover_spot"]["pos"] = [float(fx["handover"]["xyz"][0]), float(fx["handover"]["xyz"][1]), top]
    if "tray" in fx:
        sc_p["fixtures"]["tray"]["pos"] = [float(fx["tray"]["xyz"][0]), float(fx["tray"]["xyz"][1]), top]; sc_p["fixtures"]["tray"]["yaw_deg"] = float(fx["tray"]["yaw_deg"])
    o_p = _cup_dict(o0, cup); sc_p["objects"][0] = o_p
    sc_p["goal"] = dict(goal_t, xy=sc_p["fixtures"]["handover_spot"]["pos"][:2], z_base=top, spout={"xy": cp_p[:2], "z_base": float(cp_p[2])},
                        button={"name": "one_cup", "pos": geo_p["machine"]["features"]["buttons"]["one_cup"]})
    perc["goals"] = {"spout": sc_p["goal"]["spout"], "handover": sc_p["goal"]["xy"], "tray": sc_p["fixtures"]["tray"]["pos"][:2] if "tray" in fx else None}
    geo.clear(); geo.update(geo_p); ep.sc = sc_p; ep.sc_truth = sc_t
    goal = sc_p["goal"]; spout = {"type": "place", "xy": goal["spout"]["xy"], "z_base": goal["spout"]["z_base"], "arm": a_arm}

    LIVE = LiveGate(os.environ["CROSSBOT_LIVE_DIR"]) if os.environ.get("CROSSBOT_LIVE_DIR") else None
    if LIVE is not None:
        perc["live"] = LIVE.log
        cmd = LIVE.wait(ep, "to_spout", lambda sk, pr: sk == "place" and pr.get("target") == "coffee_machine")
        if cmd is None:
            return done(False, "live: stopped or no command before to_spout")
    _plog('to_spout start', ep); t0 = time.time(); ep.chain_stage = "to_spout"
    r = run_to_spout(ep, o=o_p, goal=spout, side=a_arm); r["stage"] = "to_spout"
    p_ = T.body_pose(ep.obj_path)
    r["truth_under_outlet"] = bool(FILL.cup_under_spout(p_["pos"], success.tilt_deg(p_["quat"]), goal_t["spout"]["xy"], goal_t["spout"]["z_base"], xy_tol=0.022))
    r["truth_cup_to_cup_place_mm"] = _xy_mm(p_["pos"], goal_t["spout"]["xy"]); r["own_check_ok"] = r["ok"]; r["ok"] = bool(r["ok"]) and r["truth_under_outlet"]
    stages.append(r); tick("to_spout", t0)
    if LIVE is not None:
        LIVE.finish(ep, cmd, r)
    if not r["ok"]:
        return done(False, "to_spout: " + str(r.get("failure") or "cup not under the true outlet"))
    # where the skill itself set the cup down: the D00864 in-slot spot is shifted 14 mm out from the body and 4 mm away from
    # the wand relative to cup_place (spout_targets, profile=True); perc_v6 used cup_place and was 14 mm off
    _spot = spout_targets(spout["xy"], spout["z_base"], np.zeros(3), np.zeros(3), _machine_dir(), True, _wand_xy())[0]
    place_memory = {"xy": [float(_spot[0]), float(_spot[1])], "source": "own in-slot place target (spout_targets on the perceived machine)"}
    if LIVE is not None:
        cmd = LIVE.wait(ep, "press", lambda sk, pr: sk == "press")
        if cmd is None:
            return done(False, "live: stopped or no command before press")
    _plog('press start', ep); t0 = time.time(); ep.chain_stage = "press"
    r = run_press(ep, button="one_cup", expect={"brewing": "one_cup"}, side=a_arm); r["stage"] = "press_one_cup"; stages.append(r); tick("press", t0)
    if not r["ok"]:
        return done(False, "press_one_cup: " + str(r.get("failure")))
    t0 = time.time(); ep.phase = "wait_brew"; ep.chain_stage = "fill"; n = 0
    while ep.panel.state.brewing and n < int(40 * PHYS_HZ):
        ep.step(SUB); n += SUB
    if ep.fill_dynamic and not ep.panel.state.brewing and 0.0 < BREW_TARGET_FRACTION - (ep.fill_fraction or 0.0) <= 0.02 \
            and not any(b_.get("event") == "cup_not_under_spout" for b_ in ep.brew_log):
        ep.set_fill(BREW_TARGET_FRACTION); ep.step(SUB)
    filled = (not ep.fill_dynamic) or (ep.fill_fraction or 0.0) >= BREW_TARGET_FRACTION - 1e-6
    stages.append({"stage": "wait_brew", "ok": (not ep.panel.state.brewing) and filled, "waited_sim_s": round(n / PHYS_HZ, 2),
                   "fill_fraction": ep.fill_fraction, "brew_log": ep.brew_log[-6:], "note": "brew gate uses the TRUE outlet and cup"}); tick("wait_brew", t0)
    if LIVE is not None:               # the agent's press step = press + brew until the cup is filled
        LIVE.finish(ep, cmd, dict(stages[-1], ok=bool(stages[-2]["ok"]) and bool(stages[-1]["ok"]), stage="press_one_cup+wait_brew",
                                  failure=stages[-2].get("failure") or (None if stages[-1]["ok"] else "cup not filled")))
    if not stages[-1]["ok"]:
        return done(False, "wait_brew: cup not filled")
    # cup at the outlet: re-perceive (wrist + bird-eye); under the brew head it is often hidden -> the arm's own release pose
    t0 = time.time(); ep.phase = "perceive_cup_spout"
    fr2 = rig_frames(list(rigs), ep=ep); cup2, d2 = perceive_cup(ep, fr2, model, near=place_memory["xy"], near_tol=0.04)
    tc = T.body_pose(ep.obj_path)["pos"]
    if cup2 is None:
        cup2 = {"xy": place_memory["xy"], "z_base": float(goal["spout"]["z_base"]), "source": place_memory["source"]}
    if MEM is not None:
        rc = remember("customer_cup", "paper coffee cup", [cup2["xy"][0], cup2["xy"][1], cup2["z_base"]], sensor="+".join(cup2.get("views", [])) or "arm_release",
                      etype="cup", ev=[cup2.get("source", "cosmos+sam3+depth")])
        cup2 = dict(cup2, xy=rc["xyz"][:2], z_base=rc["xyz"][2])
    perc["cup_at_spout"] = dict(cup2, **d2, truth_xy_err_mm=_xy_mm(cup2["xy"], tc), truth_z_base_err_mm=round((cup2["z_base"] - tc[2]) * 1e3, 2))
    tick("perceive_cup_spout", t0)
    if LIVE is not None:
        cmd = LIVE.wait(ep, "to_handover", lambda sk, pr: sk == "place" and pr.get("target") == "handover_spot")
        if cmd is None:
            return done(False, "live: stopped or no command before to_handover")
    _plog('to_handover start', ep); t0 = time.time(); ep.chain_stage = "to_handover"
    r = run_from_spout(ep, o=_cup_dict(o0, cup2), goal={"type": "place", "xy": goal["xy"], "z_base": goal["z_base"]}, side=a_arm)
    r["stage"] = "to_handover"; r["own_check_ok"] = r["ok"]
    chk = success.placed(ep.track[-12:], goal_t["xy"], goal_t["z_base"], s_cfg["pos_tol_m"], s_cfg["upright_tol_deg"], s_cfg["stable_s"], ep.grip_closed[-12:], REC_HZ)
    r["truth_check"] = chk; r["ok"] = bool(r["ok"]) and bool(chk["ok"]); stages.append(r); tick("to_handover", t0)
    if LIVE is not None:
        LIVE.finish(ep, cmd, r)
    if not r["ok"]:
        return done(False, "to_handover: " + str(r.get("failure") or chk.get("reason")))
    if a.then_tray and LIVE is not None:
        cmd = LIVE.wait(ep, "to_tray", lambda sk, pr: sk == "place" and pr.get("target") == "tray")
        if cmd is None:
            return done(False, "live: stopped or no command before to_tray")
    if a.then_tray and _fx("clear_arm_a"):
        r = _clear_arm(ep, a_arm, o0); r["stage"] = "arm_a_clear"; stages.append(r)
    if a.then_tray:
        t0 = time.time(); ep.phase = "perceive_tray"
        fr3 = rig_frames(list(rigs), ep=ep)
        if "tray" not in fx:
            fx3 = perceive_fixtures(ep, fr3)
            if "tray" not in fx3:
                return done(False, "perceive: tray tag not found")
            if MEM is not None:
                rt = remember("serving_tray", "serving tray", fx3["tray"]["xyz"], fx3["tray"].get("yaw_deg"), sensor=str(fx3["tray"].get("sensor")), ev=["aruco tray tag"])
                fx3["tray"] = dict(fx3["tray"], xyz=rt["xyz"], yaw_deg=rt["yaw_deg"])
            fx["tray"] = fx3["tray"]; perc["fixtures"]["tray"] = dict(fx3["tray"], truth_xy_err_mm=_xy_mm(fx3["tray"]["xyz"], sc_t["fixtures"]["tray"]["pos"]), when="before to_tray")
            sc_p["fixtures"]["tray"]["pos"] = [float(fx3["tray"]["xyz"][0]), float(fx3["tray"]["xyz"][1]), top]; sc_p["fixtures"]["tray"]["yaw_deg"] = float(fx3["tray"]["yaw_deg"])
        cup3, d3 = perceive_cup(ep, fr3, model, near=goal["xy"], near_tol=0.05); tc = T.body_pose(ep.obj_path)["pos"]
        if cup3 is None:
            return done(False, "perceive: cup at the handover spot not found")
        if MEM is not None:
            rc = remember("customer_cup", "paper coffee cup", [cup3["xy"][0], cup3["xy"][1], cup3["z_base"]], sensor="+".join(cup3.get("views", [])), etype="cup", ev=["cosmos+sam3+depth"])
            cup3 = dict(cup3, xy=rc["xyz"][:2], z_base=rc["xyz"][2])
        perc["cup_at_handover"] = dict(cup3, **d3, truth_xy_err_mm=_xy_mm(cup3["xy"], tc), truth_z_base_err_mm=round((cup3["z_base"] - tc[2]) * 1e3, 2))
        tick("perceive_tray", t0)
        t = sc_p["fixtures"]["tray"]; tt = sc_t["fixtures"]["tray"]
        tray_goal = {"type": "place", "xy": [float(t["pos"][0]), float(t["pos"][1])], "z_base": top + randomize.TRAY_BASE_M, "arm": b_arm}
        _plog('to_tray start', ep); t0 = time.time(); ep.chain_stage = "to_tray"
        r = run_side_place(ep, _cup_dict(o0, cup3), tray_goal, b_arm, lidded=False); r["stage"] = "handover_to_tray"; r["own_check_ok"] = r["ok"]
        chk = success.placed(ep.track[-12:], [float(tt["pos"][0]), float(tt["pos"][1])], float(tt["pos"][2]) + randomize.TRAY_BASE_M,
                             s_cfg["pos_tol_m"], s_cfg["upright_tol_deg"], s_cfg["stable_s"], ep.grip_closed[-12:], REC_HZ)
        r["truth_check"] = chk; r["ok"] = bool(r["ok"]) and bool(chk["ok"]); stages.append(r); tick("to_tray", t0)
        if LIVE is not None:
            LIVE.finish(ep, cmd, r, cup_on_tray_measured=perc.get("cup_at_handover"))
        if not r["ok"]:
            return done(False, "handover_to_tray: " + str(r.get("failure") or chk.get("reason")))
    return done(True)


# ---------------------------------------------------------------------------------------------------------------------
# Generic station primitives (CROSSBOT_PRIMITIVES=1 with CROSSBOT_LIVE_DIR): look / pick(entity) / place(entity, target) /
# press(entity). No stage list and no order check: every call rebuilds the planning scene from shared memory read at call
# time, chooses the motion type and the arm from geometry, runs the cuRobo skill in physics, re-perceives the result and
# writes it back to memory. Which primitive to call, on what, and when is decided by the robot's agents, not here.
# pick grasps, lifts and verifies the grasp (F8); place only carries, sets down and releases. Baselines kept behind flags:
# CROSSBOT_PLACE_GRASPS_BASELINE=1 (old combined grasp-in-place), CROSSBOT_SIM_READS_BASELINE=1 (old simulator reads),
# CROSSBOT_CUP_SIZE_CATALOGUE=1 (catalogue cup size). The stage executor (LiveGate + run_make_coffee_perceived) stays too.
PRIMITIVES = os.environ.get("CROSSBOT_PRIMITIVES") == "1"
ENTITY_ALIASES = {"mug_1": "customer_cup", "cup": "customer_cup", "coffee_machine": "espresso_machine",
                  "handover_spot": "handover_coaster", "tray": "serving_tray", "xarm_station": "station_table"}
CUP_SUPPORT_TOL_M = 0.004   # measured surface around the cup base within this of a candidate support height (table 0, tray floor 8 mm apart)
SURFACE_SECTORS = 8            # annulus around a standing object split into angular sectors (one-plane test)
SURFACE_MIN_SECTORS = 6        # at least this many sectors with >= 20 depth points, else no support fact
SURFACE_PLANE_SPREAD_MM = 4.0  # sector medians within this count as one plane (recorded: <= 2.4 single, >= 9 two surfaces)
SURFACE_DROP_MIN_KEEP = 6      # fixBuild3n: the single highest sector may be set aside only when at least this many sectors remain
CUP_BASE_TOL_M = 0.005         # fixBuild3n: measured cup base within this of the matched support surface (else not standing on it)
TRAY_SUPPORT_TOL_M = 0.006   # measured tray floor within this of (table plane + declared floor thickness) counts as resting on the table
ARM_REACH_M = float(os.environ.get("CROSSBOT_ARM_REACH_M", "0.75"))
SLOT_MATCH_M = 0.04          # an entity within this of the machine's slot spot counts as standing in the machine
PRESS_TRAVEL_MIN_M = 0.003   # machine spec: one_cup triggers at 3 mm cap travel
PRESS_FORCE_MIN_N = 0.3      # sensed push force along the button normal that counts as contact
PRESS_SHORT_MIN_M = 0.001    # or: the stiff arm stopped this far short of the commanded push (pushed back by the button spring)
FINGERTIP_BEYOND_TCP_M = 0.0025   # gripper geometry: closed fingertip face beyond the TCP along the press axis (press calibration: 4.5 mm push -> 3.47 mm travel with the TCP 3.5 mm short)
SKILLS_SPEC = {
    "look": {"params": {"target": "optional: 'station' (default) | 'espresso_machine' | an entity id", "arm": "optional 'left'|'right' (espresso_machine only)"},
             "effect": "perceive and write to memory; cups: position, size from depth, fill level from depth when visible from above. The station look also looks at the "
                       "espresso machine when it is not in memory yet, so one opening inspect stores everything the task needs (machine with spout and buttons, tray, "
                       "handover coaster, cup pose and size). With several cups the order's cup is chosen by its declared appearance; still ambiguous after a re-look = refusal"},
    "pick": {"params": {"entity": "entity id (cups only)", "for_target": "entity id of the object's NEXT destination (where the following place puts it), never the surface it stands on now; "
                                                    "the grasp is shaped for that destination, so a cup going into the machine slot must be picked with for_target=<the machine's entity id>. "
                                                    "Required when picking from a table surface, optional from the machine slot", "arm": "optional"},
             "effect": "approach, grasp, lift (and slide out of the machine slot); verified by finger contact (drive stopped short of closed + grip effort), camera re-perception in hand (rise with the lift, centred between the pads). "
                       "If memory holds has_repick_pose(entity, support) the station picks it with the arm and the joint configurations stored when it was placed "
                       "(cuRobo plans them fresh; a camera check at the pre-grasp pose; cup moved more than 5 mm -> memory invalidated, normal pick). "
                       "If the cup size is not yet measured it re-inspects the station once itself"},
    "place": {"params": {"entity": "the held entity", "target": "espresso_machine | station_table (xarm_station: a free table spot the station picks from its bird-eye obstacles and remembered fixtures) | handover_coaster | serving_tray | any remembered surface entity", "arm": "ignored: the holding arm places"},
              "effect": "carry, set down, release, retreat; refuses if the entity is not held (place never grasps); verified by re-perception and the measured support. "
                        "On success it stores the placement (arm, release configuration, approach/retreat path, cup pose after release) and publishes has_repick_pose(entity, target)"},
    "press": {"params": {"entity": "espresso_machine", "button": "one_cup (default) | two_cups | other machine buttons", "arm": "optional"},
              "effect": "press the button; success from the robot's own sensing (fingertip travel past the cap from kinematics + push force from joint efforts); then wait the machine's specified brew time. A cup already brewed is never pressed again. Profile verified-press-assumed-fill: after a verified press with the cup measured in the slot and the full cycle, the fill is ASSUMED (assumed_contents, not measured; no liquid-level check)"}}


CATALOG_INSPECT = {"params": {"target": "xarm_station | station | espresso_machine | an entity id"}, "effect": "same as look; adds inspected_by(target, xarm7_bimanual) and measured.station_calibration"}


class PrimitiveServer(LiveGate):
    PRIMS = ("look", "pick", "place", "press")

    def __init__(self, d, memory_ns):
        super().__init__(d); self.ns = memory_ns

    def next(self, ep, timeout_sim_s=7200.0):
        self._write("ready.json", {"executor": "xarm7_bimanual_station", "mode": "primitives", "primitives": list(self.PRIMS), "skills": dict(SKILLS_SPEC, inspect=CATALOG_INSPECT),
                                   "catalog": {"skills": ["inspect", "pick", "place", "press"], "params": {"inspect": ["target"], "pick": ["object", "for_target"], "place": ["object", "target"], "press": ["device", "button"]},
                                               "cmd_arm": "cmd.arm is honoured; the call is refused (never switched) when that arm cannot reach"},
                                   "entity_aliases": ENTITY_ALIASES, "memory_namespace": self.ns, "t_wall": time.time(), "sim_t": ep.k / PHYS_HZ})
        n = 0
        while True:
            if (self.d.parent / "STOP").exists():
                return None
            cmds = sorted(c for c in (self.d / "cmd").glob("*.json") if c.stem not in self.done)
            if not cmds:
                ep.step(SUB); n += SUB
                if n > timeout_sim_s * PHYS_HZ:
                    return None
                continue
            c = cmds[0]; self.done.add(c.stem)
            try:
                cmd = json.loads(c.read_text()); cmd.setdefault("seq", c.stem)
            except Exception:
                self.done.discard(c.stem); continue
            cmd["_t0"] = time.time(); cmd["_k0"] = ep.k
            return cmd

    def reply(self, ep, cmd, ok, why=None, **kw):
        self.result(cmd, ok, why, sim_t0=round(cmd["_k0"] / PHYS_HZ, 2), sim_t1=round(ep.k / PHYS_HZ, 2),
                    wall_s=round(time.time() - cmd["_t0"], 1), executor_mode="primitives", **kw)


def _cup_inside_z(frames, xy, r, zlo, zhi, min_down=0.5):
    """Depth points inside the cup (within 0.55 r of its axis) seen by cameras looking down: the liquid surface, or the
    inner bottom when empty. Returns the median height or None."""
    zs = []; used = []
    for n, fr in frames.items():
        T_ = np.asarray(fr["T_world_cam"], float)
        if fr.get("depth_mm") is None or T_[2, 2] > -min_down:
            continue
        d = np.asarray(fr["depth_mm"], float) / 1000.0; K = np.asarray(fr["K"], float); v, u = np.nonzero(d > 0)
        z = d[v, u]; x = (u - K[0, 2]) * z / K[0, 0]; y = (v - K[1, 2]) * z / K[1, 1]
        Pw = T_[:3, :3] @ np.stack([x, y, z]) + T_[:3, 3:4]
        rr = np.hypot(Pw[0] - xy[0], Pw[1] - xy[1]); m = (rr < 0.55 * r) & (Pw[2] > zlo) & (Pw[2] < zhi)
        if int(m.sum()) > 30:
            zs.append(Pw[2][m]); used.append(n)
    if not zs:
        return None
    a = np.concatenate(zs)
    return {"median_z": float(np.median(a)), "n": int(a.size), "views": used}


def _rim_down(frames, xy, r_top, z_sup, min_down=0.5, z_max=None):
    """fixBuild3k: cup rim height from cameras looking DOWN (bird-eye; a wrist only when it looks down): depth points in the annulus
    0.75 r_top .. r_top + 2 mm around the cup axis and 3-25 cm above the support, 90th percentile. Side views are excluded: in 3h 60004
    the left wrist saw the cup from the side with the gripper around it and its top read 28 mm low. None = rim not visible."""
    zs = []; used = []
    for n, fr in frames.items():
        T_ = np.asarray(fr["T_world_cam"], float)
        if fr.get("depth_mm") is None or T_[2, 2] > -min_down:
            continue
        d = np.asarray(fr["depth_mm"], float) / 1000.0; K = np.asarray(fr["K"], float); v, u = np.nonzero(d > 0)
        z = d[v, u]; x = (u - K[0, 2]) * z / K[0, 0]; y = (v - K[1, 2]) * z / K[1, 1]
        Pw = T_[:3, :3] @ np.stack([x, y, z]) + T_[:3, 3:4]
        rr = np.hypot(Pw[0] - xy[0], Pw[1] - xy[1])
        m = (rr > 0.75 * r_top) & (rr < r_top + 0.002) & (Pw[2] > z_sup + 0.03) & (Pw[2] < (z_sup + 0.25 if z_max is None else min(z_sup + 0.25, z_max)))
        if int(m.sum()) > 30:
            zs.append(Pw[2][m]); used.append(n)
    if not zs:
        return None
    a = np.concatenate(zs)
    return {"rim_z": float(np.percentile(a, 90)), "n": int(a.size), "views": used, "p50_z": float(np.percentile(a, 50))}


def _tray_support(frames, xyz, yaw_deg, top, table_size, cup_xy=None):
    """Measured support of the tray: bird-eye depth points on the tray floor (inner rectangle around the tag-solved centre,
    away from the rims and any cup on it). The tray rests on the table when its floor is at the table plane plus the declared
    floor thickness and its centre lies inside the table footprint. Returns a dict or None (no downward view)."""
    from crossbot.datagen import randomize as _R
    c, s_ = math.cos(math.radians(yaw_deg or 0.0)), math.sin(math.radians(yaw_deg or 0.0)); zs = []; used = []
    for n, fr in frames.items():
        T_ = np.asarray(fr["T_world_cam"], float)
        if fr.get("depth_mm") is None or T_[2, 2] > -0.5:
            continue
        d = np.asarray(fr["depth_mm"], float) / 1000.0; K = np.asarray(fr["K"], float); v, u = np.nonzero(d > 0)
        z = d[v, u]; x = (u - K[0, 2]) * z / K[0, 0]; y = (v - K[1, 2]) * z / K[1, 1]
        Pw = T_[:3, :3] @ np.stack([x, y, z]) + T_[:3, 3:4]
        dx, dy = Pw[0] - xyz[0], Pw[1] - xyz[1]; lx, ly = c * dx + s_ * dy, -s_ * dx + c * dy
        m = (np.abs(lx) < 0.15) & (np.abs(ly) < 0.09) & (Pw[2] > top - 0.03) & (Pw[2] < top + 0.03)
        if cup_xy is not None:
            m &= np.hypot(Pw[0] - cup_xy[0], Pw[1] - cup_xy[1]) > 0.06
        if int(m.sum()) > 200:
            zs.append(Pw[2][m]); used.append(n)
    if not zs:
        return None
    zf = float(np.median(np.concatenate(zs))); L, Wd = table_size
    inside = abs(xyz[0]) <= L / 2 and abs(xyz[1]) <= Wd / 2
    off = zf - (top + _R.TRAY_BASE_M)
    return {"floor_z": round(zf, 4), "floor_above_table_mm": round((zf - top) * 1e3, 1), "expected_mm": round(_R.TRAY_BASE_M * 1e3, 1),
            "residual_mm": round(off * 1e3, 1), "centre_inside_table": bool(inside), "views": used,
            "on_table": bool(inside and abs(off) <= TRAY_SUPPORT_TOL_M)}


def _surface_around(frames, xy, r_in, r_out, zlo, zhi):
    """Depth points on the surface around a standing object (annulus r_in..r_out about its axis, height band zlo..zhi),
    from cameras looking down. Returns {median_z, iqr_mm, n, views} or None."""
    zs = []; used = []; angs = []
    for n, fr in frames.items():
        T_ = np.asarray(fr["T_world_cam"], float)
        if fr.get("depth_mm") is None or T_[2, 2] > -0.5:
            continue
        d = np.asarray(fr["depth_mm"], float) / 1000.0; K = np.asarray(fr["K"], float); v, u = np.nonzero(d > 0)
        z = d[v, u]; x = (u - K[0, 2]) * z / K[0, 0]; y = (v - K[1, 2]) * z / K[1, 1]
        Pw = T_[:3, :3] @ np.stack([x, y, z]) + T_[:3, 3:4]
        rr = np.hypot(Pw[0] - xy[0], Pw[1] - xy[1]); m = (rr > r_in) & (rr < r_out) & (Pw[2] > zlo) & (Pw[2] < zhi)
        if int(m.sum()) > 150:
            zs.append(Pw[2][m]); used.append(n); angs.append(np.arctan2(Pw[1][m] - xy[1], Pw[0][m] - xy[0]))
    if not zs:
        return None
    a = np.concatenate(zs); q1, q3 = np.percentile(a, [25, 75])
    # One-plane test (e2ediag_4/5/5b): the D435i noise alone gives an IQR of 4.2-4.5 mm on the flat table, coaster and tray floor
    # at the bird-eye range, so an IQR limit of 4 mm refused every cafe cup. Medians of 8 angular sectors average the noise out:
    # recorded frames give a spread <= 2.4 mm on single surfaces and 9-24 mm where the annulus spans the tray wall or floor edge.
    ang = np.concatenate(angs); sec = ((ang + math.pi) / (2 * math.pi) * SURFACE_SECTORS).astype(int) % SURFACE_SECTORS
    meds = [float(np.median(a[sec == s])) for s in range(SURFACE_SECTORS) if int((sec == s).sum()) >= 20]
    spread = round((max(meds) - min(meds)) * 1e3, 2) if len(meds) >= SURFACE_MIN_SECTORS else None
    stats = [[s, round(float(np.median(a[sec == s])), 5), int((sec == s).sum())] for s in range(SURFACE_SECTORS) if int((sec == s).sum()) >= 20]
    return {"median_z": float(np.median(a)), "iqr_mm": round(float(q3 - q1) * 1e3, 2), "n": int(a.size), "views": used,
            "sector_median_spread_mm": spread, "sectors": len(meds), "sector_stats": stats}


def _plane_test(srf, limit_mm=SURFACE_PLANE_SPREAD_MM):
    # fixBuild3n one-plane test on the ring around a standing object. Same 4 mm limit on the spread of sector medians. If all
    # sectors exceed it, the single HIGHEST sector may be set aside when at least SURFACE_DROP_MIN_KEEP sectors remain: an object lying
    # next to the cup (agentic run 60004: a red cup on its side at 71-74 mm from the cup axis) raises one sector, while a support
    # step (tray floor or wall vs table) spans several sectors and still fails. Returns (ok, evidence).
    st = sorted(srf.get("sector_stats") or [], key=lambda r: r[1])
    ev = {"limit_mm": limit_mm, "sectors": len(st)}
    if len(st) < SURFACE_MIN_SECTORS:
        ev["why"] = "surface around the cup seen in only %d of %d sectors" % (len(st), SURFACE_SECTORS); return False, ev
    meds = [r[1] for r in st]
    ev["spread_all_mm"] = round((meds[-1] - meds[0]) * 1e3, 2)
    if ev["spread_all_mm"] <= limit_mm:
        ev["rule"] = "all sectors"; return True, ev
    if len(st) - 1 >= SURFACE_DROP_MIN_KEEP:
        ev["dropped_sector"] = {"sector": st[-1][0], "above_lowest_mm": ev["spread_all_mm"], "points": st[-1][2]}
        ev["spread_kept_mm"] = round((meds[-2] - meds[0]) * 1e3, 2)
        if ev["spread_kept_mm"] <= limit_mm:
            ev["rule"] = "highest sector set aside (one raised sector = object beside the cup; a support step spans several)"; return True, ev
    ev["why"] = "surface around the cup is not one plane (sector medians %.1f mm apart%s)" % (
        ev["spread_all_mm"], "; %.1f mm without the highest sector" % ev["spread_kept_mm"] if "spread_kept_mm" in ev else "")
    return False, ev


def run_station_primitives(ep):
    global _LEDGER
    from crossbot.datagen import multitable as _MT
    from crossbot.datagen import machine as _MCH
    from crossbot.perception.station_memory import StationMemory
    sc_t, goal_t = ep.sc, ep.sc["goal"]
    o0 = sc_t["objects"][0]; top = float(geo["top"])
    geo_t = json.loads(json.dumps(geo, default=list)); s_cfg = cfg["tasks"][ep.job.task]["success"]
    ns = os.environ.get("CROSSBOT_MEMORY_NS") or "xarm_prims_%s_%d" % (str(sc_t.get("id", "scene")).replace("/", "_"), int(time.time()))
    MEM = StationMemory(ns, robot=os.environ.get("CROSSBOT_MEMORY_WRITER", "xarm_cell"))
    # fixBuild3v (coordinator, agentic run 4): a launcher that set only the trial profile left the station strict, so no
    # brewed_with / assumed_contents were published. Fall back to the run's trial profile (same names, e.g. verified-press-assumed-fill).
    RUN_PROFILE = os.environ.get("CROSSBOT_RUN_PROFILE") or os.environ.get("CROSSBOT_TRIAL_PROFILE") or "strict"
    BREWS = SP.BrewLedger()             # cups brewed in this run (verified press, cup measured in the slot): never pressed again
    TABLE = {"home": None, "spot": None}   # the cup's own earlier table spot (preferred place spot) and the last chosen spot
    srv = PrimitiveServer(os.environ["CROSSBOT_LIVE_DIR"], ns)
    stages = []; away = {"left": False, "right": False}; slot_spot = {}
    # returnHomeFix: each arm's joint pose at station start (measured joint state), where the arm that placed the cup on the tray returns
    HOME_START = {s_: np.asarray(ep.q(s_), float)[:7].copy() for s_ in ("left", "right")}
    HOME_SRC = "measured arm joint state at station start (run_station_primitives entry, before the first primitive)"
    global _CUPEST
    BASE_READS = os.environ.get("CROSSBOT_SIM_READS_BASELINE") == "1"
    BASE_PLACE = os.environ.get("CROSSBOT_PLACE_GRASPS_BASELINE") == "1"
    SIZE_CAT = os.environ.get("CROSSBOT_CUP_SIZE_CATALOGUE") == "1"
    _CUPEST = None if BASE_READS else CupEstimate(); _LEDGER = None; all_fb = {}
    _SPLIT.update(mode=None, state=None)
    cat_model = dict(o0["dims"])
    SIZE = {"model": dict(cat_model), "source": "catalogue", "measured": None}
    CUPINFO = {"bottom_z": None, "bottom_source": None, "fill": None}
    _orig_bp = T.body_pose; _orig_grip = ep.grip; _orig_settle = ep.grip_settle; _EVAL_BP[0] = _orig_bp      # evaluation-only receipts
    perc = {"mode": "primitives", "memory": {"namespace": MEM.ns, "uri": MEM.uri, "writer": MEM.robot, "log": MEM.log}, "calls": srv.log,
            "baseline_flags": {"sim_reads": BASE_READS, "place_grasps": BASE_PLACE, "cup_size_catalogue": SIZE_CAT},
            "declared_interface_facts": ["station calibration: arm bases, table height, camera mounts", "machine model: slot, buttons, button travel spec, brew time per button",
                                         "support heights of known fixtures (tray floor)", "cup profile shape (taper) for the held-cup model"],
            "remaining_privileged": ["machine prior pose from the station map (aims the first wrist look only)",
                                     "machine collision body from the station map until the machine is in memory"],
            "perceived_obstacles": "other objects on the table: bird-eye depth columns at each station inspect (depth_obstacles), not the scene"}

    def _bp_rec(path, *a_, **k_):
        if _LEDGER is not None and path == ep.obj_path:
            caller = sys._getframe(1).f_code.co_name
            if caller not in ("p_place", "p_look", "p_pick", "p_press", "_cup_pose", "evaluation", "record", "update_brew_fill", "step"):
                if not BASE_READS:      # strict: a skill reading the simulated cup fails loudly instead of acting on it
                    raise SimReadRefused("simulated cup pose read inside %s" % caller)
                _fallback("F11", caller, "simulated cup pose read inside a skill")
        return _orig_bp(path, *a_, **k_)
    T.body_pose = _bp_rec

    def _grip_hook(orig):
        def g_(side, to, *a_, **k_):
            out = orig(side, to, *a_, **k_)
            if _CUPEST is not None:
                c_ = ep.ctl[side]; fr = float(c_.q()[c_.grip_idx[0]])
                if to >= 0.2:
                    _CUPEST.on_close(ep, side, fr, float(to))
                else:
                    if _CUPEST.held == side:       # placement memory: the configuration at which the held cup was released
                        ep._release = {"side": side, "q": ep.q(side).tolist(), "k": int(ep.k),
                                       "cup_in_tcp_m": None if _CUPEST.off_tcp is None else _CUPEST.off_tcp.tolist(),
                                       "cup_quat_in_tcp_wxyz": _qwxyz_mul(_qwxyz_inv(_tcp(ep, side)[1]), _CUPEST.pose(ep)["quat"])}
                    _CUPEST.on_open(ep, side)
            return out
        return g_
    ep.grip = _grip_hook(_orig_grip); ep.grip_settle = _grip_hook(_orig_settle)
    _orig_follow = ep.follow; ep._seg_log = []; ep._release = None; ep._repick = None

    def _follow_log(side, traj, grip, *a_, **k_):
        k0_ = int(ep.k); q0_ = ep.q(side).tolist()
        out_ = _orig_follow(side, traj, grip, *a_, **k_)
        if _SPLIT.get("mode") == "place":
            ep._seg_log.append({"phase": ep.phase, "side": side, "k0": k0_, "k1": int(ep.k), "q0": q0_, "q1": ep.q(side).tolist(),
                                "commanded_path": {"dt": float(traj["dt"]), "q": np.asarray(traj["q"], float).round(6).tolist()}})
        return out_
    ep.follow = _follow_log

    def placement_write(eid, rec):
        placement_forget(eid, "superseded by a new verified place")
        f_ = MEM.mg.assert_fact(eid, "placement_memory", json.dumps(rec, default=float), observer=MEM.robot, confidence=1.0,
                                source="interaction", evidence=["xarm place receipt"])
        return getattr(f_, "id", None)

    def placement_read(eid):
        try:
            g_ = MEM._MG(MEM.store, namespace=MEM.ns, dynamic_types=("person", "cup"))
            f_ = g_.current(g_.canonical(eid) if eid in g_.entities else eid, "placement_memory")
            if f_ is None:
                return None
            return dict(json.loads(f_.obj), fact_id=f_.id)
        except Exception as ex_:
            return {"read_error": "%s: %s" % (type(ex_).__name__, str(ex_)[:120])}

    def placement_forget(eid, why):
        try:
            f_ = MEM.mg.current(eid, "placement_memory")
            if f_ is not None:
                MEM.mg.retract(f_.id, time.time()); MEM.log.append({"op": "retract", "entity": eid, "predicate": "placement_memory", "why": why})
                return f_.id
        except Exception as ex_:
            MEM.log.append({"op": "retract_error", "entity": eid, "why": "%s: %s" % (type(ex_).__name__, str(ex_)[:120])})
        return None

    def _cup_r_at(h_):          # declared cup profile (configs/assets/d00864.json cone + sleeve); scoring geometry only
        try:
            cu = ACFG["cup"]; r_ = float(cu["cone_k"]) * float(h_) + float(cu["cone_b"])
            lo_, hi_ = cu.get("sleeve_z_m") or (0.0, 0.0)
            return r_ + (float(cu.get("sleeve_thickness_m", 0.0)) if lo_ <= h_ <= hi_ else 0.0) if 0.0 <= h_ <= float(cu["h"]) else None
        except Exception:
            return None
    def _cup_h_decl():
        try:
            return float(ACFG["cup"]["h"])
        except Exception:
            return None
    TRACE = GraspTrace(lambda: _orig_bp(ep.obj_path), _cup_r_at, _cup_h_decl()) if GRASP_TRACE else None
    ep.trace_cb = TRACE

    def done(ok, failure=None):
        global _CUPEST, _LEDGER
        geo.clear(); geo.update(geo_t); ep.sc = sc_t; T.body_pose = _orig_bp; ep.grip = _orig_grip; ep.grip_settle = _orig_settle; _HOOKS.clear()
        perc["fallbacks_all_calls"] = list(all_fb.values()); perc["cup_estimate_events"] = _CUPEST.events if _CUPEST else None
        perc["cup_size"] = {"source": SIZE["source"], "measured": SIZE["measured"]}; _SPLIT.update(mode=None, state=None)
        _CUPEST = None; _LEDGER = None
        return {"ok": ok, "failure": failure, "stages": stages, "perceived": perc, "mode": "primitives"}

    def canon(e):
        e = str(e or ""); return ENTITY_ALIASES.get(e, e)

    def remember(eid, label, xyz, yaw=None, sensor="", etype="object", ev=(), std=0.003):
        MEM.observe(eid, label, [float(v) for v in xyz], yaw, sensor=sensor, std_m=float(std), entity_type=etype, evidence=list(ev))
        r_ = MEM.recall(eid)
        if r_ is None:
            raise RuntimeError("memory read-back missing " + eid)
        return r_

    def cup_obj(xy, z_base):
        return _cup_dict(dict(o0, dims=SIZE["model"]), {"xy": xy, "z_base": z_base})

    PERC_OBS = {"objects": None, "info": None}

    def scene_from_memory():
        mem = {k: MEM.recall(k) for k in ("espresso_machine", "handover_coaster", "serving_tray", "customer_cup")}
        m = mem["espresso_machine"]
        g = _MT.table_geometry(m["xyz"][0], m["xyz"][1], m["yaw_deg"]) if m else json.loads(json.dumps(geo_t, default=list))
        for k, v in geo_t.items():
            g.setdefault(k, v)
        sc = json.loads(json.dumps(sc_t, default=list)); sc["machine"] = g["machine"]; fxs = sc.get("fixtures") or {}
        if mem["handover_coaster"] and "handover_spot" in fxs:
            fxs["handover_spot"]["pos"] = [mem["handover_coaster"]["xyz"][0], mem["handover_coaster"]["xyz"][1], top]
        if mem["serving_tray"] and "tray" in fxs:
            fxs["tray"]["pos"] = [mem["serving_tray"]["xyz"][0], mem["serving_tray"]["xyz"][1], top]
            fxs["tray"]["yaw_deg"] = float(mem["serving_tray"]["yaw_deg"] or 0.0)
        # other objects on the table: the bird-eye depth obstacles of the last station inspect, never the scene's distractors
        # (none before the first inspect; the primitives always inspect before acting)
        sc["objects"] = [sc["objects"][0]] + [o_ for o_ in sc["objects"][1:] if o_.get("role") not in ("distractor",)] + list(PERC_OBS["objects"] or [])
        if mem["customer_cup"]:
            sc["objects"][0] = cup_obj(mem["customer_cup"]["xyz"][:2], mem["customer_cup"]["xyz"][2])
            if _CUPEST is not None:
                _CUPEST.set_seen(mem["customer_cup"]["xyz"], mem["customer_cup"].get("std_m") or 0.003, "memory (perceived)")
        else:
            sc["objects"][0] = dict(sc["objects"][0], dims=SIZE["model"])
        geo.clear(); geo.update(g); ep.sc = sc; ep.sc_truth = sc_t
        return mem

    def slot_xy():
        if "xy" in slot_spot:
            return slot_spot["xy"]
        cp = geo["machine"]["features"]["cup_place"]
        s_ = spout_targets(cp[:2], float(cp[2]), np.zeros(3), np.zeros(3), _machine_dir(), True, _wand_xy())[0]
        return [float(s_[0]), float(s_[1])]

    def arm_for(points, want=None):
        d = {s: [round(float(np.linalg.norm(np.asarray(b, float) - np.asarray(p[:2], float))), 3) for p in points] for s, b in geo["arm_bases"].items()}
        if want:
            return (want if (want in d and max(d[want]) <= ARM_REACH_M) else None), d
        ok = [s for s, ds in d.items() if max(ds) <= ARM_REACH_M]
        return (min(ok, key=lambda s: max(d[s])) if ok else None), d

    def clear_other(side, near_xyz=None, cup_h=0.10):
        other = "right" if side == "left" else "left"
        if _CUPEST is not None and _CUPEST.held == other:
            return None
        # fixBuild3ad (agentic run 8 0010/0012 on 77323be): the left gripper stayed open around the cup after a place without
        # retreat; the clear home planned from that start (inside the margin) failed silently and the right arm's grasp goals all
        # collided with the left arm. Before a pick: clear the other arm when it is flagged away OR its measured spheres are within
        # OTHER_ARM_NEAR_M of the remembered cup; first recover its start (command-space escape, back off along the tool axis at the
        # cup), then the checked plan home. The caller refuses the pick when this fails.
        near_ = _arm_near_object(ep, other, near_xyz, cup_h) if near_xyz is not None else None
        if not away[other] and not (near_ or {}).get("near"):
            return None
        rec_ = _pick_start_free(ep, other, near_xyz, cup_h, reset_backout=False) if near_xyz is not None else None
        r_ = _clear_arm(ep, other, ep.sc["objects"][0]); away[other] = not r_["ok"]
        r_ = dict(r_, near=near_, start_recovery=rec_)
        if near_xyz is not None:
            r_["near_after"] = _arm_near_object(ep, other, near_xyz, cup_h)
            if r_["ok"] and (r_["near_after"] or {}).get("near"):
                r_.update(ok=False, failure="cleared home but its measured spheres are still %.3f m from the cup (limit %.2f m)" % (r_["near_after"]["min_gap_m"], r_["near_after"]["limit_m"]))
        stages.append(dict(r_, stage="arm_clear_%s" % other)); return r_

    def arm_home(side, why):
        """returnHomeFix: return `side` to its station-start joint pose. cuRobo plan_cspace, collision-checked against the PERCEIVED
        world (fixed station geometry, perceived fixtures, the cup and table obstacles from memory / the last bird-eye inspect, the other
        arm's spheres), followed at the normal speed limits (phase return_home: slow-swing caps). If the start state has no plan, lift
        straight up 6 / 10 cm first and retry. No plan home: reported (ok False), the arm is flagged away; nothing else moves it."""
        qh = HOME_START[side]; rec = {"arm": side, "trigger": why, "home_source": HOME_SRC, "home_q_deg": np.degrees(qh).round(2).tolist()}
        if (_CUPEST is not None and _CUPEST.held == side) or (getattr(ep, "holding", None) or {}).get(side):
            return dict(rec, ok=None, skipped="arm holds the cup")
        e0 = float(np.degrees(np.abs(np.asarray(ep.q(side), float)[:7] - qh)).max()); rec["start_err_deg"] = round(e0, 2)
        if e0 <= RETURN_HOME_TOL_DEG:
            away[side] = False
            return dict(rec, ok=True, already_home=True, final_joint_err_deg=round(e0, 2))
        if _CUPEST is None or _CUPEST.held is None:
            scene_from_memory()                     # freshest perceived world (the cup where it was just placed)
        other = "right" if side == "left" else "left"; osph = pl.spheres(side=other, q=ep.q(other).tolist())
        obs = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + [W.object_box(o_) for o_ in ep.sc["objects"]]
        t0_ = ep.k; tried = []; lifted = None
        r_ = pl.plan_cspace(side=side, q_start=ep.q(side).tolist(), q_goal=qh.tolist(), obstacles=obs, other_spheres=osph)
        tried.append({"from": "current", "ok": bool(r_.get("success")), "status": None if r_.get("success") else str(r_.get("status"))[:120]})
        if not r_.get("success"):
            cur = pl.fk(side=side, q=ep.q(side).tolist())
            for dz in (0.06, 0.10):
                rl = pl.plan_pose(side=side, q_start=ep.q(side).tolist(), goal={"pos": [cur["pos"][0], cur["pos"][1], cur["pos"][2] + dz], "quat": list(cur["quat"])},
                                  obstacles=obs, other_spheres=osph)
                if not rl.get("success"):
                    tried.append({"from": "lift %.2f m" % dz, "ok": False, "status": str(rl.get("status"))[:120]}); continue
                ep.phase = "return_home"; ep.follow(side, rl["traj"], C.GRIPPER_OPEN); lifted = dz
                r_ = pl.plan_cspace(side=side, q_start=ep.q(side).tolist(), q_goal=qh.tolist(), obstacles=obs, other_spheres=osph)
                tried.append({"from": "after lift %.2f m" % dz, "ok": bool(r_.get("success")), "status": None if r_.get("success") else str(r_.get("status"))[:120]})
                break
        rec.update(tried=tried, lifted_first_m=lifted)
        if not r_.get("success"):
            away[side] = True
            e1 = float(np.degrees(np.abs(np.asarray(ep.q(side), float)[:7] - qh)).max())
            return dict(rec, ok=False, failure="no collision-free path to the start pose (arm not home)", final_joint_err_deg=round(e1, 2))
        rec["joint_travel_deg"] = round(joint_travel_deg(ep.q(side), r_["traj"]["q"]), 1)
        ep.phase = "return_home"; ep.follow(side, r_["traj"], C.GRIPPER_OPEN); ep.step(int(0.3 * PHYS_HZ))
        ej = np.degrees(np.abs(np.asarray(ep.q(side), float)[:7] - qh)); e1 = float(ej.max())
        ok_ = e1 <= RETURN_HOME_OK_DEG; away[side] = not ok_
        return dict(rec, ok=ok_, failure=None if ok_ else "arm stopped %.1f deg from the start pose (limit %.1f)" % (e1, RETURN_HOME_OK_DEG),
                    final_joint_err_deg=round(e1, 2), final_joint_err_per_joint_deg=ej.round(2).tolist(), sim_s=round((ep.k - t0_) / PHYS_HZ, 2))

    def fact_obs(eid, rm, sensor):
        return {"s": eid, "p": "observed_at", "o": sensor, "source": "perception", "position": [round(v, 4) for v in rm["xyz"]],
                "yaw_deg": None if rm.get("yaw_deg") is None else round(rm["yaw_deg"], 2)}

    def see_cup(frames, near=None, near_tol=0.08, support_z=None):
        """Cosmos + SAM 3 + depth; size from depth on first sight on a known support (rim minus support height)."""
        mdl = SIZE["model"] if (SIZE["source"] != "catalogue" or SIZE_CAT) else {"top_d": None, "h": None}
        cup, cd = perceive_cup(ep, frames, mdl, near=near, near_tol=near_tol)
        if cup is None and cd.get("ambiguous"):        # orig15 F-ID: one re-look (fresh frames from every camera) before refusing
            ep.step(SUB); fr2_ = rig_frames(list(rigs), ep=ep)
            cup, cd2 = perceive_cup(ep, fr2_, mdl, near=near, near_tol=near_tol)
            cd = dict(cd2, first_look=cd.get("identity"), relook=True)
        if cup is None:
            return None, cd
        r_med = float(np.median(cup["radius"]))
        if SIZE["source"] in ("catalogue", "catalogue (measurement failed)") and not SIZE_CAT and (support_z is not None or SIZE["source"] == "catalogue"):
            h = None if support_z is None else cup["rim_z"] - support_z      # retried on every later sight on a known support
            if h is not None and 0.05 <= h <= 0.20 and 0.02 <= r_med <= 0.05:
                SIZE["model"] = dict(cat_model, top_d=2 * r_med, h=h); SIZE["source"] = "depth"
                SIZE["measured"] = {"top_d_mm": round(2e3 * r_med, 1), "h_mm": round(1e3 * h, 1), "catalogue_top_d_mm": round(1e3 * float(cat_model["top_d"]), 1),
                                    "catalogue_h_mm": round(1e3 * float(cat_model["h"]), 1), "views": cup.get("views")}
            else:
                SIZE["model"] = dict(cat_model); SIZE["source"] = "catalogue (measurement failed)"
                _fallback("XS1", "cup size", "cup size prior (declared catalogue model, not simulator state) until a depth measurement succeeds: not usable (h=%s, r=%.4f)" % (None if h is None else round(h, 4), r_med))
        elif SIZE_CAT:
            _fallback("F11", "cup size", "baseline flag CROSSBOT_CUP_SIZE_CATALOGUE=1: catalogue cup size")
        if SIZE["source"] == "catalogue (measurement failed)":
            _fallback("XS1", "cup size", "cup size prior (declared catalogue model, not simulator state): earlier depth measurement failed, retried at each sight")
        cup["z_base"] = cup["rim_z"] - float(SIZE["model"]["h"])
        return cup, cd

    def measure_fill(frames, xy, rim_z, z_base, min_down=0.5):
        r = float(SIZE["model"]["top_d"]) / 2
        ins = _cup_inside_z(frames, xy, r, z_base - 0.005, rim_z + 0.005, min_down=min_down)
        out = {"inside": ins, "rim_z": round(float(rim_z), 4), "z_base": round(float(z_base), 4)}
        if ins is None:
            out["fill"] = None; out["why"] = "no downward view into the cup"; return out
        if CUPINFO["bottom_z"] is None and ins["median_z"] - z_base < 0.02:
            CUPINFO["bottom_z"] = ins["median_z"] - z_base; CUPINFO["bottom_source"] = "depth inside the empty cup"
        if CUPINFO["bottom_z"] is None:
            out["fill"] = None; out["why"] = "inner bottom not yet measured (cup never seen empty)"; return out
        bz = z_base + CUPINFO["bottom_z"]; f = (ins["median_z"] - bz) / max(1e-3, rim_z - bz)
        out["fill"] = round(float(np.clip(f, 0.0, 1.0)), 3); out["surface_z"] = round(ins["median_z"], 4); out["inner_bottom_z"] = round(bz, 4)
        out["definition"] = "liquid height above the inner bottom / inner depth to the rim (depth camera)"; CUPINFO["fill"] = out["fill"]
        return out

    def fill_facts(eid, f):
        if BREWS.withhold_fill(RUN_PROFILE, eid):     # assumed-fill profile: a camera reading of a brewed cup is not published (kept in measured)
            return []
        out = [{"s": eid, "p": "fill_fraction", "o": f, "source": "depth camera into the cup"}]
        if f is not None and f >= 0.5:
            out.append({"s": eid, "p": "contents", "o": "coffee", "fill_fraction": f, "source": "depth camera into the cup"})
        return out

    def calibration():
        d_ = {"frame": "station (table) frame: x/y on the table plane, z up, metres; all fact positions use it",
              "arm_bases": {s: [round(float(v), 4) for v in (list(b) + [top])[:3]] for s, b in geo["arm_bases"].items()},
              "reach_m": {s: ARM_REACH_M for s in geo["arm_bases"]}, "table_top_z": top, "source": "declared interface fact (station calibration)"}
        if CALIB_INFO.get("done"):     # F8-8: measured camera-arm calibration replaces the declared source for the arms
            d_["source"] = "measured at station start (bird-eye tags vs wrist cameras); arm bases and table height declared"
            d_["measured"] = {"arms": {s_: _cal_summary(s_) for s_ in CALIB}, "bird_eye_tags": CALIB_INFO.get("bird_eye"), "why": CALIB_INFO.get("why"),
                              "residual_limit_m": float(_fx("calib_max_residual_m", 0.006))}
            d_["evaluation_only"] = CALIB_INFO.get("evaluation_only")
        return d_

    def cup_support(frames, xyz):
        """Measured support of the cup: the surface height around its base (depth) and the footprints of the remembered
        supports. Exactly one support or None (ambiguous -> no fact). Returns (support_id or None, evidence)."""
        r = float(SIZE["model"]["top_d"]) / 2
        if in_slot_now(xyz, scene_from_memory()):
            return "espresso_machine", {"rule": "cup axis within %.0f mm of the machine slot spot (machine pose from its tags)" % (SLOT_MATCH_M * 1e3)}
        srf = _surface_around(frames, xyz[:2], r + 0.010, r + 0.040, top - 0.03, top + 0.04)
        ev = {"surface": srf, "cup_base_z": round(float(xyz[2]), 4)}
        if srf is None:
            ev["why"] = "no downward view of the surface around the cup"; return None, ev
        pl_ok, pl_ev = _plane_test(srf); ev["plane_test"] = pl_ev
        if not pl_ok:
            ev["why"] = pl_ev["why"]; return None, ev
        cands = []
        tr = MEM.recall("serving_tray")
        if tr is not None:
            c, s_ = math.cos(math.radians(tr.get("yaw_deg") or 0.0)), math.sin(math.radians(tr.get("yaw_deg") or 0.0))
            dx, dy = xyz[0] - tr["xyz"][0], xyz[1] - tr["xyz"][1]
            tsz = (sc_t.get("fixtures") or {}).get("tray") or {}; Lt_, Wt_ = (tsz.get("size") or [0.40, 0.28])[:2]; wl_ = float(tsz.get("wall", 0.012))
            if abs(c * dx + s_ * dy) < Lt_ / 2 - wl_ and abs(-s_ * dx + c * dy) < Wt_ / 2 - wl_:
                cands.append(("serving_tray", top + float(tsz.get("floor", randomize.TRAY_BASE_M))))
        ho = MEM.recall("handover_coaster")
        L, Wd = geo["table_size"]
        if abs(xyz[0]) <= L / 2 and abs(xyz[1]) <= Wd / 2:
            hit_ho = ho is not None and float(np.hypot(xyz[0] - ho["xyz"][0], xyz[1] - ho["xyz"][1])) < 0.055
            cands.append(("handover_coaster" if hit_ho else "station_table", top))
        ok_ = [(sid, h) for sid, h in cands if abs(srf["median_z"] - h) <= CUP_SUPPORT_TOL_M]
        ev["candidates"] = [{"id": sid, "surface_z": round(h, 4), "residual_mm": round((srf["median_z"] - h) * 1e3, 1)} for sid, h in cands]
        if ok_ and ok_[0][0] == "serving_tray":
            ok_ = ok_[:1]                    # the tray footprint lies on the table: inside it the tray floor is the support
        if len(ok_) != 1:
            ev["why"] = "no support matches the measured surface" if not ok_ else "more than one support matches"; return None, ev
        # fixBuild3n: the cup must stand ON the matched surface: its measured base (rim minus cup height) within CUP_BASE_TOL_M.
        # On the sight that first measures the cup height from depth the base equals the assumed support by construction.
        ev["cup_base_minus_support_mm"] = round((float(xyz[2]) - ok_[0][1]) * 1e3, 1); ev["cup_height_source"] = SIZE["source"]
        if abs(float(xyz[2]) - ok_[0][1]) > CUP_BASE_TOL_M:
            ev["why"] = "cup base %.1f mm from the %s surface (limit %.0f mm): not standing on it" % (
                ev["cup_base_minus_support_mm"], ok_[0][0].replace("_", " "), CUP_BASE_TOL_M * 1e3); return None, ev
        return ok_[0][0], ev

    def support_fact(eid, sid, ev, position):
        src_ = (ev.get("rule") or "depth around the cup base: surface %.1f mm above the table plane, inside the %s footprint"
                % ((ev["surface"]["median_z"] - top) * 1e3, sid.replace("_", " ")))
        return {"s": eid, "p": "on", "o": sid, "position": position, "source": src_}

    def verify_place_camera(release, z_base_t):
        """fixBuild3e: after release and retreat, a wrist camera looks into the slot at the release spot (look_into_cup, any arm not
        holding anything, within reach). Pass = cup seen within pos_tol of the release xy, seen height (rim - base) within
        PLACE_UPRIGHT_TOL_M of the model height and base within PLACE_BASE_TOL_M of the support. Camera only; no simulator reads."""
        h_ = float(SIZE["model"]["h"]); rim_ = float(z_base_t) + h_
        mm_ = MEM.recall("espresso_machine"); cp_ = geo["machine"]["features"]["cup_place"]
        front = np.subtract(cp_[:2], mm_["xyz"][:2]) if mm_ is not None else np.subtract(cp_[:2], geo["machine"]["pos"][:2])
        out = {"tried": [], "tol_mm": {"xy": s_cfg["pos_tol_m"] * 1e3, "height": PLACE_UPRIGHT_TOL_M * 1e3, "base": PLACE_BASE_TOL_M * 1e3}}
        for s_ in ("left", "right"):
            if _CUPEST is not None and _CUPEST.held == s_:
                continue
            if float(np.linalg.norm(np.asarray(geo["arm_bases"][s_], float) - np.asarray(release[:2], float))) > ARM_REACH_M:
                continue
            fr_, ld = look_into_cup(ep, s_, list(release[:2]), rim_, front, [ep.sc["objects"][0]])
            if fr_ is None:
                out["tried"].append({"arm": s_, "look": str(ld)[:160]}); continue
            cv, _cd = see_cup({"%s_wrist" % s_: fr_}, near=list(release[:2]), near_tol=0.06)
            home = return_home(ep, s_, [ep.sc["objects"][0]]); away[s_] = not home
            if cv is None:
                out["tried"].append({"arm": s_, "seen": False}); continue
            ht = None if cv.get("rim_z") is None else float(cv["rim_z"]) - float(cv["z_base"])
            dxy = _xy_mm([cv["xy"][0], cv["xy"][1], cv["z_base"]], release)
            up = ht is not None and abs(ht - h_) <= PLACE_UPRIGHT_TOL_M and abs(float(cv["z_base"]) - float(z_base_t)) <= PLACE_BASE_TOL_M
            okv = bool(up and dxy is not None and dxy <= s_cfg["pos_tol_m"] * 1e3)
            out.update(arm=s_, seen=True, cup=cv, seen_height_mm=None if ht is None else round(ht * 1e3, 1), model_height_mm=round(h_ * 1e3, 1),
                       base_minus_target_mm=round((float(cv["z_base"]) - float(z_base_t)) * 1e3, 1), xy_err_mm=dxy, upright=bool(up), ok=okv,
                       why=None if okv else ("cup seen but not upright on the support" if not up else "cup seen %.0f mm from the release spot" % dxy))
            return out
        out.update(seen=False, ok=False, why="no wrist view found the cup at the release spot")
        return out

    def fill_in_slot(side_pref=None):
        """Fill of the cup standing in the machine: a wrist camera looks into it at an angle (the bird-eye view is blocked
        by the brew head). Returns (fill dict, facts). fill dict always says whether the interior was seen."""
        mc = MEM.recall("customer_cup")
        if mc is None:
            return {"fill": None, "interior_visible": False, "why": "cup not in memory"}, []
        h_ = float(SIZE["model"]["h"]); zb = float(mc["xyz"][2]); rim_ = zb + h_
        mm_ = MEM.recall("espresso_machine"); cp_ = geo["machine"]["features"]["cup_place"]
        front = np.subtract(cp_[:2], mm_["xyz"][:2]) if mm_ is not None else np.subtract(cp_[:2], geo["machine"]["pos"][:2])
        cands = [side_pref] if side_pref else []
        sd, dd = arm_for([mc["xyz"]], None)
        cands += [s_ for s_ in ("left", "right") if s_ not in cands]
        last = None
        for s_ in cands:
            if _CUPEST is not None and _CUPEST.held == s_:
                continue
            if max(dd.get(s_, [9.0])) > ARM_REACH_M:
                continue
            fr_, ld = look_into_cup(ep, s_, mc["xyz"][:2], rim_, front, [ep.sc["objects"][0]])
            if fr_ is None:
                last = {"arm": s_, "look": ld}; continue
            fm = measure_fill({f"{s_}_wrist": fr_}, mc["xyz"][:2], rim_, zb, min_down=0.3)
            home = return_home(ep, s_, [ep.sc["objects"][0]]); away[s_] = not home
            fm.update(arm=s_, view=ld.get("view"), camera_from=ld.get("camera_from"), interior_visible=fm.get("inside") is not None)
            if fm.get("fill") is None and fm.get("inside") is None:
                fm["why"] = "cup interior not visible from the %s wrist view (brew head or rim occludes the liquid)" % s_
                last = fm; continue
            src_ = "%s wrist depth camera looking into the cup in the machine" % s_
            fx_ = [dict(f_, source=src_) for f_ in fill_facts("customer_cup", fm["fill"])] if fm.get("fill") is not None else []
            return fm, fx_
        out = {"fill": None, "interior_visible": False, "why": (last or {}).get("why") or "no plannable wrist view into the cup in the machine", "attempt": last}
        return out, []

    def p_look(prm):
        tgt = canon(prm.get("target") or prm.get("entity") or "station"); mem = scene_from_memory(); facts = []; meas = {}; ambiguous_why = None
        if tgt in ("xarm_station", "station", "station_table", "xarm7_bimanual"):
            tgt = "station"
        if tgt == "espresso_machine":
            mm = mem["espresso_machine"]
            if mm:
                prior = (mm["xyz"][0], mm["xyz"][1], mm["yaw_deg"]); meas["prior"] = "memory"
            else:
                m0 = geo_t["machine"]; pert = [float(v) for v in os.environ.get("CROSSBOT_LOOK_PRIOR_PERTURB", "0.03,-0.02,4").split(",")]
                prior = (m0["pos"][0] + pert[0], m0["pos"][1] + pert[1], float(m0["facing"]) + pert[2]); meas["prior"] = "station map, perturbed %s" % pert
            side, dist = arm_for([prior], prm.get("arm"))
            if side is None:
                return False, "no arm reaches the machine look pose", {"measured": {"arm_dist_m": dist}}
            if _CUPEST is not None and _CUPEST.held == side:
                return False, "the %s arm is holding the cup; look with the other arm" % side, {}
            clear_other(side)
            objs = [ep.sc["objects"][0]] if mem["customer_cup"] else []
            m_, ld = look_machine(ep, side, prior, objects=objs)
            home = return_home(ep, side, objs); away[side] = not home
            meas.update(arm=side, look={k: v for k, v in ld.items() if k not in ("frames",)}, returned_home=home)
            if m_ is None:
                return False, "machine tags not solved: %s" % ld.get("failure"), {"measured": meas}
            rm = remember("espresso_machine", "espresso machine", [m_[0], m_[1], top], m_[2], sensor=side + "_wrist", ev=["aruco machine-top tags"])
            facts.append(fact_obs("espresso_machine", rm, side + "_wrist"))
            ev_ = {"machine_xy_err_mm": _xy_mm(rm["xyz"], geo_t["machine"]["pos"]),
                   "machine_yaw_err_deg": round((rm["yaw_deg"] - geo_t["machine"]["facing"] + 180) % 360 - 180, 3)}
            facts.append({"s": "espresso_machine", "p": "inspected_by", "o": "xarm7_bimanual", "position": facts[0]["position"]})
            return True, None, {"facts": facts, "measured": dict(meas, station_calibration=calibration()), "evaluation_only": ev_}
        if tgt == "customer_cup":
            mc = MEM.recall("customer_cup")
            if _CUPEST is not None and _CUPEST.held:
                # e2ediag_8 F8-2: fill 0.831 on an EMPTY held cup. The old reading used the in-hand estimate (which assumes an
                # upright cup) as the rim; on a tipped cup the depth inside that circle is side wall. Fill is measured only on a cup
                # SEEN in the hand (rim from depth) and upright (rim height above the tool axis as expected from the grasp).
                fr = rig_frames(list(rigs), ep=ep); pz = _cup_pose(ep)["pos"]; h_ = float(SIZE["model"]["h"])
                cup_h, _cdh = see_cup({k_: fr[k_] for k_ in ("bird_eye", "%s_wrist" % _CUPEST.held) if k_ in fr}, near=pz[:2], near_tol=0.06)
                gh_mm, _gh_src = _grasp_above_base_mm((_SPLIT.get("state") or {}).get("grasp_diag"))
                tp_h, _q = _tcp(ep, _CUPEST.held)
                upright = None
                if cup_h is not None and gh_mm is not None:
                    upright = abs((float(cup_h["rim_z"]) - float(tp_h[2])) - (h_ - gh_mm / 1e3)) <= UPRIGHT_RIM_TOL_M
                if cup_h is None or not upright:
                    fm = {"fill": None, "interior_visible": False, "held_by": _CUPEST.held, "upright_in_hand": upright,
                          "why": "cup not seen in the hand: fill not measured" if cup_h is None else (
                              "cup not upright in the hand (or grasp height unknown): fill not measured" if upright is False else "grasp height unknown: uprightness not checked, fill not measured")}
                else:
                    fm = measure_fill({"bird_eye": fr["bird_eye"]}, cup_h["xy"][:2], float(cup_h["rim_z"]), float(cup_h["z_base"]))
                    fm.update(interior_visible=fm.get("inside") is not None, held_by=_CUPEST.held, upright_in_hand=True, pose_from="cup seen in the hand (rim from depth)")
                    if fm.get("inside") is None:
                        fm["why"] = "cup interior not visible from the bird-eye camera while held"
                fx_ = [{"s": "customer_cup", "p": "held_by", "o": "xarm7_bimanual", "arm": _CUPEST.held, "source": "finger contact (held since pick)"}]
                fx_ += fill_facts("customer_cup", fm["fill"]) if fm.get("fill") is not None else []
                fx_.append({"s": "customer_cup", "p": "inspected_by", "o": "xarm7_bimanual"})
                return True, None, {"facts": fx_, "measured": {"fill": fm, "station_calibration": calibration()}, "evaluation_only": {"sim_fill_fraction": ep.fill_fraction}}
            if mc is not None and in_slot_now(mc["xyz"], mem):
                fm, fx_ = fill_in_slot(prm.get("arm"))
                fx_ = [fact_obs("customer_cup", mc, "memory")] + fx_ + [{"s": "customer_cup", "p": "on", "o": "espresso_machine", "position": mc["xyz"], "source": "cup axis at the machine slot spot (machine pose from its tags)"},
                                                                       {"s": "customer_cup", "p": "inspected_by", "o": "xarm7_bimanual"}]
                return True, None, {"facts": fx_, "measured": {"fill": fm, "station_calibration": calibration()}, "evaluation_only": {"sim_fill_fraction": ep.fill_fraction}}
        fr = rig_frames(list(rigs), ep=ep); ev_ = {}
        fx = perceive_fixtures(ep, {"bird_eye": fr["bird_eye"]})
        if tgt in ("station", "serving_tray") and "tray" not in fx:
            # the tray tag is outside the bird-eye view (station_lowered p5: tray at the east end of the south edge, tag cut by
            # the image border): look with a free arm's wrist camera over the table parts the bird-eye cannot see
            blind = birdeye_blind_spots(fr["bird_eye"]); looks = []
            mc_ = MEM.recall("customer_cup"); objs_ = [] if mc_ is None else [_cup_dict(ep.sc["objects"][0], {"xy": mc_["xyz"][:2], "z_base": mc_["xyz"][2]})]
            objs_ += [x for x in ep.sc["objects"] if x.get("role") == "distractor"]          # same object set as the side place
            for side_ in sorted(("right", "left"), key=lambda s_: -sum(1 for p_ in blind if (p_[0] > 0) == (s_ == "right"))):
                pts_ = [p_ for p_ in blind if (p_[0] > 0) == (side_ == "right")]
                if not pts_ or (_CUPEST is not None and _CUPEST.held == side_):
                    continue
                aim = np.mean(np.array(pts_), axis=0)
                clear_other(side_)
                ep.look_back_traj = None
                fx2, ld = look_table(ep, side_, aim, objs_)
                if ep.look_back_traj is not None:      # retrace the collision-free look path (no new free-space plan)
                    ep.phase = "look_table_back"; ep.follow(side_, ep.look_back_traj, C.GRIPPER_OPEN); home = True; ld["returned"] = "reversed look path"
                else:
                    home = return_home(ep, side_, objs_)
                away[side_] = not home
                looks.append(dict(ld, found=sorted(fx2), returned_home=home, blind_points=len(pts_)))
                for k_, v_ in fx2.items():
                    fx.setdefault(k_, v_)
                if "tray" in fx:
                    break
            meas["tray_look"] = {"reason": "tray tag not seen by the bird-eye camera", "looks": looks}
        for key, eid, lab in (("handover", "handover_coaster", "handover coaster"), ("tray", "serving_tray", "serving tray")):
            if key in fx and tgt in ("station", eid):
                rm = remember(eid, lab, fx[key]["xyz"], fx[key].get("yaw_deg"), sensor=str(fx[key].get("sensor")), ev=["aruco %s tag" % key])
                facts.append(fact_obs(eid, rm, str(fx[key].get("sensor"))))
                if key == "tray":          # measured support of the tray (bird-eye depth), for preconditions such as on(tray, xarm_station)
                    mc = MEM.recall("customer_cup")
                    sup = _tray_support({"bird_eye": fr["bird_eye"]}, rm["xyz"], rm.get("yaw_deg"), top, geo["table_size"], cup_xy=None if mc is None else mc["xyz"][:2])
                    meas["tray_support"] = sup
                    if sup and sup["on_table"]:
                        facts.append({"s": "serving_tray", "p": "on", "o": "station_table", "position": rm["xyz"],
                                      "source": "bird-eye depth: tray floor %.1f mm above the table plane (declared floor %.1f mm), centre inside the table footprint" % (sup["floor_above_table_mm"], sup["expected_mm"])})
        if tgt in ("station", "customer_cup") and not (_CUPEST is not None and _CUPEST.held):
            near = mem["customer_cup"]["xyz"][:2] if mem["customer_cup"] else None
            # cup size from depth needs the support height under the cup: the table when nothing is remembered, or when the
            # remembered cup stands on the table (not in the machine slot); a cup remembered elsewhere gives no size here
            on_table = (not mem["customer_cup"]) or (abs(float(mem["customer_cup"]["xyz"][2]) - top) < 0.01 and not in_slot_now(mem["customer_cup"]["xyz"], mem))
            cup, cd = see_cup(fr, near=near, near_tol=0.08 if near else 0.5, support_z=top if on_table else None)
            meas["segmenter"] = {"customer_cup": sam3_provenance()}     # the cup observed_at below comes from these SAM 3 masks
            meas["cup_identity"] = cd.get("identity") if cup is None else cup.get("identity")
            if cup is None and cd.get("ambiguous"):
                ambiguous_why = "customer cup ambiguous after a re-look: %d cup candidates, Cosmos votes %s (declared appearance: %s)" % (
                    len((cd.get("identity") or {}).get("clusters") or []), [c_["cosmos_votes"] for c_ in (cd.get("identity") or {}).get("clusters") or []], _cup_query())
            if cup is not None:
                pmi_ = placement_read("customer_cup")
                if pmi_ and not pmi_.get("read_error") and (pmi_.get("cup_after_release") or {}).get("xyz"):
                    d_ = float(np.hypot(cup["xy"][0] - pmi_["cup_after_release"]["xyz"][0], cup["xy"][1] - pmi_["cup_after_release"]["xyz"][1]))
                    if d_ > REPICK_TOL_M:
                        meas["placement_memory_invalidated"] = {"fact_id": placement_forget("customer_cup", "seen %.1f mm from the stored pose at inspect" % (d_ * 1e3)), "d_mm": round(d_ * 1e3, 1)}
                sens = "+".join(cup.get("views", [])) or "cameras"
                rm = remember("customer_cup", "paper coffee cup", [cup["xy"][0], cup["xy"][1], cup["z_base"]], sensor=sens, etype="cup", ev=["cosmos+sam3+depth"])
                facts.append(fact_obs("customer_cup", rm, sens))
                facts.append({"s": "customer_cup", "p": "top_diameter_mm", "o": round(1e3 * float(SIZE["model"]["top_d"]), 1), "source": SIZE["source"]})      # scalar objects only
                facts.append({"s": "customer_cup", "p": "height_mm", "o": round(1e3 * float(SIZE["model"]["h"]), 1), "source": SIZE["source"]})
                sid, sev = cup_support(fr, rm["xyz"]); meas["cup_support"] = dict(sev, support=sid)
                if sid is not None:            # exactly one measured support, else no relation (fail closed)
                    facts.append(support_fact("customer_cup", sid, sev, rm["xyz"]))
                fm = measure_fill(fr, rm["xyz"][:2], cup["rim_z"], rm["xyz"][2]); meas["fill"] = fm
                fm["interior_visible"] = fm.get("inside") is not None
                if fm.get("fill") is not None:
                    facts += fill_facts("customer_cup", fm["fill"])
                ev_["cup_xy_err_mm"] = _xy_mm(rm["xyz"], _orig_bp(ep.obj_path)["pos"]); ev_["sim_fill_fraction"] = ep.fill_fraction
        if tgt == "station":           # obstacles on the table from the same bird-eye frame, after the cup/tray/machine updates
            scene_from_memory()
            ko = [b for b in W.static_obstacles(geo) if b["name"] != "table"] + W.fixture_obstacles(ep.sc)
            if MEM.recall("customer_cup") is not None:
                ko.append(W.object_box(ep.sc["objects"][0], pad=0.03))
            hc_ = MEM.recall("handover_coaster")
            if hc_ is not None:          # flat coaster (a place support): never an obstacle
                ko.append({"name": "coaster", "dims": [0.14, 0.14, 0.05], "pos": [hc_["xyz"][0], hc_["xyz"][1], top + 0.025]})
            sph = []
            for s_ in ("left", "right"):
                try:
                    sph += list(pl.spheres(side=s_, q=ep.q(s_).tolist()))
                except Exception as ex_:
                    meas.setdefault("obstacle_mask_errors", []).append("%s spheres: %s" % (s_, str(ex_)[:80]))
            objs_, oi_ = depth_obstacles(fr["bird_eye"], ko, sph, top, geo["table_size"], tool_points=[_tcp(ep, s_)[0] for s_ in ("left", "right")] +
                                         [np.asarray(v_["T_world_cam"], float)[:3, 3] for k_, v_ in fr.items() if k_.endswith("_wrist") and isinstance(v_, dict) and v_.get("T_world_cam") is not None])
            PERC_OBS["objects"] = objs_; PERC_OBS["info"] = oi_
            meas["obstacles"] = dict(oi_, columns_xyh=[[round(o_["pos"][0], 3), round(o_["pos"][1], 3), round(o_["dims"]["z"], 3)] for o_ in objs_][:160])
            ld_ = os.environ.get("CROSSBOT_LIVE_DIR")
            if ld_:                       # the frame the obstacles came from, for offline checks (one per station inspect)
                try:
                    os.makedirs(os.path.join(ld_, "obstacles"), exist_ok=True); be_ = fr["bird_eye"]
                    np.savez_compressed(os.path.join(ld_, "obstacles", "inspect_k%d.npz" % int(ep.k)), rgb=np.asarray(be_["rgb"])[..., :3],
                                        depth_mm=np.asarray(be_["depth_mm"]), K=np.asarray(be_["K"]), T_world_cam=np.asarray(be_["T_world_cam"]),
                                        columns_xyh=np.asarray(meas["obstacles"]["columns_xyh"], float).reshape(-1, 3), keep_out=json.dumps(ko, default=float))
                except Exception as ex_:
                    meas["obstacles"]["frame_save_error"] = str(ex_)[:120]
            scene_from_memory()
            if _fx("calibrate_at_start") and not CALIB_INFO.get("done"):
                try:
                    obs_c = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + list(PERC_OBS.get("objects") or [])
                    ld_c = os.environ.get("CROSSBOT_LIVE_DIR")
                    calibrate_station(ep, obs_c, save_dir=os.path.join(ld_c, "calibration") if ld_c else None,
                                      objects=[ep.sc["objects"][0]] if MEM.recall("customer_cup") is not None else [])
                except Exception as ex_:
                    CALIB_INFO.update(done=True, why="calibration failed: %s: %s" % (type(ex_).__name__, str(ex_)[:160]))
        if tgt == "station" and not MEM.recall("espresso_machine") and _fx("inspect_gathers_all", True):
            # opening inspect gathers everything the task needs (Dhruv 2026-11-29): the machine pose (spout and button follow from
            # the measured machine model) is looked at here too, so later steps do not refuse for missing info
            ok_m, why_m, ex_m = p_look({"target": "espresso_machine"})
            facts += [f_ for f_ in (ex_m or {}).get("facts") or [] if f_.get("p") != "inspected_by"]
            meas["machine_look"] = {"ok": bool(ok_m), "why": why_m, "measured": (ex_m or {}).get("measured")}
        meas["station_calibration"] = calibration()
        if ambiguous_why:
            return False, ambiguous_why, {"facts": facts, "measured": meas, "evaluation_only": ev_}
        if not facts:
            return False, "nothing perceived for target %s" % tgt, {"measured": meas}
        facts.append({"s": "xarm_station" if tgt == "station" else tgt, "p": "inspected_by", "o": "xarm7_bimanual"})
        return True, None, {"facts": facts, "measured": meas, "evaluation_only": ev_}

    def target_of(tid, mem):
        if tid == "espresso_machine":
            if not mem["espresso_machine"]:
                return None, "espresso_machine not in memory (look at it first)"
            cp = geo["machine"]["features"]["cup_place"]
            return {"kind": "machine_slot", "xy": [float(cp[0]), float(cp[1])], "z_base": float(cp[2])}, None
        if tid == "station_table":
            return table_spot(mem)
        rt = MEM.recall(tid)
        if rt is None:
            return None, "%s not in memory (look first)" % tid
        return {"kind": "surface", "xy": [float(rt["xyz"][0]), float(rt["xyz"][1])], "z_base": top + (randomize.TRAY_BASE_M if tid == "serving_tray" else 0.0)}, None

    def table_spot(mem):
        """Place target station_table: a free spot on the table (serve_policy.free_table_spot) clear of the perceived bird-eye
        obstacles, the machine parts, the tray floor and rims and the handover coaster, reachable by the holding arm (or, before
        the pick, by an arm that also reaches the cup). Preferred: the spot chosen before, else the cup's own earlier table spot."""
        held_arm = (_SPLIT.get("state") or {}).get("arm") if (_CUPEST is not None and _CUPEST.held is not None) else None
        bases = {s: b for s, b in geo["arm_bases"].items() if held_arm is None or s == held_arm}
        cup_m = MEM.recall("customer_cup")
        must = [] if held_arm is not None or cup_m is None else [cup_m["xyz"][:2]]
        boxes = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + [W.object_box(o_) for o_ in (ep.sc.get("objects") or [])[1:]]
        ho = MEM.recall("handover_coaster")
        discs = [(ho["xyz"][0], ho["xyz"][1], 0.07)] if ho is not None else []
        dims = SIZE["model"]; cr = float(max(dims.get("top_d", 0.0), dims.get("d", 0.0), dims.get("bottom_d", 0.0))) / 2
        kw_ = dict(table_size=geo["table_size"], top=top, reach_m=ARM_REACH_M, boxes=boxes, cup_r=cr, cup_h=float(dims.get("h", 0.1)), must_reach=must,
                   avoid_discs=discs, prefer_xy=TABLE["spot"] or TABLE["home"])
        # fixBuild3y (agentic run 6 0009): the spot was chosen for the holding arm only (0.90 m from the other arm), so the cup
        # could not be passed on. Prefer a free spot inside EVERY arm's reach (arm bases and reach, not the scene); else as before.
        # nearest to the middle of the arms' common work area (prefer_xy None), so either arm reaches it with margin
        rej_ = []
        for try_ in range(max(1, int(_fx("table_spot_plane_tries", 4)))):
            kw_["avoid_discs"] = discs + [(r_["xy"][0], r_["xy"][1], cr + 0.02) for r_ in rej_]
            spot, diag = SP.free_table_spot(arm_bases=dict(geo["arm_bases"]), reach_all=True, **dict(kw_, prefer_xy=None))
            if spot is None:
                why_shared = diag.get("why")
                spot, diag = SP.free_table_spot(arm_bases=bases, **kw_)
                diag["shared_region"] = "no free spot every arm reaches: %s" % why_shared
            if spot is None:
                break
            pc_ = spot_plane(spot); diag["plane_check"] = pc_
            if pc_.get("ok") is not False:
                break
            rej_.append({"xy": [round(float(spot[0]), 4), round(float(spot[1]), 4)], "plane_check": pc_}); spot = None
        if rej_:
            diag = dict(diag or {}, rejected_not_flat=rej_)
            if spot is None and not diag.get("why"):
                diag["why"] = "no flat free spot: %d candidate spots were not one plane at the table height" % len(rej_)
        if spot is not None:
            diag["arms_reaching"] = sorted(s_ for s_, b_ in geo["arm_bases"].items()
                                           if math.hypot(spot[0] - float(b_[0]), spot[1] - float(b_[1])) <= ARM_REACH_M - 0.05)
        if spot is None:
            return None, "station_table: %s" % diag.get("why")
        TABLE["spot"] = spot
        return {"kind": "surface", "xy": spot, "z_base": top, "spot": diag}, None

    def spot_plane(xy):
        """fixBuild3ak (agentic run 14 0006): the table under a chosen spot must be one plane at the table height before a cup is set
        down there. The spot (-0.035, 0.005) had sector medians 4.8 mm apart; the cup came to rest leaning 5.8 deg, the re-pick held it
        tilted and the carry aborted. Bird-eye depth over the cup footprint plus 25 mm (obstacles are kept 30 mm clear); all sectors within the one-plane limit (no
        sector set aside: under a free spot there should be nothing) and the median within the support tolerance of the table top.
        No downward view -> ok None (unverified, spot kept)."""
        if not _fx("table_spot_plane_check", 1):
            return {"ok": None, "why": "check off (table_spot_plane_check=0)"}
        try:
            fr_ = rig_frames(["bird_eye"], ep=ep)
        except Exception as e_:
            return {"ok": None, "why": "no bird-eye frame: %s" % str(e_)[:120]}
        r_ = float(SIZE["model"]["top_d"]) / 2
        srf_ = _surface_around(fr_, xy, 0.0, r_ + 0.025, top - 0.03, top + 0.04)
        if srf_ is None:
            return {"ok": None, "why": "no downward view of the spot"}
        _, ev_ = _plane_test(srf_)
        sp_ = ev_.get("spread_all_mm"); off_ = round((float(srf_["median_z"]) - top) * 1e3, 1)
        ok_ = sp_ is not None and sp_ <= SURFACE_PLANE_SPREAD_MM and abs(off_) <= CUP_SUPPORT_TOL_M * 1e3
        return {"ok": bool(ok_), "spread_all_mm": sp_, "sectors": ev_.get("sectors"), "median_above_table_mm": off_, "n": srf_["n"],
                "limits_mm": [SURFACE_PLANE_SPREAD_MM, round(CUP_SUPPORT_TOL_M * 1e3, 1)], "views": srf_.get("views")}

    def in_slot_now(xyz, mem):
        return bool(mem["espresso_machine"]) and float(np.linalg.norm(np.subtract(xyz[:2], slot_xy()))) < SLOT_MATCH_M

    def verify_grasp(side, eid, src_z, lift, slot_pick):
        """F8: finger contact (drive stopped short of closed, grip effort), camera re-perception in hand (rise with the lift,
        centred between the pads), in-hand offset re-fixed from the camera."""
        contact, cdet = _grip_contact(ep, side)
        chk = {"drive_rad": cdet["drive_rad"], "closed_target_rad": cdet["closed_target_rad"], "not_fully_closed": cdet["encoder_contact"],
               "effort_api": cdet["effort_api"], "grip_effort": cdet["effort"], "contact": contact, "contact_rule": cdet}
        est = _CUPEST.pose(ep)["pos"] if _CUPEST is not None else None
        fr = rig_frames(["%s_wrist" % side, "bird_eye"], ep=ep)
        cup, cd = see_cup(fr, near=est[:2] if est is not None else None, near_tol=0.07)
        chk["seen_in_hand"] = cup is not None
        if cup is not None:
            seen = [cup["xy"][0], cup["xy"][1], cup["z_base"]]
            # fixBuild3o: the rise comes from the HIGHEST rim seen by a downward view (bird-eye; a wrist only when it looks down).
            # Each candidate's rim is the visible top, a lower bound: in 3m 60036 the held cup out of the slot had bird-eye masks at
            # 1.059 m and partial masks at 1.031 m (truth 1.0575), and the inverse-variance average with a side-looking wrist read
            # 9.8 mm low (rise 4.8 mm for a 14 mm rise, grasp refused). Side views stay out of the rise, as in the 3k place check.
            down_ = [r_ for r_, v_ in zip(cup.get("rims") or [], cup.get("views") or [])
                     if v_ in fr and np.asarray(fr[v_]["T_world_cam"], float)[2, 2] <= -0.5]
            z_rise = (max(down_) - float(SIZE["model"]["h"])) if down_ else seen[2]
            chk["rise_source"] = {"rule": "highest downward-view rim minus cup height" if down_ else "fused rim (no downward view of the cup)",
                                  "downward_rims_m": down_, "fused_rim_m": round(float(cup["rim_z"]), 4), "views": cup.get("views")}
            chk["rise_mm"] = round((z_rise - src_z) * 1e3, 1)
            chk["rose_with_lift"] = (z_rise - src_z) >= 0.6 * lift
            # fixBuild3ag (record only; the decision above is unchanged): the same rise from the annulus rim estimator the place check
            # uses (_rim_down: downward depth, annulus 0.75 r_top..r_top+2 mm around the seen cup axis, 90th percentile). Rise study
            # (riseCheckStudy, 45 Spark picks): the see_cup mask-top rim reads a filled cup ~2 mm lower than an empty one and the slot
            # adds 0..-3 mm; on 15 filled cups at rest the annulus read with sd 0.8 mm vs 2.05. "bounded" caps the annulus at 15 mm
            # above the see_cup rim so surfaces above the cup (brew head, portafilter handle) cannot enter it.
            try:
                r_top_ = float(SIZE["model"]["top_d"]) / 2; h_ = float(SIZE["model"]["h"])
                ra_ = _rim_down(fr, seen[:2], r_top_, float(src_z))
                rb_ = _rim_down(fr, seen[:2], r_top_, float(src_z), z_max=float(cup["rim_z"]) + 0.015)
                chk["rise_annulus_mm"] = None if ra_ is None else round((ra_["rim_z"] - h_ - src_z) * 1e3, 1)
                chk["rise_annulus_bounded_mm"] = None if rb_ is None else round((rb_["rim_z"] - h_ - src_z) * 1e3, 1)
                chk["rise_annulus_source"] = {"rule": "record only: annulus rim (90th pct) minus cup height minus source base; decision uses rise_mm",
                                              "plain": None if ra_ is None else {"rim_z": round(ra_["rim_z"], 4), "p50_z": round(ra_["p50_z"], 4), "n": ra_["n"], "views": ra_["views"]},
                                              "bounded": None if rb_ is None else {"rim_z": round(rb_["rim_z"], 4), "p50_z": round(rb_["p50_z"], 4), "n": rb_["n"], "views": rb_["views"],
                                                                                   "z_max": round(float(cup["rim_z"]) + 0.015, 4)}}
            except Exception as e_:
                chk["rise_annulus_source"] = {"error": str(e_)[:160]}
            tp, tq = _tcp(ep, side); rel = _qwxyz_rot(_qwxyz_inv(list(tq)), np.asarray(seen) - np.asarray(tp))
            chk["cup_in_tool_mm"] = [round(float(v) * 1e3, 1) for v in rel]
            chk["centred_between_pads"] = abs(float(rel[1])) <= 0.008
            # upright in the hand: the seen rim must stand above the tool axis by (cup height - grasp height above the cup base);
            # a cup tipped before or during the grasp shows its top far lower (e2ediag_8 repro: cup held at 56 deg tilt)
            gh_mm, gh_src = _grasp_above_base_mm(getattr(ep, "grasp_diag", None))
            if gh_mm is not None:
                exp_ = float(SIZE["model"]["h"]) - gh_mm / 1e3; got_ = float(cup["rim_z"]) - float(tp[2])
                chk["rim_above_tool_mm"] = {"expected": round(exp_ * 1e3, 1), "seen": round(got_ * 1e3, 1), "grasp_height_source": gh_src}
                chk["upright_in_hand"] = abs(got_ - exp_) <= UPRIGHT_RIM_TOL_M
            if _CUPEST is not None:
                _CUPEST.reanchor(ep, seen, "camera in hand after pick (%s)" % "+".join(cup.get("views", [])))
            remember(eid, "paper coffee cup", seen, sensor="+".join(cup.get("views", [])), etype="cup", ev=["cosmos+sam3+depth (held)"])
            if slot_pick:
                chk["fill"] = measure_fill(fr, seen[:2], cup["rim_z"], seen[2])
        # Verification (Dhruv 2026-11-27 20:18: joint-position / effort grasp verification): the finger drive is read AFTER the lift
        # and must still be stopped short of closed (an empty or slipped grasp closes fully); the grip effort is recorded when the
        # articulation exposes it. A camera view of the cup in the hand is extra evidence (rise with the lift, centred between
        # the pads) and re-anchors the in-hand estimate; when the cup is hidden by the hand it is simply not used.
        chk["verified_by"] = "finger encoders after the lift" + (" + grip effort" if chk.get("grip_effort") is not None else "") + \
            (" + camera in hand" if cup is not None else " (camera: cup hidden by the hand, not used)")
        ok = chk["contact"] and (chk.get("rose_with_lift", True)) and (chk.get("centred_between_pads", True)) and chk.get("upright_in_hand", True) is not False
        if chk.get("seen_in_hand") and chk.get("upright_in_hand") is False and _CUPEST is not None:
            _CUPEST.events.append({"event": "held_not_upright", "arm": side, "rim_above_tool_mm": chk.get("rim_above_tool_mm")})
        return ok, chk

    def before_insert(ep_, side_, o_):
        """Primitive mode, surface picks: re-perceive the cup from the wrist + bird-eye cameras with the gripper at the approach pose
        (fingers still clear). If it moved or tipped since it was perceived (e2ediag_8 repro: knocked over during the approach),
        the grasp is not attempted; the new sighting is remembered with a wide sigma. Unseen: not checked (stated)."""
        mc_ = MEM.recall("customer_cup"); prior = None if mc_ is None else [float(v) for v in mc_["xyz"]]
        try:
            fr_ = rig_frames(["%s_wrist" % side_, "bird_eye"], ep=ep_)
            cup_, cd_ = see_cup(fr_, near=prior[:2] if prior else None, near_tol=0.10)
        except Exception as ex_:
            return {"ok": True, "seen": False, "note": "not checked: %s: %s" % (type(ex_).__name__, str(ex_)[:120])}
        rec = {"seen": cup_ is not None, "prior": None if prior is None else [round(v, 4) for v in prior]}
        if _fx("cup_cross_check") and cup_ is not None:
            # F8-8 (3): the same cup from each camera alone (bird-eye: declared mount; wrist: joint FK x mount + calibration)
            try:
                xc_ = {}
                for nm_ in ("bird_eye", "%s_wrist" % side_):
                    c1_, _ = see_cup({nm_: fr_[nm_]}, near=cup_["xy"][:2], near_tol=0.05)
                    xc_[nm_] = None if c1_ is None else [round(float(v), 4) for v in c1_["xy"][:2]]
                if all(v is not None for v in xc_.values()):
                    a1_, b1_ = list(xc_.values())
                    xc_["diff_mm"] = round(float(np.hypot(a1_[0] - b1_[0], a1_[1] - b1_[1])) * 1e3, 1)
                rec["cross_check"] = xc_
            except Exception as ex_:
                rec["cross_check"] = {"error": "%s: %s" % (type(ex_).__name__, str(ex_)[:120])}
        if cup_ is None or prior is None:
            rec.update(ok=True, note="cup not seen at the approach pose: not checked"); return rec
        shift = float(np.linalg.norm(np.subtract(cup_["xy"][:2], prior[:2]))); drop = prior[2] + float(SIZE["model"]["h"]) - float(cup_["rim_z"])
        rec.update(seen_xy=[round(float(v), 4) for v in cup_["xy"][:2]], rim_z=round(float(cup_["rim_z"]), 4), shift_mm=round(shift * 1e3, 1),
                   rim_drop_mm=round(drop * 1e3, 1), limits_mm={"shift": PRE_INSERT_SHIFT_M * 1e3, "rim_drop": PRE_INSERT_RIM_DROP_M * 1e3},
                   views=cup_.get("views"))
        if shift > PRE_INSERT_SHIFT_M or drop > PRE_INSERT_RIM_DROP_M:
            rec["ok"] = False
            rec["why"] = "cup moved before the insert (seen %.0f mm from where it was perceived, top %.0f mm lower than an upright cup): not grasped" % (shift * 1e3, drop * 1e3)
            remember("customer_cup", "paper coffee cup", [cup_["xy"][0], cup_["xy"][1], float(cup_["rim_z"]) - float(SIZE["model"]["h"])],
                     sensor="+".join(cup_.get("views", [])), etype="cup", ev=["cosmos+sam3+depth (moved/tipped before the grasp)"], std=0.03)
            return rec
        rec["ok"] = True; return rec

    def p_pick(prm):
        eid = canon(prm.get("entity") or prm.get("object")); ft = canon(prm.get("for_target")) if prm.get("for_target") else None
        mem = scene_from_memory()
        if BASE_PLACE:
            _fallback("F8", "pick", "baseline flag CROSSBOT_PLACE_GRASPS_BASELINE=1: reach check only, grasp inside place")
            r_ = MEM.recall(eid); side, dist = arm_for([r_["xyz"]] if r_ else [[0, 0]], prm.get("arm"))
            return (r_ is not None and side is not None), None if (r_ is not None and side is not None) else "not in memory or out of reach", {"measured": {"arm_candidate": side, "arm_dist_m": dist}}
        if _CUPEST is not None and _CUPEST.held is not None:
            return False, "already holding %s with the %s arm: pick never re-grasps a held cup; place it (on its destination, or on a table spot to grasp it again)" % ((_SPLIT.get("state") or {}).get("eid"), _CUPEST.held), {}
        if eid != "customer_cup":
            return False, "no grasp model for %s at this station (cups only)" % eid, {}
        reinsp = None
        if not BASE_READS and not SIZE_CAT and SIZE["source"] != "depth":   # strict: never grasp on the catalogue prior (XS1)
            ok_l, why_l, _ex = p_look({"target": "station"}); mem = scene_from_memory()    # missing info: the skill re-inspects once itself
            reinsp = {"ok": bool(ok_l), "why": why_l, "size_source": SIZE["source"]}
            if SIZE["source"] != "depth":
                return False, "cup size not measured from depth even after a re-inspect (%s; inspect: %s)" % (SIZE["source"], why_l or "ok"), {"measured": {"reinspect": reinsp}}
        src = mem.get(eid)
        if src is None:
            return False, "%s not in memory (look first)" % eid, {}
        slot = in_slot_now(src["xyz"], mem)
        dst = None
        if ft:
            dst, why = target_of(ft, mem)
            if dst is None:
                return False, why, {}
        if not slot and dst is None:
            return False, "pick from a table surface needs for_target (the grasp is chosen so the following place is plannable)", {}
        pts = [src["xyz"]] + ([dst["xy"]] if dst else [])
        pm_ = placement_read(eid) if not BASE_READS else None
        if pm_ is not None and pm_.get("read_error"):
            pm_ = None
        side, dist = arm_for(pts, prm.get("arm") or (pm_ or {}).get("arm"))
        if side is None and pm_ and not prm.get("arm"):
            side, dist = arm_for(pts)
        meas = {"from": [round(v, 4) for v in src["xyz"]], "source_kind": "machine_slot" if slot else "surface", "for_target": ft, "arm": side, "arm_dist_m": dist, "reach_limit_m": ARM_REACH_M,
                "reinspect": reinsp}
        if side is None:
            return False, "no single arm reaches %s%s (per-arm distances %s m, limit %.2f m)" % (eid, (" and " + ft) if ft else "", dist, ARM_REACH_M), {"measured": meas}
        if slot and dst is not None and dst["kind"] == "machine_slot":
            return False, "%s is already in the machine slot" % eid, {"measured": meas}
        if _fx("calibrate_at_start") and not CALIB_INFO.get("done"):       # F8-8: no station inspect yet -> calibrate first
            try:
                obs_c = W.static_obstacles(geo) + W.fixture_obstacles(ep.sc) + list(PERC_OBS.get("objects") or []) + [W.object_box(ep.sc["objects"][0], pad=0.03)]
                ld_c = os.environ.get("CROSSBOT_LIVE_DIR")
                calibrate_station(ep, obs_c, save_dir=os.path.join(ld_c, "calibration") if ld_c else None, objects=[ep.sc["objects"][0]])
            except Exception as ex_:
                CALIB_INFO.update(done=True, why="calibration failed: %s: %s" % (type(ex_).__name__, str(ex_)[:160]))
        if _cal_refuse(side):
            return False, _cal_refuse(side), {"measured": dict(meas, station_calibration=calibration())}
        oc_ = clear_other(side, near_xyz=src["xyz"], cup_h=float(SIZE["model"].get("h", 0.1)))      # fixBuild3ad
        if oc_ is not None:
            meas["other_arm_clear"] = {k_: oc_.get(k_) for k_ in ("ok", "failure", "arm", "near", "near_after", "start_recovery", "max_single_joint_deg", "lifted_first_m")}
            if not oc_.get("ok"):
                return False, "%s: %s arm could not be cleared before the pick (%s); nothing moved for the pick" % (OTHER_ARM_CLEAR_FAILED, oc_.get("arm"), oc_.get("failure")), {"measured": meas}
        o_p = ep.sc["objects"][0]; ep.grasp_diag = None
        if TRACE is not None:
            TRACE.reset("pick %s for %s (%s arm)" % (eid, ft, side))
        ep._repick = pm_ if (pm_ is not None and pm_.get("arm") == side) else None; ep._repick_result = None; ep._repick_rejected = None
        meas["placement_memory"] = None if pm_ is None else {"found": True, "arm": pm_.get("arm"), "target": pm_.get("target"), "fact_id": pm_.get("fact_id"),
                                                               "used": False, "why_not": None if ep._repick is not None else "stored for the %s arm" % pm_.get("arm")}
        goal = {"type": "place", "xy": (dst or {"xy": src["xyz"][:2]})["xy"], "z_base": (dst or {"z_base": top})["z_base"], "arm": side}
        if slot:
            fn, lift = run_from_spout, SPOUT_LIFT_M
        elif dst["kind"] == "machine_slot":
            fn, lift = run_to_spout, 0.05
        else:
            fn, lift = run_side_place, 0.05
        _HOOKS["after_slide_out"] = after_slide_out
        if not slot or ep._repick is not None:      # re-pick from memory: camera check at the pre-grasp pose also in the slot
            _HOOKS["before_insert"] = before_insert
        sr_ = _pick_start_free(ep, side, src["xyz"], float(SIZE["model"].get("h", 0.1)))      # fixBuild3y
        if sr_ is not None:
            meas["start_recovery"] = sr_
        _SPLIT.update(mode="pick", state=None)
        if _CUPEST is not None:
            _CUPEST.expect = True
        ev_t = {}
        try:
            r_ = fn(ep, o_p, goal, side) if fn is run_side_place else fn(ep, o=o_p, goal=goal, side=side)
            if not r_.get("picked") and ep._repick_rejected and not str(r_.get("failure") or "").startswith(BACKOUT_REFUSED):   # fixBuild3aa: no retry from a refused back-out
                reject = ep._repick_rejected
                if reject.get("moved"):
                    placement_forget(eid, "cup moved since placement: " + reject["why"])
                    remember(eid, "paper coffee cup", [*reject["seen_xy"], reject["rim_z"] - float(SIZE["model"]["h"])],
                             sensor="wrist+bird_eye", etype="cup", ev=["fresh RGB-D (placement moved)"], std=0.008)
                _fallback("XARM-REPICK-CAMERA", "pick", reject["why"] + "; normal perception pick")
                meas["placement_memory"] = dict(meas.get("placement_memory") or {}, camera_check=reject, first_attempt=r_.get("failure"), used=False)
                ep._repick = None; ep._repick_rejected = None; _SPLIT.update(mode="pick", state=None)
                mem = scene_from_memory(); src = mem[eid]; o_p = ep.sc["objects"][0]
                if in_slot_now(src["xyz"], mem) != slot:
                    r_ = {"picked": False, "failure": "cup changed support; inspect and issue a fresh pick"}
                else:
                    r_ = fn(ep, o_p, goal, side) if fn is run_side_place else fn(ep, o=o_p, goal=goal, side=side)
        finally:
            _SPLIT["mode"] = None; _HOOKS.pop("after_slide_out", None); _HOOKS.pop("before_insert", None)
            if _CUPEST is not None:
                _CUPEST.expect = False
            if TRACE is not None and TRACE.label:
                ev_t["grasp_trace"] = TRACE.summary(); ld_ = os.environ.get("CROSSBOT_LIVE_DIR")
                if ld_:
                    try:
                        os.makedirs(os.path.join(ld_, "grasp_trace"), exist_ok=True)
                        with open(os.path.join(ld_, "grasp_trace", "pick_k%d.json" % int(ep.k)), "w", encoding="utf-8") as f_:
                            json.dump(dict(TRACE.summary(), samples=TRACE.samples), f_)
                    except Exception as ex2_:
                        ev_t["grasp_trace_write_error"] = str(ex2_)[:120]
                TRACE.reset(None)
        ev_t["slot_cost"] = getattr(ep, "_slot_eval", None)          # fixBuild3: evaluation-only cost of the slot limits
        meas["ready"] = getattr(ep, "_ready_diag", None)               # fixBuild3c: READY configuration (source, travel)
        away[side] = True; r_["stage"] = "pick:%s" % eid; stages.append(r_); meas["skill"] = fn.__name__
        meas["grasp_diag"] = getattr(ep, "grasp_diag", None)
        rr_ = getattr(ep, "_repick_result", None)
        if ep._repick is not None:
            meas["placement_memory"] = dict(meas.get("placement_memory") or {}, plan=None if rr_ is None else {k_: v_ for k_, v_ in rr_.items() if k_ != "r"},
                                            camera_check=(meas["grasp_diag"] or {}).get("repick_camera_check"),
                                            used=bool(((meas["grasp_diag"] or {}).get("repick_camera_check") or {}).get("verified")))
            if rr_ is not None and not rr_.get("success"):
                _fallback("XARM-REPICK-PLAN", "pick", "placement memory not usable: %s; normal perception pick" % rr_.get("why"))
            cc_ = (meas["grasp_diag"] or {}).get("repick_camera_check") or {}
            if cc_.get("fallback"):
                _fallback(cc_["fallback"], "pick", cc_.get("why"))
        ep._repick = None
        if not r_.get("picked"):
            _SPLIT["state"] = None
            return False, "grasp: %s" % (r_.get("failure") or "skill ended without a grasp"), {"measured": dict(meas, skill_failure=r_.get("failure")), "evaluation_only": ev_t}
        st = _SPLIT["state"] or {}; st.update(eid=eid, for_target=ft, skill=fn.__name__, kind=meas["source_kind"], arm=side); _SPLIT["state"] = st
        if not slot:
            TABLE["home"] = [float(src["xyz"][0]), float(src["xyz"][1])]
        if dst is not None and dst.get("spot"):
            meas["table_spot"] = dst["spot"]
        ok, chk = verify_grasp(side, eid, src["xyz"][2], lift, slot)
        meas["grasp_check"] = chk
        if slot and isinstance(chk.get("fill"), dict) and chk["fill"].get("fill") is not None:
            meas["fill"] = chk["fill"]
        tp = _orig_bp(ep.obj_path)["pos"]
        ev_ = dict(ev_t, truth_cup_z_rise_mm=round((float(tp[2]) - float(src["xyz"][2])) * 1e3, 1), sim_fill_fraction=ep.fill_fraction)
        facts = [{"s": eid, "p": "held_by", "o": "xarm7_bimanual", "arm": side, "source": "finger contact + camera in hand" if chk.get("seen_in_hand") else "finger contact"}] if ok else []
        if ok and meas.get("fill"):
            facts += fill_facts(eid, meas["fill"]["fill"])
        why = None if ok else "grasp not verified: %s" % {k: chk.get(k) for k in ("contact", "not_fully_closed", "rose_with_lift", "centred_between_pads", "upright_in_hand", "seen_in_hand")}
        if ok and pm_ is not None:           # the placed cup has been picked: its placement memory no longer holds
            placement_forget(eid, "picked")
        return ok, why, {"facts": facts, "measured": meas, "evaluation_only": ev_}

    def p_place(prm):
        eid = canon(prm.get("entity") or prm.get("object")); tid = canon(prm.get("target")); mem = scene_from_memory()
        if eid != "customer_cup":
            return False, "no grasp model for %s at this station (cups only)" % eid, {}
        dst, why = target_of(tid, mem)
        if dst is None and why and "not in memory" in why:
            _, why_l, _ = p_look({"target": tid}); mem = scene_from_memory(); dst, why = target_of(tid, mem)
            if dst is None:
                return False, why, {"measured": {"reinspect": why_l or "target still unavailable"}}
        if dst is None:
            return False, why, {}
        st = _SPLIT.get("state") or {}
        held = _CUPEST is not None and _CUPEST.held is not None and st.get("eid") == eid
        meas = {"target_xy": [round(v, 4) for v in dst["xy"]], "target_kind": dst["kind"]}
        if dst.get("spot"):
            meas["table_spot"] = dst["spot"]
        if BASE_PLACE or _CUPEST is None:
            return place_combined(eid, tid, dst, mem, meas, prm)
        if not held:
            return False, "not holding %s: pick it first (place never grasps)" % eid, {"measured": meas}
        side = st["arm"]; meas["arm"] = side; meas["held_by"] = side
        skill = st["skill"]
        if skill == "run_to_spout" and dst["kind"] != "machine_slot":
            return False, "the grasp was made for the machine slot (picked with for_target=the machine); place it there, or put it down on a table spot and pick it again for the new destination", {"measured": meas}
        if skill != "run_to_spout" and dst["kind"] == "machine_slot":
            return False, ("the grasp was not made for the machine slot (pick for_target was not the machine): put %s down on a table spot first (place target=xarm_station), "
                           "then pick it again with for_target=%s" % (prm.get("entity") or prm.get("object") or eid, prm.get("target") or tid)), {"measured": meas}
        d_side = float(np.linalg.norm(np.asarray(geo["arm_bases"][side], float) - np.asarray(dst["xy"], float))); meas["arm_to_target_m"] = round(d_side, 3)
        if d_side > ARM_REACH_M:
            return False, "the %s arm holds %s but %s is %.2f m from its base (limit %.2f m): put it down on a surface both arms reach" % (side, eid, tid, d_side, ARM_REACH_M), {"measured": meas}
        clear_other(side); o_p = ep.sc["objects"][0]; goal = {"type": "place", "xy": dst["xy"], "z_base": dst["z_base"], "arm": side}
        ep._place_k0 = int(ep.k); ep._release = None; ep._seg_log.clear()
        _SPLIT["mode"] = "place"
        try:
            if skill == "run_to_spout":
                r_ = run_to_spout(ep, o=o_p, goal=goal, side=side); release = slot_xy(); slot_spot["xy"] = release
            elif skill == "run_from_spout":
                r_ = run_from_spout(ep, o=o_p, goal=goal, side=side); release = dst["xy"]
            else:
                r_ = run_side_place(ep, o_p, goal, side, lidded=False); release = dst["xy"]
        finally:
            _SPLIT["mode"] = None
        if "carry_start_escape" in r_:           # fixBuild3ah: held-cup start escape before the carry (None = start was free)
            meas["carry_start_escape"] = r_.get("carry_start_escape")
        rt_ = {k_: r_.get(k_) for k_ in ("retreat_planned", "retreat_mode", "retreat_tries", "retreat_escape") if k_ in r_}
        if rt_:          # fixBuild3y: the release retreat is reported (run 6 0009 left the open gripper at the cup unreported)
            meas["release_retreat"] = rt_
            if rt_.get("retreat_planned") is False:
                _fallback("XARM-RETREAT-NONE", "place", "no retreat after the release: the open gripper stays at the cup; the next pick (either arm) recovers and clears it first, a failed clear refuses that pick")
        r_["stage"] = "place:%s->%s" % (eid, tid); stages.append(r_)
        return after_place(eid, tid, dst, r_, release, meas)

    def place_combined(eid, tid, dst, mem, meas, prm):
        """Baseline (CROSSBOT_PLACE_GRASPS_BASELINE=1 or simulator-read baseline): grasp, carry and release in one skill."""
        _fallback("F8", "place", "baseline: grasp, carry and release run as one skill (pick does not grasp)")
        src = mem.get(eid)
        if src is None:
            return False, "%s not in memory (look first)" % eid, {}
        in_slot = in_slot_now(src["xyz"], mem); kind = ("machine_slot" if in_slot else "surface") + "->" + dst["kind"]
        side, dist = arm_for([src["xyz"], dst["xy"]], prm.get("arm")); meas.update(motion=kind, arm=side, arm_dist_m=dist)
        if kind == "machine_slot->machine_slot":
            return False, "%s is already in the machine slot" % eid, {"measured": meas}
        if side is None:
            return False, "no single arm reaches both %s and %s (per-arm distances %s m, limit %.2f m): hand over via a surface both arms reach" % (eid, tid, dist, ARM_REACH_M), {"measured": meas}
        clear_other(side); o_p = ep.sc["objects"][0]; goal = {"type": "place", "xy": dst["xy"], "z_base": dst["z_base"], "arm": side}
        _HOOKS["after_slide_out"] = after_slide_out
        if _CUPEST is not None:
            _CUPEST.expect = True; _CUPEST.release = None
        if kind == "surface->machine_slot":
            r_ = run_to_spout(ep, o=o_p, goal=goal, side=side); release = slot_xy(); slot_spot["xy"] = release
        elif kind == "machine_slot->surface":
            r_ = run_from_spout(ep, o=o_p, goal=goal, side=side); release = dst["xy"]
        else:
            r_ = run_side_place(ep, o_p, goal, side, lidded=False); release = dst["xy"]
        _HOOKS.pop("after_slide_out", None)
        if _CUPEST is not None:
            _CUPEST.expect = False
        away[side] = True; r_["stage"] = "place:%s->%s" % (eid, tid); stages.append(r_)
        return after_place(eid, tid, dst, r_, release, meas)

    def after_place(eid, tid, dst, r_, release, meas):
        if _CUPEST is not None and _CUPEST.held is not None:
            meas["still_held_by"] = _CUPEST.held
        else:
            _SPLIT["state"] = None
        fr = rig_frames(list(rigs), ep=ep); cup, cd = see_cup(fr, near=release, near_tol=0.05); src_tag = "cosmos+sam3+depth"; std_c = 0.003
        reached = ("check" in r_) if _CUPEST is not None else bool(r_.get("ok"))   # strict: the skill ran to the release; its sim check is evaluation only
        if cup is None and dst["kind"] == "machine_slot" and reached:
            rel = _CUPEST.release if _CUPEST is not None else None
            if rel is not None:
                cup = {"xy": rel["xyz"][:2], "z_base": rel["xyz"][2], "views": []}; src_tag = "proprioception (joint FK at release x in-hand offset)"; std_c = rel["std_m"]
                meas["release_estimate"] = rel
            else:           # no stand-in from the placement target (F9 closed): without a proprioceptive estimate the place is not verified
                meas.update(skill_ok=bool(r_.get("ok")), release_xy=[round(v, 4) for v in release], perceived=None, release_estimate=None)
                return False, "cup hidden under the brew head and no proprioceptive release estimate (joint FK x in-hand offset): not verified", {"measured": meas}
        if cup is not None and src_tag.startswith("proprioception") and _fx("place_camera_verify", True):
            # fixBuild3e (coordinator, 3c 60001: place and press reported ok with the cup on its side 225 mm away): after release and
            # retreat a wrist camera must see the cup upright on the support at the release spot, else the place fails
            vchk = verify_place_camera(release, dst["z_base"]); meas["post_release_camera"] = {k_: v_ for k_, v_ in vchk.items() if k_ != "cup"}
            if not vchk.get("ok"):
                meas.update(skill_ok=bool(r_.get("ok")), release_xy=[round(v, 4) for v in release], perceived=None)
                tpe_ = _orig_bp(ep.obj_path)
                return False, "post-release camera check failed: %s" % vchk.get("why"), {"measured": meas, "evaluation_only": {
                    "truth_cup_xy": [round(float(v), 4) for v in tpe_["pos"]], "truth_tilt_deg": round(float(success.tilt_deg(tpe_["quat"])), 1), "sim_place_check": {"ok": bool(r_.get("ok")), "reason": r_.get("failure")}}}
            cv_ = vchk["cup"]; cup = {"xy": cv_["xy"], "z_base": cv_["z_base"], "rim_z": cv_.get("rim_z"), "views": cv_.get("views", [])}
            src_tag = "cosmos+sam3+depth (post-release wrist look into the slot)"; std_c = 0.003
        if cup is None:
            cup, cd = see_cup(fr)
        if cup is None:          # one more look with fresh frames (0.3 s later): perception of a just-released cup can miss once
            meas["reperceive_first_miss"] = {k: v for k, v in (cd or {}).items() if k != "cosmos"}
            ep.step(int(0.3 * PHYS_HZ)); fr = rig_frames(list(rigs), ep=ep)
            cup, cd = see_cup(fr, near=release, near_tol=0.05)
            meas["reperceive_retry"] = cup is not None
        if cup is None:
            meas["reperceive_diag"] = {"n_candidates": (cd or {}).get("n_candidates"),
                                       "cosmos": {k: v.get("point_px") for k, v in ((cd or {}).get("cosmos") or {}).items()}}
        rm = None
        if cup is not None:
            rm = remember(eid, "paper coffee cup", [cup["xy"][0], cup["xy"][1], cup["z_base"]], sensor="+".join(cup.get("views", [])) or "joint_encoders",
                          etype="cup", ev=[src_tag], std=std_c)
            if cup.get("rim_z") is not None:
                fm = measure_fill(fr, rm["xyz"][:2], cup["rim_z"], rm["xyz"][2]); meas["fill"] = fm
                fm["interior_visible"] = fm.get("inside") is not None
        err = None if rm is None else _xy_mm(rm["xyz"], release)
        at_target = err is not None and err <= s_cfg["pos_tol_m"] * 1e3
        meas.update(skill_ok=bool(r_.get("ok")), skill_failure=r_.get("failure"), perceived=None if rm is None else [round(v, 4) for v in rm["xyz"]],
                    perceived_source=src_tag if rm else None, err_to_release_mm=err, release_xy=[round(v, 4) for v in release])
        def evaluation():
            return _orig_bp(ep.obj_path)
        tp_ = evaluation(); tp = tp_["pos"]
        ttrue = {"espresso_machine": goal_t["spout"]["xy"], "serving_tray": sc_t["fixtures"]["tray"]["pos"][:2], "handover_coaster": goal_t["xy"]}.get(tid)
        ev_ = {"truth_cup_xy": [round(float(v), 4) for v in tp], "truth_err_to_true_target_mm": _xy_mm(tp, ttrue) if ttrue is not None else None, "sim_fill_fraction": ep.fill_fraction}
        if tid == "espresso_machine":
            ev_["truth_under_outlet"] = bool(FILL.cup_under_spout(tp, success.tilt_deg(tp_["quat"]), goal_t["spout"]["xy"], goal_t["spout"]["z_base"], xy_tol=0.022))
        ev_["sim_place_check"] = {"ok": bool(r_.get("ok")), "reason": r_.get("failure")}
        ok = reached and at_target           # verified by re-perception (RGB-D + Cosmos + SAM 3) or the proprioceptive release estimate
        why = None if ok else (str(r_.get("failure")) if not reached else ("not re-perceived after the motion" if rm is None else "re-perceived %.1f mm from the release spot" % err))
        if ok and cup is not None and dst["kind"] != "machine_slot" and _fx("place_camera_verify", True):
            # fixBuild3k (3h 60004: cup upright on the tray, but its rim came from the side-looking left wrist with the gripper around
            # it and read 28 mm low; the bird-eye depth gives the base within 1 mm of the tray top): on a surface the rim must be SEEN
            # from a downward view; height and base come from that rim and the target support; same tolerances
            rd_ = _rim_down(fr, (rm["xyz"][:2] if rm is not None else cup["xy"]), float(SIZE["model"]["top_d"]) / 2, float(dst["z_base"]))
            h_m = float(SIZE["model"]["h"])
            if rd_ is None:
                meas["upright_check"] = {"rim_visible": False, "perception_rim_z": cup.get("rim_z")}
                ok = False; why = "cup rim not visible from a downward view after release: upright on the support not verified"
            else:
                ht_ = rd_["rim_z"] - float(dst["z_base"]); base_ = rd_["rim_z"] - h_m
                meas["upright_check"] = {"rim_visible": True, "rim_z": round(rd_["rim_z"], 4), "rim_views": rd_["views"], "rim_points": rd_["n"],
                                         "seen_height_mm": round(ht_ * 1e3, 1), "model_height_mm": round(h_m * 1e3, 1),
                                         "base_minus_target_mm": round((base_ - float(dst["z_base"])) * 1e3, 1), "tol_mm": [PLACE_UPRIGHT_TOL_M * 1e3, PLACE_BASE_TOL_M * 1e3],
                                         "perception_rim_z": cup.get("rim_z"), "source": "downward depth views on the cup rim annulus (side views excluded)"}
                if abs(ht_ - h_m) > PLACE_UPRIGHT_TOL_M or abs(base_ - float(dst["z_base"])) > PLACE_BASE_TOL_M:
                    ok = False; why = "cup not upright on the support after release (rim seen from above at %.0f mm over the support vs %.0f mm model height)" % (ht_ * 1e3, h_m * 1e3)
        elif ok and cup is not None and cup.get("rim_z") is not None and _fx("place_camera_verify", True):      # fixBuild3e: upright on the support
            ht_ = float(cup["rim_z"]) - float(cup["z_base"]); h_m = float(SIZE["model"]["h"])
            meas["upright_check"] = {"seen_height_mm": round(ht_ * 1e3, 1), "model_height_mm": round(h_m * 1e3, 1), "base_minus_target_mm": round((float(cup["z_base"]) - float(dst["z_base"])) * 1e3, 1),
                                     "tol_mm": [PLACE_UPRIGHT_TOL_M * 1e3, PLACE_BASE_TOL_M * 1e3]}
            if abs(ht_ - h_m) > PLACE_UPRIGHT_TOL_M or abs(float(cup["z_base"]) - float(dst["z_base"])) > PLACE_BASE_TOL_M:
                ok = False; why = "cup not upright on the support after release (seen height %.0f mm vs %.0f mm, base %+.0f mm)" % (ht_ * 1e3, h_m * 1e3, (float(cup["z_base"]) - float(dst["z_base"])) * 1e3)
        sid = None
        if rm is not None:                    # measured support after release: must agree with the target, else the place failed
            sid, sev = cup_support(fr, rm["xyz"]); meas["cup_support"] = dict(sev, support=sid)
            if ok and sid is not None and sid != tid:
                ok = False; why = "measured support after release is %s, not %s" % (sid, tid)
        on_src = src_tag + ("; support measured: " + (sev.get("rule") or "depth around the cup base") if sid == tid else "; support not separately measured (%s)" % ((meas.get("cup_support") or {}).get("why") or "no view"))
        facts = [{"s": eid, "p": "on", "o": tid, "source": on_src, "support_measured": sid == tid, "position": [round(v, 4) for v in rm["xyz"]]}] if ok else []
        if facts and (dst.get("spot") or {}).get("arms_reaching"):      # fixBuild3y: which arms can pick it up from there
            facts[0]["reachable_by"] = list(dst["spot"]["arms_reaching"])
        if ok and isinstance(meas.get("fill"), dict) and meas["fill"].get("fill") is not None:
            facts += fill_facts(eid, meas["fill"]["fill"])
        if ok:
            pmr = placement_record(eid, tid, dst, rm, cup, src_tag, meas)
            meas["placement_memory"] = pmr
            if pmr.get("stored"):
                facts.append({"s": eid, "p": "has_repick_pose", "o": tid, "arm": pmr["arm"], "source": "xarm place receipt (stored release configuration)",
                              "position": [round(v, 4) for v in rm["xyz"]]})
        return ok, why, {"facts": facts, "measured": meas, "evaluation_only": ev_}

    def placement_record(eid, tid, dst, rm, cup, src_tag, meas):
        """Placement memory (Dhruv 2026-11-29): after a verified place, store in shared memory (fact placement_memory) and the
        receipt: object, support, arm, grasp in the cup, release configuration, the executed approach/retreat segments, the
        cup pose measured after release (camera, else proprioception, stated) and sim time. A later pick of this object plans
        to the stored configurations (camera-verified, _repick_plans)."""
        rel = getattr(ep, "_release", None); k0 = int(getattr(ep, "_place_k0", 0) or 0)
        if not rel:
            return {"stored": False, "why": "no release configuration recorded"}
        side = rel["side"]; segs = [x for x in ep._seg_log if x["side"] == side and x["k0"] >= k0]
        before = [x for x in segs if x["k1"] <= rel["k"]]; after = [x for x in segs if x["k0"] >= rel["k"]]
        if not after:
            return {"stored": False, "why": "no retreat segment after the release"}
        rec = {"object": eid, "target": tid, "support_kind": dst.get("kind"), "arm": side, "release_q": [round(float(v), 6) for v in rel["q"]],
               "retreat_end_q": [round(float(v), 6) for v in after[0]["q1"]], "retreat_phase": after[0]["phase"],
               "pre_release_q": [round(float(v), 6) for v in before[-1]["q0"]] if before and before[-1]["phase"] in ("lower", "descend") else None,
               "pre_release_phase": before[-1]["phase"] if before else None,
               "approach_path": before, "retreat_path": after,
               "grasp_in_cup": {"cup_base_in_tcp_m": rel.get("cup_in_tcp_m"),
                                 "cup_orientation_in_tcp_wxyz": rel.get("cup_quat_in_tcp_wxyz")},
               "cup_after_release": {"xyz": [round(float(v), 5) for v in rm["xyz"]], "rim_z": None if cup.get("rim_z") is None else round(float(cup["rim_z"]), 5),
                                     "source": src_tag},
               "sim_t": round(ep.k / PHYS_HZ, 3)}
        try:
            fid = placement_write(eid, rec)
        except Exception as ex_:
            return dict(rec, stored=False, why="memory write failed: %s: %s" % (type(ex_).__name__, str(ex_)[:120]))
        return dict(rec, stored=True, fact_id=fid)

    PRESS = {}
    PRESS_EMPTY_FILL = 0.10

    def _press_motion(r_, P_):
        """fixBuild3i robot-side button-motion evidence: fingertip travel along the press axis >= the travel minimum, the push force
        mostly along the axis (cos >= PRESS_MOTION_COS_MIN) and the TCP at the hold within PRESS_LATERAL_MAX_M of the button axis.
        Joint encoders + joint efforts only; the simulator's button state is evaluation only."""
        tr = P_.get("travel_m"); fv = P_.get("force_vec_n"); fa = P_.get("force_along_press_n"); pd_ = r_.get("press_diag") or {}
        lat = pd_.get("lateral_off_axis_mm"); cos_ = None
        if fv is not None and fa is not None and float(np.linalg.norm(fv)) > 1e-6:
            cos_ = float(fa) / float(np.linalg.norm(fv))
        why = []
        if tr is None or tr < PRESS_TRAVEL_MIN_M:
            why.append("travel %s mm < %.1f" % (None if tr is None else round(tr * 1e3, 2), PRESS_TRAVEL_MIN_M * 1e3))
        if cos_ is None or cos_ < PRESS_MOTION_COS_MIN:
            why.append("force not along the axis (cos %s < %.2f)" % (None if cos_ is None else round(cos_, 2), PRESS_MOTION_COS_MIN))
        if lat is None or lat > PRESS_LATERAL_MAX_M * 1e3:
            why.append("TCP %s mm off the button axis (max %.0f)" % (lat, PRESS_LATERAL_MAX_M * 1e3))
        return {"motion_ok": not why, "why": "; ".join(why) or "ok", "travel_mm": None if tr is None else round(tr * 1e3, 2),
                "force_cos_along_axis": None if cos_ is None else round(cos_, 3), "force_vec_n": fv, "lateral_off_axis_mm": lat}

    def press_pre(ep_, side):
        PRESS["pre"] = _efforts(ep_, side)

    def press_hold(ep_, side, b, push, nrm):
        PRESS["hold"] = _efforts(ep_, side); tp, _ = _tcp(ep_, side)
        cap_pt = np.asarray(push, float) + PRESS_OVERSHOOT_M * np.asarray(nrm, float)      # cap face at rest (press_poses pushes OVERSHOOT past it)
        PRESS["axial_short_m"] = float(np.dot(np.asarray(tp, float) - np.asarray(push, float), np.asarray(nrm, float)))
        PRESS["travel_m"] = float(np.dot(cap_pt - np.asarray(tp, float), np.asarray(nrm, float))) + FINGERTIP_BEYOND_TCP_M
        f = None
        if PRESS["pre"].get("tau") is not None and PRESS["hold"].get("tau") is not None:
            try:
                c_ = ep_.ctl[side]; J = np.asarray(c_.a.get_jacobian_matrices().numpy())[0, c_.link_row][:, c_.arm_idx]
                dtau = (np.asarray(PRESS["hold"]["tau"], float).reshape(-1) - np.asarray(PRESS["pre"]["tau"], float).reshape(-1))[c_.arm_idx]
                w = np.linalg.pinv(J.T) @ dtau; f = w[:3]
            except Exception as ex_:
                PRESS["force_error"] = str(ex_)[:160]
        PRESS["force_vec_n"] = None if f is None else [round(float(v), 3) for v in f]
        PRESS["force_along_press_n"] = None if f is None else round(float(np.dot(f, -np.asarray(nrm, float))), 3)

    def p_press(prm):
        eid = canon(prm.get("entity") or prm.get("target") or "espresso_machine"); mem = scene_from_memory(); button = prm.get("button") or "one_cup"
        if eid != "espresso_machine":
            return False, "no press model for %s" % eid, {}
        if not mem["espresso_machine"]:
            _, why_l, _ = p_look({"target": "espresso_machine"}); mem = scene_from_memory()
            if not mem["espresso_machine"]:
                return False, "espresso_machine still missing after inspect: %s" % (why_l or "not observed"), {}
        btns = geo["machine"]["features"]["buttons"]
        if button not in btns:
            return False, "machine has no button %s (has %s)" % (button, sorted(btns)), {}
        side, dist = arm_for([btns[button]], prm.get("arm"))
        if side is not None and _CUPEST is not None and _CUPEST.held == side:
            other = "right" if side == "left" else "left"; d_o = dist[other][0]
            if prm.get("arm"):
                return False, "the requested %s arm is holding the cup" % side, {"measured": {"arm_dist_m": dist}}
            if d_o <= ARM_REACH_M:
                side = other
            else:
                return False, "the %s arm holds the cup and the other arm cannot reach %s" % (side, button), {}
        if side is None:
            return False, "no arm reaches button %s (%s m)" % (button, dist), {"measured": {"arm_dist_m": dist}}
        mc0 = MEM.recall("customer_cup")
        refusal = BREWS.press_refusal("customer_cup" if mc0 is not None and in_slot_now(mc0["xyz"], mem) else None)
        if refusal:                    # never a second cycle into a brewed cup (fill not being visible is not a reason to press)
            return False, refusal, {"measured": {"press_refused": "cup already brewed", "brew": BREWS.brewed.get("customer_cup")}}
        attempts = []
        for att_i in (1, 2):           # fixBuild3i: one re-press when the robot-side motion evidence is missing
            clear_other(side); PRESS.clear()
            _HOOKS["press_pre"] = press_pre; _HOOKS["press_hold"] = press_hold
            try:
                r_ = run_press(ep, button=button, expect={"brewing": button}, side=side)
            finally:
                _HOOKS.pop("press_pre", None); _HOOKS.pop("press_hold", None)
            r_["stage"] = "press:%s" % button; stages.append(r_); away[side] = True
            mo_ = _press_motion(r_, PRESS)
            attempts.append(dict(mo_, attempt=att_i, correction=(r_.get("press_diag") or {}).get("press_correction")))
            if mo_["motion_ok"] or att_i == 2 or str(r_.get("failure") or "").startswith(("plan ", "fingers did not close")):
                break
            _fallback("XARM-REPRESS", "press", "no button-motion evidence on press %d (%s); pressing once more" % (att_i, mo_["why"]))
        meas = {"arm": side, "arm_dist_m": dist, "sensed_travel_mm": None if "travel_m" not in PRESS else round(PRESS["travel_m"] * 1e3, 2),
                "sensed_force_along_press_n": PRESS.get("force_along_press_n"), "sensed_force_vec_n": PRESS.get("force_vec_n"),
                "effort_api": (PRESS.get("hold") or {}).get("api"), "travel_min_mm": PRESS_TRAVEL_MIN_M * 1e3, "force_min_n": PRESS_FORCE_MIN_N,
                "motion_ok": attempts[-1]["motion_ok"], "motion_evidence": attempts}
        ev_ = {"sim_check": r_.get("check"), "sim_ok": bool(r_.get("ok")), "sim_failure": r_.get("failure"), "sim_travel_mm": (r_.get("press_diag") or {}).get("travel_at_hold_mm")}
        vd = SP.press_verdict(PRESS.get("travel_m"), PRESS.get("axial_short_m"), PRESS.get("force_along_press_n"), travel_min_m=PRESS_TRAVEL_MIN_M,
                              short_min_m=PRESS_SHORT_MIN_M, force_min_n=PRESS_FORCE_MIN_N, base_reads=BASE_READS)
        api_ = PRESS.get("force_error") or (PRESS.get("hold") or {}).get("api")
        if vd["effort_required"]:      # strict: contact needs a joint-effort reading (XP1 off)
            meas["effort_required"] = "no joint-effort reading (%s): press not verified" % api_
        if vd["fallback"]:
            _fallback("XP1", "press", "no joint-effort reading (%s; encoder-only sensing, not a simulator read): contact judged from the arm being pushed back (kinematics) only" % api_)
        meas["sensed_axial_short_mm"] = None if PRESS.get("axial_short_m") is None else round(PRESS["axial_short_m"] * 1e3, 2)
        meas["contact_rule"] = "push force >= %.1f N (joint efforts) or arm pushed back >= %.1f mm" % (PRESS_FORCE_MIN_N, PRESS_SHORT_MIN_M * 1e3)
        meas["press_verdict"] = {k: vd[k] for k in ("pressed", "travel_ok", "force_ok", "short_ok")}
        pressed = vd["pressed"] and meas["motion_ok"]
        if vd["pressed"] and not meas["motion_ok"]:
            return False, "press contact sensed but no button-motion evidence after %d attempt(s): %s" % (len(attempts), attempts[-1]["why"]), {"measured": meas, "evaluation_only": ev_}
        if not pressed:
            return False, "press not sensed: travel %s mm (min %.1f), force %s N (min %.1f)%s" % (meas["sensed_travel_mm"], PRESS_TRAVEL_MIN_M * 1e3, PRESS.get("force_along_press_n"), PRESS_FORCE_MIN_N,
                                                                                         ("; " + str(r_.get("failure"))) if r_.get("failure") else ""), {"measured": meas, "evaluation_only": ev_}
        wait_s = float(_MCH.BREW_S.get(button, 0.0)) + 1.0 if button in _MCH.BREW_S else 0.0
        n = 0; ep.phase = "wait_brew"
        while n < int(wait_s * PHYS_HZ):
            ep.step(SUB); n += SUB
        meas.update(waited_sim_s=round(n / PHYS_HZ, 2), wait_rule="machine spec brew time %s s + 1 s" % _MCH.BREW_S.get(button))
        ev_.update(sim_fill_fraction=ep.fill_fraction, sim_brewing_now=bool(ep.panel.state.brewing), sim_brew_log=ep.brew_log[-4:])
        facts = [{"s": "espresso_machine", "p": "state", "o": "activated", "button": button, "source": "fingertip travel (kinematics) + push force (joint efforts)"}]
        if button in _MCH.BREW_S:
            facts.append({"s": "espresso_machine", "p": "brew_started", "o": button, "source": "sensed press"})
        mc = MEM.recall("customer_cup")
        if RUN_PROFILE in SP.BREW_FACT_PROFILES:
            # coordination trial profiles (sim-fill-unverified, verified-press-assumed-fill): the brew is evidenced by the MEASURED press plus the cup MEASURED standing in the
            # machine slot (memory pose from perception / proprioceptive release estimate), never by simulator state
            wlast = next((x for x in reversed(MEM.log) if x.get("op") == "write" and x.get("entity") == "customer_cup"), None) or {}
            if mc is not None and in_slot_now(mc["xyz"], scene_from_memory()):
                d_slot = float(np.linalg.norm(np.subtract(mc["xyz"][:2], slot_xy()))) * 1e3
                src_ = ("measured press of %s (fingertip travel %s mm from kinematics, push force %s N from joint efforts) while the cup "
                        "was measured standing in the machine slot (%s, %.1f mm from the slot spot, std %.1f mm)"
                        % (button, meas.get("sensed_travel_mm"), PRESS.get("force_along_press_n"), wlast.get("sensor") or "memory observation",
                           d_slot, 1e3 * float(mc.get("std_m") or 0.0)))
                # fixBuild3v (core review brewedWithPosition): a fact's position is its SUBJECT's pose (here the machine); the cup
                # pose already arrives through its own on()/support facts, so it is carried as cup_position, which core ignores.
                facts.append({"s": "espresso_machine", "p": "brewed_with", "o": "customer_cup", "button": button,
                              "cup_position": [round(float(v), 4) for v in mc["xyz"]], "source": src_})
                meas["brewed_with"] = {"emitted": True, "cup_slot_distance_mm": round(d_slot, 1), "cup_observation": {k: wlast.get(k) for k in ("sensor", "evidence", "std_m") if k in wlast}}
            else:
                meas["brewed_with"] = {"emitted": False, "why": "the cup was not measured standing in the machine slot at the press "
                                       + ("(cup not in memory)" if mc is None else "(memory cup %s is %.0f mm from the slot spot)" % (
                                           [round(float(v), 3) for v in mc["xyz"]], float(np.linalg.norm(np.subtract(mc["xyz"][:2], slot_xy()))) * 1e3))}
        if mc is not None and in_slot_now(mc["xyz"], scene_from_memory()):     # every profile: a brewed cup is never pressed again
            BREWS.record("customer_cup", button=button, sim_t=round(ep.k / PHYS_HZ, 2), travel_mm=meas.get("sensed_travel_mm"),
                         force_n=PRESS.get("force_along_press_n"))
        fx_a, rec_a = SP.assumed_fill_fact(RUN_PROFILE, cup="customer_cup", brewed_with_emitted=bool((meas.get("brewed_with") or {}).get("emitted")),
                                           button=button, cycle_s=_MCH.BREW_S.get(button), waited_s=n / PHYS_HZ,
                                           press_evidence="fingertip travel %s mm, push force %s N" % (meas.get("sensed_travel_mm"), PRESS.get("force_along_press_n")))
        meas["fill_assumption"] = rec_a
        if fx_a is not None:
            facts.append(fx_a)
        if os.environ.get("CROSSBOT_POST_BREW_LOOK", "1") == "0":      # cafe trial profiles: no look-in motion
            meas["fill_after_brew"] = {"fill": None, "interior_visible": False, "measured": False,
                                       "why": ("fill ASSUMED after the verified press and full machine cycle (see fill_assumption); no liquid-level check"
                                               if fx_a is not None else "post-brew wrist look skipped by run profile (camera fill verification deferred); fill unknown")}
        elif mc is not None and in_slot_now(mc["xyz"], scene_from_memory()):
            fm, fx_ = fill_in_slot(side_pref=side); views_ = [side]
            if not (fm or {}).get("interior_visible"):          # fixBuild3i: try the other wrist before calling the fill unseen
                oth = "right" if side == "left" else "left"
                try:
                    fm2, fx2 = fill_in_slot(side_pref=oth); views_.append(oth)
                    if (fm2 or {}).get("interior_visible"):
                        fm, fx_ = fm2, fx2
                except Exception as ex_:
                    views_.append("%s: %s" % (oth, str(ex_)[:60]))
            meas["fill_after_brew"] = fm; facts += fx_          # contents(cup, coffee) only when the camera measured it
            if (fm or {}).get("interior_visible") and fm.get("fill") is not None and float(fm["fill"]) < PRESS_EMPTY_FILL:
                return False, "button motion evidenced but the cup reads empty after the brew (fill %.2f, views %s)" % (float(fm["fill"]), views_), {"measured": meas, "evaluation_only": ev_}
            if not (fm or {}).get("interior_visible"):
                meas["fill_disclosure"] = {"assumed": True, "views_tried": views_ + ["bird_eye (in the slot views above)"],
                                           "why": "no view could see the liquid; fill assumed after the evidenced press and the full machine cycle (acceptance policy: assumed and disclosed)"}
        else:
            meas["fill_after_brew"] = {"fill": None, "interior_visible": False, "why": "no cup in the machine slot according to memory"}
        ev_["sim_fill_fraction_after_look"] = ep.fill_fraction
        return True, None, {"facts": facts, "measured": meas, "evaluation_only": ev_}

    def after_slide_out(ep_, side):
        """As soon as the cup is out of the brew head: wrist + bird-eye re-observation, in-hand offset re-fixed (F9)."""
        try:
            est = _CUPEST.pose(ep_)["pos"] if _CUPEST is not None else None
            fr_ = rig_frames(["%s_wrist" % side, "bird_eye"], ep=ep_)
            cup_, cd_ = see_cup(fr_, near=est[:2] if est is not None else None, near_tol=0.06)
            rec = {"event": "reobserve_after_slide_out", "arm": side, "seen": cup_ is not None, "estimate_before": None if est is None else [round(float(v), 4) for v in est]}
            if cup_ is not None:
                xyz = [cup_["xy"][0], cup_["xy"][1], cup_["z_base"]]; sens = "+".join(cup_.get("views", [])) or "wrist"
                remember("customer_cup", "paper coffee cup", xyz, sensor=sens, etype="cup", ev=["cosmos+sam3+depth (held, after leaving the brew head)"])
                if _CUPEST is not None:
                    rec["estimate_minus_seen_mm"] = round(float(np.linalg.norm(np.subtract(est, xyz))) * 1e3, 2) if est is not None else None
                    _CUPEST.reanchor(ep_, xyz, "camera (%s) after leaving the brew head" % sens)
            if _CUPEST is not None:
                _CUPEST.events.append(rec)
        except Exception as ex_:
            if _CUPEST is not None:
                _CUPEST.events.append({"event": "reobserve_after_slide_out", "error": str(ex_)[:200]})

    try:                       # F8-8: declared wrist-camera mounts (read once at rest) so wrist frames carry the FK camera pose
        _capture_wrist_mounts(ep)
    except Exception as ex_:
        perc["wrist_mount_error"] = "%s: %s" % (type(ex_).__name__, str(ex_)[:120])
    GRIP_BASELINE.clear()
    if _fx("grip_baseline_at_start") or os.environ.get("CROSSBOT_GRIP_BASELINE") == "1":
        # measured free close (fingers on nothing, arm at its start pose) per arm: the effort reference for _grip_contact
        for s_ in sorted(ep.ctl):
            try:
                ep.phase = "grip_baseline"; _orig_grip(s_, C.GRIPPER_CLOSED, _fx("close_s", 1.0), squeeze=_fx("grip_squeeze", 0.06)); ep.step(int(0.3 * PHYS_HZ))
                c_b = ep.ctl[s_]; e_b = _efforts(ep, s_); tb = e_b.get("tau"); gi = c_b.grip_idx[0]
                eb = None if tb is None else round(float(abs(np.asarray(tb, float).reshape(-1)[gi])), 3)
                GRIP_BASELINE[s_] = {"drive": round(float(c_b.q()[gi]), 4), "effort": eb, "api": e_b.get("api"),
                                     "how": "fingers closed on nothing at the start pose (station start)"}
            except Exception as ex_b:
                GRIP_BASELINE[s_] = {"drive": None, "effort": None, "error": "%s: %s" % (type(ex_b).__name__, str(ex_b)[:120])}
            finally:
                _orig_grip(s_, C.GRIPPER_OPEN, 0.5)
        perc["grip_baseline"] = dict(GRIP_BASELINE)
    H = {"look": p_look, "inspect": p_look, "pick": p_pick, "place": p_place, "press": p_press}
    PARAM_ALIASES = {"object": "entity", "device": "entity"}

    def callers_ids(fx_list, prm_raw):
        rev = {canon(v): v for v in prm_raw.values() if isinstance(v, str) and canon(v) != v}
        rev.update(CALLER_IDS)
        out = []
        for f_ in fx_list or []:
            f2 = dict(f_)
            for k_ in ("s", "o"):
                if isinstance(f2.get(k_), str) and f2[k_] in rev:
                    f2[k_] = rev[f2[k_]]
            out.append(f2)
        return out
    CALLER_IDS = {}
    while True:
        cmd = srv.next(ep)
        if cmd is None:
            break
        sk = cmd.get("skill"); prm_raw = dict(cmd.get("params") or {})
        prm = {PARAM_ALIASES.get(k, k): v for k, v in prm_raw.items()}
        if cmd.get("arm") and not prm.get("arm"):
            prm["arm"] = cmd["arm"]
        for v in prm_raw.values():           # remember which ids this caller uses, so later facts come back in its vocabulary
            if isinstance(v, str) and canon(v) != v:
                CALLER_IDS[canon(v)] = v
        if sk not in H:
            srv.reply(ep, cmd, False, "unknown primitive %s; this executor offers %s" % (sk, sorted(H))); continue
        ep.chain_stage = "%s %s" % (sk, prm.get("entity") or prm.get("target") or ""); ep.phase = sk; _plog("primitive " + sk, ep, params=prm)
        _LEDGER = {}; n_ev = len(_CUPEST.events) if _CUPEST else 0; n_sw = len(getattr(ep, "slow_swings", None) or []); n_td = len(getattr(ep, "track_diags", None) or []); n_sp = len(_SLIDE_PAD_LOG)
        tg0_ = getattr(ep, "tilt_guard", None)
        if tg0_ is not None and getattr(ep, "_tilt_limit_orig", None) is not None:     # fixBuild3ak: restore the guard limit once the cup is upright again
            try:
                if float(success.tilt_deg(_tilt_pose(ep)["quat"])) < float(ep._tilt_limit_orig):
                    tg0_.limit = float(ep._tilt_limit_orig); ep._tilt_limit_orig = None
            except Exception:
                pass
        ep.tilt_retrace = None
        try:
            ok, why, extra = H[sk](prm)
        except Exception as ex:
            ok, why, extra = False, "%s: %s" % (type(ex).__name__, str(ex)[:300]), {"traceback": traceback.format_exc()[-1500:]}
            if isinstance(ex, HS.TiltAbort):
                # fixBuild3ak (agentic run 14): a tilt abort fails this skill, not the station. The cup stays held (retraced to the
                # motion start when possible) and its measured tilt is reported; if it is still over the limit, the guard limit is raised
                # to 3 deg above the current tilt so idle stepping cannot end the episode, and restored once the cup is upright again.
                ta_ = {"retrace": getattr(ep, "tilt_retrace", None), "held": None if _CUPEST is None else _CUPEST.held}
                try:
                    tn_ = float(success.tilt_deg(_tilt_pose(ep)["quat"])); ta_["tilt_now_deg"] = round(tn_, 2)
                    gl_ = getattr(ep, "tilt_guard", None)
                    if gl_ is not None and tn_ >= float(gl_.limit):
                        ep._tilt_limit_orig = float(gl_.limit) if getattr(ep, "_tilt_limit_orig", None) is None else ep._tilt_limit_orig
                        gl_.limit = tn_ + 3.0; ta_["guard_limit_raised_to_deg"] = round(gl_.limit, 2)
                    if _CUPEST is not None and _CUPEST.held is not None:
                        ta_["cup_pose_estimate"] = {"pos": [round(float(v), 4) for v in _tilt_pose(ep)["pos"]], "source": "joint FK times the in-hand offset"}
                except Exception as e_t:
                    ta_["tilt_now_error"] = str(e_t)[:160]
                extra["measured"] = dict(extra.get("measured") or {}, tilt_abort=ta_)
            if sk == "pick" and getattr(ep, "grasp_diag", None) is not None:
                # confirm-after run 1: a TrackingError in the insert dropped grasp_diag (approach plans, staging, checks) from the receipt
                extra["measured"] = {"grasp_diag": ep.grasp_diag, "grasp_diag_note": "pick ended in an exception; grasp_diag as far as it got"}
        if ok and sk == "place" and canon(prm.get("target")) == "serving_tray" and _fx("return_home_after_tray", 1):
            # returnHomeFix: the cup is on the tray (this result stands as reported); the arm that released it now returns to its
            # station-start joint pose. Homing is reported separately (return_home) and never changes or undoes the place outcome.
            ms_ = extra.get("measured") or {}; s_ = ms_.get("arm") or ms_.get("held_by") or prm.get("arm") or "right"
            try:
                rh_ = arm_home(s_, "after place(%s, serving_tray) released the cup" % (prm.get("entity") or prm.get("object") or "cup"))
            except Exception as e_h:
                away[s_] = True
                rh_ = {"arm": s_, "ok": False, "failure": "return home raised %s: %s" % (type(e_h).__name__, str(e_h)[:200]), "home_source": HOME_SRC}
            extra = dict(extra, return_home=rh_)
            if rh_.get("ok") is False:
                extra["homing_incomplete"] = {"arm": s_, "why": rh_.get("failure"), "final_joint_err_deg": rh_.get("final_joint_err_deg"),
                                              "note": "placement outcome unchanged; the arm is NOT at its start pose"}
                extra["facts"] = list(extra.get("facts") or []) + [
                    {"s": "xarm7_bimanual", "p": "arm_not_home", "o": s_, "arm": s_,
                     "source": "joint state after the checked return home: %s (max joint error %s deg)" % (rh_.get("failure"), rh_.get("final_joint_err_deg"))}]
        fbs = list(_LEDGER.values()); _LEDGER = None
        for f_ in fbs:
            k_ = (f_["id"], f_["where"]); all_fb[k_] = dict(all_fb.get(k_, dict(f_, count=0)), count=all_fb.get(k_, {"count": 0})["count"] + f_["count"])
        extra = dict(extra, fallbacks=fbs, cup_size_source=SIZE["source"], held=None if _CUPEST is None else _CUPEST.held,
                     slow_swings=list(getattr(ep, "slow_swings", None) or [])[n_sw:], tracking_diag=list(getattr(ep, "track_diags", None) or [])[n_td:])
        if len(_SLIDE_PAD_LOG) > n_sp:          # fixBuild3m disclosure: reduced held-cup margins were used in this call's slide-out planning
            extra["slide_out_padding"] = {"planning_calls": len(_SLIDE_PAD_LOG) - n_sp, "boxes": sorted({b for t in _SLIDE_PAD_LOG[n_sp:] for b in t}),
                                          "held_cup_pad_mm": {"machine_base_plinth": round(float(_fx("slide_plinth_pad_m", SLIDE_PLINTH_PAD_M)) * 1e3, 1),
                                                              "machine_machine_body": round(float(_fx("slide_body_pad_m", SLIDE_BODY_PAD_M)) * 1e3, 1)},
                                          "gripper_pad_mm": round(PLANNER_PAD_M * 1e3, 1), "other_boxes_pad_mm": round(PLANNER_PAD_M * 1e3, 1),
                                          "scope": "slide out of the brew head only; a planning margin that applies to the real robot too",
                                          "note": "cuRobo pads per box, so in those calls the arm links also see these two boxes at the reduced margin; the gate keeps the gripper at the full margin; unpadded overlap is still refused"}
        if "facts" in extra:
            extra["facts"] = callers_ids(extra["facts"], prm_raw)
        if _CUPEST is not None and len(_CUPEST.events) > n_ev:
            extra["cup_estimate_events"] = _CUPEST.events[n_ev:]
        srv.reply(ep, cmd, ok, why, **extra)
    return done(bool(srv.log), None if srv.log else "no primitive calls before STOP")

def _look(eye, target):
    """USD camera transform (camera looks down -z, +y up) at eye towards target, station frame."""
    from pxr import Gf
    eye = np.asarray(eye, float) + ENV_OFFSET; z = eye - (np.asarray(target, float) + ENV_OFFSET); z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    return Gf.Matrix4d(*x, 0, *y, 0, *z, 0, *eye, 1)


def _tag_preview(out, sc):
    """Preview of the fiducial layout: every rig's documented-model frame (rgb, depth, K, T_world_cam) + scene truth for
    offline detection checks, and two viewport shots (wide, machine close-up). Visual check only; nothing is recorded."""
    from crossbot.perception import fiducials as FID
    import omni.kit.app
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
    out.mkdir(parents=True, exist_ok=True)
    rec = {"truth": {str(k): v.tolist() for k, v in FID.truth(geo, sc).items()}, "machine": geo["machine"], "top": geo["top"],
           "fixtures": sc.get("fixtures"), "placed": sc.get("fiducials")}
    for n, rg in rigs.items():
        r = None
        for _ in range(40):          # sensors need a few rendered frames before the annotators return data
            RenderingManager.render(); r = rg.read()
            if r is not None:
                break
            app.update()
        if r is None:
            raise RuntimeError(f"rig {n}: no frame after 40 renders")
        Kc = RIG_K["color"]       # colour camera: intrinsics and pose of <rig>/color (15 mm from the rig origin), aligned depth
        np.savez_compressed(out / f"{n}.npz", rgb=r["rgb"], depth_mm=r.get("aligned_mm", r.get("depth_mm")),
                            K=np.array([[Kc["fx"], 0, Kc["cx"]], [0, Kc["fy"], Kc["cy"]], [0, 0, 1.0]]), T_world_cam=T_of(f"{rg.path}/color", True))
    (out / "scene.json").write_text(json.dumps(rec, default=list))
    m = geo["machine"]; f = np.array([math.cos(math.radians(m["facing"])), math.sin(math.radians(m["facing"])), 0.0])
    top = np.array([m["pos"][0], m["pos"][1], geo["top"] + m["dims"][2]])
    shots = {"overview": (top + f * 1.25 + np.array([0.35, 0.0, 0.75]), np.array([m["pos"][0] + f[0] * 0.45, m["pos"][1] + f[1] * 0.45, geo["top"]])),
             "machine_closeup": (top + f * 0.42 + np.array([0.0, 0.0, 0.30]), top + f * 0.08)}
    from pxr import UsdGeom, Gf
    vp = get_active_viewport()
    for name, (eye, tgt) in shots.items():
        cam = UsdGeom.Camera.Define(stage, f"/World/TagPreview_{name}"); cam.CreateFocalLengthAttr(18.0); cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))   # default near clip is 1 m
        xf = UsdGeom.Xformable(cam); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(_look(eye, tgt))
        vp.camera_path = cam.GetPath().pathString
        for _ in range(30):
            app.update()
        capture_viewport_to_file(vp, str(out / f"{name}.png"))
        for _ in range(30):
            app.update()
    print("TAG_PREVIEW", json.dumps({"out": str(out), "placed": [t["id"] for t in (sc.get("fiducials") or [])]}), flush=True)


def _main():
    summary = []
    for job in jobs:
        for att in range(a.max_attempts):
            j = config.Job(job.task, job.variant, job.index, job.split, attempt=att)
            from crossbot.datagen import multitable as _MT
            with _MT.mirrored_lid_regions(geo):
                sc = S.sample(j)
            if "error" in sc:
                summary.append({"episode": j.name, "ok": False, "failure": "sampler: " + sc["error"], "recorded": False}); continue
            if a.open_cup:      # lid parked (Dhruv 14:39 PT): no staged lid in the scene
                sc["objects"] = [o_ for o_ in sc["objects"] if o_.get("role") != "lid"]; sc.pop("lid", None); sc["open_cup"] = True
            if j.variant == "make_coffee" and sc["objects"] and (sc["objects"][0].get("asset") or {}).get("part") == "cup" and not a.fill:
                from crossbot.datagen import objects as OBJ
                OBJ.set_fill(sc["objects"][0], "dynamic")      # starts empty, fills while the machine brews (Episode.update_brew_fill)
            if a.fill:
                from crossbot.datagen import objects as OBJ
                for o_ in sc["objects"]:
                    if (o_.get("asset") or {}).get("part") == "cup" and o_["role"] == "target":
                        OBJ.set_fill(o_, a.fill)
            tl.stop(); app.update()
            from crossbot.datagen import spawn_height as SH_
            try:      # collider-derived under-spout cup reset height (reset only); CROSSBOT_SPAWN_HEIGHT=legacy keeps the spec height
                shr = SH_.apply_under_spout_spawn(sc, T.stage, T.machine_path, geo["machine"]["features"]["cup_place"])
            except Exception as e:
                shr = {"ok": False, "reason": "exception: " + repr(e)}; sc["spawn_height"] = shr
            if shr is not None and not shr.get("ok", False):
                summary.append({"episode": j.name, "ok": False, "failure": "invalid_reset: spawn_height " + str(shr.get("reason")), "invalid_reset": True,
                                "recorded": False, "spawn_height": shr}); continue
            T.reset(sc, {n: rg.path for n, rg in rigs.items()}, rig_nominal)
            if FIDUCIALS:       # visual-only stickers (no physics); rebuilt every reset because reset() clears the task path
                from crossbot.perception import fiducials as FID
                _tr = (sc.get("fixtures") or {}).get("tray") or {}
                sc["fiducials"] = FID.add_tags(T.stage, T.task_path + "/fiducials", geo, sc, ROOT / "assets" / "fiducials",
                                               parent_prims={"tray": T.task_path + "/tray"} if _tr.get("model") == "g1_flat_tray" else None)
            tl.play(); app.update(); app.update()
            meta = episode_meta(j, att, sc)
            if sc.get("spawn_height") is not None:
                meta["spawn_height"] = sc["spawn_height"]
            from crossbot.datagen import tray_support as _TS
            meta["tray_support"] = _TS.mode()
            ep_name = j.name + (f"__{a.diagnostic}" if a.diagnostic else "") + (f"_{a.fill}" if a.fill else "") + ("__open" if a.open_cup else "")
            w = None if a.no_record else EpisodeWriter(str(OUT), ep_name, meta)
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
            if TAG_PREVIEW:
                _tag_preview(Path(TAG_PREVIEW) / j.name, sc)
                summary.append({"episode": j.name, "ok": None, "preview": True, "recorded": False}); break
            t0 = time.time()
            try:
                res = run_expert(ep)
            except Exception as e:
                res = {"ok": False, "failure": "exception: " + repr(e), "trace": traceback.format_exc()[-1500:]}
            res.update({"episode": j.name, "attempt": att, "sim_s": round(ep.k / PHYS_HZ, 2), "wall_s": round(time.time() - t0, 1), "frames": len(ep.track), "recorded": w is not None})
            res["held_cup_accel"] = ep.accel.summary()        # spill proxy valid only if the measured peak stays within its budget
            if w is not None:
                extra_man = {"serving": ep.serving} if ep.lid_path else None
                if ep.lid_path and ep.serving is None:     # lid stage not reached or failed before release: explicit failure record
                    extra_man = {"serving": LIDM.serving_manifest(False, {"reached_release": False, "lid_state": ep.lid_state})}
                man = w.close("success" if res["ok"] else "failure", success=res["ok"], failure_mode=res.get("failure"), notes=json.dumps({k: v for k, v in res.items() if k != "trace"}, default=str)[:2000],
                              extra_manifest=extra_man)
                res["bytes"] = man["total_bytes"]
            print("EPISODE", json.dumps(res, default=str)[:1500], flush=True); summary.append(res)
            if res["ok"]:
                break
    (OUT / f"summary_{a.task}_{a.variant.replace(',', '+')}_{a.indices}{'_' + a.diagnostic if a.diagnostic else ''}{'_' + a.fill if a.fill else ''}.json").write_text(json.dumps(summary, indent=1, default=str))
    print("COLLECT_DONE", json.dumps({"attempts": len(summary), "ok": sum(1 for s in summary if s.get("ok"))}), flush=True)
    tl.stop(); app.close() if False else os._exit(0)


if not MULTI:
    _main()
