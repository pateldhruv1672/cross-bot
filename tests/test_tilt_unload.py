"""servo_tilt: fingertip-first, orientation-locked unload path (tray.tilt_*), IK guard, and a replay of the recorded
dev26 seed-0 left start state (the tight case of the offline option-1 analysis). Evaluation-only data."""
import json
import math
import os

import numpy as np
import pytest

from crossbot.robots.g1 import release_plan as RP
from crossbot.robots.g1 import tray as TR
from crossbot.robots.g1.ik import ArmIK, rot_log
from crossbot.robots.g1.tray import FLAT_TRAY

FIX = os.path.join(os.path.dirname(__file__), "data", "g1_unload_seed0_left_dev26.json")


def test_tilt_angle_profile():
    assert TR.tilt_angle_deg(0) == 0.0
    assert TR.tilt_angle_deg(6) == pytest.approx(2.4)
    assert TR.tilt_angle_deg(15) == pytest.approx(2.4 + 9 * 1.2)
    assert TR.tilt_angle_deg(-3) == 0.0


def test_tilt_axis_lowers_points_along_the_fingers():
    f = np.array([0.9, -0.45]); a = TR.tilt_axis(f)
    assert abs(a[2]) < 1e-12 and np.linalg.norm(a) == pytest.approx(1.0)
    W0 = np.eye(4)
    W = TR.tilt_unload_target(W0, 0.010, a)
    tip0 = np.r_[0.15 * f / np.linalg.norm(f), 0.0]
    tip = W[:3, :3] @ tip0 + W[:3, 3]
    assert W[2, 3] == pytest.approx(-0.010)                       # wrist goes down by the travel
    assert tip[2] < -0.010 - 0.15 * np.sin(np.radians(TR.tilt_angle_deg(10))) * 0.99   # fingertips go down faster
    back = W[:3, :3] @ (-tip0) + W[:3, 3]
    assert back[2] > -0.010                                       # points behind the wrist rise (checked by clearance)
    ang = np.degrees(np.linalg.norm(rot_log(W[:3, :3])))
    assert ang == pytest.approx(TR.tilt_angle_deg(10), abs=1e-9)
    with pytest.raises(ValueError):
        TR.tilt_axis([0.0, 0.0])
    with pytest.raises(ValueError):
        TR.tilt_axis([np.nan, 1.0])


def test_tilt_target_zero_travel_is_start_pose():
    W0 = np.eye(4); W0[:3, 3] = [0.1, 0.2, -0.02]
    assert np.allclose(TR.tilt_unload_target(W0, 0.0, TR.tilt_axis([1, 0])), W0)


LO, HI = -np.ones(7), np.ones(7)
OK = {"pos_err": 0.0005, "rot_err": np.radians(0.1)}


@pytest.mark.parametrize("info,qn,needle", [
    ({"pos_err": 0.0021, "rot_err": 0.0}, np.zeros(7), "position"),
    ({"pos_err": 0.0, "rot_err": np.radians(0.51)}, np.zeros(7), "orientation"),
    (OK, np.r_[0.051, np.zeros(6)], "jump"),
    (OK, np.r_[0.99, np.zeros(6)], None),                         # q_prev chosen next to it below
    ({"pos_err": float("nan"), "rot_err": 0.0}, np.zeros(7), "non-finite"),
    ({"rot_err": 0.0}, np.zeros(7), "missing"),
])
def test_tilt_ik_guard_aborts(info, qn, needle):
    qp = np.zeros(7) if needle != None else np.r_[0.985, np.zeros(6)]
    why = TR.tilt_ik_guard(info, qp, qn, LO, HI)
    if needle is None:
        assert why is not None and "joint-limit margin" in why
    else:
        assert why is not None and needle in why


def test_tilt_ik_guard_passes_good_step():
    assert TR.tilt_ik_guard(OK, np.zeros(7), np.full(7, 0.01), LO, HI) is None


# ---- replay of the recorded dev26 seed-0 left start state ----
FLOOR = [b for b in RP.tray_boxes(FLAT_TRAY) if b.name == "tray_floor"][0]
KP = np.array([100, 100, 40, 40, 20, 20, 20.0])


def _pts(q, Ttt):
    return RP.collision_points("left", q, {}, np.linalg.inv(Ttt))


def _replay(fx, s, dmax_mm=20.0):
    """Quasi-static one-sided spring at the fingertip contact (offline option-1 model), driven by the IMPLEMENTED
    tray.tilt_unload_target + full-pose IK + tray.tilt_ik_guard. Returns (separation travel or None, guard reason)."""
    Ttt = np.array(fx["T_torso_tray"]); qa0 = np.array(fx["q_act0"]); qc0 = np.array(fx["per_s"][str(s)]["q_cmd0"]); F0 = fx["F0"]
    ik = ArmIK("left")
    Pa = _pts(qa0, Ttt)
    mask = (np.abs(Pa[:, 0]) <= FLAT_TRAY.depth_x / 2 + 0.005) & (np.abs(Pa[:, 1]) <= FLAT_TRAY.length_y / 2 + 0.005)
    z = Pa[:, 2].copy(); z[~mask] = -np.inf; i0 = int(np.argmax(z)); gap = z[i0] - Pa[:, 2]
    g = np.zeros(7); eps = 1e-5
    for j in range(7):
        q1 = qa0.copy(); q1[j] += eps; g[j] = (_pts(q1, Ttt)[i0, 2] - Pa[i0, 2]) / eps
    c0 = s * float(g @ (g / KP))
    Pc0 = _pts(qc0, Ttt)
    W0 = np.linalg.inv(Ttt) @ ik.fk(qc0); axis = TR.tilt_axis(fx["finger_dir"])
    q = qc0.copy(); sep = None
    for d_mm in np.arange(0.0, dmax_mm + 1e-9, 0.5):
        Wt = Ttt @ TR.tilt_unload_target(W0, d_mm / 1000.0, axis)
        qn, info = ik.solve(Wt, q0=q, iters=200, rot_weight=2.0)
        why = TR.tilt_ik_guard(info, q, qn, ik.lo, ik.hi)
        if why is not None:
            return sep, f"{why} at {d_mm} mm"
        q = qn
        u = c0 * F0 - gap - (Pc0[:, 2] - _pts(q, Ttt)[:, 2]); u[~mask] = -np.inf
        F = max(0.0, float(u.max()) / c0)
        if sep is None and F <= 0.5:
            sep = float(d_mm)
        if sep is not None and d_mm >= sep + 3.0:
            break
    return sep, None


@pytest.fixture(scope="module")
def fx():
    return json.load(open(FIX))


def test_seed0_left_replay_separates_within_15mm_central_and_upper_band(fx):
    for s, bound in ((1.6, 13.5), (1.8, 15.0)):
        sep, why = _replay(fx, s)
        assert why is None, why                                   # IK guard holds to separation + 3 mm
        assert sep is not None and sep <= bound, (s, sep)


def test_seed0_left_replay_stress_case_is_tight(fx):
    # documented limit of the prediction: under the s=2.2 stress compliance the tight case needs > 15 mm
    sep, why = _replay(fx, 2.2)
    assert why is None, why
    assert sep is None or sep > 15.0, sep



# ---- dev28: IK step capping (servo_tilt) and the measured step-back ----
def test_cap_joint_step():
    q, c = TR.cap_joint_step(np.zeros(7), np.full(7, 0.01), 0.02)
    assert not c and np.allclose(q, 0.01)
    q, c = TR.cap_joint_step(np.zeros(7), np.r_[0.1, 0.05, np.zeros(5)], 0.02)
    assert c and q[0] == pytest.approx(0.02) and q[1] == pytest.approx(0.01)       # direction preserved
    with pytest.raises(ValueError):
        TR.cap_joint_step(np.zeros(7), np.r_[np.nan, np.zeros(6)])


def test_pose_error_and_capped_step_is_guarded():
    T = np.eye(4); T2 = np.eye(4); T2[:3, 3] = [0.003, 0, 0]
    e = TR.pose_error(T, T2)
    assert e["pos_err"] == pytest.approx(0.003) and e["rot_err"] == pytest.approx(0.0)
    # a capped step that leaves 3 mm of pose error must be refused by the unchanged guard
    assert "position" in TR.tilt_ik_guard(e, np.zeros(7), np.full(7, 0.01), -np.ones(7), np.ones(7))


def _seed1_replay(fx, cap, draws=6):
    """Replay the recorded dev27 seed-1 left servo ticks (torso-tray motion included) with the IMPLEMENTED tilt path,
    perturbing the reconstructed start (0.01 rad joints, 0.3 deg / 1 mm torso-tray) as in the offline Monte Carlo."""
    from crossbot.robots.g1.ik import axis_angle
    ik = ArmIK("left"); rng = np.random.default_rng(27)
    seq, Ts = fx["seq"], [np.array(T) for T in fx["T_torso_tray"]]; axis = TR.tilt_axis(fx["finger_dir"])
    qc0 = np.array(fx["q_cmd0"]); res = []
    for k in range(draws):
        dq0 = rng.normal(0, 0.01, 7) if k else np.zeros(7)
        dR = axis_angle(rng.normal(size=3), np.radians(rng.normal(0, 0.3))) if k else np.eye(3)
        dp = rng.normal(0, 0.001, 3) if k else np.zeros(3)
        Toff = np.eye(4); Toff[:3, :3] = dR; Toff[:3, 3] = dp
        q = np.clip(qc0 + dq0, ik.lo, ik.hi); W0 = np.linalg.inv(Toff @ Ts[0]) @ ik.fk(q); jm = 0.0; why = None
        for (t, d), T in zip(seq, Ts):
            Wt = (Toff @ T) @ TR.tilt_unload_target(W0, d, axis)
            qn, info = ik.solve(Wt, q0=q, iters=200, rot_weight=2.0)
            if cap:
                qn, c = TR.cap_joint_step(q, qn, cap)
                if c:
                    info = TR.pose_error(Wt, ik.fk(qn))
            why = why or TR.tilt_ik_guard(info, q, qn, ik.lo, ik.hi)
            jm = max(jm, float(np.max(np.abs(qn - q)))); q = qn
        res.append((jm, why))
    return res


def test_seed1_left_dev27_replay_capped_stays_inside_guard():
    fx = json.load(open(os.path.join(os.path.dirname(__file__), "data", "g1_unload_seed1_left_dev27.json")))
    for jm, why in _seed1_replay(fx, TR.TILT_STEP_CAP_RAD):
        assert why is None, why
        assert jm <= TR.TILT_STEP_CAP_RAD + 1e-9


def test_retreat_progress_and_decision():
    along, lat = TR.retreat_progress([1.0, 2.0], [-1.0, 0.0], [0.7, 2.01])
    assert along == pytest.approx(0.30) and lat == pytest.approx(0.01)
    ok = {"left": np.zeros(3), "right": np.zeros(3)}
    assert TR.retreat_decision(0.10, 2.0, ok, 0.0) == "continue"
    assert TR.retreat_decision(0.30, 5.0, ok, 0.0) == "done"
    touch = {"left": np.array([0, 0, 1.2]), "right": np.zeros(3)}
    assert "hand contact" in TR.retreat_decision(0.31, 5.0, touch, 0.0)      # never continue (or finish) on contact
    assert "tray moved" in TR.retreat_decision(0.10, 2.0, ok, 0.0051)
    assert "timeout" in TR.retreat_decision(0.20, 12.1, ok, 0.0)
    assert "missing contact" in TR.retreat_decision(0.10, 2.0, None, 0.0)
    assert "non-finite" in TR.retreat_decision(float("nan"), 2.0, ok, 0.0)
    assert TR.retreat_decision(0.25, 3.0, ok, 0.0, dict(TR.RETREAT_LIMITS, target_m=0.25)) == "done"



# ---- dev29: margin as a torso-frame translation; stillness gate before the place ----
def test_margin_translation_target():
    T = np.eye(4); T[:3, :3] = TR._axis_rot([0, 1, 0], 0.3); T[:3, 3] = [0.3, 0.2, -0.1]
    z = np.array([0.0, 0.02, 0.9998])
    W = TR.margin_translation_target(T, 2 * z, 0.009, 0.006)
    assert np.allclose(W[:3, :3], T[:3, :3])                                # orientation held in the torso frame
    assert np.allclose(W[:3, 3], T[:3, 3] - z / np.linalg.norm(z) * 0.003)  # 3 mm down the measured tray -z
    assert np.allclose(TR.margin_translation_target(T, z, 0.005, 0.006), T)  # never moves up before the clear
    with pytest.raises(ValueError):
        TR.margin_translation_target(T, [0, 0, 0], 0.01, 0.0)
    with pytest.raises(ValueError):
        TR.margin_translation_target(T, z, float("nan"), 0.0)


def test_stillness_gate():
    g = TR.StillnessGate(0.0)
    assert g.step(0.2, [0.0, 0.0]) == "wait"            # before min_s
    assert g.step(1.0, [0.0, 0.0]) == "wait"
    assert g.step(1.6, [0.0, 0.0]) == "ready"           # still since 0.2 s, >= 1.5 s after the stop
    g = TR.StillnessGate(0.0)
    for t in np.arange(0.0, 2.0, 0.02):
        g.step(t, [0.0, 0.0])
    assert g.step(2.0, [0.02, 0.0]) == "wait"           # a sway spike resets the hold
    assert g.step(2.3, [0.0, 0.01]) == "wait"
    assert g.step(2.84, [0.0, 0.01]) == "ready"
    g = TR.StillnessGate(0.0)
    g.step(1.0, [0.0, 0.0]); assert g.step(1.6, [np.nan, 0.0]) == "wait"   # missing data never counts as still
    g = TR.StillnessGate(0.0)
    assert g.step(6.1, [0.05, 0.0]) == "timeout"
    assert TR.StillnessGate(0.0).step(0.5, None) == "wait"


def _dev28_seed1_draws(fx, mode, draws=30, scale=1.0):
    """dev28 seed-1 left servo ticks with the recorded torso-tray motion; draws perturb the reconstructed start
    (0.01 rad, 0.3 deg, 1 mm) and add a linear torso-tray rotation drift (0.3 deg) as in the offline Monte Carlo
    (tools/g1_dev28_mc.py, rng 28). mode 'tray' = dev28 path, 'torso' = dev29 margin. Returns abort reasons."""
    from crossbot.robots.g1.ik import axis_angle
    ik = ArmIK("left"); rng = np.random.default_rng(28)
    seq, Ts = fx["seq"], [np.array(T) for T in fx["T_torso_tray"]]; axis = TR.tilt_axis(fx["finger_dir"]); nT = len(seq)
    qc0 = np.array(fx["q_cmd0"]); out = []
    for j in range(draws):
        nom = j == 0
        dq0 = np.zeros(7) if nom else rng.normal(0, 0.01 * scale, 7)
        dR = np.eye(3) if nom else axis_angle(rng.normal(size=3), np.radians(rng.normal(0, 0.3 * scale)))
        dp = np.zeros(3) if nom else rng.normal(0, 0.001 * scale, 3)
        da = rng.normal(size=3); dd = 0.0 if nom else rng.normal(0, 0.3 * scale)
        Toff = np.eye(4); Toff[:3, :3] = dR; Toff[:3, 3] = dp
        q = np.clip(qc0 + dq0, ik.lo, ik.hi); W0 = np.linalg.inv(Toff @ Ts[0]) @ ik.fk(q); why = None; Tc = None
        for i, ((t, d), T) in enumerate(zip(seq, Ts)):
            Td = np.eye(4); Td[:3, :3] = axis_angle(da, np.radians(dd * i / max(1, nT - 1))); Tt = Toff @ T @ Td
            if mode == "torso" and t >= fx["clear_t"]:
                if Tc is None:
                    Tc, dc = ik.fk(q), d
                Wt = TR.margin_translation_target(Tc, Tt[:3, 2], d, dc)
            else:
                Wt = Tt @ TR.tilt_unload_target(W0, d, axis)
            qn, info = ik.solve(Wt, q0=q, iters=200, rot_weight=2.0)
            qn, c = TR.cap_joint_step(q, qn)
            if c:
                info = TR.pose_error(Wt, ik.fk(qn))
            why = TR.tilt_ik_guard(info, q, qn, ik.lo, ik.hi)
            if why:
                break
            q = qn
        out.append(why)
    return out


def test_dev28_seed1_perturbations_reproduce_failure_and_torso_margin_holds():
    fx = json.load(open(os.path.join(os.path.dirname(__file__), "data", "g1_unload_seed1_left_dev28.json")))
    tray = _dev28_seed1_draws(fx, "tray")
    assert sum(w is not None for w in tray) >= 1                          # the set reproduces the dev28 abort
    assert any("orientation" in w for w in tray if w)
    assert all(w is None for w in _dev28_seed1_draws(fx, "torso"))      # dev29 margin: no guard abort



# ---- dev30: per-robot foot trace ----
def test_foot_motion():
    s = [{"left": [0, 0, 0.05], "right": [0, 0.2, 0.05]},
         {"left": [0.003, 0.004, 0.051], "right": [0, 0.2, 0.049]},
         {"left": [0.001, 0, 0.05], "right": [0.0, 0.2015, 0.05]}]
    m = TR.foot_motion(s)
    assert m["left"]["slip_m"] == pytest.approx(0.005) and m["left"]["lift_m"] == pytest.approx(0.001)
    assert m["right"]["lift_m"] == 0.0 and m["right"]["slip_m"] == pytest.approx(0.0015)
    assert m["slip_m"] == pytest.approx(0.005) and m["lift_m"] == pytest.approx(0.001)
    with pytest.raises(ValueError):
        TR.foot_motion([])
    with pytest.raises(ValueError):
        TR.foot_motion([{"left": [0, 0, 0]}])
    with pytest.raises(ValueError):
        TR.foot_motion([{"left": [0, 0, np.nan], "right": [0, 0, 0]}])
    with pytest.raises(ValueError):
        TR.foot_motion([None])


def test_tray_sim_logs_feet_for_every_robot():
    src = open(os.path.join(os.path.dirname(__file__), "..", "crossbot", "robots", "g1", "tray_sim.py")).read()
    i = src.index("def log(")
    body = src[i:src.index("\ndef ", i + 1)]
    assert 'rec["feet"]' in body and "ankle_roll_link" in body
    # logged before any phase gate, i.e. for every robot on every tick
    assert body.index('rec["feet"]') < body.index('if e["phase"] not in')



# ---- dev31: staged insertion and the pre-lift grasp check ----
def test_staged_insertion_offsets_stay_low_while_outboard():
    P = TR.staged_insertion_offsets(0.02, 0.018, 0.01, n=10)
    assert len(P) == 20 and np.allclose(P[-1], [0, 0, 0.01])
    for p in P:
        if p[1] > 1e-9:                 # still outboard: never above the low height
            assert p[2] == pytest.approx(-0.018)
    ys = [p[1] for p in P[:10]]; zs = [p[2] for p in P[10:]]
    assert all(a >= b for a, b in zip(ys, ys[1:])) and all(a <= b for a, b in zip(zs, zs[1:]))
    with pytest.raises(ValueError):
        TR.staged_insertion_offsets(0.02, 0.0, 0.01)


ENV_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "g1", "grasp_envelope.json")


def test_grasp_envelope_separates_training_clusters():
    env = json.load(open(ENV_PATH))
    good = {"left": [-0.1510, 0.2700, -0.0150], "right": [-0.1504, -0.2685, -0.0163]}   # train_fix31b seed 2
    bad = {"left": [-0.1611, 0.2816, -0.0090], "right": [-0.1570, -0.2616, -0.0190]}    # train_fix31b seed 0 (high-yaw branch)
    F = {"left": [0, 0, 10.0], "right": [0, 0, 2.0]}
    assert TR.grasp_check(good, F, env) == (True, [])
    ok, why = TR.grasp_check(bad, F, env)
    assert not ok and any("left wrist y" in w for w in why)
    assert "held-out" in env["source"] and "8-14" in env["source"]


def test_grasp_check_fails_closed():
    env = json.load(open(ENV_PATH))
    good = {"left": [-0.1510, 0.2700, -0.0150], "right": [-0.1504, -0.2685, -0.0163]}
    assert not TR.grasp_check(good, {}, env)[0]                                   # no contact data
    assert not TR.grasp_check(good, {"left": [0, 0, 10.0], "right": [0, 0, 0.2]}, env)[0]   # right not touching
    assert not TR.grasp_check({"left": [np.nan, 0, 0], "right": good["right"]}, {"left": [0, 0, 5], "right": [0, 0, 5]}, env)[0]
    assert not TR.grasp_check({"right": good["right"]}, {"left": [0, 0, 5], "right": [0, 0, 5]}, env)[0]


def test_tray_sim_never_lifts_a_refused_grasp():
    src = open(os.path.join(os.path.dirname(__file__), "..", "crossbot", "robots", "g1", "tray_sim.py")).read()
    i = src.index("ok_g, why_g = TR.grasp_check(")
    blk = src[i:i + 1200]
    assert 'e["phase"], e["t_ph"] = "grasp_refused", t' in blk
    j = src.index('elif ph == "grasp_refused":\n            # safe hold')
    assert "lift" not in src[j:j + 400].split("elif")[0].replace("no lift", "")



def test_old_joint_mode_bad_cluster_is_refused_too():
    env = json.load(open(ENV_PATH))
    bad_v1 = {"left": [-0.1563, 0.2883, -0.0142], "right": [-0.1545, -0.2876, -0.0159]}   # train_diag31a seed 15
    assert not TR.grasp_check(bad_v1, {"left": [0, 0, 10.0], "right": [0, 0, 10.0]}, env)[0]


def test_staged_planner_restricts_the_ik_branch():
    src = open(os.path.join(os.path.dirname(__file__), "..", "crossbot", "robots", "g1", "tray_sim.py")).read()
    assert "BRANCH_MAX_SHOULDER_YAW = 0.8" in src
    assert "max(abs(float(c_[1][2])), abs(float(c_[2][2]))) > BRANCH_MAX_SHOULDER_YAW" in src     # pre and grasp
    assert "max(abs(float(q_[2])) for q_ in path) <= BRANCH_MAX_SHOULDER_YAW" in src               # whole path
    assert 'e["wp_place"] = plan_grasp(e, T_place, ctrl)' in src                                    # place is not staged



def test_staged_options_keep_fingertips_below_the_floor():
    import re
    src = open(os.path.join(os.path.dirname(__file__), "..", "crossbot", "robots", "g1", "tray_sim.py")).read()
    line = [l for l in src.splitlines() if l.startswith("STAGED_OPTIONS = ")][0]
    opts = [(float(a), float(b)) for a, b in re.findall(r"\((0\.\d+), (0\.\d+)\)", line)]
    assert len(opts) == 3 and "args.staged_down" in line          # nominal (0.020, --staged-down=0.018) + 3 fallbacks
    # nominal fingertips are 1-3 mm under the floor underside; every option keeps them >= 10 mm below while moving in
    for out_m, down_m in opts + [(0.020, 0.018)]:
        assert 0.0 <= out_m <= 0.02 and down_m >= 0.012



# ---- dev32-prep: spawn validity, visual-physics strip, place stop offset ----
def _T(p=(0.0, 0.0, 0.784), yaw=0.0):
    T = np.eye(4); c, s = math.cos(yaw), math.sin(yaw)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; T[:3, 3] = p
    return T


CUPS0 = [[0.08, 0.10, 0.0585], [-0.08, 0.10, 0.0585], [0.08, -0.10, 0.042], [-0.08, -0.10, 0.042]]


def _cups_world(Tt, d=(0, 0, 0)):
    out = []
    for p in CUPS0:
        Tc = np.eye(4); Tc[:3, 3] = (Tt @ np.r_[np.add(p, d), 1.0])[:3]
        out.append(Tc)
    return out


def test_spawn_validity_accepts_a_settled_scene():
    A = _T(yaw=0.02); B = A.copy(); B[2, 3] -= 0.0004
    ok, why = TR.spawn_validity(A, B, CUPS0, _cups_world(B, (0, 0, -0.001)))
    assert ok and why == []


def test_spawn_validity_refuses_ejection_and_bad_data():
    A = _T()
    B = A.copy(); B[2, 3] += 0.012                       # dev31 seed 8: tray 12 mm above spawn at the first tick
    assert not TR.spawn_validity(A, B, CUPS0, _cups_world(B))[0]
    B = A.copy(); B[0, 3] += 0.003
    ok, why = TR.spawn_validity(A, B, CUPS0, _cups_world(B))
    assert not ok and "horizontally" in why[0]
    assert not TR.spawn_validity(A, A, CUPS0, _cups_world(A, (0.004, 0, 0)))[0]          # a cup slid 4 mm
    tilted = _cups_world(A); R = np.array([[1, 0, 0], [0, math.cos(0.2), -math.sin(0.2)], [0, math.sin(0.2), math.cos(0.2)]])
    tilted[0][:3, :3] = R
    assert not TR.spawn_validity(A, A, CUPS0, tilted)[0]                                  # 11.5 deg
    B = A.copy(); B[0, 3] = np.nan
    assert not TR.spawn_validity(A, B, CUPS0, _cups_world(A))[0]
    assert not TR.spawn_validity(A, A, CUPS0, None)[0]
    assert not TR.spawn_validity(A, A, CUPS0[:3], _cups_world(A))[0]
    assert not TR.spawn_validity(None, A, CUPS0, _cups_world(A))[0]


def test_place_stop_offset_is_bounded():
    assert TR.place_stop_target_x(0.40, 0.014) == pytest.approx(0.386)
    assert TR.place_stop_target_x(0.40, 0.0) == pytest.approx(0.40)
    with pytest.raises(ValueError):
        TR.place_stop_target_x(0.40, 0.016)
    with pytest.raises(ValueError):
        TR.place_stop_target_x(float("nan"), 0.0)


MUG_USD = os.path.join(os.path.dirname(__file__), "..", "envs", "coffee_lab", "assets", "simready", "mug_red",
                       "dishware_mug_coffee_a01", "simready_usd", "sm_dishware_mug_coffee_a01_01.usd")
ESP_USD = os.path.join(os.path.dirname(__file__), "..", "envs", "coffee_lab", "assets", "simready", "mug_white", "D00160",
                       "simready_usd", "D00160.usd")


def _visual(path):
    pxr = pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    if not os.path.exists(path):
        pytest.skip("SimReady asset not present")
    st = Usd.Stage.CreateInMemory(); UsdGeom.Xform.Define(st, "/W")
    vp = UsdGeom.Xform.Define(st, "/W/v").GetPrim(); vp.GetReferences().AddReference(os.path.abspath(path)); vp.SetInstanceable(False)
    return st, vp          # keep the stage alive (a prim alone does not own it)


def test_legacy_strip_leaves_the_mug_sdf_collider():
    """Regression for the dev32-prep finding: the dev20-dev31 strip misses the instanced mug mesh collider."""
    st, vp = _visual(MUG_USD)
    from pxr import Usd, UsdPhysics
    from crossbot.robots.g1 import scene_assets as SA
    for q in Usd.PrimRange(vp):                                  # the old loop in tray_sim
        for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.CollisionAPI, UsdPhysics.MeshCollisionAPI, UsdPhysics.MassAPI):
            if q.HasAPI(api):
                q.RemoveAPI(api)
    left = SA.remaining_physics(vp)
    assert any("body_01_mesh_00" in p and "PhysicsCollisionAPI" in s for p, s in left)


@pytest.mark.parametrize("path", [MUG_USD, ESP_USD])
def test_strip_visual_physics_removes_every_collider(path):
    st, vp = _visual(path)
    from pxr import Usd
    from crossbot.robots.g1 import scene_assets as SA
    n_mesh = sum(1 for q in Usd.PrimRange(vp, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)) if q.GetTypeName() == "Mesh")
    SA.strip_visual_physics(vp)
    assert SA.remaining_physics(vp) == []
    assert sum(1 for q in Usd.PrimRange(vp) if q.GetTypeName() == "Mesh") == n_mesh          # geometry kept


def test_cylinder_proxies_cannot_overlap_at_spawn():
    """With the visual colliders stripped the cups are the documented cylinder proxies; with +-10 mm jitter they can
    never touch a wall or each other, for any seed."""
    tray = TR.FLAT_TRAY
    ix, iy = tray.depth_x / 2 - tray.wall, tray.length_y / 2 - tray.wall
    for spec, (cx, cy) in [(TR.MUG, (0.08, 0.10)), (TR.MUG, (-0.08, 0.10)), (TR.ESPRESSO, (0.08, -0.10)), (TR.ESPRESSO, (-0.08, -0.10))]:
        assert abs(cx) + 0.01 + spec.radius < ix and abs(cy) + 0.01 + spec.radius < iy
    assert 0.16 - 0.02 > 2 * TR.MUG.radius and 0.20 - 0.02 > TR.MUG.radius + TR.ESPRESSO.radius


def test_tray_sim_refuses_invalid_scene_before_motion():
    src = open(os.path.join(os.path.dirname(__file__), "..", "crossbot", "robots", "g1", "tray_sim.py")).read()
    i = src.index('    if ph == "settle":\n        # scene-settling validity')
    blk = src[i:i + 2200]
    assert 'e["phase"], e["t_ph"] = "scene_invalid", t' in blk and "TR.spawn_validity(" in blk
    j = blk.index('if ph == "scene_invalid":'); k = blk.index("view_pending", j)
    assert "BaseCommand()" in blk[j:k] and '"approach"' not in blk[j:k] and "v_app" not in blk[j:k]
    assert 'bool(e.get("invalid_done"))' in src
    assert "SA.strip_visual_physics(vp)" in src and "args.legacy_mug_collider" in src
