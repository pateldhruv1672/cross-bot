"""servo_tilt: fingertip-first, orientation-locked unload path (tray.tilt_*), IK guard, and a replay of the recorded
dev26 seed-0 left start state (the tight case of the offline option-1 analysis). Evaluation-only data."""
import json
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
