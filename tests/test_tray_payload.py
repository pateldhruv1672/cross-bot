"""Payload feed-forward split, carry settle prediction and place pose (pure NumPy, no simulator)."""
import math

import numpy as np
import pytest

from crossbot.robots.g1 import tray as TR

CUPS = [(TR.MUG, (0.08, 0.10)), (TR.MUG, (-0.08, 0.10)), (TR.ESPRESSO, (0.08, -0.10)), (TR.ESPRESSO, (-0.08, -0.10))]
T = TR.FLAT_TRAY


def _layout_payload():
    return TR.payload_from_items([(T.mass, (0.0, 0.0, T.bottom / 2))] +
                                 [(c.mass, (x, y, T.bottom + c.com_height)) for c, (x, y) in CUPS])


def test_layout_payload_com_is_toward_the_mugs():
    m, com = _layout_payload()
    assert m == pytest.approx(T.mass + sum(c.mass for c, _ in CUPS))
    # two 0.61 kg mugs at +y, two 0.18 kg espresso cups at -y: CoM ~39 mm toward +y (left hand), not the centre
    assert 0.035 < com[1] < 0.045 and abs(com[0]) < 1e-9


def _wrists(y=0.268, x=-0.15, z=-0.021):
    g = TR.TrayCarry.nominal_grasp(T)
    return {s: g[s] for s in ("left", "right")}


def test_support_wrenches_balance_weight_and_moment():
    W = np.array([0.0, 0.0, -9.81 * 2.18])
    for com in ([0.0, 0.0, 0.03], [0.0, 0.039, 0.04], [0.03, -0.02, 0.05]):
        wr = TR.support_wrenches(_wrists(), np.array(com), W)
        F = sum(v[1] for v in wr.values())
        M = sum(np.cross(v[0], v[1]) + v[2] for v in wr.values())
        assert np.allclose(F, W) and np.allclose(M, np.cross(com, W), atol=1e-9)


def test_support_share_follows_lever_rule():
    W = np.array([0.0, 0.0, -10.0])
    wr0 = TR.support_wrenches(_wrists(), np.array([0.0, 0.0, 0.03]), W)
    assert wr0["left"][1][2] == pytest.approx(wr0["right"][1][2])
    _, com = _layout_payload()
    wr = TR.support_wrenches(_wrists(), np.array(com), W)
    pl, pr = wr["left"][0], wr["right"][0]
    lam = (com[1] - pr[1]) / (pl[1] - pr[1])
    assert wr["left"][1][2] == pytest.approx(lam * W[2]) and lam > 0.55


def _arm_q(tc, T_tt):
    g = TR.TrayCarry.nominal_grasp(T)
    q = {}
    for s, sy in (("left", 1.0), ("right", -1.0)):
        best = None
        for q0 in ([-0.1, 0.35 * sy, 0.46 * sy, 0.74, -0.95 * sy, 1.0, -1.0 * sy], [0.2, 0.52 * sy, 0.06 * sy, 0.53, -1.47 * sy, 0.79, -0.94 * sy]):
            qs, inf = tc.ik[s].solve(T_tt @ g[s], q0=np.array(q0, float), iters=300)
            if best is None or inf["pos_err"] < best[1]:
                best = (qs, inf["pos_err"])
        assert best[1] < 0.005
        q[s] = best[0]
    return q


def test_support_model_needs_less_wrist_torque_than_rigid_half():
    T_tt = np.eye(4); T_tt[:3, 3] = (0.30, 0.0, 0.045)
    m, com = _layout_payload()
    g = np.array([0.0, 0.0, -9.81])
    tau = {}
    for split in ("rigid_half", "support"):
        tc = TR.TrayCarry(TR.CarryConfig(payload_mass=m, payload_com=com, payload_split=split))
        q = _arm_q(tc, T_tt)
        tau[split] = tc.payload_torques(q, T_tt, g)
    for s in ("left", "right"):
        wrist_legacy = np.abs(tau["rigid_half"][s][4:]).sum()
        wrist_support = np.abs(tau["support"][s][4:]).sum()
        assert wrist_support < 0.6 * wrist_legacy, (s, wrist_support, wrist_legacy)
    # heavier side gets more shoulder-pitch support with the support model
    assert abs(tau["support"]["left"][0]) > abs(tau["support"]["right"][0])


def test_rigid_half_is_the_legacy_formula():
    T_tt = np.eye(4); T_tt[:3, 3] = (0.30, 0.0, 0.045)
    tc = TR.TrayCarry(TR.CarryConfig(payload_mass=2.0, payload_com=(0.0, 0.0, 0.03), payload_split="rigid_half"))
    q = _arm_q(tc, T_tt)
    g = np.array([0.0, 0.0, -9.81])
    out = tc.payload_torques(q, T_tt, g)
    c = T_tt[:3, 3] + np.array([0.0, 0.0, 0.03])
    for s in ("left", "right"):
        Tw, J = tc.ik[s].fk(q[s], with_jacobian=True)
        Jc = J[:3] + np.cross(J[3:].T, c - Tw[:3, 3]).T
        assert np.allclose(out[s], -(Jc.T @ (0.5 * 2.0 * g)))
    with pytest.raises(ValueError):
        TR.TrayCarry(TR.CarryConfig(payload_mass=1.0, payload_split="nope")).payload_torques(q, T_tt, g)


def test_settle_shift_predicts_filter_catch_up():
    tc = TR.TrayCarry(TR.CarryConfig(mode="level", lpf_hz=0.8, max_correction=0.05, lead_s=0.0))
    T0 = np.eye(4); T0[:3, 3] = (0.30, 0.0, 0.045)
    tc.set_grasp(T0, {"left": np.zeros(7), "right": np.zeros(7)})
    v, dt = 0.126, 0.02
    R = np.eye(3)
    for i in range(300):                                    # 6 s walking at constant speed: steady filter lag
        tc.tray_target(np.array([v * i * dt, 0.0, 0.75]), R, np.zeros(3), {}, dt)
    sh = tc.settle_shift(np.array([v * 299 * dt, 0.0, 0.75]), R)
    lag = v / (2 * math.pi * 0.8)
    assert sh[0] == pytest.approx(lag, rel=0.15) and abs(sh[1]) < 1e-6
    p_stop = np.array([v * 299 * dt, 0.0, 0.75])
    for _ in range(400):                                    # stand still: the target catches up
        tc.tray_target(p_stop, R, np.zeros(3), {}, dt)
    assert np.linalg.norm(tc.settle_shift(p_stop, R)) < 1e-4
    assert np.allclose(TR.TrayCarry(TR.CarryConfig(mode="torso")).settle_shift(p_stop, R), 0.0)


def test_place_pose_shift_is_bounded_and_drops_along_up():
    up = np.array([0.0, 0.0, 1.0])
    Th = np.eye(4); Th[:3, 3] = (0.30, 0.01, 0.07)
    Td = np.eye(4); Td[:3, 3] = (0.26, 0.0, 0.02)
    Tp, shift, rem = TR.place_pose(Th, Td, 0.044, up, max_shift_m=0.025)
    assert np.linalg.norm(shift) == pytest.approx(0.025) and shift[2] == 0.0
    assert np.allclose(shift + rem, [-0.04, -0.01, 0.0])
    assert Tp[2, 3] == pytest.approx(0.07 - 0.044) and np.allclose(Tp[:3, :3], Th[:3, :3])
    Td[:3, 3] = (0.29, 0.01, 0.0)
    Tp, shift, rem = TR.place_pose(Th, Td, 0.0, up)
    assert np.allclose(Tp[:3, 3], [0.29, 0.01, 0.07]) and np.allclose(rem, 0.0)



# ---- dev23 follow-up: carry clearance trim and release clearance check ----
def test_lift_trim_raises_only_and_is_bounded():
    assert TR.lift_trim(0.010, 0.035) == pytest.approx(0.025)
    assert TR.lift_trim(0.045, 0.035) == 0.0                 # never lowers a tray that is already high enough
    assert TR.lift_trim(-0.02, 0.035, max_raise_m=0.03) == pytest.approx(0.03)
    with pytest.raises(ValueError):
        TR.lift_trim(float("nan"), 0.035)


def test_set_grasp_raise_moves_target_not_grasp_relation():
    tc = TR.TrayCarry(TR.CarryConfig(mode="torso"))
    T_tt = np.eye(4); T_tt[:3, 3] = (0.30, 0.0, 0.045)
    q = _arm_q(tc, T_tt)
    tc.set_grasp(T_tt, q)
    rel0 = {s: tc.T_tray_wrist[s].copy() for s in ("left", "right")}
    tc.set_grasp(T_tt, q, raise_m=0.02)
    assert tc.T_torso_tray0[2, 3] == pytest.approx(0.065)
    for s in ("left", "right"):
        assert np.allclose(tc.T_tray_wrist[s], rel0[s])
    # carry target (torso mode) is the raised pose, so the arm targets put the wrists 20 mm higher
    qa, _ = tc.arm_targets(tc.tray_target(np.zeros(3), np.eye(3), np.zeros(3), {}), q)
    for s in ("left", "right"):
        assert tc.ik[s].fk(qa[s])[2, 3] - tc.ik[s].fk(q[s])[2, 3] == pytest.approx(0.02, abs=0.004)


def _placed_wrists(dy=0.0, dz=0.0):
    g = TR.TrayCarry.nominal_grasp(T)
    out = {}
    for s, sy in (("left", 1.0), ("right", -1.0)):
        W = g[s].copy(); W[:3, 3] += np.array([0.0, sy * dy, dz]); out[s] = W
    return out


def test_hands_clear_rejects_contact_and_hands_under_the_floor():
    zero = {"left": np.zeros(3), "right": np.zeros(3)}
    ok, why = TR.hands_clear(_placed_wrists(), zero, T)            # at the grasp: fingers under the floor
    assert not ok and set(why) == {"left", "right"}
    ok, why = TR.hands_clear(_placed_wrists(dz=-0.045), zero, T)    # lowered 45 mm, no contact
    assert ok, why
    ok, why = TR.hands_clear(_placed_wrists(dz=-0.045), {"left": np.array([0.0, -1.2, 0.3]), "right": np.zeros(3)}, T)
    assert not ok and "contact" in why["left"] and "right" not in why
    ok, why = TR.hands_clear(_placed_wrists(dy=0.10), zero, T)      # slid outboard past the tray end
    assert ok, why
    ok, why = TR.hands_clear(_placed_wrists(dz=-0.045), {"left": np.zeros(3)}, T)   # missing force = not clear
    assert not ok and why["right"] == "no measurement"


def test_retreat_candidates_start_with_the_planned_pre_pose():
    assert TR.RETREAT_CANDIDATES[0] == (0.02, -0.035)
    assert all(d <= 0.0 and o >= 0.0 for o, d in TR.RETREAT_CANDIDATES)



# ---- dev25 squat release guard ----
def test_squat_guard_stops_on_missing_measurements_and_limits():
    z = {"left": np.zeros(3), "right": np.zeros(3)}
    assert TR.squat_guard(0.02, 0.0, 0.0, 0.0, z) is None
    assert TR.squat_guard(0.02, 0.0, 0.0, 0.0, None) == "missing contact measurement"
    assert TR.squat_guard(0.02, 0.0, 0.0, 0.0, {"left": np.zeros(3)}) == "missing contact measurement"
    assert TR.squat_guard(0.02, 0.0, 0.0, 0.0, {"left": np.zeros(3), "right": np.array([np.nan, 0, 0])}) == "missing contact measurement"
    assert TR.squat_guard(float("nan"), 0.0, 0.0, 0.0, z) == "missing body/tray measurement"
    assert "drift" in TR.squat_guard(0.02, 0.011, 0.0, 0.0, z)
    assert "pitch" in TR.squat_guard(0.02, 0.0, 3.1, 0.0, z)
    assert "tray moved" in TR.squat_guard(0.02, 0.0, 0.0, 0.0021, z)
    touching = {"left": np.array([0.0, 0.0, 0.6]), "right": np.zeros(3)}
    assert TR.squat_guard(0.005, 0.0, 0.0, 0.0, touching) is None          # still separating: allowed before 10 mm
    assert "hand contact" in TR.squat_guard(0.010, 0.0, 0.0, 0.0, touching)
