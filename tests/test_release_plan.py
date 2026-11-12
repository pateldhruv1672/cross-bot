"""release_plan: whole-trajectory withdrawal checks for the bottom-support tray grasp (dev24 follow-up).

Synthetic state: tray 0.30 m ahead of torso_link, 20 mm up, both wrists at the designed grasp (no press), hands open.
Every refusal path has an explicit case; the one feasible case is the proposed squat release.
"""
import numpy as np
import pytest

from crossbot.robots.g1 import release_plan as RP
from crossbot.robots.g1.ik import ArmIK
from crossbot.robots.g1.tray import FLAT_TRAY, TrayCarry


@pytest.fixture(scope="module")
def ctx():
    T = np.eye(4); T[:3, 3] = (0.30, 0.0, 0.02)
    g = TrayCarry.nominal_grasp(FLAT_TRAY)
    q = {}
    seeds = {"left": [-0.1, 0.35, 0.46, 0.74, -0.95, 1.0, -1.0], "right": [-0.1, -0.35, -0.46, 0.74, 0.95, 1.0, 1.0]}
    for s in ("left", "right"):
        Tw = T @ g[s]; Tw = Tw.copy(); Tw[2, 3] -= 0.002          # 2 mm under the floor: the unloaded state
        qs, info = ArmIK(s).solve(Tw, q0=np.array(seeds[s], float), iters=600)
        assert info["pos_err"] < 1e-3
        q[s] = qs
    return RP.ReleaseContext(T_torso_tray=T, q_arm=q, hand_q={}, pelvis_height=0.745, tray=FLAT_TRAY)


def test_hand_points_load_both_arms():
    pts = RP.hand_points()
    assert len(RP.links_for("left")) >= 20 and len(RP.links_for("right")) >= 20
    assert sum(len(pts[l]) for l in RP.links_for("left")) > 5000


def test_proposed_squat_release_is_feasible_and_ends_clear(ctx):
    p = RP.plan_withdrawal(ctx, "squat", dh=-0.065, start_tol_m=0.004)
    assert p.feasible, p.reason
    assert p.end_hands_out and p.max_ik_pos_err_m == 0.0 and p.steps == 33
    T, q = p.q_path[-1]
    assert T[2, 3] == pytest.approx(0.02 + 0.065)
    ok, why = RP.release_clear(ctx, q, T)
    assert ok, why


def test_start_state_is_not_clear(ctx):
    ok, why = RP.release_clear(ctx, ctx.q_arm, ctx.T_torso_tray)
    assert not ok and "under/inside" in why


def test_refuses_too_shallow_squat(ctx):
    p = RP.plan_withdrawal(ctx, "squat", dh=-0.01, start_tol_m=0.004)
    assert not p.feasible and "under/inside" in p.reason


def test_refuses_height_outside_gr00t_range(ctx):
    p = RP.plan_withdrawal(ctx, "squat", dh=-0.30)
    assert not p.feasible and "GR00T range" in p.reason
    p = RP.plan_withdrawal(ctx, "squat", dh=+0.02)
    assert not p.feasible


def test_refuses_stand_under_the_hands(ctx):
    import dataclasses
    wide = dataclasses.replace(ctx, stand_slab=(0.18, 0.60, 0.04))    # a slab reaching under the hands
    p = RP.plan_withdrawal(wide, "squat", dh=-0.065, start_tol_m=0.004)
    assert not p.feasible and "stand_slab" in p.reason


def test_refuses_sliding_in_contact(ctx):
    p = RP.plan_withdrawal(ctx, "back", dists=(0.25,), start_tol_m=0.004)
    assert not p.feasible and "contact/drag" in p.reason


def test_refuses_start_penetration(ctx):
    import dataclasses
    T = ctx.T_torso_tray.copy(); T[2, 3] -= 0.010                   # hands inside the 8 mm floor (4 mm deep)
    p = RP.plan_withdrawal(dataclasses.replace(ctx, T_torso_tray=T), "squat", dh=-0.065, start_tol_m=0.002)
    assert not p.feasible and "start state" in p.reason


def test_refuses_unreachable_arm_motion(ctx):
    p = RP.plan_withdrawal(ctx, "squat+outboard", dh=-0.02, dists=(0.45,), start_tol_m=0.004)
    assert not p.feasible and "arm" in p.reason


def test_refuses_missing_measurements_and_bad_strategy(ctx):
    import dataclasses
    p = RP.plan_withdrawal(dataclasses.replace(ctx, q_arm={"left": ctx.q_arm["left"]}), "squat", dh=-0.065)
    assert not p.feasible and "right arm joints" in p.reason
    T = ctx.T_torso_tray.copy(); T[0, 3] = np.nan
    assert "tray pose" in RP.plan_withdrawal(dataclasses.replace(ctx, T_torso_tray=T), "squat", dh=-0.065).reason
    assert "unknown strategy" in RP.plan_withdrawal(ctx, "squat+wiggle", dh=-0.065, dists=(0.1,)).reason
    assert "missing distance" in RP.plan_withdrawal(ctx, "back").reason


def test_squat_with_forward_torso_drift_is_checked(ctx):
    # 15 mm of forward torso drift over a 50 mm squat is still clear here; the check runs the drifted path
    p = RP.plan_withdrawal(ctx, "squat", dh=-0.05, start_tol_m=0.004, squat_dx_per_m=0.3)
    assert p.params["squat_dx_per_m"] == 0.3 and p.steps == 25


def test_tray_support_margin():
    com = (0.0, 0.039)
    assert RP.tray_support_margin(com, (0.0, 0.0)) == pytest.approx(0.040, abs=1e-6)   # x-limited (slab x -0.04..0.14)
    assert RP.tray_support_margin(com, (0.0, -0.15)) < 0           # tray shifted so its CoM leaves the slab
