"""SquatMonitor / UnloadServo: release supervision on MEASURED state (dev25 follow-up)."""
import numpy as np
import pytest

from crossbot.robots.g1 import tray as TR

Z0 = 0.746
ZERO = {"left": np.zeros(3), "right": np.zeros(3)}
TOUCH = {"left": np.array([0.0, 0.0, 2.0]), "right": np.zeros(3)}


def run(mon, z_of_cmd, n=400, dt=0.02, force=ZERO, lag_tau=None, bias=0.0, stale_after=None):
    """Simulate a pelvis that follows the command (optionally first-order lag tau and a steady-state bias)."""
    z, cmd = Z0, 0.0
    for k in range(1, n + 1):
        t = k * dt
        cmd = mon.command(z)
        goal = Z0 - z_of_cmd(cmd)
        goal = goal + bias if cmd > 0 else goal
        z = goal if lag_tau is None else z + (goal - z) * (dt / (lag_tau + dt))
        zs = t if stale_after is None or t < stale_after else stale_after
        st, why, d = mon.update(t, cmd, z, zs, force, t, 0.0, 0.0, 0.0)
        if st != "continue":
            return st, why, d, cmd, t
    return "continue", None, Z0 - z, cmd, n * dt


def test_command_never_leads_measured_descent_by_more_than_lead():
    mon = TR.SquatMonitor(Z0, 0.0, 0.075)
    assert mon.command(Z0) == pytest.approx(0.010)
    assert mon.command(Z0 - 0.030) == pytest.approx(0.040)
    assert mon.command(Z0 - 0.080) == pytest.approx(0.075)        # capped at the target
    assert mon.command(None) == 0.0                                # no measurement: do not advance


def test_lagging_response_is_tracked_not_aborted():
    mon = TR.SquatMonitor(Z0, 0.0, 0.075)
    st, why, d, cmd, t = run(mon, lambda c: c, lag_tau=0.4)
    assert st == "reached", why
    assert d == pytest.approx(0.075, abs=0.003)


def test_biased_plateau_aborts_on_stall_instead_of_running_away():
    # dev25-like: the pelvis settles 10 mm above the command
    mon = TR.SquatMonitor(Z0, 0.0, 0.075)
    st, why, d, cmd, t = run(mon, lambda c: c, lag_tau=0.2, bias=0.010)
    assert st == "abort" and "no measured descent" in why
    assert cmd - d <= 0.010 + 0.002                                 # command stayed within the lead of the body


def test_no_actual_motion_while_command_changes_aborts():
    mon = TR.SquatMonitor(Z0, 0.0, 0.075)
    st, why, d, cmd, t = run(mon, lambda c: 0.0)                   # body never moves
    assert st == "abort" and "no measured descent" in why
    assert cmd == pytest.approx(0.010) and t == pytest.approx(1.52, abs=0.05)


def test_contact_threshold_uses_measured_not_commanded_descent():
    lax = TR.SquatMonitor(Z0, 0.0, 0.075, strict=False)
    # commanded 15 mm but measured only 3 mm, still touching: not yet a separation failure
    assert lax.update(1.0, 0.015, Z0 - 0.003, 1.0, TOUCH, 1.0, 0, 0, 0)[0] == "continue"
    st, why, _ = lax.update(1.1, 0.020, Z0 - 0.0105, 1.1, TOUCH, 1.1, 0, 0, 0)
    assert st == "abort" and "measured descent" in why
    strict = TR.SquatMonitor(Z0, 0.0, 0.075)
    st, why, _ = strict.update(0.1, 0.002, Z0 - 0.001, 0.1, TOUCH, 0.1, 0, 0, 0)
    assert st == "abort" and "re-contact" in why


@pytest.mark.parametrize("kw,needle", [
    ({"z": None}, "non-finite"), ({"z": float("nan")}, "non-finite"),
    ({"zs": 0.5}, "stale pelvis"), ({"fs": 0.5}, "stale contact"),
    ({"f": None}, "missing contact"), ({"f": {"left": np.zeros(3)}}, "missing contact"),
    ({"f": {"left": np.zeros(3), "right": np.array([np.nan, 0, 0])}}, "missing contact"),
])
def test_missing_or_stale_measurements_abort(kw, needle):
    mon = TR.SquatMonitor(Z0, 0.0, 0.075)
    st, why, _ = mon.update(1.0, 0.01, kw.get("z", Z0 - 0.005), kw.get("zs", 1.0), kw.get("f", ZERO), kw.get("fs", 1.0), 0, 0, 0)
    assert st == "abort" and needle in why


def test_preserved_limits_and_rise():
    mk = lambda: TR.SquatMonitor(Z0, 0.0, 0.075)
    assert "drift" in mk().update(1, 0.01, Z0 - 0.005, 1, ZERO, 1, 0.011, 0, 0)[1]
    assert "pitch" in mk().update(1, 0.01, Z0 - 0.005, 1, ZERO, 1, 0, 3.1, 0)[1]
    assert "tray moved" in mk().update(1, 0.01, Z0 - 0.005, 1, ZERO, 1, 0, 0, 0.0021)[1]
    assert "rose" in mk().update(1, 0.01, Z0 + 0.004, 1, ZERO, 1, 0, 0, 0)[1]


def test_monitor_requires_measured_baseline():
    with pytest.raises(ValueError):
        TR.SquatMonitor(float("nan"), 0.0, 0.075)
    with pytest.raises(ValueError):
        TR.SquatMonitor(Z0, 0.0, 0.0)


# ---- UnloadServo: support transfer from the hands to the stand ----
def test_unload_lowers_until_contact_clears_then_adds_margin():
    sv = TR.UnloadServo(0.0)
    force, lowered, t, states = 2.0, 0.0, 0.0, []
    while t < 3.0:
        t += 0.02
        f = {"left": np.array([0, 0, max(0.0, force - 400 * lowered)]), "right": np.zeros(3)}   # 2 N clears at 5 mm
        st, dz, why = sv.step(t, f, t, 0.0)
        assert st != "abort", why
        lowered += dz; states.append(st)
        if st == "separated":
            break
    assert states[-1] == "separated"
    assert lowered == pytest.approx(0.005 + 0.003, abs=0.0015)       # cleared at ~5 mm, then the 3 mm margin
    assert "settle" in states                                        # held below threshold for hold_s first


def test_unload_aborts_when_no_separation_within_travel():
    sv = TR.UnloadServo(0.0); t = 0.0
    while True:
        t += 0.02
        st, dz, why = sv.step(t, TOUCH, t, 0.0)
        if st == "abort":
            break
    assert "no separation" in why and sv.travel <= 0.015 + 1e-9


@pytest.mark.parametrize("f,fs,tm,needle", [
    (None, 1.0, 0.0, "missing contact"), (ZERO, 0.5, 0.0, "stale contact"), (ZERO, 1.0, 0.003, "tray moved"),
    (ZERO, 1.0, float("nan"), "non-finite"),
])
def test_unload_aborts_on_bad_measurements(f, fs, tm, needle):
    st, dz, why = TR.UnloadServo(0.9).step(1.0, f, fs, tm)
    assert st == "abort" and needle in why and dz == 0.0


def test_unload_aborts_when_contact_rises():
    sv = TR.UnloadServo(0.0)
    sv.step(0.02, TOUCH, 0.02, 0.0)
    st, dz, why = sv.step(0.04, {"left": np.array([0, 0, 3.2]), "right": np.zeros(3)}, 0.04, 0.0)
    assert st == "abort" and "rising" in why
