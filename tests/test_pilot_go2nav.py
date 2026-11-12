"""Go2 navigation in simulation: sim-only command shaper, exploration through the single ActuatorGate (CPU tests,
fake Nav2 clients; NOT evidence of physical or Isaac navigation)."""
import json
import math
import threading
import time
from types import SimpleNamespace as NS

import pytest

from crossbot.agent.actuation import ActuatorBusy, ActuatorGate, stop_acknowledged
from crossbot.pilot.command_shaper import ShaperConfig, SurrogateCommandShaper, guard_is_stale, min_effective_from_trials
from crossbot.pilot.go2_nav_body import Go2Nav2Body, stop_in_flight

ME = {"vx": {"+": 0.12, "-": 0.12}, "vy": {"+": 0.0, "-": 0.0}, "wz": {"+": 0.35, "-": 0.25}}


def shaper(**kw):
    return SurrogateCommandShaper(ShaperConfig(min_effective=ME, **kw))


def test_shaper_exact_zero_stays_zero_and_small_noise_is_zero():
    s = shaper()
    assert s.shape((0.0, 0.0, 0.0))[0] == (0.0, 0.0, 0.0)
    assert s.shape((0.004, -0.002, 0.01))[0] == (0.0, 0.0, 0.0)          # below zero_eps: stop request / smoother noise
    assert s.counts["zeroed_small"] == {"vx": 1, "vy": 1, "wz": 1}


def test_shaper_raises_small_commands_to_exactly_the_measured_minimum_per_sign():
    s = shaper()
    out, info = s.shape((0.05, 0.0, -0.1))
    assert out == (0.12, 0.0, -0.25) and info["boosted"] == ["vx", "wz"]
    out, _ = s.shape((-0.03, 0.0, 0.1))
    assert out == (-0.12, 0.0, 0.35)                                     # left (+) has its own, larger minimum
    out, info = s.shape((0.3, 0.0, -0.6))
    assert out == (0.3, 0.0, -0.6) and info["boosted"] == []            # at/above the minimum: unchanged
    assert s.shape((0.0, 0.05, 0.0))[0] == (0.0, 0.05, 0.0)             # vy minimum 0 = not shaped (no data)
    assert s.shape((5.0, 1.0, 9.0))[0] == (0.60, 0.30, 1.0)             # Nav2 limits still apply


def test_shaper_watchdog_and_stale_scan_override_everything():
    s = shaper()
    assert s.shape((0.05, 0.0, -0.1), watchdog_stop=True) == ((0.0, 0.0, 0.0), {"requested": [0.05, 0.0, -0.1], "boosted": [], "override": "watchdog"})
    assert s.shape(None)[0] == (0.0, 0.0, 0.0)
    out, info = s.shape((0.4, 0.0, 0.0), scan_stale=True)
    assert out == (0.0, 0.0, 0.0) and info["override"] == "scan_stale"
    assert s.counts["override_watchdog"] == 2 and s.counts["override_scan_stale"] == 1


def test_guard_state_missing_old_or_not_ok_is_stale():
    assert guard_is_stale(None, 10.0, 1.0)[0]
    assert guard_is_stale({"state": "stale", "reason": "/scan stale 0.6 s", "t": 10.0}, 10.0, 1.0)[0]
    assert guard_is_stale({"state": "ok", "t": 8.5}, 10.0, 1.0)[0]
    assert guard_is_stale({"state": "ok", "t": 9.5}, 10.0, 1.0) == (False, "")


def test_shaper_config_requires_sim_scope(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"scope": "hardware", "min_effective": ME}))
    with pytest.raises(ValueError):
        ShaperConfig.load(str(p))
    p.write_text(json.dumps({"scope": "simulation_surrogate_only", "min_effective": {"vx": {"+": 0.9}}}))
    with pytest.raises(ValueError):
        ShaperConfig.load(str(p))
    p.write_text(json.dumps({"scope": "simulation_surrogate_only", "min_effective": ME, "source": "run x"}))
    c = ShaperConfig.load(str(p))
    assert c.min_effective["wz"]["-"] == 0.25 and c.source == "run x"


def test_min_effective_from_trials_needs_every_trial_effective():
    tr = [{"axis": "vx", "cmd": 0.10, "achieved": 0.02}, {"axis": "vx", "cmd": 0.10, "achieved": 0.06},
          {"axis": "vx", "cmd": 0.15, "achieved": 0.09}, {"axis": "vx", "cmd": 0.15, "achieved": 0.10},
          {"axis": "wz", "cmd": -0.2, "achieved": -0.05}, {"axis": "wz", "cmd": -0.2, "achieved": -0.06}]
    m = min_effective_from_trials(tr)
    assert m["vx"]["+"]["min_effective"] == 0.15                       # 0.10 had one ineffective trial
    assert m["wz"]["-"]["min_effective"] is None                       # nothing effective -> no data-backed value
    assert m["vx"]["+"]["per_magnitude"][0.1]["n"] == 2


# ---------------------------------------------------------------- exploration as a Go2 skill through the gate
class Fut:
    def __init__(self, value=None, delay=0.0):
        self.value, self.t = value, time.monotonic() + delay

    def done(self):
        return time.monotonic() >= self.t

    def result(self):
        return self.value


class FakeAction:
    """NavigateToPose / Spin client: accepts, runs `duration` s, ends with `status` (4 = SUCCEEDED) unless cancelled."""

    def __init__(self, status=4, duration=0.2):
        self.status, self.duration, self.goals, self.cancelled = status, duration, [], 0

    def wait_for_server(self, timeout_sec=0):
        return True

    def send_goal_async(self, goal):
        self.goals.append(goal)
        me = self
        end = time.monotonic() + self.duration
        h = NS(accepted=True)
        h.cancel_goal_async = lambda: setattr(me, "cancelled", me.cancelled + 1) or setattr(h, "_c", True)
        h.get_result_async = lambda: NS(done=lambda: time.monotonic() >= end or getattr(h, "_c", False),
                                        result=lambda: NS(status=5 if getattr(h, "_c", False) else me.status))
        return Fut(h)


def body(nav=None, spin=None, twist=(0.0, 0.0, 0.0)):
    tw = {"v": twist}
    b = Go2Nav2Body(nav or FakeAction(), spin or FakeAction(), lambda p: {"pose": p}, lambda a: {"angle": a},
                    lambda: tw["v"], lambda: None, stop_timeout_s=0.3, poll_s=0.01)
    return b, tw


def test_explore_goal_and_survey_run_as_journaled_gate_commands(tmp_path):
    nav, spin = FakeAction(), FakeAction()
    b, _ = body(nav, spin)
    g = ActuatorGate("go2", b, state_dir=str(tmp_path))
    try:
        r = g.execute({"action": "explore_frontier", "target": "f@1.0,2.0", "args": {"pose_world": [1.0, 2.0, 0.0]}})
        assert r["success"] and nav.goals == [{"pose": [1.0, 2.0, 0.0]}]
        r = g.execute({"action": "survey", "target": "sweep", "args": {"angle_rad": -1.5708}})
        assert r["success"] and spin.goals == [{"angle": -1.5708}]
        st = g.journal.state()
        assert [c["action"] for c in st.values()] == ["explore_frontier", "survey"] and all(c["status"] == "done" for c in st.values())
        assert not g.execute({"action": "pick", "target": "cup"})["success"]          # not a navigation skill
    finally:
        g.close()


def test_second_commander_for_the_same_robot_is_refused(tmp_path):
    g = ActuatorGate("go2", body()[0], state_dir=str(tmp_path))
    try:
        with pytest.raises(ActuatorBusy):
            ActuatorGate("go2", body()[0], state_dir=str(tmp_path))
    finally:
        g.close()


def test_stop_cancels_in_flight_goal_and_acks_only_on_measured_quiescence(tmp_path):
    nav = FakeAction(duration=5.0)
    b, tw = body(nav, twist=(0.2, 0.0, 0.0))
    g = ActuatorGate("go2", b, state_dir=str(tmp_path))
    try:
        out = {}
        th = threading.Thread(target=lambda: out.update(r=g.execute({"action": "explore_frontier", "target": "f",
                                                                      "args": {"pose_world": [3, 0, 0]}})))
        th.start()
        while g.in_flight is None:
            time.sleep(0.01)
        assert stop_in_flight(g, "scan_guard stale") is False                # still moving: NOT acknowledged
        assert g.last_stop["acked"] is False and not g.ready_to_release()
        th.join(2.0)
        assert out["r"]["success"] is False and nav.cancelled >= 1
        tw["v"] = (0.0, 0.0, 0.004)
        th = threading.Thread(target=lambda: out.update(r=g.execute({"action": "explore_frontier", "target": "f2",
                                                                      "args": {"pose_world": [3, 0, 0]}})))
        th.start()
        while g.in_flight is None:
            time.sleep(0.01)
        assert stop_in_flight(g, "pause") is True and stop_acknowledged(b.safe_stop())
        th.join(2.0)
        assert stop_in_flight(g, "nothing in flight") is None
    finally:
        g.close()


def test_executor_sweep_becomes_right_turn_survey_chunks():
    import numpy as np
    from crossbot.pilot.exploration import ExplorationConfig, ExplorationScheduler, Grid, Region
    from crossbot.pilot.explore_executor import ExecutorConfig, ExploreExecutor
    d = np.full((80, 80), -1, np.int8); d[:, :30] = 0; d[0, :] = d[-1, :] = 100; d[:, 0] = 100
    grid = Grid(d, 0.05, (0.0, 0.0))
    ok = {"robots": {"go2": {"healthy": True, "lag_s": 0.1}}}
    e = ExploreExecutor(ExplorationScheduler(ExplorationConfig(robot_radius_m=0.25), [Region("r", [(3, 3), (3.5, 3), (3.5, 3.5), (3, 3.5)])]),
                        ExecutorConfig())
    yaw, t, spins = 0.0, 0.0, []
    while e.phase == "SWEEP" and t < 100:
        a = e.tick(t, (0.6, 2.0, yaw), 0.1, grid, ok)
        if a.spin_rad is not None:
            assert -math.pi / 2 - 1e-9 <= a.spin_rad < 0                   # right turns only, bounded chunks
            spins.append(a.spin_rad)
            yaw = math.atan2(math.sin(yaw + a.spin_rad), math.cos(yaw + a.spin_rad))   # the survey skill completes the chunk
        t += 0.5
    assert e.phase == "RUN" and spins and abs(sum(spins)) <= ExecutorConfig().sweep_max_rad + 1e-6
    assert abs(sum(spins)) >= ExecutorConfig().sweep_min_rad - 1e-6
