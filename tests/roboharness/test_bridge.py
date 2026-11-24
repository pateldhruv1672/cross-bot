import numpy as np
from crossbot.roboharness.bridge import MemoryBridge, PAPER_DEFAULTS
from crossbot.roboharness.encoders import FakeEncoders
from crossbot.roboharness.motion import LinearJointPlanner
from crossbot.roboharness.state import StateLayout
from rh_fakes import make_bank, state_from_joints


class FakeClock:
    def __init__(self, dt):
        self.t, self.dt = 0.0, dt

    def __call__(self):
        self.t += self.dt
        return self.t


class NeverPlanner:
    def __init__(self):
        self.calls = 0

    def estimate_steps(self, a, b):
        return 10

    def plan(self, a, b, ctx):
        self.calls += 1
        return {"ok": False}


def _setup(**cfg):
    enc = FakeEncoders(16)
    bank = make_bank("p", ["reach"], enc, n_traj=3, length=25)
    br = MemoryBridge(dict({"k_vis": 4, "segment_radius": 10, "candidates_per_round": 32}, **cfg), StateLayout(1, [2]), state_from_joints)
    g = enc.text(["reach"])[0]; o = enc.image([np.full((8, 8, 3), 100, np.uint8)])
    return enc, bank, br, g, o


def test_paper_constants():
    assert PAPER_DEFAULTS == {"lambda_motion": 0.2, "theta_init": 0.9, "theta_step": 0.02, "time_limit_s": 10.0}


def test_local_model_orders_progress_forward():
    enc, bank, br, g, o = _setup()
    m = br.build(bank, "reach", g, o)
    assert m is not None and m.svm.n_pairs > 0
    # along a trajectory joints increase with time: later states must score higher
    s0 = m.norm(state_from_joints([np.array([0.0, 0.0])])[None]); s1 = m.norm(state_from_joints([np.array([0.2, 0.1])])[None])
    assert m.raw_score(s1)[0] > m.raw_score(s0)[0]
    assert set(np.unique(m.groups)) == set(range(len(m.anchors)))


def test_threshold_schedule_and_time_limit():
    enc, bank, br, g, o = _setup()
    br.clock = FakeClock(0.5)
    m = br.build(bank, "reach", g, o)
    res = br.select(m, state_from_joints([np.zeros(2)]), NeverPlanner())
    assert not res.ok and res.reason == "timeout"
    # each round lowers theta by 0.02 from 0.9; elapsed bounded by the 10 s limit (+ one clock tick)
    assert abs(res.theta_final - (0.9 - 0.02 * (res.rounds - 1))) < 1e-9
    assert res.elapsed_s <= 10.0 + 2 * 0.5 + 1e-9


def test_selection_respects_support_threshold_and_cost():
    enc, bank, br, g, o = _setup()
    m = br.build(bank, "reach", g, o)
    planner = LinearJointPlanner(0.01)
    res = br.select(m, state_from_joints([np.array([0.1, 0.05])]), planner)
    assert res.ok
    S = m.norm(res.target_raw[None])
    assert m.in_support(S)[0]
    assert m.score(S)[0] >= res.theta_final - 1e-9
    lam = br.cfg["lambda_motion"]
    assert abs(res.objective - (res.score - lam * res.motion_steps / br.cfg["motion_horizon_steps"])) < 1e-9


def test_raw_score_space_is_literal():
    enc, bank, br, g, o = _setup(score_space="raw")
    m = br.build(bank, "reach", g, o)
    S = m.S_ret
    assert np.allclose(m.score(S), m.raw_score(S))


def test_compatibility_reports_support_distance():
    enc, bank, br, g, o = _setup()
    m = br.build(bank, "reach", g, o)
    near = br.compatibility(m, m.S_ret_raw[0]); far = br.compatibility(m, m.S_ret_raw[0] + 10.0)
    assert near["in_support"] and not far["in_support"]
    assert far["support_distance"] > near["support_distance"]


def test_no_memory_returns_no_bridge():
    enc, bank, br, g, o = _setup()
    assert not br.select(None, state_from_joints([np.zeros(2)]), NeverPlanner()).ok
