"""Body actuation contract kit (crossbot.agent.body_contract): good and deliberately broken fake bodies, plus the
existing symbolic backends. Shows which adapters may take over EventLog tasks today. Protocol only, no physics."""
import os, sys, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest

from crossbot.agent.body_contract import (CAPABILITIES, ContractCase, MotionNotAuthorized, missing_capabilities, run_contract)


class World:
    def __init__(self):
        self.state = {("machine", "state"): "idle"}
        self.presses = 0


class Arm:
    """Configurable fake: motion_s long command, stop() ack, keeps moving after the ack, delta-only observation."""

    def __init__(self, w, motion_s=0.8, has_stop=True, ack=True, coast_s=0.0, delta=False):
        self.w, self.motion_s, self.ack, self.coast_s, self.delta = w, motion_s, ack, coast_s, delta
        self._stop = threading.Event(); self._seen = set()
        if not has_stop:
            self.stop = None

    def observe(self):
        facts = [{"subject": s, "predicate": p, "obj": o} for (s, p), o in self.w.state.items()]
        if self.delta:
            facts = [f for f in facts if (f["subject"], f["predicate"], f["obj"]) not in self._seen]
            self._seen |= {(f["subject"], f["predicate"], f["obj"]) for f in facts}
        return {"facts": facts, "entities": []}

    def execute(self, step):
        self._stop.clear()
        t0 = time.time()
        while time.time() - t0 < self.motion_s:
            if self._stop.is_set():
                time.sleep(self.coast_s)
                return {"success": False, "failure_reason": "stopped", "facts": []}
            time.sleep(0.01)
        if step["action"] == "press":
            self.w.presses += 1; self.w.state[("machine", "state")] = "activated"
        return {"success": True, "failure_reason": None, "facts": []}

    def stop(self):
        self._stop.set()
        return self.ack


EFFECTS = lambda c: [("machine", "state", "activated")] if c.get("action") == "press" else []


def case(backend="symbolic", stop_ack_timeout_s=0.5, **arm):
    def setup():
        w = World()
        return lambda: Arm(w, **arm)
    return ContractCase("xarm7_bimanual", setup, {"action": "press", "target": "machine"}, EFFECTS, backend=backend,
                        stop_ack_timeout_s=stop_ack_timeout_s)


def failed(rep):
    return sorted(k for k, v in rep["results"].items() if not v["passed"])


def test_conforming_body_passes_every_capability():
    rep = run_contract(case())
    assert failed(rep) == [] and rep["takeover_ready"] and missing_capabilities(rep) == []
    assert rep["results"]["ambiguous_outcome_reconciliation"]["live_after_crash_before"] is True
    assert "not physical" in rep["note"]


def test_body_without_stop_fails_only_safe_stop():
    rep = run_contract(case(has_stop=False))
    assert failed(rep) == ["safe_stop_ack"] and not rep["takeover_ready"]
    assert "no safe_stop()/stop()" in rep["results"]["safe_stop_ack"]["detail"]


def test_unacknowledged_stop_keeps_the_claim():
    rep = run_contract(case(ack=False))
    assert failed(rep) == ["safe_stop_ack"] and "not acknowledged" in rep["results"]["safe_stop_ack"]["detail"]


def test_ack_without_quiescence_is_caught():
    rep = run_contract(case(coast_s=1.2))             # says "stopped" but keeps moving 1.2 s > 0.5 s timeout
    assert failed(rep) == ["safe_stop_ack"] and "kept running" in rep["results"]["safe_stop_ack"]["detail"]


def test_instant_body_cannot_prove_a_stop():
    rep = run_contract(case(motion_s=0.0))
    assert failed(rep) == ["safe_stop_ack"] and "long_step" in rep["results"]["safe_stop_ack"]["detail"]


def test_delta_only_observation_fails_observe_full():
    # delta state lives in the adapter here, so a RESTARTED adapter sees everything once (reconciliation after a crash
    # works), but a running robot reconciling a lease-loss stop on its existing adapter would see nothing: not takeover-ready
    rep = run_contract(case(delta=True))
    assert failed(rep) == ["observe_full"] and not rep["takeover_ready"]
    assert "same adapter twice" in rep["results"]["observe_full"]["detail"]


def test_real_backend_needs_explicit_motion_authorization():
    touched = []
    c = ContractCase("xarm7_bimanual", lambda: touched.append(1), {"action": "press"}, EFFECTS, backend="real")
    with pytest.raises(MotionNotAuthorized):
        run_contract(c)
    assert touched == []                              # nothing was constructed, nothing moved
    assert missing_capabilities(None) == list(CAPABILITIES)


def test_symbolic_lab_body_report():
    from crossbot.bodies.symbolic import SymbolicLab

    class Body:
        def __init__(self, lab): self.lab = lab
        def observe(self): return self.lab.observe("xarm7_bimanual")
        def execute(self, step): return self.lab.execute("xarm7_bimanual", step)

    def setup():
        lab = SymbolicLab()
        return lambda: Body(lab)
    eff = lambda c: [("white_coffee_cup", "on", "coffee_machine")] if c.get("action") == "press" else []
    rep = run_contract(ContractCase("xarm7_bimanual", setup, {"action": "press", "target": "coffee_machine"}, eff))
    assert failed(rep) == ["safe_stop_ack"]           # full observation and reconciliation OK; no stop(), no motion to stop


def test_envpack_symbolic_world_report():
    pytest.importorskip("yaml")
    from crossbot.tasks.executor import TaskRunner
    from crossbot.agent.actuation import catalog_effects

    class Body:
        def __init__(self, world): self.world = world
        def observe(self): return self.world.observe("xarm7_bimanual")       # the adapter TaskRunner uses: delta=True
        def execute(self, step): return self.world.execute("xarm7_bimanual", step)

    holder = {}
    def setup():
        holder["tr"] = TaskRunner("coffee_lab", use_agentcanvas=False)
        return lambda: Body(holder["tr"].world)
    setup()
    eff = catalog_effects(holder["tr"].catalog, "xarm7_bimanual")
    rep = run_contract(ContractCase("xarm7_bimanual", setup, {"action": "press", "target": "coffee_machine"}, eff))
    assert failed(rep) == ["ambiguous_outcome_reconciliation", "observe_full", "safe_stop_ack"]
    assert rep["results"]["ambiguous_outcome_reconciliation"]["after"]["dispatched_again"] == 0


class SafeStopArm(Arm):
    """Readiness-contract backend: safe_stop() returns a dict; plain stop() is absent."""
    def __init__(self, w, refuse=False, **kw):
        super().__init__(w, has_stop=False, **kw); self.refuse = refuse

    def safe_stop(self):
        self._stop.set()
        return {"acknowledged": not self.refuse, "quiescent": not self.refuse, "reason": "drive fault" if self.refuse else ""}


def _safe_case(refuse):
    def setup():
        w = World()
        return lambda: SafeStopArm(w, refuse=refuse)
    return ContractCase("xarm7_bimanual", setup, {"action": "press", "target": "machine"}, EFFECTS, stop_ack_timeout_s=0.5)


def test_safe_stop_dict_backend():
    assert failed(run_contract(_safe_case(False))) == []
    rep = run_contract(_safe_case(True))                      # {"acknowledged": False, ...} must not count as a stop
    assert failed(rep) == ["safe_stop_ack"] and "not acknowledged" in rep["results"]["safe_stop_ack"]["detail"]
