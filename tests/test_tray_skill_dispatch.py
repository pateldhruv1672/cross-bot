"""The tray skill reaches a body only through ActuatorGate AND the runtime readiness contract; both fail closed."""
import sys
import types

import pytest

from crossbot.agent.actuation import ActuatorGate
from crossbot.robots.g1 import tray_skill as TS


class RecordingBody:
    """A backend that has NOT declared tested capabilities (like the current Isaac G1 sim body)."""
    def __init__(self, contract=None):
        self.calls = []
        if contract is not None:
            self.contract = contract
    def observe(self):
        self.calls.append("observe"); return {}
    def execute(self, step):
        self.calls.append(("execute", step["action"])); return {"success": True, "failure_reason": None}
    def stop(self, *a, **k):
        self.calls.append("stop"); return True


@pytest.fixture
def readiness(monkeypatch):
    """PRIVILEGED PROTOCOL FIXTURE, not a real adapter: stand-in for the PR #58 require_backend contract (readiness.py is
    not on main yet). Capability names follow crossbot.body_contract/v1 (PR #57). Never copy this list into an adapter."""
    m = types.ModuleType("crossbot.runtime.readiness")
    REQUIRED = {"single_actuator_owner", "session_fencing", "safe_stop_ack", "observe_full", "ambiguous_outcome_reconciliation"}
    class BackendNotReady(ValueError):
        pass
    def require_backend(body, feature):
        caps = set((getattr(body, "contract", None) or {}).get("capabilities", []))
        if REQUIRED - caps:
            raise BackendNotReady(f"{feature} blocked: missing {sorted(REQUIRED - caps)}")
        for meth in ("observe_full", "safe_stop"):
            if not callable(getattr(body, meth, None)):
                raise BackendNotReady(f"{feature} blocked: lacks {meth}()")
        return dict(body.contract)
    m.REQUIRED, m.BackendNotReady, m.require_backend = REQUIRED, BackendNotReady, require_backend
    pkg = sys.modules.get("crossbot.runtime") or types.ModuleType("crossbot.runtime")
    monkeypatch.setitem(sys.modules, "crossbot.runtime", pkg)
    monkeypatch.setitem(sys.modules, "crossbot.runtime.readiness", m)
    return m


STEP = TS.gate_step("grasp", {"mode": "joint"}, [0.4, 0.95, 0.05, 0.05, 0.05, 0.05], task_id="t1")


def test_step_is_side_effecting():
    from crossbot.agent.actuation import IDEMPOTENT
    assert STEP["action"] not in IDEMPOTENT and STEP["action"].startswith("g1_tray_")


def test_unready_backend_is_refused_and_body_untouched(tmp_path, readiness):
    body = RecordingBody()                                  # no capability declaration
    gate = ActuatorGate("g1_test", body, state_dir=str(tmp_path))
    try:
        r = TS.dispatch(gate, STEP)
    finally:
        gate.close()
    assert r["success"] is False and r["not_executed"] and "blocked" in r["failure_reason"]
    assert body.calls == []
    assert not (tmp_path / "g1_test.journal.jsonl").exists() or (tmp_path / "g1_test.journal.jsonl").read_text() == ""


def test_declared_caps_without_methods_refused(tmp_path, readiness):
    body = RecordingBody({"backend": "fixture", "privileged": True, "capabilities": sorted(readiness.REQUIRED)})   # claims caps but lacks observe_full/safe_stop
    gate = ActuatorGate("g1_test", body, state_dir=str(tmp_path))
    try:
        r = TS.dispatch(gate, STEP)
    finally:
        gate.close()
    assert r["success"] is False and body.calls == []


def test_missing_readiness_module_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "crossbot.runtime.readiness", None)   # import raises ImportError
    body = RecordingBody({"backend": "fixture", "privileged": True, "capabilities": ["single_actuator_owner", "session_fencing", "safe_stop_ack", "observe_full", "ambiguous_outcome_reconciliation"]})
    gate = ActuatorGate("g1_test", body, state_dir=str(tmp_path))
    try:
        r = TS.dispatch(gate, STEP)
    finally:
        gate.close()
    assert r["success"] is False and "unavailable" in r["failure_reason"] and body.calls == []


def test_ready_backend_goes_through_gate_journal(tmp_path, readiness):
    class Ready(RecordingBody):
        def observe_full(self):
            return {}
        def safe_stop(self):
            return {"acknowledged": True, "quiescent": True}
    body = Ready({"backend": "fixture", "privileged": True, "capabilities": sorted(readiness.REQUIRED)})
    gate = ActuatorGate("g1_test", body, state_dir=str(tmp_path))
    try:
        r = TS.dispatch(gate, STEP)
    finally:
        gate.close()
    assert ("execute", STEP["action"]) in body.calls
    journal = (tmp_path / "g1_test.journal.jsonl").read_text()
    assert '"phase": "intent"' in journal or '"phase":"intent"' in journal


def test_old_four_capability_declaration_fails_closed(tmp_path, readiness):
    """Pre-#58 four-name declarations lack ambiguous_outcome_reconciliation and must be refused."""
    class Old(RecordingBody):
        def observe_full(self):
            return {}
        def safe_stop(self):
            return {"acknowledged": True}
    body = Old({"backend": "fixture", "privileged": True,
                "capabilities": ["single_actuator_owner", "safe_stop_ack", "session_fencing", "observe_full"]})
    gate = ActuatorGate("g1_test", body, state_dir=str(tmp_path))
    try:
        r = TS.dispatch(gate, STEP)
    finally:
        gate.close()
    assert r["success"] is False and body.calls == []
