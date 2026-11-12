"""Stop acknowledgement is explicit (coordinator/integration finding on PR #51, 2026-11-12): a backend stop() returning
{"acknowledged": False} is a non-empty dict and was read as acked. Only True or {"acknowledged": True} (and not
reported-moving) count. Also: safe_stop() is preferred, exceptions/timeouts are never acks, and the command identity
reaches the backend. Protocol only, no hardware."""
import os, sys, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest

from crossbot.agent.actuation import (ActuatorGate, Fence, call_stop, safe_release, stop_acknowledged, stop_status)
from crossbot.memory.events import EventLog


@pytest.mark.parametrize("result", [
    {"acknowledged": False, "reason": "drive fault"},     # the reported bug: non-empty dict
    {"reason": "no key"}, {}, {"acknowledged": "true"}, {"acknowledged": 1},
    "acknowledged", "ok", 1, [True], None, False,
    {"acknowledged": True, "quiescent": False},           # backend says it is still moving
    {"acknowledged": True, "quiescent": None},
    {"acknowledged": True, "speed": 0.2},                 # residual speed above threshold
    {"acknowledged": True, "speed": "fast"},
])
def test_not_acknowledged(result):
    assert stop_acknowledged(result) is False


@pytest.mark.parametrize("result,quiescent", [
    (True, "unknown"),
    ({"acknowledged": True}, "unknown"),                  # quiescence not reported: recorded as unknown, not assumed
    ({"acknowledged": True, "quiescent": True}, True),
    ({"acknowledged": True, "speed": 0.002}, True),
    ({"acknowledged": True, "quiescent": True, "max_speed": -0.001}, True),
])
def test_acknowledged(result, quiescent):
    st = stop_status(result)
    assert st["acked"] is True and st["quiescent"] == quiescent


class Body:
    def __init__(self, stop_result=True, safe_result=None, raise_in_stop=False, stop_delay=0.0, motion_s=0.6):
        self.stop_result, self.safe_result, self.raise_in_stop, self.stop_delay, self.motion_s = stop_result, safe_result, raise_in_stop, stop_delay, motion_s
        self.halt = threading.Event(); self.calls = []; self.steps = []
        if safe_result is None:
            self.safe_stop = None

    def observe(self):
        return {"facts": []}

    def execute(self, step):
        self.steps.append(step)
        t0 = time.time()
        while time.time() - t0 < self.motion_s and not self.halt.is_set():
            time.sleep(0.01)
        return {"success": not self.halt.is_set(), "failure_reason": None if not self.halt.is_set() else "stopped", "facts": []}

    def stop(self):
        self.calls.append("stop")
        time.sleep(self.stop_delay)
        if self.raise_in_stop:
            raise RuntimeError("controller unreachable")
        self.halt.set()
        return self.stop_result

    def safe_stop(self):  # replaced by None unless safe_result given
        self.calls.append("safe_stop")
        self.halt.set()
        return self.safe_result


def test_call_stop_never_acks_exceptions_timeouts_or_missing_method():
    assert call_stop(Body(raise_in_stop=True), 0.5)["acked"] is False
    st = call_stop(Body(stop_delay=0.5), 0.1)
    assert st["acked"] is False and "did not answer" in st["detail"]
    assert call_stop(object(), 0.1)["acked"] is False


def test_safe_stop_is_preferred_over_stop():
    b = Body(stop_result=True, safe_result={"acknowledged": False, "reason": "brake not engaged"})
    st = call_stop(b, 0.5)
    assert b.calls == ["safe_stop"] and st["method"] == "safe_stop" and st["acked"] is False   # stop() not used to paper over it


def _lease_loss_run(tmp_path, body, lease_s=1.3, margin=1.0):
    t = {"now": None}
    log = EventLog()
    log.offer("t1", "make_cup", "user", recipient=None, required_capabilities=["arm"])
    tok = log.claim("t1", "xarm7_bimanual", ["arm"], lease_s=lease_s)["token"]
    g = ActuatorGate("xarm7_bimanual", body, state_dir=str(tmp_path), stop_ack_timeout_s=0.3, watchdog_s=0.02,
                     fence_provider=lambda: Fence(log, "t1", "xarm7_bimanual", tok, lease_margin_s=margin))
    r = g.execute({"action": "press", "target": "machine"})
    return g, log, tok, r


def test_dict_refusal_from_backend_keeps_the_claim(tmp_path):
    b = Body(stop_result={"acknowledged": False, "reason": "drive fault"}, motion_s=1.0)
    g, log, tok, r = _lease_loss_run(tmp_path, b)
    assert r.get("ambiguous") and r["stop_acked"] is False and "NOT acknowledged" in r["failure_reason"]
    assert g.ready_to_release() is False
    rel = safe_release(g, log, "t1", "xarm7_bimanual", tok, reason="test")
    assert rel["released"] is False                                               # never handed over after a refused stop
    rec = [x for x in g.journal.records if x["phase"] == "stopped"][-1]
    assert rec["acked"] is False and "drive fault" in rec["detail"] and rec["method"] == "stop"
    g.close()


def test_acknowledged_dict_without_quiescence_is_acked_and_recorded_unknown(tmp_path):
    b = Body(stop_result={"acknowledged": True}, motion_s=1.0)
    g, log, tok, r = _lease_loss_run(tmp_path, b)
    assert r["stop_acked"] is True and g.ready_to_release() is True
    rec = [x for x in g.journal.records if x["phase"] == "stopped"][-1]
    assert rec["acked"] is True and rec["quiescent"] == "unknown"
    g.close()


def test_command_identity_reaches_the_backend(tmp_path):
    log = EventLog()
    log.offer("t1", "make_cup", "user", recipient=None, required_capabilities=["arm"])
    tok = log.claim("t1", "xarm7_bimanual", ["arm"], lease_s=60)["token"]
    b = Body(motion_s=0.0)
    g = ActuatorGate("xarm7_bimanual", b, state_dir=str(tmp_path), fence_provider=lambda: Fence(log, "t1", "xarm7_bimanual", tok))
    step = {"action": "press", "target": "machine"}
    r = g.execute(step)
    sent = b.steps[-1]["_cmd"]
    assert sent == {"cmd_id": r["cmd_id"], "robot": "xarm7_bimanual", "task_id": "t1", "token": tok,
                    "token_version": int(tok.rsplit("#", 1)[1])}
    assert "_cmd" not in step                                                     # caller's step untouched
    intent = [x for x in g.journal.records if x["phase"] == "intent"][-1]
    assert intent["cmd_id"] == sent["cmd_id"] and intent["token"] == tok
    g.close()
