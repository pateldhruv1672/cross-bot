"""At-least-once handover vs physical effects (issue #12 follow-up): single local actuator owner, stale commands,
lease-loss stop + ack before release, crash after actuation before the event, takeover reconciliation.
Deterministic: fake/symbolic bodies, in-process EventLog. Protocol logic only, NOT physical handover success."""
import os, subprocess, sys, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest

from crossbot.agent.actuation import (ACTUATION_NOTE, ActuatorBusy, ActuatorGate, EffectVerifier, Fence, catalog_effects,
                                      prior_actuation, safe_release, takeover_check)
from crossbot.memory.events import EventLog, TransitionRefused

REPO = os.path.join(os.path.dirname(__file__), "..")


class Crash(BaseException):
    """Simulated process death (not caught by the gate, like SIGKILL between actuation and bookkeeping)."""


class FakeArm:
    """One cup, one machine button. press -> coffee brewing; pick cup -> held. Counts physical actuations."""
    def __init__(self, crash_after_effect=False, crash_before_effect=False, motion_s=0.0, ack_stop=True):
        self.state = {("cup", "held_by"): None, ("machine", "state"): "idle"}
        self.actuations, self.crash_after, self.crash_before = [], crash_after_effect, crash_before_effect
        self.motion_s, self.ack_stop, self.stopped = motion_s, ack_stop, threading.Event()

    def observe(self):
        return {"facts": [{"subject": s, "predicate": p, "obj": o} for (s, p), o in self.state.items() if o is not None]
                + ([{"subject": "cup", "predicate": "held_by", "obj": "free"}] if self.state[("cup", "held_by")] is None else []),
                "entities": []}

    def execute(self, step):
        if self.crash_before:
            raise Crash("died before moving")
        t0 = time.time()
        while time.time() - t0 < self.motion_s:                 # a long motion that a stop can cut short
            if self.stopped.is_set():
                return {"success": False, "failure_reason": "stopped", "facts": []}
            time.sleep(0.01)
        self.actuations.append((step["action"], step.get("target")))
        if step["action"] == "press":
            self.state[("machine", "state")] = "activated"
        elif step["action"] == "pick":
            self.state[("cup", "held_by")] = "arm"
        if self.crash_after:
            raise Crash("died after moving, before the outcome was recorded")
        return {"success": True, "failure_reason": None, "facts": []}

    def stop(self):
        self.stopped.set()
        return self.ack_stop


EFFECTS = {"press": [("machine", "state", "activated")], "pick": [("cup", "held_by", "arm")]}


def verifier_for(arm):
    return EffectVerifier(lambda c: EFFECTS.get(c["action"], []), arm.observe)


def test_single_local_actuator_owner(tmp_path):
    g = ActuatorGate("xarm7_bimanual", FakeArm(), state_dir=str(tmp_path))
    with pytest.raises(ActuatorBusy):
        ActuatorGate("xarm7_bimanual", FakeArm(), state_dir=str(tmp_path))       # same robot, same machine: refused
    other = ActuatorGate("g1", FakeArm(), state_dir=str(tmp_path))                # another robot is independent
    code = ("import sys; sys.path.insert(0, %r)\nfrom crossbot.agent.actuation import ActuatorGate, ActuatorBusy\n"
            "try:\n    ActuatorGate('xarm7_bimanual', object(), state_dir=%r); print('ACQUIRED')\nexcept ActuatorBusy: print('BUSY')\n") % (REPO, str(tmp_path))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60).stdout.strip()
    assert out == "BUSY"                                                          # a second PROCESS cannot command the arm
    g.close()
    ActuatorGate("xarm7_bimanual", FakeArm(), state_dir=str(tmp_path)).close()   # after release it can
    other.close()


def test_crash_after_actuation_before_event_is_not_repeated(tmp_path):
    arm = FakeArm(crash_after_effect=True)
    g = ActuatorGate("xarm7_bimanual", arm, state_dir=str(tmp_path), verifier=verifier_for(arm))
    with pytest.raises(Crash):
        g.execute({"action": "press", "target": "machine"})
    g.close()                                                                      # process gone; journal has intent, no outcome
    arm.crash_after = False
    g2 = ActuatorGate("xarm7_bimanual", arm, state_dir=str(tmp_path), verifier=verifier_for(arm))   # restart
    assert [c["action"] for c in g2.journal.unresolved()] == ["press"]
    r = g2.execute({"action": "press", "target": "machine"})                       # at-least-once redelivery asks again
    assert r["success"] and r.get("reconciled") and r.get("not_executed")
    assert arm.actuations == [("press", "machine")]                                # pressed exactly once physically
    assert g2.journal.unresolved() == []


def test_crash_before_actuation_allows_one_retry_after_fresh_check(tmp_path):
    arm = FakeArm(crash_before_effect=True)
    g = ActuatorGate("xarm7_bimanual", arm, state_dir=str(tmp_path), verifier=verifier_for(arm))
    with pytest.raises(Crash):
        g.execute({"action": "pick", "target": "cup"})
    g.close(); arm.crash_before = False
    g2 = ActuatorGate("xarm7_bimanual", arm, state_dir=str(tmp_path), verifier=verifier_for(arm))
    r = g2.execute({"action": "pick", "target": "cup"})                            # fresh view: cup free -> not done -> retry
    assert r["success"] and not r.get("not_executed") and arm.actuations == [("pick", "cup")]


def test_unknown_outcome_blocks_side_effecting_retry(tmp_path):
    arm = FakeArm(crash_after_effect=True)
    g = ActuatorGate("xarm7_bimanual", arm, state_dir=str(tmp_path))
    with pytest.raises(Crash):
        g.execute({"action": "press", "target": "machine"})
    g.close(); arm.crash_after = False
    blind = EffectVerifier(lambda c: EFFECTS.get(c["action"], []), lambda: {"facts": []})   # camera sees nothing useful
    g2 = ActuatorGate("xarm7_bimanual", arm, state_dir=str(tmp_path), verifier=blind)
    r = g2.execute({"action": "press", "target": "machine"})
    assert not r["success"] and r.get("ambiguous") and "without proof" in r["failure_reason"]
    r = g2.execute({"action": "pick", "target": "cup"})                            # nothing else side-effecting either
    assert not r["success"] and r.get("ambiguous")
    assert g2.execute({"action": "navigate_to", "target": "counter"})["success"] is True   # idempotent motion still allowed
    assert arm.actuations == [("press", "machine"), ("navigate_to", "counter")]


def _claimed(log, agent="xarm7_bimanual", lease_s=30.0):
    log.offer("t1", "make_cup", "user", recipient=None, required_capabilities=["arm"])
    return log.claim("t1", agent, ["arm"], lease_s=lease_s)["token"]


def test_stale_command_refused_before_actuation(tmp_path):
    clock = [1000.0]
    log = EventLog(clock=lambda: clock[0])
    tok1 = _claimed(log, lease_s=30.0)
    arm = FakeArm()
    fence = {"f": Fence(log, "t1", "xarm7_bimanual", tok1, lease_margin_s=5.0)}
    g = ActuatorGate("xarm7_bimanual", arm, state_dir=str(tmp_path), fence_provider=lambda: fence["f"])
    assert g.execute({"action": "pick", "target": "cup"})["success"]
    clock[0] += 31                                                                  # lease expires, task re-offered (token bump)
    tok2 = log.claim("t1", "xarm7_bimanual", ["arm"], lease_s=30.0)["token"]
    assert tok2 != tok1
    r = g.execute({"action": "press", "target": "machine"})                         # a queued command under the OLD claim
    assert not r["success"] and r.get("stale") and arm.actuations == [("pick", "cup")]
    fence["f"] = Fence(log, "t1", "xarm7_bimanual", tok2, lease_margin_s=5.0)
    assert g.execute({"action": "press", "target": "machine"})["success"]
    fence["f"] = Fence(log, "t1", "xarm7_bimanual", tok1, lease_margin_s=5.0)      # older token than one already executed
    r = g.execute({"action": "press", "target": "machine"})
    assert not r["success"] and "older than" in r["failure_reason"]
    with pytest.raises(TransitionRefused):
        log.complete("t1", "xarm7_bimanual", tok1, evidence=["x"])                  # store fencing rejects the stale write too


def test_lease_loss_stops_motion_and_release_waits_for_ack(tmp_path):
    clock = [1000.0]
    log = EventLog(clock=lambda: clock[0])
    tok = _claimed(log, lease_s=10.0)
    arm = FakeArm(motion_s=2.0, ack_stop=True)
    g = ActuatorGate("xarm7_bimanual", arm, state_dir=str(tmp_path), verifier=verifier_for(arm),
                     fence_provider=lambda: Fence(log, "t1", "xarm7_bimanual", tok, lease_margin_s=3.0))
    threading.Timer(0.2, lambda: clock.__setitem__(0, clock[0] + 8.0)).start()     # lease now ends in 2 s < margin
    t0 = time.time()
    r = g.execute({"action": "pick", "target": "cup"})
    assert time.time() - t0 < 1.5                                                    # cut short, did not run 2 s
    assert not r["success"] and r["stop_acked"] and r.get("ambiguous") and arm.actuations == []
    assert g.ready_to_release()
    assert safe_release(g, log, "t1", "xarm7_bimanual", tok, "lease margin")["released"]
    assert log.get("t1")["status"] == "offered"


def test_no_release_without_stop_ack(tmp_path):
    clock = [1000.0]
    log = EventLog(clock=lambda: clock[0])
    tok = _claimed(log, lease_s=10.0)
    arm = FakeArm(motion_s=1.0, ack_stop=False)                                     # stop is not acknowledged
    g = ActuatorGate("xarm7_bimanual", arm, state_dir=str(tmp_path), stop_ack_timeout_s=0.3,
                     fence_provider=lambda: Fence(log, "t1", "xarm7_bimanual", tok, lease_margin_s=3.0))
    threading.Timer(0.1, lambda: clock.__setitem__(0, clock[0] + 8.0)).start()
    r = g.execute({"action": "pick", "target": "cup"})
    assert not r["stop_acked"] and not g.ready_to_release()
    out = safe_release(g, log, "t1", "xarm7_bimanual", tok, "lost lease")
    assert not out["released"] and log.get("t1")["claimed_by"] == "xarm7_bimanual"   # claim kept; nobody takes over early


def test_takeover_reconciles_previous_claimants_actuation():
    """xArm A announced 'pick cup' then died; after lease expiry xArm B (another local agent) claims. B must not pick
    again if the cup is already held; must not act at all if the outcome cannot be established."""
    clock = [1000.0]
    log = EventLog(clock=lambda: clock[0])
    tok = _claimed(log, agent="arm_a", lease_s=10.0)
    log.accept("t1", "arm_a", tok, {"preconditions_checked": []})
    log.progress("t1", "arm_a", tok, note=f"{ACTUATION_NOTE}arm_a-1 pick cup", lease_s=10.0)
    clock[0] += 11
    tok_b = log.claim("t1", "arm_b", ["arm"], lease_s=10.0)["token"]
    hist = log.history("t1")
    pa = prior_actuation(hist)
    assert pa and pa[0]["action"] == "pick" and pa[0]["by"] == "arm_a"
    arm = FakeArm(); arm.state[("cup", "held_by")] = "arm"
    assert takeover_check(hist, verifier_for(arm))["decision"] == "already_done"
    free = FakeArm()
    assert takeover_check(hist, verifier_for(free))["decision"] == "proceed"
    blind = EffectVerifier(lambda c: EFFECTS.get(c["action"], []), lambda: {"facts": []})
    assert takeover_check(hist, blind)["decision"] == "blocked"
    log.reject("t1", "arm_b", "previous claimant's pick outcome unknown; needs inspection", token=tok_b)


def test_catalog_effects_bind_like_the_world():
    from crossbot.skills import load_catalog
    eff = catalog_effects(load_catalog(), "g1")
    assert ("tray", "on", "table_a") in eff({"action": "place", "target": "tray", "args": {"target": "table_a"}})
    assert ("mug_1", "held_by", "g1") in eff({"action": "pick", "target": "mug_1"})


def test_agent_with_gate_escalates_instead_of_repeating_ambiguous_press(tmp_path):
    pytest.importorskip("langgraph")
    from crossbot.agent.graph import RobotAgent
    from crossbot.memory.canvas import SharedCanvas
    from crossbot.robots.manifests import MANIFESTS
    from crossbot.vlm import ScriptedVLM
    arm = FakeArm(crash_after_effect=True)
    g = ActuatorGate("xarm7_bimanual", arm, state_dir=str(tmp_path))
    with pytest.raises(Crash):
        g.execute({"action": "press", "target": "machine"})
    g.close(); arm.crash_after = False
    blind = EffectVerifier(lambda c: EFFECTS.get(c["action"], []), lambda: {"facts": []})
    gate = ActuatorGate("xarm7_bimanual", arm, state_dir=str(tmp_path), verifier=blind)
    llm = ScriptedVLM({"plan": lambda p, i: {"plan": [{"action": "press", "target": "machine"}], "ledger_updates": []}})
    a = RobotAgent(MANIFESTS["xarm7_bimanual"], gate, SharedCanvas(), llm, analyze_with_vlm=False)
    out = a.run("make coffee", max_steps=8)
    assert out["outcome"] == "escalated" and arm.actuations == [("press", "machine")]


CHILD = r"""
import json, os, sys, time
sys.path.insert(0, %(repo)r)
from crossbot.agent.actuation import ActuatorGate, EffectVerifier
state = %(state)r
class FileArm:
    def observe(self):
        s = json.load(open(state)) if os.path.exists(state) else {}
        return {"facts": [{"subject": "machine", "predicate": "state", "obj": s.get("machine", "idle")}]}
    def execute(self, step):
        s = json.load(open(state)) if os.path.exists(state) else {"presses": 0}
        s["presses"] = s.get("presses", 0) + 1; s["machine"] = "activated"
        json.dump(s, open(state, "w")); os.sync()
        print("ACTUATED", flush=True)
        time.sleep(%(sleep)s)                      # killed here: after the effect, before the outcome is journaled
        return {"success": True, "failure_reason": None, "facts": []}
arm = FileArm()
v = EffectVerifier(lambda c: [("machine", "state", "activated")], arm.observe)
g = ActuatorGate("xarm7_bimanual", arm, state_dir=%(dir)r, verifier=v)
r = g.execute({"action": "press", "target": "machine"})
print("RESULT", json.dumps({k: r.get(k) for k in ("success", "reconciled", "not_executed")}), flush=True)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="SIGKILL semantics")
def test_sigkill_after_actuation_before_outcome_real_process(tmp_path):
    import json, signal
    state, d = str(tmp_path / "arm_state.json"), str(tmp_path / "act")
    p = subprocess.Popen([sys.executable, "-c", CHILD % {"repo": REPO, "state": state, "dir": d, "sleep": 30}], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "ACTUATED"
    p.send_signal(signal.SIGKILL); p.wait(timeout=10)                       # real crash: no Python cleanup, no outcome
    out = subprocess.run([sys.executable, "-c", CHILD % {"repo": REPO, "state": state, "dir": d, "sleep": 0}],
                         capture_output=True, text=True, timeout=60).stdout          # restarted process, same delivery again
    res = json.loads(out.split("RESULT", 1)[1])
    assert res == {"success": True, "reconciled": res["reconciled"], "not_executed": True} and res["reconciled"]
    assert json.load(open(state))["presses"] == 1                           # the button was pressed once, not twice


def test_runtime_can_record_step_level_reconciliation(tmp_path):
    arm = FakeArm(crash_after_effect=True)
    g = ActuatorGate("xarm7_bimanual", arm, state_dir=str(tmp_path))
    with pytest.raises(Crash):
        g.execute({"action": "press", "target": "machine"})
    g.close(); arm.crash_after = False
    g2 = ActuatorGate("xarm7_bimanual", arm, state_dir=str(tmp_path))            # no verifier: gate alone would say unknown
    cmd = g2.journal.unresolved()[0]
    with pytest.raises(ValueError):
        g2.mark_reconciled(cmd["cmd_id"], "unknown", "x")
    with pytest.raises(ValueError):
        g2.mark_reconciled(cmd["cmd_id"], "done", "  ")                            # evidence is required
    with pytest.raises(KeyError):
        g2.mark_reconciled("nope", "done", "x")
    g2.mark_reconciled(cmd["cmd_id"], "done", "step 0 effects state(machine)=activated in fresh observe_full")
    assert g2.journal.unresolved() == []
    r = g2.execute({"action": "press", "target": "machine"})                       # not blocked; a NEW press is a new command
    assert r["success"] and arm.actuations == [("press", "machine"), ("press", "machine")]
    g2.close()
