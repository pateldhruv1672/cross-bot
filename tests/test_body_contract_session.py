"""Session binding of body contract reports (crossbot.body_contract/v1.1, review r5 2026-11-12): a report proves protocol
conformance only for the live adapter session it was run for. Every negative case must REFUSE; the one positive is a
same-session physics report, accepted for simulation only. No report ever authorizes hardware motion."""
import copy, json, os, sys, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest

from crossbot.agent.body_contract import (SCHEMA, SCHEMA_V1, ContractCase, ContractSession, NonceReused, code_hash_of,
                                          contract_session_of, missing_capabilities, report_id_of, report_problem, run_contract)

ROBOT = "xarm7_bimanual"
CODE = "sha256:" + "a" * 64


class World:
    def __init__(self):
        self.state = {("machine", "state"): "idle"}


class Arm:
    """Conforming fake adapter (full observation, acknowledged safe_stop, long command) holding a ContractSession."""

    def __init__(self, w, session_id="isaac-stage-1", code_hash=CODE, started=None):
        self.w, self._stop = w, threading.Event()
        self.contract_session = ContractSession("tests.Arm", code_hash, session_id, started)

    def observe(self):
        return {"facts": [{"subject": s, "predicate": p, "obj": o} for (s, p), o in self.w.state.items()], "entities": []}

    def execute(self, step):
        self._stop.clear(); t0 = time.time()
        while time.time() - t0 < 0.8:
            if self._stop.is_set():
                return {"success": False, "failure_reason": "stopped", "facts": []}
            time.sleep(0.01)
        self.w.state[("machine", "state")] = "activated"
        return {"success": True, "failure_reason": None, "facts": []}

    def safe_stop(self):
        self._stop.set()
        return {"acknowledged": True, "quiescent": True}


EFFECTS = lambda c: [("machine", "state", "activated")] if c.get("action") == "press" else []


def case(backend="physics", code_hash=CODE):
    def setup():
        w = World()
        return lambda: Arm(w, session_id="copy", code_hash=code_hash)
    return ContractCase(ROBOT, setup, {"action": "press", "target": "machine"}, EFFECTS, backend=backend, stop_ack_timeout_s=0.5)


@pytest.fixture(scope="module")
def bound():
    """One live adapter and a report run for it on a physics backend (checks take ~3 s, so shared)."""
    live = Arm(World())
    return live, run_contract(case(), bind=live)


def check(rep, adapter, backend_kind="physics", **kw):
    return report_problem(rep, adapter, ROBOT, backend_kind, **kw)


# -- the one positive ---------------------------------------------------------------------------------------------------
def test_same_live_session_physics_report_is_accepted_for_simulation_only(bound):
    live, rep = bound
    assert rep["schema"] == SCHEMA and missing_capabilities(rep) == []
    assert rep["subject"]["session_id"] == "isaac-stage-1" and rep["subject"]["instance_id"] == live.contract_session.identity()["instance_id"]
    assert rep["tested_code_hashes"] == [CODE] and rep["nonce"] and rep["hmac"] and rep["report_id"] == report_id_of(rep)
    assert check(rep, live) is None
    assert "never hardware" in rep["scope"] and "never authorizes hardware motion" in rep["note"]
    stored = json.loads(json.dumps(rep))                       # survives JSON storage within the same live session
    assert check(stored, live) is None


def test_wrapped_adapter_is_unwrapped(bound):
    live, rep = bound

    class GuardedBody:                                         # runtime wrapper (#58) keeps the adapter in .b
        def __init__(self, b): self.b = b
    assert check(rep, GuardedBody(live)) is None


# -- negatives: each must refuse ------------------------------------------------------------------------------------------
def test_other_instance_same_session_refused(bound):
    _, rep = bound
    other = Arm(World())                                       # same robot, backend, adapter, code and session id
    assert "another adapter instance" in check(rep, other)


def test_other_session_refused(bound):
    live, rep = bound
    r = copy.deepcopy(rep); r["subject"]["session_id"] = "isaac-stage-2"
    r["report_id"] = report_id_of(r)
    assert "another actuator session" in check(r, live)


def test_pre_restart_report_after_restart_refused(bound):
    _, rep = bound
    restarted = Arm(World(), session_id="isaac-stage-1-restart")   # restart: new instance, session, key
    why = check(rep, restarted)
    assert why and "another" in why


def test_replay_predating_session_refused():
    live = Arm(World(), started=time.time() + 3600)            # session started after the report below was produced
    rep = run_contract(case(), bind=live)
    rep["at"] = time.time()
    assert rep["at"] < live.contract_session.identity()["session_started_at"]
    assert "predates the live session" in check(rep, live, now=time.time() + 3601)


def test_nonce_never_issued_refused(bound):
    live, rep = bound
    r = copy.deepcopy(rep); r["nonce"] = "0" * 32
    r["report_id"] = report_id_of(r)
    assert "not issued by this adapter session" in check(r, live)


def test_nonce_reuse_refused(bound):
    live, rep = bound
    with pytest.raises(NonceReused):                           # the session refuses to bind the nonce to a second report
        live.contract_session.attest("sha256:" + "b" * 64, rep["nonce"])
    r = copy.deepcopy(rep); r["at"] = rep["at"] + 1.0          # a different report presented under the used nonce
    r["report_id"] = report_id_of(r)
    r["hmac"] = rep["hmac"]
    assert "nonce reuse" in check(r, live)


def test_code_hash_mismatch_refused(bound):
    live, rep = bound
    r = copy.deepcopy(rep); r["subject"]["code_hash"] = "sha256:" + "c" * 64
    r["report_id"] = report_id_of(r)
    assert "code_hash does not match" in check(r, live)


def test_checks_on_other_code_refused():
    live = Arm(World())
    rep = run_contract(case(code_hash="sha256:" + "d" * 64), bind=live)   # checks drove different adapter code
    assert missing_capabilities(rep) == []
    assert "drove other adapter code" in check(rep, live)


def test_tampered_results_refused(bound):
    live, rep = bound
    r = copy.deepcopy(rep); r["results"]["safe_stop_ack"]["detail"] = "edited"
    assert "tampered" in check(r, live)
    r["report_id"] = report_id_of(r)                           # recomputing the plain hash is not enough: the session bound
    assert "already bound to another report" in check(r, live) # this nonce to the original report_id
    r3 = copy.deepcopy(rep); r3["hmac"] = "0" * 64             # intact content, forged MAC
    assert "HMAC does not verify" in check(r3, live)
    r2 = copy.deepcopy(rep); r2.pop("hmac")
    assert "no nonce/HMAC" in check(r2, live)


def test_failed_capability_cannot_be_flipped(bound):
    live, rep = bound
    r = copy.deepcopy(rep); r["results"]["observe_full"]["passed"] = False
    assert "has not passed" in check(r, live)


def test_missing_session_id_refused(bound):
    live, rep = bound
    no_session = Arm(World(), session_id=None)
    assert "no contract session id" in check(rep, no_session)
    assert "no contract session id" in check(rep, object())   # adapter without any identity
    r = copy.deepcopy(rep); r["subject"]["session_id"] = None
    r["report_id"] = report_id_of(r)
    assert "no session id" in check(r, live)


def test_real_backend_refused_even_with_valid_session():
    live = Arm(World())
    rep = run_contract(case(backend="real"), allow_motion=True, bind=live)   # fake body: nothing physical moves here
    assert missing_capabilities(rep) == [] and rep["subject"]["session_id"]
    why = check(rep, live, backend_kind="real")
    assert why and "real-backend execution is not authorized" in why and "never authorizes hardware motion" in why


def test_v1_and_unbound_reports_refused(bound):
    live, rep = bound
    r = copy.deepcopy(rep); r["schema"] = SCHEMA_V1
    assert missing_capabilities(r) == []                       # v1 stays readable
    assert "no session binding" in check(r, live)
    unbound = run_contract(case())
    assert unbound["subject"] is None and "unbound" in check(unbound, live)
    assert "no crossbot.body_contract report" in check(None, live)


def test_existing_policy_kept(bound):
    live, rep = bound
    assert "for robot" in report_problem(rep, live, "unitree_g1", "physics")
    assert "does not match the adapter's backend kind" in check(rep, live, backend_kind="symbolic")
    assert "no backend kind" in check(rep, live, backend_kind=None)
    assert "h old" in check(rep, live, now=rep["at"] + 8 * 24 * 3600)
    assert "future" in check(rep, live, now=rep["at"] - 120)


def test_symbolic_only_privileged_evaluation():
    live = Arm(World())
    rep = run_contract(case(backend="symbolic"), bind=live)
    assert "privileged_evaluation" in check(rep, live, backend_kind="symbolic")
    assert check(rep, live, backend_kind="symbolic", execution_mode="privileged_evaluation", privileged=True) is None


def test_bind_requires_a_session_and_key_is_private():
    with pytest.raises(ValueError):
        run_contract(case(), bind=object())
    s = ContractSession("x", CODE, "s1")
    assert "key" not in repr(s).lower() and "key" not in json.dumps(s.identity())
    assert contract_session_of(type("G", (), {"body": type("A", (), {"contract_session": s})()})()) is s


def test_code_hash_of_changes_with_source(tmp_path):
    f = tmp_path / "adapter.py"; f.write_text("A = 1\n")
    h1 = code_hash_of(str(f)); f.write_text("A = 2\n")
    assert h1 != code_hash_of(str(f)) and code_hash_of(ContractSession).startswith("sha256:")
