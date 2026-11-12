"""Session binding of body contract reports (crossbot.body_contract/v1.1; review r5 and the safety review of #62,
2026-11-12). A report proves protocol conformance (isolated clone checks + a non-moving live probe) only for the live
adapter session it was run for, and only while it is that session's latest report. Every negative case must REFUSE;
the positive is a same-session physics report, accepted for simulation only. No report ever authorizes hardware.
The reviewer's adversarial probes (B1-B5, N1-N4) are kept below as regressions: each former gap now refuses."""
import copy, importlib.util, json, os, pickle, sys, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest

import crossbot.agent.body_contract as bc
from crossbot.agent.body_contract import (SCHEMA, SCHEMA_UNBOUND, SCHEMA_V1, ContractCase, ContractSession, MotionNotAuthorized,
                                          NonceReused, code_hash_of, contract_session_of, missing_capabilities, report_id_of,
                                          report_problem, run_contract)

ROBOT = "xarm7_bimanual"
EFFECTS = lambda c: [("machine", "state", "activated")] if c.get("action") == "press" else []


class World:
    """One isolated simulated world; `stage` is its actuator-session id (like an Isaac stage instance); `now()` is its
    own sim clock (seconds since the stage started, NOT wall time)."""
    n = 0

    def __init__(self, break_stop=False):
        World.n += 1
        self.stage, self.break_stop = f"stage-{World.n}", break_stop
        self.state = {("machine", "state"): "idle"}
        self.t0 = time.monotonic()
        self.frozen = None                                     # a cached observation returned forever (frozen feed)

    def now(self):
        if getattr(self, "paused_at", None) is not None:
            return self.paused_at                              # sim paused: clock and feed both frozen
        return time.monotonic() - self.t0


class Arm:
    """Conforming fake adapter (full observation, acknowledged quiescent safe_stop, long command) with a session."""

    def __init__(self, w, backend_kind="physics", decl=None, session_id=..., track=True):
        self.w, self._stop = w, threading.Event()
        self.calls = {"execute": 0, "safe_stop": 0}
        if decl is not None:
            self.contract = {"backend_kind": decl}
        sid = w.stage if session_id is ... else session_id
        self.contract_session = ContractSession(self, sid, backend_kind,
                                                current_session_id=(lambda: self.w.stage) if track else None)

    sensor_clock = "sim_time"

    def now(self):
        return self.w.now()

    def observe(self):
        if self.w.frozen is not None:
            return self.w.frozen
        return {"facts": [{"subject": s, "predicate": p, "obj": o} for (s, p), o in self.w.state.items()], "entities": [],
                "stamp": self.w.now(), "clock": "sim_time"}

    def execute(self, step):
        self.calls["execute"] += 1
        self._stop.clear(); t0 = time.time()
        while time.time() - t0 < 0.8:
            if self._stop.is_set() and not self.w.break_stop:
                return {"success": False, "failure_reason": "stopped", "facts": []}
            time.sleep(0.01)
        self.w.state[("machine", "state")] = "activated"
        return {"success": True, "failure_reason": None, "facts": []}

    def safe_stop(self):
        self.calls["safe_stop"] += 1
        self._stop.set()
        ok = not self.w.break_stop
        return {"acknowledged": ok, "quiescent": ok}


class BrokenLiveArm(Arm):
    """A DIFFERENT adapter class whose stop is never acknowledged (reviewer probe B2)."""

    def safe_stop(self):
        self.calls["safe_stop"] += 1
        return {"acknowledged": False, "quiescent": False}


def case(backend="physics", clone_kind="physics", made=None, world_factory=World, cls=Arm, **kw):
    def setup():
        w = world_factory()

        def mk():
            a = cls(w, backend_kind=clone_kind if clone_kind in bc.BACKEND_KINDS else "physics",
                    decl=None if clone_kind in bc.BACKEND_KINDS else clone_kind, **kw)
            if made is not None:
                made.append(a)
            return a
        return mk
    return ContractCase(ROBOT, setup, {"action": "press", "target": "machine"}, EFFECTS, backend=backend, stop_ack_timeout_s=0.5)


@pytest.fixture(scope="module")
def bound():
    """One live adapter and its report (physics). Tests using it must not start another run on its session."""
    made = []
    live = Arm(World())
    return live, run_contract(case(made=made), bind=live), made


def check(rep, adapter, backend_kind=None, **kw):
    return report_problem(rep, adapter, ROBOT, backend_kind, **kw)


def rehash(r):
    r["report_id"] = report_id_of(r)
    return r


# -- positive --------------------------------------------------------------------------------------------------------------
def test_same_live_session_physics_report_is_accepted_for_simulation_only(bound):
    live, rep, made = bound
    assert rep["schema"] == SCHEMA and missing_capabilities(rep) == [] and rep["takeover_ready"]
    ident = live.contract_session.identity()
    assert rep["subject"]["session_id"] == ident["session_id"] and rep["subject"]["instance_id"] == ident["instance_id"]
    assert rep["subject"]["backend_kind"] == "physics" and rep["checker_hash"] == bc.checker_hash()
    assert check(rep, live) is None and check(rep, live, "physics") is None
    assert "never hardware" in rep["scope"] and "never authorizes hardware motion" in rep["note"]
    assert check(json.loads(json.dumps(rep)), live) is None


def test_repeated_and_concurrent_checks_stay_valid(bound):
    live, rep, _ = bound
    assert all(check(rep, live) is None for _ in range(30))
    out = []
    ts = [threading.Thread(target=lambda: out.append(check(copy.deepcopy(rep), live))) for _ in range(12)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert out == [None] * 12


def test_wrapped_adapter_is_unwrapped(bound):
    live, rep, _ = bound

    class GuardedBody:                                         # runtime wrapper (#58) keeps the adapter in .b
        def __init__(self, b): self.b = b
    assert check(rep, GuardedBody(live)) is None


# -- B1: clone evidence + live probe ---------------------------------------------------------------------------------------
def test_b1_clones_recorded_and_live_adapter_probed_without_motion(bound):
    live, rep, made = bound
    ident = live.contract_session.identity()
    assert made and rep["tested"] and len(rep["tested"]) == len({m.contract_session.identity()["instance_id"] for m in made})
    assert all(t["session_id"] != ident["session_id"] and t["adapter_id"] == ident["adapter_id"] for t in rep["tested"])
    assert rep["live_probe"]["passed"] and rep["live_probe"]["instance_id"] == ident["instance_id"]
    assert live.calls["execute"] == 0 and live.calls["safe_stop"] == 1      # never commanded; one idle stop


def test_b1_live_session_that_cannot_ack_an_idle_stop_is_refused():
    live = Arm(World(break_stop=True))                         # clones (own worlds) pass; the live actuator does not
    rep = run_contract(case(), bind=live)
    assert missing_capabilities(rep) == [] and not rep["takeover_ready"] and not rep["live_probe"]["passed"]
    assert "no passing live probe" in check(rep, live) and live.calls["execute"] == 0


def test_b1_report_without_live_probe_refused(bound):
    live, rep, _ = bound
    r = copy.deepcopy(rep); r["live_probe"] = None
    assert "no passing live probe" in check(rehash(r), live)


def test_b1_setup_must_not_return_the_live_adapter():
    live = Arm(World())
    c = ContractCase(ROBOT, lambda: (lambda: live), {"action": "press", "target": "machine"}, EFFECTS, backend="physics", stop_ack_timeout_s=0.5)
    rep = run_contract(c, bind=live)
    assert all("isolated instances" in v["detail"] for v in rep["results"].values()) and live.calls["execute"] == 0
    assert check(rep, live) is not None


def test_b1_clone_sharing_the_live_actuator_session_refused():
    live = Arm(World())
    def same_stage():
        w = World(); w.stage = live.w.stage                    # clone attached to the live actuator session id
        return w
    rep = run_contract(case(world_factory=same_stage), bind=live)
    assert missing_capabilities(rep) == []
    assert "share" in check(rep, live)


# -- B2: code hash derived and recomputed ----------------------------------------------------------------------------------
def test_b2_other_live_class_refused():
    live = BrokenLiveArm(World())
    rep = run_contract(case(), bind=live)                      # clones are Arm, live is BrokenLiveArm
    assert "drove other adapter code" in check(rep, live)


def test_b2_code_hash_is_not_caller_supplied():
    with pytest.raises(TypeError):
        ContractSession(object(), "s", "physics", code_hash="sha256:" + "a" * 64)
    a = Arm(World())
    assert a.contract_session.identity()["code_hash"] == code_hash_of(Arm)


def test_b2_adapter_code_change_on_disk_refused(tmp_path):
    src = tmp_path / "probe_adapter_b2.py"
    src.write_text("from test_body_contract_session import Arm\nclass DiskArm(Arm):\n    pass\n")
    sys.path.insert(0, os.path.dirname(__file__))
    spec = importlib.util.spec_from_file_location("probe_adapter_b2", src)
    mod = importlib.util.module_from_spec(spec); sys.modules["probe_adapter_b2"] = mod; spec.loader.exec_module(mod)
    live = mod.DiskArm(World())
    rep = run_contract(case(cls=mod.DiskArm), bind=live)
    assert check(rep, live) is None
    src.write_text(src.read_text() + "# edited\n")
    assert "code changed" in check(rep, live)


def test_b2_subject_hash_and_checker_hash_mismatch_refused(bound):
    live, rep, _ = bound
    r = copy.deepcopy(rep); r["subject"]["code_hash"] = "sha256:" + "c" * 64
    assert "code_hash does not match" in check(rehash(r), live)
    r = copy.deepcopy(rep); r["checker_hash"] = "sha256:" + "e" * 64
    assert "another version of the contract checker" in check(rehash(r), live)


# -- B3: backend kind bound in the session ---------------------------------------------------------------------------------
def test_b3_clones_declaring_real_are_never_commanded():
    made = []
    with pytest.raises(MotionNotAuthorized):
        run_contract(case(clone_kind="real", made=made))       # case says physics, instances say real
    assert all(m.calls["execute"] == 0 for m in made)
    made2 = []
    with pytest.raises(MotionNotAuthorized):
        run_contract(case(clone_kind="hardware", made=made2))  # unknown declared kind
    assert all(m.calls["execute"] == 0 for m in made2)


def test_b3_kind_read_from_session_not_from_caller():
    live = Arm(World(), decl="real")                           # declaration says real, session says physics
    good = Arm(World())
    rep = run_contract(case(), bind=good)
    live.contract_session = None
    live.contract_session = ContractSession(live, live.w.stage, "physics", current_session_id=lambda: live.w.stage)
    assert "declares backend 'real'" in check(rep, live, "physics")
    with pytest.raises(MotionNotAuthorized):
        run_contract(case(), bind=live)                        # a bound adapter declaring real is never driven/probed
    assert live.calls == {"execute": 0, "safe_stop": 0}
    live2 = Arm(World(), backend_kind="real")
    for c in (case(backend="real"), case()):                  # bound real session, with or without a matching case
        with pytest.raises(MotionNotAuthorized):
            run_contract(c, bind=live2)
    assert live2.calls == {"execute": 0, "safe_stop": 0}
    with pytest.raises(ValueError):
        run_contract(case(), bind=Arm(World(), backend_kind="symbolic"))   # bound kind != case.backend
    with pytest.raises(ValueError):
        ContractSession(object(), "s", "hardware")


def test_b3_real_backend_refused_even_with_valid_session():
    live = Arm(World(), backend_kind="real")
    rep = run_contract(case(backend="real", clone_kind="real"), allow_motion=True, bind=live)   # fakes: nothing physical
    assert missing_capabilities(rep) == [] and rep["live_probe"]["passed"]
    for kind in (None, "real", "physics"):
        why = check(rep, live, kind)
        assert why and ("real-backend execution is not authorized" in why or "live contract session is 'real'" in why)
    assert "never authorizes hardware motion" in check(rep, live)


def test_b3_caller_may_only_restrict(bound):
    live, rep, _ = bound
    assert "live contract session is 'physics'" in check(rep, live, "symbolic")
    for k in ("REAL", " real", "", "hardware"):
        assert check(rep, live, k) is not None


# -- B4: supersession ------------------------------------------------------------------------------------------------------
def test_b4_later_failing_run_revokes_earlier_pass():
    live = Arm(World())
    good = run_contract(case(), bind=live)
    assert check(good, live) is None
    bad = run_contract(case(world_factory=lambda: World(break_stop=True)), bind=live)
    assert "safe_stop_ack" in missing_capabilities(bad) and check(bad, live) is not None
    assert "superseded" in check(good, live)


def test_b4_newer_passing_run_supersedes_and_run_start_revokes():
    live = Arm(World())
    first = run_contract(case(), bind=live)
    second = run_contract(case(), bind=live)
    assert check(second, live) is None and "superseded" in check(first, live)
    live.contract_session._begin_run()                         # a run started (e.g. crashed midway): nothing valid
    assert "in progress" in check(second, live)


# -- B5: no self-verification ----------------------------------------------------------------------------------------------
def test_b5_duck_typed_or_subclassed_sessions_refused(bound):
    live, rep, _ = bound

    class Duck:
        def contract_identity(self): return dict(live.contract_session.identity())
        def contract_attest(self, rid, nonce): return "x"
        def contract_verify(self, rid, nonce, mac): return None
    assert "no genuine ContractSession" in check(rep, Duck())

    class Lenient(ContractSession):
        def _verify(self, *a, **k): return None

    class Sub(Arm):
        def __init__(self, w):
            super().__init__(w)
            self.contract_session = Lenient(self, w.stage, "physics", current_session_id=lambda: w.stage)
    assert "no genuine ContractSession" in check(rep, Sub(World()))
    with pytest.raises(ValueError):
        run_contract(case(), bind=Duck())


def test_b5_transplanted_session_refused(bound):
    live, rep, _ = bound

    class Holder:
        pass
    h = Holder(); h.contract_session = live.contract_session   # session object moved onto another adapter
    assert "no genuine ContractSession" in check(rep, h)


# -- required negatives (round 1) ------------------------------------------------------------------------------------------
def test_other_instance_same_session_refused(bound):
    live, rep, _ = bound
    assert "another adapter instance" in check(rep, Arm(live.w))   # same class, robot, backend, code and session id


def test_other_session_and_restart_refused(bound):
    live, rep, _ = bound
    r = copy.deepcopy(rep); r["subject"]["session_id"] = "stage-other"
    assert "another actuator session" in check(rehash(r), live)
    assert "another adapter instance" in check(rep, Arm(World()))   # restart: new instance, session and key


def test_replay_predating_session_refused(bound):
    live, rep, _ = bound
    r = copy.deepcopy(rep); r["at"] = live.contract_session.identity()["session_started_at"] - 3600
    assert "predates the live session" in check(rehash(r), live)


def test_nonce_never_issued_and_reuse_refused(bound):
    live, rep, _ = bound
    r = copy.deepcopy(rep); r["nonce"] = "0" * 32
    assert "HMAC does not verify" in check(rehash(r), live)
    other = Arm(World())
    tok = other.contract_session._begin_run()
    other.contract_session._attest(tok, "sha256:" + "1" * 64, "n-1")
    tok = other.contract_session._begin_run()
    with pytest.raises(NonceReused):
        other.contract_session._attest(tok, "sha256:" + "2" * 64, "n-1")


def test_tampered_results_refused(bound):
    live, rep, _ = bound
    r = copy.deepcopy(rep); r["results"]["safe_stop_ack"]["detail"] = "edited"
    assert "tampered" in check(r, live)
    assert "HMAC does not verify" in check(rehash(r), live)
    r3 = copy.deepcopy(rep); r3["hmac"] = "0" * 64
    assert "HMAC does not verify" in check(r3, live)
    r2 = copy.deepcopy(rep); r2.pop("hmac")
    assert "no nonce/HMAC" in check(r2, live)


def test_failed_capability_cannot_be_flipped(bound):
    live, rep, _ = bound
    r = copy.deepcopy(rep); r["results"]["observe_full"]["passed"] = False
    assert "has not passed" in check(r, live)


def test_missing_session_id_refused(bound):
    live, rep, _ = bound
    assert "no contract session id" in check(rep, Arm(World(), session_id=None))
    assert "no genuine ContractSession" in check(rep, object())
    r = copy.deepcopy(rep); r["subject"]["session_id"] = None
    assert "no session id" in check(rehash(r), live)


def test_v1_and_unbound_reports_refused(bound):
    live, rep, _ = bound
    r = copy.deepcopy(rep); r["schema"] = SCHEMA_V1
    assert missing_capabilities(r) == [] and "no session binding" in check(r, live)
    unbound = run_contract(case())
    assert unbound["schema"] == SCHEMA_UNBOUND and unbound["subject"] is None and missing_capabilities(unbound) == []
    assert "unbound" in check(unbound, live)
    assert "no crossbot.body_contract report" in check(None, live)


def test_existing_policy_kept(bound):
    live, rep, _ = bound
    assert "for robot" in report_problem(rep, live, "unitree_g1")
    assert "h old" in check(rep, live, now=rep["at"] + 9 * 3600)            # 8 h cap
    assert "future" in check(rep, live, now=rep["at"] - 120)
    assert "h old" in check(rep, live, max_age_s=0.0)


def test_symbolic_only_privileged_evaluation():
    live = Arm(World(), backend_kind="symbolic")
    rep = run_contract(case(backend="symbolic", clone_kind="symbolic"), bind=live)
    assert "privileged_evaluation" in check(rep, live)
    assert check(rep, live, execution_mode="privileged_evaluation", privileged=True) is None


# -- N1-N4 hardening -------------------------------------------------------------------------------------------------------
def test_n1_no_public_minting_api():
    s = Arm(World()).contract_session
    assert not hasattr(s, "attest") and not hasattr(s, "verify")
    with pytest.raises(PermissionError):
        s._attest("token", "sha256:" + "f" * 64, "n")


def test_n2_not_copyable_or_picklable_and_fork_refused(bound):
    live, rep, _ = bound
    with pytest.raises(TypeError, match="process-local"):
        pickle.dumps(live.contract_session)
    with pytest.raises(TypeError, match="cannot be copied"):
        copy.deepcopy(live.contract_session)
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            why = check(rep, live) or ""
            os.write(w, b"NO" if "fork" in why else b"OK")
        finally:
            os._exit(0)
    os.waitpid(pid, 0)
    assert os.read(r, 2) == b"NO"
    assert "key" not in repr(live.contract_session).lower() and "key" not in json.dumps(live.contract_session.identity())


class Owner:
    pass


def test_n3_session_clock_is_wall_clock():
    with pytest.raises(ValueError):
        ContractSession(Owner(), "s", "symbolic", session_started_at=time.monotonic())
    skew = ContractSession(Owner(), "s", "symbolic", session_started_at=time.time() + 30)   # small skew tolerated
    assert skew.identity()["clock"] == "wall"
    with pytest.raises(ValueError):
        ContractSession(object(), "s", "symbolic")            # an adapter without locatable source cannot be hashed


def test_n4_reconnect_under_same_adapter_refused():
    live = Arm(World())
    rep = run_contract(case(), bind=live)
    assert check(rep, live) is None
    live.w = World()                                           # actuator/world replaced under the same adapter object
    assert "changed since the contract session was built" in check(rep, live)


def test_code_hash_of_changes_with_source(tmp_path):
    f = tmp_path / "adapter.py"; f.write_text("A = 1\n")
    h1 = code_hash_of(str(f)); f.write_text("A = 2\n")
    assert h1 != code_hash_of(str(f)) and code_hash_of(ContractSession).startswith("sha256:")
    assert code_hash_of(Arm) != code_hash_of(BrokenLiveArm)    # class identity is part of the hash


# -- round 2: R1-R5 (review of 46c9184) ----------------------------------------------------------------------------------
class NoDecl:
    """Clone with no contract session and no backend declaration; records every command it receives."""
    executed = []

    def __init__(self, w, **kw):
        self.w = w

    def observe(self):
        return {"facts": [{"subject": "machine", "predicate": "state", "obj": "idle"}], "entities": []}

    def execute(self, step):
        NoDecl.executed.append(step)
        return {"success": True, "failure_reason": None, "facts": []}

    def safe_stop(self):
        return {"acknowledged": True, "quiescent": True}


def test_r1_undeclared_clone_refused_before_any_command():
    NoDecl.executed = []
    live = Arm(World())

    def setup():
        w = World()
        return lambda: NoDecl(w)
    c = ContractCase(ROBOT, setup, {"action": "press", "target": "machine"}, EFFECTS, backend="physics", stop_ack_timeout_s=0.5)
    with pytest.raises(bc.UndeclaredInstance):
        run_contract(c, bind=live)
    assert NoDecl.executed == [] and live.calls == {"execute": 0, "safe_stop": 0}
    good = Arm(World())
    rep = run_contract(case(), bind=good)
    c2 = ContractCase(ROBOT, setup, {"action": "press", "target": "machine"}, EFFECTS, backend="physics", stop_ack_timeout_s=0.5)
    with pytest.raises(bc.UndeclaredInstance):
        run_contract(c2, bind=good)                            # a run that raised still revoked the earlier report
    assert "not the current report" in check(rep, good)


def test_r1_session_without_declared_kind_is_impossible():
    with pytest.raises(ValueError):
        ContractSession(Owner(), "s", None)


def _probe_fail(live, rep):
    assert missing_capabilities(rep) == [] and not rep["live_probe"]["passed"] and not rep["takeover_ready"]
    assert "no passing live probe" in check(rep, live) and live.calls["execute"] == 0
    return rep["live_probe"]["detail"]


def test_r2_frozen_live_feed_refused():
    w = World()
    live = Arm(w)
    w.paused_at = w.now()                                      # stamps never advance (paused sim / frozen driver)
    assert "did not advance" in _probe_fail(live, run_contract(case(), bind=live))


def test_r2_stale_empty_wrong_clock_and_unstamped_observations_refused():
    w = World(); live = Arm(w)
    w.frozen = {"facts": [{"subject": "m", "predicate": "s", "obj": "o"}], "stamp": w.now() - 3600.0, "clock": "sim_time"}
    assert "stale feed" in _probe_fail(live, run_contract(case(), bind=live))
    w = World(); live = Arm(w); w.frozen = {"facts": [], "stamp": w.now()}
    assert "no facts" in _probe_fail(live, run_contract(case(), bind=live))
    w = World(); live = Arm(w); w.frozen = {"facts": [{"subject": "m", "predicate": "s", "obj": "o"}], "stamp": w.now(), "clock": "wall"}
    assert "not the adapter's sensor clock" in _probe_fail(live, run_contract(case(), bind=live))
    w = World(); live = Arm(w); w.frozen = {"facts": [{"subject": "m", "predicate": "s", "obj": "o"}]}
    assert "no finite capture stamp" in _probe_fail(live, run_contract(case(), bind=live))
    w = World(); live = Arm(w); w.frozen = {"facts": [{"subject": "m", "predicate": "s", "obj": "o"}], "stamp": w.now() + 50.0}
    assert "ahead of the sensor clock" in _probe_fail(live, run_contract(case(), bind=live))


def test_r2_no_declared_sensor_clock_refused():
    class NoClock(Arm):
        sensor_clock = None
    live = NoClock(World())
    rep = run_contract(case(cls=NoClock), bind=live)
    assert "declares no sensor clock" in _probe_fail(live, rep)


def test_r2_freshness_never_compares_wall_clock():
    """The sim clock starts near 0 (far from wall time): fresh and advancing in its own clock is accepted."""
    live = Arm(World())
    rep = run_contract(case(), bind=live)
    obs = rep["live_probe"]["observations"]
    assert rep["live_probe"]["passed"] and obs[0]["stamp"] < 1e6 and obs[1]["stamp"] > obs[0]["stamp"]
    assert check(rep, live) is None


def _gate(adapter, tmp_path):
    from crossbot.agent.actuation import ActuatorGate
    return ActuatorGate(ROBOT, adapter, state_dir=str(tmp_path))


def test_r3_feature_start_refreshes_probe_and_report_checks_stay_pure(tmp_path):
    live = Arm(World())
    rep = run_contract(case(), bind=live)
    g = _gate(live, tmp_path)
    try:
        stops = live.calls["safe_stop"]
        assert all(check(rep, g) is None for _ in range(20)) and live.calls["safe_stop"] == stops   # pure: no probe
        assert bc.feature_problem(rep, g, ROBOT) is None
        assert live.calls["safe_stop"] == stops + 1 and live.calls["execute"] == 0
        assert live.contract_session.last_probe()["passed"] and live.contract_session.last_probe()["kind"] == "feature_start"
    finally:
        g.close()


def test_r3_live_stop_breaks_after_report_refuses_feature_and_revokes(tmp_path):
    live = Arm(World())
    rep = run_contract(case(), bind=live)
    g = _gate(live, tmp_path)
    try:
        assert check(rep, g) is None
        live.w.break_stop = True                               # the live controller stops acknowledging after the report
        why = bc.feature_problem(rep, g, ROBOT)
        assert why and "feature-start live probe failed" in why and live.calls["execute"] == 0
        live.w.break_stop = False
        assert "not the current report" in check(rep, g)      # failed refresh revoked it: rerun the contract
    finally:
        g.close()


def test_r3_probe_never_runs_during_actuation_or_outside_the_gate(tmp_path):
    live = Arm(World())
    rep = run_contract(case(), bind=live)
    assert "ActuatorGate" in bc.refresh_live_probe(live)["detail"]
    assert "ActuatorGate" in bc.feature_problem(rep, live, ROBOT)
    g = _gate(live, tmp_path)
    try:
        g._cmd_lock.acquire()                                  # a command is executing through the gate
        stops = live.calls["safe_stop"]
        try:
            assert "in flight" in bc.feature_problem(rep, g, ROBOT)
        finally:
            g._cmd_lock.release()
        assert live.calls["safe_stop"] == stops
    finally:
        g.close()


def test_r4_physics_session_requires_tracker():
    with pytest.raises(ValueError):
        ContractSession(Owner(), "s", "physics")
    with pytest.raises(ValueError):
        ContractSession(Owner(), "s", "real")
    assert not ContractSession(Owner(), "s", "symbolic").has_tracker()        # privileged evaluation only
    live = Arm(World())
    rep = run_contract(case(), bind=live)
    live.contract_session._current = None                     # tracker removed after binding
    assert "no current_session_id tracker" in check(rep, live)


def test_r5_in_memory_method_replacement_refused():
    class Patched(Arm):
        pass
    live = Patched(World())
    rep = run_contract(case(cls=Patched), bind=live)
    assert check(rep, live) is None
    live.safe_stop = lambda: {"acknowledged": True, "quiescent": True}        # instance-level override
    assert "replaced in memory" in check(rep, live)
    del live.safe_stop
    assert check(rep, live) is None
    Patched.observe = lambda self: {"facts": []}                              # class-level monkeypatch
    assert "replaced in memory" in check(rep, live)



def test_wrapper_held_session_refused_and_probe_problem_is_pure(tmp_path):
    live = Arm(World())
    rep = run_contract(case(), bind=live)

    class Guarded:                                             # runtime GuardedBody shape: adapter at .b
        def __init__(self, b): self.b = b
    gb = Guarded(live)
    assert check(rep, gb) is None
    gb.contract_session = ContractSession(gb, live.w.stage, "physics", current_session_id=lambda: live.w.stage)
    assert "no genuine ContractSession" in check(rep, gb)     # a session on the wrapper never counts
    g = _gate(live, tmp_path)
    try:
        assert "no feature-start live probe" in bc.probe_problem(g)
        stops = live.calls["safe_stop"]
        assert bc.feature_problem(rep, g, ROBOT) is None and bc.probe_problem(g) is None
        assert all(bc.probe_problem(g) is None for _ in range(10)) and live.calls["safe_stop"] == stops + 1
        assert "s old" in bc.probe_problem(g, max_age_s=0.0)
        run_contract(case(), bind=live)                        # a newer report needs a new feature start
        assert "no feature-start live probe" in bc.probe_problem(g)
    finally:
        g.close()



# -- round 4 (review of 5db6565 / e6dcb21): G1 gate coordination, G7/T1 real in-flight command, pre-dispatch check -------
def _run_in_thread(fn):
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("r", fn()))
    th.start()
    return th, out


def test_t1_feature_start_refuses_at_once_during_a_real_in_flight_command(tmp_path):
    live = Arm(World())
    rep = run_contract(case(), bind=live)
    g = _gate(live, tmp_path)
    try:
        th, out = _run_in_thread(lambda: g.execute({"action": "press", "target": "machine"}))   # 0.8 s command
        time.sleep(0.2)
        assert g.in_flight is not None
        stops, t0 = live.calls["safe_stop"], time.monotonic()
        why = bc.feature_problem(rep, g, ROBOT)
        assert time.monotonic() - t0 < 0.3                     # immediate refusal, never a wait for the lock
        assert why and "in flight" in why and live.calls["safe_stop"] == stops
        th.join(5)
        assert out["r"]["success"] is True                    # the command was not interrupted
    finally:
        g.close()


def test_g1_run_contract_refuses_at_once_while_a_gate_command_is_in_flight(tmp_path):
    live = Arm(World())
    rep = run_contract(case(), bind=live)
    g = _gate(live, tmp_path)
    try:
        assert live.contract_session.gate() is g
        th, out = _run_in_thread(lambda: g.execute({"action": "press", "target": "machine"}))
        time.sleep(0.2)
        stops, t0 = live.calls["safe_stop"], time.monotonic()
        with pytest.raises(bc.LiveAdapterBusy):
            run_contract(case(), bind=live)
        assert time.monotonic() - t0 < 0.3 and live.calls["safe_stop"] == stops
        th.join(5)
        assert out["r"]["success"] is True and out["r"].get("failure_reason") is None
        assert check(rep, g) is None                           # refused before the run started: nothing revoked
    finally:
        g.close()
    assert live.contract_session.gate() is None                # a closed gate detaches


def test_g1_command_starting_during_the_clone_checks_fails_the_probe_without_a_stop(tmp_path):
    live = Arm(World())
    g = _gate(live, tmp_path)
    try:
        calls = {"n": 0}
        base = case()

        def setup():
            calls["n"] += 1
            if calls["n"] == 6:                                # last check: a gate command now holds the lock
                assert g._cmd_lock.acquire(blocking=False)
            return base.setup()
        c = ContractCase(ROBOT, setup, base.step, EFFECTS, backend="physics", stop_ack_timeout_s=0.5)
        try:
            rep = run_contract(c, bind=live)
        finally:
            if g._cmd_lock.locked():
                g._cmd_lock.release()
        assert calls["n"] == 6
        assert not rep["live_probe"]["passed"] and "in flight" in rep["live_probe"]["detail"]
        assert rep["live_probe"]["gate"] == "busy" and live.calls == {"execute": 0, "safe_stop": 0}
        assert "no passing live probe" in check(rep, live)
    finally:
        g.close()


def test_g1_probe_records_gate_coordination(tmp_path):
    live = Arm(World())
    assert run_contract(case(), bind=live)["live_probe"]["gate"] == "none attached"
    g = _gate(live, tmp_path)
    try:
        rep = run_contract(case(), bind=live)
        assert rep["live_probe"]["gate"] == "locked" and check(rep, g) is None
    finally:
        g.close()


def test_g2_pre_dispatch_check_runs_inside_the_command_lock(tmp_path):
    live = Arm(World())
    g = _gate(live, tmp_path)
    try:
        seen = {}

        def guard(step):
            seen["locked"] = g._cmd_lock.locked()
            return "session changed (test)"
        g.dispatch_guard = guard
        r = g.execute({"action": "press", "target": "machine"})
        assert r["not_executed"] and r["session_refused"] and "session changed" in r["failure_reason"]
        assert seen["locked"] is True and live.calls["execute"] == 0
        assert not [x for x in g.journal.records if x.get("phase") == "intent"]       # nothing journaled as dispatched
        g.dispatch_guard = lambda step: (_ for _ in ()).throw(RuntimeError("boom"))
        r = g.execute({"action": "press", "target": "machine"})
        assert r["not_executed"] and "raised RuntimeError" in r["failure_reason"] and live.calls["execute"] == 0
        g.dispatch_guard = None
        r = g.execute({"action": "press", "target": "machine"}, check=lambda: "per-call refusal")
        assert r["not_executed"] and "per-call refusal" in r["failure_reason"] and live.calls["execute"] == 0
        r = g.execute({"action": "press", "target": "machine"}, check=lambda: None)
        assert r["success"] and live.calls["execute"] == 1
    finally:
        g.close()
