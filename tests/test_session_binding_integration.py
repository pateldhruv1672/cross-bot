"""Session binding integration (#62 into runtime #58 + fallback #53): negatives I1-I15 through the REAL call paths.
Runtime paths: actuator takeover (RobotRuntime.reverify), code-as-policy fallback start (RobotRuntime.run_fallback) and
restart reconciliation (RobotRuntime.start -> recover); fallback path: every dispatch (FallbackAPI._execute ->
execution_blocker). Each negative asserts ZERO body.execute calls and a recorded reason. Positive controls: the same
paths with a current bound report, repeated steps, symbolic only in privileged_evaluation, physics in deployment.
Protocol fakes only (symbolic world / fake bodies): nothing here is physics or hardware evidence, and no report
authorizes hardware motion."""
import copy, json, os, sys, time
import pytest
sys.path.insert(0, os.path.dirname(__file__))
import test_decentralized_runtime as R                                   # noqa: E402
import test_fallback as FB                                               # noqa: E402
from crossbot.agent.body_contract import (SCHEMA_V1, ContractSession, UndeclaredInstance, run_contract)
from crossbot.runtime.robot import RobotRuntime

ROBOT = "xarm7_bimanual"
fleet = R.fleet


# ------------------------------------------------------------------------------------------------ runtime fixtures
class OtherCodeBody(R.Body):
    """Same behaviour, different class (code): its clones must not vouch for a live Body."""


class PhysicsBody(R.Body):
    BACKEND_KIND = "physics"
    contract = {"backend": "physics_fixture_fake", "backend_kind": "physics", "privileged": False, "mode": "simulation",
                "purpose": "protocol fake labelled physics (NO physics engine)"}


class RealBody(R.Body):
    BACKEND_KIND = "real"


class NoDecl:
    executed = []

    def __init__(self, w, r):
        self.w, self.r = w, r

    def observe(self):
        return self.w.observe(self.r, delta=False)

    def observe_full(self):
        return self.observe()

    def execute(self, step):
        NoDecl.executed.append(step)
        return {"success": True, "failure_reason": None, "facts": []}

    def safe_stop(self):
        return {"acknowledged": True, "quiescent": True}


class Duck:
    def contract_identity(self): return {"session_id": "duck"}
    def contract_attest(self, *a): return "x"
    def contract_verify(self, *a): return None


def make_live(f, cls=R.Body, robot=ROBOT, **bind_kw):
    b = cls(f.w, robot)
    b.contract = {**cls.contract, "fallback_execution": True}
    b.contract["body_contract"] = R.bind_report(b, **bind_kw)
    return b


def broken_stop_case(robot):
    def setup():
        w = R.new_world()

        def mk():
            b = R.Body(w, robot); b.stop_broken = True
            return b
        return mk
    return R.contract_case(robot, R.Body, setup=setup)


def undeclared_case(robot):
    def setup():
        w = R.new_world()
        return lambda: NoDecl(w, robot)
    return R.contract_case(robot, R.Body, setup=setup)


# Each scenario mutates the bound live adapter (or its runtime) and returns the expected refusal fragment.
def s_i1(live, rt, f):
    live.contract["body_contract"] = run_contract(R.contract_case(ROBOT))                     # unbound v1.1
    return "unbound"


def s_i2(live, rt, f):
    r = copy.deepcopy(live.contract["body_contract"]); r["schema"] = SCHEMA_V1
    live.contract["body_contract"] = r
    return "no session binding"


def s_i3(live, rt, f):
    other = make_live(f)                                                   # adapter A (same class, world, session id)
    live.contract["body_contract"] = other.contract["body_contract"]       # installed on adapter B
    return "another adapter instance"


def s_i4(live, rt, f):
    old = make_live(f)                                                     # pre-restart instance of the same session
    live.contract["body_contract"] = json.loads(json.dumps(old.contract["body_contract"]))   # persisted, reloaded
    return "another adapter instance"


def s_i5(live, rt, f):
    rt.body.contract_session = ContractSession(rt.body, R.world_session(f.w), "symbolic")    # session on GuardedBody
    return "does not command this adapter's contract session"


def s_i6(live, rt, f):
    bad = run_contract(broken_stop_case(ROBOT), bind=live)                 # later run in the same session fails
    assert "safe_stop_ack" in [k for k, v in bad["results"].items() if not v["passed"]]
    return "superseded"


def s_i7(live, rt, f):
    live.contract["body_contract"] = R.bind_report(live, cls=OtherCodeBody)
    return "drove other adapter code"


def s_i9(live, rt, f):
    live.contract["body_contract"]["results"]["safe_stop_ack"]["detail"] = "edited"
    return "tampered"


def s_i10(live, rt, f):
    live.contract_session = Duck()
    return "no genuine ContractSession"


def s_i11(live, rt, f):
    live.w._contract_session_id = "reconnected-stage"                      # tracker re-read: the live session changed
    return "live actuator session changed"


def s_i12(live, rt, f):
    NoDecl.executed = []
    with pytest.raises(UndeclaredInstance):
        run_contract(undeclared_case(ROBOT), bind=live)
    assert NoDecl.executed == []
    return "not the current report"                                        # the run start revoked the old report


def s_i13(live, rt, f):
    live.freeze = {**f.w.observe(ROBOT, delta=False), "stamp": f.w.t}      # frozen feed after the report
    return "feature-start live probe failed"


def s_i14(live, rt, f):
    live.stop_broken = True                                                # stop no longer acknowledged after the report
    return "feature-start live probe failed"


SCENARIOS = {"I1": s_i1, "I2": s_i2, "I3": s_i3, "I4": s_i4, "I5": s_i5, "I6": s_i6, "I7": s_i7, "I9": s_i9,
             "I10": s_i10, "I11": s_i11, "I12": s_i12, "I13": s_i13, "I14": s_i14}


class MustNotRun:
    def run(self, ctx, *a):
        ctx.body.execute({"action": "pick", "target": "mug_1", "args": {}})
        pytest.fail("fallback program ran on an unready adapter")


def runtime(f, live, sub, mode="privileged_evaluation"):
    return RobotRuntime(ROBOT, f.pack, f.log, f.canvas, live, state_dir=f.dir / sub, retriever_factory=R._RecentRetriever,
                        claim_jitter_s=0, execution_mode=mode)


def journal(rt):
    return [json.loads(x) for x in open(rt.journal)] if os.path.exists(rt.journal) else []


def path_takeover(f, rt, live):
    tid = R.request(f)
    token = f.log.claim(tid, rt.me, rt.caps, 120)
    a = {"task": tid, "token": token, "kind": "serve_coffee", "env": {"cup": "mug_1", "person": "guest_1"},
         "takeover_from": "previous_robot"}
    rt.state.d["active"] = a
    rt.reverify(a, rt.pack.handovers["serve_coffee"])
    blocked = [n for n in journal(rt) if n["kind"] == "takeover_blocked"]
    return blocked[-1]["reason"] if blocked else None


def path_fallback(f, rt, live, fallback=None):
    rt.fallback = fallback or MustNotRun()
    out = rt.run_fallback({"task": "t-fb", "token": "tok#1"}, "pick", {"object": "mug_1", "arm": "right"},
                          "verification_failed", "integration test")
    return out["reason"] if out["status"] == "declined" else None


def path_reconcile(f, rt, live):
    rt.state.d["active"] = {"task": "t-restart", "token": "tok#1", "kind": "serve_coffee", "env": {}, "payload": {},
                            "step": 1, "phase": "running"}
    rt.state.save()
    real_get = f.log.get
    f.log.get = lambda tid: ({"task_id": tid, "claimed_by": ROBOT, "claim_token": "tok#1", "status": "in_progress"}
                             if tid == "t-restart" else real_get(tid))
    rt.start()
    b = rt.state.d.get("blocked")
    return b["reason"] if b else None


PATHS = {"takeover": path_takeover, "fallback": path_fallback, "reconcile": path_reconcile}


def run_path(f, path, live, scenario=None, mode="privileged_evaluation"):
    rt = runtime(f, live, f"rt-{path}", mode)
    if path != "reconcile":
        rt.start()
    why = scenario(live, rt, f) if scenario else None
    calls = list(live.calls)
    reason = PATHS[path](f, rt, live)
    return rt, reason, why, calls


@pytest.mark.parametrize("path", sorted(PATHS))
def test_positive_control_current_bound_report_passes_every_path(fleet, path):
    f = fleet(robots=())
    live = make_live(f)
    ran = {}

    class Ran:
        def run(self, ctx, *a):
            ran["body"] = type(ctx.body).__name__
            return {"status": "declined", "reason": "positive control only", "evidence": [], "commands": []}
    rt = runtime(f, live, f"rt-{path}")
    if path != "reconcile":
        rt.start()
    stops = len(live.stop_log)
    reason = path_fallback(f, rt, live, Ran()) if path == "fallback" else PATHS[path](f, rt, live)
    if path == "fallback":
        assert ran == {"body": "ActuatorGate"}
    else:
        assert reason is None, reason
    assert len(live.stop_log) == stops + 1                                 # one idle feature-start probe, no command
    assert live.calls == []


@pytest.mark.parametrize("path", sorted(PATHS))
@pytest.mark.parametrize("name", sorted(SCENARIOS, key=lambda k: int(k[1:])))
def test_negative_refused_with_zero_commands(fleet, path, name):
    f = fleet(robots=())
    live = make_live(f)
    rt, reason, why, calls = run_path(f, path, live, SCENARIOS[name])
    assert reason is not None, (name, path, "accepted")
    assert why in reason, (name, path, reason)
    assert live.calls == [] and calls == []                                # zero body.execute on the live adapter
    if path == "reconcile":
        assert rt.tick() == "blocked"


@pytest.mark.parametrize("path", sorted(PATHS))
@pytest.mark.parametrize("declared,why", [("physics", "declares backend 'physics' but its contract session is 'real'"),
                                          ("real", "real-backend execution is not authorized")])
def test_i8_real_session_refused_on_every_path_whatever_the_declaration(fleet, path, declared, why):
    f = fleet(robots=())
    live = RealBody(f.w, ROBOT)
    live.contract = {**R.Body.contract, "backend_kind": declared, "fallback_execution": True, "mode": "simulation"}
    with pytest.raises(Exception):
        R.bind_report(live, cls=RealBody)                                  # never driven or probed without authorization
    assert live.calls == [] and live.stop_log == []
    live.contract["body_contract"] = R.bind_report(live, cls=RealBody, allow_motion=True)   # in-process fakes only
    rt, reason, _, calls = run_path(f, path, live)
    assert reason and why in reason, (path, reason)
    assert live.calls == [] and calls == []


def test_i15_physics_session_without_tracker_cannot_exist_or_pass(fleet):
    f = fleet(robots=())
    with pytest.raises(ValueError, match="current_session_id"):
        ContractSession(R.Body(f.w, ROBOT), "s", "physics")
    for path in sorted(PATHS):
        live = make_live(f, cls=PhysicsBody)
        rt, reason, _, _ = run_path(f, path, live, mode="deployment",
                                    scenario=lambda l, r, ff: setattr(l.contract_session, "_current", None) or "tracker")
        assert reason and "no current_session_id tracker" in reason and live.calls == []


def test_physics_in_deployment_and_symbolic_only_in_privileged_evaluation(fleet):
    f = fleet(robots=())
    live = make_live(f, cls=PhysicsBody)
    rt, reason, _, _ = run_path(f, "takeover", live, mode="deployment")
    assert reason is None                                                  # simulation-only acceptance of a physics fake
    sym = make_live(f)
    with pytest.raises(ValueError, match="refuses a privileged"):
        runtime(f, sym, "rt-dep", mode="deployment")                       # symbolic/privileged never deploys


# ------------------------------------------------------------------------------------------------ fallback dispatch path
def _cell(tmp_path):
    from crossbot.agent.actuation import ActuatorGate, Fence
    from crossbot.memory.events import EventLog
    body = FB.FakeBody()
    log = EventLog()
    log.offer("fallback_test", "test", "operator", recipient=ROBOT)
    claim = log.claim("fallback_test", ROBOT, [], lease_s=3600)
    fence = Fence(log, "fallback_test", ROBOT, claim["token"])
    gate = ActuatorGate(ROBOT, body, state_dir=str(tmp_path / "act"), fence_provider=lambda: fence)
    assert FB.start_feature(gate) is None
    yield body, gate
    gate.close()


class FakeOther(FB.FakeBody):
    pass


class FakeBrokenStop(FB.FakeBody):
    def safe_stop(self):
        self._stopped.set()
        return {"acknowledged": False, "quiescent": False}


class FakeReal(FB.FakeBody):
    BACKEND_KIND = "real"


def program(body, gate, n=1):
    fb = FB.CodePolicyFallback(FB.xarm_factory(FB.FakePlanner(body)),
                               FB.scripted("\n".join(["move_to('right', [0.3, 0.1, 1.0])"] * n)))
    return fb.run(FB.Ctx(body, gate), "move_arm_to", {"arm": "right", "target": "tray"}, "timeout")


def program3(body, gate):
    code = "move_to('right', [0.3, 0.1, 1.0])\nmove_to('right', [0.3, 0.1, 1.05])\nmove_to('right', [0.3, 0.12, 1.05])"
    fb = FB.CodePolicyFallback(FB.xarm_factory(FB.FakePlanner(body)), FB.scripted(code))
    return fb.run(FB.Ctx(body, gate), "move_arm_to", {"arm": "right", "target": "tray"}, "timeout")


def d_i1(b, g): b.contract["body_contract"] = run_contract(FB.fake_case()); return "unbound"
def d_i2(b, g): b.contract["body_contract"] = dict(b.contract["body_contract"], schema=SCHEMA_V1); return "no session binding"
def d_i3(b, g): b.contract["body_contract"] = FB.FakeBody().contract["body_contract"]; return "another adapter instance"
def d_i4(b, g): b.contract["body_contract"] = json.loads(json.dumps(FB.FakeBody().contract["body_contract"])); return "another adapter instance"
def d_i6(b, g): run_contract(FB.fake_case(FakeBrokenStop), bind=b); return "superseded"
def d_i7(b, g): b.contract["body_contract"] = FB.bind_fake(b, cls=FakeOther); return "drove other adapter code"
def d_i9(b, g): b.contract["body_contract"]["results"]["observe_full"]["detail"] = "edited mid-run"; return "tampered"
def d_i10(b, g): b.contract_session = Duck(); return "no genuine ContractSession"
def d_i11(b, g): b._sid = "reconnected"; return "live actuator session changed"


def d_i12(b, g):
    with pytest.raises(UndeclaredInstance):
        run_contract(ContractCaseNoDecl(), bind=b)
    return "not the current report"


def ContractCaseNoDecl():
    c = FB.fake_case()
    return type(c)(**{**c.__dict__, "setup": lambda: (lambda: NoDecl(R.new_world(), ROBOT))})


def d_i13(b, g):
    b.freeze = {"facts": [{"subject": "right_gripper", "predicate": "state", "obj": "open"}], "stamp": b.now(), "clock": b.sensor_clock}
    why = FB.start_feature(g)                                               # the next feature start refuses and revokes
    assert "did not advance" in why or "stale feed" in why
    return "not the current report"


def d_i14(b, g):
    b.stop_broken = True
    assert "feature-start live probe failed" in FB.start_feature(g)
    return "not the current report"


DISPATCH = {"I1": d_i1, "I2": d_i2, "I3": d_i3, "I4": d_i4, "I6": d_i6, "I7": d_i7, "I9": d_i9, "I10": d_i10,
            "I11": d_i11, "I12": d_i12, "I13": d_i13, "I14": d_i14}


def test_dispatch_positive_control_repeated_steps(tmp_path):
    for body, gate in _cell(tmp_path):
        res = program3(body, gate)
        assert len(body.steps) == 3 and "execution disabled" not in res["reason"], res   # 3 dispatches under one report
        # existing outcome semantics: moved, effect not established -> ambiguous (since the parameter-contract fix the
        # move_arm_to verifier measures the TCP against the target instead of reporting "no verifier")
        assert res["status"] == "ambiguous" and "effect not verified" in res["reason"]


@pytest.mark.parametrize("name", sorted(DISPATCH, key=lambda k: int(k[1:])))
def test_dispatch_negative_refused_before_any_command(tmp_path, name):
    for body, gate in _cell(tmp_path):
        why = DISPATCH[name](body, gate)
        res = program(body, gate)
        assert res["status"] != "succeeded" and "execution disabled" in res["reason"] and why in res["reason"], (name, res["reason"])
        assert body.steps == []                                             # zero commands reached the body


def test_dispatch_i5_session_on_wrapper_and_i8_real(tmp_path):
    from crossbot.fallback.api import execution_blocker
    class Guarded:
        def __init__(self, b):
            self.b = b
            self.contract_session = ContractSession(self, "wrapper-session", "symbolic")
        def observe(self): return self.b.observe()
        def observe_full(self): return self.b.observe_full()
        def safe_stop(self): return self.b.safe_stop()
        def execute(self, step): return self.b.execute(step)
    body = FB.FakeBody(); gate = FB._gate_for(tmp_path, Guarded(body), name="i5")
    try:
        assert "no genuine ContractSession" in execution_blocker(FB.Ctx(body, gate)) and body.steps == []
    finally:
        gate.close()
    from dataclasses import replace
    with pytest.raises(Exception):
        FakeReal()                                                          # binding a real session needs allow_motion
    real = FakeReal({})                                                     # unbound instance, then bound explicitly
    case = replace(FB.fake_case(FakeReal), backend="real")
    real.contract["body_contract"] = run_contract(case, bind=real, allow_motion=True)   # in-process fakes only
    real.contract["backend_kind"] = "physics"
    gate = FB._gate_for(tmp_path, real, name="i8")
    try:
        why = execution_blocker(FB.Ctx(real, gate))
        assert "declares backend 'physics' but its contract session is 'real'" in why and real.steps == []
        real.contract["backend_kind"] = "real"
        assert "real-backend execution is not authorized" in execution_blocker(FB.Ctx(real, gate))
    finally:
        gate.close()


def test_dispatch_i15_physics_without_tracker():
    with pytest.raises(ValueError, match="current_session_id"):
        ContractSession(FB.FakeBody({}), "s", "physics")



# ------------------------------------------------------------------ round 4: T2 (dispatch probe window), G2, G3
def _gate_no_start(tmp_path, body, name):
    return FB._gate_for(tmp_path, body, name=name, start=False)


def test_t2_dispatch_without_feature_start_refused(tmp_path):
    body = FB.FakeBody()
    gate = _gate_no_start(tmp_path, body, "t2a")
    try:
        res = program(body, gate)
        assert "execution disabled" in res["reason"] and "no feature-start live probe" in res["reason"], res["reason"]
        assert body.steps == []
    finally:
        gate.close()


def test_t2_dispatch_with_probe_older_than_window_refused(tmp_path):
    body = FB.FakeBody()
    gate = _gate_no_start(tmp_path, body, "t2b")
    try:
        assert FB.start_feature(gate) is None
        s = body.contract_session                                         # test-only: age report attest + probe by 601 s
        rid, nonce, mono = s._ContractSession__latest
        s._ContractSession__latest = (rid, nonce, mono - 601.0)
        s._ContractSession__last_probe["mono"] -= 601.0                  # > FEATURE_PROBE_MAX_AGE_S (600 s, unchanged)
        res = program(body, gate)
        assert "execution disabled" in res["reason"] and "s old" in res["reason"], res["reason"]
        assert body.steps == []
        assert FB.start_feature(gate) is None                             # a new feature start restores it
        assert len(program(body, gate) and body.steps) == 1
    finally:
        gate.close()


def test_g2_session_change_between_blocker_and_dispatch_is_refused_inside_the_gate(tmp_path):
    body = FB.FakeBody()
    gate = FB._gate_for(tmp_path, body, name="g2")
    try:
        fence = gate.fence_provider()
        calls = {"n": 0}

        def fp():
            calls["n"] += 1
            if calls["n"] == 2:                                           # 1st: execution_blocker; 2nd: gate._execute
                body._sid = "reconnected"
            return fence
        gate.fence_provider = fp
        res = program(body, gate)
        assert body.steps == [], res                                      # reviewer probe: previously dispatched
        assert "live actuator session changed" in res["reason"]
        assert not [r for r in gate.journal.records if r.get("phase") == "intent"]
    finally:
        gate.close()


def test_g3_takeover_steps_rechecked_after_feature_start(fleet):
    f = fleet(robots=())
    live = make_live(f)
    rt = runtime(f, live, "rt-g3"); rt.start()
    tid = R.request(f)
    token = f.log.claim(tid, rt.me, rt.caps, 120)
    a = {"task": tid, "token": token, "kind": "serve_coffee", "env": {"cup": "mug_1", "person": "guest_1"},
         "takeover_from": "previous_robot", "payload": {}, "step": None, "phase": "reverify"}
    rt.state.d["active"] = a
    k = rt.pack.handovers["serve_coffee"]
    rt.reverify(a, k)
    act = rt.state.d.get("active")
    assert act and act["phase"] in ("accepted", "running") and act["session_feature"] == "actuator takeover", act
    live.w._contract_session_id = "reconnected-stage"                     # live session changes after the start
    rt.execute(act, k)
    assert live.calls == []                                               # reviewer probe: previously reached the adapter


def test_g3_takeover_steps_run_when_the_session_is_unchanged(fleet):
    f = fleet(robots=())
    live = make_live(f)
    rt = runtime(f, live, "rt-g3ok"); rt.start()
    tid = R.request(f)
    token = f.log.claim(tid, rt.me, rt.caps, 120)
    a = {"task": tid, "token": token, "kind": "serve_coffee", "env": {"cup": "mug_1", "person": "guest_1"},
         "takeover_from": "previous_robot", "payload": {}, "step": None, "phase": "reverify"}
    rt.state.d["active"] = a
    k = rt.pack.handovers["serve_coffee"]
    rt.reverify(a, k)
    act = rt.state.d.get("active")
    assert act and act["session_feature"] == "actuator takeover"
    rt.execute(act, k)
    assert live.calls                                                     # positive control: same live session, steps run


def test_g3_restart_reconciliation_steps_rechecked_in_the_gate(fleet):
    f = fleet(robots=())
    live = make_live(f)
    rt = runtime(f, live, "rt-g3r")
    reason = path_reconcile(f, rt, live)
    assert reason is None and rt.state.d["active"]["session_feature"] == "restart reconciliation"
    rt.actuator.fence_provider = lambda: None                             # stubbed task: isolate the in-lock guard
    ok = rt.actuator.execute({"action": "press", "target": "coffee_machine", "args": {}})
    assert ok.get("session_refused") is None and ok.get("success"), ok   # same session: the guard lets it through
    n = len(live.calls)
    live.w._contract_session_id = "reconnected-stage"
    r = rt.actuator.execute({"action": "press", "target": "coffee_machine", "args": {}})
    assert r["not_executed"] and r["session_refused"] and "restart reconciliation per-command session check" in r["failure_reason"]
    assert len(live.calls) == n
