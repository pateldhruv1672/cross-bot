"""Decentralized runtime (issue #47): each robot's own loop, shared memory + durable handover only.
Protocol tests on the symbolic world; they do not establish physical task success."""
import json, time
import pytest

from crossbot.core.envpack import load_envpack
from crossbot.core.resume import load_resumes
from crossbot.core.world import SymbolicWorld
from crossbot.memory.canvas import SharedCanvas
from crossbot.memory.events import EventLog
from crossbot.runtime.logclient import HandoverLog
from crossbot.runtime.robot import RobotRuntime
from crossbot.skills.catalog import load_catalog
from crossbot.skills.registry import load_registry
from crossbot.tasks import handover as H
from crossbot.runtime.retrieval import RecentRetriever as _RecentRetriever
import threading
from crossbot.agent.actuation import catalog_effects
from crossbot.agent.body_contract import CAPABILITIES, ContractCase, ContractSession, run_contract
import uuid

SENSOR_PERIOD_S = 1e-3      # symbolic fixture: a full observation is a measurement taken one sensor period after "now"


class Crash(Exception):
    pass


def world_session(w):
    """Actuator-session id of a SymbolicWorld (stands in for an Isaac stage instance / bridge id): one per world."""
    sid = getattr(w, "_contract_session_id", None)
    if sid is None:
        sid = w._contract_session_id = f"symbolic-world-{uuid.uuid4().hex[:10]}"
    return sid


class Body:
    """In-process symbolic protocol adapter (privileged). Its readiness evidence is a REAL body_contract/v1.1 report from
    run_contract(case, bind=<this instance>) (bind_report below): clone checks on fresh worlds + a non-moving live probe
    of this instance's own ContractSession; it declares no capability list of its own. The test hooks `freeze` (a
    cached observation replayed forever) and `stop_broken` (safe_stop no longer acknowledged) model a frozen feed and a
    controller that stops acknowledging AFTER its report, without replacing methods (method replacement refuses)."""
    contract = {"backend": "symbolic_world_in_process", "backend_kind": "symbolic", "privileged": True,
                "purpose": "protocol tests only", "clock": "symbolic_world_t (privileged_evaluation only)",
                "stamp_policy": "receipt_clock"}
    sensor_clock = "symbolic_world_t"                  # labelled symbolic clock, privileged_evaluation only
    BACKEND_KIND = "symbolic"

    def now(self):
        return self.w.t

    def safe_stop(self):
        self._stopped.set()          # ends a running contract_hold; symbolic commands are otherwise synchronous
        self.stop_log.append(time.monotonic())
        if self.stop_broken:
            return {"acknowledged": False, "quiescent": False, "reason": "controller fault (test hook)"}
        return {"acknowledged": True, "quiescent": True}

    def __init__(self, w, r):
        self.w, self.r, self.calls, self.fail, self.crash_after = w, r, [], False, None
        self._stopped = threading.Event()
        self.freeze, self.stop_broken, self.stop_log = None, False, []
        self.contract_session = ContractSession(self, world_session(w), self.BACKEND_KIND,
                                                current_session_id=lambda: world_session(self.w))

    def observe(self):
        return self.w.observe(self.r, delta=False)       # current state on every call (body_contract observe_full)

    def observe_full(self):
        if self.freeze is not None:
            return self.freeze
        self.w.t += SENSOR_PERIOD_S      # labelled symbolic clock: the reading is taken after any earlier now() reading
        return {**self.w.observe(self.r, delta=False), "stamp": self.w.t}

    def execute(self, step):
        if step.get("action") == "contract_hold":      # body_contract long_step: 'moves' until safe_stop() or its time
            self._stopped.clear()
            self._stopped.wait(float((step.get("args") or {}).get("s", 3.0)))
            return {"success": True, "failure_reason": None, "facts": [], "entities": [], "evidence": []}
        if self.fail:
            return {"success": False, "failure_reason": "simulated actuator fault", "facts": [], "entities": [], "evidence": []}
        self.calls.append(step["action"])
        out = self.w.execute(self.r, step)
        if out.get("success") and out.get("skill") in ("survey", "inspect"):
            out["seen_facts"] = self.w.observe(self.r, delta=False)["facts"]
        if self.crash_after == step["action"]:
            self.crash_after = None
            raise Crash(f"process died after sending {step['action']}")
        return out


# Side-effecting steps that succeed from the initial symbolic state with observable effects. Go2 has only idempotent
# skills (navigation/observation), so its crash-after reconciliation re-dispatches and its report does NOT pass:
# go2 takeover/fallback/reconciliation stay blocked, as the contract kit says they should.
CONTRACT_STEPS = {"xarm7_bimanual": {"action": "press", "target": "coffee_machine", "args": {}},
                  "go2": {"action": "navigate_to", "target": "table_a", "args": {}},
                  "g1": {"action": "open_door", "target": "g1_dock", "args": {}}}
_REPORTS = {}


def new_world():
    pack = load_envpack("coffee_lab")
    cat, res = load_catalog(), load_resumes()
    return SymbolicWorld(pack, res, cat, load_registry(pack.registry))


def contract_case(robot, cls=None, setup=None):
    """Isolated ContractCase for `robot`: every check gets clones of `cls` on a FRESH SymbolicWorld (own session id),
    never the live world. Backend kind = the class's session kind."""
    cls = cls or Body
    cat = load_catalog()

    def iso():
        w = new_world()
        return lambda: cls(w, robot)
    return ContractCase(robot=robot, setup=setup or iso, step=CONTRACT_STEPS[robot], effects=catalog_effects(cat, robot),
                        long_step={"action": "contract_hold", "target": None, "args": {"s": 3.0}}, backend=cls.BACKEND_KIND)


def bind_report(body, cls=None, **kw):
    """The real crossbot.agent.body_contract.run_contract() bound to the LIVE instance `body` (its own session): clone
    checks of `cls` (default: the body's class) + the non-moving live probe. Run per live adapter, never shared."""
    return run_contract(contract_case(body.r, cls or type(body)), bind=body, **kw)


def contract_report(robot):
    """A bound report for a fresh live Body of `robot` (readiness/fixture tests). Returns the report only."""
    return bind_report(Body(new_world(), robot))


class Clock:
    def __init__(self):
        self.t = 1.0e9

    def __call__(self):
        return self.t


@pytest.fixture
def fleet(tmp_path):
    def make(robots=("go2", "g1", "xarm7_bimanual"), duty_every=None, defer=None, body_cls=None):
        pack = load_envpack("coffee_lab").model_copy(deep=True)
        if duty_every is not None:
            for d in pack.duties:
                d.every_s = duty_every
        if defer is not None:
            for k in pack.handovers.values():
                k.defer_s = defer
        cat, res = load_catalog(), load_resumes()
        reg = load_registry(pack.registry)
        w = SymbolicWorld(pack, res, cat, reg)
        clock = Clock()
        ev = EventLog(None, "t", clock=clock,
                      validator=lambda kind, p, refs: ("; ".join(H.validate_payload(pack, p, known=refs)) or None) if p.get("schema") else None)
        log, canvas = HandoverLog(ev), SharedCanvas()
        bodies = {r: (body_cls or Body)(w, r) for r in robots}
        for r, b in bodies.items():
            b.contract = {**Body.contract, "body_contract": bind_report(b)}     # bound to THIS live adapter
        rts = {r: RobotRuntime(r, pack, log, canvas, bodies[r], state_dir=tmp_path, retriever_factory=_RecentRetriever, claim_jitter_s=0,
                            execution_mode="privileged_evaluation")
               for r in robots}
        for rt in rts.values():
            rt.start()
        return type("F", (), dict(pack=pack, w=w, log=log, ev=ev, canvas=canvas, rts=rts, bodies=bodies, clock=clock, dir=tmp_path,
                                  cat=cat, reg=reg, res=res))
    return make


def spin(f, until, n=80):
    for _ in range(n):
        for rt in list(f.rts.values()):
            rt.tick()
        if until():
            return True
    return False


def events(f):
    return f.log.poll_all(0, 5000)


def request(f, kind="serve_coffee", params=None, producer="operator"):
    pl = H.make_payload(f.pack, kind, params or {})
    tid = H.task_id_for(producer, kind, pl["params"], "test")
    f.log.offer(tid, kind, producer, payload=pl, required_capabilities=pl["required_skills"], refs=pl["refs"], event_id=f"{tid}:offer")
    return tid


def delivered(f):
    return any(e["kind"] == "delivered" for e in events(f))


def test_serving_flow_has_no_central_runner(fleet):
    f = fleet()
    request(f)
    assert spin(f, lambda: delivered(f))
    evs = events(f)
    assert [e["kind"] for e in evs if e["producer"] == "operator"] == ["offer"]          # the operator only asked
    deliver_offer = next(e for e in evs if e["kind"] == "offer" and e["task_kind"] == "deliver_tray")
    assert deliver_offer["producer"] == "xarm7_bimanual"                                 # follow-on offered by its producer
    for t in f.log.tasks():
        acts = [e for e in f.log.history(t["task_id"]) if e["kind"] in ("claim", "accept", "progress", "complete")]
        assert {e["producer"] for e in acts} == {t["claimed_by"]}                         # only the claimant acted on it
    acc = next(e for e in f.log.history(deliver_offer["task_id"]) if e["kind"] == "accept")
    assert any(c["atom"].startswith("sitting_at(guest_1") for c in acc["payload"]["preconditions_checked"])
    table = next(e for e in evs if e["kind"] == "delivered")["payload"]["params"]["table"]
    assert f.w.facts.holds("tray", "on", table) and f.w.facts.holds("mug_1", "contents", "coffee")


def test_repeated_and_reordered_delivery_does_not_reexecute(fleet):
    f = fleet()
    request(f)
    assert spin(f, lambda: delivered(f))
    before = {r: list(b.calls) for r, b in f.bodies.items() if r != "go2"}
    evs = events(f)
    for rt in f.rts.values():                                    # at-least-once: redeliver everything, reversed and twice
        rt.state.d["cursor"], rt.state.d["processed"] = 0, []
        rt.log = type("L", (), {**{k: getattr(f.log, k) for k in dir(f.log) if not k.startswith("_")},
                                "poll": staticmethod(lambda *a, **k: list(reversed(evs)) * 2)})()
    for _ in range(5):
        for r in ("g1", "xarm7_bimanual"):
            f.rts[r].tick()
    assert {r: b.calls for r, b in f.bodies.items() if r != "go2"} == before


@pytest.mark.parametrize("outcome_saved", [False, True])
def test_crash_after_actuation_before_outcome_is_reconciled_not_repeated(fleet, outcome_saved):
    f = fleet(robots=("xarm7_bimanual",))
    xa = f.rts["xarm7_bimanual"]
    f.bodies["xarm7_bimanual"].crash_after = "press"
    tid = request(f)
    with pytest.raises(Crash):
        spin(f, lambda: False, n=3)
    pend = [a for a in xa.state.d["actions"].values() if a["status"] == "dispatched"]
    assert [a["action"] for a in pend] == ["press"]
    if outcome_saved:
        pend[0]["status"] = "succeeded"; xa.state.save()
    xa.actuator.close()                                             # the process is gone; its OS lock with it
    xa2 = RobotRuntime("xarm7_bimanual", f.pack, f.log, f.canvas, f.bodies["xarm7_bimanual"], state_dir=f.dir,
                       retriever_factory=_RecentRetriever, claim_jitter_s=0, execution_mode="privileged_evaluation")
    xa2.start()
    f.rts = {"xarm7_bimanual": xa2}
    assert spin(f, lambda: f.log.get(tid)["status"] == "completed", n=5)
    assert sum(1 for l in f.w.log if l["skill"] == "press") == 1                        # pressed once, not twice
    assert any(j for j in xa2.state.d["actions"].values() if j["status"] == "reconciled:done")
    # the runtime's fresh-observation verdict is what the gate journal records (mark_reconciled), with its evidence
    rec = [r for r in xa2.actuator.journal.records if r.get("phase") == "reconciled"]
    assert rec and all(r.get("by") == "runtime" and r["verdict"] == "done" and "fresh body observation" in r["detail"] for r in rec)
    assert not [c for c in xa2.actuator.journal.unresolved() if c.get("task_id") == tid]


def test_ambiguous_interrupted_pick_fails_explicitly(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    xa = f.rts["xarm7_bimanual"]
    f.bodies["xarm7_bimanual"].crash_after = "pick"
    tid = request(f)
    with pytest.raises(Crash):
        spin(f, lambda: False, n=2)
    f.w.facts.remove("mug_1", "held_by"); f.w.facts.add("mug_1", "held_by", "g1")        # someone else has the cup now
    xa.actuator.close()
    xa2 = RobotRuntime("xarm7_bimanual", f.pack, f.log, f.canvas, f.bodies["xarm7_bimanual"], state_dir=f.dir,
                       retriever_factory=_RecentRetriever, claim_jitter_s=0, execution_mode="privileged_evaluation")
    xa2.start(); xa2.tick()
    t = f.log.get(tid)
    assert t["status"] == "failed"
    assert "ambiguous" in [e for e in f.log.history(tid) if e["kind"] == "fail"][0]["reason"]
    assert sum(1 for l in f.w.log if l["skill"] == "pick") == 1


def test_second_runtime_cannot_own_the_same_robot(fleet):
    f = fleet(robots=("g1",))
    with pytest.raises(RuntimeError, match="already owned"):
        RobotRuntime("g1", f.pack, f.log, f.canvas, f.bodies["g1"], state_dir=f.dir, retriever_factory=_RecentRetriever, execution_mode="privileged_evaluation").start()


def test_stale_actuator_session_is_refused():
    from crossbot.runtime.world_service import WorldClient, WorldServer
    pack, cat, res = load_envpack("coffee_lab"), load_catalog(), load_resumes()
    w = SymbolicWorld(pack, res, cat, load_registry(pack.registry))
    srv = WorldServer(w, b"k").start()
    try:
        old = WorldClient(srv.address, b"k", "go2"); old.observe()
        new = WorldClient(srv.address, b"k", "go2")          # restarted runtime takes the actuators
        new.observe()
        r = old.execute({"action": "navigate_to", "target": "table_a", "args": {}})
        assert not r["success"] and "stale actuator session" in r["failure_reason"] and not w.log
        assert new.execute({"action": "navigate_to", "target": "table_a", "args": {}})["success"]
    finally:
        srv.close()


def test_lease_loss_blocks_the_next_command(fleet):
    f = fleet(robots=("go2", "g1"), defer=0)
    tid = request(f, "locate_person", {"person": "guest_1"})
    go2 = f.rts["go2"]
    tok = f.log.claim(tid, "go2", go2.caps, 30)
    go2.state.d["active"] = {"task": tid, "token": tok, "kind": "locate_person", "env": {"person": "guest_1"}, "step": 0, "phase": "running",
                             "payload": f.log.get(tid)["payload"]}
    f.log.ack(tid, "go2", tok, {"preconditions_checked": []}, lease_s=30)
    f.clock.t += 31                                                # go2 stalls; its lease expires (DB time)
    g1 = f.rts["g1"]
    assert g1.tick() == "task"                                     # g1 takes over and re-verifies before acting
    acc = [e for e in f.log.history(tid) if e["kind"] == "accept"][-1]
    assert acc["producer"] == "g1" and acc["payload"]["takeover_from"] == "go2" and "preconditions_checked" in acc["payload"]
    n = len(f.bodies["go2"].calls)
    go2.work()                                                     # the stale holder wakes up: no command reaches the body
    assert len(f.bodies["go2"].calls) == n and go2.state.d["active"] is None


def test_unsafe_offer_is_rejected_but_stays_open(fleet):
    f = fleet(robots=("g1",))
    c = f.canvas.g
    for eid, typ in (("mug_1", "object"), ("tray", "object"), ("guest_1", "person"), ("table_b", "table"), ("go2", "robot")):
        c.add_entity(eid, typ, eid)
    now = time.time()
    c.assert_fact("mug_1", "on", "tray", now, observer="xarm7_bimanual"); c.assert_fact("mug_1", "contents", "coffee", now, observer="xarm7_bimanual")
    c.assert_fact("guest_1", "sitting_at", "table_b", now, observer="go2"); c.assert_fact("tray", "held_by", "go2", now, observer="go2")
    tid = request(f, "deliver_tray", {"cup": "mug_1", "person": "guest_1"}, producer="xarm7_bimanual")
    f.rts["g1"].tick()
    t = f.log.get(tid)
    assert t["status"] == "offered" and t["rejected_by"] == ["g1"]
    assert "unsafe" in [e for e in f.log.history(tid) if e["kind"] == "reject"][0]["reason"]


def test_stale_customer_location_asks_for_fresh_evidence(fleet):
    f = fleet(robots=("g1",))
    c = f.canvas.g
    for eid, typ in (("mug_1", "object"), ("tray", "object"), ("guest_1", "person"), ("table_b", "table")):
        c.add_entity(eid, typ, eid)
    now = time.time()
    c.assert_fact("mug_1", "on", "tray", now, observer="xarm7_bimanual"); c.assert_fact("mug_1", "contents", "coffee", now, observer="xarm7_bimanual")
    c.assert_fact("guest_1", "sitting_at", "table_b", now - 900, observer="go2")
    tid = request(f, "deliver_tray", {"cup": "mug_1", "person": "guest_1"}, producer="xarm7_bimanual")
    f.rts["g1"].tick()
    assert f.log.get(tid)["status"] == "offered" and not f.bodies["g1"].calls
    rel = [e for e in f.log.history(tid) if e["kind"] == "release"][0]
    assert "stale" in rel["reason"]
    asks = [t for t in f.log.tasks() if t["task_kind"] == "locate_person"]
    assert len(asks) == 1 and asks[0]["created_by"] == "g1"


def test_go2_keeps_exploring_while_another_robot_fails(fleet):
    f = fleet(duty_every=0)
    f.bodies["xarm7_bimanual"].fail = True
    tid = request(f)
    assert spin(f, lambda: f.log.get(tid)["status"] == "failed", n=20)
    fail_seq = next(e["seq"] for e in events(f) if e["kind"] == "fail")
    spin(f, lambda: False, n=3)
    assert sum(1 for e in events(f) if e["kind"] == "duty_done" and e["producer"] == "go2" and e["seq"] > fail_seq) >= 2


def test_capability_check_comes_from_the_resume(fleet):
    f = fleet(robots=("g1",))
    k = f.pack.handovers["deliver_tray"]
    params = {"cup": "mug_1", "person": "guest_1"}
    assert f.rts["g1"].gaps_for(k, params) == []
    h1 = RobotRuntime("h1", f.pack, f.log, f.canvas, Body(f.w, "h1"), state_dir=f.dir, retriever_factory=_RecentRetriever, execution_mode="privileged_evaluation")
    assert h1.gaps_for(k, params)                                   # no hands: it never claims the delivery


def test_payload_schema_is_enforced(fleet):
    f = fleet(robots=("g1",))
    bad = H.make_payload(f.pack, "locate_person", {"person": "guest_1"})
    bad["params"]["person"] = "nobody_99"
    with pytest.raises(f.log.Refused, match="not an entity"):
        f.log.offer("x1", "locate_person", "operator", payload=bad, required_capabilities=bad["required_skills"])


def test_deployment_runtime_refuses_privileged_simulator_backend(fleet):
    f = fleet(robots=("g1",))
    with pytest.raises(ValueError, match="refuses a privileged"):
        RobotRuntime("go2", f.pack, f.log, f.canvas, Body(f.w, "go2"), state_dir=f.dir / "deploy", retriever_factory=_RecentRetriever)


def test_runtime_source_uses_no_simulator_oracle_or_layout_pose_inputs():
    import inspect
    import crossbot.runtime.robot as runtime
    src = inspect.getsource(runtime)
    for forbidden in ("SymbolicWorld", "load_priors", "known_ids(", ".truth(", "set_fact", "layout.yaml", "usd"):
        assert forbidden not in src


class ReplayBody:
    contract = {"backend": "recorded_body_replay", "privileged": False, "purpose": "replay contract test"}

    def __init__(self, transcript):
        self.t = list(transcript)

    def _next(self, op, step=None):
        got = self.t.pop(0)
        # same command; its per-run identity (_cmd: cmd_id/task/token from the ActuatorGate, #59) differs by design
        strip = lambda s: None if s is None else {k: v for k, v in s.items() if k != "_cmd"}
        assert got["op"] == op and strip(got.get("step")) == strip(step)
        if op == "execute":
            assert {"cmd_id", "task_id", "token"} <= set(step["_cmd"])
        return got["out"]

    def observe(self):
        return self._next("observe")

    def observe_full(self):
        return self._next("observe_full")

    def execute(self, step):
        return self._next("execute", step)


def test_runtime_replays_recorded_body_without_world_access(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    live = f.bodies["xarm7_bimanual"]
    trace = []
    for op in ("observe", "observe_full", "execute"):
        fn = getattr(live, op)
        def wrap(*a, _fn=fn, _op=op):
            out = _fn(*a)
            trace.append({"op": _op, "step": a[0] if a else None, "out": out})
            return out
        setattr(live, op, wrap)
    rt = f.rts["xarm7_bimanual"]
    trace.append({"op": "observe", "step": None, "out": f.w.observe("xarm7_bimanual", delta=False)})
    tid = request(f)
    assert spin(f, lambda: f.log.get(tid)["status"] == "completed", n=5)
    commands = [x["step"] for x in trace if x["op"] == "execute"]
    g = fleet(robots=())
    # the transcript was recorded from the privileged symbolic world (observations carry no measured provenance), so the
    # replay runs as labelled privileged evaluation; in deployment the positive tray precondition (pack, e2e A2) would
    # rightly refuse 'unknown'-source evidence
    g.rts["xarm7_bimanual"] = RobotRuntime("xarm7_bimanual", g.pack, g.log, g.canvas, ReplayBody(trace), state_dir=g.dir / "replay",
                                            retriever_factory=_RecentRetriever, claim_jitter_s=0, execution_mode="privileged_evaluation")
    g.rts["xarm7_bimanual"].start()
    tid2 = request(g)
    assert spin(g, lambda: g.log.get(tid2)["status"] == "completed", n=5)
    assert not g.rts["xarm7_bimanual"].body.b.t


def test_failed_primary_skill_calls_robot_local_fallback_through_actuator_gate(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]
    live = f.bodies["xarm7_bimanual"]
    seen = {}
    class Fallback:
        def run(self, ctx, skill, params, reason):
            seen.update(skill=skill, trigger=reason["trigger"], body=type(ctx.body).__name__)
            live.fail = False
            r = ctx.body.execute({"action": skill, "target": params.get("object"), "args": {k: v for k, v in params.items() if k != "object"}})
            return {"status": "succeeded" if r.get("success") else "failed", "reason": r.get("failure_reason"), "evidence": [], "program_id": "test",
                    "commands": [r.get("cmd_id")]}
    rt.fallback = Fallback()
    live.fail = True
    tid = request(f)
    assert spin(f, lambda: f.log.get(tid)["status"] == "completed", n=3)
    assert seen == {"skill": "pick", "trigger": "verification_failed", "body": "ActuatorGate"}


def test_pilot_without_capabilities_cannot_run_fallback(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]
    body = f.bodies["xarm7_bimanual"]
    body.contract = {"backend": "isaac_pilot", "privileged": True, "capabilities": []}
    class MustNotRun:
        def run(self, *args):
            pytest.fail("unready pilot fallback executed")
    rt.fallback = MustNotRun()
    body.fail = True
    tid = request(f)
    assert spin(f, lambda: f.log.get(tid)["status"] == "failed", n=3)
    assert body.calls == []


def test_unready_pilot_takeover_refused_before_actuation(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]
    f.bodies["xarm7_bimanual"].contract = {"backend": "isaac_pilot", "privileged": True, "capabilities": []}
    tid = request(f)
    token = f.log.claim(tid, rt.me, rt.caps, 120)
    a = {"task": tid, "token": token, "kind": "serve_coffee", "env": {"cup": "mug_1", "person": "guest_1"}, "takeover_from": "previous_robot"}
    rt.state.d["active"] = a
    rt.reverify(a, rt.pack.handovers["serve_coffee"])
    assert rt.state.d["active"] is None
    assert f.bodies[rt.me].calls == []


def test_region_navigation_matches_world_execution_contract(fleet):
    f = fleet(robots=())
    out = f.w.execute("go2", {"action": "navigate_to", "target": "seating_area", "args": {}})
    assert out["success"], out["failure_reason"]
    bad = f.w.execute("go2", {"action": "inspect", "target": "seating_area", "args": {}})
    assert not bad["success"]


def test_model_planner_gets_json_null_target_and_region_path_completes(fleet):
    from crossbot.vlm import ScriptedVLM
    f = fleet(robots=())
    prompts = []
    steps = [[{"step": 1, "action": "navigate_to", "target": "seating_area", "args": {}}],
             [{"step": 2, "action": "survey", "target": None, "args": {"targets": ["seating_area"]}}]]
    def plan(prompt, images):
        prompts.append(prompt)
        return {"plan": steps.pop(0) if steps else []}
    rt = RobotRuntime("go2", f.pack, f.log, f.canvas, Body(f.w, "go2"), llm=ScriptedVLM({"plan": plan}), state_dir=f.dir / "llm",
                      retriever_factory=_RecentRetriever, claim_jitter_s=0, execution_mode="privileged_evaluation")
    rt.start(); f.rts["go2"] = rt
    p = H.make_payload(f.pack, "locate_person", {"person": "guest_1"})
    f.log.offer("locate-scripted", "locate_person", "operator", required_capabilities=p["required_skills"], refs=p["refs"], payload=p,
                event_id="locate-scripted:offer")
    assert spin(f, lambda: f.log.get("locate-scripted")["status"] == "completed", n=3)
    assert any('with target null' in x for x in prompts)


def test_fallback_context_optional_fields_come_only_from_adapter(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    seen = {}
    class Probe:
        def run(self, ctx, skill, params, reason):
            seen.update(now=ctx.now, perceive=ctx.perceive, map_frame=ctx.map_frame, concepts=ctx.concepts,
                        backend_mode=ctx.backend_mode, fallback_execution=ctx.fallback_execution, reason=reason,
                        sensor_clock=ctx.sensor_clock, surface_normal=ctx.surface_normal, check_effect=ctx.check_effect)
            return {"status": "declined", "reason": "probe only", "evidence": [], "commands": []}
    rt.fallback = Probe(); live.fail = True
    tid = request(f)
    assert spin(f, lambda: f.log.get(tid)["status"] == "failed", n=3)
    assert seen["perceive"] is seen["map_frame"] is seen["concepts"] is seen["backend_mode"] is None
    assert seen["sensor_clock"] == "symbolic_world_t"             # the fixture's labelled clock (live probe needs one)
    assert seen["surface_normal"] is seen["check_effect"] is None  # absent on the adapter
    assert callable(seen["now"])                                   # the fixture's labelled symbolic-world clock, from the adapter
    assert seen["fallback_execution"] is False
    assert set(seen["reason"]) == {"trigger", "reason"} and seen["reason"]["trigger"] == "verification_failed"


def test_symbolic_entity_navigation_preserved_and_unknown_region_rejected(fleet):
    f = fleet(robots=())
    target = "table_a"
    pose = f.w.approach_pose("go2", target)
    out = f.w.execute("go2", {"action": "navigate_to", "target": target, "args": {}})
    assert out["success"], out["failure_reason"]
    assert tuple(f.w.R["go2"]["pose"]) == tuple(pose)
    before = tuple(f.w.R["go2"]["pose"])
    bad = f.w.execute("go2", {"action": "navigate_to", "target": "unknown-region-regression", "args": {}})
    assert not bad["success"] and "unknown entities" in bad["failure_reason"]
    assert tuple(f.w.R["go2"]["pose"]) == before


class FixedClockBody(Body):
    """Adapter whose sensor clock reads 123.25 (a labelled fixture clock, not wall time); its full observations are
    stamped in that clock, below it and advancing, so the live probe sees a fresh feed."""
    def now(self):
        return 123.25

    def observe_full(self):
        self._k = getattr(self, "_k", 0) + 1
        return {**self.w.observe(self.r, delta=False), "stamp": 123.25 - 0.5 / self._k}


def test_optional_adapter_sensor_clock_forwarded_without_wall_time_or_binding(fleet):
    f = fleet(robots=("xarm7_bimanual",), body_cls=FixedClockBody)
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    live.perceive = lambda concept, sensors, since_s: {"concept": concept, "stamp": 123.0}
    live.map_frame = "fixture_sensor_map"; live.concepts = ("fixture",)
    live.contract = {**live.contract, "mode": "simulation"}
    captured = {}
    class Probe:
        def run(self, ctx, skill, params, reason):
            captured.update(now=ctx.now(), seen=ctx.perceive("fixture", [], 122), frame=ctx.map_frame,
                            mode=ctx.backend_mode, execution=ctx.fallback_execution)
            return {"status": "declined", "reason": "sensor context test only"}
    rt.fallback = Probe(); live.fail = True
    tid = request(f)
    assert spin(f, lambda: f.log.get(tid)["status"] == "failed", n=3)
    assert captured == {"now": 123.25, "seen": {"concept": "fixture", "stamp": 123.0}, "frame": "fixture_sensor_map",
                        "mode": "simulation", "execution": False}


def test_stale_effect_in_memory_cannot_verify_fallback(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    class ClaimsSuccess:
        def run(self, ctx, skill, params, reason):
            # an OLD matching fact is in memory, but nothing was executed and the fresh observation will not show it
            ctx.canvas.g.assert_fact(params["object"], "held_by", "xarm7_bimanual", 1.0, observer="old_record")
            return {"status": "succeeded", "reason": "claimed", "evidence": [], "commands": []}
    rt.fallback = ClaimsSuccess(); live.fail = True
    tid = request(f)
    assert spin(f, lambda: f.log.get(tid)["status"] == "failed", n=3)
    assert "pick" not in live.calls


def test_lease_loss_during_fallback_stops_and_makes_no_transition(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    at_start = {}
    class LosesClaim:
        def run(self, ctx, skill, params, reason):
            at_start["n"] = len(live.stop_log)               # after the feature-start live probe's idle stop
            f.log.release(ctx.task_id, ctx.robot, ctx.token, "renewal lost during long fallback")
            return {"status": "succeeded", "reason": "finished after lease loss", "evidence": [], "commands": []}
    rt.fallback = LosesClaim(); live.fail = True
    tid = request(f)
    for _ in range(3):
        rt.tick()
        if rt.state.d.get("ambiguous"):
            break
    kinds = [e.get("kind") for e in f.log.history(tid)]
    assert len(live.stop_log) > at_start["n"] and rt.state.d.get("ambiguous")   # stopped after the claim loss
    amb = next(iter(rt.state.d["ambiguous"].values()))
    assert amb["stop_acked"] is True and amb["skill"] == "pick"
    assert "complete" not in kinds and "fail" not in kinds
    assert not any(e.get("kind") == "progress" and (e.get("payload") or {}).get("step") for e in f.log.history(tid))


def test_entity_takes_precedence_over_same_named_region_and_region_without_waypoints_uses_rect_centre(fleet):
    f = fleet(robots=())
    w = f.w
    base_region = next(iter(w.regions.values()))
    expected = w.approach_pose("go2", "table_a")
    w.regions["table_a"] = base_region                        # same name in E and regions: the entity wins
    assert w.approach_pose("go2", "table_a") == expected
    del w.regions["table_a"]
    probe = base_region.model_copy(update={"waypoints": []}) if hasattr(base_region, "model_copy") else base_region
    w.regions["centre_probe"] = probe
    x, y, _ = w.approach_pose("go2", "centre_probe")
    r = probe.rect
    assert (x, y) == ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)


def test_actuation_note_lets_a_later_claimant_see_prior_actuation(fleet):
    from crossbot.agent.actuation import prior_actuation
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]
    tid = request(f)
    token = f.log.claim(tid, rt.me, rt.caps, 120)
    f.log.ack(tid, rt.me, token, payload={"preconditions_checked": []}, lease_s=120)
    a = {"task": tid, "token": token}
    rt.gate_for(a, rt.pack.handovers["serve_coffee"])({"action": "press", "target": "coffee_machine", "args": {}})
    f.log.release(tid, rt.me, token, "lease lost")
    prior = prior_actuation(f.log.history(tid))
    assert [(p["action"], p["target"]) for p in prior] == [("press", "coffee_machine")]


def test_cached_observation_from_before_fallback_does_not_verify(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    stale = {}
    class Picks:
        def run(self, ctx, skill, params, reason):
            stale["obs"] = {**f.w.observe(rt.me, delta=False), "stamp": f.w.t}       # snapshot taken BEFORE the action
            live.fail = False
            ctx.body.execute({"action": skill, "target": params.get("object"), "args": {}})
            f.w.t += 1.0
            live.observe_full = lambda: stale["obs"]                                  # backend returns the cached snapshot
            return {"status": "succeeded", "reason": "", "evidence": [], "commands": []}
    rt.fallback = Picks(); live.fail = True
    tid = request(f)
    assert spin(f, lambda: f.log.get(tid)["status"] == "failed", n=3)
    assert "not after the action end" in f.log.get(tid).get("reason", "") or any(
        "not after the action end" in str(e.get("reason")) for e in f.log.history(tid))


def test_negated_effect_needs_the_subject_to_be_observed(fleet):
    from types import SimpleNamespace as NS
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    class C:
        def __init__(self, pred, a, b, negated): self.pred, self.a, self.b, self.negated, self.derived = pred, a, b, negated, False
        def bind(self, params, robot):
            v = lambda x: robot if x == "self" else params.get(x, x)
            return self.pred, v(self.a), v(self.b)
    spec = NS(effects=[C("held_by", "object", "self", False), C("on", "tray", "table_a", True)])
    class Proxy:
        def __init__(self, c): self.c = c
        def get(self, name): return spec if name == "probe_skill" else self.c.get(name)
        def __getattr__(self, k): return getattr(self.c, k)
    rt.catalog = Proxy(rt.catalog)
    live.observe_full = lambda: {"entities": [], "facts": [{"subject": "mug_1", "predicate": "held_by", "obj": rt.me}], "stamp": 5.0}
    ok, ev, missing = rt.fresh_effects("probe_skill", {"object": "mug_1"}, measured_after=1.0)
    assert ev and not ok and any("did not see" in m for m in missing)


def test_unacknowledged_stop_after_claim_loss_blocks_new_work_and_alerts(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    class LosesClaim:
        def run(self, ctx, skill, params, reason):
            live.safe_stop = lambda: False   # the controller fails AFTER the feature-start probe
            f.log.release(ctx.task_id, ctx.robot, ctx.token, "renewal lost")
            return {"status": "succeeded", "reason": "", "evidence": [], "commands": []}
    rt.fallback = LosesClaim(); live.fail = True
    request(f)
    for _ in range(3):
        rt.tick()
    assert rt.state.d.get("blocked") and rt.tick() == "blocked"
    amb = next(iter(rt.state.d["ambiguous"].values()))
    assert amb["stop_acked"] is False
    assert any(e["kind"] == "operator_alert" and e["producer"] == rt.me for e in events(f))
    request(f, params={"person": "guest_2"})
    calls = list(live.calls)
    for _ in range(3):
        assert rt.tick() == "blocked"
    assert live.calls == calls


def test_post_fallback_observation_error_is_ambiguous_without_transition(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    class Breaks:
        def run(self, ctx, skill, params, reason):
            def boom():
                raise RuntimeError("camera disconnected")
            live.observe_full = boom
            return {"status": "succeeded", "reason": "", "evidence": [], "commands": []}
    rt.fallback = Breaks(); live.fail = True
    tid = request(f)
    for _ in range(3):
        rt.tick()
        if rt.state.d.get("ambiguous"):
            break
    amb = next(iter(rt.state.d["ambiguous"].values()))
    assert "camera disconnected" in amb["reason"] and amb["stop_acked"] is True
    kinds = [e.get("kind") for e in f.log.history(tid)]
    assert "complete" not in kinds and "fail" not in kinds


def test_restart_without_backend_readiness_blocks_instead_of_exiting(fleet):
    f = fleet(robots=())
    body = Body(f.w, "xarm7_bimanual")
    body.contract = {"backend": "isaac_pilot", "privileged": True, "capabilities": []}
    rt = RobotRuntime("xarm7_bimanual", f.pack, f.log, f.canvas, body, state_dir=f.dir / "restart", retriever_factory=_RecentRetriever,
                      claim_jitter_s=0, execution_mode="privileged_evaluation")
    rt.state.d["active"] = {"task": "t-restart", "token": "tok#1", "kind": "serve_coffee", "env": {}, "payload": {}, "step": 1, "phase": "running"}
    rt.state.save()
    f.log.get = lambda tid: {"task_id": tid, "claimed_by": "xarm7_bimanual", "claim_token": "tok#1", "status": "in_progress"}
    rt.start()
    assert rt.state.d.get("blocked") and rt.tick() == "blocked"


def test_privileged_observation_keeps_privileged_provenance(fleet):
    f = fleet(robots=("go2",))
    rt = f.rts["go2"]
    rt.body.b.observe_full = lambda: {"source": "perception", "entities": [],
                                      "facts": [{"subject": "guest_9", "predicate": "sitting_at", "obj": "table_b"}]}
    rt.body.observe_full()
    fact = f.canvas.g.current("guest_9", "sitting_at")
    assert fact is not None and fact.source == "privileged_sim"
    assert any(str(e).startswith("provenance:receipt_clock") for e in fact.evidence)


def test_unprivileged_observation_without_stamp_or_provenance_is_refused(fleet):
    f = fleet(robots=("go2",))
    rt = f.rts["go2"]; body = rt.body.b
    body.contract = {"backend": "real_adapter_fixture", "privileged": False, "capabilities": []}
    body.observe_full = lambda: {"source": "perception", "entities": [],
                                 "facts": [{"subject": "guest_8", "predicate": "sitting_at", "obj": "table_b"}]}
    rt.body.observe_full()
    assert f.canvas.g.current("guest_8", "sitting_at") is None
    assert rt.state.d["refused_observations"][-1]["n"] == 1
    body.observe_full = lambda: {"source": "perception", "provenance": "go2/head_d435i sam3", "entities": [],
                                 "facts": [{"subject": "guest_8", "predicate": "sitting_at", "obj": "table_b", "stamp": 1.0e9 - 5}]}
    rt.body.observe_full()
    fact = f.canvas.g.current("guest_8", "sitting_at")
    assert fact is not None and fact.source == "perception" and fact.valid_from == 1.0e9 - 5


def test_wake_interrupts_the_idle_wait(fleet):
    import threading
    f = fleet(robots=("go2",))
    rt = f.rts["go2"]
    threading.Timer(0.05, rt.wake).start()
    t0 = time.monotonic(); rt.wait(5.0)
    assert time.monotonic() - t0 < 2.0


# ---------------- PR #58 rebase on #57/#59: one stop rule, command identity, measured evidence ----------------

def _probe(rt, effects):
    """Install a probe skill with the given (pred, a, b, negated) effects on rt's catalog (test-only)."""
    from types import SimpleNamespace as NS
    class C:
        def __init__(self, pred, a, b, negated): self.pred, self.a, self.b, self.negated, self.derived = pred, a, b, negated, False
        def bind(self, params, robot):
            v = lambda x: robot if x == "self" else params.get(x, x)
            return self.pred, v(self.a), v(self.b)
    spec = NS(effects=[C(*e) for e in effects])
    class Proxy:
        def __init__(self, c): self.c = c
        def get(self, name): return spec if name == "probe_skill" else self.c.get(name)
        def __getattr__(self, k): return getattr(self.c, k)
    rt.catalog = Proxy(rt.catalog)


def test_n1_evidence_fact_with_its_own_older_stamp_does_not_verify(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    _probe(rt, [("held_by", "object", "self", False)])
    # the observation is stamped after the action end, but the only evidence fact carries its own pre-action stamp
    live.observe_full = lambda: {"entities": [], "stamp": 5.0,
                                 "facts": [{"subject": "mug_1", "predicate": "held_by", "obj": rt.me, "stamp": 0.5}]}
    ok, ev, missing = rt.fresh_effects("probe_skill", {"object": "mug_1"}, measured_after=1.0)
    assert not ok and not ev and any("not after the action end" in m for m in missing)
    # same fact, own stamp after the action end: verified (positive control; no observation-level stamp needed)
    live.observe_full = lambda: {"entities": [],
                                 "facts": [{"subject": "mug_1", "predicate": "held_by", "obj": rt.me, "stamp": 1.5}]}
    ok, ev, missing = rt.fresh_effects("probe_skill", {"object": "mug_1"}, measured_after=1.0)
    assert ok and ev


def test_n1_fact_stamped_at_or_without_stamp_relative_to_action_end_does_not_verify(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    _probe(rt, [("held_by", "object", "self", False)])
    for obs in ({"stamp": 1.0, "facts": [{"subject": "mug_1", "predicate": "held_by", "obj": rt.me}]},              # equal: not strictly after
                {"facts": [{"subject": "mug_1", "predicate": "held_by", "obj": rt.me}]},                            # no stamp at all
                {"stamp": 5.0, "facts": [{"subject": "mug_1", "predicate": "held_by", "obj": rt.me, "stamp": 1.0}]}):
        live.observe_full = lambda obs=obs: {"entities": [], **obs}
        ok, ev, missing = rt.fresh_effects("probe_skill", {"object": "mug_1"}, measured_after=1.0)
        assert not ok and not ev, obs


def test_n2_negation_subject_merely_listed_as_entity_is_not_seen(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    _probe(rt, [("held_by", "object", "self", False), ("on", "tray", "table_a", True)])
    held = {"subject": "mug_1", "predicate": "held_by", "obj": rt.me}
    tray = {"id": "tray", "type": "tray", "label": "tray"}

    def check(entities, facts, stamp=5.0):
        live.observe_full = lambda: {"entities": entities, "facts": facts, "stamp": stamp}
        return rt.fresh_effects("probe_skill", {"object": "mug_1"}, measured_after=1.0)

    ok, ev, missing = check([tray], [held])                       # listed in a scene catalogue only
    assert ev and not ok and any("did not see" in m and "tray" in m for m in missing)
    ok, _, _ = check([{**tray, "stamp": 0.5}], [held])            # its own stamp is from before the action
    assert not ok
    ok, _, _ = check([tray], [held, {"subject": "tray", "predicate": "on", "obj": "table_b", "stamp": 0.5}])   # only a stale fact
    assert not ok
    ok, _, _ = check([{**tray, "stamp": 2.0}], [held])            # measured: own stamp after the action end
    assert ok
    ok, _, _ = check([{**tray, "measured": True}], [held])        # measured flag in a fresh observation
    assert ok
    ok, _, _ = check([tray], [held, {"subject": "tray", "predicate": "on", "obj": "table_b"}])               # in a fresh fact
    assert ok


class _Backend:
    """Raw backend for GuardedBody stop tests."""
    contract = {"backend": "stop_fixture", "privileged": True}
    def __init__(self, answer=None, delay=0.0, exc=None):
        self.answer, self.delay, self.exc, self.steps = answer, delay, exc, []
    def observe(self): return {"entities": [], "facts": []}
    def safe_stop(self):
        if self.delay: time.sleep(self.delay)
        if self.exc: raise self.exc
        return self.answer
    def execute(self, step):
        self.steps.append(step); return {"success": True, "failure_reason": None, "facts": [], "entities": [], "evidence": []}


@pytest.mark.parametrize("answer,acked", [
    (True, True), ({"acknowledged": True, "quiescent": True, "speed": 0.0}, True),
    ({"acknowledged": False}, False), ({"acknowledged": "yes"}, False), ({"acknowledged": 1}, False), (1, False), ("ok", False),
    (None, False), ({"acknowledged": True, "quiescent": False}, False), ({"acknowledged": True, "speed": 0.5}, False)])
def test_guarded_body_stop_uses_the_canonical_rule(tmp_path, answer, acked):
    from crossbot.runtime.robot import GuardedBody, LocalState
    gb = GuardedBody(_Backend(answer), "g1", SharedCanvas(), LocalState(tmp_path / "s.json"))
    assert gb.stop() is acked
    assert gb.last_stop["acked"] is acked and gb.state.d["last_safe_stop"]["acked"] is acked


@pytest.mark.parametrize("backend", [_Backend(True, delay=3.0), _Backend(exc=RuntimeError("bus fault"))])
def test_guarded_body_stop_is_bounded_and_failures_are_not_acknowledged(tmp_path, backend):
    from crossbot.runtime.robot import GuardedBody, LocalState
    gb = GuardedBody(backend, "g1", SharedCanvas(), LocalState(tmp_path / "s.json"))
    t0 = time.monotonic()
    assert gb.stop() is False
    assert time.monotonic() - t0 < gb.STOP_ACK_TIMEOUT_S + 0.5
    assert "did not answer" in gb.last_stop["detail"] or "raised" in gb.last_stop["detail"]


def test_gate_stop_through_guarded_body_sees_backend_quiescence(tmp_path):
    from crossbot.agent.actuation import call_stop
    from crossbot.runtime.robot import GuardedBody, LocalState
    gb = GuardedBody(_Backend({"acknowledged": True, "quiescent": True, "speed": 0.4}), "g1", SharedCanvas(), LocalState(tmp_path / "s.json"))
    st = call_stop(gb, 1.0)                                   # what ActuatorGate._stop does with its body (the GuardedBody)
    assert st["method"] == "safe_stop" and st["acked"] is False and "residual speed" in st["detail"]


def test_lease_lost_before_command_records_canonical_stop_and_sends_nothing(tmp_path):
    from crossbot.runtime.robot import GuardedBody, LocalState, LeaseLost
    be = _Backend({"acknowledged": "yes"})
    gb = GuardedBody(be, "g1", SharedCanvas(), LocalState(tmp_path / "s.json"))
    def gate(step): raise LeaseLost("lease expired")
    gb.gate = gate
    r = gb.execute({"action": "pick", "target": "mug_1", "args": {}})
    assert r["success"] is False and r["not_executed"] and r["stop_acked"] is False and not be.steps
    assert gb.state.d["last_safe_stop"]["acked"] is False


def test_command_identity_reaches_backend_and_matches_the_actuation_note(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    seen = []
    inner = live.execute
    live.execute = lambda step: seen.append(dict(step)) or inner(step)
    tid = request(f)
    token = f.log.claim(tid, rt.me, rt.caps, 120)
    f.log.ack(tid, rt.me, token, payload={"preconditions_checked": []}, lease_s=120)
    rt.state.d["active"] = {"task": tid, "token": token}
    rt.body.gate = rt.gate_for({"task": tid, "token": token}, rt.pack.handovers["serve_coffee"])
    rt.actuator.execute({"action": "press", "target": "coffee_machine", "args": {}})
    cmd = seen[-1]["_cmd"]
    assert cmd["task_id"] == tid and cmd["token"] == token and cmd["cmd_id"].startswith(rt.me)
    notes = [e.get("reason") for e in f.log.history(tid) if e.get("kind") == "progress"]
    assert any(n and n.startswith(f"actuation:{cmd['cmd_id']} press coffee_machine") for n in notes)
    assert any(r.get("cmd_id") == cmd["cmd_id"] and r["phase"] == "intent" for r in rt.actuator.journal.records)


def test_hanging_stop_after_claim_loss_is_bounded_unacked_and_blocks(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    class LosesClaim:
        def run(self, ctx, skill, params, reason):
            live.safe_stop = lambda: time.sleep(3.0) or True   # the controller fails AFTER the feature-start probe
            f.log.release(ctx.task_id, ctx.robot, ctx.token, "renewal lost")
            return {"status": "succeeded", "reason": "", "evidence": [], "commands": []}
    rt.fallback = LosesClaim(); live.fail = True
    request(f)
    t0 = time.monotonic()
    for _ in range(3):
        rt.tick()
        if rt.state.d.get("blocked"):
            break
    assert time.monotonic() - t0 < 2 * rt.body.STOP_ACK_TIMEOUT_S + 3.0
    amb = next(iter(rt.state.d["ambiguous"].values()))
    assert amb["stop_acked"] is False and "did not answer" in amb["stop_detail"]
    assert rt.tick() == "blocked"


def test_non_canonical_stop_answer_after_claim_loss_blocks(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    class LosesClaim:
        def run(self, ctx, skill, params, reason):
            live.safe_stop = lambda: {"acknowledged": "yes"}   # the controller fails AFTER the feature-start probe
            f.log.release(ctx.task_id, ctx.robot, ctx.token, "renewal lost")
            return {"status": "succeeded", "reason": "", "evidence": [], "commands": []}
    rt.fallback = LosesClaim(); live.fail = True
    request(f)
    for _ in range(3):
        rt.tick()
    assert rt.state.d.get("blocked") and next(iter(rt.state.d["ambiguous"].values()))["stop_acked"] is False


# ---------------- round 5 (review of 13f1451): restart evidence must follow the dispatch ----------------

def _pending(rt, task, i, **kw):
    rec = {"task": task, "step": i, "action": "probe_skill", "target": "mug_1", "args": {}, "status": "dispatched",
           "cmd_id": f"{rt.me}-probe", "sensor_t": 1.0, "t": 0.0}
    rec.update(kw)
    rt.state.d["actions"][f"{task}:{i}:probe"] = rec


def test_reviewer_probe_p1_reconcile_refuses_evidence_measured_before_dispatch(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    _probe(rt, [("held_by", "object", "self", False)])
    live.now = lambda: 2.0
    live.observe_full = lambda: {"entities": [], "stamp": 0.5,
                                 "facts": [{"subject": "mug_1", "predicate": "held_by", "obj": rt.me, "stamp": 0.5}]}
    # reviewer probe exactly: no dispatch record at all -> ambiguous (was 'done')
    assert rt.reconcile({"task": "t"}, 0, "probe_skill", {"object": "mug_1"}).startswith("ambiguous")
    _pending(rt, "t", 0)                                       # dispatched at sensor time 1.0
    assert rt.reconcile({"task": "t"}, 0, "probe_skill", {"object": "mug_1"}).startswith("ambiguous")
    live.observe_full = lambda: {"entities": [], "stamp": 1.0,  # equal to the dispatch: not strictly after
                                 "facts": [{"subject": "mug_1", "predicate": "held_by", "obj": rt.me}]}
    assert rt.reconcile({"task": "t"}, 0, "probe_skill", {"object": "mug_1"}).startswith("ambiguous")
    live.observe_full = lambda: {"entities": [], "stamp": 1.5,  # per-fact stamp wins over a fresh observation stamp
                                 "facts": [{"subject": "mug_1", "predicate": "held_by", "obj": rt.me, "stamp": 0.9}]}
    assert rt.reconcile({"task": "t"}, 0, "probe_skill", {"object": "mug_1"}).startswith("ambiguous")
    live.observe_full = lambda: {"entities": [], "stamp": 1.5,
                                 "facts": [{"subject": "mug_1", "predicate": "held_by", "obj": rt.me}]}
    assert rt.reconcile({"task": "t"}, 0, "probe_skill", {"object": "mug_1"}) == "done"   # positive control
    assert rt.last_reconcile_evidence


@pytest.mark.parametrize("case", ["no_sensor_t", "no_cmd_id", "no_clock_now", "clock_regressed"])
def test_reconcile_without_a_bounded_dispatch_is_ambiguous(fleet, case):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    _probe(rt, [("held_by", "object", "self", False)])
    live.observe_full = lambda: {"entities": [], "stamp": 5.0, "facts": [{"subject": "mug_1", "predicate": "held_by", "obj": rt.me}]}
    live.now = lambda: 6.0
    _pending(rt, "t", 0, **({"sensor_t": None} if case == "no_sensor_t" else {"cmd_id": None} if case == "no_cmd_id" else {}))
    if case == "no_clock_now":
        live.now = lambda: float("nan")
    if case == "clock_regressed":
        live.now = lambda: 0.5
    assert rt.reconcile({"task": "t"}, 0, "probe_skill", {"object": "mug_1"}).startswith("ambiguous")


def test_dispatch_records_adapter_sensor_clock_and_restart_needs_later_evidence(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    xa = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    live.crash_after = "press"
    tid = request(f)
    with pytest.raises(Crash):
        spin(f, lambda: False, n=3)
    pend = [a for a in xa.state.d["actions"].values() if a["status"] == "dispatched"]
    assert [a["action"] for a in pend] == ["press"] and pend[0]["sensor_t"] is not None and pend[0]["cmd_id"]
    # the world-side effect is real, but the adapter now replays a cached observation from BEFORE the dispatch
    cached = {**f.w.observe("xarm7_bimanual", delta=False), "stamp": pend[0]["sensor_t"] - 1.0}
    live.freeze = cached                                     # frozen feed (test hook, no method replacement)
    xa.actuator.close()
    xa2 = RobotRuntime("xarm7_bimanual", f.pack, f.log, f.canvas, live, state_dir=f.dir,
                       retriever_factory=_RecentRetriever, claim_jitter_s=0, execution_mode="privileged_evaluation")
    xa2.start(); xa2.tick()
    # session binding (#62): restart reconciliation now starts with a live probe; a frozen feed is refused BEFORE any
    # reconciliation verdict, so the robot blocks (operator alert) instead of reconciling from the cached observation
    assert xa2.state.d.get("blocked") and "restart reconciliation blocked" in xa2.state.d["blocked"]["reason"]
    assert "did not advance" in xa2.state.d["blocked"]["reason"] or "stale" in xa2.state.d["blocked"]["reason"]
    assert f.log.get(tid)["status"] != "completed"
    assert not [r for r in xa2.actuator.journal.records if r.get("phase") == "reconciled" and r.get("verdict") == "done"]
    assert sum(1 for l in f.w.log if l["skill"] == "press") == 1


def test_unacked_gate_stop_during_fallback_blocks_even_if_later_stop_acks(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    class StopsUnacked:
        def run(self, ctx, skill, params, reason):
            ctx.body.last_stop = {"acked": False, "detail": "watchdog stop timed out", "t": time.time()}   # gate watchdog outcome
            return {"status": "succeeded", "reason": "", "evidence": [], "commands": []}
    rt.fallback = StopsUnacked(); live.fail = True
    tid = request(f)
    for _ in range(3):
        rt.tick()
        if rt.state.d.get("blocked"):
            break
    assert rt.state.d.get("blocked") and "watchdog stop timed out" in rt.state.d["blocked"]["reason"]
    kinds = [e.get("kind") for e in f.log.history(tid)]
    assert "complete" not in kinds and "fail" not in kinds


@pytest.mark.parametrize("stamp", ["yesterday", float("nan"), float("inf"), None])
def test_unprivileged_malformed_stamp_is_refused_not_raised(fleet, stamp):
    f = fleet(robots=("go2",))
    rt = f.rts["go2"]; body = rt.body.b
    body.contract = {"backend": "real_adapter_fixture", "privileged": False}
    body.observe_full = lambda: {"source": "perception", "provenance": "go2/head_d435i sam3", "entities": [],
                                 "facts": [{"subject": "guest_7", "predicate": "sitting_at", "obj": "table_b", "stamp": stamp}]}
    rt.body.observe_full()
    assert f.canvas.g.current("guest_7", "sitting_at") is None and rt.state.d["refused_observations"][-1]["n"] == 1


# ---------------- round 6: fallback ctx forwards the adapter's sensor clock, face normals and effect checks ----------------

def test_fallback_ctx_forwards_sensor_clock_normal_and_effect_check_from_adapter(fleet):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    normal = lambda concept, target: {"normal": [1.0, 0.0, 0.0], "normal_cov": [[1e-4, 0, 0], [0, 1e-4, 0], [0, 0, 1e-4]],
                                      "calibration_id": "adapter-cal"}
    effect = lambda name, subject: {"verified": True, "reason": "adapter measured", "evidence": ["obs_x"]}
    live.sensor_clock, live.surface_normal, live.check_effect = "isaac_sim_time", normal, effect
    seen = {}
    class Probe:
        def run(self, ctx, skill, params, reason):
            seen.update(clock=ctx.sensor_clock, normal=ctx.surface_normal, effect=ctx.check_effect)
            return {"status": "declined", "reason": "probe only", "evidence": [], "commands": []}
    rt.fallback = Probe(); live.fail = True
    request(f)
    for _ in range(3):
        rt.tick()
        if seen:
            break
    assert seen == {"clock": "isaac_sim_time", "normal": normal, "effect": effect}   # the adapter's own objects, unchanged


@pytest.mark.parametrize("clock", [None, "", 5, ["sim"]])
def test_fallback_needing_a_sensor_clock_refuses_when_the_adapter_has_none(fleet, clock):
    f = fleet(robots=("xarm7_bimanual",))
    rt = f.rts["xarm7_bimanual"]; live = f.bodies["xarm7_bimanual"]
    live.sensor_clock = clock                     # no usable clock: the feature-start live probe refuses first
    live.surface_normal = "not callable"
    seen = {}
    class NeedsClock:                      # the r5 xArm fallback's rule: no ctx.sensor_clock -> refuse before any command
        def run(self, ctx, skill, params, reason):
            seen.update(clock=ctx.sensor_clock, normal=ctx.surface_normal)
            if not ctx.sensor_clock:
                return {"status": "failed", "reason": "context declares no sensor clock", "evidence": [], "commands": []}
            ctx.body.execute({"action": skill, "target": params.get("object"), "args": {}})
            return {"status": "succeeded", "reason": "", "evidence": [], "commands": []}
    rt.fallback = NeedsClock(); live.fail = True
    tid = request(f)
    assert spin(f, lambda: f.log.get(tid)["status"] == "failed", n=3)
    assert seen == {} and "pick" not in live.calls            # refused at fallback start, before the program ran
    notes = [json.loads(x) for x in open(rt.journal)]
    assert any(n["kind"] == "fallback_blocked" and "sensor clock" in n["reason"] for n in notes)
