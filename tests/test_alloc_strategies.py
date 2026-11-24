"""S8 task-allocation strategies (crossbot/runtime/allocation.py) and the E5 harness (crossbot/experiments/alloc_e5.py).
Symbolic protocol tests: privileged SymbolicWorld bodies in discrete-event virtual time; no physical task success."""
import inspect, json, re, threading

import pytest

from crossbot.core.envpack import load_envpack
from crossbot.core.resume import load_resumes
from crossbot.skills.catalog import load_catalog
from crossbot.skills.registry import load_registry
from crossbot.runtime import allocation as A
from crossbot.experiments import alloc_e5 as E


def _pack():
    pack = load_envpack("coffee_lab")
    return pack, load_resumes(), load_catalog(), load_registry(pack.registry)


def by_kind(m, kind):
    return [t for t in m["tasks"] if t["kind"] == kind]


class ScriptedLLM:
    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def json(self, prompt, kind="", robot="", seed_offset=0):
        self.calls.append({"kind": kind, "robot": robot, "prompt": prompt})
        return self.fn(prompt, kind, robot)


def test_default_allocation_is_claim_and_unknown_is_rejected():
    class RT:
        me = "x"
    assert isinstance(A.make_strategy(RT()), A.ClaimLease) and type(A.make_strategy(RT(), "claim")) is A.ClaimLease
    with pytest.raises(ValueError):
        A.make_strategy(RT(), "auction")
    with pytest.raises(ValueError):
        A.make_strategy(RT(), "fixed")                      # needs the deployment table
    with pytest.raises(ValueError):
        A.make_strategy(RT(), "discussion", variant="llm")   # needs an LLM


def test_static_assignment_follows_capability_then_role_hint():
    pack, res, cat, reg = _pack()
    for fleet in (E.FLEETS["F3"], E.FLEETS["F4"]):
        t = A.static_assignment(pack, res, cat, reg, fleet)
        assert t == {"deliver_tray": "g1", "locate_person": "go2", "serve_coffee": "xarm7_bimanual"}
    assert A.static_assignment(pack, res, cat, reg, ("g1", "h1"))["locate_person"] == "g1"   # no quadruped: capable, by id
    assert A.static_assignment(pack, res, cat, reg, ("go2",))["serve_coffee"] is None


def _runtimes(robots=("go2", "g1", "h1", "xarm7_bimanual")):
    import tempfile
    from crossbot.core.world import SymbolicWorld
    from crossbot.memory.canvas import SharedCanvas
    from crossbot.memory.events import EventLog
    from crossbot.runtime.logclient import HandoverLog
    from crossbot.runtime.robot import RobotRuntime
    from crossbot.runtime.retrieval import RecentRetriever
    pack, res, cat, reg = _pack()
    w = SymbolicWorld(pack, res, cat, reg, deployments={r: None for r in robots if r not in pack.deployment})
    s = E.VirtualScheduler()
    s.local.name = "test"
    log, canvas = HandoverLog(EventLog(None, "t", clock=s.clock)), SharedCanvas()
    d = tempfile.mkdtemp()
    rts = {r: RobotRuntime(r, pack, log, canvas, E.SymBody(w, r, s), state_dir=d, clock=s.clock, retriever_factory=RecentRetriever,
                           claim_jitter_s=0, execution_mode="privileged_evaluation") for r in robots}
    for rt in rts.values():
        rt.agent.observe({})
    return pack, rts


def test_estimate_is_grounded_in_resume_catalog_registry_and_memory():
    pack, rts = _runtimes()
    serve, locate = pack.handovers["serve_coffee"], pack.handovers["locate_person"]
    xa = A.estimate(rts["xarm7_bimanual"], serve, {"cup": "mug_1", "person": "guest_1"})
    g1 = A.estimate(rts["g1"], serve, {"cup": "mug_1", "person": "guest_1"})
    assert xa["travel_s"] == 0.0 and xa["preferred"] and xa["prefer_bonus_s"] == A.PREFER_BONUS_S
    assert xa["skills_s"] == sum(rts["g1"].catalog.get(s.skill).nominal_s for s in serve.recipe) == g1["skills_s"]
    nav = rts["g1"].catalog.get("navigate_to").nominal_s
    assert g1["travel_s"] > 0 and g1["travel_s"] % (nav * A.REF_NAV_SPEED_MPS / 0.4) == pytest.approx(0, abs=1e-6)  # g1 nav 0.4 m/s
    assert xa["status_penalty_s"] == 7 * A.STATUS_PENALTY_S["untrained"]          # registry: all xArm skills untrained
    assert xa["cost_s"] < g1["cost_s"]
    go2 = A.estimate(rts["go2"], locate, {"person": "guest_1"})
    h1 = A.estimate(rts["h1"], locate, {"person": "guest_1"})
    assert go2["preferred"] and not h1["preferred"] and go2["cost_s"] < h1["cost_s"]
    assert A.estimate(rts["g1"], serve, {"cup": "mug_1"}, load_s=30)["load_s"] == 30
    s = A.resume_summary(rts["go2"])
    assert s["perception_range_m"] == 4.0 and s["mobile"] and "survey" in s["skills"]


def test_fixed_addresses_every_offer_including_follow_ons():
    m = E.run_one(E.scenario(0, "F3", "nominal"), "fixed")
    table = m["static_table"]
    assert m["operator_completion_rate"] == 1.0
    for t in m["tasks"]:
        assert t["recipient"] == table[t["kind"]] and t["claimers"] == [table[t["kind"]]]
    d = by_kind(m, "deliver_tray")[0]
    assert d["producer"] == "xarm7_bimanual" and d["recipient"] == "g1"         # follow-on addressed by its producer


@pytest.mark.parametrize("workload", ["nominal", "burst"])
def test_discussion_det_one_commit_per_task_by_the_cheapest_speaker(workload):
    import crossbot.experiments.alloc_e5 as M
    cap = {}
    orig = M.metrics

    def keep(sc, cond, log, *a, **k):
        cap["log"] = log
        return orig(sc, cond, log, *a, **k)
    M.metrics = keep
    try:
        m = E.run_one(E.scenario(3, "F4", workload), "discussion_det")
    finally:
        M.metrics = orig
    log = cap["log"]
    allev = log.poll_all(0, 100000)

    def busy_at(seq, tid):
        holder = {}
        for e in allev:
            if e["seq"] >= seq:
                break
            if e["kind"] == "claim":
                holder[e["task_id"]] = e["producer"]
            elif e["kind"] in ("release", "lease_expired", "reject", "complete", "fail", "cancel", "expire"):
                holder.pop(e["task_id"], None)
        return {r for t2, r in holder.items() if t2 != tid}
    assert m["conflicts"]["contradictory_commits"] == 0 and m["conflicts"]["commit_not_honoured"] == 0
    assert m["conflicts"]["double_active_claims"] == 0
    for t in log.tasks():
        h = log.history(t["task_id"])
        commits = [e for e in h if e["kind"] == "alloc_commit"]
        args = {e["producer"]: e["payload"] for e in h if e["kind"] == "alloc_argument"}
        assert len(commits) == 1, t["task_id"]
        winner = commits[0]["producer"]
        claim = next(e for e in h if e["kind"] == "claim")
        assert claim["producer"] == winner and claim["seq"] > commits[0]["seq"]
        basis = set(commits[0]["payload"]["basis"])
        busy = busy_at(commits[0]["seq"], t["task_id"])
        spoken = {r: p for r, p in args.items() if r not in busy and p.get("eligible")
                  and any(e["id"] in basis for e in h if e["producer"] == r and e["kind"] == "alloc_argument")}
        if commits[0]["payload"].get("winner") == winner and spoken:
            best = min(spoken, key=lambda r: (spoken[r]["estimate"]["cost_s"], r))
            assert winner == best or m["conflicts"]["stall_fallbacks"] > 0


def test_negotiation_det_cheaper_peer_counters_and_proposer_yields():
    m = E.run_one(E.scenario(0, "F4", "nominal"), "negotiation_det")
    yielded = [t for t in m["tasks"] if t["yield_to"]]
    assert yielded
    for t in yielded:
        assert t["proposer"] != t["yield_to"] == t["commit_by"] == t["claimers"][0]
        assert t["alloc_messages"].get("alloc_counter")
    serve = by_kind(m, "serve_coffee")[0]
    assert serve["proposer"] == "g1" and serve["completed_by"] == "xarm7_bimanual"     # g1 asked first, xArm was cheaper
    assert m["conflicts"]["contradictory_commits"] == 0 and m["operator_completion_rate"] == 1.0


def test_dropout_fixed_cannot_reassign_but_claim_can():
    sc = E.scenario(1, "F4", "dropout")
    late = [q for q in sc["requests"] if q["kind"] == "locate_person" and q["at"] > 35]
    assert late
    fx = E.run_one(sc, "fixed", horizon_s=400.0)
    cl = E.run_one(sc, "claim", horizon_s=400.0)
    late_fx = [t for t in by_kind(fx, "locate_person") if t["producer"] == "operator" and t["offered_t"] > 37]
    assert late_fx and all(t["status"] == "offered" and t["recipient"] == "go2" for t in late_fx)
    late_cl = [t for t in by_kind(cl, "locate_person") if t["producer"] == "operator" and t["offered_t"] > 37]
    assert any(t["claimers"] and t["claimers"][0] != "go2" for t in late_cl)


def test_discussion_llm_only_the_named_robot_commits_and_invalid_answers_stall_to_claim():
    pick_go2 = ScriptedLLM(lambda p, k, r: {"robot": "go2", "reason": "scripted"})
    m = E.run_one(E.scenario(0, "F4", "nominal"), "discussion_llm", llm=pick_go2)
    loc = by_kind(m, "locate_person")[0]
    assert loc["completed_by"] == "go2" and m["llm"]["calls"] == len(pick_go2.calls) > 0
    assert all(c["kind"] == "discussion_choose" for c in pick_go2.calls)
    serve = by_kind(m, "serve_coffee")[0]                     # go2 cannot serve: nobody's LLM named a candidate -> stall
    assert serve["status"] == "completed" and m["conflicts"]["stall_fallbacks"] >= 1
    assert m["llm"]["invalid"] >= 1
    bad = ScriptedLLM(lambda p, k, r: {"nonsense": True})
    m2 = E.run_one(E.scenario(0, "F3", "nominal"), "discussion_llm", llm=bad, stall_s=20.0)
    assert m2["conflicts"]["stall_fallbacks"] >= len(m2["tasks"]) - 1 and m2["llm"]["invalid"] > 0
    assert m2["mean_alloc_latency_s"] >= 20.0


def test_negotiation_llm_no_counter_means_proposer_keeps():
    never = ScriptedLLM(lambda p, k, r: {"counter": False, "reason": "scripted"} if k == "negotiation_counter" else {"decision": "keep"})
    m = E.run_one(E.scenario(0, "F4", "nominal"), "negotiation_llm", llm=never)
    assert not any(t["alloc_messages"].get("alloc_counter") for t in m["tasks"])
    assert {c["kind"] for c in never.calls} == {"negotiation_counter"}
    serve = by_kind(m, "serve_coffee")[0]
    assert serve["proposer"] == "g1" and serve["claimers"] == ["g1"]   # kept by the proposer although the xArm was cheaper


def test_runs_are_deterministic():
    a = E.run_one(E.scenario(2, "F4", "burst"), "discussion_det")
    b = E.run_one(E.scenario(2, "F4", "burst"), "discussion_det")
    strip = lambda m: json.dumps({k: v for k, v in m.items() if k not in ("wall_s", "tasks")}, sort_keys=True, default=str)
    assert strip(a) == strip(b)
    ta = [(t["kind"], t["claimers"], t["offered_t"], t["completed_t"]) for t in a["tasks"]]
    assert ta == [(t["kind"], t["claimers"], t["offered_t"], t["completed_t"]) for t in b["tasks"]]


def test_engaged_robot_stays_available_instead_of_duty():
    pack, rts = _runtimes(("go2", "g1"))
    d = A.Discussion(rts["go2"], variant="det", stall_s=45.0)
    assert not d.engaged(100.0)
    d.open["t:v0"] = 90.0
    assert d.engaged(100.0) and not d.engaged(200.0)


def test_virtual_scheduler_runs_one_participant_in_wake_order():
    s, order = E.VirtualScheduler(t0=0.0), []
    for n in ("a", "b"):
        s.add(n)

    def p(name, naps):
        s.enter(name)
        for z in naps:
            s.sleep(z); order.append((name, s.now))
        s.leave()
    th = [threading.Thread(target=p, args=("a", [5, 5])), threading.Thread(target=p, args=("b", [3, 3, 3]))]
    for x in th:
        x.start()
    for x in th:
        x.join(5)
    assert order == [("b", 3.0), ("a", 5.0), ("b", 6.0), ("b", 9.0), ("a", 10.0)]


def test_allocation_source_uses_no_simulator_oracle_or_central_allocator():
    src = inspect.getsource(A)
    for forbidden in ("SymbolicWorld", "load_priors", "known_ids(", ".truth(", "set_fact", "layout.yaml", "Allocator(", "TaskRunner"):
        assert forbidden not in src
