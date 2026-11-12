"""Consumer integration of the deployment memory filter (issue #11 x #58 x #53), LOCAL integration branch.

Deployment-mode decisions that ALLOW actuation read only measured evidence (MemoryFilter.deployment via
crossbot.memory.view.filtered_view); evidence that BLOCKS still counts whatever its provenance. Every negative below
must end with ZERO commands sent to the body. The symbolic world is used only as a protocol fixture: the deployment
runtime here drives a NON-privileged copy of the symbolic Body (labelled fixture), so nothing here is physics."""
import time
import uuid
import pytest

from crossbot.core.envpack import load_envpack
from crossbot.core.resume import load_resumes
from crossbot.core.world import SymbolicWorld
from crossbot.memory.canvas import SharedCanvas
from crossbot.memory.events import EventLog
from crossbot.memory.filters import MemoryFilter, region_members_py
from crossbot.memory.graph import MemoryGraph
from crossbot.memory.view import filtered_view
from crossbot.runtime.logclient import HandoverLog
from crossbot.runtime.retrieval import RecentRetriever
from crossbot.runtime.robot import RobotRuntime
from crossbot.skills.catalog import load_catalog
from crossbot.skills.registry import load_registry
from crossbot.tasks import handover as H

from test_decentralized_runtime import Body, Clock, contract_report, events     # noqa: E402  (tests/ on sys.path)


class DeployBody(Body):
    """NON-privileged protocol fixture: the symbolic Body with a deployment-style contract (no ground-truth label).
    Its observations carry no source (unknown provenance), exactly the case that must never become perception."""
    def __init__(self, w, r):
        super().__init__(w, r)
        self.contract = {"backend": "deploy_protocol_fixture", "backend_kind": "symbolic", "privileged": False,
                         "purpose": "deployment-mode memory gating test; not physics"}


def _fleet(tmp_path, robots=("g1",), mode="deployment"):
    pack = load_envpack("coffee_lab").model_copy(deep=True)
    cat, res = load_catalog(), load_resumes()
    reg = load_registry(pack.registry)
    w = SymbolicWorld(pack, res, cat, reg)
    clock = Clock()
    ev = EventLog(None, "t", clock=clock,
                  validator=lambda kind, p, refs: ("; ".join(H.validate_payload(pack, p, known=refs)) or None) if p.get("schema") else None)
    log, canvas = HandoverLog(ev), SharedCanvas()
    if mode == "deployment":
        bodies = {r: DeployBody(w, r) for r in robots}
    else:
        bodies = {r: Body(w, r) for r in robots}
        for r, b in bodies.items():
            b.contract = {**Body.contract, "body_contract": contract_report(r)}
    rts = {r: RobotRuntime(r, pack, log, canvas, bodies[r], state_dir=tmp_path / mode, retriever_factory=RecentRetriever, claim_jitter_s=0,
                           execution_mode=mode) for r in robots}
    for rt in rts.values():
        rt.start()
    return type("F", (), dict(pack=pack, w=w, log=log, canvas=canvas, rts=rts, bodies=bodies, clock=clock))


DELIVER = {"cup": "mug_1", "person": "guest_1"}


def _seed(c, src=None, override=None, t=None):
    """deliver_tray preconditions (as in test_stale_customer_location_asks_for_fresh_evidence), all fresh; `override`
    = (predicate, source, t) replaces one fact's provenance / time."""
    for eid, typ in (("mug_1", "object"), ("tray", "object"), ("guest_1", "person"), ("table_b", "table")):
        c.add_entity(eid, typ, eid)
    now = time.time() if t is None else t
    rows = [("mug_1", "on", "tray", "xarm7_bimanual"), ("mug_1", "contents", "coffee", "xarm7_bimanual"), ("guest_1", "sitting_at", "table_b", "go2")]
    for s, p, o, obs in rows:
        source, tt = src or "perception", now
        if override and override[0] == p:
            source, tt = override[1], override[2] if override[2] is not None else now
        c.assert_fact(s, p, o, tt, observer=obs, source=source)


def _offer(f):
    pl = H.make_payload(f.pack, "deliver_tray", DELIVER)
    tid = H.task_id_for("xarm7_bimanual", "deliver_tray", pl["params"], "t" + uuid.uuid4().hex[:6])
    f.log.offer(tid, "deliver_tray", "xarm7_bimanual", payload=pl, required_capabilities=pl["required_skills"], refs=pl["refs"], event_id=f"{tid}:offer")
    return tid


def _drive(f, n=3):
    for _ in range(n):
        f.rts["g1"].tick()


def test_positive_control_measured_evidence_is_accepted(tmp_path):
    """Same task, all preconditions perceived: the deployment runtime accepts it (so the negatives below fail for
    provenance, not because the fixture cannot work)."""
    f = _fleet(tmp_path)
    _seed(f.canvas.g)
    tid = _offer(f); _drive(f)
    hist = [e["kind"] for e in f.log.history(tid)]
    assert "accept" in hist, hist
    assert f.bodies["g1"].calls, "positive control must actually command the body"


@pytest.mark.parametrize("override", [("sitting_at", "layout", None), ("sitting_at", None, None), ("sitting_at", "privileged_sim", None),
                                      ("sitting_at", "promotion", None), ("mug_1_on", "unknown", None),
                                      ("sitting_at", "perception", "future")],
                         ids=["layout", "missing_source", "privileged_sim", "promotion", "unknown_on", "future_stamp"])
def test_deployment_untrusted_precondition_sends_zero_commands(tmp_path, override):
    f = _fleet(tmp_path)
    pred = "on" if override[0] == "mug_1_on" else override[0]
    t = time.time() + 3600 if override[2] == "future" else None
    _seed(f.canvas.g, override=(pred, override[1], t))
    tid = _offer(f); _drive(f)
    hist = [e["kind"] for e in f.log.history(tid)]
    assert "claim" in hist and "accept" not in hist and "complete" not in hist, hist
    assert f.bodies["g1"].calls == []                                    # zero commands
    rel = [e for e in f.log.history(tid) if e["kind"] in ("release", "reject")]
    assert rel and "memory has no" in rel[0]["reason"], rel


def test_privileged_evaluation_mode_still_reads_privileged_facts(tmp_path):
    """The labelled protocol-test mode is preserved: its world facts are privileged_sim and they are admitted."""
    f = _fleet(tmp_path, mode="privileged_evaluation")
    _seed(f.canvas.g, src="privileged_sim")
    tid = _offer(f); _drive(f)
    assert "accept" in [e["kind"] for e in f.log.history(tid)] and f.bodies["g1"].calls


@pytest.mark.parametrize("src", ["layout", None, "privileged_sim"])
def test_untrusted_blocking_evidence_still_blocks(tmp_path, src):
    """not held_by(tray, *) is a negated precondition: an untrusted 'tray held_by go2' still makes it unsafe."""
    f = _fleet(tmp_path)
    _seed(f.canvas.g)
    f.canvas.g.add_entity("go2", "robot", "go2")
    f.canvas.g.assert_fact("tray", "held_by", "go2", time.time(), observer="go2", source=src)
    tid = _offer(f); _drive(f, 1)
    rej = [e for e in f.log.history(tid) if e["kind"] == "reject"]
    assert rej and "unsafe" in rej[0]["reason"], [e["kind"] for e in f.log.history(tid)]
    assert f.bodies["g1"].calls == []


def test_agent_observe_never_relabels_to_perception(tmp_path):
    """RobotAgent.observe used to default body facts to source 'perception' (Fact default) and push them to the canvas.
    Now: non-privileged adapter without a source -> 'unknown'; privileged adapter -> 'privileged_sim'."""
    f = _fleet(tmp_path)                                    # started: agent.observe({}) already pushed world facts
    srcs = {x.source for x in f.canvas.g.facts.values()}
    assert "perception" not in srcs and srcs <= {"unknown"}, srcs
    g = _fleet(tmp_path / "pe", mode="privileged_evaluation")
    srcs = {x.source for x in g.canvas.g.facts.values()}
    assert srcs and srcs <= {"privileged_sim"}, srcs


def test_deployment_planning_retrieval_sees_only_measured_facts(tmp_path):
    f = _fleet(tmp_path)
    c = f.canvas.g
    _seed(c)
    c.assert_fact("guest_1", "located_in", "table_b", time.time() + 0.5, observer="go2", source="layout")
    c.assert_fact("mug_1", "color", "white", time.time() + 0.5, observer="isaac", source="privileged_sim")
    agent = f.rts["g1"].agent
    agent.k = 50
    out = agent.retrieve({"goal": "deliver the coffee", "history": []})
    ids = [x["fact"] for x in out["facts"]]
    assert ids and all(c.facts[i].source in ("perception", "interaction", "affordance") for i in ids), [(i, c.facts[i].source) for i in ids]


def test_deployment_graphrag_walk_uses_only_the_view(tmp_path):
    """In-process GraphRAG (RobotAgent default) walks the filtered view: layout containment never reaches the plan."""
    from crossbot.retrieval.graphrag import GraphRAGRetriever
    g = MemoryGraph()
    for e, t in (("kitchen", "place"), ("counter", "fixture"), ("mug_1", "object")):
        g.add_entity(e, t, e.replace("_", " "))
    g.assert_fact("counter", "located_in", "kitchen", 1.0e9, observer="layout", source="layout")
    g.assert_fact("mug_1", "on", "counter", 1.0e9 + 1, observer="go2", source="perception")
    g.assert_fact("mug_1", "color", "white", 1.0e9 + 2, observer="go2", source=None)
    r = GraphRAGRetriever(); r.index(filtered_view(g, MemoryFilter.deployment()))
    hits = r.search("which room is the mug in", 1.0e9 + 10, 10)
    assert hits and {g.facts[h.fact_id].source for h in hits} == {"perception"}


def test_fresh_effects_ignore_untrusted_observed_facts(tmp_path):
    """Effect verification after a fallback reads ONLY the new observation; untrusted facts in it verify nothing."""
    f = _fleet(tmp_path, robots=("go2",))
    rt = f.rts["go2"]
    for src, ok in (("layout", False), (None, False), ("perception", True)):
        rt.body.b.observe_full = lambda src=src: {"stamp": 2.0e9, "provenance": "fixture", "entities": [],
                                                   "facts": [{"subject": "go2", "predicate": "near", "obj": "table_a", "source": src, "stamp": 2.0e9}]}
        got, ev, missing = rt.fresh_effects("navigate_to", {"target": "table_a"}, measured_after=1.9e9)
        assert got is ok, (src, missing)
        if not ok:
            assert any("provenance" in m for m in missing) or any("no positive evidence" in m for m in missing)


# ---------------- observation selection (footprints) when the newest view is excluded ----------------
from crossbot.memory.testdb import store_or_skip   # noqa: E402

T1 = 1.79e9


@pytest.fixture(scope="module")
def store():
    s = store_or_skip(); yield s; s.close()


def _obs(store, ns, rows):
    store.run("UNWIND $rows AS r MATCH (e:Entity {ns:$ns, id:r.entity}) CREATE (o:Observation {ns:$ns, id:r.id, robot:r.robot, "
              "sensor:'cam', stamp:r.stamp, frame_id:'map'}) SET o.source = r.source, "
              "o.position = point({x:r.p[0], y:r.p[1], z:r.p[2], crs:'cartesian-3d'}) CREATE (o)-[:OF]->(e)", rows=rows, ns=ns)


def test_newest_observation_excluded_falls_back_to_latest_admitted(store):
    ns = f"test:int_obs_{uuid.uuid4().hex[:8]}"
    try:
        g = MemoryGraph(store, ns)
        g.add_place("room", "room", [[0, 0], [4, 0], [4, 4], [0, 4]], t=T1)
        for e in ("cup_a", "cup_b", "cup_c"):
            g.add_entity(e, "object", e, created_t=T1)
        rows = [
            # cup_a: perceived OUTSIDE at T1+10, then privileged truth INSIDE at T1+20 (newest, excluded in deployment)
            {"id": "a1", "entity": "cup_a", "robot": "go2", "source": "perception", "stamp": T1 + 10, "p": [9, 9, 0.8]},
            {"id": "a2", "entity": "cup_a", "robot": "isaac", "source": "privileged_sim", "stamp": T1 + 20, "p": [1, 1, 0.8]},
            # cup_b: perceived INSIDE at T1+10, then an unknown-source view OUTSIDE at T1+20 (newest, excluded)
            {"id": "b1", "entity": "cup_b", "robot": "go2", "source": "perception", "stamp": T1 + 10, "p": [1, 2, 0.8]},
            {"id": "b2", "entity": "cup_b", "robot": "go2", "source": None, "stamp": T1 + 20, "p": [9, 9, 0.8]},
            # cup_c: go2 INSIDE at T1+10, g1 OUTSIDE at T1+20 (newest, other robot), go2 later INSIDE at T1+100 (after t)
            {"id": "c1", "entity": "cup_c", "robot": "go2", "source": "perception", "stamp": T1 + 10, "p": [2, 2, 0.8]},
            {"id": "c2", "entity": "cup_c", "robot": "g1", "source": "perception", "stamp": T1 + 20, "p": [9, 9, 0.8]},
            {"id": "c3", "entity": "cup_c", "robot": "go2", "source": "perception", "stamp": T1 + 100, "p": [2, 3, 0.8]},
        ]
        _obs(store, ns, rows)
        recs = [{**r, "position": r["p"]} for r in rows]
        g = MemoryGraph(store, ns)

        def members(flt, t):
            m = set(store.region_members(ns, ["room"], t, flt))
            assert m == region_members_py(g, flt, t, recs), (flt, t)
            return m
        dep = MemoryFilter.deployment(regions=["room"])
        assert "cup_a" not in members(dep, T1 + 50)                                   # newest excluded -> earlier outside
        assert "cup_a" in members(MemoryFilter.including_privileged(regions=["room"]), T1 + 50)
        assert "cup_b" in members(dep, T1 + 50)                                       # unknown newest ignored
        assert "cup_b" not in members(MemoryFilter(regions=["room"]), T1 + 50)        # default admits unknown -> outside
        assert "cup_c" in members(dep.with_(robots=("go2",)), T1 + 50)                # g1's newer view excluded by robot
        assert "cup_c" not in members(dep, T1 + 50)                                   # any robot: g1 newest, outside
        assert "cup_c" in members(dep, T1 + 200)                                      # go2 later view counts after it happens
        assert not {"cup_a", "cup_b", "cup_c"} & members(dep, T1 + 5)                 # before any admitted view
    finally:
        store.wipe_namespace(ns)



def test_perception_bridge_refuses_privileged_records_instead_of_relabelling():
    """memory_bridge writes source 'perception'; a record whose provenance says simulator truth / layout is refused."""
    from dataclasses import replace
    from crossbot.perception import memory_bridge as MB
    from crossbot.perception.types import ObjectObservation as PObs
    import inspect
    fields = {p for p in inspect.signature(PObs).parameters}
    base = dict(obs_id="o1", robot_id="go2", sensor_id="head_d435i", stamp_s=1.0e9, clock="ros", map_frame="map", concept="cup",
                score=0.9, centroid_m=(1.0, 2.0, 0.8), covariance_m2=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)), measured=True,
                provenance=(("segmenter", "sam3"),), optical_frame="head_d435i_optical", box_xyxy=(0, 0, 10, 10), track_namespace=None,
                local_track_id=None, extent_m=(0.08, 0.08, 0.1), extent_lower_bound=False, n_mask_px=100, n_depth_points=90, n_inliers=80,
                valid_depth_fraction=0.9, depth_median_m=1.0, quality="ok")
    o = PObs(**{k: v for k, v in base.items() if k in fields})
    assert MB.to_spatial(o, "new", "cup_1", 0.9) is not None
    for prov in ((("source", "usd_prim_pose"),), (("frame_source", "privileged_sim"),), (("source", "layout"),), (("privileged", True),)):
        assert MB.to_spatial(replace(o, provenance=prov), "new", "cup_1", 0.9) is None, prov



# ---------------- write side: no provenance by omission (reviewer probe E) ----------------
def _seed_omitted(c, omit_pred="sitting_at"):
    """deliver_tray preconditions where ONE fact is written by a producer that does not state its source."""
    for eid, typ in (("mug_1", "object"), ("tray", "object"), ("guest_1", "person"), ("table_b", "table")):
        c.add_entity(eid, typ, eid)
    now = time.time()
    for s, p, o, obs in (("mug_1", "on", "tray", "xarm7_bimanual"), ("mug_1", "contents", "coffee", "xarm7_bimanual"),
                         ("guest_1", "sitting_at", "table_b", "go2")):
        if p == omit_pred:
            c.assert_fact(s, p, o, now, observer=obs)                          # no source keyword at all
        else:
            c.assert_fact(s, p, o, now, observer=obs, source="perception")


def test_omitted_source_is_unknown_not_perception():
    g = MemoryGraph()
    f = g.assert_fact("cup", "on", "table", 1.0e9, observer="go2")
    assert f.source == "unknown"
    assert g.assert_fact("cup", "color", "white", 1.0e9, observer="go2", source="").source == "unknown"
    assert g.assert_fact("cup", "size", "small", 1.0e9, observer="go2", source=None).source == "unknown"
    assert not MemoryFilter.deployment().accepts_evidence(f)


def test_direct_omitted_source_write_sends_zero_commands(tmp_path):
    f = _fleet(tmp_path)
    _seed_omitted(f.canvas.g)
    tid = _offer(f); _drive(f)
    hist = [e["kind"] for e in f.log.history(tid)]
    assert "claim" in hist and "accept" not in hist, hist
    assert f.bodies["g1"].calls == []


def test_unknown_negated_blocker_stays_conservative(tmp_path):
    """'tray held_by go2' written WITHOUT a source still blocks not held_by(tray, *): reject, zero commands."""
    f = _fleet(tmp_path)
    _seed(f.canvas.g)
    f.canvas.g.add_entity("go2", "robot", "go2")
    f.canvas.g.assert_fact("tray", "held_by", "go2", time.time(), observer="go2")          # omitted source
    tid = _offer(f); _drive(f, 1)
    rej = [e for e in f.log.history(tid) if e["kind"] == "reject"]
    assert rej and "unsafe" in rej[0]["reason"] and f.bodies["g1"].calls == []


def test_local_to_canvas_sync_does_not_launder():
    """A robot's local fact without a source stays unknown when pushed to the shared canvas."""
    local, canvas = MemoryGraph(), SharedCanvas()
    local.add_entity("cup", "object", "cup")
    local.assert_fact("cup", "on", "table", 1.0e9, observer="go2")
    canvas.push("go2", local)
    srcs = {f.source for f in canvas.g.facts.values()}
    assert srcs == {"unknown"}
    assert filtered_view(canvas.g, MemoryFilter.deployment()).facts == {}


def test_canvas_sync_through_neo4j_does_not_launder(store):
    """Same through Neo4j: push, reload, and a raw node without a source property all come back 'unknown'."""
    ns = f"test:int_sync_{uuid.uuid4().hex[:8]}"
    try:
        local = MemoryGraph()
        local.add_entity("cup", "object", "coffee cup")
        local.assert_fact("cup", "on", "table", 1.0e9, observer="go2")
        canvas = SharedCanvas(store, ns)
        canvas.push("go2", local)
        store.run("MATCH (e:Entity {ns:$ns, id:'cup'}) CREATE (x:Fact {ns:$ns, id:'raw', subject:'cup', predicate:'note', obj_json:'\"x\"', "
                  "valid_from:1.0e9, observer:'go2', scope:'world', text:'coffee cup note', seq:9})-[:SUBJECT]->(e)", ns=ns)
        stored = {r["s"] for r in store.run("MATCH (x:Fact {ns:$ns}) RETURN coalesce(x.source, 'MISSING') AS s", ns=ns)}
        assert "perception" not in stored
        g = MemoryGraph(store, ns)
        assert {f.source for f in g.facts.values()} == {"unknown"}
        from crossbot.retrieval import REGISTRY
        r = REGISTRY["n4j_dense"](); r.index(g)
        assert r.search("where is the coffee cup", 2.0e9, 10, filters=MemoryFilter.deployment()) == []
        assert r.search("where is the coffee cup", 2.0e9, 10)                       # default (research) still sees them
    finally:
        store.wipe_namespace(ns)


class _PrivBody:
    contract = {"privileged": True, "backend": "sim"}

    def execute(self, step):
        return {"success": True, "facts": [{"subject": "mug_1", "predicate": "on", "obj": "tray", "source": "perception"}], "entities": []}


def test_interaction_outcomes_from_privileged_backend_are_privileged(tmp_path):
    """Simulator outcomes of an action are privileged_sim (not 'interaction', not the body's own label)."""
    f = _fleet(tmp_path, robots=("g1",))
    agent = f.rts["g1"].agent
    for body, want in ((_PrivBody(), "privileged_sim"), (type("B", (), {"contract": {"privileged": False}})(), "interaction")):
        agent.body = body
        agent.local = MemoryGraph()
        for e in ("mug_1", "tray"):
            agent.local.add_entity(e, "object", e)
        agent.analyze({"action": {"action": "place", "target": "tray"}, "result": {"success": True, "facts": [
            {"subject": "mug_1", "predicate": "on", "obj": "tray", **({"source": "perception"} if want == "privileged_sim" else {})}]}, "step": 1})
        srcs = {x.source for x in agent.local.facts.values()}
        assert srcs == {want}, (want, srcs)


# ---------------- stale coordinate-derived located_in ----------------
def _ingest(g, x, stamp, std=0.05):
    from crossbot.memory import spatial as S
    return g.ingest_observation(S.ObjectObservation(robot="go2", sensor="cam", stamp=stamp, frame_id="map", position=[x, 0.5, 0.8],
                                                    label="cup", position_std=std, entity_id="cup",
                                                    identity_confidence=0.95))


@pytest.mark.parametrize("backed", [False, True])
def test_coordinate_located_in_closed_when_admitted_view_leaves_every_region(store, backed):
    ns = f"test:int_loc_{uuid.uuid4().hex[:8]}"
    try:
        g = MemoryGraph(store, ns) if backed else MemoryGraph()
        g.add_place("room_a", "room a", [[0, 0], [1, 0], [1, 1], [0, 1]], t=T1)
        g.add_entity("table", "fixture", "table", created_t=T1)
        g.add_entity("cup", "object", "cup", created_t=T1)
        g.assert_fact("table", "located_in", "room_a", T1, observer="layout", source="layout")            # authored, must stay
        out = _ingest(g, 0.95, T1 + 1)
        loc = g.current("cup", "located_in")
        assert loc is not None and loc.obj == "room_a" and loc.capability_context.get("from_coordinates")
        g.assert_fact("cup", "near", "table", T1 + 1, observer="go2", source="perception")                # non-location, untouched
        outs = [_ingest(g, 1.12, T1 + 2 + i) for i in range(4)]                                          # drifts out, no move
        assert not any(o.get("relocated") for o in outs if isinstance(o, dict)), outs
        assert g.poses["cup"].position[0] > 1.0                                                           # fused point is outside
        assert g.current("cup", "located_in") is None                                                     # closed, not left stale
        assert g.current("table", "located_in") is not None and g.current("cup", "near") is not None
        assert "cup" not in region_members_py(g, MemoryFilter(regions=["room_a"]), T1 + 100)
        if backed:
            assert MemoryGraph(store, ns).current("cup", "located_in") is None                           # persisted
    finally:
        if backed:
            store.wipe_namespace(ns)
