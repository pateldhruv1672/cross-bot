"""Neo4j integration tests. Run against the DISPOSABLE test container only (tools/memory/neo4j_service.sh test-start,
bolt 127.0.0.1:7688, tmpfs data); every test uses its own test:* namespace and wipes it. Skipped if no test server."""
import os, sys, threading, time, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest
from crossbot.memory.graph import MemoryGraph
from crossbot.memory.canvas import SharedCanvas
from crossbot.memory import spatial as S

T0 = 1_794_460_000.0
ENV = os.path.expanduser(os.environ.get("CROSSBOT_NEO4J_TEST_ENV", "~/.config/crossbot/neo4j-test.env"))


@pytest.fixture(scope="module")
def store():
    if not os.path.exists(ENV):
        pytest.skip("no Neo4j test credentials (tools/memory/neo4j_service.sh test-start)")
    from crossbot.memory.store_neo4j import Neo4jStore
    s = Neo4jStore.from_env(ENV)
    if ":7688" not in s.uri and not os.environ.get("CROSSBOT_NEO4J_TEST_ALLOW_ANY"):
        pytest.skip("test store must be the disposable :7688 container")
    try:
        s.run("RETURN 1")
    except Exception as e:
        pytest.skip(f"Neo4j test server unreachable: {e}")
    s.ensure_schema()
    yield s
    s.close()


@pytest.fixture
def ns(store):
    n = f"test:{uuid.uuid4().hex[:8]}"
    yield n
    store.wipe_namespace(n)


def sig(g):
    return sorted((f.subject, f.predicate, str(f.obj), f.valid_from, f.valid_to, f.scope, f.body or "") for f in g.facts.values())


def test_wipe_guard(store):
    with pytest.raises(PermissionError):
        store.wipe_namespace("shared")


def test_functional_semantics_in_neo4j_and_reload(store, ns):
    g = MemoryGraph(store, ns)
    for e in [("mug", "object", "red mug"), ("counter", "fixture", "counter"), ("cab", "fixture", "cabinet")]:
        g.add_entity(*e)
    a = g.assert_fact("mug", "on", "counter", T0, observer="xarm7_bimanual")
    b = g.assert_fact("mug", "inside", "cab", T0 + 60, observer="g1")
    c = g.assert_fact("mug", "inside", "cab", T0 + 120, observer="go2")
    assert a.valid_to == T0 + 60 and a.superseded_by == b.id and c.id == b.id
    rels = store.run("MATCH (:Entity {ns:$ns, id:'mug'})-[r]->(o:Entity) RETURN type(r) AS t, o.id AS o, r.fact_id AS f", ns=ns)
    assert rels == [{"t": "INSIDE", "o": "cab", "f": b.id}]                       # convenience edge follows the current fact only
    g2 = MemoryGraph(store, ns)                                                   # reload: Neo4j is the source of truth
    assert sig(g2) == sig(g) and g2.facts[a.id].valid_to == T0 + 60
    assert g2.facts[b.id].capability_context["also_observed_by"] == ["go2"]
    assert g2.current("mug", "on", t=T0 + 30).id == a.id
    assert store.run("MATCH (e:Entity:Object {ns:$ns, id:'mug'}) RETURN count(e) AS n", ns=ns)[0]["n"] == 1


def test_live_path_equals_in_memory_semantics(store, ns):
    from crossbot.bench.labworld import LabWorld
    ref = LabWorld(seed=5, minutes=60, distractors=6).run()
    live = MemoryGraph(store, ns)
    for e in ref.entities.values():
        live.add_entity(e.id, e.type, e.label, e.aliases, e.attrs, e.created_t)
    mem = MemoryGraph()
    for e in ref.entities.values():
        mem.add_entity(e.id, e.type, e.label, e.aliases, e.attrs, e.created_t)
    for f in sorted(ref.facts.values(), key=lambda f: f.valid_from)[:400]:        # replay the same assertions through both paths
        kw = dict(observer=f.observer, confidence=f.confidence, source=f.source, scope=f.scope, body=f.body,
                  capability_context=f.capability_context, evidence=f.evidence)
        live.assert_fact(f.subject, f.predicate, f.obj, f.valid_from, **kw); mem.assert_fact(f.subject, f.predicate, f.obj, f.valid_from, **kw)
    assert sig(live) == sig(mem) and sig(MemoryGraph(store, ns)) == sig(mem)


def test_bulk_import_roundtrip(store, ns):
    from crossbot.bench.labworld import LabWorld
    ref = LabWorld(seed=6, minutes=60, distractors=6).run()
    store.import_graph(ref, ns)
    g = MemoryGraph(store, ns)
    assert set(g.facts) == set(ref.facts) and set(g.entities) == set(ref.entities)
    for fid, f in ref.facts.items():
        h = g.facts[fid]
        assert (h.subject, h.predicate, h.obj, h.valid_from, h.valid_to, h.observer, h.scope, h.body, h.evidence, h.superseded_by) == \
               (f.subject, f.predicate, f.obj, f.valid_from, f.valid_to, f.observer, f.scope, f.body, f.evidence, f.superseded_by)
    assert {k: sorted(v) for k, v in g.by_object.items()} == {k: sorted(v) for k, v in ref.by_object.items()}


def test_concurrent_writers_keep_one_current_location(store, ns):
    g0 = MemoryGraph(store, ns)
    for e in [("tray", "object", "tray")] + [(f"t{i}", "fixture", f"table {i}") for i in range(8)]:
        g0.add_entity(*e)
    gs = [MemoryGraph(store, ns) for _ in range(8)]
    th = [threading.Thread(target=lambda i=i: gs[i].assert_fact("tray", "on", f"t{i}", T0 + i, observer=f"r{i}")) for i in range(8)]
    [t.start() for t in th]; [t.join() for t in th]
    n_open = store.run("MATCH (:Entity {ns:$ns, id:'tray'})<-[:SUBJECT]-(f:Fact) WHERE f.valid_to IS NULL RETURN count(f) AS n", ns=ns)[0]["n"]
    n_rel = store.run("MATCH (:Entity {ns:$ns, id:'tray'})-[r:ON]->() RETURN count(r) AS n", ns=ns)[0]["n"]
    assert n_open == 1 and n_rel == 1


def test_spatial_in_neo4j(store, ns):
    g = MemoryGraph(store, ns)
    g.add_place("coffee_station", "coffee station", S.bbox_polygon(4.3, 10.3, 6.706, 12.802))
    g.add_place("kitchenette", "kitchenette", S.bbox_polygon(0.0, 10.4, 4.3, 12.802))
    mk = lambda p, t, eid, r="go2": S.ObjectObservation(r, "front_d435i", t, "map", p, "mug", 0.9, position_std=0.03, entity_id=eid, identity_confidence=0.9, evidence=["kf1"])
    g.ingest_observation(mk([5.75, 11.15, 0.92], T0, "mug_1"))
    g.ingest_observation(mk([5.77, 11.13, 0.91], T0 + 1, "mug_1", "g1"))
    g.ingest_observation(mk([5.87, 11.0, 0.92], T0, "mug_2"))
    est = store.pose(ns, "mug_1")
    assert est.n_obs == 2 and abs(est.position[0] - 5.76) < 1e-9 and est.std <= 0.03 + 1e-9
    assert store.run("MATCH (o:Observation {ns:$ns})-[:OF]->(:Entity {id:'mug_1'}) RETURN count(o) AS n", ns=ns)[0]["n"] == 2
    assert [e for e, _ in g.nearest([5.8, 11.1, 0.9], k=2)] == ["mug_1", "mug_2"]
    mem = MemoryGraph(); mem.poses = g.poses
    assert [e for e, _ in mem.nearest([5.8, 11.1, 0.9], k=2)] == [e for e, _ in g.nearest([5.8, 11.1, 0.9], k=2)]
    assert g.entities_in("coffee_station") == ["mug_1", "mug_2"]
    f_old = g.current("mug_1", "located_in")
    assert g.ingest_observation(mk([1.5, 12.2, 0.92], T0 + 600, "mug_1", "g1"))["held"]
    g1 = MemoryGraph(store, ns)                                                   # candidate persisted for another process
    assert g1.poses["mug_1"].pending["n"] == 1 and g1.current("mug_1", "located_in").obj == "coffee_station"
    r = g1.ingest_observation(mk([1.51, 12.2, 0.92], T0 + 601, "mug_1", "g1"))
    assert r["relocated"] and r["located_in"] == "kitchenette"
    g2 = MemoryGraph(store, ns)
    assert g2.facts[f_old.id].valid_to == T0 + 600 and g2.current("mug_1", "located_in").obj == "kitchenette"
    assert store.run("MATCH (s:PoseSegment {ns:$ns})-[:OF]->(:Entity {id:'mug_1'}) RETURN s.valid_to AS b", ns=ns) == [{"b": T0 + 600}]
    assert g2.poses["mug_1"].n_obs == 2 and g2.poses["mug_1"].pending is None and g2.regions["kitchenette"].contains([1.5, 12.2, 0.9])
    with pytest.raises(S.FrameError):
        g.ingest_observation(S.ObjectObservation("go2", "cam", T0, "go2/base", [1, 0, 0], "mug", 0.9, position_std=0.03, entity_id="mug_1", identity_confidence=0.9))


def test_vector_and_fulltext_indexes(store, ns):
    from crossbot.retrieval.retrievers import get_embedder
    g = MemoryGraph(store, ns)
    for e in [("alice", "person", "Alice"), ("seat_3", "fixture", "seat 3"), ("tray", "object", "serving tray"), ("counter", "fixture", "counter")]:
        g.add_entity(*e)
    g.assert_fact("alice", "sitting_at", "seat_3", T0, observer="go2")
    g.assert_fact("tray", "on", "counter", T0, observer="xarm7_bimanual")
    emb = get_embedder()
    assert store.ensure_embeddings(ns, emb, emb.model_name, "Fact") == 2 and store.ensure_embeddings(ns, emb, emb.model_name, "Fact") == 0
    qv = [float(x) for x in emb(["where is Alice sitting"])[0]]
    top = store.run("CALL db.index.vector.queryNodes('crossbot_fact_vec', 10, $v) YIELD node, score WHERE node.ns = $ns RETURN node.subject AS s ORDER BY score DESC LIMIT 1", v=qv, ns=ns)
    assert top == [{"s": "alice"}]
    ft = store.run("CALL db.index.fulltext.queryNodes('crossbot_fact_text', 'tray') YIELD node WHERE node.ns = $ns RETURN node.subject AS s", ns=ns)
    assert ft == [{"s": "tray"}]


def test_three_robot_coffee_service_on_neo4j(store, ns):
    """The LangGraph three-robot scenario with every memory (3 local + shared canvas + ledger) in Neo4j."""
    pytest.importorskip("langgraph")
    from crossbot.agent.graph import RobotAgent
    from crossbot.bodies.symbolic import SymbolicLab
    from crossbot.robots.manifests import MANIFESTS
    from crossbot.vlm import ScriptedVLM
    lab = SymbolicLab()

    class B:
        def __init__(s, r): s.r = r
        def observe(s): return lab.observe(s.r)
        def execute(s, st): return lab.execute(s.r, st)
    canvas = SharedCanvas(store, ns + ":shared")
    canvas.ledger_open("coffee", "serve coffee to Alice", ["map_people", "brew", "cup_on_tray", "deliver"], by="user")
    scripts = {"go2": [[{"action": "explore_frontier", "target": None}], []],
               "xarm7_bimanual": [[{"action": "press", "target": "coffee_machine"}], [{"action": "place", "target": "serving_tray"}], []],
               "g1": [[{"action": "move_to", "target": "counter"}], [{"action": "carry_tray", "target": "serving_tray"}],
                      [{"action": "move_to", "target": "alice"}], [{"action": "place", "target": "table_3"}], []]}
    seen = {}

    def planner(prompt, images):
        robot = prompt.split('robot "')[1].split('"')[0]
        seen.setdefault(robot, []).append(prompt)
        plan = scripts[robot].pop(0)
        upd = {"go2": [("map_people", "done_verified")], "xarm7_bimanual": [("brew", "done_verified")] if plan and plan[0]["action"] == "place" else []}.get(robot, [])
        return {"plan": plan, "ledger_updates": [{"task": "coffee", "step": s, "status": st, "evidence": ["obs"]} for s, st in upd]}

    llm = ScriptedVLM({"plan": planner})
    clock = iter(T0 + 60 * i for i in range(1000)).__next__
    agents = {r: RobotAgent(MANIFESTS[r], B(r), canvas, llm, analyze_with_vlm=False, clock=clock, local=MemoryGraph(store, f"{ns}:robot:{r}"))
              for r in ("go2", "xarm7_bimanual", "g1")}
    agents["go2"].run("map where people are sitting in the lab", task_id="coffee", max_steps=3)
    agents["xarm7_bimanual"].run("make coffee and put the cup on the serving tray", task_id="coffee", max_steps=4)
    out = agents["g1"].run("the coffee is ready: carry the serving tray with the coffee cup to Alice", task_id="coffee", max_steps=6)
    p = seen["g1"][0]
    assert "Alice [alice] sitting at seat 3 [seat_3]" in p and "white coffee cup [white_coffee_cup] on serving tray [serving_tray]" in p
    assert lab.loc["serving_tray"] == "table_3" and all(h["success"] for h in out["history"])
    again = SharedCanvas(store, ns + ":shared")                                      # another process opening the same canvas
    assert again.g.current("serving_tray", "on").observer == "g1"
    assert again.ledger["coffee"]["steps"]["map_people"]["status"] == "done_verified" and again.ledger["coffee"]["steps"]["brew"]["evidence"] == ["obs"]
    for suf in (":shared", ":robot:go2", ":robot:xarm7_bimanual", ":robot:g1"):
        store.wipe_namespace(ns + suf)



def test_merge_and_negative_evidence_after_reload(store, ns):
    """Perception merge on Neo4j: retired duplicate persisted as merged, SAME_AS edge, excluded from spatial queries and
    from view negative evidence in another process that reloads the namespace."""
    g = MemoryGraph(store, ns)
    g.add_place("coffee_station", "coffee station", S.bbox_polygon(4.3, 10.3, 6.706, 12.802))
    mk = lambda p, t, eid, r: S.ObjectObservation(r, "cam", t, "map", p, "cube", 0.9, position_std=0.02, entity_id=eid, identity_confidence=0.9)
    for i in range(30):                                                          # repeated correlated views of A
        g.ingest_observation(mk([5.765, 11.15, 0.92], T0 + i, "cube_a", "xarm7_bimanual"))
    g.ingest_observation(mk([5.77, 11.16, 0.92], T0 + 40, "cube_b", "g1"))
    assert store.pose(ns, "cube_a").std >= 0.0199                                # not collapsed by 30 views
    g.merge_entities("cube_a", "cube_b", T0 + 50)
    h = MemoryGraph(store, ns)                                                   # another process
    assert h.poses["cube_b"].status == "merged" and h.poses["cube_a"].n_obs == 31 and h.canonical("cube_b") == "cube_a"
    assert store.run("MATCH (:Entity {ns:$ns, id:'cube_b'})-[r:SAME_AS]->(:Entity {id:'cube_a'}) RETURN count(r) AS n", ns=ns)[0]["n"] == 1
    assert [e for e, _ in h.nearest([5.77, 11.15, 0.92], k=5)] == ["cube_a"] and h.entities_in("coffee_station") == ["cube_a"]
    R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    out = h.ingest_view(S.ViewObservation("go2", "front", T0 + 90, "map", [5.75, 9.6, 1.3], S.R_to_quat(R), 87, 58, 4.0))
    assert out["possibly_moved"] == ["cube_a"]                                   # the duplicate is not penalised
    k = MemoryGraph(store, ns)
    assert k.current("cube_a", "presence").obj == "possibly_moved" and k.current("cube_b", "presence") is None
    assert k.poses["cube_a"].status == "possibly_moved" and k.poses["cube_b"].status == "merged"



def test_person_window_and_last_seen_persist(store, ns):
    g = MemoryGraph(store, ns)
    g.add_place("coffee_station", "coffee station", S.bbox_polygon(4.3, 10.3, 6.706, 12.802))
    mk = lambda p, t: S.ObjectObservation("go2", "front_d435i", t, "map", p, "person", 0.8, position_std=0.05, extent=[0.4, 0.3, 1.2],
                                          entity_id="cust_1", identity_confidence=0.9)
    for i in range(10):
        g.ingest_observation(mk([5.75, 11.15, 0.5], T0 + 0.1 * i), entity_type="person")
    h = MemoryGraph(store, ns)                                                     # another process continues the window
    assert h.is_dynamic("cust_1") and len(h.poses["cust_1"].recent) == 10
    h.ingest_observation(mk([5.80, 11.15, 0.5], T0 + 1.0), entity_type="person")
    assert len(MemoryGraph(store, ns).poses["cust_1"].recent) == 11
    assert h.refresh_dynamic(T0 + 20) == ["cust_1"]
    k = MemoryGraph(store, ns)
    assert k.poses["cust_1"].status == "last_seen" and k.current("cust_1", "presence").obj == "last_seen"
    assert k.poses["cust_1"].std == pytest.approx(0.05)
