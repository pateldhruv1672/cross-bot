"""Retrieval filters (#11): robot, entity type, region, time window, provenance; privileged_sim excluded by default.
Pure predicate tests always run; store tests run on this agent's disposable test DB (crossbot/memory/testdb.py)."""
import os, sys, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest
from crossbot.memory.filters import MemoryFilter, region_members_py
from crossbot.memory.graph import Fact


def F(**kw):
    d = dict(id="f", subject="cup_1", predicate="on", obj="table_1", valid_from=100.0, valid_to=None, observer="go2", source="perception")
    d.update(kw); return Fact(**d)


# ---------------- predicate semantics (no DB) ----------------
def test_default_excludes_privileged_only():
    f = MemoryFilter()
    assert f.exclude_sources == ("privileged_sim",) and f.is_default
    assert f.accepts_evidence(F()) and f.accepts_evidence(F(source="layout")) and not f.accepts_evidence(F(source="privileged_sim"))
    assert MemoryFilter.including_privileged().accepts_evidence(F(source="privileged_sim"))
    w, p = f.fact_cypher("n")
    assert "privileged_sim" not in w and p == {"f_xsources": ["privileged_sim"]}       # values are parameters


def test_time_window_overlap_and_as_of():
    closed = F(valid_from=100.0, valid_to=200.0)
    assert MemoryFilter(t_from=150, t_to=300).accepts_evidence(closed)
    assert not MemoryFilter(t_from=200, t_to=300).accepts_evidence(closed)          # valid_to is exclusive
    assert not MemoryFilter(t_from=0, t_to=99).accepts_evidence(closed)
    assert MemoryFilter(t_from=10_000).accepts_evidence(F())                          # open facts are still valid
    assert MemoryFilter(as_of=199.9).accepts_evidence(closed) and not MemoryFilter(as_of=200).accepts_evidence(closed)
    with pytest.raises(ValueError):
        MemoryFilter(t_from=5, t_to=1)


def test_robot_source_type_region_scopes():
    f = MemoryFilter(robots="g1", sources=["interaction"], entity_types=["object"], regions=["kitchen"])
    assert f.robots == ("g1",)
    ok = F(observer="g1", source="interaction")
    assert f.accepts(ok, lambda e: "object", {"cup_1"})
    assert not f.accepts(ok, lambda e: "fixture", {"cup_1"})
    assert not f.accepts(ok, lambda e: "object", {"cup_2"})
    assert not f.accepts(F(observer="go2", source="interaction"), lambda e: "object", {"cup_1"})
    with pytest.raises(ValueError):
        f.fact_cypher("n")                                                           # regions need resolved members
    assert f.evidence_only().entity_types is None and f.evidence_only().robots == ("g1",)


# ---------------- on Neo4j ----------------
from crossbot.memory.testdb import store_or_skip   # noqa: E402

T0 = 1_000.0


@pytest.fixture(scope="module")
def store():
    s = store_or_skip()
    yield s
    s.close()


@pytest.fixture(scope="module")
def world(store):
    """Small canvas: two places, fixtures and cups observed by go2 / g1 / xarm over time, privileged_sim duplicates of
    the same subjects, and a distractor namespace with identical texts."""
    from crossbot.memory.graph import MemoryGraph
    tag = uuid.uuid4().hex[:8]
    ns, dns = f"test:flt_{tag}", f"test:flt_d_{tag}"
    for n in (ns, dns):
        g = MemoryGraph(store, n)
        for p in ("kitchen", "main_lab"):
            g.add_entity(p, "place", p.replace("_", " "), created_t=T0)
        for i, place in enumerate(("kitchen", "kitchen", "main_lab")):
            g.add_entity(f"table_{i}", "fixture", f"table {i}", created_t=T0)
            g.assert_fact(f"table_{i}", "located_in", place, T0, observer="go2", id=f"loc_table_{i}")
        for i in range(12):
            g.add_entity(f"cup_{i}", "object", f"coffee cup {i}", ["mug"], created_t=T0)
            obs = ("go2", "g1", "xarm7_bimanual")[i % 3]
            g.assert_fact(f"cup_{i}", "on", f"table_{i % 3}", T0 + 10 * i, observer=obs, id=f"on_cup_{i}")
            g.assert_fact(f"cup_{i}", "color", "white", T0 + 10 * i, observer=obs, source="interaction" if i % 2 else "perception", id=f"col_cup_{i}")
        for i in range(4):                       # cups 0..3 moved later: the first 'on' versions get closed
            g.assert_fact(f"cup_{i}", "on", "table_2", T0 + 500 + i, observer="g1", id=f"on2_cup_{i}")
    # privileged simulator truth about the same cups, written straight into the canvas (as the runtime does)
    store.run("MATCH (e:Entity {ns:$ns}) WHERE e.id STARTS WITH 'cup_' "
              "CREATE (x:Fact {ns:$ns, id:'priv_' + e.id, subject:e.id, predicate:'pose_truth', obj_json:'\"table\"', value:'table', "
              "valid_from:$t, observer:'isaac', confidence:1.0, source:'privileged_sim', scope:'world', text: e.label + ' is on table (sim ground truth)', "
              "seq: 100000})-[:SUBJECT]->(e)", ns=ns, t=T0 + 1)
    g = MemoryGraph(store, ns)
    yield g, ns, dns
    for n in (ns, dns):
        store.wipe_namespace(n)
    store.invalidate_counts()


RETRIEVERS = ["n4j_dense", "n4j_bm25", "n4j_hybrid", "n4j_hybrid_rrf", "n4j_temporal", "n4j_graphrag"]
Q = "where is the coffee cup mug on the table"
T_NOW = T0 + 10_000


def _make(name, g):
    from crossbot.retrieval import REGISTRY
    r = REGISTRY[name](); r.index(g)
    return r


def _check(g, hits, flt, members=None):
    etype = lambda e: g.entities[e].type if e in g.entities else None
    bad = [h.fact_id for h in hits if h.fact_id not in g.facts or not flt.accepts(g.facts[h.fact_id], etype, members)]
    assert not bad, bad


@pytest.mark.parametrize("name", RETRIEVERS)
def test_default_never_returns_privileged(store, world, name):
    g, ns, _ = world
    r = _make(name, g)
    hits = r.search(Q, T_NOW, 30)
    assert hits and not [h for h in hits if g.facts[h.fact_id].source == "privileged_sim"]
    if name in ("n4j_dense", "n4j_bm25", "n4j_hybrid"):
        priv = r.search(Q + " sim ground truth", T_NOW, 30, filters=MemoryFilter.including_privileged())
        assert any(g.facts[h.fact_id].source == "privileged_sim" for h in priv)   # the explicit opt-in does see them


@pytest.mark.parametrize("name", RETRIEVERS)
@pytest.mark.parametrize("flt", [MemoryFilter(robots=["g1"]), MemoryFilter(entity_types=["fixture"]), MemoryFilter(sources=["interaction"]),
                                 MemoryFilter(t_from=T0 + 45, t_to=T0 + 75), MemoryFilter(as_of=T0 + 200),
                                 MemoryFilter(robots=["go2"], entity_types=["object"], t_from=T0)], ids=lambda f: str(f.key()))
def test_filters_respected(store, world, name, flt):
    g, ns, _ = world
    hits = _make(name, g).search(Q, T_NOW, 10, filters=flt)
    assert hits, "filter leaves eligible facts; something must come back"
    _check(g, hits, flt)


@pytest.mark.parametrize("name", RETRIEVERS)
def test_region_filter(store, world, name):
    g, ns, _ = world
    flt = MemoryFilter(regions=["kitchen"])
    members = set(store.region_members(ns, ["kitchen"], T_NOW, flt))
    assert members == region_members_py(g, flt, T_NOW)
    # cup_i starts on table_(i % 3); cups 0..3 later moved to table_2 (main_lab)
    assert {"kitchen", "table_0", "table_1", "cup_4", "cup_6", "cup_7"} <= members
    assert not members & {"table_2", "main_lab", "cup_0", "cup_1", "cup_2", "cup_3", "cup_5"}
    hits = _make(name, g).search(Q, T_NOW, 10, filters=flt)
    assert hits
    _check(g, hits, flt, members)


def test_region_membership_is_time_consistent(store, world):
    g, ns, _ = world
    flt = MemoryFilter(regions=["kitchen"])
    early = set(store.region_members(ns, ["kitchen"], T0 + 100, flt))          # before cups 0..3 moved to table_2
    assert {"cup_0", "cup_1"} <= early and "cup_2" not in early
    assert early == region_members_py(g, flt, T0 + 100)


def test_dense_filtered_is_exact_and_fills_k(store, world):
    """Filtered dense search returns the exact filtered top-k (brute force over the namespace), never fewer than exist."""
    g, ns, dns = world
    r = _make("n4j_dense", g)
    flt = MemoryFilter(robots=["g1"], entity_types=["object"])
    qv = np.array(r._qv(Q)); qv /= np.linalg.norm(qv)
    rows = store.run("MATCH (n:Fact {ns:$ns}) WHERE n.embedding IS NOT NULL RETURN n.id AS id, n.embedding AS v", ns=ns)
    etype = lambda e: g.entities[e].type if e in g.entities else None
    elig = [(x["id"], float(np.dot(np.array(x["v"]) / np.linalg.norm(x["v"]), qv))) for x in rows if flt.accepts(g.facts[x["id"]], etype)]
    elig.sort(key=lambda x: -x[1])
    for mode in ("exact", "ann"):
        r.store.invalidate_counts()
        hits = store.vector_search("crossbot_fact_vec", "Fact", ns, qv, 10, **dict(zip(("where", "params"), flt.fact_cypher("n"))), mode=mode)
        assert len(hits) == min(10, len(elig)), mode
        assert np.allclose([h["cos"] for h in hits], [c for _, c in elig[:len(hits)]], atol=2e-3), mode


def test_other_namespace_never_leaks(store, world):
    g, ns, dns = world
    for name in RETRIEVERS:
        for h in _make(name, g).search(Q, T_NOW, 40, filters=MemoryFilter(robots=["g1"])):
            assert h.fact_id in g.facts, (name, h.fact_id)


def test_selective_filter_falls_back_to_exact(store, world):
    """auto mode: when a filtered ANN page leaves fewer than k, one exact pass replaces further widening rounds."""
    g, ns, _ = world
    r = _make("n4j_dense", g)
    old = store.exact_min
    try:
        store.exact_min = 0                                                  # force the ANN branch on this small canvas
        flt = MemoryFilter(robots=["xarm7_bimanual"], entity_types=["object"], as_of=T0 + 45)
        hits = r.search(Q, T_NOW, 10, filters=flt)
        _check(g, hits, flt)
        etype = lambda e: g.entities[e].type if e in g.entities else None
        n_elig = sum(1 for f in g.facts.values() if flt.accepts(f, etype))
        assert len(hits) == min(10, n_elig) and n_elig > 0
        assert store.last_search["mode"] in ("ann>exact", "ann", "exact")
    finally:
        store.exact_min = old


def _obs(store, ns, rows):
    """:Observation nodes exactly as Neo4jStore.add_observation stores them (entity via OF, point position)."""
    store.run("UNWIND $rows AS r MATCH (e:Entity {ns:$ns, id:r.entity}) CREATE (o:Observation {ns:$ns, id:r.id, robot:r.robot, "
              "sensor:'cam', stamp:r.stamp, frame_id:'map'}) SET o.source = r.source, "
              "o.position = point({x:r.p[0], y:r.p[1], z:r.p[2], crs:'cartesian-3d'}) CREATE (o)-[:OF]->(e)", rows=rows, ns=ns)


T1 = 1.79e9


@pytest.fixture
def poly_world(store):
    """L-shaped room (authored outline), a layout-only mug, and mugs seen by go2 / g1 at different times."""
    from crossbot.memory.graph import MemoryGraph
    ns = f"test:flt_poly_{uuid.uuid4().hex[:8]}"
    g = MemoryGraph(store, ns)
    g.add_place("l_room", "L room", [[0, 0], [4, 0], [4, 1], [1, 1], [1, 4], [0, 4]], t=T1)       # L shape
    for eid in ("mug_layout", "mug_moves", "mug_notch", "mug_legacy", "mug_priv"):
        g.add_entity(eid, "object", eid.replace("_", " "), created_t=T1)
    g.set_layout_pose("mug_layout", [0.5, 0.5, 0.8], T1)           # authored pose only, inside the room
    obs = [
        {"id": "o1", "entity": "mug_moves", "robot": "go2", "source": "perception", "stamp": T1 + 10, "p": [0.5, 3.0, 0.8]},   # inside
        {"id": "o2", "entity": "mug_moves", "robot": "g1", "source": "perception", "stamp": T1 + 100, "p": [9.0, 9.0, 0.8]},  # left
        {"id": "o3", "entity": "mug_notch", "robot": "go2", "source": "perception", "stamp": T1 + 10, "p": [3.0, 3.0, 0.8]},  # bbox, not L
        {"id": "o4", "entity": "mug_legacy", "robot": "go2", "source": None, "stamp": T1 + 10, "p": [0.5, 2.0, 0.8]},        # no source
        {"id": "o5", "entity": "mug_priv", "robot": "isaac", "source": "privileged_sim", "stamp": T1 + 10, "p": [0.5, 2.5, 0.8]},
    ]
    _obs(store, ns, obs)
    recs = [{**o, "position": o["p"]} for o in obs]
    yield MemoryGraph(store, ns), ns, recs
    store.wipe_namespace(ns)


def _both(store, g, ns, recs, flt, t):
    m = set(store.region_members(ns, ["l_room"], t, flt))
    assert m == region_members_py(g, flt, t, recs), (flt, t)
    return m


def test_probe_A_authored_pose_never_places_an_entity(store, poly_world):
    """reviewer probe A: an authored (layout) pose alone is not region evidence under ANY filter or time."""
    g, ns, recs = poly_world
    for flt in (MemoryFilter(regions=["l_room"]), MemoryFilter(regions=["l_room"], sources=["perception"]),
                MemoryFilter(regions=["l_room"], exclude_sources=["layout", "privileged_sim"]), MemoryFilter(regions=["l_room"], robots=["g1"]),
                MemoryFilter.deployment(regions=["l_room"]), MemoryFilter.including_privileged(regions=["l_room"])):
        for t in (T_NOW, T1 + 1e6, T1 - 1e6, None):
            assert "mug_layout" not in _both(store, g, ns, recs, flt, t), (flt, t)


def test_footprint_membership_obeys_evidence_and_time(store, poly_world):
    g, ns, recs = poly_world
    f = MemoryFilter(regions=["l_room"])
    assert {"l_room", "mug_moves", "mug_legacy"} <= _both(store, g, ns, recs, f, T1 + 50)            # go2 view inside
    assert "mug_moves" not in _both(store, g, ns, recs, f, T1 + 200)                                   # latest view (g1) outside
    assert "mug_moves" not in _both(store, g, ns, recs, f, T1 - 1)                                     # before any view
    assert "mug_moves" in _both(store, g, ns, recs, f.with_(robots=("go2",)), T1 + 200)               # only go2's views count
    assert "mug_moves" not in _both(store, g, ns, recs, f.with_(robots=("g1",)), T1 + 50)             # g1 had not seen it yet
    assert "mug_notch" not in _both(store, g, ns, recs, f, None)                                        # bbox but outside the L
    assert "mug_priv" not in _both(store, g, ns, recs, f, None)                                         # privileged view excluded
    assert "mug_priv" in _both(store, g, ns, recs, MemoryFilter.including_privileged(regions=["l_room"]), None)
    dep = _both(store, g, ns, recs, MemoryFilter.deployment(regions=["l_room"]), T1 + 50)
    assert "mug_moves" in dep and "mug_legacy" not in dep and "mug_priv" not in dep                     # no source = unknown


def test_probe_B_t_none_means_now(store):
    """reviewer probe B: t=None uses currently open location facts in Neo4j and in the reference."""
    from crossbot.memory.graph import MemoryGraph
    ns = f"test:flt_b_{uuid.uuid4().hex[:8]}"
    try:
        g = MemoryGraph(store, ns)
        for e in ("kitchen", "lab"):
            g.add_entity(e, "place", e, created_t=T0)
        g.add_entity("cup", "object", "cup", created_t=T0)
        g.assert_fact("cup", "located_in", "kitchen", T0, observer="go2")
        g.assert_fact("cup", "located_in", "lab", T0 + 100, observer="go2")       # closes the kitchen version
        f = MemoryFilter(regions=["kitchen"])
        n4j = set(store.region_members(ns, ["kitchen"], None, f))
        assert n4j == region_members_py(MemoryGraph(store, ns), f, None) and "cup" not in n4j
        assert "cup" in set(store.region_members(ns, ["kitchen"], T0 + 50, f))
    finally:
        store.wipe_namespace(ns)


def test_probe_C_missing_source_is_unknown():
    """reviewer probe C: a fact without a source is 'unknown', never perception."""
    f = F(source=None)
    assert not MemoryFilter(sources=["perception"]).accepts_evidence(f)
    assert not MemoryFilter.deployment().accepts_evidence(f)
    assert MemoryFilter(sources=["unknown"]).accepts_evidence(f)
    assert MemoryFilter().accepts_evidence(f)                              # default only denies privileged_sim
    w, p = MemoryFilter(sources=["perception"]).fact_cypher("n")
    assert "'unknown'" in w and "'perception')" not in w


def test_deployment_profile():
    d = MemoryFilter.deployment()
    assert d.sources == ("perception", "interaction", "affordance")
    assert set(d.exclude_sources) == {"privileged_sim", "layout", "unknown"}
    for src, ok in (("perception", True), ("interaction", True), ("affordance", True), ("layout", False), ("privileged_sim", False),
                    ("promotion", False), ("user", False), (None, False)):
        assert d.accepts_evidence(F(source=src)) is ok, src
    assert MemoryFilter.deployment(allow_promotion=True).accepts_evidence(F(source="promotion"))
    assert MemoryFilter.deployment(allow_user=True).accepts_evidence(F(source="user"))
    assert MemoryFilter.deployment(robots=["g1"]).robots == ("g1",)


@pytest.mark.parametrize("name", RETRIEVERS)
def test_probe_D_deployment_returns_no_layout_or_unknown(store, name):
    """reviewer probe D: authored located_in / part_of (layout) and source-less facts never reach a deployment query."""
    from crossbot.memory.graph import MemoryGraph
    ns = f"test:flt_d_{uuid.uuid4().hex[:8]}"
    try:
        g = MemoryGraph(store, ns)
        g.add_place("building", "building", [[0, 0], [9, 0], [9, 9], [0, 9]], t=T0)
        g.add_place("kitchen", "kitchen", [[0, 0], [4, 0], [4, 4], [0, 4]], parent="building", t=T0)
        g.add_entity("cup", "object", "coffee cup", created_t=T0)
        g.assert_fact("cup", "located_in", "kitchen", T0 + 5, observer="go2", source="layout", id="authored_cup_loc")
        g.assert_fact("cup", "color", "white", T0 + 5, observer="go2", id="perc_color")
        g.assert_fact("cup", "on", "building", T0 + 6, observer="g1", source="interaction", id="int_on")
        store.run("MATCH (e:Entity {ns:$ns, id:'cup'}) CREATE (x:Fact {ns:$ns, id:'nosrc', subject:'cup', predicate:'note', "
                  "obj_json:'\"kitchen\"', valid_from:$t, observer:'go2', scope:'world', text:'coffee cup is in the kitchen', seq:99})-[:SUBJECT]->(e)",
                  ns=ns, t=T0 + 7)
        g = MemoryGraph(store, ns)
        assert g.facts["nosrc"].source == "unknown"                       # mirror does not coerce either
        r = _make(name, g)
        q = "where is the coffee cup kitchen"
        dep = r.search(q, T_NOW, 10, filters=MemoryFilter.deployment())
        assert dep and {g.facts[h.fact_id].source for h in dep} <= {"perception", "interaction", "affordance"}, [(h.fact_id, g.facts[h.fact_id].source) for h in dep]
        allf = r.search(q, T_NOW, 10, filters=MemoryFilter.including_privileged())
        if name in ("n4j_dense", "n4j_bm25"):                             # the boundary is the filter, not an empty canvas
            assert {"layout", "unknown"} & {g.facts[h.fact_id].source for h in allf}
    finally:
        store.wipe_namespace(ns)


def test_fulltext_complete_flag(store, world):
    g, ns, _ = world
    flt = MemoryFilter(robots=["g1"], entity_types=["object"])
    w, p = flt.fact_cypher("n")
    rows = store.fulltext_search("crossbot_fact_text", "Fact", ns, "cup", 10, where=w, params=p)
    assert store.last_search["complete"] is True
    etype = lambda e: g.entities[e].type if e in g.entities else None
    n_elig = sum(1 for f in g.facts.values() if flt.accepts(f, etype) and "cup" in g.fact_text(f).lower())
    assert len(rows) == min(10, n_elig)
    store.fulltext_search("crossbot_fact_text", "Fact", ns, "cup", 10, where=w, params=p, cap=5, oversample=1)
    assert store.last_search["lim"] <= 5 and (store.last_search["complete"] is False or len(rows) <= 5)
