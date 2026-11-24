"""Issue #11: every agent-used Neo4j search is restricted to the namespace BEFORE ranking (no namespace post-filter).
DB-backed (disposable test DB, crossbot/memory/testdb.py); skipped without one."""
import os, sys, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest
from crossbot.memory.testdb import store_or_skip, open_test_store
from crossbot.memory.store_neo4j import FACT_VEC, FACT_FT, ENTITY_FT, FT_PROPS, ns_token
from crossbot.memory.graph import MemoryGraph

D = 384


@pytest.fixture(scope="module")
def store():
    s = store_or_skip()
    yield s
    s.close()


@pytest.fixture
def nss(store):
    tag = uuid.uuid4().hex[:8]
    t, d = f"test:pf_t_{tag}", f"test:pf_d_{tag}"
    yield t, d
    for n in (t, d):
        store.wipe_namespace(n)


def _put(store, ns, texts, prefix, vecs=None, tok=True):
    rng = np.random.default_rng(abs(hash(prefix)) % 2**32)
    vecs = vecs if vecs is not None else [rng.normal(size=D) for _ in texts]
    rows = [{"id": f"{prefix}{i}", "v": [float(x) for x in v / np.linalg.norm(v)], "t": t} for i, (v, t) in enumerate(zip(vecs, texts))]
    store.run("UNWIND $rows AS r CREATE (f:Fact {ns:$ns, id:r.id, text:r.t, predicate:'note', subject:'x', valid_from:0.0}) "
              "SET f.ns_tok = CASE WHEN $tok THEN $nst ELSE null END "
              "WITH f, r CALL db.create.setNodeVectorProperty(f, 'embedding', r.v)", rows=rows, ns=ns, tok=tok, nst=ns_token(ns))
    store.run("CALL db.awaitIndexes(120)"); store.invalidate_counts()


def _reference(store, ns, q, k):
    """exhaustive reference: Lucene over every namespace with no limit, then the namespace filter"""
    rows = store.run(f"CALL db.index.fulltext.queryNodes('{FACT_FT}', $q) YIELD node, score WHERE node.ns = $ns "
                     "RETURN node.id AS id, score ORDER BY score DESC, id", q=q, ns=ns)
    return rows[:k]


def test_fulltext_is_prefiltered_inside_lucene_and_equals_the_exhaustive_reference(store, nss):
    t, d = nss
    _put(store, d, ["red mug on the table"] * 400 + ["blue mug"] * 100, "d")        # dominant distractor with the same words
    _put(store, t, ["red mug on the counter", "the red red mug", "blue mug in sink", "door closed", "red pen"], "t")
    rows = store.fulltext_search(FACT_FT, "Fact", t, "red mug", 3)
    ls = store.last_search
    assert ls["mode"] == "fulltext-prefiltered" and ls["rounds"] == 1 and ls["lim"] == 3 and ls["complete"]
    assert all(r["id"].startswith("t") for r in rows) and len(rows) == 3
    ref = _reference(store, t, "red mug", 3)
    assert [r["id"] for r in rows] == [r["id"] for r in ref]
    assert np.allclose([r["score"] for r in rows], [r["score"] for r in ref])         # ^0: BM25 scores unchanged
    # a selective MemoryFilter-like predicate is applied after Lucene and widened only within the namespace
    rows = store.fulltext_search(FACT_FT, "Fact", t, "red mug", 3, where="n.id = 't4'")
    assert [r["id"] for r in rows] == ["t4"] and store.last_search["complete"] and store.last_search["lim"] <= 5


def test_nodes_without_or_with_a_foreign_namespace_token_are_repaired_not_leaked(store, nss):
    t, d = nss
    _put(store, t, ["green cup on shelf"], "t", tok=False)                               # older writer: no token
    _put(store, d, ["green cup on shelf"], "d")
    store.run("MATCH (f:Fact {ns:$d}) SET f.ns_tok = $wrong", d=d, wrong=ns_token(t))    # copied node: foreign token
    store.invalidate_counts()
    assert [r["id"] for r in store.fulltext_search(FACT_FT, "Fact", t, "green cup", 5)] == ["t0"]
    assert [r["id"] for r in store.fulltext_search(FACT_FT, "Fact", d, "green cup", 5)] == ["d0"]
    toks = {r["ns"]: r["tok"] for r in store.run("MATCH (f:Fact) WHERE f.ns IN $n RETURN f.ns AS ns, f.ns_tok AS tok", n=[t, d])}
    assert toks == {t: ns_token(t), d: ns_token(d)}


def test_writers_set_the_namespace_token(store, nss):
    t, _ = nss
    g = MemoryGraph(store, t)
    g.add_entity("cup", "object", "white cup")
    g.assert_fact("cup", "on", "table", 1.0e9, observer="go2", source="perception")
    rows = store.run("MATCH (n {ns:$ns}) WHERE n.text IS NOT NULL RETURN labels(n) AS l, n.ns_tok AS tok", ns=t)
    assert rows and all(r["tok"] == ns_token(t) for r in rows)


def test_fulltext_index_carries_the_namespace_token_and_old_schema_migrates(store):
    props = {r["name"]: sorted(r["p"]) for r in store.run("SHOW FULLTEXT INDEXES YIELD name, properties RETURN name, properties AS p")}
    assert props[FACT_FT] == sorted(FT_PROPS) and props[ENTITY_FT] == sorted(FT_PROPS)
    # simulate a database created before #11: text-only index; a fresh store migrates it on ensure_schema
    store.run(f"DROP INDEX {ENTITY_FT} IF EXISTS")
    store.run(f"CREATE FULLTEXT INDEX {ENTITY_FT} FOR (e:Entity) ON EACH [e.text]")
    s2 = open_test_store()
    try:
        props = {r["name"]: sorted(r["p"]) for r in s2.run("SHOW FULLTEXT INDEXES YIELD name, properties RETURN name, properties AS p")}
        assert props[ENTITY_FT] == sorted(FT_PROPS)
    finally:
        s2.close()


def test_vector_search_auto_never_uses_ann_with_namespace_post_filter(store, nss):
    t, d = nss
    _put(store, d, ["x"] * 600, "d")
    _put(store, t, ["y"] * 40, "t")
    old = store.exact_min
    try:
        store.exact_min = 1                     # the pre-#11 rule would now pick ANN + post-filter for this 6% namespace
        qv = np.random.default_rng(1).normal(size=D)
        rows = store.vector_search(FACT_VEC, "Fact", t, qv, 10)
        assert store.last_search["mode"] in ("exact", "search") and len(rows) == 10 and all(r["id"].startswith("t") for r in rows)
        rows = store.vector_search(FACT_VEC, "Fact", t, qv, 10, mode="ann")      # still available as explicit opt-in
        assert store.last_search["mode"] == "ann"
    finally:
        store.exact_min = old


def test_graphrag_seeds_are_prefiltered_and_namespace_only(store, nss):
    from crossbot.retrieval.neo4j_retrievers import N4jGraphRAG
    t, d = nss
    for ns, n in ((d, 60), (t, 1)):
        g = MemoryGraph(store, ns)
        for i in range(n):
            g.add_entity(f"mug_{i}", "object", "red coffee mug"); g.add_entity(f"table_{i}", "fixture", "table")
            g.assert_fact(f"mug_{i}", "on", f"table_{i}", 1.0e9 + i, observer="go2", source="perception")
    g = MemoryGraph(store, t)
    r = N4jGraphRAG(); r.index(g)
    assert not hasattr(r, "seed_r")                                  # no neo4j-graphrag retriever (post-filter) for seeds
    hits = r.search("where is the red coffee mug", 1.0e9 + 100, 5)
    assert hits and all(h.fact_id in g.facts for h in hits)
    assert r.last_seed["vector"]["mode"] in ("exact", "search") and r.last_seed["fulltext"]["mode"] == "fulltext-prefiltered"
    assert r.last_seed["fulltext"]["rounds"] <= 2
