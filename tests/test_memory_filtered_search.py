"""Namespace-filtered vector / full-text / hybrid search on Neo4j (#11). The indexes span every namespace; these tests
put a dominant distractor namespace right next to the query so a fixed over-sample loses the target's results.
Run against this agent's disposable test DB (crossbot/memory/testdb.py); skipped without one."""
import os, sys, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest
from crossbot.memory.testdb import store_or_skip
from crossbot.memory.store_neo4j import FACT_VEC, FACT_FT

D = 384


@pytest.fixture(scope="module")
def store():
    s = store_or_skip()
    yield s
    s.close()


@pytest.fixture
def nss(store):
    tag = uuid.uuid4().hex[:8]
    t, d = f"test:fv_t_{tag}", f"test:fv_d_{tag}"
    yield t, d
    for n in (t, d):
        store.wipe_namespace(n)


def _unit(v):
    return v / np.linalg.norm(v)


def _put(store, ns, vecs, texts, prefix):
    rows = [{"id": f"{prefix}{i}", "v": [float(x) for x in v], "t": t} for i, (v, t) in enumerate(zip(vecs, texts))]
    store.run("UNWIND $rows AS r CREATE (f:Fact {ns:$ns, id:r.id, text:r.t, predicate:'note', subject:'x', valid_from:0.0}) "
              "WITH f, r CALL db.create.setNodeVectorProperty(f, 'embedding', r.v)", rows=rows, ns=ns)
    store.run("CALL db.awaitIndexes(120)"); store.invalidate_counts()


def _world(store, nss, n_target=30, n_distract=400, seed=0):
    rng = np.random.default_rng(seed)
    q = _unit(rng.normal(size=D))
    near = [_unit(q + 0.05 * rng.normal(size=D)) for _ in range(n_distract)]        # distractors hug the query
    tv = [_unit(q + 0.6 * rng.normal(size=D)) for _ in range(n_target)]            # target nodes: farther away
    t, d = nss
    _put(store, d, near, ["espresso cup on the tray"] * n_distract, "d")
    _put(store, t, tv, [f"espresso cup number {i} on table" for i in range(n_target)], "t")
    cos = np.array(tv) @ q
    exact = [f"t{i}" for i in np.argsort(-cos)]
    _world.cos = {f"t{i}": float(c) for i, c in enumerate(cos)}
    return q, exact


def _same_ranking(rows, exact, atol=2e-3):
    """Equal to the exact ranking up to near-ties: HNSW / float32 scores can swap neighbours whose cosines differ by
    less than float32 resolution, so compare the cosine profile and the cosines of the returned ids, not id order."""
    want = [_world.cos[i] for i in exact[:len(rows)]]
    got = [r["cos"] for r in rows]
    return len(rows) == len(want) and np.allclose(got, want, atol=atol) and np.allclose([_world.cos[r["id"]] for r in rows], want, atol=atol)


def test_fixed_oversample_misses_target_rows(store, nss):
    """The pre-#11 query shape: 4x over-sample then WHERE ns -> nothing from the target survives."""
    q, _ = _world(store, nss)
    rows = store.run(f"CALL db.index.vector.queryNodes('{FACT_VEC}', 40, $v) YIELD node, score WHERE node.ns = $ns RETURN node.id AS id",
                     v=[float(x) for x in q], ns=nss[0])
    assert len(rows) < 10


@pytest.mark.parametrize("mode", [None, "exact", "ann"])
def test_vector_search_returns_exact_top_k(store, nss, mode):
    q, exact = _world(store, nss)
    rows = store.vector_search(FACT_VEC, "Fact", nss[0], q, 10, mode=mode)
    assert _same_ranking(rows, exact[:10])
    assert all(-1.0 <= r["cos"] <= 1.0 for r in rows)
    auto = "search" if "ns" in store.vector_filterable(FACT_VEC) else "exact"      # Neo4j >= 2026.01 filters in the index
    assert store.last_search["mode"] == (mode or auto)
    if mode == "ann":
        assert store.last_search["rounds"] >= 1 and store.last_search["lim"] >= 10


def test_small_namespace_and_empty_namespace(store, nss):
    q, exact = _world(store, nss, n_target=3)
    assert _same_ranking(store.vector_search(FACT_VEC, "Fact", nss[0], q, 10, mode="ann"), exact)     # exhausts, returns 3
    assert store.vector_search(FACT_VEC, "Fact", "test:fv_nothing_here", q, 10) == []


def test_stale_counts_cost_rounds_not_results(store, nss):
    q, _ = _world(store, nss, n_target=2)
    store.vector_search(FACT_VEC, "Fact", nss[0], q, 10, mode="ann")        # caches n_ns = 2
    rng = np.random.default_rng(5)
    more = [_unit(q + 0.6 * rng.normal(size=D)) for _ in range(20)]
    store.run("UNWIND $rows AS r CREATE (f:Fact {ns:$ns, id:r.id, text:'late', predicate:'note', subject:'x', valid_from:0.0}) "
              "WITH f, r CALL db.create.setNodeVectorProperty(f, 'embedding', r.v)",
              rows=[{"id": f"late{i}", "v": [float(x) for x in v]} for i, v in enumerate(more)], ns=nss[0])
    store.run("CALL db.awaitIndexes(120)")                                     # counts NOT invalidated on purpose
    rows = store.vector_search(FACT_VEC, "Fact", nss[0], q, 10, mode="ann")
    assert len(rows) == 10


def test_where_and_returns(store, nss):
    q, exact = _world(store, nss)
    rows = store.vector_search(FACT_VEC, "Fact", nss[0], q, 5, where="n.id <> $skip", params={"skip": exact[0]},
                               returns="n.id AS id, n.text AS text", mode="ann")
    assert _same_ranking(rows, exact[1:6]) and exact[0] not in [r["id"] for r in rows] and all("text" in r for r in rows)


def test_fulltext_search_fills_k_from_target(store, nss):
    _world(store, nss)
    old = store.run(f"CALL db.index.fulltext.queryNodes('{FACT_FT}', 'espresso cup tray', {{limit: 40}}) YIELD node, score "
                    "WHERE node.ns = $ns RETURN node.id AS id", ns=nss[0])
    rows = store.fulltext_search(FACT_FT, "Fact", nss[0], "espresso cup tray", 10)
    assert len(rows) == 10 and len(old) < 10
    assert all(r["id"].startswith("t") for r in rows)


def test_hybrid_and_dense_retrievers_fill_k(store, nss):
    """n4j_hybrid uses neo4j-graphrag HybridCypherRetriever, which cuts to top_k before the namespace filter."""
    from crossbot.memory.graph import MemoryGraph
    from crossbot.retrieval.neo4j_retrievers import N4jHybrid, N4jDense
    from crossbot.retrieval.retrievers import get_embedder
    t, d = nss
    for ns, n, text in ((d, 300, "the espresso cup {} is on the serving tray"), (t, 25, "cup {} is on table {}")):
        g = MemoryGraph(store, ns)
        for i in range(n):
            g.add_entity(f"cup_{i}", "object", f"cup {i}")
            g.assert_fact(f"cup_{i}", "note", text.format(i, i % 5), t=1.0 + i, id=f"{ns[-6:]}_{i}")
    g = MemoryGraph(store, t)
    for cls in (N4jHybrid, N4jDense):
        r = cls(get_embedder()); r.index(g)
        hits = r.search("where is the espresso cup", 2.0e9, 10)
        assert len(hits) == 10 and all(h.fact_id in g.facts for h in hits), cls.__name__
