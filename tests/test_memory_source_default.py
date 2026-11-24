"""D1 (#61 review): a fact written without a source is 'unknown', never 'perception'."""
import os, sys, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from crossbot.memory.graph import MemoryGraph, Fact
from crossbot.memory.filters import MemoryFilter


def test_omitted_none_or_empty_source_is_unknown():
    g = MemoryGraph()
    for kw in ({}, {"source": None}, {"source": ""}):
        f = g.assert_fact("cup", "color", f"c{len(g.facts)}", 1.0e9, observer="go2", **kw)
        assert f.source == "unknown"
        assert not MemoryFilter.deployment().accepts_evidence(f)
    assert Fact("f", "a", "p", 1, 1.0).source == "unknown"
    assert g.assert_fact("cup", "on", "table", 1.0e9, observer="go2", source="perception").source == "perception"


def test_merge_without_source_is_unknown_and_bridge_states_perception():
    g = MemoryGraph()
    for e in ("a", "b", "c", "d"):
        g.add_entity(e, "object", "cup")
    g.merge_entities("a", "b", 1.0e9)
    assert [f.source for f in g.facts.values() if f.predicate == "same_as"] == ["unknown"]
    import inspect
    from crossbot.perception import memory_bridge
    assert 'source="perception"' in inspect.getsource(memory_bridge.forward_merges)


def test_omitted_source_round_trips_through_neo4j_as_unknown():
    from crossbot.memory.testdb import store_or_skip
    s = store_or_skip()
    ns = f"test:d1_{uuid.uuid4().hex[:8]}"
    try:
        g = MemoryGraph(s, ns)
        g.add_entity("cup", "object", "cup")
        g.assert_fact("cup", "on", "table", 1.0e9, observer="go2")
        assert {f.source for f in MemoryGraph(s, ns).facts.values()} == {"unknown"}
    finally:
        s.wipe_namespace(ns); s.close()
