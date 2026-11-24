"""Paper strategies S1 (memory ablation) and S2 (keep source vs rewrite, evidence-gated writes, routine reversal):
the new memory components and the benchmark harness (docs/strategies/S1.md, S2.md). No Neo4j, no embedder (BM25 only)."""
import json, os, sys, time
from types import SimpleNamespace
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from crossbot.memory.graph import MemoryGraph, FUNCTIONAL
from crossbot.memory.write_gate import EvidenceGate
from crossbot.memory.routines import RoutineConsolidator
from crossbot.bench.memworld import (MemLabWorld, WorldParams, CONDITIONS, record_interaction, bench_manifests, correct, wrong_version,
                                     read, MQuery, select_visual, visual_read, answer)

T0 = time.mktime((2026, 11, 11, 10, 0, 0, 0, 0, -1))


def _g(mode="append"):
    g = MemoryGraph(write_mode=mode)
    for e in [("mug", "object", "red mug"), ("counter", "fixture", "counter"), ("shelf", "fixture", "shelf"), ("cab", "fixture", "cabinet"),
              ("alice", "person", "Alice"), ("seat_1", "fixture", "chair 1"), ("seat_2", "fixture", "chair 2")]:
        g.add_entity(*e)
    return g


# ---------------- S2: rewrite-in-place baseline (MemoryGraph write_mode)
def test_default_write_mode_is_append_and_keeps_history():
    g = _g()
    assert g.write_mode == "append"
    a = g.assert_fact("mug", "on", "counter", T0, observer="go2", source="perception")
    b = g.assert_fact("mug", "on", "shelf", T0 + 60, observer="go2", source="perception")
    assert a.valid_to == T0 + 60 and a.superseded_by == b.id and len(g.facts) == 2


def test_rewrite_mode_overwrites_in_place_without_history():
    g = _g("rewrite")
    a = g.assert_fact("mug", "on", "counter", T0, observer="go2", source="perception", evidence=["o1"])
    b = g.assert_fact("mug", "inside", "cab", T0 + 60, observer="g1", source="perception", evidence=["o2"])
    assert b is a and len(g.facts) == 1
    assert (a.predicate, a.obj, a.valid_from, a.observer, a.evidence, a.valid_to) == ("inside", "cab", T0 + 60, "g1", ["o2"], None)
    assert a.id in g.by_object["cab"] and a.id not in g.by_object.get("counter", [])
    late = g.assert_fact("mug", "on", "shelf", T0 + 30, observer="go2", source="perception")       # older value arriving late: dropped
    assert late is a and a.obj == "cab" and len(g.facts) == 1
    same = g.assert_fact("mug", "inside", "cab", T0 + 90, observer="go2", source="perception", evidence=["o3"])
    assert same is a and a.evidence == ["o3"] and a.valid_from == T0 + 60                           # only the latest provenance
    g.assert_fact("mug", "did", "x", T0)                                                             # non-functional: appended
    assert len(g.facts) == 2


def test_rewrite_mode_rejected_on_store_and_unknown_mode():
    with pytest.raises(ValueError):
        MemoryGraph(store=object(), write_mode="rewrite")
    with pytest.raises(ValueError):
        MemoryGraph(write_mode="summarise")


def test_usually_at_is_functional():
    assert "usually_at" in FUNCTIONAL
    g = _g()
    a = g.assert_fact("alice", "usually_at", "seat_1", T0, source="consolidation")
    b = g.assert_fact("alice", "usually_at", "seat_2", T0 + 60, source="consolidation")
    assert a.valid_to == T0 + 60 and g.current("alice", "usually_at").id == b.id


# ---------------- S2: evidence-gated writes
def test_gate_holds_untrusted_and_evidence_free_writes():
    g = _g(); gate = EvidenceGate(g)
    g.assert_fact("mug", "on", "counter", T0, observer="go2", source="perception", evidence=["o1"])
    d1 = gate.assert_fact("mug", "on", "shelf", T0 + 10, observer="planner", confidence=0.9, source="inference", evidence=[])
    d2 = gate.assert_fact("mug", "on", "shelf", T0 + 20, observer="go2", confidence=0.9, source="perception", evidence=[])
    assert (d1.action, d2.action) == ("held_untrusted", "held_no_evidence")
    assert g.current("mug", "on").obj == "counter" and len(g.facts) == 1


def test_gate_commits_confident_change_and_extends_agreement():
    g = _g(); gate = EvidenceGate(g)
    gate.assert_fact("mug", "on", "counter", T0, observer="go2", confidence=0.9, source="perception", evidence=["o1"])
    d = gate.assert_fact("mug", "on", "shelf", T0 + 60, observer="g1", confidence=0.8, source="perception", evidence=["o2"])
    assert d.action == "committed" and g.current("mug", "on").obj == "shelf"
    e = gate.assert_fact("mug", "on", "shelf", T0 + 90, observer="go2", confidence=0.4, source="perception", evidence=["o3"])
    assert e.action == "extended" and e.fact.id == d.fact.id


def test_gate_low_confidence_change_needs_independent_corroboration():
    g = _g(); gate = EvidenceGate(g)
    gate.assert_fact("mug", "on", "counter", T0, observer="go2", confidence=0.9, source="perception", evidence=["o1"])
    p1 = gate.assert_fact("mug", "on", "shelf", T0 + 60, observer="go2", confidence=0.4, source="perception", evidence=["o2"])
    p2 = gate.assert_fact("mug", "on", "shelf", T0 + 90, observer="go2", confidence=0.45, source="perception", evidence=["o3"])
    assert (p1.action, p2.action) == ("pending", "pending") and g.current("mug", "on").obj == "counter"
    c = gate.assert_fact("mug", "on", "shelf", T0 + 120, observer="g1", confidence=0.5, source="perception", evidence=["o4"])
    assert c.action == "committed" and c.fact.valid_from == T0 + 60                 # dated to the first sighting
    assert set(c.fact.evidence) == {"o2", "o3", "o4"} and c.fact.capability_context["corroborated_by"] == ["g1", "go2"]
    old = [f for f in g.facts.values() if f.obj == "counter"][0]
    assert old.valid_to == T0 + 60


def test_gate_discards_pending_change_when_current_value_reconfirmed():
    g = _g(); gate = EvidenceGate(g)
    gate.assert_fact("mug", "on", "counter", T0, observer="go2", confidence=0.9, source="perception", evidence=["o1"])
    gate.assert_fact("mug", "on", "shelf", T0 + 60, observer="go2", confidence=0.4, source="perception", evidence=["o2"])
    gate.assert_fact("mug", "on", "counter", T0 + 70, observer="g1", confidence=0.9, source="perception", evidence=["o3"])
    d = gate.assert_fact("mug", "on", "shelf", T0 + 400, observer="g1", confidence=0.4, source="perception", evidence=["o4"])
    assert d.action == "pending" and g.current("mug", "on").obj == "counter"         # the earlier candidate was discarded


def test_gate_passes_non_functional_writes():
    g = _g(); gate = EvidenceGate(g)
    d = gate.assert_fact("g1", "did", "ev1", T0, observer="g1", source="interaction")
    assert d.action == "passed" and d.fact is not None


# ---------------- S2: routine consolidation
def _sit(g, seq, t0=T0, dt=600):
    for i, s in enumerate(seq):
        g.assert_fact("alice", "sitting_at", s, t0 + i * dt, observer="go2", source="perception", evidence=[f"o{i}"])
        g.assert_fact("alice", "located_in", "corridor", t0 + i * dt + 300, observer="go2", source="perception", evidence=[f"c{i}"])


def test_windowed_routine_reverses_only_with_enough_votes():
    g = _g(); g.add_entity("corridor", "place", "corridor")
    rc = RoutineConsolidator(g, {"alice": ("sitting_at",)}, "windowed", window=5, reverse_votes=3)
    _sit(g, ["seat_1"] * 4)
    rc.tick(T0 + 4 * 600); assert g.current("alice", "usually_at").obj == "seat_1"
    _sit(g, ["seat_2"], T0 + 4 * 600); rc.tick(T0 + 5 * 600)
    assert g.current("alice", "usually_at").obj == "seat_1"                          # one visit does not flip it
    _sit(g, ["seat_2", "seat_2"], T0 + 5 * 600); rc.tick(T0 + 7 * 600)
    cur = g.current("alice", "usually_at")
    assert cur.obj == "seat_2"
    old = [f for f in g.facts.values() if f.predicate == "usually_at" and f.obj == "seat_1"][0]
    assert old.valid_to == cur.valid_from                                             # the old routine stays in history


def test_windowed_majority_below_reverse_votes_does_not_flip():
    g = _g(); g.add_entity("corridor", "place", "corridor")
    rc = RoutineConsolidator(g, {"alice": ("sitting_at",)}, "windowed", window=5, reverse_votes=4)
    _sit(g, ["seat_1"] * 4); rc.tick(T0 + 4 * 600)
    _sit(g, ["seat_2"] * 3, T0 + 4 * 600); rc.tick(T0 + 7 * 600)
    assert g.current("alice", "usually_at").obj == "seat_1"                          # window majority 3/5 < 4 votes
    _sit(g, ["seat_2"], T0 + 7 * 600); rc.tick(T0 + 8 * 600)
    assert g.current("alice", "usually_at").obj == "seat_2"


def test_frozen_and_cumulative_routines():
    g = _g(); g.add_entity("corridor", "place", "corridor")
    fr = RoutineConsolidator(g, {"alice": ("sitting_at",)}, "frozen")
    _sit(g, ["seat_1"] * 3); fr.tick(T0 + 3 * 600)
    _sit(g, ["seat_2"] * 6, T0 + 3 * 600); fr.tick(T0 + 9 * 600)
    assert g.current("alice", "usually_at").obj == "seat_1"
    g2 = _g(); g2.add_entity("corridor", "place", "corridor")
    cu = RoutineConsolidator(g2, {"alice": ("sitting_at",)}, "cumulative")
    _sit(g2, ["seat_1"] * 3); cu.tick(T0 + 3 * 600)
    _sit(g2, ["seat_2"] * 3, T0 + 3 * 600); cu.tick(T0 + 6 * 600)
    assert g2.current("alice", "usually_at").obj == "seat_1"                          # a tie keeps the old routine
    _sit(g2, ["seat_2"], T0 + 6 * 600); cu.tick(T0 + 7 * 600)
    assert g2.current("alice", "usually_at").obj == "seat_2"


# ---------------- S1: the interaction write path is the agent's
@pytest.mark.parametrize("vlm_on", [True, False])
def test_record_interaction_matches_agent_analyze(vlm_on):
    from crossbot.agent.graph import RobotAgent
    man = bench_manifests()["g1"]
    analysis = {"task_success": False, "failure_reason": "no_motion_despite_contact",
                "property_updates": [{"object_id": "door", "property": "openable", "new_value": False, "confidence": 0.8}],
                "new_properties": [], "contents_updates": [{"fixture_id": "cab", "contents": [{"name": "stapler"}]}]}
    result = {"success": True, "failure_reason": None, "evidence": ["kf1"], "frames": {"interaction_pre": "kf0", "interaction_post": "kf1"},
              "force_n": 45.0, "facts": []}
    action = {"action": "open_door", "target": "door"}

    def fresh():
        g = MemoryGraph()
        for e in [("door", "door", "office door"), ("cab", "fixture", "cabinet"), ("g1", "robot", "g1")]:
            g.add_entity(*e)
        return g
    ga, gb = fresh(), fresh()
    agent = SimpleNamespace(local=ga, m=man, analyze_vlm=vlm_on, clock=lambda: T0, llm=SimpleNamespace(json=lambda *a, **k: analysis),
                            body=None, _interaction_source=lambda: "interaction")       # unprivileged body (integration: #11 provenance)
    out = RobotAgent.analyze(agent, {"action": action, "result": result, "step": 0, "last_event": None})
    entry, ev = record_interaction(gb, man, action, result, T0, analysis, vlm_on, None)
    key = lambda g: sorted((f.subject, f.predicate, str(f.obj), f.valid_from, f.source, f.scope, f.body or "") for f in g.facts.values())
    assert key(ga) == key(gb) and out["last_event"] == ev
    assert any(f.predicate == "open_attempt" for f in gb.facts.values()) == vlm_on


# ---------------- the benchmark world
def _world(**kw):
    return MemLabWorld(WorldParams(seed=3, minutes=120, distractors=10, people=4, **kw)).run()


def test_same_log_replayed_per_condition_and_components_switch():
    w = _world()
    mems = {c: w.build_memory(CONDITIONS[c]) for c in ("S1_scene_graph", "S1_analyzer", "S1_keyframes", "S1_full")}
    preds = {c: {f.predicate for f in g.facts.values()} for c, (g, _) in mems.items()}
    assert "open_attempt" not in preds["S1_scene_graph"] and "contents" not in preds["S1_scene_graph"]
    assert {"open_attempt", "contents", "locked"} <= preds["S1_analyzer"]
    assert mems["S1_scene_graph"][1]["bank"] is None and len(mems["S1_keyframes"][1]["bank"].frames) > 0
    sig = lambda g: sorted((f.subject, f.predicate, str(f.obj), f.valid_from) for f in g.facts.values())
    assert sig(mems["S1_keyframes"][0]) == sig(mems["S1_scene_graph"][0])             # keyframes add frames, not facts
    assert sig(mems["S1_full"][0]) == sig(mems["S1_analyzer"][0])
    assert any(e.startswith("kf") for f in mems["S1_full"][0].facts.values() for e in f.evidence)
    w2 = _world()
    assert [r["k"] for r in w2.log] == [r["k"] for r in w.log] and sig(w2.build_memory(CONDITIONS["S1_full"])[0]) == sig(mems["S1_full"][0])


def test_queries_judged_by_content_against_truth():
    w = _world()
    g, info = w.build_memory(CONDITIONS["S1_full"])
    qs = w.queries(per_type=5, seed=3)
    cur = [q for q in qs if q.qtype == "current_location"]
    assert cur
    q = cur[0]
    fs = [f for f in g.facts_of(q.gold["s"], include_incoming=False) if f.predicate in ("on", "inside", "held_by")]
    ok = [f for f in fs if correct(f, g, q)]; bad = [f for f in fs if wrong_version(f, g, q)]
    assert all(f.obj == w.where(q.gold["s"], w.t_end) for f in ok) and all(f.obj != q.gold["v"] for f in bad)
    if ok:
        assert read(ok + bad, g, q) is True
    assert read(bad, g, q) in (False, None)


def test_visual_answer_overrides_facts_only_for_visual_kinds():
    assert answer(True, False, "outcome") is False and answer(None, True, "detail") is True
    assert answer(True, False, "loc") is True and answer(None, False, "contents") is False


def test_s2_world_noise_and_rewrite_condition_build():
    w = _world(misdetect_rate=0.2, inference_rate=0.2, low_conf_frac=0.3, routines=True, n_routine_objects=4)
    go, io = w.build_memory(CONDITIONS["S2_append_open"])
    gg, ig = w.build_memory(CONDITIONS["S2_append_gated"])
    gr, ir = w.build_memory(CONDITIONS["S2_rewrite_open"])
    assert any(f.source == "inference" for f in go.facts.values()) and not any(f.source == "inference" for f in gg.facts.values())
    assert ig["stats"].get("gate_held_untrusted", 0) > 0
    assert not any(f.valid_to is not None for f in gr.facts.values() if f.predicate in ("on", "inside", "sitting_at", "located_in", "held_by"))
    assert any(r["k"] == "inference" for r in w.log) and any(r["k"] == "obs" and not r["true"] for r in w.log)


def test_strategies_runner_end_to_end_bm25(tmp_path):
    from crossbot.bench.strategies import run
    cfg = {"name": "t", "queries_per_type": 4, "retrievers": ["bm25"], "conditions": ["S1_scene_graph", "S1_full"],
           "world_defaults": {"minutes": 90, "distractors": 8, "people": 4}, "worlds": [{"seed": 5}],
           "contrasts": [{"a": "S1_full", "b": "S1_scene_graph", "metric": "answer", "retriever": "bm25"}]}
    res = run(cfg, str(tmp_path))
    d = res and json.load(open(os.path.join(tmp_path, os.listdir(tmp_path)[0], "results.json")))
    assert d["contrasts"] and d["contrasts"][0]["n"] > 0 and "ci95" in d["contrasts"][0]
    assert {s["condition"] for s in d["summary"]} == {"S1_scene_graph", "S1_full"}
    assert d["memory"]["S1_full|s5_m90"]["keyframes"] > 0
