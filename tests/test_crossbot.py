import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from crossbot.memory.graph import MemoryGraph
from crossbot.memory.canvas import SharedCanvas, transfer_verdict
from crossbot.robots.manifests import MANIFESTS
from crossbot.vlm import ScriptedVLM

T0 = time.mktime((2026, 11, 11, 10, 0, 0, 0, 0, -1))


def test_functional_and_exclusive_predicates_keep_history():
    g = MemoryGraph()
    for e in [("mug", "object", "red mug"), ("counter", "fixture", "counter"), ("cab", "fixture", "cabinet"), ("tray", "object", "tray")]:
        g.add_entity(*e)
    a = g.assert_fact("mug", "on", "counter", T0, observer="xarm7_bimanual")
    b = g.assert_fact("mug", "inside", "cab", T0 + 60, observer="g1")          # different predicate, same location group
    assert a.valid_to == T0 + 60 and a.superseded_by == b.id
    assert g.current("mug", "inside").id == b.id and g.current("mug", "on") is None
    assert g.current("mug", "on", t=T0 + 30).id == a.id                        # as-of query sees the old fact
    c = g.assert_fact("mug", "inside", "cab", T0 + 120, observer="go2")         # re-observation extends, no new version
    assert c.id == b.id and len(g.facts) == 2
    with pytest.raises(TypeError):                                              # SQLite persistence was removed (Neo4j store)
        MemoryGraph("m.db")


def test_late_arriving_fact_is_stored_closed():
    """A location reported late (older timestamp than the current fact) must not create a second current value."""
    g = MemoryGraph()
    for e in [("tray", "object", "tray"), ("t1", "fixture", "table 1"), ("t2", "fixture", "table 2")]:
        g.add_entity(*e)
    new = g.assert_fact("tray", "on", "t2", T0 + 60, observer="g1")
    old = g.assert_fact("tray", "on", "t1", T0, observer="go2")
    assert old.valid_to == T0 + 60 and old.superseded_by == new.id and new.valid_to is None
    assert g.current("tray", "on").obj == "t2" and g.current("tray", "on", t=T0 + 30).obj == "t1"


def test_locked_promotion_and_transfer_verdict():
    cv = SharedCanvas()
    for r in ("g1", "xarm7_bimanual"):
        local = MemoryGraph(); local.add_entity("door", "door", "office door")
        local.assert_fact("door", "open_force_n", 30, T0, observer="user", source="user")
        local.assert_fact("door", "open_attempt", "no_motion_despite_contact", T0 + 10, observer=r, scope="body", body=r,
                          capability_context={"applied_force_n": 20 if r == "xarm7_bimanual" else 45, "max_pull_force_n": 40 if r == "g1" else 30})
        cv.push(r, local)
        if r == "g1":
            assert cv.g.current("door", "locked").obj is True                   # 45 N >= 30 N opening force
    f = next(x for x in cv.g.facts.values() if x.predicate == "open_attempt" and x.body == "g1")
    assert transfer_verdict(f, MANIFESTS["xarm7_bimanual"]) == "likely_same_for_you"   # weaker puller: same failure expected
    assert transfer_verdict(f, MANIFESTS["go2"]) == "not_applicable_to_your_body"


def test_body_conditioned_unknown_property_defaults_to_body():
    from crossbot.memory.analyzer import apply_analysis
    g = MemoryGraph(); g.add_entity("box", "object", "box")
    res = {"task_success": False, "failure_reason": None, "property_updates": [{"object_id": "box", "property": "pickable", "new_value": False, "confidence": 0.8}],
           "new_properties": [{"object_id": "box", "name": "slippery_for_gripper", "value": True}], "contents_updates": []}
    apply_analysis(g, res, MANIFESTS["xarm7_bimanual"], "pick", "box", T0)
    fs = {f.predicate: f for f in g.facts.values()}
    assert fs["pickable"].scope == "body" and fs["pickable"].body == "xarm7_bimanual"
    assert fs["slippery_for_gripper"].scope == "body"


def test_go2_cannot_be_given_manipulation_by_affordance():
    from crossbot.nav import affordance as AF
    vlm = ScriptedVLM({"affordance": lambda p, i: {"object_properties": {"office_chair": {"mobility": "interactive", "interaction": "safe"}}}})
    labels = AF.reason(vlm, MANIFESTS["go2"], "reach the door", "")
    assert labels["office_chair"]["mobility"] == "non-interactive"
    assert "NO arm" in vlm.calls[0]["prompt"]


def test_temporal_parse_and_graphrag_previous_version():
    from crossbot.retrieval.base import parse_time
    from crossbot.bench.labworld import LabWorld
    from crossbot.retrieval import REGISTRY
    as_of, past = parse_time("Where was it at 10:42?", T0); assert time.strftime("%H:%M", time.localtime(as_of)) == "10:42" and not past
    w = LabWorld(seed=3, minutes=120, distractors=10); g = w.run(); qs = [q for q in w.queries(10, 3) if q.qtype in ("current_location", "as_of_location")]
    r = REGISTRY["graphrag"](); r.index(g)
    acc = sum(r.search(q.text, q.t, 1)[0].fact_id in q.gold for q in qs) / len(qs)
    assert acc >= 0.8, acc


def test_agentcanvas_body_graphs_differ_only_in_bridge():
    pytest.importorskip("app.graph_sdk")
    from crossbot.bodies.agentcanvas_body import build_body_graph, graph_diff, register_backend, AgentCanvasBody
    from crossbot.bodies.symbolic import SymbolicLab
    register_backend("symbolic", SymbolicLab())
    gs = {r: build_body_graph(r) for r in ("g1", "xarm7_bimanual", "go2")}
    d = graph_diff(gs["g1"], gs["go2"])
    assert d["changed"] == ["bridge"] and not d["added"] and not d["removed"] and d["edges_same"]
    obs = AgentCanvasBody("go2").observe()
    assert any(f["predicate"] == "sitting_at" for f in obs["facts"])


def test_three_robot_coffee_service_through_langgraph():
    """Go2 maps people, xArm brews and puts the cup on the tray, G1 delivers using the other two robots' memory."""
    pytest.importorskip("langgraph")
    from crossbot.agent.graph import RobotAgent
    from crossbot.bodies.symbolic import SymbolicLab
    try:
        from crossbot.bodies.agentcanvas_body import AgentCanvasBody, register_backend
        lab = SymbolicLab(); register_backend("symbolic", lab); mk = lambda r: AgentCanvasBody(r)
    except ImportError:
        lab = SymbolicLab()
        class B:
            def __init__(s, r): s.r = r
            def observe(s): return lab.observe(s.r)
            def execute(s, st): return lab.execute(s.r, st)
        mk = B
    canvas = SharedCanvas()
    canvas.ledger_open("coffee", "serve coffee to Alice", ["map_people", "brew", "cup_on_tray", "deliver"], by="user")
    scripts = {
        "go2": [[{"action": "explore_frontier", "target": None}], []],
        "xarm7_bimanual": [[{"action": "press", "target": "coffee_machine"}], [{"action": "place", "target": "serving_tray"}], []],
        "g1": [[{"action": "move_to", "target": "counter"}], [{"action": "carry_tray", "target": "serving_tray"}],
               [{"action": "move_to", "target": "alice"}], [{"action": "place", "target": "table_3"}], []],
    }
    seen = {}

    def planner(prompt, images):
        robot = prompt.split('robot "')[1].split('"')[0]
        seen.setdefault(robot, []).append(prompt)
        plan = scripts[robot].pop(0)
        upd = {"go2": [("map_people", "done_verified")], "xarm7_bimanual": [("brew", "done_verified")] if plan and plan[0]["action"] == "place" else []}.get(robot, [])
        return {"plan": plan, "ledger_updates": [{"task": "coffee", "step": s, "status": st, "evidence": ["obs"]} for s, st in upd]}

    llm = ScriptedVLM({"plan": planner})
    clock = iter(T0 + 60 * i for i in range(1000)).__next__
    agents = {r: RobotAgent(MANIFESTS[r], mk(r), canvas, llm, analyze_with_vlm=False, clock=clock) for r in ("go2", "xarm7_bimanual", "g1")}
    agents["go2"].run("map where people are sitting in the lab", task_id="coffee", max_steps=3)
    agents["xarm7_bimanual"].run("make coffee and put the cup on the serving tray", task_id="coffee", max_steps=4)
    out = agents["g1"].run("the coffee is ready: carry the serving tray with the coffee cup to Alice", task_id="coffee", max_steps=6)
    g1_prompt = seen["g1"][0]
    assert "Alice [alice] sitting at seat 3 [seat_3]" in g1_prompt and '"by": "go2"' in g1_prompt          # people memory from Go2
    assert "white coffee cup [white_coffee_cup] on serving tray [serving_tray]" in g1_prompt and '"by": "xarm7_bimanual"' in g1_prompt   # tray memory from the xArm
    assert lab.loc["serving_tray"] == "table_3" and all(h["success"] for h in out["history"])
    assert canvas.g.current("serving_tray", "on").observer == "g1"
    assert canvas.ledger["coffee"]["steps"]["map_people"]["status"] == "done_verified"
