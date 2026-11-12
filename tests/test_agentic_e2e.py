"""Agentic + memory end-to-end regressions (workstream e2e, 2026-11-12; report docs/evidence/agentic_e2e_20261112/REPORT.md).
Each test pins a defect the e2e run found. Symbolic protocol fixtures and labelled fakes only: nothing here is physics,
hardware or physical-success evidence."""
import os, sys, types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "tools" / "e2e"))
import test_decentralized_runtime as R                     # noqa: E402
import test_fallback as FB                                 # noqa: E402
import agentic_e2e as E                                    # noqa: E402
from crossbot.fallback import CodePolicyFallback           # noqa: E402
from crossbot.fallback.robots.xarm import XArmCellAPI      # noqa: E402


# ---------------------------------------------------------------- symbolic world: navigation to an object that moved
def test_symbolic_navigation_to_a_moved_object_goes_to_where_it_is_now():
    """A2 finding: after G1 delivered the tray, navigate_to(tray) went to the tray's AUTHORED approach pose at the xArm
    station (8.8 m away), so the next pick failed. The authored approach applies only while the object is where it was
    authored and not carried."""
    w = R.new_world()
    for a, t, args in [("navigate_to", "tray", {}), ("pick", "tray", {}), ("carry", "tray", {"dest": "table_a"}),
                       ("place", "tray", {"target": "table_a"}), ("navigate_to", "tray", {}), ("pick", "tray", {})]:
        out = w.execute("g1", {"action": a, "target": t, "args": args})
        assert out["success"], (a, t, out.get("failure_reason"))


# ---------------------------------------------------------------- runtime -> fallback parameter contract
def _ctx():
    return types.SimpleNamespace(robot="xarm7_bimanual", body=None, note=lambda *a, **k: None, concepts=None)


def test_xarm_fallback_instruction_accepts_catalog_params():
    """E3 finding: RobotRuntime passes catalog params (pick {object}, press {device}); XArmCellAPI templates required
    {arm} / {button} and raised KeyError inside CodePolicyFallback.run, which the runtime recorded as 'ambiguous'."""
    api = XArmCellAPI(_ctx(), FB.FakePlanner(FB.FakeBody()))
    assert "mug_1" in api.instruction("pick", {"object": "mug_1"})
    assert "coffee_machine" in api.instruction("press", {"device": "coffee_machine"})
    assert api.normalize_params("press", {"device": "coffee_machine"})["button"] == "coffee_machine"
    assert "arm" not in api.normalize_params("pick", {"object": "mug_1"})          # a choice is never invented as a param
    assert "right" in api.instruction("pick", {"object": "mug_1", "arm": "right"})


def test_fallback_declines_instead_of_raising_when_runtime_params_do_not_fit():
    class API(XArmCellAPI):
        skills = {"pick": "pick up the {object} with the {tool_changer_slot}"}
    fb = CodePolicyFallback(lambda ctx: API(ctx, FB.FakePlanner(FB.FakeBody())), FB.scripted(FB.PICK_PLACE))
    res = fb.run(_ctx(), "pick", {"object": "mug_1"}, {"trigger": "verification_failed", "reason": "primary failed"})
    assert res["status"] == "declined" and "does not fit" in res["reason"], res
    assert res["commands"] == [] and res["programs"] == []


def test_runtime_recipe_step_reaches_real_xarm_fallback_and_execution_off_sends_nothing(tmp_path):
    """Deployment runtime, labelled physics fake without fallback_execution: the real CodePolicyFallback gets the catalog
    params, writes a program, and every motion primitive is refused by the execution gate (zero body commands)."""
    f = E.make_fleet(tmp_path, robots=("xarm7_bimanual",), mode="deployment", recorder=False, body_cls=E.MeasuredArmBody)
    rt, b = f.rts["xarm7_bimanual"], f.bodies["xarm7_bimanual"]
    cpf = CodePolicyFallback(FB.xarm_factory(FB.FakePlanner(FB.FakeBody())), FB.scripted(FB.PICK_PLACE))
    seen = []

    class Wrap:
        def run(self, ctx, skill, params, reason):
            r = cpf.run(ctx, skill, params, reason); seen.append(r); return r
    rt.fallback = Wrap()
    b.fail = True
    tid = E.request(f, tag="t-e3")
    E.spin(f, lambda: f.log.get(tid)["status"] in E.TERMINAL, n=4)
    E.close(f)
    assert seen and seen[0]["status"] == "failed", seen
    assert "execution disabled" in seen[0]["reason"] and seen[0]["programs"]
    assert seen[0]["commands"] == [] and b.calls == []
    assert f.log.get(tid)["status"] == "failed"



# ---------------------------------------------------------------- runtime fallback trigger plumbing (e2e E1)
def _xarm_with_probe(tmp_path):
    f = E.make_fleet(tmp_path, robots=("xarm7_bimanual",), body_cls=E.ConfBody, recorder=False)
    rt = f.rts["xarm7_bimanual"]
    fb = E.ProbeFallback(rt); rt.fallback = fb
    return f, rt, fb


def _run(f, tag):
    tid = E.request(f, tag=tag)
    E.spin(f, lambda: f.log.get(tid)["status"] in E.TERMINAL, n=4)
    return tid


def test_ambiguous_primary_outcome_refuses_the_fallback(tmp_path):
    """The body reported ambiguous=True; RobotAgent.analyze dropped the flag, so the runtime ran the fallback after an
    ambiguous actuation (its own rule: ambiguous/stale primary results refuse fallback and automatic replay)."""
    f, rt, fb = _xarm_with_probe(tmp_path)
    f.bodies["xarm7_bimanual"].ambiguous_pick = True
    tid = _run(f, "t-amb")
    E.close(f)
    assert fb.calls == []
    reason = next(e["reason"] for e in f.log.history(tid) if e["kind"] == "fail")
    assert "ambiguous" in reason and "fallback and automatic replay refused" in reason


def test_low_confidence_primary_reaches_the_low_confidence_trigger(tmp_path):
    f, rt, fb = _xarm_with_probe(tmp_path)
    f.bodies["xarm7_bimanual"].low_conf = True
    _run(f, "t-lowc")
    E.close(f)
    assert [c["trigger"] for c in fb.calls] == ["low_confidence"]


def test_retry_guard_escalation_reaches_the_escalation_trigger(tmp_path):
    from crossbot.agent.graph import RobotAgent
    from crossbot.agent.retry import RetryPolicy
    f, rt, fb = _xarm_with_probe(tmp_path)
    f.bodies["xarm7_bimanual"].fail = True
    rt.llm_agent = RobotAgent(rt.manifest, rt.actuator, rt.canvas, E.RepeatLLM({"action": "pick", "target": "mug_1", "args": {}}),
                              retriever=E.RecentRetriever(), local=rt.agent.local, analyze_with_vlm=False, clock=rt.clock,
                              memory_filter=rt.memory_filter, retry_policy=RetryPolicy(max_consecutive_failures=2, max_suppressed=1))
    _run(f, "t-esc")
    E.close(f)
    assert [c["trigger"] for c in fb.calls] == ["escalation"]



# ---------------------------------------------------------------- planner memory retrieval in the robot process (e2e C)
def test_runtime_process_plans_with_query_relevant_memory_by_default():
    """RobotRuntime.main injected RecentRetriever (k newest facts): the target's location was in the planner prompt for
    0.09 of current-location queries among ~300 facts (area C), 0.39 of the runtime's own step goals."""
    from crossbot.memory.graph import MemoryGraph
    from crossbot.runtime.robot import build_arg_parser, planning_retriever
    a = build_arg_parser().parse_args(["--robot", "g1", "--pack", "coffee_lab", "--ns", "test:x", "--world", "h:1", "--state-dir", "/tmp/x"])
    assert a.retriever == "graphrag"
    g = MemoryGraph()
    g.add_entity("mug_1", "object", "mug 1"); g.add_entity("table_b", "fixture", "table b")
    for r in ("g1", "go2"):
        g.add_entity(r, "robot", r)
    f = g.assert_fact("mug_1", "on", "table_b", 1000.0, observer="xarm7_bimanual", source="perception")
    for i in range(40):                                             # newer facts about other things
        g.add_entity(f"chair_{i}", "fixture", f"chair {i}")
        g.assert_fact(f"chair_{i}", "located_in", "seating_area", 2000.0 + i, observer="go2", source="perception")
    fid = f.id if hasattr(f, "id") else f
    goal = 'Handover task t1 (serve_coffee). Do exactly: action "pick" with target "mug_1" and args {}.'
    got = {}
    for name in ("graphrag", "recent"):
        r = planning_retriever(name)(); r.index(g)
        got[name] = fid in [h.fact_id for h in r.search(goal, 3000.0, 15)]
    assert got == {"graphrag": True, "recent": False}



# ---------------------------------------------------------------- temporal memory: late facts inside history (e2e C)
def _history_at(g, subj, t):
    return sorted(f.obj for f in g.facts.values() if f.subject == subj and f.predicate == "on" and f.valid_from <= t
                  and (f.valid_to is None or t < f.valid_to))


def _backlog(g):
    g.add_entity("mug_1", "object", "mug 1")
    for e in ("table_a", "table_b", "sofa"):
        g.add_entity(e, "fixture", e)
    g.assert_fact("mug_1", "on", "table_a", 100.0, observer="go2", source="perception")
    g.assert_fact("mug_1", "on", "table_b", 10.0, observer="g1", source="perception")        # an offline robot syncs its backlog
    g.assert_fact("mug_1", "on", "sofa", 20.0, observer="g1", source="perception")
    g.assert_fact("mug_1", "on", "table_b", 15.0, observer="g1", source="layout")             # untrusted: never truncates history


def test_late_backlog_keeps_one_value_per_instant_in_memory():
    """Two late observations used to both end at the current fact's start, so as_of(50) had two places for one cup."""
    from crossbot.memory.graph import MemoryGraph
    g = MemoryGraph(); _backlog(g)
    trusted = lambda t: [o for o in _history_at(g, "mug_1", t)
                         if any(f.obj == o and f.source == "perception" and f.valid_from <= t for f in g.facts.values() if f.subject == "mug_1")]
    assert trusted(12.0) == ["table_b"] and trusted(50.0) == ["sofa"] and trusted(150.0) == ["table_a"]
    assert g.current("mug_1", "on").obj == "table_a"


def test_late_backlog_keeps_one_value_per_instant_in_neo4j():
    import uuid as _uuid
    from crossbot.memory.graph import MemoryGraph
    from crossbot.memory.testdb import store_or_skip
    store = store_or_skip()
    ns = f"test:e2e_hist:{_uuid.uuid4().hex[:6]}"
    try:
        g = MemoryGraph(store, ns); _backlog(g)
        for gg in (g, MemoryGraph(store, ns)):                                    # mirror and a fresh reload
            per = {t: [o for o in _history_at(gg, "mug_1", t)
                       if any(f.obj == o and f.source == "perception" and f.valid_from <= t < (f.valid_to or 1e18) for f in gg.facts.values())]
                   for t in (12.0, 50.0, 150.0)}
            assert per == {12.0: ["table_b"], 50.0: ["sofa"], 150.0: ["table_a"]}, per
    finally:
        store.wipe_namespace(ns)



# ---------------------------------------------------------------- runtime goal text for repeated recipe actions (e2e D2)
def test_runtime_goal_says_only_this_steps_history_counts_for_repeated_actions(tmp_path):
    """serve_coffee picks mug_1 three times; live Qwen returned an empty plan for a later pick because memory showed
    the earlier 'did pick mug_1 ... outcome success' events. The goal now names the step and says they do not count."""
    goals = []

    class Capture:
        def json(self, prompt, images=None, kind=""):
            import re as _re
            goals.append(_re.search(r'Goal: "(.*?)"\nYour current state', prompt, _re.S).group(1))
            return E.GoalFollower().json(prompt, images, kind)
    f = E.make_fleet(tmp_path, robots=("xarm7_bimanual",), llm=Capture(), recorder=False)
    tid = E.request(f, tag="t-goal")
    E.spin(f, lambda: f.log.get(tid)["status"] in E.TERMINAL, n=3)
    E.close(f)
    assert f.log.get(tid)["status"] == "completed"
    picks = [g for g in goals if 'action "pick"' in g]
    assert any("(step 4 of 7)" in g for g in picks) and all("do not mean this step is done" in g for g in picks)
