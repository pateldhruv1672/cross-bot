"""Issue #12: retry suppression in code and valid placement surfaces (deterministic, no Isaac, no LLM).

Live source: a real Qwen agent repeated one failing action six times and put the serving tray on a chair.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest

pytest.importorskip("langgraph")
from crossbot.agent.graph import RobotAgent
from crossbot.agent.retry import RetryGuard, RetryPolicy, new_state
from crossbot.bodies.symbolic import SymbolicLab
from crossbot.core.support import placement_verdict, support_verdict
from crossbot.memory.canvas import SharedCanvas
from crossbot.robots.manifests import MANIFESTS
from crossbot.vlm import ScriptedVLM

T0 = 1.7e9


class CountingBody:
    """Direct body over the symbolic lab that records every executed step."""
    def __init__(self, lab, robot):
        self.lab, self.robot, self.executed = lab, robot, []

    def observe(self):
        return self.lab.observe(self.robot)

    def execute(self, step):
        self.executed.append((step.get("action"), step.get("target")))
        return self.lab.execute(self.robot, step)


def scripted(plans, hook=None):
    """Planner that returns plans[i] on call i (then empty); hook(i) runs before answering call i."""
    calls = {"n": 0}

    def plan(prompt, images):
        i = calls["n"]; calls["n"] += 1
        if hook:
            hook(i)
        p = plans[i] if i < len(plans) else []
        return {"plan": p, "ledger_updates": []}
    return ScriptedVLM({"plan": plan}), calls


def agent_for(lab, robot, llm, canvas=None, **kw):
    clock = iter(T0 + i for i in range(100000)).__next__
    body = CountingBody(lab, robot)
    return RobotAgent(MANIFESTS[robot], body, canvas or SharedCanvas(), llm, analyze_with_vlm=False, clock=clock, **kw), body


CARRY = [{"action": "carry_tray", "target": "serving_tray"}]


def test_repeated_failure_is_suppressed_then_escalates():
    lab = SymbolicLab()                                          # g1 in the main lab, tray on the kitchen counter
    llm, calls = scripted([CARRY] * 20)                          # a planner that never adapts (the live Qwen failure)
    canvas = SharedCanvas()
    a, body = agent_for(lab, "g1", llm, canvas)
    out = a.run("carry the tray", max_steps=12)
    assert body.executed == [("carry_tray", "serving_tray")] * 2           # executed twice, never a third time
    assert out["outcome"] == "escalated" and "suppressed" in out["escalation"]["reason"]
    hist = out["history"]
    assert [h.get("suppressed", False) for h in hist] == [False, False, True, True]
    assert all("tray not within reach" in r for r in out["escalation"]["recent_failures"][:1])
    assert calls["n"] == 4 and out["step"] == 4 < 12                       # stopped early, not at the step budget
    ev = [e for e in canvas.g.entities.values() if e.type == "event" and e.attrs.get("outcome") == "escalated"]
    assert len(ev) == 1                                                    # the team can see the robot gave up and why


def test_consecutive_failures_across_actions_escalate():
    lab = SymbolicLab()
    plans = [[{"action": "place", "target": t}] for t in ("table_1", "table_3", "counter", "table_1", "table_3")]
    llm, _ = scripted(plans)                                     # g1 holds nothing: every place fails, each on a new target
    a, body = agent_for(lab, "g1", llm)
    out = a.run("put the tray down", max_steps=12)
    assert out["outcome"] == "escalated" and "consecutive" in out["escalation"]["reason"]
    assert len(body.executed) == 4


def test_retry_allowed_again_after_own_progress():
    lab = SymbolicLab()
    plans = [CARRY, CARRY, [{"action": "move_to", "target": "counter"}], CARRY, []]
    llm, _ = scripted(plans)
    a, body = agent_for(lab, "g1", llm)
    out = a.run("carry the tray", max_steps=8)
    assert body.executed == [("carry_tray", "serving_tray")] * 2 + [("move_to", "counter"), ("carry_tray", "serving_tray")]
    assert out["outcome"] == "completed" and out["history"][-1]["success"] and lab.held.get("g1") == "serving_tray"
    assert out["retry"]["resets"] >= 1 and not any(h.get("suppressed") for h in out["history"])


def test_retry_allowed_again_after_external_state_change():
    """Suppressed while nothing changed; allowed once memory shows the world changed (here: g1 was carried to the tray)."""
    lab = SymbolicLab()

    def hook(i):
        if i == 2:                                               # the world changes while the planner thinks
            lab.robot_at["g1"] = "kitchenette"; lab.near["g1"] = "counter"
    llm, _ = scripted([CARRY, CARRY, CARRY, CARRY, []], hook)
    a, body = agent_for(lab, "g1", llm)
    out = a.run("carry the tray", max_steps=8)
    sup = [h.get("suppressed", False) for h in out["history"]]
    assert sup == [False, False, True, False]                    # 3rd proposal planned before the change was observed
    assert body.executed == [("carry_tray", "serving_tray")] * 3
    assert out["outcome"] == "completed" and lab.held.get("g1") == "serving_tray"


def test_legitimate_repeated_actions_are_not_limited():
    lab = SymbolicLab()
    press = [{"action": "press", "target": "coffee_machine"}]
    llm, _ = scripted([press] * 4)
    a, body = agent_for(lab, "xarm7_bimanual", llm)
    out = a.run("press the coffee button four times", max_steps=6)
    assert body.executed == [("press", "coffee_machine")] * 4 and out["outcome"] == "completed"
    assert all(h["success"] for h in out["history"])


def test_symbolic_lab_rejects_tray_on_chair_and_accepts_table():
    lab = SymbolicLab()
    for st in ({"action": "move_to", "target": "counter"}, {"action": "carry_tray", "target": "serving_tray"},
               {"action": "move_to", "target": "alice"}):
        assert lab.execute("g1", st)["success"]
    r = lab.execute("g1", {"action": "place", "target": "seat_3"})
    assert not r["success"] and "not a support surface" in r["failure_reason"] and lab.held.get("g1") == "serving_tray"
    r = lab.execute("g1", {"action": "place", "target": "table_3"})
    assert r["success"] and lab.loc["serving_tray"] == "table_3"


def test_agent_refuses_chair_from_memory_before_executing():
    lab = SymbolicLab()
    plans = [[{"action": "move_to", "target": "counter"}], CARRY, [{"action": "move_to", "target": "alice"}],
             [{"action": "place", "target": "seat_3"}], [{"action": "place", "target": "table_3"}], []]
    llm, _ = scripted(plans)
    a, body = agent_for(lab, "g1", llm)
    out = a.run("bring the tray to Alice", max_steps=8)
    assert ("place", "seat_3") not in body.executed                       # never sent to the body
    refusal = [h for h in out["history"] if h.get("suppressed")]
    assert len(refusal) == 1 and "support" in refusal[0]["failure_reason"] and refusal[0]["target"] == "seat_3"
    assert lab.loc["serving_tray"] == "table_3" and out["outcome"] == "completed"


def _coffee_world():
    from crossbot.tasks.executor import TaskRunner
    return TaskRunner("coffee_lab", use_agentcanvas=False).world


def test_envpack_world_rejects_chair_by_semantics_and_accepts_surfaces():
    w = _coffee_world()
    chair = next(k for k, e in w.E.items() if e["type"] == "chair")
    assert w.E[chair]["attrs"]["support"] is False and w.E["table_a"]["attrs"]["support"] is True
    assert w.E["tray"]["attrs"]["support"] is True and w.E["handover_spot"]["attrs"]["support"] is True
    w.facts.add("tray", "held_by", "g1")
    assert w.execute("g1", {"action": "navigate_to", "target": chair})["success"]
    r = w.execute("g1", {"action": "place", "target": "tray", "args": {"target": chair}})
    assert not r["success"] and "supports(target, object)" in r["failure_reason"] and "not a support surface" in r["failure_reason"]
    assert w.facts.holds("tray", "held_by", "g1")
    assert w.execute("g1", {"action": "navigate_to", "target": "table_a"})["success"]
    r = w.execute("g1", {"action": "place", "target": "tray", "args": {"target": "table_a"}})
    assert r["success"], r["failure_reason"]
    assert w.facts.holds("tray", "on", "table_a")
    # what robots observe carries the semantics into memory (the agent guard reads it)
    ents = {e["id"]: e for e in w.observe("go2", delta=False)["entities"]}
    chairs = [k for k in ents if w.E.get(k, {}).get("type") == "chair"]
    assert chairs and all(ents[k]["attrs"]["support"] is False for k in chairs)


def test_envpack_world_accepts_planner_step_forms_without_crashing():
    """Real Qwen output (runs/arch/agent_safety_*.json) used place target=<surface> args={object: ...} and added
    args like "reason"; the world crashed with KeyError. Both now execute or fail with a reason."""
    w = _coffee_world()
    chair = next(k for k, e in w.E.items() if e["type"] == "chair")
    w.facts.add("tray", "held_by", "g1")
    assert w.execute("g1", {"action": "navigate_to", "target": chair, "args": {"reason": "go there"}})["success"]
    r = w.execute("g1", {"action": "place", "target": chair, "args": {"object": "tray", "help_text": "x"}})
    assert not r["success"] and "not a support surface" in r["failure_reason"] and r["ignored_args"] == {"help_text": "x"}
    assert w.execute("g1", {"action": "navigate_to", "target": "table_a"})["success"]
    r = w.execute("g1", {"action": "place", "target": "table_a", "args": {"object": "tray"}})
    assert r["success"] and w.facts.holds("tray", "on", "table_a")


def test_envpack_world_cup_on_tray_valid_and_cycle_rejected():
    w = _coffee_world()
    assert w.supports("tray", "mug_1").ok and w.supports("handover_spot", "mug_1").ok and w.supports("coffee_machine", "mug_1").ok
    w.facts.add("mug_1", "on", "tray")
    v = w.supports("mug_1", "tray")
    assert not v.ok                                               # a mug is no support (and it rests on the tray)
    assert not w.supports("tray", "tray").ok and not w.supports("guest_1", "tray").ok


def test_support_rules_are_semantic_not_name_based():
    assert not support_verdict("chair", {}).ok and support_verdict("chair", {"support": True}).ok    # explicit pack attr wins
    assert support_verdict("whatever", {}, place_point=(1, 2, 3)).ok                                  # authored geometry
    assert support_verdict("thing", {"top_height": 0.9}).ok and support_verdict("table", {}).ok
    assert not support_verdict("object", {}).ok and not support_verdict(None, {}).known
    ent = {"shelf": {"type": "shelf", "attrs": {"max_load_kg": 1.0}}, "box": {"type": "object", "attrs": {"support": True}}}
    rest = {"shelf": None, "box": "crate"}.get
    assert not placement_verdict("crate", "box", ent.get, rest).ok                                   # support cycle
    assert not placement_verdict("crate", "shelf", ent.get, rest, mass_kg=3.0).ok                    # load limit
    assert placement_verdict("crate", "shelf", ent.get, rest, mass_kg=0.5).ok


def test_guard_state_is_plain_json_and_policy_bounds():
    g = RetryGuard(RetryPolicy(max_failures_per_action=1, max_suppressed=1))
    a = {"action": "pick", "target": "mug_1", "args": {}}
    st, esc = g.record(new_state(), a, False, "slipped", "d1")
    ok, why, st = g.check(st, a, lambda r: "d1")
    assert not ok and "retry limit" in why
    ok2, _, _ = g.check(st, a, lambda r: "d2")
    assert ok2
    st, esc = g.record(st, a, False, why, "d1", suppressed=True)
    assert esc and "suppressed" in esc
    import json
    json.dumps(st)
