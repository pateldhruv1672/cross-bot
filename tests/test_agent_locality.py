"""Distributed contract (user 2026-11-12 02:00) for the per-robot agents: retry/safety/escalation state is LOCAL to each
robot's LangGraph loop; only the shared canvas (objects, events, map, ledger) is common. One robot escalating must not
stop another robot or touch its state; a robot reports only its own execution in the shared ledger.
Deterministic: symbolic lab, scripted planners, no Isaac, no LLM.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest

pytest.importorskip("langgraph")
from langgraph.checkpoint.memory import MemorySaver
from crossbot.agent.graph import RobotAgent, ledger_refusal
from crossbot.agent.retry import new_state
from crossbot.bodies.symbolic import SymbolicLab
from crossbot.memory.canvas import SharedCanvas
from crossbot.robots.manifests import MANIFESTS
from crossbot.vlm import ScriptedVLM


class CountingBody:
    def __init__(self, lab, robot, log):
        self.lab, self.robot, self.log = lab, robot, log

    def observe(self):
        return self.lab.observe(self.robot)

    def execute(self, step):
        self.log.append((self.robot, step.get("action"), step.get("target")))
        return self.lab.execute(self.robot, step)


def planner(plans_by_robot, ledger_by_call=None):
    calls = {r: 0 for r in plans_by_robot}

    def plan(prompt, images):
        r = prompt.split('robot "')[1].split('"')[0]
        i = calls[r]; calls[r] += 1
        p = plans_by_robot[r][i] if i < len(plans_by_robot[r]) else []
        return {"plan": p, "ledger_updates": (ledger_by_call or {}).get((r, i), [])}
    return ScriptedVLM({"plan": plan})


def make(lab, canvas, llm, robot, log):
    clock = iter(1.7e9 + i for i in range(10 ** 6)).__next__
    return RobotAgent(MANIFESTS[robot], CountingBody(lab, robot, log), canvas, llm, analyze_with_vlm=False, clock=clock)


def init(goal, max_steps, task_id=None):
    return {"goal": goal, "task_id": task_id, "step": 0, "max_steps": max_steps, "history": [], "warnings": [],
            "retry": new_state(), "suppressed": False, "escalation": None}


EXPLORE = [{"action": "explore_frontier", "target": None}]
STUCK = [{"action": "place", "target": "serving_tray"}]            # xArm: cup not at the machine, always fails


def test_one_robot_escalating_does_not_stop_go2_or_touch_its_state():
    lab, canvas, log = SymbolicLab(), SharedCanvas(), []
    llm = planner({"go2": [EXPLORE] * 8, "xarm7_bimanual": [STUCK] * 10})
    go2, xarm = make(lab, canvas, llm, "go2", log), make(lab, canvas, llm, "xarm7_bimanual", log)
    # two independent loops stepped alternately: no shared runner decides for either robot
    streams = {"go2": go2.build().stream(init("explore the lab continuously", 8), {"recursion_limit": 200}, stream_mode="values"),
               "xarm7_bimanual": xarm.build().stream(init("put the cup on the tray", 10), {"recursion_limit": 200}, stream_mode="values")}
    last, finished_at = {}, {}
    while streams:
        for r in list(streams):
            try:
                last[r] = next(streams[r])
            except StopIteration:
                finished_at[r] = len(log); streams.pop(r)
    x, g = last["xarm7_bimanual"], last["go2"]
    assert x["escalation"] and x["escalation"]["robot"] == "xarm7_bimanual"
    assert [a for r, a, _ in log if r == "xarm7_bimanual"] == ["place", "place"]           # bounded, then escalated
    # Go2 kept exploring after the xArm gave up, and its own state is untouched
    assert sum(1 for r, a, _ in log[finished_at["xarm7_bimanual"]:] if r == "go2") >= 4
    assert [h["action"] for h in g["history"]] == ["explore_frontier"] * 8 and all(h["success"] for h in g["history"])
    assert g.get("escalation") is None and g["retry"]["records"] == {} and g["retry"]["consecutive"] == 0
    assert not any(e.attrs.get("outcome") == "escalated" for e in go2.local.entities.values())
    # the escalation is visible to the team through the shared event memory, attributed to the xArm
    esc = [e for e in canvas.g.entities.values() if e.type == "event" and e.attrs.get("outcome") == "escalated"]
    assert len(esc) == 1 and esc[0].attrs["robot"] == "xarm7_bimanual"
    assert go2.guard_policy is not xarm.guard_policy and go2.local is not xarm.local


def test_retry_state_lives_in_each_robots_own_checkpoint_and_survives_restart():
    lab, canvas, log, saver = SymbolicLab(), SharedCanvas(), [], MemorySaver()
    llm = planner({"go2": [EXPLORE] * 3, "xarm7_bimanual": [STUCK] * 10})
    xarm, go2 = make(lab, canvas, llm, "xarm7_bimanual", log), make(lab, canvas, llm, "go2", log)
    xo = xarm.run("put the cup on the tray", max_steps=10, checkpointer=saver, thread_id="xarm7_bimanual/main")
    go = go2.run("explore", max_steps=4, checkpointer=saver, thread_id="go2/main")
    assert xo["outcome"] == "escalated" and go["outcome"] == "completed"
    # restart: a fresh agent process for the xArm restores ITS escalation from ITS thread; Go2's thread has none
    xarm2 = make(lab, canvas, llm, "xarm7_bimanual", log)
    xs = xarm2.build(saver).get_state({"configurable": {"thread_id": "xarm7_bimanual/main"}}).values
    gs = go2.build(saver).get_state({"configurable": {"thread_id": "go2/main"}}).values
    assert xs["escalation"]["reason"] == xo["escalation"]["reason"] and xs["retry"]["suppressed"] == 2
    assert gs["escalation"] is None and gs["retry"]["records"] == {}


def test_sender_cannot_report_the_recipients_execution():
    lab, canvas, log = SymbolicLab(), SharedCanvas(), []
    canvas.ledger_open("serve", "serve coffee", ["cup_ready", "deliver"], by="xarm7_bimanual")
    plans = {"xarm7_bimanual": [[{"action": "press", "target": "coffee_machine"}], []] * 3, "g1": [[]] * 3, "go2": [[]] * 3}
    led = {("xarm7_bimanual", 0): [{"task": "serve", "step": "cup_ready", "status": "in_progress"}],
           ("xarm7_bimanual", 1): [{"task": "serve", "step": "cup_ready", "status": "done_verified", "evidence": ["ev1"]}],
           ("g1", 0): [{"task": "serve", "step": "deliver", "status": "in_progress"}],
           ("go2", 0): [{"task": "serve", "step": "cup_ready", "status": "blocked"}]}
    xarm_later = {("xarm7_bimanual", 2): [{"task": "serve", "step": "deliver", "status": "done_verified", "evidence": ["said so"]}]}
    llm = planner(plans, {**led, **xarm_later})
    xarm, g1, go2 = (make(lab, canvas, llm, r, log) for r in ("xarm7_bimanual", "g1", "go2"))
    xo = xarm.run("make the cup", task_id="serve", max_steps=2)
    assert canvas.ledger["serve"]["steps"]["cup_ready"]["status"] == "done_verified"      # the producer reports its own step
    g1.run("deliver", task_id="serve", max_steps=1)                                        # recipient claims delivery itself
    go = go2.run("explore", task_id="serve", max_steps=1)                                  # cannot overwrite the xArm's verified step
    assert canvas.ledger["serve"]["steps"]["cup_ready"]["status"] == "done_verified"
    assert any("verified by xarm7_bimanual" in w for w in go["warnings"])
    xo2 = xarm.run("check delivery", task_id="serve", max_steps=1)                         # sender tries to complete G1's step
    assert canvas.ledger["serve"]["steps"]["deliver"]["status"] == "in_progress"
    assert any("claimed by g1" in w for w in xo2["warnings"])


def test_ledger_refusal_rules():
    step = {"status": "in_progress", "history": [{"robot": "g1", "status": "in_progress"}]}
    assert ledger_refusal(step, "xarm7_bimanual", "done_verified") and ledger_refusal(step, "g1", "done_verified") is None
    released = {"status": "blocked", "history": [{"robot": "g1", "status": "in_progress"}, {"robot": "g1", "status": "blocked"}]}
    assert ledger_refusal(released, "go2", "in_progress") is None                         # blocked step can be taken over
    assert ledger_refusal({"status": "pending", "history": []}, "go2", "done_verified") is None


def test_recipient_rejects_unsafe_handover_regardless_of_sender():
    """The xArm (sender) asks G1 to put the tray on a seat; G1's own guard refuses from shared memory semantics."""
    lab, canvas, log = SymbolicLab(), SharedCanvas(), []
    g1_plan = [[{"action": "move_to", "target": "counter"}], [{"action": "carry_tray", "target": "serving_tray"}],
               [{"action": "move_to", "target": "alice"}], [{"action": "place", "target": "seat_3"}],
               [{"action": "place", "target": "table_3"}], []]
    llm = planner({"g1": g1_plan})
    g1 = make(lab, canvas, llm, "g1", log)
    out = g1.run("handover from xarm7_bimanual: tray_ready; put the tray on seat_3 for Alice", max_steps=8)
    assert ("g1", "place", "seat_3") not in log and lab.loc["serving_tray"] == "table_3"
    assert any(h.get("suppressed") and h["target"] == "seat_3" for h in out["history"])
