"""S10 / S11 conditions (docs/strategies/plan.md): replan every_step | progress | detector, memory facts | reference | none.
Deterministic: symbolic coffee_lab world, scripted planners (ScriptedVLM), no LLM, no Isaac, no Neo4j."""
import json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest

pytest.importorskip("langgraph")
from crossbot.agent import planner as P
from crossbot.agent.graph import RobotAgent
from crossbot.experiments import planning_strategies as PS
from crossbot.vlm import OpenAICompatibleVLM, ScriptedVLM

SC = {s["id"]: s for s in PS.load_scenarios()["scenarios"]}
MAIN_LOOP_LINE = "You are called repeatedly in a closed loop: the system executes the FIRST step, then calls you again with updated memory."


def n_success(prompt):
    hist = prompt.split("Execution history")[1].split("\n\n")[0] if "Execution history" in prompt else ""
    return hist.count("-> SUCCESS")


def remaining_plan(oracle):
    """Scripted planner: the oracle plan minus the steps already succeeded (history in the prompt)."""
    def plan(prompt, images):
        return {"plan": [dict(a, step=i + 1) for i, a in enumerate(oracle[n_success(prompt):])], "ledger_updates": []}
    return plan


def memory_facts(prompt):
    body = prompt.split("Memory (current facts unless \"current\": false):\n")[1].split("\nThe goal is achieved")[0]
    return json.loads(body)


def detector_cup_on_tray(cup, bogus=False):
    def complete(prompt, images):
        if bogus:
            return {"done": True, "evidence": ["f_does_not_exist"], "missing": ""}
        fs = memory_facts(prompt)
        on = [f["fact"] for f in fs if f["subject"] == cup and f["relation"] == "on" and f["object"] == "tray" and f["current"]]
        co = [f["fact"] for f in fs if f["subject"] == cup and f["relation"] == "contents" and f["object"] == "coffee" and f["current"]]
        return {"done": bool(on and co), "evidence": on + co, "missing": ""}
    return complete


def scripted(handlers):
    return lambda seed: ScriptedVLM(handlers)


def run(sid, exp, cond, handlers, rules="main"):
    return PS.run_one(SC[sid], exp, cond, 1, llm_factory=scripted(handlers), prompt_rules=rules)


# ---------------- defaults unchanged ----------------
def test_default_prompt_is_mains_text():
    m = type("M", (), {"robot": "g1", "primitives": {"pick": "x"}, "limits_text": lambda self: "none"})()
    p = P.build_prompt(m, "goal", [], [{"fact": "f1"}], {}, [])
    assert MAIN_LOOP_LINE in p and "IN ORDER" not in p and '"fact": "f1"' in p
    q = P.build_prompt(m, "goal", [], [{"fact": "f1"}], {}, [], loop_note=P.LOOP_NOTE_QUEUED, memory_text="REF")
    assert MAIN_LOOP_LINE not in q and "IN ORDER" in q and "REF" in q and '"fact": "f1"' not in q


def test_invalid_modes_raise():
    with pytest.raises(ValueError):
        RobotAgent(None, None, None, None, replan="sometimes")
    with pytest.raises(ValueError):
        RobotAgent(None, None, None, None, memory_mode="all")
    with pytest.raises(ValueError):
        RobotAgent(None, None, None, None, prompt_rules="v9")


def test_prompt_rules_fixed_base():
    m = type("M", (), {"robot": "g1", "primitives": {"pick": "x"}, "limits_text": lambda self: "none"})()
    # Integration: the default rules are e2e_v3 (accepted on integration/agentic-memory-e2e); "main" stays selectable
    d = P.build_prompt(m, "goal", [], [], {}, [], rules="main")
    assert P.RULES["main"] in d and "11. The goal is achieved" not in d and "one short sentence" not in d
    assert P.build_prompt(m, "goal", [], [], {}, []) == P.build_prompt(m, "goal", [], [], {}, [], rules=P.DEFAULT_RULES)
    assert P.DEFAULT_RULES == "e2e_v3"
    v = P.build_prompt(m, "goal", [], [], {}, [], rules="e2e_v3", loop_note=P.LOOP_NOTE_QUEUED)
    assert "11. The goal is achieved" in v and "first listed param".upper().lower() in v.lower() and v.index("IN ORDER") < v.index("one short sentence")
    seen = []
    r = run("E7-D1", "E7", "progress", {"plan": lambda p, i: seen.append(p) or remaining_plan(SC["E7-D1"]["oracle_plan"])(p, i)}, rules="e2e_v3")
    assert r["success"] and all("10. If the goal says" in p for p in seen) and r["config"]["prompt_rules"] == "e2e_v3"


def test_vlm_payload_sends_sampling_only_when_set():
    d = OpenAICompatibleVLM(base_url="http://x", api_key="k", model="m").payload([{"type": "text", "text": "hi"}], "plan")
    assert d["max_tokens"] == 1024 and not ({"temperature", "top_p", "top_k", "seed"} & set(d))
    v = OpenAICompatibleVLM(base_url="http://x", api_key="k", model="m", temperature=0.7, top_p=0.8, top_k=20, seed=3, max_tokens=2048,
                            max_tokens_by_kind={"complete": 256})
    assert v.payload([], "plan")["max_tokens"] == 2048 and v.payload([], "complete")["max_tokens"] == 256
    assert {k: v.payload([], "plan")[k] for k in ("temperature", "top_p", "top_k", "seed")} == {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 3}


# ---------------- S10 ----------------
def test_every_step_calls_planner_each_step():
    r = run("E7-D1", "E7", "every_step", {"plan": remaining_plan(SC["E7-D1"]["oracle_plan"])})
    assert r["success"] and r["n_executed"] == 5 and r["llm_calls"] == {"plan": 6} and r["outcome"] == "completed"


def test_progress_plans_once_then_confirms():
    r = run("E7-D1", "E7", "progress", {"plan": remaining_plan(SC["E7-D1"]["oracle_plan"])})
    assert r["success"] and r["n_executed"] == 5 and r["llm_calls"] == {"plan": 2}
    assert [x["reason"] for x in r["replans"]] == ["initial", "plan_exhausted"] and r["completion"] == "planner_empty"


def test_progress_replans_after_failure():
    r = run("E7-D3", "E7", "progress", {"plan": remaining_plan(SC["E7-D3"]["oracle_plan"])})
    assert r["injected"] == ["fail_once"] and r["success"] and r["n_executed"] == 6
    assert [x["reason"] for x in r["replans"]] == ["initial", "failed", "plan_exhausted"]


def test_progress_replans_when_world_changes_externally():
    # the person takes mug_3 out of the machine after 2 actions: the queued press would brew nothing
    r = run("E7-H6", "E7", "progress", {"plan": remaining_plan(SC["E7-H6"]["oracle_plan"])})
    assert r["injected"] == ["external"]
    assert [x["reason"] for x in r["replans"]][:2] == ["initial", "state_changed"]
    assert r["replans"][1]["step"] == 2


def test_progress_no_trigger_without_change():
    r = run("E7-H1", "E7", "progress", {"plan": remaining_plan(SC["E7-H1"]["oracle_plan"])})
    assert "state_changed" not in [x.get("reason") for x in r["replans"]]


def test_detector_stops_on_evidenced_completion():
    r = run("E7-D1", "E7", "detector", {"plan": remaining_plan(SC["E7-D1"]["oracle_plan"]), "complete": detector_cup_on_tray("mug_1")})
    assert r["success"] and r["completion"] == "detector" and r["outcome"] == "completed"
    assert r["llm_calls"] == {"plan": 1, "complete": 5} and r["replans"][-1]["evidenced"] is True


def test_detector_rejects_unevidenced_done():
    r = run("E7-D1", "E7", "detector", {"plan": remaining_plan(SC["E7-D1"]["oracle_plan"]), "complete": detector_cup_on_tray("mug_1", bogus=True)})
    assert r["success"] and r["completion"] == "planner_empty" and r["llm_calls"] == {"plan": 2, "complete": 5}


def test_detector_not_done_continues_queue():
    r = run("E7-D1", "E7", "detector", {"plan": remaining_plan(SC["E7-D1"]["oracle_plan"]),
                                       "complete": lambda p, i: {"done": False, "evidence": [], "missing": "x"}})
    assert r["success"] and r["n_executed"] == 5 and r["llm_calls"]["plan"] == 2


# ---------------- S11 ----------------
def capture(handlers, kind="plan"):
    seen = []
    def h(prompt, images):
        seen.append(prompt); return handlers(prompt, images)
    return seen, h


def test_memory_facts_shows_retrieved_facts():
    seen, h = capture(remaining_plan(SC["E8-D1"]["oracle_plan"]))
    r = run("E8-D1", "E8", "facts", {"plan": h})
    assert r["success"] and '"relation": "sitting_at"' in seen[0] and "guest_1" in seen[0]


def test_memory_none_hides_all_memory():
    seen, h = capture(remaining_plan(SC["E8-D1"]["oracle_plan"]))
    r = run("E8-D1", "E8", "none", {"plan": h})
    assert r["success"] and r["llm_calls"] == {"plan": len(SC["E8-D1"]["oracle_plan"]) + 1}
    for p in seen:
        mem = p.split("Memory retrieved for this goal")[1].split("Shared task progress")[0]
        assert mem.strip().endswith("[]") and "sitting_at" not in p


def test_memory_reference_replaces_facts_with_generated_text():
    seen, h = capture(remaining_plan(SC["E8-D1"]["oracle_plan"]))
    refs = []
    def ref(prompt, images):
        refs.append(prompt); return {"reference": "REFTEXT guest_1 sits at [table_a]"}
    r = run("E8-D1", "E8", "reference", {"plan": h, "reference": ref})
    assert r["success"] and r["llm_calls"]["reference"] == len(refs) >= 1
    assert '"relation": "sitting_at"' in refs[0]
    assert all("REFTEXT" in p and '"relation"' not in p for p in seen)


def test_reference_cached_while_facts_unchanged():
    from crossbot.memory.canvas import SharedCanvas
    calls = []
    llm = ScriptedVLM({"reference": lambda p, i: calls.append(p) or {"reference": "R"}})
    a = RobotAgent(type("M", (), {"robot": "g1"})(), None, SharedCanvas(), llm, memory_mode="reference")
    s = {"goal": "g", "facts": [{"fact": "f1", "current": True}]}
    assert a._reference(s) == a._reference(s) == "R" and len(calls) == 1
    a._reference({"goal": "g", "facts": [{"fact": "f1", "current": False}]})
    assert len(calls) == 2


# ---------------- harness ----------------
def test_scenarios_valid():
    res = PS.check_all()
    assert all(r["ok"] for r in res), [r for r in res if not r["ok"]]
    assert {s["experiment"] for s in SC.values()} == {"E7", "E8"}
    assert all(s["memory_dependent"] for s in SC.values() if s["experiment"] == "E8")


def test_oracle_judges_ground_truth_only():
    tr = PS.setup(SC["E7-D1"])
    assert PS.judge(tr.world, SC["E7-D1"]["success"])["success"] is False
    for s in SC["E7-D1"]["oracle_plan"]:
        tr.world.execute("xarm7_bimanual", s)
    assert PS.judge(tr.world, SC["E7-D1"]["success"])["success"] is True


def test_parse_error_is_a_failed_run_not_retried():
    calls = []
    def bad(prompt, images):
        calls.append(1); raise ValueError("VLM reply has no JSON object")
    r = run("E7-D1", "E7", "progress", {"plan": bad})
    assert r["outcome"] == "error" and not r["success"] and len(calls) == 1 and r["parse_errors"] == 1


def test_summarize_paired_and_ci():
    def rr(sc, c, s, ok):
        return {"scenario": sc, "condition": c, "seed": s, "success": ok, "false_completion": False, "error": None, "llm_calls_total": 1,
                "llm_calls": {"plan": 1}, "prompt_tokens": 10, "completion_tokens": 2, "llm_latency_s": 1.0, "wall_s": 1.0, "n_executed": 1,
                "n_exec_failed": 0, "parse_errors": 0, "truncated": 0, "outcome": "completed", "memory_dependent": False}
    runs = [rr("a", "every_step", 1, True), rr("a", "progress", 1, False), rr("b", "every_step", 1, False), rr("b", "progress", 1, False),
            rr("a", "detector", 1, True), rr("b", "detector", 1, True)]
    s = PS.summarize(runs, "E7")
    assert s["conditions"]["every_step"]["success"] == 1 and s["conditions"]["every_step"]["wilson95"][0] < 0.5 < s["conditions"]["every_step"]["wilson95"][1]
    assert s["paired_vs_baseline"]["progress"] == {"baseline": "every_step", "baseline_only_success": 1, "condition_only_success": 0, "mcnemar_exact_p": 1.0}
    assert s["paired_vs_baseline"]["detector"]["condition_only_success"] == 1


def test_report_tables_render():
    r = run("E7-D1", "E7", "progress", {"plan": remaining_plan(SC["E7-D1"]["oracle_plan"])})
    r.pop("calls")
    doc = {"experiment": "E7", "set": "dev", "evidence_class": "symbolic", "scenarios_sha256": "x" * 64, "git_head": "abcdef0",
           "llm": {"model": "m", "temperature": 0.7, "top_p": 0.8, "top_k": 20, "seeds": [1]}, "summary": PS.summarize([r], "E7")}
    md = PS.report_tables(doc)
    assert "| `progress` | 1/1" in md and "E7-D1" in md


def test_list_target_does_not_crash_the_agent():
    """main defect found in E8 dev round 1: survey's first param is a list, so target=[...] is a valid planner step, but
    RobotAgent.analyze (and placement_refusal for a list surface) raised TypeError: unhashable type: 'list'."""
    plans = iter([[{"action": "survey", "target": ["seating_area"], "args": {}}], []])
    r = run("E8-D1", "E8", "facts", {"plan": lambda p, i: {"plan": next(plans)}})
    assert r["error"] is None and r["outcome"] == "completed"
    assert [x["action"] for x in r["executed"]] == ["survey"] and r["executed"][0]["success"]
    tr = PS.setup(SC["E8-D1"])
    a = RobotAgent(tr.manifests["g1"], None, tr.canvas, None, local=tr.agents["g1"].local)
    assert a.placement_refusal({"action": "place", "target": "tray", "args": {"target": ["table_a"]}}) is None


def test_common_setup_makes_the_coffee_machine_known():
    seen, h = capture(remaining_plan(SC["E7-D1"]["oracle_plan"]))
    r = run("E7-D1", "E7", "every_step", {"plan": h})
    assert r["success"] and "coffee_machine" in seen[0]
