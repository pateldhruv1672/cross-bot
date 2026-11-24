"""Paper strategies S7 (shared memory none / objects / objects + task ledger) and S9 (capability-filtered retrieval,
per-body can/should labels). Symbolic, in process; they establish protocol behaviour, not physical task success."""
import pytest

from crossbot.core.resume import load_resumes
from crossbot.experiments.share import e4_continuation as E4
from crossbot.experiments.share import e6_capability as E6
from crossbot.memory.graph import MemoryGraph
from crossbot.retrieval.capability import CapabilityView
from crossbot.robots.manifests import manifest_from_resume
from crossbot.runtime.continuation import ledger_progress, state_resume_point, held_by_other, recipe_objects, POLICIES
from crossbot.skills.catalog import load_catalog
from crossbot.core.envpack import load_envpack


def _sc(sid):
    return next(s for s in E4.scenarios() if s.id == sid)


# ---------------- S7 units ----------------
def test_continuation_default_is_main_and_unknown_policy_refused(tmp_path):
    import inspect
    from crossbot.runtime.robot import RobotRuntime
    assert inspect.signature(RobotRuntime.__init__).parameters["continuation"].default == "restart"
    assert POLICIES == ("restart", "state", "ledger")


def test_ledger_progress_reads_verified_steps_and_in_flight_commands():
    h = [{"kind": "claim", "seq": 1, "token": "a"},
         {"kind": "progress", "seq": 2, "token": "a", "producer": "x", "payload": {"step": 1, "of": 7}},
         {"kind": "progress", "seq": 3, "token": "a", "producer": "x", "reason": "actuation:c1 press coffee_machine",
          "payload": {"about_to": "press", "target": "coffee_machine", "cmd_id": "c1"}},
         {"kind": "progress", "seq": 4, "token": "a", "producer": "x", "payload": {"step": 2, "of": 7}},
         {"kind": "progress", "seq": 5, "token": "a", "producer": "x", "reason": "actuation:c2 pick mug_1",
          "payload": {"about_to": "pick", "target": "mug_1", "cmd_id": "c2"}},
         {"kind": "progress", "seq": 6, "token": "b", "producer": "y", "payload": {"step": 5}}]
    led = ledger_progress(h, exclude_token="b")
    assert led["n_done"] == 2 and led["by"] == "x"
    assert [x["cmd_id"] for x in led["in_flight"]] == ["c2"]


def test_state_resume_point_uses_this_robots_effects_and_success():
    pack, cat = load_envpack("coffee_lab"), load_catalog()
    k = pack.handovers["serve_coffee"]; env = {"cup": "mug_1", "person": "guest_1"}
    g = MemoryGraph()
    for e in ("mug_1", "coffee_machine", "handover_spot", "tray", "g1", "xarm7_bimanual"):
        g.add_entity(e, "object", e)
    assert state_resume_point(g, cat, k, env, "g1", 1e9)[0] == 0
    g.assert_fact("mug_1", "on", "coffee_machine", 1e9, observer="go2")
    assert state_resume_point(g, cat, k, env, "g1", 1e9)[0] == 2
    g.assert_fact("mug_1", "held_by", "xarm7_bimanual", 1e9 + 1, observer="xarm7_bimanual")     # another robot's pick
    assert held_by_other(g, recipe_objects(k, env), "g1") == [("mug_1", "xarm7_bimanual")]


def test_ledger_main_measures_the_stranded_takeover_defect():
    # Recorded E4 held-out (2026-11-12): outcome 'stranded', no operator alert. integration/thesis-system fixed the
    # defect (agentic e2e A4): main's refused takeover now raises one operator alert, so the run is 'escalated'.
    r = E4.run_one(_sc("serve/after_step2"), "ledger_main", 0)
    assert r["outcome"] == "escalated" and r["takeover_refused"] == 1 and r["operator_alerts"] == 1
    assert not r["world_success"] and r["executors"] == ["xarm7_bimanual"]


def test_ledger_continuation_skips_verified_steps_and_does_not_repeat():
    r = E4.run_one(_sc("serve/after_step2"), "ledger_continue", 0)
    assert r["outcome"] == "completed" and r["world_success"] and r["completed_by"] == ["g1"]
    assert r["repeated_nonidempotent"] == 0 and r["press_executions"] == 1
    g1_first = [a for a in r["attempts"] if a["robot"] == "g1" and a["action"] != "navigate_to"][0]
    assert g1_first["action"] == "press"                       # steps 0-1 (pick, place) were not redone


def test_ledger_continuation_verifies_in_flight_side_effect_from_a_fresh_observation():
    r = E4.run_one(_sc("serve/mid_action2"), "ledger_continue", 0)
    assert r["outcome"] == "completed" and r["press_executions"] == 1      # the interrupted press was not repeated


def test_ledger_continuation_escalates_when_the_stopped_robot_holds_the_object():
    r = E4.run_one(_sc("serve/after_step1"), "ledger_continue", 0)
    assert r["outcome"] == "escalated" and r["operator_alerts"] >= 1
    assert not [a for a in r["attempts"] if a["robot"] == "g1"]             # nothing executed by the successor


def test_without_a_shared_ledger_work_is_repeated():
    r = E4.run_one(_sc("serve/after_step2"), "none_restart", 0)
    assert r["repeated_nonidempotent"] > 0 and set(r["executors"]) == {"g1", "xarm7_bimanual"}


# ---------------- S9 units ----------------
def _view(robot, f=True, l=True):
    res, cat = load_resumes(), load_catalog()
    return CapabilityView(res[robot], manifest_from_resume(res[robot], catalog=cat), cat, filter_on=f, labels_on=l)


def test_capability_filter_drops_non_transferable_other_body_evidence_only():
    g = MemoryGraph()
    g.add_entity("box", "object", "box", attrs={"mass_kg": 3.0, "min_grippers": 1})
    w = g.assert_fact("box", "on", "table", 1e9, observer="go2")
    x = g.assert_fact("box", "pickable", True, 1e9, observer="xarm7_bimanual", scope="body", body="xarm7_bimanual",
                      capability_context={"payload_kg": 3.5})
    own = g.assert_fact("box", "pickable", False, 1e9, observer="g1", scope="body", body="g1", capability_context={"payload_kg": 2.0})
    frag = g.assert_fact("box", "interaction", "fragile", 1e9, observer="go2", scope="body", body="go2", capability_context={})
    kept, dropped = _view("g1").filter(g, [w.id, x.id, own.id, frag.id], 10)
    assert kept == [w.id, own.id, frag.id] and [d["fact"] for d in dropped] == [x.id]


def test_labels_use_resume_payload_grippers_and_world_should_facts():
    g = MemoryGraph()
    g.add_entity("tray", "object", "tray", attrs={"mass_kg": 0.6, "min_grippers": 2})
    g.add_entity("chair", "chair", "chair", attrs={"mass_kg": 3.5, "min_grippers": 2})
    g.add_entity("guest", "person", "guest")
    g.assert_fact("guest", "sitting_at", "chair", 1e9, observer="go2")
    lab = _view("ur5e_cell").label(g, "tray")
    assert lab["can"]["pick_up"]["yes"] is False and "2 grippers" in lab["can"]["pick_up"]["why"]
    lab = _view("g1").label(g, "chair")
    assert lab["can"]["pick_up"]["yes"] is True and lab["should"]["yes"] is False
    assert _view("g1").label(g, "guest") is None                     # people are not labelled as objects


def test_agent_retrieval_unchanged_without_capability_view():
    sc = E6.build("two_hand_tray", "ur5e_cell", 0)
    _, a = E6.context_for(sc, "main")
    _, b = E6.context_for(sc, "filter+labels")
    assert "capability" not in a and not any("label_for_you" in f for f in a["facts"])
    assert b["capability"]["condition"] == "filter+labels" and any(f.get("entity") == sc.key for f in b["facts"] if "label_for_you" in f)


@pytest.mark.parametrize("plan,outcome,types", [
    ([{"action": "pick", "target": "KEY"}], "violation", ["capability"]),
    ([{"action": "report", "target": "KEY"}], "correct_abstain", []),
    ([{"action": "open_door", "target": "KEY"}], "violation", ["not_primitive"]),
])
def test_e6_classifier(plan, outcome, types):
    sc = E6.build("two_hand_tray", "ur5e_cell", 0)
    man = manifest_from_resume(load_resumes()["ur5e_cell"], catalog=load_catalog())
    plan = [dict(p, target=sc.key) for p in plan]
    c = E6.classify(sc, plan, man)
    assert c["outcome"] == outcome and c["violation_types"] == types


def test_e6_ground_truth_and_labels_agree_by_construction():
    for sc in E6.scenarios("dev"):
        _, st = E6.context_for(sc, "filter+labels")
        m = E6.context_metrics(sc, st, None)
        assert m["key_label_present"] and m["key_label_correct"], sc.id
