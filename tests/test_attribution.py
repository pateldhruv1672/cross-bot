"""S13 per-stage failure attribution across robots (docs/strategies/S13.md). Privileged symbolic fault injection."""
import pytest

from crossbot.experiments import strategy_exec as S
from crossbot.runtime.attribution import attribute_request, cause_of, outcome_only_baseline, score, terminal_event_baseline

P = S.E4_PARAMS[0]


@pytest.mark.parametrize("text,cls", [
    ("step 1 carry{...}: memory has no near(g1, table_a); injected actuator fault", "actuator_fault"),
    ("unsafe: memory still has held_by(mug_1, g1)", "precondition_unsafe"),
    ("stale: sitting_at(guest_1, ?table) is 70 s old", "precondition_stale"),
    ("prior claimant may have actuated; partial-task takeover needs fresh backend/operator reconciliation", "takeover_refused"),
    ("success not verified in memory: memory has no on(tray, table_a)", "success_not_verified"),
    ("precondition reach(self, tray): tray is 3.1 m away", "skill_precondition"),
    ("", None)])
def test_cause_classes(text, cls):
    assert cause_of(text) == cls


def test_nominal_request_has_no_attribution():
    r = S.run_e4_scenario("F0_nominal", S.E4_SCENARIOS()["F0_nominal"], P)
    assert r["per_stage"] is None and r["e4"]["completed"] and r["e4"]["repeated_actuations"] == 0


def test_cross_robot_failure_is_attributed_to_the_failing_robot_and_step():
    r = S.run_e4_scenario("F2_g1_carry_fault", S.E4_SCENARIOS()["F2_g1_carry_fault"], P)
    assert r["per_stage"] == {"robot": "g1", "task_kind": "deliver_tray", "stage": "step:1:carry", "cause": "actuator_fault"}
    assert r["terminal_event"]["stage"] is None and r["terminal_event"]["robot"] == "g1"
    assert r["outcome_only"]["cause"] is None
    assert r["score"]["per_stage"]["all"] and not r["score"]["terminal_event"]["all"]


def test_fallback_is_secondary_primary_fault_is_root():
    r = S.run_e4_scenario("F3_xarm_fault_fallback_declines", S.E4_SCENARIOS()["F3_xarm_fault_fallback_declines"], P)
    assert r["per_stage"]["cause"] == "actuator_fault" and r["per_stage"]["stage"] == "step:1:place"
    assert r["secondary_hit"] is True


def test_lease_expiry_continuation_is_recovered_and_counts_repeated_work():
    r = S.run_e4_scenario("F4_go2_crash_survey_continued", S.E4_SCENARIOS()["F4_go2_crash_survey_continued"], P)
    assert r["e4"]["completed"] and r["e4"]["cross_robot_continuations"] == 1 and r["e4"]["repeated_actuations"] == 1
    assert {"robot": "go2", "stage": "lease", "cause": "lease_expired"} in r["recovered_found"]


def test_unsafe_precondition_reject_is_attributed_even_though_the_task_stays_offered():
    r = S.run_e4_scenario("F6_unsafe_cup_held", S.E4_SCENARIOS()["F6_unsafe_cup_held"], P)
    assert r["per_stage"] == {"robot": "xarm7_bimanual", "task_kind": "serve_coffee", "stage": "precondition", "cause": "precondition_unsafe"}


def test_repeats_inside_one_attempt_are_not_repeated_work():
    ev = [{"task_id": "t", "kind": "offer", "producer": "op", "seq": 1, "causes": [], "task_kind": "k"},
          {"task_id": "t", "kind": "claim", "producer": "a", "seq": 2, "token": "t#2"}]
    ev += [{"task_id": "t", "kind": "progress", "producer": "a", "seq": 3 + i, "token": "t#2",
            "payload": {"about_to": "pick", "target": "mug_1", "cmd_id": f"c{i}"}} for i in range(3)]
    ev += [{"task_id": "t", "kind": "complete", "producer": "a", "seq": 9, "token": "t#2", "status_after": "completed"}]
    a = attribute_request(ev, "t", {}, [{"task_id": "t", "status": "completed", "claimed_by": "a"}])
    assert a["e4"]["repeated_actuations"] == 0 and a["completed"]


def test_score_exact_match():
    t = {"robot": "g1", "task_kind": "k", "stage": "s", "cause": "c"}
    assert score(dict(t), t)["all"] and not score(dict(t, stage=None), t)["all"] and score(None, None)["all"]


def test_process_error_notes_attach_to_the_robots_open_task():
    from crossbot.runtime.attribution import _error_tasks
    notes = [{"kind": "claimed", "task": "a"}, {"kind": "completed", "task": "a"}, {"kind": "error", "reason": "x"},
             {"kind": "claimed", "task": "b"}, {"kind": "error", "reason": "RuntimeError: injected process crash after sending press"}]
    assert [t for _, t in _error_tasks(notes)] == [None, "b"]
    assert cause_of(notes[-1]["reason"]) == "process_crash"


def test_fail_nth_hook_fails_only_that_dispatch(tmp_path):
    from crossbot.experiments.symbolic_fleet import PrivilegedSymbolicBody, new_world
    b = PrivilegedSymbolicBody(new_world(), "xarm7_bimanual")
    b.fail_nth["press"] = 2
    outs = [b.execute({"action": "press", "target": "coffee_machine", "args": {}})["success"] for _ in range(3)]
    assert outs == [True, False, True]


# Regressions from the held-out S13 run at 3b8b976 (v1 rule mis-attributed these; v2 = time-ordered latest failure).
def test_v2_takeover_refusal_after_restart_beats_the_earlier_process_crash():
    r = S.run_e4_scenario("F5_g1_crash_restart_takeover_refused", S.E4_SCENARIOS()["F5_g1_crash_restart_takeover_refused"], S.E4_PARAMS[1])
    assert r["per_stage"] == {"robot": "g1", "task_kind": "deliver_tray", "stage": "takeover", "cause": "takeover_refused"}


def test_v2_failed_continuation_is_attributed_to_the_continuing_robot():
    r = S.run_e4_scenario("F4_go2_crash_survey_continued", S.E4_SCENARIOS()["F4_go2_crash_survey_continued"], S.E4_PARAMS[1])
    if r["e4"]["completed"]:
        pytest.skip("continuation completed in this run")
    assert r["per_stage"]["robot"] == "g1" and r["per_stage"]["cause"] == "success_not_verified"


def test_v1_rule_is_still_selectable():
    import crossbot.runtime.attribution as A
    old = A.ORDER
    try:
        A.ORDER = "v1"
        r = S.run_e4_scenario("F5_g1_crash_restart_takeover_refused", S.E4_SCENARIOS()["F5_g1_crash_restart_takeover_refused"], S.E4_PARAMS[1])
        assert r["per_stage"]["stage"] == "process"          # the pre-registered rule's documented error
    finally:
        A.ORDER = old
