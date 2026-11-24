import numpy as np
import pytest
from crossbot.roboharness.agent import ScriptedAgent, extract_json
from crossbot.roboharness.bridge import MemoryBridge
from crossbot.roboharness.cards import PolicyCard
from crossbot.roboharness.encoders import FakeEncoders, make_encoders
from crossbot.roboharness.memory import ExecutionLog
from crossbot.roboharness.motion import LinearJointPlanner
from crossbot.roboharness.orchestrator import RoboHarness
from crossbot.roboharness.policies import FakePolicy
from rh_fakes import FakeEnv, make_bank


def _card(name, subtasks=("*",)):
    return PolicyCard({"name": name, "family": "other", "description": name, "interface": {}, "capabilities": {"subtasks": list(subtasks)},
                       "assumptions": [], "constraints": [], "training_tasks": [], "impl": {"class": "FakePolicy"}})


class AttemptMacro(FakePolicy):
    def execute(self, env, subtask, plan_step):
        env.attempts[subtask] = env.attempts.get(subtask, 0) + 1
        return {"ok": subtask in self.kw.get("succeeds", ()), "steps": 2}


def _harness(tmp_path, env, succeeds_a, succeeds_b, evolution=None):
    enc = FakeEncoders(16); log = ExecutionLog(tmp_path / "h.jsonl")
    cards = {"a": _card("a"), "b": _card("b")}
    pols = {"a": AttemptMacro(cards["a"], succeeds=succeeds_a), "b": AttemptMacro(cards["b"], succeeds=succeeds_b)}
    subs = [v["subtask"] for v in env.subtasks()]
    banks = {"a": make_bank("a", subs, enc, 2, 15), "b": make_bank("b", subs, enc, 2, 15, seed=1)}
    br = MemoryBridge({"k_vis": 4, "segment_radius": 8, "candidates_per_round": 16}, env.layout, env.state_fn())
    cfg = {"run": {"use_agent_routing": False}, "evolution": evolution or {"enabled": False}}
    return RoboHarness(cfg, env, cards, pols, banks, enc, ScriptedAgent(log), br, LinearJointPlanner(0.05), log, run_dir=tmp_path)


def test_episode_success_with_bridges_and_memory_update(tmp_path):
    env = FakeEnv(["reach", "press"])
    h = _harness(tmp_path, env, {"reach", "press"}, set())
    # routing must prefer a: without stats the choice hinged on a 0.003 score margin (state-compatibility of the fake
    # banks), which flips between numpy 2.2 and 2.4 (b chosen first, two failures, reroute -> 4 stages)
    h.cards["a"].data["execution_stats"] = {"reach": {"attempts": 10, "successes": 9}, "press": {"attempts": 10, "successes": 9}}
    n0 = len(h.banks["a"]) + len(h.banks["b"])
    r = h.run_episode({"id": "e1", "task": "t"})
    assert r["success"] and r["progress_score"] == 1.0 and r["n_stages"] == 2
    assert r["stages"][0]["bridge"] is None and r["stages"][1]["bridge"] is not None      # bridge only at a transition
    kinds = [e["kind"] for e in h.log.entries]
    for k in ("episode_start", "plan", "route", "bridge", "stage_result", "decision", "episode_end"):
        assert k in kinds


def test_retry_then_reroute_to_alternative(tmp_path):
    env = FakeEnv(["reach"])
    h = _harness(tmp_path, env, set(), {"reach"})       # a always fails, b succeeds
    h.cards["a"].data["execution_stats"] = {"reach": {"attempts": 10, "successes": 9}}   # routing prefers a first
    r = h.run_episode({"id": "e1", "task": "t"})
    pols = [s["policy"] for s in r["stages"]]
    assert pols[0] == "a" and pols[-1] == "b" and r["success"]
    assert h.cards["a"].stats("reach")["attempts"] >= 2


def test_evolution_proposes_and_validates(tmp_path):
    env = FakeEnv(["reach"])
    h = _harness(tmp_path, env, set(), set(), evolution={"enabled": True, "persistent_failures": 2, "validation_window": 2})
    th0 = h.bridge.cfg["theta_init"]
    for i in range(4):
        h.run_episode({"id": f"e{i}", "task": "t"})
    props = h.log.query(kinds=["evolution_proposal"])
    vals = h.log.query(kinds=["evolution_validation"])
    assert props and props[0]["changes"]
    assert vals and vals[0]["retained"] in (True, False)
    assert vals[0]["rate_after"] == 0.0 and vals[0]["baseline"] == 0.0 and vals[0]["retained"] is True   # not worse -> retained


def test_extract_json_takes_last_object():
    assert extract_json('thinking {"a": 1} answer: {"policy": "b", "why": "x"}') == {"policy": "b", "why": "x"}
    nested = 'ok {"subtasks": [{"subtask": "a", "policy": "p"}, {"subtask": "b {x}", "policy": "q"}]}'
    assert extract_json(nested)["subtasks"][1]["subtask"] == "b {x}"


def test_fake_encoders_require_explicit_opt_in():
    with pytest.raises(ValueError):
        make_encoders({"fake": True})
    assert make_encoders({"fake": True, "allow_fake": True}).fake


def test_team_mode_first_come_claims(tmp_path):
    pytest.importorskip("crossbot.memory.events")
    from crossbot.roboharness.team import TeamMember, TeamRunner
    hs = []
    for i in range(2):
        env = FakeEnv(["reach"]); d = tmp_path / f"r{i}"; d.mkdir()
        hs.append(_harness(d, env, {"reach"}, {"reach"}))
    members = [TeamMember("robot_a", ["arm"], hs[0]), TeamMember("robot_b", ["arm"], hs[1])]
    tr = TeamRunner(members, poll_s=0.0)
    ids = [tr.offer("reach_task", ["arm"]) for _ in range(4)]
    out = tr.run(until_tasks=4, threaded=False)
    assert out["tasks_done"] == 4 and out["tasks_succeeded"] == 4
    assert sorted(r["task"] for r in out["rows"]) == sorted(ids)            # each task executed exactly once
    assert set(out["per_robot"]) == {"robot_a", "robot_b"}
    st = {t["id"]: t["status"] for t in tr.log.tasks()}
    assert all(s in ("completed", "done", "complete") for s in st.values()), st
