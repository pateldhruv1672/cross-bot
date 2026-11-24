"""S12 code-agent executive vs fixed primitives (docs/strategies/S12.md). Privileged symbolic world only; ScriptedVLM."""
import json, tempfile
import pytest

from crossbot.experiments import strategy_exec as S
from crossbot.experiments.symbolic_fleet import build_fleet
from crossbot.fallback.executive import EXECUTIVES, KDLoopMemory, MeteredVLM, failure_class, goal_text, program_hash
from crossbot.fallback.robots.symbolic_skills import api_class_for, atom_status, privileged_problem
from crossbot.runtime.executive import ExecutiveRuntime
from crossbot.vlm import ScriptedVLM

X = "xarm7_bimanual"
SERVE = "pick(params['cup'])\nplace(params['cup'], 'coffee_machine')\npress('coffee_machine')\npick(params['cup'])\nplace(params['cup'], 'tray')"
SIM = {"mode": "simulation", "fallback_execution": True}


def scripted(*codes):
    codes = list(codes)
    state = {"i": 0}

    def h(prompt, images):
        c = codes[min(state["i"], len(codes) - 1)]; state["i"] += 1
        return {"code": c}
    return MeteredVLM(ScriptedVLM({"exec_ui": h}), temperature=0.0, seed=7)


def fleet(tmp_path, executive="code_agent", vlm=None, robot=X, kd=None, robots=(X,), pack=None):
    per = {} if executive == "fixed_primitives" else {robot: {"executive": executive, "exec_vlm": vlm, "kdloop_dir": kd or str(tmp_path / "kd")}}
    return build_fleet(tmp_path / "st", robots=robots, runtime_cls=ExecutiveRuntime, per_robot_kw=per, contract_extra=SIM, pack=pack)


def run(f, kind="serve_coffee", params=None, n=5):
    tid = f.request(kind, params or {})
    f.spin(lambda: f.log.get(tid)["status"] in ("completed", "failed", "rejected"), n=n)
    return tid, f.log.get(tid)


def test_executives_listed_and_default_is_main_runtime(tmp_path):
    assert EXECUTIVES == ("fixed_primitives", "code_agent", "code_agent_kdloop")
    f = fleet(tmp_path, executive="fixed_primitives")
    tid, t = run(f)
    assert t["status"] == "completed" and f.rts[X].exec_agent is None and f.rts[X].exec_results == []
    f.close()


def test_code_agent_refused_outside_privileged_symbolic_evaluation(tmp_path):
    from types import SimpleNamespace
    assert "privileged_evaluation" in privileged_problem(SimpleNamespace(execution_mode="deployment", body=None))
    phys = SimpleNamespace(body=SimpleNamespace(contract={"privileged": True, "backend_kind": "physics"}))
    assert "privileged symbolic" in privileged_problem(SimpleNamespace(execution_mode="privileged_evaluation", body=SimpleNamespace(body=phys)))
    with pytest.raises(ValueError):
        build_fleet(tmp_path / "d", robots=(X,), runtime_cls=ExecutiveRuntime, contract_extra=SIM,
                    runtime_kw={"execution_mode": "privileged_evaluation"},
                    per_robot_kw={X: {"executive": "nonsense"}})


def test_code_agent_program_runs_through_the_gate_and_memory_verifies(tmp_path):
    vlm = scripted(SERVE)
    f = fleet(tmp_path, vlm=vlm)
    tid, t = run(f, params={"cup": "mug_2"})
    assert t["status"] == "completed"
    r = f.rts[X].exec_results[-1]
    assert r["status"] == "succeeded" and r["memory_ok"] and r["budget"]["llm_calls"] == 1 and r["commands"] == 5
    intents = [c for c in f.actuation_journals()[X] if c.get("phase") == "intent" and c.get("task_id") == tid]
    assert [c["action"] for c in intents] == ["pick", "place", "press", "pick", "place"]
    assert f.w.facts.holds("mug_2", "contents", "coffee") and f.w.facts.holds("mug_2", "on", "tray")
    assert vlm.calls[0]["temperature"] == 0.0 and vlm.calls[0]["seed"] == 7 and vlm.calls[0]["phase"] == "think"
    assert "params = {'cup': 'mug_2', 'person': 'guest_1'}" in vlm.inner.calls[0]["prompt"]
    assert "recipe" not in vlm.inner.calls[0]["prompt"].lower() or "pick, place" not in vlm.inner.calls[0]["prompt"]
    f.close()


def test_program_that_misses_the_goal_fails_the_task(tmp_path):
    f = fleet(tmp_path, vlm=scripted("pick(params['cup'])\nplace(params['cup'], 'tray')"))
    tid, t = run(f)
    assert t["status"] == "failed"
    r = f.rts[X].exec_results[-1]
    assert r["status"] == "ambiguous" and not r["ok"]
    f.close()


def test_failed_primitive_after_actuation_is_not_regenerated(tmp_path):
    vlm = scripted("place(params['cup'], 'tray')", SERVE)          # place without holding: precondition fails at the world
    f = fleet(tmp_path, vlm=vlm)
    tid, t = run(f)
    assert t["status"] == "failed" and len(vlm.calls) == 1
    assert f.rts[X].exec_results[-1]["status"] == "ambiguous"
    f.close()


def test_refused_program_is_regenerated_before_anything_moves(tmp_path):
    vlm = scripted("import os", "x.y()", SERVE)
    f = fleet(tmp_path, vlm=vlm)
    tid, t = run(f)
    assert t["status"] == "completed" and len(vlm.calls) == 3
    r = f.rts[X].exec_results[-1]
    assert r["budget"]["proposals"] == 3 and r["commands"] == 5
    f.close()


def test_kdloop_reuses_distilled_program_with_zero_model_calls(tmp_path):
    kd = str(tmp_path / "kd")
    for ep, cup in enumerate(("mug_1", "mug_2")):
        vlm = scripted(SERVE)
        f = build_fleet(tmp_path / f"e{ep}", robots=(X,), runtime_cls=ExecutiveRuntime, contract_extra=SIM,
                        per_robot_kw={X: {"executive": "code_agent_kdloop", "exec_vlm": vlm, "kdloop_dir": kd}})
        tid, t = run(f, params={"cup": cup})
        assert t["status"] == "completed"
        r = f.rts[X].exec_results[-1]
        assert r["budget"]["llm_calls"] == (1 if ep == 0 else 0)
        assert r["budget"]["source"] == ("generated" if ep == 0 else "distilled")
        f.close()
    m = KDLoopMemory(kd)
    assert m.confirmed("xarm7_bimanual/serve_coffee")["program_hash"] == program_hash(SERVE)
    assert m.cov("xarm7_bimanual/serve_coffee")["confirmed"] == 2
    assert [l["verdict"] for l in m.lines("experience.jsonl")] == ["confirmed", "confirmed"]
    assert m.lines("hypotheses.jsonl") == []                       # line-deleted when resolved


def test_kdloop_critic_blocks_refuted_program_once_then_reflect_exhausts(tmp_path):
    kd = str(tmp_path / "kd")
    bad = "pick(params['cup'])\nplace(params['cup'], 'tray')"   # completes, misses contents(cup, coffee): refuted
    calls = []
    for ep in range(5):                                            # 1 refuted + 3 skipped -> exhausted -> 5th declined
        vlm = scripted(bad)
        f = build_fleet(tmp_path / f"e{ep}", robots=(X,), runtime_cls=ExecutiveRuntime, contract_extra=SIM,
                        per_robot_kw={X: {"executive": "code_agent_kdloop", "exec_vlm": vlm, "kdloop_dir": kd}})
        tid, t = run(f, params={"cup": "mug_1"})
        assert t["status"] == "failed"
        r = f.rts[X].exec_results[-1]
        calls.append((len(vlm.calls), r["status"], r["budget"]["critic_blocks"], r.get("reflect")))
        f.close()
    assert calls[0][:3] == (1, "ambiguous", 0)                     # generated, ran, refuted
    assert calls[1][:3] == (2, "failed", 2)                        # critic blocked it and the one rebuttal: skipped
    m = KDLoopMemory(kd).cov("xarm7_bimanual/serve_coffee")
    assert m["refuted"] == 1 and m["skips"] == 3
    assert calls[-1][0] == 0 and calls[-1][1] == "declined"         # exhausted: no further spending
    assert m["exhausted"]


def test_kdloop_reflect_axis3_after_three_same_class_refutations(tmp_path):
    m = KDLoopMemory(tmp_path / "kd")
    s = "r/k"
    for i in range(3):
        out = m.distill(s, f"h{i}", f"code{i}", False, "success not verified in memory: x", {"llm_calls": 1})
    assert out["reflect"].startswith("exhausted") and m.cov(s)["exhausted"]
    assert failure_class("precondition reach(self, x): far") == "precondition"


def test_go2_code_agent_not_runnable_because_its_body_contract_does_not_pass(tmp_path):
    with pytest.raises(Exception) as e:
        build_fleet(tmp_path / "g", robots=("go2",), runtime_cls=ExecutiveRuntime, contract_extra=SIM,
                    per_robot_kw={"go2": {"executive": "code_agent", "exec_vlm": scripted("survey(['lounge'])"), "kdloop_dir": str(tmp_path)}})
    assert "ambiguous_outcome_reconciliation" in str(e.value)


def test_symbolic_api_primitives_come_from_the_catalog_and_atoms_check():
    from crossbot.skills.catalog import load_catalog
    cat = load_catalog()
    cls = api_class_for("g1", cat, ["pick", "carry", "place", "navigate_to"])
    names = set(cls.__dict__) & {"pick", "carry", "place", "navigate_to", "holds", "where"}
    assert names == {"pick", "carry", "place", "navigate_to", "holds", "where"}
    facts = [{"subject": "tray", "predicate": "on", "obj": "table_a"}]
    assert atom_status(facts, "on(tray, table_a)", "g1")["holds"] and not atom_status(facts, "not on(tray, *)", "g1")["holds"]
    assert goal_text(["on($cup, $table)"], {"cup": "mug_1", "table": "t"}) == ["on(params['cup'], params['table'])"]


def test_experiment_pack_adds_goal_only_kinds_without_touching_disk():
    from crossbot.core.envpack import load_envpack
    p = S.exp_pack()
    assert all(p.handovers[k].recipe == [] for k in S.NOVEL)
    q = S.exp_pack(oracle_for="brew_to_handover")
    assert len(q.handovers["brew_to_handover"].recipe) == S.authored_lines("brew_to_handover") == 5
    assert "brew_to_handover" not in load_envpack("coffee_lab").handovers
    assert {v["split"] for v in S.NOVEL.values()} == {"dev", "heldout"}


def test_graph_diff_table_reports_bridge_only_changes():
    pytest.importorskip("app.graph_sdk")
    g = S.graphdiff_table()
    for row in g["rows"]:
        assert row["changed"] == ["bridge"] and row["added"] == [] and row["removed"] == [] and row["edges_same"]


def test_holds_maps_self_to_this_robot(tmp_path):
    prog = ("pick(params['cup'])\nif holds(params['cup'], 'held_by', 'self'):\n    place(params['cup'], 'coffee_machine')\n"
            "press('coffee_machine')\npick(params['cup'])\nplace(params['cup'], 'tray')")
    f = fleet(tmp_path, vlm=scripted(prog))
    tid, t = run(f)
    assert t["status"] == "completed"
    f.close()


def test_prompt_forbids_rebinding_params():
    from crossbot.fallback import executive as X
    import inspect
    assert "never assign them" in inspect.getsource(X.exec_prompt)
