"""Unit tests of the team runner logic with symbolic bodies (no simulator). Run: python -m pytest tools/eval/concurrent -q"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import pytest
from team_core import W0Rules, run_episode
from symbolic_body import SymbolicBody, world_from_layout

EP = {"seed": 70000, "orders": [{"k": 0, "arrive_s": 0.0, "table": "table_c", "cup_scene_index": 700000},
                                 {"k": 1, "arrive_s": 54.508, "table": "table_b", "cup_scene_index": 700001},
                                 {"k": 2, "arrive_s": 103.63, "table": "table_c", "cup_scene_index": 700002},
                                 {"k": 3, "arrive_s": 156.774, "table": "table_c", "cup_scene_index": 700003}]}


def bodies(pred, fail=()):
    return {r: SymbolicBody(r, pred, fail=fail) for r in ("xarm", "g1", "go2")}


@pytest.mark.parametrize("policy", ["P0", "P1", "P4"])
def test_all_orders_delivered_no_double_claims(policy):
    pred = W0Rules()
    s, M, log = run_episode(EP, bodies(pred), policy=policy, predictor=pred, world=world_from_layout(), cap_s=3600)
    assert s["delivered"] == 4, s
    assert s["double_claims"] == 0 and s["double_holds"] == 0, s


def test_fixed_roles_keep_g1_off_checks():
    pred = W0Rules()
    s, M, log = run_episode(EP, bodies(pred), policy="P1", predictor=pred, world=world_from_layout(), cap_s=3600)
    checks = [e for e in M.ev if e.get("kind") == "decision" and e["task"].startswith("check:")]
    assert checks and all(e["robot"] == "go2" for e in checks)


def test_failed_task_is_recorded_not_delivered():
    pred = W0Rules()
    s, M, log = run_episode(EP, bodies(pred, fail=("tray_load",)), policy="P0", predictor=pred, world=world_from_layout(), cap_s=600)
    assert s["delivered"] == 0 and any(e.get("kind") == "failed" for e in M.ev)
