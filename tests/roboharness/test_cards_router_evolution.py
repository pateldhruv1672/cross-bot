from pathlib import Path
import numpy as np
import pytest
from crossbot.roboharness.cards import CardError, load_card, load_cards, validate
from crossbot.roboharness.evolution import DirectionalTuner
from crossbot.roboharness.routing_code import RoutingCode, RoutingCodeError, compile_route

ROOT = Path(__file__).resolve().parents[2]
CARDS = sorted((ROOT / "configs/roboharness/cards").rglob("*.yaml"))


@pytest.mark.parametrize("p", CARDS, ids=[c.stem for c in CARDS])
def test_shipped_cards_validate(p):
    c = load_card(p)
    assert c.name and c.impl["class"].startswith("crossbot.roboharness.policies.")


def test_card_validation_errors():
    with pytest.raises(CardError):
        validate({"name": "x"})
    good = load_card(ROOT / "configs/roboharness/cards/coffee/scripted_expert_v3.yaml").data
    bad = dict(good, exposed_params={"p": {"grid": [1, 2], "value": 3}})
    with pytest.raises(CardError):
        validate(bad)


def test_card_record_and_capability():
    c = load_card(ROOT / "configs/roboharness/cards/coffee/act.yaml")
    t = c.subtasks[0]
    assert c.can(t) and not c.can("fly")
    c.record(t, True, {"scene": "s1"}); c.record(t, False)
    assert c.stats(t) == {"attempts": 2, "successes": 1}


def _ctx(**ev):
    return {"subtask": "a", "candidates": ["p", "q"], "planned": None, "evidence": ev,
            "stats": {"p": {"attempts": 10, "successes": 9}, "q": {"attempts": 10, "successes": 1}}}


def test_default_routing_prefers_reliable_supported_policy():
    r = RoutingCode()
    assert r(_ctx()) == "p"
    ev = {"q": {"state_compatibility": {"available": True, "in_support": True}, "visual_context": {"available": True, "topk_mean": 0.9}}}
    ctx = _ctx(**ev); ctx["stats"] = {"p": {"attempts": 0, "successes": 0}, "q": {"attempts": 0, "successes": 0}}
    assert r(ctx) == "q"


def test_routing_code_sandbox_and_revert():
    with pytest.raises(RoutingCodeError):
        compile_route("import os\ndef route(ctx):\n    return None")
    with pytest.raises(RoutingCodeError):
        compile_route("def route(ctx):\n    return ctx.__class__")
    r = RoutingCode()
    with pytest.raises(RoutingCodeError):
        r.replace("def route(ctx):\n    return 'zzz'", [_ctx()])
    v = r.replace("def route(ctx):\n    return ctx['candidates'][-1]", [_ctx()])
    assert v == 1 and r(_ctx()) == "q"
    r.revert()
    assert r(_ctx()) == "p" and r.history[-1]["status"] == "reverted"


def test_directional_tuner_moves_one_grid_step_and_clamps():
    t = DirectionalTuner({"k": [1, 2, 4]}, {"k": 2})
    assert t.apply("k", "increase") == (2, 4)
    assert t.apply("k", "increase") == (4, 4)
    assert t.apply("k", "retain") == (4, 4)
    assert t.apply("k", "decrease") == (4, 2)
    assert DirectionalTuner({"k": [0.1, 0.5]}, {"k": 0.45}).values["k"] == 0.5
