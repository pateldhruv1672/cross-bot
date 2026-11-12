"""Runtime -> fallback parameter contract (review of #53, audit concern 3, 2026-11-12).

The runtime hands the fallback the CATALOG params of a recipe step (configs/skills/catalog.yaml via the env pack recipe,
crossbot/runtime/robot.py: catalog.canonical(step.skill), handover.subst(step.params, env)). These tests drive the REAL
CodePolicyFallback with those params - nothing adds an `arm` or renames a field - across xArm, G1 and Go2:
  * supported skills normalize and are VERIFIED from fresh fake measurements;
  * unsupported skills / inputs and missing, malformed or conflicting values DECLINE with zero model, planner and body
    calls (never a KeyError, never `ambiguous`);
  * when the catalog names no arm the instruction leaves the choice to the program and verification checks the arm that
    acted; an explicit arm is honoured.
In-process fakes only (FakeBody/FakePlanner/ActuatorGate from test_fallback.py; the runtime's SymbolicWorld fixture).
Not physics, not hardware, not an enablement test."""
import json, os

import numpy as np
import pytest

from crossbot.agent.actuation import ActuatorGate, Fence
from crossbot.core.envpack import load_envpack
from crossbot.fallback import CodePolicyFallback
from crossbot.fallback.contract import APIS, PREFER, catalog_matrix
from crossbot.fallback.robots.g1 import G1API
from crossbot.fallback.robots.go2 import Go2API
from crossbot.fallback.robots.xarm import XArmCellAPI
from crossbot.memory.events import EventLog
from crossbot.skills.catalog import load_catalog
from crossbot.tasks import handover as H
from crossbot.vlm import ScriptedVLM

import test_fallback as TF
from test_fallback import Ctx, FakeBody, FakePlanner, PressCtx, rec, start_feature

CAT = load_catalog()
PACK = load_envpack("coffee_lab")
ENV = {"cup": "mug_1", "person": "guest_1", "table": "table_3"}
EVIDENCE = os.path.join(os.path.dirname(__file__), "..", "docs", "evidence", "fallback_20261112", "param_contract_matrix.json")


def recipe_steps(kind):
    """(canonical skill, runtime params) exactly as RobotRuntime builds them for each step of a pack recipe."""
    return [(CAT.canonical(st.skill), H.subst(dict(st.params), ENV)) for st in PACK.handovers[kind].recipe]


def step(kind, skill, n=0):
    return [p for s, p in recipe_steps(kind) if s == skill][n]


def scripted(code):
    return ScriptedVLM({"cap_ui": lambda p, i: {"code": code}})


def make_cell(tmp_path, body):
    log = EventLog()
    log.offer("contract_test", "test", "operator", recipient=body.ROBOT)
    claim = log.claim("contract_test", body.ROBOT, [], lease_s=3600)
    fence = Fence(log, "contract_test", body.ROBOT, claim["token"])
    gate = ActuatorGate(body.ROBOT, body, state_dir=str(tmp_path / ("act_" + body.ROBOT)), fence_provider=lambda: fence)
    assert start_feature(gate) is None
    return gate


def assert_declined_untouched(res, vlm, planner, body, gate, why):
    assert res["status"] == "declined", res
    assert why in res["reason"], res["reason"]
    assert not vlm.calls and (planner is None or not planner.calls) and not body.steps and not res["commands"]
    assert not gate.journal.state()                               # nothing journaled: no dispatch was even attempted


# ------------------------------------------------------------------ the matrix (catalog + recipes, all advertised skills)
EXPECTED = {
    ("xarm7_bimanual", "pick"): "supported", ("xarm7_bimanual", "place"): "supported", ("xarm7_bimanual", "press"): "supported",
    ("xarm7_bimanual", "move_arm_to"): "supported", ("xarm7_bimanual", "handover"): "declined",
    ("g1", "pick"): "supported", ("g1", "carry"): "supported", ("g1", "place"): "supported",
    ("go2", "navigate_to"): "supported", ("go2", "survey"): "declined", ("go2", "explore_frontier"): "declined",
}


def test_catalog_matrix_covers_every_advertised_skill_and_matches_committed_evidence():
    m = catalog_matrix()
    cat_rows = {(r["robot"], r["skill"]): r for r in m["rows"] if r["source"] == "catalog"}
    assert {k: r["outcome"] for k, r in cat_rows.items()} == EXPECTED
    for robot, cls in APIS.items():                                # every template and every declared-unsupported skill
        assert {s for (rb, s) in cat_rows if rb == robot} == set(cls.skills) | set(cls.unsupported)
    from crossbot.skills.registry import load_registry
    reg = load_registry("coffee_lab")
    for robot in APIS:                                             # registry lists exactly the supported skills
        cfg = reg.policies[f"{robot}/fallback/code_policy"].config
        assert set(cfg["skills"]) == {s for (rb, s), o in EXPECTED.items() if rb == robot and o == "supported"}
        assert set(cfg.get("declined", {})) == {s for (rb, s), o in EXPECTED.items() if rb == robot and o == "declined"}
    with open(EVIDENCE) as f:
        assert json.load(f) == json.loads(json.dumps(m)), "re-run tools/fallback/param_contract_matrix.py"


def test_every_recipe_step_is_supported_or_declined_with_a_reason():
    m = catalog_matrix()
    rows = [r for r in m["rows"] if r["source"] != "catalog"]
    got = {(r["source"], r["robot"]): (r["skill"], r["outcome"]) for r in rows}
    assert got[("handover:serve_coffee[0]", "xarm7_bimanual")] == ("pick", "supported")
    assert got[("handover:serve_coffee[2]", "xarm7_bimanual")] == ("press", "supported")
    assert got[("handover:deliver_tray[1]", "g1")] == ("carry", "supported")
    assert got[("handover:locate_person[0]", "go2")] == ("survey", "declined")
    for r in rows:
        assert r["outcome"] in ("supported", "declined") and (r["outcome"] == "supported" or r["reason"])
        if r["outcome"] == "supported":
            assert "arm" not in r["normalized"]                      # nothing invented: the catalog names no arm


# ------------------------------------------------------------------ xArm: real recipe params through CodePolicyFallback
class CellCtx(PressCtx):
    """Fresh fake measurements for the recipe's entity ids (mug_1, tray, coffee_machine, handover_spot)."""
    def perceive(self, c, s, since):
        b = self.body_raw
        if c == "mug_1":
            return [rec(c, b.cup, stamp=self.t)]
        if c == "tray":
            return [rec(c, [0.30, -0.20, 0.76], stamp=self.t, extent_m=[0.4, 0.3, 0.02])]
        if c == "handover_spot":
            return [rec(c, [0.0, 0.35, 0.76], stamp=self.t, extent_m=[0.15, 0.15, 0.01])]
        if c == "coffee_machine":
            return [rec(c, [0.6, 0.0, 1.0], stamp=self.t, extent_m=[0.02, 0.02, 0.01], normal=self.normal, normal_cov=self.normal_cov)]
        return []


class NoEffectCtx(CellCtx):
    check_effect = None                                           # adapter without a measured press effect (the runtime's
                                                                  # SymbolicWorld fixture and every adapter today)


def run_x(tmp_path, params, skill, code, ctx_cls=CellCtx, body=None, planner=None):
    body = body or FakeBody()
    gate = make_cell(tmp_path, body)
    planner = planner or FakePlanner(body)
    vlm = scripted(code)
    res = CodePolicyFallback(lambda ctx: XArmCellAPI(ctx, planner), vlm).run(ctx_cls(body, gate), skill, params, "verification_failed")
    return res, body, gate, planner, vlm


def test_xarm_pick_recipe_params_without_arm_verifies_the_arm_that_acted(tmp_path):
    params = step("serve_coffee", "pick")
    assert params == {"object": "mug_1"}                          # the real recipe step: no arm
    res, body, gate, planner, vlm = run_x(tmp_path, params, "pick", "grasp('right', 'mug_1')")
    assert res["status"] == "succeeded", res
    assert res["normalized_params"] == {"object": "mug_1"} and res["params"] == {"object": "mug_1"}
    assert "# pick up the mug_1 with either arm (choose the one that reaches it)" in json.dumps(vlm.calls[0])
    assert body.grip["right"] == pytest.approx(0.7) and any(s["action"] == "follow_trajectory" for s in body.steps)


def test_xarm_pick_with_explicit_arm_is_honoured(tmp_path):
    res, *_ = run_x(tmp_path, {"object": "mug_1", "arm": "right"}, "pick", "grasp('right', 'mug_1')")
    assert res["status"] == "succeeded", res
    res, body, gate, planner, vlm = run_x(tmp_path / "b", {"object": "mug_1", "arm": "left"}, "pick", "grasp('right', 'mug_1')")
    assert res["status"] == "ambiguous" and "requested left arm does not hold" in res["reason"], res     # moved; not the asked arm
    assert len(vlm.calls) == 1                                    # no blind retry after actuation (unchanged)


def test_xarm_place_recipe_params_verified_on_target(tmp_path):
    params = step("serve_coffee", "place", 2)
    assert params == {"object": "mug_1", "target": "tray"}
    res, body, *_ = run_x(tmp_path, params, "place", "grasp('right', 'mug_1')\nplace('right', 'mug_1', 'tray')")
    assert res["status"] == "succeeded", res
    assert abs(body.cup[0] - 0.30) < 0.05 and abs(body.cup[1] + 0.20) < 0.05


def test_xarm_place_of_an_object_this_program_does_not_hold_refuses_before_motion(tmp_path):
    """Primary-held object continuity is NOT solved here (enablement blocker): place() refuses an unknown hold."""
    res, body, gate, planner, vlm = run_x(tmp_path, step("serve_coffee", "place"), "place", "place('right', 'mug_1', 'coffee_machine')")
    assert res["status"] == "failed" and not body.steps and not res["commands"], res


def test_xarm_press_recipe_device_maps_to_button_and_is_verified(tmp_path):
    params = step("serve_coffee", "press")
    assert params == {"device": "coffee_machine"}
    res, body, *_ = run_x(tmp_path, params, "press", "press('right', 'coffee_machine')")
    assert res["status"] == "succeeded", res
    assert res["normalized_params"] == {"button": "coffee_machine"} and "fixture_press_effect" in res["evidence"]


def test_xarm_press_without_a_measured_effect_declines_before_anything(tmp_path):
    res, body, gate, planner, vlm = run_x(tmp_path, step("serve_coffee", "press"), "press", "press('right', 'coffee_machine')", NoEffectCtx)
    assert_declined_untouched(res, vlm, planner, body, gate, "no measured press effect")


def test_xarm_move_arm_to_catalog_params_verified_by_tcp_above_target(tmp_path):
    res, *_ = run_x(tmp_path, {"target": "tray"}, "move_arm_to", "move_to('right', [0.30, -0.20, 0.90])")
    assert res["status"] == "succeeded" and res["normalized_params"] == {"target": "tray"}, res
    res, body, gate, planner, vlm = run_x(tmp_path / "b", {"target": "tray", "arm": "left"}, "move_arm_to",
                                          "move_to('right', [0.30, -0.20, 0.90])")
    assert res["status"] == "ambiguous" and "requested left" in res["reason"], res


def test_xarm_catalog_handover_to_a_robot_is_declined(tmp_path):
    res, body, gate, planner, vlm = run_x(tmp_path, {"object": "mug_1", "robot": "g1"}, "handover", "grasp('right', 'mug_1')")
    assert_declined_untouched(res, vlm, planner, body, gate, "another robot's gripper")


@pytest.mark.parametrize("skill,params,why", [
    ("pick", {}, "needs object"),
    ("pick", {"object": ""}, "not a clean"),
    ("pick", {"object": " mug_1"}, "not a clean"),
    ("pick", {"object": 5}, "must be an entity"),
    ("pick", {"object": ["mug_1"]}, "must be an entity"),
    ("pick", {"object": "mug_1\nimport os"}, "not a clean"),
    ("pick", {"object": "mug_1", "arm": "middle"}, "is not an arm"),
    ("pick", {"object": "mug_1", "colour": "red"}, "unrecognised parameter"),
    ("place", {"object": "mug_1"}, "needs target"),
    ("place", {"object": "mug_1", "dest": "tray"}, "unrecognised parameter"),
    ("press", {"device": "coffee_machine", "button": "grinder"}, "conflicting values for button"),
    ("press", {"devices": "coffee_machine"}, "unrecognised parameter"),
    ("move_arm_to", {"target": None}, "must be an entity"),
    ("pick", None, "params must be a mapping"),
])
def test_xarm_missing_malformed_or_conflicting_params_decline_untouched(tmp_path, skill, params, why):
    res, body, gate, planner, vlm = run_x(tmp_path, params, skill, "grasp('right', 'mug_1')")
    assert_declined_untouched(res, vlm, planner, body, gate, why)


def test_xarm_consistent_aliases_and_direct_callers_still_work(tmp_path):
    res, *_ = run_x(tmp_path, {"device": "coffee_machine", "button": "coffee_machine", "arm": "right"}, "press",
                    "press('right', 'coffee_machine')")
    assert res["status"] == "succeeded" and res["normalized_params"] == {"button": "coffee_machine", "arm": "right"}, res
    res, *_ = run_x(tmp_path / "b", {"object": "mug_1", "target": "tray", "arm": "right"}, "handover",   # API-native handover
                    "grasp('right', 'mug_1')\nplace('right', 'mug_1', 'tray')")
    assert res["status"] == "succeeded", res


# ------------------------------------------------------------------ G1 (planned / not wired): fake tray body
class G1Body(FakeBody):
    ROBOT = "g1"

    def __init__(self, shared=None):
        self.tray, self.tray_held, self.at = [1.0, 0.0, 0.80], False, "g1_dock"
        super().__init__(shared)

    def execute(self, step):
        if step["action"] not in ("tray", "navigate_to"):
            return super().execute(step)
        self.steps.append(step)
        a = step["args"]
        if step["action"] == "navigate_to":
            self.at = step["target"]
        elif a["op"] == "grasp":
            self.tray_held = True
        elif a["op"] == "lift" and self.tray_held:
            self.tray = [self.tray[0], self.tray[1], self.tray[2] + a["height_m"]]
        elif a["op"] == "lower":
            s = a["surface"]["pos"]; self.tray = [s[0], s[1], s[2] + 0.02]
        elif a["op"] == "release":
            self.tray_held = False
        return {"success": True, "failure_reason": None, "facts": []}


TABLES = {"table_3": [3.0, 1.0, 0.72]}


class G1Ctx(Ctx):
    robot = "g1"

    def perceive(self, c, s, since):
        b = self.body_raw
        pos = b.tray if c == "tray" else TABLES.get(c)
        return [rec(c, pos, stamp=self.t, robot_id="g1", sensor_id="head_d435i", extent_m=[0.4, 0.3, 0.03])] if pos else []

    def check_effect(self, effect, subject):
        b = self.body_raw
        ok = (b.at == subject) if effect == "near" else (b.tray_held if effect == "held_by" else None)
        return {"verified": ok, "reason": f"fixture {effect}({subject}) = {ok}", "evidence": [f"fixture_{effect}"]}


class G1NoEffectCtx(G1Ctx):
    check_effect = None


def run_g1(tmp_path, skill, params, code, ctx_cls=G1Ctx, held=False):
    body = G1Body(); body.tray_held = held
    gate = make_cell(tmp_path, body)
    vlm = scripted(code)
    res = CodePolicyFallback(lambda ctx: G1API(ctx), vlm).run(ctx_cls(body, gate), skill, params, "verification_failed")
    return res, body, gate, vlm


def test_g1_pick_carry_place_recipe_params_are_normalized_and_verified(tmp_path):
    steps = recipe_steps("deliver_tray")
    assert steps == [("pick", {"object": "tray"}), ("carry", {"object": "tray", "dest": "table_3"}),
                     ("place", {"object": "tray", "target": "table_3"})]
    res, body, *_ = run_g1(tmp_path / "pick", *steps[0], "grasp_tray('tray')")
    assert res["status"] == "succeeded" and body.tray_held, res
    res, body, *_ = run_g1(tmp_path / "carry", *steps[1], "navigate_to('table_3')", held=True)
    assert res["status"] == "succeeded" and res["normalized_params"] == {"object": "tray", "dest": "table_3"}, res
    res, body, *_ = run_g1(tmp_path / "place", *steps[2], "place_tray('tray', 'table_3')", held=True)
    assert res["status"] == "succeeded" and not body.tray_held, res


def test_g1_carry_to_the_wrong_place_is_not_verified(tmp_path):
    res, body, gate, vlm = run_g1(tmp_path, "carry", {"object": "tray", "dest": "table_3"}, "navigate_to('table_1')", held=True)
    assert res["status"] == "ambiguous" and "arrival" in res["reason"], res


def test_g1_pick_not_lifted_by_this_program_is_not_verified(tmp_path):
    res, body, gate, vlm = run_g1(tmp_path, "pick", {"object": "tray"}, "navigate_to('table_3')")
    assert res["status"] == "ambiguous" and "did not lift" in res["reason"], res


@pytest.mark.parametrize("params,ctx_cls,why", [
    ({"object": "tray", "dest": "table_3", "target": "table_1"}, G1Ctx, "conflicting values for dest"),
    ({"object": "tray"}, G1Ctx, "needs dest"),
    ({"object": "tray", "dest": ["table_3"]}, G1Ctx, "must be an entity"),
    ({"object": "tray", "dest": "table_3"}, G1NoEffectCtx, "no measured arrival/hold check"),
])
def test_g1_carry_mismatch_or_missing_capability_declines_untouched(tmp_path, params, ctx_cls, why):
    res, body, gate, vlm = run_g1(tmp_path, "carry", params, "navigate_to('table_3')", ctx_cls, held=True)
    assert_declined_untouched(res, vlm, None, body, gate, why)


def test_g1_carry_accepts_its_earlier_native_name_for_the_destination(tmp_path):
    res, *_ = run_g1(tmp_path, "carry", {"object": "tray", "target": "table_3"}, "navigate_to('table_3')", held=True)
    assert res["status"] == "succeeded" and res["normalized_params"]["dest"] == "table_3", res


# ------------------------------------------------------------------ Go2: navigation only
class Go2Body(G1Body):
    ROBOT = "go2"


class Go2Ctx(G1Ctx):
    robot = "go2"


class Go2NoEffectCtx(Go2Ctx):
    check_effect = None


def run_go2(tmp_path, skill, params, code, ctx_cls=Go2Ctx):
    body = Go2Body()
    gate = make_cell(tmp_path, body)
    vlm = scripted(code)
    res = CodePolicyFallback(lambda ctx: Go2API(ctx), vlm).run(ctx_cls(body, gate), skill, params, "verification_failed")
    return res, body, gate, vlm


def test_go2_navigate_to_catalog_params_verified_by_adapter_arrival(tmp_path):
    res, body, *_ = run_go2(tmp_path, "navigate_to", {"target": "table_3"}, "navigate_to('table_3')")
    assert res["status"] == "succeeded" and body.at == "table_3", res
    res, *_ = run_go2(tmp_path / "b", "navigate_to", {"target": "table_3"}, "navigate_to('table_1')")
    assert res["status"] == "ambiguous", res


@pytest.mark.parametrize("skill,params,ctx_cls,why", [
    ("survey", step("locate_person", "survey"), Go2Ctx, "not reduced to one target"),
    ("survey", {"target": "seating_area", "object": "guest_1"}, Go2Ctx, "not reduced to one target"),   # earlier native form too
    ("explore_frontier", {}, Go2Ctx, "no region is invented"),
    ("navigate_to", {"target": "table_3"}, Go2NoEffectCtx, "no measured arrival check"),
    ("navigate_to", {"goal": "table_3"}, Go2Ctx, "unrecognised parameter"),
])
def test_go2_unsupported_or_unverifiable_declines_untouched(tmp_path, skill, params, ctx_cls, why):
    res, body, gate, vlm = run_go2(tmp_path, skill, params, "navigate_to('seating_area')", ctx_cls)
    assert_declined_untouched(res, vlm, None, body, gate, why)
    assert step("locate_person", "survey") == {"targets": ["seating_area"]}


# ------------------------------------------------------------------ the real runtime path (audit c3b, now declines)
from test_decentralized_runtime import fleet  # noqa: E402,F401  (SymbolicWorld fixture: session-bound, no perception)


def test_runtime_hands_real_recipe_params_to_the_xarm_fallback_and_it_declines_cleanly(fleet):
    X = "xarm7_bimanual"
    f = fleet(robots=(X,))
    rt, live = f.rts[X], f.bodies[X]
    rt.actuator.fence_provider = lambda: None
    planner_calls, vlm_calls = [], []

    class P:
        def call(self, op, **kw):
            planner_calls.append(op); raise AssertionError("planner must not be reached")

    class V:
        def complete(self, *a, **k):
            vlm_calls.append(a); raise AssertionError("model must not be reached")
    rt.fallback = CodePolicyFallback(lambda ctx: XArmCellAPI(ctx, P()), vlm=V())
    calls0 = len(live.calls)
    outs = {s: rt.run_fallback({"task": "t-c3", "token": "t-c3#1"}, s, p, "verification_failed", "probe")
            for s, p in recipe_steps("serve_coffee")[:3]}
    assert {s: o["status"] for s, o in outs.items()} == {"pick": "declined", "place": "declined", "press": "declined"}, outs
    assert not any("KeyError" in o["reason"] for o in outs.values())
    assert "no perception service" in outs["pick"]["reason"] and "no measured press effect" in outs["press"]["reason"]
    assert len(live.calls) == calls0 and not planner_calls and not vlm_calls
