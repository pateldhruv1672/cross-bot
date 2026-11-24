"""Code-as-policy fallback (issue #52): sandbox escapes refused, malformed code, failed perception, privileged targets,
collision/trajectory refusal, actuation through the real ActuatorGate, trigger rules, regeneration only before actuation.
Deterministic: ScriptedVLM programs, fake perception/planner/body. Logic only, NOT physical task success."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest

from crossbot.agent.actuation import ActuatorGate, Fence
from crossbot.fallback import BudgetExceeded, CodePolicyFallback, FallbackTrigger, SandboxError, run_program, validate_program
from crossbot.fallback.agent import record_fallback_event
from crossbot.fallback.api import PrimitiveFailed
from crossbot.fallback.codegen import ProgramWriter, ui_prompt
from crossbot.fallback.perception import perceive
from crossbot.fallback.robots.go2 import Go2API
from crossbot.fallback.robots.xarm import XArmCellAPI
from crossbot.fallback.safety import check_collision_verdict, check_trajectory
from crossbot.hal.contract import XARM7_LIMITS_RAD, XARM7_MAX_VEL_RAD_S
from crossbot.memory.events import EventLog
from crossbot.vlm import ScriptedVLM

API = {"move": lambda x: x}


# ------------------------------------------------------------------ sandbox
@pytest.mark.parametrize("code,why", [
    ("import os", "import"), ("from os import system", "import"), ("__import__('os')", "_"),
    ("x = ().__class__.__bases__[0].__subclasses__()", "attribute"), ("open('/etc/passwd')", "not in the API"),
    ("eval('1+1')", "not in the API"), ("exec('x=1')", "not in the API"), ("getattr(move, '__globals__')", "not in the API"),
    ("f = lambda: 1", "lambda"), ("try:\n    move(1)\nexcept Exception:\n    pass", "try"), ("class A:\n    pass", "class"),
    ("with move(1) as f:\n    pass", "with"), ("global x", "global"), ("x = 2 ** 100000", "power"), ("del move", "del"),
    ("move = print", "rebind"), ("def f():\n    return 1", "function definitions"), ("x = [i for i in (j for j in [1])]", "generator"),
    ("move(*[1])", "starred"), ("_x = 1", "_"), ("raise SystemExit", "raise"),
])
def test_sandbox_refuses_escapes(code, why):
    with pytest.raises(SandboxError) as e:
        run_program(code, API)
    assert why in str(e.value)


def test_sandbox_budgets():
    with pytest.raises(BudgetExceeded):
        run_program("while True:\n    x = 1", API, max_steps=500)
    with pytest.raises(BudgetExceeded):
        run_program("x = 'a' * 100000", API)
    with pytest.raises(BudgetExceeded):
        run_program("x = list(range(100000000))", API)


def test_sandbox_runs_valid_program_and_reports_vars():
    out = run_program("total = 0\nfor i in range(5):\n    total += move(i)\nname = f'n{total}'", API)
    assert out["vars"]["total"] == 10 and out["vars"]["name"] == "n10" and out["steps"] > 0


def test_sandbox_malformed_code():
    with pytest.raises(SandboxError) as e:
        run_program("for i in range(3)\n    move(i)", API)
    assert "syntax" in str(e.value)
    with pytest.raises(SandboxError):
        run_program("move(1, 2, 3)", API)          # runtime TypeError becomes SandboxError


def test_sandbox_has_no_builtins():
    with pytest.raises(SandboxError):
        run_program("x = __builtins__", API)
    # the API function itself is not traced and keeps working
    assert run_program("y = move([1, 2])", API)["vars"]["y"] == [1, 2]


def test_primitive_failure_propagates_unchanged():
    def refuse(_):
        raise PrimitiveFailed("grasp", "no fresh observation")
    with pytest.raises(PrimitiveFailed):
        run_program("refuse(1)", {"refuse": refuse})


# ------------------------------------------------------------------ fakes
def rec(concept, pos, sigma=0.004, stamp=100.0, measured=True, **kw):
    c = sigma ** 2
    r = {"obs_id": f"obs_{concept}_{stamp}", "robot_id": "xarm7_bimanual", "sensor_id": "bird_eye", "stamp_s": stamp, "clock": "sim",
         "map_frame": "world", "concept": concept, "score": 0.9, "centroid_m": list(pos) if measured else None,
         "covariance_m2": [[c, 0, 0], [0, c, 0], [0, 0, c]] if measured else None, "extent_m": [0.08, 0.08, 0.1],
         "measured": measured, "provenance": {"segmenter": "sam3", "covariance_calibration_id": "fixture-coverage"}}
    r.update(kw)
    return r


import threading, time
from crossbot.agent.body_contract import ContractCase, ContractSession, feature_problem, run_contract
import uuid


class FakeBody:
    """Protocol fake under the ActuatorGate: executes trajectories, moves a held cup with the gripper. Labelled
    privileged, backend kind 'symbolic' (not physics). Each fixture instance owns a ContractSession and carries a REAL
    body_contract/v1.1 report from run_contract(case, bind=<that instance>) (bind_fake): clone checks on isolated
    shared-state copies + a non-moving live probe of its own session. It declares no capability list."""
    BASE_CONTRACT = {"backend": "fallback_protocol_fixture", "backend_kind": "symbolic", "privileged": True,
                     "mode": "simulation", "fallback_execution": True}
    sensor_clock = "fake_sim_time"                    # labelled fixture clock (seconds since construction), not wall time
    BACKEND_KIND = "symbolic"
    ROBOT = "xarm7_bimanual"                          # the contract case and report are bound to this robot id

    def __init__(self, shared=None):
        sh = shared if shared is not None else {}
        self.q = sh.setdefault("q", {"left": [0.0] * 7, "right": [0.0] * 7})
        self.grip = sh.setdefault("grip", {"left": 0.0, "right": 0.0})
        self.tcp = sh.setdefault("tcp", {"left": [0.0, 0.0, 1.2], "right": [0.4, 0.1, 1.2]})
        sid = sh.setdefault("session_id", f"fallback-fixture-{uuid.uuid4().hex[:10]}")
        self.cup = [0.30, 0.10, 0.80]
        self.steps, self.execute_fault = [], None
        self._stopped = threading.Event()
        self._t0 = time.monotonic()
        self._sid, self.freeze, self.stop_broken = sid, None, False          # test hooks (no method replacement)
        self.contract_session = ContractSession(self, sid, self.BACKEND_KIND, current_session_id=lambda: self._sid)
        # contract-kit clones (shared state) carry no report; fixture instances carry a report bound to themselves
        self.contract = dict(FakeBody.BASE_CONTRACT)
        if shared is None:
            self.contract["body_contract"] = bind_fake(self)

    def now(self):
        return time.monotonic() - self._t0

    def observe(self):
        """Current gripper state on every call (body_contract observe_full), stamped in the fixture's sensor clock."""
        if self.freeze is not None:
            return self.freeze
        return {"facts": [{"subject": f"{a}_gripper", "predicate": "state", "obj": "closed" if v > 0.5 else "open"}
                          for a, v in self.grip.items()], "entities": [], "stamp": self.now(), "clock": self.sensor_clock}

    def stop(self):
        return True

    def safe_stop(self):
        self._stopped.set()
        if self.stop_broken:
            return {"acknowledged": False, "quiescent": False, "reason": "controller fault (test hook)"}
        return {"acknowledged": True, "quiescent": True}

    def observe_full(self):
        return self.observe()

    def execute(self, step):
        if step["action"] == "contract_hold":         # body_contract long_step: 'moves' until safe_stop() or its time
            self._stopped.clear(); self._stopped.wait(float(step["args"].get("s", 3.0)))
            return {"success": True, "failure_reason": None, "facts": []}
        self.steps.append(step)
        if self.execute_fault:                         # test hook: the link dies after the command was sent
            raise RuntimeError(self.execute_fault)
        a = step["args"]
        if step["action"] == "follow_trajectory":
            self.q[a["arm"]] = list(a["q"][-1])
            self.tcp[a["arm"]] = list(a["q"][-1][:3])      # fake kinematics: first 3 joints encode the goal position
            if self.grip[a["arm"]] > 0.5:
                self.cup = [self.tcp[a["arm"]][0], self.tcp[a["arm"]][1], self.tcp[a["arm"]][2] - 0.02]
        elif step["action"] == "gripper":
            near = np.linalg.norm(np.subtract(self.tcp[a["arm"]], self.cup)) < 0.06
            self.grip[a["arm"]] = (0.7 if near else 1.0) if a["close"] else 0.0
        return {"success": True, "failure_reason": None, "facts": []}


def fake_case(cls=None):
    """Isolated ContractCase: each check gets clones sharing a FRESH state dict (own session id), never the live body."""
    cls = cls or FakeBody

    def setup():
        shared = {}
        return lambda: cls(shared)
    return ContractCase(robot=getattr(cls, "ROBOT", "xarm7_bimanual"), setup=setup,
                        step={"action": "gripper", "target": "right", "args": {"arm": "right", "close": True}},
                        effects=lambda step: [("right_gripper", "state", "closed")],
                        long_step={"action": "contract_hold", "target": None, "args": {"s": 3.0}}, backend="symbolic")


def bind_fake(body, cls=None, **kw):
    """run_contract() bound to this live FakeBody (its own session): clone checks of its class + the live probe."""
    return run_contract(fake_case(cls or type(body)), bind=body, **kw)


def fake_report():
    """A bound report of a fresh live FakeBody (fixture shape tests)."""
    return FakeBody().contract["body_contract"]


def start_feature(gate):
    """Feature start (what the runtime's run_fallback does): pure report check + fresh live probe through the gate."""
    body = getattr(gate, "body", None)
    inner = getattr(body, "b", body)
    return feature_problem(inner.contract.get("body_contract"), gate, gate.robot, "symbolic",
                           execution_mode="privileged_evaluation", privileged=True)


class FakePlanner:
    """Speaks the curobo_depth ops. Trajectories encode the goal position in joints 1-3 (fake kinematics). It echoes the
    world built by the last depth_update (id, stamp, frame count) in plans and dry runs, like the real service; the
    knobs inject the faults the client must refuse."""
    def __init__(self, body, block=False, world_source="depth_tsdf_esdf", dry_collision=False, overspeed=False,
                 plan_world_id=None, dry_world_id=None, dry_scope=None, world_stamp=None, world_n_frames=None, fk=True):
        self.body, self.block, self.world_source, self.dry_collision, self.overspeed = body, block, world_source, dry_collision, overspeed
        self.plan_world_id, self.dry_world_id, self.dry_scope = plan_world_id, dry_world_id, dry_scope
        self.world_stamp, self.world_n_frames, self.fk = world_stamp, world_n_frames, fk
        self.calls = []
        self.world = None

    def call(self, op, **kw):
        self.calls.append((op, kw))
        if op == "fk":                                  # fake kinematics: the TCP is joints 1-3, tool axes = world axes
            if not self.fk:
                raise KeyError(op)
            return {"pos": [float(v) for v in kw["q"][:3]], "quat": [1.0, 0.0, 0.0, 0.0]}
        if op == "depth_update":
            assert kw["frames"] and set(kw["joints"]) == {"left", "right"}
            self.world = {"id": kw.get("world_id") or f"dw_{len(self.calls)}", "source": self.world_source,
                          "n_frames": self.world_n_frames if self.world_n_frames is not None else len(kw["frames"]),
                          "stamp": self.world_stamp if self.world_stamp is not None else max(f["stamp"] for f in kw["frames"])}
            return dict(self.world)
        if op in ("depth_plan_pose", "depth_plan_line"):
            w = dict(self.world or {}, **({"id": self.plan_world_id} if self.plan_world_id else {}))
            if self.block:
                return {"success": False, "status": "IK_FAIL in depth world", "world": w}
            goal = kw.get("goal") or kw["waypoints"][-1]
            q0 = list(kw["q_start"]); q1 = list(goal["pos"]) + [0.0] * 4
            n = 2 if self.overspeed else 40
            q = [list(np.array(q0) + (np.array(q1) - np.array(q0)) * t) for t in np.linspace(0, 1, n)]
            return {"success": True, "traj": {"dt": 1 / 60, "q": q}, "collision_free": True, "world": w}
        if op == "depth_check":
            scope = self.dry_scope if self.dry_scope is not None else {
                "side": kw["side"], "other_arm": kw.get("other_q") is not None, "attached": bool(kw.get("attach"))}
            w = dict(self.world or {}, **({"id": self.dry_world_id} if self.dry_world_id else {}))
            return {"collision": self.dry_collision, "max_penetration_cost_m": 0.01 if self.dry_collision else 0.0,
                    "scope": scope, "world": w}
        raise KeyError(op)


class Ctx:
    robot = "xarm7_bimanual"
    fallback_execution = True
    backend_mode = "simulation"
    execution_mode = "privileged_evaluation"     # labelled protocol tests: symbolic contract report accepted only here
    sensor_clock = "sim"

    def __init__(self, body, gate, perception_ok=True, privileged=False, t=100.0):
        self.body_raw, self.body, self.t = body, gate, t
        self.perception_ok, self.privileged = perception_ok, privileged
        self.notes, self.concepts = [], ["white cup", "tray"]

    def now(self):
        return self.t

    def note(self, kind, **fields):               # runtime signature (PR #58): note(event_type, **kw)
        self.notes.append(dict(fields, kind=kind))

    def observe_full(self):
        b = self.body_raw
        return {"joints": {k: list(v) for k, v in b.q.items()}, "gripper": dict(b.grip),
                "frames": [{"sensor": "bird_eye", "stamp": self.t, "clock": "sim", "depth_m": np.ones((4, 4)), "K": np.eye(3).tolist(),
                            "T_world_optical": np.eye(4).tolist()}]}

    def perceive(self, concept, sensors, since):
        if not self.perception_ok:
            return []
        if self.privileged:
            return [rec(concept, self.body_raw.cup, provenance={"source": "usd_prim_pose"})]
        if concept == "white cup":
            return [rec(concept, self.body_raw.cup, stamp=self.t)]
        if concept == "tray":
            return [rec(concept, [0.30, -0.20, 0.76], stamp=self.t, extent_m=[0.4, 0.3, 0.02])]
        return []


@pytest.fixture
def cell(tmp_path):
    body = FakeBody()
    log = EventLog()
    log.offer("fallback_test", "test", "operator", recipient="xarm7_bimanual")
    claim = log.claim("fallback_test", "xarm7_bimanual", [], lease_s=3600)
    fence = Fence(log, "fallback_test", "xarm7_bimanual", claim["token"])
    gate = ActuatorGate("xarm7_bimanual", body, state_dir=str(tmp_path / "act"), fence_provider=lambda: fence)
    assert start_feature(gate) is None                 # feature start: fresh live probe through the gate
    yield body, gate
    gate.close()


def xarm_factory(planner):
    return lambda ctx: XArmCellAPI(ctx, planner)


PICK_PLACE = "grasp('right', 'white cup')\nplace('right', 'white cup', 'tray')"


def scripted(*programs):
    progs = list(programs)
    return ScriptedVLM({"cap_ui": lambda p, i: {"code": progs.pop(0) if len(progs) > 1 else progs[0]}})


# ------------------------------------------------------------------ perception contract
def test_perception_refuses_privileged_unmeasured_stale_uncertain(cell):
    body, gate = cell
    ctx = Ctx(body, gate, privileged=True)
    with pytest.raises(PrimitiveFailed) as e:
        perceive(ctx, "detect", "white cup")
    assert "privileged" in e.value.reason
    ctx = Ctx(body, gate)
    ctx.perceive = lambda c, s, since: [rec(c, [0, 0, 1], measured=False)]
    with pytest.raises(PrimitiveFailed, match="not measured"):
        perceive(ctx, "detect", "white cup")
    ctx.perceive = lambda c, s, since: [rec(c, [0, 0, 1], stamp=90.0)]
    with pytest.raises(PrimitiveFailed, match="old"):
        perceive(ctx, "detect", "white cup")
    ctx.perceive = lambda c, s, since: [rec(c, [0, 0, 1], sigma=0.05)]
    with pytest.raises(PrimitiveFailed, match="sigma"):
        perceive(ctx, "detect", "white cup")
    ctx.perceive = lambda c, s, since: [rec(c, [0, 0, 1], sensor_id="layout_prior")]
    with pytest.raises(PrimitiveFailed, match="privileged"):
        perceive(ctx, "detect", "white cup")


def test_fallback_package_reads_no_simulator_state():
    root = os.path.join(os.path.dirname(__file__), "..", "crossbot", "fallback")
    banned = ("pxr", "omni.", "isaacsim", "layout.yaml", "coffee_lab_semantic", "get_world_pose", "success.py", "datagen.success")
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.endswith(".py"):
                src = open(os.path.join(dp, f)).read()
                for b in banned:
                    assert b not in src, f"{f} references {b}"


# ------------------------------------------------------------------ safety
def test_trajectory_checks():
    L, V = np.asarray(XARM7_LIMITS_RAD), XARM7_MAX_VEL_RAD_S
    q0 = [0.0] * 7
    ok = {"dt": 1 / 60, "q": [[0.0] * 7, [0.01] * 7]}
    assert check_trajectory(ok, L, V, q0) is None
    assert "limits" in check_trajectory({"dt": 0.1, "q": [q0, [0, 3.0, 0, 0, 0, 0, 0]]}, L, V, q0)
    assert "speed" in check_trajectory({"dt": 1 / 60, "q": [q0, [0.5] + [0] * 6]}, L, V, q0)
    assert "measured joint state" in check_trajectory(ok, L, V, [0.3] * 7)
    assert "non-finite" in check_trajectory({"dt": 0.1, "q": [[float("nan")] * 7]}, L, V, q0)
    assert "not a measured depth world" in check_collision_verdict({"collision_free": True, "world": {"source": "layout_cuboids", "id": "w", "n_frames": 1}})
    assert check_collision_verdict({"collision_free": True, "world": {"source": "depth_tsdf_esdf", "id": "w", "n_frames": 2}}) is None


# ------------------------------------------------------------------ end to end with the real ActuatorGate
def test_fallback_completes_pick_place_from_perceived_targets(cell):
    body, gate = cell
    planner = FakePlanner(body)
    fb = CodePolicyFallback(xarm_factory(planner), scripted(PICK_PLACE))
    ctx = Ctx(body, gate)
    res = fb.run(ctx, "handover", {"object": "white cup", "target": "tray", "arm": "right"}, "verification_failed")
    assert res["status"] == "succeeded", res
    assert abs(body.cup[0] - 0.30) < 0.05 and abs(body.cup[1] + 0.20) < 0.05     # cup ended over the tray
    assert res["commands"] and all(c.startswith("xarm7_bimanual-") for c in res["commands"])   # every command journaled by the gate
    assert any(e.startswith("obs_") for e in res["evidence"]) and any(e.startswith("dw_") for e in res["evidence"])
    assert all(s["args"].get("world_id") for s in body.steps if s["action"] == "follow_trajectory")
    assert [n["kind"] for n in ctx.notes] == ["fallback_program_started", "fallback_program_finished"]
    ups = [k for op, k in planner.calls if op == "depth_update"]
    assert ups and all("carve" in k for k in ups)


def test_failed_perception_fails_without_actuation(cell):
    body, gate = cell
    fb = CodePolicyFallback(xarm_factory(FakePlanner(body)), scripted(PICK_PLACE))
    res = fb.run(Ctx(body, gate, perception_ok=False), "pick", {"object": "white cup", "arm": "right"}, "primary_failed")
    assert res["status"] == "failed" and not body.steps and not res["commands"]
    assert len(res["programs"]) == 2                     # regenerated once: nothing had moved


def test_collision_refusal_never_reaches_the_body(cell):
    body, gate = cell
    for planner in (FakePlanner(body, block=True), FakePlanner(body, dry_collision=True), FakePlanner(body, world_source="layout_cuboids"),
                    FakePlanner(body, overspeed=True)):
        body.steps.clear()
        fb = CodePolicyFallback(xarm_factory(planner), scripted("move_to('right', [0.3, 0.1, 1.0])"))
        res = fb.run(Ctx(body, gate), "move_arm_to", {"arm": "right", "target": "tray"}, "timeout")
        assert res["status"] == "failed", res
        assert [s for s in body.steps if s["action"] == "follow_trajectory"] == []


def test_no_blind_retry_after_actuation(cell):
    body, gate = cell
    body.cup = [0.9, 0.9, 0.8]          # perception will put the cup far from the gripper -> gripper closes on nothing

    class Ctx2(Ctx):
        def perceive(self, c, s, since):
            return [rec(c, [0.30, 0.10, 0.80], stamp=self.t)] if c == "white cup" else super().perceive(c, s, since)
    vlm = scripted(PICK_PLACE)
    fb = CodePolicyFallback(xarm_factory(FakePlanner(body)), vlm)
    res = fb.run(Ctx2(body, gate), "pick", {"object": "white cup", "arm": "right"}, "primary_failed")
    assert res["status"] == "ambiguous" and "after actuation" in res["reason"]
    assert len(res["programs"]) == 1 and len(vlm.calls) == 1


def test_unsafe_generated_code_is_refused_then_regenerated(cell):
    body, gate = cell
    vlm = scripted("import os\nos.system('rm -rf /')", PICK_PLACE)
    fb = CodePolicyFallback(xarm_factory(FakePlanner(body)), vlm)
    res = fb.run(Ctx(body, gate), "handover", {"object": "white cup", "target": "tray", "arm": "right"}, "low_confidence")
    assert res["programs"][0]["error"].startswith("sandbox") and res["status"] == "succeeded"


def test_declines_unknown_skill_or_trigger(cell):
    body, gate = cell
    fb = CodePolicyFallback(xarm_factory(FakePlanner(body)), scripted(PICK_PLACE))
    assert fb.run(Ctx(body, gate), "open_door", {}, "timeout")["status"] == "declined"
    assert fb.run(Ctx(body, gate), "pick", {"object": "white cup", "arm": "right"}, "because")["status"] == "declined"


def test_hierarchical_codegen_defines_missing_helper(cell):
    body, gate = cell
    vlm = ScriptedVLM({"cap_ui": lambda p, i: {"code": "lift_cup_to_tray('right')"},
                       "cap_fgen": lambda p, i: {"code": "def lift_cup_to_tray(arm):\n    grasp(arm, 'white cup')\n    place(arm, 'white cup', 'tray')"}})
    fb = CodePolicyFallback(xarm_factory(FakePlanner(body)), vlm)
    res = fb.run(Ctx(body, gate), "handover", {"object": "white cup", "target": "tray", "arm": "right"}, "primary_failed")
    assert res["status"] == "succeeded" and [c["kind"] for c in vlm.calls] == ["cap_ui", "cap_fgen"]
    bad = ScriptedVLM({"cap_ui": lambda p, i: {"code": "helper()"}, "cap_fgen": lambda p, i: {"code": "def helper():\n    import os"}})
    res = CodePolicyFallback(xarm_factory(FakePlanner(body)), bad).run(Ctx(body, gate), "pick", {"object": "white cup", "arm": "right"}, "timeout")
    assert res["status"] == "failed" and "import" in res["programs"][0]["error"]


def test_prompt_follows_code_as_policies_pattern(cell):
    body, gate = cell
    p = ui_prompt(XArmCellAPI(Ctx(body, gate), FakePlanner(body)), ["white cup", "tray"], "timeout", "pick up the white cup with the right arm")
    lines = p.splitlines()
    assert lines[1].startswith("from robot_api import ") and "grasp" in lines[1]
    assert lines[-3] == "objects = ['white cup', 'tray']" and lines[-1] == "# pick up the white cup with the right arm"
    assert "# put the white cup held by the right arm on the tray" in p        # few-shot comment -> code examples


def test_trigger_rules():
    tr = FallbackTrigger()
    assert tr.decide({"outcome": "escalated"}) == "retry_escalated"
    assert tr.decide({"elapsed_s": 90}) == "timeout"
    assert tr.decide({"since_progress_s": 20}) == "no_progress"
    assert tr.decide({"confidence": 0.1, "success": True, "verified": True}) == "low_confidence"
    assert tr.decide({"success": False}) == "primary_failed"
    assert tr.decide({"success": True, "verified": False}) == "verification_failed"
    assert tr.decide({"success": True, "verified": True, "confidence": 0.9}) is None


def test_go2_api_is_navigation_only():
    assert set(Go2API(None).primitive_names()) == {"detect", "explore", "navigate_to"}


def test_fallback_event_in_shared_memory():
    log = EventLog()
    res = {"skill": "pick", "trigger": "timeout", "status": "failed", "reason": "x", "program_id": "prog_1", "commands": [], "evidence": ["obs_1"]}
    a = record_fallback_event(log, "xarm7_bimanual", res); b = record_fallback_event(log, "xarm7_bimanual", res)
    assert a.get("accepted") and b.get("duplicate")
    evs = log.poll("xarm7_bimanual", include_all=True)
    assert [e["kind"] for e in evs] == ["fallback"]


def test_registry_lists_code_policy_fallbacks_honestly():
    from crossbot.skills.registry import load_registry
    from crossbot.fallback.registry import fallback_policy
    reg = load_registry("coffee_lab")
    k, impl = fallback_policy(reg, "xarm7_bimanual")
    assert k == "xarm7_bimanual/fallback/code_policy" and impl.status in ("implemented", "planned")
    assert set(impl.config["skills"]) <= set(XArmCellAPI.skills)
    assert fallback_policy(reg, "g1")[1].status == "planned"
    for robot, binding in reg.bindings.items():                  # never a primary binding
        assert not any(v.endswith("/code_policy") for v in binding.values())


def test_execution_requires_gate_stop_fence_and_enable(tmp_path):
    from crossbot.fallback.api import execution_blocker

    class NoStop(FakeBody):
        safe_stop = None
    cases = []
    for name, mk in [("disabled", lambda b: ActuatorGate("x1", b, state_dir=str(tmp_path / "a1"), fence_provider=lambda: None)),
                     ("no fence", lambda b: ActuatorGate("x2", b, state_dir=str(tmp_path / "a2"))),
                     ("raw body", lambda b: b)]:
        body = FakeBody(); gate = mk(body); ctx = Ctx(body, gate)
        if name == "disabled":
            ctx.fallback_execution = False
        assert execution_blocker(ctx), name
        res = CodePolicyFallback(xarm_factory(FakePlanner(body)), scripted(PICK_PLACE)).run(ctx, "pick", {"object": "white cup", "arm": "right"}, "timeout")
        assert res["status"] == "failed" and not body.steps and "execution disabled" in res["reason"], (name, res["reason"])
        if hasattr(gate, "close"):
            gate.close()
    body = NoStop(); gate = ActuatorGate("x3", body, state_dir=str(tmp_path / "a3"), fence_provider=lambda: None)
    assert "stop" in execution_blocker(Ctx(body, gate)); gate.close()


@pytest.mark.parametrize("changes,expected", [
    ({"robot_id": "g1"}, "another robot"),
    ({"sensor_id": "head_d435i"}, "unrequested sensor"),
    ({"stamp_s": None}, "timestamp"),
    ({"stamp_s": float("nan")}, "timestamp"),
    ({"stamp_s": 102.0}, "future timestamp"),
    ({"centroid_m": [float("nan"), 0, 1]}, "position"),
    ({"covariance_m2": [[float("nan"),0,0],[0,0,0],[0,0,0]]}, "covariance"),
    ({"covariance_m2": [[-0.01,0,0],[0,0,0],[0,0,0]]}, "positive semidefinite"),
    ({"covariance_m2": [[1,0.2,0],[0,1,0],[0,0,1]]}, "covariance"),
    ({"map_frame": "other_map"}, "frame"),
    ({"obs_id": None}, "observation id"),
])
def test_perception_invalid_contract_records_refused(cell, changes, expected):
    body, gate = cell
    ctx = Ctx(body, gate)
    r = rec("white cup", [0.3, 0.1, 0.8], **changes)
    ctx.perceive = lambda *a: [r]
    with pytest.raises(PrimitiveFailed, match=expected):
        perceive(ctx, "detect", "white cup", ["bird_eye"])


def test_gate_none_stale_foreign_fence_and_hardware_refused(cell):
    from crossbot.fallback.api import execution_blocker
    body, gate = cell
    ctx = Ctx(body, gate)
    assert execution_blocker(ctx) is None
    provider = gate.fence_provider
    ctx.backend_mode = "hardware"
    assert "no hardware" in execution_blocker(ctx)
    ctx.backend_mode = "simulation"
    gate.fence_provider = lambda: None
    assert "no active claim" in execution_blocker(ctx)
    gate.fence_provider = provider
    fence = provider()
    fence.log.release(fence.task_id, fence.agent, fence.token)
    assert "active claim refused" in execution_blocker(ctx)
    gate.fence_provider = lambda: Fence(fence.log, fence.task_id, "g1", fence.token)
    assert "another robot" in execution_blocker(ctx)


@pytest.mark.parametrize("code", [
    "x = 'a'\nfor i in range(30):\n    x = x + x",
    "x = [1]\nfor i in range(30):\n    x += x",
    "x = 100\nfor i in range(100):\n    x *= x",
    "s = '%1000000000s' % 'a'",
    "s = f'{1:1000000000}'",
    "for move in range(5):\n    pass",
])
def test_sandbox_more_resource_and_shadowing_refusals(code):
    with pytest.raises(SandboxError):
        run_program(code, API)


def test_dispatch_exception_after_motion_is_ambiguous_never_regenerated(cell):
    body, gate = cell
    body.execute_fault = "connection lost after command"      # hook, not a method replacement (that refuses)
    vlm = scripted("move_to('right', [0.3, 0.1, 1.0])")
    fb = CodePolicyFallback(xarm_factory(FakePlanner(body)), vlm)
    res = fb.run(Ctx(body, gate), "move_arm_to", {"arm": "right", "target": "tray"}, "timeout")
    assert res["status"] == "ambiguous" and len(vlm.calls) == 1 and len(body.steps) == 1
    assert "outcome unknown" in res["reason"]
    assert gate.journal.unresolved()                    # dispatch intent remains for fresh-observation reconciliation



def test_codegen_refusal_keeps_generated_source_for_audit(cell):
    body, gate = cell
    vlm = scripted("raise Exception('no')")
    res = CodePolicyFallback(xarm_factory(FakePlanner(body)), vlm).run(
        Ctx(body, gate), "pick", {"object":"white cup","arm":"right"}, "primary_failed")
    assert res["status"] == "failed" and not body.steps
    assert res["programs"][0]["generated"][0]["code"] == "raise Exception('no')"


def test_runtime_reason_mapping_and_note_signature(cell):
    body, gate = cell
    ctx = Ctx(body, gate)
    fb = CodePolicyFallback(xarm_factory(FakePlanner(body)), scripted(PICK_PLACE))
    res = fb.run(ctx, "handover", {"object": "white cup", "target": "tray", "arm": "right"},
                 {"trigger": "escalation", "reason": "retry limit: place failed twice"})
    assert res["status"] == "succeeded" and res["trigger"] == "retry_escalated"
    assert res["primary_failure"].startswith("retry limit") and "note_errors" not in res
    assert all("kind" in n and "robot" in n for n in ctx.notes)


# ------------------------------------------------------------------ pose-v1 + calibration gate
import math
import sys as _sys
import types as _types
from crossbot.fallback import perception as _perc


def pose_rec(concept="cup", pos=(0.5, 0.0, 0.8), clock="sim", frame="world", calibrated=True, flags=(), normal=None):
    T = [[1, 0, 0, pos[0]], [0, 1, 0, pos[1]], [0, 0, 1, pos[2]], [0, 0, 0, 1]]
    C = [[1e-5 if i == j and i < 3 else (math.pi ** 2 if i == j else 0.0) for j in range(6)] for i in range(6)]
    prov = {"segmenter": "sam3"}
    if calibrated:
        prov["covariance_calibration_id"] = "cov-cal-1"
    r = {"schema": _perc.POSE_SCHEMA, "obs_id": f"pose_{concept}", "robot_id": "xarm7_bimanual", "sensor_id": "bird_eye",
         "stamp_s": 100.0, "clock": clock, "frame": frame, "axes_frame": frame, "concept": concept, "estimator": "cylinder_handle",
         "T": T, "cov6": C, "symmetry": "yaw", "dims_m": [0.08, 0.08, 0.1], "orientation_measured": [False, False, False],
         "quality": {"flags": list(flags), "valid_depth_px": 900, "fitting_residual_m": 0.001}, "measured": True,
         "source_frames": [{"sensor_id": "bird_eye", "stamp_s": 100.0, "clock": clock, "calibration_id": "cal-1"}],
         "calibration_id": "cal-1", "target_source": "perceived", "provenance": prov,
         "grasp_frames": {"rim": {"T": T, "orientation_measured": [False, False, False], "axes_frame": frame,
                                  "status": "geometric_candidate_not_verified_grasp"}}}
    if normal is not None:
        r["surface_normal"], r["surface_normal_cov"] = list(normal), [[1e-4, 0, 0], [0, 1e-4, 0], [0, 0, 1e-4]]
    return r


class _Ctx:
    robot = "xarm7_bimanual"; map_frame = "world"; sensor_clock = "sim"
    def __init__(self, recs): self.recs = recs
    def now(self): return 100.5
    def perceive(self, concept, sensors, since): return self.recs


@pytest.fixture
def shared_validator(monkeypatch):
    calls = []
    mod = _types.ModuleType("crossbot.perception.manip")
    def validate_pose_record(r):
        calls.append(r["obs_id"])
        return [] if r.get("target_source") == "perceived" else ["target_source must be 'perceived'"]
    mod.validate_pose_record = validate_pose_record
    monkeypatch.setitem(_sys.modules, "crossbot.perception.manip", mod)
    return calls


def test_pose_v1_target_uses_shared_validator_and_keeps_observability(shared_validator):
    t = _perc.perceive(_Ctx([pose_rec()]), "detect", "cup", ["bird_eye"], require_calibrated=True)
    assert shared_validator == ["pose_cup"]
    assert t["schema"] == _perc.POSE_SCHEMA and t["pos"] == [0.5, 0.0, 0.8]
    assert t["orientation_measured"] == [False, False, False]
    assert t["grasp_candidates"]["rim"]["status"] == "geometric_candidate_not_verified_grasp"
    assert t["cov_calibration_id"] == "cov-cal-1"


@pytest.mark.parametrize("kw,why", [
    ({"clock": "wall"}, "capture clock"),
    ({"frame": "camera_color_optical_frame"}, "frame"),
    ({"flags": ["extent_truncated"]}, "quality"),
])
def test_pose_v1_refuses_clock_frame_and_bad_quality(shared_validator, kw, why):
    with pytest.raises(PrimitiveFailed) as e:
        _perc.perceive(_Ctx([pose_rec(**kw)]), "detect", "cup", ["bird_eye"])
    assert why in str(e.value)


def test_pose_v1_refused_when_shared_validator_rejects_or_is_missing(shared_validator, monkeypatch):
    with pytest.raises(PrimitiveFailed) as e:
        _perc.perceive(_Ctx([pose_rec() | {"target_source": "layout_prior"}]), "detect", "cup", ["bird_eye"])
    assert "pose-v1 invalid" in str(e.value) or "privileged" in str(e.value)
    monkeypatch.setitem(_sys.modules, "crossbot.perception.manip", None)     # import fails -> fail closed
    with pytest.raises(PrimitiveFailed) as e:
        _perc.perceive(_Ctx([pose_rec()]), "detect", "cup", ["bird_eye"])
    assert "validator unavailable" in str(e.value)


def test_uncalibrated_covariance_is_not_actuation_evidence(shared_validator):
    ctx = _Ctx([pose_rec(calibrated=False)])
    assert _perc.perceive(ctx, "detect", "cup", ["bird_eye"])["cov_calibration_id"] is None     # reading is fine
    with pytest.raises(PrimitiveFailed) as e:
        _perc.perceive(ctx, "grasp", "cup", ["bird_eye"], require_calibrated=True)
    assert "not calibrated" in str(e.value)


def test_grasp_refuses_uncalibrated_target_before_any_command(cell):
    body, gate = cell
    fb = CodePolicyFallback(xarm_factory(FakePlanner(body)), scripted("grasp('right', 'white cup')"))
    ctx = Ctx(body, gate)
    orig = ctx.perceive
    def uncalibrated(concept, sensors, since):
        out = []
        for r in orig(concept, sensors, since):
            r = dict(r); r["provenance"] = {"segmenter": "sam3"}      # no coverage calibration
            out.append(r)
        return out
    ctx.perceive = uncalibrated
    res = fb.run(ctx, "pick", {"object": "white cup", "arm": "right"}, "verification_failed")
    assert res["status"] == "failed" and not body.steps and not res["commands"]
    assert "not calibrated" in json.dumps(res)


def test_contract_with_real_pose_v1_records():
    """Runs once perception/manip.py (pose-v1, PR from perception/manip-pose) is on the branch; skipped before."""
    manip = pytest.importorskip("crossbot.perception.manip")
    import importlib
    importlib.reload(_perc)
    def Tm(x, y, z):
        return tuple(tuple(r) for r in [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]])
    cov = tuple(tuple(1e-5 if i == j and i < 3 else (math.pi ** 2 if i == j == 5 else (1e-4 if i == j else 0.0))
                      for j in range(6)) for i in range(6))
    def obs(frame="world", stamp_tf=100.0, calibrated=True):
        cap = {"parent_frame": "world", "child_frame": "bird_eye_color_optical", "T_parent_child": Tm(0, 0, 1.5),
               "stamp_s": stamp_tf, "clock": "sim", "calibration_id": "cal-1"}
        prov = (("segmenter", "sam3"),) + ((("covariance_calibration_id", "cov-cal-1"),) if calibrated else ())
        return manip.PoseObservation(obs_id="o1", robot_id="xarm7_bimanual", sensor_id="bird_eye", stamp_s=100.0, clock="sim",
            frame=frame, concept="cup", estimator="cylinder_handle", T=Tm(0.5, 0, 0.8), cov6=cov, symmetry="yaw",
            dims_m=(0.08, 0.08, 0.1), grasp_frames=(("rim", Tm(0.5, 0, 0.85)),), n_points=900, residual_m=0.001, quality=(),
            measured=True, source_frames=(("bird_eye", 100.0),), provenance=prov, valid_depth_px=900,
            capture_transform=tuple(cap.items()), calibration_id="cal-1", orientation_measured=(True, True, False))
    ctx = _Ctx([obs()]); ctx.now = lambda: 100.4
    assert manip.validate_pose_record(obs().to_record()) == []
    t = _perc.perceive(ctx, "grasp", "cup", ["bird_eye"], require_calibrated=True)
    assert t["orientation_measured"] == [True, True, False] and "rim" in t["grasp_candidates"]
    for bad, why in [(obs(stamp_tf=99.9), "stale or mismatched"), (obs(frame="bird_eye_color_optical"), "frame"),
                     (obs(calibrated=False), "not calibrated")]:
        ctx = _Ctx([bad]); ctx.now = lambda: 100.4
        with pytest.raises(PrimitiveFailed) as e:
            _perc.perceive(ctx, "grasp", "cup", ["bird_eye"], require_calibrated=True)
        assert why in str(e.value)


def _gate_for(tmp_path, body, name="c", start=True):
    log = EventLog(); log.offer("t", "test", "operator", recipient="xarm7_bimanual")
    claim = log.claim("t", "xarm7_bimanual", [], lease_s=3600)
    gate = ActuatorGate("xarm7_bimanual", body, state_dir=str(tmp_path / name),
                        fence_provider=lambda: Fence(log, "t", "xarm7_bimanual", claim["token"]))
    if start:
        start_feature(gate)                            # outcome checked by the caller through execution_blocker
    return gate


# ------------------------------------------------------------------ review of #53 @28f6e68: blocker 1 (contract report)
def test_fixture_report_is_a_real_passing_bound_symbolic_run_contract_report():
    body = FakeBody()
    rep = body.contract["body_contract"]
    assert rep["schema"] == "crossbot.body_contract/v1.1" and rep["robot"] == "xarm7_bimanual" and rep["backend"] == "symbolic"
    assert rep["takeover_ready"] and all(v["passed"] for v in rep["results"].values()), rep["results"]
    assert rep["subject"]["instance_id"] == body.contract_session.identity()["instance_id"] and rep["live_probe"]["passed"]
    assert body.steps == []                                           # the live fixture body was never commanded


@pytest.mark.parametrize("change,why", [
    (lambda c: c.pop("body_contract"), "not evidence"),
    (lambda c: (c.pop("body_contract"), c.update(capabilities=["single_actuator_owner", "session_fencing", "safe_stop_ack",
                                                               "observe_full", "ambiguous_outcome_reconciliation"])), "not evidence"),
    (lambda c: c["body_contract"]["results"]["ambiguous_outcome_reconciliation"].update(passed=False), "ambiguous_outcome_reconciliation"),
    (lambda c: c["body_contract"].update(robot="g1"), "for robot"),
    (lambda c: c["body_contract"].update(schema="crossbot.body_contract/v0"), "schema"),
    (lambda c: c["body_contract"].update(schema="crossbot.body_contract/v1"), "no session binding"),
    (lambda c: c["body_contract"].update(backend="physics"), "does not match the live session backend"),
    (lambda c: c.update(backend_kind="physics"), "declares backend 'physics' but its contract session is 'symbolic'"),
    (lambda c: c.update(backend_kind="real"), "declares backend 'real'"),
    (lambda c: c.pop("backend_kind"), "backend kind"),
    (lambda c: c.update(privileged=False), "privileged_evaluation"),
    (lambda c: c["body_contract"].update(at=0.0), "predates the live session"),
    (lambda c: c["body_contract"]["results"]["observe_full"].update(detail="edited"), "tampered"),
    (lambda c: c.pop("fallback_execution"), "does not enable"),
])
def test_execution_requires_bound_body_contract_report(tmp_path, change, why):
    from crossbot.fallback.api import execution_blocker
    body = FakeBody(); body.contract = json.loads(json.dumps(body.contract)); change(body.contract)
    gate = _gate_for(tmp_path, body)
    try:
        assert why in (execution_blocker(Ctx(body, gate)) or ""), execution_blocker(Ctx(body, gate))
    finally:
        gate.close()


def test_symbolic_report_refused_outside_privileged_evaluation(cell):
    from crossbot.fallback.api import execution_blocker
    body, gate = cell
    ctx = Ctx(body, gate)
    assert execution_blocker(ctx) is None
    ctx.execution_mode = "deployment"
    assert "privileged_evaluation" in execution_blocker(ctx)


def test_contract_read_from_adapter_under_runtime_guarded_body(tmp_path):
    from crossbot.fallback.api import execution_blocker
    class Guarded:                                  # shape of crossbot.runtime.robot.GuardedBody (#58): adapter at .b
        def __init__(self, b): self.b = b
        def observe(self): return self.b.observe()
        def observe_full(self): return self.b.observe_full()
        def safe_stop(self): return self.b.safe_stop()
        def execute(self, step): return self.b.execute(step)
    body = FakeBody(); gate = _gate_for(tmp_path, Guarded(body))
    try:
        assert execution_blocker(Ctx(body, gate)) is None
        body.contract = dict(body.contract, body_contract=None)
        assert "no crossbot.body_contract report" in execution_blocker(Ctx(body, gate))
    finally:
        gate.close()


def test_session_on_the_guarded_wrapper_itself_is_refused(tmp_path):
    from crossbot.fallback.api import execution_blocker
    class Guarded:
        def __init__(self, b):
            self.b = b
            self.contract_session = ContractSession(self, "wrapper-session", "symbolic")   # a wrapper must not hold one
        def observe(self): return self.b.observe()
        def observe_full(self): return self.b.observe_full()
        def safe_stop(self): return self.b.safe_stop()
        def execute(self, step): return self.b.execute(step)
    body = FakeBody(); gate = _gate_for(tmp_path, Guarded(body))
    try:
        assert "no genuine ContractSession" in (execution_blocker(Ctx(body, gate)) or "")
        assert body.steps == []
    finally:
        gate.close()


# ------------------------------------------------------------------ blocker 2: depth frame / world freshness and identity
def _move(body, gate, planner, ctx=None):
    fb = CodePolicyFallback(xarm_factory(planner), scripted("move_to('right', [0.3, 0.1, 1.0])"))
    return fb.run(ctx or Ctx(body, gate), "move_arm_to", {"arm": "right", "target": "tray"}, "timeout")


@pytest.mark.parametrize("frame_change,why", [
    ({"stamp": None}, "no capture stamp"), ({"stamp": 90.0}, "s old"), ({"stamp": 105.0}, "future"),
    ({"stamp": float("nan")}, "invalid"), ({"clock": "wall"}, "capture clock"), ({"clock": None}, "capture clock")])
def test_stale_unstamped_or_foreign_clock_depth_frames_never_build_a_world(cell, frame_change, why):
    body, gate = cell
    planner = FakePlanner(body)
    class C(Ctx):
        def observe_full(self):
            o = super().observe_full(); o["frames"] = [dict(f, **frame_change) for f in o["frames"]]; return o
    res = _move(body, gate, planner, C(body, gate))
    assert res["status"] == "failed" and why in json.dumps(res) and not body.steps
    assert not [op for op, _ in planner.calls if op == "depth_update"]


def test_mixed_fresh_and_stale_frames_are_refused(cell):
    body, gate = cell
    planner = FakePlanner(body)
    class C(Ctx):
        def observe_full(self):
            o = super().observe_full(); o["frames"] = o["frames"] + [dict(o["frames"][0], sensor="left_wrist", stamp=95.0)]; return o
    res = _move(body, gate, planner, C(body, gate))
    assert res["status"] == "failed" and "stale or unstamped" in json.dumps(res) and not body.steps


def test_no_sensor_clock_refuses_world(cell):
    body, gate = cell
    ctx = Ctx(body, gate); ctx.sensor_clock = None
    res = _move(body, gate, FakePlanner(body), ctx)
    assert res["status"] == "failed" and "no sensor clock" in json.dumps(res) and not body.steps


@pytest.mark.parametrize("kw,why", [
    ({"plan_world_id": "dw_other"}, "not the world just built"), ({"dry_world_id": "dw_other"}, "another collision world"),
    ({"world_stamp": 90.0}, "s old"), ({"world_n_frames": 3}, "integrated 3 frames"), ({"world_stamp": 99.0}, "newest frame"),
    ({"world_source": "layout_cuboids"}, "not a measured depth world")])
def test_world_identity_and_freshness_checked_before_any_command(cell, kw, why):
    body, gate = cell
    res = _move(body, gate, FakePlanner(body, **kw))
    assert res["status"] == "failed" and why in json.dumps(res), res["reason"]
    assert [s for s in body.steps if s["action"] == "follow_trajectory"] == []


def test_plan_world_goes_stale_between_build_and_plan(cell):
    body, gate = cell
    class C(Ctx):
        def now(self):                          # sensor clock advances past max_age between depth_update and planning
            self.calls = getattr(self, "calls", 0) + 1
            return self.t if self.calls <= 2 else self.t + 5.0
    res = _move(body, gate, FakePlanner(body), C(body, gate))
    assert res["status"] == "failed" and "s old" in json.dumps(res) and not body.steps


# ------------------------------------------------------------------ blocker 3: dry run scope
@pytest.mark.parametrize("scope", [{"side": "left", "other_arm": True, "attached": False},
                                   {"side": "right", "other_arm": False, "attached": False},
                                   {"side": "right", "other_arm": True, "attached": True}, {}])
def test_dry_run_must_cover_side_other_arm_and_attachment(cell, scope):
    body, gate = cell
    res = _move(body, gate, FakePlanner(body, dry_scope=scope))
    assert res["status"] == "failed" and "dry run did not cover" in json.dumps(res)
    assert [s for s in body.steps if s["action"] == "follow_trajectory"] == []


def test_dry_run_receives_other_arm_and_held_object(cell):
    body, gate = cell
    planner = FakePlanner(body)
    res = CodePolicyFallback(xarm_factory(planner), scripted(PICK_PLACE)).run(
        Ctx(body, gate), "handover", {"object": "white cup", "target": "tray", "arm": "right"}, "verification_failed")
    assert res["status"] == "succeeded", res
    checks = [k for op, k in planner.calls if op == "depth_check"]
    assert checks and all(k["side"] == "right" and k["other_q"] is not None for k in checks)
    held = [k for k in checks if k.get("attach")]
    assert held and all(k["attach"]["box"]["dims"] == [0.08, 0.08, 0.1] for k in held)   # measured extent, from perception


# ------------------------------------------------------------------ blocker 4: no invented geometry
def test_place_without_tracked_held_object_refuses_even_if_gripper_reads_closed(cell):
    body, gate = cell
    body.grip["right"] = 0.7                    # gripper reads closed on something, but this program measured nothing
    planner = FakePlanner(body)
    res = CodePolicyFallback(xarm_factory(planner), scripted("place('right', 'white cup', 'tray')")).run(
        Ctx(body, gate), "place", {"object": "white cup", "target": "tray", "arm": "right"}, "primary_failed")
    assert res["status"] == "failed" and "measured held-object pose" in json.dumps(res) and not body.steps
    assert not [k for op, k in planner.calls if k.get("attach") and k["attach"]["box"]["pos"] == [0, 0, 0]]


@pytest.mark.parametrize("concept,extent", [("white cup", None), ("white cup", [0.08, 0.0, 0.1]), ("tray", None)])
def test_missing_measured_extent_refuses_instead_of_default_box(cell, concept, extent):
    body, gate = cell
    class C(Ctx):
        def perceive(self, c, s, since):
            out = super().perceive(c, s, since)
            return [dict(r, extent_m=extent) for r in out] if c == concept else out
    planner = FakePlanner(body)
    res = CodePolicyFallback(xarm_factory(planner), scripted(PICK_PLACE)).run(
        C(body, gate), "handover", {"object": "white cup", "target": "tray", "arm": "right"}, "verification_failed")
    assert res["status"] in ("failed", "ambiguous") and "extent" in json.dumps(res)
    assert not [k for op, k in planner.calls if op == "depth_update" and any(
        b["max"][0] - b["min"][0] > 0.2 for b in k.get("carve", []))]          # no invented 8 cm default boxes either


# ------------------------------------------------------------------ blocker 5: press direction
class PressCtx(Ctx):
    normal, normal_cov, calibrated = [1.0, 0.0, 0.0], [[1e-4, 0, 0], [0, 1e-4, 0], [0, 0, 1e-4]], True

    def check_effect(self, effect, subject):
        """Fixture stand-in for the adapter's measured press effect (machine state): a press stroke reached the body."""
        hit = effect == "pressed" and any(s["action"] == "follow_trajectory" for s in self.body_raw.steps)
        return {"verified": hit, "reason": f"fixture press effect for {subject}: {'stroke executed' if hit else 'no stroke'}",
                "evidence": ["fixture_press_effect"]}
    def perceive(self, c, s, since):
        if c != "brew button":
            return super().perceive(c, s, since)
        r = rec(c, [0.6, 0.0, 1.0], stamp=self.t, extent_m=[0.02, 0.02, 0.01], normal=self.normal, normal_cov=self.normal_cov)
        if not self.calibrated:
            r["provenance"] = {"segmenter": "sam3"}
        return [r]


def _press(body, gate, ctx):
    return CodePolicyFallback(xarm_factory(FakePlanner(body)), scripted("press('right', 'brew button')")).run(
        ctx, "press", {"button": "brew button", "arm": "right"}, "primary_failed")


def test_press_with_measured_calibrated_normal_executes(cell):
    body, gate = cell
    res = _press(body, gate, PressCtx(body, gate))
    assert [s["action"] for s in body.steps][:2] == ["gripper", "follow_trajectory"], res


@pytest.mark.parametrize("attrs,why", [
    ({"normal_cov": None}, "no covariance"), ({"normal_cov": [[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]]}, "too uncertain"),
    ({"normal_cov": [[1e-4, 1e-3, 0], [0, 1e-4, 0], [0, 0, 1e-4]]}, "PSD"), ({"normal_cov": [[1e-4]]}, "PSD"),
    ({"normal": None}, "no measured face normal"), ({"normal": [0.0, 0.0, 0.0]}, "unit"), ({"normal": [float("nan"), 0, 1]}, "unit"),
    ({"normal": [3.0, 0.0, 0.0]}, "unit")])
def test_press_refuses_unmeasured_or_uncalibrated_normal(cell, attrs, why):
    body, gate = cell
    ctx = PressCtx(body, gate)
    for k, v in attrs.items():
        setattr(ctx, k, v)
    res = _press(body, gate, ctx)
    assert res["status"] == "failed" and why in json.dumps(res) and not body.steps, res["reason"]


def test_press_normal_from_uncalibrated_record_never_drives_motion(cell):
    body, gate = cell
    ctx = PressCtx(body, gate); ctx.calibrated = False
    res = _press(body, gate, ctx)
    assert res["status"] == "failed" and "not calibrated" in json.dumps(res) and not body.steps


def test_press_bare_surface_normal_vector_is_not_enough(cell):
    body, gate = cell
    ctx = PressCtx(body, gate); ctx.normal = None
    ctx.surface_normal = lambda concept, b: np.array([1.0, 0.0, 0.0])       # numpy, no covariance
    res = _press(body, gate, ctx)
    assert res["status"] == "failed" and "no covariance" in json.dumps(res) and not body.steps
    ctx.surface_normal = lambda concept, b: {"normal": np.array([1.0, 0.0, 0.0]), "normal_cov": np.eye(3) * 1e-4, "calibration_id": "cov-cal-2"}
    res = _press(body, gate, ctx)
    assert any(s["action"] == "follow_trajectory" for s in body.steps), res



# ------------------------------------------------------------------ re-review r5 F3: the held object follows the gripper
F3 = "grasp('right', 'white cup')\nmove_to('right', [0.0, 0.35, 1.1])\nplace('right', 'white cup', 'tray')"


def _attached_calls(planner):
    out = []
    for op, kw in planner.calls:
        if op in ("depth_plan_pose", "depth_plan_line", "depth_check") and kw.get("attach"):
            q0 = kw.get("q_start") if op != "depth_check" else kw["q"][0]
            out.append((op, np.asarray(kw["attach"]["box"]["pos"]), np.asarray(q0[:3]), kw))
    return out


def test_held_object_attachment_follows_the_gripper_through_move_and_place(cell):
    body, gate = cell
    planner = FakePlanner(body)
    res = CodePolicyFallback(xarm_factory(planner), scripted(F3)).run(
        Ctx(body, gate), "handover", {"object": "white cup", "target": "tray", "arm": "right"}, "verification_failed")
    assert res["status"] == "succeeded", res
    seen = _attached_calls(planner)
    ops = [op for op, *_ in seen]
    # grasp lift, move_to (plan + dry run), place approach and descent (plan + dry run) all carry the cup
    assert ops.count("depth_check") >= 4 and "depth_plan_pose" in ops and "depth_plan_line" in ops
    for op, box, tcp, kw in seen:          # FakeBody holds the cup 2 cm below the TCP: the model must say the same
        assert np.allclose(box, tcp + [0, 0, -0.02], atol=1e-6), (op, box.tolist(), tcp.tolist())
    move = [(box, tcp) for op, box, tcp, kw in seen if np.allclose(kw.get("goal", {}).get("pos", [9, 9, 9]), [0.0, 0.35, 1.1])]
    assert move and np.allclose(move[0][0], move[0][1] + [0, 0, -0.02])
    descent = [box for op, box, tcp, kw in seen if op == "depth_plan_line"][-1]
    assert np.linalg.norm(descent - [0.30, 0.10, 0.90]) > 0.05          # not the grasp-time world pose (reviewer probe F3)


def test_carving_uses_the_held_object_current_pose(cell):
    body, gate = cell
    planner = FakePlanner(body)
    CodePolicyFallback(xarm_factory(planner), scripted(F3)).run(
        Ctx(body, gate), "handover", {"object": "white cup", "target": "tray", "arm": "right"}, "verification_failed")
    ups = [(k, body_q) for (op, k), body_q in zip(planner.calls, range(len(planner.calls))) if op == "depth_update"]
    later = [k for k, _ in ups][2:]                                      # after the grasp: a cup is held
    held_boxes = [b for k in later for b in k["carve"] if abs((b["max"][0] - b["min"][0]) - (0.08 + 0.03)) < 1e-6]
    assert held_boxes and not any(np.allclose([(b["min"][i] + b["max"][i]) / 2 for i in range(3)], [0.30, 0.10, 0.90], atol=1e-3)
                                  for b in held_boxes[1:])


def test_no_forward_kinematics_refuses_grasp_before_any_command(cell):
    body, gate = cell
    res = CodePolicyFallback(xarm_factory(FakePlanner(body, fk=False)), scripted("grasp('right', 'white cup')")).run(
        Ctx(body, gate), "pick", {"object": "white cup", "arm": "right"}, "primary_failed")
    assert res["status"] == "failed" and "forward kinematics" in json.dumps(res) and not body.steps



# ---- deployment memory integration (issue #11 x #53): target provenance negatives, zero commands ----
@pytest.mark.parametrize("mutate,why", [
    (lambda r: (r.pop("provenance"), r.pop("source", None)), "unknown provenance"),
    (lambda r: r.update(provenance={"source": "layout_prior"}), "privileged"),
    (lambda r: r.update(provenance={"source": "privileged_sim"}), "privileged"),
    (lambda r: r.update(source="authored"), "privileged"),
    (lambda r: r.update(robot_id="g1"), "another robot"),
    (lambda r: r.update(stamp_s=r["stamp_s"] - 60.0), "old"),
], ids=["unknown", "layout", "privileged_sim", "authored", "wrong_robot", "stale"])
def test_untrusted_target_refused_before_any_command(cell, mutate, why):
    body, gate = cell
    fb = CodePolicyFallback(xarm_factory(FakePlanner(body)), scripted("grasp('right', 'white cup')"))
    ctx = Ctx(body, gate)
    orig = ctx.perceive

    def bad(concept, sensors, since):
        out = []
        for r in orig(concept, sensors, since):
            r = dict(r); mutate(r); out.append(r)
        return out
    ctx.perceive = bad
    res = fb.run(ctx, "pick", {"object": "white cup", "arm": "right"}, "verification_failed")
    assert res["status"] == "failed" and not body.steps and not res["commands"]
    assert why in json.dumps(res)
