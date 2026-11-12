"""In-process symbolic body adapter for the S7/E4 harness (privileged_evaluation only).

Same adapter as tests/test_decentralized_runtime.Body (copied, not imported: tests are not a library): the robot's
readiness evidence is a REAL body_contract/v1.1 report from run_contract(case, bind=<this instance>), so actuator
takeover goes through the unchanged require_backend()/feature-gate path. Two experiment hooks, both outside the
runtime: `after_execute(robot, step, out)` lets the scheduler interleave other robots while this action is "in
progress" (cooperative concurrency on one thread, deterministic), and may raise RobotStopped to kill the process
mid-action (the command already reached the world, its outcome never recorded)."""
from __future__ import annotations
import threading, time, uuid
from typing import Any, Callable, Dict, Optional

from ...agent.actuation import catalog_effects
from ...agent.body_contract import ContractCase, ContractSession, run_contract
from ...core.envpack import load_envpack
from ...core.resume import load_resumes
from ...core.world import SymbolicWorld
from ...skills.catalog import load_catalog
from ...skills.registry import load_registry

SENSOR_PERIOD_S = 1e-3


class RobotStopped(BaseException):
    """The robot's process stopped (killed / powered down). BaseException so no runtime handler swallows it."""


def world_session(w):
    sid = getattr(w, "_contract_session_id", None)
    if sid is None:
        sid = w._contract_session_id = f"symbolic-world-{uuid.uuid4().hex[:10]}"
    return sid


class SymBody:
    contract = {"backend": "symbolic_world_in_process", "backend_kind": "symbolic", "privileged": True,
                "purpose": "S7/E4 protocol experiment only", "clock": "symbolic_world_t (privileged_evaluation only)",
                "stamp_policy": "receipt_clock"}
    sensor_clock = "symbolic_world_t"
    BACKEND_KIND = "symbolic"

    def __init__(self, w, r, after_execute: Optional[Callable] = None):
        self.w, self.r, self.calls = w, r, []
        self._stopped = threading.Event()
        self.after_execute = after_execute
        self.contract_session = ContractSession(self, world_session(w), self.BACKEND_KIND,
                                                current_session_id=lambda: world_session(self.w))

    def now(self):
        return self.w.t

    def safe_stop(self):
        self._stopped.set()
        return {"acknowledged": True, "quiescent": True}

    def observe(self):
        return self.w.observe(self.r, delta=False)

    def observe_full(self):
        self.w.t += SENSOR_PERIOD_S
        return {**self.w.observe(self.r, delta=False), "stamp": self.w.t}

    def execute(self, step):
        if step.get("action") == "contract_hold":
            self._stopped.clear()
            self._stopped.wait(float((step.get("args") or {}).get("s", 3.0)))
            return {"success": True, "failure_reason": None, "facts": [], "entities": [], "evidence": []}
        self.calls.append(step["action"])
        out = self.w.execute(self.r, step)
        if out.get("success") and out.get("skill") in ("survey", "inspect"):
            out["seen_facts"] = self.w.observe(self.r, delta=False)["facts"]
        if self.after_execute is not None:
            self.after_execute(self.r, step, out)
        return out


CONTRACT_STEPS = {"xarm7_bimanual": {"action": "press", "target": "coffee_machine", "args": {}},
                  "go2": {"action": "navigate_to", "target": "table_a", "args": {}},
                  "g1": {"action": "open_door", "target": "g1_dock", "args": {}}}


def new_world(pack_name: str = "coffee_lab"):
    pack = load_envpack(pack_name)
    cat, res = load_catalog(), load_resumes()
    return SymbolicWorld(pack, res, cat, load_registry(pack.registry))


def bind_report(body: SymBody):
    """crossbot.agent.body_contract.run_contract bound to the live instance (clone checks on fresh worlds)."""
    cat = load_catalog()

    def iso():
        w = new_world()
        return lambda: SymBody(w, body.r)
    case = ContractCase(robot=body.r, setup=iso, step=CONTRACT_STEPS[body.r], effects=catalog_effects(cat, body.r),
                        long_step={"action": "contract_hold", "target": None, "args": {"s": 3.0}}, backend=SymBody.BACKEND_KIND)
    return run_contract(case, bind=body)
