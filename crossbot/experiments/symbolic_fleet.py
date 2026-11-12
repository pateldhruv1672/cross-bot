"""Privileged symbolic fleet for strategy experiments S12/S13 (docs/strategies/S12.md, S13.md).

PRIVILEGED EVALUATION ONLY. The adapter below reads and changes the SymbolicWorld directly (ground truth). It exists so
the REAL runtime (crossbot.runtime.robot.RobotRuntime, ActuatorGate, EventLog, shared canvas) can be exercised in labelled
protocol experiments. A deployment runtime refuses it (privileged contract), and its body_contract report is a real
run_contract() report of backend kind 'symbolic', which report_problem() accepts only in privileged_evaluation.
Same adapter semantics as the runtime protocol tests (tests/test_decentralized_runtime.py Body); nothing here is
physics, Isaac or hardware evidence.
"""
from __future__ import annotations
import threading, time, uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from ..agent.actuation import catalog_effects
from ..agent.body_contract import ContractCase, ContractSession, run_contract
from ..core.envpack import load_envpack
from ..core.resume import load_resumes
from ..core.world import SymbolicWorld
from ..memory.canvas import SharedCanvas
from ..memory.events import EventLog
from ..runtime.logclient import HandoverLog
from ..runtime.retrieval import RecentRetriever
from ..skills.catalog import load_catalog
from ..skills.registry import load_registry
from ..tasks import handover as H

SENSOR_PERIOD_S = 1e-3
LABEL = "privileged_evaluation/symbolic_world (no physics, no hardware)"

# Side-effecting contract steps (body_contract ambiguous_outcome_reconciliation needs one). Go2 has only idempotent
# skills, so its report does not pass and code-as-policy / takeover stay blocked for it, as the contract says.
CONTRACT_STEPS = {"xarm7_bimanual": {"action": "press", "target": "coffee_machine", "args": {}},
                  "go2": {"action": "navigate_to", "target": "table_a", "args": {}},
                  "g1": {"action": "open_door", "target": "g1_dock", "args": {}},
                  "h1": {"action": "navigate_to", "target": "table_a", "args": {}}}


def world_session(w) -> str:
    sid = getattr(w, "_contract_session_id", None)
    if sid is None:
        sid = w._contract_session_id = f"symbolic-world-{uuid.uuid4().hex[:10]}"
    return sid


class PrivilegedSymbolicBody:
    """In-process symbolic adapter (privileged). Fault hooks for S13 fault injection: `fail_on` (skill names whose
    commands fail with an actuator fault), `crash_after` (raise after dispatching that skill), `freeze`."""
    contract = {"backend": "symbolic_world_in_process", "backend_kind": "symbolic", "privileged": True,
                "purpose": "strategy experiments (privileged evaluation only)", "clock": "symbolic_world_t (privileged_evaluation only)",
                "stamp_policy": "receipt_clock"}
    sensor_clock = "symbolic_world_t"
    BACKEND_KIND = "symbolic"

    def __init__(self, w, r):
        self.w, self.r = w, r
        self.calls: List[str] = []
        self.fail_on: set = set()
        self.fail_nth: Dict[str, int] = {}          # skill -> fail its n-th dispatch (1-based)
        self._dispatches: Dict[str, int] = {}
        self.crash_after: Optional[str] = None
        self.freeze = None
        self._stopped = threading.Event()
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
        if self.freeze is not None:
            return self.freeze
        self.w.t += SENSOR_PERIOD_S
        return {**self.w.observe(self.r, delta=False), "stamp": self.w.t}

    def execute(self, step):
        if step.get("action") == "contract_hold":
            self._stopped.clear()
            self._stopped.wait(float((step.get("args") or {}).get("s", 3.0)))
            return {"success": True, "failure_reason": None, "facts": [], "entities": [], "evidence": []}
        a = step.get("action")
        self._dispatches[a] = self._dispatches.get(a, 0) + 1
        if a in self.fail_on or self.fail_nth.get(a) == self._dispatches[a]:
            return {"success": False, "failure_reason": "injected actuator fault", "facts": [], "entities": [], "evidence": []}
        self.calls.append(step["action"])
        out = self.w.execute(self.r, step)
        if out.get("success") and out.get("skill") in ("survey", "inspect"):
            out["seen_facts"] = self.w.observe(self.r, delta=False)["facts"]
        if self.crash_after == step["action"]:
            self.crash_after = None
            raise RuntimeError(f"injected process crash after sending {step['action']}")
        return out


def new_world(pack=None, deployments=None) -> SymbolicWorld:
    pack = pack or load_envpack("coffee_lab")
    return SymbolicWorld(pack, load_resumes(), load_catalog(), load_registry(pack.registry), deployments=deployments)


def bind_report(body, cls=None, pack=None, deployments=None):
    """The real run_contract() bound to the LIVE adapter `body`, clone checks on fresh symbolic worlds."""
    cls = cls or type(body)
    cat = load_catalog()

    def iso():
        w = new_world(pack, deployments)
        return lambda: cls(w, body.r)
    case = ContractCase(robot=body.r, setup=iso, step=CONTRACT_STEPS[body.r], effects=catalog_effects(cat, body.r),
                        long_step={"action": "contract_hold", "target": None, "args": {"s": 3.0}}, backend=cls.BACKEND_KIND)
    return run_contract(case, bind=body)


class Clock:
    def __init__(self, t: float = 1.0e9):
        self.t = t

    def __call__(self):
        return self.t


class Fleet:
    """Robots, world, log and canvas of one privileged symbolic run (in-process, in-memory EventLog)."""

    def __init__(self, pack, w, log, ev, canvas, rts, bodies, clock, state_dir):
        self.pack, self.w, self.log, self.ev, self.canvas, self.rts, self.bodies, self.clock, self.dir = \
            pack, w, log, ev, canvas, rts, bodies, clock, state_dir

    def spin(self, until: Callable[[], bool], n: int = 80, skip: Iterable[str] = ()) -> bool:
        skip = set(skip)
        for _ in range(n):
            for r, rt in list(self.rts.items()):
                if r not in skip:
                    rt.tick()
            if until():
                return True
        return False

    def events(self) -> List[Dict[str, Any]]:
        return self.log.poll_all(0, 5000)

    def request(self, kind: str, params: Optional[Dict[str, Any]] = None, producer: str = "operator", salt: str = "exp") -> str:
        pl = H.make_payload(self.pack, kind, params or {})
        tid = H.task_id_for(producer, kind, pl["params"], salt)
        self.log.offer(tid, kind, producer, payload=pl, required_capabilities=pl["required_skills"], refs=pl["refs"],
                       event_id=f"{tid}:offer")
        return tid

    def journals(self) -> Dict[str, List[Dict[str, Any]]]:
        import json
        out = {}
        for r, rt in self.rts.items():
            p = Path(rt.journal)
            out[r] = [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
        return out

    def actuation_journals(self) -> Dict[str, List[Dict[str, Any]]]:
        out = {}
        for r, rt in self.rts.items():
            gate = getattr(rt, "actuator", None)
            out[r] = list(gate.journal.records) if gate is not None else []
        return out

    def close(self):
        for rt in self.rts.values():
            gate = getattr(rt, "actuator", None)
            if gate is not None:
                try:
                    gate.close()
                except Exception:
                    pass


def build_fleet(state_dir, robots=("go2", "g1", "xarm7_bimanual"), pack=None, *, runtime_cls=None, runtime_kw=None,
                per_robot_kw=None, deployments=None, contract_extra=None, defer_s: Optional[float] = None,
                duty_every: Optional[float] = None) -> Fleet:
    """runtime_cls defaults to RobotRuntime; runtime_kw go to every robot, per_robot_kw[robot] to one robot.
    contract_extra adds declaration fields (e.g. mode=simulation, fallback_execution=True for privileged code-agent runs)."""
    from ..runtime.robot import RobotRuntime
    pack = (pack or load_envpack("coffee_lab")).model_copy(deep=True)
    if duty_every is not None:
        for d in pack.duties:
            d.every_s = duty_every
    if defer_s is not None:
        for k in pack.handovers.values():
            k.defer_s = defer_s
    cat, res = load_catalog(), load_resumes()
    reg = load_registry(pack.registry)
    w = SymbolicWorld(pack, res, cat, reg, deployments=deployments)
    clock = Clock()
    ev = EventLog(None, "t", clock=clock,
                  validator=lambda kind, p, refs: ("; ".join(H.validate_payload(pack, p, known=refs)) or None) if p.get("schema") else None)
    log, canvas = HandoverLog(ev), SharedCanvas()
    bodies = {r: PrivilegedSymbolicBody(w, r) for r in robots}
    for r, b in bodies.items():
        b.contract = {**PrivilegedSymbolicBody.contract, **(contract_extra or {}), "body_contract": bind_report(b, pack=pack, deployments=deployments)}
    cls = runtime_cls or RobotRuntime
    rts = {}
    for r in robots:
        kw = dict(state_dir=state_dir, retriever_factory=RecentRetriever, claim_jitter_s=0, execution_mode="privileged_evaluation")
        kw.update(runtime_kw or {}); kw.update((per_robot_kw or {}).get(r, {}))
        rts[r] = cls(r, pack, log, canvas, bodies[r], **kw)
    for rt in rts.values():
        rt.start()
    return Fleet(pack, w, log, ev, canvas, rts, bodies, clock, Path(state_dir))
