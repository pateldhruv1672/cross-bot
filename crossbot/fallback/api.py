"""Whitelisted robot API exposed to generated programs.

A RobotAPI subclass declares primitives with @primitive. Generated code sees only the wrapped primitives plus pure
utilities (offset, distance, say). Wrappers enforce a primitive budget, record a trace (arguments, result summary,
duration, evidence ids) and convert backend refusals into PrimitiveFailed, which stops the program. Results are plain
dicts/lists/floats so the program needs no attribute access.

Actuating primitives never touch a body directly: they call self.ctx.body.execute(step), and ctx.body is the robot's
ActuatorGate (crossbot/agent/actuation.py: single owner, journal, claim fence, watchdog stop).
"""
from __future__ import annotations
import math, time
from typing import Any, Callable, Dict, List, Optional

ARMS = ("left", "right")


class PrimitiveFailed(Exception):
    def __init__(self, primitive: str, reason: str, actuated: bool = False, evidence: Optional[List[str]] = None):
        super().__init__(f"{primitive}: {reason}")
        self.primitive, self.reason, self.actuated, self.evidence = primitive, reason, actuated, list(evidence or [])


def primitive(doc: str, actuates: bool = False):
    """Mark a method as a program-callable primitive. doc = one-line signature + meaning for the prompt."""
    def deco(fn):
        fn._primitive = {"doc": doc, "actuates": actuates}
        return fn
    return deco


def offset(pose, dx=0.0, dy=0.0, dz=0.0):
    """pose dict or [x, y, z] -> same kind shifted in the world frame (orientation unchanged)."""
    if isinstance(pose, dict):
        q = dict(pose); p = list(pose["pos"]); q["pos"] = [p[0] + dx, p[1] + dy, p[2] + dz]; return q
    return [pose[0] + dx, pose[1] + dy, pose[2] + dz]


def distance(a, b):
    pa = a["pos"] if isinstance(a, dict) else a
    pb = b["pos"] if isinstance(b, dict) else b
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(pa, pb)))


class RobotAPI:
    robot_label = "robot"
    skills: Dict[str, str] = {}                     # skill -> instruction template (str.format(**params))
    max_primitives = 40

    def __init__(self, ctx, clock: Callable[[], float] = time.monotonic):
        self.ctx, self.clock = ctx, clock
        self.trace: List[Dict[str, Any]] = []
        self.said: List[str] = []
        self.actuated = False
        self.commands: List[str] = []
        self.evidence: List[str] = []

    # -------- introspection used by the prompt / sandbox
    def _prims(self) -> Dict[str, Any]:
        out = {}
        for k in dir(type(self)):
            f = getattr(type(self), k, None)
            if callable(f) and hasattr(f, "_primitive"):
                out[k] = f
        return out

    def primitive_names(self) -> List[str]:
        return sorted(self._prims())

    def utility_names(self) -> List[str]:
        return ["distance", "offset", "say"]

    def callable_names(self) -> List[str]:
        return self.primitive_names() + self.utility_names()

    def signatures(self) -> List[str]:
        return [f._primitive["doc"] for _, f in sorted(self._prims().items())] + [
            "offset(pose, dx, dy, dz) -> pose shifted in the world frame (metres)", "distance(a, b) -> metres",
            "say(text) -> report progress"]

    def examples(self) -> str:
        return ""

    def instruction(self, skill: str, params: Dict[str, Any]) -> str:
        if skill not in self.skills:
            raise KeyError(skill)
        return self.skills[skill].format(**{k: v for k, v in params.items()})

    def verify_skill(self, skill: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Fresh-observation check of the skill effect after the program. {'verified': True|False|None, 'reason', 'evidence'}."""
        return {"verified": None, "reason": "no skill-level verifier", "evidence": []}

    # -------- runtime
    def exported(self) -> Dict[str, Callable]:
        api = {name: self._wrap(name, getattr(self, name), meta._primitive) for name, meta in self._prims().items()}
        api["offset"], api["distance"] = offset, distance
        api["say"] = lambda text: (self.said.append(str(text)[:300]), None)[1]
        return api

    def _wrap(self, name, fn, meta):
        def call(*args, **kwargs):
            n = sum(1 for t in self.trace if t["kind"] == "primitive")
            if n >= self.max_primitives:
                raise PrimitiveFailed(name, f"primitive budget of {self.max_primitives} calls exceeded", self.actuated)
            t0 = self.clock()
            rec = {"kind": "primitive", "name": name, "args": _short(args), "kwargs": _short(kwargs), "actuates": meta["actuates"]}
            self.trace.append(rec)
            try:
                res = fn(*args, **kwargs)
            except PrimitiveFailed as e:
                rec.update(ok=False, reason=e.reason, s=round(self.clock() - t0, 3), evidence=e.evidence)
                e.actuated = e.actuated or self.actuated
                raise
            rec.update(ok=True, s=round(self.clock() - t0, 3), result=_short(res))
            return res
        call.__name__ = name
        return call

    def _execute(self, prim: str, step: Dict[str, Any]) -> Dict[str, Any]:
        """Send one validated command through the ActuatorGate; refuse unless the gate reports success."""
        body = getattr(self.ctx, "body", None)
        why = execution_blocker(self.ctx)
        if why:
            raise PrimitiveFailed(prim, f"execution disabled: {why}")
        before = self.actuated
        self.actuated = True                               # dispatch can move and then throw; never regenerate in that case
        try:
            res = body.execute(step)                      # ActuatorGate: {success, failure_reason, not_executed?, ambiguous?, cmd_id?}
        except Exception as e:
            raise PrimitiveFailed(prim, "dispatch outcome unknown: " + type(e).__name__, actuated=True) from None
        moved = (not res.get("not_executed")) or bool(res.get("ambiguous"))
        self.actuated = before or moved
        cid = res.get("cmd_id") or res.get("ambiguous")
        if cid:
            self.commands.append(cid)
        if not res.get("success"):
            raise PrimitiveFailed(prim, f"{step.get('action')} not successful: {res.get('failure_reason') or res.get('error') or 'no reason'}",
                                  actuated=moved)
        return res


# Execution evidence is a crossbot.body_contract/v1 report from run_contract() (PR #57), checked with the shared
# missing_capabilities(); the capability names are main's CAPABILITIES, never a local copy. A list of names in the
# adapter's declaration is NOT evidence. Binding and backend policy match the runtime's readiness rule (#58 round 5):
# report.robot == this robot, report.backend == the adapter's declared backend_kind, valid recent report time;
# 'symbolic' only for a privileged adapter in a privileged_evaluation runtime, 'physics' accepted, 'real' refused
# (no hardware motion authorized). body_contract/v1 has no session field: the report cannot be bound to the actuator
# session in use (open item, schema owner agent_safety).
BACKEND_KINDS = ("symbolic", "physics", "real")
MAX_REPORT_AGE_S = 7 * 24 * 3600.0


def _backend_and_contract(gate):
    """The adapter under the gate and its declaration. The runtime (#58) wraps the adapter in a GuardedBody whose
    adapter is `.b`; the declaration is read from the concrete adapter, never synthesised."""
    backend = getattr(gate, "body", None)
    contract = getattr(backend, "contract", None)
    inner = getattr(backend, "b", None)
    if not isinstance(contract, dict) and inner is not None and isinstance(getattr(inner, "contract", None), dict):
        contract = inner.contract
    return backend, contract


def body_contract_report(contract) -> Optional[Dict[str, Any]]:
    """The adapter's report: the declaration itself when it carries a schema, else contract['body_contract']."""
    if not isinstance(contract, dict):
        return None
    if contract.get("schema") is not None:
        return contract
    rep = contract.get("body_contract")
    return rep if isinstance(rep, dict) else None


def contract_report_problem(contract, robot: Optional[str], execution_mode: Optional[str] = None,
                            now: Optional[float] = None) -> Optional[str]:
    """None when the adapter carries a passing body_contract/v1 report bound to this robot and its backend kind."""
    from crossbot.agent.body_contract import SCHEMA, missing_capabilities
    rep = body_contract_report(contract)
    if rep is None:
        return "backend has no crossbot.body_contract/v1 report (run_contract); a declared capability list is not evidence"
    if rep.get("schema") != SCHEMA:
        return f"body contract schema {rep.get('schema')!r} is not {SCHEMA}"
    missing = missing_capabilities(rep)
    if missing:
        return "body contract report has not passed: " + ", ".join(missing)
    if not robot or rep.get("robot") != robot:
        return f"body contract report is for robot {rep.get('robot')!r}, not {robot!r}"
    kind = contract.get("backend_kind")
    if kind not in BACKEND_KINDS:
        return "adapter declares no backend kind (symbolic | physics | real)"
    if rep.get("backend") != kind:
        return f"body contract report backend {rep.get('backend')!r} does not match the adapter's backend kind {kind!r}"
    if kind == "symbolic" and not (execution_mode == "privileged_evaluation" and contract.get("privileged") is True):
        return "a symbolic body contract report is accepted only for a privileged adapter in a privileged_evaluation runtime"
    if kind == "real":
        return "real-backend execution is not authorized; no hardware motion"
    try:
        at = float(rep.get("at"))
    except (TypeError, ValueError):
        at = float("nan")
    t = time.time() if now is None else float(now)
    if not math.isfinite(at) or at > t + 60.0 or t - at > MAX_REPORT_AGE_S:
        return "body contract report has no valid recent time"
    return None


def execution_blocker(ctx) -> Optional[str]:
    """Fallback programs may command a body only when (integration 2026-11-12 02:40, review #53 2026-11-12): ctx.body is
    the robot's ActuatorGate (single local actuator owner + journal), the adapter under it implements safe_stop() and
    observe_full(), carries a PASSING crossbot.body_contract/v1 report bound to this robot and its backend kind
    (run_contract + missing_capabilities, PR #57; policy in contract_report_problem), its declaration sets fallback_execution true, the gate has a claim
    fence provider with a live claim of this robot, and the runtime explicitly enabled fallback execution for a
    simulation backend. Otherwise every actuating primitive refuses before the body moves; planning, perception and
    dry runs still work."""
    body = getattr(ctx, "body", None)
    if body is None or not hasattr(body, "execute"):
        return "no actuator gate in the context"
    from crossbot.agent.actuation import ActuatorGate
    if not isinstance(body, ActuatorGate):
        return "ctx.body is not an ActuatorGate"
    backend, contract = _backend_and_contract(body)
    if not callable(getattr(backend, "safe_stop", None)):
        return "backend under the gate has no acknowledged safe_stop()"
    if not callable(getattr(backend, "observe_full", None)):
        return "backend under the gate has no observe_full()"
    if not isinstance(contract, dict):
        return "backend declares no body contract"
    why = contract_report_problem(contract, getattr(body, "robot", None), getattr(ctx, "execution_mode", None))
    if why:
        return why
    if body.robot != getattr(ctx, "robot", None):
        return "gate belongs to another robot"
    if contract.get("fallback_execution") is not True:
        return "backend contract does not enable fallback execution"
    if getattr(body, "fence_provider", None) is None:
        return "gate has no claim fence (stale-session rejection)"
    try:
        fence = body.fence_provider()
        if fence is None:
            return "gate fence provider returned no active claim"
        if fence.agent != body.robot or fence.agent != getattr(ctx, "robot", None):
            return "active claim belongs to another robot"
        why = fence.check()
        if why:
            return "active claim refused: " + why
    except Exception as e:
        return "cannot verify active claim: " + type(e).__name__
    if getattr(ctx, "backend_mode", None) != "simulation":
        return "only explicitly labelled simulation execution is enabled in this workstream; no hardware motion authorized"
    if getattr(ctx, "fallback_execution", False) is not True:
        return "fallback execution not enabled for this backend by the runtime"
    return None


def _short(v, depth=0):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, dict):
        return {k: _short(x, depth + 1) for k, x in list(v.items())[:12]} if depth < 3 else "{...}"
    if isinstance(v, (list, tuple)):
        return [_short(x, depth + 1) for x in list(v)[:12]] if depth < 3 else "[...]"
    if isinstance(v, (int, str, bool)) or v is None:
        return v if not isinstance(v, str) else v[:200]
    return type(v).__name__
