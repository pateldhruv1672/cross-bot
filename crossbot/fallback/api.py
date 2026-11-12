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
from collections.abc import Mapping
from typing import Any, Callable, Dict, List, Optional

ARMS = ("left", "right")


class ParamContractError(ValueError):
    """Runtime/catalog params do not fit this fallback's program template. Raised before anything is generated,
    planned or actuated; the fallback declines."""


def _param_value_problem(kind: str, v: Any) -> Optional[str]:
    if kind == "arm":
        return None if v in ARMS else f"is not an arm ({' | '.join(ARMS)})"
    if not isinstance(v, str):
        return f"must be an entity/concept name (string), got {type(v).__name__}"
    if not v or v != v.strip() or len(v) > 200 or any(ord(ch) < 32 for ch in v):
        return "is not a clean entity/concept name (empty, padded, too long or control characters)"
    return None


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

    # ---------------- runtime -> fallback parameter contract (review of #53, audit concern 3, 2026-11-12)
    # The runtime passes the CATALOG params of a recipe step (configs/skills/catalog.yaml: pick {object}, press {device},
    # carry {object, dest}, survey {targets}, ...). Each API declares, per skill, which inputs it accepts for each of its
    # own parameter names (only semantically equivalent aliases), whether the parameter is required, and its kind:
    #   param_contract = {skill: {api_name: {"keys": (accepted input names, own name first), "required": bool,
    #                                        "kind": "name" | "arm"}}}
    # declined_inputs names catalog inputs that have NO equivalent here (with the honest reason), unsupported lists skills
    # that are declined in every form. Every mismatch raises ParamContractError BEFORE generation, planning or actuation.
    param_contract: Dict[str, Dict[str, Dict[str, Any]]] = {}
    declined_inputs: Dict[str, Dict[str, str]] = {}
    unsupported: Dict[str, str] = {}

    def normalize_params(self, skill: str, params: Any) -> Dict[str, Any]:
        """Runtime/catalog params -> this API's parameter names. Nothing is invented, swapped or defaulted: a missing
        required parameter, an unknown or declined input, a malformed value or two aliases with different values raise
        ParamContractError."""
        if skill in self.unsupported:
            raise ParamContractError(f"{skill}: {self.unsupported[skill]}")
        spec = self.param_contract.get(skill)
        if spec is None:
            raise ParamContractError(f"{skill}: no parameter contract declared for this fallback API")
        if not isinstance(params, Mapping):
            raise ParamContractError(f"{skill}: params must be a mapping, got {type(params).__name__}")
        declined = self.declined_inputs.get(skill, {})
        known = {k for p in spec.values() for k in p["keys"]}
        extra = sorted(str(k) for k in params if k not in known)
        if extra:
            reasons = [f"{k}: {declined[k]}" for k in extra if k in declined]
            raise ParamContractError(f"{skill}: " + ("; ".join(reasons) if reasons else
                                     f"unrecognised parameter(s) {extra} (accepted: {sorted(known)}); refusing to ignore them"))
        out: Dict[str, Any] = {}
        for name, p in spec.items():
            present = [(k, params[k]) for k in p["keys"] if k in params]
            if not present:
                if p.get("required"):
                    raise ParamContractError(f"{skill} needs {name} (accepted input names {list(p['keys'])}); got {sorted(map(str, params))}")
                continue
            for k, v in present:
                why = _param_value_problem(p.get("kind", "name"), v)
                if why:
                    raise ParamContractError(f"{skill}: parameter {k}={v!r} {why}")
            vals = {v for _, v in present}
            if len(vals) > 1:
                raise ParamContractError(f"{skill}: conflicting values for {name}: " + ", ".join(f"{k}={v!r}" for k, v in present))
            out[name] = present[0][1]
        return out

    def instruction_fields(self, skill: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Template fields for the instruction (an API may phrase an omitted optional choice, e.g. which arm)."""
        return dict(params)

    def instruction(self, skill: str, params: Dict[str, Any]) -> str:
        """Instruction text for NORMALIZED params (normalize_params first). A field the template needs and the contract
        does not supply raises ParamContractError (never a bare KeyError)."""
        if skill not in self.skills:
            raise ParamContractError(f"no program template for {skill}")
        import string
        fields = self.instruction_fields(skill, params)
        missing = [f for _, f, _, _ in string.Formatter().parse(self.skills[skill]) if f and f not in fields]
        if missing:
            raise ParamContractError(f"{skill} template needs {missing}; got {sorted(fields)}")
        return self.skills[skill].format(**fields)

    def verification_problem(self, skill: str, params: Dict[str, Any]) -> Optional[str]:
        """Reason why this skill's effect could NOT be measured after a program (checked before generation, so an
        unverifiable skill is declined instead of moving and ending ambiguous). None = a measured verifier exists."""
        return "no skill-level verifier"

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
            # ActuatorGate: {success, failure_reason, not_executed?, ambiguous?, cmd_id?}. The session check runs again INSIDE
            # the gate's command lock right before dispatch (no check-then-dispatch window, review G2).
            res = body.execute(step, check=lambda: _dispatch_session_problem(self.ctx))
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


# Execution evidence is a crossbot.body_contract/v1.1 report from run_contract(case, bind=<adapter>) (#62), checked with
# the ONE shared body_contract.report_problem() (the runtime's readiness uses the same function): bound to this robot
# and to the live ContractSession of the concrete adapter under the gate; symbolic only for a privileged adapter in a
# privileged_evaluation runtime, physics accepted (simulation only), real refused. Per dispatch the check is pure; the
# non-moving live probe is refreshed once at FEATURE START (runtime run_fallback -> feature_problem through the gate)
# and every dispatch requires that passing probe (body_contract.probe_problem). No local copies of the policy.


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


def _session_problem(ctx, gate, contract) -> Optional[str]:
    """Session binding of the adapter under the gate: the shared body_contract.report_problem() plus probe_problem()
    (a passing feature-start live probe since the current report). Pure; no actuator call. Used by execution_blocker
    and, inside the gate's command lock, right before each dispatch (FallbackAPI._execute -> gate.execute(check=))."""
    from crossbot.agent.body_contract import BACKEND_KINDS, contract_session_of, probe_problem, report_problem
    if not isinstance(contract, dict):
        return "backend declares no body contract"
    session = contract_session_of(gate)
    if session is not None and getattr(session.owner(), "contract", None) is not contract:
        return "the declaration read under the gate is not the bound adapter's"
    kind = contract.get("backend_kind")
    if kind not in BACKEND_KINDS:
        return "adapter declares no backend kind (symbolic | physics | real)"
    why = report_problem(body_contract_report(contract), gate, getattr(gate, "robot", None), kind,
                         execution_mode=getattr(ctx, "execution_mode", None) or "deployment",
                         privileged=contract.get("privileged") is True)
    return why or probe_problem(gate)


def _dispatch_session_problem(ctx) -> Optional[str]:
    """Re-read the declaration under the gate and re-run _session_problem (called by the gate inside its lock)."""
    gate = getattr(ctx, "body", None)
    _, contract = _backend_and_contract(gate)
    return _session_problem(ctx, gate, contract)


def execution_blocker(ctx) -> Optional[str]:
    """Fallback programs may command a body only when (integration 2026-11-12 02:40, review #53 2026-11-12): ctx.body is
    the robot's ActuatorGate (single local actuator owner + journal), the adapter under it implements safe_stop() and
    observe_full(), carries a PASSING crossbot.body_contract/v1.1 report bound to this robot and to the live session of the
    concrete adapter (shared body_contract.report_problem, #62) plus a passing feature-start live probe since that report
    (body_contract.probe_problem), its declaration sets fallback_execution true, the gate has a claim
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
    why = _session_problem(ctx, body, contract)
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
