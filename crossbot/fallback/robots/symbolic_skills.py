"""Symbolic skill API for the S12 code-agent executive (docs/strategies/S12.md). PRIVILEGED EVALUATION ONLY.

Primitives are the robot's own catalog skills (from its resume via the runtime's capability check), each dispatched as
one command through the robot's ActuatorGate (RobotAPI._execute: execution_blocker + per-dispatch session check), plus
read-only queries of the robot's own observation (observe_full). Built from the catalog, so a new robot or a new skill
needs no API code (that is the adaptation cost E9 measures). It refuses to run unless the runtime is in
privileged_evaluation with a privileged symbolic adapter: on a physics or real backend the code agent must use the
measured-perception APIs (crossbot/fallback/robots/*.py) instead. Nothing here is physics or hardware evidence.
"""
from __future__ import annotations
import time
from typing import Any, Callable, Dict, List, Optional

from ..api import PrimitiveFailed, RobotAPI
from ...core.world import parse_atom

OBSERVATION_ONLY = {"survey", "inspect", "report", "explore_frontier", "request_help"}


def privileged_problem(ctx) -> Optional[str]:
    """None when this API may run: privileged_evaluation runtime + privileged symbolic adapter under the gate."""
    if getattr(ctx, "execution_mode", None) != "privileged_evaluation":
        return "SymbolicSkillAPI runs only in a privileged_evaluation runtime (never deployment)"
    gate = getattr(ctx, "body", None)
    backend = getattr(gate, "body", None)
    inner = getattr(backend, "b", backend)
    contract = getattr(inner, "contract", None)
    if not isinstance(contract, dict) or contract.get("privileged") is not True or contract.get("backend_kind") != "symbolic":
        return "SymbolicSkillAPI needs a privileged symbolic adapter (backend_kind symbolic, privileged true)"
    return None


def _fact_match(f: Dict[str, Any], s: str, p: str, o: Optional[str]) -> bool:
    obj = f.get("obj")
    obj = tuple(obj) if isinstance(obj, list) else obj
    return f.get("subject") == s and f.get("predicate") == p and (o in (None, "*") or obj == o)


def atom_status(facts: List[Dict[str, Any]], atom: str, robot: str) -> Dict[str, Any]:
    """Check one goal atom ('pred(a, b)', 'not pred(a, *)', 'self' = this robot) against observed facts."""
    neg, p, a, b = parse_atom(atom)
    a = robot if a == "self" else a
    b = robot if b == "self" else b
    hits = [f for f in facts if _fact_match(f, a, p, b)]
    return {"atom": atom, "holds": (not hits) if neg else bool(hits), "observed": bool(hits) or any(f.get("subject") == a for f in facts)}


class SymbolicSkillAPI(RobotAPI):
    robot_label = "robot (symbolic skills)"
    skills: Dict[str, str] = {}
    max_primitives = 40

    def __init__(self, ctx, clock: Callable[[], float] = time.monotonic):
        super().__init__(ctx, clock)
        self.robot = getattr(ctx, "robot", "?")
        self.blocked = privileged_problem(ctx)
        self.robot_label = f"{self.robot} (symbolic skill API, privileged evaluation)"

    # ---------------- read-only perception (the robot's own observation, privileged symbolic)
    def _facts(self) -> List[Dict[str, Any]]:
        if self.blocked:
            raise PrimitiveFailed("observe", self.blocked)
        obs = self.ctx.observe_full()
        self.evidence.append(f"observation:{self.robot}:{obs.get('stamp', obs.get('t'))}")
        return list(obs.get("facts", []))

    def _me(self, x):
        return self.robot if x == "self" else x

    def holds(self, subject, predicate, obj=None):
        subject, obj = self._me(subject), self._me(obj)
        return any(_fact_match(f, subject, predicate, obj) for f in self._facts())

    def where(self, entity):
        entity = self._me(entity)
        out = {}
        for f in self._facts():
            if f.get("subject") == entity and f.get("predicate") in ("on", "inside", "held_by", "near", "located_in", "sitting_at"):
                out[f["predicate"]] = f.get("obj")
        return out

    def goal_status(self, atoms: List[str]) -> Dict[str, Any]:
        facts = self._facts()
        rows = [atom_status(facts, a, self.robot) for a in atoms]
        return {"verified": all(r["holds"] for r in rows), "rows": rows}

    # ---------------- skills through the ActuatorGate
    def _skill(self, skill: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if self.blocked:
            raise PrimitiveFailed(skill, self.blocked)
        spec = self.ctx.catalog.get(skill)
        fp = spec.first_param()
        in_args = fp is None or isinstance(params.get(fp), list)
        step = {"action": skill, "target": None if in_args else params.get(fp),
                "args": {k: v for k, v in params.items() if in_args or k != fp}}
        res = self._execute(skill, step)
        return {"ok": True, "skill": skill, "params": dict(params),
                "effects": [f"{f['predicate']}({f['subject']}, {f.get('obj')})" for f in (res.get("facts") or [])[:6]]}


def api_class_for(robot: str, catalog, caps: List[str]):
    """A SymbolicSkillAPI subclass whose primitives are `caps` (the robot's catalog skills) plus the queries."""
    ns: Dict[str, Any] = {}

    def make(skill):
        spec = catalog.skills[skill]
        names = list(spec.params)
        pre = ", ".join(str(c) for c in spec.pre) or "none"
        eff = ", ".join(str(c) for c in spec.effects) or "none"
        doc = f"{skill}({', '.join(names)}) -> dict. precondition: {pre}. effect: {eff}"

        def fn(self, *args, **kwargs):
            if len(args) > len(names):
                raise PrimitiveFailed(skill, f"takes {len(names)} argument(s) {names}, got {len(args)}")
            params = dict(zip(names, args))
            for k, v in kwargs.items():
                if k not in names:
                    raise PrimitiveFailed(skill, f"unknown argument {k!r}; arguments are {names}")
                params[k] = v
            missing = [n for n in names if n not in params]
            if missing:
                raise PrimitiveFailed(skill, f"missing argument(s) {missing}")
            return self._skill(skill, params)
        fn.__name__ = skill
        fn._primitive = {"doc": doc, "actuates": skill not in OBSERVATION_ONLY}
        return fn

    for s in caps:
        if s in catalog.skills and s not in ("request_help",):
            ns[s] = make(s)

    def holds(self, subject, predicate, obj=None):
        return SymbolicSkillAPI.holds(self, subject, predicate, obj)
    holds._primitive = {"doc": "holds(subject, predicate, obj) -> bool, from this robot's fresh observation (obj None = any)", "actuates": False}

    def where(self, entity):
        return SymbolicSkillAPI.where(self, entity)
    where._primitive = {"doc": "where(entity) -> dict of its observed on/inside/held_by/near/located_in/sitting_at", "actuates": False}
    ns["holds"], ns["where"] = holds, where
    return type(f"SymbolicSkillAPI_{robot}", (SymbolicSkillAPI,), ns)
