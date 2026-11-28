"""Task handover envelope (schema crossbot.handover/v1) and memory checks used by every robot's own runtime.

There is no central planner, allocator or sequencer. A robot (or a person/operator, for external requests) OFFERS a
task of a kind declared in the env pack (`handovers:`); any robot whose resume covers the kind's required skills may
CLAIM it, then independently RE-VERIFIES the kind's preconditions against the shared memory canvas (freshness included)
and either ACCEPTS (recording what it checked) or releases/REJECTS with a reason. The recipient plans and executes with
its own agent, verifies the success atoms in memory and completes with evidence (memory fact ids). Follow-on work is
offered by the robot that just produced the result (kind.emits, checked against memory first), never by a runner.

The store (crossbot.memory.events.EventLog, memory workstream) enforces the lifecycle; payloads are opaque to it and
validated here against the pack's per-kind schema. Payloads carry entity/region ids (refs), never copied state.
"""
from __future__ import annotations
import hashlib, json, re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..core.world import parse_atom

SCHEMA = "crossbot.handover/v1"
VAR = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")


def kind_spec(pack, kind: str):
    k = (pack.handovers or {}).get(kind)
    if k is None:
        raise KeyError(f"handover kind {kind!r} is not declared in env pack {pack.name}")
    return k


def subst(v: Any, env: Dict[str, Any]) -> Any:
    """Replace $name (whole value: keeps the type; inside text: string interpolation)."""
    if isinstance(v, str):
        m = VAR.fullmatch(v)
        if m:
            return env.get(m.group(1), v)
        return VAR.sub(lambda mm: str(env.get(mm.group(1), mm.group(0))), v)
    if isinstance(v, list):
        return [subst(x, env) for x in v]
    if isinstance(v, dict):
        return {k: subst(x, env) for k, x in v.items()}
    return v


def unbound(v: Any) -> List[str]:
    if isinstance(v, str):
        return VAR.findall(v) + ([v] if v.startswith("?") else [])
    if isinstance(v, list):
        return sum((unbound(x) for x in v), [])
    if isinstance(v, dict):
        return sum((unbound(x) for x in v.values()), [])
    return []


def task_id_for(producer: str, kind: str, params: Dict[str, Any], cause: Optional[str] = None) -> str:
    """Deterministic id: the same producer re-emitting the same follow-on (after a restart or a repeated delivery)
    produces the same task id, so the store's idempotent offer turns the repeat into a no-op."""
    h = hashlib.sha256(json.dumps([producer, kind, params, cause], sort_keys=True, default=str).encode()).hexdigest()[:16]
    return f"{kind}-{h}"


def known_ids(pack) -> set:
    pri = pack.load_priors()
    return {e.id for e in pri.entities} | set(pri.regions) | set(pack.deployment)


def accept_bound(k) -> List[str]:
    """Parameters of a handover kind that the ACCEPTING robot binds from its own measurements (HandoverParam.bound_at)."""
    return [name for name, spec in (k.params or {}).items() if getattr(spec, "bound_at", "offer") == "accept"]


def make_payload(pack, kind: str, params: Optional[Dict[str, Any]] = None, extra_refs: Iterable[str] = (),
                 known: Optional[Iterable[str]] = None, defer_accept_bound: bool = False) -> Dict[str, Any]:
    """defer_accept_bound=True (team-mode offers): parameters bound at accept are not filled from their pack default; the
    accepting robot binds them. A value the caller passes explicitly is kept and validated as usual."""
    k = kind_spec(pack, kind)
    later = set(accept_bound(k)) if defer_accept_bound else set()
    p = {name: spec.default for name, spec in k.params.items() if spec.default is not None and name not in later}
    p.update(params or {})
    refs = sorted({v for name, v in p.items() if name in k.params and k.params[name].type == "entity" and isinstance(v, str)} | set(extra_refs))
    out = {"schema": SCHEMA, "pack": pack.name, "kind": kind, "params": p, "refs": refs,
           "required_skills": list(k.required_skills)}
    errs = validate_payload(pack, out, known=known)
    if errs:
        raise ValueError(f"invalid {kind} payload: {errs}")
    return out


def validate_payload(pack, payload: Dict[str, Any], extra_known: Iterable[str] = (), known: Optional[Iterable[str]] = None) -> List[str]:
    """Errors (empty = valid) against the env pack's schema for payload['kind']. Usable as the EventLog validator.
    Runtime callers pass known=<entity/region ids in shared memory>: deployed robots never validate references against
    authored layout priors. known=None is only for authoring-time pack checks."""
    errs: List[str] = []
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        return [f"payload schema must be {SCHEMA}"]
    try:
        k = kind_spec(pack, payload.get("kind", ""))
    except KeyError as e:
        return [str(e)]
    if payload.get("pack") != pack.name:
        errs.append("payload pack does not match this environment")
    if set(payload) - {"schema", "pack", "kind", "params", "refs", "required_skills"}:
        errs.append("unknown envelope fields (use entity/map references, not copied state)")
    params = payload.get("params") or {}
    known = (set(known) if known is not None else known_ids(pack)) | set(extra_known)
    for name, spec in k.params.items():
        if name not in params:
            if getattr(spec, "bound_at", "offer") != "accept":     # accept-bound: the accepting robot binds it
                errs.append(f"missing param {name}")
            continue
        v = params[name]
        if spec.type == "entity" and (not isinstance(v, str) or v not in known):
            errs.append(f"param {name}={v!r} is not an entity/region id known to pack {pack.name}")
        elif spec.type == "number" and not isinstance(v, (int, float)):
            errs.append(f"param {name} must be a number")
        elif spec.type == "string" and not isinstance(v, str):
            errs.append(f"param {name} must be a string")
        elif spec.type == "list" and not isinstance(v, list):
            errs.append(f"param {name} must be a list")
    for name in params:
        if name not in k.params:
            errs.append(f"unknown param {name}")
    for r in payload.get("refs") or []:
        if r not in known:
            errs.append(f"ref {r!r} is not an entity/region id (payloads reference memory, they do not copy state)")
    if sorted(payload.get("required_skills") or []) != sorted(k.required_skills):
        errs.append("required_skills differ from the pack's declaration for this kind")
    return errs


# ---------------- memory checks (shared canvas) ----------------
def confirmed_at(f) -> float:
    """When memory last confirmed this fact: start, or the latest re-observation (memory records last_confirmed)."""
    return max(float(f.valid_from), float((f.capability_context or {}).get("last_confirmed", 0.0) or 0.0))


def _cur(g, p: str, s: Optional[str] = None):
    for f in list(g.facts.values()):
        if f.valid_to is None and f.predicate == p and f.scope == "world" and (s is None or f.subject == s):
            yield f


def _ov(o):
    return tuple(o) if isinstance(o, list) else o


@dataclass
class CheckResult:
    ok: bool
    env: Dict[str, Any]
    checked: List[Dict[str, Any]] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)      # no supporting fact (or a negated atom still holds)
    stale: List[str] = field(default_factory=list)        # supported, but older than the kind's freshness bound

    def to_dict(self):
        return {"ok": self.ok, "env": self.env, "checked": self.checked, "missing": self.missing, "stale": self.stale}


def check_atoms(g, atoms: Iterable[str], env: Dict[str, Any], now: float, freshness_s: Optional[Dict[str, float]] = None,
                block_g=None) -> CheckResult:
    """Evaluate atoms like on($item, surface), sitting_at($person, ?table), not held_by(item, *) against CURRENT memory facts.
    ?vars bind to the most recently confirmed match and are returned in env. Freshness bounds are per predicate.
    block_g: graph for NEGATED atoms (default g). Deployment passes the provenance-filtered view as g and the full graph
    as block_g: positive atoms need trusted evidence, while any evidence (even untrusted) still blocks a negation."""
    env, fr = dict(env), dict(freshness_s or {})
    bg = g if block_g is None else block_g
    res = CheckResult(True, env)
    for raw in atoms:
        neg, p, a, b = parse_atom(subst(raw, env))
        a_var, b_var = a.startswith("?"), (b or "").startswith("?")
        cands = []
        for f in _cur(bg if neg else g, p, None if (a_var or a == "*") else a):
            o = _ov(f.obj)
            if b is None or b == "*" or b_var or o == b or str(o) == str(b):
                cands.append(f)
        cands.sort(key=confirmed_at, reverse=True)
        text = subst(raw, env)
        if neg:
            if cands:
                res.ok = False; res.missing.append(f"memory still has {text} ({cands[0].id})")
            else:
                res.checked.append({"atom": text, "fact_ids": [], "age_s": None, "negated": True})
            continue
        if not cands:
            res.ok = False; res.missing.append(f"memory has no {text}"); continue
        f = cands[0]
        if a_var:
            env[a[1:]] = f.subject
        if b_var:
            env[b[1:]] = f.obj if not isinstance(f.obj, list) else list(f.obj)
        age = round(float(now) - confirmed_at(f), 2)
        rec = {"atom": subst(raw, env), "fact_ids": [x.id for x in cands[:3]], "age_s": age, "observer": f.observer}
        res.checked.append(rec)
        if p in fr and age > fr[p]:
            res.ok = False; res.stale.append(f"{rec['atom']} last confirmed {age:.0f} s ago by {f.observer} (bound {fr[p]:g} s)")
    res.env = env
    return res


def effects_hold(g, catalog, skill: str, params: Dict[str, Any], robot: str, block_g=None) -> Tuple[bool, List[str], List[str]]:
    """Catalog effects of skill(params) by robot, checked in memory: (all hold, evidence fact ids, missing).
    block_g: graph for negated effects (default g); see check_atoms."""
    bg = g if block_g is None else block_g
    spec = catalog.get(skill)
    ev, missing = [], []
    for c in spec.effects:
        if c.derived:
            continue
        p, a, b = c.bind(params, robot)
        for v in (a if isinstance(a, list) else [a]):
            ids = [f.id for f in _cur(bg if c.negated else g, p, v) if b is None or b == "*" or _ov(f.obj) == b or str(_ov(f.obj)) == str(b)]
            if c.negated:
                if ids:
                    missing.append(f"memory still has {p}({v}, {b})")
            elif not ids:
                missing.append(f"memory has no {p}({v}, {b})")
            else:
                ev.append(ids[-1])
    return not missing, ev, missing
