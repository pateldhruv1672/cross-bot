"""Grounded candidates and predicted effects for the planner (the 'predict' step of Predict-then-Coordinate).

Before each planner call, code (not the model) enumerates the robot's possible next steps: every catalog skill the robot has,
with every type-compatible entity in shared memory, kept only when the preconditions that memory can decide hold now.
For each candidate it predicts the effects: the skill's declared catalog effects, then the environment pack's DECLARED world
rules chained to a fixpoint, and for rules the step contributes to but cannot complete, which conditions are still missing.
Nothing task-specific: entities come from memory, skills/effects from configs/skills/catalog.yaml, rules from the env pack
(including each rule's optional `note` on timing). Derived conditions (reach, free_hand, supports, ...) are physics the body
and safety agents check; they are listed as 'checked at run time', never assumed true or false here.
Predictions are hypotheses: the audit compares them with measured memory after the step."""
from __future__ import annotations

import itertools
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

Atom = Tuple[str, str, Any]           # (predicate, subject, object or None)

ENTITY_PARAM = ("entity", "object", "place", "door", "robot", "device", "slot")
PLACE_TYPES = {"place", "region", "surface", "workstation", "table", "seat", "zone"}


def parse(text: str) -> Tuple[bool, str, str, Optional[str]]:
    from ....tasks.handover import parse_atom
    neg, p, a, b = parse_atom(text)
    return bool(neg), p, a, (None if b is None else b)


def current_atoms(g) -> Set[Atom]:
    out = set()
    for f in list(g.facts.values()):
        if f.valid_to is None and getattr(f, "scope", "world") == "world":
            o = f.obj
            o = tuple(o) if isinstance(o, list) else o
            try:
                hash(o)
            except TypeError:
                o = str(o)
            out.add((f.predicate, f.subject, o))
    return out


def holds(atoms: Set[Atom], p: str, a: Optional[str], b: Any) -> bool:
    for (q, s, o) in atoms:
        if q != p:
            continue
        if a not in (None, "*") and s != a:
            continue
        if b not in (None, "*") and str(o) != str(b):
            continue
        return True
    return False


def domain(ptype: str, entities: Dict[str, Any], regions: Iterable[str], robot: str) -> List[str]:
    out = []
    for eid, e in entities.items():
        t = (getattr(e, "type", None) or "object").lower()
        attrs = getattr(e, "attrs", None) or {}
        if attrs.get("merged_into"):
            continue
        if ptype == "object" and (t == "object" or "mass_kg" in attrs or t in ("cup", "mug", "tray")):
            out.append(eid)
        elif ptype == "device" and t == "device":
            out.append(eid)
        elif ptype == "robot" and t == "robot":
            out.append(eid)
        elif ptype == "door" and t == "door":
            out.append(eid)
        elif ptype == "place" and t in PLACE_TYPES:
            out.append(eid)
        elif ptype in ("entity", "slot") and t not in ("robot",) and eid != robot:
            out.append(eid)
    if ptype in ("place", "entity"):
        out += [r for r in regions if r not in out]
    return sorted(set(out))


def chain_rules(atoms: Set[Atom], rules, new: Optional[Set[Atom]] = None) -> List[Tuple[str, Atom]]:
    """Forward-chain the declared rules (if all conditions hold then add the results) to a fixpoint. ?vars bind by matching.
    A rule with a `trigger` fires only when its trigger atom is among the atoms made true in this step (`new`)."""
    fired: List[Tuple[str, Atom]] = []
    new = set(new or set())
    changed = True
    while changed:
        changed = False
        for r in rules or []:
            conds = [parse(c) for c in (getattr(r, "if_", None) or [])]
            thens = [parse(c) for c in (getattr(r, "then", None) or [])]
            trig = getattr(r, "trigger", None)
            tr = parse(trig) if trig else None
            for env in match_all(atoms, conds, {}):
                if tr is not None:
                    ta = (tr[1], env.get(tr[2], tr[2]), env.get(tr[3], tr[3]) if tr[3] is not None else None)
                    if not any(fmt(x) == fmt(ta) for x in new):
                        continue
                for neg, p, a, b in thens:
                    if neg:
                        continue
                    at = (p, env.get(a, a), env.get(b, b) if b is not None else None)
                    if at not in atoms:
                        atoms.add(at); new.add(at); fired.append((getattr(r, "name", None), at)); changed = True
    return fired


def match_all(atoms: Set[Atom], conds, env: Dict[str, Any]):
    if not conds:
        yield dict(env); return
    neg, p, a, b = conds[0]
    a_ = env.get(a, a); b_ = env.get(b, b) if b is not None else None
    if neg:
        if not holds(atoms, p, None if str(a_).startswith("?") else a_, None if (b_ is None or str(b_).startswith("?")) else b_):
            yield from match_all(atoms, conds[1:], env)
        return
    for (q, s, o) in list(atoms):
        if q != p:
            continue
        e2 = dict(env)
        if str(a_).startswith("?"):
            e2[a_] = s
        elif a_ not in ("*", s):
            continue
        if b_ is not None:
            if str(b_).startswith("?"):
                e2[b_] = o
            elif b_ != "*" and str(b_) != str(o):
                continue
        yield from match_all(atoms, conds[1:], e2)


def missing_for(atoms: Set[Atom], rule, touched: Atom) -> Optional[List[str]]:
    """If `touched` matches one of the rule's conditions, the rule's other conditions that do not hold (None if not related)."""
    conds = [parse(c) for c in (getattr(rule, "if_", None) or [])]
    for i, (neg, p, a, b) in enumerate(conds):
        if neg or p != touched[0]:
            continue
        env = {}
        if str(a).startswith("?"):
            env[a] = touched[1]
        elif a != touched[1]:
            continue
        if b is not None:
            if str(b).startswith("?"):
                env[b] = touched[2]
            elif str(b) != str(touched[2]):
                continue
        rest = conds[:i] + conds[i + 1:]
        miss = []
        for (n2, p2, a2, b2) in rest:
            a3, b3 = env.get(a2, a2), env.get(b2, b2) if b2 is not None else None
            ok = any(True for _ in match_all(atoms, [(n2, p2, a3, b3)], dict(env)))
            if not ok:
                miss.append(("not " if n2 else "") + f"{p2}({a3}" + (f", {b3})" if b3 is not None else ")"))
        return miss
    return None


def fmt(at: Atom) -> str:
    return f"{at[0]}({at[1]}" + (f", {at[2]})" if at[2] is not None else ")")


def candidates(robot: str, caps: Iterable[str], catalog, g, rules, max_combos_per_skill: Optional[int] = None) -> Dict[str, Any]:
    from ....skills.catalog import Cond
    atoms = current_atoms(g)
    # predicates memory decides for this robot: present now, produced by the robot's own skills or by a declared rule. Others
    # (e.g. near for a fixed station) are never recorded for it, so memory cannot contradict them.
    known_preds = {a[0] for a in atoms}
    for sk_ in caps:                       # what THIS robot's own skills record (a station never records near(self, x))
        try:
            known_preds |= {(c if isinstance(c, Cond) else Cond.parse(str(c))).pred for c in catalog.get(sk_).effects}
        except Exception:
            pass
    for r in rules or []:
        known_preds |= {parse(x)[1] for x in (getattr(r, "then", None) or [])}
    ents = dict(getattr(g, "entities", {}) or {})
    regions = list((getattr(g, "regions", {}) or {}).keys())
    out, pruned = [], []
    for sk in caps:
        try:
            spec = catalog.get(sk)
        except Exception:
            continue
        pnames = list((spec.params or {}).keys())
        if any(str(spec.params[p]) not in ENTITY_PARAM for p in pnames):
            out.append({"skill": sk, "params": None, "note": "takes non-entity arguments; not enumerated"}); continue
        doms = [domain(str(spec.params[p]), ents, regions, robot) for p in pnames]
        for combo in itertools.product(*doms) if pnames else [()]:
            if len(set(combo)) < len(combo):
                continue
            params = dict(zip(pnames, combo))
            unmet, runtime = [], []
            for c in spec.pre:
                c = c if isinstance(c, Cond) else Cond.parse(str(c))
                p, a, b = c.bind(params, robot)
                if c.derived or (not c.negated and p not in known_preds):
                    # physics the body computes, or a relation memory never records (e.g. near): memory cannot contradict it
                    runtime.append(("not " if c.negated else "") + f"{p}({a}" + (f", {b})" if b else ")")); continue
                h = holds(atoms, p, a, b)
                if h == c.negated:
                    unmet.append(("not " if c.negated else "") + f"{p}({a}" + (f", {b})" if b else ")"))
            if unmet:
                pruned.append({"skill": sk, "params": params, "unmet": unmet}); continue
            after = set(atoms)
            eff = []
            for c in spec.effects:
                c = c if isinstance(c, Cond) else Cond.parse(str(c))
                p, a, b = c.bind(params, robot)
                at = (p, a, b)
                if not c.negated:
                    after.add(at); eff.append(at)
            fired = chain_rules(after, rules, set(eff))
            partial = []
            for at in eff:
                for r in rules or []:
                    if any(at == x for _, x in fired):
                        continue
                    miss = missing_for(after, r, at)
                    if miss:
                        partial.append({"rule": getattr(r, "name", None), "needs": miss, "note": getattr(r, "note", None)})
            out.append({"skill": sk, "params": params, "runtime_checks": runtime, "effects": [fmt(a) for a in eff],
                        "rules_fired": [{"rule": n, "adds": fmt(a)} for n, a in fired], "rules_not_fired": partial})
    return {"candidates": out, "pruned": pruned, "facts": len(atoms)}


def goal_support(goal_atoms: List[str], g, rules) -> List[str]:
    """For each goal atom not yet in memory: the declared rules whose result produces it, with each condition's truth now."""
    atoms = current_atoms(g)
    lines = []
    for ga in goal_atoms:
        neg, p, a, b = parse(ga)
        if neg or holds(atoms, p, a, b):
            continue
        for r in rules or []:
            for (n2, p2, a2, b2) in [parse(x) for x in (getattr(r, "then", None) or [])]:
                if p2 != p:
                    continue
                env = {}
                if str(a2).startswith("?"):
                    env[a2] = a
                elif a2 != a:
                    continue
                if b2 is not None:
                    if str(b2).startswith("?"):
                        env[b2] = b
                    elif str(b2) != str(b):
                        continue
                parts = []
                for (n3, p3, a3, b3) in [parse(x) for x in (getattr(r, "if_", None) or [])]:
                    a4, b4 = env.get(a3, a3), env.get(b3, b3) if b3 is not None else None
                    ok = any(True for _ in match_all(atoms, [(n3, p3, a4, b4)], dict(env)))
                    parts.append(("not " if n3 else "") + f"{p3}({a4}" + (f", {b4})" if b4 is not None else ")") + (" [true now]" if ok else " [not yet]"))
                note = getattr(r, "note", None)
                lines.append(f"{ga} comes from rule {getattr(r, 'name', '?')}: " + "; ".join(parts) + (f". {note}" if note else ""))
    return lines


def text(robot, caps, catalog, g, rules, goal_atoms: List[str]) -> str:
    c = candidates(robot, caps, catalog, g, rules)
    L = ["CANDIDATE NEXT STEPS (computed by code from memory, the skill catalog and the declared world rules; the effects are",
         "predictions to choose with, not facts; 'checked at run time' = physics the body and safety agents verify):"]
    for x in c["candidates"]:
        if x.get("params") is None:
            L.append(f"- {x['skill']}: {x.get('note')}"); continue
        args = ", ".join(f"{k}={v}" for k, v in x["params"].items())
        s = f"- {x['skill']}({args}) -> predicts " + ("; ".join(x["effects"]) or "no declared effect")
        if x["rules_fired"]:
            s += "; then rule " + "; rule ".join(f"{f['rule']} adds {f['adds']}" for f in x["rules_fired"])
        for pr in x["rules_not_fired"]:
            s += f"; rule {pr['rule']} does NOT fire (still needs {', '.join(pr['needs'])})" + (f" [{pr['note']}]" if pr.get("note") else "")
        if x["runtime_checks"]:
            s += ". Checked at run time: " + ", ".join(x["runtime_checks"])
        L.append(s)
    if c["pruned"]:
        L.append(f"({len(c['pruned'])} other skill/argument combinations are impossible now because memory contradicts a precondition, "
                 "e.g. " + "; ".join(f"{p['skill']}({', '.join(f'{k}={v}' for k, v in p['params'].items())}) needs {p['unmet'][0]}" for p in c["pruned"][:4]) + ")")
    gs = goal_support(goal_atoms, g, rules)
    if gs:
        L.append("WHAT THE GOAL STILL NEEDS (from the declared rules):")
        L += ["- " + x for x in gs]
    return "\n".join(L)
