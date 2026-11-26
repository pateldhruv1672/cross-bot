"""Post-proposal prediction check (Dhruv 2026-11-26 01:28: observe -> the planner DECIDES -> check the chosen step -> execute ->
re-observe and compare). It runs AFTER the planner has chosen one step and never ranks, enumerates or picks steps.

check_step: for the ONE chosen step, (a) preconditions that shared memory can decide (memory contradicts one -> fail with the
reason, the planner sees it next turn); (b) the predicted outcome = the skill's declared catalog effects plus the environment
pack's DECLARED world rules chained to a fixpoint (trigger-aware), and for rules the step touches but cannot complete, what is
still missing; (c) the planner's own `expect` atoms that the declared rules say will NOT happen -> fail with the reason.
Derived physics (reach, free_hand, supports, ...) and relations this robot never records (near for a station) are left to the
body and safety agents. compare: after execution and re-observation, which predicted atoms memory now holds / does not hold.
Later this check can be replaced by a light WAM or a simulator lookahead with the same interface."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

Atom = Tuple[str, str, Any]           # (predicate, subject, object or None)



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




def _cond(c):
    from ....skills.catalog import Cond
    return c if isinstance(c, Cond) else Cond.parse(str(c))


def _recorded_preds(robot_caps, catalog, rules, atoms) -> Set[str]:
    out = {a[0] for a in atoms}
    for sk in robot_caps or []:
        try:
            out |= {_cond(c).pred for c in catalog.get(sk).effects}
        except Exception:
            pass
    for r in rules or []:
        out |= {parse(x)[1] for x in (getattr(r, "then", None) or [])}
    return out


def _expect_atoms(expect) -> List[str]:
    if not expect:
        return []
    xs = expect if isinstance(expect, list) else str(expect).replace("\n", ";").split(";")
    return [str(x).strip() for x in xs if str(x).strip() and "(" in str(x)]


def check_step(robot: str, caps, step: Dict[str, Any], catalog, g, rules) -> Dict[str, Any]:
    """Check ONE planner-chosen step against memory and the declared rules. Returns {ok, reasons, prediction}."""
    sk, params = step.get("skill"), dict(step.get("params") or {})
    try:
        spec = catalog.get(sk)
    except Exception:
        return {"ok": True, "reasons": [], "prediction": None, "note": f"no catalog entry for {sk!r}: not checked"}
    atoms = current_atoms(g)
    recorded = _recorded_preds(caps, catalog, rules, atoms)
    reasons, runtime = [], []
    for c in spec.pre:
        c = _cond(c)
        p, a, b = c.bind(params, robot)
        txt = ("not " if c.negated else "") + f"{p}({a}" + (f", {b})" if b else ")")
        if c.derived or (not c.negated and p not in recorded):
            runtime.append(txt); continue
        if holds(atoms, p, a, b) == c.negated:
            reasons.append(f"memory contradicts the precondition {txt} of {sk}")
    after, eff = set(atoms), []
    for c in spec.effects:
        c = _cond(c)
        p, a, b = c.bind(params, robot)
        if not c.negated:
            after.add((p, a, b)); eff.append((p, a, b))
    fired = chain_rules(after, rules, set(eff))
    not_fired = []
    for at in eff:
        for r in rules or []:
            if any(at == x for _, x in fired):
                continue
            miss = missing_for(after, r, at)
            if miss:
                not_fired.append({"rule": getattr(r, "name", None), "needs": miss, "note": getattr(r, "note", None)})
    producible = {e[0] for e in eff} | {parse(x)[1] for r in (rules or []) for x in (getattr(r, "then", None) or [])}
    exp_check = []
    for ea in _expect_atoms(step.get("expect")):
        try:
            neg, p, a, b = parse(ea)
        except Exception:
            exp_check.append({"expect": ea, "status": "unparsable"}); continue
        if neg:
            continue
        arms = {str(step.get("arm") or "")} | {"left", "right"} if step.get("arm") else set()
        a, b = (robot if x in arms and x else x for x in (a, b))     # 'held_by(mug_1, left)' -> the robot id the catalog records
        ok = holds(after, p, a, b)
        status = "predicted" if ok else ("contradicted" if p in producible else "not covered by declared effects/rules")
        exp_check.append({"expect": ea, "status": status})
        if status == "contradicted":
            why = next((f"rule {nf['rule']} does not fire (still needs {', '.join(nf['needs'])})" + (f"; {nf['note']}" if nf.get("note") else "")
                        for nf in not_fired), "the declared effects and rules do not produce it")
            reasons.append(f"you expect {ea} after {sk}, but {why}")
    pred = {"skill": sk, "params": params, "arm": step.get("arm"), "effects": [fmt(x) for x in eff],
            "rules_fired": [{"rule": n, "adds": fmt(a)} for n, a in fired], "rules_not_fired": not_fired,
            "predicted_atoms": [fmt(x) for x in eff] + [fmt(a) for _, a in fired], "runtime_checks": runtime, "expect_check": exp_check}
    return {"ok": not reasons, "reasons": reasons, "prediction": pred}


def compare(prediction: Dict[str, Any], g) -> Dict[str, Any]:
    """After execution + re-observation: which predicted atoms memory holds now."""
    atoms = current_atoms(g)
    held, missing = [], []
    for s in (prediction or {}).get("predicted_atoms") or []:
        neg, p, a, b = parse(s)
        (held if holds(atoms, p, a, b) else missing).append(s)
    return {"held": held, "not_observed": missing, "match": not missing}



# ---------------- recovery policy (Dhruv 2026-11-26 03:41): classify an executed step's outcome, observe before repeating ----------------
OBSERVATION_PREDS = {"inspected_by", "observed_at", "reported", "inspected"}


def _entities_in(params: Dict[str, Any], known: Set[str]) -> List[str]:
    out = []
    for v in (params or {}).values():
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, str) and x in known and x not in out:
                out.append(x)
    return out


def side_effecting(catalog, skill: str) -> bool:
    """A skill changes the world (beyond looking or moving itself) when a declared effect is not an observation or 'near'."""
    try:
        spec = catalog.get(skill)
    except Exception:
        return False
    return any(_cond(c).pred not in OBSERVATION_PREDS | {"near"} for c in spec.effects if not _cond(c).negated)


def fresh_facts(g, entities: Iterable[str], since: float) -> List[str]:
    """Current facts about these entities (as subject or object) that entered memory after `since`, as text."""
    ents = set(entities)
    out = []
    for f in list(g.facts.values()):
        if f.valid_to is None and getattr(f, "scope", "world") == "world" and float(f.valid_from) > since \
                and (f.subject in ents or (isinstance(f.obj, str) and f.obj in ents)):
            out.append(f"{f.predicate}({f.subject}, {f.obj}) [{f.source}]")
    return out


def _gap(result: Dict[str, Any]) -> str:
    """The executor's own measurement gap: measured fields reported as null and its short notes."""
    m = (result or {}).get("measured") or {}
    if not isinstance(m, dict):
        return ""
    nulls = [k for k, v in m.items() if v is None and not str(k).startswith("truth_")][:4]
    notes = [f"{k}: {v}" for k, v in m.items() if isinstance(v, str) and len(v) <= 160 and not str(k).startswith("truth_")][:2]
    return "; ".join(([("not measured: " + ", ".join(nulls))] if nulls else []) + notes)


def classify(prediction: Dict[str, Any], executed_ok: bool, result: Dict[str, Any], g, since: float) -> Dict[str, Any]:
    """action_failed: the executor reported failure. contradicted: a fresh observation (after the step started) says otherwise.
    unverified: the step ran but no fresh observation shows the predicted effect (not observed / not observable from the views
    used). verified: every predicted atom holds in memory."""
    atoms = current_atoms(g)
    expected = list((prediction or {}).get("predicted_atoms") or [])
    missing, contradicted = [], []
    for s in expected:
        neg, p, a, b = parse(s)
        if holds(atoms, p, a, b):
            continue
        missing.append(s)
        clash = [f for f in list(g.facts.values()) if f.valid_to is None and f.predicate == p and f.subject == a
                 and float(f.valid_from) > since and str(f.obj) != str(b)]
        retracted = [f for f in list(g.facts.values()) if f.predicate == p and f.subject == a and str(f.obj) == str(b)
                     and f.valid_to is not None and float(f.valid_to) > since]
        if clash or retracted:
            contradicted.append({"atom": s, "observed": [f"{f.predicate}({f.subject}, {f.obj}) [{f.source}]" for f in clash][:2]
                                 + [f"{f.predicate}({f.subject}, {f.obj}) ended [{f.source}]" for f in retracted][:1]})
    known = {e for e in getattr(g, "entities", {})}
    affected = []
    for s in missing:
        _, p, a, b = parse(s)
        affected += [x for x in (a, b) if isinstance(x, str) and x in known and x not in affected]
    if not executed_ok:
        cls = "action_failed"
        ev = str((result or {}).get("failure_reason") or "executor reported failure")[:200]
    elif contradicted:
        cls = "contradicted"
        ev = "; ".join(f"expected {c['atom']}, observed {', '.join(c['observed']) or 'it ended'}" for c in contradicted)[:240]
    elif missing:
        cls = "unverified"
        gap = _gap(result)
        ev = ("no fresh observation of " + ", ".join(affected or ["the affected entities"]) + " shows " + "; ".join(missing)
              + (f" ({gap})" if gap else ""))[:260]
    else:
        cls, ev = "verified", "all predicted effects hold in memory"
    return {"class": cls, "expected": expected, "missing": missing, "affected": affected,
            "observed": fresh_facts(g, affected, since)[:6], "evidence": ev}
