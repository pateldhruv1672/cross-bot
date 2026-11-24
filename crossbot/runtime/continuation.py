"""Task continuation policies (paper strategy S7: shared memory none / objects / objects + task ledger; experiment E4).

Which recipe step does a robot start from when it takes up a task another robot may already have worked on?

  restart  main's behaviour (the default): a fresh claim starts at step 0; a takeover after the previous claimant
           announced a side-effecting command is REFUSED (RobotRuntime.reverify rejects). On a capability-addressed task
           the reject leaves the task offered to everyone else, so with no other capable robot it is stranded (known
           defect, measured by E4, not fixed here).
  state    resume from shared OBJECT memory only: after the latest recipe step whose catalog effects hold in this
           robot's memory now (no task ledger needed). Success already holding = nothing left to do.
  ledger   resume from the TASK LEDGER (EventLog :LedgerTask history): steps the previous claimant verified
           (progress {"step": n}) are not redone; a command it announced for the next step (actuation note) is
           checked against a FRESH body observation taken after the claim: effect present -> step done; idempotent
           -> redo; otherwise ambiguous -> the claim is refused AND an operator alert is raised on the task (never replayed
           blindly; the store allows fail only after accept, so escalation is the explicit outcome).

Pure functions; the runtime calls them from reverify(). None of them sends a command or writes the store."""
from __future__ import annotations
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..agent.actuation import ACTUATION_NOTE, IDEMPOTENT
from ..tasks import handover as H

POLICIES = ("restart", "state", "ledger")


def _step(catalog, k, i: int, env: Dict[str, Any]):
    st = k.recipe[i]
    return catalog.canonical(st.skill), H.subst(st.params, env)


def recipe_objects(k, env: Dict[str, Any]) -> List[str]:
    """Entity ids a recipe manipulates (catalog object params), e.g. the cup of serve_coffee."""
    out = []
    for st in k.recipe:
        p = H.subst(st.params, env)
        v = p.get("object")
        if isinstance(v, str) and not H.unbound(v) and v not in out:
            out.append(v)
    return out


def held_by_other(g, objects: Iterable[str], me: str) -> List[Tuple[str, str]]:
    """(object, holder) for every recipe object that memory says another agent holds now."""
    out = []
    for o in objects:
        f = g.current(o, "held_by")
        if f is not None and f.obj not in (None, me):
            out.append((o, str(f.obj)))
    return out


def state_resume_point(g, catalog, k, env: Dict[str, Any], me: str, now: float) -> Tuple[int, str]:
    """Object-memory resume point: len(recipe) if the task's success atoms already hold; else 1 + the latest step
    whose effects hold in memory now; else 0. Effects are bound to THIS robot (e.g. a pick by another robot leaves
    held_by(cup, other), which is not this robot's pick effect)."""
    res = H.check_atoms(g, k.success, env, now, k.freshness_s)
    if k.success and res.ok:
        return len(k.recipe), "success already holds in memory"
    for i in range(len(k.recipe) - 1, -1, -1):
        skill, params = _step(catalog, k, i, env)
        if any(H.unbound(v) for v in params.values() if isinstance(v, str)):
            continue
        spec = catalog.get(skill)
        if not [c for c in spec.effects if not c.derived]:
            continue                                   # effect-free steps cannot be recognised from state
        ok, ev, _ = H.effects_hold(g, catalog, skill, params, me)
        if ok and ev:
            return i + 1, f"effects of step {i} {skill} hold in memory ({', '.join(map(str, ev[:3]))})"
    return 0, "no recipe step's effects hold in memory"


def _payload(e: Dict[str, Any]) -> Dict[str, Any]:
    p = e.get("payload")
    return p if isinstance(p, dict) else {}


def ledger_progress(history: List[Dict[str, Any]], exclude_token: Optional[str] = None) -> Dict[str, Any]:
    """What the task ledger says was done: n_done = highest verified step count reported by a claimant (progress
    payload {"step": n}); in_flight = side-effecting commands announced (actuation notes) after that report by a claim
    that then ended without complete/fail. exclude_token: the reader's own claim."""
    n_done, by, last_seq, notes = 0, None, -1, []
    for e in history:
        if e.get("kind") != "progress" or (exclude_token and e.get("token") == exclude_token):
            continue
        p = _payload(e)
        if isinstance(p.get("step"), int) and not str(e.get("reason", "")).startswith(ACTUATION_NOTE):
            if p["step"] >= n_done:
                n_done, by, last_seq = p["step"], e.get("producer"), int(e.get("seq") or 0)
        elif str(e.get("reason", "")).startswith(ACTUATION_NOTE):
            notes.append({"action": p.get("about_to"), "target": p.get("target"), "cmd_id": p.get("cmd_id"),
                          "by": e.get("producer"), "token": e.get("token"), "seq": int(e.get("seq") or 0)})
    in_flight = [x for x in notes if x["seq"] > last_seq]
    return {"n_done": n_done, "by": by, "in_flight": in_flight}


def ledger_decision(history, k, env, catalog, me: str, my_token: Optional[str], g, fresh_effects, now: float) -> Dict[str, Any]:
    """Continuation decision for a robot that claimed a task another robot worked on.
    fresh_effects(skill, params) -> (ok, evidence, missing) from a NEW body observation (RobotRuntime.fresh_effects
    bound to a measured_after taken after the claim). Returns {"decision": "continue"|"escalate", "start": int,
    "reason": str, "ledger": {...}}."""
    led = ledger_progress(history, exclude_token=my_token)
    held = held_by_other(g, recipe_objects(k, env), me)
    if held:
        return {"decision": "escalate", "start": led["n_done"], "ledger": led,
                "reason": "cannot continue: " + ", ".join(f"{o} is held by {h}" for o, h in held)
                          + " (previous claimant stopped holding it); operator/backend reconciliation required"}
    res = H.check_atoms(g, k.success, env, now, k.freshness_s)
    if k.success and res.ok:
        return {"decision": "continue", "start": len(k.recipe), "ledger": led, "reason": "success already holds in memory"}
    start = min(led["n_done"], len(k.recipe))
    side = [x for x in led["in_flight"] if x.get("action") not in IDEMPOTENT]
    if start < len(k.recipe) and led["in_flight"]:
        skill, params = _step(catalog, k, start, env)
        ok, ev, missing = fresh_effects(skill, params)
        if ok and ev:
            return {"decision": "continue", "start": start + 1, "ledger": led,
                    "reason": f"in-flight step {start} {skill} verified done from a fresh observation ({', '.join(map(str, ev[:3]))})"}
        if side:
            return {"decision": "escalate", "start": start, "ledger": led,
                    "reason": f"ambiguous: previous claimant announced {side[-1]['action']} for step {start} and a fresh "
                              f"observation does not show its effect ({'; '.join(missing)[:200]}); no blind replay"}
        return {"decision": "continue", "start": start, "ledger": led, "reason": f"in-flight step {start} {skill} is idempotent; redo"}
    return {"decision": "continue", "start": start, "ledger": led, "reason": f"ledger: {start} step(s) verified by {led['by']}"}
