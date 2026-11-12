"""Code-level retry suppression for the per-robot LangGraph agent (issue #12).

A live Qwen run repeated one failing action six times although the planner prompt says not to. The prompt rule stays,
but the limit is now enforced here, before the body executes anything:

  * an identical action (action, target, args) may fail at most ``max_failures_per_action`` times, and the same
    action on the same target (any args) at most ``max_failures_per_target`` times, while the RELEVANT state is
    unchanged; a further proposal is suppressed (not executed) and recorded in the history;
  * relevant state = current shared-memory facts about the robot, the target, the action's entity arguments and the
    entities named in the last failure reason (e.g. the closed door that blocked a path). When any of them changes
    (another robot opened the door, the robot now holds the object) the counters for that action reset and it may be
    tried again: progress-aware, not a blanket ban;
  * successes never count, so legitimate repeated actions (press twice, pick the same mug again later) are unaffected;
  * ``max_consecutive_failures`` failed or suppressed attempts in a row without a success, or ``max_suppressed``
    suppressions in one run, end the run with the explicit terminal outcome ``escalated`` and a reason, instead of
    burning the step budget.

The state is plain JSON (dicts of str/int) so a LangGraph checkpointer can store it.
"""
from __future__ import annotations
import hashlib, json, re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

BOOKKEEPING = frozenset({"did", "target", "outcome", "next", "by", "about_step"})


@dataclass(frozen=True)
class RetryPolicy:
    max_failures_per_action: int = 2
    max_failures_per_target: int = 3
    max_consecutive_failures: int = 4
    max_suppressed: int = 2


def action_key(a: Dict[str, Any]) -> str:
    args = {k: v for k, v in (a.get("args") or {}).items() if k not in ("reasoning", "note")}
    return f"{a.get('action')}|{a.get('target')}|" + json.dumps(args, sort_keys=True, default=str)


def target_key(a: Dict[str, Any]) -> str:
    return f"{a.get('action')}|{a.get('target')}"


def _ids_in(v: Any) -> Iterable[str]:
    if isinstance(v, str):
        yield v
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _ids_in(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from _ids_in(x)


def relevant_entities(robot: str, action: Dict[str, Any], known: Set[str], failure_reason: Optional[str] = None) -> Set[str]:
    ents = {robot}
    for v in [action.get("target")] + list(_ids_in(action.get("args") or {})):
        if isinstance(v, str) and v in known:
            ents.add(v)
    if failure_reason:
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", failure_reason):
            if tok in known:
                ents.add(tok)
    return ents


def state_digest(graphs: Iterable[Any], ents: Set[str]) -> str:
    """Hash of the current (open) world facts touching ``ents`` across the given memory graphs."""
    rows = set()
    for g in graphs:
        for f in list(g.facts.values()):
            if f.valid_to is not None or f.predicate in BOOKKEEPING or getattr(f, "scope", "world") != "world":
                continue
            o = json.dumps(f.obj, default=str) if not isinstance(f.obj, str) else f.obj
            if f.subject in ents or (isinstance(f.obj, str) and f.obj in ents):
                rows.add((f.subject, f.predicate, o))
    return hashlib.sha1(json.dumps(sorted(rows)).encode()).hexdigest()[:16]


def new_state() -> Dict[str, Any]:
    return {"records": {}, "consecutive": 0, "suppressed": 0, "resets": 0}


class RetryGuard:
    def __init__(self, policy: Optional[RetryPolicy] = None):
        self.p = policy or RetryPolicy()

    def _limits(self) -> List[Tuple[str, int]]:
        return [("A", self.p.max_failures_per_action), ("T", self.p.max_failures_per_target)]

    def _keys(self, a):
        return {"A": "A:" + action_key(a), "T": "T:" + target_key(a)}

    def check(self, st: Dict[str, Any], action: Dict[str, Any], digest_fn) -> Tuple[bool, str, Dict[str, Any]]:
        """Before executing: (allowed, reason, new_state). digest_fn(failure_reason) -> current relevant digest."""
        st = json.loads(json.dumps(st or new_state()))
        keys = self._keys(action)
        for kind, limit in self._limits():
            rec = st["records"].get(keys[kind])
            if not rec or rec["n"] < limit:
                continue
            now = digest_fn(rec.get("reason"))
            if now == rec["digest"]:
                what = "this exact action" if kind == "A" else f"{action.get('action')} on {action.get('target')}"
                return False, (f"retry limit: {what} already failed {rec['n']} times and nothing relevant has changed since "
                               f"(last failure: {rec.get('reason')})"), st
            for k in keys.values():                       # relevant state changed: meaningful progress, allow again
                if k in st["records"]:
                    st["records"][k]["n"] = 0
            st["resets"] += 1
        return True, "", st

    def record(self, st: Dict[str, Any], action: Dict[str, Any], success: bool, reason: Optional[str], digest: str,
               suppressed: bool = False) -> Tuple[Dict[str, Any], Optional[str]]:
        """After an attempt (executed or suppressed): update counters; return (state, escalation reason or None)."""
        st = json.loads(json.dumps(st or new_state()))
        if success:
            st["consecutive"] = 0
            for k in self._keys(action).values():
                st["records"].pop(k, None)
            return st, None
        st["consecutive"] += 1
        if suppressed:
            st["suppressed"] += 1
        else:
            for k in self._keys(action).values():
                rec = st["records"].get(k)
                if rec is None or rec["digest"] != digest:
                    rec = {"n": 0}
                st["records"][k] = {"n": rec["n"] + 1, "digest": digest, "reason": reason}
        if st["suppressed"] >= self.p.max_suppressed:
            return st, (f"{st['suppressed']} proposals were not executed (suppressed by the retry limit or refused as invalid); "
                        "the planner keeps choosing actions that already failed or cannot be valid")
        if st["consecutive"] >= self.p.max_consecutive_failures:
            return st, f"{st['consecutive']} consecutive failed or suppressed actions without a success (last: {reason})"
        return st, None
