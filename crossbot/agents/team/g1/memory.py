"""Read helpers over the shared memory canvas used by the G1 agents (no writes here).

Facts are shown with their age, observer and provenance so every agent (and the planner model) reasons about how old a
piece of shared memory is, not just what it says."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from crossbot.tasks import handover as H

FUNCTIONAL = ("sitting_at", "on", "held_by", "located_in", "near", "inside", "contents")   # one current value per subject


def current(g) -> List[Any]:
    return [f for f in getattr(g, "facts", {}).values() if getattr(f, "valid_to", None) is None]


def age_s(f, now: Optional[float] = None) -> float:
    return round((time.time() if now is None else now) - H.confirmed_at(f), 1)


def fact_rows(g, now: float, skip_prefixes: Sequence[str] = ("chair_", "seat"), limit: int = 120) -> List[str]:
    rows = []
    for f in sorted(current(g), key=lambda f: (f.subject, f.predicate)):
        if str(f.subject).startswith(tuple(skip_prefixes)):
            continue
        o = f.obj if not isinstance(f.obj, list) else "[" + ", ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in f.obj) + "]"
        rows.append(f"{f.predicate}({f.subject}, {o})  age {age_s(f, now):.0f} s, by {f.observer or '?'} [{f.source}]")
    return rows[:limit] + ([f"... ({len(rows) - limit} more)"] if len(rows) > limit else [])


def conflicts(g) -> List[Dict[str, Any]]:
    """Two or more CURRENT facts with the same subject and a functional predicate but different values (e.g. two robots
    recorded the guest at different tables and nothing closed the older one)."""
    by: Dict[Tuple[str, str], List[Any]] = {}
    for f in current(g):
        if f.predicate in FUNCTIONAL:
            by.setdefault((f.subject, f.predicate), []).append(f)
    out = []
    for (s, p), fs in by.items():
        vals = {str(f.obj) for f in fs}
        if len(vals) > 1:
            out.append({"subject": s, "predicate": p, "values": sorted(vals), "fact_ids": [f.id for f in fs],
                        "observers": sorted({f.observer for f in fs})})
    return out


def value(g, subject: str, predicate: str) -> Optional[Any]:
    fs = [f for f in current(g) if f.subject == subject and f.predicate == predicate]
    return max(fs, key=H.confirmed_at).obj if fs else None


def latest(g, subject: str, predicate: str):
    fs = [f for f in current(g) if f.subject == subject and f.predicate == predicate]
    return max(fs, key=H.confirmed_at) if fs else None


def position(g, pri: Dict[str, Dict[str, Any]], eid: str, allow_prior: bool = True) -> Optional[Tuple[float, ...]]:
    """Where an entity is: measured pose in memory, else its at_position fact, else the map prior (fixtures only)."""
    est = getattr(g, "poses", {}).get(eid) if eid else None
    if est is not None and getattr(est, "position", None) is not None and getattr(est, "status", "") != "layout":
        return tuple(float(v) for v in est.position)
    ap = value(g, eid, "at_position")
    if isinstance(ap, list) and len(ap) >= 2:
        return tuple(float(v) for v in ap[:2])
    if not allow_prior:
        return None
    e = pri.get(eid) or {}
    if (e.get("attrs") or {}).get("hidden_position"):
        return None                       # people: never from authored priors
    p = e.get("pos")
    return tuple(float(v) for v in p) if p else None


def approach(pri: Dict[str, Dict[str, Any]], eid: str) -> Optional[Tuple[float, float]]:
    a = (pri.get(eid) or {}).get("approach")
    return (float(a[0]), float(a[1])) if a else None


def approach_pose(pri: Dict[str, Dict[str, Any]], eid: str) -> Optional[Tuple[float, ...]]:
    """The pack map's approach pose with its heading when it has one: (x, y, yaw_deg) (layout robot_pose), else (x, y)."""
    a = (pri.get(eid) or {}).get("approach")
    return tuple(float(v) for v in a[:3]) if a else None


def priors(pack) -> Dict[str, Dict[str, Any]]:
    try:
        return {(e["id"] if isinstance(e, dict) else e.id): (e if isinstance(e, dict) else dict(e.__dict__)) for e in pack.load_priors().entities}
    except Exception:
        return {}


LOCATION = ("sitting_at", "on", "held_by", "located_in", "near", "inside")


def known_ids(ctx) -> set:
    """Ids shared memory knows: registered entities and regions, plus every id a CURRENT location fact refers to (a table
    another robot saw a guest at is known even if nobody registered the table itself)."""
    g = ctx.canvas.g
    ids = set(g.entities) | set(g.regions)
    for f in current(g):
        ids.add(f.subject)
        if f.predicate in LOCATION and isinstance(f.obj, str):
            ids.add(f.obj)
    return ids


def dist2(a, b) -> float:
    return math.dist(a[:2], b[:2])


def freshness_check(g, atoms: Iterable[str], env: Dict[str, Any], freshness_s: Dict[str, float], block_g=None):
    """H.check_atoms with the per-predicate freshness bounds of the task kind (ok, missing, stale, checked, env)."""
    return H.check_atoms(g, list(atoms), dict(env), time.time(), dict(freshness_s or {}), block_g=block_g)
