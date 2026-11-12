"""Placement-surface semantics: can a thing be put down ON this entity?

One environment-independent rule shared by every world backend and by the agents (issue #12: a live LLM run put a
carried object on a seat and the symbolic lab accepted it). The verdict comes from what the environment pack and the
memory say about the entity, never from entity names:

  1. an explicit ``support`` attribute (true/false) on the entity wins: env packs set it where the geometry alone does
     not say (an object that is meant to carry other objects);
  2. authored placement geometry means support: ``place_point`` (where placed objects end up) or ``top_height``
     (a work top), as the env-pack priors provide them;
  3. a generic surface ontology: entity types that are horizontal work surfaces by definition;
  4. everything else is not a placement surface (people, places, doors, seating and objects without a support
     attribute all land here; there is no list of forbidden names).

Load limits use ``max_load_kg`` when the pack gives one. Placing an object on itself or on something that rests on it
is rejected (support cycle). ``SupportVerdict.known`` is False when the entity carries no semantic evidence at all;
agents treat that as unknown (the body decides), world backends treat it as not a support.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Optional

# horizontal surfaces by definition of the type; nothing site-specific appears here
SURFACE_TYPES = frozenset({"surface", "table", "workstation", "counter", "shelf", "desk", "bench", "workbench"})


@dataclass(frozen=True)
class SupportVerdict:
    ok: bool
    reason: str
    known: bool = True          # False: no semantic evidence either way (only a missing/untyped entity)


def support_verdict(etype: Optional[str], attrs: Optional[Dict[str, Any]] = None, place_point: Any = None,
                    eid: str = "target") -> SupportVerdict:
    """Is an entity of this type/attrs a placement surface? Pure function of env-pack/memory semantics."""
    a = attrs or {}
    if isinstance(a.get("support"), bool):
        return SupportVerdict(a["support"], f"{eid} declares support=true" if a["support"]
                              else f"{eid} (type {etype}) is not a support surface: it declares support=false")
    if place_point is not None or a.get("place_point") is not None:
        return SupportVerdict(True, f"{eid} has an authored place_point")
    if a.get("top_height") is not None:
        return SupportVerdict(True, f"{eid} has a work top (top_height)")
    if etype in SURFACE_TYPES:
        return SupportVerdict(True, f"{eid} is a {etype}, a placement surface type")
    if etype is None:
        return SupportVerdict(False, f"{eid} is unknown", known=False)
    return SupportVerdict(False, f"{eid} (type {etype}) is not a support surface: no support attribute, no placement geometry, "
                                 f"not a surface type")


def placement_verdict(obj: str, target: str, entity: Callable[[str], Optional[Dict[str, Any]]],
                      resting_on: Callable[[str], Optional[str]], mass_kg: Optional[float] = None) -> SupportVerdict:
    """Full check for place(obj, target). entity(id) -> {type, attrs, place_point} or None; resting_on(id) -> the entity
    id that id is currently on/inside/held by (or None)."""
    if obj == target:
        return SupportVerdict(False, f"cannot place {obj} on itself")
    e = entity(target)
    if e is None:
        return SupportVerdict(False, f"{target} is unknown", known=False)
    v = support_verdict(e.get("type"), e.get("attrs"), e.get("place_point"), target)
    if not v.ok:
        return v
    cur, seen = target, set()
    while cur is not None and cur not in seen:            # support cycle: target rests (transitively) on obj
        seen.add(cur)
        cur = resting_on(cur)
        if cur == obj:
            return SupportVerdict(False, f"{target} rests on {obj}; placing {obj} on it would make a support cycle")
    cap = (e.get("attrs") or {}).get("max_load_kg")
    if cap is not None and mass_kg is not None and float(mass_kg) > float(cap):
        return SupportVerdict(False, f"{obj} weighs {mass_kg:g} kg > {target} max_load_kg {float(cap):g}")
    return v
