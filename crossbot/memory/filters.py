"""Retrieval filters over the Neo4j memory canvas (issue #11).

A MemoryFilter selects which facts a retriever may use and return:

  robots          fact observer in this set (the robot / agent that asserted it)
  entity_types    the fact's SUBJECT entity has one of these types (object, fixture, door, person, place, robot, event, ...)
  regions         the fact's subject is in one of these regions at the reference time t_ref (as_of, else t_to, else now):
                  the region entity itself; anything linked to it by a chain of location facts (located_in / on / inside /
                  held_by / sitting_at, up to 5 hops) current at t_ref and passing the evidence filter; or anything whose
                  LATEST :Observation at or before t_ref that passes the evidence filter (observing robot, observation
                  source) lies inside the region's footprint polygon. Membership is judged at ONE instant: with a window,
                  a subject that left the region before t_to is not a member. Authored object positions (layout poses,
                  Entity.position with pose_source 'layout') never place an entity in a region; authored region OUTLINES
                  (footprints from add_place, map annotations) are allowed: they define the region, they are not
                  evidence about where an object is.
  t_from, t_to    validity interval [valid_from, valid_to) overlaps [t_from, t_to]
  as_of           fact current at as_of (valid_from <= as_of < valid_to)
  sources         allow-list of fact sources (perception, interaction, affordance, promotion, layout, user, privileged_sim)
  exclude_sources deny-list; DEFAULT ('privileged_sim',): simulator ground truth written by privileged backends
                  (crossbot/runtime/robot.py on the runtime branch) is never retrieved unless asked for explicitly

A fact or observation WITHOUT a source is 'unknown' (never coerced to perception): it fails every allow-list that does not
name 'unknown' and is excluded by MemoryFilter.deployment().

Profiles
  MemoryFilter()                      default: everything except privileged_sim. Research / labelled evaluation tooling.
  MemoryFilter.deployment()           allow-list of MEASURED sources only: perception, interaction, affordance; denies
                                      privileged_sim, layout and unknown. Every planner / agent / runtime consumer that
                                      acts in deployment (crossbot/agent RobotAgent retrievers, the runtime's
                                      retriever_factory, fallback target lookup) MUST use it.
                                      'promotion' (canvas-derived, e.g. locked doors from failed open attempts) is
                                      EXCLUDED: its inputs' provenance is not recorded on the promoted fact, so a promotion
                                      from privileged or authored inputs would launder them. Opt in with
                                      deployment(allow_promotion=True) only on a canvas known to hold no privileged_sim /
                                      layout inputs. 'user' (human-asserted) is excluded unless allow_user=True.
  MemoryFilter.including_privileged() explicit opt-in for labelled privileged evaluation: nothing excluded by source.

Two scopes, so that a graph walk is not cut by a result filter:
  evidence  robots, time, sources / exclude_sources: facts outside it do not exist for the retriever (not returned, not
            walked, not used to derive region membership)
  result    entity_types, regions: restrict what is returned (graph retrievers may still traverse other entities)
For single-stage retrievers (dense, BM25, hybrid) both scopes apply to the returned facts.

The Cypher predicates are generated with fixed parameter names (f_*) and a caller-chosen node variable; values are always
passed as parameters, never interpolated.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

PRIVILEGED_SOURCES: Tuple[str, ...] = ("privileged_sim",)
UNKNOWN_SOURCE = "unknown"
MEASURED_SOURCES: Tuple[str, ...] = ("perception", "interaction", "affordance")
DEPLOYMENT_DENY: Tuple[str, ...] = ("privileged_sim", "layout", UNKNOWN_SOURCE)
LOCATION_PREDICATES: Tuple[str, ...] = ("located_in", "on", "inside", "held_by", "sitting_at")
NEVER = 1e300


def _tup(x) -> Optional[Tuple[str, ...]]:
    if x is None:
        return None
    if isinstance(x, str):
        return (x,)
    return tuple(str(v) for v in x)


@dataclass(frozen=True)
class MemoryFilter:
    robots: Optional[Tuple[str, ...]] = None
    entity_types: Optional[Tuple[str, ...]] = None
    regions: Optional[Tuple[str, ...]] = None
    t_from: Optional[float] = None
    t_to: Optional[float] = None
    as_of: Optional[float] = None
    sources: Optional[Tuple[str, ...]] = None
    exclude_sources: Tuple[str, ...] = PRIVILEGED_SOURCES

    def __post_init__(self):
        for k in ("robots", "entity_types", "regions", "sources"):
            object.__setattr__(self, k, _tup(getattr(self, k)))
        object.__setattr__(self, "exclude_sources", _tup(self.exclude_sources) or ())
        if self.t_from is not None and self.t_to is not None and self.t_from > self.t_to:
            raise ValueError(f"empty time window: t_from {self.t_from} > t_to {self.t_to}")

    # ---------------- construction helpers ----------------
    @classmethod
    def deployment(cls, allow_promotion: bool = False, allow_user: bool = False, **kw) -> "MemoryFilter":
        """Deployment profile: measured sources only (see module docstring); privileged_sim, layout, unknown denied."""
        src = MEASURED_SOURCES + (("promotion",) if allow_promotion else ()) + (("user",) if allow_user else ())
        return cls(sources=src, exclude_sources=DEPLOYMENT_DENY, **kw)

    @classmethod
    def including_privileged(cls, **kw) -> "MemoryFilter":
        """Explicit opt-in for labelled privileged evaluation: nothing is excluded by source."""
        return cls(exclude_sources=(), **kw)

    def with_(self, **kw) -> "MemoryFilter":
        return replace(self, **kw)

    @property
    def is_default(self) -> bool:
        return self == MemoryFilter()

    def evidence_only(self) -> "MemoryFilter":
        return replace(self, entity_types=None, regions=None)

    def reference_time(self, t_now: Optional[float] = None) -> Optional[float]:
        """Time at which region membership is judged: as_of, else the end of the window, else now."""
        return self.as_of if self.as_of is not None else (self.t_to if self.t_to is not None else t_now)

    def key(self) -> Tuple:
        return (self.robots, self.entity_types, self.regions, self.t_from, self.t_to, self.as_of, self.sources, self.exclude_sources)

    # ---------------- Cypher ----------------
    def evidence_cypher(self, v: str = "n") -> Tuple[str, Dict[str, Any]]:
        """Predicate on a :Fact variable `v` for the evidence scope (robots, time, sources)."""
        assert v.isidentifier()
        c: List[str] = []; p: Dict[str, Any] = {}
        if self.robots is not None:
            c.append(f"{v}.observer IN $f_robots"); p["f_robots"] = list(self.robots)
        if self.sources is not None:
            c.append(f"coalesce({v}.source, '{UNKNOWN_SOURCE}') IN $f_sources"); p["f_sources"] = list(self.sources)
        if self.exclude_sources:
            c.append(f"NOT coalesce({v}.source, '{UNKNOWN_SOURCE}') IN $f_xsources"); p["f_xsources"] = list(self.exclude_sources)
        if self.t_to is not None:
            c.append(f"{v}.valid_from <= $f_t_to"); p["f_t_to"] = float(self.t_to)
        if self.t_from is not None:
            c.append(f"coalesce({v}.valid_to, {NEVER}) > $f_t_from"); p["f_t_from"] = float(self.t_from)
        if self.as_of is not None:
            c.append(f"{v}.valid_from <= $f_as_of AND coalesce({v}.valid_to, {NEVER}) > $f_as_of"); p["f_as_of"] = float(self.as_of)
        return " AND ".join(c), p

    def observation_cypher(self, v: str = "o") -> Tuple[str, Dict[str, Any]]:
        """Evidence predicate on an :Observation variable (observing robot, observation source; missing source = unknown).
        Time is handled by the caller (latest observation at or before the reference time)."""
        assert v.isidentifier()
        c: List[str] = []; p: Dict[str, Any] = {}
        if self.robots is not None:
            c.append(f"{v}.robot IN $f_robots"); p["f_robots"] = list(self.robots)
        if self.sources is not None:
            c.append(f"coalesce({v}.source, '{UNKNOWN_SOURCE}') IN $f_sources"); p["f_sources"] = list(self.sources)
        if self.exclude_sources:
            c.append(f"NOT coalesce({v}.source, '{UNKNOWN_SOURCE}') IN $f_xsources"); p["f_xsources"] = list(self.exclude_sources)
        return " AND ".join(c), p

    def accepts_observation(self, o: Dict[str, Any]) -> bool:
        src = o.get("source") or UNKNOWN_SOURCE
        if self.robots is not None and o.get("robot") not in self.robots:
            return False
        if self.sources is not None and src not in self.sources:
            return False
        return src not in self.exclude_sources

    def result_cypher(self, v: str = "n", region_members: Optional[Iterable[str]] = None) -> Tuple[str, Dict[str, Any]]:
        """Predicate on a :Fact variable `v` for the result scope. Region filters need the resolved member ids
        (Neo4jStore.region_members); passing None while regions are set is an error, not a silent no-op."""
        assert v.isidentifier()
        c: List[str] = []; p: Dict[str, Any] = {}
        if self.entity_types is not None:
            c.append(f"EXISTS {{ MATCH ({v})-[:SUBJECT]->(fe:Entity) WHERE fe.type IN $f_types }}"); p["f_types"] = list(self.entity_types)
        if self.regions is not None:
            if region_members is None:
                raise ValueError("region filter needs resolved region members (Neo4jStore.region_members)")
            c.append(f"{v}.subject IN $f_region_members"); p["f_region_members"] = sorted(set(region_members))
        return " AND ".join(c), p

    def fact_cypher(self, v: str = "n", region_members: Optional[Iterable[str]] = None) -> Tuple[str, Dict[str, Any]]:
        a, pa = self.evidence_cypher(v); b, pb = self.result_cypher(v, region_members)
        return " AND ".join(x for x in (a, b) if x), {**pa, **pb}

    # ---------------- Python (reference / leakage checks) ----------------
    def accepts_evidence(self, f) -> bool:
        src = getattr(f, "source", None) or UNKNOWN_SOURCE
        if self.robots is not None and f.observer not in self.robots:
            return False
        if self.sources is not None and src not in self.sources:
            return False
        if src in self.exclude_sources:
            return False
        vt = NEVER if f.valid_to is None else f.valid_to
        if self.t_to is not None and not f.valid_from <= self.t_to:
            return False
        if self.t_from is not None and not vt > self.t_from:
            return False
        if self.as_of is not None and not (f.valid_from <= self.as_of < vt):
            return False
        return True

    def accepts(self, f, entity_type: Callable[[str], Optional[str]], region_members: Optional[Set[str]] = None) -> bool:
        if not self.accepts_evidence(f):
            return False
        if self.entity_types is not None and entity_type(f.subject) not in self.entity_types:
            return False
        if self.regions is not None:
            if region_members is None:
                raise ValueError("region filter needs resolved region members")
            if f.subject not in region_members:
                return False
        return True


def region_members_py(graph, flt: MemoryFilter, t: Optional[float], observations: Optional[Iterable[Dict[str, Any]]] = None) -> Set[str]:
    """Reference implementation of Neo4jStore.region_members on an in-process MemoryGraph (tests, benchmarks).
    t=None means now: only currently open location facts, the latest observation overall. `observations`: records
    {entity, robot, source, stamp, position} (the in-process mirror does not load :Observation nodes); positions held
    by the graph mirror (fused / layout poses) are deliberately NOT used."""
    if flt.regions is None:
        return set()
    ev = flt.evidence_only().with_(as_of=None, t_from=None, t_to=None)
    member: Set[str] = {r for r in flt.regions if r in graph.entities}
    frontier = set(member)
    for _ in range(5):
        nxt = set()
        for o in frontier:
            for fid in graph.by_object.get(o, []):
                f = graph.facts[fid]
                if f.predicate in LOCATION_PREDICATES and ev.accepts_evidence(f) and (f.valid_to is None if t is None else f.current_at(t)) and f.subject not in member:
                    nxt.add(f.subject)
        member |= nxt; frontier = nxt
        if not frontier:
            break
    latest: Dict[str, Dict[str, Any]] = {}
    for o in observations or []:
        if (t is None or o["stamp"] <= t) and ev.accepts_observation(o):
            if o["entity"] not in latest or o["stamp"] > latest[o["entity"]]["stamp"]:
                latest[o["entity"]] = o
    for eid, o in latest.items():
        for r in flt.regions:
            reg = graph.regions.get(r)
            if reg is not None and reg.contains(o["position"]):
                member.add(eid)
    return member
