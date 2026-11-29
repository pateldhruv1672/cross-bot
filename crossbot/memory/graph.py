"""Temporal memory graph: the Python API for Cross-Bot memory (per-robot local memory and the shared canvas).

Canonical store: Neo4j (crossbot/memory/store_neo4j.py). A MemoryGraph opened on a Neo4jStore + namespace writes every
change in one Neo4j transaction (Neo4j decides functional/exclusive supersession under a lock on the subject node) and
keeps an in-process mirror (`entities`, `facts`) of that namespace for fast reads by the agents. Without a store the
same object is an in-memory graph (unit tests, synthetic benchmark worlds before import). There is no SQLite.

Entities: object, fixture, door, person, place, robot, keyframe, event, task, step.
Facts: (subject, predicate, object-or-value) with valid_from / valid_to, observer robot, confidence, source,
scope (world | body) and capability context. Functional predicates (one current value per subject, e.g. located_in,
on, inside, sitting_at, door_state, locked) close the previous fact when a new value arrives, so history is kept.
Spatial: map-frame observations fused into a pose estimate per entity; places carry polygon footprints and
`located_in` is derived from coordinates (crossbot/memory/spatial.py). Sources: perception | interaction | affordance
| promotion | user | layout (authored map prior, never a robot observation).
"""
from __future__ import annotations
import dataclasses, itertools, json, time, uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from . import spatial as S

FUNCTIONAL = {"near", "located_in", "on", "inside", "at_position", "sitting_at", "door_state", "locked", "state", "fullness",
              "held_by", "contents", "status", "is_opened", "occupied_by", "presence", "usually_at", "fill_fraction"}
# A measured fill reading is one current value per cup: the newest reading supersedes the older one (e2ediag_8 F8-3: 0.001 and
# 0.831 were both current, so the cup stayed 'not empty' after an empty reading).
EMPTY_FILL = 0.05


def _empty_fill(v: Any) -> bool:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return False
    return x == x and x <= EMPTY_FILL


# Cross-predicate closure: asserting (predicate, value) with closes(value) true also closes the subject's current facts of the
# listed predicates (same scope/body, same trust rule). A measured empty cup has no contents, so an empty fill reading closes
# contents(cup, *). brewed_with and assumed_contents are records of an action / an assumption and are never closed by it.
CROSS_CLOSE = {"fill_fraction": (("contents",), _empty_fill)}


def cross_close_predicates(predicate: str, obj: Any) -> Tuple[str, ...]:
    rule = CROSS_CLOSE.get(predicate)
    return tuple(rule[0]) if rule and rule[1](obj) else ()
# Location predicates are mutually exclusive: asserting any closes the current fact of the others for that subject.
EXCLUSIVE_GROUPS = [{"located_in", "on", "inside", "held_by", "sitting_at"}]
LOCATION = ("inside", "on", "held_by", "sitting_at", "located_in")
# General definitions of each relation, used for relation-aware retrieval (GraphRAG). Written per predicate, not per query.
PREDICATE_DESCRIPTIONS = {
    "located_in": "where something is: the room or area it is located in",
    "on": "where an object is: the surface or fixture it rests on",
    "inside": "where an object is: the container, cabinet or drawer it is inside",
    "held_by": "who is holding or carrying the object",
    "sitting_at": "where a person is sitting: their seat or chair",
    "door_state": "whether a door is open or closed, and so whether one can pass through it",
    "locked": "whether a door or container is locked and cannot be opened",
    "open_attempt": "the result of a robot trying to open a door or fixture",
    "contents": "what is inside a container, cabinet or drawer, as seen when it was opened",
    "connects": "which rooms or areas a door connects",
    "did": "an action a robot performed",
    "target": "the object or place an action was performed on",
    "outcome": "whether an action succeeded or failed",
    "next": "the action that came right after another action",
    "usually_at": "a learned routine: where something is usually kept or where a person usually sits",
}
RELATIONAL = {"located_in", "on", "inside", "sitting_at", "held_by", "connects", "part_of", "depicts", "next", "target",
              "by", "about_step", "near", "occupied_by", "same_as"}


@dataclass
class Entity:
    id: str
    type: str
    label: str
    aliases: List[str] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)
    created_t: float = 0.0


@dataclass
class Fact:
    id: str
    subject: str
    predicate: str
    obj: Any                      # entity id (for RELATIONAL predicates) or a literal value
    valid_from: float
    valid_to: Optional[float] = None
    observer: str = ""
    confidence: float = 0.8
    source: str = "unknown"       # perception | interaction | affordance | promotion | user | layout | privileged_sim | unknown
                                  # (no default provenance: a writer that does not say where a fact came from gets 'unknown')
    scope: str = "world"          # world | body
    body: Optional[str] = None    # robot id when scope == body
    capability_context: Dict[str, Any] = field(default_factory=dict)
    evidence: List[str] = field(default_factory=list)
    superseded_by: Optional[str] = None

    def current_at(self, t: float) -> bool:
        return self.valid_from <= t and (self.valid_to is None or t < self.valid_to)


def trusted_source(source: Optional[str]) -> bool:
    """Measured provenance (the deployment allow-list core: perception, interaction, affordance)."""
    from .filters import MEASURED_SOURCES
    return (source or "unknown") in MEASURED_SOURCES


def may_supersede(new_source: Optional[str], old_source: Optional[str]) -> bool:
    """Supersession is trust-monotone: an UNTRUSTED fact (privileged_sim, layout, promotion, user, unknown, ...) never
    closes, truncates or extends a TRUSTED (measured) one. Trusted evidence may supersede anything; untrusted evidence
    may supersede untrusted. Consequence: across trust classes a subject can have two current values of one exclusive
    group (e.g. trusted held_by(cup, g1) and unknown on(cup, table)); the deployment view sees only the trusted one and
    blocking checks on the full graph see both, so untrusted writes can neither add nor remove deployment evidence."""
    return trusted_source(new_source) or not trusted_source(old_source)


def decide_assert(open_facts: List[Fact], predicate: str, obj: Any, t: float, scope: str, body: Optional[str],
                  source: Optional[str] = None):
    """Supersession rule shared by the in-memory graph and the Neo4j transaction (one implementation of the semantics).
    open_facts: the subject's facts in insertion order: at least every open fact of the group and every closed one that
    ends after t (the in-memory graph passes all of them; facts that ended before t are ignored). Returns (action, fact_to_extend, facts_to_close, later) where
    `later` is the earliest open fact of the group that starts AFTER t: an out-of-order (late-arriving) assertion is
    stored already closed at later.valid_from, so a subject never has two current values of the same trust class (found
    by the concurrent writer test against Neo4j). `source` is the NEW fact's provenance: see may_supersede (an
    untrusted fact never closes or extends a trusted one, and a trusted fact is never truncated by an untrusted later
    one); extending (same value re-observed) also requires the same source, so freshness / evidence never crosses
    provenance."""
    if predicate not in FUNCTIONAL:
        return "create", None, [], None
    group = next((grp for grp in EXCLUSIVE_GROUPS if predicate in grp), {predicate})
    src = source or "unknown"
    closes, later, ext = [], None, None
    for old in open_facts:
        if old.predicate not in group or old.scope != scope or old.body != body:
            continue
        if old.valid_from > t:
            # any later fact of the group (open OR already closed) bounds a late arrival (e2e 2026-11-12: two late facts
            # used to both end at the current fact's start, so the history had two values at once)
            if may_supersede(old.source, src) and (later is None or old.valid_from < later.valid_from):
                later = old
            continue
        if old.valid_to is not None and not (old.valid_from <= t < old.valid_to):
            continue                                            # history that ended before t: untouched
        if old.obj == obj and old.predicate == predicate and (old.source or "unknown") == src:
            ext = old                                           # same value, same provenance: keep the original start
            break
        if may_supersede(src, old.source):
            closes.append(old)                                  # open: superseded at t; closed but spanning t: truncated at t
    cross = cross_close_predicates(predicate, obj)
    if cross:                                                   # facts current at t only (a later one is not touched)
        closes += [old for old in open_facts if old.predicate in cross and old.scope == scope and old.body == body
                   and old.current_at(t) and may_supersede(src, old.source) and old not in closes]
    if ext is not None:
        return "extend", ext, closes, None
    return "create", None, closes, later


class MemoryGraph:
    def __init__(self, store=None, namespace: str = "local", fusion: str = "per_sensor", min_std_m: float = 0.003,
                 dynamic_types: Sequence[str] = ("person",), track_window_s: float = 2.5, stale_after_s: float = 10.0,
                 write_mode: str = "append"):
        if isinstance(store, str):
            raise TypeError("MemoryGraph no longer takes a file path (SQLite was removed); pass a crossbot.memory.store_neo4j.Neo4jStore")
        # write_mode: 'append' (default, the system's semantics): superseded facts are closed and kept with their source,
        # observer and evidence (history + provenance). 'rewrite' is the paper-strategy S2 BASELINE only (rewrite-in-place
        # memory, as in update-the-entry agent memories): a new value of a functional predicate overwrites the current
        # fact in place (no history, only the latest provenance; a late-arriving older value is dropped). In-process
        # only; never used by robots (docs/strategies/S2.md).
        if write_mode not in ("append", "rewrite"):
            raise ValueError(f"write_mode must be 'append' or 'rewrite', not {write_mode!r}")
        if write_mode == "rewrite" and store is not None:
            raise ValueError("write_mode='rewrite' is an in-process benchmark baseline; it is not supported on a Neo4j store")
        self.write_mode = write_mode
        self.entities: Dict[str, Entity] = {}
        self.facts: Dict[str, Fact] = {}
        self.by_subject: Dict[str, List[str]] = {}
        self.by_object: Dict[str, List[str]] = {}
        self.poses: Dict[str, S.PoseEstimate] = {}
        self.pose_history: Dict[str, List[Tuple[float, S.PoseEstimate]]] = {}
        self.regions: Dict[str, S.Region] = {}
        self._ids = itertools.count(1)
        self.store, self.ns = store, namespace
        self.fusion, self.min_std_m = fusion, min_std_m
        # Entity types tracked as dynamic: last-seen pose over a short window (spatial.track), immediate moves, and
        # 'last_seen' instead of possibly_moved/missing. Everything else is a static object (spatial.fuse).
        self.dynamic_types, self.track_window_s, self.stale_after_s = set(dynamic_types), track_window_s, stale_after_s
        if store is not None:
            store.ensure_schema()
            self._load()

    # ---------------- persistence ----------------
    def _load(self):
        ents, facts, poses, regions = self.store.load(self.ns)
        for e in ents:
            self.entities[e.id] = e
        for f, obj_is_entity in facts:
            self._index(f, obj_is_entity)
        self.poses.update(poses); self.regions.update(regions)

    def _index(self, f: Fact, obj_is_entity: Optional[bool] = None):
        self.facts[f.id] = f
        self.by_subject.setdefault(f.subject, []).append(f.id)
        if obj_is_entity if obj_is_entity is not None else (isinstance(f.obj, str) and f.obj in self.entities):
            self.by_object.setdefault(f.obj, []).append(f.id)

    def _new_id(self) -> str:
        return f"f{uuid.uuid4().hex[:12]}" if self.store is not None else f"f{next(self._ids)}"

    def reload(self):
        """Re-read the namespace from the store (other robots may have written to the shared canvas)."""
        if self.store is None:
            return
        self.entities.clear(); self.facts.clear(); self.by_subject.clear(); self.by_object.clear(); self.poses.clear(); self.regions.clear()
        self._load()

    # ---------------- writes ----------------
    def add_entity(self, id: str, type: str, label: str, aliases: Optional[List[str]] = None, attrs: Optional[Dict[str, Any]] = None, created_t: float = 0.0) -> Entity:
        if id in self.entities:
            e = self.entities[id]
            changed = False
            for a in aliases or []:
                if a not in e.aliases:
                    e.aliases.append(a); changed = True
            if attrs and any(e.attrs.get(k) != v for k, v in attrs.items()):
                e.attrs.update(attrs); changed = True
            if changed and self.store is not None:
                self.store.upsert_entity(self.ns, e, self.entity_text(e))
            return e
        e = Entity(id, type, label, list(aliases or []), dict(attrs or {}), created_t)
        self.entities[id] = e
        if self.store is not None:
            self.store.upsert_entity(self.ns, e, self.entity_text(e))
        return e

    def assert_fact(self, subject: str, predicate: str, obj: Any, t: Optional[float] = None, observer: str = "", confidence: float = 0.8,
                    source: Optional[str] = None, scope: str = "world", body: Optional[str] = None,
                    capability_context: Optional[Dict[str, Any]] = None, evidence: Optional[List[str]] = None, id: Optional[str] = None,
                    valid_from: Optional[float] = None, **_ignored) -> Fact:
        """source: the fact's provenance. Omitted / None / '' is stored as 'unknown' (never perception): producers must
        say what they measured (perception, interaction, affordance), derived (promotion), authored (layout), or
        simulated (privileged_sim). MemoryFilter.deployment() refuses 'unknown'."""
        source = source or "unknown"
        t = valid_from if valid_from is not None else (time.time() if t is None else t)
        f = Fact(id or self._new_id(), subject, predicate, obj, t, None, observer, confidence, source, scope, body,
                 dict(capability_context or {}), list(evidence or []))
        if self.store is not None:       # Neo4j decides under a lock on the subject; the mirror applies its decision
            action, ext, closed = self.store.assert_fact(self.ns, f, self)      # may set f.valid_to (late arrival)
            for cid, vt, sup in closed:
                if cid in self.facts:
                    self.facts[cid].valid_to = vt; self.facts[cid].superseded_by = sup
            if action == "extend":
                old = self.facts.get(ext.id)
                if old is not None:
                    old.confidence, old.evidence, old.capability_context = ext.confidence, ext.evidence, ext.capability_context
                    return old
                return ext
            self._index(f)
            return f
        action, old, closes, later = decide_assert([self.facts[i] for i in self.by_subject.get(subject, [])], predicate, obj, t, scope, body,
                                                   source)
        if self.write_mode == "rewrite":
            return self._rewrite(f, action, old, closes, later)
        for c in closes:
            c.valid_to = t; c.superseded_by = old.id if action == "extend" else f.id
        if action == "extend":
            self._extend(old, f)
            return old
        if later is not None:
            f.valid_to, f.superseded_by = later.valid_from, later.id
        self._index(f)
        return f

    def _rewrite(self, f: Fact, action: str, old: Optional[Fact], closes: List[Fact], later: Optional[Fact]) -> Optional[Fact]:
        """write_mode='rewrite' (S2 baseline): overwrite the current fact of the group in place."""
        group = next((grp for grp in EXCLUSIVE_GROUPS if f.predicate in grp), {f.predicate})
        for c in [c for c in closes if c.predicate not in group]:      # cross-predicate closure (e.g. contents on an empty reading)
            self._forget(c)
        closes = [c for c in closes if c.predicate in group]
        if later is not None:            # an older value arriving after a newer one: a rewrite memory keeps the newer entry
            return later
        if action == "extend":           # same value: only the latest provenance is kept
            old.observer, old.confidence, old.source = f.observer, f.confidence, f.source
            old.evidence, old.capability_context = list(f.evidence), dict(f.capability_context)
            for c in closes:
                self._forget(c)
            return old
        if not closes:
            self._index(f)
            return f
        keep, rest = closes[0], closes[1:]
        for c in rest:
            self._forget(c)
        if keep.obj != f.obj and isinstance(keep.obj, str) and keep.id in self.by_object.get(keep.obj, []):
            self.by_object[keep.obj].remove(keep.id)
        for k in ("predicate", "obj", "valid_from", "observer", "confidence", "source", "scope", "body"):
            setattr(keep, k, getattr(f, k))
        keep.capability_context, keep.evidence, keep.valid_to, keep.superseded_by = dict(f.capability_context), list(f.evidence), None, None
        if isinstance(f.obj, str) and f.obj in self.entities and keep.id not in self.by_object.get(f.obj, []):
            self.by_object.setdefault(f.obj, []).append(keep.id)
        return keep

    def _forget(self, c: Fact):
        self.facts.pop(c.id, None)
        if c.id in self.by_subject.get(c.subject, []):
            self.by_subject[c.subject].remove(c.id)
        if isinstance(c.obj, str) and c.id in self.by_object.get(c.obj, []):
            self.by_object[c.obj].remove(c.id)

    @staticmethod
    def _extend(old: Fact, new: Fact):
        old.confidence = max(old.confidence, new.confidence)
        old.evidence += [e for e in new.evidence if e not in old.evidence]
        if new.observer and new.observer != old.observer and new.observer not in old.capability_context.get("also_observed_by", []):
            old.capability_context.setdefault("also_observed_by", []).append(new.observer)
        # freshness: a re-observation keeps the original start but records when the value was last confirmed;
        # readers judge freshness by max(valid_from, last_confirmed)
        prev = old.capability_context.get("last_confirmed", old.valid_from)
        old.capability_context["last_confirmed"] = max(float(prev), float(new.valid_from))

    def retract(self, fact_id: str, t: float):
        f = self.facts.get(fact_id)
        if f and f.valid_to is None:
            f.valid_to = t
            if self.store is not None:
                self.store.close_fact(self.ns, f, self.fact_text(f))

    def mark_fact(self, fact_id: str, key: str, value: Any):
        """Set a bookkeeping key in a fact's capability_context (persisted)."""
        f = self.facts[fact_id]; f.capability_context[key] = value
        if self.store is not None:
            self.store.set_fact_context(self.ns, f)

    # ---------------- reads ----------------
    def facts_of(self, entity_id: str, t: Optional[float] = None, include_incoming: bool = True, predicate: Optional[str] = None) -> List[Fact]:
        ids = list(self.by_subject.get(entity_id, [])) + (list(self.by_object.get(entity_id, [])) if include_incoming else [])
        out = [self.facts[i] for i in ids]
        if predicate:
            out = [f for f in out if f.predicate == predicate]
        if t is not None:
            out = [f for f in out if f.current_at(t)]
        return out

    def current(self, subject: str, predicate: str, t: Optional[float] = None, scope: str = "world", body: Optional[str] = None) -> Optional[Fact]:
        t = float("inf") if t is None else t
        cands = [f for f in self.facts_of(subject, include_incoming=False, predicate=predicate)
                 if f.scope == scope and f.body == body and f.valid_from <= t and (f.valid_to is None or t < f.valid_to)]
        return max(cands, key=lambda f: f.valid_from) if cands else None

    def history(self, subject: str, predicate: str) -> List[Fact]:
        return sorted(self.facts_of(subject, include_incoming=False, predicate=predicate), key=lambda f: f.valid_from)

    def neighbors(self, entity_id: str, t: Optional[float] = None) -> List[Tuple[str, Fact]]:
        out = []
        for f in self.facts_of(entity_id, t=t):
            if f.predicate in RELATIONAL and isinstance(f.obj, str) and f.obj in self.entities:
                out.append((f.obj if f.subject == entity_id else f.subject, f))
        return out

    def place_chain(self, entity_id: str, t: Optional[float] = None, max_hops: int = 5) -> List[Fact]:
        """on/inside/located_in/held_by chain up to a place: tray on counter in kitchenette."""
        chain, cur = [], entity_id
        for _ in range(max_hops):
            nxt = None
            for p in LOCATION:
                f = self.current(cur, p, t)
                if f is not None and isinstance(f.obj, str):
                    nxt = f; break
            if nxt is None:
                break
            chain.append(nxt); cur = nxt.obj
        return chain

    # ---------------- spatial ----------------
    def add_place(self, id: str, label: str, polygon: List[List[float]], z_range: Optional[List[float]] = None, parent: Optional[str] = None,
                  type: str = "place", aliases: Optional[List[str]] = None, attrs: Optional[Dict[str, Any]] = None, t: float = 0.0,
                  source: str = "layout") -> Entity:
        """A region with a map-frame footprint. `source='layout'` marks authored prior knowledge, not a robot observation."""
        r = S.Region(id, [list(map(float, v)) for v in polygon], list(z_range) if z_range else None)
        e = self.add_entity(id, type, label, aliases, {**(attrs or {}), "source": source}, t)
        self.regions[id] = r
        if self.store is not None:
            self.store.set_region(self.ns, id, r, source)
        if parent and not any(f.valid_to is None and f.obj == parent for f in self.facts_of(id, include_incoming=False, predicate="part_of")):
            self.assert_fact(id, "part_of", parent, t, observer=source, source=source, confidence=1.0)
        return e

    def set_layout_pose(self, entity_id: str, position: List[float], t: float, std: float = 0.05, extent=None, orientation=None):
        """Authored (map-file) position of a fixed element; stored as a prior estimate, source='layout', n_obs=0."""
        est = S.PoseEstimate(list(map(float, position)), (np.eye(3) * std ** 2).reshape(-1).tolist(), t, t, 0, extent, orientation, 1.0, "layout", ["layout"])
        self.poses[entity_id] = est
        if self.store is not None:
            self.store.set_pose(self.ns, entity_id, est, source="layout")

    def ingest_observation(self, obs: S.ObjectObservation, transform: Optional[S.Transform] = None, entity_type: str = "object",
                           identity_threshold: float = 0.5) -> Dict[str, Any]:
        """Map-frame pose observation -> Observation record, fused pose estimate, located_in from coordinates."""
        obs.validate()
        R = S._cov3(obs.covariance, obs.position_std)
        z, R, q = S.to_map(obs.frame_id, obs.position, R, obs.orientation, transform)
        if transform is not None and transform.stamp is not None and abs(transform.stamp - obs.stamp) > 0.1:
            raise S.FrameError(f"transform stamp differs from observation stamp by {abs(transform.stamp - obs.stamp):.3f} s (> 0.1 s)")
        eid = self.canonical(obs.entity_id) if (obs.entity_id and obs.identity_confidence >= identity_threshold) else None
        if eid is None:      # identity unresolved: keep the observation as a candidate of its own, never merge silently
            eid = f"cand_{obs.robot}_{obs.track_id or uuid.uuid4().hex[:8]}"
            self.add_entity(eid, entity_type, obs.label, [], {"identity": "unresolved", "track_id": obs.track_id}, obs.stamp)
        elif eid not in self.entities:
            self.add_entity(eid, entity_type, obs.label, [], {}, obs.stamp)
        elif entity_type in self.dynamic_types and self.entities[eid].type == "object":
            self.entities[eid].type = entity_type          # perception now classifies it (e.g. person): upgrade the generic type
            if self.store is not None:
                self.store.upsert_entity(self.ns, self.entities[eid], self.entity_text(self.entities[eid]))
        prev = self.poses.get(eid)
        if prev is not None and prev.status == "layout":
            prev = None          # an authored prior is replaced by the first measurement, never averaged into it
        if prev is not None and obs.stamp < float(prev.last_seen):
            # Out of order: older than the newest observation already fused for this entity. It is kept as an
            # :Observation record (history, footprint queries at its own time) but changes neither the fused pose nor
            # any location fact: a late view must not drag the estimate or close a located_in that newer evidence holds.
            oid = f"obs_{uuid.uuid4().hex[:12]}"
            rec = {"id": oid, "entity": eid, "robot": obs.robot, "sensor": obs.sensor, "stamp": obs.stamp, "frame_id": S.MAP_FRAME,
                   "source_frame": obs.frame_id, "position": z.tolist(), "cov": R.reshape(-1).tolist(), "orientation": q, "extent": obs.extent,
                   "label": obs.label, "score": obs.score, "track_id": obs.track_id, "identity_confidence": obs.identity_confidence,
                   "evidence": list(obs.evidence), "model": obs.model, "mahalanobis2": None, "relocated": False, "held": False,
                   "moved_at": obs.stamp, "source": obs.source, "out_of_order": True}
            if self.store is not None:
                self.store.add_observation(self.ns, rec, prev, None)
            return {"entity": eid, "observation": oid, "relocated": False, "mahalanobis2": None, "located_in": None, "facts": [],
                    "held": False, "out_of_order": True, "newest_fused_stamp": float(prev.last_seen)}
        if self.is_dynamic(eid):
            est, closed, d2 = S.track(prev, z, R, obs.stamp, obs.robot, obs.extent, q, sensor=obs.sensor, window_s=self.track_window_s,
                                      min_std_m=self.min_std_m)
        else:
            est, closed, d2 = S.fuse(prev, z, R, obs.stamp, obs.robot, obs.extent, q, mode=self.fusion, min_std_m=self.min_std_m,
                                     R_ind=obs.independent_cov(), sensor=obs.sensor)
        held = S.is_held(est, obs.stamp)
        t_move = float(est.first_seen) if closed is not None else obs.stamp    # first evidence of the move (held candidate)
        if closed is not None:
            self.pose_history.setdefault(eid, []).append((t_move, closed))
        oid = f"obs_{uuid.uuid4().hex[:12]}"
        rec = {"id": oid, "entity": eid, "robot": obs.robot, "sensor": obs.sensor, "stamp": obs.stamp, "frame_id": S.MAP_FRAME,
               "source_frame": obs.frame_id, "position": z.tolist(), "cov": R.reshape(-1).tolist(), "orientation": q, "extent": obs.extent,
               "label": obs.label, "score": obs.score, "track_id": obs.track_id, "identity_confidence": obs.identity_confidence,
               "evidence": list(obs.evidence), "model": obs.model, "mahalanobis2": d2, "relocated": closed is not None,
               "held": held, "moved_at": t_move, "source": obs.source}
        was = self.poses.get(eid)
        self.poses[eid] = est
        if self.store is not None:
            self.store.add_observation(self.ns, rec, est, closed)
        out = {"entity": eid, "observation": oid, "relocated": closed is not None, "mahalanobis2": d2, "located_in": None, "facts": [],
               "held": held}
        if held:              # relocation candidate, not fused: location facts wait for confirmation
            out["pending_n"] = est.pending["n"]
            return out
        if was is not None and was.status in ("possibly_moved", "missing", "last_seen"):
            out["facts"].append(self.assert_fact(eid, "presence", "confirmed", obs.stamp, observer=obs.robot, source="perception",
                                                 confidence=obs.score, evidence=[oid] + list(obs.evidence)).id)
        reg = S.region_for(est.position, self.regions)
        out["located_in"] = reg
        if reg is not None and reg != eid:
            chain = {f.obj for f in self.place_chain(eid, obs.stamp)}
            consistent = reg in chain or any(c in self.regions and self.regions[c].contains(est.position) for c in chain)
            if closed is not None or not consistent:
                f = self.assert_fact(eid, "located_in", reg, t_move, observer=obs.robot, source="perception",
                                     confidence=float(obs.score), evidence=[oid] + list(obs.evidence),
                                     capability_context={"from_coordinates": True, "position": [round(v, 3) for v in est.position]})
                out["facts"].append(f.id)
        elif closed is not None:      # moved, and the new place is outside every known region: close the old location
            for f in self.facts_of(eid, include_incoming=False):
                if f.predicate in LOCATION and f.valid_to is None:
                    self.retract(f.id, t_move)
        elif reg is None:
            # Not a detected move, but the fused position (this observation included) now lies outside every known
            # region: a located_in that was itself DERIVED FROM COORDINATES is contradicted by the same kind of
            # evidence and is closed. Scope: only open located_in facts with capability_context.from_coordinates whose
            # region no longer contains the position; on/inside/held_by/sitting_at, layout or interaction location facts
            # and coordinate facts whose region still contains the point are untouched.
            for f in self.facts_of(eid, include_incoming=False, predicate="located_in"):
                if (f.valid_to is None and (f.capability_context or {}).get("from_coordinates") and f.valid_from <= obs.stamp
                        and f.obj in self.regions and not self.regions[f.obj].contains(est.position)):
                    self.retract(f.id, obs.stamp)
                    out.setdefault("closed_located_in", []).append(f.id)
        return out

    def ingest_view(self, view: ViewObservation, transform: Optional[S.Transform] = None, decay: float = 0.5, missing_conf: float = 0.2) -> Dict[str, List[str]]:
        """Negative evidence: estimates inside the view that were not detected (nor reported occluded) lose confidence."""
        cov = np.eye(3) * 1e-6
        cpos, _, cq = S.to_map(view.frame_id, view.camera_position, cov, view.camera_orientation, transform)
        cR = S.quat_to_R(cq)
        seen = {self.canonical(x) for x in view.seen_entity_ids}; occl = {self.canonical(x) for x in view.occluded_entity_ids}
        out = {"possibly_moved": [], "missing": [], "confirmed": []}
        stale = self.refresh_dynamic(view.stamp, observer=view.robot)
        if stale:
            out["last_seen"] = list(stale)
        for eid, est in list(self.poses.items()):
            if est.status in ("layout", "merged") or eid in occl or eid in self.regions:
                continue
            if eid in seen:
                continue
            if not S.in_view(view, cpos, cR, est.position):
                continue
            if self.is_dynamic(eid):          # people leave: never possibly_moved/missing, at most 'last_seen'
                est.misses += 1; est.confidence *= decay
                if est.misses >= 2 and est.status != "last_seen":
                    self._mark_last_seen(eid, est, view.stamp, view.robot, {"view_sensor": view.sensor, "misses": est.misses})
                    out.setdefault("last_seen", []).append(eid)
                elif self.store is not None:
                    self.store.set_pose(self.ns, eid, est)
                continue
            est.misses += 1; est.confidence *= decay
            status = "missing" if est.confidence < missing_conf else "possibly_moved"
            if status != est.status:
                est.status = status
                self.assert_fact(eid, "presence", status, view.stamp, observer=view.robot, source="perception", confidence=1.0 - est.confidence,
                                 capability_context={"view_sensor": view.sensor, "misses": est.misses})
            out[status].append(eid)
            if self.store is not None:
                self.store.set_pose(self.ns, eid, est)
        return out

    # ---------------- dynamic entities (people) ----------------
    def is_dynamic(self, eid: str) -> bool:
        e = self.entities.get(eid)
        return bool(e is not None and e.type in self.dynamic_types)

    def last_seen_age(self, eid: str, now: float) -> Optional[float]:
        """Seconds since the entity was last observed (None without a measured pose)."""
        est = self.poses.get(eid)
        if est is None or est.status in ("layout", "merged"):
            return None
        return max(0.0, float(now) - float(est.last_seen))

    def _mark_last_seen(self, eid: str, est, t: float, observer: str, ctx: Dict[str, Any]):
        est.status = "last_seen"
        self.assert_fact(eid, "presence", "last_seen", t, observer=observer, source="perception", confidence=1.0,
                         capability_context={**ctx, "last_seen": est.last_seen, "age_s": round(float(t) - float(est.last_seen), 2),
                                             "position": [round(v, 3) for v in est.position]})
        if self.store is not None:
            self.store.set_pose(self.ns, eid, est)

    def refresh_dynamic(self, now: float, observer: str = "memory") -> List[str]:
        """Dynamic entities not observed for stale_after_s become 'last_seen' (position = where last seen, with an age)."""
        out = []
        for eid, est in list(self.poses.items()):
            if (self.is_dynamic(eid) and est.status not in ("layout", "merged", "last_seen")
                    and float(now) - float(est.last_seen) > self.stale_after_s):
                self._mark_last_seen(eid, est, now, observer, {"reason": "stale", "stale_after_s": self.stale_after_s})
                out.append(eid)
        return out

    def nearest(self, position: List[float], k: int = 5, types: Optional[List[str]] = None, max_dist: Optional[float] = None) -> List[Tuple[str, float]]:
        if self.store is not None:
            return self.store.nearest(self.ns, position, k, types, max_dist)
        p = np.asarray(position, float); out = []
        for eid, est in self.poses.items():
            if est.status == "merged" or (types and self.entities.get(eid) and self.entities[eid].type not in types):
                continue
            d = float(np.linalg.norm(np.asarray(est.position) - p))
            if max_dist is None or d <= max_dist:
                out.append((eid, d))
        return sorted(out, key=lambda x: x[1])[:k]

    def entities_in(self, region_id: str) -> List[str]:
        """Entities whose current position lies in the region footprint (Neo4j: point.withinBBox prefilter + polygon test)."""
        r = self.regions[region_id]
        if self.store is not None:
            return [e for e, pos in self.store.in_bbox(self.ns, *r.bbox) if e != region_id and r.contains(pos)]
        return sorted(e for e, est in self.poses.items() if e != region_id and est.status != "merged" and r.contains(est.position))

    # ---------------- identity ----------------
    def canonical(self, eid: str, max_hops: int = 16) -> str:
        """Follow merged_into links (B merged into A -> A)."""
        seen = set()
        while eid in self.entities and self.entities[eid].attrs.get("merged_into") and eid not in seen and len(seen) < max_hops:
            seen.add(eid); eid = self.entities[eid].attrs["merged_into"]
        return eid

    def merge_entities(self, keep: str, retire: str, t: float, observer: str = "perception", confidence: float = 0.9,
                       evidence: Optional[List[str]] = None, source: Optional[str] = None) -> Dict[str, Any]:
        """Perception decided `retire` is the same physical thing as `keep`. Afterwards:
          * identity: retire same_as keep (fact + SAME_AS edge), retire.attrs.merged_into, keep gets retire's names as aliases;
            later observations / views naming `retire` are redirected to `keep`;
          * pose: retire's estimate is fused into keep's (covariance intersection, never a relocation) and retire's is
            marked 'merged' (kept for history, excluded from views, nearest and region queries, so it never goes 'missing');
          * facts: retire's open functional facts are closed; values keep lacks (e.g. a location) move to keep with
            transferred_from (through assert_fact, so the trust rule of decide_assert / may_supersede applies: a keep
            value counts as 'already there' only if it may supersede the retired fact, i.e. an untrusted keep value never
            causes a trusted retired fact to be dropped); open relational facts pointing AT retire (mug on B) are re-asserted pointing at keep.
        History is never deleted."""
        keep, retire_c = self.canonical(keep), self.canonical(retire)
        if keep not in self.entities or retire not in self.entities:
            raise KeyError(f"unknown entity {keep if keep not in self.entities else retire!r}")
        if retire_c == keep or retire == keep:
            return {"merged": False, "reason": "already the same entity", "keep": keep}
        ek, er = self.entities[keep], self.entities[retire]
        ev = list(evidence or [])
        self.add_entity(keep, ek.type, ek.label, [n for n in [er.label, *er.aliases, retire] if n != ek.label],
                        {"merged_from": sorted(set(ek.attrs.get("merged_from", [])) | {retire})})
        self.add_entity(retire, er.type, er.label, [], {"merged_into": keep, "merged_at": t})
        if not any(f.valid_to is None and f.obj == keep for f in self.facts_of(retire, include_incoming=False, predicate="same_as")):
            self.assert_fact(retire, "same_as", keep, t, observer=observer, confidence=confidence, source=source, evidence=ev)
        out = {"merged": True, "keep": keep, "retired": retire, "pose": None, "transferred": [], "repointed": [], "closed": []}
        pr, pk = self.poses.get(retire), self.poses.get(keep)
        if pr is not None and pr.status not in ("layout", "merged"):
            if pk is None or pk.status == "layout":
                new = S.PoseEstimate(list(pr.position), list(pr.cov), pr.last_seen, pr.first_seen, pr.n_obs, pr.extent, pr.orientation,
                                     pr.confidence, "confirmed", list(pr.observers), streams=pr.streams, extent_max=pr.extent_max)
                out["pose"] = "taken from retired entity"
            elif self.is_dynamic(keep):          # people: the newer sighting wins, no pooling
                a, b = (pk, pr) if pk.last_seen >= pr.last_seen else (pr, pk)
                new = dataclasses.replace(a, status="confirmed", n_obs=pk.n_obs + pr.n_obs, first_seen=min(pk.first_seen, pr.first_seen),
                                          observers=sorted(set(pk.observers) | set(pr.observers)), pending=None)
                out["pose"] = "newest sighting (dynamic)"
            else:
                new = S.merge_estimates(pk, pr, self.min_std_m)
                out["pose"] = "fused (per-sensor streams pooled)"
            self.poses[keep] = new
            if self.store is not None:
                self.store.set_pose(self.ns, keep, new)
        if pr is not None:
            pr.status = "merged"
            if self.store is not None:
                self.store.set_pose(self.ns, retire, pr, source="merged")
        group = EXCLUSIVE_GROUPS[0]
        for f in list(self.facts_of(retire, include_incoming=False)):
            if f.valid_to is not None or f.predicate == "same_as" or f.predicate not in FUNCTIONAL:
                continue
            same_group = group if f.predicate in group else {f.predicate}
            # Same trust rule as assert_fact (may_supersede): only a keep fact that is ALLOWED to supersede the retired
            # fact can make it redundant. An untrusted keep value (privileged_sim / unknown / layout ...) never causes a
            # trusted retired fact to be dropped: the retired fact is moved across through assert_fact / decide_assert,
            # keeping its own source, time and evidence, so a trusted value is never closed by a merge without transfer
            # unless keep already holds a trusted value of the same group (keep wins; both trusted).
            has = any(x.valid_to is None and x.predicate in same_group and x.scope == f.scope and x.body == f.body
                      and may_supersede(x.source, f.source)
                      for x in self.facts_of(keep, include_incoming=False))
            if not has:
                n = self.assert_fact(keep, f.predicate, f.obj, f.valid_from, observer=f.observer, confidence=f.confidence, source=f.source,
                                     scope=f.scope, body=f.body, capability_context={**f.capability_context, "transferred_from": retire},
                                     evidence=f.evidence)
                out["transferred"].append(n.id)
            if self.facts[f.id].valid_to is None:
                self.retract(f.id, t); out["closed"].append(f.id)
        for f in list(self.facts_of(retire)):
            if f.valid_to is None and f.obj == retire and f.subject != retire and f.predicate in RELATIONAL:
                n = self.assert_fact(f.subject, f.predicate, keep, t, observer=f.observer, confidence=f.confidence, source=f.source,
                                     scope=f.scope, body=f.body, capability_context={**f.capability_context, "repointed_from": retire},
                                     evidence=f.evidence + ev)
                if self.facts[f.id].valid_to is None:
                    self.retract(f.id, t)
                out["repointed"].append(n.id)
        return out

    # ---------------- text views (retrieval documents) ----------------
    def name(self, x: Any) -> str:
        if isinstance(x, str) and x in self.entities:
            return self.entities[x].label
        return str(x)

    def fact_text(self, f: Fact, fmt_t=None, with_ids: bool = False) -> str:
        fmt_t = fmt_t or (lambda t: time.strftime("%H:%M", time.localtime(t)))
        if with_ids:      # planner view: entity ids the robot can act on, in brackets
            nm = lambda x: f"{self.entities[x].label} [{x}]" if isinstance(x, str) and x in self.entities else str(x)
            when = f"from {fmt_t(f.valid_from)}" + (f" until {fmt_t(f.valid_to)}" if f.valid_to is not None else " (current)")
            who = f", observed by {f.observer}" if f.observer else ""
            body = f" [experience of {f.body}]" if f.scope == "body" else ""
            where = ""
            if f.predicate in LOCATION and f.valid_to is None and f.subject in self.poses:
                p = self.poses[f.subject]; where = f" at map ({p.position[0]:.2f}, {p.position[1]:.2f}, {p.position[2]:.2f}) m ±{p.std:.2f}"
            return f"{nm(f.subject)} {f.predicate.replace('_', ' ')} {nm(f.obj)}{where} {when}{who}{body}"
        when = f"from {fmt_t(f.valid_from)}" + (f" until {fmt_t(f.valid_to)}" if f.valid_to is not None else " (current)")
        who = f", observed by {f.observer}" if f.observer else ""
        body = f" [experience of {f.body}]" if f.scope == "body" else ""
        return f"{self.name(f.subject)} {f.predicate.replace('_', ' ')} {self.name(f.obj)} {when}{who}{body}"

    def entity_text(self, e: Entity) -> str:
        return " ".join([e.label, *e.aliases, e.type])


ViewObservation = S.ViewObservation
