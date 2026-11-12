"""Temporal memory graph: the canonical store for Cross-Bot memory (local per robot and the shared canvas).

Entities: object, fixture, door, person, place, robot, keyframe, event, task, step.
Facts: (subject, predicate, object-or-value) with valid_from / valid_to, observer robot, confidence, source,
scope (world | body) and capability context. Functional predicates (one current value per subject, e.g. located_in,
on, inside, sitting_at, door_state, locked) close the previous fact when a new value arrives, so history is kept
(MessyMem overwrites stale values; we need history for temporal queries and the temporal-consistency benchmark).
Events: robot interactions (action, target, outcome, failure reason) linked to keyframes and to the next event.
Persistence: append-only SQLite log of operations; the in-memory graph is rebuilt from it (source of truth = log).
"""
from __future__ import annotations
import itertools, json, os, sqlite3, time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

FUNCTIONAL = {"near", "located_in", "on", "inside", "at_position", "sitting_at", "door_state", "locked", "state", "fullness",
              "held_by", "contents", "status", "is_opened", "occupied_by"}
# Location predicates are mutually exclusive: asserting any closes the current fact of the others for that subject.
EXCLUSIVE_GROUPS = [{"located_in", "on", "inside", "held_by", "sitting_at"}]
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
}
RELATIONAL = {"located_in", "on", "inside", "sitting_at", "held_by", "connects", "part_of", "depicts", "next", "target",
              "by", "about_step", "near", "occupied_by"}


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
    source: str = "perception"    # perception | interaction | affordance | promotion | user
    scope: str = "world"          # world | body
    body: Optional[str] = None    # robot id when scope == body
    capability_context: Dict[str, Any] = field(default_factory=dict)
    evidence: List[str] = field(default_factory=list)
    superseded_by: Optional[str] = None

    def current_at(self, t: float) -> bool:
        return self.valid_from <= t and (self.valid_to is None or t < self.valid_to)


class MemoryGraph:
    def __init__(self, path: Optional[str] = None):
        self.entities: Dict[str, Entity] = {}
        self.facts: Dict[str, Fact] = {}
        self.by_subject: Dict[str, List[str]] = {}
        self.by_object: Dict[str, List[str]] = {}
        self._ids = itertools.count(1)
        self.path = path
        self._con = None
        if path:
            new = not os.path.exists(path)
            self._con = sqlite3.connect(path)
            self._con.execute("create table if not exists ops(seq integer primary key autoincrement, op text, data text)")
            if not new:
                self._replay()

    # ---------------- persistence ----------------
    def _log(self, op: str, data: Dict[str, Any]):
        if self._con is not None and not getattr(self, "_replaying", False):
            self._con.execute("insert into ops(op, data) values(?,?)", (op, json.dumps(data, default=str)))
            self._con.commit()

    def _replay(self):
        self._replaying = True
        for op, data in self._con.execute("select op, data from ops order by seq"):
            d = json.loads(data)
            if op == "entity":
                self.add_entity(**d)
            elif op == "assert":
                self.assert_fact(**d)
            elif op == "retract":
                self.retract(**d)
        self._replaying = False

    # ---------------- writes ----------------
    def add_entity(self, id: str, type: str, label: str, aliases: Optional[List[str]] = None, attrs: Optional[Dict[str, Any]] = None, created_t: float = 0.0) -> Entity:
        if id in self.entities:
            e = self.entities[id]
            for a in aliases or []:
                if a not in e.aliases:
                    e.aliases.append(a)
            e.attrs.update(attrs or {})
            return e
        e = Entity(id, type, label, list(aliases or []), dict(attrs or {}), created_t)
        self.entities[id] = e
        self._log("entity", asdict(e))
        return e

    def assert_fact(self, subject: str, predicate: str, obj: Any, t: Optional[float] = None, observer: str = "", confidence: float = 0.8,
                    source: str = "perception", scope: str = "world", body: Optional[str] = None,
                    capability_context: Optional[Dict[str, Any]] = None, evidence: Optional[List[str]] = None, id: Optional[str] = None,
                    valid_from: Optional[float] = None, **_ignored) -> Fact:
        t = valid_from if valid_from is not None else (time.time() if t is None else t)
        fid = id or f"f{next(self._ids)}"
        if id:   # keep the counter ahead of replayed ids
            try:
                n = int(id[1:]); self._ids = itertools.count(max(n + 1, next(self._ids)))
            except ValueError:
                pass
        f = Fact(fid, subject, predicate, obj, t, None, observer, confidence, source, scope, body, dict(capability_context or {}), list(evidence or []))
        group = next((grp for grp in EXCLUSIVE_GROUPS if predicate in grp), {predicate})
        if predicate in FUNCTIONAL:
            for old_id in self.by_subject.get(subject, []):
                old = self.facts[old_id]
                if old.predicate in group and old.valid_to is None and old.scope == scope and old.body == body and old.valid_from <= t:
                    if old.obj == obj and old.predicate == predicate:          # same value re-observed: extend, add evidence, keep the original start
                        old.confidence = max(old.confidence, confidence)
                        old.evidence += [e for e in f.evidence if e not in old.evidence]
                        if observer and observer != old.observer:
                            old.capability_context.setdefault("also_observed_by", []).append(observer)
                        self._log("assert", {**asdict(f), "t": t})
                        return old
                    old.valid_to = t; old.superseded_by = fid
        self.facts[fid] = f
        self.by_subject.setdefault(subject, []).append(fid)
        if isinstance(obj, str) and obj in self.entities:
            self.by_object.setdefault(obj, []).append(fid)
        self._log("assert", {**asdict(f), "t": t})
        return f

    def retract(self, fact_id: str, t: float):
        f = self.facts.get(fact_id)
        if f and f.valid_to is None:
            f.valid_to = t
        self._log("retract", {"fact_id": fact_id, "t": t})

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
            for p in ("inside", "on", "held_by", "sitting_at", "located_in"):
                f = self.current(cur, p, t)
                if f is not None and isinstance(f.obj, str):
                    nxt = f; break
            if nxt is None:
                break
            chain.append(nxt); cur = nxt.obj
        return chain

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
            return f"{nm(f.subject)} {f.predicate.replace('_', ' ')} {nm(f.obj)} {when}{who}{body}"
        when = f"from {fmt_t(f.valid_from)}" + (f" until {fmt_t(f.valid_to)}" if f.valid_to is not None else " (current)")
        who = f", observed by {f.observer}" if f.observer else ""
        body = f" [experience of {f.body}]" if f.scope == "body" else ""
        return f"{self.name(f.subject)} {f.predicate.replace('_', ' ')} {self.name(f.obj)} {when}{who}{body}"

    def entity_text(self, e: Entity) -> str:
        return " ".join([e.label, *e.aliases, e.type])
