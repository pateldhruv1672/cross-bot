from __future__ import annotations
import math, re, time
from dataclasses import dataclass
from typing import List, Optional, Tuple
from ..memory.graph import MemoryGraph

TOKEN = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "is", "are", "was", "were", "to", "of", "and", "in", "on", "at", "for", "it", "its", "what", "where", "which",
        "who", "did", "does", "do", "has", "have", "right", "now", "currently", "please", "me", "tell", "that", "this", "with", "by", "from"}


def tokens(s: str) -> List[str]:
    return [w for w in TOKEN.findall(s.lower()) if w not in STOP]


@dataclass
class Hit:
    fact_id: str
    score: float


class Retriever:
    name = "base"

    def index(self, graph: MemoryGraph) -> None:
        self.graph = graph

    def search(self, query: str, t_now: float, k: int = 10) -> List[Hit]:
        raise NotImplementedError


# ---------------- time expressions ----------------
_HHMM = re.compile(r"\b(?:at|around|by)\s+(\d{1,2}):(\d{2})\s*(am|pm)?", re.I)
_AGO = re.compile(r"\b(\d+)\s*(minute|min|hour|hr)s?\s+ago", re.I)
_PAST = re.compile(r"\b(before|previously|originally|earlier|used to|was it|did it used|first)\b", re.I)


def parse_time(query: str, t_now: float) -> Tuple[Optional[float], bool]:
    """Returns (as_of timestamp or None, wants_past_version)."""
    m = _HHMM.search(query)
    if m:
        h, mi, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or "").lower()
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        lt = time.localtime(t_now)
        as_of = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, h, mi, 0, 0, 0, lt.tm_isdst))
        return as_of, False
    m = _AGO.search(query)
    if m:
        n = int(m.group(1)) * (60 if m.group(2).lower().startswith("m") else 3600)
        return t_now - n, False
    return None, bool(_PAST.search(query))


EVENT_PREDICATES = {"did", "target", "outcome", "next"}


def temporal_factor(f, as_of: Optional[float], wants_past: bool, t_now: float) -> float:
    """Multiplicative score for a fact given the query's time intent. Events are instants: a time in the query
    identifies the event (proximity), it is not a validity interval."""
    if f.predicate in EVENT_PREDICATES:
        return math.exp(-abs(f.valid_from - as_of) / 300.0) * 0.9 + 0.1 if as_of is not None else 1.0
    if as_of is not None:
        return 1.0 if f.current_at(as_of) else 0.15
    if wants_past:     # the most recently superseded version first
        return 0.3 + 0.7 * math.exp(-max(0.0, t_now - f.valid_to) / 3600.0) if f.valid_to is not None else 0.3
    if f.valid_to is None:
        return 1.0
    age_h = max(0.0, (t_now - f.valid_to) / 3600)
    return 0.25 * math.exp(-age_h)          # superseded facts fall away; recent ones stay visible


LOC_GROUP = {"located_in", "on", "inside", "held_by", "sitting_at"}


def version_key(f):
    return (f.subject, "loc" if f.predicate in LOC_GROUP else f.predicate, f.scope, f.body)


def temporal_scores(graph, cand: dict, as_of, wants_past: bool, t_now: float) -> dict:
    """Apply temporal_factor, but judge 'the previous version' per subject+predicate group (not lab-wide):
    for wants_past, the most recently superseded version of each subject gets the full factor."""
    if not wants_past or as_of is not None:
        return {f: v * temporal_factor(graph.facts[f], as_of, wants_past, t_now) for f, v in cand.items()}
    latest_end = {}
    for f in cand:
        F = graph.facts[f]
        if F.valid_to is not None and F.predicate not in EVENT_PREDICATES:
            k = version_key(F); latest_end[k] = max(latest_end.get(k, 0), F.valid_to)
    out = {}
    for f, v in cand.items():
        F = graph.facts[f]
        if F.predicate in EVENT_PREDICATES:
            out[f] = v
        elif F.valid_to is None:
            out[f] = v * 0.3
        else:
            out[f] = v * (1.0 if F.valid_to >= latest_end.get(version_key(F), 0) else 0.4)
    return out
