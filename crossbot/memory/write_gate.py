"""Evidence-gated memory writes (paper strategy S2; Evidence-Gated Memory).

A write that would change what memory believes about the world is admitted only with enough evidence. The gate sits in
front of MemoryGraph.assert_fact (it does not change the graph's supersession rule) and decides, per candidate write:

  * non-functional predicates (events, keyframe links, notes) pass through unchanged;
  * UNTRUSTED provenance (anything outside `trusted`, e.g. 'inference' from a planner/LLM, 'user' hearsay, 'unknown')
    is never committed as a world fact; it is held as a claim (`held`) and never supersedes anything;
  * a trusted write without evidence ids (no source frame, observation or keyframe) is held as well;
  * a trusted write that AGREES with the current value is committed (an extension: freshness, also_observed_by);
  * a trusted write that CHANGES the value is committed if its confidence >= `min_confidence`; otherwise it waits as a
    pending candidate until a second trusted sighting of the same value by a different observer, or by the same observer
    at least `min_separation_s` later, arrives within `window_s`. It is then committed dated to its FIRST sighting
    (the time the change was first seen). A trusted sighting of the current value discards the candidate.

The trusted set defaults to the measured sources (perception, interaction, affordance); the same set is
`crossbot.memory.filters.MEASURED_SOURCES` on PR #61. This gate is ADMISSION control. The trust-monotone supersession
rule on the unmerged integration/memory-deploy-filter branch (graph.may_supersede) is a different mechanism (untrusted
facts are stored but cannot close trusted ones); the gate does not re-implement it. Benchmark: docs/strategies/S2.md.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .graph import FUNCTIONAL, EXCLUSIVE_GROUPS, Fact, MemoryGraph

TRUSTED_SOURCES = ("perception", "interaction", "affordance")


@dataclass
class GateDecision:
    action: str                       # committed | extended | pending | held_untrusted | held_no_evidence | discarded | passed
    fact: Optional[Fact] = None
    reason: str = ""


@dataclass
class _Candidate:
    obj: Any
    t_first: float
    sightings: List[Tuple[float, str, float, List[str]]] = field(default_factory=list)   # (t, observer, confidence, evidence)
    kw: Dict[str, Any] = field(default_factory=dict)


class EvidenceGate:
    def __init__(self, graph: MemoryGraph, trusted=TRUSTED_SOURCES, min_confidence: float = 0.6, window_s: float = 1800.0,
                 min_separation_s: float = 120.0, require_evidence: bool = True):
        self.g, self.trusted = graph, set(trusted)
        self.min_conf, self.window_s, self.min_sep, self.require_evidence = min_confidence, window_s, min_separation_s, require_evidence
        self.pending: Dict[Tuple[str, str, str, Optional[str]], _Candidate] = {}
        self.log: List[Dict[str, Any]] = []

    @staticmethod
    def _group(predicate: str) -> str:
        grp = next((g for g in EXCLUSIVE_GROUPS if predicate in g), None)
        return "|".join(sorted(grp)) if grp else predicate

    def _current(self, subject: str, predicate: str, scope: str, body: Optional[str]) -> Optional[Fact]:
        grp = next((g for g in EXCLUSIVE_GROUPS if predicate in g), {predicate})
        cur = [f for f in self.g.facts_of(subject, include_incoming=False) if f.predicate in grp and f.valid_to is None
               and f.scope == scope and f.body == body]
        return max(cur, key=lambda f: f.valid_from) if cur else None

    def _note(self, d: GateDecision, subject, predicate, obj, t, source) -> GateDecision:
        self.log.append({"t": t, "subject": subject, "predicate": predicate, "obj": obj, "source": source, "action": d.action, "reason": d.reason})
        return d

    def assert_fact(self, subject: str, predicate: str, obj: Any, t: float, observer: str = "", confidence: float = 0.8,
                    source: str = "perception", scope: str = "world", body: Optional[str] = None,
                    evidence: Optional[List[str]] = None, **kw) -> GateDecision:
        evidence = list(evidence or [])
        write = dict(observer=observer, confidence=confidence, source=source, scope=scope, body=body, evidence=evidence, **kw)
        if predicate not in FUNCTIONAL:
            return self._note(GateDecision("passed", self.g.assert_fact(subject, predicate, obj, t, **write)), subject, predicate, obj, t, source)
        if source not in self.trusted:
            return self._note(GateDecision("held_untrusted", reason=f"source {source!r} is not measured evidence"), subject, predicate, obj, t, source)
        if self.require_evidence and not evidence:
            return self._note(GateDecision("held_no_evidence", reason="no source frame / observation / keyframe id"), subject, predicate, obj, t, source)
        key = (subject, self._group(predicate), scope, body)
        cur = self._current(subject, predicate, scope, body)
        if cur is not None and cur.obj == obj and cur.predicate == predicate:
            self.pending.pop(key, None)                      # the current value re-confirmed: a pending change is discarded
            return self._note(GateDecision("extended", self.g.assert_fact(subject, predicate, obj, t, **write)), subject, predicate, obj, t, source)
        if confidence >= self.min_conf:
            self.pending.pop(key, None)
            return self._note(GateDecision("committed", self.g.assert_fact(subject, predicate, obj, t, **write)), subject, predicate, obj, t, source)
        cand = self.pending.get(key)
        if cand is not None and (cand.obj != obj or t - cand.t_first > self.window_s):
            cand = None                                      # a different value or an expired candidate: start over
        if cand is None:
            self.pending[key] = _Candidate(obj, t, [(t, observer, confidence, evidence)], dict(write, predicate=predicate))
            return self._note(GateDecision("pending", reason=f"confidence {confidence:.2f} < {self.min_conf}: needs corroboration"),
                              subject, predicate, obj, t, source)
        independent = any(o != observer or t - ts >= self.min_sep for ts, o, _, _ in cand.sightings)
        cand.sightings.append((t, observer, confidence, evidence))
        if not independent:
            return self._note(GateDecision("pending", reason="same observer too soon"), subject, predicate, obj, t, source)
        del self.pending[key]
        first = cand.kw
        ev = [e for s in cand.sightings for e in s[3]]
        f = self.g.assert_fact(subject, first["predicate"], obj, cand.t_first, observer=first["observer"],
                               confidence=max(s[2] for s in cand.sightings), source=first["source"], scope=scope, body=body,
                               evidence=list(dict.fromkeys(ev)),
                               capability_context={"corroborated_by": sorted({s[1] for s in cand.sightings}), "corroborated_at": t})
        return self._note(GateDecision("committed", f, reason=f"corroborated by {len(cand.sightings)} sightings"), subject, predicate, obj, t, source)
