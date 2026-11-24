"""Routine consolidation (paper strategy S2, routine reversal; Home-routines line of work).

A routine is a learned regularity stored as the functional fact `usually_at(subject, place)` (source 'consolidation',
observer 'consolidator', evidence = the location facts it was learned from). The consolidator runs periodically over
what memory has STORED (so a rewrite-in-place memory, which keeps only the latest value, gives it less to learn from)
and counts location EPISODES: each stored location fact of the subject is one episode, re-observations of the same
episode extend a fact and do not add votes.

Policies (the S2 routine conditions):
  * 'frozen'     - learned once (first tick with >= min_episodes episodes, majority) and never revised;
  * 'cumulative' - majority over all stored episodes; reverses only when the new place outnumbers the old one;
  * 'windowed'   - evidence-gated reversal: the routine changes only when one place holds >= `reverse_votes` of the
                   last `window` episodes (a single one-off visit cannot flip it). Old routines stay in history
                   (usually_at closed with valid_to), so "where did X usually sit before" remains answerable.
"""
from __future__ import annotations
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence

from .graph import MemoryGraph

POLICIES = ("frozen", "cumulative", "windowed")


class RoutineConsolidator:
    def __init__(self, graph: MemoryGraph, subjects: Dict[str, Sequence[str]], policy: str = "windowed", min_episodes: int = 3,
                 window: int = 5, reverse_votes: int = 3, trusted: Optional[Iterable[str]] = ("perception", "interaction")):
        if policy not in POLICIES:
            raise ValueError(f"routine policy must be one of {POLICIES}")
        self.g, self.subjects, self.policy = graph, dict(subjects), policy
        self.min_episodes, self.window, self.reverse_votes = min_episodes, window, reverse_votes
        self.trusted = set(trusted) if trusted is not None else None
        self.frozen: Dict[str, str] = {}
        self.changes: List[Dict] = []

    def episodes(self, subject: str, predicates: Sequence[str], t: float) -> List:
        fs = [f for f in self.g.facts_of(subject, include_incoming=False) if f.predicate in predicates and f.valid_from <= t
              and f.scope == "world" and (self.trusted is None or f.source in self.trusted)]
        return sorted(fs, key=lambda f: f.valid_from)

    def propose(self, subject: str, predicates: Sequence[str], t: float, current: Optional[str]) -> Optional[str]:
        eps = self.episodes(subject, predicates, t)
        if len(eps) < self.min_episodes:
            return None
        if self.policy == "frozen":
            if subject not in self.frozen:
                self.frozen[subject] = Counter(f.obj for f in eps).most_common(1)[0][0]
            return self.frozen[subject]
        if self.policy == "cumulative":
            c = Counter(f.obj for f in eps)
            best, n = c.most_common(1)[0]
            return current if current is not None and c[current] >= n else best
        last = [f.obj for f in eps[-self.window:]]
        best, n = Counter(last).most_common(1)[0]
        if current is None:
            return best
        return best if best != current and n >= self.reverse_votes else current

    def tick(self, t: float) -> int:
        n = 0
        for s, preds in self.subjects.items():
            cur = self.g.current(s, "usually_at")
            val = self.propose(s, preds, t, cur.obj if cur else None)
            if val is None or (cur is not None and cur.obj == val):
                continue
            eps = self.episodes(s, preds, t)
            self.g.assert_fact(s, "usually_at", val, t, observer="consolidator", confidence=0.7, source="consolidation",
                               evidence=[f.id for f in eps if f.obj == val][-self.window:],
                               capability_context={"policy": self.policy, "episodes": len(eps)})
            self.changes.append({"t": t, "subject": s, "from": cur.obj if cur else None, "to": val})
            n += 1
        return n
