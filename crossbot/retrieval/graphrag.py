"""GraphRAG over the temporal memory graph.

1. Entity linking: rank entities by hybrid search (BM25 + dense, RRF) over their names, aliases and types.
2. Graph expansion from the seed entities, time-aware: their facts (outgoing and incoming), the containment chain up to
   a place (cup -> tray -> counter -> kitchenette; person -> seat -> room), and 1-hop relational neighbours. Events
   linked by 'next' are followed one step so 'what happened after X' reaches the next event.
3. Ranking: seed score x hop decay x (0.5 + semantic similarity of fact text to the query) x temporal factor.
Unlike document GraphRAG (community summaries), robot memory is already a graph, so retrieval walks it directly.

This class runs the walk on the in-process mirror (reference implementation). crossbot/retrieval/neo4j_retrievers.py
runs the same walk with seeds from Neo4j hybrid (vector + full-text) search and facts fetched by Cypher; the two share
`search` through the hooks `_prepare` (load the facts of the entities about to be expanded), `_chain_prepare` and
`_fact_sims`.
"""
from __future__ import annotations
import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import numpy as np
from .base import Retriever, Hit, tokens, parse_time, temporal_factor, temporal_scores
from .retrievers import get_embedder, rrf
from ..memory.graph import PREDICATE_DESCRIPTIONS
import re
_AFTER = re.compile(r"\b(after|next|then|afterwards|following)\b", re.I)


class GraphRAGRetriever(Retriever):
    name = "graphrag"

    def __init__(self, seeds: int = 4, hops: int = 2, hop_decay: float = 0.6, temporal: bool = True, embedder=None, **_):
        self.n_seeds, self.hops, self.decay, self.temporal = seeds, hops, hop_decay, temporal
        self.emb = embedder
        if not temporal:
            self.name = "graphrag_notemporal"

    def index(self, graph):
        super().index(graph)
        self.emb = self.emb or get_embedder()
        self.eids = [e for e, ent in graph.entities.items() if ent.type not in ("keyframe",)]
        texts = [graph.entity_text(graph.entities[e]) for e in self.eids]
        self.E = self.emb(texts)
        self.etok = [set(tokens(t)) for t in texts]
        from collections import Counter
        dfc = Counter(w for t in self.etok for w in t); n = len(self.etok)
        self.idf = {w: math.log(1 + n / c) for w, c in dfc.items()}
        self.names = [[s.lower() for s in [graph.entities[e].label, *graph.entities[e].aliases] if len(s) > 2] for e in self.eids]
        self.fids = list(graph.facts)
        self.fpos = {f: i for i, f in enumerate(self.fids)}
        self.F = self.emb([graph.fact_text(graph.facts[f]) for f in self.fids])
        self._index_predicates()

    def _index_predicates(self):
        self.preds = list(PREDICATE_DESCRIPTIONS)
        self.P = self.emb([PREDICATE_DESCRIPTIONS[p] for p in self.preds])

    def link(self, query: str, qv: np.ndarray) -> List[Tuple[str, float]]:
        """Entity linking: IDF-weighted token overlap + exact name/alias mention bonus, fused with dense similarity."""
        qt = set(tokens(query)); ql = " " + " ".join(re.findall(r"[a-z0-9']+", query.lower())) + " "
        dense = self.E @ qv
        scores = {}
        for i, t in enumerate(self.etok):
            inter = qt & t
            lex = (sum(self.idf[w] for w in inter) / (sum(self.idf[w] for w in t) or 1.0)) if inter else 0.0
            mention = max((len(nm) for nm in self.names[i] if " " + nm + " " in ql), default=0)
            s = 0.55 * lex + 0.30 * float(dense[i]) + (0.5 + 0.01 * mention if mention else 0.0)
            if inter or mention or dense[i] > 0.6:
                scores[self.eids[i]] = s
        top = sorted(scores.items(), key=lambda x: -x[1])[: self.n_seeds]
        mx = top[0][1] if top else 1.0
        return [(e, max(0.0, s / mx) ** 2) for e, s in top]

    # ---- hooks (identity for the in-process graph) ----
    def _walk_graph(self):
        return self.graph

    def _prepare(self, entity_ids: List[str], qv: np.ndarray):
        pass

    def _chain_prepare(self, entity_ids: List[str], qv: np.ndarray):
        pass

    def _fact_sims(self, ids: List[str], qv: np.ndarray) -> np.ndarray:
        return self.F[[self.fpos[f] for f in ids]] @ qv

    def search(self, query, t_now, k=10):
        as_of, past = parse_time(query, t_now) if self.temporal else (None, False)
        t_walk = as_of if as_of is not None else (None if past else t_now)
        qv = self.emb([query])[0]
        psim = dict(zip(self.preds, (self.P @ qv).tolist()))
        pmax = max(psim.values()) if psim else 1.0
        after = bool(_AFTER.search(query))
        cand: Dict[str, float] = defaultdict(float)
        frontier = self.link(query, qv)
        g = self._walk_graph()
        self._chain_prepare([e for e, _ in frontier], qv)
        seen = set()
        for hop in range(self.hops + 1):
            nxt = []
            self._prepare([e for e, _ in frontier if (e, hop) not in seen], qv)
            for e, w in frontier:
                if (e, hop) in seen:
                    continue
                seen.add((e, hop))
                facts = g.facts_of(e)                                     # all versions; temporal factor ranks them
                if hop == 0:
                    for cf in g.place_chain(e, t=t_walk):                # containment chain to a place
                        cand[cf.id] = max(cand[cf.id], w * 0.9)
                for f in facts:
                    wt = w * (self.decay ** hop)
                    if after and hop == 0 and g.entities[e].type == "event":
                        wt *= 0.5
                    cand[f.id] = max(cand[f.id], wt)
                    if f.predicate in ("next",) and isinstance(f.obj, str) and f.subject == e:
                        # sequence intent: the following event becomes as relevant as the seed
                        nxt.append((f.obj, w if after else w * self.decay))
                for nb, f in g.neighbors(e, t=t_walk if t_walk is not None else None):
                    nxt.append((nb, w * self.decay))
            frontier = nxt
        if not cand:
            return []
        ids = list(cand)
        sims = self._fact_sims(ids, qv)
        base = {}
        for f, s in zip(ids, sims):
            rel = 0.5 + 0.5 * math.exp(4.0 * (psim.get(g.facts[f].predicate, pmax - 0.1) - pmax))   # relation awareness
            base[f] = cand[f] * (0.5 + float(s)) * rel
        scored = temporal_scores(g, base, as_of, past, t_now) if self.temporal else base
        return [Hit(f, v) for f, v in sorted(scored.items(), key=lambda x: -x[1])[:k]]
