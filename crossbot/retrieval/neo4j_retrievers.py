"""Retrievers that run inside Neo4j on the stored memory (same data the agents read).

  n4j_bm25            Lucene BM25 over :Fact(text)          (full-text index crossbot_fact_text)
  n4j_dense           HNSW cosine over :Fact(embedding)      (vector index crossbot_fact_vec, BAAI/bge-small-en-v1.5)
  n4j_hybrid          neo4j-graphrag HybridCypherRetriever (vector + full-text, max-normalised, 'naive' ranker)
  n4j_hybrid_rrf      reciprocal-rank fusion of n4j_bm25 and n4j_dense (same fusion as the in-process 'hybrid')
  n4j_temporal        n4j_hybrid_rrf candidates re-ranked by the query's time intent
  n4j_graphrag        seeds from neo4j-graphrag HybridCypherRetriever over :Entity indexes, then Cypher expansion
                      (facts of seeds and relational neighbours, quantified-path containment chain), fact similarity
                      computed in Neo4j (vector.similarity.cosine), relation-aware + temporal re-ranking in Python.
Query text for the full-text index is tokenised with the same stop-word list as the in-process BM25 and escaped for
Lucene. Neo4j's cosine scores are (1 + cos) / 2; they are converted back to cos where they are fused with cosines.
Every query is restricted to the graph's namespace BEFORE ranking (#11): vector candidates come from
Neo4jStore.vector_search (in-index SEARCH ... WHERE n.ns on Neo4j >= 2026.01 when the vector index declares `ns`
filterable, else an exact scan of the namespace through the ns index), full-text candidates from
Neo4jStore.fulltext_search (namespace token inside the Lucene query). GraphRAG seeds use both (no neo4j-graphrag
retriever). The one exception is the official-library baseline n4j_hybrid: its full-text leg is pre-filtered, its
vector leg (db.index.vector.queryNodes) cannot be on 5.26, so its top_k is still widened for the namespace.

Filters (crossbot.memory.filters.MemoryFilter): every retriever takes `filters=` at construction and per search
(`search(query, t_now, k, filters=...)`); robot, entity type, region, time window and provenance. The default filter
excludes source 'privileged_sim'. Dense / BM25 / hybrid apply the whole filter to the candidates inside Neo4j (the same
widening loops guarantee k results when k exist); GraphRAG never loads facts outside the evidence scope (robots, time,
sources) and applies the result scope (entity types, regions) to what it returns.
"""
from __future__ import annotations
import math, re
from collections import defaultdict
from typing import Dict, List, Tuple
import numpy as np
from .base import Retriever, Hit, tokens, parse_time, temporal_scores
from .retrievers import get_embedder, rrf
from .graphrag import GraphRAGRetriever
from ..memory.graph import MemoryGraph
from ..memory.store_neo4j import FACT_VEC, ENTITY_VEC, FACT_FT, ENTITY_FT, Neo4jStore, ns_token
from ..memory.filters import MemoryFilter

_LUCENE = re.compile(r'([+\-!(){}\[\]^"~*?:\\/]|&&|\|\|)')


def lucene(query: str) -> str:
    toks = tokens(query) or re.findall(r"[a-z0-9]+", query.lower())
    return " ".join(_LUCENE.sub(r"\\\1", t) for t in toks) or "*:*"


def lucene_ns(query: str, ns: str) -> str:
    """lucene(query) restricted to one namespace inside Lucene (see Neo4jStore.fulltext_search)."""
    q = lucene(query)
    return f"+ns_tok:{ns_token(ns)}^0" + ("" if q == "*:*" else f" +text:({q})")


class _Neo4jMixin:
    oversample = 4

    def _bind(self, graph):
        if getattr(graph, "store", None) is None:
            raise ValueError(f"{self.name} needs a store-backed MemoryGraph (MemoryGraph(Neo4jStore, namespace))")
        self.store: Neo4jStore = graph.store; self.ns = graph.ns
        self.emb = getattr(self, "emb", None) or get_embedder()
        m = self.emb.model_name
        self.n_embedded = self.store.ensure_embeddings(self.ns, self.emb, m, "Fact") + self.store.ensure_embeddings(self.ns, self.emb, m, "Entity")

    def _qv(self, query: str) -> List[float]:
        return [float(x) for x in self.emb([query])[0]]

    def _flt(self, filters) -> MemoryFilter:
        f = filters if filters is not None else getattr(self, "filters", None)
        return f if f is not None else MemoryFilter()

    def _members(self, flt: MemoryFilter, t_now):
        if flt.regions is None:
            return None
        return self.store.region_members(self.ns, flt.regions, flt.reference_time(t_now), flt)

    def _where(self, filters, t_now, v: str = "n"):
        """(Cypher predicate on fact variable v, params, resolved filter) for the whole filter."""
        flt = self._flt(filters)
        w, p = flt.fact_cypher(v, self._members(flt, t_now))
        self.last_filter = {"filter": flt.key(), "where": w}
        return w, p, flt

    def _hybrid(self, retriever, label: str, k: int, **kw):
        """neo4j-graphrag HybridCypherRetriever restricted to this namespace. Its query cuts to top_k BEFORE the
        retrieval_query runs, so the namespace filter there sees only the global top_k (a larger effective_search_ratio
        does not help). Ask for top_k sized by the namespace's share of the label, keep the namespace's rows, and double
        top_k until k survive or the whole label was ranked. Returns at most k records, best first."""
        # The vector and the full-text index can hold different node sets (text is written at import, embeddings only
        # for namespaces a retriever has bound), so the union can rank up to n_all_vec + n_all_text nodes: widen to that
        # bound, not to the vector index size (a clean 2026.10 DB exposed the old bound: 1 of 10 results came back).
        n_ns, n_all = self.store.ns_counts(label, self.ns)
        n_ns_t, n_all_t = self.store.ns_counts(label, self.ns, "text")
        cap = max(k, n_all + n_all_t)
        share = max(n_all / max(n_ns, 1), n_all_t / max(n_ns_t, 1))
        top, rounds = min(cap, max(k, math.ceil(k * share))), 0
        while True:
            rounds += 1
            recs = list(retriever.get_search_results(top_k=top, effective_search_ratio=self.oversample, **kw).records)
            if len(recs) >= k or top >= cap:
                break
            top = min(cap, top * 2)
        recs.sort(key=lambda r: -float(r["score"]))
        self.last_hybrid = {"top_k": top, "rounds": rounds, "n_ns": n_ns, "n_all": n_all, "n_all_text": n_all_t}
        return recs[:k]


class N4jBM25(_Neo4jMixin, Retriever):
    name = "n4j_bm25"

    def __init__(self, embedder=None, filters=None, **_):
        self.emb, self.filters = embedder, filters

    def index(self, graph):
        super().index(graph); self._bind(graph)

    def search(self, query, t_now, k=10, filters=None):
        w, p, _ = self._where(filters, t_now)
        rows = self.store.fulltext_search(FACT_FT, "Fact", self.ns, lucene(query), k, oversample=self.oversample, where=w, params=p)
        return [Hit(r["id"], r["score"]) for r in rows]


class N4jDense(_Neo4jMixin, Retriever):
    name = "n4j_dense"

    def __init__(self, embedder=None, filters=None, mode=None, **_):
        self.emb, self.filters, self.mode = embedder, filters, mode      # mode: None (auto) | exact | ann | search

    def index(self, graph):
        super().index(graph); self._bind(graph)

    def search(self, query, t_now, k=10, filters=None):
        w, p, _ = self._where(filters, t_now)
        rows = self.store.vector_search(FACT_VEC, "Fact", self.ns, self._qv(query), k, oversample=self.oversample, where=w, params=p, mode=self.mode)
        return [Hit(r["id"], r["cos"]) for r in rows]


class N4jHybrid(_Neo4jMixin, Retriever):
    """Official neo4j-graphrag HybridCypherRetriever over the fact indexes."""
    name = "n4j_hybrid"

    def __init__(self, embedder=None, pool: int = 100, filters=None, **_):
        self.emb, self.pool, self.filters = embedder, pool, filters

    def index(self, graph):
        super().index(graph); self._bind(graph)
        self._rs: Dict[str, object] = {}

    def _retriever(self, where: str):
        """One HybridCypherRetriever per filter predicate (its retrieval_query is fixed at construction)."""
        if where not in self._rs:
            from neo4j_graphrag.retrievers import HybridCypherRetriever
            cond = "node.ns = $ns" + (f" AND ({where})" if where else "")
            self._rs[where] = HybridCypherRetriever(self.store.driver, FACT_VEC, FACT_FT, f"WITH node, score WHERE {cond} RETURN node.id AS id, score",
                                                    neo4j_database=self.store.db)
        return self._rs[where]

    def ranked(self, query, k, t_now=None, filters=None):
        """Official library retriever. Its full-text leg is namespace-pre-filtered in Lucene (lucene_ns); its vector leg
        (db.index.vector.queryNodes) cannot be filtered on Neo4j 5.26, so this baseline still widens top_k for the
        namespace. Agents do not use it (they use n4j_hybrid_rrf / n4j_temporal / n4j_graphrag)."""
        w, p, _ = self._where(filters, t_now, v="node")
        self.store.ensure_ns_tokens("Fact", self.ns)
        recs = self._hybrid(self._retriever(w), "Fact", k, query_text=lucene_ns(query, self.ns), query_vector=self._qv(query), query_params={"ns": self.ns, **p})
        return [(rec["id"], rec["score"]) for rec in recs]

    def search(self, query, t_now, k=10, filters=None):
        return [Hit(i, s) for i, s in self.ranked(query, k, t_now, filters)]


class N4jHybridRRF(Retriever):
    name = "n4j_hybrid_rrf"

    def __init__(self, embedder=None, pool: int = 100, filters=None, **_):
        self.pool, self.filters = pool, filters
        self.bm25, self.dense = N4jBM25(embedder, filters), N4jDense(embedder, filters)

    def index(self, graph):
        super().index(graph); self.bm25.index(graph); self.dense.emb = self.bm25.emb; self.dense.index(graph)

    def ranked(self, query, t_now, n, filters=None):
        f = filters if filters is not None else self.filters
        return rrf([[h.fact_id for h in self.bm25.search(query, t_now, n, f)], [h.fact_id for h in self.dense.search(query, t_now, n, f)]])

    def search(self, query, t_now, k=10, filters=None):
        s = self.ranked(query, t_now, self.pool, filters)
        return [Hit(f, v) for f, v in sorted(s.items(), key=lambda x: -x[1])[:k]]


class N4jTemporal(N4jHybridRRF):
    name = "n4j_temporal"

    def search(self, query, t_now, k=10, filters=None):
        as_of, past = parse_time(query, t_now)
        s = self.ranked(query, t_now, self.pool, filters)
        sc = temporal_scores(self.graph, s, as_of, past, t_now)
        return [Hit(f, v) for f, v in sorted(sc.items(), key=lambda x: -x[1])[:k]]


_LOC = ["inside", "on", "held_by", "sitting_at", "located_in"]
_FACT_ROW = "x{.*, embedding: null} AS x, EXISTS { (x)-[:OBJECT]->() } AS oe, 2 * vector.similarity.cosine(x.embedding, $qv) - 1 AS sim"


class N4jGraphRAG(_Neo4jMixin, GraphRAGRetriever):
    name = "n4j_graphrag"

    def __init__(self, seeds: int = 4, hops: int = 2, hop_decay: float = 0.6, temporal: bool = True, embedder=None, candidates: int = 20, **kw):
        super().__init__(seeds=seeds, hops=hops, hop_decay=hop_decay, temporal=temporal, embedder=embedder)
        self.n_cand, self.filters = candidates, kw.get("filters")
        self._ev, self._evf, self._evp = "", "", {}
        if not temporal:
            self.name = "n4j_graphrag_notemporal"

    SEED_WHERE = "NOT coalesce(n.implicit, false) AND n.type <> 'keyframe'"

    def index(self, graph):
        Retriever.index(self, graph); self._bind(graph); self._index_predicates()

    def seed_candidates(self, query: str, q: List[float]) -> List[Dict]:
        """Hybrid entity candidates, PRE-FILTERED to this namespace in both legs (#11): Neo4jStore.vector_search
        (in-index SEARCH on Neo4j >= 2026.01, else an exact scan of the namespace) and Neo4jStore.fulltext_search (namespace
        token inside Lucene). Fusion is neo4j-graphrag's 'naive' hybrid ranker (HybridCypherRetriever): each leg's
        scores divided by that leg's maximum, union with the maximum per node, top n_cand; the vector leg's score is the
        index score (1 + cos) / 2. Unlike the library query, the maxima and the cut are over this namespace's eligible
        entities only. Rows: id, label, aliases, score (fused), dense (cosine)."""
        k, ret = self.n_cand, "n.id AS id, n.label AS label, n.aliases AS aliases"
        vrows = self.store.vector_search(ENTITY_VEC, "Entity", self.ns, q, k, where=self.SEED_WHERE, returns=ret)
        # record the vector leg's search diagnostics BEFORE the full-text leg overwrites store.last_search
        self.last_seed = {"vector": dict(getattr(self.store, "last_search", {}) or {})}
        frows = self.store.fulltext_search(ENTITY_FT, "Entity", self.ns, lucene(query), k, where=self.SEED_WHERE, returns=ret)
        info, fused, dense = {}, {}, {}
        vmax = max(((1 + r["cos"]) / 2 for r in vrows), default=0.0)
        for r in vrows:
            info[r["id"]] = r; dense[r["id"]] = float(r["cos"])
            fused[r["id"]] = ((1 + r["cos"]) / 2) / vmax if vmax > 0 else 0.0
        fmax = max((float(r["score"]) for r in frows), default=0.0)
        for r in frows:
            info.setdefault(r["id"], r)
            fused[r["id"]] = max(fused.get(r["id"], 0.0), float(r["score"]) / fmax if fmax > 0 else 0.0)
        missing = [i for i in fused if i not in dense]
        if missing:
            for r in self.store.run("MATCH (n:Entity {ns:$ns}) WHERE n.id IN $ids RETURN n.id AS id, "
                                    "CASE WHEN n.embedding IS NULL THEN null ELSE 2 * vector.similarity.cosine(n.embedding, $qv) - 1 END AS dense",
                                    ns=self.ns, ids=missing, qv=q):
                dense[r["id"]] = float(r["dense"]) if r["dense"] is not None else 0.0
        top = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]
        self.last_seed["fulltext"] = dict(getattr(self.store, "last_search", {}) or {})
        return [{"id": i, "label": info[i]["label"], "aliases": info[i]["aliases"], "score": s, "dense": dense.get(i, 0.0)} for i, s in top]

    def link(self, query: str, qv: np.ndarray) -> List[Tuple[str, float]]:
        """Seeds: pre-filtered hybrid (vector + full-text) entity search in Neo4j (seed_candidates), then the same fusion
        as the reference linker: 0.55 x hybrid score + 0.30 x dense cosine + exact name/alias mention bonus."""
        q = [float(x) for x in qv]
        recs = self.seed_candidates(query, q)
        ql = " " + " ".join(re.findall(r"[a-z0-9']+", query.lower())) + " "
        scores = {}
        for r in recs:
            names = [s.lower() for s in [r["label"], *(r["aliases"] or [])] if s and len(s) > 2]
            mention = max((len(nm) for nm in names if " " + nm + " " in ql), default=0)
            scores[r["id"]] = 0.55 * float(r["score"]) + 0.30 * float(r["dense"]) + (0.5 + 0.01 * mention if mention else 0.0)
        top = sorted(scores.items(), key=lambda x: -x[1])[: self.n_seeds]
        mx = top[0][1] if top else 1.0
        return [(e, max(0.0, s / mx) ** 2) for e, s in top]

    # ---- the walk runs on a subgraph fetched from Neo4j by Cypher ----
    def search(self, query, t_now, k=10, filters=None):
        flt = self._flt(filters)
        ev, self._evp = flt.evidence_cypher("x")
        evf, _ = flt.evidence_cypher("f")                  # same predicate on the path variable of the containment chain
        self._ev, self._evf = (f" AND ({ev})" if ev else ""), (f" AND ({evf})" if evf else "")
        self.sub = MemoryGraph(); self.sub.entities = self.graph.entities; self.sims: Dict[str, float] = {}; self.loaded = set()
        if flt.entity_types is None and flt.regions is None:
            self.last_filter = {"filter": flt.key(), "where": ev}
            return super().search(query, t_now, k)
        members = set(self._members(flt, t_now) or []) if flt.regions is not None else None
        etype = lambda e: self.sub.entities[e].type if e in self.sub.entities else None
        hits = super().search(query, t_now, 10 ** 9)
        out = [h for h in hits if flt.accepts(self.sub.facts[h.fact_id], etype, members)]
        self.last_filter = {"filter": flt.key(), "where": ev, "result_candidates": len(hits), "result_kept": len(out)}
        return out[:k]

    def _walk_graph(self):
        return self.sub

    def _add(self, rows):
        for r in rows:
            f = self.store.to_fact(r["x"])
            if f.id not in self.sub.facts:
                self.sub._index(f, bool(r["oe"]))
            self.sims[f.id] = r["sim"] if r["sim"] is not None else 0.0

    def _prepare(self, entity_ids, qv):
        new = [e for e in set(entity_ids) if e not in self.loaded]
        if not new:
            return
        self.loaded.update(new)
        self._add(self.store.run("MATCH (e:Entity {ns:$ns}) WHERE e.id IN $ids MATCH (e)<-[:SUBJECT|OBJECT]-(x:Fact) WHERE true" + self._ev + " "
                                 f"WITH DISTINCT x RETURN {_FACT_ROW}", ns=self.ns, ids=new, qv=[float(v) for v in qv], **self._evp))

    def _chain_prepare(self, entity_ids, qv):
        """Every location fact (any version) on containment paths from the seeds, via a quantified path pattern."""
        if not entity_ids:
            return
        self._add(self.store.run(
            "MATCH (s:Entity {ns:$ns}) WHERE s.id IN $ids "
            "MATCH (s) ((a:Entity)<-[:SUBJECT]-(f:Fact)-[:OBJECT]->(b:Entity) WHERE f.predicate IN $loc" + self._evf + "){1,5} (z) "
            f"UNWIND f AS x WITH DISTINCT x RETURN {_FACT_ROW}",
            ns=self.ns, ids=list(entity_ids), loc=_LOC, qv=[float(v) for v in qv], **self._evp))
        # place_chain() reads every location fact (incl. literal-valued ones) whose SUBJECT is a chain node
        nodes = set(entity_ids) | {f.obj for f in self.sub.facts.values() if f.predicate in _LOC and isinstance(f.obj, str)}
        self._add(self.store.run("MATCH (e:Entity {ns:$ns}) WHERE e.id IN $ids MATCH (e)<-[:SUBJECT]-(x:Fact) WHERE x.predicate IN $loc" + self._ev + " "
                                 f"WITH DISTINCT x RETURN {_FACT_ROW}", ns=self.ns, ids=sorted(nodes), loc=_LOC, qv=[float(v) for v in qv], **self._evp))

    def _fact_sims(self, ids, qv):
        missing = [f for f in ids if f not in self.sims]
        if missing:
            for r in self.store.run("MATCH (x:Fact {ns:$ns}) WHERE x.id IN $ids RETURN x.id AS id, 2 * vector.similarity.cosine(x.embedding, $qv) - 1 AS sim",
                                    ns=self.ns, ids=missing, qv=[float(v) for v in qv]):
                self.sims[r["id"]] = r["sim"]
        return np.array([self.sims[f] for f in ids], float)


REGISTRY_N4J = {"n4j_bm25": N4jBM25, "n4j_dense": N4jDense, "n4j_hybrid": N4jHybrid, "n4j_hybrid_rrf": N4jHybridRRF,
                "n4j_temporal": N4jTemporal, "n4j_graphrag": N4jGraphRAG,
                "n4j_graphrag_notemporal": lambda **kw: N4jGraphRAG(temporal=False, **kw)}
