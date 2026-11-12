from __future__ import annotations
import hashlib, math, os
from collections import Counter, defaultdict
from typing import Dict, List, Optional
import numpy as np
from .base import Retriever, Hit, tokens, parse_time, temporal_factor, temporal_scores


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75, **_):
        self.k1, self.b = k1, b

    def index(self, graph):
        super().index(graph)
        self.ids = list(graph.facts)
        self.docs = [tokens(graph.fact_text(graph.facts[i])) for i in self.ids]
        self.df = Counter(w for d in self.docs for w in set(d))
        self.N = len(self.docs); self.avgdl = sum(map(len, self.docs)) / max(self.N, 1)
        self.post: Dict[str, List[int]] = defaultdict(list)
        self.tf = []
        for j, d in enumerate(self.docs):
            c = Counter(d); self.tf.append(c)
            for w in c:
                self.post[w].append(j)

    def scores(self, query: str) -> Dict[int, float]:
        s: Dict[int, float] = defaultdict(float)
        for w in set(tokens(query)):
            if w not in self.df:
                continue
            idf = math.log(1 + (self.N - self.df[w] + 0.5) / (self.df[w] + 0.5))
            for j in self.post[w]:
                tf = self.tf[j][w]; dl = len(self.docs[j])
                s[j] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def search(self, query, t_now, k=10):
        s = self.scores(query)
        top = sorted(s.items(), key=lambda x: -x[1])[:k]
        return [Hit(self.ids[j], v) for j, v in top]


class Embedder:
    """fastembed (ONNX, no torch) with an on-disk cache keyed by model + text hash."""
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", cache_dir: Optional[str] = None):
        from fastembed import TextEmbedding
        self.model_name = model
        self.cache_dir = cache_dir or os.environ.get("CROSSBOT_EMBED_CACHE", "/tmp/crossbot_embed_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.m = TextEmbedding(model, cache_dir=os.path.join(self.cache_dir, "models"))
        self.mem: Dict[str, np.ndarray] = {}
        self._path = os.path.join(self.cache_dir, model.replace("/", "_") + ".npz")
        if os.path.exists(self._path):
            z = np.load(self._path)
            self.mem = {k: z[k] for k in z.files}

    def __call__(self, texts: List[str]) -> np.ndarray:
        keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
        miss = [(k, t) for k, t in zip(keys, texts) if k not in self.mem]
        if miss:
            uniq = dict(miss)
            vecs = list(self.m.embed(list(uniq.values()), batch_size=256))
            for k, v in zip(uniq.keys(), vecs):
                v = np.asarray(v, np.float32); self.mem[k] = v / (np.linalg.norm(v) + 1e-9)
        return np.stack([self.mem[k] for k in keys]) if keys else np.zeros((0, 384), np.float32)

    def save(self):
        np.savez(self._path, **self.mem)


_EMBEDDER: Optional[Embedder] = None


def get_embedder() -> Embedder:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = Embedder()
    return _EMBEDDER


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, embedder: Optional[Embedder] = None, **_):
        self.emb = embedder

    def index(self, graph):
        super().index(graph)
        self.emb = self.emb or get_embedder()
        self.ids = list(graph.facts)
        self.M = self.emb([graph.fact_text(graph.facts[i]) for i in self.ids])

    def scores(self, query: str) -> np.ndarray:
        return self.M @ self.emb([query])[0]

    def search(self, query, t_now, k=10):
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return [Hit(self.ids[j], float(s[j])) for j in top]


def rrf(rankings: List[List[str]], k: int = 60) -> Dict[str, float]:
    out: Dict[str, float] = defaultdict(float)
    for r in rankings:
        for rank, fid in enumerate(r):
            out[fid] += 1.0 / (k + rank + 1)
    return out


class HybridRetriever(Retriever):
    """Reciprocal-rank fusion of BM25 and dense (standard hybrid search)."""
    name = "hybrid"

    def __init__(self, pool: int = 100, embedder=None, **_):
        self.pool = pool
        self.bm25, self.dense = BM25Retriever(), DenseRetriever(embedder)

    def index(self, graph):
        super().index(graph); self.bm25.index(graph); self.dense.index(graph)

    def ranked(self, query, t_now, n):
        return rrf([[h.fact_id for h in self.bm25.search(query, t_now, n)], [h.fact_id for h in self.dense.search(query, t_now, n)]])

    def search(self, query, t_now, k=10):
        s = self.ranked(query, t_now, self.pool)
        return [Hit(f, v) for f, v in sorted(s.items(), key=lambda x: -x[1])[:k]]


class TemporalRetriever(HybridRetriever):
    """Hybrid candidates re-ranked by the query's time intent (current / as-of / previous version)."""
    name = "temporal"

    def search(self, query, t_now, k=10):
        as_of, past = parse_time(query, t_now)
        s = self.ranked(query, t_now, self.pool)
        sc = temporal_scores(self.graph, s, as_of, past, t_now)
        return [Hit(f, v) for f, v in sorted(sc.items(), key=lambda x: -x[1])[:k]]


class RecencyRetriever(Retriever):
    """Sanity baseline: the k most recently started facts, query ignored."""
    name = "recency"

    def search(self, query, t_now, k=10):
        fs = sorted(self.graph.facts.values(), key=lambda f: -f.valid_from)[:k]
        return [Hit(f.id, f.valid_from) for f in fs]


REGISTRY = {"bm25": BM25Retriever, "dense": DenseRetriever, "hybrid": HybridRetriever, "temporal": TemporalRetriever, "recency": RecencyRetriever}
