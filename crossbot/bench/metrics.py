from __future__ import annotations
import math
from typing import Dict, List


def per_query(ranked: List[str], gold: List[str], versions: List[str], ks=(1, 5, 10), accept: List[str] = ()) -> Dict[str, float]:
    gs = set(gold); ok = gs | set(accept)
    out = {}
    for k in ks:
        top = ranked[:k]
        out[f"hit@{k}"] = float(any(x in ok for x in top))
        out[f"recall@{k}"] = len(gs & set(top)) / len(gs)
    first = next((i for i, x in enumerate(ranked) if x in ok), None)
    out["mrr"] = 0.0 if first is None else 1.0 / (first + 1)
    dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(ranked[:10]) if x in gs)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gs), 10)))
    out["ndcg@10"] = dcg / idcg if idcg else 0.0
    if versions:
        vs = set(versions)
        first_v = next((i for i, x in enumerate(ranked[:10]) if x in vs), None)
        # temporal error: a wrong version of the same fact outranks the right one (or the right one is missing)
        out["stale_above_gold"] = float(first_v is not None and (first is None or first_v < first))
    return out


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, float]:
    keys = sorted({k for r in rows for k in r})
    return {k: sum(r[k] for r in rows if k in r) / max(1, sum(1 for r in rows if k in r)) for k in keys}
