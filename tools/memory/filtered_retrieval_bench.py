"""Filtered retrieval benchmark (issue #11): vector vs hybrid vs graph (GraphRAG) vs temporal retrieval on a seeded
Neo4j memory canvas, with robot / entity-type / region / time-window / provenance filters.

DISPOSABLE Neo4j only (crossbot/memory/testdb.py, CROSSBOT_NEO4J_TEST_ENV); `build` wipes every bench:* namespace.

  build    --size S --share F
           bench:canvas = LabWorld seed 0 (configs/bench/scale.yaml sizes: go2 / g1 / xarm7_bimanual observers,
           perception / interaction / promotion sources, places, fixtures, doors, people, events over hours), plus a
           privileged_sim twin of EVERY fact (same subject, predicate, text, validity and embedding; observer 'isaac'),
           as a simulator-evaluation canvas holds both; plus distractor namespaces (other seeds, same size) until the
           canvas is ~F of the embedded facts of the label (all namespaces share one index).
  measure  --out DIR
           For every LabWorld query and each filter kind
             none      MemoryFilter.including_privileged()          (no filter at all)
             default   MemoryFilter()                               (privileged_sim excluded)
             asof      MemoryFilter(as_of=t_ref): t_ref = time in the query text, else query time for present-tense
                       queries (none for 'before it was moved' queries)
             robot     observer of the first gold fact
             type      entity type of the first gold fact's subject
             region    the place the gold subject is in at query time (location-fact chain)
             window    [gold.valid_from, gold.valid_to or t_query]
             combo     robot + type + window
           the gold set is the gold facts that pass the filter (queries with none left are skipped). Retrievers:
             vector (n4j_dense, auto exact/ANN), vector_exact, vector_ann, hybrid (neo4j-graphrag HybridCypherRetriever),
             graph (n4j_graphrag), temporal (n4j_temporal)
           each run filtered in Neo4j and as the naive baseline 'post': the unfiltered retriever's top 10, filtered in Python.
           Per query: latency, hit@1, recall@10 (crossbot.bench.metrics.per_query), fill (returned / min(10, eligible)),
           violations (returned facts the filter rejects), privileged leaks, vector exact-recall@10 vs a numpy top-10 over
           the eligible facts, temporal consistency = share of the returned facts valid at t_ref (compare none / default
           against asof; for robot/type/region/window/combo it is reported but the filter, not t_ref, defines intent).
           Rows -> DIR/rows.jsonl; warm-up passes not recorded.
  report   --out DIR : aggregate table (Markdown) -> DIR/summary.md
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

SIZES = {417: (240, 40), 1300: (960, 80), 3859: (2880, 120), 20355: (16000, 120)}
CANVAS = "bench:canvas"
STATE = os.path.expanduser(os.environ.get("CROSSBOT_BENCH_STATE", "~/.cache/crossbot_filtered_retrieval_state.json"))
CODE = os.environ.get("CROSSBOT_BENCH_CODE", "")          # label of the library code under test (before / after)
KINDS = ["none", "default", "asof", "robot", "type", "region", "window", "combo"]
RETRIEVERS = ["vector", "vector_exact", "vector_ann", "bm25", "hybrid", "graph", "temporal"]


def _store():
    from crossbot.memory.testdb import open_test_store
    return open_test_store()


def _world(seed, size):
    from crossbot.bench.labworld import LabWorld
    m, d = SIZES[size]
    w = LabWorld(seed=seed, minutes=m, distractors=d)
    return w, w.run()


def _bench_namespaces(s):
    return [r["ns"] for r in s.run("MATCH (n:Entity) WHERE n.ns STARTS WITH 'bench:' RETURN DISTINCT n.ns AS ns")] + \
           [r["ns"] for r in s.run("MATCH (n:Fact) WHERE n.ns STARTS WITH 'bench:' RETURN DISTINCT n.ns AS ns")]


def _auto(s, cypher, **p):
    """implicit (auto-commit) transaction: needed for CALL {...} IN TRANSACTIONS"""
    with s.driver.session(database=s.db) as ss:
        ss.run(cypher, **p).consume()


def _copy_ns(s, src, dst):
    for lab in ("Entity", "Fact"):
        _auto(s, f"MATCH (a:{lab} {{ns:$src}}) WITH properties(a) AS p CALL (p) {{ CREATE (b:{lab}) SET b = p {{.*, ns: $dst, ns_tok: null}} }} IN TRANSACTIONS OF 5000 ROWS",
              src=src, dst=dst)
    s.run("MATCH (f:Fact {ns:$dst}) MATCH (e:Entity {ns:$dst, id:f.subject}) CREATE (f)-[:SUBJECT]->(e)", dst=dst)
    s.run("MATCH (f:Fact {ns:$dst}) WHERE f.obj_id IS NOT NULL MATCH (e:Entity {ns:$dst, id:f.obj_id}) CREATE (f)-[:OBJECT]->(e)", dst=dst)


def _privileged_twins(s, ns):
    """privileged_sim twin of every perceived fact: what a privileged simulator backend writes for the same state."""
    _auto(s, "MATCH (f:Fact {ns:$ns}) WHERE f.source <> 'privileged_sim' WITH f, properties(f) AS p "
          "CALL (f, p) { MATCH (f)-[:SUBJECT]->(e) OPTIONAL MATCH (f)-[:OBJECT]->(o) "
          "CREATE (x:Fact) SET x = p {.*, id: p.id + '~priv', source: 'privileged_sim', observer: 'isaac', confidence: 1.0} "
          "CREATE (x)-[:SUBJECT]->(e) FOREACH (_ IN CASE WHEN o IS NULL THEN [] ELSE [1] END | CREATE (x)-[:OBJECT]->(o)) } "
          "IN TRANSACTIONS OF 2000 ROWS", ns=ns)


def build(a):
    from crossbot.retrieval.retrievers import get_embedder
    s = _store(); emb = get_embedder()
    for ns in sorted(set(_bench_namespaces(s))):
        s.wipe_namespace(ns)
    w, g = _world(0, a.size)
    s.import_graph(g, CANVAS)
    for lab in ("Fact", "Entity"):
        s.ensure_embeddings(CANVAS, emb, emb.model_name, lab)
    _privileged_twins(s, CANVAS)
    n_t = s.run("MATCH (f:Fact {ns:$ns}) WHERE f.embedding IS NOT NULL RETURN count(f) AS c", ns=CANVAS)[0]["c"]
    want = int(round(n_t / a.share)) - n_t
    pools, added, i = [], 0, 0
    while added < want:
        seed = 1 + i % 5
        if seed > len(pools):
            _, gp = _world(seed, a.size); nsd = f"bench:pool{seed}"
            s.import_graph(gp, nsd)
            for lab in ("Fact", "Entity"):
                s.ensure_embeddings(nsd, emb, emb.model_name, lab)
            _privileged_twins(s, nsd); pools.append(nsd)
        else:
            nsd = f"bench:d{i:03d}"; _copy_ns(s, pools[seed - 1], nsd)
        added += s.run("MATCH (f:Fact {ns:$ns}) WHERE f.embedding IS NOT NULL RETURN count(f) AS c", ns=nsd)[0]["c"]; i += 1
    s.run("CALL db.awaitIndexes(900)"); s.invalidate_counts()
    tot = s.run("MATCH (f:Fact) WHERE f.embedding IS NOT NULL RETURN count(f) AS c")[0]["c"]
    info = {"size": a.size, "share_requested": a.share, "canvas_facts": n_t, "canvas_perceived_facts": len(g.facts),
            "total_embedded_facts": tot, "share_actual": n_t / tot, "distractor_namespaces": i, "server": ".".join(map(str, s.server_version())),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    json.dump(info, open(STATE, "w")); print(json.dumps(info))


def _filters(q, g, kind):
    """(MemoryFilter, region members or None) for query q, derived from its first gold fact; None if not applicable."""
    from crossbot.memory.filters import MemoryFilter, region_members_py
    g0 = g.facts[q.gold[0]]
    if kind == "none":
        return MemoryFilter.including_privileged(), None
    if kind == "default":
        return MemoryFilter(), None
    if kind == "asof":
        t = _ref_time(q, MemoryFilter())
        return (MemoryFilter(as_of=t), None) if t is not None else None
    if kind == "robot":
        return MemoryFilter(robots=[g0.observer]), None
    if kind == "type":
        return MemoryFilter(entity_types=[g.entities[g0.subject].type if g0.subject in g.entities else "unknown"]), None
    if kind == "region":
        chain = g.place_chain(g0.subject, q.t)
        places = [c.obj for c in chain if isinstance(c.obj, str) and c.obj in g.entities and g.entities[c.obj].type == "place"]
        if not places:
            return None
        f = MemoryFilter(regions=[places[-1]])
        return f, region_members_py(g, f, q.t)
    t1 = g0.valid_to if g0.valid_to is not None else q.t
    if kind == "window":
        return MemoryFilter(t_from=g0.valid_from, t_to=t1), None
    if kind == "combo":
        return MemoryFilter(robots=[g0.observer], entity_types=[g.entities[g0.subject].type if g0.subject in g.entities else "unknown"],
                            t_from=g0.valid_from, t_to=t1), None
    raise KeyError(kind)


def _ref_time(q, flt):
    """time the answer must be valid at: as_of in the query text, else the filter window end, else query time."""
    from crossbot.retrieval.base import parse_time
    as_of, past = parse_time(q.text, q.t)
    if as_of is not None:
        return as_of
    return None if past or q.qtype == "previous_location" else q.t


def measure(a):
    from crossbot.memory.graph import MemoryGraph
    from crossbot.bench.metrics import per_query
    from crossbot.retrieval.neo4j_retrievers import N4jDense, N4jHybrid, N4jGraphRAG, N4jTemporal, N4jBM25
    from crossbot.retrieval.retrievers import get_embedder
    st = json.load(open(STATE))
    s = _store(); emb = get_embedder()
    w, _ = _world(0, st["size"])
    qs = w.queries(per_type=a.per_type, seed=0)
    g = MemoryGraph(s, CANVAS)                                  # store mirror: perceived facts AND privileged twins
    etype = lambda e: g.entities[e].type if e in g.entities else None
    rows_t = s.run("MATCH (f:Fact {ns:$ns}) WHERE f.embedding IS NOT NULL RETURN f.id AS id, f.embedding AS v", ns=CANVAS)
    ids = [r["id"] for r in rows_t]; M = np.array([r["v"] for r in rows_t], np.float32); M /= np.linalg.norm(M, axis=1, keepdims=True)
    Q = emb([q.text for q in qs]); Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    make = {"vector": lambda: N4jDense(emb), "vector_exact": lambda: N4jDense(emb, mode="exact"), "vector_ann": lambda: N4jDense(emb, mode="ann"),
            "bm25": lambda: N4jBM25(emb), "hybrid": lambda: N4jHybrid(emb), "graph": lambda: N4jGraphRAG(embedder=emb), "temporal": lambda: N4jTemporal(emb)}
    os.makedirs(a.out, exist_ok=True)
    out = open(os.path.join(a.out, "rows.jsonl"), "a")
    plan = [(qi, q, kind, *fm) for qi, q in enumerate(qs) for kind in a.kinds.split(",") for fm in [_filters(q, g, kind)] if fm is not None]
    print(f"{len(qs)} queries, {len(plan)} (query, filter) pairs", flush=True)
    for rn in a.retrievers.split(","):
        r = make[rn](); r.index(g)
        for q in qs[:5]:
            r.search(q.text, q.t, 10)                           # warm-up, not recorded
        for qi, q, kind, flt, members in plan:
            if flt.regions is not None and members is None:
                continue
            ok = lambda fid: fid in g.facts and flt.accepts(g.facts[fid], etype, members)
            gold = [x for x in q.gold if ok(x)]
            if not gold:
                continue
            versions = [x for x in q.versions if ok(x)]
            accept = [x for x in (q.accept or []) if ok(x)]
            eligible = sum(1 for x in ids if ok(x))
            t_ref = _ref_time(q, flt)
            for how in ("filtered", "post"):
                if how == "post" and (kind == "none" or rn in ("vector_exact", "vector_ann")):
                    continue
                st_ = getattr(r, "store", None) or r.dense.store
                if a.cold_counts:
                    st_.invalidate_counts()
                t0 = time.perf_counter()
                if how == "filtered":
                    hits = r.search(q.text, q.t, 10, filters=flt)
                else:
                    from crossbot.memory.filters import MemoryFilter
                    hits = [h for h in r.search(q.text, q.t, 10, filters=MemoryFilter.including_privileged()) if ok(h.fact_id)]
                lat = (time.perf_counter() - t0) * 1000
                ranked = [h.fact_id for h in hits]
                m = per_query(ranked, gold, versions, (1, 5, 10), accept)
                rec = {"size": st["size"], "share": round(st["share_actual"], 4), "server": st.get("server"), "retriever": rn, "how": how,
                       "kind": kind, "qid": q.qid, "qtype": q.qtype, "latency_ms": lat, "returned": len(ranked), "eligible": eligible,
                       "fill": len(ranked) / max(1, min(10, eligible)), "hit@1": m["hit@1"], "recall@10": m["recall@10"],
                       "violations": sum(1 for x in ranked if not ok(x)),
                       "privileged": sum(1 for x in ranked if x in g.facts and g.facts[x].source == "privileged_sim"),
                       "temporal_consistency": (float(np.mean([g.facts[x].current_at(t_ref) for x in ranked])) if ranked and t_ref is not None else None),
                       "diag": getattr(r, "last_hybrid", None) if rn == "hybrid" else (getattr(st_, "last_search", None) if (rn.startswith("vector") or rn == "bm25") else None),
                       "code": CODE}
                if rn.startswith("vector") and how == "filtered":
                    sel = np.array([ok(x) for x in ids])
                    sc = M[sel] @ Q[qi]; eid = [x for x, b in zip(ids, sel) if b]
                    ref = [eid[j] for j in np.argsort(-sc)[:10]]
                    rec["exact_recall@10"] = len(set(ranked) & set(ref)) / max(1, len(ref))
                out.write(json.dumps(rec) + "\n")
        out.flush()
        print(f"{rn:13s} done {time.strftime('%T')}", flush=True)
    out.close()


def report(a):
    import collections
    rows = [json.loads(l) for l in open(os.path.join(a.out, "rows.jsonl"))]
    agg = collections.defaultdict(list)
    for r in rows:
        agg[(r["size"], r["retriever"] + ("@" + r["code"] if r.get("code") else ""), r["kind"], r["how"])].append(r)
    mean = lambda v, k: (float(np.mean([x[k] for x in v if x.get(k) is not None])) if any(x.get(k) is not None for x in v) else None)
    fmt = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"
    L = ["| size | retriever | filter | how | n | p50 ms | p95 ms | recall@10 | hit@1 | fill | violations/q | privileged/q | temporal consist. | exact-recall@10 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = {k: i for i, k in enumerate(RETRIEVERS)}; ko = {k: i for i, k in enumerate(KINDS)}
    order.update({f"{k}@{c}": i + (0.5 if c == "after" else 0) for i, k in enumerate(RETRIEVERS) for c in ("before", "after")})
    for key in sorted(agg, key=lambda k: (k[0], order.get(k[1], 99), ko.get(k[2], 99), k[3])):
        v = agg[key]; lat = [x["latency_ms"] for x in v]
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {len(v)} | {np.median(lat):.1f} | {np.percentile(lat, 95):.1f} | "
                 f"{fmt(mean(v, 'recall@10'))} | {fmt(mean(v, 'hit@1'))} | {fmt(mean(v, 'fill'))} | {fmt(mean(v, 'violations'), 2)} | "
                 f"{fmt(mean(v, 'privileged'), 2)} | {fmt(mean(v, 'temporal_consistency'))} | {fmt(mean(v, 'exact_recall@10'))} |")
    pool = collections.defaultdict(list)
    for r in rows:
        pool[(r["size"], r.get("code", ""), r["retriever"], r["how"])].append(r)
    L += ["", "Pooled over filter kinds (non-'none' kinds only):", "",
          "| size | code | retriever | how | n | p50 ms | p95 ms | recall@10 | hit@1 | fill | violations | privileged (non-none) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(pool, key=lambda k: (k[0], k[1], order.get(k[2], 99), k[3])):
        v = [x for x in pool[key] if x["kind"] != "none"]
        if not v:
            continue
        lat = [x["latency_ms"] for x in v]
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {len(v)} | {np.median(lat):.1f} | {np.percentile(lat, 95):.1f} | "
                 f"{fmt(mean(v, 'recall@10'))} | {fmt(mean(v, 'hit@1'))} | {fmt(mean(v, 'fill'))} | {sum(x['violations'] for x in v)} | "
                 f"{sum(x['privileged'] for x in v)} |")
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--size", type=int, choices=sorted(SIZES), required=True); b.add_argument("--share", type=float, default=0.1)
    m = sub.add_parser("measure"); m.add_argument("--out", required=True); m.add_argument("--retrievers", default=",".join(RETRIEVERS))
    m.add_argument("--kinds", default=",".join(KINDS)); m.add_argument("--per-type", type=int, default=20)
    m.add_argument("--cold-counts", action="store_true", help="drop the cached namespace counts before every search")
    r = sub.add_parser("report"); r.add_argument("--out", required=True)
    a = ap.parse_args()
    {"build": build, "measure": measure, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
