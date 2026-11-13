"""Namespace-filtered search benchmark (issue #11): recall, fill rate and latency of the Neo4j retrievers when the
target namespace is only a share of the indexed label.

Runs on a DISPOSABLE Neo4j (crossbot/memory/testdb.py: CROSSBOT_NEO4J_TEST_ENV); it wipes every bench:* namespace.
Phases, so the same database state is measured with the code on PYTHONPATH before and after a change:

  build    --size S --share F : target world (seed 0, scale.yaml sizes) in bench:target + distractor namespaces
           (copies of seeds 1..5 worlds of the same size, embeddings copied) until target/total ~= F
  measure  --label before|after : n4j_dense / n4j_bm25 / n4j_hybrid / n4j_graphrag on bench:target; per query:
           gold hit@1 / recall@10, results returned (fill), dense recall@10 against an exact cosine top-10 over the
           target namespace, latency; warm-up pass excluded. Appends rows to <out>/rows.jsonl.

    PYTHONPATH=<checkout> python tools/memory/filtered_search_bench.py build --size 417 --share 0.1
    PYTHONPATH=<checkout> python tools/memory/filtered_search_bench.py measure --label before --out results/filtered
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
import numpy as np

SIZES = {417: (240, 40), 1300: (960, 80), 3859: (2880, 120)}   # facts -> (minutes, distractors) as configs/bench/scale.yaml
TARGET = "bench:target"
RETRIEVERS = ["n4j_dense", "n4j_bm25", "n4j_hybrid", "n4j_graphrag"]


def _store():
    from crossbot.memory.testdb import open_test_store
    return open_test_store()


def _world(seed, size):
    from crossbot.bench.labworld import LabWorld
    m, d = SIZES[size]
    w = LabWorld(seed=seed, minutes=m, distractors=d)
    return w, w.run()


def _bench_namespaces(s):
    return [r["ns"] for r in s.run("MATCH (n:Fact) WHERE n.ns STARTS WITH 'bench:' RETURN DISTINCT n.ns AS ns")]


def _copy_ns(s, src, dst):
    for lab in ("Entity", "Fact"):
        s.run(f"MATCH (a:{lab} {{ns:$src}}) WITH properties(a) AS p CREATE (b:{lab}) SET b = p {{.*, ns: $dst, ns_tok: null}}", src=src, dst=dst)
    s.run("MATCH (f:Fact {ns:$dst}) MATCH (e:Entity {ns:$dst, id:f.subject}) CREATE (f)-[:SUBJECT]->(e)", dst=dst)


def build(a):
    from crossbot.retrieval.retrievers import get_embedder
    s = _store(); emb = get_embedder()
    for ns in _bench_namespaces(s):
        s.wipe_namespace(ns)
    w, g = _world(0, a.size)
    s.import_graph(g, TARGET)
    for lab in ("Fact", "Entity"):
        s.ensure_embeddings(TARGET, emb, emb.model_name, lab)
    n_t = s.run("MATCH (f:Fact {ns:$ns}) RETURN count(f) AS c", ns=TARGET)[0]["c"]
    want = int(round(n_t / a.share)) - n_t
    pools, added, i = [], 0, 0
    while added < want:
        seed = 1 + i % 5
        if seed > len(pools):
            _, gp = _world(seed, a.size); ns = f"bench:pool{seed}"
            s.import_graph(gp, ns)
            for lab in ("Fact", "Entity"):
                s.ensure_embeddings(ns, emb, emb.model_name, lab)
            pools.append(ns); nsd = ns
        else:
            nsd = f"bench:d{i:03d}"; _copy_ns(s, pools[seed - 1], nsd)
        added += s.run("MATCH (f:Fact {ns:$ns}) RETURN count(f) AS c", ns=nsd)[0]["c"]; i += 1
    s.run("CALL db.awaitIndexes(600)")
    tot = s.run("MATCH (f:Fact) WHERE f.embedding IS NOT NULL RETURN count(f) AS c")[0]["c"]
    info = {"size": a.size, "share_requested": a.share, "target_facts": n_t, "total_embedded_facts": tot,
            "share_actual": n_t / tot, "distractor_namespaces": i}
    json.dump(info, open(os.path.expanduser("~/.cache/crossbot_filtered_bench_state.json"), "w"))
    print(json.dumps(info))


def measure(a):
    from crossbot.memory.graph import MemoryGraph
    from crossbot.bench.metrics import per_query
    from crossbot.retrieval import REGISTRY
    from crossbot.retrieval.retrievers import get_embedder
    st = json.load(open(os.path.expanduser("~/.cache/crossbot_filtered_bench_state.json")))
    s = _store(); emb = get_embedder()
    if a.drop_ns_indexes:
        for n in ("crossbot_fact_ns", "crossbot_entity_ns", "crossbot_obs_ns"):
            s.run(f"DROP INDEX {n} IF EXISTS")
    w, g0 = _world(0, st["size"])
    qs = w.queries(per_type=a.per_type, seed=0)
    g = MemoryGraph(s, TARGET)
    rows_t = s.run("MATCH (f:Fact {ns:$ns}) WHERE f.embedding IS NOT NULL RETURN f.id AS id, f.embedding AS v", ns=TARGET)
    ids = [r["id"] for r in rows_t]; M = np.array([r["v"] for r in rows_t], np.float32)
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    Q = emb([q.text for q in qs]); Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    exact = [[ids[j] for j in np.argsort(-(M @ qv))[:10]] for qv in Q]
    # exhaustive references for the lexical and hybrid retrievers: rank the WHOLE index, keep the namespace, top 10
    from crossbot.retrieval.neo4j_retrievers import lucene
    from neo4j_graphrag.retrievers import HybridCypherRetriever
    n_all = st["total_embedded_facts"]
    bm25_ref = [[r["id"] for r in s.run("CALL db.index.fulltext.queryNodes('crossbot_fact_text', $q, {limit: $n}) YIELD node, score "
                                        "WHERE node.ns = $ns RETURN node.id AS id ORDER BY score DESC LIMIT 10", q=lucene(q.text), n=n_all * 4, ns=TARGET)]
                for q in qs]
    hy = HybridCypherRetriever(s.driver, "crossbot_fact_vec", "crossbot_fact_text", "WITH node, score WHERE node.ns = $ns RETURN node.id AS id, score",
                               neo4j_database=s.db)
    hyb_ref = []
    for q, qv in zip(qs, Q):
        recs = hy.get_search_results(query_text=lucene(q.text), query_vector=[float(x) for x in qv], top_k=n_all, effective_search_ratio=1,
                                     query_params={"ns": TARGET}).records
        hyb_ref.append([r["id"] for r in sorted(recs, key=lambda r: -float(r["score"]))[:10]])
    refs = {"n4j_dense": exact, "n4j_bm25": bm25_ref, "n4j_hybrid": hyb_ref}
    os.makedirs(a.out, exist_ok=True)
    out = open(os.path.join(a.out, "rows.jsonl"), "a")
    for rn in a.retrievers.split(","):
        r = REGISTRY[rn](); r.index(g)
        for q in qs[:5]:
            r.search(q.text, q.t, 10)                      # warm-up, not recorded
        for qi, q in enumerate(qs):
            t0 = time.perf_counter(); hits = r.search(q.text, q.t, 10); lat = (time.perf_counter() - t0) * 1000
            ranked = [h.fact_id for h in hits]
            m = per_query(ranked, q.gold, q.versions, (1, 5, 10), q.accept)
            diag = getattr(getattr(r, "store", None), "last_search", None) if rn in ("n4j_dense", "n4j_bm25") else getattr(r, "last_hybrid", None)
            rec = {"label": a.label, "size": st["size"], "share": round(st["share_actual"], 4), "target_facts": st["target_facts"],
                   "total_facts": st["total_embedded_facts"], "retriever": rn, "qid": q.qid, "qtype": q.qtype, "latency_ms": lat,
                   "returned": len(ranked), "hit@1": m["hit@1"], "recall@10": m["recall@10"], "diag": diag,
                   "ref_size": len(refs[rn][qi]) if rn in refs else None,
                   "exhaustive_recall@10": (len(set(ranked[:10]) & set(refs[rn][qi])) / max(1, len(refs[rn][qi]))) if rn in refs else None}
            out.write(json.dumps(rec) + "\n")
        print(f"{a.label:6s} size={st['size']} share={st['share_actual']:.3f} {rn:13s} done", flush=True)
    out.close()


def crossover(a):
    """exact vs HNSW latency for a single namespace that owns the whole label, sizes up to --max facts."""
    from crossbot.retrieval.retrievers import get_embedder
    from crossbot.memory.store_neo4j import FACT_VEC
    s = _store(); emb = get_embedder()
    for ns in _bench_namespaces(s):
        s.wipe_namespace(ns)
    w, g = _world(0, 3859); s.import_graph(g, "bench:seed")
    s.ensure_embeddings("bench:seed", emb, emb.model_name, "Fact")
    qs = [q.text for q in w.queries(per_type=6, seed=0)]; Q = emb(qs)
    out = open(os.path.join(a.out, "crossover.jsonl"), "a"); os.makedirs(a.out, exist_ok=True)
    have, i = 0, 0
    for target in [int(x) for x in a.sizes.split(",")]:
        while have < target:
            s.run("MATCH (a:Fact {ns:'bench:seed'}) WITH properties(a) AS p CREATE (b:Fact) SET b = p {.*, ns: 'bench:big', ns_tok: null, id: p.id + '#' + $i}", i=str(i))
            i += 1; have = s.run("MATCH (f:Fact {ns:'bench:big'}) RETURN count(f) AS c")[0]["c"]
        s.wipe_namespace("bench:seed") if False else None
        s.run("CALL db.awaitIndexes(900)"); s.invalidate_counts()
        for mode in ("exact", "ann"):
            for qv in Q[:3]:
                s.vector_search(FACT_VEC, "Fact", "bench:big", qv, 10, mode=mode)
            lat = []
            for qv in Q:
                t0 = time.perf_counter(); s.vector_search(FACT_VEC, "Fact", "bench:big", qv, 10, mode=mode); lat.append((time.perf_counter() - t0) * 1000)
            n_ns, n_all = s.ns_counts("Fact", "bench:big")
            rec = {"n_ns": n_ns, "n_all": n_all, "mode": mode, "n_queries": len(lat), "p50_ms": float(np.median(lat)), "p95_ms": float(np.percentile(lat, 95))}
            out.write(json.dumps(rec) + "\n"); out.flush(); print(json.dumps(rec), flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--size", type=int, choices=sorted(SIZES), required=True)
    b.add_argument("--share", type=float, required=True)
    m = sub.add_parser("measure"); m.add_argument("--label", required=True); m.add_argument("--out", default="results/filtered_search")
    m.add_argument("--retrievers", default=",".join(RETRIEVERS)); m.add_argument("--per-type", type=int, default=20)
    m.add_argument("--drop-ns-indexes", action="store_true", help="measure without the single-property ns indexes (pre-change schema)")
    c = sub.add_parser("crossover"); c.add_argument("--out", default="results/filtered_search")
    c.add_argument("--sizes", default="5000,10000,20000,40000,80000")
    a = ap.parse_args()
    {"build": build, "measure": measure, "crossover": crossover}[a.cmd](a)


if __name__ == "__main__":
    main()
