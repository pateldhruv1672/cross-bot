"""Memory-retrieval benchmark runner.

    python -m crossbot.bench.run --config configs/bench/default.yaml --out results/bench
    python -m crossbot.bench.run --config configs/bench/heldout.yaml --store ~/.config/crossbot/neo4j-test.env \
        --retrievers bm25,dense,hybrid,temporal,graphrag,n4j_bm25,n4j_dense,n4j_hybrid,n4j_hybrid_rrf,n4j_temporal,n4j_graphrag

With --store, every world is imported into Neo4j (namespace bench:<world>, wiped before and after; only bench:* can be
wiped, so use the disposable test container) and the memory graph is then RE-LOADED FROM NEO4J: all retrievers, the
in-process reference ones included, run on the stored data. Gold fact ids are preserved by the import.

For every world (seed, duration, distractors) it simulates the lab, builds the memory graph, generates queries with
gold facts, indexes the graph with each retriever, and records per-query metrics and latency. Outputs per run:
config.json, env.json (git revision, package versions, host), per_query.jsonl, summary.csv, summary.md.
"""
from __future__ import annotations
import argparse, csv, json, os, platform, subprocess, sys, time
from collections import defaultdict
from importlib.metadata import version, PackageNotFoundError
import numpy as np
from .labworld import LabWorld
from .metrics import per_query, aggregate
from ..retrieval import REGISTRY


def _ver(p):
    try:
        return version(p)
    except PackageNotFoundError:
        return None


def env_info():
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(__file__)).stdout.strip()
    except Exception:
        sha = ""
    return {"git": sha, "python": sys.version.split()[0], "host": platform.node(), "machine": platform.machine(), "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "packages": {p: _ver(p) for p in ("numpy", "fastembed", "networkx", "langgraph", "neo4j", "neo4j-graphrag")}, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def run(cfg: dict, out_dir: str) -> dict:
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + cfg.get("name", "bench")
    d = os.path.join(out_dir, run_id); os.makedirs(d, exist_ok=True)
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=1)
    json.dump(env_info(), open(os.path.join(d, "env.json"), "w"), indent=1)
    ks = tuple(cfg.get("k", [1, 5, 10])); kmax = max(ks)
    para = {}
    if cfg.get("paraphrases"):
        pp = cfg["paraphrases"] if os.path.isabs(cfg["paraphrases"]) else os.path.join(cfg.get("_root", "."), cfg["paraphrases"])
        para = json.load(open(pp))["worlds"]
    rows = []
    store = None
    if cfg.get("store"):
        from ..memory.store_neo4j import Neo4jStore
        from ..memory.graph import MemoryGraph
        store = Neo4jStore.from_env(os.path.expanduser(cfg["store"])); store.ensure_schema()
        info = store.run("CALL dbms.components() YIELD name, versions, edition RETURN name, versions[0] AS v, edition")
        json.dump({**env_info(), "neo4j_server": info, "neo4j_uri": store.uri}, open(os.path.join(d, "env.json"), "w"), indent=1)
    pq = open(os.path.join(d, "per_query.jsonl"), "w")
    for w in cfg["worlds"]:
        t0 = time.time()
        world = LabWorld(seed=w["seed"], minutes=w["minutes"], distractors=w["distractors"], people=w.get("people", 8), p_obs=w.get("p_obs", 0.9))
        g = world.run(); qs = world.queries(per_type=cfg.get("queries_per_type", 20), seed=w["seed"])
        wkey = f"s{w['seed']}_m{w['minutes']}_d{w['distractors']}"
        print(f"[world {wkey}] entities={len(g.entities)} facts={len(g.facts)} queries={len(qs)} built in {time.time() - t0:.1f}s", flush=True)
        if store is not None:
            ns = f"bench:{wkey}"; store.wipe_namespace(ns)
            ti = time.time(); store.import_graph(g, ns); t_imp = time.time() - ti
            g2 = MemoryGraph(store, ns)
            if set(g2.facts) != set(g.facts) or any(g2.facts[f].valid_to != g.facts[f].valid_to for f in g.facts):
                raise RuntimeError("Neo4j round trip changed the memory graph")
            print(f"   imported into Neo4j ns={ns} in {t_imp:.1f}s; reloaded {len(g2.facts)} facts from Neo4j", flush=True)
            g = g2
        for rname in cfg["retrievers"]:
            r = REGISTRY[rname]()
            ti = time.time(); r.index(g); t_index = time.time() - ti
            variants = [("original", q, q.text) for q in qs] + [("paraphrase", q, para[wkey][q.qid]) for q in qs if q.qid in para.get(wkey, {})]
            for variant, q, text in variants:
                ts = time.perf_counter(); hits = r.search(text, q.t, kmax); lat = (time.perf_counter() - ts) * 1000
                ranked = [h.fact_id for h in hits]
                m = per_query(ranked, q.gold, q.versions, ks, q.accept)
                m["latency_ms"] = lat
                m["ctx_tokens@10"] = sum(len(g.fact_text(g.facts[f])) for f in ranked[:10]) / 4
                rec = {"world": wkey, "facts": len(g.facts), "retriever": rname, "variant": variant, "qid": q.qid, "qtype": q.qtype, "query": text,
                       "gold": q.gold, "accept": q.accept, "versions": q.versions, "top": ranked[:kmax], "index_s": t_index, **m}
                pq.write(json.dumps(rec) + "\n"); rows.append(rec)
            print(f"   {rname:20s} index {t_index:6.2f}s", flush=True)
        if store is not None:
            store.wipe_namespace(f"bench:{wkey}")
    pq.close()
    try:
        from ..retrieval.retrievers import _EMBEDDER
        if _EMBEDDER is not None:
            _EMBEDDER.save()
    except Exception:
        pass
    metrics = [f"hit@{ks[0]}", f"recall@{ks[1]}", f"recall@{ks[-1]}", "mrr", "ndcg@10", "stale_above_gold", "latency_ms", "ctx_tokens@10"]
    groups = defaultdict(list)
    for r in rows:
        v = r.get("variant", "original")
        groups[(r["retriever"], v, "ALL")].append(r); groups[(r["retriever"], v, r["qtype"])].append(r)
    summary = []
    for (rn, var, qt), rs in sorted(groups.items()):
        a = aggregate([{k: v for k, v in x.items() if isinstance(v, (int, float)) and k in metrics} for x in rs])
        lat = [x["latency_ms"] for x in rs]
        summary.append({"retriever": rn, "variant": var, "qtype": qt, "n": len(rs), **{k: round(a.get(k, float("nan")), 4) for k in metrics},
                        "latency_p95_ms": round(float(np.percentile(lat, 95)), 2)})
    with open(os.path.join(d, "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary[0])); wr.writeheader(); wr.writerows(summary)
    lines = ["| retriever | variant | qtype | n | " + " | ".join(metrics) + " | latency_p95_ms |", "|" + "---|" * (len(metrics) + 5)]
    for s in summary:
        lines.append("| " + " | ".join(str(s[c]) for c in ["retriever", "variant", "qtype", "n", *metrics, "latency_p95_ms"]) + " |")
    open(os.path.join(d, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("results:", d)
    return {"dir": d, "summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", default="results/bench")
    ap.add_argument("--store", help="Neo4j env file (disposable test container): import each world and run on the stored graph")
    ap.add_argument("--retrievers", help="comma-separated override of the config's retriever list (worlds and queries unchanged)")
    ap.add_argument("--name", help="run-name suffix")
    a = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(a.config)); cfg["_root"] = os.path.abspath(os.path.join(os.path.dirname(a.config), "..", ".."))
    if a.store:
        cfg["store"] = a.store
    if a.retrievers:
        cfg["retrievers"] = a.retrievers.split(",")
    if a.name:
        cfg["name"] = cfg.get("name", "bench") + "_" + a.name
    run(cfg, a.out)


if __name__ == "__main__":
    main()
