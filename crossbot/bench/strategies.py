"""Runner for the memory paper-strategy benchmarks S1 and S2 (docs/strategies/S1.md, S2.md).

    python -m crossbot.bench.strategies --config configs/bench/strategies/s1_heldout.yaml --out results/strategies
    python -m crossbot.bench.strategies --config configs/bench/strategies/s2_heldout.yaml --store ~/.config/crossbot/neo4j-test.env

For every world (crossbot.bench.memworld.MemLabWorld) the SAME sensor/body log is replayed into one memory per condition
(crossbot.bench.memworld.CONDITIONS); every retriever indexes each memory and answers the same questions, generated from the
true world and judged by content. With --store each condition's memory is imported into Neo4j (namespace bench:*, wiped
before and after, disposable container only), RE-LOADED from Neo4j, checked for a lossless round trip and benchmarked on
the reloaded graph (Neo4j retrievers such as n4j_graphrag then also run). crossbot/bench/run.py (S0) is unchanged.

Outputs: config.json, env.json, per_query.jsonl, memory.json (memory-level metrics), summary.csv, summary.md,
results.json (machine-readable aggregates + paired contrasts with bootstrap CIs).
"""
from __future__ import annotations
import argparse, csv, json, os, random, time
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

from .memworld import (MemLabWorld, WorldParams, CONDITIONS, MemoryConfig, correct, wrong_version, read, LOC, select_visual, visual_read,
                       frame_hit, answer)
from .run import env_info
from ..retrieval import REGISTRY

METRICS = ["hit@1", "hit@5", "hit@10", "mrr", "stale_above_gold", "answer", "answered", "frame_hit", "latency_ms"]


def score_query(top_facts, g, q, ks=(1, 5, 10), visual=None, vlm_error: float = 0.0) -> Dict[str, float]:
    """visual = (bank, frame_content) when the keyframe component is on."""
    ok = [correct(f, g, q) for f in top_facts]
    first = next((i for i, x in enumerate(ok) if x), None)
    m = {f"hit@{k}": float(any(ok[:k])) for k in ks}
    m["mrr"] = 0.0 if first is None else 1.0 / (first + 1)
    if q.gold["kind"] in ("loc", "room", "door", "contents", "outcome", "routine"):
        fv = next((i for i, f in enumerate(top_facts[:10]) if wrong_version(f, g, q)), None)
        m["stale_above_gold"] = float(fv is not None and (first is None or fv < first))
    fact_ans = read(top_facts[:10], g, q)
    vis_ans = None
    if visual is not None:
        bank, content = visual
        frames = select_visual(g, bank, q, [f.id for f in top_facts[:10]])
        vis_ans = visual_read(frames, content, q, vlm_error)
        if q.gold["kind"] in ("outcome", "detail", "contents"):
            m["frame_hit"] = frame_hit(frames, content, q)
    ans = answer(fact_ans, vis_ans, q.gold["kind"])
    m["answer"] = float(ans is True)
    m["answered"] = float(ans is not None)
    return m


def memory_metrics(world: MemLabWorld, g, info: Dict[str, Any]) -> Dict[str, Any]:
    """What the memory itself believes at the end (independent of retrieval)."""
    T = world.t_end
    subj = world.objects + world.people_ids
    right = wrong = unknown = 0
    for s in subj:
        cur = [f for f in g.facts_of(s, include_incoming=False) if f.predicate in LOC and f.valid_to is None]
        if not cur:
            unknown += 1
        elif max(cur, key=lambda f: f.valid_from).obj == world.where(s, T):
            right += 1
        else:
            wrong += 1
    out = {"facts": info["facts"], "entities": info["entities"], "stats": info["stats"], "keyframes": len(info["bank"].frames) if info.get("bank") else 0,
           "current_location_accuracy": right / len(subj), "current_location_wrong": wrong / len(subj), "current_location_unknown": unknown / len(subj),
           "history_facts": sum(1 for f in g.facts.values() if f.valid_to is not None)}
    if world.routine:
        trace = defaultdict(list)
        for t, s, v in info["routine_trace"]:
            trace[s].append((t, v))
        lat, never, false_flips, final_ok, learned = [], 0, 0, 0, 0
        for s, regimes in world.routine.items():
            tr = trace.get(s, [])
            vals = [v for _, v in tr]
            if tr and tr[-1][1] == world.routine_at(s, T):
                final_ok += 1
            if any(v is not None for v in vals):
                learned += 1
            for (t1, v1), (t2, v2) in zip([(None, None)] + tr[:-1], tr):
                if v2 is not None and v2 != v1 and v2 != world.routine_at(s, t2):
                    false_flips += 1
            if len(regimes) > 1:
                ts, new = regimes[1]
                stable = None
                for i, (t, v) in enumerate(tr):
                    if t >= ts and v == new and all(v2 == new for _, v2 in tr[i:]):
                        stable = t; break
                if stable is None:
                    never += 1
                else:
                    lat.append((stable - ts) / 60.0)
        n_sw = sum(1 for r in world.routine.values() if len(r) > 1)
        out["routine"] = {"subjects": len(world.routine), "switched": n_sw, "final_accuracy": final_ok / len(world.routine),
                          "learned": learned / len(world.routine), "reversed": len(lat), "never_reversed": never,
                          "reversal_latency_min_median": float(np.median(lat)) if lat else None,
                          "reversal_latency_min": lat, "false_flips": false_flips}
    return out


def paired_bootstrap(a: List[float], b: List[float], n: int = 2000, seed: int = 0) -> Dict[str, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    bs = d[idx].mean(axis=1)
    return {"n": int(len(d)), "mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": float(d.mean()),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def run(cfg: dict, out_dir: str) -> dict:
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + cfg.get("name", "strategies")
    d = os.path.join(out_dir, run_id); os.makedirs(d, exist_ok=True)
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=1)
    env = env_info()
    store = None
    if cfg.get("store"):
        from ..memory.store_neo4j import Neo4jStore
        store = Neo4jStore.from_env(os.path.expanduser(cfg["store"])); store.ensure_schema()
        env["neo4j_server"] = store.run("CALL dbms.components() YIELD name, versions, edition RETURN name, versions[0] AS v, edition")
        env["neo4j_uri"] = store.uri
    json.dump(env, open(os.path.join(d, "env.json"), "w"), indent=1)
    conds = [CONDITIONS[c] if isinstance(c, str) else MemoryConfig(**c) for c in cfg["conditions"]]
    rows, mem = [], {}
    pq = open(os.path.join(d, "per_query.jsonl"), "w")
    ks = (1, 5, 10)
    for w in cfg["worlds"]:
        wp = WorldParams(**{**cfg.get("world_defaults", {}), **w})
        world = MemLabWorld(wp).run()
        qs = world.queries(per_type=cfg.get("queries_per_type", 20), seed=wp.seed, include=cfg.get("qtypes"))
        wkey = f"s{wp.seed}_m{wp.minutes}"
        print(f"[world {wkey}] log={len(world.log)} queries={len(qs)}", flush=True)
        for c in conds:
            t0 = time.time()
            g, info = world.build_memory(c)
            if store is not None:
                from ..memory.graph import MemoryGraph
                ns = f"bench:{c.name}:{wkey}"; store.wipe_namespace(ns); store.import_graph(g, ns)
                g2 = MemoryGraph(store, ns)
                if set(g2.facts) != set(g.facts) or any(g2.facts[f].valid_to != g.facts[f].valid_to or g2.facts[f].obj != g.facts[f].obj for f in g.facts):
                    raise RuntimeError(f"Neo4j round trip changed the memory graph ({c.name}, {wkey})")
                g = g2
            mem[f"{c.name}|{wkey}"] = memory_metrics(world, g, info)
            for rname in cfg["retrievers"]:
                if store is None and rname.startswith("n4j_"):
                    continue
                r = REGISTRY[rname]()
                ti = time.time(); r.index(g); t_index = time.time() - ti
                for q in qs:
                    ts = time.perf_counter(); hits = r.search(q.text, q.t, max(ks)); lat = (time.perf_counter() - ts) * 1000
                    top = [g.facts[h.fact_id] for h in hits if h.fact_id in g.facts]
                    vis = (info["bank"], info["frame_content"]) if c.keyframes else None
                    m = score_query(top, g, q, ks, vis, wp.vlm_error); m["latency_ms"] = lat
                    rec = {"world": wkey, "seed": wp.seed, "condition": c.name, "retriever": rname, "qid": q.qid, "qtype": q.qtype, "query": q.text,
                           "gold": {k: (sorted(v) if isinstance(v, frozenset) else v) for k, v in q.gold.items()},
                           "top": [h.fact_id for h in hits], "top_text": [g.fact_text(f) for f in top[:3]], "index_s": t_index, **m}
                    pq.write(json.dumps(rec, default=str) + "\n"); rows.append(rec)
            if store is not None:
                store.wipe_namespace(f"bench:{c.name}:{wkey}")
            print(f"   {c.name:24s} facts={info['facts']:5d} {time.time() - t0:6.1f}s", flush=True)
    pq.close()
    try:
        from ..retrieval.retrievers import _EMBEDDER
        if _EMBEDDER is not None:
            _EMBEDDER.save()
    except Exception:
        pass
    json.dump(mem, open(os.path.join(d, "memory.json"), "w"), indent=1, default=str)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["condition"], r["retriever"], "ALL")].append(r); groups[(r["condition"], r["retriever"], r["qtype"])].append(r)
    summary = []
    for (cn, rn, qt), rs in sorted(groups.items()):
        agg = {k: (round(float(np.mean([x[k] for x in rs if k in x])), 4) if any(k in x for x in rs) else None) for k in METRICS}
        summary.append({"condition": cn, "retriever": rn, "qtype": qt, "n": len(rs), **agg})
    with open(os.path.join(d, "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary[0])); wr.writeheader(); wr.writerows(summary)
    lines = ["| condition | retriever | qtype | n | " + " | ".join(METRICS) + " |", "|" + "---|" * (len(METRICS) + 4)]
    for s in summary:
        lines.append("| " + " | ".join(str(s[c]) for c in ["condition", "retriever", "qtype", "n", *METRICS]) + " |")
    open(os.path.join(d, "summary.md"), "w").write("\n".join(lines) + "\n")
    contrasts = []
    for ct in cfg.get("contrasts", []):
        a, b, metric, rn = ct["a"], ct["b"], ct["metric"], ct["retriever"]
        qtypes = ct.get("qtypes")
        key = lambda r: (r["world"], r["qid"])
        A_ = {key(r): r[metric] for r in rows if r["condition"] == a and r["retriever"] == rn and (not qtypes or r["qtype"] in qtypes) and metric in r}
        B_ = {key(r): r[metric] for r in rows if r["condition"] == b and r["retriever"] == rn and (not qtypes or r["qtype"] in qtypes) and metric in r}
        common = sorted(set(A_) & set(B_))
        if common:
            contrasts.append({**ct, **paired_bootstrap([A_[k] for k in common], [B_[k] for k in common])})
    res = {"run": run_id, "evidence_class": cfg.get("evidence_class", "synthetic bench (in-process)" if store is None else "synthetic bench, Neo4j round trip"),
           "env": env, "config": cfg, "summary": summary, "memory": mem, "contrasts": contrasts}
    json.dump(res, open(os.path.join(d, "results.json"), "w"), indent=1, default=str)
    print("results:", d)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", default="results/strategies")
    ap.add_argument("--store", help="Neo4j env file (disposable test container): run on memories re-loaded from Neo4j")
    ap.add_argument("--name", help="run-name suffix")
    a = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(a.config))
    if a.store:
        cfg["store"] = a.store
    if a.name:
        cfg["name"] = cfg.get("name", "strategies") + "_" + a.name
    run(cfg, a.out)


if __name__ == "__main__":
    main()
