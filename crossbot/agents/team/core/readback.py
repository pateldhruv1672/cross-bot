"""Backend proof: a FRESH read of the shared Neo4j memory (new connection, new MemoryGraph load) for one run namespace.
Prints the actual URI / database / namespace and every fact a robot wrote there with source, observer, time and evidence.
    python -m crossbot.agents.team.core.readback --ns <namespace> [--observer go2] [--out readback.json]"""
from __future__ import annotations
import argparse, json, time


def readback(ns: str, observer=None):
    from ....memory.graph import MemoryGraph
    from ....memory.store_neo4j import Neo4jStore, read_env
    env = read_env()
    store = Neo4jStore.from_env()
    try:
        g = MemoryGraph(store, ns)                      # loads from Neo4j now (no cached process memory)
        facts = [f for f in g.facts.values() if observer is None or f.observer == observer]
        rows = [{"id": f.id, "fact": f"{f.predicate}({f.subject}, {f.obj})", "source": f.source, "observer": f.observer,
                 "valid_from": f.valid_from, "valid_to": f.valid_to, "evidence": list(f.evidence or [])[:4]} for f in facts]
        n_node = store.run("MATCH (n {ns:$ns}) RETURN count(n) AS n", ns=ns)[0]["n"]
        return {"read_at": time.time(), "neo4j_uri": env.get("NEO4J_URI"), "database": env.get("NEO4J_DATABASE", "neo4j"), "namespace": ns,
                "nodes_in_namespace": n_node, "observer": observer, "n_facts": len(rows),
                "by_source": {s: sum(1 for r in rows if r["source"] == s) for s in sorted({r["source"] for r in rows})},
                "facts": sorted(rows, key=lambda r: r["valid_from"])}
    finally:
        store.close()


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--ns", required=True); ap.add_argument("--observer"); ap.add_argument("--out")
    a = ap.parse_args(argv)
    r = readback(a.ns, a.observer)
    s = json.dumps(r, indent=1, default=str)
    if a.out:
        open(a.out, "w").write(s)
    print(s[:6000])


if __name__ == "__main__":
    main()
