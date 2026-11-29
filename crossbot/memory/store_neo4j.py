"""Neo4j store for Cross-Bot memory: property graph + HNSW vector indexes + cartesian-3d points + temporal facts.

Server: Neo4j 5.26 Community on the DGX Spark (tools/memory/neo4j_service.sh). Credentials come from the environment
(NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD / NEO4J_DATABASE) or an env file: $CROSSBOT_NEO4J_ENV, else
~/.config/crossbot/neo4j.env (Spark), else ~/.crossbot/neo4j.env (laptop). Passwords never enter git or logs.

Schema (created idempotently by ensure_schema; see docs/MEMORY_AND_AGENTS.md):
  (:Entity:<Type> {ns, id, type, label, aliases, attrs_json, created_t, text, embedding, seq,
                   position: point(cartesian-3d, map frame), pos_cov, pos_std, extent, orientation, first_seen,
                   last_seen, n_obs, pose_confidence, presence, pose_source, observers,
                   footprint, bbox_min, bbox_max, z_range, area, region_source})
  (:Fact {ns, id, predicate, subject, obj_json, obj_id, value, valid_from, valid_to, observer, confidence, source,
          scope, body, cap_json, evidence, superseded_by, text, text_sha, embedding, seq})
     -[:SUBJECT]->(:Entity), -[:OBJECT]->(:Entity) when the object is an entity
  current-state convenience edges for open relational facts: (s)-[:ON|INSIDE|LOCATED_IN|HELD_BY|SITTING_AT|CONNECTS|
     PART_OF|NEXT|TARGET|...{fact_id, scope, body, valid_from, observer}]->(o), maintained in the same transaction
  (:Observation {ns, id, robot, sensor, stamp, frame_id:'map', source_frame, position: point, cov, orientation, extent,
                 label, score, track_id, identity_confidence, evidence, model, mahalanobis2, relocated})-[:OF]->(:Entity)
  (:PoseSegment {ns, position, cov, valid_from, valid_to, n_obs, observers})-[:OF]->(:Entity)   closed pose history
  (:LedgerTask {ns, id, goal, created_by})-[:HAS_STEP]->(:LedgerStep {ns, id, name, status, evidence, history_json})
Namespaces: `ns` scopes every node: 'shared' (canvas), 'robot:<id>' (local memory), 'bench:*' / 'test:*' (disposable).
"""
from __future__ import annotations
import hashlib, json, math, os, time
from typing import Any, Dict, Iterable, List, Optional, Tuple
import numpy as np
from .graph import Entity, Fact, decide_assert, cross_close_predicates, FUNCTIONAL, EXCLUSIVE_GROUPS, RELATIONAL
from . import spatial as S

TYPE_LABELS = {"object": "Object", "fixture": "Fixture", "door": "Door", "person": "Person", "place": "Place", "robot": "Robot",
               "keyframe": "Keyframe", "event": "Event", "task": "Task", "step": "Step", "seat": "Fixture", "table": "Fixture"}
REL_TYPES = {p: p.upper() for p in RELATIONAL}
FACT_VEC, ENTITY_VEC, FACT_FT, ENTITY_FT = "crossbot_fact_vec", "crossbot_entity_vec", "crossbot_fact_text", "crossbot_entity_text"


def _sha(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def ns_token(ns: str) -> str:
    """Single Lucene token identifying a namespace (lower-case alphanumerics, survives the standard analyzer intact).
    Stored as `ns_tok` on every text-indexed :Fact / :Entity and indexed in the full-text indexes next to `text`, so a
    full-text query is restricted to one namespace INSIDE Lucene (`+ns_tok:<tok>^0 +text:(...)`): the limit then counts
    namespace hits only, and the ^0 boost keeps BM25 scores identical to a text-only query."""
    return "ns" + hashlib.sha1(ns.encode()).hexdigest()[:24]


FT_PROPS = ("text", "ns_tok")


def _pt(p) -> Dict[str, float]:
    return {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}


def read_env(path: Optional[str] = None) -> Dict[str, str]:
    env = {k: os.environ[k] for k in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD", "NEO4J_DATABASE") if k in os.environ}
    if "NEO4J_URI" in env and "NEO4J_PASSWORD" in env and not path:
        return env
    cands = [path, os.environ.get("CROSSBOT_NEO4J_ENV"), "~/.config/crossbot/neo4j.env", "~/.crossbot/neo4j.env"]
    for c in cands:
        if c and os.path.exists(os.path.expanduser(c)):
            for line in open(os.path.expanduser(c)):
                if "=" in line and not line.startswith("#"):
                    k, v = line.strip().split("=", 1); env.setdefault(k, v)
            return env
    raise FileNotFoundError("no Neo4j credentials: set NEO4J_* or CROSSBOT_NEO4J_ENV")


class Neo4jStore:
    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j", dims: int = 384):
        import neo4j
        self.driver = neo4j.GraphDatabase.driver(uri, auth=(user, password), notifications_min_severity="OFF")
        self.db, self.dims, self.uri = database, dims, uri
        self._schema_ok = False

    @classmethod
    def from_env(cls, path: Optional[str] = None, **kw) -> "Neo4jStore":
        e = read_env(path)
        return cls(e["NEO4J_URI"], e.get("NEO4J_USER", "neo4j"), e["NEO4J_PASSWORD"], e.get("NEO4J_DATABASE", "neo4j"), **kw)

    def close(self):
        self.driver.close()

    def run(self, cypher: str, **p) -> List[Dict[str, Any]]:
        recs, _, _ = self.driver.execute_query(cypher, p, database_=self.db)
        return [r.data() for r in recs]

    def _write(self, fn, *a):
        with self.driver.session(database=self.db) as s:
            return s.execute_write(fn, *a)

    # ---------------- schema ----------------
    def ensure_schema(self):
        if self._schema_ok:
            return
        d = self.dims
        stmts = [
            "CREATE CONSTRAINT crossbot_entity IF NOT EXISTS FOR (e:Entity) REQUIRE (e.ns, e.id) IS UNIQUE",
            "CREATE CONSTRAINT crossbot_fact IF NOT EXISTS FOR (f:Fact) REQUIRE (f.ns, f.id) IS UNIQUE",
            "CREATE CONSTRAINT crossbot_obs IF NOT EXISTS FOR (o:Observation) REQUIRE (o.ns, o.id) IS UNIQUE",
            "CREATE CONSTRAINT crossbot_ltask IF NOT EXISTS FOR (t:LedgerTask) REQUIRE (t.ns, t.id) IS UNIQUE",
            "CREATE CONSTRAINT crossbot_tevent IF NOT EXISTS FOR (e:TaskEvent) REQUIRE (e.ns, e.id) IS UNIQUE",
            "CREATE CONSTRAINT crossbot_evcounter IF NOT EXISTS FOR (c:EventCounter) REQUIRE c.ns IS UNIQUE",
            "CREATE INDEX crossbot_tevent_seq IF NOT EXISTS FOR (e:TaskEvent) ON (e.ns, e.seq)",
            "CREATE INDEX crossbot_tevent_task IF NOT EXISTS FOR (e:TaskEvent) ON (e.ns, e.task_id)",
            # single-property ns indexes: composite (ns, x) indexes are not used for ns-only predicates (5.26 plans
            # MATCH (n:Fact {ns:$ns}) as a label scan), which namespace reloads, wipes and exact vector search need
            "CREATE INDEX crossbot_fact_ns IF NOT EXISTS FOR (f:Fact) ON (f.ns)",
            "CREATE INDEX crossbot_entity_ns IF NOT EXISTS FOR (e:Entity) ON (e.ns)",
            "CREATE INDEX crossbot_obs_ns IF NOT EXISTS FOR (o:Observation) ON (o.ns)",
            "CREATE INDEX crossbot_fact_pred IF NOT EXISTS FOR (f:Fact) ON (f.ns, f.predicate)",
            "CREATE INDEX crossbot_fact_from IF NOT EXISTS FOR (f:Fact) ON (f.ns, f.valid_from)",
            "CREATE INDEX crossbot_entity_type IF NOT EXISTS FOR (e:Entity) ON (e.ns, e.type)",
            "CREATE INDEX crossbot_obs_stamp IF NOT EXISTS FOR (o:Observation) ON (o.ns, o.stamp)",
            "CREATE POINT INDEX crossbot_entity_pos IF NOT EXISTS FOR (e:Entity) ON (e.position)",
            "CREATE POINT INDEX crossbot_obs_pos IF NOT EXISTS FOR (o:Observation) ON (o.position)",
            # full-text indexes carry the namespace token next to the text (namespace pre-filter inside Lucene, #11)
            f"CREATE FULLTEXT INDEX {FACT_FT} IF NOT EXISTS FOR (f:Fact) ON EACH [f.text, f.ns_tok]",
            f"CREATE FULLTEXT INDEX {ENTITY_FT} IF NOT EXISTS FOR (e:Entity) ON EACH [e.text, e.ns_tok]",
            # Neo4j >= 2026.01: `ns` is declared filterable so vector_search filters inside the index (SEARCH ... WHERE)
            self._vector_index_stmt(FACT_VEC, "Fact", "embedding", d),
            self._vector_index_stmt(ENTITY_VEC, "Entity", "embedding", d),
            f"CREATE VECTOR INDEX crossbot_keyframe_vec IF NOT EXISTS FOR (k:Keyframe) ON (k.caption_embedding) OPTIONS {{indexConfig: {{`vector.dimensions`: {d}, `vector.similarity_function`: 'cosine'}}}}",
        ]
        self._migrate_fulltext()
        for q in stmts:
            self.run(q)
        self.run("CALL db.awaitIndexes(300)")
        self._schema_ok = True
        self.backfill_ns_tokens()

    def _migrate_fulltext(self):
        """Schema migration (#11): a full-text index created before namespace tokens (ON [text] only) is dropped so
        ensure_schema recreates it as ON [text, ns_tok]. Lucene re-indexes the label once; nothing else is touched."""
        for name in (FACT_FT, ENTITY_FT):
            rows = self.run("SHOW FULLTEXT INDEXES YIELD name, properties WHERE name = $n RETURN properties AS p", n=name)
            if rows and sorted(rows[0]["p"] or []) != sorted(FT_PROPS):
                self.run(f"DROP INDEX {name} IF EXISTS")
        self.__dict__.pop("_tok_ok", None)

    def _auto(self, cypher: str, **p):
        """implicit (auto-commit) transaction, needed for CALL {...} IN TRANSACTIONS"""
        with self.driver.session(database=self.db) as ss:
            ss.run(cypher, **p).consume()

    def backfill_ns_tokens(self, ns: Optional[str] = None) -> int:
        """Set `ns_tok` on text-indexed nodes written without it (older code, bulk copies). Idempotent; returns how many
        nodes were updated. ns=None: every namespace."""
        done = 0
        for lab in ("Fact", "Entity"):
            if ns is None:
                todo = [r["ns"] for r in self.run(f"MATCH (n:{lab}) WHERE n.text IS NOT NULL AND n.ns_tok IS NULL RETURN DISTINCT n.ns AS ns")]
            else:
                todo = [ns]
            for x in todo:
                c = self.run(f"MATCH (n:{lab} {{ns:$ns}}) WHERE n.text IS NOT NULL AND n.ns_tok IS NULL RETURN count(n) AS c", ns=x)[0]["c"]
                if c:
                    self._auto(f"MATCH (n:{lab} {{ns:$ns}}) WHERE n.text IS NOT NULL AND n.ns_tok IS NULL "
                               "CALL (n) { SET n.ns_tok = $tok } IN TRANSACTIONS OF 5000 ROWS", ns=x, tok=ns_token(x))
                    done += c
        return done

    def ensure_ns_tokens(self, label: str, ns: str):
        """Cheap guard before a pre-filtered full-text query: nodes of `ns` without a token would be invisible to it,
        so they are backfilled first (checked once per count_ttl_s per namespace)."""
        cache = self.__dict__.setdefault("_tok_ok", {})
        now = time.monotonic()
        if now - cache.get((label, ns), -1e9) < self.count_ttl_s:
            return
        tok = ns_token(ns)
        # missing token (older writers) or a token copied from another namespace (bulk copies keep properties)
        c = self.run(f"MATCH (n:{label} {{ns:$ns}}) WHERE n.text IS NOT NULL AND (n.ns_tok IS NULL OR n.ns_tok <> $tok) RETURN count(n) AS c",
                     ns=ns, tok=tok)[0]["c"]
        if c:
            self._auto(f"MATCH (n:{label} {{ns:$ns}}) WHERE n.text IS NOT NULL AND (n.ns_tok IS NULL OR n.ns_tok <> $tok) "
                       "CALL (n) { SET n.ns_tok = $tok } IN TRANSACTIONS OF 5000 ROWS", ns=ns, tok=tok)
            self.run("CALL db.awaitIndexes(300)")
        cache[(label, ns)] = now

    def _vector_index_stmt(self, name: str, label: str, prop: str, dims: int, filterable: Tuple[str, ...] = ("ns",)) -> str:
        opts = f"OPTIONS {{indexConfig: {{`vector.dimensions`: {int(dims)}, `vector.similarity_function`: 'cosine'}}}}"
        if self.server_version() >= (2026, 1) and filterable:
            w = ", ".join(f"n.{p}" for p in filterable)
            return f"CYPHER 25 CREATE VECTOR INDEX {name} IF NOT EXISTS FOR (n:{label}) ON n.{prop} WITH [{w}] {opts}"
        return f"CREATE VECTOR INDEX {name} IF NOT EXISTS FOR (n:{label}) ON (n.{prop}) {opts}"

    def ensure_vector_index(self, name: str, label: str, prop: str, dims: int):
        assert name.replace("_", "").isalnum() and label.isalnum() and prop.replace("_", "").isalnum()
        self.run(f"CREATE VECTOR INDEX {name} IF NOT EXISTS FOR (n:{label}) ON (n.{prop}) OPTIONS {{indexConfig: {{`vector.dimensions`: {int(dims)}, `vector.similarity_function`: 'cosine'}}}}")
        self.run("CALL db.awaitIndexes(300)")

    # ---------------- namespace-filtered candidate search ----------------
    # Every label is shared by all namespaces. Since the issue #11 completion every default query restricts to the
    # namespace BEFORE ranking (no namespace post-filter):
    #   search    Neo4j >= 2026.01 and the vector index declares `ns` filterable: in-index filtered ANN (Cypher 25 SEARCH)
    #   exact     otherwise (Neo4j 5.26): exact cosine over the namespace's nodes, found through the ns index
    #   full-text the namespace token `ns_tok` is part of the Lucene query (fulltext_search)
    # ann (HNSW candidates, then the namespace filter, widened until k survive) is only used when asked for explicitly
    # (mode="ann"); measured trade-off on 5.26 in docs/evidence/issue11_20261112/REPORT.md: at a 40.7k-fact namespace
    # exact is complete but ~4x slower at the median than a widened ANN page.
    # exact cosine costs ~5 us per namespace node on the Spark (41.8 ms at 7.7k, 396 ms at 81k facts) while an HNSW page
    # of a few hundred candidates costs ~4 ms (docs/results/filtered_retrieval_2026-11-12.md), so exact search only wins
    # for small namespaces or when the ANN page would have to cover a large part of the namespace anyway
    exact_min = 1500       # always exact up to here (<= ~8 ms)
    exact_max = 20000      # never exact above here (>= ~100 ms)
    count_ttl_s = 30.0

    def server_version(self) -> Tuple[int, ...]:
        if not hasattr(self, "_version"):
            v = self.run("CALL dbms.components() YIELD versions RETURN versions[0] AS v")[0]["v"]
            self._version = tuple(int(x) for x in v.split("-")[0].split(".")[:2] if x.isdigit())
        return self._version

    def vector_filterable(self, index: str) -> List[str]:
        """Properties declared filterable on a vector index (Neo4j >= 2026.01, `WITH [n.prop]`); [] on 5.x."""
        cache = self.__dict__.setdefault("_filterable", {})
        if index not in cache:
            props: List[str] = []
            if self.server_version() >= (2026, 1):
                # 2026.10 lists the indexed vector property first, then the WITH [...] filterable properties
                rows = self.run("SHOW VECTOR INDEXES YIELD name, properties WHERE name = $n RETURN properties AS p", n=index)
                if rows:
                    props = list((rows[0]["p"] or [])[1:])
            cache[index] = props
        return cache[index]

    def ns_counts(self, label: str, ns: str, prop: str = "embedding") -> Tuple[int, int]:
        """(nodes of `label` in `ns` with `prop`, nodes of `label` with `prop` in all namespaces), cached for count_ttl_s."""
        assert label.isalnum() and prop.replace("_", "").isalnum()
        cache = self.__dict__.setdefault("_counts", {})
        key, now = (label, ns, prop), time.monotonic()
        hit = cache.get(key)
        if hit and now - hit[0] < self.count_ttl_s:
            return hit[1], hit[2]
        n_ns = self.run(f"MATCH (n:{label}) WHERE n.ns = $ns AND n.{prop} IS NOT NULL RETURN count(n) AS c", ns=ns)[0]["c"]
        n_all = self.run(f"MATCH (n:{label}) WHERE n.{prop} IS NOT NULL RETURN count(n) AS c")[0]["c"]
        if n_ns:                     # an empty namespace is re-counted every call (it may be filled right after)
            cache[key] = (now, n_ns, n_all)
        return n_ns, max(n_all, n_ns)

    def invalidate_counts(self):
        self.__dict__.pop("_counts", None)
        self.__dict__.pop("_tok_ok", None)

    def _page_size(self, src: str, lim: int, p: Dict[str, Any]) -> int:
        return self.run(src + "RETURN count(*) AS c", lim=lim, **p)[0]["c"]

    def vector_search(self, index: str, label: str, ns: str, qv, k: int, prop: str = "embedding", oversample: int = 4,
                      where: str = "", params: Optional[Dict[str, Any]] = None, returns: str = "n.id AS id",
                      mode: Optional[str] = None) -> List[Dict[str, Any]]:
        """Top-k nodes of `label` in namespace `ns` by cosine to qv. Rows carry `returns` plus `cos` (cosine in [-1, 1]),
        best first. `where` is an extra predicate on `n` applied after the namespace filter. Diagnostics of the last call
        are in self.last_search (mode, candidate limit, rounds)."""
        assert label.isalnum() and prop.replace("_", "").isalnum() and index.replace("_", "").isalnum()
        p = {**(params or {}), "ns": ns, "v": [float(x) for x in qv], "k": int(k)}
        extra = f" AND ({where})" if where else ""
        n_ns, n_all = self.ns_counts(label, ns, prop)
        if n_ns == 0 or k <= 0:
            self.last_search = {"mode": "empty", "n_ns": n_ns, "n_all": n_all, "lim": 0, "rounds": 0}
            return []
        auto = mode is None
        if mode is None:
            # Pre-filtered only (#11): in-index filtered ANN where the server supports it (Neo4j >= 2026.01 with `ns`
            # declared filterable), else an exact scan of the namespace (MATCH on the ns index, cosine on its nodes).
            # The ANN-then-post-filter path ('ann') is never chosen automatically any more; it remains an explicit
            # opt-in for benchmarks.
            mode = "search" if "ns" in self.vector_filterable(index) else "exact"
        if mode == "exact":
            rows = self.run(f"MATCH (n:{label}) WHERE n.ns = $ns AND n.{prop} IS NOT NULL{extra} "
                            f"WITH n, vector.similarity.cosine(n.{prop}, $v) AS s ORDER BY s DESC LIMIT $k "
                            f"RETURN {returns}, 2 * s - 1 AS cos", **p)
            self.last_search = {"mode": mode, "n_ns": n_ns, "n_all": n_all, "lim": n_ns, "rounds": 1}
            return rows
        # counts are cached and may be stale: they only size the first candidate page. The index itself says when it is
        # exhausted (it returned fewer candidates than asked), so a stale count can cost a round, never results.
        lim = max(k, math.ceil(k * (1 if mode == "search" else oversample * n_all / max(n_ns, 1))))
        if mode == "search":
            src = f"CYPHER 25 MATCH (n:{label}) SEARCH n IN (VECTOR INDEX {index} FOR $v WHERE n.ns = $ns LIMIT $lim) SCORE AS score "
        else:
            src = f"CALL db.index.vector.queryNodes('{index}', $lim, $v) YIELD node AS n, score "
        # the index's scores come from quantized vectors (5.26 default vector.quantization.enabled; BINARY on 2026.x), so
        # surviving candidates are re-scored exactly: ranking and returned cosines then match exact search on the same set
        q = (src + "WITH collect({n: n, score: score}) AS page, count(*) AS got UNWIND page AS r "
             f"WITH r.n AS n, got WHERE n.ns = $ns{extra} "
             f"WITH n, got, vector.similarity.cosine(n.{prop}, $v) AS s ORDER BY s DESC LIMIT $k "
             f"RETURN {returns}, 2 * s - 1 AS cos, got")
        rounds = 0
        while True:
            rounds += 1
            rows = self.run(q, lim=lim, **p)
            if len(rows) >= k:
                break
            got = rows[0]["got"] if rows else self._page_size(src, lim, p)
            if got < lim or lim >= 1_000_000:      # the index has no more candidates: result is complete for this index
                break
            if auto and mode == "ann" and extra and n_ns <= self.exact_max:
                # a selective filter (fewer than k survived a page sized for the namespace): every further ANN round costs
                # more than one exact pass over the namespace, whose cheap property predicates run before the cosine
                # (measured: 3.9k-fact canvas, combo filter, ANN p50 157 ms vs exact 17 ms)
                rows = self.run(f"MATCH (n:{label}) WHERE n.ns = $ns AND n.{prop} IS NOT NULL{extra} "
                                f"WITH n, vector.similarity.cosine(n.{prop}, $v) AS s ORDER BY s DESC LIMIT $k "
                                f"RETURN {returns}, 2 * s - 1 AS cos", **p)
                self.last_search = {"mode": "ann>exact", "n_ns": n_ns, "n_all": n_all, "lim": lim, "rounds": rounds + 1}
                return rows
            lim *= 2
        self.last_search = {"mode": mode, "n_ns": n_ns, "n_all": n_all, "lim": lim, "rounds": rounds}
        return rows

    def region_members(self, ns: str, regions, t: Optional[float] = None, evidence=None) -> List[str]:
        """Entity ids in any of `regions` at time t (None: now): the region entities themselves, every entity linked to
        one by a chain (1..5 hops) of location facts current at t (None: currently open), and every entity whose LATEST
        :Observation at or before t lies in a region footprint polygon. `evidence` (a MemoryFilter) restricts which
        location facts and which observations (robot, source; missing source = unknown) count; its time bounds are
        replaced by t. Authored object poses (Entity.position from layout) are never used. Same semantics as
        crossbot.memory.filters.region_members_py."""
        from .filters import LOCATION_PREDICATES, MemoryFilter
        regions = list(regions or [])
        if not regions:
            return []
        ev = (evidence or MemoryFilter()).evidence_only().with_(as_of=None, t_from=None, t_to=None)
        ec, ep = ev.evidence_cypher("f")
        tc = "f.valid_to IS NULL" if t is None else "f.valid_from <= $t AND coalesce(f.valid_to, 1e300) > $t"
        cond = " AND ".join(x for x in ("f.predicate IN $loc", tc, ec) if x)
        rows = self.run("MATCH (r:Entity {ns:$ns}) WHERE r.id IN $regions "
                        f"OPTIONAL MATCH (s:Entity)((a:Entity)<-[:SUBJECT]-(f:Fact)-[:OBJECT]->(b:Entity) WHERE {cond}){{1,5}}(r) "
                        "WITH r, collect(DISTINCT s.id) AS m RETURN r.id AS r, m",
                        ns=ns, regions=regions, loc=list(LOCATION_PREDICATES), t=t, **ep)
        member = {x["r"] for x in rows} | {i for x in rows for i in x["m"] if i is not None}
        polys = self.run("MATCH (r:Entity {ns:$ns}) WHERE r.id IN $regions AND r.footprint IS NOT NULL "
                         "RETURN r.id AS id, r.footprint AS fp, r.z_range AS z, r.bbox_min AS lo, r.bbox_max AS hi", ns=ns, regions=regions)
        if polys:
            oc, op = ev.observation_cypher("o")
            regs = [S.Region(pr["id"], [[pr["fp"][i], pr["fp"][i + 1]] for i in range(0, len(pr["fp"]), 2)], pr.get("z")) for pr in polys]
            # latest qualifying observation per entity FIRST, then the geometry test (an older in-region view must not count)
            for e in self.run("MATCH (o:Observation {ns:$ns})-[:OF]->(e:Entity) WHERE ($t IS NULL OR o.stamp <= $t)"
                              + (f" AND {oc}" if oc else "") +
                              " WITH e, o ORDER BY o.stamp DESC WITH e, head(collect(o)) AS o "
                              "RETURN e.id AS id, [o.position.x, o.position.y, o.position.z] AS p", ns=ns, t=t, **op):
                if any(reg.contains(e["p"]) for reg in regs):
                    member.add(e["id"])
        return sorted(member)

    def fulltext_search(self, index: str, label: str, ns: str, query: str, k: int, oversample: int = 4, where: str = "",
                        params: Optional[Dict[str, Any]] = None, returns: str = "n.id AS id", cap: Optional[int] = None) -> List[Dict[str, Any]]:
        """Top-k BM25 hits in namespace `ns`, PRE-FILTERED inside Lucene (#11): the query is
        `+ns_tok:<token>^0 +text:(<query>)`, so the index ranks only this namespace's nodes (the ^0 boost leaves BM25
        scores equal to a text-only query; IDF statistics are still those of the whole index, as before). `n.ns = $ns`
        is re-checked on the rows as a guard against a stale token. Only the optional `where` (a MemoryFilter predicate)
        is applied after Lucene; the page is then widened (doubled) while fewer than k pass and Lucene returned a full
        page, up to every text node of the namespace, so the result is complete (last_search['complete']). An explicit
        cap can underfill (complete=False). `query` is an escaped Lucene expression over the text field ('*:*' = all)."""
        assert label.isalnum() and index.replace("_", "").isalnum()
        self.ensure_ns_tokens(label, ns)
        tok = ns_token(ns)
        lq = f"+ns_tok:{tok}^0" + ("" if query.strip() in ("", "*:*") else f" +text:({query})")
        p = {**(params or {}), "ns": ns, "q": lq, "k": int(k)}
        extra = f" AND ({where})" if where else ""
        n_ns, n_all = self.ns_counts(label, ns, "text")
        if n_ns == 0 or k <= 0:
            self.last_search = {"mode": "empty", "n_ns": n_ns, "n_all": n_all, "lim": 0, "rounds": 0, "complete": True}
            return []
        full = cap is None
        cap = max(k, n_ns) if full else cap
        lim = min(cap, k * oversample if where else k)
        rounds = 0
        while True:
            rounds += 1
            rows = self.run(f"CALL db.index.fulltext.queryNodes('{index}', $q, {{limit: $lim}}) YIELD node AS n, score "
                            f"WITH collect({{n: n, score: score}}) AS page UNWIND page AS r WITH r.n AS n, r.score AS score, size(page) AS got "
                            f"WHERE n.ns = $ns{extra} RETURN {returns}, score, got ORDER BY score DESC LIMIT $k", lim=lim, **p)
            got = rows[0]["got"] if rows else self.run(f"CALL db.index.fulltext.queryNodes('{index}', $q, {{limit: $lim}}) YIELD node "
                                                       "RETURN count(node) AS c", q=lq, lim=lim)[0]["c"]
            if len(rows) >= k or got < lim or lim >= cap:
                break
            lim = min(cap, lim * 2)
        complete = len(rows) >= k or got < lim or (full and lim >= n_ns)
        self.last_search = {"mode": "fulltext-prefiltered", "n_ns": n_ns, "n_all": n_all, "lim": lim, "rounds": rounds, "complete": complete}
        return rows

    # ---------------- serialization ----------------
    @staticmethod
    def entity_props(e: Entity, text: str) -> Dict[str, Any]:
        return {"id": e.id, "type": e.type, "label": e.label, "aliases": list(e.aliases), "attrs_json": json.dumps(e.attrs, default=str),
                "created_t": float(e.created_t), "text": text, "text_sha": _sha(text), "implicit": False}

    @staticmethod
    def fact_props(f: Fact, text: str, obj_is_entity: bool, seq: int) -> Dict[str, Any]:
        v = f.obj if isinstance(f.obj, (bool, int, float, str)) else None
        return {"id": f.id, "subject": f.subject, "predicate": f.predicate, "obj_json": json.dumps(f.obj, default=str),
                "obj_id": f.obj if obj_is_entity else None, "value": v, "valid_from": float(f.valid_from),
                "valid_to": None if f.valid_to is None else float(f.valid_to), "observer": f.observer, "confidence": float(f.confidence),
                "source": f.source, "scope": f.scope, "body": f.body, "cap_json": json.dumps(f.capability_context, default=str),
                **{k: f.capability_context[k] for k in ("assumed", "measured", "support_measured")
                   if type(f.capability_context.get(k)) is bool},
                "evidence": [str(x) for x in f.evidence], "superseded_by": f.superseded_by, "text": text, "text_sha": _sha(text), "seq": seq}

    @staticmethod
    def to_fact(d: Dict[str, Any]) -> Fact:
        return Fact(d["id"], d["subject"], d["predicate"], json.loads(d["obj_json"]), d["valid_from"], d.get("valid_to"), d.get("observer") or "",
                    d.get("confidence", 0.8), d.get("source") or "unknown", d.get("scope") or "world", d.get("body"),
                    json.loads(d.get("cap_json") or "{}"), list(d.get("evidence") or []), d.get("superseded_by"))

    # ---------------- entity / fact writes ----------------
    def upsert_entity(self, ns: str, e: Entity, text: str):
        lab = TYPE_LABELS.get(e.type)
        q = ("MERGE (n:Entity {ns:$ns, id:$id}) ON CREATE SET n.seq = $seq SET n += $p, n.ns_tok = $nst"
             + (f" SET n:{lab}" if lab else ""))
        self.run(q, ns=ns, id=e.id, p=self.entity_props(e, text), seq=time.time_ns(), nst=ns_token(ns))

    def assert_fact(self, ns: str, f: Fact, graph) -> Tuple[str, Optional[Fact], List[Tuple[str, float, str]]]:
        """One transaction: lock subject, read its open facts, apply decide_assert, write. Returns the decision."""
        obj_is_entity = isinstance(f.obj, str) and f.obj in graph.entities
        functional = f.predicate in FUNCTIONAL
        group = sorted(set(next((g for g in EXCLUSIVE_GROUPS if f.predicate in g), {f.predicate})) | set(cross_close_predicates(f.predicate, f.obj)))

        def tx_fn(tx):
            tx.run("MERGE (s:Entity {ns:$ns, id:$sid}) ON CREATE SET s.implicit = true, s.type = 'unknown', s.label = $sid, s.seq = $seq "
                   "SET s._lock = coalesce(s._lock, 0) + 1", ns=ns, sid=f.subject, seq=time.time_ns())
            open_facts = []
            if functional:
                # open facts of the group plus closed ones that end after t (a late arrival may land inside history)
                rows = tx.run("MATCH (:Entity {ns:$ns, id:$sid})<-[:SUBJECT]-(x:Fact) WHERE x.predicate IN $grp "
                              "AND (x.valid_to IS NULL OR x.valid_to > $t) "
                              "RETURN x{.*, embedding: null} AS x ORDER BY x.seq", ns=ns, sid=f.subject, grp=group, t=float(f.valid_from))
                open_facts = [self.to_fact(r["x"]) for r in rows]
            action, ext, closes, later = decide_assert(open_facts, f.predicate, f.obj, f.valid_from, f.scope, f.body, f.source)
            if action == "create" and later is not None:
                f.valid_to, f.superseded_by = later.valid_from, later.id
            closed = []
            sup = ext.id if action == "extend" else f.id
            for c in closes:
                c.valid_to, c.superseded_by = f.valid_from, sup
                ct = graph.fact_text(c)
                tx.run("MATCH (x:Fact {ns:$ns, id:$id}) SET x.valid_to = $t, x.superseded_by = $sup, x.text = $text, x.text_sha = $sha "
                       "WITH x OPTIONAL MATCH ()-[r {fact_id: $id}]->() DELETE r", ns=ns, id=c.id, t=f.valid_from, sup=sup, text=ct, sha=_sha(ct))
                closed.append((c.id, f.valid_from, sup))
            if action == "extend":
                graph._extend(ext, f)
                tx.run("MATCH (x:Fact {ns:$ns, id:$id}) SET x.confidence = $c, x.evidence = $ev, x.cap_json = $cap", ns=ns, id=ext.id,
                       c=float(ext.confidence), ev=[str(e) for e in ext.evidence], cap=json.dumps(ext.capability_context, default=str))
                return action, ext, closed
            text = graph.fact_text(f)
            tx.run("MATCH (s:Entity {ns:$ns, id:$sid}) CREATE (x:Fact) SET x = $p, x.ns = $ns, x.ns_tok = $nst CREATE (x)-[:SUBJECT]->(s)",
                   ns=ns, sid=f.subject, p=self.fact_props(f, text, obj_is_entity, time.time_ns()), nst=ns_token(ns))
            if obj_is_entity:
                tx.run("MATCH (x:Fact {ns:$ns, id:$id}), (o:Entity {ns:$ns, id:$oid}) CREATE (x)-[:OBJECT]->(o)", ns=ns, id=f.id, oid=f.obj)
                if f.predicate in REL_TYPES and f.valid_to is None:
                    tx.run(f"MATCH (s:Entity {{ns:$ns, id:$sid}}), (o:Entity {{ns:$ns, id:$oid}}) CREATE (s)-[:{REL_TYPES[f.predicate]} "
                           "{fact_id:$id, scope:$scope, body:$body, valid_from:$t, observer:$obs}]->(o)",
                           ns=ns, sid=f.subject, oid=f.obj, id=f.id, scope=f.scope, body=f.body, t=f.valid_from, obs=f.observer)
            return action, None, closed
        return self._write(tx_fn)

    def close_fact(self, ns: str, f: Fact, text: str):
        self.run("MATCH (x:Fact {ns:$ns, id:$id}) SET x.valid_to = $t, x.text = $text, x.text_sha = $sha WITH x "
                 "OPTIONAL MATCH ()-[r {fact_id: $id}]->() DELETE r", ns=ns, id=f.id, t=f.valid_to, text=text, sha=_sha(text))

    def set_fact_context(self, ns: str, f: Fact):
        self.run("MATCH (x:Fact {ns:$ns, id:$id}) SET x.cap_json = $cap", ns=ns, id=f.id, cap=json.dumps(f.capability_context, default=str))

    # ---------------- bulk import (benchmark worlds, migrations) ----------------
    def import_graph(self, graph, ns: str, batch: int = 2000) -> Dict[str, int]:
        self.ensure_schema()
        ents = list(graph.entities.values())
        erows = [{"p": {**self.entity_props(e, graph.entity_text(e)), "seq": i}} for i, e in enumerate(ents)]
        for i in range(0, len(erows), batch):
            self.run("UNWIND $rows AS r CREATE (n:Entity) SET n = r.p, n.ns = $ns, n.ns_tok = $nst", rows=erows[i:i + batch], ns=ns, nst=ns_token(ns))
        for t, lab in TYPE_LABELS.items():
            self.run(f"MATCH (n:Entity {{ns:$ns, type:$t}}) SET n:{lab}", ns=ns, t=t)
        subj = sorted({f.subject for f in graph.facts.values()} - set(graph.entities))
        if subj:
            self.run("UNWIND $ids AS id MERGE (s:Entity {ns:$ns, id:id}) ON CREATE SET s.implicit = true, s.type = 'unknown', s.label = id",
                     ids=subj, ns=ns)
        obj_ent = {fid for ids in graph.by_object.values() for fid in ids}
        facts = list(graph.facts.values())
        frows = [{"p": self.fact_props(f, graph.fact_text(f), f.id in obj_ent, len(ents) + i)} for i, f in enumerate(facts)]
        for i in range(0, len(frows), batch):
            self.run("UNWIND $rows AS r MATCH (s:Entity {ns:$ns, id:r.p.subject}) CREATE (x:Fact) SET x = r.p, x.ns = $ns, x.ns_tok = $nst CREATE (x)-[:SUBJECT]->(s) "
                     "WITH x, r WHERE r.p.obj_id IS NOT NULL MATCH (o:Entity {ns:$ns, id:r.p.obj_id}) CREATE (x)-[:OBJECT]->(o)",
                     rows=frows[i:i + batch], ns=ns, nst=ns_token(ns))
        for p, rt in REL_TYPES.items():
            rows = [{"s": f.subject, "o": f.obj, "id": f.id, "scope": f.scope, "body": f.body, "t": f.valid_from, "obs": f.observer}
                    for f in facts if f.predicate == p and f.valid_to is None and f.id in obj_ent]
            for i in range(0, len(rows), batch):
                self.run(f"UNWIND $rows AS r MATCH (s:Entity {{ns:$ns, id:r.s}}), (o:Entity {{ns:$ns, id:r.o}}) "
                         f"CREATE (s)-[:{rt} {{fact_id:r.id, scope:r.scope, body:r.body, valid_from:r.t, observer:r.obs}}]->(o)", rows=rows[i:i + batch], ns=ns)
        for eid, est in graph.poses.items():
            self.set_pose(ns, eid, est)
        for rid, r in graph.regions.items():
            self.set_region(ns, rid, r, graph.entities[rid].attrs.get("source", "layout") if rid in graph.entities else "layout")
        return {"entities": len(ents), "facts": len(facts)}

    def wipe_namespace(self, ns: str):
        if not (ns.startswith("bench:") or ns.startswith("test:")):
            raise PermissionError(f"refusing to wipe namespace {ns!r}: only bench:* or test:* namespaces are disposable")
        with self.driver.session(database=self.db) as s:
            s.run("MATCH (n {ns:$ns}) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 5000 ROWS", ns=ns).consume()

    # ---------------- load (mirror) ----------------
    def load(self, ns: str):
        ents = [Entity(r["id"], r["type"], r["label"], list(r.get("aliases") or []), json.loads(r.get("attrs_json") or "{}"), r.get("created_t") or 0.0)
                for r in (x["e"] for x in self.run("MATCH (e:Entity {ns:$ns}) WHERE NOT coalesce(e.implicit, false) "
                                                     "RETURN e{.id, .type, .label, .aliases, .attrs_json, .created_t} AS e ORDER BY e.seq, e.id", ns=ns))]
        rows = self.run("MATCH (x:Fact {ns:$ns}) RETURN x{.*, embedding: null} AS x, EXISTS { (x)-[:OBJECT]->() } AS oe ORDER BY x.seq", ns=ns)
        facts = [(self.to_fact(r["x"]), bool(r["oe"])) for r in rows]
        poses = {r["id"]: self._pose_from(r) for r in self.run(
            "MATCH (e:Entity {ns:$ns}) WHERE e.position IS NOT NULL RETURN e.id AS id, [e.position.x, e.position.y, e.position.z] AS p, "
            "e.pos_cov AS cov, e.last_seen AS ls, e.first_seen AS fs, e.n_obs AS n, e.extent AS ext, e.orientation AS q, "
            "e.pose_confidence AS c, e.presence AS st, e.observers AS obs, e.pos_streams AS strm, e.extent_max AS extmax, e.pos_pending AS pend, e.pos_recent AS rec", ns=ns)}
        regions = {r["id"]: S.Region(r["id"], [[r["fp"][i], r["fp"][i + 1]] for i in range(0, len(r["fp"]), 2)], r.get("z"))
                   for r in self.run("MATCH (e:Entity {ns:$ns}) WHERE e.footprint IS NOT NULL RETURN e.id AS id, e.footprint AS fp, e.z_range AS z", ns=ns)}
        return ents, facts, poses, regions

    # ---------------- spatial ----------------
    @staticmethod
    def _pose_from(r) -> S.PoseEstimate:
        return S.PoseEstimate(list(r["p"]), list(r["cov"]), r["ls"], r["fs"], r["n"] or 0, r.get("ext"), r.get("q"), r.get("c") or 1.0,
                              r.get("st") or "confirmed", list(r.get("obs") or []),
                              streams=json.loads(r["strm"]) if r.get("strm") else None, extent_max=r.get("extmax"),
                              pending=json.loads(r["pend"]) if r.get("pend") else None,
                              recent=json.loads(r["rec"]) if r.get("rec") else None)

    @staticmethod
    def _pose_props(est: S.PoseEstimate, source: str) -> Dict[str, Any]:
        return {"position": _pt(est.position), "pos_cov": [float(v) for v in est.cov], "pos_std": est.std,
                "pos_streams": json.dumps(est.streams, sort_keys=True) if est.streams else None,
                "extent_max": None if est.extent_max is None else [float(v) for v in est.extent_max],
                "pos_pending": json.dumps(est.pending, sort_keys=True) if est.pending else None,
                "pos_recent": json.dumps(est.recent) if est.recent else None, "extent": est.extent,
                "orientation": est.orientation, "first_seen": float(est.first_seen), "last_seen": float(est.last_seen), "n_obs": int(est.n_obs),
                "pose_confidence": float(est.confidence), "presence": est.status, "pose_source": source, "observers": list(est.observers)}

    def set_pose(self, ns: str, eid: str, est: S.PoseEstimate, source: str = "perception"):
        p = self._pose_props(est, source); pos = p.pop("position")
        self.run("MATCH (e:Entity {ns:$ns, id:$id}) SET e += $p, e.position = point({x:$pos.x, y:$pos.y, z:$pos.z, crs:'cartesian-3d'})",
                 ns=ns, id=eid, p=p, pos=pos)

    def set_region(self, ns: str, rid: str, r: S.Region, source: str):
        lo, hi = r.bbox
        self.run("MATCH (e:Entity {ns:$ns, id:$id}) SET e.footprint = $fp, e.z_range = $z, e.area = $a, e.region_source = $src, "
                 "e.bbox_min = point({x:$lo[0], y:$lo[1], z:$lo[2], crs:'cartesian-3d'}), e.bbox_max = point({x:$hi[0], y:$hi[1], z:$hi[2], crs:'cartesian-3d'})",
                 ns=ns, id=rid, fp=[float(c) for v in r.polygon for c in v], z=r.z_range, a=r.area, src=source, lo=lo, hi=hi)

    def add_observation(self, ns: str, rec: Dict[str, Any], est: S.PoseEstimate, closed: Optional[S.PoseEstimate]):
        def tx_fn(tx):
            p = {k: v for k, v in rec.items() if k not in ("position", "entity")}
            tx.run("MATCH (e:Entity {ns:$ns, id:$eid}) CREATE (o:Observation) SET o = $p, o.ns = $ns, "
                   "o.position = point({x:$pos.x, y:$pos.y, z:$pos.z, crs:'cartesian-3d'}) CREATE (o)-[:OF]->(e) "
                   "WITH o OPTIONAL MATCH (k:Keyframe {ns:$ns}) WHERE k.id IN $ev FOREACH (_ IN CASE WHEN k IS NULL THEN [] ELSE [1] END | CREATE (o)-[:EVIDENCE]->(k))",
                   ns=ns, eid=rec["entity"], p=p, pos=_pt(rec["position"]), ev=rec["evidence"])
            if closed is not None:
                tx.run("MATCH (e:Entity {ns:$ns, id:$eid}) CREATE (s:PoseSegment {ns:$ns, cov:$cov, valid_from:$a, valid_to:$b, n_obs:$n, observers:$obs, "
                       "position: point({x:$pos.x, y:$pos.y, z:$pos.z, crs:'cartesian-3d'})})-[:OF]->(e)",
                       ns=ns, eid=rec["entity"], cov=[float(v) for v in closed.cov], a=float(closed.first_seen), b=float(rec.get("moved_at", rec["stamp"])),
                       n=int(closed.n_obs), obs=list(closed.observers), pos=_pt(closed.position))
            pp = self._pose_props(est, "perception"); pos = pp.pop("position")
            tx.run("MATCH (e:Entity {ns:$ns, id:$id}) SET e += $p, e.position = point({x:$pos.x, y:$pos.y, z:$pos.z, crs:'cartesian-3d'})",
                   ns=ns, id=rec["entity"], p=pp, pos=pos)
        self._write(tx_fn)

    def pose(self, ns: str, eid: str) -> Optional[S.PoseEstimate]:
        r = self.run("MATCH (e:Entity {ns:$ns, id:$id}) WHERE e.position IS NOT NULL RETURN e.id AS id, [e.position.x, e.position.y, e.position.z] AS p, "
                     "e.pos_cov AS cov, e.last_seen AS ls, e.first_seen AS fs, e.n_obs AS n, e.extent AS ext, e.orientation AS q, "
                     "e.pose_confidence AS c, e.presence AS st, e.observers AS obs, e.pos_streams AS strm, e.extent_max AS extmax, e.pos_pending AS pend, e.pos_recent AS rec", ns=ns, id=eid)
        return self._pose_from(r[0]) if r else None

    def nearest(self, ns: str, position, k: int = 5, types=None, max_dist=None) -> List[Tuple[str, float]]:
        rows = self.run("MATCH (e:Entity {ns:$ns}) WHERE e.position IS NOT NULL AND coalesce(e.presence, '') <> 'merged' AND ($types IS NULL OR e.type IN $types) "
                        "WITH e, point.distance(e.position, point({x:$p.x, y:$p.y, z:$p.z, crs:'cartesian-3d'})) AS d "
                        "WHERE $maxd IS NULL OR d <= $maxd RETURN e.id AS id, d ORDER BY d, id LIMIT $k",
                        ns=ns, p=_pt(position), types=types, maxd=max_dist, k=int(k))
        return [(r["id"], r["d"]) for r in rows]

    def in_bbox(self, ns: str, lo, hi) -> List[Tuple[str, List[float]]]:
        rows = self.run("MATCH (e:Entity {ns:$ns}) WHERE e.position IS NOT NULL AND coalesce(e.presence, '') <> 'merged' AND point.withinBBox(e.position, "
                        "point({x:$lo.x, y:$lo.y, z:$lo.z, crs:'cartesian-3d'}), point({x:$hi.x, y:$hi.y, z:$hi.z, crs:'cartesian-3d'})) "
                        "RETURN e.id AS id, [e.position.x, e.position.y, e.position.z] AS p ORDER BY id", ns=ns, lo=_pt(lo), hi=_pt(hi))
        return [(r["id"], r["p"]) for r in rows]

    # ---------------- task ledger ----------------
    def save_ledger_task(self, ns: str, task_id: str, task: Dict[str, Any]):
        def tx_fn(tx):
            tx.run("MERGE (t:LedgerTask {ns:$ns, id:$id}) SET t.goal = $goal, t.created_by = $by", ns=ns, id=task_id, goal=task["goal"], by=task["created_by"])
            for i, (name, st) in enumerate(task["steps"].items()):
                tx.run("MATCH (t:LedgerTask {ns:$ns, id:$tid}) MERGE (t)-[:HAS_STEP]->(s:LedgerStep {ns:$ns, id:$sid}) "
                       "SET s.name = $name, s.order = $i, s.status = $status, s.evidence = $ev, s.history_json = $h",
                       ns=ns, tid=task_id, sid=f"{task_id}/{name}", name=name, i=i, status=st["status"],
                       ev=[str(x) for x in st["evidence"]], h=json.dumps(st["history"]))
        self._write(tx_fn)

    def load_ledger(self, ns: str) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for r in self.run("MATCH (t:LedgerTask {ns:$ns}) OPTIONAL MATCH (t)-[:HAS_STEP]->(s:LedgerStep) "
                          "RETURN t.id AS tid, t.goal AS goal, t.created_by AS by, s.name AS name, s.status AS st, s.evidence AS ev, s.history_json AS h "
                          "ORDER BY tid, s.order", ns=ns):
            t = out.setdefault(r["tid"], {"goal": r["goal"], "created_by": r["by"], "steps": {}})
            if r["name"] is not None:
                t["steps"][r["name"]] = {"status": r["st"], "evidence": list(r["ev"] or []), "history": json.loads(r["h"] or "[]")}
        return out

    # ---------------- embeddings ----------------
    def ensure_embeddings(self, ns: str, embedder, model_name: str, label: str = "Fact", prop: str = "embedding", batch: int = 1000) -> int:
        assert label in ("Fact", "Entity", "Keyframe") and prop.replace("_", "").isalnum()
        rows = self.run(f"MATCH (n:{label} {{ns:$ns}}) WHERE n.text IS NOT NULL AND NOT coalesce(n.implicit, false) AND "
                        f"(n.{prop} IS NULL OR n.{prop}_sha IS NULL OR n.{prop}_sha <> n.text_sha OR n.{prop}_model <> $m) RETURN n.id AS id, n.text AS t, n.text_sha AS sha",
                        ns=ns, m=model_name)
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            V = embedder([r["t"] for r in chunk])
            self.run(f"UNWIND $rows AS r MATCH (n:{label} {{ns:$ns, id:r.id}}) CALL db.create.setNodeVectorProperty(n, '{prop}', r.v) "
                     f"SET n.{prop}_sha = r.sha, n.{prop}_model = $m",
                     rows=[{"id": r["id"], "v": [float(x) for x in v], "sha": r["sha"]} for r, v in zip(chunk, V)], ns=ns, m=model_name)
        if rows:
            self.run("CALL db.awaitIndexes(600)")
            self.invalidate_counts()
        return len(rows)
