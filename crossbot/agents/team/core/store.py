"""Neo4jTeamStore: a LangGraph BaseStore over the shared Neo4j canvas (the ONLY shared memory between robots).

Namespaces
  ("world",)               the shared world FACTS of the canvas (crossbot.memory.graph Fact). get(key=fact_id); search with
                           filter {subject, predicate, obj, source, observer} and/or a text query; put writes ONE fact with
                           provenance: value = {subject, predicate, obj, source (required), evidence?, confidence?, t?};
                           put(value=None) retracts fact `key`. A fact without a source is refused (no silent provenance).
  ("world", "entities")    entity REGISTRATION (issue F5): put(entity_id, {type, source (required), label?, position?, evidence?})
                           adds the entity to the canvas with its provenance in attrs (registered_from) and a pose if a
                           position is given; get/search read registered entities. Planners and safety only use registered ids.
  ("world", <name>, ...)   shared team items (conflict flags, customer registry, audit notes ...), any robot reads/writes.
  ("robot", <id>, ...)     a robot's private memory items (other robots CAN read them; by convention only <id> writes).
  ("handover",)            READ-ONLY view of the EventLog tasks: get(task_id) / search(filter={"status": ...}). Transitions
                           only through HandoverTools (handover.py), which enforce the protocol (lease, token, fencing).
Items other than world facts are (:TeamStoreItem {ns, prefix, key, value_json, created_at, updated_at}) nodes in the
canvas namespace, so a test namespace wipe removes them too."""
from __future__ import annotations
import json, time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from langgraph.store.base import BaseStore, GetOp, Item, ListNamespacesOp, PutOp, SearchItem, SearchOp

SEP = "\u241f"   # namespace separator inside the stored prefix (cannot appear in ids)


def _dt(t: Optional[float]) -> datetime:
    return datetime.fromtimestamp(float(t or 0.0), tz=timezone.utc)


def _match(v: Dict[str, Any], flt: Optional[Dict[str, Any]]) -> bool:
    for k, want in (flt or {}).items():
        have = v.get(k)
        if isinstance(want, dict):                      # {"$in": [...]} / {"$ne": x}
            if "$in" in want and have not in want["$in"]:
                return False
            if "$ne" in want and have == want["$ne"]:
                return False
            if "$eq" in want and have != want["$eq"]:
                return False
        elif have != want:
            return False
    return True


class Neo4jTeamStore(BaseStore):
    def __init__(self, canvas, log=None, robot: str = "", source_for_writes: Optional[str] = None):
        self.canvas, self.log, self.robot = canvas, log, robot
        self.neo = canvas.store              # crossbot.memory.store_neo4j.Neo4jStore (None = in-process canvas)
        self.ns = canvas.ns
        self._mem: Dict[Tuple[str, str], Dict[str, Any]] = {}   # fallback when the canvas has no Neo4j store
        self.writes = 0

    # ---------------- world facts ----------------
    def _fact_item(self, f) -> Item:
        v = {"subject": f.subject, "predicate": f.predicate, "obj": f.obj, "source": f.source, "observer": f.observer,
             "confidence": f.confidence, "valid_from": f.valid_from, "valid_to": f.valid_to, "evidence": list(f.evidence or [])}
        return Item(value=v, key=f.id, namespace=("world",), created_at=_dt(f.valid_from), updated_at=_dt(f.valid_from))

    def _world_get(self, key: str) -> Optional[Item]:
        f = self.canvas.g.facts.get(key)
        return self._fact_item(f) if f is not None else None

    def _world_search(self, op: SearchOp) -> List[SearchItem]:
        flt = dict(op.filter or {})
        current_only = flt.pop("current", True)
        out = []
        q = (op.query or "").lower().split()
        for f in self.canvas.g.facts.values():
            if current_only and f.valid_to is not None:
                continue
            it = self._fact_item(f)
            if not _match(it.value, flt):
                continue
            score = None
            if q:
                text = f"{f.predicate} {f.subject} {f.obj}".lower()
                hits = sum(1 for w in q if w in text)
                if not hits:
                    continue
                score = hits / len(q)
            out.append(SearchItem(namespace=it.namespace, key=it.key, value=it.value, created_at=it.created_at,
                                  updated_at=it.updated_at, score=score))
        out.sort(key=lambda x: (-(x.score or 0.0), -x.value["valid_from"]))
        return out[op.offset: op.offset + op.limit]

    def _world_put(self, op: PutOp):
        if op.value is None:
            self.canvas.g.retract(op.key, time.time()); self.writes += 1
            return
        v = dict(op.value)
        if not v.get("source"):
            raise ValueError("world fact refused: provenance 'source' is required (perception | interaction | privileged_sim | ...)")
        self.canvas.g.assert_fact(v["subject"], v["predicate"], v.get("obj"), float(v.get("t") or time.time()),
                                  observer=v.get("observer") or self.robot, confidence=float(v.get("confidence", 0.8)),
                                  source=v["source"], evidence=list(v.get("evidence") or []) + [f"store_key:{op.key}"])
        self.writes += 1

    # ---------------- entity registry (F5) ----------------
    def _entity_item(self, eid: str) -> Optional[Item]:
        e = self.canvas.g.entities.get(eid)
        if e is None:
            return None
        pose = self.canvas.g.poses.get(eid) if hasattr(self.canvas.g, "poses") else None
        v = {"id": e.id, "type": e.type, "label": e.label, "attrs": dict(e.attrs or {}),
             "position": list(pose.position) if pose is not None and getattr(pose, "position", None) is not None else None,
             "registered_from": (e.attrs or {}).get("registered_from")}
        return Item(value=v, key=eid, namespace=("world", "entities"), created_at=_dt(e.created_t), updated_at=_dt(e.created_t))

    def _register_entity(self, eid: str, v: Optional[Dict[str, Any]]):
        if v is None:
            raise PermissionError("entities are not deleted through the store; mark them with a world fact instead")
        if not v.get("type") or not v.get("source"):
            raise ValueError("entity registration refused: 'type' and provenance 'source' are required")
        t = float(v.get("t") or time.time())
        attrs = dict(v.get("attrs") or {})
        attrs["registered_from"] = {"source": v["source"], "observer": v.get("observer") or self.robot, "t": t,
                                    "evidence": list(v.get("evidence") or []), "position": v.get("position")}
        self.canvas.g.add_entity(eid, v["type"], v.get("label") or eid.replace("_", " "), list(v.get("aliases") or []), attrs, t)
        if v.get("position") is not None and hasattr(self.canvas.g, "set_layout_pose"):
            self.canvas.g.set_layout_pose(eid, list(v["position"]), t, std=float(v.get("std_m") or 0.05))
        self.writes += 1

    # ---------------- handover view ----------------
    def _ho_item(self, t: Dict[str, Any]) -> Item:
        return Item(value=t, key=t.get("task_id") or t.get("id"), namespace=("handover",), created_at=_dt(t.get("created_at")),
                    updated_at=_dt(t.get("updated_at") or t.get("created_at")))

    # ---------------- generic items ----------------
    def _prefix(self, ns: Tuple[str, ...]) -> str:
        return SEP.join(ns)

    def _kv_get(self, ns, key) -> Optional[Item]:
        if self.neo is None:
            d = self._mem.get((self._prefix(ns), key))
        else:
            rows = self.neo.run("MATCH (n:TeamStoreItem {ns:$ns, prefix:$p, key:$k}) RETURN n.value_json AS v, n.created_at AS c, n.updated_at AS u",
                                ns=self.ns, p=self._prefix(ns), k=key)
            d = {"v": json.loads(rows[0]["v"]), "c": rows[0]["c"], "u": rows[0]["u"]} if rows else None
        return Item(value=d["v"], key=key, namespace=tuple(ns), created_at=_dt(d["c"]), updated_at=_dt(d["u"])) if d else None

    def _kv_put(self, ns, key, value):
        now = time.time()
        if self.neo is None:
            p = self._prefix(ns)
            if value is None:
                self._mem.pop((p, key), None)
            else:
                old = self._mem.get((p, key))
                self._mem[(p, key)] = {"v": value, "c": old["c"] if old else now, "u": now}
        elif value is None:
            self.neo.run("MATCH (n:TeamStoreItem {ns:$ns, prefix:$p, key:$k}) DETACH DELETE n", ns=self.ns, p=self._prefix(ns), k=key)
        else:
            self.neo.run("MERGE (n:TeamStoreItem {ns:$ns, prefix:$p, key:$k}) ON CREATE SET n.created_at=$t "
                         "SET n.value_json=$v, n.updated_at=$t, n.writer=$w", ns=self.ns, p=self._prefix(ns), k=key,
                         v=json.dumps(value, default=str), t=now, w=self.robot)
        self.writes += 1

    def _kv_rows(self, prefix: Tuple[str, ...]):
        p = self._prefix(prefix)
        if self.neo is None:
            return [(pp, k, d["v"], d["c"], d["u"]) for (pp, k), d in self._mem.items() if pp == p or pp.startswith(p + SEP) or not p]
        rows = self.neo.run("MATCH (n:TeamStoreItem {ns:$ns}) WHERE $p = '' OR n.prefix = $p OR n.prefix STARTS WITH $p2 "
                            "RETURN n.prefix AS p, n.key AS k, n.value_json AS v, n.created_at AS c, n.updated_at AS u",
                            ns=self.ns, p=p, p2=p + SEP)
        return [(r["p"], r["k"], json.loads(r["v"]), r["c"], r["u"]) for r in rows]

    # ---------------- BaseStore ----------------
    def batch(self, ops: Iterable[Any]) -> List[Any]:
        out = []
        for op in ops:
            if isinstance(op, GetOp):
                ns = tuple(op.namespace)
                if ns == ("world", "entities"):
                    out.append(self._entity_item(op.key))
                elif ns == ("world",):
                    out.append(self._world_get(op.key))
                elif ns == ("handover",):
                    t = self.log.get(op.key) if self.log is not None else None
                    out.append(self._ho_item(t) if t else None)
                else:
                    out.append(self._kv_get(ns, op.key))
            elif isinstance(op, PutOp):
                ns = tuple(op.namespace)
                if ns == ("world", "entities"):
                    self._register_entity(op.key, op.value)
                elif ns == ("world",):
                    self._world_put(op)
                elif ns and ns[0] == "handover":
                    raise PermissionError("the ('handover',) namespace is read-only: use HandoverTools (offer/claim/accept/progress/complete/release)")
                else:
                    self._kv_put(ns, op.key, op.value)
                out.append(None)
            elif isinstance(op, SearchOp):
                pre = tuple(op.namespace_prefix)
                if pre == ("world", "entities"):
                    items = [self._entity_item(k) for k in sorted(self.canvas.g.entities)]
                    items = [i for i in items if i is not None and _match(i.value, op.filter)]
                    out.append([SearchItem(namespace=i.namespace, key=i.key, value=i.value, created_at=i.created_at,
                                           updated_at=i.updated_at) for i in items][op.offset: op.offset + op.limit])
                elif pre == ("world",):
                    out.append(self._world_search(op))
                elif pre == ("handover",):
                    flt = dict(op.filter or {})
                    st = flt.pop("status", None)
                    tasks = self.log.tasks(statuses=[st] if isinstance(st, str) else st) if self.log is not None else []
                    items = [self._ho_item(t) for t in tasks if _match(t, flt)]
                    out.append([SearchItem(namespace=i.namespace, key=i.key, value=i.value, created_at=i.created_at,
                                           updated_at=i.updated_at) for i in items][op.offset: op.offset + op.limit])
                else:
                    rows = [r for r in self._kv_rows(pre) if _match(r[2] if isinstance(r[2], dict) else {}, op.filter)]
                    q = (op.query or "").lower().split()
                    res = []
                    for p, k, v, c, u in rows:
                        sc = None
                        if q:
                            text = json.dumps(v, default=str).lower()
                            hits = sum(1 for w in q if w in text)
                            if not hits:
                                continue
                            sc = hits / len(q)
                        res.append(SearchItem(namespace=tuple(p.split(SEP)), key=k, value=v, created_at=_dt(c), updated_at=_dt(u), score=sc))
                    res.sort(key=lambda x: (-(x.score or 0.0), -x.updated_at.timestamp()))
                    out.append(res[op.offset: op.offset + op.limit])
            elif isinstance(op, ListNamespacesOp):
                nss = {("world",), ("handover",)} | {tuple(p.split(SEP)) for p, *_ in self._kv_rows(())}
                if op.max_depth:
                    nss = {n[: op.max_depth] for n in nss}
                for mc in op.match_conditions or ():
                    path = tuple(mc.path)
                    if mc.match_type == "prefix":
                        nss = {n for n in nss if n[: len(path)] == path or all(a == "*" or a == b for a, b in zip(path, n))}
                    else:
                        nss = {n for n in nss if n[-len(path):] == path}
                out.append(sorted(nss)[op.offset: op.offset + op.limit])
            else:
                raise NotImplementedError(type(op).__name__)
        return out

    async def abatch(self, ops: Iterable[Any]) -> List[Any]:
        return self.batch(list(ops))
