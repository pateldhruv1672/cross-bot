"""Shared event memory and task handover between robots (user contract 2026-11-12 02:00, issue #47).

Every robot runs its own agent system. What robots share is the memory canvas (objects, map) plus this event memory:
durable, provenanced task events through which one robot offers work and another robot claims, accepts and reports
the outcome. There is no central planner, allocator or sequencer here: EventLog persists events and enforces the
handover state machine atomically; deciding WHAT to do stays inside each robot's own agent (crossbot/runtime, owned by
the architecture workstream, which also owns the payload envelope crossbot.handover/v1 in crossbot/tasks/handover.py;
payload is opaque to this store).

Storage reuses the canvas namespace of the shared Neo4j graph (no parallel store):
  (:LedgerTask {ns, id, status, task_kind, recipient, required_capabilities, created_by, claimed_by, claim_token,
                lease_until, version, rejected_by, expires_at, payload_json, supersedes, ...})   <- the ledger task node
  (:LedgerTask)-[:HAS_EVENT]->(:TaskEvent {ns, id, task_id, kind, producer, stamp, seq, payload_json, ..., text})
  (:LedgerTask)-[:SUPERSEDES]->(:LedgerTask)    a re-offer that replaces a cancelled task
  (:TaskEvent)-[:CAUSED_BY]->(:TaskEvent)       causal links (e.g. tray_ready caused by cup_ready)
  (:TaskEvent)-[:ABOUT]->(:Entity)              object / place / person references (ids, never copied state)
  (:EventCounter {ns, n})                       per-namespace monotonic sequence for cursors

State machine (store-enforced):
  offered -claim-> claimed -accept-> accepted -progress-> in_progress -> completed (evidence required) | failed
  release (claimant, from claimed/accepted/in_progress) -> offered, token bumps
  reject: by the claimant (token) or, while offered, by an eligible robot. Fixed recipient -> rejected (terminal until
          the producer cancels and re-offers); capability-addressed -> offered with rejected_by += agent, and poll no
          longer offers it to that agent.
  lease_expired (system): claimed/accepted/in_progress past lease_until -> offered, token bumps (the next claimant
          re-verifies preconditions in its accept)
  expire (system): offered past expires_at -> expired.   cancel (producer) -> cancelled.
  update (producer) only while offered: version bump, rejected_by cleared; otherwise cancel + offer(supersedes=...).
  Terminal: completed, failed, cancelled, expired, rejected.
  Only the current claimant with the current token may accept/progress/complete/fail/release; the producer can never
  complete the recipient's work. Leases and expiry use DATABASE time (Neo4j timestamp()), never robot clocks.

Guarantees: idempotent event ids (a duplicate submit returns the stored result); atomic claims (one winner); sequence
numbers allocated in the same transaction under one counter lock, so they become visible in order and a cursor never
skips an event; at-least-once delivery; consumers dedupe by event id (LocalCursor, robot-local). Notifications are
wake-up hints only: the stored events are the truth.
"""
from __future__ import annotations
import hashlib, json, os, tempfile, threading, time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

USER_KINDS = ("offer", "update", "cancel", "claim", "accept", "progress", "complete", "fail", "release", "reject")
SYSTEM_KINDS = ("lease_expired", "expire")
KINDS = USER_KINDS + SYSTEM_KINDS
ACTIVE = ("claimed", "accepted", "in_progress")
TERMINAL = ("completed", "failed", "cancelled", "expired", "rejected")
STATUSES = ("offered",) + ACTIVE + TERMINAL
SYSTEM = "eventlog"
MAX_PAYLOAD_BYTES = 16384
TASK_FIELDS = ("status", "task_kind", "recipient", "required_capabilities", "created_by", "claimed_by", "claim_token", "lease_until",
               "version", "rejected_by", "goal", "payload_json", "created_at", "updated_at", "offer_event", "claimed_at", "expires_at",
               "supersedes", "accepted_by")


class TransitionRefused(Exception):
    """A refused event (invalid transition, stale token, failed validation). Final for that attempt; nothing was written."""

    def __init__(self, reason: str, task: Optional[Dict[str, Any]] = None, event_id: Optional[str] = None):
        super().__init__(reason)
        self.reason, self.task, self.event_id = reason, task, event_id


def make_event_id(*parts) -> str:
    return "ev_" + hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:24]


def _caps_ok(required: Iterable[str], have: Iterable[str]) -> bool:
    return set(required or ()) <= set(have or ())


def _eligible(task: Dict[str, Any], agent: str, caps: Sequence[str]) -> Tuple[bool, str]:
    if task.get("recipient") and task["recipient"] != agent:
        return False, f"task is addressed to {task['recipient']}"
    if not _caps_ok(task.get("required_capabilities"), caps):
        missing = sorted(set(task.get("required_capabilities") or ()) - set(caps or ()))
        return False, f"missing capabilities {missing}"
    return True, ""


def _open_audience(t: Dict[str, Any], extra: Iterable[str] = ()) -> Dict[str, Any]:
    """An offered task goes to its fixed recipient, or to every robot with the required capabilities."""
    if t.get("recipient"):
        return {"to_agents": sorted({t["recipient"], *extra}), "broadcast": False, "to_capabilities": []}
    return {"to_agents": sorted(set(extra)), "broadcast": True, "to_capabilities": list(t.get("required_capabilities") or [])}


def _direct(*agents) -> Dict[str, Any]:
    return {"to_agents": sorted({a for a in agents if a}), "broadcast": False, "to_capabilities": []}


def _reopen(t: Dict[str, Any]):
    t["version"] = int(t.get("version") or 0) + 1                # invalidates the old claim token
    t.update(status="offered", claimed_by=None, claim_token=None, lease_until=None, accepted_by=None)


def system_due(task: Optional[Dict[str, Any]], now: float) -> Optional[Dict[str, Any]]:
    """The system event a task is due for at `now` (DB time), if any."""
    if not task or not task.get("status"):
        return None
    if task["status"] in ACTIVE and task.get("lease_until") is not None and now > float(task["lease_until"]):
        return {"id": make_event_id(task["id"], "lease_expired", task.get("version")), "task_id": task["id"], "kind": "lease_expired",
                "producer": SYSTEM, "reason": f"lease of {task.get('claimed_by')} expired"}
    if task["status"] == "offered" and task.get("expires_at") is not None and now > float(task["expires_at"]):
        return {"id": make_event_id(task["id"], "expire"), "task_id": task["id"], "kind": "expire", "producer": SYSTEM, "reason": "offer expired"}
    return None


def decide(task: Optional[Dict[str, Any]], ev: Dict[str, Any], now: float) -> Tuple[bool, str, Optional[Dict[str, Any]], Dict[str, Any]]:
    """Pure handover state machine. Returns (accepted, reason, new task state, audience). Never mutates its inputs."""
    k, who = ev["kind"], ev["producer"]
    if k not in KINDS:
        return False, f"unknown event kind {k!r}", None, {}
    if k in SYSTEM_KINDS and who != SYSTEM:
        return False, f"{k} is a system event", None, {}
    if k == "offer":
        if task is not None and task.get("status"):
            return False, "task already exists", None, {}
        t = {"id": ev["task_id"], "status": "offered", "task_kind": ev["task_kind"], "recipient": ev.get("recipient"),
             "required_capabilities": sorted(ev.get("required_capabilities") or []), "created_by": who, "claimed_by": None,
             "claim_token": None, "lease_until": None, "version": 1, "rejected_by": [], "goal": ev.get("goal") or ev["task_kind"],
             "payload_json": json.dumps(ev.get("payload") or {}, sort_keys=True, default=str), "created_at": now, "updated_at": now,
             "offer_event": ev["id"], "expires_at": (now + float(ev["expires_in_s"])) if ev.get("expires_in_s") else None,
             "supersedes": ev.get("supersedes"), "accepted_by": None}
        return True, "", t, _open_audience(t)
    if task is None or not task.get("status"):
        return False, "unknown task", None, {}
    t = dict(task); t["updated_at"] = now
    t["rejected_by"] = list(t.get("rejected_by") or []); t["required_capabilities"] = list(t.get("required_capabilities") or [])
    st, prod = t["status"], t["created_by"]
    if k == "lease_expired":
        if st not in ACTIVE or t.get("lease_until") is None or now <= float(t["lease_until"]):
            return False, "lease not expired", None, {}
        prev = t.get("claimed_by"); _reopen(t)
        ev["expired_claim_of"] = prev
        return True, "", t, _open_audience(t, (prod, prev))
    if k == "expire":
        if st != "offered" or t.get("expires_at") is None or now <= float(t["expires_at"]):
            return False, "offer not expired", None, {}
        t["status"] = "expired"
        return True, "", t, _direct(prod)
    if k in ("update", "cancel"):
        if who != prod:
            return False, f"only the producer ({prod}) may {k} the task", None, {}
        if k == "cancel":
            if st in TERMINAL:
                return False, f"task is {st}", None, {}
            claimant = t.get("claimed_by")
            t["status"] = "cancelled"
            return True, "", t, _open_audience(t, (claimant,)) if claimant is None else _direct(claimant, t.get("recipient"))
        if st != "offered":
            return False, f"update only while offered (task is {st}); cancel and offer a new task with supersedes=", None, {}
        ch = ev.get("changes") or {}
        if "recipient" in ch:
            t["recipient"] = ch["recipient"]
        if "required_capabilities" in ch:
            t["required_capabilities"] = sorted(ch["required_capabilities"] or [])
        if "payload" in ch:
            t["payload_json"] = json.dumps(ch["payload"] or {}, sort_keys=True, default=str)
        if "expires_in_s" in ch:
            t["expires_at"] = (now + float(ch["expires_in_s"])) if ch["expires_in_s"] else None
        t["version"] = int(t.get("version") or 0) + 1
        t["rejected_by"] = []                                   # the producer changed the offer: rejecters may reconsider
        return True, "", t, _open_audience(t)
    if k == "claim":
        if st != "offered":
            if st in ACTIVE and t.get("claimed_by") == who:
                return False, "already_claimed", None, {}
            return False, f"task is {st}" + (f" by {t.get('claimed_by')}" if st in ACTIVE else ""), None, {}
        ok, why = _eligible(t, who, ev.get("capabilities") or [])
        if not ok:
            return False, why, None, {}
        if who in t["rejected_by"]:
            return False, "you rejected this offer (wait for a producer update)", None, {}
        t["version"] = int(t.get("version") or 0) + 1
        t.update(status="claimed", claimed_by=who, claim_token=f"{t['id']}#{t['version']}", lease_until=now + float(ev.get("lease_s") or 60.0),
                 claimed_at=now)
        return True, "", t, _direct(prod)
    if k == "reject":
        if st == "offered":
            ok, why = _eligible(t, who, ev.get("capabilities") or [])
            if not ok and t.get("recipient") != who:
                return False, why, None, {}
        elif st in ACTIVE:
            if t.get("claimed_by") != who or ev.get("token") != t.get("claim_token"):
                return False, "only the current claimant with the current claim token may reject a claimed task", None, {}
        else:
            return False, f"task is {st}", None, {}
        if t.get("recipient") and t["recipient"] == who:
            if st in ACTIVE:
                _reopen(t)
            t["status"] = "rejected"                            # fixed recipient refused: terminal until producer re-offers
            return True, "", t, _direct(prod)
        t["rejected_by"] = sorted(set(t["rejected_by"]) | {who})
        if st in ACTIVE:
            _reopen(t)
            return True, "", t, _open_audience(t, (prod,))     # back on offer for other capable robots
        return True, "", t, _direct(prod)
    # claimant-only kinds
    if t.get("claimed_by") != who or not ev.get("token") or ev["token"] != t.get("claim_token"):
        return False, "only the current claimant with the current claim token may do this (stale or foreign token)", None, {}
    lease = float(ev.get("lease_s") or 60.0)
    if k == "accept":
        if st != "claimed":
            return False, f"accept only from claimed (task is {st})", None, {}
        if not ev.get("payload"):
            return False, "accept must carry the preconditions the claimant verified (payload)", None, {}
        t.update(status="accepted", accepted_by=who, lease_until=now + lease)
    elif k == "progress":
        if st not in ("accepted", "in_progress"):
            return False, f"progress only after accept (task is {st})", None, {}
        t.update(status="in_progress", lease_until=now + lease)
    elif k in ("complete", "fail"):
        if st not in ("accepted", "in_progress"):
            return False, f"{k} only after accept (task is {st})", None, {}
        if k == "complete" and not ev.get("evidence"):
            return False, "complete requires evidence (memory fact / observation ids)", None, {}
        t.update(status="completed" if k == "complete" else "failed", lease_until=None)
    elif k == "release":
        if st not in ACTIVE:
            return False, f"task is {st}", None, {}
        _reopen(t)
        return True, "", t, _open_audience(t, (prod,))
    return True, "", t, _direct(prod)


def _text(ev: Dict[str, Any], t: Dict[str, Any]) -> str:
    bits = [f"{ev['producer']} {ev['kind']} task {ev['task_id']} ({t.get('task_kind')})", f"status {t.get('status')}"]
    if ev.get("reason"):
        bits.append(f"reason: {ev['reason']}")
    if ev.get("refs"):
        bits.append("about " + ", ".join(ev["refs"]))
    return "; ".join(bits)


def _record(ev, t, aud, seq, now) -> Dict[str, Any]:
    body = ev.get("payload") if ev.get("payload") is not None else ev.get("changes") or ev.get("outcome") or {}
    return {"id": ev["id"], "task_id": ev["task_id"], "kind": ev["kind"], "producer": ev["producer"], "stamp": float(now), "seq": int(seq),
            "client_stamp": ev.get("client_stamp"), "task_kind": t.get("task_kind"), "status_after": t.get("status"),
            "version_after": t.get("version"), "created_by": t.get("created_by"), "recipient": t.get("recipient"),
            "required_capabilities": list(t.get("required_capabilities") or []),
            "token": t.get("claim_token") if ev["kind"] == "claim" else ev.get("token"),
            "payload_json": json.dumps(body, sort_keys=True, default=str), "reason": ev.get("reason") or "",
            "refs": list(ev.get("refs") or []), "evidence": [str(x) for x in ev.get("evidence") or []], "causes": list(ev.get("causes") or []),
            "expired_claim_of": ev.get("expired_claim_of"), "to_agents": list(aud.get("to_agents") or []),
            "broadcast": bool(aud.get("broadcast")), "to_capabilities": list(aud.get("to_capabilities") or []), "text": _text(ev, t)}


def _notice_record(ev: Dict[str, Any], task: Optional[Dict[str, Any]], seq: int, now: float) -> Dict[str, Any]:
    """A notification event (cup_ready, delivered, ...): stored and delivered like task events, changes no task state."""
    if ev.get("recipient"):
        aud = {"to_agents": [ev["recipient"]], "broadcast": False, "to_capabilities": []}
    else:
        aud = {"to_agents": [], "broadcast": True, "to_capabilities": list(ev.get("required_capabilities") or [])}
    t = dict(task or {}); t.setdefault("task_kind", None)
    rec = _record(ev, t, aud, seq, now)
    rec.update(notice=True, status_after=(task or {}).get("status"), created_by=(task or {}).get("created_by"),
               recipient=ev.get("recipient"), required_capabilities=list(ev.get("required_capabilities") or []), token=None)
    rec["text"] = f"{ev['producer']} {ev['kind']}" + (f" (task {ev['task_id']})" if ev.get("task_id") else "") + \
                  (" about " + ", ".join(ev["refs"]) if ev.get("refs") else "")
    return rec


def _public_event(e: Dict[str, Any]) -> Dict[str, Any]:
    d = {k: v for k, v in e.items() if k not in ("result", "result_json", "ns")}
    d["payload"] = json.loads(d.pop("payload_json", None) or "{}")
    return d


def _snapshot(t: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not t or not t.get("status"):
        return None
    d = {k: t.get(k) for k in TASK_FIELDS if k != "payload_json"}
    d["id"] = t["id"]; d["payload"] = json.loads(t.get("payload_json") or "{}")
    d["required_capabilities"] = list(d.get("required_capabilities") or []); d["rejected_by"] = list(d.get("rejected_by") or [])
    return d


def _relevant(e: Dict[str, Any], t: Dict[str, Any], agent: str, caps: Sequence[str]) -> bool:
    if e.get("created_by") == agent or agent in e["to_agents"]:
        return True
    return bool(e["broadcast"] and _caps_ok(e["to_capabilities"], caps) and agent not in (t.get("rejected_by") or []))


# ---------------------------------------------------------------- backends
class _MemBackend:
    """In-process backend, identical semantics, thread-safe (one lock). `clock` stands in for database time."""

    def __init__(self, clock: Callable[[], float]):
        self.clock = clock
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self.events: Dict[str, Dict[str, Any]] = {}
        self.seq = 0
        self.lock = threading.RLock()

    def _write(self, ev, t, aud, now):
        self.seq += 1
        rec = _record(ev, t, aud, self.seq, now)
        res = {"accepted": True, "event_id": ev["id"], "seq": self.seq, "task": _snapshot(t), "token": t.get("claim_token")}
        rec["result"] = res
        self.events[ev["id"]] = rec
        self.tasks[t["id"]] = t
        return dict(res)

    def _apply_system(self, task, now):
        pre = system_due(task, now)
        if pre is None or pre["id"] in self.events:
            return task
        ok, _, t, aud = decide(task, pre, now)
        if not ok:
            return task
        self._write(pre, t, aud, now)
        return t

    def submit(self, ev):
        with self.lock:
            now = self.clock()
            if ev["id"] in self.events:
                return dict(self.events[ev["id"]]["result"], duplicate=True)
            task = self._apply_system(self.tasks.get(ev["task_id"]), now)
            ok, why, t, aud = decide(task, ev, now)
            if not ok:
                return {"accepted": False, "reason": why, "task": _snapshot(task),
                        "token": (task or {}).get("claim_token") if why == "already_claimed" else None}
            if ev["kind"] == "offer" and ev.get("supersedes") and ev["supersedes"] not in self.tasks:
                return {"accepted": False, "reason": f"superseded task {ev['supersedes']!r} does not exist", "task": None, "token": None}
            return self._write(ev, t, aud, now)

    def publish(self, ev):
        with self.lock:
            now = self.clock()
            if ev["id"] in self.events:
                return dict(self.events[ev["id"]]["result"], duplicate=True)
            task = self.tasks.get(ev["task_id"]) if ev.get("task_id") else None
            if ev.get("task_id") and task is None:
                return {"accepted": False, "reason": f"unknown task {ev['task_id']!r}"}
            self.seq += 1
            rec = _notice_record(ev, task, self.seq, now)
            res = {"accepted": True, "event_id": ev["id"], "seq": self.seq, "task": _snapshot(task), "token": None}
            rec["result"] = res
            self.events[ev["id"]] = rec
            return dict(res)

    def sweep(self, task_id=None):
        with self.lock:
            now = self.clock()
            for tid in ([task_id] if task_id else list(self.tasks)):
                if tid in self.tasks:
                    self._apply_system(self.tasks[tid], now)

    def poll(self, agent, caps, after, limit, include_all):
        with self.lock:
            out = [e for e in sorted(self.events.values(), key=lambda e: e["seq"]) if e["seq"] > after and
                   (include_all or _relevant(e, self.tasks.get(e.get("task_id"), {}) or {}, agent, caps))]
            return [_public_event(e) for e in out[:limit]]

    def task(self, tid):
        with self.lock:
            return _snapshot(self.tasks.get(tid))

    def history(self, tid):
        with self.lock:
            return [_public_event(e) for e in sorted(self.events.values(), key=lambda e: e["seq"]) if e["task_id"] == tid]

    def all_tasks(self):
        with self.lock:
            return [_snapshot(t) for t in self.tasks.values()]

    def now(self):
        return self.clock()


class _Neo4jBackend:
    """Shared Neo4j backend. Time = Neo4j timestamp() read inside each transaction (robot clocks never decide leases)."""

    def __init__(self, store, ns):
        self.store, self.ns = store, ns
        store.ensure_schema()

    def _write_event(self, tx, ev, t, aud, now):
        ns = self.ns
        seq = tx.run("MERGE (c:EventCounter {ns:$ns}) SET c.n = coalesce(c.n, 0) + 1 RETURN c.n AS n", ns=ns).single()["n"]
        rec = _record(ev, t, aud, seq, now)
        res = {"accepted": True, "event_id": ev["id"], "seq": seq, "task": _snapshot(t), "token": t.get("claim_token")}
        rec["result_json"] = json.dumps(res, sort_keys=True, default=str)
        props = {k: t.get(k) for k in TASK_FIELDS}
        tx.run("MATCH (t:LedgerTask {ns:$ns, id:$tid}) SET t += $p CREATE (e:TaskEvent) SET e = $e, e.ns = $ns CREATE (t)-[:HAS_EVENT]->(e)",
               ns=ns, tid=t["id"], p=props, e={k: v for k, v in rec.items() if v is not None})
        if rec["causes"]:
            tx.run("MATCH (e:TaskEvent {ns:$ns, id:$id}) UNWIND $c AS c MATCH (p:TaskEvent {ns:$ns, id:c}) MERGE (e)-[:CAUSED_BY]->(p)",
                   ns=ns, id=ev["id"], c=rec["causes"])
        if rec["refs"]:
            tx.run("MATCH (e:TaskEvent {ns:$ns, id:$id}) UNWIND $refs AS r MATCH (x:Entity {ns:$ns, id:r}) MERGE (e)-[:ABOUT]->(x)",
                   ns=ns, id=ev["id"], refs=rec["refs"])
        if ev["kind"] == "offer" and ev.get("supersedes"):
            tx.run("MATCH (t:LedgerTask {ns:$ns, id:$a}), (o:LedgerTask {ns:$ns, id:$b}) MERGE (t)-[:SUPERSEDES]->(o)", ns=ns, a=t["id"], b=ev["supersedes"])
        return res

    @staticmethod
    def _task_of(row, tid):
        if row is None or not row["t"].get("status"):
            return None
        t = {k: row["t"].get(k) for k in TASK_FIELDS}; t["id"] = tid
        return t

    def _lock(self, tx, tid, create=False):
        q = "MERGE" if create else "MATCH"
        return tx.run(f"{q} (t:LedgerTask {{ns:$ns, id:$id}}) SET t._lock = coalesce(t._lock, 0) + 1 RETURN t{{.*}} AS t", ns=self.ns, id=tid).single()

    def _apply_system(self, tx, task, now):
        pre = system_due(task, now)
        if pre is None or tx.run("MATCH (e:TaskEvent {ns:$ns, id:$id}) RETURN 1 AS x", ns=self.ns, id=pre["id"]).single() is not None:
            return task
        ok, _, t, aud = decide(task, pre, now)
        if not ok:
            return task
        self._write_event(tx, pre, t, aud, now)
        return t

    def submit(self, ev):
        ns = self.ns

        def tx_fn(tx):
            now = tx.run("RETURN timestamp() AS t").single()["t"] / 1000.0
            row = self._lock(tx, ev["task_id"], create=ev["kind"] == "offer")
            dup = tx.run("MATCH (e:TaskEvent {ns:$ns, id:$id}) RETURN e.result_json AS r", ns=ns, id=ev["id"]).single()
            if dup is not None:
                return dict(json.loads(dup["r"]), duplicate=True)
            task = self._apply_system(tx, self._task_of(row, ev["task_id"]), now)
            ok, why, t, aud = decide(task, ev, now)
            if ok and ev["kind"] == "offer" and ev.get("supersedes"):
                if tx.run("MATCH (o:LedgerTask {ns:$ns, id:$id}) WHERE o.status IS NOT NULL RETURN 1 AS x", ns=ns, id=ev["supersedes"]).single() is None:
                    ok, why = False, f"superseded task {ev['supersedes']!r} does not exist"
            if not ok:
                if ev["kind"] == "offer" and task is None:      # remove the empty node the MERGE created
                    tx.run("MATCH (t:LedgerTask {ns:$ns, id:$id}) WHERE t.status IS NULL AND NOT (t)--() DELETE t", ns=ns, id=ev["task_id"])
                return {"accepted": False, "reason": why, "task": _snapshot(task),
                        "token": (task or {}).get("claim_token") if why == "already_claimed" else None}
            return self._write_event(tx, ev, t, aud, now)

        return self.store._write(tx_fn)

    def publish(self, ev):
        ns = self.ns

        def tx_fn(tx):
            now = tx.run("RETURN timestamp() AS t").single()["t"] / 1000.0
            row = self._lock(tx, ev["task_id"]) if ev.get("task_id") else None
            dup = tx.run("MATCH (e:TaskEvent {ns:$ns, id:$id}) RETURN e.result_json AS r", ns=ns, id=ev["id"]).single()
            if dup is not None:
                return dict(json.loads(dup["r"]), duplicate=True)
            task = self._task_of(row, ev["task_id"]) if ev.get("task_id") else None
            if ev.get("task_id") and task is None:
                return {"accepted": False, "reason": f"unknown task {ev['task_id']!r}"}
            seq = tx.run("MERGE (c:EventCounter {ns:$ns}) SET c.n = coalesce(c.n, 0) + 1 RETURN c.n AS n", ns=ns).single()["n"]
            rec = _notice_record(ev, task, seq, now)
            res = {"accepted": True, "event_id": ev["id"], "seq": seq, "task": _snapshot(task), "token": None}
            rec["result_json"] = json.dumps(res, sort_keys=True, default=str)
            tx.run("CREATE (e:TaskEvent) SET e = $e, e.ns = $ns", ns=ns, e={k: v for k, v in rec.items() if v is not None})
            if task is not None:
                tx.run("MATCH (t:LedgerTask {ns:$ns, id:$tid}), (e:TaskEvent {ns:$ns, id:$id}) CREATE (t)-[:HAS_EVENT]->(e)",
                       ns=ns, tid=ev["task_id"], id=ev["id"])
            if rec["causes"]:
                tx.run("MATCH (e:TaskEvent {ns:$ns, id:$id}) UNWIND $c AS c MATCH (p:TaskEvent {ns:$ns, id:c}) MERGE (e)-[:CAUSED_BY]->(p)",
                       ns=ns, id=ev["id"], c=rec["causes"])
            if rec["refs"]:
                tx.run("MATCH (e:TaskEvent {ns:$ns, id:$id}) UNWIND $refs AS r MATCH (x:Entity {ns:$ns, id:r}) MERGE (e)-[:ABOUT]->(x)",
                       ns=ns, id=ev["id"], refs=rec["refs"])
            return res

        return self.store._write(tx_fn)

    def sweep(self, task_id=None):
        if task_id:
            ids = [task_id]
        else:
            ids = [r["id"] for r in self.store.run(
                "MATCH (t:LedgerTask {ns:$ns}) WHERE (t.status IN $active AND t.lease_until < timestamp() / 1000.0) OR "
                "(t.status = 'offered' AND t.expires_at IS NOT NULL AND t.expires_at < timestamp() / 1000.0) RETURN t.id AS id",
                ns=self.ns, active=list(ACTIVE))]
        for tid in ids:
            def tx_fn(tx, tid=tid):
                now = tx.run("RETURN timestamp() AS t").single()["t"] / 1000.0
                row = self._lock(tx, tid)
                self._apply_system(tx, self._task_of(row, tid), now)
            self.store._write(tx_fn)

    def poll(self, agent, caps, after, limit, include_all):
        rows = self.store.run(
            "MATCH (e:TaskEvent {ns:$ns}) WHERE e.seq > $after OPTIONAL MATCH (t:LedgerTask {ns:$ns, id:e.task_id}) WITH e, t "
            "WHERE $all OR e.created_by = $agent OR $agent IN e.to_agents "
            "OR (e.broadcast AND all(c IN e.to_capabilities WHERE c IN $caps) AND NOT $agent IN coalesce(t.rejected_by, [])) "
            "RETURN e{.*} AS e ORDER BY e.seq LIMIT $lim",
            ns=self.ns, after=int(after), all=bool(include_all), agent=agent, caps=list(caps or []), lim=int(limit))
        out = []
        for r in rows:
            e = r["e"]
            for f in ("to_agents", "to_capabilities", "refs", "evidence", "causes", "required_capabilities"):
                e[f] = list(e.get(f) or [])
            out.append(_public_event(e))
        return out

    def task(self, tid):
        r = self.store.run("MATCH (t:LedgerTask {ns:$ns, id:$id}) RETURN t{.*} AS t", ns=self.ns, id=tid)
        return _snapshot(self._task_of(r[0], tid)) if r else None

    def history(self, tid):
        return [_public_event(r["e"]) for r in self.store.run("MATCH (e:TaskEvent {ns:$ns, task_id:$id}) RETURN e{.*} AS e ORDER BY e.seq",
                                                              ns=self.ns, id=tid)]

    def all_tasks(self):
        return [_snapshot(self._task_of(r, r["t"]["id"])) for r in
                self.store.run("MATCH (t:LedgerTask {ns:$ns}) WHERE t.status IS NOT NULL RETURN t{.*} AS t ORDER BY t.id", ns=self.ns)]

    def now(self):
        return self.store.run("RETURN timestamp() AS t")[0]["t"] / 1000.0


# ---------------------------------------------------------------- public API
class EventLog:
    """Shared task-event memory. store=None: in-process backend (tests, single process; `clock` = its time source).
    store=Neo4jStore: namespace `namespace` of the shared graph (same namespace as the SharedCanvas so events can
    reference canvas entities); time comes from the database.

    validator(task_kind, payload, refs) -> None | reason: optional hook (the architecture workstream passes its
    crossbot.handover/v1 envelope check) run before offer/update; a reason refuses the event. refs must be entity /
    region ids that exist in memory (checked when the namespace is known), never copied state.
    notifier(ns, seq, info) is a best-effort wake-up hint only (integration wires it to a ROS topic)."""

    def __init__(self, store=None, namespace: str = "shared", validator: Optional[Callable[[str, Dict[str, Any], Sequence[str]], Optional[str]]] = None,
                 notifier: Optional[Callable[[str, int, Dict[str, Any]], None]] = None,
                 entity_exists: Optional[Callable[[str], bool]] = None, clock: Callable[[], float] = time.time):
        self.ns, self.validator, self.notifier = namespace, validator, notifier
        self.b = _MemBackend(clock) if store is None else _Neo4jBackend(store, namespace)
        if entity_exists is None and store is not None:
            entity_exists = lambda eid: bool(store.run("MATCH (e:Entity {ns:$ns, id:$id}) RETURN 1 AS x LIMIT 1", ns=namespace, id=eid))
        self.entity_exists = entity_exists

    def now(self) -> float:
        """Authoritative time (database time on Neo4j)."""
        return self.b.now()

    def _check(self, task_kind: str, payload: Dict[str, Any], refs: Sequence[str]) -> Optional[str]:
        if len(json.dumps(payload or {}, default=str)) > MAX_PAYLOAD_BYTES:
            return f"payload larger than {MAX_PAYLOAD_BYTES} bytes: reference memory entities instead of copying state"
        for r in refs or []:
            if not isinstance(r, str):
                return "refs must be entity / region ids"
            if self.entity_exists is not None and not self.entity_exists(r):
                return f"ref {r!r} is not an entity in memory namespace {self.ns}"
        if self.validator is not None:
            return self.validator(task_kind, payload or {}, list(refs or []))
        return None

    def _submit(self, ev: Dict[str, Any]) -> Dict[str, Any]:
        ev.setdefault("client_stamp", time.time())
        res = self.b.submit(ev)
        if not res.get("accepted"):
            if res.get("reason") == "already_claimed":          # restart recovery: not an error, returns the current token
                return dict(res, accepted=True, already=True)
            raise TransitionRefused(res.get("reason", "refused"), res.get("task"), ev["id"])
        if res.get("accepted") and not res.get("duplicate") and self.notifier is not None:
            try:
                self.notifier(self.ns, res["seq"], {"event_id": ev["id"], "task_id": ev["task_id"], "kind": ev["kind"]})
            except Exception:
                pass                                   # wake-up hint only; consumers reconcile from the stored events
        return res

    # ---- producer side ----
    def offer(self, task_id: str, task_kind: str, producer: str, payload: Optional[Dict[str, Any]] = None, recipient: Optional[str] = None,
              required_capabilities: Sequence[str] = (), refs: Sequence[str] = (), evidence: Sequence[str] = (), causes: Sequence[str] = (),
              goal: Optional[str] = None, expires_in_s: Optional[float] = None, supersedes: Optional[str] = None,
              event_id: Optional[str] = None) -> Dict[str, Any]:
        err = self._check(task_kind, payload or {}, refs)
        if err:
            raise TransitionRefused(err)
        return self._submit({"id": event_id or make_event_id(task_id, "offer"), "task_id": task_id, "kind": "offer", "producer": producer,
                             "task_kind": task_kind, "payload": payload or {}, "recipient": recipient,
                             "required_capabilities": list(required_capabilities), "refs": list(refs), "evidence": list(evidence),
                             "causes": list(causes), "goal": goal, "expires_in_s": expires_in_s, "supersedes": supersedes})

    def update(self, task_id: str, producer: str, refs: Sequence[str] = (), event_id: Optional[str] = None, **changes) -> Dict[str, Any]:
        """Producer edit while offered (payload / recipient / required_capabilities / expires_in_s); bumps version."""
        allowed = {k: v for k, v in changes.items() if k in ("payload", "recipient", "required_capabilities", "expires_in_s")}
        t = self.get(task_id)
        if "payload" in allowed:
            err = self._check((t or {}).get("task_kind", ""), allowed["payload"] or {}, refs)
            if err:
                raise TransitionRefused(err, t)
        return self._submit({"id": event_id or make_event_id(task_id, "update", (t or {}).get("version")), "task_id": task_id, "kind": "update",
                             "producer": producer, "changes": allowed, "refs": list(refs)})

    def cancel(self, task_id: str, producer: str, reason: str = "", event_id: Optional[str] = None):
        return self._submit({"id": event_id or make_event_id(task_id, "cancel"), "task_id": task_id, "kind": "cancel", "producer": producer,
                             "reason": reason})

    def publish(self, kind: str, producer: str, refs: Sequence[str] = (), evidence: Sequence[str] = (), causes: Sequence[str] = (),
                payload: Optional[Dict[str, Any]] = None, event_id: Optional[str] = None, task_id: Optional[str] = None,
                recipient: Optional[str] = None, required_capabilities: Sequence[str] = ()) -> Dict[str, Any]:
        """Notification event without a claimable task (cup_ready, tray_ready, delivered, reject notices): stored as a
        :TaskEvent with the same seq, idempotent on event_id, visible in poll (to `recipient`, or broadcast to robots
        with `required_capabilities`, empty = everyone, plus the producer of the linked task). task_id links it to a
        related task without changing that task's state. Pass a deterministic event_id for idempotent re-publishing."""
        if kind in KINDS:
            raise TransitionRefused(f"{kind!r} is a handover transition; use the matching method")
        for r in refs or []:
            if self.entity_exists is not None and not self.entity_exists(r):
                raise TransitionRefused(f"ref {r!r} is not an entity in memory namespace {self.ns}")
        if len(json.dumps(payload or {}, default=str)) > MAX_PAYLOAD_BYTES:
            raise TransitionRefused(f"payload larger than {MAX_PAYLOAD_BYTES} bytes: reference memory entities instead of copying state")
        e = {"id": event_id or make_event_id("notice", kind, producer, task_id, time.time_ns()), "task_id": task_id, "kind": kind,
             "producer": producer, "refs": list(refs), "evidence": list(evidence), "causes": list(causes), "payload": payload or {},
             "recipient": recipient, "required_capabilities": list(required_capabilities), "client_stamp": time.time()}
        res = self.b.publish(e)
        if not res.get("accepted"):
            raise TransitionRefused(res.get("reason", "refused"), None, e["id"])
        if not res.get("duplicate") and self.notifier is not None:
            try:
                self.notifier(self.ns, res["seq"], {"event_id": e["id"], "task_id": task_id, "kind": kind})
            except Exception:
                pass
        return res

    # ---- recipient side ----
    def claim(self, task_id: str, agent: str, capabilities: Sequence[str], lease_s: float = 60.0, event_id: Optional[str] = None) -> Dict[str, Any]:
        """Atomic; exactly one claimant. accepted=True carries the fencing `token`. reason 'already_claimed' returns the
        agent's current token (safe after a restart). Capabilities are checked as defense in depth; the robot's own
        resume-based check before claiming is authoritative."""
        t = self.get(task_id)
        return self._submit({"id": event_id or make_event_id(task_id, "claim", agent, (t or {}).get("version")), "task_id": task_id, "kind": "claim",
                             "producer": agent, "capabilities": list(capabilities), "lease_s": lease_s})

    def accept(self, task_id: str, agent: str, token: str, payload: Dict[str, Any], lease_s: float = 60.0, event_id: Optional[str] = None):
        """Claimant re-verified the preconditions from memory, e.g. {preconditions_checked: [{atom, fact_ids, age_s}],
        checked_at}; persisted on the accepted event. Required after a lease takeover as after a fresh claim."""
        return self._submit({"id": event_id or make_event_id(task_id, "accept", token), "task_id": task_id, "kind": "accept", "producer": agent,
                             "token": token, "payload": payload, "lease_s": lease_s})

    def ack(self, task_id: str, agent: str, token: str, payload: Optional[Dict[str, Any]] = None, lease_s: float = 60.0,
            event_id: Optional[str] = None):
        """Alias of accept(); payload (the verified preconditions) is required by the store."""
        return self.accept(task_id, agent, token, payload or {}, lease_s=lease_s, event_id=event_id)

    def progress(self, task_id: str, agent: str, token: str, note: str = "", evidence: Sequence[str] = (), lease_s: float = 60.0,
                 payload: Optional[Dict[str, Any]] = None, event_id: Optional[str] = None):
        return self._submit({"id": event_id or make_event_id(task_id, "progress", token, time.time_ns()), "task_id": task_id, "kind": "progress",
                             "producer": agent, "token": token, "reason": note, "evidence": list(evidence), "lease_s": lease_s,
                             "payload": payload})

    def complete(self, task_id: str, agent: str, token: str, outcome: Optional[Dict[str, Any]] = None, evidence: Sequence[str] = (),
                 refs: Sequence[str] = (), event_id: Optional[str] = None):
        """Requires non-empty evidence (memory fact / observation ids), like the ledger's done_verified."""
        return self._submit({"id": event_id or make_event_id(task_id, "complete", token), "task_id": task_id, "kind": "complete", "producer": agent,
                             "token": token, "payload": outcome or {}, "evidence": list(evidence or []), "refs": list(refs)})

    def fail(self, task_id: str, agent: str, token: str, reason: str, evidence: Sequence[str] = (), event_id: Optional[str] = None):
        return self._submit({"id": event_id or make_event_id(task_id, "fail", token), "task_id": task_id, "kind": "fail", "producer": agent,
                             "token": token, "reason": reason, "evidence": list(evidence)})

    def release(self, task_id: str, agent: str, token: str, reason: str = "", event_id: Optional[str] = None):
        return self._submit({"id": event_id or make_event_id(task_id, "release", token), "task_id": task_id, "kind": "release", "producer": agent,
                             "token": token, "reason": reason})

    def reject(self, task_id: str, agent: str, reason: str, token: Optional[str] = None, capabilities: Sequence[str] = (),
               evidence: Sequence[str] = (), event_id: Optional[str] = None):
        """Explicit refusal (unsafe / stale prerequisites). Fixed recipient -> rejected; capability-addressed -> stays or
        goes back on offer for other robots, never re-offered to `agent`. Pass `token` when rejecting a task you claimed."""
        t = self.get(task_id)
        return self._submit({"id": event_id or make_event_id(task_id, "reject", agent, (t or {}).get("version")), "task_id": task_id, "kind": "reject",
                             "producer": agent, "reason": reason, "token": token, "capabilities": list(capabilities), "evidence": list(evidence)})

    # ---- reading ----
    def sweep(self, task_id: Optional[str] = None):
        """Materialise due system events (lease_expired, expire) at database time. Idempotent; any process may run it."""
        self.b.sweep(task_id)

    def poll(self, agent: str, capabilities: Sequence[str] = (), after_seq: int = 0, limit: int = 100, include_all: bool = False) -> List[Dict[str, Any]]:
        """Events after `after_seq` relevant to `agent`, in seq order: addressed to it, events on tasks it produced, and
        offers broadcast to capabilities it has (except tasks it rejected). Runs sweep() first."""
        self.sweep()
        return self.b.poll(agent, list(capabilities), int(after_seq), int(limit), include_all)

    def get(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Snapshot for restart recovery: status, recipient, required_capabilities, claimed_by, claim_token, lease_until,
        version, rejected_by, payload, created_by, expires_at, ... (due system events applied first)."""
        self.sweep(task_id)
        return self.b.task(task_id)

    get_task = get

    def tasks(self, agent: Optional[str] = None, statuses: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
        """Snapshots; agent filters to tasks it produced, claimed or is the recipient of."""
        self.sweep()
        out = [t for t in self.b.all_tasks() if t]
        if statuses is not None:
            out = [t for t in out if t["status"] in statuses]
        if agent is not None:
            out = [t for t in out if agent in (t.get("created_by"), t.get("claimed_by"), t.get("recipient"))]
        return sorted(out, key=lambda t: t["id"])

    def history(self, task_id: str) -> List[Dict[str, Any]]:
        return self.b.history(task_id)


# ---------------------------------------------------------------- robot-local consumption
class LocalCursor:
    """Robot-LOCAL delivery state (never stored in shared memory): highest processed seq plus recently processed event
    ids for idempotent processing. Written atomically (temp file + fsync + rename)."""

    def __init__(self, path: str, keep: int = 5000):
        self.path, self.keep = os.path.expanduser(path), keep
        self.after_seq, self.processed = 0, []
        if os.path.exists(self.path):
            with open(self.path) as f:
                d = json.load(f)
            self.after_seq, self.processed = int(d.get("after_seq", 0)), list(d.get("processed", []))
        self._set = set(self.processed)

    def seen(self, eid: str) -> bool:
        return eid in self._set

    def mark(self, ev: Dict[str, Any]):
        if ev["id"] not in self._set:
            self.processed.append(ev["id"]); self._set.add(ev["id"])
            if len(self.processed) > self.keep:
                drop = self.processed[:-self.keep]; self.processed = self.processed[-self.keep:]; self._set.difference_update(drop)
        self.after_seq = max(self.after_seq, int(ev["seq"]))
        d = os.path.dirname(self.path) or "."
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".cursor.")
        with os.fdopen(fd, "w") as f:
            json.dump({"after_seq": self.after_seq, "processed": self.processed}, f)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, self.path)


class EventConsumer:
    """At-least-once, in-order, idempotent delivery of relevant events to one robot's agent. handler(event, snapshot)
    is the robot's own decision logic and must verify prerequisites from memory itself. An event is marked processed
    only after the handler returns, so a crash re-delivers it (dedupe + idempotent claims make that safe)."""

    def __init__(self, log: EventLog, agent: str, capabilities: Sequence[str], cursor: LocalCursor,
                 handler: Callable[[Dict[str, Any], Optional[Dict[str, Any]]], Any]):
        self.log, self.agent, self.caps, self.cursor, self.handler = log, agent, list(capabilities), cursor, handler
        self.wake = threading.Event()

    def notify(self, *_):
        self.wake.set()

    def run_once(self, limit: int = 100) -> int:
        n = 0
        for ev in self.log.poll(self.agent, self.caps, self.cursor.after_seq, limit):
            if not self.cursor.seen(ev["id"]):
                self.handler(ev, self.log.get(ev["task_id"]))
                n += 1
            self.cursor.mark(ev)
        return n

    def wait_and_run(self, timeout_s: float = 1.0, limit: int = 100) -> int:
        """Block until a wake-up hint or the timeout (polling fallback), then process."""
        self.wake.wait(timeout_s); self.wake.clear()
        return self.run_once(limit)
