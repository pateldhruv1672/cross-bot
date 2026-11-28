"""Served memory (Dhruv 2026-11-28 00:00, record fullCafeTrial/dhruvDirective2015/servedMemoryDirective0000).

A customer counts as served only when shared Neo4j memory holds a served(<customer>, <delivery task id>) fact that a robot
wrote after a sensor-verified delivery to that customer's table. Arrival is metadata, not eligibility: any present seated
customer without such a fact for the current visit is not served. Never written after an offer, a claim or a brew.

  * record_if_delivered(ctx, state): called by the team that completes a task whose params name a person and whose env binds
    the person's table (the delivering robot, e.g. the G1 on deliver_tray). It reuses the executor's own verified result:
    the last successful executed step of this task that placed something on that table, with the executor's release
    measurements (measured.support: hands off, support force matches the tray weight, from a contact report or net contact;
    or measured.delivery_verified). No verification, no fact.
  * served_status(ctx, visits): direct Neo4j read for each customer. A failed read (or no Neo4j store) is UNKNOWN, never
    'not served'. A served fact counts for the current visit when its delivery time is at or after the visit start.
  * active_orders(ctx): EventLog tasks naming a person that are not finished; an active order suppresses a duplicate offer.
"""
from __future__ import annotations
import json
import time
from typing import Any, Dict, List, Optional

SERVED = "served"
FINISHED = {"completed", "failed", "cancelled", "expired", "rejected"}


def delivery_verification(rec: Dict[str, Any]) -> Optional[str]:
    """The executor's own release evidence for one executed step, or None. Contract: measured.delivery_verified is True, or
    measured.support has hands_off and supported true from a measured source (G1 cafe controller _place_done)."""
    if not rec or not rec.get("success"):
        return None
    m = rec.get("measured") or {}
    if not isinstance(m, dict):
        return None
    if m.get("delivery_verified") is True:
        return "executor reported delivery_verified"
    sc = m.get("support") or {}
    if isinstance(sc, dict) and sc.get("hands_off") is True and sc.get("supported") is True and sc.get("source") not in (None, "", "missing"):
        return (f"release measured by {sc.get('source')}: support {sc.get('support_N')} N for tray weight {sc.get('tray_weight_N')} N, "
                f"hands off" + (", tray at rest" if m.get("stable") else ""))
    return None


def _fact_parts(f: Dict[str, Any]):
    return (f.get("subject", f.get("s")), f.get("predicate", f.get("p")), f.get("obj", f.get("o")))


def record_if_delivered(ctx, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    t = state.get("task") or {}
    env = t.get("env") or {}
    params = ((t.get("payload") or {}).get("params") or {})
    person, table = env.get("person") or params.get("person"), env.get("table")
    if not person or not table:
        return None                                  # not a delivery to a person's table
    n_exec = len([h for h in state.get("history") or [] if h.get("executed")])
    recs = [c for c in (getattr(ctx.body, "calls", None) or []) if c.get("op") == "execute"][-max(1, n_exec):] if n_exec else []
    placed = [r for r in recs if r.get("success") and any(p == "on" and o == table for (_, p, o) in map(_fact_parts, r.get("facts_seen") or []))]
    if not placed:
        ctx.journal("served_not_recorded", task=t.get("task_id"), person=person, table=table,
                    reason=f"no successful executed step of this task placed anything on {table}")
        return None
    rec = placed[-1]
    ver = delivery_verification(rec)
    if not ver:
        ctx.journal("served_not_recorded", task=t.get("task_id"), person=person, table=table,
                    reason="the placing step carries no verified release measurement (measured.support / delivery_verified)")
        return None
    sit = None
    try:
        sit = next((f for f in ctx.mem().facts.values() if f.predicate == "sitting_at" and f.subject == person and f.obj == table
                    and f.valid_to is None), None)
    except Exception:
        pass
    now = ctx.clock()
    ev = [f"delivery_task:{t.get('task_id')}", f"task_kind:{t.get('kind')}", f"table:{table}", f"delivered_by:{ctx.robot}",
          f"verification:{ver}", f"delivered_t:{now:.3f}"]
    if sit is not None:
        ev += [f"sitting_at_fact:{sit.id}", f"sitting_since:{float(sit.valid_from):.3f}"]
    shared = getattr(ctx.canvas.g, "store", None) is not None
    try:
        f = ctx.canvas.g.assert_fact(person, SERVED, str(t.get("task_id")), now, observer=ctx.robot, source="interaction", evidence=ev)
    except Exception as e:
        ctx.journal("served_write_failed", task=t.get("task_id"), person=person, error=f"{type(e).__name__}: {str(e)[:200]}")
        return None
    out = {"person": person, "delivery": t.get("task_id"), "table": table, "verification": ver, "fact": getattr(f, "id", None),
           "neo4j": shared}
    ctx.journal("served_recorded", **out)
    return out


def served_status(ctx, visits: Dict[str, float]) -> Dict[str, Any]:
    """{ok, error, by: {customer: {served: bool, records: [...]}}} from a direct read of shared Neo4j memory. visits maps a
    customer id to its visit start (wall time); a served fact counts when delivered at or after it. ok False = unknown."""
    store = getattr(ctx.canvas.g, "store", None)
    if store is None:
        return {"ok": False, "error": "no shared Neo4j store in this run", "by": {}}
    try:
        rows = store.run("MATCH (x:Fact {ns:$ns}) WHERE x.predicate = $p AND x.subject IN $ids AND x.valid_to IS NULL "
                         "RETURN x.subject AS s, x.obj_json AS o, x.valid_from AS t, x.observer AS observer, x.source AS source, "
                         "x.evidence AS evidence", ns=ctx.ns, p=SERVED, ids=sorted(visits))
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}", "by": {}}
    by = {cid: {"served": False, "records": []} for cid in visits}
    for r in rows or []:
        cid = r.get("s")
        if cid not in by:
            continue
        try:
            obj = json.loads(r.get("o") or "null")
        except Exception:
            obj = r.get("o")
        rec = {"delivery": obj, "t": float(r.get("t") or 0.0), "by": r.get("observer"), "source": r.get("source"),
               "verification": next((str(e)[len("verification:"):] for e in (r.get("evidence") or []) if str(e).startswith("verification:")), None)}
        by[cid]["records"].append(rec)
        if rec["t"] >= float(visits.get(cid) or 0.0) - 1.0:
            by[cid]["served"] = True
    return {"ok": True, "error": None, "by": by}


def active_orders(ctx) -> Dict[str, Any]:
    """{ok, error, by: {person: [{kind, task_id, status}]}}: EventLog tasks whose params name a person and are not finished."""
    try:
        tasks = ctx.log.tasks()
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}", "by": {}, "all": {}}
    by, allp = {}, {}
    for t in tasks or []:
        p_ = ((t.get("payload") or {}).get("params") or {}).get("person")
        if not p_:
            continue
        row = {"kind": t.get("kind") or (t.get("payload") or {}).get("kind"), "task_id": t.get("task_id"), "status": t.get("status"),
               "updated_at": t.get("updated_at")}
        allp.setdefault(p_, []).append(row)
        if str(t.get("status") or "").lower() not in FINISHED:
            by.setdefault(p_, []).append(row)
    return {"ok": True, "error": None, "by": by, "all": allp}
