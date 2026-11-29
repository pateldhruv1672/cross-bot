"""Served memory (Dhruv 2026-11-28 00:00, record fullCafeTrial/dhruvDirective2015/servedMemoryDirective0000).

A customer counts as served only when shared Neo4j memory holds a served(<customer>, <delivery task id>) fact that a robot
wrote after a sensor-verified delivery to that customer's table. Arrival is metadata, not eligibility: any present seated
customer without such a fact for the current visit is not served. Never written after an offer, a claim or a brew.

  * record_if_delivered(ctx, state): called by the team that completes a task whose params name a person and whose env binds
    the person's table (the delivering robot, e.g. the G1 on deliver_tray). served needs BOTH, for the SAME order:
      - the measured delivery, with the executor's release measurements (measured.support: hands off, support force matches
        the tray weight, from a contact report or net contact; or measured.delivery_verified), bound to THIS delivery (placement_receipt): a pick of tray O and a place of the same O onto the table among the body
        calls explicitly attributed to this task id (agents.py stamps call['task_id']), timed inside the delivery, and O is the
        tray the order's cup currently stands on; unattributed calls and memory on(tray, table) facts are never used;
      - a current measured coffee fill of the order's cup: the order is the completed serve_coffee task among the delivery's
        causes naming the same person and explicitly the same cup, with valid times; the newest contents(<cup>, *) fact is
        contents(<cup>, coffee), not superseded, asserted inside the order window by the station that executed the order,
        from its depth-camera fill measurement (source 'depth camera into the cup', live provenance), with no later
        contradicting fill_fraction. brewed_with, a press, a profile (or its absence) and tray placement are never fill proof.
    The fill-unverified diagnostic profile (sim-fill-unverified) never writes served. Every refusal journals served_not_recorded
    with this delivery's placement_receipt (task-attributed, measured release, no fill requirement) or placement_receipt_missing.
  * served_status(ctx, visits): direct Neo4j read for each customer. A failed read (or no Neo4j store) is UNKNOWN, never
    'not served'. A served fact counts for the current visit when its delivery time is at or after the visit start.
  * active_orders(ctx): EventLog tasks naming a person that are not finished; an active order suppresses a duplicate offer.
"""
from __future__ import annotations
import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple

SERVED = "served"
FILL_UNVERIFIED_PROFILES = ("sim-fill-unverified",)
FILL_SOURCES = ("depth camera into the cup",)       # tools/datagen/collect.py fill_facts: contents only from a measured fill
FILL_MIN = 0.5                                       # same threshold the station uses for contents(cup, coffee)
ORDER_KINDS = ("serve_coffee",)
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


def trial_profile(ctx) -> Optional[str]:
    """The run's named trial profile (launch.py sets CROSSBOT_TRIAL_PROFILE for every robot process), else the pack's."""
    import os
    p = os.environ.get("CROSSBOT_TRIAL_PROFILE") or getattr(getattr(ctx, "pack", None), "profile", None)
    return str(p) if p else None


def _ts(v) -> Optional[float]:
    """A finite, positive wall-clock timestamp (seconds) or None."""
    try:
        x = float(v)
    except Exception:
        return None
    return x if math.isfinite(x) and x > 0.0 else None


def order_of(ctx, task: Dict[str, Any], person: str, cup: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """(order, why): the completed serve_coffee task among this delivery's causes (its own record or its offer event in the
    task log) that names the SAME person and has the SAME cup (named at offer or bound by the accepting station, the env of its
    accept event), was claimed by a robot, and has a valid creation time."""
    causes = list(task.get("causes") or [])
    if not causes:
        try:
            for ev in ctx.log.history(task.get("task_id")) or []:
                if ev.get("kind") == "offer":
                    causes += list(ev.get("causes") or [])
        except Exception as e:
            return None, f"task log history unreadable ({type(e).__name__})"
    if not causes:
        return None, "the delivery names no causing task"
    try:
        tasks = {t.get("task_id") or t.get("id"): t for t in (ctx.log.tasks() or [])}
    except Exception as e:
        return None, f"task log unreadable ({type(e).__name__})"
    why = "no cause is a serve_coffee task"
    for c in causes:
        o = tasks.get(c)
        if not o:
            why = f"cause {c} not in the task log"; continue
        kind = o.get("kind") or o.get("task_kind") or (o.get("payload") or {}).get("kind")
        p = (o.get("payload") or {}).get("params") or {}
        if kind not in ORDER_KINDS:
            continue
        if p.get("person") != person:
            why = f"order {c} is for {p.get('person')!r}, not {person!r}"; continue
        from .order_admission import order_cup
        oc = order_cup(ctx.log, {**o, "task_id": c})         # named at offer, or bound by the station at accept
        if not oc or oc != cup:
            why = f"order {c} has cup {oc!r} (named or bound at accept), the delivery names {cup!r}"; continue
        if str(o.get("status") or "") != "completed":
            why = f"order {c} is {o.get('status')!r}, not completed"; continue
        if not o.get("claimed_by"):
            why = f"order {c} has no claiming robot (no station to attribute the fill to)"; continue
        if _ts(o.get("created_at")) is None:
            why = f"order {c} has no valid creation time ({o.get('created_at')!r})"; continue
        return o, "ok"
    return None, why


def fill_verification(ctx, cup: str, station: str, t_from: float, t_to: float) -> Tuple[Optional[str], str]:
    """(proof, why): a measured coffee fill of `cup` by the order's station that is still current at delivery:
      * the newest contents(cup, *) fact is contents(cup, coffee), not superseded (valid_to None), with a finite assertion time in
        [t_from, t_to], observer = the station that executed the order, source FILL_SOURCES, live executor provenance;
      * no newer fill_fraction(cup, f) fact with f below the threshold or from another observer.
    Nothing else counts as fill (brewed_with, press, profile or its absence, tray placement)."""
    try:
        facts = list(ctx.mem().facts.values())
    except Exception as e:
        return None, f"memory unreadable ({type(e).__name__})"
    cont = [f for f in facts if f.predicate == "contents" and f.subject == cup]
    if not cont:
        return None, f"no contents({cup}, *) fact (fill unknown)"
    newest = max(cont, key=lambda f: _ts(getattr(f, "valid_from", None)) or -1.0)
    t = _ts(getattr(newest, "valid_from", None))
    if newest.obj != "coffee":
        return None, f"newest contents({cup}) is {newest.obj!r}"
    if getattr(newest, "valid_to", None) is not None:
        return None, f"contents({cup}, coffee) was superseded at {newest.valid_to} (not current at delivery)"
    if t is None:
        return None, "contents fact has no valid assertion time"
    if t < t_from - 1.0 or t > t_to + 1.0:
        return None, f"contents fact time {t:.3f} outside the order window [{t_from:.3f}, {t_to:.3f}]"
    src = str(getattr(newest, "source", "") or "")
    ev = [str(e) for e in (getattr(newest, "evidence", None) or [])]
    if not any(s in src for s in FILL_SOURCES):
        return None, f"contents fact source {src!r} is not a depth-camera fill measurement"
    if not any(e.startswith("provenance:live:") for e in ev):
        return None, "contents fact has no live executor provenance"
    if str(getattr(newest, "observer", "")) != str(station):
        return None, f"contents fact observed by {getattr(newest, 'observer', None)!r}, not the order's station {station!r}"
    # fill_fraction is single-valued: a re-read of an unchanged value extends the older fact (start kept, last_confirmed
    # advanced), so a reading counts as later when it started or was last confirmed at or after the contents fact
    def _last(f):
        lc = _ts((getattr(f, "capability_context", None) or {}).get("last_confirmed"))
        return max(_ts(getattr(f, "valid_from", None)) or 0.0, lc or 0.0)
    ff = [f for f in facts if f.predicate == "fill_fraction" and f.subject == cup and _last(f) >= t - 1e-6]
    for f in ff:
        try:
            val = float(f.obj)
        except Exception:
            return None, f"fill_fraction({cup}) after the contents fact is not a number ({f.obj!r})"
        if not math.isfinite(val) or val < FILL_MIN or str(getattr(f, "observer", "")) != str(station):
            return None, f"later fill_fraction({cup}) = {f.obj} by {getattr(f, 'observer', None)} contradicts the fill"
    return (f"contents({cup}, coffee) measured by {src} (observer {station}) at {t:.3f} "
            f"({next((e for e in ev if e.startswith('provenance:')), '')}), current at delivery"), "ok"


def placement_receipt(ctx, task: Dict[str, Any], table: str, t_task: Optional[float], now: Optional[float]) -> Tuple[Optional[Dict[str, Any]], str]:
    """(receipt, why): the measured tray placement of THIS event-log delivery, from the body's own call records with explicit task
    attribution (agents.py executor stamps call['task_id']): a successful pick of object O and a later successful place of the
    same O onto `table` (place params target == table, the place saw on(O, table)), both attributed to this task id, the place
    carrying the executor's measured release (delivery_verification) and a finite end time inside [task created, now].
    Calls without attribution, of another task, or memory facts such as on(tray, table) are never used. No fill requirement."""
    tid = task.get("task_id")
    if not tid:
        return None, "the delivery has no task id"
    if t_task is None or now is None:
        return None, "no valid delivery time window"
    mine = [c for c in (getattr(ctx.body, "calls", None) or []) if c.get("op") == "execute" and c.get("task_id") == tid]
    if not mine:
        return None, f"no body call attributed to task {tid}"
    picked = None
    last_why = f"no successful pick + place of the same object onto {table} attributed to task {tid}"
    for k, r in enumerate(mine):
        p = r.get("params") or {}
        if r.get("skill") == "pick" and r.get("success") and p.get("object"):
            picked = p.get("object")
            continue
        if r.get("skill") != "place" or not picked or p.get("object") != picked or p.get("target") != table:
            continue
        if not r.get("success"):
            last_why = f"the place of {picked} onto {table} in task {tid} failed ({r.get('failure_reason')})"; continue
        if not any(pp == "on" and s == picked and o == table for (s, pp, o) in map(_fact_parts, r.get("facts_seen") or [])):
            last_why = f"the place of {picked} in task {tid} did not observe on({picked}, {table})"; continue
        ver = delivery_verification(r)
        if not ver:
            last_why = f"the place of {picked} onto {table} in task {tid} carries no measured release"; continue
        t_end = _ts(r.get("t_end"))
        if t_end is None or t_end < t_task - 1.0 or t_end > now + 1.0:
            last_why = f"the place in task {tid} has no end time inside the delivery window ({r.get('t_end')!r})"; continue
        return {"task_id": tid, "tray": picked, "table": table, "verification": ver, "t_end": round(t_end, 3),
                "sim_time_s": r.get("sim_time_s"), "backend": r.get("backend")}, "ok"
    return None, last_why


def _fact_parts(f: Dict[str, Any]):
    return (f.get("subject", f.get("s")), f.get("predicate", f.get("p")), f.get("obj", f.get("o")))


def record_if_delivered(ctx, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """served(person, delivery task) only with the measured placement receipt of THIS delivery (tray O onto the table, task
    attributed) AND a current measured coffee fill of the same order's cup by its station, with the cup on O (module doc). Every
    refusal is journalled as served_not_recorded with its reason and this delivery's placement receipt (or why there is none)."""
    t = state.get("task") or {}
    env = t.get("env") or {}
    params = ((t.get("payload") or {}).get("params") or {})
    person, table = env.get("person") or params.get("person"), env.get("table")
    if not person or not table:
        return None                                  # not a delivery to a person's table
    now = _ts(ctx.clock())
    t_task = _ts(t.get("created_at"))
    if t_task is None:
        try:
            t_task = _ts(next((x for x in (ctx.log.tasks() or []) if (x.get("task_id") or x.get("id")) == t.get("task_id")), {}).get("created_at"))
        except Exception:
            t_task = None
    if t_task is not None and now is not None and t_task > now + 1.0:
        t_task = None
    receipt, r_why = placement_receipt(ctx, t, table, t_task, now)

    def refuse(reason, **kw):
        ctx.journal("served_not_recorded", task=t.get("task_id"), kind=t.get("kind"), person=person, table=table, reason=reason,
                    placement_receipt=receipt, placement_receipt_missing=None if receipt else r_why, **kw)
        return None
    cup = env.get("cup") or params.get("cup")
    prof = trial_profile(ctx)
    if prof == "verified-press-assumed-fill":
        return refuse("fill is assumed, not measured; order-attributed brew and placement are reported separately")
    if prof in FILL_UNVERIFIED_PROFILES:
        return refuse(f"trial profile {prof}: coffee fill is not verified in this run, so served is never written (placement receipt only)")
    if now is None:
        return refuse("no valid clock time")
    if not cup:
        return refuse("the delivery names no cup: fill and delivery cannot be tied to one order")
    if t_task is None:
        return refuse(f"the delivery task has no valid creation time ({t.get('created_at')!r})")
    order, why = order_of(ctx, t, person, cup)
    if order is None:
        return refuse(f"no matching order: {why}")
    t_order = _ts(order.get("created_at"))
    if t_order > t_task + 1.0 or t_order > now + 1.0:
        return refuse(f"order {order.get('task_id')} created after the delivery ({t_order} > {t_task})", order=order.get("task_id"))
    if receipt is None:
        return refuse(r_why, order=order.get("task_id"))
    try:
        cur = [f for f in ctx.mem().facts.values() if f.predicate == "on" and f.subject == cup and f.valid_to is None]
    except Exception as e:
        return refuse(f"memory unreadable ({type(e).__name__})", order=order.get("task_id"))
    if not any(f.obj == receipt["tray"] for f in cur):
        return refuse(f"the placed object {receipt['tray']!r} is not the tray the order's cup {cup!r} stands on "
                      f"(current on({cup}, *): {[f.obj for f in cur]})", order=order.get("task_id"))
    fill, why = fill_verification(ctx, cup, order.get("claimed_by"), t_order, now)
    if not fill:
        return refuse(f"no current measured coffee fill of {cup} for order {order.get('task_id')}: {why}; brewed_with, press, profile and tray "
                      f"placement are not fill evidence", order=order.get("task_id"))
    sit = None
    try:
        sit = next((f for f in ctx.mem().facts.values() if f.predicate == "sitting_at" and f.subject == person and f.obj == table
                    and f.valid_to is None), None)
    except Exception:
        pass
    ev = [f"delivery_task:{t.get('task_id')}", f"task_kind:{t.get('kind')}", f"table:{table}", f"delivered_by:{ctx.robot}",
          f"verification:{receipt['verification']}", f"delivered_t:{now:.3f}", f"order:{order.get('task_id')}", f"cup:{cup}",
          f"tray:{receipt['tray']}", f"placed_t:{receipt['t_end']:.3f}", f"fill_verified:{fill}"]
    if sit is not None:
        ev += [f"sitting_at_fact:{sit.id}", f"sitting_since:{float(sit.valid_from):.3f}"]
    shared = getattr(ctx.canvas.g, "store", None) is not None
    try:
        f = ctx.canvas.g.assert_fact(person, SERVED, str(t.get("task_id")), now, observer=ctx.robot, source="interaction", evidence=ev)
    except Exception as e:
        ctx.journal("served_write_failed", task=t.get("task_id"), person=person, error=f"{type(e).__name__}: {str(e)[:200]}")
        return None
    out = {"person": person, "delivery": t.get("task_id"), "table": table, "verification": receipt["verification"], "order": order.get("task_id"),
           "cup": cup, "tray": receipt["tray"], "fill": fill, "placement_receipt": receipt, "fact": getattr(f, "id", None), "neo4j": shared}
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
        evl = [str(e) for e in (r.get("evidence") or [])]
        rec = {"delivery": obj, "t": float(r.get("t") or 0.0), "by": r.get("observer"), "source": r.get("source"),
               "verification": next((e[len("verification:"):] for e in evl if e.startswith("verification:")), None),
               "fill": next((e[len("fill_verified:"):] for e in evl if e.startswith("fill_verified:")), None),
               "order": next((e[len("order:"):] for e in evl if e.startswith("order:")), None)}
        # only a record that carries the verified fill AND its order counts; older served facts written from a measured release
        # alone (114eb8a) or any other writer are listed but never count as served and never suppress service
        rec["cup"] = next((e[len("cup:"):] for e in evl if e.startswith("cup:")), None)
        rec["tray"] = next((e[len("tray:"):] for e in evl if e.startswith("tray:")), None)
        rec["counted"] = bool(rec["fill"] and rec["order"] and rec["verification"] and rec["cup"] and rec["tray"])
        by[cid]["records"].append(rec)
        if rec["counted"] and rec["t"] >= float(visits.get(cid) or 0.0) - 1.0:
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
