"""Order admission: validity checks on coffee orders at offer and at accept (not planner rules; nothing is offered here).

Rules (coordinator review 2026-11-28 03:4x, from the e2ediag_3a late-guest replay):
  1. One guest has at most one serve_coffee order per visit that is OPEN (offered, claimed, accepted, in progress, or completed
     with its delivery not finished) or ENDED DELIVERED (a deliver_tray caused by the order completed: with a placement receipt
     = delivered with fill unverified in the diagnostic profile; without one = delivered, unverified). A second order is refused
     with the reason. An order that failed BEFORE the tray was picked (the order itself failed / expired / was cancelled, or its
     delivery failed with no attributed successful pick) may be re-offered ONCE per visit. A delivery that failed after the
     pick, or whose pick state is unknown (no delivery_outcome record), blocks a new order until recovered.
  2. A new order needs a fresh, empty cup observed by the station: no current brewed_with(*, cup), no current contents(cup, *)
     or fill_fraction(cup) > 0.05, the cup not standing on the order's delivery support (the 'on($cup, X)' constant in the order
     kind's success atoms, e.g. the tray), a current on(cup, place) fact and a current fill_fraction(cup) <= 0.05 both measured by
     the accepting station itself (layout priors do not count). Checked ONLY at accept (Dhruv 2026-11-28): the offer names the
     guest, not a cup; the station binds a cup that passes (bind_cup) or refuses, after at most one re-observation.
Visits are identified by the 'visit<N>' token of the order's offer cause (Go2 duty: go2_duty:<person>:visit<N>:order<k>); an
order without a visit token is counted against every visit of that guest (conservative).
Delivery outcomes come from the shared EventLog: the delivering team publishes delivery_outcome {delivery, order, person, table,
status, picked, placement_receipt} when it completes or fails a delivery (core team finish/fail). Robot-local journals are not
read. Served memory (core/served.py) is unchanged; this module never writes served and never suppresses on served facts."""
from __future__ import annotations
import math
import re
from typing import Any, Dict, List, Optional, Tuple

ORDER_KINDS = ("serve_coffee",)
DELIVERY_KINDS = ("deliver_tray",)
DELIVERY_OUTCOME = "delivery_outcome"
OPEN = ("offered", "claimed", "accepted", "in_progress")
ENDED_NOT_DONE = ("failed", "cancelled", "expired", "rejected")
NON_MEASURED_SOURCES = ("layout", "prior", "scenario", "privileged_sim", "launcher", "unknown", "symbolic")


def _kind(t: Dict[str, Any]) -> Optional[str]:
    return t.get("kind") or t.get("task_kind") or (t.get("payload") or {}).get("kind")


def visit_of(cause: Optional[str]) -> Optional[str]:
    m = re.search(r"visit(\d+)", str(cause or ""))
    return m.group(1) if m else None


def _causes(log, t: Dict[str, Any]) -> List[str]:
    out = list(t.get("causes") or [])
    if not out:
        try:
            for ev in log.history(t.get("task_id") or t.get("id")) or []:
                if ev.get("kind") == "offer":
                    out += list(ev.get("causes") or [])
        except Exception:
            pass
    return out


def delivery_outcomes(log) -> Dict[str, Dict[str, Any]]:
    """{delivery task id: newest delivery_outcome payload} from the shared EventLog."""
    out = {}
    for e in log.poll_all(after_seq=0, limit=20000) or []:
        if e.get("kind") == DELIVERY_OUTCOME:
            p = e.get("payload") or {}
            if p.get("delivery"):
                out[p["delivery"]] = p
    return out


def orders_of(log, person: str) -> List[Dict[str, Any]]:
    """Every coffee order naming `person`, with its visit, cup, status and the deliveries it caused (with their outcomes)."""
    tasks = log.tasks() or []
    outc = delivery_outcomes(log)
    by_cause: Dict[str, List[Dict[str, Any]]] = {}
    for t in tasks:
        if _kind(t) in DELIVERY_KINDS:
            for c in _causes(log, t):
                by_cause.setdefault(c, []).append({"task_id": t.get("task_id") or t.get("id"), "status": t.get("status"),
                                                   "outcome": outc.get(t.get("task_id") or t.get("id"))})
    out = []
    for t in tasks:
        p = (t.get("payload") or {}).get("params") or {}
        if _kind(t) not in ORDER_KINDS or p.get("person") != person:
            continue
        tid = t.get("task_id") or t.get("id")
        cs = _causes(log, t)
        out.append({"task_id": tid, "status": t.get("status"), "cup": order_cup(log, t), "visit": next((visit_of(c) for c in cs if visit_of(c)), None),
                    "causes": cs, "created_at": t.get("created_at"), "deliveries": by_cause.get(tid, [])})
    return out


def classify(o: Dict[str, Any]) -> Tuple[str, str]:
    """(state, why): open | delivered | failed_before_pick | blocked."""
    st, tid = str(o.get("status") or ""), o["task_id"]
    if st in OPEN:
        return "open", f"order {tid} is {st}"
    dl = o.get("deliveries") or []
    for d in dl:
        if str(d.get("status") or "") in OPEN:
            return "open", f"order {tid}: its delivery {d['task_id']} is {d.get('status')}"
    for d in dl:
        if d.get("status") == "completed":
            rc = (d.get("outcome") or {}).get("placement_receipt")
            return "delivered", (f"order {tid} was delivered ({d['task_id']} completed with a placement receipt on "
                                 f"{rc.get('table')}; fill unverified)" if rc else
                                 f"order {tid} was delivered ({d['task_id']} completed, no placement receipt recorded)")
    if st == "completed" and not dl:
        return "open", f"order {tid} completed and its delivery has not been offered yet"
    if st in ENDED_NOT_DONE and not dl:
        return "failed_before_pick", f"order {tid} {st} before any delivery"
    if dl:
        d = dl[-1]
        oc = d.get("outcome") or {}
        if oc.get("picked") is False:
            return "failed_before_pick", f"order {tid}: delivery {d['task_id']} {d.get('status')} before the tray was picked"
        if oc.get("picked") is True:
            return "blocked", f"order {tid}: delivery {d['task_id']} {d.get('status')} AFTER the tray was picked (recover the tray first)"
        return "blocked", f"order {tid}: delivery {d['task_id']} {d.get('status')} and whether the tray was picked is unknown (no delivery_outcome)"
    return "blocked", f"order {tid} ended {st!r}"


def admit_order(log, kind: str, params: Dict[str, Any], cause: Optional[str] = None, exclude: Optional[str] = None) -> Tuple[bool, str]:
    """Rule 1. (True, why) when this order may exist; (False, reason) otherwise."""
    if kind not in ORDER_KINDS:
        return True, "not an order kind"
    person = params.get("person")
    if not person:
        return False, "an order must name the guest (params.person)"
    visit = visit_of(cause)
    if exclude and not visit:
        try:
            t = log.get(exclude) or {}
            visit = next((visit_of(c) for c in _causes(log, {**t, "task_id": exclude}) if visit_of(c)), None)
        except Exception:
            visit = None
    try:
        orders = [o for o in orders_of(log, person) if o["task_id"] != exclude]
    except Exception as e:
        return False, f"task log unreadable ({type(e).__name__}): cannot rule out an existing order"
    same = [o for o in orders if visit is None or o["visit"] is None or o["visit"] == visit]
    refails = 0
    for o in same:
        s, why = classify(o)
        if s in ("open", "delivered", "blocked"):
            return False, f"one order per guest per visit: {why}"
        refails += 1
    if refails >= 2:
        return False, f"one re-offer per visit after a failure before pick is already used ({refails} earlier orders failed before pick)"
    return True, ("re-offer after a failure before pick (allowed once)" if refails == 1 else "first order this visit")


def order_supports(pack, kind: str) -> List[str]:
    """Constants X in the order kind's success atoms 'on($cup, X)' (where the finished order puts the cup, e.g. the tray)."""
    k = (getattr(pack, "handovers", {}) or {}).get(kind)
    out = []
    for a in list(getattr(k, "success", None) or []):
        m = re.match(r"\s*on\(\s*\$cup\s*,\s*([A-Za-z_][\w]*)\s*\)", str(a))
        if m:
            out.append(m.group(1))
    return out


def cup_ready(g, pack, kind: str, cup: Optional[str], station: Optional[str] = None) -> Tuple[bool, str]:
    """Rule 2 on a memory view `g` (current facts only)."""
    if not cup:
        return False, "an order must name a cup"
    cur = [f for f in g.facts.values() if f.valid_to is None]
    brewed = [f for f in cur if f.predicate == "brewed_with" and f.obj == cup]
    if brewed:
        return False, f"cup {cup} is already brewed ({brewed[0].subject}, {brewed[0].observer}): a new order needs a fresh, empty cup"
    full = [f for f in cur if f.subject == cup and (f.predicate in ("contents", "assumed_contents") or
                                                    (f.predicate == "fill_fraction" and _num(f.obj) is not None and _num(f.obj) > 0.05))]
    if full:
        return False, f"cup {cup} is not empty ({full[0].predicate}={full[0].obj})"
    sup = set(order_supports(pack, kind))
    ons = [f for f in cur if f.subject == cup and f.predicate == "on"]
    on_sup = [f for f in ons if f.obj in sup]
    if on_sup:
        return False, f"cup {cup} stands on {on_sup[0].obj} from an earlier order: a new order needs a fresh, empty cup"
    def measured(f):
        also = list((getattr(f, "capability_context", None) or {}).get("also_observed_by") or [])
        return (str(f.source or "").split(":", 1)[0].strip().lower() not in NON_MEASURED_SOURCES
                and str(f.observer or "") not in ("", "map") and (station is None or f.observer == station or station in also))
    who = f"the station {station}" if station else "a robot"
    seen = [f for f in ons if measured(f)]
    if not seen:
        return False, f"cup {cup} has no current on({cup}, place) fact measured by {who} (layout priors do not count)"
    empty = [f for f in cur if f.subject == cup and f.predicate == "fill_fraction" and measured(f) and _num(f.obj) is not None and _num(f.obj) <= 0.05]
    if not empty:
        return False, f"cup {cup} has no current measured empty reading (fill_fraction <= 0.05 by {who})"
    return True, (f"cup {cup} fresh: on({cup}, {seen[0].obj}) and fill_fraction {empty[0].obj} measured by {seen[0].observer}; "
                  f"not brewed, not on {sorted(sup)}")


def _num(v) -> Optional[float]:
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def delivery_outcome(ctx, task: Dict[str, Any], status: str) -> Optional[Dict[str, Any]]:
    """Payload the delivering team publishes when it completes or fails a delivery to a person's table: the order it served
    (its cause), whether THIS task picked anything (successful pick calls attributed to its task id, or the object currently
    held by this robot), and the task-attributed placement receipt (core/served.py; measured release, no fill requirement).
    None for tasks that are not deliveries to a person's table."""
    t = task or {}
    env = t.get("env") or {}
    params = ((t.get("payload") or {}).get("params") or {})
    person, table = env.get("person") or params.get("person"), env.get("table")
    if _kind(t) not in DELIVERY_KINDS or not person:
        return None
    from .served import placement_receipt, _ts
    tid = t.get("task_id")
    calls = [c for c in (getattr(ctx.body, "calls", None) or []) if c.get("op") == "execute" and c.get("task_id") == tid]
    picks = [c for c in calls if c.get("skill") == "pick" and c.get("success")]
    held = []
    try:
        held = [f.subject for f in ctx.mem().facts.values() if f.predicate == "held_by" and f.obj == ctx.robot and f.valid_to is None]
    except Exception:
        pass
    now = _ts(ctx.clock())
    t_task = _ts(t.get("created_at"))
    if t_task is None:
        try:
            t_task = _ts((ctx.log.get(tid) or {}).get("created_at"))
        except Exception:
            t_task = None
    rc, why = placement_receipt(ctx, t, table, t_task, now) if table else (None, "no table bound")
    order = next(iter(_causes(ctx.log, t)), None)
    return {"delivery": tid, "order": order, "person": person, "table": table, "status": status, "robot": ctx.robot,
            "picked": bool(picks) or bool(held), "picked_objects": sorted({(c.get("params") or {}).get("object") for c in picks} | set(held)),
            "placement_receipt": rc, "placement_receipt_missing": None if rc else why}


def candidate_cups(g) -> List[str]:
    """Cups in shared memory: entities with a current fill reading or contents fact, or the object of a brew fact."""
    cur = [f for f in g.facts.values() if f.valid_to is None]
    return sorted({f.subject for f in cur if f.predicate in ("fill_fraction", "contents", "assumed_contents")} | {f.obj for f in cur if f.predicate == "brewed_with"})


def bind_cup(g, pack, kind: str, station: str) -> Tuple[Optional[str], str, List[Dict[str, Any]]]:
    """Accept-time cup binding (rule 2, measured by `station`): (cup, why, checked). Every candidate cup is checked with cup_ready;
    the first usable one by id is bound (all usable ones are listed in why). None when no cup passes, with every refusal reason."""
    checked = []
    for c in candidate_cups(g):
        ok, why = cup_ready(g, pack, kind, c, station=station)
        checked.append({"cup": c, "ok": ok, "why": why})
    good = [r for r in checked if r["ok"]]
    if good:
        extra = f" ({len(good)} usable: {[r['cup'] for r in good]}; bound the first by id)" if len(good) > 1 else ""
        return good[0]["cup"], good[0]["why"] + extra, checked
    if not checked:
        return None, f"no cup measured by the station {station} in shared memory (no fill reading)", checked
    return None, "no usable cup: " + "; ".join(r["why"] for r in checked), checked


def order_cup(log, t: Dict[str, Any]) -> Optional[str]:
    """The cup of an order: named in its payload (offer), else bound by the accepting station (the env of its accept event)."""
    p = (t.get("payload") or {}).get("params") or {}
    if p.get("cup"):
        return p["cup"]
    tid = t.get("task_id") or t.get("id")
    try:
        evs = [e for e in (log.history(tid) or []) if e.get("kind") == "accept"]
    except Exception:
        return None
    for e in reversed(evs):
        env = (e.get("payload") or {}).get("env") or {}
        if env.get("cup"):
            return env["cup"]
    return None


def cup_lines(g, pack, kind: str = "serve_coffee", limit: int = 6) -> str:
    """Cups in shared memory and whether an order may use them (rule 2), for a planner prompt. Facts only: the planner chooses a
    cup (or none); admission re-checks at offer and at accept. Cups are entities with a current fill reading or a brew fact."""
    try:
        cur = [f for f in g.facts.values() if f.valid_to is None]
    except Exception:
        return "unknown (memory unreadable)"
    cups = sorted({f.subject for f in cur if f.predicate in ("fill_fraction", "contents", "assumed_contents")} | {f.obj for f in cur if f.predicate == "brewed_with"})
    rows = []
    for c in cups[:limit]:
        ok, why = cup_ready(g, pack, kind, c)
        rows.append(f"- {c}: " + ("usable for a new order (" + why.split(": ", 1)[-1] + ")" if ok else "not usable: " + why))
    return "\n".join(rows) or "none measured"
