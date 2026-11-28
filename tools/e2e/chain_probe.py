"""Read-only café workflow chain status for a run (Kit-free; team venv). Prints one JSON object:
  registered   current sitting_at / customer_at facts (Neo4j, run namespace)
  tasks        EventLog tasks by task kind (serve_coffee, deliver_tray, locate_person, ...) with params, the robot that
               claimed them, every transition seen and the claim / complete times; counts by kind and status
  offersPerPerson  serve_coffee offers per person (repeat offers show as counts > 1)
  fill         per serve_coffee order: the station's fill_fraction readings for its cup during the order
  cupOnTray    current on(<cup>, tray) facts
  served       served(<customer>, <delivery>) facts split into counted and uncounted. Counted only with ALL of: verification,
               fill_verified (core 670c179 writes a nonempty measurement description), order, cup, tray and delivered_t in the
               fact's evidence, and never under the fill-unverified diagnostic profile; the rest are listed with what is missing
  receipts     G1 placement receipts from the G1 team journal: the nested placement_receipt of core's served_not_recorded /
               served_recorded records (crossbot/agents/team/core/served.py), or placement_receipt_missing with the writer's reason
  delivery     per completed, G1-claimed deliver_tray task: the matching receipt or why none matches
  lastCmd      last executed host command and its result per robot (live/host_journal.jsonl)
  stages       a..g. Stage g under profile sim-fill-unverified is "tray delivered, fill unverified" ONLY with a matching receipt
               (same task id, tray of the task, table of the task and of the guest's seat, t_end inside the task's claim..complete
               window, nonempty measured-release verification); otherwise "not delivered" with placement_receipt_missing or the
               mismatch. Coffee is never reported as served.
It only runs MATCH queries and reads files, so it can run next to a live run.

    python tools/e2e/chain_probe.py --run <run dir> [--ns <namespace>]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
TRANSITIONS_SKIP = ("formation_telemetry", "robot_online", "robot_offline")
CLAIMED = ("claim", "ack", "accept")
SERVED_REQUIRED = ("verification", "fill_verified", "order", "cup", "tray", "delivered_t")
FILL_UNVERIFIED_PROFILES = ("sim-fill-unverified",)
FALSY = ("", "false", "0", "no", "none", "null")
RECEIPT_RECORDS = ("served_not_recorded", "served_recorded")
WINDOW_SLACK_S = 5.0


def _j(s):
    try:
        return json.loads(s) if isinstance(s, str) else (s or {})
    except Exception:
        return {}


def _jl(p):
    out = []
    if Path(p).exists():
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(ln))
            except Exception:
                pass
    return out


def build_tasks(evs):
    """evs: [{seq, k, p, pj, rj, id, tid, stamp}] in seq order -> {task_id: record}."""
    tasks = {}
    for e in evs:
        pj, rj = _j(e.get("pj")), _j(e.get("rj"))
        tid = e.get("tid") or pj.get("task_id") or rj.get("task") or pj.get("task")
        if not tid:
            continue
        t = tasks.setdefault(str(tid), {"kind": None, "params": {}, "offeredBy": None, "claimedBy": None, "last": None, "seen": [],
                                        "transitions": [], "offerT": None, "claimT": None, "completeT": None, "failReason": None,
                                        "acceptCup": None})
        k, st = e.get("k"), e.get("stamp")
        if k == "offer":
            t["kind"] = pj.get("kind") or t["kind"]; t["offeredBy"] = e.get("p"); t["params"] = pj.get("params") or {}; t["offerT"] = st
        if k in CLAIMED:
            t["claimedBy"] = e.get("p"); t["claimT"] = t["claimT"] or st
        if k == "accept" and (pj.get("env") or {}).get("cup"):
            t["acceptCup"] = (pj.get("env") or {}).get("cup")    # cup bound by the accepting station (core 9137c33)
        if k == "complete":
            t["completeT"] = st
        if k in ("fail", "release", "reject") and e.get("reason"):
            t["failReason"] = f"{k} by {e.get('p')}: {str(e.get('reason'))[:240]}"
        t["last"] = k; t["transitions"].append(f"{k}:{e.get('p')}")
        if k not in t["seen"]:
            t["seen"].append(k)
    for t in tasks.values():
        t["transitions"] = t["transitions"][-12:]
    return tasks


def served_split(rows, profile=None):
    counted, uncounted = [], []
    for r in rows or []:
        ev = {}
        for x in r.get("evidence") or []:
            k, _, v = str(x).partition(":")
            ev[k] = v
        missing = [k for k in SERVED_REQUIRED if str(ev.get(k) or "").strip().lower() in FALSY]
        if profile in FILL_UNVERIFIED_PROFILES:
            missing.append(f"diagnostic profile {profile}: never counted")
        rec = {"customer": r.get("s"), "delivery": r.get("o"), "by": r.get("ob"), "t": r.get("t"), "evidence": ev}
        (uncounted if missing else counted).append({**rec, **({"missing": missing} if missing else {})})
    return counted, uncounted


def collect_receipts(journals):
    """journals: iterable of (source, record). Returns (receipts, missing): receipts are the nested placement_receipt dicts of
    core's served_not_recorded / served_recorded records (also a standalone kind placement_receipt record); missing maps a task
    id to the writer's placement_receipt_missing reason. A nested receipt whose task_id differs from its record's task is dropped."""
    out, missing = [], {}
    for src, e in journals:
        r = None
        if e.get("kind") == "placement_receipt":
            r = {k: v for k, v in e.items() if k not in ("kind",)}
        elif e.get("kind") in RECEIPT_RECORDS or "placement_receipt" in e:
            if isinstance(e.get("placement_receipt"), dict):
                r = dict(e["placement_receipt"])
                if e.get("task") is not None and str(r.get("task_id")) != str(e.get("task")):
                    missing[str(e.get("task"))] = f"receipt task_id {r.get('task_id')!r} differs from its record's task"
                    r = None
            elif e.get("placement_receipt_missing") and e.get("task") is not None:
                missing[str(e.get("task"))] = str(e.get("placement_receipt_missing"))[:240]
        if r is not None:
            r["_source"] = src
            out.append(r)
    return out, missing


def match_receipt(task_id, t, guest_table, receipts):
    """The receipt for one completed G1-claimed deliver_tray task, or None plus the reason."""
    p = t.get("params") or {}
    tray = p.get("tray") or p.get("object") or "tray"
    table = p.get("table") or guest_table
    lo, hi = (t.get("claimT") or t.get("offerT")), t.get("completeT")
    why = []
    for r in receipts:
        rt = r.get("task_id") or r.get("task")
        if str(rt) != str(task_id):
            continue
        bad = []
        if r.get("tray") != tray:
            bad.append(f"tray {r.get('tray')!r} != task tray {tray!r}")
        if not table or r.get("table") != table:
            bad.append(f"table {r.get('table')!r} != task/guest table {table!r}")
        if guest_table and r.get("table") != guest_table:
            bad.append(f"table {r.get('table')!r} != guest seat table {guest_table!r}")
        te = r.get("t_end")
        try:
            te = float(te)
            if lo is None or hi is None or not (float(lo) - WINDOW_SLACK_S <= te <= float(hi) + WINDOW_SLACK_S):
                bad.append(f"t_end {te} outside the task window {lo}..{hi}")
        except Exception:
            bad.append("t_end missing")
        ver = r.get("verification") or r.get("measured_release")
        if not ver:
            bad.append("no measured-release verification")
        if not bad:
            return r, None
        why.append("; ".join(bad))
    return None, ("placement_receipt_missing" if not why else "placement_receipt_mismatch: " + " | ".join(why))


def stage_g(tasks, registered, receipts, missing=None, profile=None, counted=None):
    """One row per G1-claimed deliver_tray task. Under the fill-unverified profile a matching receipt gives 'tray delivered,
    fill unverified' (never coffee served). Otherwise (strict) 'delivered, fill measured' needs a counted served fact for the
    same delivery task as well; a receipt alone is 'tray delivered, fill not verified'."""
    seat = {f.get("s"): f.get("o") for f in registered or [] if f.get("p") == "sitting_at"}
    missing = missing or {}
    served_tasks = {str(s.get("delivery")).strip('"') for s in counted or []}
    out = []
    for tid, t in tasks.items():
        if t.get("kind") != "deliver_tray" or t.get("claimedBy") != "g1":
            continue
        person = (t.get("params") or {}).get("person") or (t.get("params") or {}).get("customer")
        if "complete" not in t.get("seen", []):
            if t.get("failReason") or missing.get(tid):
                why = "placement_receipt_missing" + (f" ({missing[tid]})" if missing.get(tid) else "")
                out.append({"task": tid, "person": person, "status": "not delivered",
                            "reason": why + (f"; G1 task {t['failReason']}" if t.get("failReason") else "")})
            continue
        rec, why = match_receipt(tid, t, seat.get(person), receipts)
        if rec is None and why == "placement_receipt_missing" and missing.get(tid):
            why = f"placement_receipt_missing ({missing[tid]})"
        if rec is None:
            status = "not delivered"
        elif profile in FILL_UNVERIFIED_PROFILES:
            status = "tray delivered, fill unverified"
        elif tid in served_tasks:
            status = "delivered, fill measured (served fact counted)"
        else:
            status = "tray delivered, fill not verified (no counted served fact)"
        out.append({"task": tid, "person": person, "table": seat.get(person), "status": status,
                    **({"receipt": {k: rec.get(k) for k in ("task_id", "tray", "table", "t_end", "verification", "_source")}} if rec else {"reason": why})})
    return out


def neo4j_part(ns):
    from crossbot.memory.store_neo4j import Neo4jStore
    s = Neo4jStore.from_env()
    reg = s.run("MATCH (f:Fact {ns:$ns}) WHERE f.valid_to IS NULL AND f.predicate IN ['sitting_at','customer_at'] "
                "RETURN f.predicate AS p, f.subject AS s, f.obj_id AS o, f.observer AS ob, f.valid_from AS t", ns=ns)
    served = s.run("MATCH (f:Fact {ns:$ns}) WHERE f.predicate = 'served' RETURN f.subject AS s, f.obj_json AS o, f.observer AS ob, "
                   "f.valid_from AS t, f.evidence AS evidence", ns=ns)
    fills = s.run("MATCH (f:Fact {ns:$ns}) WHERE f.predicate = 'fill_fraction' RETURN f.subject AS s, f.value AS v, f.obj_json AS o, "
                  "f.observer AS ob, f.valid_from AS t, f.valid_to AS t1 ORDER BY f.valid_from", ns=ns)
    on_tray = s.run("MATCH (f:Fact {ns:$ns}) WHERE f.predicate = 'on' AND f.obj_id = 'tray' AND f.valid_to IS NULL "
                    "RETURN f.subject AS s, f.observer AS ob, f.valid_from AS t", ns=ns)
    evs = s.run("MATCH (e:TaskEvent {ns:$ns}) WHERE NOT e.kind IN $skip RETURN e.seq AS seq, e.kind AS k, e.producer AS p, "
                "e.payload_json AS pj, e.result_json AS rj, e.id AS id, e.task_id AS tid, e.stamp AS stamp, e.reason AS reason ORDER BY e.seq",
                ns=ns, skip=list(TRANSITIONS_SKIP))
    return reg, served, fills, on_tray, evs


def host_part(run):
    last = {}
    for e in _jl(run / "live" / "host_journal.jsonl"):
        if e.get("kind") in ("result", "command", "cmd") and e.get("robot"):
            last[e["robot"]] = {"kind": e.get("kind"), "skill": e.get("skill"), "ok": e.get("success"), "sim_t": e.get("sim_t1") or e.get("sim_t"),
                                "why": (e.get("failure_reason") or "")[:160], "fallbacks": e.get("fallbacks")}
    return last


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--ns"); ap.add_argument("--profile")
    a = ap.parse_args(argv); run = Path(a.run)
    spec = json.loads((run / "run_spec.json").read_text(encoding="utf-8-sig")) if (run / "run_spec.json").exists() else {}
    ns = a.ns or spec.get("namespace")
    profile = a.profile or spec.get("trial_profile")
    out = {"ns": ns, "profile": profile,
           "fillPolicy": ("unverified (diagnostic profile): coffee is never reported as served" if profile in FILL_UNVERIFIED_PROFILES
                          else "served counted only from core's served fact with measured fill and placement")}
    reg, served_rows, fills, on_tray, evs = [], [], [], [], []
    try:
        reg, served_rows, fills, on_tray, evs = neo4j_part(ns)
    except Exception as ex:
        out["neo4jError"] = str(ex)[:200]
    tasks = build_tasks(evs)
    by = {}
    for t in tasks.values():
        k = t["kind"] or "unknown"; by.setdefault(k, {}); by[k][t["last"]] = by[k].get(t["last"], 0) + 1
    offers = {}
    for t in tasks.values():
        if t["kind"] == "serve_coffee":
            p = (t["params"] or {}).get("person") or (t["params"] or {}).get("customer") or "?"
            offers[p] = offers.get(p, 0) + 1
    fill = []
    for tid, t in tasks.items():
        if t["kind"] != "serve_coffee":
            continue
        # the order's cup: named in the offer payload, else bound by the accepting station (env of its accept event, as
        # order_admission.order_cup); never assumed. An order with no cup yet gets no readings.
        named = (t["params"] or {}).get("cup")
        cup = named or t.get("acceptCup")
        src_ = "offer" if named else ("accept" if cup else "unbound")
        lo, hi = t.get("offerT"), t.get("completeT") or 9e18
        rd = [] if not cup else [{"value": f.get("v") if f.get("v") is not None else f.get("o"), "by": f.get("ob"), "t": f.get("t")}
              for f in fills if f.get("s") == cup and lo is not None and float(lo) - WINDOW_SLACK_S <= float(f.get("t") or 0) <= float(hi)]
        fill.append({"order": tid, "cup": cup, "cupSource": src_, "readings": rd[-5:], "note": "station reading only; fill stays unverified"})
    counted, uncounted = served_split(served_rows, profile)
    journals = [("g1_team", e) for e in _jl(run / "teams" / "local" / "g1" / "team_journal.jsonl")]
    receipts, missing = collect_receipts(journals)
    delivery = stage_g(tasks, reg, receipts, missing, profile, counted)
    out.update({"registered": reg, "tasks": tasks, "taskCounts": by, "eventTransitions": len(evs), "offersPerPerson": offers,
                "fill": fill, "cupOnTray": on_tray, "served": {"counted": counted, "uncounted": uncounted},
                "receipts": len(receipts), "receiptMissing": missing, "delivery": delivery, "lastCmd": host_part(run)})

    def any_task(kind, states=None, robot=None):
        return any(t["kind"] == kind and (states is None or any(x in states for x in t["seen"])) and (robot is None or t.get("claimedBy") == robot)
                   for t in tasks.values())
    delivered = [d for d in delivery if d["status"] != "not delivered"]
    out["stages"] = {
        "a_registered": any(f.get("p") == "sitting_at" for f in reg),
        "b_serve_coffee_offered": any_task("serve_coffee"),
        "c_xarm_claimed_serve": any_task("serve_coffee", CLAIMED, "xarm7_bimanual"),
        "d_deliver_tray_offered": any_task("deliver_tray"),
        "e_g1_claimed_delivery": any_task("deliver_tray", CLAIMED, "g1"),
        "f_delivery_completed": any_task("deliver_tray", ("complete",), "g1"),
        "g_delivery": (delivered[0]["status"] if delivered else
                       ("not delivered: " + "; ".join(sorted({d.get("reason", "") for d in delivery})) if delivery else "not delivered")),
        "servedCounted": len(counted), "servedUncounted": len(uncounted),
        "xarmLastSkill": (out["lastCmd"].get("xarm7_bimanual") or {}).get("skill"), "g1LastSkill": (out["lastCmd"].get("g1") or {}).get("skill"),
    }
    print(json.dumps(out, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
