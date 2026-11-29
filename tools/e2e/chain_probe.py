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
  brew         per serve_coffee order under profile verified-press-assumed-fill, three separate lines, each bound to the order through
               its task-attributed brew receipt (xArm team journal, kind brew_receipt) whose status is completed and whose
               claim_seq / accept_seq / terminal_seq are one uninterrupted xArm attempt in the EventLog (window = that attempt's
               accept..complete; cup and support from its accept), and cross-checked against the station result
               files: press verified (sensed travel/force, cup measured in the slot, full machine cycle; one press backs one order),
               fill ASSUMED not measured (explicit assumed=true AND measured=false; a missing flag fails), placement verified (the
               station's successful place of the accepted cup onto the order's designated support, observed on() and measured
               release, after the press, inside the order window; a bare on() fact never counts). G1 delivery stays in stage g.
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
ASSUMED_FILL_PROFILES = ("verified-press-assumed-fill",)   # Dhruv 2026-11-29 brewPolicy: verified press, fill ASSUMED (never measured)
NOT_MEASURED_PROFILES = FILL_UNVERIFIED_PROFILES + ASSUMED_FILL_PROFILES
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
        elif profile in ASSUMED_FILL_PROFILES:
            missing.append(f"profile {profile}: fill ASSUMED, not measured; never counted as measured")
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
        elif profile in ASSUMED_FILL_PROFILES:
            status = "tray delivered, fill ASSUMED (not measured)"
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
    assumed = s.run("MATCH (f:Fact {ns:$ns}) WHERE f.predicate = 'assumed_contents' AND f.valid_to IS NULL RETURN f.subject AS s, "
                    "f.obj_id AS o, f.observer AS ob, f.valid_from AS t, f.assumed AS assumed, f.measured AS measured", ns=ns)
    on_tray = s.run("MATCH (f:Fact {ns:$ns}) WHERE f.predicate = 'on' AND f.obj_id = 'tray' AND f.valid_to IS NULL "
                    "RETURN f.subject AS s, f.observer AS ob, f.valid_from AS t", ns=ns)
    evs = s.run("MATCH (e:TaskEvent {ns:$ns}) WHERE NOT e.kind IN $skip RETURN e.seq AS seq, e.kind AS k, e.producer AS p, "
                "e.payload_json AS pj, e.result_json AS rj, e.id AS id, e.task_id AS tid, e.stamp AS stamp, e.reason AS reason ORDER BY e.seq",
                ns=ns, skip=list(TRANSITIONS_SKIP))
    return reg, served, fills, on_tray, evs, assumed


# ---- verified-press-assumed-fill evidence (coordinator review 2026-11-29 of 1511142)
# The order's brew receipt is one terminal record the xArm team journals per serve_coffee order (writer agreed with the station,
# brewPolicy/xarmStation/receiptSchemaReview), built like core's G1 placement_receipt (served.py) from body calls explicitly
# attributed to that task id: {task, cup, press: {seq}, assumed_fill: {s, p, o, assumed, measured}, placement: {seq, object, target}}.
# It only binds the order; press, fill and placement evidence are read from the raw station results. Absent means not verified.
BREW_RECEIPT_KIND = "brew_receipt"
PRESS_KEYS = ("pressed", "travel_ok", "force_ok")


def _station_results(run):
    d = run / "live" / "station" / "res"
    out = {}
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if r.get("seq") is not None:
            out[str(r["seq"])] = r
    return out


def _in_window(t, lo, hi):
    try:
        return lo is not None and hi is not None and float(lo) - WINDOW_SLACK_S <= float(t) <= float(hi) + WINDOW_SLACK_S
    except Exception:
        return False


def designated_support(task):
    """The order's designated support: params.support when the order names one (tray only for an explicit G1 handoff), else the
    station table xarm_station (core contract for profile verified-press-assumed-fill)."""
    p = task.get("params") or {}
    return p.get("support") or "xarm_station"


SUPPORT_IDS = {"station_table": "xarm_station", "serving_tray": "tray"}   # station-internal cup_support ids -> pack ids


XARM = "xarm7_bimanual"
BREAKS = ("claim", "accept", "release", "fail", "reject", "expire", "cancel", "complete")


def order_events(evs):
    """task id -> its EventLog events [{seq, k, p, stamp, env}] in seq order (the probe's own EventLog read)."""
    out = {}
    for e in evs or []:
        pj, rj = _j(e.get("pj")), _j(e.get("rj"))
        tid = e.get("tid") or pj.get("task_id") or rj.get("task") or pj.get("task")
        if not tid:
            continue
        try:
            sq = int(e.get("seq"))
        except Exception:
            continue
        out.setdefault(str(tid), []).append({"seq": sq, "k": e.get("k"), "p": e.get("p"), "stamp": e.get("stamp"), "env": pj.get("env") or {}})
    for v in out.values():
        v.sort(key=lambda x: x["seq"])
    return out


def attempt_binding(rc, events):
    """(ok, why, attempt): the receipt must name one completed EventLog attempt of the xArm: claim_seq < accept_seq < terminal_seq
    are this task's claim, accept and complete events by the xArm, with no other claim / accept / release / fail / expiry of the task
    in between (a stale or re-claimed attempt never counts). The order window is that attempt's accept..complete stamps."""
    if rc.get("status") != "completed":
        return False, f"receipt status {rc.get('status')!r} is not completed", None
    try:
        cs, as_, ts = int(rc.get("claim_seq")), int(rc.get("accept_seq")), int(rc.get("terminal_seq"))
    except Exception:
        return False, "receipt lacks claim_seq / accept_seq / terminal_seq", None
    if not events:
        return False, "no EventLog events for this order", None
    by = {e["seq"]: e for e in events}
    c, a, z = by.get(cs), by.get(as_), by.get(ts)
    if not (c and c["k"] == "claim" and c["p"] == XARM): return False, f"claim_seq {cs} is not an xArm claim of this order", None
    if not (a and a["k"] == "accept" and a["p"] == XARM): return False, f"accept_seq {as_} is not an xArm accept of this order", None
    if not (z and z["k"] == "complete" and z["p"] == XARM): return False, f"terminal_seq {ts} is not an xArm complete of this order", None
    if not cs < as_ < ts: return False, f"claim/accept/terminal seqs out of order ({cs}, {as_}, {ts})", None
    between = [e for e in events if cs < e["seq"] < ts and e["seq"] != as_ and e["k"] in BREAKS]
    if between: return False, "attempt interrupted by " + ", ".join(f"{e['k']}:{e['p']}@{e['seq']}" for e in between[:4]) + " (stale attempt)", None
    return True, "ok", {"lo": a.get("stamp"), "hi": z.get("stamp"), "cup": a["env"].get("cup"), "support": a["env"].get("support")}


def check_order(tid, t, receipts, results, used_press, assumed_mem, used_place=None, events=None):
    """Three separate verdicts for one serve_coffee order; each is (ok, text). The receipt only binds the order (task id, accepted
    cup, station result seqs); the evidence itself comes from those raw station results (field names confirmed by the station,
    brewPolicy/xarmStation/receiptSchemaReview). Times are the results' t_wall inside the order window; one press and one place
    back one order each."""
    used_place = {} if used_place is None else used_place
    mine = [r for r in receipts if str(r.get("task")) == str(tid)]
    if not mine:
        why = "brew_receipt_missing (no task-attributed brew receipt for this order)"
        return {"cup": (t.get("params") or {}).get("cup") or t.get("acceptCup"), "press": (False, why), "fill": (False, why), "placement": (False, why)}
    # the receipt of the completed attempt (if several, the one whose EventLog binding holds)
    bound = [(r, attempt_binding(r, events)) for r in mine]
    good = [(r, b) for r, b in bound if b[0]]
    rc, (b_ok, b_why, att) = (good[-1] if good else bound[-1])
    if not b_ok:
        why = "receipt not bound to a completed EventLog attempt: " + b_why
        return {"cup": rc.get("cup"), "press": (False, why), "fill": (False, why), "placement": (False, why)}
    cup = att.get("cup")
    lo, hi = att.get("lo"), att.get("hi")
    if not cup:
        return {"cup": None, "press": (False, "the bound accept event names no cup"), "fill": (False, "no accepted cup"), "placement": (False, "no accepted cup")}
    bad_cup = rc.get("cup") != cup
    # press: raw station result
    pr = rc.get("press") if isinstance(rc.get("press"), dict) else {}
    seq = str(pr.get("seq")) if pr.get("seq") is not None else None
    res = results.get(seq) if seq else None
    m = (res or {}).get("measured") or {}
    vd = m.get("press_verdict") or {}
    fa = m.get("fill_assumption") or {}
    rfacts = [f for f in ((res or {}).get("facts") or []) if isinstance(f, dict)]
    why = []
    if bad_cup: why.append(f"receipt cup {rc.get('cup')!r} != accepted cup {cup!r}")
    if not seq: why.append("receipt has no press seq")
    elif res is None: why.append(f"press seq {seq} has no station result")
    else:
        if res.get("skill") != "press" or res.get("success") is not True: why.append(f"station result {seq} is not a successful press")
        if res.get("profile") != ASSUMED_FILL_PROFILES[0]: why.append(f"press {seq} ran under profile {res.get('profile')!r}")
        if not all(vd.get(k) is True for k in PRESS_KEYS): why.append(f"press {seq} verdict not all of {PRESS_KEYS} (force_ok = contact verdict)")
        if (m.get("brewed_with") or {}).get("emitted") is not True: why.append(f"press {seq}: brewed_with not emitted (cup not measured in the slot)")
        if not any(f.get("p") == "brewed_with" and f.get("o") == cup for f in rfacts): why.append(f"press {seq}: no brewed_with(*, {cup}) fact in the result")
        try:
            if not (fa.get("assumed") is True and float(fa.get("waited_s")) + 1e-6 >= float(fa.get("cycle_s"))): why.append(f"press {seq}: full machine cycle not completed")
        except Exception:
            why.append(f"press {seq}: machine cycle wait not recorded")
    t_press = (res or {}).get("t_wall")
    if not _in_window(t_press, lo, hi): why.append(f"press result time {t_press!r} outside the order window {lo}..{hi}")
    if seq and seq in used_press and used_press[seq] != tid: why.append(f"press {seq} already backs order {used_press[seq]}")
    press_ok = not why
    if press_ok: used_press[seq] = tid
    press = (press_ok, (f"verified: press {seq} (sensed travel, contact verdict, cup measured in the slot, full cycle) for {cup}" if press_ok
                        else "not verified: " + "; ".join(why)))
    # fill: explicit flags on the receipt, in the same press result and in shared memory (typed properties only); missing = not false
    af = rc.get("assumed_fill") if isinstance(rc.get("assumed_fill"), dict) else {}
    fw = []
    if not press_ok: fw.append("no verified press for this order")
    if af.get("s") != cup or af.get("p") != "assumed_contents" or af.get("o") != "coffee": fw.append("receipt assumed_fill is not assumed_contents(" + str(cup) + ", coffee)")
    if af.get("assumed") is not True: fw.append("receipt assumed flag not explicitly true")
    if af.get("measured") is not False: fw.append("receipt measured flag not explicitly false")
    if res is not None and not any(f.get("p") == "assumed_contents" and f.get("s") == cup and f.get("o") == "coffee"
                                   and f.get("assumed") is True and f.get("measured") is False for f in rfacts):
        fw.append(f"press result {seq} carries no assumed_contents({cup}, coffee) with assumed=true, measured=false")
    mem = [x for x in assumed_mem if x.get("s") == cup]
    if not any(x.get("assumed") is True and x.get("measured") is False for x in mem):
        fw.append("memory round trip: no assumed_contents(" + str(cup) + ") Fact with typed assumed=true, measured=false")
    fill = (not fw, "ASSUMED, not measured (assumed_contents, assumed=true, measured=false in receipt, station result and memory)" if not fw
            else "no valid assumption: " + "; ".join(fw))
    # placement: raw station place of the accepted cup onto the designated support, measured support, cup released
    pl = rc.get("placement") if isinstance(rc.get("placement"), dict) else {}
    target = att.get("support") or designated_support(t)
    if rc.get("support") not in (None, target): pw_pre = [f"receipt support {rc.get('support')!r} != order support {target!r}"]
    else: pw_pre = []
    pseq = str(pl.get("seq")) if pl.get("seq") is not None else None
    pres = results.get(pseq) if pseq else None
    pm = (pres or {}).get("measured") or {}
    pfacts = [f for f in ((pres or {}).get("facts") or []) if isinstance(f, dict)]
    pw = list(pw_pre)
    if bad_cup: pw.append(f"receipt cup {rc.get('cup')!r} != accepted cup {cup!r}")
    if not pseq: pw.append("receipt has no place seq")
    elif pres is None: pw.append(f"place seq {pseq} has no station result")
    else:
        if pres.get("skill") != "place" or pres.get("success") is not True: pw.append(f"station result {pseq} is not a successful place")
        if (pres.get("params") or {}).get("object") != cup: pw.append(f"place {pseq} object {(pres.get('params') or {}).get('object')!r} != {cup!r}")
        onf = [f for f in pfacts if f.get("p") == "on" and f.get("s") == cup and f.get("o") == target and f.get("support_measured") is True]
        if not onf: pw.append(f"place {pseq} result has no on({cup}, {target}) fact with support_measured=true")
        elif not str(onf[0].get("source") or "").strip(): pw.append(f"place {pseq}: on() fact has no verification source")
        if pm.get("still_held_by") or pres.get("held") is not None: pw.append(f"place {pseq}: cup still held ({pm.get('still_held_by') or pres.get('held')})")
        cs = (pm.get("cup_support") or {}).get("support") if isinstance(pm.get("cup_support"), dict) else None
        if cs is not None and SUPPORT_IDS.get(cs, cs) != target: pw.append(f"place {pseq}: measured support {cs!r} is not {target!r}")
    if pl.get("seq") is not None and pl.get("object") not in (None, cup): pw.append(f"receipt placement object {pl.get('object')!r} != {cup!r}")
    if pl.get("seq") is not None and pl.get("target") not in (None, target): pw.append(f"receipt placement target {pl.get('target')!r} != designated support {target!r}")
    t_place = (pres or {}).get("t_wall")
    if not _in_window(t_place, lo, hi): pw.append(f"place result time {t_place!r} outside the order window")
    try:
        if not float(t_place) > float(t_press): pw.append("place does not follow the press")
    except Exception:
        pw.append("place/press order unknown")
    if pseq and pseq in used_place and used_place[pseq] != tid: pw.append(f"place {pseq} already backs order {used_place[pseq]}")
    if not pw: used_place[pseq] = tid
    vtxt = next((str(f.get("source")) for f in pfacts if f.get("p") == "on" and f.get("s") == cup and f.get("o") == target), "")
    placement = (not pw, (f"verified: place {pseq} of {cup} onto {target} ({vtxt[:160]})" if not pw else "not verified: " + "; ".join(pw)))
    return {"cup": cup, "press": press, "fill": fill, "placement": placement}


def brew_report(profile, run, tasks, assumed_mem, evs=None):
    """Per serve_coffee order: press / fill / placement, each verified only through this order's receipt (profile
    verified-press-assumed-fill only; G1 delivery is reported separately by stage g)."""
    if profile not in ASSUMED_FILL_PROFILES:
        return None
    receipts = [e for e in _jl(run / "teams" / "local" / "xarm7_bimanual" / "team_journal.jsonl") if e.get("kind") == BREW_RECEIPT_KIND]
    results = _station_results(run)
    evmap = order_events(evs)
    used, used_pl = {}, {}
    rows = []
    for tid, t in sorted(tasks.items(), key=lambda kv: kv[1].get("claimT") or kv[1].get("offerT") or 0):
        if t.get("kind") != "serve_coffee":
            continue
        c = check_order(tid, t, receipts, results, used, assumed_mem, used_pl, evmap.get(tid))
        rows.append({"order": tid, "cup": c["cup"], "press": c["press"][1], "fill": c["fill"][1], "placement": c["placement"][1],
                     "ok": bool(c["press"][0] and c["fill"][0] and c["placement"][0])})
    return {"policy": "verified press, fill ASSUMED (never measured), placement verified separately; per order via its task-attributed brew receipt",
            "receiptSchema": "station fields confirmed; writer (xArm team) and typed memory flags (core) pending", "receipts": len(receipts), "orders": rows}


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
                          else "ASSUMED, not measured (verified press + machine cycle); never reported as a measured fill" if profile in ASSUMED_FILL_PROFILES
                          else "served counted only from core's served fact with measured fill and placement")}
    reg, served_rows, fills, on_tray, evs, assumed = [], [], [], [], [], []
    try:
        reg, served_rows, fills, on_tray, evs, assumed = neo4j_part(ns)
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
        fill.append({"order": tid, "cup": cup, "cupSource": src_, "readings": rd[-5:],
                     "note": ("station camera reading only; under this profile fill is ASSUMED, not measured" if profile in ASSUMED_FILL_PROFILES
                              else "station reading only; fill stays unverified")})
    counted, uncounted = served_split(served_rows, profile)
    journals = [("g1_team", e) for e in _jl(run / "teams" / "local" / "g1" / "team_journal.jsonl")]
    receipts, missing = collect_receipts(journals)
    delivery = stage_g(tasks, reg, receipts, missing, profile, counted)
    out.update({"registered": reg, "tasks": tasks, "taskCounts": by, "eventTransitions": len(evs), "offersPerPerson": offers,
                "fill": fill, "cupOnTray": on_tray, "served": {"counted": counted, "uncounted": uncounted},
                "receipts": len(receipts), "receiptMissing": missing, "delivery": delivery, "lastCmd": host_part(run),
                "brew": brew_report(profile, run, tasks, assumed, evs)})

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
