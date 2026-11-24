"""S13 per-stage failure attribution across robots (docs/strategies/S13.md), feeding E4 (cross-robot continuation).

Read-only post-hoc analysis. It extends the per-stage outcome idea of the coffee collector's episode report
(tools/datagen/episode_report.py on integration/cup-reliability: phases + outcome + failure mode of ONE recorded
episode) to the decentralized runtime, where a request spans several tasks and robots. Sources, all already written by
the runtime; nothing new is logged and nothing decides motion:
  * the shared EventLog timeline (offer/claim/accept/progress incl. 'actuation:<cmd> <action> <target>' notes/
    release/reject/fail/complete/lease_expired/expired, `causes` links between tasks) - the only cross-robot source;
  * each robot's runtime journal (journal.jsonl: claimed/accepted/released/rejected/step/fallback_started|finished/
    reconciled/safe_stop/blocked/executive_finished/failed/completed) - robot-local, optional per robot;
  * each robot's ActuatorGate journal (intent/outcome per command) - optional.

Output per request (root task + every task it caused): ordered stage records {robot, task, kind, stage, outcome,
cause, detail, seq}, the terminal attribution {robot, task_kind, stage, cause} (None when the request completed), the
first failure, recovered failures (a release or lease expiry that another attempt or robot overcame), and E4 metrics:
completion, handoffs (distinct claimants per task), cross-robot continuations, repeated actuation.

Two baselines use strictly less information (pre-registered in docs/strategies/S13_PREREG.md):
  terminal_event  - only the terminal transition event of the failed task: producer + cause from its reason text;
  outcome_only    - only the final task snapshot: claimed_by of the failed task, no stage, no cause.
"""
from __future__ import annotations
import json, re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

TERMINAL = {"completed", "failed", "cancelled", "expired", "rejected"}
ORDER = "time"            # "time" = v2 (default after the held-out finding); "v1" = the pre-registered selection rule
STEP_RE = re.compile(r"^step (\d+) ([a-z_]+)")

CAUSES = (  # ordered: first match wins (reason text -> cause class)
    ("injected actuator fault", "actuator_fault"), ("simulated actuator fault", "actuator_fault"), ("actuator fault", "actuator_fault"),
    ("injected process crash", "process_crash"), ("process died", "process_crash"),
    ("stale actuator session", "stale_session"), ("lease lost", "lease_lost"), ("not executed:", "lease_lost"),
    ("prior claimant may have actuated", "takeover_refused"), ("takeover blocked", "takeover_blocked"), ("takeover", "takeover_blocked"),
    ("unsafe:", "precondition_unsafe"), ("stale:", "precondition_stale"), ("not yet:", "precondition_unmet"),
    ("preconditions unmet", "precondition_unmet"),
    ("ambiguous outcome of interrupted step", "reconcile_ambiguous"), ("interrupted by a restart", "reconcile_ambiguous"),
    ("fallback ambiguous", "fallback_ambiguous"), ("fallback declined", "fallback_declined"), ("fallback failed", "fallback_failed"),
    ("executive declined", "executive_declined"), ("executive ambiguous", "executive_ambiguous"), ("executive failed", "executive_failed"),
    ("capability:", "capability_gap"), ("unknown entities", "unknown_entity"), ("blocked by closed door", "path_blocked"),
    ("precondition ", "skill_precondition"), ("success not verified", "success_not_verified"),
    ("primary outcome ambiguous", "ambiguous_outcome"), ("ambiguous", "ambiguous_outcome"),
    ("lease_expired", "lease_expired"), ("expired", "task_expired"),
)


def cause_of(text: Optional[str]) -> Optional[str]:
    t = (text or "").lower()
    if not t:
        return None
    for key, cls in CAUSES:
        if key in t:
            return cls
    return "other"


def _payload(e) -> Dict[str, Any]:
    p = e.get("payload")
    if isinstance(p, str):
        try:
            return json.loads(p)
        except Exception:
            return {}
    return p or {}


def _children(events) -> Dict[str, List[str]]:
    kids: Dict[str, List[str]] = defaultdict(list)
    for e in events:
        if e.get("kind") == "offer" and e.get("task_id"):
            for c in e.get("causes") or []:
                if e["task_id"] not in kids[c]:
                    kids[c].append(e["task_id"])
    return kids


def request_tree(events, root: str) -> List[str]:
    kids, out, todo = _children(events), [], [root]
    while todo:
        t = todo.pop(0)
        if t in out:
            continue
        out.append(t); todo += kids.get(t, [])
    return out


def _error_tasks(notes: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Optional[str]]]:
    """Process-level 'error' notes carry no task id (the runtime's main loop writes them). Associate each with the task
    this robot had claimed most recently before it and not finished before it (None if idle)."""
    out, cur = [], None
    for n in notes:
        k = n.get("kind")
        if k in ("claimed", "recover_continue", "recover_adopt"):
            cur = n.get("task")
        elif k in ("completed", "failed", "rejected", "released", "refused", "recover_drop") and n.get("task") == cur:
            cur = None
        elif k == "error":
            out.append((n, cur))
    return out


def _step_records(task: str, notes: List[Dict[str, Any]], robot: str) -> List[Dict[str, Any]]:
    recs = []
    for n, t in _error_tasks(notes):
        if t == task:
            recs.append({"robot": robot, "task": task, "t": n.get("t"), "source": "journal", "stage": "process", "outcome": "fail",
                         "cause": cause_of(n.get("reason")) or "process_error", "detail": str(n.get("reason"))[:300]})
    primary: Dict[str, str] = {}                 # skill -> the primary failure that triggered its fallback
    for n in notes:
        if n.get("task") != task:
            continue
        k = n.get("kind")
        base = {"robot": robot, "task": task, "t": n.get("t"), "source": "journal"}
        if k == "fallback_started":
            primary[n.get("skill")] = n.get("reason") or ""
        if k == "step":
            ok = bool(n.get("ok"))
            why = n.get("reason") or ""
            if not ok and why.startswith("fallback ") and n.get("skill") in primary:
                why = primary.pop(n.get("skill")) + " | " + why       # root cause = the primary failure, fallback is secondary
            recs.append(dict(base, stage=f"step:{n.get('i')}:{n.get('skill')}", outcome="ok" if ok else "fail",
                             cause=None if ok else cause_of(why), detail=why[:300]))
        elif k == "fallback_finished":
            res = n.get("result") or {}
            st = res.get("status")
            recs.append(dict(base, stage=f"fallback:{n.get('skill')}", outcome="ok" if st == "succeeded" else "fail",
                             cause=None if st == "succeeded" else f"fallback_{st}", detail=str(res.get("reason"))[:300]))
        elif k == "executive_finished":
            recs.append(dict(base, stage=f"executive:{n.get('task_kind') or n.get('executive')}", outcome="ok" if n.get("ok") else "fail",
                             cause=None if n.get("ok") else (cause_of(n.get("reason")) or f"executive_{n.get('status')}"),
                             detail=(n.get("reason") or "")[:300]))
        elif k == "reconciled":
            r = n.get("reason") or ""
            recs.append(dict(base, stage=f"reconcile:{n.get('i')}:{n.get('skill')}", outcome="ok" if r == "done" else "fail",
                             cause=None if r == "done" else "reconcile_ambiguous", detail=r[:300]))
        elif k == "safe_stop":
            recs.append(dict(base, stage="stop", outcome="fail", cause="lease_lost" if "lease" in str(n.get("reason")) else "stop",
                             detail=str(n.get("reason"))[:300]))
        elif k in ("takeover_blocked",):
            recs.append(dict(base, stage="takeover", outcome="fail", cause="takeover_blocked", detail=str(n.get("reason"))[:300]))
        elif k == "takeover_checked":
            recs.append(dict(base, stage="takeover", outcome="ok", cause=None, detail=str(n.get("result"))[:300]))
    return recs


def _event_records(task: str, evs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    recs = []
    for e in evs:
        k, prod, why = e.get("kind"), e.get("producer"), e.get("reason") or ""
        base = {"robot": prod, "task": task, "seq": e.get("seq"), "t": e.get("client_stamp"), "source": "event"}
        if k == "offer":
            recs.append(dict(base, stage="offer", outcome="ok", cause=None, detail=""))
        elif k == "claim":
            recs.append(dict(base, stage="claim", outcome="ok", cause=None, detail=""))
        elif k == "accept":
            recs.append(dict(base, stage="precondition", outcome="ok", cause=None, detail=""))
        elif k == "release":
            recs.append(dict(base, stage="precondition", outcome="fail", cause=cause_of(why), detail=why[:300]))
        elif k == "reject":
            st = "takeover" if ("claimant" in why or "takeover" in why) else "precondition"
            recs.append(dict(base, stage=st, outcome="fail", cause=cause_of(why), detail=why[:300]))
        elif k == "lease_expired":
            recs.append(dict(base, robot=e.get("expired_claim_of") or prod, stage="lease", outcome="fail", cause="lease_expired",
                             detail=f"lease of {e.get('expired_claim_of')} expired"))
        elif k == "fail":
            m = STEP_RE.match(why)
            st = f"step:{int(m.group(1))}:{m.group(2)}" if m else ("success_check" if "success not verified" in why else
                                                                    ("executive" if why.startswith("executive") else "task"))
            recs.append(dict(base, stage=st, outcome="fail", cause=cause_of(why.split(":", 1)[1] if m else why), detail=why[:300]))
        elif k == "complete":
            recs.append(dict(base, stage="complete", outcome="ok", cause=None, detail=""))
        elif k in ("expire", "expired"):
            recs.append(dict(base, stage="expiry", outcome="fail", cause="task_expired", detail=why[:300]))
        elif k == "cancel":
            recs.append(dict(base, stage="cancel", outcome="fail", cause="cancelled", detail=why[:300]))
    return recs


def actuation_from_events(evs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Commands announced in the shared log before dispatch ('progress' with payload about_to/cmd_id)."""
    out = []
    for e in evs:
        p = _payload(e)
        if e.get("kind") == "progress" and p.get("about_to"):
            out.append({"robot": e.get("producer"), "task": e.get("task_id"), "action": p.get("about_to"), "target": p.get("target"),
                        "cmd_id": p.get("cmd_id"), "token": e.get("token"), "seq": e.get("seq")})
    return out


def attribute_request(events: List[Dict[str, Any]], root: str, journals: Optional[Dict[str, List[Dict[str, Any]]]] = None,
                      tasks: Optional[Iterable[Dict[str, Any]]] = None) -> Dict[str, Any]:
    journals = journals or {}
    snap = {(t.get("task_id") or t.get("id")): t for t in (tasks or [])}
    tree = request_tree(events, root)
    # system events (lease_expired, expire) carry no client stamp: give them the time of the preceding event (by seq)
    tmap, last_t = {}, None
    for e in sorted(events, key=lambda e: e.get("seq") or 0):
        if e.get("client_stamp") is not None:
            last_t = float(e["client_stamp"])
        tmap[e.get("seq")] = last_t
    events = [dict(e, client_stamp=tmap.get(e.get("seq"))) if e.get("client_stamp") is None else e for e in events]
    per_task = []
    stages_all: List[Dict[str, Any]] = []
    acts_all = []
    for tid in tree:
        evs = sorted([e for e in events if e.get("task_id") == tid], key=lambda e: e.get("seq") or 0)
        kind = next((e.get("task_kind") for e in evs if e.get("task_kind")), None)
        recs = _event_records(tid, evs)
        jrecs = []
        for r, notes in journals.items():
            jrecs += _step_records(tid, notes, r)
        claimants = [e.get("producer") for e in evs if e.get("kind") == "claim"]
        status = (snap.get(tid) or {}).get("status") or next((e.get("status_after") for e in reversed(evs) if e.get("status_after")), None)
        acts = actuation_from_events(evs)
        acts_all += acts
        # merge: event records give the order; journal step/fallback records are attached to the claimant's attempt
        merged = recs + [dict(j, kind=kind) for j in jrecs]
        for m in merged:
            m.setdefault("kind", kind)
        if ORDER == "time":                  # v2: one timeline across the shared log (client stamp) and robot journals
            merged.sort(key=lambda m: (m.get("t") is None, m.get("t") or 0.0, 0 if m["source"] == "journal" else 1))
        stages_all += merged
        per_task.append({"task": tid, "kind": kind, "status": status, "claimants": claimants, "distinct_claimants": len(dict.fromkeys(claimants)),
                         "records": merged, "actuations": acts})
    root_status = next((t["status"] for t in per_task if t["task"] == root), None)
    terminal_fail = None
    first_fail = None
    recovered = []
    for t in per_task:
        fails = [r for r in t["records"] if r["outcome"] == "fail"]
        if fails and first_fail is None:
            first_fail = fails[0]
        if t["status"] in TERMINAL - {"completed"}:
            terminal_fail = terminal_fail or t
        elif fails:
            recovered += [dict(f, recovered_by=t["claimants"][-1] if t["claimants"] else None) for f in fails]
    done = all(t["status"] == "completed" for t in per_task) and bool(per_task)
    attribution = None
    if not done:
        bad = terminal_fail or next((t for t in per_task if t["status"] != "completed"), None)
        if bad is not None:
            fails = [r for r in bad["records"] if r["outcome"] == "fail"]
            last_claimant = bad["claimants"][-1] if bad["claimants"] else None
            if ORDER == "time":
                # v2 (post hoc, docs/results/strategies/S13_*): the LATEST failure on the shared timeline decides; if it is
                # the bare fail event of a step/executive, the same robot's journal record of that stage carries the root cause
                pick = fails[-1] if fails else None
                if pick is not None and pick["source"] == "event":
                    same = [r for r in fails if r["source"] == "journal" and r["robot"] == pick["robot"]
                            and (r["stage"] == pick["stage"] or (pick["stage"] == "executive" and r["stage"].startswith("executive:")))]
                    pick = same[-1] if same else pick
            else:
                # v1 (pre-registered 3b8b976): a journal step/executive/reconcile failure of the last claimant beats the
                # bare fail event, else the last failing record in (events, then journals) order
                jf = [r for r in fails if r["source"] == "journal" and r["stage"].startswith(("step:", "executive:", "reconcile:"))
                      and (last_claimant is None or r["robot"] == last_claimant)]
                pick = jf[0] if jf else (fails[-1] if fails else None)
            if pick is not None:
                secondary = [r for r in fails if r is not pick and r["source"] == "journal"]
                attribution = {"robot": pick["robot"], "task": bad["task"], "task_kind": bad["kind"], "stage": _stage_key(pick["stage"]),
                               "cause": pick["cause"], "detail": pick["detail"], "status": bad["status"],
                               "secondary": [{"stage": _stage_key(s["stage"]), "cause": s["cause"]} for s in secondary][:5]}
            else:
                attribution = {"robot": None, "task": bad["task"], "task_kind": bad["kind"], "stage": "unclaimed",
                               "cause": "no_claimant" if not bad["claimants"] else "unknown", "detail": "", "status": bad["status"],
                               "secondary": []}
    # repeated work: an (action, target) already actuated under an EARLIER claim token of the same task, i.e. work
    # redone after a handoff, lease expiry or restart (repeats inside one attempt are the recipe's own structure)
    repeated = []
    for t in per_task:
        first_token: Dict[Tuple[str, str], str] = {}
        for a in t["actuations"]:
            key = (a["action"], json.dumps(a["target"]))
            tok = a.get("token")
            if key not in first_token:
                first_token[key] = tok
            elif tok != first_token[key]:
                repeated.append({"task": t["task"], "action": a["action"], "target": a["target"], "robot": a["robot"],
                                 "first_token": first_token[key], "token": tok})
    handoffs = [t for t in per_task if t["distinct_claimants"] > 1]
    return {
        "root": root, "tasks": [{k: v for k, v in t.items() if k != "records"} for t in per_task],
        "stages": stages_all, "completed": done, "root_status": root_status, "attribution": attribution,
        "first_failure": first_fail, "recovered": recovered,
        "e4": {"completed": done, "tasks": len(per_task), "robots_involved": sorted({c for t in per_task for c in t["claimants"]}),
               "handoff_tasks": len(handoffs), "cross_robot_continuations": sum(1 for t in handoffs if t["status"] == "completed"),
               "actuations": len(acts_all), "repeated_actuations": len(repeated), "repeated": repeated,
               "robots_completing": sorted({t["claimants"][-1] for t in per_task if t["status"] == "completed" and t["claimants"]})},
    }


def _stage_key(stage: str) -> str:
    """Comparable stage label: step:<i>:<skill> (journal i is 0-based, the fail event's step i is 0-based too)."""
    return stage


def terminal_event_baseline(events, root: str, tasks=None) -> Optional[Dict[str, Any]]:
    tree = request_tree(events, root)
    snap = {(t.get("task_id") or t.get("id")): t for t in (tasks or [])}
    for tid in tree:
        st = (snap.get(tid) or {}).get("status")
        if st in TERMINAL - {"completed"} or (st and st != "completed"):
            evs = [e for e in events if e.get("task_id") == tid and e.get("kind") in ("fail", "reject", "release", "lease_expired", "expired", "cancel")]
            if not evs:
                return {"robot": None, "task_kind": (snap.get(tid) or {}).get("kind") or (snap.get(tid) or {}).get("task_kind"), "stage": None, "cause": None}
            e = evs[-1]
            robot = e.get("expired_claim_of") if e.get("kind") == "lease_expired" else e.get("producer")
            return {"robot": robot, "task_kind": e.get("task_kind"), "stage": None,
                    "cause": "lease_expired" if e.get("kind") == "lease_expired" else cause_of(e.get("reason"))}
    return None


def outcome_only_baseline(root: str, events, tasks) -> Optional[Dict[str, Any]]:
    tree = request_tree(events, root)
    snap = {(t.get("task_id") or t.get("id")): t for t in (tasks or [])}
    for tid in tree:
        t = snap.get(tid) or {}
        if t.get("status") and t.get("status") != "completed":
            return {"robot": t.get("claimed_by"), "task_kind": t.get("kind") or t.get("task_kind"), "stage": None, "cause": None}
    return None


def score(pred: Optional[Dict[str, Any]], truth: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Exact-match scoring per field. truth None = the request should complete (no attribution expected)."""
    if truth is None:
        ok = pred is None
        return {"robot": ok, "task_kind": ok, "stage": ok, "cause": ok, "all": ok}
    if pred is None:
        return {"robot": False, "task_kind": False, "stage": False, "cause": False, "all": False}
    r = {k: (pred.get(k) == truth.get(k)) for k in ("robot", "task_kind", "stage", "cause")}
    r["all"] = all(r.values())
    return r
