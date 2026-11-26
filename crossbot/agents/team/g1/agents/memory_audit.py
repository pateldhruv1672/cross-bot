"""Memory audit agent (G1). Code only; it keeps the team's picture of shared memory honest.

sense       reload shared memory; read the handover log; offered tasks this body could take; for the active task: are the
            preconditions true AND fresh enough (per-predicate bounds of the task kind), does the goal hold; conflicting
            facts (two current values for one functional predicate); for every stale fact, the ways it could be refreshed
            (this robot's own observation skills, or a handover kind whose goal re-observes that predicate).
after_step  write what the executed skill reported to shared memory with the backend's provenance (never relabelled),
            then compare the skill's expected effects (catalog) with what memory now holds: expected vs observed.

Audit records go to the LangGraph Store under ("robot", <id>, "audit")."""
from __future__ import annotations

import time
from typing import Any, Dict, List

from langgraph.config import get_store
from langgraph.graph import END, START, StateGraph

from crossbot.tasks import handover as H

from .. import memory as M
from ..state import AuditOut, G1State, msg

AGENT = "memory_audit"


def _res(r) -> Dict[str, Any]:
    return {"ok": bool(r.ok), "missing": list(r.missing), "stale": list(r.stale), "env": dict(r.env), "checked": list(r.checked)}


def refresh_options(ctx, stale: List[str]) -> List[Dict[str, Any]]:
    """Ways to refresh each stale predicate: own observation skills, or handover kinds whose goal is that predicate."""
    preds = {s.split("(", 1)[0].strip() for s in stale}
    own = [s for s in ("survey", "inspect") if s in ctx.caps]
    kinds = [name for name, k in ctx.pack.handovers.items() if any(str(a).split("(", 1)[0].strip() in preds for a in (k.success or []))]
    return [{"predicate": p, "own_skills": own, "handover_kinds": kinds} for p in sorted(preds)]


def build(ctx):
    def after_step(state: G1State):
        ex = state.get("exec") or {}
        raw = ex.get("raw") or {}
        written = 0
        if raw.get("success") and ex.get("skill") not in ("survey", "inspect"):       # GuardedBody already wrote observations
            written = ctx.body.ingest(raw, raw.get("facts") or [], extra_evidence=list(raw.get("evidence") or []))
        ctx.refresh()
        ok, ev, missing = H.effects_hold(ctx.mem(), ctx.catalog, ex.get("skill"), ex.get("params") or {}, ctx.me, block_g=ctx.canvas.g) \
            if ex.get("ok") else (False, [], ["skill reported failure: " + str(ex.get("reason"))])
        rec = {"t": time.time(), "skill": ex.get("skill"), "params": ex.get("params"), "reported_ok": ex.get("ok"),
               "facts_written": written, "expected_effects_hold": bool(ok), "evidence": ev, "missing": missing,
               "provenance": (getattr(ctx.body.b, "contract", {}) or {}).get("backend")}
        get_store().put(("robot", ctx.me, "audit"), f"step-{int(rec['t'] * 1000)}", rec)
        ctx.note(AGENT, "expected_vs_observed", skill=ex.get("skill"), ok=bool(ok), reason="; ".join(missing)[:300])
        notes = [] if ok else [msg(AGENT, f"after {ex.get('skill')}{ex.get('params')}: expected effects NOT in memory: {'; '.join(missing)[:300]}")]
        return {"audit": {**(state.get("audit") or {}), "after_step": rec}, "notes": notes}

    def sense(state: G1State):
        ctx.refresh()
        g, full, now = ctx.mem(), ctx.canvas.g, time.time()
        task, phase = state.get("task"), state.get("phase") or "idle"
        audit: Dict[str, Any] = {"t": now, "conflicts": M.conflicts(full), "after_step": (state.get("audit") or {}).get("after_step")}
        notes = []
        if task:
            k = ctx.pack.handovers[task["kind"]]
            pre = _res(M.freshness_check(g, k.preconditions, task["params"], k.freshness_s, block_g=full))
            if phase != "idle" and phase != "claimed":
                # once accepted, 'not held_by(tray, *)' is expected to become false; re-check only the bounded facts
                bounded = [a for a in k.preconditions if str(a).split("(", 1)[0].strip() in (k.freshness_s or {})]
                pre = _res(M.freshness_check(g, bounded, task["params"], k.freshness_s, block_g=full))
            suc = _res(M.freshness_check(g, k.success, {**task["params"], **(task.get("env") or {})}, {}, block_g=full))
            audit.update(preconditions=pre, success=suc, freshness_s=dict(k.freshness_s or {}))
            if pre["stale"]:
                audit["refresh_options"] = refresh_options(ctx, pre["stale"])
            st = ctx.log.get(task["id"]) or {}
            audit["task_status"] = {"status": st.get("status"), "claimed_by": st.get("claimed_by"),
                                    "lease_left_s": round(float(st.get("lease_until") or 0) - now, 1) if st.get("lease_until") else None}
            req = task.get("requested")
            if req:
                rs = ctx.log.get(req["task"]) or {}
                audit["requested_observation"] = {"task": req["task"], "kind": req["kind"], "status": rs.get("status"), "claimed_by": rs.get("claimed_by")}
        offers = ctx.offered() if phase == "idle" else []
        if audit["conflicts"]:
            notes.append(msg(AGENT, "conflicting current facts: " + "; ".join(f"{c['predicate']}({c['subject']}) = {c['values']} by {c['observers']}" for c in audit["conflicts"][:4])))
        get_store().put(("robot", ctx.me, "audit"), "latest", {k2: v for k2, v in audit.items() if k2 != "after_step"})
        ctx.note(AGENT, "sense", task=(task or {}).get("id"), ok=(audit.get("preconditions") or {}).get("ok"),
                 reason="; ".join((audit.get("preconditions") or {}).get("stale") or [])[:300] or None)
        return {"audit": audit, "offers": offers, "audit_mode": "sense", "notes": notes}

    def route(state: G1State):
        return "after_step" if state.get("audit_mode") == "after_step" else "sense"

    g = StateGraph(G1State, output_schema=AuditOut)
    g.add_node("after_step", after_step)
    g.add_node("sense", sense)
    g.add_conditional_edges(START, route, {"after_step": "after_step", "sense": "sense"})
    g.add_edge("after_step", "sense")
    g.add_edge("sense", END)
    return g.compile()
