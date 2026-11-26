"""G1 skill-layer call used by the G1 executors (Navigation and the skill worker). The skills themselves (walk, pick(tray),
carry, place) belong to the G1 executor owner (branch g1/tray-fix) behind the body backend; this only dispatches ONE step
with the core's fencing and lease rules and keeps the body's own report (facts, telemetry) for the Tray verifier.

Same as core ExecutorAgent (fencing -> body -> ingest with the backend's provenance -> progress), except that the result
also carries the backend's reported facts and telemetry (core BodyAdapter.execute drops them; request filed)."""
from __future__ import annotations

import time
from typing import Any, Dict

from crossbot.agents.team.core import HandoverTools, step_for


def execute(ctx, state: Dict[str, Any], skill: str, params: Dict[str, Any], agent: str) -> Dict[str, Any]:
    task = state.get("task") or {}
    ho = HandoverTools(ctx)
    if task.get("token"):
        lost = ho.still_mine(task, task["token"])
        if lost:
            return {"success": False, "failure_reason": "not executed: " + lost, "not_executed": True, "skill": skill, "params": params}
    t0 = time.time()
    try:
        out = ctx.body.c.execute(step_for(ctx.catalog, skill, params))
    except Exception as e:                                  # backend down: a failed step, never a crash of the team
        out = {"success": False, "failure_reason": f"body error {type(e).__name__}: {e}"}
    seen = out.get("seen_facts") or out.get("facts") or []
    n = ctx.body.ingest(out, seen) if out.get("success") else 0
    phys = out.get("physics") or {}
    rec = {"op": "execute", "skill": skill, "params": dict(params), "success": bool(out.get("success")), "failure_reason": out.get("failure_reason"),
           "backend": out.get("backend") or ctx.body.contract.get("backend"), "evidence": list(out.get("evidence") or []), "facts_written": n,
           "wall_s": round(time.time() - t0, 3), "sim_time_s": out.get("sim_time_s") or phys.get("sim_time_s"),
           "facts": list(out.get("facts") or []), "telemetry": phys.get("telemetry") or out.get("telemetry") or {}}
    ctx.body.calls.append({k: v for k, v in rec.items() if k not in ("facts", "telemetry")})
    if task.get("token") and state.get("phase") in ("accepted", "running"):
        k = sum(1 for h in state.get("history") or [] if h.get("executed")) + 1
        try:
            ho.progress(task, task["token"], {"step": k, "skill": skill, "params": params, "ok": rec["success"], "agent": agent}, k)
        except Exception as e:
            rec["progress_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return rec
