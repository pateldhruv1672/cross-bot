"""G1 skill-layer call used by the G1 executors (Navigation and the skill worker). The skills themselves (walk, pick(tray),
carry, place) belong to the G1 executor owner (branch g1/tray-fix) behind the body backend; this only dispatches ONE step
with the core's fencing and lease rules and keeps the body's own report (facts, telemetry) for the Tray verifier.

Same as core ExecutorAgent (fencing -> body -> ingest with the backend's provenance -> progress), except that the result
also carries the backend's reported facts and telemetry (core BodyAdapter.execute drops them; request filed)."""
from __future__ import annotations

import time
from typing import Any, Dict

from crossbot.agents.team.core import HandoverTools, step_for


def execute(ctx, state: Dict[str, Any], skill: str, params: Dict[str, Any], agent: str, extra_args: Dict[str, Any] = None) -> Dict[str, Any]:
    """extra_args (e.g. route) are added to the dispatched step AFTER Safety checked the planner's params; the live executor
    receives them as params (physics bridge), the symbolic world ignores them (reported as ignored_args)."""
    task = state.get("task") or {}
    ho = HandoverTools(ctx)
    if task.get("token"):
        lost = ho.still_mine(task, task["token"])
        if lost:
            return {"success": False, "failure_reason": "not executed: " + lost, "not_executed": True, "skill": skill, "params": params}
    t0 = time.time()
    try:
        step = step_for(ctx.catalog, skill, params)
        step["args"] = {**(step.get("args") or {}), **(extra_args or {})}
        out = ctx.body.c.execute(step)
    except Exception as e:                                  # backend down: a failed step, never a crash of the team
        out = {"success": False, "failure_reason": f"body error {type(e).__name__}: {e}"}
    seen = out.get("seen_facts") or out.get("facts") or []
    n = ctx.body.ingest(out, seen) if out.get("success") else 0
    phys = out.get("physics") or {}
    tel = dict(phys.get("telemetry") or out.get("telemetry") or {})
    meas = phys.get("measured") or {}
    hc = meas.get("hand_contact_N")
    if isinstance(hc, dict) and "hands_in_contact" not in tel:      # G1 live executor: hand contact forces (robot-side sensing)
        tel["hands_in_contact"] = sum(1 for v in hc.values() if isinstance(v, (int, float)) and v > 1.0)
        tel["hand_contact_N"] = hc
    if meas.get("carry_tilt_max_deg_truth") is not None:             # simulator truth: kept for scoring, never used as sensing
        tel["truth_tray_tilt_deg_max"] = meas["carry_tilt_max_deg_truth"]
    if phys.get("sim_t0") is not None and phys.get("sim_t1") is not None:
        tel.setdefault("sim_time_s", round(phys["sim_t1"] - phys["sim_t0"], 3))
    rec = {"op": "execute", "skill": skill, "params": dict(params), "success": bool(out.get("success")), "failure_reason": out.get("failure_reason"),
           "backend": out.get("backend") or ctx.body.contract.get("backend"), "evidence": list(out.get("evidence") or []), "facts_written": n,
           "wall_s": round(time.time() - t0, 3), "sim_time_s": out.get("sim_time_s") or phys.get("sim_time_s"),
           "facts": list(out.get("facts") or []), "telemetry": tel,
           "entities": [{k: e.get(k) for k in ("id", "type", "label")} for e in (out.get("entities") or [])],
           "dispatched_extra": sorted((extra_args or {}).keys()), "dispatched_step": step if "step" in locals() else None,
           "physics": ({k: phys.get(k) for k in ("seq", "executor", "measured", "sim_t0", "sim_t1", "wall_s", "mode", "bridge_wait_s")} if phys else None)}
    for f in (phys.get("fallbacks") or out.get("fallbacks") or []):                 # skill-layer fallbacks: never silent
        f = f if isinstance(f, dict) else {"id": str(f)}
        ctx.journal("fallback", id=f.get("id"), where=f"skill layer {skill}: " + str(f.get("where") or ""), why=str(f.get("why") or ""))
    rec["fallbacks"] = list(phys.get("fallbacks") or out.get("fallbacks") or [])
    ctx.body.calls.append({k: v for k, v in rec.items() if k not in ("facts", "telemetry")})
    if task.get("token") and state.get("phase") in ("accepted", "running"):
        k = sum(1 for h in state.get("history") or [] if h.get("executed")) + 1
        try:
            ho.progress(task, task["token"], {"step": k, "skill": skill, "params": params, "ok": rec["success"], "agent": agent}, k)
        except Exception as e:
            rec["progress_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return rec
