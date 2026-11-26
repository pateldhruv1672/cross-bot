"""G1 skill-layer adapter. The skills themselves (walk, pick(tray), carry, place) belong to the G1 executor owner
(branch g1/tray-fix); this module only sends one step to whatever body backend the robot has (symbolic world, or the
live Isaac executor through the physics bridge) and returns its result. No decisions here."""
from __future__ import annotations

import time
from typing import Any, Dict


def to_step(catalog, skill: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Catalog call -> body step, same form as the robot runtime (first parameter is the target unless it is a list)."""
    fp = catalog.get(skill).first_param()
    in_args = fp is None or isinstance(params.get(fp), list)
    return {"action": skill, "target": None if in_args else params.get(fp),
            "args": {k: v for k, v in params.items() if in_args or k != fp}}


def run(ctx, skill: str, params: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    try:
        out = ctx.body.execute(to_step(ctx.catalog, skill, params))
    except Exception as e:                                  # backend down: a failed step, never a crash of the team
        out = {"success": False, "failure_reason": f"body error {type(e).__name__}: {e}", "facts": [], "entities": [], "evidence": []}
    return {"skill": skill, "params": dict(params), "ok": bool(out.get("success")), "reason": out.get("failure_reason"),
            "backend": out.get("backend") or (getattr(ctx.body.b, "contract", {}) or {}).get("backend"),
            "telemetry": (out.get("physics") or {}).get("telemetry") or out.get("telemetry") or {},
            "t0": t0, "t1": time.time(), "raw": out}
