"""Memory audit agent (G1). Core MemoryAuditNode (expected effects of the step vs fresh shared memory, provenance-tagged
audit record, conflicts to ("world", "conflicts")) plus the G1 checks on what the task relies on:

  freshness  the task's freshness-bounded facts (e.g. sitting_at(guest, table) within 60 s) are re-checked after every step;
             when one has gone stale the planner is told, with the ways to refresh it (own observation skills, or the
             handover kinds whose goal re-observes that predicate). Expected vs observed for the guest's table as well.
  conflicts  two CURRENT values for one functional predicate (two robots recorded the guest at different tables).
Records: ("robot", <id>, "audit") from core, ("robot", <id>, "freshness") here."""
from __future__ import annotations

import time
from typing import Any, Dict, List

from crossbot.agents.team.core import MemoryAuditNode

from . import memory as M


def refresh_options(ctx, stale: List[str]) -> List[Dict[str, Any]]:
    preds = sorted({s.split("(", 1)[0].strip() for s in stale})
    own = [s for s in ("survey", "inspect") if s in ctx.caps]
    out = []
    for p in preds:
        kinds = [name for name, k in ctx.pack.handovers.items() if any(str(a).split("(", 1)[0].strip() == p for a in (k.success or []))]
        out.append({"predicate": p, "own_skills": own, "handover_kinds": kinds})
    return out


def freshness_report(ctx, task: Dict[str, Any]) -> Dict[str, Any]:
    k = ctx.pack.handovers.get(task.get("kind")) if task else None
    if k is None:
        return {}
    bounded = [a for a in k.preconditions or [] if str(a).split("(", 1)[0].strip() in (k.freshness_s or {})]
    params = (task.get("payload") or {}).get("params") or task.get("env") or {}
    r = M.freshness_check(ctx.mem(), bounded, params, k.freshness_s, block_g=ctx.canvas.g)
    env = {kk: v for kk, v in r.env.items() if not str(kk).startswith("_")}
    moved = {kk: {"accepted_with": task.get("env", {}).get(kk), "memory_now": env.get(kk)} for kk in env
             if kk in (task.get("env") or {}) and kk not in params and env.get(kk) != task["env"].get(kk)}
    return {"t": time.time(), "atoms": bounded, "ok": bool(r.ok), "stale": list(r.stale), "missing": list(r.missing), "env": env,
            "changed_since_accept": moved, "refresh_options": refresh_options(ctx, r.stale) if r.stale else [],
            "conflicts": M.conflicts(ctx.canvas.g)}


class G1MemoryAudit(MemoryAuditNode):
    def run(self, state):
        out = super().run(state)
        task = state.get("task") or {}
        rep = freshness_report(self.ctx, task)
        if not rep:
            return out
        if self.ctx.store is not None:
            self.ctx.store.put(("robot", self.ctx.robot, "freshness"), f"{int(rep['t'] * 1000)}", rep)
        msgs = []
        if rep["stale"] or rep["missing"]:
            msgs.append("Memory audit: task facts NOT fresh: " + "; ".join(rep["stale"] + rep["missing"])
                        + f". Ways to refresh: {rep['refresh_options']}")
        if rep["changed_since_accept"]:
            msgs.append(f"Memory audit: memory changed since you accepted: {rep['changed_since_accept']}")
        if rep["conflicts"]:
            msgs.append("Memory audit: conflicting facts: " + "; ".join(f"{c['predicate']}({c['subject']}) = {c['values']} by {c['observers']}"
                                                                          for c in rep["conflicts"][:3]))
        if msgs:
            out["feedback"] = ((out.get("feedback") or "") + " " + " ".join(msgs)).strip()[:1500]
        out["scratch"] = {"freshness": {k: rep[k] for k in ("ok", "stale", "missing", "env", "changed_since_accept")}}
        return out
