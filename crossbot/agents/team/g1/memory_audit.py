"""Memory audit agent (G1). Core MemoryAuditNode (expected effects of the step vs fresh shared memory, provenance-tagged
audit record, conflicts to ("world", "conflicts")) plus the G1 checks on what the task relies on:

  freshness  the task's freshness-bounded facts (e.g. sitting_at(guest, table) within 60 s) are re-checked after every step;
             when one has gone stale the planner is told, with the ways to refresh it (own observation skills, or the
             handover kinds whose goal re-observes that predicate). Expected vs observed for the guest's table as well.
  conflicts  two CURRENT values for one functional predicate (two robots recorded the guest at different tables).
  entities   (F5) every entity the step's observation reported is registered with type, label and the backend's source by
             the skill-layer ingest; the audit records those registrations, and checks that every id the task's facts
             refer to (e.g. table_b in sitting_at(guest_1, table_b)) is REGISTERED. If not, the planner is told which
             observation registers it (survey of the region the map places it in); Safety only accepts registered ids.
Records: ("robot", <id>, "audit") from core, ("robot", <id>, "freshness") here."""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from crossbot.agents.team.core import MemoryAuditNode

from . import memory as M


def refresh_options(ctx, stale: List[str]) -> List[Dict[str, Any]]:
    preds = sorted({s.split("(", 1)[0].strip() for s in stale})
    from .rules import live_skills
    live = live_skills()
    own = [s for s in ("survey", "inspect") if s in ctx.caps and (live is None or s in live)]
    out = []
    for p in preds:
        kinds = [name for name, k in ctx.pack.handovers.items() if any(str(a).split("(", 1)[0].strip() == p for a in (k.success or []))]
        out.append({"predicate": p, "own_skills": own, "handover_kinds": kinds})
    return out


def _in_poly(p, poly) -> bool:
    x, y, inside = p[0], p[1], False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-9) + x1:
            inside = not inside
    return inside


def unregistered(ctx, task: Dict[str, Any], env: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Ids the task relies on (params + bindings) that current facts mention but shared memory has not registered."""
    g, pri = ctx.canvas.g, M.priors(ctx.pack)
    ids = {v for v in list(((task.get("payload") or {}).get("params") or {}).values()) + list(env.values()) if isinstance(v, str)}
    out = []
    for i in sorted(ids):
        if i in g.entities or i in g.regions:
            continue
        refs = [f for f in M.current(g) if f.obj == i or f.subject == i]
        if not refs:
            continue
        p = M.position(g, pri, i)
        pt = lambda v: (float(v["x"]), float(v["y"])) if isinstance(v, dict) else (float(v[0]), float(v[1]))
        region = None
        for rid, r in g.regions.items():
            try:
                if p and getattr(r, "polygon", None) and _in_poly(p[:2], [pt(v) for v in r.polygon]):
                    region = rid; break
            except Exception:
                continue
        f = max(refs, key=lambda x: x.valid_from)
        out.append({"id": i, "referenced_by": f"{f.predicate}({f.subject}, {f.obj})", "observer": f.observer, "source": f.source,
                    "observe_with": [{"skill": "survey", "params": {"targets": [region]}}] if region else [],
                    "region_hint_source": "map layout" if region else None})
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
            "unregistered": unregistered(ctx, task, {**(task.get("env") or {}), **env}),
            "changed_since_accept": moved, "refresh_options": refresh_options(ctx, r.stale) if r.stale else [],
            "conflicts": M.conflicts(ctx.canvas.g)}


class G1MemoryAudit(MemoryAuditNode):
    def run(self, state):
        out = super().run(state)
        task = state.get("task") or {}
        res = state.get("result") or {}
        if res.get("entities") and self.ctx.store is not None:          # F5: registrations made by this step's observation
            self.ctx.store.put(("robot", self.ctx.robot, "registered"), f"{int(time.time() * 1000)}",
                               {"step": (state.get("step") or {}).get("skill"), "entities": res["entities"], "source": res.get("backend")})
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
        if rep["unregistered"]:
            self.ctx.journal("unregistered_reference", items=rep["unregistered"])
            msgs.append("Memory audit: these ids are referenced by facts but NOT registered in memory, so no skill may target them yet; "
                        "observe them first: " + json.dumps(rep["unregistered"]))
        if rep["conflicts"]:
            msgs.append("Memory audit: conflicting facts: " + "; ".join(f"{c['predicate']}({c['subject']}) = {c['values']} by {c['observers']}"
                                                                          for c in rep["conflicts"][:3]))
        if msgs:
            out["feedback"] = ((out.get("feedback") or "") + " " + " ".join(msgs)).strip()[:1500]
        out["scratch"] = {"freshness": {k: rep[k] for k in ("ok", "stale", "missing", "env", "changed_since_accept")}}
        return out
