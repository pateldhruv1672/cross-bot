"""Go2 team on the shared core API (crossbot/agents/team/CONTRACT.md): five agents.

  go2_planner          Qwen3.5-35B. Handover tasks (locate_person) as goal-level plans; with no task it decides itself
                       WHEN and WHERE to survey from memory (customer registry staleness, unseen regions, door events,
                       open requests of other robots) and logs the reason. Pack standing duties are not read in team mode
                       (baseline flag CROSSBOT_GO2_PACK_DUTY=1 brings them back, labelled fallback F2).
  go2_exploration      worker for survey / locate_person / navigate_to / explore_frontier / inspect on the body
                       (live: map-based next-best views + A* in the Isaac executor; symbolic: the world service).
  go2_customer_memory  verifier after survey and locate_person: the LangGraph customer-memory agent (customer_memory.py)
                       decides who each perceived person is (position + Qwen appearance re-identification, duplicate views,
                       arrivals, departures); registry persisted in the shared Store ("world", "customers").
  go2_safety           hard rules (SafetyNode): no navigation onto a remembered customer's place, no motion while a person
                       is in the doorway on a door event, plus the core base rules.
  go2_audit            MemoryAuditNode + registry consistency (two present customers on one seat -> conflict).
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Optional

from ..core import AgentSpec, ExecutorAgent, MemoryAuditNode, PlannerAgent, RobotTeam, SafetyNode, VerifierAgent
from .customer_memory import Registry, build_customer_memory_agent

CUSTOMERS = ("world", "customers")
FALLBACKS: List[Dict[str, str]] = []      # every fallback used in this process: {id, where, why} (also journalled)


def fallback(ctx, fid: str, where: str, why: str):
    rec = {"id": fid, "where": where, "why": why}
    if rec not in FALLBACKS:
        FALLBACKS.append(rec)
        ctx.journal("fallback_used", **rec)


# ------------------------------------------------------------------ shared registry (Store-backed)
class StoreRegistry(Registry):
    """Customer registry whose long-term copy is the shared Store ("world", "customers"), plus a local file."""

    def __init__(self, ctx):
        self.ctx = ctx
        super().__init__(os.path.join(str(ctx.state_dir), ctx.robot, "customer_registry.json"))
        try:
            for it in ctx.store.search(CUSTOMERS, limit=500) if ctx.store is not None else []:
                if it.key not in ("_meta",):
                    self.customers.setdefault(it.key, dict(it.value))
            meta = ctx.store.get(CUSTOMERS, "_meta") if ctx.store is not None else None
            if meta:
                self.observed = list(meta.value.get("observed_points") or self.observed)
                self.surveyed |= set(meta.value.get("surveyed_regions") or [])
        except Exception as e:
            ctx.journal("registry_load_error", reason=f"{type(e).__name__}: {e}")

    def save(self):
        super().save()
        if self.ctx.store is None:
            return
        for cid, c in self.customers.items():
            self.ctx.store.put(CUSTOMERS, cid, {**c, "registered_by": self.ctx.robot})
        self.ctx.store.put(CUSTOMERS, "_meta", {"observed_points": self.observed[-400:], "surveyed_regions": sorted(self.surveyed),
                                                 "saved_at": time.time()})


# ------------------------------------------------------------------ planner
class Go2Planner(PlannerAgent):
    duty_every_s = 30.0

    def duty_step(self, state) -> Optional[Dict[str, Any]]:
        if os.environ.get("CROSSBOT_GO2_PACK_DUTY") == "1":                          # baseline only
            for d in self.ctx.pack.duties:
                if d.skill == "survey":
                    fallback(self.ctx, "F2", "go2_planner.duty_step", "CROSSBOT_GO2_PACK_DUTY=1: pack standing survey duty (baseline)")
                    return {"skill": "survey", "params": dict(d.params), "why": "pack standing duty (baseline flag)"}
        reg = self.ctx.extra.get("registry")
        now = time.time()
        surveys = self.ctx.extra.setdefault("surveys", {})          # region -> last survey wall time (this robot)
        regions = sorted(getattr(self.ctx.canvas.g, "regions", {}) or {}) or ["seating_area"]
        cust = {k: v for k, v in (reg.customers if reg else {}).items()}
        self.ctx.refresh()
        doors = sorted({f"{f.subject}={f.obj}" for f in self.ctx.mem().facts.values()
                        if f.predicate in ("door_state",) and f.valid_to is None})
        try:
            from ..core import HandoverTools
            offers = [{"kind": o.get("kind"), "params": (o.get("payload") or {}).get("params")} for o in HandoverTools(self.ctx).open_offers()][:6]
        except Exception:
            offers = []
        lines = "\n".join(f"- {cid}: {c.get('status')}, table {c.get('table')}, last seen {int(now - c['last_seen_wall'])} s ago"
                          if c.get("last_seen_wall") else f"- {cid}: {c.get('status')}, table {c.get('table')}" for cid, c in cust.items()) or "none yet"
        last = "\n".join(f"- {r}: {('%d s ago' % int(now - surveys[r])) if r in surveys else 'never'}" for r in regions)
        prompt = f"""You are the planner of the Go2 quadruped in a cafe. Nobody gives you a task right now. Decide whether to look around now, and where.
Your job: keep the shared customer memory true (who is in the cafe, where they sit, who arrived, who left) so the other robots can serve them.
Regions you can survey: {regions}
When you last surveyed each region:
{last}
Customers in memory:
{lines}
Door states in memory: {doors or 'unknown'}
Open requests from other robots: {json.dumps(offers) if offers else 'none'}
Rules of thumb: survey a region that was never surveyed; re-survey where customers sit when your knowledge is older than about 60 s or a door event suggests someone arrived or left; otherwise stay idle (surveys cost time and battery).
Answer only JSON: {{"plan": [{{"skill": "survey", "params": {{"targets": ["<region>"]}}}}] or [], "why": "<one sentence>"}}"""
        try:                                   # core predict step: candidate steps with predicted effects (if any apply with no task)
            cand = self.candidates_text(state)
            if cand:
                prompt += "\n\n" + cand
        except Exception as e:
            self.ctx.journal("candidates_text_unavailable", reason=f"{type(e).__name__}: {e}")
        out, txt, dt = self.ctx.planner.ask_json(prompt, key="plan")
        plan = (out or {}).get("plan") or []
        step = plan[0] if plan and isinstance(plan[0], dict) else None
        if out and not out.get("why"):
            out["why"] = out.get("reasoning")         # core answer schema carries {reasoning, plan}
        self.ctx.journal("duty_decision", planner=getattr(self.ctx.planner, "model", "?"), latency_s=round(dt, 1), why=(out or {}).get("why"),
                         step=step, regions=regions, customers=len(cust))
        if not step or step.get("skill") != "survey":
            return None
        tg = [t for t in ((step.get("params") or {}).get("targets") or []) if t in regions] or None
        if not tg:
            return None
        for r in tg:
            surveys[r] = now
        return {"skill": "survey", "params": {"targets": tg}, "why": (out or {}).get("why") or "planner decided to survey"}


# ------------------------------------------------------------------ exploration worker
class Go2Exploration(ExecutorAgent):
    def run(self, state):
        self.ctx.extra["step_t0"] = time.time()
        out = super().run(state)
        res = (out or {}).get("result") or {}
        if self.ctx.body.privileged:
            fallback(self.ctx, "F7", "go2_exploration", "symbolic world: robot pose and visibility from the world service (privileged_sim); live executor uses map views + A*, simulator base pose (labelled)")
        self.ctx.extra["last_survey_t"] = time.time()
        return out


# ------------------------------------------------------------------ customer memory (verifier)
class Go2CustomerMemory(VerifierAgent):
    """Runs the customer-memory LangGraph subgraph on what this survey perceived."""

    def detections(self, state):
        res = state.get("result") or {}
        measured = res.get("measured") or {}
        if measured.get("persons") is not None:                      # live executor: perception only (no identities)
            return [{"k": i, "xy": p["position"][:2], "table": p.get("table"), "seat": p.get("nearest_seat"),
                     "posture": p.get("posture"), "appearance": p.get("appearance") or p.get("description")}
                    for i, p in enumerate(measured["persons"])], [], "live"
        # symbolic world: persons are reported as sitting_at(<scenario id>, table) facts. The scenario id is NOT used as
        # identity: only the place is kept (table centre from the map priors), identity comes from the registry.
        pri = self.ctx.extra.get("priors") or {}
        dets, vis = [], []
        obs = self.ctx.body.observe(full=True)          # everything the Go2 perceives now (not only changes since last time)
        seen = [f for f in obs.get("facts") or [] if f.get("predicate") == "sitting_at"]
        for f in seen:
            tb = pri.get(f.get("obj")) or {}
            if not tb.get("pos"):
                self.ctx.journal("customer_memory_skip", reason=f"sitting_at object {f.get('obj')!r} is not a mapped table")
                continue
            p = tb["pos"][:2]
            n_here = sum(1 for d in dets if d["table"] == f.get("obj"))
            dets.append({"k": len(dets), "xy": [float(p[0]) + 0.7 * n_here, float(p[1])], "table": f.get("obj"), "posture": "sitting",
                         "appearance": None})
        for tid, tb in pri.items():
            if tb.get("type") == "table" and tb.get("pos"):
                vis.append(list(tb["pos"][:2]))
        fallback(self.ctx, "F6", "go2_customer_memory (symbolic)", "symbolic world reports seated persons by scenario id; the id is dropped and only the table is kept (no appearance in symbolic mode)")
        return dets, vis, "symbolic"

    def check(self, state) -> Optional[str]:
        res = state.get("result") or {}
        if not res.get("success"):
            return None
        reg = self.ctx.extra["registry"]
        dets, vis, mode = self.detections(state)
        regions = list(((state.get("step") or {}).get("params") or {}).get("targets") or ["seating_area"])
        out = self.ctx.extra["cm_agent"].invoke({"detections": dets, "visible": vis, "regions": regions, "t": round(time.time(), 2)})
        now = time.time()
        for d in out["decisions"]:
            c = reg.customers.get(d["id"])
            if c is not None:
                c["last_seen_wall"] = now if d.get("decision") != "left" else c.get("last_seen_wall")
        reg.save()
        if self.ctx.store is not None:          # identities the Go2 decided, as shared facts (source perception/inference)
            for d in out["decisions"]:
                c = reg.customers.get(d["id"]) or {}
                if d.get("decision") == "left":
                    self.ctx.store.put(("world",), f"go2:left:{d['id']}", {"subject": d["id"], "predicate": "left", "obj": c.get("table") or "cafe",
                                                                          "source": "perception" if mode == "live" else "privileged_sim"})
                else:
                    self.ctx.store.put(("world",), f"go2:at:{d['id']}", {"subject": d["id"], "predicate": "customer_at", "obj": c.get("table"),
                                                                         "source": "perception" if mode == "live" else "privileged_sim"})
        self.ctx.journal("customer_memory", mode=mode, decisions=out["decisions"], log=out.get("log"), n_customers=len(reg.customers))
        return None


# ------------------------------------------------------------------ safety rules
def rule_not_onto_customer(step, state, ctx):
    if step.get("skill") not in ("navigate_to",):
        return None
    tgt = (step.get("params") or {}).get("target")
    reg = ctx.extra.get("registry")
    if reg and tgt in reg.customers and reg.customers[tgt].get("status") == "present":
        return f"navigate_to a person ({tgt}) is not allowed: keep clearance, survey or inspect from a viewpoint instead"
    return None


def rule_doorway_clear(step, state, ctx):
    if step.get("skill") not in ("navigate_to", "explore_frontier", "survey"):
        return None
    for f in ctx.mem().facts.values():
        if f.predicate == "in_doorway" and f.valid_to is None:
            return f"{f.subject} is in the doorway: wait until the doorway is clear"
    return None


class Go2Audit(MemoryAuditNode):
    def run(self, state):
        out = super().run(state)
        reg = self.ctx.extra.get("registry")
        if reg is not None:
            seats = {}
            for cid, c in reg.customers.items():
                if c.get("status") == "present" and c.get("seat"):
                    seats.setdefault(c["seat"], []).append(cid)
            for seat, ids in seats.items():
                if len(ids) > 1 and self.ctx.store is not None:
                    self.ctx.store.put(("world", "conflicts"), f"go2:seat:{seat}", {"robot": self.ctx.robot, "conflict": f"{ids} on one seat {seat}", "t": time.time()})
        return out


def build_team(ctx) -> RobotTeam:
    try:
        ctx.extra["priors"] = {e["id"] if isinstance(e, dict) else e.id: (e if isinstance(e, dict) else e.__dict__)
                               for e in ctx.pack.load_priors().entities}
    except Exception:
        ctx.extra["priors"] = {}
    reg = StoreRegistry(ctx)
    ctx.extra["registry"] = reg
    llm = None
    if getattr(ctx, "planner", None) is not None:
        def llm(prompt, _p=ctx.planner):
            from ..core import last_json
            txt, _ = _p.ask(prompt)
            if "===== ANSWER =====" in txt:              # thinking-mode reply: parse the answer, never the reasoning
                txt = txt.split("===== ANSWER =====", 1)[1]
            s, e = txt.find("{"), txt.rfind("}")
            try:
                return json.loads(txt[s:e + 1]) if s >= 0 else None
            except Exception:
                return None
    ctx.extra["cm_agent"] = build_customer_memory_agent(reg, llm=llm, arrival_id=None)
    planner = Go2Planner(AgentSpec("go2_planner", "planner", "goal-level planner; decides when and where to survey from memory",
                                   tools=["survey", "locate_person", "offer_handover", "claim", "accept", "complete"], model="qwen3.5-35b-a3b"), ctx)
    agents = [
        Go2Exploration(AgentSpec("go2_exploration", "worker", "map-based next-best-view surveys, A* navigation, person search",
                                 tools=["body.execute"], handles=["*"]), ctx),
        Go2CustomerMemory(AgentSpec("go2_customer_memory", "verifier", "who is who: position + appearance association, arrivals, departures; persistent registry",
                                    tools=["store", "customer_memory_graph"], model="qwen3.5-35b-a3b + sam3", after=["survey", "locate_person"]), ctx),
        SafetyNode(AgentSpec("go2_safety", "safety", "hard pre-execution checks: customer clearance, doorway, base rules"), ctx,
                   rules=[rule_not_onto_customer, rule_doorway_clear]),
        Go2Audit(AgentSpec("go2_audit", "audit", "effects vs fresh memory; registry consistency conflicts", tools=["store"]), ctx),
    ]
    return RobotTeam(ctx, planner, agents)
