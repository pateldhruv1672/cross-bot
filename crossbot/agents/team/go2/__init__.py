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
import re
import threading
import time
from typing import Any, Dict, List, Optional

from ..core import AgentSpec, ExecutorAgent, MemoryAuditNode, PlannerAgent, RobotTeam, SafetyNode, VerifierAgent
from crossbot.agents.team.core.formation import FormationMonitor
from .customer_memory import Registry, build_customer_memory_agent, sync_customer_at

CUSTOMERS = ("world", "customers")
FALLBACKS: List[Dict[str, str]] = []      # every fallback used in this process: {id, where, why} (also journalled)


def fallback(ctx, fid: str, where: str, why: str):
    rec = {"id": fid, "where": where, "why": why}
    if rec not in FALLBACKS:
        FALLBACKS.append(rec)
        if callable(getattr(ctx, "fallback", None)):      # core run-report fallback list (journalled there)
            ctx.fallback(fid, where, why)
        else:
            ctx.journal("fallback_used", **rec)


def survey_registers() -> bool:
    """livePerception: in live mode the survey registers no new customer (the live, Cosmos-confirmed path does); only the
    baseline fallback flag (CROSSBOT_GO2_SURVEY_REGISTRATION=1, or the live identity switched off) brings survey-end registration back."""
    return os.environ.get("CROSSBOT_GO2_SURVEY_REGISTRATION", "0") == "1" or os.environ.get("CROSSBOT_GO2_LIVE_IDENTITY", "1") == "0"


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
def sightings(g, since_wall: float) -> List[Dict[str, Any]]:
    """Anonymous person sightings in shared memory (sees_person facts from ANY robot, E4 contract) asserted after since_wall:
    [{"observer", "xy", "std", "t_sim", "t"}]. Position and frame time come from the fact's observed_position evidence."""
    out = []
    for f in list(getattr(g, "facts", {}).values()):
        if f.predicate != "sees_person" or float(f.valid_from) < since_wall:
            continue
        ev = next((e for e in (f.evidence or []) if str(e).startswith("observed_position:")), "")
        m = re.match(r"observed_position:([-\d.]+),([-\d.]+) std=([\d.]+|None)(?: t_sim=([\d.]+|None))?", ev)
        if not m:
            continue
        out.append({"observer": f.subject, "xy": (float(m.group(1)), float(m.group(2))), "std": m.group(3),
                    "t_sim": float(m.group(4)) if m.group(4) not in (None, "None") else None, "t": float(f.valid_from),
                    "first_seen_age_s": (re.search(r"first_seen_age_s=([\d.]+)", ev) or [None, None])[1]})
    return out


# Customer-memory recency label in the duty prompt (information for the planner, not a rule: nothing is refused or offered by it)
CUSTOMER_STALE_SIM_S = 120.0


def sim_now(g) -> Optional[float]:
    """Newest simulation time any robot published into shared memory: ready-pose facts ('t_sim:<v>' evidence, refreshed every
    poll) and sightings (observed_position t_sim). None if nothing carries one."""
    best = None
    for f in list(getattr(g, "facts", {}).values()):
        for e in (f.evidence or []):
            s = str(e)
            m = re.match(r"t_sim:([\d.]+)$", s) or (re.search(r"\bt_sim=([\d.]+)", s) if s.startswith("observed_position:") else None)
            if m:
                try:
                    v = float(m.group(1))
                except Exception:
                    continue
                best = v if best is None or v > best else best
    return best


def arrival_evidence_from(get_mem, window_s: float = 600.0, min_walk_m: float = 1.0):
    """Arrival evidence for customer memory: did a robot's own camera see a person WALK up to this place?
    Sightings are grouped per observer into person tracks: each sighting continues the nearest earlier track it could have
    walked from (0 < dt <= 8 s, distance <= 1.6 m/s * dt + 0.3 m); sightings of one frame never link to each other, so two
    people seen together are not one person jumping between them (e2ediag_3a replay). A track is a walk when its steps of
    0.3 m or more span at least min_walk_m from first to last (jitter of someone seated or standing is not a walk). The walk
    counts for the place nearest to its last point among all present and newly seen people (within 3 m), and only if that
    observer saw nobody at this place before the walk began. The window is SIMULATION time (window_s before the current
    simulation time published with ready poses, else the newest sighting's frame time): a slow simulation stretches wall time (e2ediag_3a ran at about 0.17x, so a 600 s wall window
    dropped every sighting of the first 100 sim s). Returns a short description, or None."""
    def ev(xy, others):
        g_ = get_mem()
        S = [s for s in sightings(g_, 0.0) if s["t_sim"] is not None]
        if not S:
            return None
        t_now = sim_now(g_) or max(s["t_sim"] for s in S)        # current simulation time (ready poses), else the newest sighting
        S = [s for s in S if s["t_sim"] >= t_now - window_s]
        by = {}
        for s in sorted(S, key=lambda s: s["t_sim"]):
            by.setdefault(s["observer"], []).append(s)
        for obs, L in by.items():
            tracks = []
            for s in L:
                best, bd = None, None
                for tr in tracks:
                    a = tr[-1]
                    dt = s["t_sim"] - a["t_sim"]
                    if dt <= 0 or dt > 8.0:
                        continue
                    d = math.dist(a["xy"], s["xy"])
                    if d <= 1.6 * dt + 0.3 and (bd is None or d < bd):
                        best, bd = tr, d
                if best is not None:
                    best.append(s)
                else:
                    tracks.append([s])
            for tr in sorted(tracks, key=lambda tr: -tr[-1]["t_sim"]):
                steps = [(a, b) for a, b in zip(tr, tr[1:]) if math.dist(a["xy"], b["xy"]) >= 0.3]
                if not steps:
                    continue
                start, end = steps[0][0], steps[-1][1]
                if math.dist(start["xy"], end["xy"]) < min_walk_m:
                    continue
                cands = [list(xy)] + [list(o) for o in others]
                near = min(range(len(cands)), key=lambda i: math.dist(end["xy"], cands[i]))
                if near != 0 or math.dist(end["xy"], xy) > 3.0:
                    continue
                if any(math.dist(s["xy"], xy) <= 0.8 and s["t_sim"] < start["t_sim"] for s in L):
                    continue
                n = tr.index(end) - tr.index(start) + 1
                return (f"seen walking by {obs}'s own camera: {n} sightings over {end['t_sim'] - start['t_sim']:.0f} sim s, "
                        f"{math.dist(start['xy'], end['xy']):.1f} m walked, last at ({end['xy'][0]:.2f}, {end['xy'][1]:.2f}), "
                        f"{math.dist(end['xy'], xy):.1f} m from this place")
        return None
    return ev


class Go2Planner(PlannerAgent):
    duty_every_s = 30.0

    def duty_step(self, state) -> Optional[Dict[str, Any]]:
        from ..core.zero_rule import pack_duties_enabled
        if pack_duties_enabled(self.ctx.mode):                                         # baseline only (F2), reported by zero_rule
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
        from ..core.served import served_status, active_orders
        present = {cid: c for cid, c in cust.items() if c.get("status") == "present"}
        sv = served_status(self.ctx, {cid: float(c.get("visit_started") or c.get("first_seen") or 0.0) for cid, c in present.items()}) \
            if present else {"ok": True, "error": None, "by": {}}
        orders = active_orders(self.ctx)
        if not orders["ok"]:
            self.ctx.journal("duty_log_error", error=orders["error"])
        self._duty_served, self._duty_orders = sv, orders

        def _served_txt(cid):
            if not sv["ok"]:
                return f"served: UNKNOWN (shared memory read failed: {sv['error']})"
            r = (sv["by"].get(cid) or {})
            if r.get("served"):
                x = max((q for q in r["records"] if q.get("counted")), key=lambda q: q["t"])
                return f"served: YES (delivery {x['delivery']} by {x['by']} {int(now - x['t'])} s ago, {x.get('verification') or 'verified'}; fill {x.get('fill')})"
            unc = [q for q in r.get("records") or [] if not q.get("counted")]
            return ("served: NO (shared memory read OK: no delivery with a verified coffee fill to them during this visit"
                    + (f"; {len(unc)} served record(s) without a verified fill are not counted" if unc else "") + ")")

        def _order_txt(cid):
            if not orders["ok"]:
                return f"orders: UNKNOWN (task log read failed: {orders['error']})"
            a = orders["by"].get(cid) or []
            done = [o for o in (orders["all"].get(cid) or []) if o not in a]
            def _age(o):
                try:
                    return f", {int(now - float(o['updated_at']))} s ago"
                except Exception:
                    return ""
            done = sorted(done, key=lambda o: float(o.get("updated_at") or 0.0))
            return ("active order: " + ", ".join(f"{o['kind']} {o['task_id']} ({o['status']})" for o in a) if a else "no active order") + \
                   (("; earlier orders (oldest first): " + ", ".join(f"{o['kind']} ({o['status']}{_age(o)})" for o in done[-3:])) if done else "")

        t_sim_now = sim_now(self.ctx.mem())

        def _seen_txt(c):
            """When a robot's sensor last actually saw this customer: the frame's simulation time and the observer (written by
            customer memory from survey frames only; never from re-registrations or reasserted facts, never simulator truth)."""
            t_ = c.get("last_seen_sim")
            if t_ is None:
                return "last seen: UNKNOWN (no sensor frame time in memory)"
            by = c.get("last_seen_by") or "unknown sensor"
            if t_sim_now is None:
                return f"last seen by {by} at simulation time {float(t_):.0f} s (current simulation time UNKNOWN, age unknown)"
            age = max(0.0, float(t_sim_now) - float(t_))
            return (f"last seen by {by} {age:.0f} sim s ago ("
                    + (f"STALE: more than {CUSTOMER_STALE_SIM_S:.0f} sim s" if age > CUSTOMER_STALE_SIM_S else f"fresh: within {CUSTOMER_STALE_SIM_S:.0f} sim s")
                    + ")")

        lines = "\n".join(f"- {cid}: {c.get('status')}, {c.get('posture') or '?'}, table {c.get('table')}, "
                          + (f"{_served_txt(cid)}; {_order_txt(cid)}; " if c.get("status") == "present" else "")
                          + "arrival (context only): "
                          + (f"arrived ({c['arrival_evidence']})" if c.get("arrival_evidence") else
                             "arrived after an earlier look" if c.get("new_arrival") else "already there at the first look")
                          + ", " + _seen_txt(c)
                          for cid, c in cust.items()) or "none yet"
        coffee = {cid: (orders["by"].get(cid) or [{}])[0].get("status") for cid in present if orders["by"].get(cid)}   # active orders only
        outs = self.ctx.extra.get("duty_outcomes") or {}

        def _last(r):
            o_ = [v for v in outs.values() if v.get("skill") == "survey" and r in ((v.get("params") or {}).get("targets") or [])]
            o_ = max(o_, key=lambda v: v["t"]) if o_ else None
            if o_ is None:
                return f"started {int(now - surveys[r])} s ago, no result yet" if r in surveys else "never"
            if o_.get("handed_back"):
                return f"{int(now - o_['t'])} s ago, ENDED EARLY and handed back to you (not a failure; does not count as surveyed): {str(o_.get('why'))[:200]}"
            if o_.get("returned"):
                le = o_.get("last_executed") or {}
                return (f"{int(now - o_['t'])} s ago, RETURNED by your own check before it ran (does not count as surveyed): {str(o_.get('why'))[:160]}"
                        + (f"; when it last ran: {'succeeded' if le.get('ok') else 'failed'}: {str(le.get('why'))[:160]}" if le else ""))
            return (f"{int(now - o_['t'])} s ago, SUCCEEDED" if o_["ok"] else
                    f"{int(now - o_['t'])} s ago, FAILED (does not count as surveyed): {str(o_.get('why'))[:220]}")
        last = "\n".join(f"- {r}: {_last(r)}" for r in regions)

        def _fmt(v):
            st_ = ("RETURNED by your own check before it ran" + (f" ({v['returns']} times)" if int(v.get("returns") or 0) > 1 else "")
                   if v.get("returned") else "ENDED EARLY, handed back to you (not a failure)" if v.get("handed_back")
                   else "SUCCEEDED" if v.get("ok") else "FAILED")
            le = v.get("last_executed") or {}
            return (f"- {int(now - v['t'])} s ago: {v.get('skill')}({json.dumps(v.get('params'))}) {st_}: {str(v.get('why'))[:220]}"
                    + (f" | when it last ran ({int(now - float(le.get('t') or now))} s ago): {'succeeded' if le.get('ok') else 'failed'}: {str(le.get('why'))[:160]}"
                       if le else ""))
        recent = "\n".join(_fmt(v) for v in sorted(outs.values(), key=lambda v: -float(v.get("t") or 0))[:5]) or "none"
        pose = None
        try:
            from ..core.predict import robot_pose
            pose = robot_pose(self.ctx.mem(), self.ctx.robot)
        except Exception:
            pass
        yaw_now = None
        try:
            fs_ = [f for f in self.ctx.mem().facts.values() if f.subject == self.ctx.robot and f.predicate == "at_position"
                   and f.valid_to is None and isinstance(f.obj, list) and len(f.obj) >= 3]
            if fs_:
                yaw_now = float(max(fs_, key=lambda f: float(f.valid_from)).obj[2])
        except Exception:
            pass
        try:
            from ..core.clearance import envelope, sigma_limit
            lim = sigma_limit(envelope(self.ctx.pack), self.ctx.robot)
        except Exception:
            lim = 0.6
        from ..core.predict import own_sigma_known
        try:
            self.ctx.body.observe(full=False)       # fresh own pose + sigma from the executor before the decision
        except Exception:
            pass
        sig_k = own_sigma_known(self.ctx.mem(), self.ctx.robot)
        pose_txt = ((f"x {pose[0]:.2f}, y {pose[1]:.2f}" + (f", heading {yaw_now:.0f} deg" if yaw_now is not None else "")
                     + (f", position uncertainty {sig_k:.2f} m" if sig_k is not None else ", position uncertainty UNKNOWN")
                     + f" (every walk, advance included, needs a known uncertainty <= {lim:.2f} m"
                     + (": NOT MET, so no step walks now; look_around, standing scans and offer_handover do not walk" if sig_k is None or sig_k > lim else "")
                     + ")") if pose else "unknown (no own pose in memory: no step walks)")
        g_ = self.ctx.mem()
        safe = sorted(eid for eid, e in (getattr(g_, "entities", {}) or {}).items() if (getattr(e, "attrs", None) or {}).get("safe_area"))
        docks = sorted(eid for eid in (getattr(g_, "entities", {}) or {}) if eid == f"{self.ctx.robot}_dock")
        walk_to = safe + docks + list(regions)
        place_lines = "\n".join(
            [f"- {eid}: open floor, {((getattr(g_.entities[eid], 'attrs', None) or {}).get('free_radius_m'))} m free radius" for eid in safe]
            + [f"- {eid}: your dock" for eid in docks] + [f"- {r}: the region itself" for r in regions]) or "- none known"
        self._duty_walk_to = set(walk_to)
        seen_txt = self.recent_sightings(cust, now)
        approach_txt = self.approach_facts(pose)
        look_txt = self.last_look_text(now, pose, yaw_now)
        cost_txt = self.cost_text()
        prompt = f"""You are the planner of the Go2 quadruped in a cafe. Nobody gives you a task right now. Choose ONE next step, or none.
Your job: keep the shared customer memory true (who is in the cafe, where they sit, who arrived, who left) so the other robots can serve them, and decide when a seated customer should get a coffee (offer_handover asks the coffee station; it needs no walking).
Your own position estimate: {pose_txt}
Your last look around (free space measured from your own lidar and depth; bearings are relative to your CURRENT heading, counter-clockwise positive):
{look_txt}
Your last survey of each region and its outcome:
{last}
Your recent steps and their outcomes (newest first):
{recent}
Customers in memory:
{lines}
Door states in memory: {doors or 'unknown'}
Open requests from other robots: {json.dumps(offers) if offers else 'none'}
People seen in the last 30 s of simulation time by any robot's own sensors that are NOT in customer memory (anonymous sightings, not identified):
{seen_txt}
People walking toward where you stand (tracks of those sightings over the last 10 sim s, measured from your own position estimate):
{approach_txt}
Places navigate_to accepts:
{place_lines}
Typical cost of each step from your own history:
{cost_txt}
Your steps:
- look_around {{"look_at": [x, y] or omitted, "headings": n or omitted}}: stays in place and turns through 360 deg; people and tables at each heading and free space per 30 deg sector. Never walks.
- advance {{"bearing_deg": degrees relative to your current heading (counter-clockwise +, 0 = straight ahead), "distance_m": up to 2.0}}: walks straight on live lidar/depth clearance (no map); like every walk it needs a known position uncertainty <= the limit; refused or stopped early when the clearance or that limit would be lost, and reports the distance walked.
- survey {{"targets": ["<region>"], "look_here": true/false, "look_at": [x, y] or null}}: viewpoints chosen by code on the layout map and reached by map navigation (a map-referenced walk); look_here scans from where you stand first.
- navigate_to {{"target": "<place>"}}: map navigation to a place (a map-referenced walk).
- offer_handover {{"kind": "serve_coffee", "person": "<customer id>"}}: asks the coffee station to make a coffee for one customer; the station checks and chooses the cup itself when it accepts; the delivery follows. The system refuses it while served status or orders are UNKNOWN, for a served customer, with an active order, or for a second order in one visit (one re-offer is allowed after a failure before the tray was picked).
Where you stand: if someone is walking toward the spot you are standing on, you may step out of their way (navigate_to one of your safe areas listed above) or stay where you are; that choice is yours, and the safety checks apply to it like to any step.
Facts about the checks: your prediction check returns a step identical to one that just failed unless memory or your own pose changed since; safety checks run after your choice. Served status comes from shared memory (a robot recorded a sensor-verified delivery); arrival is context only.
Answer only JSON: {{"plan": [<one step as {{"skill": "<name>", "params": {{...}}}}>] or [], "why": "<one sentence>"}}"""
        out, txt, dt = self.ctx.planner.ask_json(prompt, key="plan")
        plan = (out or {}).get("plan") or []
        step = plan[0] if plan and isinstance(plan[0], dict) else None
        if out and not out.get("why"):
            out["why"] = out.get("reasoning")         # core answer schema carries {reasoning, plan}
        self.ctx.journal("duty_decision", planner=getattr(self.ctx.planner, "model", "?"), latency_s=round(dt, 1), why=(out or {}).get("why"),
                         step=step, regions=regions, customers=len(cust))
        if step and step.get("skill") == "offer_handover":
            self.offer_from_duty(step, cust, coffee, (out or {}).get("why"))
            return None
        if step and step.get("skill") == "navigate_to":
            tgt = (step.get("params") or {}).get("target")
            if tgt not in self._duty_walk_to:
                self.ctx.journal("duty_step_refused", step=step, reason=f"{tgt!r} is not a place this robot can walk to ({sorted(self._duty_walk_to)})")
                return None
            return {"skill": "navigate_to", "params": {"target": tgt}, "why": (out or {}).get("why") or "planner decided to move"}
        if step and step.get("skill") == "look_around":
            sp = step.get("params") or {}
            params = {}
            la = sp.get("look_at")
            if isinstance(la, (list, tuple)) and len(la) >= 2 and all(isinstance(v, (int, float)) for v in la[:2]):
                params["look_at"] = [round(float(la[0]), 2), round(float(la[1]), 2)]
            try:
                h_ = int(float(sp.get("headings"))) if sp.get("headings") is not None else None
            except Exception:
                h_ = None
            if h_ is not None and 1 <= h_ <= 12:
                params["headings"] = h_
            return {"skill": "look_around", "params": params, "why": (out or {}).get("why") or "planner decided to look around"}
        if step and step.get("skill") == "advance":
            sp = step.get("params") or {}
            try:
                b_, d_ = float(sp.get("bearing_deg")), float(sp.get("distance_m"))
            except Exception:
                self.ctx.journal("duty_step_refused", step=step, reason="advance needs numeric bearing_deg and distance_m"); return None
            if not (math.isfinite(b_) and math.isfinite(d_)) or not (0.0 < d_ <= 2.0) or not (-180.0 <= b_ <= 180.0):
                self.ctx.journal("duty_step_refused", step=step, reason=f"advance bearing must be in [-180, 180] deg and distance in (0, 2] m, got {b_}, {d_}")
                return None
            return {"skill": "advance", "params": {"bearing_deg": round(b_, 1), "distance_m": round(d_, 2)},
                    "why": (out or {}).get("why") or "planner decided to advance"}
        if not step or step.get("skill") != "survey":
            return None
        sp = step.get("params") or {}
        tg = [t for t in (sp.get("targets") or []) if t in regions] or None
        if not tg:
            return None
        for r in tg:
            surveys[r] = now
        params = {"targets": tg}
        la = sp.get("look_at")
        if isinstance(la, (list, tuple)) and len(la) >= 2 and all(isinstance(v, (int, float)) for v in la[:2]):
            params.update(look_here=True, look_at=[round(float(la[0]), 2), round(float(la[1]), 2)])
        elif sp.get("look_here") is True:
            params["look_here"] = True
        return {"skill": "survey", "params": params, "why": (out or {}).get("why") or "planner decided to survey"}

    def last_look_text(self, now, pose, yaw_now) -> str:
        """The last look_around result (Go2Exploration keeps it in ctx.extra['last_look']) as facts relative to the current
        heading: per 30 deg sector the nearest return, the distance advance would admit there, what bounds it; what each view saw."""
        lk = self.ctx.extra.get("last_look")
        if not lk:
            return "none yet"
        h_end = float(lk.get("world_heading_deg") or 0.0)
        rot = (h_end - yaw_now) if yaw_now is not None else 0.0
        moved = ""
        if pose and lk.get("pose"):
            d_ = math.dist(pose[:2], lk["pose"][:2])
            if d_ > 0.2:
                moved = f" You have moved about {d_:.1f} m since (estimate), so these readings are from where you were."
        rows = []
        for s_ in lk.get("sectors") or []:
            b_ = ((float(s_["bearing_deg"]) + rot + 180.0) % 360.0) - 180.0
            rows.append(f"  {b_:+5.0f} deg: nearest {s_.get('nearest_m') if s_.get('nearest_m') is not None else 'none within 4 m'}"
                        f"{' m' if s_.get('nearest_m') is not None else ''}, advance admits {s_.get('advance_m')} m, bound: {s_.get('bound')}")
        views = []
        for v in lk.get("views") or []:
            hb = ((float(v.get("heading_world_deg") or 0.0) - (yaw_now or 0.0) + 180.0) % 360.0) - 180.0
            ppl = v.get("persons") or []
            views.append(f"  view at {hb:+.0f} deg: {len(ppl)} person(s)" + (f" at {[p_.get('xy') for p_ in ppl]}" if ppl else "")
                         + (f", tables {v.get('tables')}" if v.get("tables") else "") + (f", error: {str(v.get('error'))[:60]}" if v.get("error") else ""))
        return (f"{int(now - float(lk.get('t') or now))} s ago.{moved}\n" + "\n".join(rows) + ("\n" + "\n".join(views) if views else ""))

    def cost_text(self) -> str:
        """Median simulated seconds per step kind from this robot's own executed steps (ctx.extra['step_costs']); the catalog's
        nominal seconds where there is no history yet."""
        costs = self.ctx.extra.get("step_costs") or {}
        rows = []
        for sk in ("look_around", "advance", "survey", "navigate_to"):
            xs = [float(c_["sim_s"]) for c_ in costs.get(sk) or [] if c_.get("sim_s") is not None]
            if xs:
                xs.sort(); rows.append(f"- {sk}: median {xs[len(xs) // 2]:.0f} sim s over {len(xs)} run(s)")
            else:
                try:
                    rows.append(f"- {sk}: no history yet (catalog nominal {self.ctx.catalog.get(sk).nominal_s:.0f} s)")
                except Exception:
                    rows.append(f"- {sk}: no history yet")
        return "\n".join(rows)

    def approach_facts(self, pose) -> str:
        """e2ediag_6 F6-6: people walking toward this robot's standing spot, from sees_person sightings (any robot's own sensors,
        E4 contract) and this robot's own position estimate. Facts for the planner only; nothing is refused, offered or moved."""
        if not pose:
            return "unknown (no own position estimate)"
        from ..core.approach import approaching, approach_text
        g_ = self.ctx.mem()
        S = [s for s in sightings(g_, 0.0) if s["t_sim"] is not None]
        t_now = sim_now(g_) or max((s["t_sim"] for s in S), default=None)
        if t_now is None:
            return "none (no sighting with a frame time)"
        rows = approaching([{"xy": s["xy"], "t": s["t_sim"]} for s in S], pose[:2], t_now)
        if rows:
            self.ctx.journal("approach_facts", rows=rows[:4], pose=[round(float(v), 2) for v in pose[:2]], t_sim=t_now)
        return approach_text(rows)

    def recent_sightings(self, cust, now, max_age_s: float = 30.0) -> str:
        """Anonymous person sightings (sees_person, E4 contract) from ANY robot in the last max_age_s, newest per person (a walking
        person's older cells within walking reach of a newer sighting are dropped), more than 0.8 m from every present customer
        in this robot's memory. Facts only; the planner decides."""
        # window in SIMULATION time (the newest sighting's frame time minus max_age_s): at the e2ediag_3a real-time factor
        # (~0.17x) a 30 s wall window held about 5 sim s of sightings; sightings without a frame time keep the wall window
        g_ = self.ctx.mem()
        S_all = sightings(g_, 0.0)
        t_sim_now = sim_now(g_)                                      # current simulation time from ready poses (refreshed every poll)
        if t_sim_now is None:
            t_sim_now = max((s["t_sim"] for s in S_all if s["t_sim"] is not None), default=None)
        S = sorted([s for s in S_all if (s["t_sim"] >= t_sim_now - max_age_s if (s["t_sim"] is not None and t_sim_now is not None)
                                         else s["t"] >= now - max_age_s)], key=lambda s: -s["t"])
        kept = []
        for s in S:
            if any(math.dist(s["xy"], k["xy"]) <= min(3.0, 1.2 * max(0.0, k["t"] - s["t"]) + 0.3) for k in kept):
                continue
            kept.append(s)
        rows = []
        for s in kept:
            if any(c.get("status") == "present" and c.get("xy") and math.dist(s["xy"], c["xy"][:2]) <= 0.8 for c in cust.values()):
                continue
            ago = f"{t_sim_now - s['t_sim']:.0f} sim s ago" if (s["t_sim"] is not None and t_sim_now is not None) else f"{int(now - s['t'])} s ago"
            rows.append(f"- at ({s['xy'][0]:.2f}, {s['xy'][1]:.2f}) +- {s['std']} m, seen by {s['observer']} {ago}"
                        + (f", in view for about {float(s['first_seen_age_s']):.0f} s" if s.get("first_seen_age_s") else "")
                        + ", identity unknown (not VLM-confirmed)")
        return "\n".join(rows[:6]) or "none"


    def offer_from_duty(self, step, cust, coffee, why):
        """The planner chose to offer serve_coffee for a customer. Offered only for a PRESENT, seated customer in this robot's memory
        whose served status was READ from shared Neo4j memory as not served for this visit, and with no active order in the
        EventLog (refusals are journalled, never retried here). Unknown served status or unreadable orders refuse the offer."""
        p = dict(step.get("params") or {})
        kind, person = p.pop("kind", None), p.get("person")
        c = cust.get(person) or {}
        sv, orders = getattr(self, "_duty_served", None) or {"ok": False, "error": "not read"}, getattr(self, "_duty_orders", None) or {"ok": False, "error": "not read"}
        seated = c.get("posture") == "sitting" or bool(c.get("table"))
        checks = (
            (lambda: kind != "serve_coffee", lambda: f"kind {kind!r} is not serve_coffee"),
            (lambda: c.get("status") != "present", lambda: f"{person!r} is not a present customer in memory"),
            (lambda: not seated, lambda: f"{person} is not seated (posture {c.get('posture')!r}, table {c.get('table')!r})"),
            # livePerception: a customer a live camera track created is not ordered for until Cosmos confirmed it is a person
            (lambda: bool(c.get("registered_live")) and c.get("live_validation") not in (None, "confirmed"),
             lambda: f"{person} is a live camera customer not yet confirmed by Cosmos (validation {c.get('live_validation')!r}): no order until confirmed"),
            (lambda: not sv.get("ok"), lambda: f"served status of {person} is unknown ({sv.get('error')}): an absent fact is only 'not served' after a successful read"),
            (lambda: bool((sv["by"].get(person) or {}).get("served")), lambda: f"{person} is already served this visit (shared memory)"),
            (lambda: not orders.get("ok"), lambda: f"task log unreadable ({orders.get('error')}): cannot rule out an active order"),
            (lambda: bool(orders["by"].get(person)), lambda: f"an active order for {person} exists ({orders['by'][person]})"),
        )
        bad = next((msg() for cond, msg in checks if cond()), None)
        if bad:
            self.ctx.journal("duty_offer_refused", step=step, reason=bad); return None
        try:
            from ..core import HandoverTools
            visit = int(float(c.get("visit_started") or c.get("first_seen") or 0.0))
            n = len(orders.get("all", {}).get(person) or []) + 1          # a new order after a failed delivery gets its own task id
            params = {"person": person}               # Dhruv 2026-11-28: the order names the guest only; the station binds the cup at accept
            if p.get("cup"):
                self.ctx.journal("duty_offer_cup_ignored", person=person, cup=p.get("cup"), reason="the accepting station chooses and checks the cup")
            rec = HandoverTools(self.ctx).offer("serve_coffee", params, cause=f"go2_duty:{person}:visit{visit}:order{n}",
                                                vouched=[person], via="planner_duty")
            self.ctx.journal("duty_offer", kind="serve_coffee", person=person, cup=params.get("cup"), why=why, rec=rec, served_read="ok, not served", order_n=n)
            return rec
        except Exception as e:
            self.ctx.journal("duty_offer_refused", step=step, reason=f"{type(e).__name__}: {str(e)[:300]}")
            return None


# ------------------------------------------------------------------ exploration worker
class Go2Exploration(ExecutorAgent):
    def run(self, state):
        self.ctx.extra["step_t0"] = time.time()
        step = dict(state.get("step") or {})
        pr = dict(step.get("params") or {})
        tb = (self.ctx.extra.get("priors") or {}).get(pr.get("target")) or {}
        if step.get("skill") == "navigate_to" and tb.get("type") == "table" and not pr.get("goal"):
            # a table is walked to at a WAITING POINT chosen now: clearance disk free of furniture, people, other robots'
            # published poses / walk intents and the authored stopping poses at that table (core.clearance.waiting_point)
            from crossbot.agents.team.core import clearance as CL
            from crossbot.agents.team.core.agents import SafetyNode
            wp = (self.ctx.extra.get("planned_wp") or {}).pop(pr.get("target"), None)      # the point safety checked
            if wp is None:
                own, sig = SafetyNode._own_pose(self)
                wp = CL.waiting_point(self.ctx, list(tb.get("pos") or [])[:2], SafetyNode._robots(self), sig)
            self.ctx.journal("waiting_point", target=pr.get("target"), point=wp)
            if wp is None:
                return {"history": [{"skill": "navigate_to", "params": pr, "ok": False, "executed": False,
                                     "why": f"no waiting point near {pr.get('target')} keeps the 0.5 m clearance disks free"}],
                        "feedback": f"No free waiting point near {pr.get('target')}: choose another target or wait."}
            pr["goal"] = [wp["xy"][0], wp["xy"][1], wp["yaw_deg"]]
            state = {**state, "step": {**step, "params": pr}}
        out = super().run(state)
        res = (out or {}).get("result") or {}
        m_ = res.get("measured") if isinstance(res.get("measured"), dict) else {}
        if m_.get("free_space"):                    # look_around: free space + what was seen, for the planner's next decision
            fs_ = m_["free_space"]
            self.ctx.extra["last_look"] = {"t": time.time(), "sim_t": fs_.get("sim_t"), "world_heading_deg": fs_.get("world_heading_deg"),
                                           "sectors": fs_.get("sectors"), "views": m_.get("views"),
                                           "pose": (m_.get("go2") or {}).get("end")}
        if step.get("skill"):                       # this robot's own cost history per step kind (simulated seconds)
            self.ctx.extra.setdefault("step_costs", {}).setdefault(step["skill"], []).append(
                {"sim_s": res.get("sim_time_s"), "wall_s": round(time.time() - self.ctx.extra["step_t0"], 1), "ok": bool(res.get("success"))})
            self.ctx.extra["step_costs"][step["skill"]] = self.ctx.extra["step_costs"][step["skill"]][-20:]
        if self.ctx.body.privileged:
            fallback(self.ctx, "F7", "go2_exploration", "symbolic world: robot pose and visibility from the world service (privileged_sim); live executor uses map views + A*, simulator base pose (labelled)")
        self.ctx.extra["last_survey_t"] = time.time()
        return out


# ------------------------------------------------------------------ customer memory (verifier)
class Go2CustomerMemory(VerifierAgent):
    """Runs the customer-memory LangGraph subgraph on what this survey perceived."""

    def robot_trail(self, since: float) -> list:
        """(robot, xy) of every pose another robot published (formation_telemetry, ready-pose facts) since `since`."""
        out = []
        try:
            for e in self.ctx.log.poll_all(after_seq=0, limit=5000):
                if e.get("kind") == "formation_telemetry" and e.get("producer") != self.ctx.robot and float(e.get("t") or e.get("ts") or since) >= since:
                    xy = (e.get("payload") or {}).get("xy")
                    if xy:
                        out.append((e.get("producer"), [float(xy[0]), float(xy[1])]))
        except Exception as ex:
            self.ctx.journal("robot_trail_error", error=str(ex)[:200])
        g = self.ctx.mem()
        for f in (g.facts.values() if hasattr(g, "facts") else []):
            e = self.ctx.canvas.g.entities.get(f.subject)
            if f.predicate in ("at_position", "near") and e is not None and getattr(e, "type", "") == "robot" and f.subject != self.ctx.robot:
                pos = f.obj if isinstance(f.obj, list) else getattr(f, "position", None)
                if pos:
                    out.append((f.subject, [float(pos[0]), float(pos[1])]))
        return out

    def detections(self, state):
        res = state.get("result") or {}
        measured = res.get("measured") or {}
        if measured.get("persons") is not None:                      # live executor: perception only (no identities)
            trail = self.robot_trail(float(self.ctx.extra.get("step_t0") or 0) - 5.0)
            dets = []
            for i, p in enumerate(measured["persons"]):
                near = [r for r, xy in trail if math.dist(p["position"][:2], xy) < 0.8]
                if near:                       # another robot was there during this survey (its own published poses): not a person
                    self.ctx.journal("person_excluded_robot", xy=[round(float(v), 3) for v in p["position"][:2]], robot=near[0])
                    continue
                dets.append({"k": i, "xy": p["position"][:2], "table": p.get("table"), "seat": p.get("nearest_seat"),
                             "posture": p.get("posture"), "appearance": p.get("appearance") or p.get("description"),
                             # when and by what the person was actually seen: the frame's simulation time (None if the
                             # executor did not report one) and the observing sensor + survey command
                             "t_sim": p.get("t_sim_seen"), "seen_by": f"{self.ctx.robot} head camera (survey cmd {res.get('seq')})"})
            return dets, measured.get("visible_seats_xy", []), "live"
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
        measured = res.get("measured") or {}
        if str(res.get("backend", "")).startswith("live") and (
                measured.get("identity_owner") != "go2_team" or not isinstance(measured.get("persons"), list)):
            reason = "live survey has no team-owned anonymous camera observations; refusing a world-fact identity fallback"
            self.ctx.journal("customer_memory_skip", reason=reason)
            return reason
        reg = self.ctx.extra["registry"]
        dets, vis, mode = self.detections(state)
        regions = list(((state.get("step") or {}).get("params") or {}).get("targets") or
                       ((state.get("result") or {}).get("measured") or {}).get("target_regions") or ["seating_area"])
        lk = self.ctx.extra.setdefault("registry_lock", threading.RLock())     # livePerception: one writer at a time
        with lk:
            live_before = {k for k, c in reg.customers.items() if c.get("registered_live")}
            agent = self.ctx.extra["cm_agent"]
            if mode == "live" and survey_registers() is False:
                agent = self.ctx.extra.get("cm_agent_survey") or agent      # live mode: misses counted, never registered here
            out = agent.invoke({"detections": dets, "visible": vis, "regions": regions, "t": round(time.time(), 2)})
            self._consistency(out, live_before, mode)
            return self._check_rest(out, reg, res, mode)

    def _consistency(self, out, live_before, mode) -> None:
        """livePerception: the survey is a consistency check of the live registrations, not the registration path. A person the
        live path had not registered but the survey did is listed (fallback GO2-LIVE-MISS: survey-end registration)."""
        if mode != "live" or os.environ.get("CROSSBOT_GO2_LIVE_IDENTITY", "1") == "0":
            return
        dec = out.get("decisions") or []
        known_live = [d["id"] for d in dec if d.get("decision") == "known" and d.get("id") in live_before]
        known_old = [d["id"] for d in dec if d.get("decision") == "known" and d.get("id") not in live_before]
        misses = [{"xy": d.get("xy"), "table": d.get("table")} for d in dec if d.get("decision") == "survey_miss"]
        new_at_end = [d["id"] for d in dec if d.get("id") and d.get("decision") not in ("known", "left")]
        self.ctx.journal("survey_consistency", matched_live=known_live, matched_earlier=known_old, misses=misses, n_misses=len(misses),
                         registered_at_survey_end=new_at_end, left=[d["id"] for d in dec if d.get("decision") == "left"])
        if new_at_end:                                    # only with the baseline flag (survey_registers)
            fallback(self.ctx, "GO2-LIVE-MISS", "go2_customer_memory (survey end)",
                     "survey-end registration enabled by the baseline flag: a person the live camera agent had not registered was registered at survey end")

    def _check_rest(self, out, reg, res, mode):
        now = time.time()
        for d in [d for d in out["decisions"] if d.get("id")]:      # survey misses (live mode) carry no customer
            c = reg.customers.get(d["id"])
            if c is not None:
                c["last_seen_wall"] = now if d.get("decision") != "left" else c.get("last_seen_wall")
        reg.save()
        if self.ctx.store is not None:          # identities the Go2 decided, as shared facts (source perception/inference)
            for d in [d for d in out["decisions"] if d.get("id")]:
                c = reg.customers.get(d["id"]) or {}
                src_ = "perception" if mode == "live" else "privileged_sim"
                g_ = getattr(getattr(self.ctx, "canvas", None), "g", None)
                if d.get("decision") == "left":
                    self.ctx.store.put(("world",), f"go2:left:{d['id']}", {"subject": d["id"], "predicate": "left", "obj": c.get("table") or "cafe",
                                                                          "source": src_})
                    if g_ is not None and os.environ.get("CROSSBOT_GO2_CUSTOMER_AT_SYNC", "1") != "0":
                        sync_customer_at(g_, d["id"], c, None, self.ctx.robot, journal=self.ctx.journal)     # a departure closes it
                elif c.get("table") and c.get("published_customer_at") != c.get("table"):
                    # e2ediag_4 F4-6: written only when the remembered table CHANGES; a re-observation at the same table is
                    # not new information (the same fact had been re-asserted after every look_around, ~30 copies)
                    if g_ is not None and os.environ.get("CROSSBOT_GO2_CUSTOMER_AT_SYNC", "1") != "0":
                        # F8-6: the previous table's customer_at is closed, not left current beside the new one
                        sync_customer_at(g_, d["id"], c, c.get("table"), self.ctx.robot, source=src_, journal=self.ctx.journal,
                                         put=lambda v, k=f"go2:at:{d['id']}": self.ctx.store.put(("world",), k, v))
                    else:
                        self.ctx.store.put(("world",), f"go2:at:{d['id']}", {"subject": d["id"], "predicate": "customer_at", "obj": c.get("table"),
                                                                             "source": src_})
                        c["published_customer_at"] = c.get("table")
        reg.save()
        if mode == "live":
            self.publish(out, res)
        self.ctx.journal("customer_memory", mode=mode, decisions=out["decisions"], log=out.get("log"), n_customers=len(reg.customers))
        return None

    def named_associations(self, reg, now) -> list:
        """A person named by someone else (an operator, another robot) has a remembered seat in shared memory but no appearance the
        camera can recognise. If exactly ONE person this robot sees now sits at that table, the named person is re-observed there:
        sitting_at(name, table) with the camera position (identity by seat association, journaled with the customer id). Zero or
        several candidates: unresolved (journaled), nothing written."""
        out = []
        g = self.ctx.mem()
        ents = self.ctx.canvas.g.entities
        last = {}
        for f in (g.facts.values() if hasattr(g, "facts") else []):
            e = ents.get(f.subject)
            if f.predicate == "sitting_at" and e is not None and getattr(e, "type", "") == "person" and f.subject not in reg.customers:
                if f.subject not in last or (getattr(f, "t", 0) or 0) > (getattr(last[f.subject], "t", 0) or 0):
                    last[f.subject] = f
        taken = {c.get("alias_of") for c in reg.customers.values() if c.get("alias_of")}
        for name, f in last.items():
            cands = [cid for cid, c in reg.customers.items() if c.get("status") == "present" and c.get("table") == f.obj
                     and c.get("posture") == "sitting" and (c.get("alias_of") in (None, name)) and now - float(c.get("last_seen") or 0) < 120]
            if len(cands) != 1:
                self.ctx.journal("identity_unresolved", person=name, remembered_table=f.obj, candidates=cands)
                continue
            cid = cands[0]; c = reg.customers[cid]; c["alias_of"] = name
            out.append({"subject": name, "predicate": "sitting_at", "obj": f.obj, "source": "perception", "observer": self.ctx.robot, "t": now,
                        "sensor": f"go2 head D435i (SAM 3 + depth); identity: the one person seen at {f.obj} ({cid}) associated with {name}'s remembered seat",
                        "provenance": f"go2_customer_memory:{cid}", "position": [float(c["xy"][0]), float(c["xy"][1]), 0.7], "position_std": 0.25})
            self.ctx.journal("identity_association", person=name, customer=cid, table=f.obj, why="only person seen at the remembered table")
        return out

    def publish(self, out, res):
        """Live mode: the identities this agent decided become shared-memory facts other robots read (G1 reads sitting_at):
        sitting_at / located_near(customer, table) with the camera-measured position, left(customer, table) on departures.
        Source perception (camera + depth), identity by this agent; registered as person entities with provenance."""
        reg = self.ctx.extra["registry"]
        facts, ents, now = [], [], time.time()
        for pred, cid, table in out.get("facts") or []:
            c = reg.customers.get(cid) or {}
            f = {"subject": cid, "predicate": pred, "obj": table or "cafe", "source": "perception", "observer": self.ctx.robot, "t": now,
                 "sensor": "go2 head D435i (SAM 3 + VLM point + depth); identity by go2_customer_memory", "provenance": f"go2_customer_memory:{cid}"}
            if pred != "left" and c.get("xy"):
                f.update({"position": [float(c["xy"][0]), float(c["xy"][1]), 0.7], "position_std": 0.25})
            facts.append(f)
            ents.append({"id": cid, "type": "person", "label": (c.get("appearance") or cid)[:80]})
        from ..core.zero_rule import seat_association_enabled
        if seat_association_enabled(self.ctx.mode):          # F6 baseline only: identity by elimination from a remembered seat
            fallback(self.ctx, "F6", "go2_customer_memory.named_associations", "seat association enabled (baseline or CROSSBOT_GO2_SEAT_ASSOC=1)")
            facts += self.named_associations(reg, now)
        if not facts:
            return 0
        try:
            n = self.ctx.body.ingest({"entities": ents, "evidence": list(res.get("evidence") or [])[:3], "source": "perception"}, facts)
        except Exception as e:
            self.ctx.journal("customer_memory_publish_error", error=f"{type(e).__name__}: {e}")
            return 0
        self.ctx.journal("customer_memory_published", facts=[[f["predicate"], f["subject"], f["obj"]] for f in facts], n=n)
        return n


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


def rule_advance_walk_gate(step, state, ctx):
    """Dhruv's standing 0.60 m walk gate for advance too (fail-closed, graph route): refused when this robot's newest own
    at_position fact has no finite sigma, is stale, or its sigma is above the pack's sigma_limit_m. The executor applies the
    same gate at admission and in motion."""
    if step.get("skill") != "advance":
        return None
    from ..core.predict import own_sigma_known
    try:
        from ..core.clearance import envelope, sigma_limit
        lim = sigma_limit(envelope(ctx.pack), ctx.robot)
    except Exception:
        lim = 0.6
    try:                                   # fresh own pose (the executor's ready.json, rewritten every second) before deciding
        ctx.body.observe(full=False)
    except Exception as e:
        ctx.journal("walk_gate_observe_error", error=f"{type(e).__name__}: {e}"[:200]) if hasattr(ctx, "journal") else None
    s = own_sigma_known(ctx.mem(), ctx.robot)
    if s is None:
        return ("advance refused: own position sigma unknown (no own at_position published by the live executor within the last "
                "30 s, not in the future, with a finite sigma); walk gate is fail-closed")
    if s > lim:
        return f"advance refused: own sigma {s:.2f} m > walk limit {lim:.2f} m (stand still: look_around or stationary re-localisation)"
    return None


def rule_sensor_step_args(step, state, ctx):
    """look_around / advance arguments (the executor re-checks; the live clearance itself is measured on the body: an in-place
    turn needs the 0.5 m disk clear on the live lidar, advance its swept corridor)."""
    sk, p = step.get("skill"), dict(step.get("params") or {})
    if sk == "advance":
        try:
            b_, d_ = float(p.get("bearing_deg")), float(p.get("distance_m"))
        except Exception:
            return "advance needs numeric bearing_deg and distance_m"
        if not (-180.0 <= b_ <= 180.0) or not (0.0 < d_ <= 2.0):
            return f"advance bearing must be in [-180, 180] deg and distance in (0, 2] m (got {b_}, {d_})"
    if sk == "look_around":
        la, h_ = p.get("look_at"), p.get("headings")
        if la is not None and not (isinstance(la, (list, tuple)) and len(la) >= 2 and all(isinstance(v, (int, float)) for v in la[:2])):
            return f"look_around look_at must be [x, y] (got {la!r})"
        if h_ is not None:
            try:
                if not 1 <= int(float(h_)) <= 12:
                    return f"look_around headings must be 1..12 (got {h_})"
            except Exception:
                return f"look_around headings must be a number (got {h_!r})"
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
    from .live_identity import SnapDict, live_threads
    reg.customers = SnapDict(reg.customers)            # livePerception: the live identity thread adds customers concurrently
    ctx.extra["registry"] = reg
    ctx.extra.setdefault("registry_lock", threading.RLock())
    ctx.extra["live_threads"] = live_threads
    ctx.extra["stops_at_waiting_points"] = True     # tables: walk to a waiting point chosen at decision time (core.clearance)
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
    ctx.extra["cm_agent"] = build_customer_memory_agent(reg, llm=llm, arrival_id=None, arrival_evidence=arrival_evidence_from(ctx.mem))
    ctx.extra["cm_agent_survey"] = build_customer_memory_agent(reg, llm=llm, arrival_id=None, arrival_evidence=arrival_evidence_from(ctx.mem),
                                                               register_new=False)     # live mode survey: consistency check only
    planner = Go2Planner(AgentSpec("go2_planner", "planner", "goal-level planner; chooses one step (look around, advance on live clearance, survey, navigate, offer) from memory",
                                   tools=["look_around", "advance", "survey", "navigate_to", "offer_handover", "claim", "accept", "complete"], model="qwen3.5-35b-a3b"), ctx)
    agents = [
        Go2Exploration(AgentSpec("go2_exploration", "worker", "runs the chosen step on the body: look_around, advance (live clearance), survey, navigate_to",
                                 tools=["body.execute"], handles=["*"]), ctx),
        Go2CustomerMemory(AgentSpec("go2_customer_memory", "verifier", "who is who: position + appearance association, arrivals, departures; persistent registry",
                                    tools=["store", "customer_memory_graph"], model="qwen3.5-35b-a3b + sam3", after=["survey", "locate_person", "look_around"]), ctx),
        SafetyNode(AgentSpec("go2_safety", "safety", "hard pre-execution checks: customer clearance, doorway, base rules"), ctx,
                   rules=[rule_not_onto_customer, rule_doorway_clear, rule_sensor_step_args, rule_advance_walk_gate]),
        Go2Audit(AgentSpec("go2_audit", "audit", "effects vs fresh memory; registry consistency conflicts", tools=["store"]), ctx),
        FormationMonitor(AgentSpec("go2_formation", "monitor", "during walks: publishes walk intent and own-pose telemetry; on a shared leg keeps "
                                   "single-file spacing from the partner's published telemetry", tools=["EventLog", "own executor speed"], fanout=True), ctx),
    ]
    return RobotTeam(ctx, planner, agents)
