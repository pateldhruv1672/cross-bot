"""Planner agent (G1): the team's supervisor and the only agent that reasons with a language model (Qwen3.5-35B on the
DGX Spark, thinking off). It decides from the goal of the handover task, the robot's skills and body, the world rules,
shared memory (with ages) and the other agents' reports, then routes with Command:

  claim / accept / complete / release / fail / request_observation / skill  ->  Safety (hard checks)  ->  handover |
                                                                              Navigation | skill layer
  wait  ->  Wait (until memory or the log changes)        idle  ->  end of this activation

No procedure is given to it: the handover kind carries a goal, preconditions and freshness bounds, never steps. Every
prompt and reply is saved under <state_dir>/<robot>/planner_calls/ as evidence."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from crossbot.runtime import task_planner as TPL

from .. import memory as M
from ..rules import OBSERVATION_SKILLS
from ..state import G1State, PlannerOut, msg

AGENT = "planner"

ALLOWED = {
    "idle": ["claim", "idle"],
    "claimed": ["accept", "request_observation", "skill", "wait", "release"],
    "accepted": ["skill", "request_observation", "wait", "complete", "fail"],
}


def parse_decision(txt: str) -> Optional[Dict[str, Any]]:
    best = None
    for m in re.finditer(r"\{", txt):
        depth = 0
        for j in range(m.start(), len(txt)):
            depth += txt[j] == "{"; depth -= txt[j] == "}"
            if depth == 0:
                try:
                    o = json.loads(txt[m.start():j + 1])
                    if isinstance(o, dict) and "action" in o:
                        best = o
                except Exception:
                    pass
                break
    return best


def body_text(ctx, limits) -> str:
    r = ctx.resume
    return (f"{ctx.me}: {r.identity.name}; mobile {r.embodiment_class}, walks at up to {limits.max_base_speed_mps} m/s; two dexterous hands, "
            f"bimanual payload {r.manipulation.bimanual_payload_kg} kg; keeps {limits.human_stop_distance_m} m from people; a tray needs both hands "
            f"and must stay level (tilt limit {limits.tray_tilt_max_deg} deg). To pick, place or inspect X you must first be near X itself (not "
            f"just near the furniture it stands on): the fact near({ctx.me}, X) in memory is what counts (navigate_to X, or carry the held object "
            f"to X); do not compute distances from positions yourself.")


def build(ctx, limits):
    skills = TPL.skills_text(ctx.catalog, ctx.caps)
    rules = TPL.rules_text(ctx.pack)
    body = body_text(ctx, limits)
    pdir = Path(ctx.state_dir) / ctx.me / "planner_calls"
    pdir.mkdir(parents=True, exist_ok=True)
    declined = {"offers": None}

    def prompt_for(state: G1State) -> str:
        phase, task, audit = state.get("phase") or "idle", state.get("task") or {}, state.get("audit") or {}
        now = time.time()
        offers = "\n".join(
            f"- task {o['task']} kind {o['kind']} from {o['producer']}: {o['description']} Params {json.dumps(o['params'])}. "
            f"GOAL: {'; '.join(o['goal'])}. PRECONDITIONS (checked when you accept): {'; '.join(o['preconditions']) or 'none'}. "
            f"Freshness bounds (s): {json.dumps(o['freshness_s'])}. Preferred body: {o['prefer']}. Your capability gaps: {o['capability_gaps'] or 'none'}."
            for o in state.get("offers") or []) or "none"
        if task:
            k = ctx.pack.handovers[task["kind"]]
            pre, suc = audit.get("preconditions") or {}, audit.get("success") or {}
            tstat = audit.get("task_status") or {}
            task_txt = (f"Task {task['id']} ({task['kind']}): {k.description}\nParams: {json.dumps(task['params'])}; bound so far: {json.dumps(task.get('env') or {})}\n"
                        f"GOAL: {'; '.join(k.success)}\nPhase: {phase}. Claim status in the log: {tstat.get('status')} by {tstat.get('claimed_by')}, "
                        f"lease left {tstat.get('lease_left_s')} s (a claim cannot be renewed before you accept; after accept it is renewed automatically).\n"
                        f"Memory audit, preconditions ({'; '.join(k.preconditions)}): {'OK, all fresh' if pre.get('ok') else 'NOT OK'}; "
                        f"missing: {pre.get('missing') or 'none'}; stale: {pre.get('stale') or 'none'}; bindings: {json.dumps(pre.get('env') or {})}\n"
                        f"Memory audit, goal: {'HOLDS' if suc.get('ok') else 'not yet'} (missing: {suc.get('missing') or 'none'})\n"
                        f"Ways to refresh stale facts: {json.dumps(audit.get('refresh_options') or [])}\n"
                        f"Observation you requested from other robots: {json.dumps(audit.get('requested_observation')) if audit.get('requested_observation') else 'none'}")
        else:
            task_txt = "No active task."
        hist = "\n".join(f"- {h.get('agent')}: {h.get('skill') or h.get('action')} {json.dumps(h.get('params') or h.get('task') or '')} -> "
                         f"{'OK' if h.get('ok') else 'FAILED ' + str(h.get('reason'))[:160]}" for h in (state.get("history") or [])[-12:]) or "nothing yet"
        notes = "\n".join(f"- {n['from']}: {n['text'][:500]}" for n in (state.get("notes") or [])[-10:]) or "none"
        facts = "\n".join(M.fact_rows(ctx.canvas.g, now))
        allowed = ALLOWED.get(phase, ["wait"])
        obs_note = (f" Before accepting, only observation skills ({', '.join(s for s in OBSERVATION_SKILLS if s in ctx.caps)}) and navigate_to are allowed."
                    if phase == "claimed" else "")
        return f"""You are the PLANNER of the robot '{ctx.me}' in a team of robots. Robots never command each other: they coordinate only through the shared memory and a handover log (tasks are offered, claimed, accepted after checking preconditions, completed with evidence). Inside your robot you lead four agents: Navigation (walks you to where you decide), Safety (vetoes unsafe or invalid decisions; you cannot override it, you plan again from its reasons), Memory audit (checks that the facts you rely on are true and FRESH enough), Tray verifier (checks pick / carry / place of a tray from your own sensing).

YOUR BODY: {body}

YOUR SKILLS (only these exist; arguments are entity or region ids from memory):
{skills}

HOW THE WORLD WORKS (environment rules):
{rules}

OFFERED TASKS YOU COULD CLAIM:
{offers}

YOUR CURRENT TASK:
{task_txt}

SHARED MEMORY (current facts, with age and who recorded them):
{facts}

WHAT YOUR TEAM DID SO FAR:
{hist}

MESSAGES FROM YOUR AGENTS (newest last):
{notes}

Decide the ONE next action. Allowed now (phase {phase}): {allowed}.{obs_note}
- claim: take an offered task (field "task"). Claim only work your body is suited for.
- accept: only when the memory audit says every precondition is present AND fresh.
- request_observation: ask the other robots (through the handover log) to re-observe something; fields "kind" (a handover kind from the refresh options) and "params".
- skill: run one of your skills; fields "skill" and "params".
- wait: wait for memory or the log to change; fields "seconds" (5-60) and "for".
- complete: when the memory audit says the goal holds. fail / release: give the task up, field "reason".
- idle: nothing to do.
A fact older than its freshness bound must not be trusted for acting: refresh it (observe it yourself, or request an observation) instead of failing. People move; a guest's table can change.
Answer with ONLY this JSON:
{{"reasoning": "<2-4 sentences>", "action": "<one of {allowed}>", "task": "<task id or null>", "skill": "<skill or null>", "params": {{}}, "kind": "<handover kind or null>", "seconds": null, "for": null, "reason": null}}"""

    def think(state: G1State):
        phase = state.get("phase") or "idle"
        offers = state.get("offers") or []
        sig = tuple(sorted(o["task"] for o in offers))
        if phase == "idle" and (not offers or sig == declined["offers"]):
            return Command(graph=Command.PARENT, goto=END, update={"decision": {"action": "idle", "reasoning": "nothing new to decide"}})
        prompt = prompt_for(state)
        n = int(state.get("planner_calls") or 0) + 1
        try:
            txt, dt = ctx.planner.ask(prompt)
        except Exception as e:
            ctx.note(AGENT, "planner_unreachable", reason=f"{type(e).__name__}: {e}")
            return Command(graph=Command.PARENT, goto="wait", update={"planner_calls": n, "decision": {"action": "wait", "seconds": 10, "for": "planner model"},
                                                                       "notes": [msg(AGENT, f"planner model unreachable: {type(e).__name__}: {str(e)[:200]}")]})
        (pdir / f"{int(time.time() * 1000)}_{n:03d}.txt").write_text(prompt + "\n\n===== REPLY =====\n" + txt, encoding="utf-8")
        d = parse_decision(txt) or {}
        a = d.get("action")
        allowed = ALLOWED.get(phase, ["wait"])
        problem = None
        if a not in allowed:
            problem = f"action {a!r} is not allowed in phase {phase} (allowed {allowed})"
        elif a == "claim" and not d.get("task"):
            problem = "claim needs a task id"
        elif a == "skill" and (not d.get("skill") or not isinstance(d.get("params"), dict)):
            problem = "skill needs 'skill' and a 'params' object"
        elif a == "request_observation" and not d.get("kind"):
            problem = "request_observation needs a handover 'kind'"
        ctx.note(AGENT, "decision", action=a, skill=d.get("skill"), params=d.get("params"), reason=(problem or str(d.get("reasoning")))[:400],
                 task=d.get("task"))
        if problem:
            bad = int(state.get("invalid_in_row") or 0) + 1
            return Command(graph=Command.PARENT, goto="planner" if bad < 3 else "wait",
                           update={"planner_calls": n, "invalid_in_row": bad, "decision": {"action": "invalid", "raw": txt[-400:]},
                                   "notes": [msg(AGENT, f"my last answer was invalid: {problem}. Answer with the JSON only.")]})
        d["latency_s"], d["model"] = round(dt, 1), getattr(ctx.planner, "model", "?")
        if a == "idle":
            declined["offers"] = sig
            return Command(graph=Command.PARENT, goto=END, update={"planner_calls": n, "invalid_in_row": 0, "decision": d})
        goto = "wait" if a == "wait" else "safety"
        return Command(graph=Command.PARENT, goto=goto, update={"planner_calls": n, "invalid_in_row": 0, "decision": d})

    g = StateGraph(G1State, output_schema=PlannerOut)
    g.add_node("think", think)
    g.add_edge(START, "think")
    return g.compile()
