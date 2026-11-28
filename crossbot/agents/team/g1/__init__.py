"""Unitree G1 agent team on the Cross-Bot LangGraph core (crossbot/agents/team/CONTRACT.md).

    g1_planner        planner   Qwen3.5-35B: claims deliver_tray from the handover log, refreshes stale memory, plans each step
    g1_navigation     executor  walk skills (navigate_to, carry, approach, open_door): stance at a table from the PERCEIVED table
                                (g1_top_cam), path, arrival check; code decisions journalled (rules.CODE_DECISIONS)
    g1_tray_verifier  verifier  after pick / carry / place: held, level, contact, right table, load on the tray (own sensing)
    g1_safety         safety    hard rules S2-S9 on top of the core base rules; the model cannot override a veto
    g1_memory_audit   audit     expected vs observed, freshness of the task's facts, conflicts, refresh options
    g1_skills         executor  G1 skill-layer worker for look_around, advance, pick, place (no decisions)

Perception-first since the g1_top_cam change (cross-bot/state/parallelRun/g1TopCamera): the planner prompt carries what the
added top camera and the MID-360 measure (free space per sector, people, tables and their free sides, seen fractions, ages);
Qwen picks ONE step; the core prediction_check (Cosmos-Reason2-8B) sees the top-camera frame of that step; Safety only vetoes.

Launch (team process): python -m crossbot.agents.team.core.proc --robot g1 --team crossbot.agents.team.g1:build_team ...
Symbolic scenarios: python -m crossbot.agents.team.g1.run_symbolic --scenario fresh|stale_moved --out <dir>"""
from __future__ import annotations

import time

from crossbot.agents.team.core import AgentSpec, RobotTeam

from .memory_audit import G1MemoryAudit
from .navigation import G1Navigation, G1Skills
from .planner import G1Planner
from .rules import CODE_DECISIONS, G1Limits, MOBILITY_SKILLS
from . import topview as TV
from .safety import G1Safety
from .tray_verifier import G1TrayVerifier
from crossbot.agents.team.core.formation import FormationMonitor

QWEN = "qwen3.5-35b-a3b"


def build_team(ctx) -> RobotTeam:
    limits = G1Limits.from_resume(ctx.resume)
    ctx.journal("code_decisions", robot=ctx.robot, ledger=CODE_DECISIONS, mode=ctx.mode)

    def check_frame(state, _ctx=ctx):
        """Frame for the core prediction_check (core change proposal B): EXACTLY the top-camera frame the planner decided on
        (cited when its prompt was built, ctx.extra['g1_cited_frame']), verified on disk by path and sha256. Missing, stale at
        citation, mismatched (the step cites another frame_id) or rotated out: no frame, and never another image
        (no_fallback). The label tells Cosmos which camera and frame it is."""
        c = _ctx.extra.get("g1_cited_frame")
        step = state.get("step") or {}
        if c is None:
            return {"path": None, "no_fallback": True, "why": "no top-camera frame was usable when the step was decided"}
        if step.get("frame_id") is not None and str(step.get("frame_id")) != str(c.get("frame_id")):
            return {"path": None, "no_fallback": True,
                    "why": f"the step cites frame {step.get('frame_id')}, the decision was made on frame {c.get('frame_id')}"}
        p, why = TV.cited_frame_file(c)
        if p is None:
            return {"path": None, "no_fallback": True, "why": why}
        return {"path": p, "no_fallback": True, "why": None,
                "label": f"The image is top-camera frame {c.get('frame_id')} ({TV.SENSOR}), the frame the planner decided on, "
                         f"captured {time.time() - float(c.get('t_wall') or time.time()):.1f} s before this check."}
    ctx.extra["check_frame"] = check_frame
    planner = G1Planner(AgentSpec("g1_planner", "planner", "decides from the goal, the top-camera view, skills, world rules and shared memory; "
                                  "claims, refreshes stale facts, accepts, picks one step at a time (look_around, advance, approach, navigate_to, "
                                  "pick, carry, place, offer), completes", tools=["claim", "accept", "offer_handover", "complete", "release"],
                                  model=QWEN), ctx, limits)
    agents = [
        G1Navigation(AgentSpec("g1_navigation", "executor", "walks to the stance the planner chose: approach(table, side) on the perceived table, "
                               "navigate_to the tray pickup, carry; path, arrival check", tools=["navigate_to", "carry", "approach", "open_door", "top view"],
                               handles=list(MOBILITY_SKILLS)), ctx, limits),
        G1Skills(AgentSpec("g1_skills", "executor", "G1 skill layer for look_around, advance, pick and place (no decisions)", tools=["body.execute"],
                           handles=["*"]), ctx),
        G1TrayVerifier(AgentSpec("g1_tray_verifier", "verifier", "tray held, level, both hands in contact, placed at the guest's current table",
                                 tools=["body report", "IMU + joint-FK telemetry", "store"], after=["pick", "carry", "place"]), ctx, limits),
        G1Safety(AgentSpec("g1_safety", "safety", "veto-only: phase, hands, near, fresh target, people clearance, tray, no-op moves, G1-L1, "
                           "fresh top view, advance/approach clearance + sigma gates"),
                 ctx, limits),
        G1MemoryAudit(AgentSpec("g1_memory_audit", "audit", "expected vs observed, freshness of task facts, conflicts, refresh options",
                                tools=["store"]), ctx),
        FormationMonitor(AgentSpec("g1_formation", "monitor", "during walks: publishes walk intent and own-pose telemetry; on a shared leg keeps "
                                   "single-file spacing from the partner's published telemetry (hold/resume locally, planner chooses slowdowns)",
                                   tools=["EventLog", "own executor speed"], fanout=True), ctx),
    ]
    return RobotTeam(ctx, planner, agents)
