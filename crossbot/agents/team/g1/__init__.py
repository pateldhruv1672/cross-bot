"""Unitree G1 agent team on the Cross-Bot LangGraph core (crossbot/agents/team/CONTRACT.md).

    g1_planner        planner   Qwen3.5-35B: claims deliver_tray from the handover log, refreshes stale memory, plans each step
    g1_navigation     executor  walk skills (navigate_to, carry, open_door): route from map + memory, doors, arrival check
    g1_tray_verifier  verifier  after pick / carry / place: held, level, contact, right table, load on the tray (own sensing)
    g1_safety         safety    hard rules S2-S9 on top of the core base rules; the model cannot override a veto
    g1_memory_audit   audit     expected vs observed, freshness of the task's facts, conflicts, refresh options
    g1_skills         executor  G1 skill-layer worker for non-walking skills (pick, place, survey, inspect); no decisions

Launch (team process): python -m crossbot.agents.team.core.proc --robot g1 --team crossbot.agents.team.g1:build_team ...
Symbolic scenarios: python -m crossbot.agents.team.g1.run_symbolic --scenario fresh|stale_moved --out <dir>"""
from __future__ import annotations

from crossbot.agents.team.core import AgentSpec, RobotTeam

from .memory_audit import G1MemoryAudit
from .navigation import G1Navigation, G1Skills
from .planner import G1Planner
from .rules import G1Limits, MOBILITY_SKILLS
from .safety import G1Safety
from .tray_verifier import G1TrayVerifier
from crossbot.agents.team.core.formation import FormationMonitor

QWEN = "qwen3.5-35b-a3b"


def build_team(ctx) -> RobotTeam:
    limits = G1Limits.from_resume(ctx.resume)
    planner = G1Planner(AgentSpec("g1_planner", "planner", "decides from the goal, skills, world rules and shared memory; claims, refreshes stale "
                                  "facts, accepts, plans one step at a time, completes", tools=["claim", "accept", "offer_handover", "complete", "release"],
                                  model=QWEN), ctx, limits)
    agents = [
        G1Navigation(AgentSpec("g1_navigation", "executor", "walks to stations, tables and people: route from map and memory, doors, arrival check",
                               tools=["navigate_to", "carry", "open_door", "map priors"], handles=list(MOBILITY_SKILLS)), ctx, limits),
        G1Skills(AgentSpec("g1_skills", "executor", "G1 skill layer for pick, place, survey and inspect (no decisions)", tools=["body.execute"],
                           handles=["*"]), ctx),
        G1TrayVerifier(AgentSpec("g1_tray_verifier", "verifier", "tray held, level, both hands in contact, placed at the guest's current table",
                                 tools=["body report", "IMU + joint-FK telemetry", "store"], after=["pick", "carry", "place"]), ctx, limits),
        G1Safety(AgentSpec("g1_safety", "safety", "hard checks: phase, hands, near, fresh target, people clearance, tray tilt/grip, no-op moves"),
                 ctx, limits),
        G1MemoryAudit(AgentSpec("g1_memory_audit", "audit", "expected vs observed, freshness of task facts, conflicts, refresh options",
                                tools=["store"]), ctx),
        FormationMonitor(AgentSpec("g1_formation", "monitor", "during walks: publishes walk intent and own-pose telemetry; on a shared leg keeps "
                                   "single-file spacing from the partner's published telemetry (hold/resume locally, planner chooses slowdowns)",
                                   tools=["EventLog", "own executor speed"], fanout=True), ctx),
    ]
    return RobotTeam(ctx, planner, agents)
