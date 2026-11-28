"""xArm station LangGraph team (owner: xarmTeam). build_team(ctx) -> RobotTeam with 5 agents:
xarm_planner (Qwen3.5-35B), xarm_monitor (station perception worker: inspect -> live look), xarm_executor (one primitive via the
core live bridge), xarm_safety (hard rules), xarm_audit (expected vs observed effects, prediction check)."""
from __future__ import annotations

from ..core.spec import AgentSpec
from ..core.team import RobotTeam
from .agents import XarmAudit, XarmExecutor, XarmMonitor, XarmPlanner, XarmSafety
from .geometry import StationModel


def build_team(ctx) -> RobotTeam:
    live = not bool(getattr(ctx.body, "privileged", True))
    model = StationModel(ctx, live=live)
    planner = XarmPlanner(AgentSpec("xarm_planner", "planner", "plans its own steps (skill, arm, order) from the goal, skills, world rules, per-arm reach and shared memory; replans after every result; decides follow-on handovers",
                                    tools=["claim", "accept", "complete", "offer_handover"], model="qwen3.5-35b-a3b"), ctx, model)
    monitor = XarmMonitor(AgentSpec("xarm_monitor", "worker", "station perception: inspect (live: bird-eye D435i, ArUco fixtures, Cosmos-pointed SAM 3 cup + depth) and change detection in shared memory",
                              tools=["body.execute(inspect)"], model="cosmos-reason2-8b + sam3 (in the executor)", handles=list(("inspect",))), ctx)
    planner.team_monitor = monitor     # accept-time re-observation (reobserve_for_accept)
    agents = [
        monitor,
        XarmExecutor(AgentSpec("xarm_executor", "executor", "runs ONE primitive (pick/place/press) with the approved arm through the core live bridge",
                               tools=["body.execute"], handles=["pick", "place", "press"]), ctx),
        XarmSafety(AgentSpec("xarm_safety", "safety", "hard checks before motion: selected-arm reach, gripper/held object, payload, placement support, press preconditions from world rules, lease, stop"),
                   ctx, model, live=live),
        XarmAudit(AgentSpec("xarm_audit", "audit", "catalog + world-rule effects vs fresh memory, prediction check, per-arm gripper record, perceived poses and declared calibration", tools=["store"]), ctx, model),
    ]
    return RobotTeam(ctx, planner, agents)
