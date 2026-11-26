"""xArm station LangGraph team (owner: xarmTeam). build_team(ctx) -> RobotTeam with 5 agents:
xarm_planner (Qwen3.5-35B), xarm_monitor (bird-eye; fan-out), xarm_executor (one primitive via the skill layer),
xarm_safety (hard rules), xarm_audit (expected vs observed effects)."""
from __future__ import annotations

from ..core.spec import AgentSpec
from ..core.team import RobotTeam
from .agents import XarmAudit, XarmExecutor, XarmMonitor, XarmPlannerNoEmits as XarmPlanner, XarmSafety
from .geometry import StationModel


def build_team(ctx) -> RobotTeam:
    model = StationModel(ctx)
    live = not bool(getattr(ctx.body, "privileged", True))
    holding = {a: None for a in model.arms}
    ctx.extra.setdefault("xarm_initial_scratch", {"holding": holding})
    planner = XarmPlanner(AgentSpec("xarm_planner", "planner", "plans its own primitive steps from the goal, skills, world rules, per-arm reach and memory; replans after every result; offers follow-on handovers",
                                    tools=["claim", "accept", "offer_handover", "complete"], model="qwen3.5-35b-a3b"), ctx, model)
    agents = [
        XarmMonitor(AgentSpec("xarm_monitor", "monitor", "bird-eye station observation into shared memory during every step, with change detection",
                              tools=["body.observe"], model="cosmos-reason2-8b + sam3 (live)", fanout=True), ctx, model),
        XarmExecutor(AgentSpec("xarm_executor", "executor", "runs ONE primitive (pick/place/press) with the approved arm through the skill layer",
                               tools=["body.execute"], handles=["pick", "place", "press"]), ctx),
        XarmSafety(AgentSpec("xarm_safety", "safety", "hard checks before motion: per-arm reach, gripper/held object, payload, placement support, press preconditions from world rules, lease, stop"),
                   ctx, model, live=live),
        XarmAudit(AgentSpec("xarm_audit", "audit", "expected (catalog + world-rule) effects vs fresh memory; per-arm gripper record; verified effects and conflicts with provenance", tools=["store"]), ctx, model),
    ]
    return RobotTeam(ctx, planner, agents)
