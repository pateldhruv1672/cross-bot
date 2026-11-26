"""Minimal EXAMPLE team (proves the core API; not any robot's final team). Five agents on any robot:
planner (Qwen3.5-35B), executor (catch-all, body), monitor (fan-out observation), safety (base hard rules), memory audit.
Duty: the environment pack's standing duties that match this robot (pack data, e.g. Go2 surveys the seating area)."""
from __future__ import annotations
from typing import Any, Dict, Optional

from .agents import ExecutorAgent, MemoryAuditNode, MonitorAgent, SafetyNode
from .spec import AgentSpec
from .team import PlannerAgent, RobotTeam
from ....core.capability import skill_gaps


class ExamplePlanner(PlannerAgent):
    duty_every_s = 20.0

    def duty_step(self, state) -> Optional[Dict[str, Any]]:
        r = self.ctx.resume
        for d in self.ctx.pack.duties:
            if d.prefer and self.ctx.robot not in d.prefer and r.embodiment_class not in d.prefer:
                continue
            if skill_gaps(r, d.skill, self.ctx.catalog, self.ctx.registry):
                continue
            return {"skill": self.ctx.catalog.canonical(d.skill), "params": dict(d.params), "why": "pack standing duty"}
        return None


def build_team(ctx) -> RobotTeam:
    p = ctx.robot.split("_")[0]
    planner = ExamplePlanner(AgentSpec(f"{p}_planner", "planner", "goal-level planner and team supervisor",
                                       tools=["offer_handover", "claim", "accept", "complete"], model="qwen3.5-35b-a3b"), ctx)
    agents = [
        ExecutorAgent(AgentSpec(f"{p}_executor", "executor", "runs one skill on the body", tools=["body.execute"], handles=["*"]), ctx),
        MonitorAgent(AgentSpec(f"{p}_monitor", "monitor", "fresh observation into shared memory during each step", tools=["body.observe"], fanout=True), ctx),
        SafetyNode(AgentSpec(f"{p}_safety", "safety", "hard pre-execution checks (base rules only)"), ctx),
        MemoryAuditNode(AgentSpec(f"{p}_audit", "audit", "expected effects vs fresh memory; conflicts to ('world','conflicts')", tools=["store"]), ctx),
    ]
    return RobotTeam(ctx, planner, agents)
