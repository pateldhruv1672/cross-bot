"""Minimal EXAMPLE team (proves the core API; not any robot's final team). Five agents on any robot:
planner (Qwen3.5-35B), executor (catch-all, body), monitor (fan-out observation), safety (base hard rules), memory audit.

Team mode (default): every decision is the planner's: claims, steps (with the arm for multi-arm bodies), follow-on handovers
(PlannerAgent.follow_ons) and, for mobile robots, standing duties from memory (PlannerAgent.duty_step). No pack emits, no pack
duties, no approach-first. Baseline mode (--mode baseline): pack duties (F2), pack emits (F1) and approach-first (F4) are
switched on and every use is journalled as a fallback."""
from __future__ import annotations
from typing import Any, Dict, Optional

from .agents import ExecutorAgent, MemoryAuditNode, MonitorAgent, SafetyNode
from .spec import AgentSpec
from .team import PlannerAgent, RobotTeam
from ....core.capability import skill_gaps


class ExamplePlanner(PlannerAgent):
    def __init__(self, spec, ctx, **kw):
        super().__init__(spec, ctx, **kw)
        self.duty_every_s = (20.0 if ctx.baseline else 30.0) if getattr(ctx.resume, "mobile", False) else None

    def duty_step(self, state) -> Optional[Dict[str, Any]]:
        if not self.ctx.baseline:
            return super().duty_step(state)              # the planner decides from memory (F2 fixed)
        r = self.ctx.resume
        for d in self.ctx.pack.duties:                   # BASELINE flag: the pack's standing duties (F2)
            if d.prefer and self.ctx.robot not in d.prefer and r.embodiment_class not in d.prefer:
                continue
            if skill_gaps(r, d.skill, self.ctx.catalog, self.ctx.registry):
                continue
            self.ctx.fallback("F2", "ExamplePlanner.duty_step (baseline flag)", f"pack standing duty {d.skill}{dict(d.params)}")
            return {"skill": self.ctx.catalog.canonical(d.skill), "params": dict(d.params), "why": "pack standing duty"}
        return None


def build_team(ctx) -> RobotTeam:
    p = ctx.robot.split("_")[0]
    planner = ExamplePlanner(AgentSpec(f"{p}_planner", "planner", "goal-level planner and team supervisor (claims, steps with arm, follow-on offers, duties)",
                                       tools=["offer_handover", "claim", "accept", "complete"], model="qwen3.5-35b-a3b"), ctx)
    ex = ExecutorAgent(AgentSpec(f"{p}_executor", "executor", "runs one skill on the body", tools=["body.execute"], handles=["*"]), ctx)
    ex.approach_first = ctx.baseline                    # F4: opt-in only (baseline flag here)
    agents = [
        ex,
        MonitorAgent(AgentSpec(f"{p}_monitor", "monitor", "fresh observation into shared memory during each step", tools=["body.observe"], fanout=True), ctx),
        SafetyNode(AgentSpec(f"{p}_safety", "safety", "hard pre-execution checks (base rules only)"), ctx),
        MemoryAuditNode(AgentSpec(f"{p}_audit", "audit", "expected effects vs fresh memory; conflicts to ('world','conflicts')", tools=["store"]), ctx),
    ]
    return RobotTeam(ctx, planner, agents)
