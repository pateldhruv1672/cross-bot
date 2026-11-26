"""Agent spec: what one agent in a robot team is (name, role, tools, model) and how the team graph routes to it."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional

ROLES = ("planner", "executor", "worker", "monitor", "safety", "audit", "verifier")


@dataclass
class AgentSpec:
    name: str                                   # unique inside the team, e.g. "xarm.safety"
    role: str                                   # one of ROLES
    description: str = ""
    tools: List[str] = field(default_factory=list)   # names of tools/functions the agent uses (documentation + journal)
    model: Optional[str] = None                 # e.g. "qwen3.5-35b-a3b", "cosmos-reason2-8b", "sam3"; None = code only
    handles: List[str] = field(default_factory=list)  # executor/worker: skills routed to this agent ("*" = any skill)
    fanout: bool = False                        # monitor-style agents: run in parallel (Send) alongside every execution
    after: List[str] = field(default_factory=list)    # verifier: run after these skills, before the planner sees the result

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"agent {self.name}: role {self.role!r} not in {ROLES}")
