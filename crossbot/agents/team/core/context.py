"""TeamContext: everything an agent may touch, built once per robot process and handed to every agent.

Robots share NOTHING but the Store (Neo4j canvas + team items) and the handover EventLog. The body is this robot's own
(symbolic world client, or the live physics bridge which routes to an Isaac executor)."""
from __future__ import annotations
import json, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


@dataclass
class TeamContext:
    robot: str
    pack: Any                       # crossbot.core.envpack pack (skills catalog rules, handover kinds, map priors)
    catalog: Any                    # crossbot.skills.catalog
    registry: Any
    resume: Any                     # this robot's resume (embodiment, arms, locomotion)
    caps: List[str]                 # skills this robot's body can run (catalog skills with no capability gap)
    canvas: Any                     # crossbot.memory.canvas.SharedCanvas (Neo4j namespace ns)
    log: Any                        # crossbot.runtime.logclient.HandoverLog over the EventLog
    body: Any                       # BodyAdapter (world.py)
    store: Any = None               # Neo4jTeamStore (LangGraph BaseStore)
    planner: Any = None             # QwenPlanner (planner.py), one per robot
    state_dir: Path = Path("runs/agent_teams/local")
    execution_mode: str = "privileged_evaluation"
    approvals: str = "auto"         # "auto" (policy approves, journalled) | "file" (wait for state_dir/<robot>/approvals/<id>.json)
    mode: str = "team"              # "team": no pack recipes/emits/duties, every decision by the robot's agents (fallback target 0)
                                    # "baseline": old behaviours enabled and labelled (pack emits, pack duties, approach-first, nearest arm)
    predictor: str = "model"        # outcome prediction in the check node: "model" (Cosmos) | "rules-baseline" (RQ2 baseline only)
    clock: Callable[[], float] = time.time
    say: Callable[[str], None] = lambda s: None
    extra: Dict[str, Any] = field(default_factory=dict)   # team-specific handles (Cosmos client, SAM 3 URL, ...)

    @property
    def ns(self) -> str:
        return self.canvas.ns

    def journal(self, event: str, **kw):
        """Robot-local append-only journal (state_dir/<robot>/team_journal.jsonl): the evidence for every report.
        Record field 'kind' is the journal event; a caller's own 'kind' (task / handover kind) is stored as 'task_kind'."""
        p = Path(self.state_dir) / self.robot / "team_journal.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        rec = {"t": round(self.clock(), 3), "robot": self.robot, "kind": event, **{("task_kind" if k == "kind" else k): v for k, v in kw.items()}}
        with open(p, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        self.say(f"[{self.robot}] {event} " + json.dumps({k: v for k, v in kw.items() if k in ("agent", "task", "skill", "reason", "status", "kind", "op")}, default=str)[:300])

    def fallback(self, fid: str, where: str, why: str, **kw):
        """Record that a fallback (a decision NOT made by the robot's agents) was used. Never silent: journalled here and
        collected into the run report's fallbacks section. Ids: cross-bot/state/parallelRun/agentTeams/fallbacks."""
        self.journal("fallback", id=fid, where=where, why=why, mode=self.mode, **kw)

    @property
    def baseline(self) -> bool:
        return self.mode == "baseline"

    def refresh(self):
        self.canvas.g.reload()

    def mem(self):
        """Provenance-filtered memory view for decisions that allow actuation (same rule as crossbot.runtime.robot)."""
        from ....memory.filters import MemoryFilter
        from ....memory.view import filtered_view
        f = MemoryFilter.deployment() if self.execution_mode == "deployment" else MemoryFilter.including_privileged()
        return filtered_view(self.canvas.g, f, now=time.time() + 1.0)

    def memory_ids(self) -> set:
        return set(self.canvas.g.entities) | set(self.canvas.g.regions)
