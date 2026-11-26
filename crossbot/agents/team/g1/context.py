"""What every G1 agent shares inside this robot: the body (G1 skill layer), the shared memory canvas, the handover log,
the planner model and robot-local state. Nothing here is shared with other robots except through the canvas and the log.

CORE SHIM: crossbot/agents/team/core (owner: core) will publish the common Store adapter over Neo4j, the handover tools
and the planner client. Until then this file provides the same roles locally with the existing runtime pieces
(SharedCanvas, HandoverLog over EventLog, GuardedBody, task_planner.CosmosClient). Agents call only the methods below, so
switching to the core API changes this file, not the agents."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from crossbot.core.capability import skill_gaps
from crossbot.memory.filters import MemoryFilter
from crossbot.memory.view import filtered_view
from crossbot.tasks import handover as H


@dataclass
class TeamContext:
    me: str
    pack: Any
    catalog: Any
    registry: Any
    resume: Any
    canvas: Any                 # crossbot.memory.canvas.SharedCanvas (Neo4j), shared with the other robots
    log: Any                    # crossbot.runtime.logclient.HandoverLog over the EventLog, shared with the other robots
    body: Any                   # crossbot.runtime.robot.GuardedBody over the backend (symbolic world or live executor)
    planner: Any                # OpenAI-compatible client with .ask(prompt) -> (text, seconds) and .model
    state: Any                  # crossbot.runtime.robot.LocalState (robot-local, never shared)
    state_dir: Path
    execution_mode: str = "privileged_evaluation"
    clock: Any = time.time
    caps: List[str] = field(default_factory=list)

    def __post_init__(self):
        self.caps = sorted(s for s in self.catalog.skills if not skill_gaps(self.resume, s, self.catalog, self.registry))
        self.memory_filter = (MemoryFilter.deployment() if self.execution_mode == "deployment" else MemoryFilter.including_privileged())
        self.journal = Path(self.state_dir) / self.me / "team_journal.jsonl"
        self.journal.parent.mkdir(parents=True, exist_ok=True)

    # ---------------- memory ----------------
    def refresh(self):
        self.canvas.g.reload()
        if getattr(self.canvas, "store", None) is not None:
            self.canvas.ledger = self.canvas.store.load_ledger(self.canvas.ns)

    def mem(self):
        """Provenance-filtered view for decisions that allow actuation (facts stamped in the future are not evidence)."""
        return filtered_view(self.canvas.g, self.memory_filter, now=time.time() + 1.0)

    def memory_ids(self) -> set:
        return set(self.canvas.g.entities) | set(self.canvas.g.regions)

    # ---------------- journal ----------------
    def note(self, agent: str, event: str, **kw):
        rec = {"t": round(self.clock(), 3), "robot": self.me, "agent": agent, "event": event, **kw}
        with open(self.journal, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        print(f"[{self.me}/{agent}] {event} " + json.dumps({k: v for k, v in kw.items() if k in ("task", "skill", "params", "reason", "ok", "action")},
                                                          default=str)[:400], flush=True)

    # ---------------- handover tools (EventLog protocol) ----------------
    def offered(self) -> List[Dict[str, Any]]:
        out = []
        for t in self.log.tasks(statuses=["offered"]):
            p = t.get("payload") or {}
            if t.get("recipient") not in (None, "", self.me) or self.me in (t.get("rejected_by") or []):
                continue
            if p.get("kind") not in self.pack.handovers or t.get("created_by") == self.me:
                continue                                    # my own requests are for the other robots
            k = self.pack.handovers[p["kind"]]
            gaps = sorted({g for s in k.required_skills for g in skill_gaps(self.resume, s, self.catalog, self.registry)})
            out.append({"task": t["task_id"], "kind": p["kind"], "params": p.get("params") or {}, "producer": t.get("created_by"),
                        "description": k.description, "goal": list(k.success), "preconditions": list(k.preconditions or []),
                        "freshness_s": dict(k.freshness_s or {}), "prefer": list(k.prefer or []), "capability_gaps": gaps})
        return out

    def claim(self, task_id: str, lease_s: float) -> Optional[str]:
        return self.log.claim(task_id, self.me, self.caps, lease_s)

    def offer(self, kind: str, params: Dict[str, Any], cause: Optional[str], vouched=()) -> str:
        payload = H.make_payload(self.pack, kind, params, known=self.memory_ids() | set(vouched))
        tid = H.task_id_for(self.me, kind, payload["params"], (cause or "") + f":{time.time_ns()}")
        self.log.offer(tid, kind, self.me, recipient=None, required_capabilities=payload["required_skills"], refs=payload["refs"],
                       evidence=[], causes=[cause] if cause else [], payload=payload, event_id=f"{tid}:offer")
        return tid
