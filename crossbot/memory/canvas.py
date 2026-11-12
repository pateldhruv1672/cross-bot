"""Shared canvas: the memory common to all robots (our multi-robot extension of MessyMem).

Every robot has a LOCAL MemoryGraph inside its own agent. The canvas is a separate MemoryGraph outside every robot's
agent, so no robot owns or commands the others (it is context, not a dispatcher). It stores:
  * world facts and body-conditioned evidence pushed by any robot (provenance = observer);
  * a task-progress ledger (task -> steps with status and evidence) so one robot can continue another's task.
Entity identity across robots is assumed to be resolved upstream (same id = same entity); the OCC4M-style tracker
that associates detections from different robots is a separate component (TODO.md Phase 3).
Promotion rule for 'locked': a no_motion_despite_contact attempt becomes the world fact locked=true only if the
applied force exceeded the door's known opening force, or two different robots both failed with contact.
"""
from __future__ import annotations
import time
from typing import Any, Dict, List, Optional
from .graph import MemoryGraph, Fact

CAPABILITY_FOR = {"pickable": "payload_kg", "pushable": "max_push_force_n", "open_attempt": "max_pull_force_n",
                  "accessible": "reach_m", "reachable": "reach_m", "mobility": "payload_kg"}
NEGATIVE = (False, "no_motion_despite_contact", "false", "no", "non-interactive")


def transfer_verdict(f: Fact, reader) -> str:
    """Does another body's outcome predict the reader's? A failure by a STRONGER body predicts failure for a weaker
    reader; a success by a WEAKER body predicts success for a stronger reader; anything else is untested."""
    cap = CAPABILITY_FOR.get(f.predicate)
    if cap is None or cap not in f.capability_context:
        return "untested_for_you"
    w, r = float(f.capability_context[cap]), float(getattr(reader, cap, 0.0))
    if r <= 0:
        return "not_applicable_to_your_body"
    neg = f.obj in NEGATIVE
    return "likely_same_for_you" if (neg and r <= w) or ((not neg) and r >= w) else "untested_for_you"


class SharedCanvas:
    """store=None: in-process canvas (unit tests). store=Neo4jStore: the canvas is namespace `namespace` of the shared
    Neo4j graph (every robot process on the tailnet sees the same canvas); the task ledger is persisted as
    (:LedgerTask)-[:HAS_STEP]->(:LedgerStep)."""
    def __init__(self, store=None, namespace: str = "shared"):
        if isinstance(store, str):
            raise TypeError("SharedCanvas no longer takes a file path (SQLite was removed); pass a Neo4jStore")
        self.g = MemoryGraph(store, namespace)
        self.store, self.ns = store, namespace
        self.ledger: Dict[str, Dict[str, Any]] = store.load_ledger(namespace) if store is not None else {}

    def _save(self, task_id: str):
        if self.store is not None:
            self.store.save_ledger_task(self.ns, task_id, self.ledger[task_id])

    def push(self, robot: str, local: MemoryGraph, since: float = 0.0) -> int:
        """Copy a robot's local entities and facts (newer than `since`) into the canvas. Returns facts copied."""
        n = 0
        for e in local.entities.values():
            self.g.add_entity(e.id, e.type, e.label, e.aliases, e.attrs, e.created_t)
        for rid, r in local.regions.items():
            if rid not in self.g.regions:
                self.g.add_place(rid, local.entities[rid].label, r.polygon, r.z_range, type=local.entities[rid].type,
                                 source=local.entities[rid].attrs.get("source", "layout"))
        for eid, est in local.poses.items():       # pose estimates: newest wins (cross-robot fusion happens on ingest into the canvas)
            cur = self.g.poses.get(eid)
            if cur is None or est.last_seen > cur.last_seen:
                self.g.poses[eid] = est
                if self.g.store is not None:
                    self.g.store.set_pose(self.ns, eid, est, source="layout" if est.status == "layout" else "perception")
        for f in sorted(local.facts.values(), key=lambda f: f.valid_from):
            if f.valid_from < since or f.capability_context.get("_pushed"):
                continue
            self.g.assert_fact(f.subject, f.predicate, f.obj, f.valid_from, observer=f.observer or robot, confidence=f.confidence,
                               source=f.source, scope=f.scope, body=f.body, capability_context=f.capability_context, evidence=f.evidence)
            local.mark_fact(f.id, "_pushed", True)
            n += 1
            if f.predicate == "open_attempt":
                self._promote_locked(f.subject, f.valid_from)
        return n

    def _promote_locked(self, door: str, t: float):
        if (cur := self.g.current(door, "locked")) is not None and cur.obj is True:
            return
        fails = [f for f in self.g.facts_of(door, include_incoming=False, predicate="open_attempt") if f.obj == "no_motion_despite_contact" and f.valid_to is None]
        need = self.g.current(door, "open_force_n")
        strong = [f for f in fails if need is not None and f.capability_context.get("applied_force_n", 0) >= float(need.obj)]
        bodies = {f.body for f in fails}
        if strong or len(bodies) >= 2:
            self.g.assert_fact(door, "locked", True, t, observer="canvas", source="promotion", confidence=0.9 if strong else 0.75,
                               evidence=sum((f.evidence for f in fails), []),
                               capability_context={"reason": "force above opening force" if strong else f"failed for {sorted(bodies)}"})

    def view_for(self, fact_ids: List[str], manifest) -> List[Dict[str, Any]]:
        """Facts for one robot's planner: text + provenance; other bodies' evidence carries a transfer verdict."""
        out = []
        for fid in fact_ids:
            f = self.g.facts[fid]
            d = {"fact": fid, "text": self.g.fact_text(f, with_ids=True), "subject": f.subject, "relation": f.predicate,
                 "object": f.obj, "by": f.observer, "confidence": f.confidence, "current": f.valid_to is None}
            if f.scope == "body":
                d["body"] = f.body
                d["applies_to_you"] = "your own experience" if f.body == manifest.robot else transfer_verdict(f, manifest)
            out.append(d)
        return out

    # ---- task-progress ledger ----
    def ledger_open(self, task_id: str, goal: str, steps: List[str], by: str):
        if task_id not in self.ledger:
            self.ledger[task_id] = {"goal": goal, "created_by": by, "steps": {s: {"status": "pending", "evidence": [], "history": []} for s in steps}}
            self._save(task_id)

    def ledger_update(self, task_id: str, step: str, status: str, robot: str, evidence: Optional[List[str]] = None):
        if status == "done_verified" and not evidence:
            raise ValueError("done_verified needs evidence")
        s = self.ledger[task_id]["steps"][step]
        s["status"] = status; s["evidence"] = list(evidence or s["evidence"]); s["history"].append({"t": time.time(), "robot": robot, "status": status})
        self._save(task_id)

    def remaining(self, task_id: str) -> List[str]:
        return [k for k, v in self.ledger[task_id]["steps"].items() if v["status"] != "done_verified"]
