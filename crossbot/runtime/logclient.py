"""Thin adapter over crossbot.memory.events.EventLog (memory workstream) for the robot runtime and the harness:
normalises snapshots (task_id), returns claim tokens, and exposes the refusal type. No logic of its own."""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence

from ..memory.events import TransitionRefused


def _norm(t: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not t:
        return t
    d = dict(t); d["task_id"] = d.get("id")
    return d


class HandoverLog:
    Refused = TransitionRefused

    def __init__(self, log):
        self.log = log

    def offer(self, task_id, kind, producer, **kw):
        return self.log.offer(task_id, kind, producer, **kw)

    def publish(self, kind, producer, **kw):
        return self.log.publish(kind, producer, **kw)

    def claim(self, task_id, agent, caps, lease_s) -> Optional[str]:
        try:
            r = self.log.claim(task_id, agent, caps, lease_s)
        except TransitionRefused:
            return None
        return r.get("token") or (r.get("task") or {}).get("claim_token")

    def ack(self, task_id, agent, token, payload, lease_s=60.0, event_id=None):
        return self.log.accept(task_id, agent, token, payload, lease_s=lease_s, event_id=event_id)

    def progress(self, task_id, agent, token, payload=None, lease_s=60.0, event_id=None, note=""):
        return self.log.progress(task_id, agent, token, note=note, lease_s=lease_s, payload=payload, event_id=event_id)

    def complete(self, task_id, agent, token, outcome, evidence, event_id=None):
        return self.log.complete(task_id, agent, token, outcome=outcome, evidence=evidence, event_id=event_id)

    def fail(self, task_id, agent, token, reason, event_id=None):
        return self.log.fail(task_id, agent, token, reason, event_id=event_id)

    def release(self, task_id, agent, token, reason, event_id=None):
        return self.log.release(task_id, agent, token, reason, event_id=event_id)

    def reject(self, task_id, agent, reason, token=None, event_id=None):
        return self.log.reject(task_id, agent, reason, token=token, event_id=event_id)

    def poll(self, agent, caps, after_seq=0, limit=100) -> List[Dict[str, Any]]:
        return self.log.poll(agent, caps, after_seq=after_seq, limit=limit)

    def poll_all(self, after_seq=0, limit=500) -> List[Dict[str, Any]]:
        return self.log.poll("__observer__", (), after_seq=after_seq, limit=limit, include_all=True)

    def get(self, task_id) -> Optional[Dict[str, Any]]:
        return _norm(self.log.get(task_id))

    def tasks(self, agent=None, statuses=None) -> List[Dict[str, Any]]:
        return [_norm(t) for t in self.log.tasks(agent=agent, statuses=statuses)]

    def history(self, task_id):
        return self.log.history(task_id)
