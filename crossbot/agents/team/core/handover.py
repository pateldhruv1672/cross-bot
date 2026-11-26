"""HandoverTools: the ONLY way robots coordinate work (no central planner). Thin, journalled wrappers over the existing
EventLog protocol (crossbot.memory.events, via crossbot.runtime.logclient.HandoverLog):
    offer -> claim (lease + fencing token) -> accept (receiver re-verified preconditions) -> progress* -> complete(evidence)
    release / fail / reject at any point; the store refuses illegal transitions (raises HandoverLog.Refused).
Payloads are built and validated from the environment pack's handover kinds (crossbot.tasks.handover), so a kind says
WHAT must become true (success atoms), never HOW."""
from __future__ import annotations
import time
from typing import Any, Dict, List, Optional, Sequence

from ....tasks import handover as H
from ....core.capability import skill_gaps


class HandoverTools:
    def __init__(self, ctx):
        self.ctx = ctx

    @property
    def log(self):
        return self.ctx.log

    def _j(self, op, **kw):
        self.ctx.journal("handover", op=op, **kw)
        return {"op": op, "t": round(time.time(), 3), **kw}

    # ---------- discovery ----------
    def kinds(self) -> Dict[str, Any]:
        return dict(self.ctx.pack.handovers)

    def kinds_text(self, exclude: Sequence[str] = ()) -> str:
        rows = []
        for name, k in self.ctx.pack.handovers.items():
            if name in exclude:
                continue
            ps = ", ".join(k.params.keys()) if isinstance(getattr(k, "params", None), dict) else ""
            mine = "you can do it yourself" if not self.gaps(k) else "another robot must do it"
            rows.append(f"- {name}({ps}): {k.description} Done when: {'; '.join(k.success)}. Needs skills {list(k.required_skills)} ({mine}).")
        return "\n".join(rows) or "none"

    def gaps(self, k) -> List[str]:
        out = []
        for s in k.required_skills:
            out += skill_gaps(self.ctx.resume, s, self.ctx.catalog, self.ctx.registry)
        return sorted(set(out))

    def open_offers(self) -> List[Dict[str, Any]]:
        """Offered tasks this robot could take: recipient open or me, not rejected by me, payload valid against memory,
        required skills available on this body. Eligibility only: whether to claim is the planner's decision."""
        out = []
        for t in self.log.tasks(statuses=["offered"]):
            p = t.get("payload") or {}
            if t.get("recipient") not in (None, "", self.ctx.robot) or self.ctx.robot in (t.get("rejected_by") or []):
                continue
            k = self.ctx.pack.handovers.get(p.get("kind"))
            if k is None or self.gaps(k):
                continue
            if H.validate_payload(self.ctx.pack, p, known=self.ctx.memory_ids() | set(p.get("refs") or [])):
                continue
            out.append(t)
        return out

    # ---------- transitions ----------
    def offer(self, kind: str, params: Dict[str, Any], cause: Optional[str] = None, evidence: Sequence[str] = (),
              recipient: Optional[str] = None, vouched: Sequence[str] = (), via: str = "planner") -> Dict[str, Any]:
        payload = H.make_payload(self.ctx.pack, kind, params, known=self.ctx.memory_ids() | set(vouched))
        tid = H.task_id_for(self.ctx.robot, kind, payload["params"], cause or self.ctx.ns)
        self.log.offer(tid, kind, self.ctx.robot, recipient=recipient, required_capabilities=payload["required_skills"],
                       refs=payload["refs"], evidence=list(evidence), causes=[cause] if cause else [], payload=payload,
                       event_id=f"{tid}:offer")
        return self._j("offer", task=tid, kind=kind, params=payload["params"], cause=cause, via=via)

    def claim(self, task: Dict[str, Any]) -> Optional[str]:
        k = self.ctx.pack.handovers[(task.get("payload") or {})["kind"]]
        token = self.log.claim(task["task_id"], self.ctx.robot, self.ctx.caps, k.lease_s)
        self._j("claim", task=task["task_id"], ok=bool(token))
        return token

    def check_preconditions(self, task: Dict[str, Any]):
        """Fresh-memory re-verification of the kind's preconditions (what accept() requires)."""
        p = task["payload"]; k = self.ctx.pack.handovers[p["kind"]]
        self.ctx.refresh()
        return H.check_atoms(self.ctx.mem(), list(k.preconditions or []), dict(p["params"]), time.time(), k.freshness_s, block_g=self.ctx.canvas.g)

    def accept(self, task, token, env) -> Dict[str, Any]:
        k = self.ctx.pack.handovers[task["payload"]["kind"]]
        self.log.ack(task["task_id"], self.ctx.robot, token, {"env": env, "accepted_by": self.ctx.robot}, lease_s=k.lease_s,
                     event_id=f"{task['task_id']}:accept:{self.ctx.robot}:{token}")
        return self._j("accept", task=task["task_id"])

    def progress(self, task, token, payload, n: int) -> Dict[str, Any]:
        k = self.ctx.pack.handovers[task["payload"]["kind"]]
        self.log.progress(task["task_id"], self.ctx.robot, token, payload=payload, lease_s=k.lease_s,
                          event_id=f"{task['task_id']}:tstep{n}:{self.ctx.robot}:{token}")
        return self._j("progress", task=task["task_id"], n=n)

    def complete(self, task, token, outcome, evidence) -> Dict[str, Any]:
        self.log.complete(task["task_id"], self.ctx.robot, token, outcome, list(evidence),
                          event_id=f"{task['task_id']}:complete:{self.ctx.robot}")
        return self._j("complete", task=task["task_id"], evidence=list(evidence)[:10])

    def fail(self, task, token, reason) -> Dict[str, Any]:
        self.log.fail(task["task_id"], self.ctx.robot, token, reason[:500], event_id=f"{task['task_id']}:fail:{self.ctx.robot}:{token}")
        return self._j("fail", task=task["task_id"], reason=reason[:300])

    def release(self, task, token, reason) -> Dict[str, Any]:
        self.log.release(task["task_id"], self.ctx.robot, token, reason[:500], event_id=f"{task['task_id']}:release:{self.ctx.robot}:{token}")
        return self._j("release", task=task["task_id"], reason=reason[:300])

    def reject(self, task, reason, token=None) -> Dict[str, Any]:
        self.log.reject(task["task_id"], self.ctx.robot, reason[:500], token=token,
                        event_id=f"{task['task_id']}:reject:{self.ctx.robot}:{int(time.time())}")
        return self._j("reject", task=task["task_id"], reason=reason[:300])

    def publish(self, kind, payload, refs=(), evidence=(), causes=(), task_id=None) -> Dict[str, Any]:
        self.log.publish(kind, self.ctx.robot, refs=list(refs), evidence=list(evidence), causes=list(causes), payload=payload,
                         event_id=f"{task_id or self.ctx.robot}:{kind}:{int(time.time() * 1000)}", task_id=task_id)
        return self._j("publish", kind=kind, task=task_id)

    def still_mine(self, task, token) -> Optional[str]:
        """Fencing check before any actuation: None if the claim is still current, else the reason it is not."""
        t = self.log.get(task["task_id"])
        if not t:
            return "task vanished from the log"
        if t.get("claimed_by") != self.ctx.robot or t.get("claim_token") != token:
            return f"claim lost (now {t.get('claimed_by')}, status {t.get('status')})"
        if t.get("status") in ("completed", "failed", "cancelled", "expired", "rejected"):
            return f"task is {t.get('status')}"
        return None
