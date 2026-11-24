"""S12 executive selection for the per-robot runtime (docs/strategies/S12.md). PRIVILEGED EVALUATION ONLY for the
code-agent conditions; the default ('fixed_primitives') is RobotRuntime unchanged.

  fixed_primitives   RobotRuntime._execute: the kind's authored recipe, one catalog skill per step (main's behaviour).
  code_agent         the robot's own code agent writes ONE program for the task goal (no recipe) against its symbolic
                     skill API; the program runs through the robot's ActuatorGate via RobotRuntime.run_fallback (same
                     readiness check, session-bound dispatch guard, notes); success is the runtime's own memory check.
  code_agent_kdloop  as code_agent plus KDLoop typed memory: distilled programs are reused, refuted ones are blocked by
                     the critic, reflect stops spending on exhausted signatures, every episode's budget is recorded.

Everything else (claims, re-verification, leases, heartbeat, takeover rules, follow-on offers) is RobotRuntime's.
"""
from __future__ import annotations
import time
from typing import Any, Dict, Optional

from ..fallback.executive import EXECUTIVES, CodeAgentExecutive, MeteredVLM
from ..tasks import handover as H
from .readiness import require_backend
from .robot import RobotRuntime


class ExecutiveRuntime(RobotRuntime):
    def __init__(self, robot: str, pack, log, canvas, body, *, executive: str = "fixed_primitives", exec_vlm=None,
                 kdloop_dir: Optional[str] = None, exec_kw: Optional[Dict[str, Any]] = None, **kw):
        if executive not in EXECUTIVES:
            raise ValueError(f"executive must be one of {EXECUTIVES}")
        super().__init__(robot, pack, log, canvas, body, **kw)
        self.executive = executive
        self.exec_agent: Optional[CodeAgentExecutive] = None
        self.exec_results = []
        if executive != "fixed_primitives":
            contract = dict(getattr(body, "contract", {}) or {})
            if self.execution_mode != "privileged_evaluation" or contract.get("privileged") is not True or contract.get("backend_kind") != "symbolic":
                raise ValueError("the code-agent executive runs only in privileged_evaluation with a privileged symbolic adapter; "
                                 "deployment execution stays off")
            require_backend(body, "code-agent executive", robot, self.execution_mode)
            if exec_vlm is None:
                raise ValueError("code-agent executive needs a model client")
            vlm = exec_vlm if isinstance(exec_vlm, MeteredVLM) else MeteredVLM(exec_vlm)
            self.exec_agent = CodeAgentExecutive(vlm, self.pack, self.caps, kdloop=(executive == "code_agent_kdloop"),
                                                 memory_dir=kdloop_dir, **(exec_kw or {}))

    def _run_executive(self, a) -> Dict[str, Any]:
        prev = self.fallback
        self.fallback = self.exec_agent
        try:
            return self.run_fallback(a, a["kind"], dict(a.get("env") or {}), "executive", f"code-agent executive for {a['kind']}")
        finally:
            self.fallback = prev

    def _execute(self, a, k):
        if self.executive == "fixed_primitives":
            return super()._execute(a, k)
        if a.get("exec_started"):                       # restart after the program began: never replay it
            self.log.fail(a["task"], self.me, a["token"], "executive program interrupted by a restart; automatic replay refused",
                          event_id=f"{a['task']}:fail:{self.me}")
            self.note("failed", task=a["task"], reason="executive program interrupted"); self.state.d["active"] = None; self.state.save()
            return
        if a["phase"] == "accepted":
            self.log.progress(a["task"], self.me, a["token"], payload={"phase": "started", "executive": self.executive},
                              lease_s=k.lease_s, event_id=f"{a['task']}:start:{self.me}:{a['token']}")
            a["phase"] = "running"
        a["exec_started"] = True; a["step"] = 0; self.state.save()
        self.body.context = (a["task"], 0)
        stops_before = self.stops_snapshot()
        fb = self._run_executive(a)
        unacked = self.unacked_stop(stops_before)
        lost = self.claim_lost_reason(a)
        if lost or unacked:
            self.stop_after_claim_loss(a, 0, a["kind"], "; ".join(x for x in (lost, unacked) if x))
            if unacked:
                self.block(f"{unacked} during executive program on {a['task']}")
            return
        self.body.observe_full(); self.refresh()
        res = H.check_atoms(self.canvas.g, k.success, a["env"], time.time(), k.freshness_s)
        status = fb.get("status")
        ok = res.ok and status == "succeeded"
        why = "" if ok else (f"executive {status}: {fb.get('reason')}" + ("" if res.ok else "; success not verified in memory: "
                                                                            + "; ".join(res.missing + res.stale)))
        refl = self.exec_agent.distill(fb, ok, why or "confirmed by the runtime's memory check")
        rec = {"task": a["task"], "kind": a["kind"], "executive": self.executive, "status": status, "memory_ok": res.ok, "ok": ok,
               "reason": why[:400], "budget": fb.get("budget"), "program_hash": fb.get("program_hash"), "reflect": (refl or {}).get("reflect"),
               "commands": len(fb.get("commands") or [])}
        self.exec_results.append(dict(rec, code=fb.get("code"), programs=[{k2: v for k2, v in p.items() if k2 != "trace"} for p in fb.get("programs", [])]))
        self.note("executive_finished", **rec)
        if not ok:
            self.log.fail(a["task"], self.me, a["token"], f"executive {self.executive}: {why}"[:500], event_id=f"{a['task']}:fail:{self.me}")
            self.note("failed", task=a["task"], reason=why[:300]); self.state.d["active"] = None; self.state.save()
            return
        a["step"] = 1; self.state.save()
        ev = sorted({fid for c in res.checked for fid in c["fact_ids"][:1]})
        self.log.complete(a["task"], self.me, a["token"], outcome={"success": res.checked, "env": res.env, "executive": self.executive},
                          evidence=ev, event_id=f"{a['task']}:complete:{self.me}")
        a.update(phase="completed", env=res.env); self.state.save()
        self.note("completed", task=a["task"], evidence=ev)
