"""CodePolicyFallback: the per-robot fallback subagent and its trigger rule.

Interface agreed with the decentralized runtime (architecture #47, crossbot/runtime/robot.py RobotRuntime(fallback=...)):

    result = fallback.run(ctx, skill, params, reason)
    -> {status: succeeded|failed|ambiguous|declined, reason, evidence: [ids], program_id, commands: [cmd_id], ...}

ctx (FallbackContext protocol) supplies robot id, resume, read-only task id/token, canvas, body = the robot's ActuatorGate,
observe_full(), perceive(concept, sensors, since_s), now() and note(event). The fallback never claims, completes or releases
tasks; the runtime re-verifies skill effects in memory itself. 'ambiguous' (something actuated, outcome not established)
makes the runtime fail the task explicitly. No program is re-run after a primitive actuated: regeneration is allowed
only when the failure happened before any command reached the gate (invalid code, refused perception or planning).
"""
from __future__ import annotations
import hashlib, json, time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

from .api import ParamContractError, PrimitiveFailed, RobotAPI
from .codegen import ProgramWriter
from .sandbox import BudgetExceeded, SandboxError, run_program

TRIGGERS = ("verification_failed", "timeout", "no_progress", "low_confidence", "retry_escalated", "out_of_distribution",
            "primary_failed", "primary_unavailable")


TRIGGER_ALIASES = {"escalation": "retry_escalated", "escalated": "retry_escalated"}


class FallbackContext(Protocol):
    robot: str
    body: Any
    def perceive(self, concept: str, sensors: Sequence[str], since_s: Optional[float]) -> List[Any]: ...
    def observe_full(self) -> Dict[str, Any]: ...
    def now(self) -> float: ...
    def note(self, event: Dict[str, Any]) -> None: ...


@dataclass(frozen=True)
class FallbackTrigger:
    """Decide whether a primary-skill outcome should hand over to the fallback, and why."""
    min_confidence: float = 0.35
    timeout_s: float = 60.0
    no_progress_s: float = 15.0

    def decide(self, outcome: Dict[str, Any]) -> Optional[str]:
        if outcome.get("escalated") or outcome.get("outcome") == "escalated":
            return "retry_escalated"
        if outcome.get("unavailable"):
            return "primary_unavailable"
        if outcome.get("elapsed_s", 0) > self.timeout_s and not outcome.get("verified"):
            return "timeout"
        if outcome.get("since_progress_s", 0) > self.no_progress_s and not outcome.get("verified"):
            return "no_progress"
        c = outcome.get("confidence")
        if c is not None and float(c) < self.min_confidence:
            return "low_confidence"
        if outcome.get("ood"):
            return "out_of_distribution"
        if outcome.get("success") is False:
            return "primary_failed"
        if outcome.get("success") and outcome.get("verified") is False:
            return "verification_failed"
        return None


class CodePolicyFallback:
    def __init__(self, api_factory: Callable[[Any], RobotAPI], vlm, max_programs: int = 2, max_steps: int = 20_000,
                 max_wall_s: float = 600.0, clock: Callable[[], float] = time.monotonic):
        self.api_factory, self.writer = api_factory, ProgramWriter(vlm)
        self.max_programs, self.max_steps, self.max_wall_s, self.clock = max_programs, max_steps, max_wall_s, clock

    def supports(self, ctx, skill: str) -> bool:
        api = self.api_factory(ctx)
        return skill in api.skills and skill not in getattr(api, "unsupported", {})

    def _note(self, ctx, ev):
        """Runtime contract (#47 PR #58): ctx.note(event_type, **fields). A dict-taking note(event) is also accepted.
        Bookkeeping must never decide motion, so a failing note is recorded on the result instead of raised."""
        note = getattr(ctx, "note", None)
        if not callable(note):
            return
        ev = dict(ev); kind = ev.pop("kind")
        try:
            note(kind, **ev)
        except TypeError:
            try:
                note(dict(ev, kind=kind))
            except Exception as e:
                self._note_errors.append(f"{kind}: {type(e).__name__}")
        except Exception as e:
            self._note_errors.append(f"{kind}: {type(e).__name__}")

    def run(self, ctx, skill: str, params: Dict[str, Any], reason) -> Dict[str, Any]:
        """reason: trigger name, or the runtime's mapping {'trigger': ..., 'reason': primary failure text}."""
        t0 = self.clock()
        self._note_errors: List[str] = []
        robot = getattr(ctx, "robot", "?")
        detail = ""
        if isinstance(reason, dict):
            detail = str(reason.get("reason") or "")[:500]
            reason = reason.get("trigger")
        reason = TRIGGER_ALIASES.get(reason, reason)
        base = {"robot": robot, "skill": skill, "params": params, "trigger": reason, "primary_failure": detail, "evidence": [],
                "commands": [], "programs": []}
        if reason not in TRIGGERS:
            return dict(base, status="declined", reason=f"unknown trigger {reason!r}")
        api = self.api_factory(ctx)
        if skill in getattr(api, "unsupported", {}):
            return dict(base, status="declined", reason=f"{robot} fallback does not support {skill}: {api.unsupported[skill]}")
        if skill not in api.skills:
            return dict(base, status="declined", reason=f"{robot} fallback has no program template for {skill}")
        # Parameter contract (audit concern 3): map the runtime's catalog params onto this API's names, then require a
        # measured verifier for the skill. Every mismatch declines HERE, before generation, planning or actuation.
        try:
            params = api.normalize_params(skill, params)
            why = api.verification_problem(skill, params)
            if why:
                return dict(base, status="declined", reason=f"{robot} fallback cannot verify {skill} afterwards: {why}")
            instruction = api.instruction(skill, params)
        except (ParamContractError, KeyError, IndexError, ValueError, TypeError) as e:
            return dict(base, status="declined", reason=f"{robot} fallback parameters for {skill} do not fit: {e}")
        base["normalized_params"] = dict(params)
        objects = [str(o) for o in (getattr(ctx, "concepts", None) or [])]
        self._note(ctx, {"kind": "fallback_program_started", "robot": robot, "skill": skill, "trigger": reason, "instruction": instruction})
        last = "no program attempted"
        for attempt in range(self.max_programs):
            api = self.api_factory(ctx) if attempt else api
            prog: Dict[str, Any] = {"attempt": attempt}
            try:
                gen = self.writer.write(api, objects, (f"{reason}: primary policy for {skill} did not complete" + (f" ({detail})" if detail else ""))
                                        if attempt == 0 else last,
                                        instruction)
                prog.update(code=gen["code"], llm_calls=gen["calls"],
                            program_id="prog_" + hashlib.sha1(gen["code"].encode()).hexdigest()[:12])
                run = run_program(gen["code"], api.exported(), self.max_steps, self.max_wall_s, allow_defs=gen["allow_defs"])
                prog.update(steps=run["steps"], wall_s=run["wall_s"], trace=api.trace, said=api.said)
            except PrimitiveFailed as e:
                prog.update(error=str(e), trace=api.trace, said=api.said, actuated=e.actuated)
                base["programs"].append(prog); base["commands"] += api.commands; base["evidence"] += api.evidence
                last = f"previous program failed: {e}"
                if e.actuated or api.actuated:
                    return self._finish(ctx, base, "ambiguous", f"primitive failed after actuation: {e}", t0, prog)
                continue
            except (SandboxError, BudgetExceeded) as e:
                prog.update(error=f"sandbox: {e}", trace=api.trace, actuated=api.actuated, generated=self.writer.last_attempt)
                base["programs"].append(prog); base["commands"] += api.commands
                last = f"previous program was refused: {e}"
                if api.actuated:
                    return self._finish(ctx, base, "ambiguous", f"program stopped after actuation: {e}", t0, prog)
                continue
            except Exception as e:                       # model endpoint errors etc.: nothing actuated -> failed
                prog.update(error=f"{type(e).__name__}: {e}"); base["programs"].append(prog)
                last = f"generation error: {e}"
                if api.actuated:
                    return self._finish(ctx, base, "ambiguous", last, t0, prog)
                continue
            base["programs"].append(prog); base["commands"] += api.commands; base["evidence"] += api.evidence
            ver = api.verify_skill(skill, params)
            base["evidence"] += ver.get("evidence", [])
            if ver.get("verified") is True:
                return self._finish(ctx, base, "succeeded", "program completed and the effect was verified on a fresh observation", t0, prog)
            if api.actuated:
                return self._finish(ctx, base, "ambiguous", f"program completed but effect not verified: {ver.get('reason')}", t0, prog)
            last = f"program finished without effect: {ver.get('reason')}"
        return self._finish(ctx, base, "failed", last, t0, base["programs"][-1] if base["programs"] else {})

    def _finish(self, ctx, base, status, reason, t0, prog):
        out = dict(base, status=status, reason=reason, program_id=prog.get("program_id"), wall_s=round(self.clock() - t0, 3))
        out["evidence"] = list(dict.fromkeys(out["evidence"]))
        if self._note_errors:
            out["note_errors"] = list(self._note_errors)
        self._note(ctx, {"kind": "fallback_program_finished", "robot": out["robot"], "skill": out["skill"], "status": status, "reason": reason,
                         "program_id": out["program_id"], "commands": out["commands"], "evidence": out["evidence"][:20]})
        return out


def record_fallback_event(log, robot: str, result: Dict[str, Any], task_id: Optional[str] = None, refs: Sequence[str] = ()):
    """Publish the fallback outcome as a notification event in the shared event memory (crossbot.memory.events, PR #50).
    Does not change task state. Deterministic event id so a restart re-publishing the same outcome is idempotent."""
    eid = "fallback_" + hashlib.sha1(json.dumps([robot, task_id, result.get("program_id"), result.get("status"), result.get("trigger")]).encode()).hexdigest()[:16]
    payload = {k: result.get(k) for k in ("skill", "trigger", "status", "reason", "program_id", "commands", "wall_s")}
    return log.publish("fallback", robot, refs=list(refs), evidence=[str(e) for e in result.get("evidence", [])][:50],
                       payload=payload, event_id=eid, task_id=task_id, recipient=robot)
