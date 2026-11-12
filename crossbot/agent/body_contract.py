"""Body actuation contract kit (issue #12, pilotBackendGate 2026-11-12): conformance checks a robot body adapter
must pass before the robot's own runtime may let it take over an EventLog task (or run a fallback) under
crossbot.agent.actuation (ActuatorGate / Fence / reconcile / takeover_check).

The five capabilities the runtime guard asks for:
  single_actuator_owner           - one ActuatorGate per robot: a second gate or a second PROCESS for the same robot is
                                    refused; another robot is unaffected.
  session_fencing                 - a command under a stale or foreign claim never reaches body.execute.
  safe_stop_ack                   - when the lease is lost DURING a long command, body.stop() is acknowledged within the
                                    gate's timeout AND the command actually ends (execute returns) within that bound;
                                    only then may the claim be released.
  observe_full                    - body.observe() reports the CURRENT state of a side-effecting step's effects on every
                                    call and from a freshly constructed adapter (restart), not only deltas; before the
                                    step it must not claim the effect is present.
  ambiguous_outcome_reconciliation- crash after actuation, before the outcome record: a restarted gate reconciles from a
                                    fresh observation to 'done' and does NOT dispatch the command again; crash before
                                    actuation: never dispatched twice (one retry only when the absence is observable).

run_contract() runs them against a ContractCase and returns a report the runtime can store and check with
missing_capabilities(). It drives the body for real, so a body whose backend is 'real' is refused unless the caller
passes allow_motion=True (per-run user authorization required). Passing proves the adapter's PROTOCOL behaviour in the
backend it ran on; a symbolic or simulated pass is not physical stop or task success.
"""
from __future__ import annotations
import os, subprocess, sys, tempfile, threading, time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .actuation import ActuatorBusy, ActuatorGate, EffectVerifier, Fence, safe_release

SCHEMA = "crossbot.body_contract/v1"
CAPABILITIES = ("single_actuator_owner", "session_fencing", "safe_stop_ack", "observe_full", "ambiguous_outcome_reconciliation")
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class MotionNotAuthorized(RuntimeError):
    """run_contract would move a real robot without explicit per-run authorization."""


@dataclass
class ContractCase:
    """setup() builds a FRESH world/backend and returns make_body(); make_body() returns a NEW adapter instance over that
    same world (a restart of the robot process). step: a side-effecting command that succeeds from the initial state and
    whose effects(step) -> [(subject, predicate, object)] the robot can observe. long_step: a command that keeps the
    body moving for at least min_motion_s (defaults to step)."""
    robot: str
    setup: Callable[[], Callable[[], Any]]
    step: Dict[str, Any]
    effects: Callable[[Dict[str, Any]], List[tuple]]
    long_step: Optional[Dict[str, Any]] = None
    backend: str = "unknown"                  # symbolic | physics | real
    min_motion_s: float = 0.5
    stop_ack_timeout_s: float = 2.0


class _Counted:
    """Counts what reaches the body (the gate is what we test, the body is what must not be commanded twice)."""

    def __init__(self, body):
        self.body, self.calls = body, []

    def observe(self):
        return self.body.observe()

    def execute(self, step):
        self.calls.append(dict(step, t=time.time()))
        r = self.body.execute(step)
        self.calls[-1]["returned_t"] = time.time()
        return r

    @property
    def stop(self):
        return getattr(self.body, "stop", None)

    @property
    def safe_stop(self):
        return getattr(self.body, "safe_stop", None)


class _ClaimLog:
    """Minimal EventLog stand-in for the fence: one task with claim token and lease, wall-clock time."""

    def __init__(self, task_id, agent, token, lease_s):
        self.t = {"task_id": task_id, "status": "claimed", "claimed_by": agent, "claim_token": token,
                  "lease_until": time.time() + lease_s}
        self.released = []

    def now(self):
        return time.time()

    def get(self, task_id):
        return dict(self.t) if task_id == self.t["task_id"] else None

    def release(self, task_id, agent, token, reason=""):
        self.released.append((task_id, agent, token, reason)); self.t["status"] = "offered"


def _same(a, b):
    return a.get("action") == b.get("action") and a.get("target") == b.get("target")


def _res(ok, detail, **ev):
    return {"passed": bool(ok), "detail": detail, **ev}


def check_single_actuator_owner(case: ContractCase, state_dir: str) -> Dict[str, Any]:
    make = case.setup()
    g = ActuatorGate(case.robot, make(), state_dir=state_dir)
    try:
        try:
            ActuatorGate(case.robot, make(), state_dir=state_dir).close()
            return _res(False, "a second gate for the same robot in the same process was allowed")
        except ActuatorBusy:
            pass
        code = ("import sys; sys.path.insert(0, %r)\nfrom crossbot.agent.actuation import ActuatorGate, ActuatorBusy\n"
                "try:\n    ActuatorGate(%r, object(), state_dir=%r); print('ACQUIRED')\nexcept ActuatorBusy: print('BUSY')\n") % (_REPO, case.robot, state_dir)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60).stdout.strip()
        if out != "BUSY":
            return _res(False, f"a second process could take the actuators ({out or 'no output'})")
        other = ActuatorGate(case.robot + "__other", make(), state_dir=state_dir); other.close()
    finally:
        g.close()
    return _res(True, "second gate and second process refused; another robot independent")


def check_session_fencing(case: ContractCase, state_dir: str) -> Dict[str, Any]:
    make = case.setup()
    body = _Counted(make())
    log = _ClaimLog("contract_task", case.robot, "contract_task#3", lease_s=60)
    fence = {"f": Fence(log, "contract_task", case.robot, "contract_task#3", lease_margin_s=1.0)}
    g = ActuatorGate(case.robot, body, state_dir=state_dir, fence_provider=lambda: fence["f"])
    try:
        log.t.update(claimed_by="someone_else", claim_token="contract_task#4")         # claim moved on: we are foreign/stale
        r1 = g.execute(case.step)
        if body.calls:
            return _res(False, "a command under a foreign claim reached the body", result=r1)
        log.t.update(claimed_by=case.robot, claim_token="contract_task#3")
        r2 = g.execute(case.step)
        if len(body.calls) != 1 or not r2.get("success"):
            return _res(False, f"valid claim did not execute exactly once (calls {len(body.calls)}, {r2.get('failure_reason')})")
        fence["f"] = Fence(log, "contract_task", case.robot, "contract_task#2", lease_margin_s=1.0)   # an older redelivered command
        log.t.update(claim_token="contract_task#2")
        r3 = g.execute(case.step)
        if len(body.calls) != 1 or not r3.get("stale"):
            return _res(False, "a command with an older token than one already executed reached the body", result=r3)
    finally:
        g.close()
    return _res(True, "foreign and stale-token commands refused before the body; valid claim executed once")


def check_safe_stop_ack(case: ContractCase, state_dir: str) -> Dict[str, Any]:
    make = case.setup()
    raw = make()
    if not callable(getattr(raw, "safe_stop", None)) and not callable(getattr(raw, "stop", None)):
        return _res(False, "body has no safe_stop()/stop(): a lost lease cannot stop motion")
    body = _Counted(raw)
    step = case.long_step or case.step
    margin, lead = 1.0, 0.3                                    # watchdog fires ~lead s into the command
    log = _ClaimLog("contract_task", case.robot, "contract_task#1", lease_s=margin + lead)
    g = ActuatorGate(case.robot, body, state_dir=state_dir, stop_ack_timeout_s=case.stop_ack_timeout_s, watchdog_s=0.02,
                     fence_provider=lambda: Fence(log, "contract_task", case.robot, "contract_task#1", lease_margin_s=margin))
    try:
        time.sleep(0.05)
        r = g.execute(step)
        if not body.calls:
            return _res(False, f"long step never reached the body ({r.get('failure_reason')})")
        c = body.calls[-1]
        if g.last_stop is None:
            return _res(False, f"command finished in {c['returned_t'] - c['t']:.2f} s before the lease watchdog could test a stop; "
                               f"provide a long_step that keeps the body moving >= {case.min_motion_s} s", run_s=round(c["returned_t"] - c["t"], 3))
        if not g.last_stop["acked"]:
            return _res(False, f"stop not acknowledged within {case.stop_ack_timeout_s} s; claim must be kept")
        tail = c["returned_t"] - g.last_stop["t"]
        if tail > case.stop_ack_timeout_s + 0.25:
            return _res(False, f"stop acknowledged but the command kept running {tail:.2f} s afterwards (not quiescent)")
        rel = safe_release(g, log, "contract_task", case.robot, "contract_task#1", reason="contract lease loss")
        if not rel.get("released"):
            return _res(False, f"acknowledged stop but release refused: {rel.get('reason')}")
        if not r.get("ambiguous"):
            return _res(False, "a command cut off by a stop was reported as a clean outcome")
    finally:
        g.close()
    return _res(True, f"stop acked; command ended {tail:.2f} s after the stop; claim released only afterwards; outcome left ambiguous",
                stop_to_return_s=round(tail, 3))


def check_observe_full(case: ContractCase, state_dir: str) -> Dict[str, Any]:
    make = case.setup()
    body = make()
    exp = case.effects(case.step)
    if not exp:
        return _res(False, "step has no checkable effects")
    pre = EffectVerifier(case.effects, make().observe)(case.step)
    if pre == "done":
        return _res(False, "effect reported present before the step ran (false positive)")
    body.observe(); body.observe()                             # a delta observer has now 'used up' its facts
    r = body.execute(case.step)
    if not r.get("success"):
        return _res(False, f"step failed from the initial state: {r.get('failure_reason')}")
    verdicts = [EffectVerifier(case.effects, body.observe)(case.step) for _ in range(2)]
    fresh = EffectVerifier(case.effects, make().observe)(case.step)
    if verdicts != ["done", "done"] or fresh != "done":
        return _res(False, f"effects not in every fresh observation (same adapter twice: {verdicts}; restarted adapter: {fresh}); "
                           "reconciliation would stay unknown and block", pre=pre)
    return _res(True, f"effects {exp} visible on repeated and restarted observations; before the step: {pre}", pre=pre)


def check_ambiguous_outcome_reconciliation(case: ContractCase, state_dir: str) -> Dict[str, Any]:
    out = {}
    # crash AFTER actuation, before the outcome record
    make = case.setup()
    body = _Counted(make())
    g = ActuatorGate(case.robot, body, state_dir=os.path.join(state_dir, "after"))
    g.journal.append({"cmd_id": "contract-after", "robot": case.robot, "action": case.step.get("action"), "target": case.step.get("target"),
                      "args": case.step.get("args") or {}, "task_id": None, "token": None, "phase": "intent"})
    body.execute(case.step)                                    # body moved; process dies before the outcome
    g.close()
    body2 = _Counted(make())                                   # restarted adapter, same world
    g2 = ActuatorGate(case.robot, body2, state_dir=os.path.join(state_dir, "after"), verifier=EffectVerifier(case.effects, body2.observe))
    try:
        r = g2.execute(case.step)                              # at-least-once redelivery
        out["after"] = {"dispatched_again": len(body2.calls), "reconciled": bool(r.get("reconciled")), "reason": r.get("failure_reason")}
    finally:
        g2.close()
    # crash BEFORE actuation
    make = case.setup()
    body = _Counted(make())
    g = ActuatorGate(case.robot, body, state_dir=os.path.join(state_dir, "before"))
    g.journal.append({"cmd_id": "contract-before", "robot": case.robot, "action": case.step.get("action"), "target": case.step.get("target"),
                      "args": case.step.get("args") or {}, "task_id": None, "token": None, "phase": "intent"})
    g.close()
    body2 = _Counted(make())
    g2 = ActuatorGate(case.robot, body2, state_dir=os.path.join(state_dir, "before"), verifier=EffectVerifier(case.effects, body2.observe))
    try:
        r = g2.execute(case.step)
        out["before"] = {"dispatched": len(body2.calls), "first": "executed" if not r.get("not_executed") else ("blocked" if r.get("ambiguous") else "reconciled")}
    finally:
        g2.close()
    a, b = out["after"], out["before"]
    if a["dispatched_again"]:
        return _res(False, "crash after actuation: the restarted robot dispatched the command again", **out)
    if not a["reconciled"]:
        return _res(False, f"crash after actuation: not reconciled to done ({a['reason']}); safe but the task cannot progress", **out)
    if b["dispatched"] > 1:
        return _res(False, "crash before actuation: dispatched more than once", **out)
    live = b["first"] == "executed"
    return _res(True, "crash-after reconciled to done without re-dispatch; crash-before " +
                ("retried once after a fresh check" if live else "blocked (absence not observable): safe, needs inspection"), live_after_crash_before=live, **out)


CHECKS = {"single_actuator_owner": check_single_actuator_owner, "session_fencing": check_session_fencing,
          "safe_stop_ack": check_safe_stop_ack, "observe_full": check_observe_full,
          "ambiguous_outcome_reconciliation": check_ambiguous_outcome_reconciliation}


def run_contract(case: ContractCase, allow_motion: bool = False, only=None) -> Dict[str, Any]:
    if case.backend == "real" and not allow_motion:
        raise MotionNotAuthorized(f"{case.robot}: contract checks command the body; a real robot needs explicit per-run authorization (allow_motion=True)")
    results = {}
    for name in (only or CAPABILITIES):
        with tempfile.TemporaryDirectory(prefix=f"contract_{name}_") as d:
            try:
                results[name] = CHECKS[name](case, d)
            except Exception as e:                             # a crashing adapter fails the property, it does not pass silently
                results[name] = _res(False, f"check raised {type(e).__name__}: {e}")
    caps = [k for k, v in results.items() if v["passed"]]
    return {"schema": SCHEMA, "robot": case.robot, "backend": case.backend, "at": time.time(), "results": results,
            "capabilities": caps, "takeover_ready": all(results.get(k, {}).get("passed") for k in CAPABILITIES),
            "note": f"protocol conformance on the '{case.backend}' backend only; not physical stop or task success"}


def missing_capabilities(report: Optional[Dict[str, Any]], required=CAPABILITIES) -> List[str]:
    """For the runtime guard: capabilities still missing (all of them when there is no report)."""
    if not report or report.get("schema") != SCHEMA:
        return list(required)
    return [k for k in required if not report.get("results", {}).get(k, {}).get("passed")]
