"""Robot-local actuation safety for at-least-once task delivery (issue #12 follow-up; contract 2026-11-12 02:00).

The shared EventLog (crossbot.memory.events) delivers task events AT LEAST ONCE, and its fencing tokens stop STALE STORE
WRITES. Neither one can stop a motor command that is already running, nor tell whether a command that was running
when a robot crashed actually moved anything. This module is the robot's own last line before its body:

  ActuatorGate  - the SINGLE local owner of one robot's actuators: an OS file lock per robot (a second process for the
                  same robot cannot command the body), one command at a time, and a robot-local, fsync'ed command
                  journal (intent before the body moves, outcome after). Nothing here is shared between robots.
  Fence         - the claim a command runs under (task, fencing token, lease). Checked against the EventLog before
                  dispatch (stale or foreign tokens are refused before the body moves) and by a watchdog while the
                  command runs: when the lease is lost or about to expire, the gate commands body.stop() and waits for the
                  stop acknowledgement. The robot releases its claim only after that ack (safe_release); without an ack
                  it keeps the claim, reports, and the outcome stays ambiguous.
  reconcile     - a command with an intent but no outcome (crash after actuation, before the event was written; or a
                  lease-loss stop) is AMBIGUOUS. Before anything is retried, the robot inspects its body (fresh
                  observation) and memory through a verifier: effect present -> recorded as done, never repeated;
                  absent on a fresh observation -> may be retried; unknown -> blocked and escalated. Actions with
                  physical side effects (pick, press, place, handover, delivery, ...) are never blindly repeated;
                  only actions declared idempotent (navigation, observation, reporting) are retried without proof.
  takeover_check- the same rule for a robot that claims a task whose previous claimant started actuating (progress
                  "actuation:<cmd>" without an outcome) and then lost its lease or crashed.

Protocol tests here prove the control logic only; they are not physical handover success.
"""
from __future__ import annotations
import errno, fcntl, json, os, threading, time, uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional

IDEMPOTENT = frozenset({"navigate_to", "move_to", "explore_frontier", "survey", "inspect", "report", "observe", "request_help",
                        "stop", "move_arm_to"})
ACTUATION_NOTE = "actuation:"          # progress-note prefix a robot publishes before a side-effecting command


QUIESCENT_SPEED = 0.01     # m/s or rad/s: a reported residual speed above this means the body is still moving


def stop_status(result: Any, max_speed: float = QUIESCENT_SPEED) -> Dict[str, Any]:
    """Canonical reading of a body's stop()/safe_stop() result. ONLY these count as acknowledged:
      result is True                                  (legacy boolean contract)
      a Mapping with result["acknowledged"] is True   (preferred: {"acknowledged": True, "quiescent": ..., "speed": ...})
    Everything else is NOT acknowledged: False/None, truthy non-True values (1, "ok", "acknowledged"), a Mapping whose
    "acknowledged" is missing or not exactly True, exceptions, timeouts. An acknowledged Mapping is still refused when the
    backend says it is not quiescent (quiescent is not True when present) or reports a residual speed above max_speed.
    quiescent: True | False | "unknown" (unknown = the backend did not report it; recorded, not assumed)."""
    if result is True:
        return {"acked": True, "quiescent": "unknown", "detail": "legacy True (no quiescence reported)"}
    if not isinstance(result, Mapping):
        return {"acked": False, "quiescent": "unknown", "detail": f"not an acknowledgement: {type(result).__name__} {str(result)[:80]!r}"}
    if result.get("acknowledged") is not True:
        return {"acked": False, "quiescent": "unknown", "detail": f"acknowledged={result.get('acknowledged')!r} {str(result.get('reason', ''))[:120]}".strip()}
    q = result.get("quiescent", "unknown")
    speed = result.get("speed", result.get("max_speed"))
    if "quiescent" in result and q is not True:
        return {"acked": False, "quiescent": False, "detail": f"acknowledged but quiescent={q!r}"}
    if speed is not None:
        try:
            speed = abs(float(speed))
        except (TypeError, ValueError):
            return {"acked": False, "quiescent": "unknown", "detail": f"unreadable speed {speed!r}"}
        if speed > max_speed:
            return {"acked": False, "quiescent": False, "detail": f"acknowledged but residual speed {speed:.4f} > {max_speed}"}
        q = True if q is True or "quiescent" not in result else q
    return {"acked": True, "quiescent": q if q is True else "unknown", "detail": "acknowledged", "speed": speed}


def stop_acknowledged(result: Any, max_speed: float = QUIESCENT_SPEED) -> bool:
    """True only for an explicit acknowledgement (see stop_status). Use this everywhere a stop result is read."""
    return stop_status(result, max_speed)["acked"]


def call_stop(body, timeout_s: float, max_speed: float = QUIESCENT_SPEED) -> Dict[str, Any]:
    """Stop a body and wait for its answer: prefers body.safe_stop() (the readiness contract), falls back to body.stop().
    An exception, a timeout or a missing stop method is never an acknowledgement."""
    fn = getattr(body, "safe_stop", None)
    name = "safe_stop"
    if not callable(fn):
        fn, name = getattr(body, "stop", None), "stop"
    if not callable(fn):
        return {"acked": False, "quiescent": "unknown", "detail": "body has no safe_stop()/stop()", "method": None}
    done, box = threading.Event(), {}

    def call():
        try:
            box["r"] = fn()
        except Exception as e:                                # a crashing stop is not an acknowledgement
            box["exc"] = f"{type(e).__name__}: {e}"
        finally:
            done.set()
    threading.Thread(target=call, daemon=True).start()
    if not done.wait(timeout_s):
        return {"acked": False, "quiescent": "unknown", "detail": f"{name}() did not answer within {timeout_s:.2f} s", "method": name}
    if "exc" in box:
        return {"acked": False, "quiescent": "unknown", "detail": f"{name}() raised {box['exc'][:200]}", "method": name}
    return {**stop_status(box.get("r"), max_speed), "method": name}


class ActuatorBusy(RuntimeError):
    """Another process (or gate) already owns this robot's actuators."""


def token_version(token: Optional[str]) -> int:
    try:
        return int(str(token).rsplit("#", 1)[1])
    except (IndexError, ValueError, TypeError):
        return -1


@dataclass
class Fence:
    """The claim a command runs under. lease_margin_s: stop this long BEFORE the lease ends, so the robot is stopped
    (and acknowledged) before any other robot can take the task over."""
    log: Any
    task_id: str
    agent: str
    token: str
    lease_margin_s: float = 5.0

    def check(self) -> Optional[str]:
        """None if this robot may still actuate under the claim; otherwise the reason it may not."""
        try:
            t = self.log.get(self.task_id)
        except Exception as e:                              # store unreachable: we cannot prove the claim -> stop
            return f"claim unverifiable ({type(e).__name__}: {e})"
        if not t:
            return f"task {self.task_id} unknown"
        if t.get("claimed_by") != self.agent or t.get("claim_token") != self.token:
            return (f"stale claim: task {self.task_id} is {t.get('status')} with token {t.get('claim_token')} by {t.get('claimed_by')}, "
                    f"command carries {self.token}")
        if t.get("status") not in ("claimed", "accepted", "in_progress"):
            return f"task {self.task_id} is {t.get('status')}"
        lu = t.get("lease_until")
        if lu is not None and float(lu) - self.log.now() < self.lease_margin_s:
            return f"lease ends in {float(lu) - self.log.now():.1f} s (< margin {self.lease_margin_s:.1f} s)"
        return None


class ActuationJournal:
    """Robot-local append-only JSONL, fsync'ed on every record. Replay gives the commands with an intent and no outcome."""

    def __init__(self, path: str):
        self.path = os.path.expanduser(path)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self.records: List[Dict[str, Any]] = []
        if os.path.exists(self.path):
            with open(self.path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            self.records.append(json.loads(line))
                        except json.JSONDecodeError:            # torn last line after a crash: ignore it
                            pass

    def append(self, rec: Dict[str, Any]):
        rec = dict(rec, t=time.time())
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n"); f.flush(); os.fsync(f.fileno())
        self.records.append(rec)

    def state(self) -> Dict[str, Dict[str, Any]]:
        cmds: Dict[str, Dict[str, Any]] = {}
        for r in self.records:
            c = cmds.setdefault(r["cmd_id"], {"cmd_id": r["cmd_id"]})
            if r["phase"] == "intent":
                c.update({k: r.get(k) for k in ("robot", "task_id", "token", "action", "target", "args")}, intent_t=r["t"], status="pending")
            elif r["phase"] == "outcome":
                c.update(status="done" if r.get("success") else "failed", outcome=r)
            elif r["phase"] == "stopped":
                c.update(status="ambiguous", stop=r)
            elif r["phase"] == "reconciled":
                c.update(status=r["verdict"] if r["verdict"] in ("done", "not_done") else "ambiguous", reconciled=r)
        return cmds

    def unresolved(self) -> List[Dict[str, Any]]:
        """Intent without a final outcome: pending at crash, or stopped mid-command and not yet reconciled."""
        return [c for c in self.state().values() if c.get("status") in ("pending", "ambiguous") and "intent_t" in c]

    def max_token_version(self, task_id: str) -> int:
        return max([token_version(r.get("token")) for r in self.records if r.get("task_id") == task_id] or [-1])


class ActuatorGate:
    """Single local actuator owner for one robot. Wrap the body: gate.execute(step) instead of body.execute(step)."""

    def __init__(self, robot: str, body, state_dir: str = "~/.crossbot/actuation", fence_provider: Optional[Callable[[], Optional[Fence]]] = None,
                 verifier: Optional[Callable[[Dict[str, Any]], str]] = None, idempotent: Iterable[str] = IDEMPOTENT,
                 watchdog_s: float = 0.05, stop_ack_timeout_s: float = 2.0, quiescent_speed: float = QUIESCENT_SPEED):
        self.robot, self.body = robot, body
        d = os.path.expanduser(state_dir)
        os.makedirs(d, exist_ok=True)
        self._lockf = open(os.path.join(d, f"{robot}.actuator.lock"), "a+")
        try:
            fcntl.flock(self._lockf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            self._lockf.close()
            if e.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                raise ActuatorBusy(f"{robot}: actuators already owned by another process/gate (lock {d}/{robot}.actuator.lock)") from None
            raise
        self._lockf.seek(0); self._lockf.truncate(); self._lockf.write(f"{os.getpid()}\n"); self._lockf.flush()
        self.journal = ActuationJournal(os.path.join(d, f"{robot}.journal.jsonl"))
        self.fence_provider, self.verifier = fence_provider, verifier
        self.idempotent = set(idempotent)
        self.watchdog_s, self.stop_ack_timeout_s, self.quiescent_speed = watchdog_s, stop_ack_timeout_s, quiescent_speed
        self._cmd_lock = threading.Lock()
        self.in_flight: Optional[Dict[str, Any]] = None
        self.last_stop: Optional[Dict[str, Any]] = None
        self._closed = False
        # Optional pre-dispatch check evaluated INSIDE the command lock immediately before body.execute (after the claim
        # fence): callable(step) -> None (ok) or a refusal reason. Owners arm it for session-bound features.
        self.dispatch_guard: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None
        self._session = None
        try:                                                    # body_contract session binding (#62): lazy, no import cycle
            from .body_contract import contract_session_of
            self._session = contract_session_of(self)
            if self._session is not None:
                self._session._attach_gate(self)
        except Exception:
            self._session = None

    def close(self):
        self._closed = True
        if self._session is not None:
            try:
                self._session._detach_gate(self)
            except Exception:
                pass
        try:
            fcntl.flock(self._lockf.fileno(), fcntl.LOCK_UN)
        finally:
            self._lockf.close()

    # ---- body-facing (RobotAgent uses observe/execute like a body) ----
    def observe(self):
        return self.body.observe()

    def _refuse(self, why: str, **extra) -> Dict[str, Any]:
        return {"success": False, "failure_reason": why, "facts": [], "entities": [], "evidence": [], "not_executed": True, **extra}

    def blocking(self, step: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """An unresolved command that must be reconciled before this step may run (None if none)."""
        if step.get("action") in self.idempotent:          # repeating navigation/observation cannot duplicate a side effect
            return None
        for c in self.journal.unresolved():
            if c.get("action") in self.idempotent:
                continue                                    # e.g. a navigation cut off by a crash: nothing to reconcile
            return c
        return None

    def execute(self, step: Dict[str, Any], check: Optional[Callable[[], Optional[str]]] = None) -> Dict[str, Any]:
        """check: optional per-call pre-dispatch check (None = ok, else refusal reason) evaluated inside the command lock
        right before the body is commanded, together with dispatch_guard (closes the check-then-dispatch window)."""
        if not self._cmd_lock.acquire(blocking=False):
            return self._refuse(f"{self.robot}: another command is in flight on this robot")
        try:
            return self._execute(step, check)
        finally:
            self._cmd_lock.release()

    def _predispatch(self, step: Dict[str, Any], check) -> Optional[str]:
        for fn in (self.dispatch_guard, (lambda s: check()) if check is not None else None):
            if fn is None:
                continue
            try:
                why = fn(step)
            except Exception as e:                              # a crashing check never lets the command through
                why = f"pre-dispatch check raised {type(e).__name__}: {e}"
            if why:
                return str(why)
        return None

    def _execute(self, step: Dict[str, Any], check=None) -> Dict[str, Any]:
        blk = self.blocking(step)
        if blk is not None:
            v = self.reconcile(blk)
            if v not in ("done", "not_done"):
                return self._refuse(f"ambiguous earlier command {blk['action']}({blk.get('target')}) [{blk['cmd_id']}]: outcome {v}; "
                                    "not repeating a side-effecting action without proof (fresh observation required)", ambiguous=blk["cmd_id"])
            if v == "done" and blk.get("action") == step.get("action") and blk.get("target") == step.get("target") \
                    and step.get("action") not in self.idempotent:
                return {"success": True, "failure_reason": None, "facts": [], "entities": [], "evidence": [f"reconciled:{blk['cmd_id']}"],
                        "reconciled": blk["cmd_id"], "not_executed": True}
        fence = self.fence_provider() if self.fence_provider else None
        if fence is not None:
            if token_version(fence.token) < self.journal.max_token_version(fence.task_id):
                return self._refuse(f"stale command: token {fence.token} is older than one this robot already executed under", stale=True)
            why = fence.check()
            if why:
                return self._refuse(f"refused before actuation: {why}", stale=True)
        why = self._predispatch(step, check)
        if why:
            return self._refuse(f"refused before actuation: {why}", session_refused=True)
        cmd = {"cmd_id": f"{self.robot}-{uuid.uuid4().hex[:12]}", "robot": self.robot, "action": step.get("action"),
               "target": step.get("target"), "args": step.get("args") or {}, "task_id": fence.task_id if fence else None,
               "token": fence.token if fence else None}
        self.journal.append({**cmd, "phase": "intent"})            # durable BEFORE the body moves
        self.in_flight = cmd
        stop_evt, lost = threading.Event(), {}
        wd = None
        if fence is not None:
            def watch():
                while not stop_evt.wait(self.watchdog_s):
                    why = fence.check()
                    if why:
                        lost["why"] = why
                        lost["ack"] = self._stop(cmd, why)
                        return
            wd = threading.Thread(target=watch, daemon=True); wd.start()
        # the command's identity travels to the backend so an actuator-side bridge (e.g. ROS) can refuse a stale session
        # itself; a copy, the caller's step is not modified
        try:
            res = self.body.execute({**step, "_cmd": {"cmd_id": cmd["cmd_id"], "robot": self.robot, "task_id": cmd["task_id"],
                                                     "token": cmd["token"], "token_version": token_version(cmd["token"])}})
        finally:
            stop_evt.set()
            if wd is not None:
                wd.join(timeout=self.stop_ack_timeout_s + 1.0)
            self.in_flight = None
        if lost:
            # the command was cut off: what happened physically is unknown until reconciled (stop record already written)
            return self._refuse(f"lease lost during {cmd['action']}: {lost['why']}; stop {'acknowledged' if lost['ack'] else 'NOT acknowledged'}",
                                ambiguous=cmd["cmd_id"], stop_acked=bool(lost["ack"]), body_result=res)
        self.journal.append({"cmd_id": cmd["cmd_id"], "phase": "outcome", "success": bool(res.get("success")),
                             "failure_reason": res.get("failure_reason")})
        res = dict(res); res.setdefault("evidence", []); res["evidence"] = list(res["evidence"]) + [f"cmd:{cmd['cmd_id']}"]
        res["cmd_id"] = cmd["cmd_id"]
        return res

    def _stop(self, cmd: Dict[str, Any], why: str) -> bool:
        st = call_stop(self.body, self.stop_ack_timeout_s, self.quiescent_speed)
        ack = bool(st["acked"])
        self.last_stop = {"cmd_id": cmd["cmd_id"], "reason": why, "acked": ack, "quiescent": st["quiescent"], "detail": st["detail"],
                          "method": st.get("method"), "t": time.time()}
        self.journal.append({"cmd_id": cmd["cmd_id"], "phase": "stopped", "reason": why, "acked": ack, "quiescent": st["quiescent"],
                             "detail": st["detail"], "method": st.get("method")})
        return ack

    # ---- reconciliation ----
    def reconcile(self, cmd: Dict[str, Any]) -> str:
        """'done' | 'not_done' | 'unknown', recorded in the journal. Verifier must use a FRESH body observation and memory
        newer than cmd['intent_t']; without a verifier the outcome stays unknown."""
        verdict = "unknown"
        if self.verifier is not None:
            try:
                verdict = self.verifier(cmd)
            except Exception as e:
                verdict = f"unknown ({type(e).__name__}: {e})"
        if verdict not in ("done", "not_done"):
            verdict = "unknown" if not str(verdict).startswith("unknown") else verdict
        self.journal.append({"cmd_id": cmd["cmd_id"], "phase": "reconciled", "verdict": verdict if verdict in ("done", "not_done") else "unknown",
                             "detail": verdict})
        return verdict

    def mark_reconciled(self, cmd_id: str, verdict: str, detail: str) -> Dict[str, Any]:
        """Record a reconciliation the robot's runtime made at a higher level (for example a recipe step whose effects it
        verified from a fresh observation), instead of re-verifying this one command with the gate's verifier. Only
        'done' or 'not_done' with a non-empty detail (the evidence) are accepted; anything else leaves it ambiguous."""
        cmds = self.journal.state()
        if cmd_id not in cmds or "intent_t" not in cmds[cmd_id]:
            raise KeyError(f"{self.robot}: no journaled command {cmd_id}")
        if verdict not in ("done", "not_done") or not str(detail).strip():
            raise ValueError("mark_reconciled needs verdict 'done' or 'not_done' and the evidence in detail")
        self.journal.append({"cmd_id": cmd_id, "phase": "reconciled", "verdict": verdict, "detail": str(detail), "by": "runtime"})
        return self.journal.state()[cmd_id]

    def ready_to_release(self) -> bool:
        """The claim may be handed back only when nothing is moving and the last stop (if any) was acknowledged."""
        return self.in_flight is None and (self.last_stop is None or self.last_stop["acked"])


def safe_release(gate: ActuatorGate, log, task_id: str, agent: str, token: str, reason: str = "") -> Dict[str, Any]:
    """Release a claim only after the robot is stopped and acknowledged; otherwise keep it and say why."""
    if gate.in_flight is not None:
        ack = gate._stop(gate.in_flight, f"releasing {task_id}: {reason}")
        if not ack:
            return {"released": False, "reason": "stop not acknowledged; claim kept, outcome ambiguous; operator/inspection needed"}
    if not gate.ready_to_release():
        return {"released": False, "reason": "last stop was not acknowledged; claim kept"}
    log.release(task_id, agent, token, reason=reason)
    return {"released": True}


def prior_actuation(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Side-effecting commands a previous claimant announced (progress 'actuation:<cmd_id> <action> <target>') under a
    claim that then ended without complete/fail (lease_expired or release). These may have moved the world."""
    out, open_ = [], {}
    for e in history:
        k = e.get("kind")
        if k == "progress" and str(e.get("reason", "")).startswith(ACTUATION_NOTE):
            parts = e["reason"][len(ACTUATION_NOTE):].split()
            open_[e.get("token")] = {"cmd_id": parts[0] if parts else None, "action": parts[1] if len(parts) > 1 else None,
                                     "target": parts[2] if len(parts) > 2 else None, "by": e.get("producer"), "token": e.get("token"),
                                     "stamp": e.get("stamp")}
        elif k in ("complete", "fail"):
            open_.pop(e.get("token"), None)
        elif k in ("lease_expired", "release"):
            for tok in list(open_):
                out.append(open_.pop(tok))
    return out


def takeover_check(history: List[Dict[str, Any]], verifier: Callable[[Dict[str, Any]], str], idempotent: Iterable[str] = IDEMPOTENT) -> Dict[str, Any]:
    """For a robot that just claimed a task: may it act, or must it complete/abstain? Returns
    {'decision': 'proceed' | 'already_done' | 'blocked', 'details': [...]}."""
    idem, details, decision = set(idempotent), [], "proceed"
    for p in prior_actuation(history):
        if p.get("action") in idem:
            details.append({**p, "verdict": "idempotent"}); continue
        v = verifier(p)
        details.append({**p, "verdict": v})
        if v == "done":
            decision = "already_done" if decision == "proceed" else decision
        elif v != "not_done":
            decision = "blocked"
    return {"decision": decision, "details": details}


class EffectVerifier:
    """Default verifier: a command is 'done' when every effect it should have caused is present in a FRESH body
    observation (or in memory facts newer than the command's intent), 'not_done' when the fresh observation shows a
    contradicting value for an effect, else 'unknown'. effects(cmd) -> [(subject, predicate, object)]."""

    def __init__(self, effects: Callable[[Dict[str, Any]], List[tuple]], observe: Callable[[], Dict[str, Any]], memory=()):
        self.effects, self.observe, self.memory = effects, observe, list(memory)

    def __call__(self, cmd: Dict[str, Any]) -> str:
        exp = self.effects(cmd)
        if not exp:
            return "unknown (no checkable effects for this action)"
        obs = self.observe() or {}
        seen = {(f["subject"], f["predicate"]): f["obj"] for f in obs.get("facts", [])}
        t0 = float(cmd.get("intent_t") or cmd.get("stamp") or 0.0)
        mem = {}
        for g in self.memory:
            for f in list(g.facts.values()):
                if f.valid_to is None and f.valid_from >= t0:
                    mem[(f.subject, f.predicate)] = f.obj
        held, contra = 0, []
        for s, p, o in exp:
            v = seen.get((s, p), mem.get((s, p)))
            if v is not None and str(v) == str(o):
                held += 1
            elif (s, p) in seen:
                contra.append(f"{p}({s}) observed {seen[(s, p)]!r}, expected {o!r}")
        if held == len(exp):
            return "done"
        if contra:
            return "not_done"
        return "unknown (no fresh observation of " + ", ".join(f"{p}({s})" for s, p, _ in exp) + ")"


def catalog_effects(catalog, robot: str):
    """effects(cmd) from the skill catalog: binds the step like the world does (target -> first parameter)."""
    def effects(cmd):
        name = catalog.canonical(cmd.get("action"))
        if name is None:
            return []
        spec = catalog.skills[name]
        params = dict(cmd.get("args") or {})
        fp = spec.first_param()
        if fp and cmd.get("target") is not None and fp not in params:
            params[fp] = cmd["target"]
        out = []
        for c in spec.effects:
            if c.derived or c.negated:
                continue
            p, a, b = c.bind(params, robot)
            for v in (a if isinstance(a, list) else [a]):
                out.append((v, p, b if b is not None else "true"))
        return out
    return effects
