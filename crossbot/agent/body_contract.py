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

Session binding (crossbot.body_contract/v1.1, review r5 2026-11-12): a v1 report bound only to robot, backend kind and a
7-day age, so a report copied to another adapter instance, or replayed after a restart, still passed. v1.1 binds the report
to the live actuator session:
  * the adapter exposes contract_identity() -> {adapter_id, code_hash, instance_id, session_id, session_started_at}
    (ContractSession provides it plus a per-session HMAC key that never leaves the process);
  * run_contract(case, bind=live_adapter) records subject = robot + backend + that identity, the code hashes of the
    adapter copies the checks actually drove (they must equal the live code_hash), a fresh nonce, report_id = sha256 of the
    canonical report, and an HMAC of report_id under the live session's key (the session remembers nonce -> report_id);
  * report_problem(report, adapter, robot, backend_kind, now) is the ONE checker the runtime (readiness) and the fallback
    (execution_blocker) use. It refuses: v1 / unbound reports, failed capabilities, another robot, a backend-kind mismatch,
    symbolic outside a privileged_evaluation run, ANY real backend, a missing session id on either side, another
    instance/session/adapter, a code_hash mismatch, a report older than the session or too old / future-dated, a report
    whose content no longer matches its report_id (tampered), and a nonce this session never issued or bound to another
    report (replay / reuse). A restart builds a new ContractSession (new instance, session and key): run the contract again.

A passing, session-bound report proves PROTOCOL conformance of this adapter code in this session on a symbolic or physics
backend. Accepted on a physics backend it may let SIMULATION takeover/fallback/reconciliation run when the runtime flags
are set. It NEVER authorizes hardware motion: physical motion needs a separate per-run, bench-present user authorization
that no report can produce, and report_problem refuses backend 'real' unconditionally until that mechanism exists and is
reviewed. Threat model: copied, stale and replayed reports and code drift inside one robot's runtime; not a hostile process
that holds the live adapter object.
"""
from __future__ import annotations
import hashlib, hmac, inspect, json, math, os, secrets, subprocess, sys, tempfile, threading, time, uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterable, List, Optional

from .actuation import ActuatorBusy, ActuatorGate, EffectVerifier, Fence, safe_release

SCHEMA_V1 = "crossbot.body_contract/v1"            # readable (capabilities) but never accepted by report_problem: no session binding
SCHEMA = "crossbot.body_contract/v1.1"
SCHEMAS = (SCHEMA_V1, SCHEMA)
BACKEND_KINDS = ("symbolic", "physics", "real")
MAX_REPORT_AGE_S = 7 * 24 * 3600.0
FUTURE_TOLERANCE_S = 60.0
IDENTITY_FIELDS = ("adapter_id", "code_hash", "instance_id", "session_id", "session_started_at")
HARDWARE_NOTE = ("a body contract report never authorizes hardware motion; physical motion needs a separate per-run, "
                 "bench-present user authorization and backend 'real' is refused by report_problem")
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


# ----------------------------------------------------------------------------------------------- session identity (v1.1)
class NonceReused(RuntimeError):
    """A nonce this session already bound to another report was presented again."""


def code_hash_of(*objs) -> str:
    """sha256 over the source files of the given classes/modules/functions or file paths (sorted, deduplicated).
    An adapter passes its own class (and any bridge modules it ships) so a code change changes the hash."""
    files = set()
    for o in objs:
        if isinstance(o, (str, os.PathLike)) and os.path.isfile(o):
            files.add(os.path.abspath(o)); continue
        f = inspect.getsourcefile(o if inspect.ismodule(o) or inspect.isclass(o) or inspect.isfunction(o) else type(o))
        if not f:
            raise ValueError(f"no source file for {o!r}")
        files.add(os.path.abspath(f))
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(os.path.basename(f).encode() + b"\0")
        with open(f, "rb") as fh:
            h.update(fh.read())
        h.update(b"\0")
    return "sha256:" + h.hexdigest()


class ContractSession:
    """The live adapter's contract identity. Build ONE per adapter construction (= per actuator session the adapter
    holds): instance_id is random per construction; session_id names the live actuator session (bridge / ROS node GUID,
    Isaac stage instance, controller boot id) and must be given; session_started_at is when it started (wall clock).
    The HMAC key is random per instance and never serialized, so only this live object can attest or verify a report."""

    def __init__(self, adapter_id: str, code_hash: str, session_id: Optional[str], session_started_at: Optional[float] = None):
        self._identity = {"adapter_id": adapter_id, "code_hash": code_hash, "instance_id": uuid.uuid4().hex,
                          "session_id": session_id,
                          "session_started_at": time.time() if session_started_at is None else float(session_started_at)}
        self.__key = secrets.token_bytes(32)
        self._nonces: Dict[str, str] = {}                  # nonce -> report_id it was bound to
        self._lock = threading.Lock()

    def __repr__(self):
        return f"ContractSession({self._identity!r})"      # never the key

    def identity(self) -> Dict[str, Any]:
        return dict(self._identity)

    def _mac(self, report_id: str, nonce: str) -> str:
        return hmac.new(self.__key, f"{nonce}|{report_id}".encode(), hashlib.sha256).hexdigest()

    def attest(self, report_id: str, nonce: str) -> str:
        """Bind a fresh nonce to report_id and return the HMAC. A nonce is bound to exactly one report."""
        with self._lock:
            prev = self._nonces.get(nonce)
            if prev is not None and prev != report_id:
                raise NonceReused(f"nonce {nonce} already bound to report {prev}")
            self._nonces[nonce] = report_id
        return self._mac(report_id, nonce)

    def verify(self, report_id: str, nonce: Optional[str], mac: Optional[str]) -> Optional[str]:
        """None when this session issued nonce for exactly this report_id and mac is its HMAC."""
        if not nonce or not mac:
            return "report has no nonce/HMAC from the live session"
        with self._lock:
            bound = self._nonces.get(nonce)
        if bound is None:
            return "report nonce was not issued by this adapter session (replayed or foreign report)"
        if bound != report_id:
            return "report nonce is already bound to another report (nonce reuse)"
        if not hmac.compare_digest(self._mac(report_id, nonce), str(mac)):
            return "report HMAC does not verify under the live session key"
        return None


def contract_session_of(adapter) -> Optional[Any]:
    """The live contract session of an adapter (or of the adapter inside a runtime wrapper: GuardedBody.b,
    ActuatorGate.body). An object exposing contract_identity()/contract_attest()/contract_verify() also works."""
    seen = 0
    while adapter is not None and seen < 4:
        s = getattr(adapter, "contract_session", None)
        if isinstance(s, ContractSession):
            return s
        if all(callable(getattr(adapter, m, None)) for m in ("contract_identity", "contract_attest", "contract_verify")):
            return _DuckSession(adapter)
        nxt = getattr(adapter, "b", None)
        adapter = nxt if nxt is not None else getattr(adapter, "body", None)
        seen += 1
    return None


class _DuckSession:
    def __init__(self, a):
        self.a = a

    def identity(self):
        return dict(self.a.contract_identity())

    def attest(self, report_id, nonce):
        return self.a.contract_attest(report_id, nonce)

    def verify(self, report_id, nonce, mac):
        return self.a.contract_verify(report_id, nonce, mac)


def _identity_of(adapter) -> Optional[Dict[str, Any]]:
    s = contract_session_of(adapter)
    if s is not None:
        return s.identity()
    fn = getattr(adapter, "contract_identity", None)
    try:
        return dict(fn()) if callable(fn) else None
    except Exception:
        return None


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


def report_id_of(report: Mapping) -> str:
    """sha256 of the canonical report without its report_id and hmac fields."""
    body = {k: v for k, v in dict(report).items() if k not in ("report_id", "hmac")}
    return "sha256:" + hashlib.sha256(_canonical(body)).hexdigest()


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


def run_contract(case: ContractCase, allow_motion: bool = False, only=None, bind=None) -> Dict[str, Any]:
    """Run the checks. bind: the LIVE adapter (the instance the runtime will actually command) whose ContractSession the
    report is bound to; without it the report is unbound and report_problem refuses it. The checks drive fresh copies
    from case.setup() (they need restarts); their code_hash is recorded and must equal the live adapter's."""
    if case.backend == "real" and not allow_motion:
        raise MotionNotAuthorized(f"{case.robot}: contract checks command the body; a real robot needs explicit per-run authorization (allow_motion=True)")
    session = None
    if bind is not None:
        session = contract_session_of(bind)
        if session is None:
            raise ValueError("bind: adapter exposes no contract session (ContractSession / contract_identity)")
    tested: List[Optional[str]] = []

    def setup():
        make = case.setup()

        def make_recorded():
            b = make()
            ident = _identity_of(b)
            tested.append((ident or {}).get("code_hash"))
            return b
        return make_recorded
    run_case = replace(case, setup=setup)
    results = {}
    for name in (only or CAPABILITIES):
        with tempfile.TemporaryDirectory(prefix=f"contract_{name}_") as d:
            try:
                results[name] = CHECKS[name](run_case, d)
            except Exception as e:                             # a crashing adapter fails the property, it does not pass silently
                results[name] = _res(False, f"check raised {type(e).__name__}: {e}")
    caps = [k for k, v in results.items() if v["passed"]]
    rep = {"schema": SCHEMA, "robot": case.robot, "backend": case.backend, "at": time.time(), "results": results,
           "capabilities": caps, "takeover_ready": all(results.get(k, {}).get("passed") for k in CAPABILITIES),
           "tested_code_hashes": sorted({h for h in tested if h is not None}) + (["<adapter without identity>"] if None in tested else []),
           "subject": None, "nonce": None,
           "scope": "protocol conformance on the '%s' backend only; simulation use only, never hardware" % case.backend,
           "note": f"protocol conformance on the '{case.backend}' backend only; not physical stop or task success; " + HARDWARE_NOTE}
    if session is not None:
        ident = session.identity()
        rep["subject"] = {"robot": case.robot, "backend": case.backend, **{k: ident.get(k) for k in IDENTITY_FIELDS}}
        rep["nonce"] = secrets.token_hex(16)
    rep = json.loads(_canonical(rep))                          # the stored form IS the hashed form (pure JSON)
    rep["report_id"] = report_id_of(rep)
    if session is not None:
        rep["hmac"] = session.attest(rep["report_id"], rep["nonce"])
    return rep


def missing_capabilities(report: Optional[Dict[str, Any]], required=CAPABILITIES) -> List[str]:
    """For the runtime guard: capabilities still missing (all of them when there is no report). Reads v1 and v1.1;
    passing capabilities are NOT enough to act on: use report_problem(), which also checks the session binding."""
    if not report or report.get("schema") not in SCHEMAS:
        return list(required)
    return [k for k in required if not report.get("results", {}).get(k, {}).get("passed")]


def report_problem(report: Optional[Mapping], adapter, robot: Optional[str], backend_kind: Optional[str],
                   now: Optional[float] = None, *, execution_mode: str = "deployment", privileged: bool = False,
                   max_age_s: float = MAX_REPORT_AGE_S) -> Optional[str]:
    """THE shared check (runtime readiness and fallback execution): None when report is a passing v1.1 report bound to
    the live session of `adapter` (or the adapter inside a GuardedBody/ActuatorGate), for this robot and backend kind;
    otherwise the reason it is refused. backend_kind is the adapter's declared kind (symbolic | physics | real).
    Acceptance means simulation use only: backend 'real' is always refused; a report never authorizes hardware."""
    if not isinstance(report, Mapping):
        return "no crossbot.body_contract report (run_contract); declared capability names are not evidence"
    rep = dict(report)
    if rep.get("schema") == SCHEMA_V1:
        return f"{SCHEMA_V1} report carries no session binding; re-run run_contract(case, bind=<live adapter>) ({SCHEMA})"
    if rep.get("schema") != SCHEMA:
        return f"body contract schema {rep.get('schema')!r} is not {SCHEMA}"
    missing = missing_capabilities(rep)
    if missing:
        return "body contract report has not passed: " + ", ".join(missing)
    if not robot or rep.get("robot") != robot:
        return f"body contract report is for robot {rep.get('robot')!r}, not {robot!r}"
    if backend_kind not in BACKEND_KINDS:
        return f"adapter declares no backend kind ({' | '.join(BACKEND_KINDS)})"
    if rep.get("backend") != backend_kind:
        return f"body contract report backend {rep.get('backend')!r} does not match the adapter's backend kind {backend_kind!r}"
    if backend_kind == "real":
        return "real-backend execution is not authorized: " + HARDWARE_NOTE
    if backend_kind == "symbolic" and not (execution_mode == "privileged_evaluation" and privileged is True):
        return "a symbolic body contract report is accepted only for a privileged adapter in a privileged_evaluation runtime"
    subj = rep.get("subject")
    if not isinstance(subj, Mapping):
        return "body contract report is unbound (no subject); re-run run_contract(case, bind=<live adapter>)"
    session = contract_session_of(adapter)
    live = session.identity() if session is not None else None
    if not live or not live.get("session_id"):
        return "the live adapter has no contract session id; a report cannot be bound to it"
    if not subj.get("session_id"):
        return "body contract report has no session id"
    if subj.get("robot") != robot or subj.get("backend") != backend_kind:
        return "body contract report subject does not name this robot and backend"
    for k, what in (("adapter_id", "adapter"), ("instance_id", "adapter instance"), ("session_id", "actuator session")):
        if subj.get(k) != live.get(k):
            return f"body contract report is for another {what} ({subj.get(k)!r}, live {live.get(k)!r})"
    if subj.get("code_hash") != live.get("code_hash") or not live.get("code_hash"):
        return "body contract report code_hash does not match the live adapter code"
    if rep.get("tested_code_hashes") != [live.get("code_hash")]:
        return f"the contract checks drove other adapter code {rep.get('tested_code_hashes')!r}, not the live {live.get('code_hash')!r}"
    try:
        at, started = float(rep.get("at")), float(live.get("session_started_at"))
        subj_started = float(subj.get("session_started_at"))
    except (TypeError, ValueError):
        return "body contract report or session has no valid time"
    t = time.time() if now is None else float(now)
    if not (math.isfinite(at) and math.isfinite(started)) or subj_started != started:
        return "body contract report session start does not match the live session"
    if at < started:
        return "body contract report predates the live session (replayed after a restart)"
    if at > t + FUTURE_TOLERANCE_S:
        return "body contract report is dated in the future"
    if t - at > max_age_s:
        return f"body contract report is {(t - at) / 3600:.1f} h old (> {max_age_s / 3600:.0f} h)"
    try:
        rid = report_id_of(rep)
    except (TypeError, ValueError):
        return "body contract report is not canonical JSON"
    if rep.get("report_id") != rid:
        return "body contract report content does not match its report_id (tampered)"
    return session.verify(rid, rep.get("nonce"), rep.get("hmac"))
