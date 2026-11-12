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

Session binding (crossbot.body_contract/v1.1, review r5 + safety review of #62, 2026-11-12). A v1 report bound only to robot,
backend kind and a 7-day age, so a report copied to another adapter instance or replayed after a restart still passed.
v1.1 binds a report to the LIVE actuator session of the adapter that will actually be commanded:
  * the adapter builds ONE ContractSession(self, session_id, backend_kind) at construction. body_contract derives
    adapter_id (module.qualname) and code_hash (source of the adapter's class hierarchy + declared bridge modules)
    from the adapter itself, never from a caller string; backend_kind is fixed in the identity; the session holds a
    random HMAC key (never serialized, refused by pickle/copy) and the creating pid (a forked child must build its own);
  * run_contract(case, bind=live_adapter) runs the actuating checks on ISOLATED clones from case.setup() and records
    each clone's identity (adapter_id, recomputed code_hash, backend_kind, session/instance id; a bound run refuses,
    before any command, a clone without a session or declared kind); then a NON-MOVING live probe on the bound adapter
    itself (non-empty observations whose capture stamps advance and are fresh in the adapter's declared sensor clock,
    and an idle safe_stop() acknowledged and quiescent; execute() is never called on it). Starting a run revokes every earlier report of that session; the
    finished report (pass or fail) is attested with a single-use run token and becomes the session's only valid one;
  * report_problem(report, adapter, robot, backend_kind=None, now) is the ONE checker for runtime readiness and
    fallback execution. It accepts only a genuine ContractSession (no adapter-provided verify), reads the backend kind
    from the session (a caller argument may only restrict it), recomputes the code hash and checker hash, re-reads
    the live session id when the adapter provides one, requires every tested clone to be the live adapter's class,
    code and backend kind, requires the live probe, and accepts only the latest report of this session.
An ActuatorGate attaches itself to the session of the adapter it commands; run_contract(bind=live) then refuses at once
(LiveAdapterBusy, nothing revoked) while a gate command is in flight, and its live probe holds the gate's command lock
non-blocking, so it never stops or certifies an ongoing command. The gate also re-runs the pure session check INSIDE its
command lock immediately before each dispatch of a session-bound feature (dispatch_guard / execute(check=)).
feature_problem(report, gate, ...) is the gate for STARTING takeover/fallback/reconciliation: report_problem() plus a
fresh non-moving live probe through the robot's ActuatorGate (never while a command is in flight); a failed refresh
refuses and revokes the report. Physics sessions must supply a current_session_id tracker. method_hash_of() catches
in-memory replacement of adapter methods; helper modules the adapter calls must be listed in modules=.
Reports verify only inside the live process (in memory); a stored report is informational evidence and is useless
after any restart: the runtime must run the contract in-process at start. Unbound runs (no bind) are labelled
crossbot.body_contract/v1.1+unbound so no checker treats them as session evidence.

A passing, session-bound report proves PROTOCOL conformance of this adapter code (clone checks) plus a live idle probe
in this session on a symbolic or physics backend. Accepted on a physics backend it may let SIMULATION takeover/fallback/
reconciliation run when the runtime flags are set. It NEVER authorizes hardware motion: physical motion needs a separate
per-run, bench-present user authorization that no report can produce, and report_problem refuses backend 'real'
unconditionally until that mechanism exists and is reviewed. Threat model: copied, stale, replayed and superseded reports
and code drift inside one robot's runtime. Not a hostile in-process actor: code that holds the live session object can
still drive run_contract against a crafted case; the code-as-policy fallback sandbox cannot reach attributes.
"""
from __future__ import annotations
import collections, hashlib, hmac, inspect, json, math, os, secrets, subprocess, sys, tempfile, threading, time, uuid, weakref
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterable, List, Optional

from . import actuation as _actuation
from .actuation import ActuatorBusy, ActuatorGate, EffectVerifier, Fence, call_stop, safe_release

SCHEMA_V1 = "crossbot.body_contract/v1"            # readable (capabilities) but never accepted by report_problem: no session binding
SCHEMA = "crossbot.body_contract/v1.1"
SCHEMA_UNBOUND = "crossbot.body_contract/v1.1+unbound"  # run without bind: readable capabilities, never session evidence
SCHEMAS = (SCHEMA_V1, SCHEMA, SCHEMA_UNBOUND)
BACKEND_KINDS = ("symbolic", "physics", "real")
# In-process reports live at most as long as their session; the cap bounds drift a code hash cannot see (controller
# firmware, calibration, brakes, a long-lived sim stage) and matches one bench/sim working session. Re-run on start.
MAX_REPORT_AGE_S = 8 * 3600.0
FUTURE_TOLERANCE_S = 60.0
PROBE_MAX_OBS_AGE_S = 2.0      # live probe: capture stamp at most this old in the adapter's OWN sensor clock (never wall)
PROBE_TIMEOUT_S = 2.0          # live probe: bound for each observe/now/stop answer and for the stamp to advance
FEATURE_PROBE_MAX_AGE_S = 600.0  # per-command checks (fallback execution_blocker) need a passing feature-start probe this recent
IDENTITY_FIELDS = ("adapter_id", "code_hash", "backend_kind", "instance_id", "session_id", "session_started_at", "clock", "pid")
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
class LiveAdapterBusy(RuntimeError):
    """run_contract(bind=live) refused at once: the live adapter's ActuatorGate has a command in flight. The contract's
    live probe never stops (or certifies) an ongoing command; nothing was revoked. Retry when the gate is idle."""


class UndeclaredInstance(MotionNotAuthorized):
    """A bound contract run built an instance with no genuine ContractSession or no declared backend kind; it is
    refused before any check can command it."""


class NonceReused(RuntimeError):
    """A nonce this session already used was presented for another report."""


def _class_files(cls) -> List[str]:
    """Source files of every non-builtin class in the MRO. A class whose source cannot be located makes the adapter
    unhashable (ValueError): it is never silently skipped."""
    files = []
    for k in inspect.getmro(cls):
        if k is object or k.__module__ == "builtins":
            continue
        try:
            f = inspect.getsourcefile(k)
        except TypeError:
            f = None
        if not f or not os.path.isfile(f):
            raise ValueError(f"no source file for {k.__module__}.{k.__qualname__}; adapter code cannot be hashed")
        files.append(os.path.abspath(f))
    return files


def code_hash_of(*objs) -> str:
    """sha256 over source files: a class contributes every source file of its MRO and its qualified name; modules,
    functions and file paths contribute their file. Sorted and deduplicated, so the hash changes with the code."""
    files, names = set(), set()
    for o in objs:
        if isinstance(o, (str, os.PathLike)):
            if not os.path.isfile(o):
                raise ValueError(f"no such source file {o!r}")
            files.add(os.path.abspath(o)); continue
        if inspect.isclass(o):
            fs = _class_files(o)
            if not fs:
                raise ValueError(f"no source file for {o!r}")
            files.update(fs); names.add(f"{o.__module__}.{o.__qualname__}"); continue
        f = inspect.getsourcefile(o) if (inspect.ismodule(o) or inspect.isfunction(o)) else None
        if not f:
            raise ValueError(f"no source file for {o!r}")
        files.add(os.path.abspath(f))
    h = hashlib.sha256()
    for n in sorted(names):
        h.update(b"class:" + n.encode() + b"\0")
    for f in sorted(files):
        h.update(os.path.basename(f).encode() + b"\0")
        with open(f, "rb") as fh:
            h.update(fh.read())
        h.update(b"\0")
    return "sha256:" + h.hexdigest()


def _code_sig(f) -> bytes:
    c = getattr(f, "__code__", None)
    if c is None:
        return repr(type(f)).encode()
    return b"|".join([c.co_code, repr(c.co_consts).encode(), repr(c.co_names).encode(), repr(c.co_varnames).encode()])


def method_hash_of(obj) -> str:
    """In-memory code of a live adapter: the bytecode of every function defined on its class hierarchy (sorted by
    class and name) plus the names of instance attributes that shadow class methods. A runtime monkeypatch of a class
    method, or an instance-level override, changes it; the on-disk code_hash would not."""
    h = hashlib.sha256()
    cls = type(obj)
    for k in inspect.getmro(cls):
        if k is object or k.__module__ == "builtins":
            continue
        for name in sorted(vars(k)):
            v = inspect.getattr_static(k, name)
            f = getattr(v, "__func__", v)
            if inspect.isfunction(f):
                h.update(f"{k.__qualname__}.{name}".encode() + b"\0" + _code_sig(f) + b"\0")
    shadow = sorted(n for n, v in getattr(obj, "__dict__", {}).items() if callable(v) and hasattr(cls, n))
    h.update(("shadow:" + ",".join(shadow)).encode())
    return "sha256:" + h.hexdigest()


def checker_hash() -> str:
    """Hash of the checking code itself (this module and actuation): a report from another checker version refuses."""
    return code_hash_of(sys.modules[__name__], _actuation)


def _adapter_id(cls) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _wall_plausible(t: float) -> bool:
    now = time.time()
    return math.isfinite(t) and now - 400 * 24 * 3600 <= t <= now + FUTURE_TOLERANCE_S


class ContractSession:
    """The live adapter's contract identity. Build exactly ONE per adapter construction, inside the adapter:
        self.contract_session = ContractSession(self, session_id=<live actuator session>, backend_kind="physics")
    session_id names the live actuator session (bridge / ROS node GUID, Isaac stage instance, controller boot id) and
    is required. current_session_id: optional callable re-read at every check (a reconnect under the same adapter object
    must change it). modules: bridge modules whose source belongs in the code hash. adapter_id and code_hash are derived
    from the adapter's class here and recomputed by report_problem; backend_kind is fixed for the session's life.
    session_started_at must be wall-clock seconds (time.time()); report ages use this process's monotonic clock.
    Not copyable, picklable or usable from a forked child: a worker builds its own session."""

    def __init__(self, owner, session_id: Optional[str], backend_kind: str, *, modules: Iterable[Any] = (),
                 current_session_id: Optional[Callable[[], Any]] = None, session_started_at: Optional[float] = None):
        if owner is None or isinstance(owner, ContractSession):
            raise ValueError("ContractSession(owner, ...): owner is the adapter object itself")
        if backend_kind not in BACKEND_KINDS:
            raise ValueError(f"backend_kind must be one of {BACKEND_KINDS}, not {backend_kind!r}")
        if backend_kind in ("physics", "real") and not callable(current_session_id):
            raise ValueError("a physics/real contract session needs current_session_id (re-read live session tracker)")
        started = time.time() if session_started_at is None else float(session_started_at)
        if not _wall_plausible(started):
            raise ValueError("session_started_at must be wall-clock seconds (time.time()), not monotonic or sim time")
        self._modules = tuple(modules)
        try:
            self._owner = weakref.ref(owner)
        except TypeError:
            self._owner = (lambda o: (lambda: o))(owner)
        self._current = current_session_id
        self._identity = {"adapter_id": _adapter_id(type(owner)), "code_hash": code_hash_of(type(owner), *self._modules),
                          "backend_kind": backend_kind, "instance_id": uuid.uuid4().hex, "session_id": session_id,
                          "session_started_at": started, "clock": "wall", "pid": os.getpid()}
        self.__key = secrets.token_bytes(32)
        self.__lock = threading.Lock()
        self.__run_token: Optional[str] = None
        self.__latest: Optional[tuple] = None              # (report_id, nonce, monotonic attest time) - the ONLY valid report
        self.__used_nonces = collections.deque(maxlen=256)  # bounded; reuse of a recent nonce refuses
        self.__revoked = 0
        self.__method_hash = method_hash_of(owner)
        self.__last_probe: Optional[Dict[str, Any]] = None
        self.__gate = None                                  # weakref to the ActuatorGate that commands the owner, if any

    def __repr__(self):
        return f"ContractSession({self._identity!r})"      # never the key

    def __getstate__(self):
        raise TypeError("ContractSession is process-local and cannot be pickled")

    def __reduce__(self):
        raise TypeError("ContractSession is process-local and cannot be pickled")

    def __copy__(self):
        raise TypeError("ContractSession cannot be copied; build one per adapter")

    def __deepcopy__(self, memo):
        raise TypeError("ContractSession cannot be copied; build one per adapter")

    def identity(self) -> Dict[str, Any]:
        return dict(self._identity)

    def _attach_gate(self, gate):
        """Called by ActuatorGate when it takes ownership of this session's adapter. The contract's live probe then
        coordinates with that gate's command lock (immediate refusal, never a wait)."""
        with self.__lock:
            self.__gate = weakref.ref(gate)

    def _detach_gate(self, gate):
        with self.__lock:
            if self.__gate is not None and self.__gate() is gate:
                self.__gate = None

    def gate(self):
        """The live ActuatorGate commanding the owner (None when none is attached or it was closed)."""
        with self.__lock:
            g = self.__gate() if self.__gate is not None else None
        return None if g is None or getattr(g, "_closed", False) else g

    def has_tracker(self) -> bool:
        return callable(self._current)

    def built_method_hash(self) -> str:
        return self.__method_hash

    def last_probe(self) -> Optional[Dict[str, Any]]:
        with self.__lock:
            return dict(self.__last_probe) if self.__last_probe else None

    def _probe_problem(self, max_age_s: float) -> Optional[str]:
        with self.__lock:
            lp, latest = self.__last_probe, self.__latest
        if latest is None:
            return "no current contract report in this session"
        if lp is None or lp["mono"] < latest[2]:
            return "no feature-start live probe since the current contract report (call feature_problem at feature start)"
        if not lp.get("passed"):
            return "the last feature-start live probe failed: " + str(lp.get("detail"))
        age = time.monotonic() - lp["mono"]
        if age > max_age_s:
            return f"the feature-start live probe is {age:.0f} s old (> {max_age_s:.0f} s); start the feature again"
        return None

    def _record_probe(self, result: Dict[str, Any]):
        """Feature-start probe outcome. A failed probe revokes the current report: the contract must run again."""
        with self.__lock:
            self.__last_probe = {**result, "mono": time.monotonic()}
            if not result.get("passed"):
                self.__latest = None

    def owner(self):
        return self._owner()

    def modules(self) -> tuple:
        return self._modules

    def live_session_id(self):
        """The session id now: the current_session_id callable when given (re-read), else the constructed one."""
        if self._current is None:
            return self._identity["session_id"]
        try:
            return self._current()
        except Exception:
            return None

    def _mac(self, report_id: str, nonce: str) -> str:
        return hmac.new(self.__key, f"{nonce}|{report_id}".encode(), hashlib.sha256).hexdigest()

    def _begin_run(self) -> str:
        """Start a contract run: revokes every earlier report of this session immediately (even if this run crashes)
        and returns the single-use token the run's report is attested with."""
        with self.__lock:
            self.__latest = None
            self.__revoked += 1
            self.__run_token = secrets.token_hex(16)
            return self.__run_token

    def _abort_run(self, run_token: Optional[str]):
        """A bound run that raised: drop its token. Earlier reports stay revoked (fail closed)."""
        with self.__lock:
            if run_token and self.__run_token is not None and hmac.compare_digest(run_token, self.__run_token):
                self.__run_token = None

    def _attest(self, run_token: str, report_id: str, nonce: str) -> str:
        with self.__lock:
            if not run_token or self.__run_token is None or not hmac.compare_digest(run_token, self.__run_token):
                raise PermissionError("no contract run in progress for this token; reports are attested only by run_contract")
            self.__run_token = None
            if nonce in self.__used_nonces:
                raise NonceReused(f"nonce {nonce} already used in this session")
            self.__used_nonces.append(nonce)
            self.__latest = (report_id, nonce, time.monotonic())
        return self._mac(report_id, nonce)

    def _verify(self, report_id: str, nonce: Optional[str], mac: Optional[str], max_age_s: float) -> Optional[str]:
        if os.getpid() != self._identity["pid"]:
            return "contract session belongs to another process (fork); a worker must build its own session and run the contract"
        if not nonce or not mac:
            return "report has no nonce/HMAC from the live session"
        with self.__lock:
            latest = self.__latest
            pending = self.__run_token is not None
        if not hmac.compare_digest(self._mac(report_id, nonce), str(mac)):
            return "report HMAC does not verify under the live session key"
        if latest is None:
            return ("a newer contract run of this session is in progress; earlier reports are revoked" if pending
                    else "report is not the current report of this adapter session (revoked, replayed or foreign)")
        if latest[0] != report_id or latest[1] != nonce:
            return "report was superseded by a newer contract run of this session"
        age = time.monotonic() - latest[2]
        if age > max_age_s:
            return f"report is {age / 3600:.1f} h old in this session (> {max_age_s / 3600:.1f} h); run the contract again"
        return None


def _wraps(obj) -> bool:
    return getattr(obj, "b", None) is not None or getattr(obj, "body", None) is not None


def contract_session_of(adapter) -> Optional[ContractSession]:
    """The live ContractSession of the CONCRETE adapter, found directly or through runtime wrappers (ActuatorGate.body,
    GuardedBody.b, _Counted.body). Only a genuine ContractSession (exact type, owned by the object that holds it) on an
    object that wraps nothing counts: a session held by a wrapper (an object with a .b/.body) is refused, so a report
    is always bound to the unwrapped adapter that actually drives the actuators. Adapters cannot supply their own
    identity or verification."""
    seen = 0
    while adapter is not None and seen < 4:
        s = getattr(adapter, "contract_session", None)
        if type(s) is ContractSession:
            return s if (s.owner() is adapter and not _wraps(adapter)) else None
        if s is not None:
            return None                                    # a non-genuine session object anywhere in the chain refuses
        nxt = getattr(adapter, "b", None)
        adapter = nxt if nxt is not None else getattr(adapter, "body", None)
        seen += 1
    return None


def probe_problem(adapter, max_age_s: float = FEATURE_PROBE_MAX_AGE_S) -> Optional[str]:
    """Pure per-command check (no actuator call): None when the adapter's session holds a PASSING feature-start live
    probe taken after its current report and at most max_age_s ago (monotonic). Use with report_problem() before each
    dispatch of a feature that feature_problem() started."""
    s = contract_session_of(adapter)
    if s is None:
        return "no genuine ContractSession on the unwrapped adapter"
    return s._probe_problem(max_age_s)


def _declared_kind(obj) -> Optional[str]:
    """What an instance says it drives: its session's backend_kind and/or contract['backend_kind']. Both must agree;
    disagreement returns the conflicting pair (never a usable kind); nothing declared returns None."""
    kinds = []
    s = getattr(obj, "contract_session", None)
    if type(s) is ContractSession:
        kinds.append(s.identity()["backend_kind"])
    c = getattr(obj, "contract", None)
    if isinstance(c, Mapping) and c.get("backend_kind") is not None:
        kinds.append(c.get("backend_kind"))
    if not kinds:
        return None
    return kinds[0] if len(set(map(str, kinds))) == 1 else "conflict:" + "/".join(map(str, kinds))


def _refused_kind(kind) -> bool:
    """A declared kind that may not be commanded without per-run authorization: real, unknown or conflicting."""
    return kind is not None and (kind == "real" or kind not in BACKEND_KINDS or
                                 (isinstance(kind, str) and "real" in kind.lower()))


def _clone_identity(obj) -> Dict[str, Any]:
    s = getattr(obj, "contract_session", None)
    ident = s.identity() if type(s) is ContractSession and s.owner() is obj else {}
    try:
        h = code_hash_of(type(obj), *(s.modules() if ident else ()))
    except (ValueError, TypeError, OSError):
        h = None
    return {"adapter_id": _adapter_id(type(obj)), "code_hash": h, "backend_kind": _declared_kind(obj),
            "session_id": ident.get("session_id"), "instance_id": ident.get("instance_id"), "has_session": bool(ident)}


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


def _bounded(fn, timeout_s: float):
    """Call fn() in a daemon thread; (ok, value_or_error)."""
    done, box = threading.Event(), {}

    def call():
        try:
            box["r"] = fn()
        except Exception as e:
            box["e"] = f"{type(e).__name__}: {e}"
        finally:
            done.set()
    threading.Thread(target=call, daemon=True).start()
    if not done.wait(timeout_s):
        return False, f"did not answer within {timeout_s:.2f} s"
    return ("e" not in box), box.get("r", box.get("e"))


def _finite(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _live_probe(adapter, session: ContractSession, timeout_s: float = PROBE_TIMEOUT_S,
                max_obs_age_s: float = PROBE_MAX_OBS_AGE_S) -> Dict[str, Any]:
    """NON-MOVING probe of the bound adapter in its live session. Requires:
      * the live session id is still current (tracker re-read);
      * a declared sensor clock (adapter.sensor_clock, non-empty) and adapter.now() in that clock;
      * full observations (observe_full() preferred) with NON-EMPTY facts and a finite capture stamp obs['stamp'] in
        that clock (obs['clock'], when given, must name it); each stamp at most max_obs_age_s behind now() and not ahead
        of it, compared ONLY within the sensor clock (never against wall time);
      * the capture stamp ADVANCES between two reads within timeout_s (a frozen feed fails);
      * an idle safe_stop()/stop() acknowledged AND quiescent within timeout_s.
    execute() is never called on the live adapter."""
    ident = session.identity()
    out = {"instance_id": ident["instance_id"], "session_id": ident["session_id"], "execute_called": False, "at": time.time()}

    def fail(why, **extra):
        return {**out, **extra, "passed": False, "detail": why}
    cur = session.live_session_id()
    if cur != ident["session_id"]:
        return fail(f"live session id is now {cur!r}, not {ident['session_id']!r}")
    clock = getattr(adapter, "sensor_clock", None)
    if not isinstance(clock, str) or not clock.strip():
        return fail("live adapter declares no sensor clock (sensor_clock); observation freshness cannot be checked")
    now_fn = getattr(adapter, "now", None)
    if not callable(now_fn):
        return fail("live adapter has no now() in its sensor clock")
    obs_fn, name = getattr(adapter, "observe_full", None), "observe_full"
    if not callable(obs_fn):
        obs_fn, name = getattr(adapter, "observe", None), "observe"
    if not callable(obs_fn):
        return fail("live adapter has no observe_full()/observe()")
    out.update(observe=name, sensor_clock=clock)

    def read():
        ok, obs = _bounded(obs_fn, timeout_s)
        if not ok or not isinstance(obs, Mapping):
            return None, f"live {name}() gave no observation: {str(obs)[:160]}"
        facts = obs.get("facts")
        if not isinstance(facts, list) or not facts:
            return None, f"live {name}() returned no facts (empty or missing observation)"
        oc = obs.get("clock", obs.get("sensor_clock"))
        if oc is not None and oc != clock:
            return None, f"observation clock {oc!r} is not the adapter's sensor clock {clock!r}"
        stamp = _finite(obs.get("stamp"))
        if stamp is None:
            return None, "observation has no finite capture stamp (obs['stamp'])"
        ok, t = _bounded(now_fn, timeout_s)
        t = _finite(t) if ok else None
        if t is None:
            return None, "adapter now() gave no finite sensor-clock time"
        age = t - stamp
        if age < -1e-6:
            return None, f"capture stamp is {-age:.3f} s ahead of the sensor clock"
        if age > max_obs_age_s:
            return None, f"observation is {age:.3f} s old in the sensor clock (> {max_obs_age_s} s): stale feed"
        return {"stamp": stamp, "age": age, "facts": len(facts)}, None
    first, why = read()
    if first is None:
        return fail(why)
    deadline = time.monotonic() + timeout_s
    while True:
        second, why = read()
        if second is None:
            return fail(why)
        if second["stamp"] > first["stamp"]:
            break
        if time.monotonic() > deadline:
            return fail(f"capture stamp did not advance within {timeout_s:.2f} s (frozen feed at {first['stamp']})")
        time.sleep(0.02)
    out["observations"] = [first, second]
    st = call_stop(adapter, timeout_s)
    out["idle_stop"] = {k: st.get(k) for k in ("acked", "quiescent", "detail", "method")}
    if not st.get("acked") or st.get("quiescent") is not True:
        return fail(f"idle stop on the live adapter not acknowledged as quiescent: {st.get('detail')}")
    if session.live_session_id() != ident["session_id"]:
        return fail("live session id changed during the probe")
    return {**out, "passed": True, "detail": f"live {name}() fresh and advancing in {clock}; idle {st.get('method')}() acknowledged and quiescent"}


def run_contract(case: ContractCase, allow_motion: bool = False, only=None, bind=None) -> Dict[str, Any]:
    """Run the checks. Actuating checks drive ISOLATED clones from case.setup() (they need restarts and a long
    command); case.setup() must never return the live adapter or anything attached to its actuator session.
    bind: the LIVE adapter the runtime will command (it must own a genuine ContractSession whose backend_kind equals
    case.backend). Binding revokes the session's earlier reports at the start, records every clone's identity, runs a
    non-moving live probe on the bound adapter, and attests the report (pass or fail) as the session's only valid one.
    Without bind the report is crossbot.body_contract/v1.1+unbound and report_problem refuses it.
    Any instance (bound or clone) declaring backend 'real' or an unknown kind raises MotionNotAuthorized before it is
    commanded, unless allow_motion (per-run user authorization)."""
    if case.backend == "real" and not allow_motion:
        raise MotionNotAuthorized(f"{case.robot}: contract checks command the body; a real robot needs explicit per-run authorization (allow_motion=True)")
    session, live_adapter, token = None, None, None
    if bind is not None:
        session = contract_session_of(bind)
        if session is None:
            raise ValueError("bind: adapter owns no genuine ContractSession")
        live_adapter, kind = session.owner(), session.identity()["backend_kind"]
        if _refused_kind(_declared_kind(live_adapter)) and not allow_motion:
            raise MotionNotAuthorized(f"{case.robot}: the bound adapter declares backend {_declared_kind(live_adapter)!r}")
        if kind == "real" and not allow_motion:
            raise MotionNotAuthorized(f"{case.robot}: the bound adapter's session drives a real backend")
        if kind != case.backend:
            raise ValueError(f"bound session backend_kind {kind!r} does not match case.backend {case.backend!r}")
        gate = session.gate()
        if gate is not None:                                   # G1: never stop or certify an ongoing gate command
            lock = getattr(gate, "_cmd_lock", None)
            if lock is None or not lock.acquire(blocking=False):
                raise LiveAdapterBusy(f"{case.robot}: {_IN_FLIGHT}; contract not run, nothing revoked")
            try:
                if getattr(gate, "in_flight", None) is not None:
                    raise LiveAdapterBusy(f"{case.robot}: {_IN_FLIGHT}; contract not run, nothing revoked")
            finally:
                lock.release()
        token = session._begin_run()                           # earlier reports of this session are revoked from here
    try:
        return _run_bound(case, allow_motion, only, session, live_adapter, token)
    except BaseException:
        if session is not None:
            session._abort_run(token)
        raise


def _run_bound(case, allow_motion, only, session, live_adapter, token) -> Dict[str, Any]:
    tested: List[Dict[str, Any]] = []

    def setup():
        make = case.setup()

        def make_recorded():
            b = make()
            if live_adapter is not None and (b is live_adapter or getattr(b, "contract_session", None) is session):
                raise ValueError("case.setup() returned the live adapter: contract checks must run on isolated instances")
            ident = _clone_identity(b)
            k = ident["backend_kind"]
            if session is not None and (not ident["has_session"] or k is None):
                raise UndeclaredInstance(f"{case.robot}: a bound contract run built an instance without a declared backend kind "
                                         "and contract session; refusing to command it")
            if _refused_kind(k) and not allow_motion:
                raise MotionNotAuthorized(f"{case.robot}: a contract instance declares backend {k!r}; refusing to command it")
            tested.append(ident)
            return b
        return make_recorded
    run_case = replace(case, setup=setup)
    results = {}
    for name in (only or CAPABILITIES):
        with tempfile.TemporaryDirectory(prefix=f"contract_{name}_") as d:
            try:
                results[name] = CHECKS[name](run_case, d)
            except MotionNotAuthorized:
                raise
            except Exception as e:                             # a crashing adapter fails the property, it does not pass silently
                results[name] = _res(False, f"check raised {type(e).__name__}: {e}")
    caps = [k for k, v in results.items() if v["passed"]]
    seen, clones = set(), []
    for t in tested:
        key = t.get("instance_id") or id(t)
        if key not in seen:
            seen.add(key); clones.append(t)
    # the live probe takes the attached gate's command lock non-blocking: a command that started during the clone
    # checks makes the probe fail (and the report not pass) without any stop being issued
    probe = (_probe_with_gate(session, session.gate(), max(PROBE_TIMEOUT_S, case.stop_ack_timeout_s))
             if session is not None else None)
    ready = all(results.get(k, {}).get("passed") for k in CAPABILITIES) and (probe is None or probe["passed"])
    rep = {"schema": SCHEMA if session is not None else SCHEMA_UNBOUND, "robot": case.robot, "backend": case.backend,
           "at": time.time(), "results": results, "capabilities": caps, "takeover_ready": ready,
           "tested": clones, "checker_hash": checker_hash(), "live_probe": probe, "subject": None, "nonce": None,
           "scope": ("clone protocol checks on isolated '%s' instances + non-moving live probe on the bound session; "
                     "simulation use only, never hardware" % case.backend) if session is not None else
                    "clone protocol checks only (unbound: not evidence for any live session); never hardware",
           "note": f"protocol conformance on the '{case.backend}' backend only; not physical stop or task success; " + HARDWARE_NOTE}
    if session is not None:
        ident = session.identity()
        rep["subject"] = {"robot": case.robot, "backend": case.backend, **{k: ident.get(k) for k in IDENTITY_FIELDS}}
        rep["nonce"] = secrets.token_hex(16)
    rep = json.loads(_canonical(rep))                          # the stored form IS the hashed form (pure JSON)
    rep["report_id"] = report_id_of(rep)
    if session is not None:
        rep["hmac"] = session._attest(token, rep["report_id"], rep["nonce"])
    return rep


def missing_capabilities(report: Optional[Dict[str, Any]], required=CAPABILITIES) -> List[str]:
    """For the runtime guard: capabilities still missing (all of them when there is no report). Reads v1, v1.1 and
    v1.1+unbound; passing capabilities are NOT enough to act on: use report_problem(), which checks the session binding."""
    if not report or report.get("schema") not in SCHEMAS:
        return list(required)
    return [k for k in required if not report.get("results", {}).get(k, {}).get("passed")]


def report_problem(report: Optional[Mapping], adapter, robot: Optional[str], backend_kind: Optional[str] = None,
                   now: Optional[float] = None, *, execution_mode: str = "deployment", privileged: bool = False,
                   max_age_s: float = MAX_REPORT_AGE_S) -> Optional[str]:
    """THE shared check (runtime readiness and fallback execution). None when `report` is the CURRENT passing v1.1
    report of the live ContractSession owned by `adapter` (or by the adapter inside a GuardedBody/ActuatorGate) for
    this robot; otherwise the reason it is refused. The backend kind is read from the session; backend_kind, when
    given, may only restrict it. Acceptance means simulation use only: backend 'real' is always refused and a report
    never authorizes hardware motion. Never calls adapter-provided verification."""
    if not isinstance(report, Mapping):
        return "no crossbot.body_contract report (run_contract); declared capability names are not evidence"
    rep = dict(report)
    if rep.get("schema") == SCHEMA_V1:
        return f"{SCHEMA_V1} report carries no session binding; re-run run_contract(case, bind=<live adapter>) ({SCHEMA})"
    if rep.get("schema") == SCHEMA_UNBOUND:
        return "body contract report is unbound (run without bind); re-run run_contract(case, bind=<live adapter>)"
    if rep.get("schema") != SCHEMA:
        return f"body contract schema {rep.get('schema')!r} is not {SCHEMA}"
    missing = missing_capabilities(rep)
    if missing:
        return "body contract report has not passed: " + ", ".join(missing)
    if not robot or rep.get("robot") != robot:
        return f"body contract report is for robot {rep.get('robot')!r}, not {robot!r}"
    session = contract_session_of(adapter)
    if session is None:
        return ("the live adapter owns no genuine ContractSession (adapter-provided identity or verification is not "
                "accepted); a report cannot be bound to it")
    live, owner = session.identity(), session.owner()
    kind = live["backend_kind"]
    decl = getattr(owner, "contract", None)
    if isinstance(decl, Mapping) and decl.get("backend_kind") is not None and decl.get("backend_kind") != kind:
        return f"adapter declares backend {decl.get('backend_kind')!r} but its contract session is {kind!r}"
    if backend_kind is not None and backend_kind != kind:
        return f"caller requires backend {backend_kind!r} but the live contract session is {kind!r}"
    if kind == "real":
        return "real-backend execution is not authorized: " + HARDWARE_NOTE
    if kind not in BACKEND_KINDS:
        return f"contract session backend {kind!r} is not one of {BACKEND_KINDS}"
    if kind == "symbolic" and not (execution_mode == "privileged_evaluation" and privileged is True):
        return "a symbolic body contract report is accepted only for a privileged adapter in a privileged_evaluation runtime"
    if rep.get("backend") != kind:
        return f"body contract report backend {rep.get('backend')!r} does not match the live session backend {kind!r}"
    subj = rep.get("subject")
    if not isinstance(subj, Mapping):
        return "body contract report is unbound (no subject); re-run run_contract(case, bind=<live adapter>)"
    if not live.get("session_id"):
        return "the live adapter has no contract session id; a report cannot be bound to it"
    if not subj.get("session_id"):
        return "body contract report has no session id"
    if kind in ("physics", "real") and not session.has_tracker():
        return "the live contract session has no current_session_id tracker; a physics session must re-read its live session"
    if session.live_session_id() != live["session_id"]:
        return "the live actuator session changed since the contract session was built (reconnect): rebuild and re-run"
    if os.getpid() != live.get("pid"):
        return "contract session belongs to another process (fork); a worker must build its own session and run the contract"
    if subj.get("robot") != robot or subj.get("backend") != kind:
        return "body contract report subject does not name this robot and backend"
    for k, what in (("adapter_id", "adapter"), ("instance_id", "adapter instance"), ("session_id", "actuator session"),
                    ("pid", "process")):
        if subj.get(k) != live.get(k):
            return f"body contract report is for another {what} ({subj.get(k)!r}, live {live.get(k)!r})"
    try:
        code_now = code_hash_of(type(owner), *session.modules())
    except (ValueError, TypeError, OSError) as e:
        return f"cannot recompute the live adapter's code hash: {e}"
    if _adapter_id(type(owner)) != live["adapter_id"] or code_now != live["code_hash"]:
        return "the live adapter's code changed since its contract session was built"
    if method_hash_of(owner) != session.built_method_hash():
        return "the live adapter's methods were replaced in memory since its contract session was built"
    if subj.get("code_hash") != code_now:
        return "body contract report code_hash does not match the live adapter code"
    if rep.get("checker_hash") != checker_hash():
        return "body contract report was produced by another version of the contract checker"
    clones = rep.get("tested")
    if not isinstance(clones, list) or not clones:
        return "body contract report records no tested instances"
    for c in clones:
        if not isinstance(c, Mapping) or not c.get("has_session"):
            return "a tested instance had no contract session identity"
        if c.get("adapter_id") != live["adapter_id"] or c.get("code_hash") != code_now:
            return f"the contract checks drove other adapter code ({c.get('adapter_id')!r}), not the live adapter"
        if c.get("backend_kind") != kind:
            return f"a tested instance declared backend {c.get('backend_kind')!r}, not the live {kind!r}"
        if c.get("instance_id") == live["instance_id"] or c.get("session_id") == live["session_id"]:
            return "a tested instance shares the live adapter's instance or actuator session (checks must run isolated)"
    probe = rep.get("live_probe")
    if not isinstance(probe, Mapping) or probe.get("passed") is not True:
        return "body contract report has no passing live probe on the bound adapter: " + str((probe or {}).get("detail", "missing"))
    if probe.get("instance_id") != live["instance_id"] or probe.get("execute_called") is not False:
        return "the live probe was not run on this adapter instance"
    try:
        at, started, subj_started = float(rep.get("at")), float(live.get("session_started_at")), float(subj.get("session_started_at"))
    except (TypeError, ValueError):
        return "body contract report or session has no valid time"
    t = time.time() if now is None else float(now)
    if not (math.isfinite(at) and math.isfinite(started)) or subj_started != started:
        return "body contract report session start does not match the live session"
    if at < started - FUTURE_TOLERANCE_S:
        return "body contract report predates the live session (replayed after a restart)"
    if at > t + FUTURE_TOLERANCE_S:
        return "body contract report is dated in the future"
    if t - at > max_age_s:
        return f"body contract report is {(t - at) / 3600:.1f} h old (> {max_age_s / 3600:.1f} h)"
    try:
        rid = report_id_of(rep)
    except (TypeError, ValueError):
        return "body contract report is not canonical JSON"
    if rep.get("report_id") != rid:
        return "body contract report content does not match its report_id (tampered)"
    return session._verify(rid, rep.get("nonce"), rep.get("hmac"), max_age_s)


_IN_FLIGHT = "a command is in flight on the gate; the live probe never runs during actuation"


def _probe_with_gate(session: ContractSession, gate, timeout_s: float) -> Dict[str, Any]:
    """Run the non-moving live probe while holding `gate`'s command lock (taken NON-blocking). A busy lock or an
    in-flight command refuses at once and issues no stop. With gate None (no ActuatorGate owns the adapter yet) the
    probe runs uncoordinated; that is recorded in the result."""
    if gate is None:
        return {**_live_probe(session.owner(), session, timeout_s), "gate": "none attached"}
    lock = getattr(gate, "_cmd_lock", None)
    if lock is None or not lock.acquire(blocking=False):
        return {"passed": False, "detail": _IN_FLIGHT, "gate": "busy", "execute_called": False,
                "instance_id": session.identity()["instance_id"]}
    try:
        if getattr(gate, "in_flight", None) is not None:
            return {"passed": False, "detail": _IN_FLIGHT, "gate": "busy", "execute_called": False,
                    "instance_id": session.identity()["instance_id"]}
        return {**_live_probe(session.owner(), session, timeout_s), "gate": "locked"}
    finally:
        lock.release()


def refresh_live_probe(gate, *, timeout_s: float = PROBE_TIMEOUT_S) -> Dict[str, Any]:
    """Feature-start refresh (takeover / fallback / restart reconciliation): re-run the NON-MOVING live probe on the
    adapter under the robot's single ActuatorGate, holding the gate's command lock so it can never overlap a command.
    Refused (not run) when called with anything but an ActuatorGate or while a command is in flight. The outcome is
    recorded in the session; a failed probe revokes the current report (the contract must run again)."""
    from .actuation import ActuatorGate
    if not isinstance(gate, ActuatorGate):
        return {"passed": False, "detail": "feature-start probe must go through the robot's ActuatorGate (single actuator owner)"}
    session = contract_session_of(gate)
    if session is None:
        return {"passed": False, "detail": "no genuine ContractSession under the gate"}
    res = {**_probe_with_gate(session, gate, timeout_s), "kind": "feature_start"}
    session._record_probe(res)
    return res


def feature_problem(report: Optional[Mapping], gate, robot: Optional[str], backend_kind: Optional[str] = None,
                    now: Optional[float] = None, *, execution_mode: str = "deployment", privileged: bool = False,
                    max_age_s: float = MAX_REPORT_AGE_S, probe_timeout_s: float = PROBE_TIMEOUT_S) -> Optional[str]:
    """Gate for STARTING a takeover, fallback or restart reconciliation: the pure report_problem() check, then a fresh
    non-moving live probe through the ActuatorGate (refresh_live_probe). None means the feature may start in
    simulation; a missing or failed refresh refuses (and revokes the report). Never call this per command or from
    arbitrary report reads; report_problem() stays the side-effect-free, repeatable check. Never authorizes hardware."""
    why = report_problem(report, gate, robot, backend_kind, now, execution_mode=execution_mode, privileged=privileged,
                         max_age_s=max_age_s)
    if why:
        return why
    res = refresh_live_probe(gate, timeout_s=probe_timeout_s)
    if not res.get("passed"):
        return "feature-start live probe failed: " + str(res.get("detail"))
    return report_problem(report, gate, robot, backend_kind, now, execution_mode=execution_mode, privileged=privileged,
                          max_age_s=max_age_s)
