"""Body backend service: one SymbolicWorld (or, later, a physics bridge) reached by every robot PROCESS through the
observe(robot) / execute(robot, step) contract of crossbot.bodies.agentcanvas_body.register_backend.

It is the simulated physical world, not a coordinator: it never chooses, orders or assigns actions. It only executes
what a robot's own agent sends for that robot, and answers ground-truth queries for the test harness's final report.
Transport: multiprocessing.connection on loopback with an authkey (CROSSBOT_WORLD_KEY); one thread per client.
"""
from __future__ import annotations
import threading, traceback
from multiprocessing.connection import Client, Listener
from typing import Any, Dict, Optional, Tuple

from ..core.world import SymbolicWorld, parse_atom

OBSERVE_SKILLS = {"survey", "inspect", "explore_frontier"}


class WorldServer:
    def __init__(self, world: SymbolicWorld, authkey: bytes, address: Tuple[str, int] = ("127.0.0.1", 0)):
        self.world, self.lock = world, threading.Lock()
        self.listener = Listener(address, authkey=authkey)
        self.address = self.listener.address
        self.calls = []                      # (robot, op, skill, success) for the report
        self.sessions: Dict[str, str] = {}   # robot -> current actuator session; older sessions' commands are refused
        self._stop = False

    def start(self):
        threading.Thread(target=self._accept, daemon=True).start()
        return self

    def _accept(self):
        while not self._stop:
            try:
                conn = self.listener.accept()
            except Exception:
                if self._stop:
                    return
                continue
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        try:
            while True:
                req = conn.recv()
                try:
                    conn.send(("ok", self.handle(*req)))
                except Exception as e:
                    conn.send(("err", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}"))
        except (EOFError, OSError):
            pass

    def handle(self, op: str, *a):
        with self.lock:
            if op == "hello":                                          # a (re)started robot runtime takes its actuators
                robot, session = a
                self.sessions[robot] = session
                return True
            if op == "safe_stop":
                robot, session = a
                # This lock serializes stop/hello with in-flight synchronous symbolic commands: acknowledgment
                # means the earlier command returned and this session cannot issue another. NOT a physics driver.
                if self.sessions.get(robot) == session:
                    self.sessions[robot] = "stopped:" + session
                return {"acknowledged": True, "robot": robot, "session": session, "backend": "symbolic"}
            if op == "observe":
                robot, delta = a[0], (a[1] if len(a) > 1 else True)
                self.calls.append((robot, "observe", None, True))
                return self.world.observe(robot, delta=delta)
            if op == "execute":
                robot, step = a[0], a[1]
                session = a[2] if len(a) > 2 else None
                if robot in self.sessions and self.sessions[robot] != session:
                    self.calls.append((robot, "stale_command", step.get("action"), False))
                    return {"success": False, "failure_reason": "stale actuator session: command refused (a newer runtime owns this robot)",
                            "facts": [], "entities": [], "evidence": []}
                out = self.world.execute(robot, step)
                if out.get("success") and out.get("skill") in OBSERVE_SKILLS:
                    full = self.world.observe(robot, delta=False)      # everything currently seen, for freshness
                    out["seen_facts"] = full["facts"]
                self.calls.append((robot, "execute", out.get("skill"), bool(out.get("success"))))
                return out
            if op == "truth":                                          # PRIVILEGED evaluation oracle: harness report only
                neg, p, s, o = parse_atom(a[0])
                return self.world.facts.holds(s, p, o if o else "*") != neg
            if op == "set_fact":                                       # PRIVILEGED test fault injection, never deployment
                s, p, o = a
                self.world.facts.remove(s, p, "*"); self.world.facts.add(s, p, o)
                self.world._emitted.clear()
                return True
            if op == "calls":
                return list(self.calls)
            raise ValueError(f"unknown op {op}")

    def close(self):
        self._stop = True
        try:
            self.listener.close()
        except Exception:
            pass


class WorldClient:
    """A robot's body handle: observe() / execute(step) for ONE robot. The symbolic world reports ground-truth facts:
    this backend is privileged and is accepted only in a labelled privileged_evaluation runtime."""
    contract = {"backend": "symbolic_world", "privileged": True, "purpose": "protocol tests only", "stamp_policy": "receipt_clock"}
    def __init__(self, address, authkey: bytes, robot: str):
        self.address, self.key, self.robot = tuple(address), authkey, robot
        self.conn = None
        self.lock = threading.Lock()
        import uuid
        self.session = uuid.uuid4().hex
        self.ready = False

    def _call(self, *req):
        with self.lock:
            for attempt in range(2):
                try:
                    if self.conn is None:
                        self.conn = Client(self.address, authkey=self.key)
                    self.conn.send(req)
                    st, val = self.conn.recv()
                    if st == "err":
                        raise RuntimeError(val)
                    return val
                except (EOFError, OSError, ConnectionError):
                    self.conn = None
                    if attempt:
                        raise

    def _ready(self):
        if not self.ready:
            self._call("hello", self.robot, self.session); self.ready = True

    def observe(self, robot: Optional[str] = None) -> Dict[str, Any]:
        self._ready()
        return self._call("observe", robot or self.robot)

    def execute(self, step, robot: Optional[str] = None) -> Dict[str, Any]:
        self._ready()
        if robot is not None and not isinstance(step, dict):        # backend form execute(robot, step)
            step, robot = robot, step
        return self._call("execute", robot or self.robot, step, self.session)

    def observe_full(self) -> Dict[str, Any]:
        self._ready()
        return self._call("observe", self.robot, False)

    def safe_stop(self) -> Dict[str, Any]:
        self._ready()
        return self._call("safe_stop", self.robot, self.session)

    def truth(self, atom: str) -> bool:
        return self._call("truth", atom)
