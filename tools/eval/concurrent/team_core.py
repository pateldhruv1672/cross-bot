"""Concurrent team runner core (protocol v2, docs/eval/PROTOCOL_coffee_concurrent.md; design in
docs/eval/northstar/TEAM_RUNNER_DESIGN.md). Isaac-independent: agents, ledger use, decision hooks, predictors W0,
order stream and metrics. Bodies (what actually moves) are plugged in: Isaac bodies in team_run.py, a symbolic body
for unit tests (test_team_core.py). Nothing here reads simulator truth; agents see only their own EventLog client,
their body's own observations and published notes.

Scheduling contract (same as the multitable greenlets): the runner calls `Agent.step(now)` for every agent once per
decision tick (simulated seconds). A body skill is a Python generator advanced one tick per step; it yields None
while running and returns an outcome dict {ok, failure, evidence}. Resources are acquired inside skills through
`agent.acquire(name)` which returns True or False (False = still held by someone; the skill yields and retries, or
the policy tells it to yield its own held leases)."""
from __future__ import annotations
import json, math, os, sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from crossbot.memory.events import EventLog, TransitionRefused  # noqa: E402

RESOURCES = ("outlet", "handover_spot", "tray", "g1_dock")
CAPS = {"xarm": ["brew", "tray_load"], "g1": ["carry", "check"], "go2": ["check"]}   # P0 lets the G1 check tables too
ROLE = {"brew": "xarm", "tray_load": "xarm", "carry": "g1", "check": "go2"}          # P1 static role table
LEASE_S, CHECK_FRESH_S = 30.0, 90.0


def kind_of(task_id: str) -> str:
    return task_id.split(":", 1)[0]


# ------------------------------------------------------------------------------------------------ ledger helpers
class Ledger:
    """One robot's (or the environment's) client view of the shared EventLog. Resources are permanent ledger tasks
    'res:<name>' that robots claim and release; the store guarantees one holder and bumps tokens on release."""

    def __init__(self, log: EventLog, me: str, caps: List[str]):
        self.log, self.me, self.caps = log, me, list(caps)
        self.tokens: Dict[str, str] = {}

    @staticmethod
    def init_resources(log: EventLog):
        for r in RESOURCES:
            try:
                log.offer(f"res:{r}", "resource", "env", payload={"resource": r})
            except TransitionRefused:
                pass

    def offer(self, task_id, payload, caps):
        return self.log.offer(task_id, kind_of(task_id), self.me, payload=payload, required_capabilities=caps)

    def claim(self, task_id, payload=None) -> bool:
        try:
            r = self.log.claim(task_id, self.me, self.caps + ["resource"], lease_s=LEASE_S)
        except TransitionRefused:
            return False
        tok = r.get("token") or (r.get("task") or {}).get("claim_token")
        if not tok:
            return False
        self.tokens[task_id] = tok
        self.log.accept(task_id, self.me, tok, payload or {"preconditions_checked": [], "by": self.me}, lease_s=LEASE_S)
        return True

    def renew(self, task_id, note="", **eta):
        tok = self.tokens.get(task_id)
        if tok:
            self.log.progress(task_id, self.me, tok, note=json.dumps({"note": note, **eta}), lease_s=LEASE_S)

    def complete(self, task_id, outcome, evidence):
        tok = self.tokens.pop(task_id); return self.log.complete(task_id, self.me, tok, outcome=outcome, evidence=evidence or ["sim_episode_log"])

    def fail(self, task_id, reason):
        tok = self.tokens.pop(task_id); return self.log.fail(task_id, self.me, tok, reason=reason, evidence=["sim_episode_log"])

    def release(self, task_id, reason=""):
        tok = self.tokens.pop(task_id, None)
        if tok:
            self.log.release(task_id, self.me, tok, reason=reason)

    def holder(self, task_id) -> Optional[str]:
        t = self.log.get(task_id) or {}
        return t.get("claimed_by") if t.get("status") in ("claimed", "accepted", "in_progress") else None

    def outcome(self, task_id) -> Dict[str, Any]:
        """Outcome payload of a completed task, from its stored complete event (shared memory, not teammates' objects)."""
        for e in reversed(self.log.history(task_id)):
            if e.get("kind") == "complete":
                p = e.get("payload") if isinstance(e.get("payload"), dict) else json.loads(e.get("payload_json") or "{}")
                return p or {}
        return {}

    def view(self) -> Dict[str, Any]:
        """Everything this robot may know: all ledger tasks (status, claimant, payload, latest progress note)."""
        out = {}
        for t in self.log.tasks():
            tid = t.get("id") or t.get("task_id")
            out[tid] = {"status": t.get("status"), "claimed_by": t.get("claimed_by"), "kind": t.get("task_kind"),
                        "payload": json.loads(t.get("payload_json") or "{}") if isinstance(t.get("payload_json"), str) else (t.get("payload") or {}),
                        "updated_at": t.get("updated_at")}
        return out


# ------------------------------------------------------------------------------------------------ predictors (RQ2)
@dataclass
class W0Rules:
    """Rules predictor: capability-card success (s+1)/(n+2) from development history only, nominal durations,
    queue waits from teammates' claims. Durations are simulated seconds; provenance must be pinned in v2.1."""
    p_success: Dict[str, float] = field(default_factory=lambda: {"brew": 0.95, "tray_load": 0.75, "carry": 0.8, "check": 0.95})
    dur: Dict[str, float] = field(default_factory=lambda: {"brew": 102.0, "tray_load": 20.0, "check_obs": 5.0, "pickup": 20.0, "place": 15.0})
    speed: Dict[str, float] = field(default_factory=lambda: {"g1": 0.3, "go2": 0.6, "xarm": 0.0})
    name: str = "W0"

    @classmethod
    def from_cards(cls, cards_path: str, **kw):
        c = json.load(open(cards_path)); p = {}
        comp = {"brew": ["expert.to_spout", "expert.press", "expert.from_spout"], "tray_load": ["expert.to_tray"]}
        for task, comps in comp.items():
            prob = 1.0
            for cn in comps:
                h = c["components"][cn]["history"]; n = sum(g["n"] for g in h.values()); s = sum(g["s"] for g in h.values())
                prob *= (s + 1) / (n + 2)
            p[task] = prob
        w = cls(**kw); w.p_success.update(p); return w

    def travel(self, robot, a, b):
        v = self.speed.get(robot) or 1e-9
        return 1.3 * math.dist(a, b) / v            # 1.3 = path/straight-line factor (nominal)

    def predict(self, robot, cand, view, world) -> Dict[str, float]:
        """cand = {'task': id, 'kind': k, ...}; world = static layout facts the robot knows (positions)."""
        k = cand["kind"]; pos = world["robot_pos"][robot]
        if k == "brew":
            wait = world["eta"].get("outlet", 0.0); d = self.dur["brew"]
        elif k == "tray_load":
            wait = world["eta"].get("tray_at_station", 0.0); d = self.dur["tray_load"]
        elif k == "carry":
            tbl = world["tables"][cand["payload"]["table"]]
            d = self.travel(robot, pos, world["station"]) + self.dur["pickup"] + self.travel(robot, world["station"], tbl) + self.dur["place"]
            wait = world["eta"].get("cup_on_tray", 0.0)
        elif k == "check":
            tbl = world["tables"][cand["payload"]["table"]]; d = self.travel(robot, pos, tbl) + self.dur["check_obs"]; wait = 0.0
        else:
            return {"p_success": 0.0, "duration_s": 1e9, "wait_s": 0.0, "source": self.name}
        return {"p_success": self.p_success.get(k, 0.5), "duration_s": d, "wait_s": wait, "source": self.name}


# ------------------------------------------------------------------------------------------------ coordination policies (RQ1)
class P0FirstCome:
    name = "P0"
    def choose_claim(self, robot, offered, view, world, pred=None):
        own = [t for t in offered if t["kind"] in CAPS[robot]]
        return min(own, key=lambda t: t["payload"].get("arrive_s", 0.0)) if own else None
    def on_resource_busy(self, robot, resource, holder, view, world, pred=None):
        return "wait"
    def choose_handover(self, robot, task, candidates, view, world, pred=None):
        return candidates[0]


class P1Fixed(P0FirstCome):
    name = "P1"
    def choose_claim(self, robot, offered, view, world, pred=None):
        own = [t for t in offered if ROLE.get(t["kind"]) == robot]
        return min(own, key=lambda t: t["payload"].get("arrive_s", 0.0)) if own else None


class P4Predict(P0FirstCome):
    """Predict, then coordinate: score each candidate by expected completion rate p / (wait + duration); a robot
    leaves a task to a teammate that is predicted to finish it sooner (teammates assumed to keep their claims)."""
    name = "P4"
    def choose_claim(self, robot, offered, view, world, pred=None):
        best, best_j = None, 0.0
        for t in offered:
            if t["kind"] not in CAPS[robot]:
                continue
            me = pred.predict(robot, t, view, world); j = me["p_success"] / max(1.0, me["wait_s"] + me["duration_s"])
            busy = {v["claimed_by"] for v in view.values() if v["status"] in ("claimed", "accepted", "in_progress") and v["kind"] != "resource"}
            others = [r for r in CAPS if r != robot and t["kind"] in CAPS[r] and r not in busy]
            if any(pred.predict(r, t, view, world)["p_success"] / max(1.0, pred.predict(r, t, view, world)["wait_s"] + pred.predict(r, t, view, world)["duration_s"]) > j
                   for r in others):
                continue                          # an idle teammate is predicted to do it better; leave it
            if j > best_j or (j == best_j and best is not None and t["payload"].get("arrive_s", 0) < best["payload"].get("arrive_s", 0)):
                best, best_j = t, j
        return best
    def on_resource_busy(self, robot, resource, holder, view, world, pred=None):
        # yield own held leases if the holder of the wanted resource is predicted to need one of them (deadlock break)
        return "yield" if world.get("deadlock", {}).get(robot) else "wait"


POLICIES = {"P0": P0FirstCome, "P1": P1Fixed, "P4": P4Predict}


# ------------------------------------------------------------------------------------------------ agents
class Agent:
    def __init__(self, name, log: EventLog, body, policy, predictor, world, metrics):
        self.name, self.body, self.pol, self.pred, self.world, self.M = name, body, policy, predictor, world, metrics
        self.L = Ledger(log, name, CAPS[name]); self.task = None; self.gen = None; self.held = set()

    def acquire(self, res) -> bool:
        tid = f"res:{res}"
        if tid in self.held:
            return True
        if self.L.claim(tid, {"resource": res, "for": self.task}):
            self.held.add(tid); self.M.res_event(self.name, res, "acquire"); return True
        h = self.L.holder(tid)
        if h and h != self.name:
            self.M.conflict(self.name, res, h)
            if self.pol.on_resource_busy(self.name, res, h, None, self.world, self.pred) == "yield":
                for r in list(self.held):
                    self.release(r[4:])
        return False

    def release(self, res):
        tid = f"res:{res}"
        if tid in self.held:
            try:
                self.L.release(tid, "done")
            except TransitionRefused:
                self.M.log(kind="lease_lost", robot=self.name, task=tid)
            self.held.discard(tid); self.M.res_event(self.name, res, "release")

    def step(self, now):
        if self.task is None:
            view = self.L.view()
            offered = [{"task": tid, "kind": v["kind"], "payload": v["payload"]} for tid, v in view.items()
                       if v["status"] == "offered" and v["kind"] not in ("resource",)]
            t = self.pol.choose_claim(self.name, offered, view, self.world, self.pred)
            if t is None:
                self.M.idle(self.name); return
            if t["kind"] == "carry" and not self._fresh_check(view, t["payload"]["table"], now):
                self._request_check(view, t["payload"]["table"], now)       # G1 may still claim; it will wait at the table
            if not self.L.claim(t["task"], {"preconditions_checked": [], "by": self.name, "at": now}):
                self.M.lost_claim(self.name, t["task"]); return
            p = self.pred.predict(self.name, t, view, self.world) if self.pred else {}
            self.M.decision(now, self.name, "claim", t["task"], p)
            self.task = t; self.gen = self.body.skill(self, t, now)
        try:
            next(self.gen)
            self.keepalive()
        except StopIteration as e:
            out = e.value or {"ok": False, "failure": "no outcome"}
            if out.get("ok"):
                self.L.complete(self.task["task"], out, out.get("evidence"))
                self.M.done(now, self.name, self.task, out); self._chain(self.task, out, now)
            else:
                self.L.fail(self.task["task"], out.get("failure", "failed")); self.M.failed(now, self.name, self.task, out)
            for r in list(self.held):
                self.release(r[4:])
            self.task = self.gen = None

    def keepalive(self):
        """Renew every lease this robot holds. Symbolic bodies: called after each tick. Isaac bodies run a component
        for minutes inside the robot's greenlet, so team_run calls this from the physics-tick callback as well."""
        if self.task is None:
            return
        for tid in [self.task["task"]] + sorted(self.held):
            try:
                self.L.renew(tid, "running")
            except TransitionRefused:
                self.M.log(kind="lease_lost", robot=self.name, task=tid); self.held.discard(tid); self.L.tokens.pop(tid, None)

    def _fresh_check(self, view, table, now):
        for tid, v in view.items():
            if v["kind"] == "check" and v["status"] == "completed" and v["payload"].get("table") == table:
                o = self.L.outcome(tid)
                if o.get("free", False) and now - float(o.get("done_at", -1e9)) <= CHECK_FRESH_S:
                    return True
        return False

    def table_checked(self, table, now) -> bool:
        return self._fresh_check(self.L.view(), table, now)

    def request_check(self, table, now):
        self._request_check(self.L.view(), table, now)

    def _request_check(self, view, table, now):
        if any(v["kind"] == "check" and v["status"] in ("offered", "claimed", "accepted", "in_progress") and v["payload"].get("table") == table
               for v in view.values()):
            return
        n = sum(1 for v in view.values() if v["kind"] == "check")
        self.L.offer(f"check:{table}:{n}", {"table": table, "arrive_s": now}, ["check"])

    def _chain(self, t, out, now):
        k, p = t["kind"], t["payload"]
        if k == "brew":
            self.L.offer(f"tray_load:{p['k']}", dict(p, arrive_s=now), ["tray_load"])
        elif k == "tray_load":
            self.L.offer(f"carry:{p['k']}", dict(p, arrive_s=now), ["carry"])


# ------------------------------------------------------------------------------------------------ environment and metrics
class OrderStream:
    def __init__(self, episode: Dict[str, Any], log: EventLog):
        self.orders = sorted(episode["orders"], key=lambda o: o["arrive_s"]); self.i = 0; self.L = Ledger(log, "guest", [])

    def step(self, now):
        while self.i < len(self.orders) and self.orders[self.i]["arrive_s"] <= now:
            o = self.orders[self.i]; self.i += 1
            self.L.offer(f"brew:{o['k']}", {"k": o["k"], "table": o["table"], "arrive_s": o["arrive_s"], "cup_scene_index": o["cup_scene_index"]}, ["brew"])


class Metrics:
    def __init__(self):
        self.ev: List[Dict[str, Any]] = []; self.idle_ticks: Dict[str, int] = {}; self.conflicts = 0; self.lost = 0
        self.delivered: Dict[int, float] = {}; self.holders: Dict[str, Optional[str]] = {r: None for r in RESOURCES}; self.double_hold = 0
    def log(self, **kw): self.ev.append(kw)
    def idle(self, r): self.idle_ticks[r] = self.idle_ticks.get(r, 0) + 1
    def conflict(self, r, res, h): self.conflicts += 1; self.log(kind="conflict", robot=r, res=res, holder=h)
    def lost_claim(self, r, t): self.lost += 1; self.log(kind="lost_claim", robot=r, task=t)
    def decision(self, now, r, what, t, p): self.log(kind="decision", t=now, robot=r, what=what, task=t, pred=p)
    def res_event(self, r, res, what):
        if what == "acquire":
            if self.holders[res] not in (None, r):
                self.double_hold += 1
            self.holders[res] = r
        elif self.holders[res] == r:
            self.holders[res] = None
    def done(self, now, r, t, out):
        self.log(kind="done", t=now, robot=r, task=t["task"])
        if t["kind"] == "carry":
            self.delivered[t["payload"]["k"]] = now
    def failed(self, now, r, t, out): self.log(kind="failed", t=now, robot=r, task=t["task"], failure=out.get("failure"))
    def summary(self, horizon_s, n_orders, dt):
        last = max(self.delivered.values()) if self.delivered else None
        return {"delivered": len(self.delivered), "orders": n_orders, "throughput_per_h": 3600.0 * len(self.delivered) / horizon_s,
                "last_delivery_s": last, "conflicts": self.conflicts, "lost_claims": self.lost, "double_holds": self.double_hold,
                "idle_s": {r: round(n * dt, 1) for r, n in self.idle_ticks.items()}}


def double_claims(log: EventLog) -> int:
    """Protocol metric: two accepted claims on one task at the same time (must be 0); recomputed from history."""
    bad = 0
    for t in log.tasks():
        tid = t.get("id") or t.get("task_id"); active = None
        for e in log.history(tid):
            k = e.get("kind")
            if k in ("claim",) and e.get("accepted", True):
                if active is not None and active != e.get("producer"):
                    bad += 1
                active = e.get("producer")
            elif k in ("release", "complete", "fail", "lease_expired"):
                active = None
    return bad


def run_episode(episode, bodies, policy="P0", predictor=None, world=None, dt=1.0, cap_s=900.0, clock=None, log=None):
    """Drive one episode. `bodies` maps robot -> body; `clock` is a mutable [t] list the in-process EventLog reads.
    In Isaac, team_run.py calls the same Agent.step()/OrderStream.step() from its tick loop instead."""
    clock = clock if clock is not None else [0.0]
    log = log or EventLog(clock=lambda: clock[0])
    Ledger.init_resources(log)
    M = Metrics(); world = world or {}; world.setdefault("eta", {})
    pol = POLICIES[policy]() if isinstance(policy, str) else policy
    agents = {r: Agent(r, log, b, pol, predictor, world, M) for r, b in bodies.items()}
    env = OrderStream(episode, log); n = len(episode["orders"])
    while clock[0] <= cap_s and len(M.delivered) < n:
        env.step(clock[0])
        for a in agents.values():
            a.step(clock[0])
        clock[0] += dt
    s = M.summary(min(cap_s, clock[0]), n, dt); s["double_claims"] = double_claims(log); s["policy"] = pol.name
    s["predictor"] = getattr(predictor, "name", None)
    return s, M, log
