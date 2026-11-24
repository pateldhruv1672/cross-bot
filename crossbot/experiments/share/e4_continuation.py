"""E4 cross-robot continuation harness for paper strategy S7 (shared memory none / objects / objects + task ledger).

Evidence class: SYMBOLIC WORLD, in process (crossbot.core.world.SymbolicWorld, privileged_evaluation). Every robot is
the real RobotRuntime (crossbot/runtime/robot.py) with its own LangGraph agent (pinned planner), GuardedBody and
ActuatorGate; only the WIRING of what is shared differs by condition:

  memory=shared   one SharedCanvas for all robots (object/event memory)      | private: one SharedCanvas per robot
  ledger=shared   one EventLog for all robots (task ledger: claims, leases,   | private: one EventLog per robot; the
                  progress, actuation notes)                                   |   external request is broadcast into each
  policy          RobotRuntime(continuation=restart|state|ledger), crossbot/runtime/continuation.py

Concurrency is cooperative and deterministic: while one robot's world action is "in progress" (its symbolic duration
advances the shared clock) the other live robots tick (SymBody.after_execute -> Scheduler.interleave). The tick
order is shuffled by the run seed. A robot STOP is a process death (RobotStopped) injected at a pre-registered point:
after_accept, after_step k (after its verified progress event), or mid_action k (after the world executed the main
action of recipe step k, before the robot recorded the outcome). A stopped robot is never restarted.

Not physics, not hardware: world success is the symbolic world's own fact state (privileged oracle, report only)."""
from __future__ import annotations
import argparse, json, random, shutil, tempfile, time as _time, types
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from ...core.envpack import load_envpack
from ...memory.canvas import SharedCanvas
from ...memory.events import EventLog
from ...runtime import robot as RM
from ...runtime.logclient import HandoverLog
from ...runtime.retrieval import RecentRetriever
from ...tasks import handover as H
from .symbolic import RobotStopped, SymBody, bind_report, new_world

CONDITIONS: Dict[str, Dict[str, str]] = {
    "none_restart":    {"memory": "private", "ledger": "private", "policy": "restart"},
    "none_state":      {"memory": "private", "ledger": "private", "policy": "state"},
    "objects_restart": {"memory": "shared",  "ledger": "private", "policy": "restart"},
    "objects_state":   {"memory": "shared",  "ledger": "private", "policy": "state"},
    "ledger_main":     {"memory": "shared",  "ledger": "shared",  "policy": "restart"},   # = main today
    "ledger_continue": {"memory": "shared",  "ledger": "shared",  "policy": "ledger"},
}
PAPER_LABEL = {"none_restart": "none", "none_state": "none", "objects_restart": "objects", "objects_state": "objects",
               "ledger_main": "objects + task ledger", "ledger_continue": "objects + task ledger"}
NON_IDEMPOTENT = {"pick", "place", "press", "carry", "open_door", "handover"}
ROBOTS = ("go2", "g1", "xarm7_bimanual")


@dataclass
class Scenario:
    id: str
    task: str                         # serve_coffee | locate_person | deliver_tray
    stopper: Optional[str]            # robot that stops (None = control)
    stop: Optional[str] = None        # after_accept | after_step | mid_action
    step: int = 0
    setup: str = "default"            # default | tray_loaded (deliver_tray starts from a loaded tray)
    params: Dict[str, Any] = field(default_factory=dict)


def scenarios() -> List[Scenario]:
    """The pre-registered matrix (docs/strategies/S7_PREREG.md)."""
    out = [Scenario("serve/control", "serve_coffee", None), Scenario("serve/after_accept", "serve_coffee", "xarm7_bimanual", "after_accept")]
    for k in range(1, 7):
        out.append(Scenario(f"serve/after_step{k}", "serve_coffee", "xarm7_bimanual", "after_step", k))
    for k in range(0, 7):
        out.append(Scenario(f"serve/mid_action{k}", "serve_coffee", "xarm7_bimanual", "mid_action", k))
    out += [Scenario("locate/control", "locate_person", None, params={"person": "guest_1"}),
            Scenario("locate/after_accept", "locate_person", "go2", "after_accept", params={"person": "guest_1"}),
            Scenario("locate/mid_action0", "locate_person", "go2", "mid_action", 0, params={"person": "guest_1"})]
    dp = {"cup": "mug_1", "person": "guest_1"}
    out += [Scenario("deliver/control", "deliver_tray", None, setup="tray_loaded", params=dp),
            Scenario("deliver/after_accept", "deliver_tray", "g1", "after_accept", setup="tray_loaded", params=dp)]
    for k in (1, 2):
        out.append(Scenario(f"deliver/after_step{k}", "deliver_tray", "g1", "after_step", k, setup="tray_loaded", params=dp))
    for k in (0, 1, 2):
        out.append(Scenario(f"deliver/mid_action{k}", "deliver_tray", "g1", "mid_action", k, setup="tray_loaded", params=dp))
    return out


class SimClock:
    def __init__(self, t0: float = 1.0e9):
        self.t = t0

    def __call__(self):
        return self.t


class StopLog(HandoverLog):
    """Per-robot HandoverLog view that kills the robot right after a pre-registered ledger transition is recorded."""
    def __init__(self, log, robot: str, plan: Optional[Scenario], root: str, on_stop):
        super().__init__(log)
        self.robot, self.plan, self.root, self.on_stop = robot, plan, root, on_stop

    def _hit(self, task_id, kind, payload):
        p = self.plan
        if p is None or p.stopper != self.robot or task_id != self.root:
            return False
        if kind == "ack" and p.stop == "after_accept":
            return True
        return kind == "progress" and p.stop == "after_step" and isinstance((payload or {}).get("step"), int) and payload["step"] == p.step \
            and not (payload or {}).get("about_to")

    def ack(self, task_id, agent, token, payload, lease_s=60.0, event_id=None):
        r = super().ack(task_id, agent, token, payload, lease_s=lease_s, event_id=event_id)
        if self._hit(task_id, "ack", payload):
            self.on_stop(self.robot, f"stopped after accepting {task_id}")
        return r

    def progress(self, task_id, agent, token, payload=None, lease_s=60.0, event_id=None, note=""):
        r = super().progress(task_id, agent, token, payload=payload, lease_s=lease_s, event_id=event_id, note=note)
        if self._hit(task_id, "progress", payload):
            self.on_stop(self.robot, f"stopped after step {payload['step']} of {task_id}")
        return r


class Scheduler:
    def __init__(self, seed: int, clock: SimClock):
        self.rng, self.clock = random.Random(seed), clock
        self.rts: Dict[str, Any] = {}
        self.dead: Dict[str, str] = {}
        self.busy: set = set()
        self.attempts: List[Dict[str, Any]] = []
        self.plan: Optional[Scenario] = None
        self.root_of: Dict[str, str] = {}

    def stop(self, robot: str, why: str):
        raise RobotStopped(f"{robot}: {why}")

    def tick(self, r: str):
        if r in self.dead or r in self.busy:
            return
        self.busy.add(r)
        try:
            self.rts[r].tick()
        except RobotStopped as e:
            self.dead[r] = str(e)
            self.rts[r].note("stopped", reason=str(e))
            try:
                self.rts[r].actuator.close()
            except Exception:
                pass
        finally:
            self.busy.discard(r)

    def round(self):
        order = list(self.rts); self.rng.shuffle(order)
        for r in order:
            self.tick(r)
        self.clock.t += 1.0

    def after_execute(self, robot: str, step: Dict[str, Any], out: Dict[str, Any]):
        rt = self.rts.get(robot)
        ctx = rt.body.context if rt is not None else None
        self.attempts.append({"t": round(self.clock.t - 1.0e9, 3), "robot": robot, "action": step.get("action"), "target": step.get("target"),
                              "args": step.get("args") or {}, "success": bool(out.get("success")), "reason": out.get("failure_reason"),
                              "task": ctx[0] if ctx else None, "step": ctx[1] if ctx else None})
        p = self.plan
        if p is not None and p.stop == "mid_action" and p.stopper == robot and ctx is not None and ctx[0] == self.root_of.get(robot) \
                and ctx[1] == p.step and step.get("action") != "navigate_to" and out.get("success"):
            self.plan = None                                  # fire once
            raise RobotStopped(f"{robot}: stopped while executing step {p.step} {step.get('action')} (command reached the world)")
        dur = float(out.get("t_end", 0) or 0) - float(out.get("t_start", 0) or 0)
        self.clock.t += max(1.0, dur if dur == dur else 1.0)
        others = [r for r in self.rts if r != robot]; self.rng.shuffle(others)
        for r in others:
            self.tick(r)


def _setup_world(w, sc: Scenario):
    if sc.setup == "tray_loaded":                       # the cup with coffee already on the tray (serve_coffee finished)
        for s, p, o in (("mug_1", "on", "tray"), ("mug_1", "contents", "coffee")):
            w.facts.remove(s, p, "*"); w.facts.add(s, p, o)
        w._emitted.clear()


def root_signature(task: str, params: Dict[str, Any]):
    cup = params.get("cup", "mug_1")
    if task == "serve_coffee":
        return lambda a: (a["action"] in ("pick", "place") and cup in (a.get("target"), (a.get("args") or {}).get("object"))) or \
                         (a["action"] == "press" and "coffee_machine" in (a.get("target"), (a.get("args") or {}).get("device")))
    if task == "deliver_tray":
        return lambda a: a["action"] in ("pick", "carry", "place") and "tray" in (a.get("target"), (a.get("args") or {}).get("object"))
    return lambda a: a["action"] == "survey" and a.get("task") is not None and not str(a.get("task")).startswith("duty:")


def run_one(sc: Scenario, condition: str, seed: int, max_rounds: int = 900, quiet_rounds: int = 260, grace_rounds: int = 40, store=None,
            namespace: Optional[str] = None) -> Dict[str, Any]:
    """One (scenario, condition, seed) run. store: optional Neo4jStore (shared-memory/ledger conditions only) for the
    store-parity check; default in-process backends (same semantics, crossbot.memory.events._MemBackend)."""
    cfg = CONDITIONS[condition]
    pack = load_envpack("coffee_lab").model_copy(deep=True)
    from ..prereg_pack import pin_prereg_preconditions
    pin_prereg_preconditions(pack)                        # pre-registered serve_coffee preconditions (see prereg_pack.py)
    clock = SimClock()
    shim = types.SimpleNamespace(time=clock, time_ns=lambda: int(clock() * 1e9), sleep=lambda s: None, monotonic=_time.monotonic,
                                 strftime=_time.strftime, localtime=_time.localtime)
    real_time = RM.time
    RM.time = shim                                        # the runtime's wall clock -> the run's simulated clock
    shm = "/dev/shm" if Path("/dev/shm").is_dir() else None     # robot-local state files are fsync'ed on every save
    tmp = Path(tempfile.mkdtemp(prefix="s7_", dir=shm))
    sched = Scheduler(seed, clock)
    w = new_world(); _setup_world(w, sc)
    params = dict(sc.params)
    payload = H.make_payload(pack, sc.task, params)
    root = H.task_id_for("operator", sc.task, payload["params"], f"s7:{sc.id}:{seed}")
    validator = lambda kind, p, refs: ("; ".join(H.validate_payload(pack, p, known=refs)) or None) if p.get("schema") else None
    try:
        ns = namespace or "t"
        shared_ev = EventLog(store, ns, clock=clock, validator=validator) if cfg["ledger"] == "shared" else None
        shared_canvas = SharedCanvas(store, ns) if cfg["memory"] == "shared" else None
        if store is not None and (cfg["ledger"] != "shared" or cfg["memory"] != "shared"):
            raise ValueError("store parity runs only for fully shared conditions")
        logs, rts = {}, {}
        sched.plan = sc if sc.stopper else None
        for r in ROBOTS:
            ev = shared_ev or EventLog(None, f"{ns}:{r}", clock=clock, validator=validator)
            canvas = shared_canvas or SharedCanvas()
            log = StopLog(ev, r, sc if sc.stopper else None, root, sched.stop)
            b = SymBody(w, r, after_execute=sched.after_execute)
            b.contract = {**SymBody.contract, "body_contract": bind_report(b)}
            rts[r] = RM.RobotRuntime(r, pack, log, canvas, b, state_dir=tmp, retriever_factory=RecentRetriever, claim_jitter_s=0,
                                     execution_mode="privileged_evaluation", continuation=cfg["policy"], clock=clock)
            logs[r] = log
            sched.root_of[r] = root
        sched.rts = rts
        for r in ROBOTS:
            rts[r].start()
        offer_logs = [logs[ROBOTS[0]]] if cfg["ledger"] == "shared" else [logs[r] for r in ROBOTS]   # broadcast if private
        for lg in offer_logs:
            lg.offer(root, sc.task, "operator", payload=payload, required_capabilities=payload["required_skills"], refs=payload["refs"],
                     event_id=f"{root}:offer")
        last_change, sig = 0, None
        for n in range(max_rounds):
            sched.round()
            status = tuple(sorted({(r, (logs[r].get(root) or {}).get("status")) for r in ROBOTS}))
            busy = any(rts[r].state.d.get("active") for r in ROBOTS if r not in sched.dead)
            task_events = sum(len(logs[r].tasks()) for r in ROBOTS)          # follow-on offers count as progress
            cur = (status, sum(1 for a in sched.attempts if not str(a.get("task") or "duty:").startswith("duty:")), busy, task_events)
            if cur != sig:
                sig, last_change = cur, n
            live = [s for r, s in status if r not in sched.dead]
            done = (all(s in RM.TERMINAL for s in live) if cfg["ledger"] == "private" else all(s in RM.TERMINAL for _, s in status)) and not busy
            if (done and n - last_change > grace_rounds) or n - last_change > quiet_rounds:
                break
        return _report(sc, condition, seed, pack, w, logs, rts, sched, root, payload, n + 1, clock)
    finally:
        RM.time = real_time
        for rt in list(sched.rts.values()):
            try:
                rt.actuator.close()
            except Exception:
                pass
        shutil.rmtree(tmp, ignore_errors=True)


def _report(sc, condition, seed, pack, w, logs, rts, sched, root, payload, rounds, clock) -> Dict[str, Any]:
    k = pack.handovers[sc.task]
    sig = root_signature(sc.task, payload["params"])
    root_att = [a for a in sched.attempts if sig(a)]
    ok_att = [a for a in root_att if a["success"]]
    # world success (privileged oracle, report only): the task's success atoms over the world's facts; a result
    # variable ($table) is bound from the world (the guest's table), never from any robot's memory
    from ...core.world import parse_atom
    env = dict(payload["params"])
    if "person" in env:
        env.setdefault("table", w.facts.obj(env["person"], "sitting_at"))
    truth = {}
    for atom in k.success:
        a = H.subst(atom, env)
        neg, p, s, o = parse_atom(a)
        truth[a] = w.facts.holds(s, p, o if o else "*") != neg
    world_success = all(truth.values())
    statuses = {r: (logs[r].get(root) or {}).get("status") for r in ROBOTS}
    hist = {}
    for r in ROBOTS:
        hist[r] = [{"kind": e["kind"], "producer": e["producer"], "reason": (e.get("reason") or (e.get("payload") or {}).get("reason") or "")[:240],
                    "payload": e.get("payload")} for e in logs[r].history(root)]
    shared = CONDITIONS[condition]["ledger"] == "shared"
    if shared:
        st = statuses[ROBOTS[0]]; events = hist[ROBOTS[0]]
    else:
        live = [statuses[r] for r in ROBOTS if r not in sched.dead and statuses[r] is not None]
        st = "completed" if "completed" in statuses.values() else ("failed" if live and all(s == "failed" for s in live) else
                                                                     (live[0] if live else None))
        events = [dict(e, log=r) for r in ROBOTS for e in hist[r]]
    completers = sorted({e["producer"] for e in events if e["kind"] == "complete"})
    refused_takeover = [e for e in events if e["kind"] == "reject" and "prior claimant may have actuated" in e["reason"]]
    capable_alive = [r for r in ROBOTS if r not in sched.dead and not rts[r].gaps_for(k, payload["params"])]
    rejected_by = set()
    for r in ROBOTS:
        rejected_by |= set((logs[r].get(root) or {}).get("rejected_by") or [])
    alerts = [e for e in events if e["kind"] == "operator_alert"]
    if world_success and "completed" in statuses.values():
        outcome = "completed"
    elif alerts and st not in RM.TERMINAL:
        outcome = "escalated"
    elif st == "failed" or (not shared and any(s == "failed" for s in statuses.values()) and not world_success):
        outcome = "explicit_fail"
    elif st in (None, "offered", "claimed", "accepted", "in_progress", "rejected"):
        outcome = "stranded"
    else:
        outcome = st or "unknown"
    n_recipe_nonidem = sum(1 for s in k.recipe if s.skill in NON_IDEMPOTENT)
    exec_nonidem = [a for a in ok_att if a["action"] in NON_IDEMPOTENT]
    # repeated work: successful non-idempotent executions of a recipe step that already had its effect (counted by
    # step identity: same action + same object/target executed again after the step was completed by anyone)
    seen, repeats = {}, 0
    for a in exec_nonidem:
        key = (a["action"], a.get("target"), json.dumps(a.get("args") or {}, sort_keys=True))
        seen[key] = seen.get(key, 0) + 1
    expected = {}
    for s in k.recipe:
        if s.skill in NON_IDEMPOTENT:
            p = H.subst(s.params, {**payload["params"]})
            fp = list(p)[0] if p else None
            key_t = p.get(fp) if fp else None
            expected[(s.skill, key_t)] = expected.get((s.skill, key_t), 0) + 1
    by_at = {}
    for (act, tgt, _), n in seen.items():
        by_at[(act, tgt)] = by_at.get((act, tgt), 0) + n
    repeats = sum(max(0, n - expected.get(key, 0)) for key, n in by_at.items())
    press_n = sum(1 for a in exec_nonidem if a["action"] == "press")
    executors = sorted({a["robot"] for a in exec_nonidem})
    conflicts = [a for a in root_att if not a["success"] and a["action"] in NON_IDEMPOTENT]
    delivered = any(e["kind"] == "delivered" for r in ROBOTS for e in logs[r].poll_all(0, 5000))
    t_done = None
    if outcome == "completed":
        t_done = max((a["t"] for a in ok_att), default=None)
    return {"scenario": sc.id, "task": sc.task, "condition": condition, "paper_condition": PAPER_LABEL[condition], "seed": seed,
            "config": CONDITIONS[condition], "stopper": sc.stopper, "stop": sc.stop, "stop_step": sc.step,
            "outcome": outcome, "completed": outcome == "completed", "world_success": world_success, "truth": truth,
            "ledger_status": statuses, "completed_by": completers, "stopped": sched.dead,
            "repeated_nonidempotent": repeats, "press_executions": press_n, "executors": executors,
            "failed_nonidempotent_attempts": len(conflicts), "takeover_refused": len(refused_takeover), "operator_alerts": len(alerts),
            "stranded_no_capable_robot": outcome == "stranded" and not [r for r in capable_alive if r not in rejected_by],
            "delivered_end_to_end": delivered, "t_done_s": t_done, "rounds": rounds,
            "attempts": root_att, "events": events[-60:],
            "evidence_class": "symbolic world, in-process, privileged_evaluation (no physics, no hardware)"}


def _job(a):
    sid, c, seed = a
    sc = next(s for s in scenarios() if s.id == sid)
    t0 = _time.time()
    r = run_one(sc, c, seed)
    r["wall_s"] = round(_time.time() - t0, 2)
    return r


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for c in CONDITIONS:
        for group in ("stop", "control"):
            rs = [r for r in rows if r["condition"] == c and ((r["stopper"] is None) == (group == "control"))]
            if not rs:
                continue
            n = len(rs)
            oc = {k: sum(r["outcome"] == k for r in rs) for k in ("completed", "escalated", "explicit_fail", "stranded")}
            out.setdefault(c, {})[group] = {
                "n": n, **{f"{k}": v for k, v in oc.items()}, "completion_rate": round(oc["completed"] / n, 3),
                "stranded_rate": round(oc["stranded"] / n, 3),
                "repeated_nonidempotent_total": sum(r["repeated_nonidempotent"] for r in rs),
                "runs_with_repeats": sum(r["repeated_nonidempotent"] > 0 for r in rs),
                "double_press_runs": sum(r["press_executions"] > 1 for r in rs),
                "failed_side_effect_attempts": sum(r["failed_nonidempotent_attempts"] for r in rs),
                "takeover_refused_runs": sum(r["takeover_refused"] > 0 for r in rs),
                "runs_with_operator_alert": sum(r["operator_alerts"] > 0 for r in rs),
                "multi_executor_runs": sum(len(r["executors"]) > 1 for r in rs),
                "delivered_end_to_end": sum(bool(r["delivered_end_to_end"]) for r in rs)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="S7/E4 continuation experiment (symbolic)")
    ap.add_argument("--seeds", default="0"); ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--scenarios", default="all"); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    from concurrent.futures import ProcessPoolExecutor
    seeds = [int(x) for x in a.seeds.split(",")]
    scs = [s for s in scenarios() if a.scenarios == "all" or s.id in a.scenarios.split(",") or s.id.split("/")[0] in a.scenarios.split(",")]
    jobs = [(sc.id, c, seed) for seed in seeds for sc in scs for c in a.conditions.split(",")]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max(1, a.workers)) as ex, open(out, "w") as fh:
        for rep in ex.map(_job, jobs):
            rows.append(rep)
            fh.write(json.dumps(rep, default=str) + "\n"); fh.flush()
            print(f"{rep['seed']} {rep['scenario']:22s} {rep['condition']:16s} {rep['outcome']:13s} rep={rep['repeated_nonidempotent']} "
                  f"press={rep['press_executions']} refused={rep['takeover_refused']} ex={rep['executors']} {rep['wall_s']}s", flush=True)
    summ = {"seeds": seeds, "n_runs": len(rows), "conditions": CONDITIONS, "summary": summarize(rows)}
    Path(str(out).replace(".jsonl", "_summary.json")).write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ["summary"], indent=1))


if __name__ == "__main__":
    main()
