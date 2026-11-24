"""E5 coordination experiment for paper strategy S8 (task allocation), symbolic world, discrete-event virtual time.

EVIDENCE CLASS: symbolic. Bodies are the privileged SymbolicWorld (crossbot.core.world) through the same RobotRuntime
code path the robots run (crossbot.runtime.robot, one runtime + thread per robot, shared in-memory EventLog and
SharedCanvas). Skill durations are the symbolic world's (catalog nominal durations, travel at resume nav speed). No
physics, no Isaac, no hardware. Pre-registration: docs/strategies/alloc_PREREG.md.

Virtual time: a conservative discrete-event scheduler runs exactly one participant (robot thread or operator) at a
time, always the one with the earliest wake-up (FIFO among ties), so runs are deterministic for deterministic
strategies. A body command blocks its robot for the world's simulated duration; idle robots wake every tick_s. The
runtime module's `time` is replaced by a virtual-time shim for the run (harness only; the runtime code is unchanged).
LLM calls take wall time but no virtual time; their wall latency is reported separately.

Model limitation: a command's world effect is applied when it is dispatched, and the robot then waits its duration.
Other robots only learn state through their own observations and the shared memory, never from the world directly.
"""
from __future__ import annotations
import argparse, hashlib, json, os, random, statistics, sys, tempfile, threading, time as _time, traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.envpack import load_envpack
from ..core.resume import load_resumes
from ..core.world import SymbolicWorld
from ..memory.canvas import SharedCanvas
from ..memory.events import EventLog
from ..skills.catalog import load_catalog
from ..skills.registry import load_registry
from ..tasks import handover as H

T0 = 1.0e9
FLEETS = {"F3": ("go2", "g1", "xarm7_bimanual"), "F4": ("go2", "g1", "h1", "xarm7_bimanual")}
CONDITIONS = {                      # condition id -> (allocation, variant)
    "claim": ("claim", None), "fixed": ("fixed", None),
    "discussion_det": ("discussion", "det"), "discussion_llm": ("discussion", "llm"),
    "negotiation_det": ("negotiation", "det"), "negotiation_llm": ("negotiation", "llm"),
}
GUESTS = ("guest_1", "guest_2", "guest_3")
CUPS = ("mug_1", "mug_2", "mug_3")
ACTIVE = ("claimed", "accepted", "in_progress")


# ---------------------------------------------------------------- virtual time
class VirtualScheduler:
    def __init__(self, t0: float = T0):
        self.now, self.cv, self.local = t0, threading.Condition(), threading.local()
        self.wait: Dict[str, tuple] = {}
        self.alive: set = set()
        self.running: Optional[str] = None
        self.n = 0

    def add(self, name: str):
        self.alive.add(name)

    def _dispatch(self):
        if self.running is None and self.alive and len(self.wait) == len(self.alive):
            name = min(self.wait, key=lambda k: self.wait[k])
            wake, _ = self.wait.pop(name)
            self.now = max(self.now, wake)
            self.running = name
            self.cv.notify_all()

    def sleep_until(self, t: float):
        name = self.local.name
        with self.cv:
            self.n += 1
            self.wait[name] = (max(float(t), self.now), self.n)
            if self.running == name:
                self.running = None
            self._dispatch()
            while self.running != name:
                self.cv.wait()

    def sleep(self, s: float):
        self.sleep_until(self.now + max(0.0, float(s)))

    def enter(self, name: str):
        self.local.name = name
        self.sleep_until(self.now)

    def leave(self):
        with self.cv:
            name = self.local.name
            self.alive.discard(name); self.wait.pop(name, None)
            if self.running == name:
                self.running = None
            self._dispatch()

    def clock(self) -> float:
        return self.now


class TimeShim:
    """Stands in for the `time` module inside crossbot.runtime.robot during a run."""
    def __init__(self, sched: VirtualScheduler):
        self.s = sched

    def time(self):
        return self.s.now

    def time_ns(self):
        return int(self.s.now * 1e9)

    def sleep(self, s):
        if s and s > 0:
            self.s.sleep(s)

    def monotonic(self):
        return _time.monotonic()

    def perf_counter(self):
        return _time.perf_counter()


class SymBody:
    """Privileged symbolic body in virtual time (protocol evidence only)."""
    contract = {"backend": "symbolic_world_virtual_time", "backend_kind": "symbolic", "privileged": True,
                "purpose": "E5 allocation experiment (symbolic, virtual time)", "clock": "virtual", "stamp_policy": "receipt_clock"}

    def __init__(self, w: SymbolicWorld, r: str, sched: VirtualScheduler):
        self.w, self.r, self.s = w, r, sched
        self.calls: List[Dict[str, Any]] = []

    def now(self):
        return self.s.now

    def observe(self):
        return self.w.observe(self.r, delta=False)

    def observe_full(self):
        return {**self.w.observe(self.r, delta=False), "stamp": self.s.now}

    def safe_stop(self):
        return {"acknowledged": True, "quiescent": True}

    def execute(self, step):
        t0 = self.s.now
        out = self.w.execute(self.r, step)
        dur = float(out.get("sim_time_s") or 0.0)
        if out.get("success") and out.get("skill") in ("survey", "inspect"):
            now_seen = self.w.observe(self.r, delta=False)["facts"]
            # a survey looks from every waypoint: report facts about everything inspected on the way (world.visible()
            # already applied this robot's resume perception range at each waypoint), not only what the final pose sees
            insp = set(out.get("inspected") or [])
            extra = [dict(subject=s, predicate=p, obj=list(o) if isinstance(o, tuple) else o) for s, p, o in self.w.facts.f
                     if s in insp and p in ("sitting_at", "on", "state", "contents")]
            keyf = lambda f: (f["subject"], f["predicate"], json.dumps(f["obj"], sort_keys=True, default=str))
            seen = {keyf(f): f for f in now_seen + extra}
            out["seen_facts"] = list(seen.values())
        self.calls.append({"t": t0, "dur": dur, "action": step.get("action"), "target": step.get("target"), "ok": bool(out.get("success"))})
        self.s.sleep(dur)
        return out


# ---------------------------------------------------------------- scenarios
WORKLOADS = ("nominal", "burst", "dropout")


def scenario(seed: int, fleet: str, workload: str = "nominal") -> Dict[str, Any]:
    """Seeded concurrent workload; go2's standing survey duty runs throughout (pack default).
    nominal: one serve_coffee (-> deliver_tray follow-on) + 1-3 locate_person requests in the first 90 s.
    burst:   one serve_coffee + 4 locate_person requests, all within the first 15 s (queueing for the surveyors).
    dropout: nominal + 2 more locate_person requests at 40-90 s; go2 (the role-hinted surveyor) goes offline at 30 s
             (stops at its next idle tick; it stays on the roster, as a crashed robot would)."""
    if workload not in WORKLOADS:
        raise ValueError(f"workload must be one of {WORKLOADS}")
    rng = random.Random(f"alloc-e5:{workload}:{seed}")
    span = 10 if workload == "burst" else 20
    reqs = [{"at": round(rng.uniform(0, span), 1), "kind": "serve_coffee",
             "params": {"person": rng.choice(GUESTS), "cup": rng.choice(CUPS)}}]
    if workload == "burst":
        people = list(GUESTS) + [rng.choice(GUESTS)]
        for p in people:
            reqs.append({"at": round(rng.uniform(0, 15), 1), "kind": "locate_person", "params": {"person": p}})
    else:
        for p in rng.sample(GUESTS, rng.randint(1, 3)):
            reqs.append({"at": round(rng.uniform(0, 90), 1), "kind": "locate_person", "params": {"person": p}})
        if workload == "dropout":
            for p in rng.sample(GUESTS, 2):
                reqs.append({"at": round(rng.uniform(40, 90), 1), "kind": "locate_person", "params": {"person": p}})
    reqs.sort(key=lambda r: (r["at"], r["kind"], json.dumps(r["params"], sort_keys=True)))
    for i, q in enumerate(reqs):
        q["i"] = i
    return {"seed": seed, "fleet": fleet, "workload": workload, "robots": list(FLEETS[fleet]), "requests": reqs,
            "offline": {"go2": 30.0} if workload == "dropout" else {}}


# ---------------------------------------------------------------- one run
def run_one(sc: Dict[str, Any], condition: str, *, llm=None, horizon_s: float = 1200.0, tick_s: float = 1.0, window_s: float = 5.0,
            stall_s: float = 45.0, wall_timeout_s: float = 900.0, state_dir: Optional[str] = None) -> Dict[str, Any]:
    import crossbot.runtime.robot as RM
    from ..runtime.logclient import HandoverLog
    from ..runtime.retrieval import RecentRetriever
    from ..runtime.allocation import static_assignment
    allocation, variant = CONDITIONS[condition]
    pack = load_envpack("coffee_lab").model_copy(deep=True)
    from .prereg_pack import pin_prereg_preconditions
    pin_prereg_preconditions(pack)                        # pre-registered serve_coffee preconditions (see prereg_pack.py)
    cat, res = load_catalog(), load_resumes()
    reg = load_registry(pack.registry)
    robots = list(sc["robots"])
    deploy = {r: None for r in robots if r not in pack.deployment}
    w = SymbolicWorld(pack, res, cat, reg, deployments=deploy, exclude=[r for r in pack.deployment if r not in robots])
    sched = VirtualScheduler()
    ev = EventLog(None, f"e5-{sc['seed']}", clock=sched.clock,
                  validator=lambda kind, p, refs: ("; ".join(H.validate_payload(pack, p, known=refs)) or None) if p.get("schema") else None)
    log, canvas = HandoverLog(ev), SharedCanvas()
    table = static_assignment(pack, res, cat, reg, robots)
    opts: Dict[str, Any] = {}
    if allocation == "fixed":
        opts = {"table": table}
    elif allocation in ("discussion", "negotiation"):
        opts = {"variant": variant, "llm": llm, "window_s": window_s, "stall_s": stall_s}
    sd = Path(state_dir or tempfile.mkdtemp(prefix="alloc_e5_"))
    bodies = {r: SymBody(w, r, sched) for r in robots}
    shim, saved = TimeShim(sched), RM.time
    RM.time = shim
    rts, errors, wall0 = {}, [], _time.monotonic()
    try:
        for r in robots:
            rts[r] = RM.RobotRuntime(r, pack, log, canvas, bodies[r], state_dir=sd, clock=sched.clock, retriever_factory=RecentRetriever,
                                     claim_jitter_s=0, execution_mode="privileged_evaluation", allocation=allocation, allocation_options=dict(opts))
        horizon = T0 + horizon_s
        state = {"operator_done": False}

        def quiescent():
            if not state["operator_done"]:
                return False
            ts = log.tasks()
            return bool(ts) and all(t["status"] not in ("offered",) + ACTIVE for t in ts)

        def robot_loop(r):
            sched.enter(r)
            try:
                rts[r].start()
                off = sc.get("offline", {}).get(r)
                while sched.now < horizon and not quiescent():
                    if off is not None and sched.now >= T0 + 2.0 + off and not rts[r].state.d.get("active"):
                        rts[r].note("offline", reason="scenario dropout"); break
                    if _time.monotonic() - wall0 > wall_timeout_s:
                        errors.append({"robot": r, "error": "wall timeout"}); break
                    try:
                        s = rts[r].tick()
                    except Exception as e:
                        errors.append({"robot": r, "t": sched.now - T0, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1200:]})
                        s = "idle"
                    sched.sleep(tick_s if s in ("idle", "blocked") else 0.0)
            finally:
                sched.leave()

        def operator():
            sched.enter("operator")
            try:
                sched.sleep(2.0)                                       # robots come online and observe first
                for q in sc["requests"]:
                    sched.sleep_until(T0 + 2.0 + q["at"])
                    pl = H.make_payload(pack, q["kind"], q["params"])
                    tid = H.task_id_for("operator", q["kind"], pl["params"], f"e5:{sc['seed']}:{q['i']}")
                    log.offer(tid, q["kind"], "operator", payload=pl, required_capabilities=pl["required_skills"], refs=pl["refs"],
                              recipient=table.get(q["kind"]) if allocation == "fixed" else None, event_id=f"{tid}:offer")
            finally:
                state["operator_done"] = True
                sched.leave()

        for name in robots + ["operator"]:
            sched.add(name)
        th = [threading.Thread(target=robot_loop, args=(r,), daemon=True, name=f"e5-{r}") for r in robots]
        th.append(threading.Thread(target=operator, daemon=True, name="e5-operator"))
        for x in th:
            x.start()
        for x in th:
            x.join(timeout=max(1.0, wall_timeout_s + 30 - (_time.monotonic() - wall0)))
        hung = [x.name for x in th if x.is_alive()]
        if hung:
            errors.append({"error": f"threads still alive after wall timeout: {hung}"})
    finally:
        RM.time = saved
    return metrics(sc, condition, log, ev, rts, bodies, sched, errors, table, w, _time.monotonic() - wall0, llm)


# ---------------------------------------------------------------- metrics
def _first(evs, kind, after=None):
    for e in evs:
        if e["kind"] == kind and (after is None or e["seq"] > after):
            return e
    return None


def metrics(sc, condition, log, ev, rts, bodies, sched, errors, table, w, wall_s, llm) -> Dict[str, Any]:
    allev = log.poll_all(0, 100000)
    tasks = []
    contradictory = commit_not_honoured = double_active = 0
    for t in log.tasks():
        h = log.history(t["task_id"])
        offer = _first(h, "offer")
        claim = _first(h, "claim")
        done = _first(h, "complete")
        claimers = [e["producer"] for e in h if e["kind"] == "claim"]
        # store invariant: at most one active claimant at any time (replay)
        holder = None
        for e in h:
            if e["kind"] in ("claim", "accept") and e.get("accepted", True):
                if e["kind"] == "claim":
                    if holder is not None and holder != e["producer"]:
                        double_active += 1
                    holder = e["producer"]
            elif e["kind"] in ("release", "lease_expired", "reject", "complete", "fail", "cancel", "expire"):
                holder = None
        commits: Dict[int, set] = {}
        for e in h:
            if e["kind"] == "alloc_commit":
                commits.setdefault(int((e.get("payload") or {}).get("version", 0)), set()).add(e["producer"])
        contradictory += sum(1 for v in commits.values() if len(v) > 1)
        fc = _first(h, "alloc_commit")
        if fc is not None:
            nxt = _first(h, "claim", after=fc["seq"])
            if nxt is not None and nxt["producer"] != fc["producer"]:
                commit_not_honoured += 1
        prop = _first(h, "alloc_propose")
        yl = _first(h, "alloc_yield")
        acts = [e for e in h if e["kind"] == "progress" and str(e.get("reason") or "").startswith("actuation:")]
        actors = sorted({e["producer"] for e in acts})
        kinds = {}
        for e in h:
            if e["kind"].startswith("alloc_"):
                kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
        tasks.append({"task_id": t["task_id"], "kind": (t.get("payload") or {}).get("kind"), "producer": t.get("created_by"),
                      "recipient": t.get("recipient"), "params": (t.get("payload") or {}).get("params"),
                      "status": t["status"], "final_robot": t.get("claimed_by") or (done["producer"] if done else None),
                      "completed_by": done["producer"] if done else None,
                      "offered_t": round(offer["stamp"] - T0, 2) if offer else None,
                      "first_claim_t": round(claim["stamp"] - T0, 2) if claim else None,
                      "completed_t": round(done["stamp"] - T0, 2) if done else None,
                      "alloc_latency_s": round(claim["stamp"] - offer["stamp"], 2) if (claim and offer) else None,
                      "latency_s": round(done["stamp"] - offer["stamp"], 2) if (done and offer) else None,
                      "proposer": prop["producer"] if prop else None, "yield_to": ((yl.get("payload") or {}).get("to") if yl else None),
                      "commit_by": fc["producer"] if fc else None,
                      "claims": len(claimers), "claimers": claimers, "actors": actors, "multi_actor": len(actors) > 1,
                      "releases": sum(1 for e in h if e["kind"] == "release"), "rejects": sum(1 for e in h if e["kind"] == "reject"),
                      "alloc_messages": kinds})
    op = [t for t in tasks if t["producer"] == "operator"]
    lat = [t["latency_s"] for t in tasks if t["latency_s"] is not None]
    oplat = [t["latency_s"] for t in op if t["latency_s"] is not None]
    alat = [t["alloc_latency_s"] for t in tasks if t["alloc_latency_s"] is not None]
    comps = [t["completed_t"] for t in tasks if t["completed_t"] is not None]
    offs = [t["offered_t"] for t in tasks if t["offered_t"] is not None]
    st: Dict[str, int] = {}
    for rt in rts.values():
        for k, v in rt.alloc.stats.items():
            st[k] = st.get(k, 0) + int(v)
    msg = {}
    for e in allev:
        if e["kind"].startswith("alloc_"):
            msg[e["kind"]] = msg.get(e["kind"], 0) + 1
    calls = [c for c in (llm.calls if llm is not None and hasattr(llm, "calls") else []) if c.get("scenario") == sc.get("_tag")]
    delivered = [e for e in allev if e["kind"] == "delivered"]
    serve = next((t for t in op if t["kind"] == "serve_coffee"), None)
    return {"seed": sc["seed"], "fleet": sc["fleet"], "workload": sc.get("workload", "nominal"), "condition": condition, "robots": sc["robots"], "requests": sc["requests"],
            "evidence_class": "symbolic (privileged SymbolicWorld, discrete-event virtual time, in-memory EventLog)",
            "static_table": table if condition == "fixed" else None,
            "n_tasks": len(tasks), "n_completed": sum(t["status"] == "completed" for t in tasks),
            "n_operator": len(op), "n_operator_completed": sum(t["status"] == "completed" for t in op),
            "completion_rate": round(sum(t["status"] == "completed" for t in tasks) / len(tasks), 4) if tasks else None,
            "operator_completion_rate": round(sum(t["status"] == "completed" for t in op) / len(op), 4) if op else None,
            "serve_delivered": bool(delivered), "serve_delivered_t": round(delivered[0]["stamp"] - T0, 2) if delivered else None,
            "serve_latency_s": (round(delivered[0]["stamp"] - T0 - (serve["offered_t"] or 0), 2) if (delivered and serve) else None),
            "mean_latency_s": round(statistics.mean(lat), 2) if lat else None,
            "mean_operator_latency_s": round(statistics.mean(oplat), 2) if oplat else None,
            "mean_alloc_latency_s": round(statistics.mean(alat), 2) if alat else None,
            "makespan_s": round(max(comps) - min(offs), 2) if (comps and offs) else None,
            "end_t": round(sched.now - T0, 2),
            "conflicts": {"double_active_claims": double_active, "claim_refused": st.get("claim_refused", 0),
                          "contradictory_commits": contradictory, "commit_not_honoured": commit_not_honoured,
                          "multi_actor_tasks": sum(t["multi_actor"] for t in tasks), "stall_fallbacks": st.get("stalls", 0),
                          "commits_ignored": st.get("commits_ignored", 0), "disagreements": st.get("disagreements", 0)},
            "messages": {"alloc_total": sum(msg.values()), "by_kind": msg, "events_total": len(allev)},
            "llm": {"calls": st.get("llm_calls", 0), "errors": st.get("llm_errors", 0), "invalid": st.get("llm_invalid", 0),
                    "wall_s": round(sum(c.get("latency_s") or 0 for c in calls), 2),
                    "tokens": sum(((c.get("usage") or {}).get("total_tokens") or 0) for c in calls)},
            "assignment": {f"{t['kind']}": t["completed_by"] for t in tasks if t["completed_by"]},
            "assignment_list": [[t["kind"], t["completed_by"] or t["final_robot"], t["status"]] for t in tasks],
            "robot_busy_s": {r: round(sum(c["dur"] for c in b.calls), 1) for r, b in bodies.items()},
            "errors": errors, "wall_s": round(wall_s, 2), "tasks": tasks}


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="E5 allocation experiment (symbolic, virtual time)")
    ap.add_argument("--seeds", required=True, help="e.g. 1000-1029 or 0,1,2")
    ap.add_argument("--fleets", default="F3,F4"); ap.add_argument("--workloads", default="nominal,burst,dropout")
    ap.add_argument("--conditions", default="claim,fixed,discussion_det,negotiation_det")
    ap.add_argument("--out", required=True); ap.add_argument("--llm-log"); ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--llm-seed", type=int, default=1234); ap.add_argument("--horizon-s", type=float, default=1200.0)
    a = ap.parse_args(argv)
    s = a.seeds
    seeds = list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1)) if "-" in s else [int(x) for x in s.split(",")]
    llm = None
    if any(CONDITIONS[c][1] == "llm" for c in a.conditions.split(",")):
        from ..runtime.allocation import AllocLLM
        llm = AllocLLM(temperature=a.temperature, seed=a.llm_seed, log_path=a.llm_log)
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            d = json.loads(line); done.add((d["seed"], d["fleet"], d.get("workload", "nominal"), d["condition"]))
    for seed in seeds:
        for wl in a.workloads.split(","):
            for fl in a.fleets.split(","):
                for cond in a.conditions.split(","):
                    if (seed, fl, wl, cond) in done:
                        continue
                    sc = scenario(seed, fl, wl)
                    sc["_tag"] = f"{seed}:{fl}:{wl}:{cond}"
                    if llm is not None:
                        _tag_llm(llm, sc["_tag"])
                    try:
                        m = run_one(sc, cond, llm=llm, horizon_s=a.horizon_s)
                    except Exception as e:
                        m = {"seed": seed, "fleet": fl, "workload": wl, "condition": cond, "harness_error": f"{type(e).__name__}: {e}",
                             "tb": traceback.format_exc()[-2000:]}
                    with open(a.out, "a") as fh:
                        fh.write(json.dumps(m, default=str) + "\n")
                    print(json.dumps({k: m.get(k) for k in ("seed", "fleet", "workload", "condition", "operator_completion_rate",
                                                             "mean_operator_latency_s", "makespan_s", "harness_error")}), flush=True)


def _tag_llm(llm, tag):
    """Every LLM call record carries the scenario tag (for per-scenario wall time/tokens)."""
    orig = getattr(llm, "_orig_json", None) or llm.json
    llm._orig_json = orig

    def j(prompt, kind="", robot="", seed_offset=0):
        n = len(llm.calls)
        try:
            return orig(prompt, kind=kind, robot=robot, seed_offset=seed_offset)
        finally:
            for c in llm.calls[n:]:
                c["scenario"] = tag
    llm.json = j


if __name__ == "__main__":
    main()
