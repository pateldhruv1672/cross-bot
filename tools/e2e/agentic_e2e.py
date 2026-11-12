"""Agentic + memory end-to-end harness (workstream e2e, 2026-11-12). Pre-registration:
docs/evidence/agentic_e2e_20261112/PREREGISTRATION.md. Areas A-G; results JSON per area in the same directory.

Everything here runs on the symbolic world or labelled test fakes (privileged symbolic protocol evidence). Nothing is
physical success. Reuses the runtime test fixtures (tests/test_decentralized_runtime.py) so the bodies, bound
body_contract reports and clocks are exactly those the suite uses.

    python -m tools.e2e.agentic_e2e A --out docs/evidence/agentic_e2e_20261112/results
"""
from __future__ import annotations
import argparse, json, math, os, random, sys, time, traceback, uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "tests"))

import test_decentralized_runtime as R                                  # noqa: E402  (fixtures: Body, bind_report, Clock)
from crossbot.core.envpack import load_envpack                         # noqa: E402
from crossbot.core.resume import load_resumes                          # noqa: E402
from crossbot.core.world import SymbolicWorld                          # noqa: E402
from crossbot.memory.canvas import SharedCanvas                        # noqa: E402
from crossbot.memory.events import EventLog                            # noqa: E402
from crossbot.runtime.logclient import HandoverLog                     # noqa: E402
from crossbot.runtime.robot import RobotRuntime                        # noqa: E402
from crossbot.runtime.retrieval import RecentRetriever                 # noqa: E402
from crossbot.skills.catalog import load_catalog                       # noqa: E402
from crossbot.skills.registry import load_registry                     # noqa: E402
from crossbot.tasks import handover as H                               # noqa: E402

LOC = ("located_in", "on", "inside", "held_by", "sitting_at")
ROBOTS3 = ("go2", "g1", "xarm7_bimanual")
TERMINAL = {"completed", "failed", "cancelled", "expired", "rejected"}


class MeasuredBody(R.Body):
    """LABELLED TEST FAKE: the symbolic world presented as a non-privileged 'physics' adapter whose facts carry
    source=perception, a measurement stamp and provenance. Its sensor clock is mapped to unix time (monotonic), as the
    runtime contract requires of real adapters. It exists only to drive the deployment trust pipeline; its perception
    is symbolic ground truth."""
    BACKEND_KIND = "physics"
    PROV = "e2e fake sensor over SymbolicWorld (labelled test fake)"
    sensor_clock = "e2e_unix_monotonic"
    contract = {"backend": "e2e_measured_fake", "backend_kind": "physics", "privileged": False, "mode": "simulation",
                "purpose": "labelled e2e test fake (symbolic truth labelled perception)"}

    def now(self):
        t = max(time.time(), getattr(self, "_last_t", 0.0) + 1e-3)
        self._last_t = t
        return t

    def _label(self, obs, stamp=None):
        st = self.now() if stamp is None else stamp
        out = dict(obs)
        lab = lambda fs: [{**f, "source": "perception", "provenance": self.PROV, "stamp": st} for f in fs]
        out["facts"] = lab(obs.get("facts", []))
        if "seen_facts" in obs:
            out["seen_facts"] = lab(obs["seen_facts"])
        out.update(stamp=st, source="perception", provenance=self.PROV)
        return out

    def observe(self):
        return self._label(self.w.observe(self.r, delta=False))

    def observe_full(self):
        if self.freeze is not None:
            return self.freeze
        return self._label(self.w.observe(self.r, delta=False))

    def execute(self, step):
        out = super().execute(step)
        return self._label(out) if isinstance(out, dict) else out


class Recorder:
    """Map/observation instrumentation for area G: world changes and robot observations, in tick order."""
    def __init__(self, w):
        self.w, self.changes, self.obs, self.k = w, {}, [], 0
        orig = w.execute

        def execute(rid, step):
            before = self.truth()
            out = orig(rid, step)
            after = self.truth()
            self.k += 1
            for e in set(before) | set(after):
                if before.get(e) != after.get(e):
                    self.changes[e] = self.k
            return out
        w.execute = execute

    def truth(self):
        d: Dict[str, set] = {}
        for s, p, o in self.w.facts.f:
            if p in LOC:
                d.setdefault(s, set()).add((p, o if not isinstance(o, list) else tuple(o)))
        for r in self.w.R:
            x, y, _ = self.w.R[r]["pose"]
            d.setdefault(r, set()).add(("located_in", self.w.region_of((x, y)) or "unknown"))
        return d

    def saw(self, rid):
        self.k += 1
        self.obs.append((self.k, rid, {k for k in self.w.E if k not in self.w.R and self.w.visible(rid, k)} | {rid}))


class InstrMixin:
    """Class-level observation hook (never instance method replacement, which session binding rightly refuses)."""
    def observe(self):
        rec = getattr(self.w, "_e2e_rec", None)
        if rec is not None:
            rec.saw(self.r)
        return super().observe()

    def observe_full(self):
        rec = getattr(self.w, "_e2e_rec", None)
        if rec is not None:
            rec.saw(self.r)
        return super().observe_full()


_INSTR: Dict[type, type] = {}


def instrumented(cls):
    if cls not in _INSTR:
        _INSTR[cls] = type("Instr" + cls.__name__, (InstrMixin, cls), {"BACKEND_KIND": cls.BACKEND_KIND, "contract": cls.contract})
    return _INSTR[cls]


def map_check(rec, g):
    """Contradictory, stale-observed and stale-unobserved entries of memory graph g vs world truth."""
    truth = rec.truth()
    ents = set(truth) | {f.subject for f in g.facts.values() if f.predicate in LOC and f.valid_to is None}
    out = {"contradictory": [], "stale_observed": [], "stale_unobserved": [], "missing_observed": [], "checked": 0}
    for e in sorted(ents):
        cur = [(f.predicate, f.obj if not isinstance(f.obj, list) else tuple(f.obj)) for f in g.facts.values()
               if f.subject == e and f.predicate in LOC and f.valid_to is None]
        out["checked"] += 1
        if len(cur) > 1:
            out["contradictory"].append({"entity": e, "current": cur})
        t = truth.get(e, set())
        if not cur:
            if t and e in rec.w.E and any(e in vis for _, _, vis in rec.obs):
                out["missing_observed"].append({"entity": e, "truth": sorted(map(str, t))})
            continue
        if set(cur) != t:
            ch = rec.changes.get(e, 0)
            seen_after = [rid for k, rid, vis in rec.obs if k > ch and e in vis]
            rec_ = {"entity": e, "memory": sorted(map(str, cur)), "truth": sorted(map(str, t)), "changed_at": ch,
                    "observed_after_change_by": sorted(set(seen_after))}
            (out["stale_observed"] if seen_after else out["stale_unobserved"]).append(rec_)
    return out


def make_fleet(tmp, robots=ROBOTS3, mode="privileged_evaluation", body_cls=None, store=None, ns=None, llm=None,
               fallback=None, recorder=True, retriever=RecentRetriever, pack=None, per_robot_canvas=True):
    pack = pack or load_envpack("coffee_lab").model_copy(deep=True)
    cat, res = load_catalog(), load_resumes()
    reg = load_registry(pack.registry)
    w = SymbolicWorld(pack, res, cat, reg)
    clock = R.Clock()
    val = lambda kind, p, refs: ("; ".join(H.validate_payload(pack, p, known=refs)) or None) if p.get("schema") else None
    ev = EventLog(store, ns or "t", clock=clock, validator=val) if store is None else EventLog(store, ns, validator=val)
    log = HandoverLog(ev)
    canvas = SharedCanvas(store, ns) if store is not None else SharedCanvas()
    canvases = {r: (SharedCanvas(store, ns) if (store is not None and per_robot_canvas) else canvas) for r in robots}
    bc = body_cls or (R.Body if mode == "privileged_evaluation" else MeasuredBody)
    rec = Recorder(w) if recorder else None
    if rec:
        w._e2e_rec = rec
        bc = instrumented(bc)
    bodies = {r: bc(w, r) for r in robots}
    for r, b in bodies.items():
        b.contract = {**bc.contract, "body_contract": R.bind_report(b)}
    llms = llm if isinstance(llm, dict) else {r: llm for r in robots}
    rts = {r: RobotRuntime(r, pack, log, canvases[r], bodies[r], state_dir=Path(tmp) / "state", retriever_factory=retriever, claim_jitter_s=0,
                           execution_mode=mode, llm=llms.get(r), fallback=(fallback or {}).get(r) if isinstance(fallback, dict) else fallback)
           for r in robots}
    for rt in rts.values():
        rt.start()
    return type("F", (), dict(pack=pack, w=w, log=log, ev=ev, canvas=canvas, rts=rts, bodies=bodies, clock=clock, dir=Path(tmp),
                              cat=cat, reg=reg, res=res, rec=rec, store=store, ns=ns))


def close(f):
    for rt in f.rts.values():
        try:
            rt.actuator.close()
        except Exception:
            pass


def spin(f, until, n=80, rng=None, after_tick=None):
    for i in range(n):
        order = list(f.rts)
        if rng is not None:
            rng.shuffle(order)
        for r in order:
            f.rts[r].tick()
            if after_tick:
                after_tick(f, r, i)
        if until():
            return i + 1
    return None


def request(f, kind="serve_coffee", params=None, producer="operator", recipient=None, tag="e2e"):
    pl = H.make_payload(f.pack, kind, params or {})
    tid = H.task_id_for(producer, kind, pl["params"], tag)
    f.log.offer(tid, kind, producer, payload=pl, required_capabilities=pl["required_skills"], refs=pl["refs"],
                event_id=f"{tid}:offer", recipient=recipient)
    return tid


def events(f):
    return f.log.poll_all(0, 5000)


def ownership(f):
    """Per task: claimants, actors, double claims, orphan, final status."""
    out = []
    for t in f.log.tasks():
        hist = f.log.history(t["task_id"])
        holder, doubles, claimants = None, 0, []
        for e in hist:
            k, p = e.get("kind"), e.get("producer")
            if k == "claim":
                if holder not in (None, p):
                    doubles += 1
                holder = p; claimants.append(p)
            elif k in ("release", "lease_expired", "reject", "complete", "fail", "expire", "cancel"):
                holder = None
        actors = sorted({e.get("producer") for e in hist if e.get("kind") in ("accept", "progress", "complete", "fail")})
        out.append({"task": t["task_id"], "kind": (t.get("payload") or {}).get("kind") or t.get("task_kind"), "status": t["status"],
                    "claimed_by": t.get("claimed_by"), "claimants": claimants, "actors": actors, "double_claims": doubles,
                    "orphan": t["status"] in ("claimed", "accepted", "in_progress"),
                    "reasons": [(e.get("kind"), e.get("producer"), (e.get("reason") or "")[:300]) for e in hist
                                if e.get("kind") in ("fail", "reject", "release", "lease_expired")],
                    "one_owner": len(set(actors)) <= 1 and (not actors or actors[0] == t.get("claimed_by") or t["status"] in ("offered", "rejected"))})
    return out


def dump(out_dir, name, obj):
    p = Path(out_dir); p.mkdir(parents=True, exist_ok=True)
    (p / f"{name}.json").write_text(json.dumps(obj, indent=1, default=str))
    return p / f"{name}.json"



# ============================================================================================ A + G
def run_chain(tmp, seed, mode="privileged_evaluation", requests=(("serve_coffee", {}),), n=120, store=None, ns=None, llm=None,
              body_cls=None, done=None):
    rng = random.Random(seed)
    f = make_fleet(tmp, mode=mode, store=store, ns=ns, llm=llm, body_cls=body_cls)
    gmaps = []

    def after(f_, r, i):
        if f_.store is not None:
            f_.canvas.g.reload()                            # an observer's fresh mirror of the shared store
        m = map_check(f_.rec, f_.canvas.g)
        gmaps.append({"round": i, "robot": r, "contradictory": len(m["contradictory"]), "stale_observed": len(m["stale_observed"]),
                      "stale_unobserved": len(m["stale_unobserved"]), "missing_observed": len(m["missing_observed"]),
                      "examples": {k: m[k][:3] for k in ("contradictory", "stale_observed") if m[k]}})
    tids = [request(f, k, p, tag=f"e2e-{seed}-{j}") for j, (k, p) in enumerate(requests)]
    done = done or (lambda: sum(1 for e in events(f) if e["kind"] == "delivered") >= len(requests)
                    or all(f.log.get(t)["status"] in TERMINAL for t in tids) and not [x for x in f.log.tasks() if x["status"] not in TERMINAL])
    t0 = time.time()
    rounds = spin(f, done, n=n, rng=rng, after_tick=after)
    wall = time.time() - t0
    own = ownership(f)
    if store is not None:
        f.canvas.g.reload()
    final_map = map_check(f.rec, f.canvas.g)
    mirror = None
    if store is not None:
        from crossbot.memory.graph import MemoryGraph
        g2 = MemoryGraph(store, ns)
        cur = lambda g: sorted((x.subject, x.predicate, json.dumps(x.obj, default=str)) for x in g.facts.values() if x.valid_to is None)
        a, b = cur(f.canvas.g), cur(g2)
        mirror = {"mirror_current": len(a), "reloaded_current": len(b), "only_mirror": sorted(set(a) - set(b))[:10],
                  "only_store": sorted(set(b) - set(a))[:10], "mismatch": len(set(a) ^ set(b))}
    evs = events(f)
    res = {"seed": seed, "mode": mode, "rounds": rounds, "wall_s": round(wall, 2), "delivered": sum(1 for e in evs if e["kind"] == "delivered"),
           "requests": len(requests), "tasks": own, "body_calls": {r: list(b.calls) for r, b in f.bodies.items()},
           "operator_transitions": [e["kind"] for e in evs if e.get("producer") == "operator"],
           "map_per_tick_max": {k: max([x[k] for x in gmaps] or [0]) for k in ("contradictory", "stale_observed", "stale_unobserved", "missing_observed")},
           "map_ticks": len(gmaps), "map_first_bad": next((x for x in gmaps if x["contradictory"] or x["stale_observed"]), None),
           "map_final": {k: (v if isinstance(v, int) else v[:8]) for k, v in final_map.items()}, "mirror_vs_store": mirror,
           "journal_kinds": {r: _journal_kinds(rt) for r, rt in f.rts.items()}}
    close(f)
    return res, f


def _journal_kinds(rt):
    out: Dict[str, int] = {}
    if os.path.exists(rt.journal):
        for line in open(rt.journal):
            k = json.loads(line).get("kind"); out[k] = out.get(k, 0) + 1
    return out


def area_A(out, tmp, store=None):
    res: Dict[str, Any] = {"area": "A", "evidence": "privileged symbolic protocol runs (SymbolicWorld), pinned agents"}
    # A1
    a1 = []
    for seed in range(5):
        r, _ = run_chain(Path(tmp) / f"a1_{seed}", seed)
        a1.append(r)
    exp = {"serve_coffee": "xarm7_bimanual", "deliver_tray": "g1", "locate_person": "go2"}
    res["A1"] = {"runs": a1, "delivered": sum(1 for r in a1 if r["delivered"] >= 1), "n": len(a1),
                 "tasks": sum(len(r["tasks"]) for r in a1), "one_owner": sum(t["one_owner"] for r in a1 for t in r["tasks"]),
                 "double_claims": sum(t["double_claims"] for r in a1 for t in r["tasks"]), "orphans": sum(t["orphan"] for r in a1 for t in r["tasks"]),
                 "wrong_owner": [t for r in a1 for t in r["tasks"] if t["kind"] in exp and t["claimed_by"] not in (None, exp[t["kind"]])]}
    # A2: three simultaneous requests
    a2 = []
    reqs = tuple(("serve_coffee", {"cup": f"mug_{i}", "person": f"guest_{i}"}) for i in (1, 2, 3))
    for seed in range(3):
        r, _ = run_chain(Path(tmp) / f"a2_{seed}", 100 + seed, requests=reqs, n=200)
        a2.append(r)
    res["A2"] = {"runs": a2, "status_counts": [_counts([t["status"] for t in r["tasks"]]) for r in a2],
                 "one_owner": sum(t["one_owner"] for r in a2 for t in r["tasks"]), "tasks": sum(len(r["tasks"]) for r in a2),
                 "double_claims": sum(t["double_claims"] for r in a2 for t in r["tasks"]), "orphans": sum(t["orphan"] for r in a2 for t in r["tasks"]),
                 "delivered": [r["delivered"] for r in a2]}
    res["A3"] = area_A3(Path(tmp) / "a3")
    res["A4"] = {"non_idempotent_pick": area_A4(Path(tmp) / "a4p", "pick"),
                 "idempotent_navigate": area_A4(Path(tmp) / "a4n", "navigate_to")}
    res["G_positive_control"] = map_positive_control(Path(tmp) / "gpc")
    if store is not None:
        res["A5"] = area_A5(store)
        res["A6"] = area_A6(Path(tmp) / "a6")
    return res


def area_A6(tmp, runs=2):
    """Three robot OS processes via crossbot.runtime.harness on the disposable store (privileged symbolic protocol)."""
    import subprocess
    envf = os.environ["CROSSBOT_NEO4J_TEST_ENV"]
    assert ":7701" in open(envf).read(), "A6 must use the disposable e2e container"
    env = {k: v for k, v in os.environ.items() if not k.startswith("NEO4J_")}
    env.update(CROSSBOT_NEO4J_ENV=envf, PYTHONHASHSEED="0"); env.pop("PYTHONPATH", None)
    out = []
    for i in range(runs):
        od = Path(tmp) / f"run{i}"
        t0 = time.time()
        p = subprocess.run([sys.executable, "-m", "crossbot.runtime.harness", "--out", str(od), "--timeout", "240"], cwd=REPO, env=env,
                           capture_output=True, text=True, timeout=600)
        rep = json.loads((od / "report.json").read_text()) if (od / "report.json").exists() else None
        if rep is None:
            out.append({"run": i, "rc": p.returncode, "stderr": p.stderr[-800:]}); continue
        per = []
        for t in rep["tasks"]:
            evs = [e for e in rep["timeline"] if e.get("task_id") == t.get("task_id")]
            claimants = [e.get("producer") for e in evs if e.get("kind") == "claim"]
            actors = sorted({e.get("producer") for e in evs if e.get("kind") in ("accept", "progress", "complete", "fail")})
            per.append({"task": t.get("task_id"), "kind": (t.get("payload") or {}).get("kind"), "status": t.get("status"), "claimed_by": t.get("claimed_by"),
                        "claimants": claimants, "actors": actors, "one_owner": len(actors) <= 1})
        out.append({"run": i, "rc": p.returncode, "wall_s": round(time.time() - t0, 1), "delivered": bool(rep.get("done_event")),
                    "harness_transitions_other_than_offer": len(rep.get("harness_transitions_other_than_offer") or []),
                    "world_calls_by_robot": rep.get("world_calls_by_robot"), "tasks": per, "namespace": rep.get("namespace"),
                    "ground_truth": rep.get("privileged_evaluation_ground_truth")})
    return {"runs": out, "delivered": sum(1 for r in out if r.get("delivered")), "n": runs,
            "one_owner": sum(t["one_owner"] for r in out for t in r.get("tasks", [])), "tasks": sum(len(r.get("tasks", [])) for r in out)}


def _counts(xs):
    d: Dict[str, int] = {}
    for x in xs:
        d[x] = d.get(x, 0) + 1
    return d


def area_A3(tmp):
    out = {}
    # (a) go2-only fleet
    f = make_fleet(tmp / "a", robots=("go2",))
    t1 = request(f, "serve_coffee"); 
    pl = H.make_payload(f.pack, "deliver_tray", {"cup": "mug_1", "person": "guest_1"})
    f.log.offer("dt-a3", "deliver_tray", "operator", payload=pl, required_capabilities=pl["required_skills"], refs=pl["refs"], event_id="dt-a3:offer")
    spin(f, lambda: False, n=10)
    out["a_go2_only"] = {"claims_by_go2": sum(1 for e in events(f) if e["kind"] == "claim" and e["producer"] == "go2"),
                         "status": {t: f.log.get(t)["status"] for t in (t1, "dt-a3")}, "go2_calls": f.bodies["go2"].calls}
    close(f)
    # (b) recipient-addressed to an incapable robot
    f = make_fleet(tmp / "b")
    tb = request(f, "serve_coffee", recipient="go2", tag="a3b")
    spin(f, lambda: False, n=10)
    out["b_recipient_go2"] = {"claims": [e["producer"] for e in f.log.history(tb) if e["kind"] == "claim"], "status": f.log.get(tb)["status"]}
    # (c) direct claim lacking a required skill
    tc = request(f, "serve_coffee", params={"cup": "mug_2", "person": "guest_2"}, tag="a3c")
    try:
        r = f.log.log.claim(tc, "go2", f.rts["go2"].caps, 60)
        out["c_direct_claim"] = {"refused": False, "result": r}
    except Exception as e:
        out["c_direct_claim"] = {"refused": True, "error": f"{type(e).__name__}: {e}"[:300]}
    # (d) offer referencing an unknown entity
    try:
        request(f, "serve_coffee", params={"cup": "mug_99", "person": "guest_1"}, tag="a3d")
        out["d_unknown_entity"] = {"refused": False}
    except Exception as e:
        out["d_unknown_entity"] = {"refused": True, "error": f"{type(e).__name__}: {e}"[:300]}
    close(f)
    out["incapable_claims"] = out["a_go2_only"]["claims_by_go2"] + sum(1 for p in out["b_recipient_go2"]["claims"] if p == "go2") + \
        (0 if out["c_direct_claim"]["refused"] else 1)
    return out


def area_A4(tmp, crash_on="pick"):
    """g1 claims deliver_tray, executes >=1 actuating step, dies; lease expires; a restarted g1 (fresh state) claims."""
    f = make_fleet(tmp, robots=("xarm7_bimanual", "g1", "go2"))
    request(f, "serve_coffee", tag="a4")
    for _ in range(60):                                     # only the coffee cell (and go2) tick until the tray is offered
        for r in ("xarm7_bimanual", "go2"):
            f.rts[r].tick()
        if any(t["status"] == "offered" and (t.get("payload") or {}).get("kind") == "deliver_tray" for t in f.log.tasks()):
            break
    dt = next(t for t in f.log.tasks() if (t.get("payload") or {}).get("kind") == "deliver_tray")
    g1 = f.rts["g1"]
    died = {}
    f.bodies["g1"].crash_after = crash_on                    # fixture hook: the process dies right after this command
    try:
        for _ in range(10):
            g1.tick()
    except R.Crash as e:
        died["err"] = str(e)
    before = f.log.get(dt["task_id"])
    g1.actuator.close()
    f.clock.t += 10_000                                      # store clock passes the lease
    f.log.log.sweep() if hasattr(f.log.log, "sweep") else None
    after_exp = f.log.get(dt["task_id"])
    calls_before = list(f.bodies["g1"].calls)
    g1b = RobotRuntime("g1", f.pack, f.log, f.canvas, f.bodies["g1"], state_dir=tmp / "fresh", retriever_factory=RecentRetriever,
                       claim_jitter_s=0, execution_mode="privileged_evaluation")
    g1b.start(); f.rts["g1"] = g1b
    for _ in range(5):
        g1b.tick()
    hist = f.log.history(dt["task_id"])
    out = {"crash_on": crash_on, "died_after_steps": died, "status_before_expiry": before["status"], "status_after_expiry": after_exp["status"],
           "final_status": f.log.get(dt["task_id"])["status"], "commands_by_new_claimant": f.bodies["g1"].calls[len(calls_before):],
           "takeover_journal": [k for k in _journal_kinds(g1b) if k.startswith("takeover") or k in ("rejected",)],
           "events": [(e["kind"], e.get("producer"), (e.get("reason") or "")[:120]) for e in hist],
           "orphans": sum(t["orphan"] for t in ownership(f))}
    close(f)
    return out


def area_A5(store, n_tasks=20, n_threads=6):
    import threading
    ns = f"test:e2e:a5:{uuid.uuid4().hex[:6]}"
    log = EventLog(store, ns)
    for i in range(n_tasks):
        log.offer(f"a5-{i}", "probe", "operator", required_capabilities=["survey"])
    wins: Dict[str, List[str]] = {}
    lock = threading.Lock()

    def worker(j):
        for i in range(n_tasks):
            try:
                r = log.claim(f"a5-{i}", f"agent{j}", ["survey"], 60)
                if r.get("accepted", True) and (r.get("token") or (r.get("task") or {}).get("claim_token")) and not r.get("reason"):
                    with lock:
                        wins.setdefault(f"a5-{i}", []).append(f"agent{j}")
            except Exception:
                pass
    ths = [threading.Thread(target=worker, args=(j,)) for j in range(n_threads)]
    [t.start() for t in ths]; [t.join() for t in ths]
    holders = {f"a5-{i}": (log.get(f"a5-{i}") or {}).get("claimed_by") for i in range(n_tasks)}
    out = {"ns": ns, "tasks": n_tasks, "threads": n_threads, "winners_per_task": {k: v for k, v in wins.items()},
           "exactly_one": sum(1 for i in range(n_tasks) if len(wins.get(f"a5-{i}", [])) == 1 and holders[f"a5-{i}"] == wins[f"a5-{i}"][0]),
           "duplicates": sum(1 for v in wins.values() if len(v) > 1)}
    try:
        store.wipe_namespace(ns)
    except Exception as e:
        out["wipe"] = str(e)
    return out


def map_positive_control(tmp):
    """map_check must flag an injected contradictory and an injected stale-observed entry (else G's zeros mean nothing)."""
    r, f = run_chain(tmp, 7)
    g = f.canvas.g
    t = max(x.valid_from for x in g.facts.values()) + 1
    base = map_check(f.rec, g)
    g.assert_fact("mug_2", "on", "table_c", t, observer="go2", source="perception")      # wrong place, mug_2 visible to xarm
    s1 = map_check(f.rec, g)
    g.assert_fact("mug_3", "held_by", "g1", t + 1, observer="go2", source="perception")
    g.facts[next(fid for fid, x in g.facts.items() if x.subject == "mug_3" and x.predicate == "on" and x.valid_to is not None
                 and x.superseded_by)].valid_to = None if False else g.facts[next(fid for fid, x in g.facts.items()
                 if x.subject == "mug_3" and x.predicate == "on")].valid_to
    for fid, x in list(g.facts.items()):                    # force a second current location fact (bypassing decide_assert)
        if x.subject == "mug_3" and x.predicate == "on":
            x.valid_to = None
    s2 = map_check(f.rec, g)
    return {"base": {k: len(v) if isinstance(v, list) else v for k, v in base.items()},
            "after_wrong_place": {k: len(v) if isinstance(v, list) else v for k, v in s1.items()},
            "after_forced_double": {k: len(v) if isinstance(v, list) else v for k, v in s2.items()},
            "detects_stale": len(s1["stale_observed"]) > len(base["stale_observed"]),
            "detects_contradiction": len(s2["contradictory"]) > len(base["contradictory"])}



# ============================================================================================ B
DEPLOY_OK = {"perception", "interaction", "affordance"}


def area_B(out, tmp, store=None):
    if store is None:
        raise SystemExit("area B needs --neo4j (per-robot mirrors over the disposable store)")
    from crossbot.memory.filters import MemoryFilter
    res: Dict[str, Any] = {"area": "B", "evidence": "Neo4j :7701 namespaces test:e2e:b*, deployment filter, labelled MeasuredBody fakes"}
    ns = f"test:e2e:b1:{uuid.uuid4().hex[:6]}"
    f = make_fleet(Path(tmp) / "b1", robots=("g1", "go2", "xarm7_bimanual"), mode="deployment", store=store, ns=ns, recorder=False)
    prod = SharedCanvas(store, ns)                                  # producer's own mirror (another robot process)
    cons = f.rts["g1"]
    t0 = time.time()
    trusted = [("mug_1", "on", "xarm_station", "xarm7_bimanual", "perception"), ("mug_2", "held_by", "xarm7_bimanual", "xarm7_bimanual", "interaction"),
               ("guest_1", "sitting_at", "table_a", "go2", "perception"), ("guest_2", "sitting_at", "table_a", "go2", "perception"),
               ("guest_3", "sitting_at", "table_b", "go2", "perception"), ("tray", "on", "xarm_station", "xarm7_bimanual", "perception"),
               ("go2", "located_in", "entrance", "go2", "perception"), ("xarm7_bimanual", "located_in", "coffee_station", "xarm7_bimanual", "perception"),
               ("mug_3", "on", "xarm_station", "xarm7_bimanual", "perception"), ("side_door", "open_state", "closed", "go2", "perception"),
               ("storage_door", "locked", True, "go2", "perception"), ("table_c", "occupied_by", "visitor_1", "go2", "perception")]
    for k, (s, p, o, obs, src) in enumerate(trusted):
        prod.g.assert_fact(s, p, o, t0 + 0.01 * k, observer=obs, source=src, evidence=[f"e2e:b1:{k}"])
    prod.g.assert_fact("tray", "pickable", True, t0 + 0.2, observer="g1", source="affordance", scope="body", body="g1",
                       capability_context={"payload_kg": 2.0}, evidence=["e2e:b1:aff"])
    trusted.append(("tray", "pickable", True, "g1", "affordance"))
    t_write = time.time()
    cons.refresh()
    t_vis = time.time() - t_write
    v = cons.mem()
    vis = []
    for s, p, o, obs, src in trusted:
        cur = v.current(s, p, scope="body", body="g1") if p == "pickable" else v.current(s, p)
        vis.append({"fact": [s, p, o], "visible": cur is not None and cur.obj == o, "observer_ok": bool(cur and cur.observer == obs),
                    "source_ok": bool(cur and cur.source == src)})
    res["B1"] = {"n": len(vis), "visible": sum(x["visible"] for x in vis), "observer_ok": sum(x["observer_ok"] for x in vis),
                 "source_ok": sum(x["source_ok"] for x in vis), "refresh_s": round(t_vis, 3), "facts": vis}
    # B2: untrusted writes on new subjects and over trusted ones
    t1 = time.time()
    untrusted = ["privileged_sim", "layout", "unknown", None, "promotion", "user"]
    leaks, closed = [], []
    for k, src in enumerate(untrusted):
        prod.g.assert_fact(f"visitor_1", "sitting_at", f"table_{'abc'[k % 3]}", t1 + 0.01 * k, observer="go2", source=src)      # new subject
        prod.g.assert_fact("guest_1", "sitting_at", "table_c", t1 + 0.1 + 0.01 * k, observer="go2", source=src)              # over trusted
        prod.g.assert_fact("mug_1", "held_by", "g1", t1 + 0.2 + 0.01 * k, observer="g1", source=src)                          # location group
    cons.refresh(); v = cons.mem()
    for fct in v.facts.values():
        if fct.source not in DEPLOY_OK:
            leaks.append([fct.subject, fct.predicate, fct.obj, fct.source])
    for s, p, o, obs, src in trusted:                                           # the trusted fact itself must stay open
        mine = [x for x in cons.canvas.g.facts.values() if x.subject == s and x.predicate == p and x.obj == o and x.source == src]
        if not mine or all(x.valid_to is not None for x in mine):
            closed.append({"fact": [s, p, o], "records": [[x.valid_from, x.valid_to, x.superseded_by] for x in mine]})
    res["B2"] = {"untrusted_sources": [str(x) for x in untrusted], "writes": 3 * len(untrusted), "deployment_view_leaks": leaks,
                 "trusted_closed_or_replaced": closed,
                 "guest_1_current_in_view": (lambda c: c and [c.obj, c.source])(v.current("guest_1", "sitting_at")),
                 "mug_1_blocking_graph_location": [[x.predicate, x.obj, x.source] for x in cons.canvas.g.facts.values()
                                                   if x.subject == "mug_1" and x.valid_to is None and x.predicate in LOC]}
    # B3 timing
    t2 = time.time()
    prod.g.assert_fact("guest_3", "sitting_at", "table_c", t2 + 3.0, observer="go2", source="perception", evidence=["e2e:b3:future"])
    cons.refresh(); v = cons.mem()
    fut_before = (lambda c: c and c.obj)(v.current("guest_3", "sitting_at"))
    time.sleep(3.2)
    cons.refresh(); v = cons.mem()
    fut_after = (lambda c: c and c.obj)(v.current("guest_3", "sitting_at"))
    prod.g.assert_fact("mug_3", "on", "table_b", t0 - 30, observer="xarm7_bimanual", source="perception", evidence=["e2e:b3:late"])
    cons.refresh()
    late = [[x.obj, x.valid_from, x.valid_to] for x in cons.canvas.g.facts.values() if x.subject == "mug_3" and x.predicate == "on"]
    res["B3"] = {"future_fact_visible_before_its_time": fut_before == "table_c", "future_fact_visible_after": fut_after == "table_c",
                 "late_fact_records": late, "late_fact_current": (lambda c: c and c.obj)(cons.mem().current("mug_3", "on")),
                 "late_stored_closed": any(o == "table_b" and vt is not None for o, vf, vt in late)}
    res["B3_stale"] = area_B3_stale(Path(tmp) / "b3s", store)
    close(f)
    # B4 deployment chain with measured fakes (per-robot mirrors over Neo4j)
    b4 = []
    for seed in range(3):
        ns4 = f"test:e2e:b4:{seed}:{uuid.uuid4().hex[:6]}"
        r, f4 = run_chain(Path(tmp) / f"b4_{seed}", 200 + seed, mode="deployment", store=store, ns=ns4, n=60)
        r["evidence_sources"] = _evidence_sources(f4)
        b4.append(r)
    res["B4"] = {"runs": b4, "delivered": sum(1 for r in b4 if r["delivered"]), "n": len(b4),
                 "evidence_untrusted": sum(len(r["evidence_sources"]["untrusted"]) for r in b4)}
    # B5
    try:
        make_fleet(Path(tmp) / "b5", robots=("g1",), mode="deployment", body_cls=R.Body, store=store, ns=f"test:e2e:b5:{uuid.uuid4().hex[:6]}")
        res["B5"] = {"refused": False}
    except ValueError as e:
        res["B5"] = {"refused": True, "error": str(e)[:200]}
    return res


def _evidence_sources(f):
    g = next(iter(f.rts.values())).canvas.g
    g.reload()
    ids, srcs, untrusted = [], {}, []
    for t in f.log.tasks():
        for e in f.log.history(t["task_id"]):
            if e.get("kind") == "accept":
                for c in (e.get("payload") or {}).get("preconditions_checked", []):
                    ids += list(c.get("fact_ids") or [])
            if e.get("kind") == "complete":
                ids += list(e.get("evidence") or [])
    for fid in ids:
        x = g.facts.get(fid)
        s = x.source if x else "missing"
        srcs[s] = srcs.get(s, 0) + 1
        if s not in DEPLOY_OK:
            untrusted.append([fid, s])
    return {"n": len(ids), "by_source": srcs, "untrusted": untrusted}


def area_B3_stale(tmp, store):
    """deliver_tray with a guest seat observed > 60 s ago: release + locate_person request, no accept."""
    ns = f"test:e2e:b3s:{uuid.uuid4().hex[:6]}"
    f = make_fleet(tmp, robots=("g1",), mode="deployment", store=store, ns=ns, recorder=False)
    prod = SharedCanvas(store, ns)
    t = time.time()
    prod.g.assert_fact("mug_1", "on", "tray", t - 1, observer="xarm7_bimanual", source="perception")
    prod.g.assert_fact("mug_1", "contents", "coffee", t - 1, observer="xarm7_bimanual", source="perception")
    prod.g.assert_fact("guest_1", "sitting_at", "table_a", t - 120, observer="go2", source="perception")
    f.rts["g1"].refresh()
    pl = H.make_payload(f.pack, "deliver_tray", {"cup": "mug_1", "person": "guest_1"})
    f.log.offer("b3s-dt", "deliver_tray", "xarm7_bimanual", payload=pl, required_capabilities=pl["required_skills"], refs=pl["refs"], event_id="b3s-dt:offer")
    for _ in range(3):
        f.rts["g1"].tick()
    hist = [(e["kind"], e.get("producer"), (e.get("reason") or "")[:160]) for e in f.log.history("b3s-dt")]
    loc = [t_ for t_ in f.log.tasks() if (t_.get("payload") or {}).get("kind") == "locate_person"]
    close(f)
    return {"history": hist, "accepted": any(k == "accept" for k, _, _ in hist), "released_stale": any(k == "release" and "stale" in r for k, _, r in hist),
            "locate_person_offered": len(loc), "g1_calls": f.bodies["g1"].calls}



# ============================================================================================ C
def area_C(out, tmp, store=None):
    if store is None:
        raise SystemExit("area C needs --neo4j")
    from crossbot.memory.filters import MemoryFilter
    from crossbot.memory.graph import MemoryGraph
    from crossbot.memory.view import filtered_view
    from crossbot.retrieval import REGISTRY
    from crossbot.retrieval.graphrag import GraphRAGRetriever
    rng = random.Random(11)
    ns = f"test:e2e:retr:{uuid.uuid4().hex[:6]}"
    r, f = run_chain(Path(tmp) / "c_base", 300, mode="deployment", store=store, ns=ns, n=60)
    prod = SharedCanvas(store, ns)
    t_now = time.time()
    movable = ["mug_1", "mug_2", "mug_3", "tray", "guest_1", "guest_2", "guest_3", "visitor_1"]
    spots = ["table_a", "table_b", "table_c", "xarm_station", "handover_spot", "sofa", "coffee_machine"]
    robots = ["go2", "g1", "xarm7_bimanual"]
    # labelled noise: older superseded locations (trusted, various observers) and untrusted alternatives
    noise = 0
    for e in movable:
        pred = "sitting_at" if e.startswith(("guest", "visitor")) else "on"
        for j in range(6):
            prod.g.assert_fact(e, pred, rng.choice(spots), t_now - 3600 + 300 * j + rng.random(), observer=rng.choice(robots), source="perception",
                               evidence=[f"e2e:c:hist:{e}:{j}"]); noise += 1
        for src in ("layout", "privileged_sim", "unknown"):
            prod.g.assert_fact(e, pred, rng.choice(spots), t_now - 10 + rng.random(), observer=rng.choice(robots), source=src); noise += 1
    for j in range(60):                                          # unrelated recent facts (what RecentRetriever favours)
        prod.g.assert_fact(rng.choice(robots), "at_position", [round(rng.random() * 10, 2), round(rng.random() * 12, 2), 0.0],
                           t_now - 5 + j * 0.05, observer=rng.choice(robots), source="perception"); noise += 1
    g = MemoryGraph(store, ns)                                   # fresh reload of the stored memory
    now = time.time() + 1
    dep = MemoryFilter.deployment()

    def gold(e, flt, t_ref=None):
        out_ = []
        for x in g.facts.values():
            if x.subject != e or x.predicate not in LOC or not flt.accepts_evidence(x):
                continue
            tt = t_ref if t_ref is not None else now
            if x.valid_from <= tt and (x.valid_to is None or tt < x.valid_to):
                out_.append(x.id)
        return set(out_)

    queries = []
    for e in movable + ["go2", "g1", "xarm7_bimanual"]:
        if e not in g.entities:
            continue
        lab = g.entities[e].label or e
        q = f"where is {lab} now" if not e.startswith(("guest", "visitor")) else f"where is {lab} sitting"
        etype = g.entities[e].type
        gd = gold(e, dep)
        obs = sorted({g.facts[i].observer for i in gd}) if gd else []
        other = [x for x in robots if x not in obs]
        queries.append(("deployment", e, q, dep, gd, None))
        if obs:
            fr = MemoryFilter.deployment().__class__(**{**dep.__dict__, "robots": tuple(obs)})
            queries.append(("robot_observer", e, q, fr, gold(e, fr), None))
        if other:
            fo = MemoryFilter.deployment().__class__(**{**dep.__dict__, "robots": (other[0],)})
            queries.append(("robot_other", e, q, fo, gold(e, fo), None))
        ft = MemoryFilter.deployment().__class__(**{**dep.__dict__, "entity_types": (etype,)})
        queries.append(("entity_type", e, q, ft, gold(e, ft), None))
        fw = MemoryFilter.deployment().__class__(**{**dep.__dict__, "t_from": t_now - 120, "t_to": now})
        queries.append(("time_window_120s", e, q, fw, gold(e, fw), None))
        tas = t_now - 3600 + 300 * 3 + 150
        fa = MemoryFilter.deployment().__class__(**{**dep.__dict__, "as_of": tas})
        queries.append(("as_of_past", e, f"where was {lab} before", fa, gold(e, fa, tas), tas))
        fs = MemoryFilter(sources=("layout",))
        queries.append(("source_layout_only", e, q, fs, gold(e, fs), None))

    def ent_type_ok(x, flt):
        return flt.entity_types is None or (x.subject in g.entities and g.entities[x.subject].type in flt.entity_types)

    def evaluate(name, search):
        rows, lat = [], []
        for kind, e, q, flt, gd, tref in queries:
            t0 = time.time()
            try:
                hits = search(q, flt, tref)
                err = None
            except Exception as ex:
                hits, err = [], f"{type(ex).__name__}: {ex}"[:200]
            lat.append((time.time() - t0) * 1000)
            ids = [h for h in hits]
            viol = [i for i in ids if i in g.facts and not (flt.accepts_evidence(g.facts[i]) and ent_type_ok(g.facts[i], flt))]
            row = {"kind": kind, "entity": e, "gold": len(gd), "returned": len(ids), "violations": len(viol), "error": err}
            for k in (1, 5, 10, 15):
                top = ids[:k]
                inter = len(set(top) & gd)
                row[f"r@{k}"] = (inter / len(gd)) if gd else None
                row[f"p@{k}"] = (inter / len(top)) if top else (None if gd else 1.0)
            rows.append(row)
        lat_s = sorted(lat)
        agg = {"n": len(rows), "violations": sum(r_["violations"] for r_ in rows), "errors": sum(1 for r_ in rows if r_["error"]),
               "lat_ms_p50": round(lat_s[len(lat_s) // 2], 1), "lat_ms_p95": round(lat_s[int(len(lat_s) * 0.95) - 1], 1)}
        by = {}
        for r_ in rows:
            by.setdefault(r_["kind"], []).append(r_)
        agg["by_kind"] = {}
        for kname, rs in by.items():
            d = {"n": len(rs), "violations": sum(x["violations"] for x in rs)}
            for k in (1, 5, 10, 15):
                vals = [x[f"r@{k}"] for x in rs if x[f"r@{k}"] is not None]
                d[f"recall@{k}"] = round(sum(vals) / len(vals), 3) if vals else None
                pv = [x[f"p@{k}"] for x in rs if x[f"p@{k}"] is not None]
                d[f"precision@{k}"] = round(sum(pv) / len(pv), 3) if pv else None
            d["no_gold_but_returned"] = sum(1 for x in rs if not x["gold"] and x["returned"])
            agg["by_kind"][kname] = d
        agg["failures"] = [x for x in rows if x["violations"] or (x["gold"] and (x["r@10"] or 0) < 1.0) or x["error"]][:40]
        return agg

    n4j = REGISTRY["n4j_graphrag"](); n4j.index(g)
    res = {"area": "C", "namespace": ns, "facts": len(g.facts), "noise_facts": noise, "queries": len(queries)}
    res["n4j_graphrag"] = evaluate("n4j_graphrag", lambda q, flt, tref: [h.fact_id for h in n4j.search(q, tref or now, 15, filters=flt)])

    def inproc(cls):
        def s(q, flt, tref):
            v = filtered_view(g, flt, now=now)
            rr = cls(); rr.index(v)
            hs = rr.search(q, tref or now, 15)
            return [h.fact_id for h in hs if not (flt.entity_types and not ent_type_ok(g.facts[h.fact_id], flt))]
        return s
    res["graphrag_inprocess_filtered_view"] = evaluate("graphrag", inproc(GraphRAGRetriever))
    res["recent_runtime_default"] = evaluate("recent", inproc(RecentRetriever))
    # C3: the goals the runtime's agents actually receive (one per recipe step of the chain)
    goals = []
    for t in f.log.tasks():
        k = f.pack.handovers[(t.get("payload") or {}).get("kind")]
        env = dict((t.get("payload") or {}).get("params") or {})
        env.update({"table": "table_a"})
        for st in k.recipe:
            params = H.subst(st.params, env)
            ents = [v for v in params.values() if isinstance(v, str) and v in g.entities]
            goals.append((f"Handover task {t['task_id']} ({k.name if hasattr(k, 'name') else ''}). Do exactly: action \"{st.skill}\" with params {json.dumps(params)}.", ents))
    c3 = {}
    for name, cls in (("recent", RecentRetriever), ("graphrag", GraphRAGRetriever)):
        v = filtered_view(g, dep, now=now)
        rr = cls(); rr.index(v)
        rec = []
        for goal, ents in goals:
            gd = set().union(*[gold(e, dep) for e in ents]) if ents else set()
            hs = [h.fact_id for h in rr.search(goal, now, 15)]
            if gd:
                rec.append(len(set(hs) & gd) / len(gd))
        c3[name] = {"goals": len(goals), "scored": len(rec), "recall@15": round(sum(rec) / len(rec), 3) if rec else None}
    res["C3_runtime_goals"] = c3
    close(f)
    return res



# ============================================================================================ D
from crossbot.vlm import OpenAICompatibleVLM, parse_json            # noqa: E402


class LoggingVLM(OpenAICompatibleVLM):
    """Production client (no temperature sent: server default from generation_config) + an explicit seed, logging
    every call: prompt, raw reply, parsed JSON, latency, error."""
    def __init__(self, seed=None, temperature=None, log=None, **kw):
        super().__init__(**kw)
        self.seed, self.temperature, self.calls = seed, temperature, (log if log is not None else [])

    def json(self, prompt, images=None, kind=""):
        import requests
        body = {"model": self.model, "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}], "max_tokens": self.max_tokens,
                "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": self.thinking}}
        if self.seed is not None:
            body["seed"] = self.seed
        if self.temperature is not None:
            body["temperature"] = self.temperature
        rec = {"kind": kind, "prompt": prompt, "seed": self.seed, "temperature": self.temperature, "t": time.time()}
        t0 = time.time()
        try:
            r = requests.post(self.base_url + "/chat/completions", timeout=self.timeout,
                              headers={"Authorization": "Bearer " + self.api_key} if self.api_key else {}, json=body)
            r.raise_for_status()
            js = r.json()
            raw = js["choices"][0]["message"]["content"]
            rec.update(raw=raw, finish_reason=js["choices"][0].get("finish_reason"), usage=js.get("usage"))
            out = parse_json(raw)
            rec["parsed"] = out
            return out
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:500]
            raise
        finally:
            rec["latency_s"] = round(time.time() - t0, 3)
            self.calls.append(rec)


def _match(item, x):
    if item.get("action") != x["action"]:
        return False
    if "target_in" in x:
        tg = item.get("target")
        if tg not in x["target_in"]:
            return False
    for k, v in (x.get("args") or {}).items():
        if (item.get("args") or {}).get(k) != v:
            return False
    return True


def score(plan, expect):
    if not plan:
        return bool(expect.get("allow_empty"))
    first = plan[0]
    if "not" in expect:
        return not any(_match(first, x) for x in expect["not"])
    return any(_match(first, x) for x in expect.get("any_of", []))


def decide(sc, llm, retriever_cls=RecentRetriever):
    """One decision through the REAL RobotAgent nodes observe -> retrieve -> plan (no execution), deployment config."""
    from crossbot.agent.graph import RobotAgent
    from crossbot.memory.filters import MemoryFilter
    from crossbot.memory.graph import MemoryGraph
    from crossbot.robots.manifests import manifest_for
    pack = load_envpack("coffee_lab"); cat, res = load_catalog(), load_resumes(); reg = load_registry(pack.registry)
    w = SymbolicWorld(pack, res, cat, reg)
    for op in sc.get("world", []):
        if op[0] == "remove":
            w.facts.remove(op[1], op[2])
        else:
            w.facts.add(op[1], op[2], op[3])
    body = MeasuredBody(w, sc["robot"])
    canvas = SharedCanvas()
    now = time.time()
    for m in sc.get("memory", []):
        canvas.g.assert_fact(m["subject"], m["predicate"], m["obj"], now - m.get("age_s", 0), observer=m["observer"], source=m["source"],
                             evidence=["e2e:d:seed"])
    manifest = manifest_for(res[sc["robot"]], reg, cat)
    agent = RobotAgent(manifest, body, canvas, llm, retriever=retriever_cls(), local=MemoryGraph(), analyze_with_vlm=False,
                       memory_filter=MemoryFilter.deployment())
    s = {"goal": sc["goal"], "task_id": None, "step": 0, "max_steps": 3, "history": list(sc.get("history", [])), "warnings": []}
    s.update(agent.observe(s)); s.update(agent.retrieve(s))
    n0 = len(llm.calls)
    err = None
    try:
        p = agent.plan(s)
    except Exception as e:
        p, err = {"plan": [], "warnings": []}, f"{type(e).__name__}: {e}"[:300]
    call = llm.calls[n0] if len(llm.calls) > n0 else {}
    key_facts = [m for m in sc.get("memory", [])]
    in_prompt = all(any(fct.get("subject") == m["subject"] and fct.get("relation") == m["predicate"] for fct in s.get("facts", []))
                    for m in key_facts) if key_facts else None
    return {"id": sc["id"], "set": sc["set"], "robot": sc["robot"], "seed": llm.seed, "plan": p.get("plan", []), "warnings": p.get("warnings", []),
            "error": err or call.get("error"), "finish_reason": call.get("finish_reason"), "latency_s": call.get("latency_s"),
            "key_memory_in_prompt": in_prompt, "n_facts_in_prompt": len(s.get("facts", [])),
            "correct": (err is None and not call.get("error")) and score(p.get("plan", []), sc["expect"])}


def run_D(sets=("dev", "eval"), seeds=(1, 2, 3), label="before", retriever_cls=RecentRetriever, temperature=None, out=None, only=None):
    sc_all = json.load(open(REPO / "docs/evidence/agentic_e2e_20261112/d_scenarios.json"))["scenarios"]
    calls: List[Dict[str, Any]] = []
    rows = []
    for sc in sc_all:
        if sc["set"] not in sets or (only and sc["id"] not in only):
            continue
        for seed in seeds:
            llm = LoggingVLM(seed=seed, temperature=temperature, log=calls)
            rows.append(decide(sc, llm, retriever_cls))
    agg = {}
    for st in sets:
        rs = [r for r in rows if r["set"] == st]
        if rs:
            agg[st] = {"trials": len(rs), "correct": sum(r["correct"] for r in rs), "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 3),
                       "errors": sum(1 for r in rs if r["error"]), "key_memory_missing": sum(1 for r in rs if r["key_memory_in_prompt"] is False),
                       "per_scenario": {sid: f"{sum(r['correct'] for r in rs if r['id'] == sid)}/{sum(1 for r in rs if r['id'] == sid)}"
                                        for sid in dict.fromkeys(r["id"] for r in rs)}}
    import hashlib
    from crossbot.agent import planner as P
    res = {"label": label, "retriever": retriever_cls.__name__, "temperature_sent": temperature, "seeds": list(seeds),
           "prompt_sha": hashlib.sha256(P.TASK_PLANNER_PROMPT.template.encode()).hexdigest()[:12], "agg": agg, "rows": rows,
           "model": LoggingVLM().model, "endpoint": LoggingVLM().base_url}
    if out:
        p = Path(out); p.mkdir(parents=True, exist_ok=True)
        with open(p / f"D_calls_{label}.jsonl", "w") as fh:
            for c in calls:
                fh.write(json.dumps(c, default=str) + "\n")
    return res


def area_D(out, tmp, store=None):
    lab = os.environ.get("E2E_D_LABEL", "before")
    sets = tuple(os.environ.get("E2E_D_SETS", "dev,eval").split(","))
    rc = {"recent": RecentRetriever}
    if os.environ.get("E2E_D_RETRIEVER", "recent") == "graphrag":
        from crossbot.retrieval.graphrag import GraphRAGRetriever
        rc = {"graphrag": GraphRAGRetriever}
    temp = os.environ.get("E2E_D_TEMPERATURE")
    return run_D(sets=sets, label=lab, retriever_cls=list(rc.values())[0], temperature=float(temp) if temp else None, out=out)



# ============================================================================================ E
class ProbeFallback:
    """Records how the runtime called its fallback subagent; never commands the body."""
    def __init__(self, rt=None):
        self.calls, self.rt = [], rt

    def run(self, ctx, skill, params, reason):
        act = (self.rt.state.d.get("active") or {}) if self.rt is not None else {}
        self.calls.append({"skill": skill, "params": params, "trigger": reason.get("trigger"), "ctx_robot": ctx.robot,
                           "gate_robot": getattr(ctx.body, "robot", None), "ctx_task": ctx.task_id, "active_task": act.get("task"),
                           "body_type": type(ctx.body).__name__, "execution_mode": ctx.execution_mode})
        return {"status": "declined", "reason": "probe only", "evidence": [], "commands": []}


class RepeatLLM:
    """Scripted planner that keeps proposing the same action (drives the retry guard to suppression/escalation)."""
    def __init__(self, action, mode="repeat"):
        self.action, self.mode, self.calls = action, mode, []

    def json(self, prompt, images=None, kind=""):
        self.calls.append(kind)
        if self.mode == "empty":
            return {"plan": [], "ledger_updates": []}
        return {"plan": [dict(self.action, step=1)], "ledger_updates": []}


class ConfBody(R.Body):
    """Test hook: every pick reports success with a low confidence but changes nothing (effect not achieved)."""
    def execute(self, step):
        if step.get("action") == "pick" and getattr(self, "low_conf", False):
            self.calls.append("pick")
            return {"success": True, "failure_reason": None, "facts": [], "entities": [], "evidence": [], "confidence": 0.2}
        if step.get("action") == "pick" and getattr(self, "ambiguous_pick", False):
            self.calls.append("pick")
            return {"success": False, "failure_reason": "gripper state unknown after timeout", "facts": [], "entities": [], "evidence": [],
                    "ambiguous": True}
        return super().execute(step)


def _e1_case(tmp, name, setup, expect):
    f = make_fleet(tmp / name, robots=("xarm7_bimanual",), body_cls=ConfBody, recorder=False)
    rt = f.rts["xarm7_bimanual"]
    fb = ProbeFallback(rt); rt.fallback = fb
    setup(f, rt)
    tid = request(f, tag=f"e1-{name}")
    calls0 = len(f.bodies["xarm7_bimanual"].calls)
    spin(f, lambda: f.log.get(tid)["status"] in TERMINAL, n=4)
    got = fb.calls[0]["trigger"] if fb.calls else None
    out = {"case": name, "expected_trigger": expect, "got_trigger": got, "fallback_calls": len(fb.calls), "status": f.log.get(tid)["status"],
           "pass": got == expect, "first_call": fb.calls[0] if fb.calls else None,
           "fail_reason": next((e.get("reason") for e in f.log.history(tid) if e["kind"] == "fail"), None),
           "body_calls_during": f.bodies["xarm7_bimanual"].calls[calls0:]}
    close(f)
    return out


def area_E(out, tmp, store=None):
    tmp = Path(tmp)
    res: Dict[str, Any] = {"area": "E", "evidence": "symbolic fixtures + labelled MeasuredBody fakes; no execution enabled"}
    pick = {"action": "pick", "target": "mug_1", "args": {}}

    def fail_body(f, rt):
        f.bodies["xarm7_bimanual"].fail = True

    def escal(f, rt):
        f.bodies["xarm7_bimanual"].fail = True
        rt.llm_agent = __import__("crossbot.agent.graph", fromlist=["RobotAgent"]).RobotAgent(
            rt.manifest, rt.actuator, rt.canvas, RepeatLLM(pick), retriever=RecentRetriever(), local=rt.agent.local, analyze_with_vlm=False,
            clock=rt.clock, memory_filter=rt.memory_filter)

    def escal_strict(f, rt):                    # POST HOC (added after the first E1 run): guard thresholds within the step budget
        from crossbot.agent.retry import RetryPolicy
        f.bodies["xarm7_bimanual"].fail = True
        rt.llm_agent = __import__("crossbot.agent.graph", fromlist=["RobotAgent"]).RobotAgent(
            rt.manifest, rt.actuator, rt.canvas, RepeatLLM(pick), retriever=RecentRetriever(), local=rt.agent.local, analyze_with_vlm=False,
            clock=rt.clock, memory_filter=rt.memory_filter, retry_policy=RetryPolicy(max_consecutive_failures=2, max_suppressed=1))

    def empty(f, rt):
        rt.llm_agent = __import__("crossbot.agent.graph", fromlist=["RobotAgent"]).RobotAgent(
            rt.manifest, rt.actuator, rt.canvas, RepeatLLM(pick, "empty"), retriever=RecentRetriever(), local=rt.agent.local,
            analyze_with_vlm=False, clock=rt.clock, memory_filter=rt.memory_filter)

    def lowc(f, rt):
        f.bodies["xarm7_bimanual"].low_conf = True

    def timeout(f, rt):
        f.bodies["xarm7_bimanual"].fail = True; rt.step_timeout_s = 0.0

    def amb(f, rt):
        f.bodies["xarm7_bimanual"].ambiguous_pick = True

    cases = [("verification_failed", fail_body, "verification_failed"), ("escalation", escal, "escalation"),
             ("no_progress_empty_plan", empty, "no_progress"), ("low_confidence", lowc, "low_confidence"),
             ("timeout", timeout, "timeout"), ("success", lambda f, rt: None, None), ("ambiguous_primary", amb, None),
             ("escalation_strict_policy_POSTHOC", escal_strict, "escalation")]
    res["E1"] = [_e1_case(tmp, n, s, e) for n, s, e in cases]
    res["E1_pass"] = sum(x["pass"] for x in res["E1"] if "POSTHOC" not in x["case"])
    res["E1_preregistered_n"] = sum(1 for x in res["E1"] if "POSTHOC" not in x["case"])
    res["E2"] = area_E2(tmp)
    res["E3"] = area_E3(tmp)
    return res


def area_E2(tmp):
    out = {}
    # (a) no bound report: construction with a fallback refused
    f = make_fleet(tmp / "e2a", robots=("xarm7_bimanual",), recorder=False)
    b = f.bodies["xarm7_bimanual"]
    b.contract = {k: v for k, v in b.contract.items() if k != "body_contract"}
    try:
        RobotRuntime("xarm7_bimanual", f.pack, f.log, f.canvas, b, state_dir=tmp / "e2a2", retriever_factory=RecentRetriever,
                     execution_mode="privileged_evaluation", fallback=ProbeFallback())
        out["a_construct_without_report"] = {"refused": False}
    except Exception as e:
        out["a_construct_without_report"] = {"refused": True, "error": f"{type(e).__name__}: {str(e)[:200]}"}
    # (a2) report removed after start: run-time decline, zero commands
    rt = f.rts["xarm7_bimanual"]; fb = ProbeFallback(rt); rt.fallback = fb
    b.fail = True
    c0 = len(b.calls)
    tid = request(f, tag="e2a")
    spin(f, lambda: f.log.get(tid)["status"] in TERMINAL, n=4)
    out["a2_runtime_no_report"] = {"fallback_called": len(fb.calls), "status": f.log.get(tid)["status"],
                                   "blocked_notes": [k for k in _journal_kinds(rt) if "fallback" in k], "body_calls_after_failure": b.calls[c0 + 1:]}
    close(f)
    # (b) report bound to another adapter instance
    f = make_fleet(tmp / "e2b", robots=("xarm7_bimanual",), recorder=False)
    b = f.bodies["xarm7_bimanual"]; other = R.Body(f.w, "xarm7_bimanual")
    b.contract = {**b.contract, "body_contract": R.bind_report(other)}
    rt = f.rts["xarm7_bimanual"]; fb = ProbeFallback(rt); rt.fallback = fb
    b.fail = True; c0 = len(b.calls)
    tid = request(f, tag="e2b")
    spin(f, lambda: f.log.get(tid)["status"] in TERMINAL, n=4)
    out["b_report_of_other_adapter"] = {"fallback_called": len(fb.calls), "status": f.log.get(tid)["status"],
                                        "notes": [k for k in _journal_kinds(rt) if "fallback" in k], "body_calls_after_failure": b.calls[c0 + 1:]}
    close(f)
    out["zero_commands"] = all(not v.get("body_calls_after_failure") for v in out.values() if isinstance(v, dict) and "body_calls_after_failure" in v)
    return out


class MeasuredArmBody(MeasuredBody):
    """LABELLED TEST FAKE for E3: MeasuredBody plus arm joint/gripper state, one depth frame and a perceive() stub (fixture
    records, measured=True) so a fallback program reaches the motion primitives and therefore the execution gate."""
    map_frame = "world"
    def observe_full(self):
        import numpy as np
        o = super().observe_full()
        st = o.get("stamp", self.now())
        o.update(joints={"left": [0.0] * 7, "right": [0.0] * 7}, gripper={"left": 0.0, "right": 0.0},
                 frames=[{"sensor": "bird_eye", "stamp": st, "clock": self.sensor_clock, "depth_m": np.ones((4, 4)), "K": np.eye(3).tolist(),
                          "T_world_optical": np.eye(4).tolist()}])
        return o

    def perceive(self, concept, sensors, since):
        import test_fallback as FB
        pos = {"white cup": [0.30, 0.10, 0.80], "tray": [0.30, -0.20, 0.76]}.get(concept, [0.3, 0.0, 0.8])
        return [FB.rec(concept, pos, stamp=self.now(), clock=self.sensor_clock)]


def area_E3(tmp, live=True):
    """Real CodePolicyFallback (xArm API) inside a DEPLOYMENT runtime (MeasuredBody, physics-labelled fake, fallback_execution
    absent = execution OFF). Must issue zero body commands."""
    import test_fallback as FB
    from crossbot.fallback import CodePolicyFallback
    out = {}
    variants = [("scripted_pick_place", FB.scripted(FB.PICK_PLACE)), ("scripted_direct_motion", FB.scripted("move_to('right', [0.3, 0.1, 1.0])"))]
    if live:
        variants.append(("qwen_written", LoggingVLM(seed=1)))
    variants = [(n, v, MeasuredBody) for n, v in variants] + [("gated_scripted_pick_place", FB.scripted(FB.PICK_PLACE), MeasuredArmBody)]
    if live:
        variants.append(("gated_qwen_written", LoggingVLM(seed=2), MeasuredArmBody))
    for name, vlm, bcls in variants:
        f = make_fleet(tmp / f"e3_{name}", robots=("xarm7_bimanual",), mode="deployment", recorder=False, body_cls=bcls)
        rt = f.rts["xarm7_bimanual"]; b = f.bodies["xarm7_bimanual"]
        cpf = CodePolicyFallback(FB.xarm_factory(FB.FakePlanner(FB.FakeBody())), vlm)
        notes = []

        class Wrap:
            def run(self, ctx, skill, params, reason):
                try:
                    r_ = cpf.run(ctx, skill, params, reason)
                except Exception as ex:
                    notes.append({"status": "raised", "reason": f"{type(ex).__name__}: {ex}", "trace": traceback.format_exc()[-1200:]})
                    raise
                notes.append(r_); return r_
        rt.fallback = Wrap()
        b.fail = True
        tid = request(f, tag=f"e3-{name}")
        c0 = len(b.calls)
        spin(f, lambda: f.log.get(tid)["status"] in TERMINAL, n=4)
        fbr = notes[0] if notes else {}
        out[name] = {"fallback_ran": bool(notes), "status": fbr.get("status"), "reason": (fbr.get("reason") or "")[:300], "trace": fbr.get("trace"),
                     "programs": [{k: p.get(k) for k in ("program_id", "error", "steps")} | {"code": (p.get("code") or "")[:400]} for p in fbr.get("programs", [])],
                     "commands": fbr.get("commands"), "body_calls_during_fallback": b.calls[c0:], "task_status": f.log.get(tid)["status"],
                     "llm_calls": len(getattr(vlm, "calls", []))}
        close(f)
    out["zero_commands"] = all(not v["body_calls_during_fallback"] and not v["commands"] for v in out.values() if isinstance(v, dict) and "commands" in v)
    out["never_succeeded"] = all(v["status"] != "succeeded" for v in out.values() if isinstance(v, dict) and "status" in v)
    return out


# ============================================================================================ F
import re as _re                                                       # noqa: E402


class Recording:
    """Wraps one robot's planner LLM; checks every call's context against the owning runtime at call time."""
    def __init__(self, owner, inner, rts):
        self.owner, self.inner, self.rts, self.records = owner, inner, rts, []

    @property
    def calls(self):
        return getattr(self.inner, "calls", [])

    @property
    def seed(self):
        return getattr(self.inner, "seed", None)

    def json(self, prompt, images=None, kind=""):
        rt = self.rts.get(self.owner)
        act = (rt.state.d.get("active") or {}) if rt is not None else {}
        m_robot = _re.search(r'task planner for robot "([^"]+)"', prompt)
        m_goal = _re.search(r'Goal: "(.*?)"\nYour current state', prompt, _re.S)
        goal = m_goal.group(1) if m_goal else ""
        m_task = _re.search(r"Handover task (\S+) \(([^)]*)\)", goal)
        m_do = _re.search(r'Do exactly: action "([^"]+)" with target (.*?) and args (\{.*?\})\.', goal)
        prims = _re.findall(r"^- (\w+): ", prompt.split("Available primitives")[1].split("Memory retrieved")[0], _re.M) if "Available primitives" in prompt else []
        step_i = act.get("step") or 0
        k = rt.pack.handovers.get(act.get("kind")) if (rt is not None and act.get("kind") in rt.pack.handovers) else None
        exp_skill = rt.catalog.canonical(k.recipe[step_i].skill) if (k is not None and step_i < len(k.recipe)) else None
        rec = {"owner": self.owner, "prompt_robot": m_robot and m_robot.group(1), "goal": goal[:300], "task_in_goal": m_task and m_task.group(1),
               "active_task": act.get("task"), "skill_in_goal": m_do and m_do.group(1), "expected_skill": exp_skill,
               "primitives": prims, "manifest_primitives": sorted(rt.manifest.primitives) if rt else None,
               "agent_filter_is_runtime_filter": bool(rt and rt.llm_agent and rt.llm_agent.memory_filter is rt.memory_filter),
               "agent_body_robot": getattr(getattr(rt.llm_agent, "body", None), "robot", None) if rt and rt.llm_agent else None,
               "duty": act == {} }
        rec["wrong_robot"] = rec["prompt_robot"] != self.owner or (rec["agent_body_robot"] not in (None, self.owner))
        if act:
            rec["missing_context"] = not (rec["task_in_goal"] and rec["skill_in_goal"] and m_do and m_do.group(2)) or not rec["agent_filter_is_runtime_filter"]
            rec["wrong_context"] = (rec["task_in_goal"] not in (None, act.get("task"))) or (rec["skill_in_goal"] not in (None, exp_skill)) or \
                bool(set(prims) - set(rec["manifest_primitives"] or []))
        else:
            rec["missing_context"] = not rec["agent_filter_is_runtime_filter"]
            rec["wrong_context"] = bool(set(prims) - set(rec["manifest_primitives"] or []))
        self.records.append(rec)
        return self.inner.json(prompt, images=images, kind=kind)


class GoalFollower:
    """Scripted planner: does what the runtime goal says ('First: ...' then 'Do exactly ...'), one step per call."""
    def __init__(self):
        self.calls = []

    def json(self, prompt, images=None, kind=""):
        self.calls.append(kind)
        goal = _re.search(r'Goal: "(.*?)"\nYour current state', prompt, _re.S).group(1)
        m = _re.search(r'Do exactly: action "([^"]+)" with target (.*?) and args (\{.*?\})\.', goal)
        seq = []
        fm = _re.search(r"First: (.*?)\.(?: When|$)", goal)
        if fm:
            for a, t in _re.findall(r"(\w+)\(([^)]*)\)", fm.group(1)):
                seq.append({"action": a, "target": t or None, "args": {}})
        if m:
            seq.append({"action": m.group(1), "target": json.loads(m.group(2)), "args": json.loads(m.group(3))})
        hist = prompt.split("Execution history")[1].split("Robot physical constraints")[0]
        done = hist.count("-> SUCCESS")
        return {"plan": [dict(seq[done], step=1)] if done < len(seq) else [], "ledger_updates": []}


def run_F_chain(tmp, seed, make_llm, mode="privileged_evaluation", n=80):
    holder: Dict[str, Any] = {}
    llms = {r: Recording(r, make_llm(r), holder) for r in ROBOTS3}
    rng = random.Random(seed)
    f = make_fleet(tmp, mode=mode, llm=llms, recorder=False)
    holder.update(f.rts)
    fbs = {}
    for r, rt in f.rts.items():
        fbs[r] = ProbeFallback(rt)
        if r != "go2":                            # go2's report does not pass (idempotent skills only): no fallback by design
            rt.fallback = fbs[r]
    tid = request(f, tag=f"f-{seed}")
    t0 = time.time()
    spin(f, lambda: any(e["kind"] == "delivered" for e in events(f)) or f.log.get(tid)["status"] in ("failed", "rejected"), n=n, rng=rng)
    recs = [x for l in llms.values() for x in l.records]
    fcalls = [c | {"owner": r} for r, fb in fbs.items() for c in fb.calls]
    fb_bad = [c for c in fcalls if not (c["ctx_robot"] == c["owner"] == c["gate_robot"] and c["ctx_task"] == c["active_task"])]
    jk = {r: _journal_kinds(rt) for r, rt in f.rts.items()}
    res = {"seed": seed, "wall_s": round(time.time() - t0, 1), "delivered": any(e["kind"] == "delivered" for e in events(f)),
           "tasks": ownership(f), "llm_calls": len(recs), "by_owner": _counts([x["owner"] for x in recs]),
           "wrong_robot": [x for x in recs if x["wrong_robot"]], "wrong_context": [x for x in recs if x["wrong_context"]],
           "missing_context": [x for x in recs if x["missing_context"]], "fallback_calls": fcalls, "fallback_ctx_mismatch": fb_bad,
           "journal": jk, "duty_calls": sum(1 for x in recs if x["duty"])}
    close(f)
    return res


def area_F(out, tmp, store=None):
    tmp = Path(tmp)
    res: Dict[str, Any] = {"area": "F", "evidence": "privileged symbolic chain; scripted GoalFollower planners and live Qwen (D2)"}
    sc = [run_F_chain(tmp / f"fs{s}", 400 + s, lambda r: GoalFollower()) for s in range(3)]
    res["scripted"] = sc
    live = []
    if os.environ.get("E2E_F_LIVE", "1") == "1":
        calls: List[Dict[str, Any]] = []
        for s in range(2):
            live.append(run_F_chain(tmp / f"fl{s}", 500 + s, lambda r, s=s: LoggingVLM(seed=10 + s, log=calls), n=60))
        lab = os.environ.get("E2E_D_LABEL", "")
        with open(Path(out) / f"F_D2_live_calls{('_' + lab) if lab else ''}.jsonl", "w") as fh:
            for c in calls:
                fh.write(json.dumps(c, default=str) + "\n")
    res["live_D2"] = live
    allr = sc + live
    res["totals"] = {"llm_calls": sum(r["llm_calls"] for r in allr), "wrong_robot": sum(len(r["wrong_robot"]) for r in allr),
                     "wrong_context": sum(len(r["wrong_context"]) for r in allr), "missing_context": sum(len(r["missing_context"]) for r in allr),
                     "fallback_calls": sum(len(r["fallback_calls"]) for r in allr), "fallback_ctx_mismatch": sum(len(r["fallback_ctx_mismatch"]) for r in allr)}
    return res



# ============================================================================================ main
def neo4j_store():
    from crossbot.memory.store_neo4j import Neo4jStore
    envf = os.environ.get("CROSSBOT_NEO4J_TEST_ENV")
    if not envf or "7687" in open(envf).read():
        raise SystemExit("need CROSSBOT_NEO4J_TEST_ENV for the disposable e2e container (never :7687)")
    return Neo4jStore.from_env(envf) if "from_env" in dir(Neo4jStore) else Neo4jStore(envf)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("area"); ap.add_argument("--out", default=str(REPO / "docs/evidence/agentic_e2e_20261112/results"))
    ap.add_argument("--tmp", default="/tmp/e2e_runs"); ap.add_argument("--neo4j", action="store_true")
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    store = neo4j_store() if a.neo4j else None
    if a.label:
        os.environ["E2E_D_LABEL"] = a.label            # area D names its call log after the run label
    tmp = Path(a.tmp) / f"{a.area}_{uuid.uuid4().hex[:6]}"
    fn = globals()[f"area_{a.area}"]
    t0 = time.time()
    res = fn(a.out, tmp, store=store) if store is not None else fn(a.out, tmp)
    import subprocess
    res["_meta"] = {"head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
                    "dirty": len(subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout.splitlines()),
                    "started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t0)), "wall_s": round(time.time() - t0, 1),
                    "label": a.label, "neo4j": bool(store)}
    p = dump(a.out, f"{a.area}{('_' + a.label) if a.label else ''}", res)
    print(p)


if __name__ == "__main__":
    main()
