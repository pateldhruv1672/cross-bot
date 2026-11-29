"""One robot process running its LangGraph team (the entry point the launcher spawns N times).

Loop: refresh shared memory -> resume my unfinished team thread (SQLite checkpoint) -> else look at open handover offers my
body can do and hand the oldest to my team (the planner decides whether to claim) -> else my team's duty -> sleep.
Robot-local, never shared: state_dir/<robot>/{proc_state.json, team_checkpoints.sqlite, team_journal.jsonl, planner_calls/}."""
from __future__ import annotations
import argparse, importlib, json, os, signal, threading, time, traceback
from pathlib import Path
from typing import Any, Dict

from langgraph.types import Command


def load_factory(spec: str):
    mod, _, fn = spec.partition(":")
    return getattr(importlib.import_module(mod), fn or "build_team")


def build_context(robot, pack_name, ns, world_addr, key, state_dir, execution_mode="privileged_evaluation", approvals="auto",
                  planner="qwen", say=print, mode="team", backend="symbolic"):
    from ....core.capability import skill_gaps
    from ....core.envpack import load_envpack
    from ....core.resume import load_resumes
    from ....memory.canvas import SharedCanvas
    from ....memory.events import EventLog
    from ....memory.store_neo4j import Neo4jStore
    from ....runtime.logclient import HandoverLog
    from ....runtime.world_service import WorldClient
    from ....skills.catalog import load_catalog
    from ....skills.registry import load_registry
    from ....tasks import handover as H
    from .context import TeamContext
    from .planner import QwenPlanner
    from .store import Neo4jTeamStore
    from .world import BodyAdapter
    store = Neo4jStore.from_env()
    canvas = SharedCanvas(store, ns)
    pack, catalog = load_envpack(pack_name), load_catalog()
    registry, resume = load_registry(pack.registry), load_resumes()[robot]
    validator = lambda kind, payload, refs: (("; ".join(H.validate_payload(pack, payload, known=set(canvas.g.entities) | set(canvas.g.regions))) or None)
                                             if payload.get("schema") else None)
    log = HandoverLog(EventLog(store, ns, validator=validator))
    client = WorldClient(tuple(world_addr), key.encode(), robot)
    if backend == "live":                     # live bridge: measured facts keep their own source; nothing privileged reaches memory
        client.contract = {"backend": "live_bridge", "privileged": False, "purpose": "live Isaac executors", "stamp_policy": "receipt_clock"}
    if execution_mode == "deployment" and client.contract.get("privileged"):
        raise ValueError("deployment mode refuses a privileged (ground-truth) backend")
    body = BodyAdapter(client, robot, canvas)
    caps = sorted(s for s in catalog.skills if not skill_gaps(resume, s, catalog, registry))
    ctx = TeamContext(robot=robot, pack=pack, catalog=catalog, registry=registry, resume=resume, caps=caps, canvas=canvas, log=log,
                      body=body, state_dir=Path(state_dir), execution_mode=execution_mode, approvals=approvals, say=say, mode=mode)
    ctx.store = Neo4jTeamStore(canvas, log, robot)
    pre_ = Path(state_dir) / robot / "preintake_receipt.json"       # launcher's PREINTAKE look of this robot's own station (if any)
    if pre_.exists():
        ctx.extra["preintake_receipt"] = str(pre_)
    ctx.planner = QwenPlanner() if planner == "qwen" else None
    return ctx


class SightingPump(threading.Thread):
    """perceptionGaps 3 (e2ediag_6: sightings reached shared memory only when this team called observe, median 64 wall s apart):
    every every_s, ask the body backend for this robot's anonymous person sightings only (op 'sightings', E4 contract) and write
    them as sees_person facts. Its own backend connection and its own memory graph over the same Neo4j namespace, so the team's
    graph is never touched from this thread; the team reads the facts on its next refresh. Identity stays with the team.
    A backend without the op (symbolic world) ends the pump after one journal line."""

    def __init__(self, ctx, world_addr, key: str, ns: str, every_s: float = 2.0):
        super().__init__(daemon=True, name=f"sightings-{ctx.robot}")
        self.ctx, self.addr, self.key, self.ns, self.every_s = ctx, tuple(world_addr), key, ns, float(every_s)
        self.stop_ev = threading.Event()
        self.stats = {"polls": 0, "facts": 0, "errors": 0, "last_error": None, "started": time.time()}

    def run(self):
        try:
            from ....memory.canvas import SharedCanvas
            from ....memory.store_neo4j import Neo4jStore
            from ....runtime.world_service import WorldClient
            from .world import BodyAdapter
            client = WorldClient(self.addr, self.key.encode(), self.ctx.robot)
            client.contract = dict(getattr(self.ctx.body, "contract", {}) or {})       # same provenance as the team's own body
            body = self.body = BodyAdapter(client, self.ctx.robot, SharedCanvas(Neo4jStore.from_env(), self.ns))
        except Exception as e:
            self.ctx.journal("sighting_pump_error", reason=f"setup: {type(e).__name__}: {e}"[:300]); return
        self.ctx.journal("sighting_pump_started", every_s=self.every_s)
        while not self.stop_ev.wait(self.every_s):
            try:
                out = client._call("sightings", self.ctx.robot)
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                if "unknown op" in msg:                   # backend without the op: the team's observe path still ingests sightings
                    self.ctx.journal("sighting_pump_unsupported", reason=msg[:200]); return
                self.stats["errors"] += 1; self.stats["last_error"] = msg[:200]
                if self.stats["errors"] in (1, 10, 100):
                    self.ctx.journal("sighting_pump_error", reason=msg[:300], errors=self.stats["errors"])
                continue
            facts = (out or {}).get("facts") or []
            self.stats["polls"] += 1
            if facts:
                n, err = body.ingest_sightings({"source": "perception", "evidence": []}, facts)   # acknowledges what it wrote
                self.stats["facts"] += n
                if err is not None:                       # not written: not acknowledged; handed out again after the lease
                    self.stats["errors"] += 1; self.stats["write_errors"] = self.stats.get("write_errors", 0) + 1
                    self.stats["last_error"] = f"ingest: {type(err).__name__}: {err}"[:200]
            if self.stats["polls"] % 300 == 0:
                self.ctx.journal("sighting_pump_stats", **self.stats)


class LocalState:
    def __init__(self, path: Path):
        self.path = path; path.parent.mkdir(parents=True, exist_ok=True)
        self.d: Dict[str, Any] = {"active": None, "declined": {}, "runs": 0, "duty_last": 0.0, "threads": 0}
        if path.exists():
            self.d.update(json.loads(path.read_text()))

    def save(self):
        tmp = self.path.with_suffix(".tmp"); tmp.write_text(json.dumps(self.d, default=str)); os.replace(tmp, self.path)


class TeamProcess:
    def __init__(self, ctx, team, checkpointer):
        self.ctx, self.team = ctx, team
        self.graph = team.compile(checkpointer=checkpointer, store=ctx.store)
        self.st = LocalState(ctx.state_dir / ctx.robot / "proc_state.json")
        from .handover import HandoverTools
        self.ho = HandoverTools(ctx)

    def approve(self, value) -> Dict[str, Any]:
        if self.ctx.approvals == "auto":
            return {"approved": True, "by": "auto-policy (privileged_evaluation run)", "why": "auto"}
        p = self.ctx.state_dir / self.ctx.robot / "approvals" / f"{abs(hash(json.dumps(value, sort_keys=True, default=str)))}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        (p.with_suffix(".request.json")).write_text(json.dumps(value, default=str))
        t0 = time.time()
        while time.time() - t0 < 600:
            if p.exists():
                return json.loads(p.read_text())
            time.sleep(1.0)
        return {"approved": False, "by": "timeout", "why": "no operator answer within 600 s"}

    def run_thread(self, inp, thread: str, meta: Dict[str, Any]):
        cfg = {"configurable": {"thread_id": thread}, "recursion_limit": 400}
        self.st.d["active"] = {"thread": thread, **meta}; self.st.save()
        t0 = time.time()
        try:
            res = self.graph.invoke(inp, cfg)
            while res and res.get("__interrupt__"):          # waiting for an operator: the claim is still held and renewed
                intr = res["__interrupt__"][0]
                res = self.graph.invoke(Command(resume=self.approve(intr.value)), cfg)
        finally:                                             # the thread ended (or raised): nobody works the claim any more
            self.ho.stop_all_leases("team thread ended")
        route = res.get("route") or []
        if (res.get("outcome") or {}).get("status") == "idle":      # nothing to do: not worth a journal line
            self.st.d["active"] = None; self.st.save()
            return res
        self.ctx.journal("team_run", thread=thread, **meta, outcome=res.get("outcome"), phase=res.get("phase"), wall_s=round(time.time() - t0, 1),
                         agents_visited=sorted({r["agent"] for r in route}), n_route=len(route), planner_calls=res.get("planner_calls"),
                         history=res.get("history"), handovers=res.get("handovers"), vetoes=len(res.get("vetoes") or []))
        self.st.d["active"] = None; self.st.save()
        return res

    def start(self):
        self.st.d["runs"] += 1; self.st.save()
        self.ctx.body.observe(full=True)
        desc = self.team.describe()
        self.ctx.log.publish("robot_online", self.ctx.robot, payload={"skills": self.ctx.caps, "team": desc, "n_agents": len(desc), "mode": self.ctx.mode,
                             "framework": "langgraph-team-core", "backend": self.ctx.body.contract.get("backend"),
                             "privileged": self.ctx.body.privileged, "execution_mode": self.ctx.execution_mode, "restart": self.st.d["runs"] > 1},
                             event_id=f"online:{self.ctx.robot}:{self.st.d['runs']}:{os.getpid()}")
        self.ctx.journal("online", team=desc, restart=self.st.d["runs"] > 1, mode=self.ctx.mode)
        act = self.st.d.get("active")
        if act:                                               # resume the interrupted team thread from its checkpoint
            cfg = {"configurable": {"thread_id": act["thread"]}}
            snap = self.graph.get_state(cfg)
            if snap and snap.next:
                self.ctx.journal("resume", thread=act["thread"], next=list(snap.next))
                self.run_thread(None, act["thread"], {k: v for k, v in act.items() if k != "thread"})
            else:
                self.st.d["active"] = None; self.st.save()

    def tick(self) -> str:
        self.ctx.refresh()
        now = time.time()
        dec = {k: v for k, v in self.st.d["declined"].items() if now - v < 45}
        self.st.d["declined"] = dec
        offers = [t for t in self.ho.open_offers() if t["task_id"] not in dec]
        offers.sort(key=lambda t: t.get("created_at") or 0)
        for t in offers:
            p = t["payload"]
            task = {"task_id": t["task_id"], "kind": p["kind"], "env": dict(p["params"]), "payload": p, "required_skills": p.get("required_skills"),
                    "refs": p.get("refs"), "status": "offered"}
            self.st.d["threads"] += 1
            res = self.run_thread({"robot": self.ctx.robot, "mode": "task", "task": task, "phase": "intake", "planner_calls": 0, "fails_in_row": 0},
                                  f"{self.ctx.robot}|{t['task_id']}|{self.st.d['threads']}", {"task": t["task_id"], "kind": p["kind"]})
            if (res.get("outcome") or {}).get("status") in ("declined", "released", "claim_refused"):
                self.st.d["declined"][t["task_id"]] = time.time(); self.st.save()
                continue
            return "task"
        every = getattr(self.team.planner, "duty_every_s", None)
        if every and now - float(self.st.d.get("duty_last") or 0) >= every:
            self.st.d["duty_last"] = now; self.st.d["threads"] += 1; self.st.save()
            self.run_thread({"robot": self.ctx.robot, "mode": "duty", "phase": "duty", "planner_calls": 0, "fails_in_row": 0},
                            f"{self.ctx.robot}|duty|{self.st.d['threads']}", {"task": None, "kind": "duty"})
            return "duty"
        return "idle"


def main(argv=None):
    ap = argparse.ArgumentParser(description="one robot's LangGraph team process")
    ap.add_argument("--robot", required=True); ap.add_argument("--pack", required=True); ap.add_argument("--ns", required=True)
    ap.add_argument("--world", required=True); ap.add_argument("--state-dir", required=True)
    ap.add_argument("--team", default="crossbot.agents.team.core.example:build_team", help="module:factory(ctx) -> RobotTeam")
    ap.add_argument("--execution-mode", default="privileged_evaluation", choices=["privileged_evaluation", "deployment"])
    ap.add_argument("--approvals", default="auto", choices=["auto", "file"])
    ap.add_argument("--planner", default="qwen", choices=["qwen", "none"])
    ap.add_argument("--backend", default="symbolic", choices=["symbolic", "live"])
    ap.add_argument("--mode", default="team", choices=["team", "baseline"], help="team: agents decide everything; baseline: labelled pack fallbacks on")
    ap.add_argument("--predictor", default=None, choices=["model", "rules-baseline"],
                    help="outcome predictor of the check node (default: CROSSBOT_PREDICTOR, else model); rules-baseline = RQ2 baseline only")
    ap.add_argument("--tick-s", type=float, default=1.0); ap.add_argument("--max-s", type=float, default=1800)
    a = ap.parse_args(argv)
    os.environ["CROSSBOT_TEAM_MODE"] = a.mode                       # zero_rule switches read the same values as the team code
    if a.predictor:
        os.environ["CROSSBOT_PREDICTOR"] = a.predictor
    from ....agent.graph import open_checkpointer
    host, port = a.world.rsplit(":", 1)
    ctx = build_context(a.robot, a.pack, a.ns, (host, int(port)), os.environ["CROSSBOT_WORLD_KEY"], a.state_dir, a.execution_mode,
                        a.approvals, a.planner, say=lambda s: print(s, flush=True), mode=a.mode, backend=a.backend)
    from .zero_rule import predictor_name
    ctx.predictor = predictor_name()
    team = load_factory(a.team)(ctx)
    proc = TeamProcess(ctx, team, open_checkpointer(Path(a.state_dir) / a.robot / "team_checkpoints.sqlite"))
    stop = {"v": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(v=True))
    proc.start()
    pump = None
    every_ = float(os.environ.get("CROSSBOT_SIGHTINGS_EVERY_S", "2.0"))
    if a.backend == "live" and every_ > 0:
        pump = SightingPump(ctx, (host, int(port)), os.environ["CROSSBOT_WORLD_KEY"], a.ns, every_)
        pump.start()
    live_ths = []
    if a.backend == "live" and callable(ctx.extra.get("live_threads")):    # team-provided live threads (Go2 live identity)
        try:
            live_ths = list(ctx.extra["live_threads"](ctx, (host, int(port)), os.environ["CROSSBOT_WORLD_KEY"], a.ns) or [])
            for th in live_ths:
                th.start()
        except Exception as e:
            ctx.journal("live_threads_error", reason=f"{type(e).__name__}: {e}"[:300])
    t0 = time.time()
    while not stop["v"] and time.time() - t0 < a.max_s:
        try:
            if proc.tick() == "idle":
                time.sleep(a.tick_s)
        except Exception as e:
            ctx.journal("error", reason=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-2000:]); time.sleep(a.tick_s)
    if pump is not None:
        pump.stop_ev.set()
        ctx.journal("sighting_pump_stats", **pump.stats)
    for th in live_ths:
        getattr(th, "stop_ev", threading.Event()).set()
        ctx.journal("live_thread_stats", name=th.name, stats=getattr(th, "stats", None), latency=getattr(th, "latency", None))
    ctx.journal("offline")


if __name__ == "__main__":
    main()
