"""Launch N robot team processes against one body backend and report (the entry point for team runs).

    python -m crossbot.agents.team.core.launch --out runs/agent_teams/<name> [--request serve_coffee] [--params '{}']
        [--teams xarm7_bimanual=crossbot.agents.team.xarm:build_team g1=... go2=...] [--backend symbolic|live --live-dir D --live-route g1=g1_exec]

Backends: symbolic (crossbot.runtime.world_service.WorldServer over SymbolicWorld; privileged, labelled) or live
(crossbot.runtime.physics_bridge.LiveWorldServer: listed robots' skills go to live Isaac executors). The launcher, like the
protocol harness, only posts the EXTERNAL request (one operator offer) and watches; it never claims, allocates or orders.
Robots without a --teams entry run the core example team. Report: report.json + summary.json in --out."""
from __future__ import annotations
import argparse, json, os, secrets, signal, subprocess, sys, time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[4]
HARNESS = "operator"
EXAMPLE = "crossbot.agents.team.core.example:build_team"


def seed_layout_priors(pack, canvas, t=None, join=False):
    """Live runs: shared memory starts from the environment MAP (pack priors: places, fixtures, objects with their layout
    poses), never from the symbolic world. People are not seeded (they are perceived). Every seeded object placement fact is
    returned so the report lists it as a prior (source=layout), not as a perceived fact."""
    t = t or time.time()
    pri = pack.load_priors()
    ents, facts = [], []
    for rid, r in pri.regions.items():
        if join and rid in getattr(canvas.g, "regions", {}):
            continue
        try:
            canvas.g.add_place(rid, getattr(r, "label", None) or rid, r.polygon, getattr(r, "z_range", None), source="layout")
        except Exception:
            canvas.g.add_entity(rid, "place", rid, [], {"registered_from": {"source": "layout"}}, t)
    people = {e.id for e in pri.entities if e.type == "person"}
    for e in pri.entities:
        if e.id in people or (join and e.id in canvas.g.entities):
            continue
        canvas.g.add_entity(e.id, e.type, e.label or e.id.replace("_", " "), list(e.aliases or []),
                            {**dict(e.attrs or {}), "registered_from": {"source": "layout", "observer": "map", "t": t}}, t)
        if e.pos is not None and hasattr(canvas.g, "set_layout_pose"):
            try:
                canvas.g.set_layout_pose(e.id, list(e.pos), t)
            except Exception:
                pass
        ents.append(e.id)
    for s, p, o in ([] if join else pri.facts):     # joining a run's namespace: never re-assert layout placements over measured state
        if s in people:
            continue
        canvas.g.assert_fact(s, p, o, t, observer="map", source="layout", evidence=["envs pack priors"])
        facts.append(f"{p}({s}, {o})")
    try:     # safe areas: open floor found in the occupancy map (core.clearance), registered as places every team can walk to
        from .clearance import pack_map, envelope
        m, env = pack_map(pack), envelope(pack)
        for z in (m.safe_areas(float(env["safe_area_min_clear_m"]), float(env["safe_area_separation_m"])) if m else []):
            if join and z["id"] in canvas.g.entities:
                continue
            canvas.g.add_entity(z["id"], "place", z["id"].replace("_", " ") + f" (open floor, {z['free_radius_m']} m free)", ["safe area"],
                                {"safe_area": True, "free_radius_m": z["free_radius_m"],
                                 "registered_from": {"source": "occupancy map", "observer": "map", "t": t}}, t)
            if hasattr(canvas.g, "set_layout_pose"):
                canvas.g.set_layout_pose(z["id"], [z["xy"][0], z["xy"][1], 0.0], t)
            ents.append(z["id"])
    except Exception:
        pass
    return {"entities": len(ents), "facts": facts}



def preintake_observe(srv, canvas, pack, routes):
    """Pre-intake observation (live runs): before the request is posted, each live executor that offers a sensing skill
    (inspect / look) looks at its own station ONCE through the strict bridge. The measured result is ingested into shared
    memory exactly like an agent's skill result (facts with source + provenance, positions as pose observations, entities
    registered with pack-declared types and executor aliases). Nothing is seeded: if the executor perceives nothing, memory
    stays empty and the request's refs stay missing. Listed in the report as PREINTAKE (launcher-issued sensing)."""
    from .world import BodyAdapter
    out = []
    types = getattr(srv, "pack_types", {}) or {}
    for robot, ex in routes.items():           # executor-addressable ids: registered as entities ONLY (type from the pack
        rd = srv.ready(ex) or {}               # vocabulary, executor id as alias), no pose, no facts; labelled interface
        declared = []
        for pid, ex_id in (rd.get("entity_aliases") or {}).items():
            if pid in types and pid not in canvas.g.entities:
                canvas.g.add_entity(pid, types[pid], pid.replace("_", " "), [ex_id],
                                    {"registered_from": {"source": "executor_interface", "observer": robot, "executor": ex,
                                                         "note": "addressable by the executor (ready.json entity_aliases); no pose or state known"}}, time.time())
                declared.append(pid)
        if declared:
            out.append({"robot": robot, "executor": ex, "declared_entities": declared, "pose": None, "facts": 0, "t": time.time()})
    for robot, ex in routes.items():
        rd = srv.ready(ex) or {}
        sk = rd.get("skills") or {}
        skill = "inspect" if "inspect" in sk else ("look" if "look" in sk else None)
        if skill is None:
            out.append({"robot": robot, "executor": ex, "skipped": "executor offers no sensing skill"}); continue
        dep = (getattr(pack, "deployment", None) or {}).get(robot)          # e.g. xarm7_bimanual: {mount: xarm_station}
        dep = dep if isinstance(dep, dict) else (getattr(dep, "__dict__", {}) or {})
        target = dep.get("mount")
        res = srv.handle("execute", robot, {"action": skill, "target": target or robot, "args": {}})
        class _C:                                   # non-privileged body contract for ingest
            contract = {"backend": "live_bridge", "privileged": False}
        body = BodyAdapter(_C(), robot, canvas)
        n = body.ingest(res, res.get("facts") or []) if res.get("success") else 0
        out.append({"_receipt": res, "robot": robot, "executor": ex, "skill": skill, "target": target or robot, "success": bool(res.get("success")),
                    "failure_reason": res.get("failure_reason"), "facts": n, "entities": [e["id"] for e in res.get("entities") or []],
                    "projection": res.get("projection"), "positions": sum(1 for c in body.calls if c.get("op") == "position"),
                    "position_failures": [c for c in body.calls if c.get("op") == "position_failed"],
                    "position_skipped": [c for c in body.calls if c.get("op") == "position_skipped"], "t": time.time()})
    return out

def spawn(robot, pack, ns, addr, key, out, team, max_s, planner="qwen", approvals="auto", mode="team", backend="symbolic"):
    env = dict(os.environ, CROSSBOT_WORLD_KEY=key, PYTHONUNBUFFERED="1"); env.pop("PYTHONPATH", None)
    fh = open(Path(out) / "logs" / f"{robot}.log", "a")
    cmd = [sys.executable, "-m", "crossbot.agents.team.core.proc", "--robot", robot, "--pack", pack, "--ns", ns, "--world", f"{addr[0]}:{addr[1]}",
           "--state-dir", str(Path(out) / "local"), "--team", team, "--max-s", str(max_s), "--planner", planner, "--approvals", approvals, "--mode", mode, "--backend", backend]
    return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def summarize(out: Path, robots: List[str], tasks, timeline) -> Dict[str, Any]:
    per = {}
    for r in robots:
        j = read_jsonl(out / "local" / r / "team_journal.jsonl")
        online = [x for x in j if x["kind"] == "online"]
        team = online[-1]["team"] if online else []
        visits = Counter(x["agent"] for x in j if x["kind"] == "route")
        runs = [x for x in j if x["kind"] == "team_run"]
        per[r] = {"agents_declared": [a["name"] for a in team], "n_agents": len(team),
                  "agents_that_ran": sorted(visits), "visits_per_agent": dict(visits),
                  "planner_calls": sum(int(x.get("planner_calls") or 0) for x in runs) + sum(1 for x in j if x["kind"] == "claim_decision"),
                  "claim_decisions": [{k: x.get(k) for k in ("task", "claim", "reason")} for x in j if x["kind"] == "claim_decision"],
                  "runs": [{k: x.get(k) for k in ("thread", "task_kind", "phase", "outcome", "wall_s", "planner_calls", "vetoes")} for x in runs],
                  "steps": [h for x in runs for h in (x.get("history") or [])],
                  "vetoes": sum(int(x.get("vetoes") or 0) for x in runs),
                  "errors": [x.get("reason") for x in j if x["kind"] == "error"][:10],
                  "route": [{k: x.get(k) for k in ("t", "agent", "note")} for x in j if x["kind"] == "route"],
                  "fallbacks": [{k: x.get(k) for k in ("id", "where", "why", "task", "skill", "t")} for x in j if x["kind"] == "fallback"],
                  "loop_guards": [{k: x.get(k) for k in ("task", "repeats", "reason")} for x in j if x["kind"] == "loop_guard"],
                  "planner_calls_log": [{k: x.get(k) for k in ("where", "task", "seed", "finish_reason", "prompt_tokens", "completion_tokens",
                                                               "reasoning_tokens", "latency_s")} for x in j if x["kind"] == "planner_call"],
                  "context_full": [{k: x.get(k) for k in ("where", "task", "prompt_tokens", "completion_tokens", "latency_s")} for x in j if x["kind"] == "CONTEXT_FULL"],
                  "planner_repetition": [{k: x.get(k) for k in ("where", "task", "seed", "max_repeats", "repeated_share", "top")} for x in j if x["kind"] == "planner_repetition"],
                  "duty_decisions": [{k: x.get(k) for k in ("skill", "params", "reason", "rejected")} for x in j if x["kind"] == "duty_decision"],
                  "follow_on_decisions": [{k: x.get(k) for k in ("task", "reason", "offers")} for x in j if x["kind"] == "follow_on_decision"],
                  "follow_ons_not_offered": [x.get("kind_not_offered") for x in j if x["kind"] == "follow_on_not_offered"],
                  "unregistered_refs": sorted({r_ for x in j if x["kind"] == "unregistered_refs" for r_ in x.get("refs") or []})}
    hand = [{"task": t["task_id"], "kind": (t.get("payload") or {}).get("kind"), "status": t.get("status"), "by": t.get("claimed_by"),
             "created_by": t.get("created_by")} for t in tasks]
    fbs = [{"robot": r, **f} for r, p in per.items() for f in p["fallbacks"]]
    fb_counts = Counter((f["id"], f["robot"], f["where"]) for f in fbs)
    return {"fallbacks": {"count": len(fbs), "by_id": [{"id": i, "robot": r, "where": w, "n": n,
                                                        "why": next(f["why"] for f in fbs if (f["id"], f["robot"], f["where"]) == (i, r, w))}
                                                       for (i, r, w), n in sorted(fb_counts.items())]},
            "n_agents_total": sum(p["n_agents"] for p in per.values()),
            "n_agents_ran": sum(len(p["agents_that_ran"]) for p in per.values()),
            "handovers": hand,
            "handover_transitions": Counter(e.get("kind") for e in timeline),
            "failures": {r: [s for s in p["steps"] if not s.get("ok")] for r, p in per.items()},
            "per_robot": per}


def host_stop_reason(live_dir, live_routes, t_start, results=None, stale_s: float = 60.0, now=None) -> Optional[str]:
    """Why the live station is gone, or None. Read every 2 s by run(); any reason ends the run (teams get SIGTERM), so no
    planner call is made against a simulator that has exited. Agentic xArm run 2 (2026-11-29): Isaac exited at 22:09 but the
    team kept planning until 22:14, because the primitives station publishes no ready.json state and nothing else was read.
      * a STOP file in the live dir or an executor's dir (operator, fail-fast watcher, run script);
      * every routed executor's ready.json state is stopped or failed (cafe station contract);
      * the station runner's exit marker <run>/exit.txt has an EXIT line written after this run started
        (run_primitives_laptop.ps1 writes it when Isaac exits);
      * the bridge's last call to an executor got no result within its timeout AND that executor's ready.json heartbeat is
        missing or older than stale_s wall seconds (the station stopped answering). A timeout alone is not enough: the café host
        refreshes ready.json every second of sim time while it runs, and in e2ediag_4 one Go2 survey call timed out after 1800 s
        while the host kept running and the Go2 kept working for 39 more minutes; ending the 3-robot run there would have been wrong."""
    live = Path(live_dir)
    exs = list(dict(live_routes or {}).values())
    for p in [live / "STOP"] + [live / ex / "STOP" for ex in exs]:
        if p.exists():
            return f"STOP file {p}"
    st, beat = {}, {}
    for ex in exs:
        try:
            doc = json.loads((live / ex / "ready.json").read_text(encoding="utf-8"))
            st[ex] = doc.get("state")
            beat[ex] = float(doc["t_wall"]) if doc.get("t_wall") is not None else None
        except Exception:
            st[ex], beat[ex] = None, None
    if st and all(v in ("stopped", "failed") for v in st.values()):
        return f"executors report {st}"
    marker = live.parent / "exit.txt"
    try:
        if marker.stat().st_mtime >= float(t_start):
            raw = marker.read_bytes()               # Windows PowerShell Out-File writes UTF-16 with a BOM
            text = raw.decode("utf-16", errors="replace") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig", errors="replace")
            line = next((x for x in text.splitlines() if x.startswith("EXIT ")), None)
            if line:
                return f"station process exited ({marker}: {line.strip()[:80]})"
    except OSError:
        pass
    for ex in exs:
        last = next((r for r in reversed(list(results or [])) if r.get("executor") == ex), None)
        if last and "gave no result within" in str(last.get("failure_reason") or ""):
            now_ = time.time() if now is None else float(now)
            if beat.get(ex) is not None and now_ - beat[ex] <= float(stale_s):
                continue                                 # the host still publishes this executor's status: a slow call, not a gone station
            age = "no heartbeat" if beat.get(ex) is None else f"heartbeat {now_ - beat[ex]:.0f} s old"
            return f"executor {ex} stopped answering ({str(last.get('failure_reason'))[:120]}; {age})"
    return None


def task_kind_of(t) -> Optional[str]:
    """Kind of an EventLog task snapshot. The ledger stores it as 'task_kind' (memory.events TASK_FIELDS) and in the offer
    payload's 'kind'; there is no 'kind' key on a snapshot. Agentic xArm run 16: --done-offer deliver_tray compared x.get('kind'),
    which is always None, so the run never ended on the offered follow-on and ran to its 7200 s timeout."""
    t = t or {}
    return t.get("task_kind") or (t.get("payload") or {}).get("kind") or t.get("kind")


def active_task_threads(out, procs) -> Dict[str, Any]:
    """Robots whose team is still inside a task thread (proc_state.json 'active' with a task; proc.py clears it when the thread
    ends). The task tree can look settled while that thread is still running finish(): ho.complete is published before
    follow_ons(), which is a planner call (16-171 s in agentic xArm run 11), so ending the run on the task tree alone SIGTERMs the
    planner mid-call and the follow-on (deliver_tray) is never offered. Duty threads are listed but do not hold the run: they are
    not part of the request's task tree. A robot whose process has exited is listed as stale and does not hold the run either."""
    active, duty, stale = [], [], []
    for r, p in dict(procs or {}).items():
        path = Path(out) / "local" / r / "proc_state.json"
        try:
            act = json.loads(path.read_text()).get("active")
        except FileNotFoundError:
            act = None
        except Exception as ex:                       # unreadable: assume busy (the wait is bounded and labelled)
            act = {"thread": None, "task": "unknown", "kind": None, "read_error": f"{type(ex).__name__}: {str(ex)[:120]}"}
        if not act:
            continue
        row = {"robot": r, "thread": act.get("thread"), "task": act.get("task"), "kind": act.get("kind")}
        if act.get("read_error"):
            row["read_error"] = act["read_error"]
        if p.poll() is not None:
            stale.append({**row, "exit_code": p.poll()})
        elif act.get("task") is None:
            duty.append(row)
        else:
            active.append(row)
    return {"active": active, "duty": duty, "stale": stale}


def run(pack_name, request_kind, params, out_dir, *, robots=None, teams=None, timeout_s="default", done_event=None,
        backend="symbolic", live_dir=None, live_routes=None, planner="qwen", approvals="auto", keep_ns=False, events=None, mode="team",
        quiet_s=25.0, settle_wait_s=300.0, ns=None, scenario=None, done_offer=None, ready_wait_s=600.0, layout_priors="pack", preintake=True, done_task=None,
        trial_profile=None):
    from ....core.envpack import load_envpack
    if trial_profile:                         # every robot process inherits it (their packs load the same profile)
        os.environ["CROSSBOT_TRIAL_PROFILE"] = trial_profile
    else:
        os.environ.pop("CROSSBOT_TRIAL_PROFILE", None)
    from ....core.resume import load_resumes
    from ....core.world import SymbolicWorld
    from ....memory.events import EventLog
    from ....memory.store_neo4j import Neo4jStore
    from ....skills.catalog import load_catalog
    from ....skills.registry import load_registry
    from ....tasks import handover as H
    from ....runtime.logclient import HandoverLog
    if timeout_s == "default":                # live team runs: no run timeout (Dhruv stops them); symbolic keeps 1500 s
        timeout_s = None if backend == "live" else 1500
    if timeout_s is not None and timeout_s <= 0:
        timeout_s = None
    out = Path(out_dir); (out / "logs").mkdir(parents=True, exist_ok=True)
    pack, cat = load_envpack(pack_name, trial_profile or ""), load_catalog()
    world = SymbolicWorld(pack, load_resumes(), cat, load_registry(pack.registry))
    world.arm_policy = "selected" if mode == "team" else "nearest"      # F3: team mode checks the planner's arm, never picks one
    robots = robots or list(world.R)
    key = secrets.token_hex(16)
    if backend == "live":
        from .live import CoreLiveWorldServer       # forwards the planner's arm (B5)
        CoreLiveWorldServer.live_dir, CoreLiveWorldServer.routes = Path(live_dir), dict(live_routes or {})
        # each team process may reach ITS OWN executor's interface (pose estimate, speed.json) for formation spacing
        os.environ["CROSSBOT_LIVE_DIR"] = str(Path(live_dir).resolve())
        os.environ["CROSSBOT_LIVE_ROUTES"] = ",".join(f"{r}={e}" for r, e in dict(live_routes or {}).items())
        CoreLiveWorldServer.pack_types = {e.id: e.type for e in pack.load_priors().entities}   # declared vocabulary only, no poses
        srv = CoreLiveWorldServer(world, key.encode()).start()
    else:
        from ....runtime.world_service import WorldServer
        srv = WorldServer(world, key.encode()).start()
    ns = ns or f"test:agent_teams:{int(time.time())}:{secrets.token_hex(4)}"
    if not ns.startswith("test:agent_teams:"):
        raise SystemExit(f"namespace {ns!r} refused: team runs only write test:agent_teams:* namespaces of the shared database")
    store = Neo4jStore.from_env()
    log = HandoverLog(EventLog(store, ns))
    teams = dict(teams or {})
    procs, priors, preintake_log = {}, None, []
    if backend == "live":
        keep_ns = True                       # live runs keep their namespace: the backend proof reads it back
    joined = None
    if request_kind is None:                 # joining an existing run's namespace (e.g. G1 after the xArm run): start at its current seq
        prior = log.poll_all(after_seq=0, limit=100000) or []
        cursor_join = max([int(e.get("seq") or 0) for e in prior] or [0])
        joined = {"seq": cursor_join, "events": len(prior),
                  "terminal_tasks": sorted(x["task_id"] for x in log.tasks() if x.get("status") not in ("offered", "claimed", "accepted", "in_progress")),
                  "open_tasks": [{"task_id": x["task_id"], "kind": task_kind_of(x), "status": x.get("status")} for x in log.tasks()
                                 if x.get("status") in ("offered", "claimed", "accepted", "in_progress")]}
    t0 = time.time(); timeline, cursor = [], (joined or {}).get("seq", 0)
    if joined:
        timeline.append({"kind": "joined_namespace", **joined, "t": time.time()})
    try:
        scen = []
        if backend == "live":
            from ....memory.canvas import SharedCanvas
            cv = SharedCanvas(store, ns)
            priors = seed_layout_priors(pack, cv, join=bool(joined and joined["events"])) if layout_priors == "pack" else {"entities": 0, "facts": [], "skipped": f"--layout-priors {layout_priors}"}
            for sc in scenario or []:            # scenario inputs standing in for another robot (e.g. Go2's guest registration)
                if sc.get("entity"):
                    cv.g.add_entity(sc["entity"], sc.get("type", "object"), sc.get("label") or sc["entity"].replace("_", " "), [],
                                    {"registered_from": {"source": "scenario", "observer": "launcher", "t": time.time()}}, time.time())
                if sc.get("fact"):
                    p_, s_, o_ = sc["fact"]
                    cv.g.assert_fact(s_, p_, o_, time.time(), observer="launcher", source="scenario", evidence=["launcher --scenario"])
                scen.append(sc)
            t_ready = time.time()
            for r_, ex_ in dict(live_routes or {}).items():   # executors must be up before the robots start acting
                rp = Path(live_dir) / ex_ / "ready.json"
                while not rp.exists() and time.time() - t_ready < ready_wait_s:
                    time.sleep(2.0)
                timeline.append({"kind": "live_executor_ready" if rp.exists() else "live_executor_missing", "robot": r_, "executor": ex_,
                                 "t": time.time(), "waited_s": round(time.time() - t_ready, 1)})
            if preintake:
                preintake_log = preintake_observe(srv, cv, pack, dict(live_routes or {}))
                # e2ediag_8 root cause (a): the pre-intake inspect measured the xArm station (incl. its declared calibration), but
                # only its facts reached memory; the team never saw the receipt and safety vetoed the first pick ('station arm
                # calibration not declared'). Each robot gets its own receipt in its state dir (local/<robot>/preintake_receipt.json,
                # path in ctx.extra['preintake_receipt']); the robot's team decides what to use from it. Labelled PREINTAKE as before.
                for x in preintake_log:
                    rc = x.pop("_receipt", None)
                    if rc is not None and x.get("success"):
                        try:
                            pd = Path(out) / "local" / x["robot"]; pd.mkdir(parents=True, exist_ok=True)
                            (pd / "preintake_receipt.json").write_text(json.dumps({"robot": x["robot"], "executor": x.get("executor"),
                                "skill": x.get("skill"), "target": x.get("target"), "t": x.get("t"), "source": "launch.preintake_observe (PREINTAKE)",
                                "receipt": rc}, default=str))
                            x["receipt_file"] = str(pd / "preintake_receipt.json")
                        except Exception as ex_w:
                            x["receipt_write_error"] = f"{type(ex_w).__name__}: {str(ex_w)[:160]}"
                timeline += [{"kind": "preintake", **x} for x in preintake_log]
        procs = {r: spawn(r, pack_name, ns, srv.address, key, out, teams.get(r, EXAMPLE), (timeout_s + 120) if timeout_s else 10 ** 9, planner, approvals, mode, backend)
                 for r in robots}
        online = set()
        while time.time() - t0 < 120 and len(online) < len(robots):
            for e in log.poll_all(after_seq=cursor):
                cursor = max(cursor, int(e.get("seq") or 0)); timeline.append(e)
                if e.get("kind") == "robot_online":
                    online.add(e.get("producer"))
            time.sleep(0.5)
        root = None
        if request_kind:
            payload = H.make_payload(pack, request_kind, params)
            t_req = time.time()
            while time.time() - t_req < 120 and not all(log.log.entity_exists(r) for r in payload["refs"]):
                time.sleep(1.0)
            root = H.task_id_for(HARNESS, request_kind, payload["params"], ns)
            log.offer(root, request_kind, HARNESS, recipient=None, required_capabilities=payload["required_skills"], refs=payload["refs"],
                      evidence=[], causes=[], payload=payload, event_id=f"{root}:offer")
        pending = list(events or [])           # [{"at_s": 30, "set_fact": [s, p, o]}]: PRIVILEGED scenario events (a guest arrives)
        done, quiet_since, offer_since, host_check_t = None, None, None, 0.0
        threads_idle_since, settle_waits = None, []      # task threads still running finish()/follow-ons when the tree looked settled
        OPEN = ("offered", "claimed", "accepted", "in_progress")
        while (timeout_s is None or time.time() - t0 < timeout_s) and done is None:
            if done_event is None and root and not done_task:     # team mode default: the request's task tree has settled (no pack event needed)
                ts = log.tasks()
                rt = next((x for x in ts if x["task_id"] == root), None)
                if rt and rt.get("status") not in OPEN and not any(x.get("status") in OPEN for x in ts):
                    quiet_since = quiet_since or time.time()
                    th = active_task_threads(out, procs)
                    if th["active"]:
                        threads_idle_since = None
                        if not settle_waits or settle_waits[-1]["active"] != th["active"]:
                            settle_waits.append({"t": time.time(), "active": th["active"], "duty": th["duty"], "stale": th["stale"]})
                            timeline.append({"kind": "settle_wait_active_thread", **settle_waits[-1]})
                        if time.time() - quiet_since >= settle_wait_s:     # bounded: end LABELLED, never as a clean settle
                            done = {"kind": "settled_with_active_thread", "root_status": rt.get("status"), "active": th["active"],
                                    "duty": th["duty"], "stale": th["stale"], "waited_s": round(time.time() - quiet_since, 1),
                                    "settle_wait_s": settle_wait_s, "t": time.time()}
                            timeline.append({"kind": "settled_with_active_thread", **{k_: done[k_] for k_ in ("active", "waited_s")}, "t": time.time()})
                    else:
                        threads_idle_since = threads_idle_since or time.time()
                        # quiet_s after the tree settled AND after the last task thread ended: a follow-on offered at the end of
                        # finish() is in the EventLog before the thread clears 'active', so the next tree check sees it and resets
                        if time.time() - quiet_since >= quiet_s and time.time() - threads_idle_since >= (quiet_s if settle_waits else 0.0):
                            done = {"kind": "tasks_settled", "root_status": rt.get("status"), "t": time.time()}
                            if settle_waits or th["duty"] or th["stale"]:
                                done.update({"waited_for_threads": settle_waits, "duty": th["duty"], "stale": th["stale"],
                                             "waited_s": round(time.time() - quiet_since, 1)})
                else:
                    quiet_since, threads_idle_since = None, None
            for ev in list(pending):
                if time.time() - t0 >= float(ev.get("at_s", 0)):
                    if backend == "live":       # no symbolic world edits in live runs
                        pending.remove(ev); timeline.append({"kind": "scenario_event_ignored_live", **ev, "t": time.time()}); continue
                    srv.handle("set_fact", *ev["set_fact"]); pending.remove(ev); timeline.append({"kind": "scenario_event", **ev, "t": time.time()})
            if done_task and done is None:      # stop when a task of this kind (not already terminal at join) reaches a terminal state
                old_terminal = set((joined or {}).get("terminal_tasks") or [])
                hit = next((x for x in log.tasks() if task_kind_of(x) == done_task and x["task_id"] not in old_terminal and x.get("status") not in OPEN), None)
                if hit:
                    done = {"kind": "task_terminal:" + done_task, "task_id": hit["task_id"], "status": hit.get("status"), "t": time.time()}
            if done_offer and done is None:     # partial-team runs: stop once the team has offered the follow-on (e.g. deliver_tray)
                hit = next((x for x in log.tasks() if task_kind_of(x) == done_offer), None)
                if hit:
                    offer_since = offer_since or time.time()
                    if time.time() - offer_since >= quiet_s:
                        done = {"kind": "offered:" + done_offer, "task_id": hit.get("task_id"), "status": hit.get("status"), "t": time.time()}
            if backend == "live" and live_routes and done is None and time.time() - host_check_t >= 2.0:
                host_check_t = time.time()      # the host was stopped (STOP file / window closed): end the run, no more planner calls
                why_ = host_stop_reason(live_dir, live_routes, t0, getattr(srv, "results", None))
                if why_:
                    done = {"kind": "host_stopped", "why": why_, "t": time.time()}
                    timeline.append({"kind": "host_stopped", "why": why_, "t": time.time()})
            for e in log.poll_all(after_seq=cursor):
                cursor = max(cursor, int(e.get("seq") or 0)); timeline.append(e)
                if done_event and e.get("kind") == done_event:
                    done = e
            if all(p.poll() is not None for p in procs.values()):
                break
            time.sleep(0.5)
        time.sleep(2.0)
        for e in log.poll_all(after_seq=cursor, limit=2000):
            timeline.append(e)
        for p in procs.values():
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for p in procs.values():
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
        tasks = log.tasks()
        summ = summarize(out, robots, tasks, timeline)
        k = pack.handovers.get(request_kind) if request_kind else None
        envp = {**(params or {}), **(((done or {}).get("payload") or {}).get("params") or {})}
        truth = {}
        live_results = list(getattr(srv, "results", []) or [])
        for kk in ([] if backend == "live" else ([k] if k else []) + [pack.handovers[x] for x in pack.handovers if x != request_kind]):
            for c in kk.success:
                a = H.subst(c, {**(H.make_payload(pack, request_kind, params)["params"] if request_kind else {}), **envp})
                if not H.unbound(a):
                    truth[a] = srv.handle("truth", a)
        from ....memory.store_neo4j import read_env
        nenv = read_env()
        if backend == "live":
            refused = list(getattr(srv, "refused", []) or [])
            if preintake_log:
                summ["fallbacks"]["preintake"] = {"id": "PREINTAKE", "where": "launch.preintake_observe",
                                                  "why": "the launcher (not an agent) asked each live executor to look once before the request, so the "
                                                         "request's refs exist as perceived entities; results are measured, ids projected to pack ids",
                                                  "calls": preintake_log}
            if scen:
                summ["fallbacks"]["scenario"] = {"id": "SCENARIO", "where": "launch --scenario",
                                                 "why": "inputs another robot would provide in a full run (not perceived in this run)", "items": scen}
            if priors and priors["facts"]:
                summ["fallbacks"]["priors"] = {"id": "PRIOR-layout", "where": "launch.seed_layout_priors",
                                               "why": "object start placements taken from the layout map, not perceived", "facts": priors["facts"]}
            from .readback import readback
            rb = {"all": readback(ns), **{r_: readback(ns, r_) for r_ in sorted(set(robots) | {"go2"})}}
            (out / "readback.json").write_text(json.dumps(rb, indent=1, default=str))
        report = {"env_pack": pack_name, "trial_profile": pack.profile, "planner_provider": os.environ.get("CROSSBOT_PLANNER_PROVIDER", "local"), "namespace": ns, "backend": backend, "mode": mode, "fallbacks": summ["fallbacks"], "joined": joined,
                  "done": done,
                  "neo4j": {"uri": nenv.get("NEO4J_URI"), "database": nenv.get("NEO4J_DATABASE", "neo4j"), "namespace": ns, "kept": keep_ns},
                  "live": None if backend != "live" else {"routes": dict(live_routes or {}), "live_dir": str(live_dir), "refused_by_bridge": refused,
                           "results": [{k_: x.get(k_) for k_ in ("robot", "skill", "params", "seq", "success", "failure_reason", "facts", "fallbacks",
                                                                   "evidence", "arm_sent", "bridge_wait_s", "measured")} for x in live_results],
                           "priors_seeded": priors, "readback": "readback.json"}, "request": {"task_id": root, "kind": request_kind, "params": params},
                  "robots": robots, "teams": {r: teams.get(r, EXAMPLE) for r in robots}, "planner": planner, "wall_s": round(time.time() - t0, 1),
                  "done_event": done, "execution_mode": "privileged_evaluation", "physics_or_hardware_success": backend == "live",
                  "privileged_ground_truth": truth if backend != "live" else "live run: see live.results[].measured truth_* (scoring only)", "world_calls_by_robot": {r: sum(1 for c in srv.handle("calls") if c[0] == r and c[1] == "execute") for r in robots},
                  "tasks": tasks, "timeline": timeline, "summary": summ}
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
        short = {k_: report[k_] for k_ in ("namespace", "wall_s", "privileged_ground_truth", "world_calls_by_robot")}
        short.update({"mode": mode, "fallbacks": summ["fallbacks"], "done": done, "settle": ({"outcome": (done or {}).get("kind"), "active_at_end": (done or {}).get("active"), "waited_for_threads": settle_waits} if (settle_waits or (done or {}).get("kind") == "settled_with_active_thread") else None), "delivered_ground_truth": all(truth.values()) if truth else None, "n_agents_total": summ["n_agents_total"], "n_agents_ran": summ["n_agents_ran"],
                      "handovers": summ["handovers"], "transitions": dict(summ["handover_transitions"]),
                      "per_robot": {r: {k_: p[k_] for k_ in ("n_agents", "agents_that_ran", "visits_per_agent", "planner_calls", "vetoes", "errors",
                                                         "loop_guards", "duty_decisions", "follow_on_decisions", "follow_ons_not_offered", "unregistered_refs")}
                                    for r, p in summ["per_robot"].items()}})
        (out / "summary.json").write_text(json.dumps(short, indent=1, default=str))
        return report
    finally:
        for c in procs.values():
            if c.poll() is None:
                c.kill()
        srv.close()
        if not keep_ns:
            store.wipe_namespace(ns)
        store.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-pack", default="coffee_lab"); ap.add_argument("--request", default="serve_coffee")
    ap.add_argument("--params", default="{}"); ap.add_argument("--out", required=True)
    ap.add_argument("--teams", nargs="*", default=[], help="robot=module:factory")
    ap.add_argument("--robots", nargs="*"); ap.add_argument("--timeout", type=float, default=None, help="run timeout s; default none for live, 1500 for symbolic; <=0 = none")
    ap.add_argument("--done-event", default=None, help="stop on this published event (baseline: delivered); team default: task tree settled")
    ap.add_argument("--mode", default="team", choices=["team", "baseline"]); ap.add_argument("--backend", default="symbolic", choices=["symbolic", "live"])
    ap.add_argument("--predictor", default="model", choices=["model", "rules-baseline"],
                    help="outcome predictor of every robot's check node: model (Cosmos, default) | rules-baseline (labelled RQ2 baseline only)")
    ap.add_argument("--live-dir"); ap.add_argument("--live-route", nargs="*", default=[], help="robot=executor")
    ap.add_argument("--planner", default="qwen", choices=["qwen", "none"]); ap.add_argument("--approvals", default="auto", choices=["auto", "file"])
    ap.add_argument("--events", default="[]"); ap.add_argument("--keep-ns", action="store_true")
    ap.add_argument("--ns", default=None, help="run namespace (test:agent_teams:*), shared with live executors via CROSSBOT_MEMORY_NS")
    ap.add_argument("--scenario", default="[]", help='JSON list [{"entity":"guest_1","type":"person","fact":["sitting_at","guest_1","table_a"]}]')
    ap.add_argument("--settle-wait", type=float, default=300.0, help="team mode: max seconds to wait, after the task tree settled, for a "
                    "robot still inside a task thread (finish/follow-ons); the run then ends labelled settled_with_active_thread")
    ap.add_argument("--done-offer", default=None, help="stop once a task of this kind has been offered (partial-team runs)")
    ap.add_argument("--ready-wait", type=float, default=600.0)
    ap.add_argument("--done-task", default=None, help="stop when a task of this kind reaches a terminal state (joined runs: one not terminal at join)")
    ap.add_argument("--no-preintake", action="store_true", help="live runs: skip the launcher's one pre-intake look per executor")
    ap.add_argument("--layout-priors", default="pack", choices=["pack", "none"], help="none for scenes that are not the pack layout (e.g. station scene 788)")
    ap.add_argument("--trial-profile", default=None, help="named pack profile (envs/<pack>/pack.yaml profiles), e.g. sim-fill-unverified")
    ap.add_argument("--planner-provider", default=None, choices=["local", "openrouter"],
                    help="sets CROSSBOT_PLANNER_PROVIDER for every robot process (openrouter: pinned model, key from the environment, fail closed)")
    a = ap.parse_args(argv)
    os.environ["CROSSBOT_PREDICTOR"] = a.predictor          # inherited by every robot process (proc.py -> TeamContext.predictor)
    os.environ["CROSSBOT_TEAM_MODE"] = a.mode
    try:                                                     # what this run enables (zero-rule report), next to the summary
        from .zero_rule import report as _zr
        Path(a.out).mkdir(parents=True, exist_ok=True)
        Path(a.out, "zero_rule_launch.json").write_text(json.dumps(_zr(a.predictor), indent=1), encoding="utf-8")
    except Exception as ex:
        print(f"zero_rule report failed: {type(ex).__name__}: {ex}", flush=True)
    if a.planner_provider:
        os.environ["CROSSBOT_PLANNER_PROVIDER"] = a.planner_provider
    def _json_arg(v):                         # "@path" reads the JSON from a file (Windows PowerShell 5.1 strips quotes)
        return json.loads(open(v[1:], encoding="utf-8-sig").read() if isinstance(v, str) and v.startswith("@") else v)
    rep = run(a.env_pack, None if a.request in ("", "none") else a.request, _json_arg(a.params), a.out, robots=a.robots,
              teams=dict(x.split("=", 1) for x in a.teams), timeout_s="default" if a.timeout is None else a.timeout, done_event=a.done_event, backend=a.backend,
              live_dir=a.live_dir, live_routes=dict(x.split("=", 1) for x in a.live_route), planner=a.planner, approvals=a.approvals,
              keep_ns=a.keep_ns, events=_json_arg(a.events), mode=a.mode, ns=a.ns, scenario=_json_arg(a.scenario),
              done_offer=a.done_offer, settle_wait_s=a.settle_wait, ready_wait_s=a.ready_wait, layout_priors=a.layout_priors, preintake=not a.no_preintake, done_task=a.done_task,
              trial_profile=a.trial_profile)
    print(Path(a.out, "summary.json").read_text())


if __name__ == "__main__":
    main()
