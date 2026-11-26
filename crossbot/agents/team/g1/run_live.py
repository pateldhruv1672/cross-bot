"""G1 team LIVE proof driver: the G1 LangGraph team (crossbot.agents.team.g1:build_team) drives the G1 live Isaac executor.

    python -m crossbot.agents.team.g1.run_live --out DIR --live-dir DIR --ready READY_JSON [--table table_a] [--timeout 1200]

Backend: crossbot.runtime.physics_bridge.LiveWorldServer with route g1=g1: every G1 skill call is written as cmd/<seq>.json to
<live-dir>/g1 and its res/<seq>.json (written by the Isaac executor) decides success; the symbolic world only keeps the
bookkeeping the physics result allows (labelled). Only the G1 runs (standalone lab-fixture scene; no xArm or Go2 process and
no symbolic stand-in for them). The driver is (a) the operator who offers ONE deliver_tray task and (b) labelled fixtures:
  - world pose of the G1 = the executor's measured ready.json robot_pose_lab (Isaac pelvis, odometry stand-in);
  - the cup on the tray with coffee (the executor scene has cups on the tray; contents are not simulated);
  - the guest's table in shared memory, written by "operator" with source operator_fixture (no Go2 in this scene).
Each is listed in report.json fallbacks/labels; none is presented as robot perception."""
from __future__ import annotations
import argparse, json, os, secrets, signal, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
LIVE_SKILLS = "navigate_to,pick,carry,place"


def planning_metrics(journal):
    """Planner calls and vetoes before each executed action (the first gap = before the first useful action)."""
    gaps, cur, t_start = [], {"planner_calls": 0, "vetoes": 0}, None
    for x in journal:
        k, ag, note = x.get("kind"), x.get("agent"), str(x.get("note") or "")
        t_start = t_start or x.get("t")
        if k in ("plan", "refresh_decision", "claim_decision"):
            cur["planner_calls"] += 1
        elif k == "route" and ag == "g1_safety" and note.startswith("veto"):
            cur["vetoes"] += 1
        elif k == "route" and ag in ("g1_skills", "g1_navigation") and (note.startswith("ok") or note.startswith("arrived") or note.startswith("NOT arrived") or note.startswith("failed")):
            gaps.append({**cur, "then": note[:120], "t": x.get("t")})
            cur = {"planner_calls": 0, "vetoes": 0}
    if cur["planner_calls"] or cur["vetoes"]:
        gaps.append({**cur, "then": "(no further executed action)"})
    return {"before_first_action": gaps[0] if gaps else cur, "gaps": gaps,
            "max_vetoes_in_a_gap": max([g["vetoes"] for g in gaps] or [0]),
            "keep_alives": sum(1 for x in journal if x.get("kind") == "keep_alive"),
            "budget_exhausted": [x.get("reason") for x in journal if x.get("kind") == "planning_budget_exhausted"],
            "remedies": sum(1 for x in journal if x.get("kind") == "remedy")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--live-dir", required=True); ap.add_argument("--ready", required=True)
    ap.add_argument("--table", default="table_a"); ap.add_argument("--person", default="guest_1"); ap.add_argument("--cup", default="mug_1")
    ap.add_argument("--timeout", type=float, default=1200)
    ap.add_argument("--seq-start", type=int, default=0, help="first cmd seq - 1 (the executor run keeps earlier seqs)"); ap.add_argument("--pack", default="coffee_lab")
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    from crossbot.core.envpack import load_envpack
    from crossbot.core.resume import load_resumes
    from crossbot.core.world import SymbolicWorld
    from crossbot.memory.canvas import SharedCanvas
    from crossbot.memory.events import EventLog
    from crossbot.memory.store_neo4j import Neo4jStore
    from crossbot.runtime.logclient import HandoverLog
    from crossbot.runtime.physics_bridge import LiveWorldServer
    from crossbot.skills.catalog import load_catalog
    from crossbot.skills.registry import load_registry
    from crossbot.tasks import handover as H
    from crossbot.agents.team.g1 import memory as M

    out = Path(a.out); (out / "logs").mkdir(parents=True, exist_ok=True)
    pack, cat = load_envpack(a.pack), load_catalog()
    world = SymbolicWorld(pack, load_resumes(), cat, load_registry(pack.registry))
    ready = json.loads(Path(a.ready).read_text())
    rp = ready["robot_pose_lab"]
    world.R["g1"]["pose"] = (float(rp[0]), float(rp[1]), float(rp[3]))          # measured executor pose (labelled)
    world.facts.add(a.cup, "on", "tray"); world.facts.add(a.cup, "contents", "coffee")
    key = secrets.token_hex(16)
    LiveWorldServer.live_dir, LiveWorldServer.routes, LiveWorldServer.timeout_s = Path(a.live_dir), {"g1": "g1"}, 900.0
    LiveWorldServer._seq = int(a.seq_start)
    srv = LiveWorldServer(world, key.encode()).start()
    ns = f"test:agent_teams:live:{int(time.time())}:{secrets.token_hex(4)}"
    store = Neo4jStore.from_env()
    log = HandoverLog(EventLog(store, ns))
    canvas = SharedCanvas(store, ns)
    t0 = time.time(); marks, timeline, cursor = [], [], 0
    def mark(what, **kw):
        marks.append({"t": round(time.time() - t0, 1), "what": what, **kw}); print(f"[driver {time.time() - t0:6.1f}s] {what} {kw}", flush=True)
    labels = [{"what": "G1 world pose", "why": f"set from executor ready.json robot_pose_lab {rp} ({ready.get('robot_pose_source')})"},
              {"what": "world fixture", "why": f"{a.cup} on tray with coffee (executor scene has cups on the tray; contents not simulated)"},
              {"what": "scene", "why": "standalone lab-fixture G1 executor scene, not the shared cafe; only the G1 runs"}]
    mark("setup", ready_pose=rp, ns=ns)
    env = dict(os.environ, CROSSBOT_WORLD_KEY=key, PYTHONUNBUFFERED="1", CROSSBOT_G1_LIVE_SKILLS=LIVE_SKILLS); env.pop("PYTHONPATH", None)
    fh = open(out / "logs" / "g1.log", "a")
    proc = subprocess.Popen([sys.executable, "-m", "crossbot.agents.team.core.proc", "--robot", "g1", "--pack", a.pack, "--ns", ns,
                             "--world", f"{srv.address[0]}:{srv.address[1]}", "--state-dir", str(out / "local"),
                             "--team", "crossbot.agents.team.g1:build_team", "--max-s", str(a.timeout + 60)],
                            cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
    done = None
    try:
        def pump():
            nonlocal cursor
            for e in log.poll_all(after_seq=cursor):
                cursor = max(cursor, int(e.get("seq") or 0)); timeline.append(e)
                if e.get("kind") in ("offer", "claim", "accept", "release", "reject", "complete", "fail", "delivered", "robot_online", "progress"):
                    mark("log", kind=e.get("kind"), producer=e.get("producer"), task=e.get("task_id"), reason=(e.get("reason") or "")[:200])
        while time.time() - t0 < 120 and not any(e.get("kind") == "robot_online" for e in timeline):
            pump(); time.sleep(0.5)
        time.sleep(3.0); canvas.g.reload()
        pri = M.priors(pack)
        fixtures = []
        for eid in (a.person, a.table, a.cup, "tray"):
            if eid not in canvas.g.entities and eid in pri:
                p = pri[eid]
                canvas.g.add_entity(eid, p.get("type") or "object", p.get("label") or eid.replace("_", " "), [],
                                    {**(p.get("attrs") or {}), "source": "operator_fixture (pack layout)"})
                fixtures.append(f"registered {eid} (operator_fixture, pack layout)")
        now = time.time()
        for s_, p_, o_ in ((a.cup, "on", "tray"), (a.cup, "contents", "coffee"), (a.person, "sitting_at", a.table)):
            have = [f for f in canvas.g.facts.values() if f.subject == s_ and f.predicate == p_ and f.valid_to is None and f.obj == o_]
            if not have or p_ == "sitting_at":
                canvas.g.assert_fact(s_, p_, o_, now, observer="operator", source="operator_fixture", evidence=["operator:live_proof_setup"])
                fixtures.append(f"{p_}({s_}, {o_}) written by operator (operator_fixture)")
        labels.append({"what": "shared-memory fixtures", "why": "; ".join(fixtures) or "none needed"})
        mark("memory fixtures", items=fixtures)
        payload = H.make_payload(pack, "deliver_tray", {"cup": a.cup, "person": a.person}, known=set(canvas.g.entities) | set(canvas.g.regions))
        root = H.task_id_for("operator", "deliver_tray", payload["params"], ns)
        log.offer(root, "deliver_tray", "operator", recipient=None, required_capabilities=payload["required_skills"], refs=payload["refs"],
                  evidence=[], causes=[], payload=payload, event_id=f"{root}:offer")
        mark("operator offered deliver_tray", task=root)
        while time.time() - t0 < a.timeout and done is None and proc.poll() is None:
            pump()
            for e in timeline:
                if e.get("kind") == "delivered" and e.get("task_id") == root:
                    done = e
                if e.get("kind") in ("release", "fail") and e.get("task_id") == root:
                    done = done or {"kind": e.get("kind"), "reason": e.get("reason")}
            time.sleep(1.0)
        time.sleep(3.0); pump()
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        j = [json.loads(x) for x in (out / "local" / "g1" / "team_journal.jsonl").read_text().splitlines() if x.strip()] \
            if (out / "local" / "g1" / "team_journal.jsonl").exists() else []
        used = {}
        for x in j:
            if x.get("kind") == "fallback" and not str(x.get("where") or "").startswith("skill layer"):   # executor ones are counted below
                k_ = (x.get("id"), x.get("where"))
                used.setdefault(k_, {"id": x.get("id"), "where": x.get("where"), "why": x.get("why"), "count": 0})["count"] += 1
        live = list(LiveWorldServer.results)
        for r in live:
            for f in r.get("fallbacks") or []:
                f = f if isinstance(f, dict) else {"id": str(f)}
                k_ = (f.get("id"), "executor " + str(r.get("skill")))
                used.setdefault(k_, {"id": f.get("id"), "where": "executor " + str(r.get("skill")) + ": " + str(f.get("where") or ""),
                                     "why": f.get("why"), "count": 0})["count"] += 1
        report = {"run": "g1 team live proof", "namespace": ns, "wall_s": round(time.time() - t0, 1), "delivered": bool(done and done.get("kind") == "delivered"),
                  "outcome": done, "live_dir": a.live_dir, "ready": ready, "live_commands": live,
                  "actions": [{k: r.get(k) for k in ("seq", "skill", "params", "success", "failure_reason", "sim_t0", "sim_t1", "wall_s", "bridge_wait_s")} for r in live],
                  "fallbacks": {"used": list(used.values()), "labels": labels,
                                "loop_guard_events": sum(1 for x in j if x.get("kind") == "loop_guard")},
                  "planning_metrics": planning_metrics(j),
                  "agents_visited": sorted({x.get("agent") for x in j if x.get("kind") == "route" and x.get("agent")}),
                  "route": [{k: x.get(k) for k in ("t", "agent", "note")} for x in j if x.get("kind") == "route"],
                  "planner_calls": sum(int(x.get("planner_calls") or 0) for x in j if x.get("kind") == "team_run") + sum(1 for x in j if x.get("kind") == "claim_decision"),
                  "driver_marks": marks, "timeline": timeline}
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
        print(json.dumps({k: report[k] for k in ("delivered", "wall_s", "actions", "fallbacks", "planning_metrics", "agents_visited", "planner_calls")}, indent=1, default=str))
        srv.close()
        try:
            store.wipe_namespace(ns)
        except Exception:
            pass
        store.close()


if __name__ == "__main__":
    main()
