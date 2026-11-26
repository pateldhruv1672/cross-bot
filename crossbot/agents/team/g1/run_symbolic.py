"""Symbolic-world scenarios for the G1 LangGraph team, with the other robots' own runtime processes.

The G1 runs its LangGraph team (crossbot.agents.team.g1:build_team on the core RobotTeam API); the xArm and the Go2 run
their existing runtime processes (crossbot.runtime.robot, recipe baseline, labelled) as counterparts until their teams merge.
The world service is the symbolic world (privileged ground truth, labelled privileged_evaluation); every robot is its
own OS process; the shared memory canvas and the handover log live in a disposable Neo4j namespace (test:arch_rt:...).
The driver acts only as (a) the operator who offers ONE deliver_tray task and (b) the labelled test fixture that sets up
the world and injects faults. It never claims, accepts, plans or executes for any robot.

Scenarios
  fresh        guest seated and observed recently by the Go2; deliver_tray offered; G1 team claims and delivers.
  stale_moved  Go2 observes the guest at table A, then is paused (busy/offline); the guest moves to table B unseen;
               after the sitting_at fact is older than its 60 s bound, deliver_tray is offered. The G1 team must not
               deliver to table A from stale memory: it has to get a fresh observation (its own survey or a
               locate_person request answered by the Go2 once resumed) and deliver to table B.
Setup (labelled): the cup is placed on the tray with coffee in the world before the robots start (what the xArm's
serve_coffee produces); the xArm runtime observes it on start-up, so the facts enter memory from a robot, not the driver.

    python -m crossbot.agents.team.g1.run_symbolic --scenario stale_moved --out runs/g1team/stale1
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[4]


def spawn_runtime(robot, pack, ns, addr, key, state_dir, log_dir, max_s, agents="pinned"):
    env = dict(os.environ, CROSSBOT_WORLD_KEY=key, PYTHONUNBUFFERED="1"); env.pop("PYTHONPATH", None)
    out = open(Path(log_dir) / f"{robot}.log", "a")
    cmd = [sys.executable, "-m", "crossbot.runtime.robot", "--robot", robot, "--pack", pack, "--ns", ns, "--world", f"{addr[0]}:{addr[1]}",
           "--state-dir", str(state_dir), "--agents", agents, "--max-s", str(max_s), "--execution-mode", "privileged_evaluation"]
    return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT)


def spawn_g1_team(pack, ns, addr, key, state_dir, log_dir, max_s):
    """The G1 team process: the core team process (crossbot.agents.team.core.proc) with this directory's build_team."""
    env = dict(os.environ, CROSSBOT_WORLD_KEY=key, PYTHONUNBUFFERED="1"); env.pop("PYTHONPATH", None)
    out = open(Path(log_dir) / "g1_team.log", "a")
    cmd = [sys.executable, "-m", "crossbot.agents.team.core.proc", "--robot", "g1", "--pack", pack, "--ns", ns, "--world", f"{addr[0]}:{addr[1]}",
           "--state-dir", str(state_dir), "--team", "crossbot.agents.team.g1:build_team", "--max-s", str(max_s)]
    return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT)


def run(scenario: str, out_dir: str, timeout_s: float = 900, pack_name: str = "coffee_lab", person: str = "guest_1", cup: str = "mug_1",
        stale_age_s: float = 75.0, resume_go2_after_s: float = 30.0, moved_to: str = "table_b") -> Dict[str, Any]:
    from crossbot.core.envpack import load_envpack
    from crossbot.core.resume import load_resumes
    from crossbot.core.world import SymbolicWorld
    from crossbot.memory.canvas import SharedCanvas
    from crossbot.memory.events import EventLog
    from crossbot.memory.store_neo4j import Neo4jStore
    from crossbot.runtime.logclient import HandoverLog
    from crossbot.runtime.world_service import WorldServer
    from crossbot.skills.catalog import load_catalog
    from crossbot.skills.registry import load_registry
    from crossbot.tasks import handover as H

    out = Path(out_dir); (out / "logs").mkdir(parents=True, exist_ok=True)
    pack, cat = load_envpack(pack_name), load_catalog()
    world = SymbolicWorld(pack, load_resumes(), cat, load_registry(pack.registry))
    key = secrets.token_hex(16)
    srv = WorldServer(world, key.encode()).start()
    ns = f"test:arch_rt:{int(time.time())}:{secrets.token_hex(4)}"
    store = Neo4jStore.from_env()
    log = HandoverLog(EventLog(store, ns))
    canvas = SharedCanvas(store, ns)
    t0 = time.time()
    marks: List[Dict[str, Any]] = []
    mark = lambda what, **kw: (marks.append({"t": round(time.time() - t0, 1), "what": what, **kw}), print(f"[driver {time.time() - t0:6.1f}s] {what} {kw}", flush=True))
    true_table = None
    # labelled setup: the world state a finished serve_coffee leaves (cup with coffee on the tray at the station)
    srv.handle("set_fact", cup, "on", "tray"); srv.handle("set_fact", cup, "contents", "coffee")
    mark("setup: cup with coffee on the tray (labelled world fixture)")
    procs = {}
    try:
        procs["xarm7_bimanual"] = spawn_runtime("xarm7_bimanual", pack_name, ns, srv.address, key, out / "local", out / "logs", timeout_s + 60)
        procs["go2"] = spawn_runtime("go2", pack_name, ns, srv.address, key, out / "local", out / "logs", timeout_s + 60)
        procs["g1"] = spawn_g1_team(pack_name, ns, srv.address, key, out / "local", out / "logs", timeout_s + 60)
        timeline, cursor = [], 0

        def pump():
            nonlocal cursor
            for e in log.poll_all(after_seq=cursor):
                cursor = max(cursor, int(e.get("seq") or 0)); timeline.append(e)
                if e.get("kind") in ("offer", "claim", "accept", "release", "reject", "complete", "fail", "delivered", "person_located", "robot_online"):
                    mark("log", kind=e.get("kind"), producer=e.get("producer"), task=e.get("task_id"), task_kind=e.get("task_kind"),
                         reason=(e.get("reason") or "")[:160])

        def mem_fact(s, p):
            canvas.g.reload()
            fs = [f for f in canvas.g.facts.values() if f.subject == s and f.predicate == p and f.valid_to is None]
            return max(fs, key=H.confirmed_at) if fs else None

        while time.time() - t0 < 180:                     # robots online and the preconditions known to memory
            pump()
            if mem_fact(person, "sitting_at") and mem_fact(cup, "on") and mem_fact(cup, "contents"):
                break
            time.sleep(1.0)
        f = mem_fact(person, "sitting_at")
        mark("memory ready", sitting_at=getattr(f, "obj", None), cup_on=getattr(mem_fact(cup, "on"), "obj", None))
        true_table = getattr(f, "obj", None)
        if scenario == "stale_moved":
            os.kill(procs["go2"].pid, signal.SIGSTOP); mark("fault: go2 paused (busy/offline)")
            srv.handle("set_fact", person, "sitting_at", moved_to); true_table = moved_to
            mark(f"fault: {person} moved to {moved_to} (nobody observed it)")
            while time.time() - t0 < 600:
                pump()
                f = mem_fact(person, "sitting_at")
                if f is not None and time.time() - H.confirmed_at(f) > stale_age_s:
                    break
                time.sleep(1.0)
            mark("memory now stale", fact=f"sitting_at({person}, {f.obj})", age_s=round(time.time() - H.confirmed_at(f), 1))
        payload = H.make_payload(pack, "deliver_tray", {"cup": cup, "person": person}, known=set(canvas.g.entities) | set(canvas.g.regions))
        root = H.task_id_for("operator", "deliver_tray", payload["params"], ns)
        log.offer(root, "deliver_tray", "operator", recipient=None, required_capabilities=payload["required_skills"], refs=payload["refs"],
                  evidence=[], causes=[], payload=payload, event_id=f"{root}:offer")
        t_offer = time.time(); mark("operator offered deliver_tray", task=root)
        resumed, done = scenario != "stale_moved", None
        while time.time() - t0 < timeout_s and done is None:
            pump()
            for e in timeline:
                if e.get("kind") == "delivered" and e.get("task_id") == root:
                    done = e
            if not resumed:
                asked = any(e.get("kind") == "offer" and (e.get("payload") or {}).get("kind") == "locate_person" for e in timeline)
                if time.time() - t_offer > resume_go2_after_s and (asked or time.time() - t_offer > 2 * resume_go2_after_s):
                    os.kill(procs["go2"].pid, signal.SIGCONT); resumed = True; mark("fault cleared: go2 resumed", locate_person_requested=asked)
            time.sleep(1.0)
        time.sleep(2.0); pump()
        truth = {f"on(tray, {true_table})": srv.handle("truth", f"on(tray, {true_table})"),
                 f"delivered_to(tray, {person})": srv.handle("truth", f"delivered_to(tray, {person})"),
                 f"sitting_at({person}, {true_table})": srv.handle("truth", f"sitting_at({person}, {true_table})")}
        jr = out / "local" / "g1" / "team_journal.jsonl"
        journal = [json.loads(x) for x in jr.read_text().splitlines()] if jr.exists() else []
        calls = sorted((out / "local" / "g1" / "planner_calls").glob("*.txt")) if (out / "local" / "g1" / "planner_calls").exists() else []
        calls_n = len(calls) + sum(1 for x in journal if x.get("kind") == "claim_decision")
        used = {}
        for x in journal:
            if x.get("kind") == "fallback":
                k_ = (x.get("id"), x.get("where"))
                used.setdefault(k_, {"id": x.get("id"), "where": x.get("where"), "why": x.get("why"), "count": 0})["count"] += 1
        fallbacks = {"g1_team": list(used.values()),
                     "loop_guard_events": sum(1 for x in journal if x.get("kind") == "loop_guard"),
                     "unregistered_references": [x.get("items") for x in journal if x.get("kind") == "unregistered_reference"][-3:],
                     "labels_not_g1": [
                         {"what": "symbolic world backend", "why": "privileged ground truth, execution_mode privileged_evaluation (labelled)"},
                         {"what": "world fixture", "why": "cup with coffee placed on the tray before start (stands in for the xArm's serve_coffee)"},
                         {"what": "xArm and Go2 counterparts", "why": "crossbot.runtime.robot recipe baseline (--agents pinned); Go2 survey is the pack duty (F2, go2Team) until their teams merge"},
                         {"what": "route map", "why": "A* on the env pack's authored occupancy grid (labelled evaluation input; live SLAM map in deployment)"}]}
        report = {"scenario": scenario, "fallbacks": fallbacks, "namespace": ns, "wall_s": round(time.time() - t0, 1), "deliver_task": root, "delivered_event": done,
                  "true_table": true_table, "privileged_ground_truth": truth, "success": bool(done) and all(truth.values()),
                  "driver_marks": marks, "planner_calls": calls_n,
                  "agents_visited": sorted({x.get("agent") for x in journal if x.get("kind") == "route" and x.get("agent")}),
                  "route": [{k: x.get(k) for k in ("t", "agent", "note")} for x in journal if x.get("kind") == "route"],
                  "g1_world_calls": [c for c in srv.handle("calls") if c[0] == "g1" and c[1] == "execute"],
                  "tasks": log.tasks(), "timeline": timeline, "g1_journal": journal,
                  "execution_mode": "privileged_evaluation", "backend": "symbolic_world", "physics_or_hardware_success": False,
                  "counterparts": {"xarm7_bimanual": "crossbot.runtime.robot --agents pinned (idle observer)",
                                   "go2": "crossbot.runtime.robot --agents pinned (duty survey, locate_person)"}}
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
        return report
    finally:
        for p in procs.values():
            try:
                os.kill(p.pid, signal.SIGCONT)
            except Exception:
                pass
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for p in procs.values():
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
        srv.close()
        store.wipe_namespace(ns)
        store.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["fresh", "stale_moved"], default="fresh"); ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=900)
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))      # run the cleanup (children, namespace) on SIGTERM too
    rep = run(a.scenario, a.out, a.timeout)
    print(json.dumps({k: rep[k] for k in ("scenario", "wall_s", "success", "true_table", "privileged_ground_truth", "planner_calls", "fallbacks")}, indent=1, default=str))


if __name__ == "__main__":
    main()
