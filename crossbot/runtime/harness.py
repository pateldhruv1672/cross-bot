"""Launch / monitor harness for the decentralized runtime (tests and demos only).

It starts the body backend (symbolic world), one OS process per robot (crossbot.runtime.robot), posts the EXTERNAL
request the way a person or operator would (one offer, producer='operator'), then only watches the handover log and
memory. It never claims, accepts, allocates or orders work; the final report checks that from the log itself.
Fault injection for protocol tests: kill/restart a robot process at a chosen event, move a guest mid-run.
"""
from __future__ import annotations
import argparse, json, os, secrets, signal, subprocess, sys, time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
HARNESS = "operator"


def spawn(robot, pack, ns, world_addr, key, state_dir, agents, log_dir, max_s):
    env = dict(os.environ, CROSSBOT_WORLD_KEY=key, PYTHONUNBUFFERED="1")
    env.pop("PYTHONPATH", None)
    out = open(Path(log_dir) / f"{robot}.log", "a")
    cmd = [sys.executable, "-m", "crossbot.runtime.robot", "--robot", robot, "--pack", pack, "--ns", ns,
           "--world", f"{world_addr[0]}:{world_addr[1]}", "--state-dir", str(state_dir), "--agents", agents, "--max-s", str(max_s), "--execution-mode", "privileged_evaluation"]
    return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT)


def run(pack_name: str, request_kind: str, params: Dict[str, Any], out_dir: str, *, robots: Optional[List[str]] = None,
        agents: str = "pinned", timeout_s: float = 600, done_event: str = "delivered", faults: Optional[List[Dict[str, Any]]] = None,
        ns: Optional[str] = None, keep_ns: bool = False) -> Dict[str, Any]:
    from ..core.envpack import load_envpack
    from ..core.resume import load_resumes
    from ..core.world import SymbolicWorld
    from ..memory.events import EventLog
    from ..memory.store_neo4j import Neo4jStore
    from ..skills.catalog import load_catalog
    from ..skills.registry import load_registry
    from ..tasks import handover as H
    from .logclient import HandoverLog
    from .world_service import WorldServer

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    pack, cat = load_envpack(pack_name), load_catalog()
    reg, res = load_registry(pack.registry), load_resumes()
    world = SymbolicWorld(pack, res, cat, reg)
    robots = robots or list(world.R)
    key = secrets.token_hex(16)
    srv = WorldServer(world, key.encode()).start()
    ns = ns or f"test:arch_rt:{int(time.time())}:{secrets.token_hex(4)}"
    if not ns.startswith("test:arch_rt:"):
        raise ValueError("the symbolic protocol harness only accepts disposable test:arch_rt: namespaces")
    store = Neo4jStore.from_env()
    if store.run("MATCH (n {ns:$ns}) RETURN 1 AS present LIMIT 1", ns=ns):
        raise ValueError("namespace already exists; refusing to overwrite another run")
    validator = lambda kind, p, refs: ("; ".join(H.validate_payload(pack, p, known=refs)) or None) if p.get("schema") else None
    log = HandoverLog(EventLog(store, ns, validator=validator))
    procs = {}
    try:
        procs = {r: spawn(r, pack_name, ns, srv.address, key, out / "local", agents, out / "logs", timeout_s + 60) for r in robots}
        faults = list(faults or [])
        t0 = time.time()
        timeline, cursor, online = [], 0, set()
        while time.time() - t0 < 60 and len(online) < len(robots):        # wait for every robot to announce itself
            for e in log.poll_all(after_seq=cursor):
                cursor = max(cursor, int(e.get("seq") or 0)); timeline.append(e)
                if e.get("kind") == "robot_online":
                    online.add(e.get("producer"))
            time.sleep(0.5)
        payload = H.make_payload(pack, request_kind, params)       # authoring check; offer still requires refs in memory
        t_req = time.time()                       # the operator can only refer to things the robots' memory already knows
        while time.time() - t_req < 120 and not all(log.log.entity_exists(r) for r in payload["refs"]):
            for e in log.poll_all(after_seq=cursor):
                cursor = max(cursor, int(e.get("seq") or 0)); timeline.append(e)
            time.sleep(1.0)
        root = H.task_id_for(HARNESS, request_kind, payload["params"], ns)
        log.offer(root, request_kind, HARNESS, recipient=None, required_capabilities=payload["required_skills"], refs=payload["refs"],
                  evidence=[], causes=[], payload=payload, event_id=f"{root}:offer")
        done, fired = None, []
        while time.time() - t0 < timeout_s and done is None:
            for e in log.poll_all(after_seq=cursor):
                cursor = max(cursor, int(e.get("seq") or 0)); timeline.append(e)
                if e.get("kind") == done_event:
                    done = e
                for f in list(faults):
                    if f.get("at_kind") == e.get("kind") and (f.get("task_kind") in (None, (e.get("payload") or {}).get("kind"), e.get("task_kind")))\
                            and f.get("robot") in (None, e.get("producer"), e.get("agent")):
                        faults.remove(f); fired.append({**f, "t": round(time.time() - t0, 1), "seq": e.get("seq")})
                        r = f["kill"] if "kill" in f else None
                        if r:
                            procs[r].kill(); procs[r].wait()
                            if f.get("restart_after_s") is not None:
                                time.sleep(f["restart_after_s"])
                                procs[r] = spawn(r, pack_name, ns, srv.address, key, out / "local", agents, out / "logs", timeout_s + 60)
                        if "move" in f:
                            srv.handle("set_fact", *f["move"])
            for r, p in procs.items():
                if p.poll() is not None and not any(f2.get("kill") == r and "restart_after_s" not in f2 for f2 in fired):
                    pass
            time.sleep(0.5)
        time.sleep(1.0)
        for e in log.poll_all(after_seq=cursor, limit=1000):
            timeline.append(e)
        for p in procs.values():
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for p in procs.values():
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
        tasks = log.tasks()
        harness_acts = [e for e in timeline if e.get("producer") == HARNESS and e.get("kind") != "offer"]
        report = {
            "env_pack": pack_name, "namespace": ns, "request": {"task_id": root, "kind": request_kind, "params": payload["params"]},
            "robots": robots, "agents": agents, "wall_s": round(time.time() - t0, 1), "done_event": done,
            "faults_fired": fired, "faults_not_fired": faults,
            "harness_transitions_other_than_offer": harness_acts,
            "tasks": tasks, "timeline": timeline,
            "world_calls_by_robot": {r: sum(1 for c in srv.handle("calls") if c[0] == r and c[1] == "execute") for r in robots},
            "execution_mode": "privileged_evaluation", "backend": "symbolic_world", "physics_or_hardware_success": False,
        "privileged_evaluation_ground_truth": {c: srv.handle("truth", H.subst(c, {**payload["params"], **(((done or {}).get("payload") or {}).get("params") or {})}))
                             for k in [pack.handovers[request_kind]] for c in k.success if not H.unbound(H.subst(c, {**payload["params"], **(((done or {}).get("payload") or {}).get("params") or {})}))},
            "journals": {r: [json.loads(x) for x in (out / "local" / r / "journal.jsonl").read_text().splitlines()] if (out / "local" / r / "journal.jsonl").exists() else []
                         for r in robots},
        }
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
        return report
    finally:
        for child in procs.values():
            if child.poll() is None:
                child.terminate()
        for child in procs.values():
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
        srv.close()
        if not keep_ns:
            store.wipe_namespace(ns)
        store.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-pack", default="coffee_lab"); ap.add_argument("--request", default="serve_coffee")
    ap.add_argument("--params", default="{}"); ap.add_argument("--out", required=True)
    ap.add_argument("--agents", choices=["pinned", "llm", "cosmos"], default="pinned"); ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--faults", default="[]", help='JSON list, e.g. [{"at_kind":"claimed","task_kind":"deliver_tray","kill":"g1","restart_after_s":3}]')
    ap.add_argument("--done-event", default="delivered"); ap.add_argument("--robots", nargs="*")
    ap.add_argument("--keep-ns", action="store_true")
    a = ap.parse_args(argv)
    rep = run(a.env_pack, a.request, json.loads(a.params), a.out, robots=a.robots, agents=a.agents, timeout_s=a.timeout,
              done_event=a.done_event, faults=json.loads(a.faults), keep_ns=a.keep_ns)
    print(json.dumps({k: rep[k] for k in ("namespace", "wall_s", "done_event", "faults_fired", "harness_transitions_other_than_offer", "privileged_evaluation_ground_truth", "world_calls_by_robot")}, indent=1, default=str))


if __name__ == "__main__":
    main()
