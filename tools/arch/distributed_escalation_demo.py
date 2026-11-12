"""Distributed-contract demo for the per-robot agents (issue #12 follow-up, user contract 2026-11-12 02:00).

Two SEPARATE OS processes, each running its own robot's LangGraph agent (own planner, own retry/escalation state, own
symbolic body), sharing nothing but the Neo4j memory canvas namespace. The xArm agent is stuck on a failing action and
escalates; the Go2 agent keeps exploring. A third, read-only process then loads the canvas from Neo4j and checks the
event memory. Planners are scripted (protocol test, deterministic); bodies are the symbolic lab, not physics.
    env -u PYTHONPATH .venv_crossbot/bin/python tools/arch/distributed_escalation_demo.py
Output: runs/arch/distributed_escalation_<stamp>.json (per-process histories with wall times + canvas audit).
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def robot_proc(robot: str, ns: str, steps: int, delay: float, out: str):
    from crossbot.agent.graph import RobotAgent
    from crossbot.bodies.symbolic import SymbolicLab
    from crossbot.memory.canvas import SharedCanvas
    from crossbot.memory.store_neo4j import Neo4jStore
    from crossbot.robots.manifests import MANIFESTS
    from crossbot.vlm import ScriptedVLM
    plan = {"go2": [{"action": "explore_frontier", "target": None}],
            "xarm7_bimanual": [{"action": "place", "target": "serving_tray"}]}[robot]   # xArm: cup not at the machine
    times = []

    class Body:
        def __init__(self):
            self.lab = SymbolicLab()

        def observe(self):
            return self.lab.observe(robot)

        def execute(self, step):
            time.sleep(delay)
            r = self.lab.execute(robot, step)
            times.append({"t": time.time(), "action": step["action"], "success": r["success"], "failure_reason": r["failure_reason"]})
            return r

    llm = ScriptedVLM({"plan": lambda p, i: {"plan": plan, "ledger_updates": []}})
    store = Neo4jStore.from_env()
    canvas = SharedCanvas(store, ns)
    agent = RobotAgent(MANIFESTS[robot], Body(), canvas, llm, analyze_with_vlm=False)
    t0 = time.time()
    res = agent.run(f"{robot} demo goal", max_steps=steps)
    Path(out).write_text(json.dumps({"robot": robot, "pid": os.getpid(), "t_start": t0, "t_end": time.time(), "outcome": res["outcome"],
                                     "escalation": res.get("escalation"), "retry": res.get("retry"), "executed": times,
                                     "history": [{k: h.get(k) for k in ("action", "success", "suppressed", "failure_reason", "t")} for h in res["history"]]},
                                    default=str, indent=1))
    store.close()


def audit(ns: str):
    from crossbot.memory.canvas import SharedCanvas
    from crossbot.memory.store_neo4j import Neo4jStore
    store = Neo4jStore.from_env()
    c = SharedCanvas(store, ns)
    ev = [e for e in c.g.entities.values() if e.type == "event"]
    rows = sorted(({"id": e.id, "robot": e.attrs.get("robot"), "outcome": e.attrs.get("outcome"), "t": e.created_t, "label": e.label} for e in ev),
                  key=lambda r: r["t"])
    store.close()
    return {"namespace": ns, "events": rows, "n_facts": len(c.g.facts)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot"); ap.add_argument("--ns"); ap.add_argument("--steps", type=int); ap.add_argument("--delay", type=float)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.robot:
        return robot_proc(a.robot, a.ns, a.steps, a.delay, a.out)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    ns, tmp = f"demo_distributed_{stamp}", Path("/tmp")
    procs = {}
    for robot, steps, delay in (("go2", 16, 0.5), ("xarm7_bimanual", 10, 2.5)):
        procs[robot] = subprocess.Popen([sys.executable, __file__, "--robot", robot, "--ns", ns, "--steps", str(steps), "--delay", str(delay),
                                         "--out", str(tmp / f"{ns}_{robot}.json")])
    for p in procs.values():
        p.wait(timeout=600)
    runs = {r: json.loads((tmp / f"{ns}_{r}.json").read_text()) for r in procs}
    rep = {"namespace": ns, "processes": runs, "canvas": audit(ns), "exit_codes": {r: p.returncode for r, p in procs.items()}}
    x_end = runs["xarm7_bimanual"]["t_end"]
    rep["checks"] = {
        "separate_pids": runs["go2"]["pid"] != runs["xarm7_bimanual"]["pid"],
        "xarm_escalated": runs["xarm7_bimanual"]["outcome"] == "escalated",
        "xarm_failed_executions": sum(1 for e in runs["xarm7_bimanual"]["executed"] if not e["success"]),
        "go2_steps_while_xarm_running": sum(1 for e in runs["go2"]["executed"] if e["t"] <= x_end),
        "go2_steps_after_xarm_escalated": sum(1 for e in runs["go2"]["executed"] if e["t"] > x_end),
        "go2_all_success": all(e["success"] for e in runs["go2"]["executed"]),
        "go2_retry_state_clean": runs["go2"]["retry"]["records"] == {} and runs["go2"]["escalation"] is None,
        "canvas_escalation_events": [e["robot"] for e in rep["canvas"]["events"] if e["outcome"] == "escalated"],
    }
    out = REPO / "runs" / "arch" / f"distributed_escalation_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep["checks"], indent=1)); print("->", out)


if __name__ == "__main__":
    main()
